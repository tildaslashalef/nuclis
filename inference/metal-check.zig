//! Explicit GPU fixture/lifecycle check. No full model needed, never a default test.
//!
//! Every GPU kernel is compared with the CPU reference or with the pinned
//! llama.cpp fixtures the CPU reference itself is tested against. Tolerances are
//! stated per section; they bound F32 GPU arithmetic against F64 CPU references
//! and are not claims of bitwise equality. Dequantization, however, must match
//! the CPU decoders exactly: both index the same bytes with the same equations.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const Backend = inference.metal.Backend;
const Buffer = inference.metal.Buffer;

const QuantFixture = struct { rows: []const struct { encoding: u32, bytes: []const u8, values: []const f32 } };
const AttentionCase = struct { query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, tokens: usize, visible_tokens: usize, scale: f32, queries: []const f32, keys: []const f32, values: []const f32, output: []const f32 };
const AttentionFixture = struct { revision: []const u8, cases: []const AttentionCase };
const DeltaCase = struct { query: []const f32, key: []const f32, value: []const f32, log_decay: f32, beta: f32, scale: f32, state: []const f32, output: []const f32, next_state: []const f32 };
const ConvCase = struct { input: []const f32, weights: []const f32, history: []const f32, kernel: usize, output: []const f32, next_history: []const f32 };
const RecurrentFixture = struct { revision: []const u8, delta: []const DeltaCase, convolution: []const ConvCase };

/// Gemma 4's audio attention and light convolution against the CPU
/// reference's (`audio.gemma4a`), on random rows: 40 rows span four chunks,
/// so a query's window crosses chunk edges and the clip's start.
fn checkAudioKernels(alloc: std.mem.Allocator, b: *Backend) !void {
    const a = inference.audio.gemma4a;
    const rows: usize = 40;
    var prng = std.Random.DefaultPrng.init(0xa0d1);
    const random = prng.random();
    const q = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(q);
    const k = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(k);
    const v = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(v);
    const relk = try alloc.alloc(f32, a.relative * a.hidden);
    defer alloc.free(relk);
    var pds: [a.head_dim]f32 = undefined;
    for ([_][]f32{ q, k, v, relk }) |values| for (values) |*x| {
        x.* = random.floatNorm(f32) * 2;
    };
    for (&pds) |*x| x.* = 0.05 + random.float(f32);
    var scale: [a.head_dim]f32 = undefined;
    a.queryScale(&pds, &scale);
    // The CPU reference scales its copies; the kernel scales as it reads.
    const qs = try alloc.dupe(f32, q);
    defer alloc.free(qs);
    for (0..rows * a.heads) |r| for (qs[r * a.head_dim ..][0..a.head_dim], scale) |*x, s| {
        x.* *= s;
    };
    const ks = try alloc.dupe(f32, k);
    defer alloc.free(ks);
    for (ks) |*x| x.* *= a.key_scale;
    const want = try alloc.alloc(f32, rows * a.hidden);
    defer alloc.free(want);
    a.attention(qs, ks, v, relk, rows, want);
    const out = try b.create(rows * a.hidden * 4);
    try b.begin();
    try b.audioAttention(try upload(b, q), try upload(b, k), try upload(b, v), try upload(b, relk), try upload(b, &scale), out, rows, a.key_scale, a.logit_cap);
    try b.commit();
    var worst: check_stats.Worst = .{};
    for (out.floats()[0 .. rows * a.hidden], want) |got, w| worst.observe(@abs(got - w) / @max(1, @abs(w)));
    if (!worst.within(2e-5)) {
        std.debug.print("audio_attention: worst relative difference {e}\n", .{worst.shown()});
        return error.MetalMismatch;
    }
    const start = try alloc.alloc(f32, rows * 2 * a.hidden);
    defer alloc.free(start);
    for (start) |*x| x.* = random.floatNorm(f32) * 3;
    const dw = try alloc.alloc(f32, a.hidden * a.conv_kernel);
    defer alloc.free(dw);
    for (dw) |*x| x.* = random.floatNorm(f32);
    a.gluConv(start, dw, rows, want);
    try b.begin();
    try b.gluConv(try upload(b, start), try upload(b, dw), out, rows, a.hidden);
    try b.commit();
    for (out.floats()[0 .. rows * a.hidden], want) |got, w| try expectClose("glu_conv", got, w, 1e-5 * @max(1, @abs(w)));
    std.debug.print("audio attention (40 rows across four chunks) and the GLU depthwise convolution vs the CPU reference: attention worst relative {e:.2} (bound 2e-5)\n", .{worst.shown()});
}

/// Cohere Transcribe's kernels on its geometry against the CPU reference's
/// functions, or where those are inline in a forward, the same sums in F64.
fn checkCohereKernels(alloc: std.mem.Allocator, b: *Backend) !void {
    const cpu = inference.cpu;
    const cohere = inference.audio.cohere;
    var prng = std.Random.DefaultPrng.init(0xc0e2);
    const random = prng.random();
    var arena_state: std.heap.ArenaAllocator = .init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fill = struct {
        fn values(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const out = try a.alloc(f32, n);
            for (out) |*x| x.* = r.floatNorm(f32) * scale;
            return out;
        }
    }.values;

    // The subsampling's convolutions, padded by one on every side: the stem
    // with its SiLU, then the depthwise one over a window of held rows.
    const channels = cohere.subsampling_channels;
    for ([_]struct { in_channels: usize, width_in: usize, silu: bool, first: usize, count: usize, next: usize, end: usize }{
        .{ .in_channels = 1, .width_in = 128, .silu = true, .first = 0, .count = 7, .next = 0, .end = 4 },
        .{ .in_channels = channels, .width_in = 64, .silu = false, .first = 3, .count = 9, .next = 2, .end = 5 },
    }) |case| {
        const width_out = case.width_in / 2;
        const row = case.width_in * case.in_channels;
        const rows = try fill(arena, random, (case.count - case.first) * row, 2);
        const weight = try fill(arena, random, channels * 9, 1);
        const bias = try fill(arena, random, channels, 0.5);
        const out = try b.create((case.end - case.next) * width_out * channels * 4);
        try b.begin();
        try b.asrConv2d(try upload(b, rows), try upload(b, weight), try upload(b, bias), out, .{ .rows = case.end - case.next, .next = case.next, .first = case.first, .count = case.count, .width_in = case.width_in, .width_out = width_out, .channels = channels, .in_channels = case.in_channels, .relu = false, .silu = case.silu, .pad = 1 });
        try b.commit();
        for (case.next..case.end) |t| for (0..width_out) |f| for (0..channels) |c| {
            var sum: f64 = bias[c];
            for (0..3) |kh| for (0..3) |kw| {
                const y = (2 * t + kh) -% 1;
                const x = (2 * f + kw) -% 1;
                if (y >= case.count or x >= case.width_in) continue;
                sum += @as(f64, weight[c * 9 + kh * 3 + kw]) * rows[(y - case.first) * row + x * case.in_channels + if (case.in_channels == 1) 0 else c];
            };
            const want = if (case.silu) cpu.silu(@floatCast(sum)) else @as(f32, @floatCast(sum));
            try expectClose("asr_conv2d, pad 1", out.floats()[((t - case.next) * width_out + f) * channels + c], want, 1e-5 * @max(1, @abs(want)));
        };
    }

    // The activations between the products.
    const width = cohere.encoder_width;
    const ff = cohere.encoder_ff;
    const n = 37;
    const x = try fill(arena, random, n * ff, 3);
    const y = try fill(arena, random, n * ff, 2);
    const bias_x = try fill(arena, random, ff, 1);
    const bias_y = try fill(arena, random, ff, 1);
    // The rows of the longest chunk, and the projections they come from.
    const most = inference.audio.cohere_transcribe.max_rows;
    const long = try fill(arena, random, most * 2 * width, 2);
    const bins = cohere.subsampled_bins;
    const map = try fill(arena, random, most * bins * channels, 3);
    const device = .{ .silu = try upload(b, x), .gate = try upload(b, x), .sum = try upload(b, x), .y = try upload(b, y), .long = try upload(b, long), .bias_x = try upload(b, bias_x), .bias_y = try upload(b, bias_y), .flat = try b.create(map.len * 4) };
    try b.begin();
    try b.cohereBiasSilu(device.silu, device.bias_x, channels, n * ff / channels);
    try b.cohereGateUp(device.gate, device.y, device.bias_x, device.bias_y, ff, n);
    try b.cohereResidual(device.sum, device.y, device.bias_y, width, n, 0.5);
    try b.cohereFlatten(try upload(b, map), device.bias_x, device.flat, most, bins, channels);
    try b.commit();
    for (x, y, 0..) |a, c, i| {
        const silu = cpu.silu(a + bias_x[i % channels]);
        try expectClose("cohere_bias_silu", device.silu.floats()[i], silu, 1e-6 * @max(1, @abs(silu)));
        const gate = cpu.silu(a + bias_x[i % ff]) * (c + bias_y[i % ff]);
        try expectClose("cohere_gate_up", device.gate.floats()[i], gate, 2e-6 * @max(1, @abs(gate)));
        const sum = if (i < n * width) a + 0.5 * (c + bias_y[i % width]) else a;
        try expectClose("cohere_residual", device.sum.floats()[i], sum, 1e-6 * @max(1, @abs(sum)));
    }
    for (0..most) |t| for (0..bins) |f| for (0..channels) |c| {
        const want = cpu.silu(map[(t * bins + f) * channels + c] + bias_x[c]);
        try expectClose("cohere_flatten", device.flat.floats()[t * bins * channels + c * bins + f], want, 1e-6 * @max(1, @abs(want)));
    };

    // The convolution module: fewer rows than taps, more, and a full chunk's.
    const taps = cohere.conv_kernel;
    const depthwise: inference.audio.cohere_encoder.DepthwiseNorm = .{ .weight = try fill(arena, random, taps * width, 0.3), .bias = try fill(arena, random, width, 0.3), .bn_weight = try fill(arena, random, width, 1), .bn_bias = try fill(arena, random, width, 1), .bn_mean = try fill(arena, random, width, 1), .bn_var = blk: {
        const v = try fill(arena, random, width, 1);
        for (v) |*a| a.* = @abs(a.*) + 0.2;
        break :blk v;
    } };
    const weight = try b.create(taps * width * 4);
    const bias = try b.create(width * 4);
    try inference.audio.cohere_metal.foldNorm(depthwise, weight.floats(), bias.floats());
    for ([_]usize{ 1, 4, n, most }) |rows| {
        const wide = long[0 .. rows * 2 * width];
        const gated = try arena.alloc(f32, rows * width);
        for (gated, 0..) |*g, i| {
            const at = i / width * 2 * width + i % width;
            g.* = (wide[at] + bias_x[i % width]) * cpu.sigmoid(wide[at + width] + bias_x[width + i % width]);
        }
        const want = try arena.alloc(f32, rows * width);
        try inference.audio.cohere_encoder.depthwiseNorm(gated, rows, depthwise, want);
        const out = try b.create(want.len * 4);
        try b.begin();
        try b.cohereConv(device.long, device.bias_x, weight, bias, out, width, rows, taps);
        try b.commit();
        for (out.floats(), want) |got, w| try expectClose("cohere_conv", got, cpu.silu(w), 2e-5 * @max(1, @abs(w)));
    }

    // The encoder's query and key heads over a full chunk's positions.
    {
        const heads = cohere.encoder_heads;
        const dim = cohere.encoder_head_dim;
        const table = try b.create(most * dim * 4);
        try Backend.ropeTable(table, most, dim, cohere.rope_theta, null);
        const weights: [2][]f32 = .{ try fill(arena, random, dim, 1), try fill(arena, random, dim, 1) };
        const inputs: [2][]f32 = .{ long[0 .. most * width], long[most * width ..] };
        const q = try upload(b, inputs[0]);
        const k = try upload(b, inputs[1]);
        try b.begin();
        try b.cohereHeads(q, k, try upload(b, weights[0]), try upload(b, weights[1]), table, most, heads, dim, width, cohere.rms_norm_eps);
        try b.commit();
        var want: [dim]f32 = undefined;
        for (inputs, weights, [_]Buffer{ q, k }) |values, w, got| for (0..most * heads) |h| {
            try normedHead(values[h * dim ..][0..dim], w, h / heads, &want);
            for (got.floats()[h * dim ..][0..dim], want) |g, e| try expectClose("cohere_heads", g, e, 5e-6 * @max(1, @abs(e)));
        };
    }

    // A decoder step's attention: the first token, a block of four part
    // full, one past a whole round of parts, and a chunk's rows; one stream,
    // and eight whose cross-attention rows differ, one of them ended.
    const dim = cohere.decoder_head_dim;
    const heads = cohere.decoder_heads;
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, dim)));
    for ([_]bool{ true, false }) |own| for ([_]usize{ 1, 8 }) |streams| for ([_]usize{ 1, 6, 65, most }) |longest| {
        const kv_heads: usize = if (own) cohere.decoder_kv_heads else heads;
        const raw_stride = (heads + kv_heads) * dim + 4;
        const cache_stride = (longest + 1) * kv_heads * dim;
        var visible: [8]usize = @splat(longest);
        if (streams > 1) visible[2] = 0;
        if (!own) for (visible[0..streams], 0..) |*v, s| {
            if (v.* != 0) v.* = @max(1, longest -| s);
        };
        const raw = try fill(arena, random, streams * raw_stride, 1);
        const norms = try fill(arena, random, 2 * dim, 1.5);
        const keys = try fill(arena, random, streams * cache_stride, 1);
        const values = try fill(arena, random, streams * cache_stride, 1);
        const table = try b.create(longest * dim * 4);
        try Backend.ropeTable(table, longest, dim, cohere.rope_theta, null);
        const device_keys = try upload(b, keys);
        const out = try b.create(streams * heads * dim * 4);
        @memset(out.floats(), 7);
        try b.begin();
        try b.cohereAttend(try upload(b, raw), try upload(b, norms), device_keys, try upload(b, values), out, .{ .heads = heads, .kv_heads = kv_heads, .visible = visible[0..streams], .raw_stride = raw_stride, .cache_stride = cache_stride, .scale = scale, .eps = cohere.rms_norm_eps, .turns = if (own) .{ .table = table, .position = longest - 1 } else null });
        try b.commit();
        const position: ?usize = if (own) longest - 1 else null;
        const queries = try arena.alloc(f32, heads * dim);
        const want = try arena.alloc(f32, streams * heads * dim);
        @memset(want, 7);
        for (visible[0..streams], 0..) |rows, s| {
            if (rows == 0) continue;
            const products = raw[s * raw_stride ..];
            const cache = rows * kv_heads * dim;
            const own_keys = keys[s * cache_stride ..][0..cache];
            for (0..heads) |h| try normedHead(products[h * dim ..][0..dim], norms[0..dim], position, queries[h * dim ..][0..dim]);
            if (own) for (0..kv_heads) |h| try normedHead(products[(heads + h) * dim ..][0..dim], norms[dim..], position, own_keys[((rows - 1) * kv_heads + h) * dim ..][0..dim]);
            try cpu.attention.apply(.{ .query_heads = heads, .kv_heads = kv_heads, .key_width = dim, .value_width = dim, .tokens = rows, .visible_tokens = rows, .scale = scale, .queries = queries, .keys = own_keys, .values = values[s * cache_stride ..][0..cache] }, want[s * heads * dim ..][0 .. heads * dim], try arena.alloc(f64, rows));
        }
        for (device_keys.floats(), keys) |got, w| try expectClose("cohere_attend's keys", got, w, 5e-6 * @max(1, @abs(w)));
        for (out.floats(), want) |got, w| try expectClose(if (own) "cohere_attend_self" else "cohere_attend_cross", got, w, 1e-5 * @max(1, @abs(w)));
    };

    // A few rows through Q8_0, bit for bit the single row's, at a row count
    // that fills neither a SIMD group's rows nor a threadgroup's, and nothing
    // written between the outputs.
    {
        const rows = 70;
        const columns = 1024;
        const stride = columns / 32 * 34;
        const bytes = try arena.alloc(u8, rows * stride);
        random.bytes(bytes);
        tameScales(bytes, 8);
        const matrix: cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = 8, .bytes = bytes };
        const weights = try uploadBytes(b, bytes);
        const streams = Backend.matvec_rows_max;
        const in_stride = columns + 4;
        const out_stride = rows + 3;
        const input = try upload(b, try fill(arena, random, streams * in_stride, 1));
        const single = try b.create(streams * rows * 4);
        const out = try b.create(streams * out_stride * 4);
        for (2..streams + 1) |tokens| {
            @memset(out.floats(), 7);
            try b.begin();
            for (0..tokens) |t| try b.matvec(weights, matrix, input.slice(t * in_stride * 4, columns * 4), single.slice(t * rows * 4, rows * 4));
            try b.cohereRows(weights, matrix, input, in_stride, out, out_stride, tokens);
            try b.commit();
            for (0..streams) |t| for (0..out_stride) |r| {
                const want = if (t < tokens and r < rows) single.floats()[t * rows + r] else 7;
                const got = out.floats()[t * out_stride + r];
                if (got == want) continue;
                std.debug.print("cohere_rows_q8_0: {d} rows, row {d} output {d}: {e}, want {e}\n", .{ tokens, t, r, got, want });
                return error.MetalMismatch;
            };
        }
    }

    // Each stream's argmax over a vocabulary: the lowest index of equals, in
    // and across SIMD groups, and a NaN or an infinity anywhere refused.
    {
        const count = cohere.vocab_size;
        const streams = 7;
        const logits = try fill(arena, random, streams * count, 3);
        for ([_][]const usize{ &.{ 9000, 9001 }, &.{ 40, 300, 16383 }, &.{0}, &.{16383} }, 0..) |tops, s| for (tops) |at| {
            logits[s * count + at] = 100;
        };
        logits[4 * count + 12345] = std.math.nan(f32);
        logits[5 * count + 77] = -std.math.inf(f32);
        @memset(logits[6 * count ..], -2);
        const stride = 5;
        const ids = try b.create(streams * stride * 4);
        try b.begin();
        try b.cohereArgmax(try upload(b, logits), count, .{ .buffer = ids, .slot = 3, .stride = stride, .streams = streams });
        try b.commit();
        const got: []const u32 = @as([*]const u32, @ptrCast(@alignCast(ids.host)))[0 .. streams * stride];
        for ([_]u32{ 9000, 40, 0, 16383, Backend.argmax_nonfinite, Backend.argmax_nonfinite, 0 }, 0..) |want, s| if (got[s * stride + 3] != want or got[s * stride + 2] != 0) {
            std.debug.print("cohere_argmax: stream {d}: {d}, want {d}\n", .{ s, got[s * stride + 3], want });
            return error.MetalMismatch;
        };
    }

    // An embedding row chosen by a slot, and Q8_0's F32 tile against F64 and,
    // bit for bit, the generic tile.
    for ([_]u32{ 8, 30 }) |id| {
        const layout = inference.encoding.layout(id) orelse return error.UnknownEncoding;
        const rows = 64;
        const columns = 1024;
        const row_bytes = columns / layout.elements_per_block * layout.bytes_per_block;
        const bytes = try arena.alloc(u8, rows * row_bytes);
        const floats = try arena.alloc(f32, rows * columns);
        if (id == 30) {
            for (0..rows * columns) |i| std.mem.writeInt(u16, bytes[2 * i ..][0..2], @truncate(@as(u32, @bitCast(random.floatNorm(f32))) >> 16), .little);
        } else {
            random.bytes(bytes);
            tameScales(bytes, id);
        }
        for (0..rows) |r| try inference.quant.row(id, bytes[r * row_bytes ..][0..row_bytes], floats[r * columns ..][0..columns]);
        const matrix: cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = id, .bytes = bytes };
        const weights = try uploadBytes(b, bytes);
        const ids = try uploadBytes(b, std.mem.sliceAsBytes(&[_]u32{ 0, 5, rows - 1, rows + 7 }));
        const row = try b.create(4 * columns * 4);
        const tokens = 33;
        const input = try b.create(Backend.matmulPadded(tokens) * columns * 4);
        @memcpy(input.floats()[0 .. tokens * columns], x[0 .. tokens * columns]);
        const out = try b.create(Backend.matmulPadded(tokens) * rows * 4);
        const generic = try b.create(Backend.matmulPadded(tokens) * rows * 4);
        try b.begin();
        for (0..2) |slot| try b.cohereEmbed(weights, matrix, .{ .buffer = ids, .slot = slot, .stride = 2, .streams = 2 }, row.slice(slot * 2 * columns * 4, 2 * columns * 4));
        try b.matmulKernel(.matmul, weights, matrix, input, columns, generic, rows, tokens);
        if (id == 8) try b.matmulKernel(.matmul_q8_0_f32, weights, matrix, input, columns, out, rows, tokens);
        try b.commit();
        // Slots 0 and 2 (two streams), then 1 and 3.
        for ([_]usize{ 0, rows - 1, 5, rows - 1 }, 0..) |r, slot| if (!std.mem.eql(f32, row.floats()[slot * columns ..][0..columns], floats[r * columns ..][0..columns])) {
            std.debug.print("cohere_embed: encoding {d}, slot {d}\n", .{ id, slot });
            return error.MetalMismatch;
        };
        if (id != 8) continue;
        for (0..tokens) |t| for (0..rows) |r| {
            var sum: f64 = 0;
            var size: f64 = 0;
            for (x[t * columns ..][0..columns], floats[r * columns ..][0..columns]) |a, w| {
                sum += @as(f64, a) * w;
                size += @abs(@as(f64, a) * w);
            }
            const got = out.floats()[t * rows + r];
            try expectClose("matmul_q8_0_f32", got, @floatCast(sum), @floatCast(1e-6 * size));
            if (got != generic.floats()[t * rows + r]) {
                std.debug.print("matmul_q8_0_f32: row {d}, output {d}: {d}, the generic tile {d}\n", .{ t, r, got, generic.floats()[t * rows + r] });
                return error.MetalMismatch;
            }
        };
    }
    std.debug.print("Cohere Transcribe kernels vs the CPU reference: padded convolutions, activations, residual, and over up to 438 rows the flattening, the GLU convolution with BatchNorm folded in, the normed and rotated heads and one token's attention for one and eight streams; the few-row Q8_0 product; argmaxes and embedding rows by slot, and the Q8_0 F32 tile (against the generic one) bit for bit\n", .{});
}

/// What Cohere Transcribe's word times take from Metal, at the longest chunk
/// (438 rows, 3,500 frames) and at one row: each kernel of the boundary head
/// against the CPU reference's function or the same sum in F64, then the head
/// whole, on random weights, against `cohere_heads.Heads`, and block 8's rows
/// as they were, each chunk in a stream of its own.
fn checkCohereHeads(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    const cpu = inference.cpu;
    const cohere = inference.audio.cohere;
    const reference = inference.audio.cohere_heads;
    const device = inference.audio.cohere_heads_metal;
    const rowsFor = inference.audio.cohere_encoder.rowsFor;
    const bins = inference.audio.mel.filters;
    const width = cohere.encoder_width;
    const hidden = cohere.boundary_width;
    const taps = cohere.boundary_kernel;
    const most = inference.audio.cohere_transcribe.max_rows;
    const longest = 3500;
    var prng = std.Random.DefaultPrng.init(0x71e5);
    const random = prng.random();
    var arena_state: std.heap.ArenaAllocator = .init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const fill = struct {
        fn values(r: std.Random, out: []f32, scale: f32, shift: f32) void {
            for (out) |*x| x.* = r.floatNorm(f32) * scale + shift;
        }
    }.values;

    const x = try arena.alloc(f32, longest * hidden);
    fill(random, x, 2, 3);
    const features = try arena.alloc(f32, longest * bins);
    fill(random, features, 1, 0);
    const rows_in = try arena.alloc(f32, most * width);
    fill(random, rows_in, 1, 0);
    const small = try arena.alloc(f32, 8 * hidden);
    fill(random, small, 1, 0);
    const weight = small[0..hidden];
    const bias = small[hidden..][0..hidden];
    const given = .{ .x = try upload(b, x), .features = try upload(b, features), .weight = try upload(b, weight), .bias = try upload(b, bias), .small = try upload(b, small) };

    const gathered = try arena.alloc(f32, longest * hidden * taps);
    const normed = try arena.alloc(f32, longest * hidden);
    for ([_]usize{ longest, 5, 1 }) |frames| {
        const plain = try b.create(frames * bins * taps * 4);
        const out = try b.create(frames * hidden * taps * 4);
        const moments = try b.create(frames * 2 * 4);
        const stats = try b.create(2 * 4);
        const sum = try upload(b, x[0 .. frames * hidden]);
        const gelu = try upload(b, x[0 .. frames * hidden]);
        const pair = try b.create(frames * 2 * 4);
        for (cohere.boundary_dilations) |dilation| {
            try b.begin();
            try b.cohereGather(given.features, null, plain, bins, frames, taps, dilation);
            try b.cohereMoments(given.x, moments, stats, hidden, frames, cohere.batch_norm_eps);
            try b.cohereGather(given.x, .{ .weight = given.weight, .bias = given.bias, .stats = stats }, out, hidden, frames, taps, dilation);
            try b.commit();
            reference.gather(features[0 .. frames * bins], bins, frames, dilation, gathered[0 .. frames * bins * taps]);
            if (!std.mem.eql(f32, plain.floats(), gathered[0 .. frames * bins * taps])) {
                std.debug.print("cohere_gather: {d} frames, dilation {d}\n", .{ frames, dilation });
                return error.MetalMismatch;
            }
            reference.groupNorm(x[0 .. frames * hidden], weight, bias, normed[0 .. frames * hidden]);
            reference.gather(normed[0 .. frames * hidden], hidden, frames, dilation, gathered[0 .. frames * hidden * taps]);
            for (out.floats(), gathered[0 .. frames * hidden * taps]) |got, want| try expectClose("cohere_norm_gather", got, want, 1e-5 * @max(1, @abs(want)));
        }
        // `rows_in`'s first values stand for the projected rows.
        const projected = rows_in[0 .. rowsFor(frames) * hidden];
        try b.begin();
        try b.cohereSubframes(sum, given.weight, try upload(b, projected), given.bias, given.small, hidden, frames, cohere.subsampling_factor);
        try b.cohereBiasGelu(gelu, given.bias, hidden, frames);
        try b.cohereClassify(given.x, given.small, given.bias, pair, hidden, frames, 2);
        try b.commit();
        for (0..frames) |t| {
            for (0..hidden) |i| {
                const v = x[t * hidden + i];
                const total = @as(f64, v) + weight[i] + projected[t / cohere.subsampling_factor * hidden + i] + bias[i] + small[t % cohere.subsampling_factor * hidden + i];
                try expectClose("cohere_subframes", sum.floats()[t * hidden + i], @floatCast(total), 3e-6 * @max(1, @as(f32, @floatCast(@abs(total)))));
                const active = cpu.geluErf(v + bias[i]);
                try expectClose("cohere_bias_gelu", gelu.floats()[t * hidden + i], active, 2e-6 * @max(1, @abs(active)));
            }
            for (0..2) |o| {
                var dot: f64 = bias[o];
                var size: f64 = @abs(bias[o]);
                for (x[t * hidden ..][0..hidden], small[o * hidden ..][0..hidden]) |a, w| {
                    dot += @as(f64, a) * w;
                    size += @abs(@as(f64, a) * w);
                }
                try expectClose("cohere_classify", pair.floats()[t * 2 + o], @floatCast(dot), @floatCast(1e-6 * size));
            }
        }
    }

    // The head on a file of random F32 tensors, each output's weights of unit
    // length or so.
    const file = try std.heap.page_allocator.alloc(u8, 8 << 20);
    defer std.heap.page_allocator.free(file);
    var tensors: [40]inference.gguf.Tensor = undefined;
    const Take = struct {
        file: []u8,
        tensors: []inference.gguf.Tensor,
        random: std.Random,
        used: usize = 0,
        at: usize = 0,

        fn next(self: *@This(), outputs: usize, inputs: usize) !*const inference.gguf.Tensor {
            const bytes = outputs * inputs * 4;
            if (self.at + bytes > self.file.len or self.used == self.tensors.len) return error.OutOfMemory;
            const values: []f32 = @ptrCast(@alignCast(self.file[self.at..][0..bytes]));
            fill(self.random, values, 1 / @sqrt(@as(f32, @floatFromInt(inputs))), 0);
            const tensor = &self.tensors[self.used];
            tensor.* = .{ .name = "", .dimensions = &.{}, .encoding_id = 0, .offset = self.at, .bytes = bytes, .elements = outputs * inputs };
            self.used += 1;
            self.at = std.mem.alignForward(usize, self.at + bytes, 32);
            return tensor;
        }
    };
    var take: Take = .{ .file = file, .tensors = &tensors, .random = random };
    var binding: cohere.Binding = undefined;
    binding.boundary = .{
        .encoder_projection = try take.next(hidden, width),
        .encoder_projection_bias = try take.next(hidden, 1),
        .subframes = try take.next(cohere.subsampling_factor * hidden, 1),
        .mel_projection = try take.next(hidden, bins * taps),
        .mel_projection_bias = try take.next(hidden, 1),
        .blocks = undefined,
        .classifier = try take.next(2, hidden),
        .classifier_bias = try take.next(2, 1),
    };
    for (&binding.boundary.blocks) |*block| block.* = .{
        .norm_weight = try take.next(hidden, 1),
        .norm_bias = try take.next(hidden, 1),
        .conv = try take.next(hidden, hidden * taps),
        .conv_bias = try take.next(hidden, 1),
        .pointwise = try take.next(hidden, hidden),
        .pointwise_bias = try take.next(hidden, 1),
    };
    const view: inference.weights.View = .{ .file = file, .data_offset = 0 };
    defer for (tensors[0..take.used]) |*t| b.unwrap(view.bytes(t) catch unreachable);
    const heads: reference.Heads = .{ .gpa = alloc, .io = io, .view = view, .binding = &binding };
    var on_device: device.Heads = try .init(alloc, b, view, &binding, most);
    const block_rows = try b.create(Backend.matmulPadded(most) * width * 4);
    @memcpy(block_rows.floats()[0..rows_in.len], rows_in);
    // A stream whose buffers could not be made has none, and can have them
    // later.
    var failing: std.testing.FailingAllocator = .init(alloc, .{ .fail_index = 0 });
    const before = b.created_bytes;
    if (on_device.reserve(failing.allocator(), b, 0)) |_| return error.CreatedNotExercised else |err| if (err != error.OutOfMemory) return err;
    if (on_device.outputs[0] != null or b.created_bytes != before) return error.CreatedLeaked;
    var worst: f64 = 0;
    // Each in a stream of its own, all read only after the last has run.
    const lengths = [_]usize{ longest, 5, 1 };
    for (lengths, 0..) |frames, stream| {
        try on_device.reserve(alloc, b, stream);
        try b.begin();
        for ([_]usize{ cohere.ctc_layer, cohere.boundary_layer }) |block| try on_device.record(b, stream, block, block_rows, given.features, frames);
        try b.commit();
    }
    for (lengths, 0..) |frames, stream| {
        const rows = rowsFor(frames);
        const got = on_device.scored(stream, frames);
        const boundary = try arena.alloc(f32, frames * 2);
        try heads.boundaryLogits(rows_in[0 .. rows * width], features[0 .. frames * bins], frames, boundary);
        if (!std.mem.eql(f32, got.block8, rows_in[0 .. rows * width])) return error.MetalMismatch;
        var largest: f32 = 0;
        for (boundary) |w| largest = @max(largest, @abs(w));
        for (got.boundary, boundary) |v, w| {
            try expectClose("the boundary head", v, w, 2e-5 * largest);
            worst = @max(worst, @abs(@as(f64, v) - w) / largest);
        }
    }
    std.debug.print("Cohere Transcribe's boundary head vs the CPU reference at 3500 frames and at one row: GroupNorm, dilated taps, subframes, GELU and classifier; the head whole, worst relative {e:.2} (bound 2e-5); block 8's rows kept bit for bit in three streams; a stream whose buffers failed made again\n", .{worst});
}

/// A head's RMS norm times `weight` and, with a position, its rotation.
fn normedHead(x: []const f32, weight: []const f32, position: ?usize, out: []f32) !void {
    try inference.cpu.rmsNorm(x, out, inference.audio.cohere.rms_norm_eps);
    for (out, weight) |*a, w| a.* *= w;
    if (position) |p| try inference.cpu.rope.apply(out, out, .{ .dimensions = out.len, .base = inference.audio.cohere.rope_theta, .position = @intCast(p) });
}

/// Nemotron ASR's kernels against the CPU reference's functions
/// (`audio.nemotron_encoder`, `nemotron_rnnt`), on random rows: the stem and
/// a depthwise subsampling convolution over a window that starts past row 0
/// and ends on the zero pad row; the attention with a full and a partial
/// cache at lookaheads 3 and 0; the GLU, the depthwise convolution, the
/// joint's input, and the row shifts and half-step add, which are exact.
fn checkAsrKernels(alloc: std.mem.Allocator, b: *Backend) !void {
    const ne = inference.audio.nemotron_encoder;
    const rnnt = inference.audio.nemotron_rnnt;
    var prng = std.Random.DefaultPrng.init(0xa5a);
    const random = prng.random();
    var arena_state: std.heap.ArenaAllocator = .init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Fill = struct {
        fn values(a: std.mem.Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
            const out = try a.alloc(f32, n);
            for (out) |*x| x.* = r.floatNorm(f32) * scale;
            return out;
        }
    };
    var worst: check_stats.Worst = .{};

    // Subsampling: input rows 4 … 9 held (first 4, count 10), outputs 3 … 5;
    // output 5 reads row 10, the pad.
    const channels = 16;
    for ([_]struct { in_channels: usize, width_in: usize, relu: bool }{ .{ .in_channels = 1, .width_in = 128, .relu = true }, .{ .in_channels = channels, .width_in = 33, .relu = false } }) |case| {
        const width_out = case.width_in / 2 + 1;
        const first = 4;
        const count = 10;
        const next = 3;
        const end = 6;
        const in_row = case.width_in * case.in_channels;
        const rows = try Fill.values(arena, random, (count - first) * in_row, 2);
        const filter: ne.Filter = .{ .weight = try Fill.values(arena, random, channels * 9, 1), .bias = try Fill.values(arena, random, channels, 0.5) };
        const want = try arena.alloc(f32, (end - next) * width_out * channels);
        ne.conv2d(filter, channels, case.in_channels, .{ .rows = rows, .first = first, .count = count }, next, end, case.width_in, width_out, want);
        if (case.relu) for (want) |*x| {
            x.* = @max(x.*, 0);
        };
        const out = try b.create(want.len * 4);
        try b.begin();
        try b.asrConv2d(try upload(b, rows), try upload(b, filter.weight), try upload(b, filter.bias), out, .{ .rows = end - next, .next = next, .first = first, .count = count, .width_in = case.width_in, .width_out = width_out, .channels = channels, .in_channels = case.in_channels, .relu = case.relu });
        try b.commit();
        for (out.floats()[0..want.len], want) |got, w| try expectClose("asr_conv2d", got, w, 1e-5 * @max(1, @abs(w)));
    }

    // Attention at the encoder's width: a full cache at r = 3 (rows 100 …
    // 103 over 56 cached), a partial one at r = 0 (row 3 over 3).
    const config = ne.Config.nemotron;
    const h = config.hidden;
    const relk = try Fill.values(arena, random, config.positions() * h, 1);
    const bias_u = try Fill.values(arena, random, h, 0.3);
    const bias_v = try Fill.values(arena, random, h, 0.3);
    const scores = try arena.alloc(f64, config.positions());
    for ([_]struct { lookahead: usize, rows: usize, held: usize, first: usize }{ .{ .lookahead = 3, .rows = 4, .held = 56, .first = 100 }, .{ .lookahead = 0, .rows = 1, .held = 3, .first = 3 }, .{ .lookahead = 3, .rows = 12, .held = 8, .first = 8 } }) |case| {
        const q = try Fill.values(arena, random, case.rows * h, 1);
        const keys = try Fill.values(arena, random, (case.held + case.rows) * h, 1);
        const values = try Fill.values(arena, random, (case.held + case.rows) * h, 1);
        const want = try arena.alloc(f32, case.rows * h);
        ne.attention(config, case.lookahead, bias_u, bias_v, relk, q, keys, values, case.first, case.first - case.held, case.rows, want, scores);
        const out = try b.create(want.len * 4);
        const chunk = case.lookahead + 1;
        try b.begin();
        try b.asrAttention(try upload(b, q), try upload(b, keys), try upload(b, values), try upload(b, relk), try upload(b, bias_u), try upload(b, bias_v), out, .{ .rows = case.rows, .held = case.held, .first = case.first, .chunk = chunk, .reach = config.left / chunk, .width = h, .offset = ne.max_lookahead, .positions = config.positions() });
        try b.commit();
        for (out.floats()[0..want.len], want) |got, w| worst.observe(@abs(got - w) / @max(1, @abs(w)));
    }
    if (!worst.within(2e-5)) {
        std.debug.print("asr_attention: worst relative difference {e}\n", .{worst.shown()});
        return error.MetalMismatch;
    }

    // The convolution module: GLU into the rows after 8 held ones, then the depthwise convolution.
    const n = 5;
    const wide = try Fill.values(arena, random, n * 2 * h, 3);
    const gated = try Fill.values(arena, random, (config.kernel - 1 + n) * h, 1);
    ne.glu(wide, n, h, gated[(config.kernel - 1) * h ..]);
    const dw = try Fill.values(arena, random, h * config.kernel, 1);
    const want = try arena.alloc(f32, n * h);
    ne.depthwise(gated, dw, config.kernel, n, h, want);
    const device_gated = try upload(b, gated);
    @memset(device_gated.floats()[(config.kernel - 1) * h ..], 0);
    const out = try b.create(n * h * 4);
    try b.begin();
    try b.asrGlu(try upload(b, wide), device_gated.slice((config.kernel - 1) * h * 4, n * h * 4), h, n);
    try b.asrDepthwise(device_gated, try upload(b, dw), out, h, n, config.kernel);
    try b.commit();
    for (device_gated.floats(), gated) |got, w| try expectClose("asr_glu", got, w, 1e-6 * @max(1, @abs(w)));
    for (out.floats(), want) |got, w| try expectClose("asr_depthwise", got, w, 1e-5 * @max(1, @abs(w)));

    // The joint's input, the bias and ReLU, the half step, the shifts.
    const e = try Fill.values(arena, random, n * 640, 2);
    const g = try Fill.values(arena, random, 640, 2);
    const joint = try arena.alloc(f32, n * 640);
    for (0..n) |r| rnnt.jointInput(e[r * 640 ..][0..640], g, joint[r * 640 ..][0..640]);
    const x = try Fill.values(arena, random, n * 640, 2);
    const y = try Fill.values(arena, random, n * 640, 2);
    const bias = try Fill.values(arena, random, 640, 1);
    const planes = 3;
    const stride = 70 * 64;
    const cache = try Fill.values(arena, random, planes * stride, 1);
    const device = .{ .joint = try b.create(n * 640 * 4), .x = try upload(b, x), .relu = try upload(b, x), .cache = try upload(b, cache) };
    try b.begin();
    try b.asrJoint(try upload(b, e), try upload(b, g), device.joint, 640, n);
    try b.asrAddScaled(device.x, try upload(b, y), n * 640, 0.5);
    try b.asrBiasRelu(device.relu, try upload(b, bias), 640, n);
    try b.asrShift(device.cache, 64, 56, 4, planes, stride);
    try b.commit();
    for (device.joint.floats(), joint) |got, w| if (got != w) return error.MetalMismatch;
    for (device.x.floats(), x, y) |got, a, c| if (got != a + 0.5 * c) return error.MetalMismatch;
    for (device.relu.floats(), x, 0..) |got, a, i| if (got != @max(a + bias[i % 640], 0)) return error.MetalMismatch;
    for (0..planes) |p| for (0..70) |r| for (0..64) |c| {
        const at = p * stride + r * 64 + c;
        const expected = if (r < 56) cache[p * stride + (r + 4) * 64 + c] else cache[at];
        if (device.cache.floats()[at] != expected) return error.MetalMismatch;
    };
    // The subsampling's flatten: [column][channel] rows as [channel][column].
    {
        const flat = try Fill.values(arena, random, 3 * 17 * 64, 1);
        const out_flat = try b.create(flat.len * 4);
        try b.begin();
        try b.asrFlatten(try upload(b, flat), out_flat, 3, 17, 64);
        try b.commit();
        for (0..3) |r| for (0..17) |f| for (0..64) |c| if (out_flat.floats()[(r * 64 + c) * 17 + f] != flat[(r * 17 + f) * 64 + c]) return error.MetalMismatch;
    }
    // The few-rows product in F32, F16 and Q8_0: three matrices at once, each
    // epilogue, 1–8 rows (3 and 5 run the next power of two over scratch
    // rows), against F64 over the decoded weights. A SIMD group takes 256
    // Q8_0 columns a pass, 128 of the others: 256 columns are whole passes,
    // 640 end in half a Q8_0 one, 4,352 are the widest matrix. A sum's
    // rounding grows with its terms, so every width is also held relative
    // to Σ|w·x|, carried through the epilogue.
    var product_worst: check_stats.Worst = .{};
    var terms_worst: check_stats.Worst = .{};
    {
        const rows = 48;
        for ([_]usize{ 256, 640, 4352 }) |columns| for ([_]u32{ 0, 1, 8 }) |encoding| for ([_]usize{ 1, 3, 5, 8 }) |tokens| for ([_]Backend.AsrEpilogue{ .store, .silu, .{ .accumulate = 0.5 }, .glu }) |epilogue| {
            const x_stride = columns + 4;
            const matrices: usize = if (epilogue == .glu) 1 else 3;
            const activations = try Fill.values(arena, random, 8 * x_stride, 1);
            const width: usize = if (epilogue == .glu) rows / 2 else rows;
            var products: [3]Backend.AsrProduct = undefined;
            var weights: [3][]f32 = undefined;
            var before: [3][]f32 = undefined;
            var shape: inference.cpu.Matrix = undefined;
            for (0..matrices) |m| {
                weights[m] = try Fill.values(arena, random, rows * columns, 1);
                const bytes = try encodedRows(arena, encoding, weights[m], rows, columns);
                shape = .{ .encoding = encoding, .rows = rows, .columns = columns, .bytes = bytes };
                for (0..rows) |r| try inference.quant.row(encoding, bytes[r * bytes.len / rows ..][0 .. bytes.len / rows], weights[m][r * columns ..][0..columns]);
                before[m] = try Fill.values(arena, random, 8 * width, 1);
                products[m] = .{ .weights = try uploadBytes(b, bytes), .output = try upload(b, before[m]) };
            }
            try b.begin();
            try b.asrMatmulRows(shape, products[0..matrices], try upload(b, activations), x_stride, width, tokens, epilogue);
            try b.commit();
            for (0..matrices) |m| for (0..tokens) |t| for (0..width) |r| {
                // Row r's product, and for the GLU its gate's, row r + rows/2.
                var dot: [2]f64 = .{ 0, 0 };
                var terms: [2]f64 = .{ 0, 0 };
                for (0..2) |half| {
                    const row = r + half * rows / 2;
                    if (row >= rows) continue;
                    for (0..columns) |k| {
                        const term = @as(f64, weights[m][row * columns + k]) * activations[t * x_stride + k];
                        dot[half] += term;
                        terms[half] += @abs(term);
                    }
                }
                const s = dot[0];
                const w: f64 = switch (epilogue) {
                    .store => s,
                    .silu => s / (1 + @exp(-s)),
                    .accumulate => |f| before[m][t * width + r] + f * s,
                    .glu => s / (1 + @exp(-dot[1])),
                };
                const got = products[m].output.floats()[t * width + r];
                if (columns == 256) product_worst.observe(@abs(got - w) / @max(1, @abs(w)));
                // The gate's error moves the GLU by at most a quarter of it times s.
                const scale: f64 = switch (epilogue) {
                    .store, .silu => terms[0],
                    .accumulate => |f| @abs(before[m][t * width + r]) + f * terms[0],
                    .glu => terms[0] + @abs(s) * terms[1] / 4,
                };
                terms_worst.observe(@abs(got - w) / scale);
            };
        };
    }
    if (!product_worst.within(1e-5) or !terms_worst.within(2e-7)) {
        std.debug.print("asr_matmul_rows: worst relative difference {e} at 256 columns, {e} of the terms' sum\n", .{ product_worst.shown(), terms_worst.shown() });
        return error.MetalMismatch;
    }
    std.debug.print("Nemotron ASR kernels vs the CPU reference: subsampling convolutions, GLU, depthwise convolution within 1e-5; attention worst relative {e:.2} (bound 2e-5); the few-rows product (F32, F16, Q8_0; 256, 640 and 4,352 columns, three matrices, every epilogue, 1-8 rows) vs F64 {e:.2} at 256 (bound 1e-5), {e:.2} of Σ|w·x| at any width (bound 2e-7); joint input, half step, bias and ReLU, row shifts, flatten exact\n", .{ worst.shown(), product_worst.shown(), terms_worst.shown() });
}

/// `values` as rows of F32, F16 or Q8_0 bytes.
fn encodedRows(arena: std.mem.Allocator, encoding: u32, values: []const f32, rows: usize, columns: usize) ![]const u8 {
    switch (encoding) {
        0 => return std.mem.sliceAsBytes(values),
        1 => {
            const halves = try arena.alloc(f16, values.len);
            for (halves, values) |*h, v| h.* = @floatCast(v);
            return std.mem.sliceAsBytes(halves);
        },
        8 => {
            const out = try arena.alloc(u8, rows * columns / 32 * 34);
            for (0..rows) |r| try inference.quant_encode.q8_0Row(values[r * columns ..][0..columns], out[r * (columns / 32 * 34) ..][0 .. columns / 32 * 34]);
            return out;
        },
        else => return error.UnknownEncoding,
    }
}

fn openBackend(alloc: std.mem.Allocator) !Backend {
    var diagnostic: [8192]u8 = @splat(0);
    return Backend.init(alloc, &diagnostic) catch |err| {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
        return err;
    };
}

fn expectClose(name: []const u8, got: f32, want: f32, tolerance: f32) !void {
    if (!(@abs(got - want) <= tolerance)) {
        std.debug.print("{s}: got {d} want {d} tolerance {d}\n", .{ name, got, want, tolerance });
        return error.MetalMismatch;
    }
}

fn upload(b: *Backend, values: []const f32) !Buffer {
    const buffer = try b.create(values.len * 4);
    @memcpy(buffer.floats(), values);
    return buffer;
}
fn uploadBytes(b: *Backend, bytes: []const u8) !Buffer {
    const buffer = try b.create(bytes.len);
    @memcpy(buffer.host[0..bytes.len], bytes);
    return buffer;
}
/// One-shot matvec through the recording API; used by the fixture loops.
fn matvecOnce(b: *Backend, matrix: inference.cpu.Matrix, weights: Buffer, input: []const f32, output: []f32) !void {
    const in = try upload(b, input);
    const out = try b.create(output.len * 4);
    try b.begin();
    try b.matvec(weights, matrix, in, out);
    try b.commit();
    @memcpy(output, out.floats()[0..output.len]);
}

/// Tiles fixture blocks of `encoding` into a `rows` x `columns` matrix so the
/// bytes are valid encoded data; caller frees the result.
fn tiledMatrix(alloc: std.mem.Allocator, sample_bytes: []const u8, encoding: u32, rows: usize, columns: usize) ![]u8 {
    const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
    const block_bytes = layout.bytes_per_block;
    const blocks_per_fixture = sample_bytes.len / block_bytes;
    if (columns % layout.elements_per_block != 0) return error.FixtureNotTileable;
    const repeats = columns / layout.elements_per_block;
    const stride = block_bytes * repeats;
    const region = try alloc.alloc(u8, stride * rows);
    for (0..rows) |r| for (0..repeats) |t| {
        const block = (r * 3 + t) % blocks_per_fixture;
        @memcpy(region[r * stride + t * block_bytes ..][0..block_bytes], sample_bytes[block * block_bytes ..][0..block_bytes]);
    };
    return region;
}

/// `tiledMatrix` for the bench paths: row 0 carries the fixture blocks in
/// order and every later row copies it, because those paths never compare
/// values. The exact `(r*3+t)` walk above costs one `@memcpy` per block per
/// row — millions of calls and minutes of host time on the multi-GB shapes.
/// Caller frees the result.
fn tiledMatrixRows(alloc: std.mem.Allocator, sample_bytes: []const u8, encoding: u32, rows: usize, columns: usize) ![]u8 {
    const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
    const block_bytes = layout.bytes_per_block;
    const blocks_per_fixture = sample_bytes.len / block_bytes;
    if (columns % layout.elements_per_block != 0) return error.FixtureNotTileable;
    const repeats = columns / layout.elements_per_block;
    const stride = block_bytes * repeats;
    const region = try alloc.alloc(u8, stride * rows);
    errdefer alloc.free(region);
    for (0..repeats) |t| {
        const block = t % blocks_per_fixture;
        @memcpy(region[t * block_bytes ..][0..block_bytes], sample_bytes[block * block_bytes ..][0..block_bytes]);
    }
    for (1..rows) |r| @memcpy(region[r * stride ..][0..stride], region[0..stride]);
    return region;
}

/// Rewrites the F16 block scales of every block in a tiled region to 2^-6 so
/// decoded weights stay O(1..16): the pinned fixtures carry extreme scales
/// (decoded values up to ~1e7) to pin the decoders, which would overflow the
/// half operands of the matmul tiles. The CPU reference reads the same
/// bytes, so the comparison stays exact. Positions are format facts
/// (dequant.metal header): Q4_K/Q5_K d and dmin at 0/2, Q6_K d at 208,
/// Q3_K d at 108, IQ3_S, IQ4_XS, Q4_0, Q5_0, Q8_0, and PQ2_0 d at 0, Q5_1 d and m
/// at 0/2, PTQ1_0 d at 26.
fn tameScales(region: []u8, encoding: u32) void {
    const layout = inference.encoding.layout(encoding) orelse return;
    const positions: []const usize = switch (encoding) {
        7, 12, 13 => &.{ 0, 2 },
        14 => &.{208},
        11 => &.{108},
        143 => &.{26},
        2, 6, 8, 20, 21, 23, 142 => &.{0},
        else => return,
    };
    var offset: usize = 0;
    while (offset + layout.bytes_per_block <= region.len) : (offset += layout.bytes_per_block) {
        for (positions) |at| std.mem.writeInt(u16, region[offset + at ..][0..2], 0x2400, .little);
    }
}

/// The fixture row of `encoding` for an expert down projection: the Q4_0
/// sample, or the five-bit fixture's Q5_0/Q5_1 row.
fn downSample(q4_0: []const u8, five: QuantFixture, encoding: u32) ![]const u8 {
    if (encoding == 2) return q4_0;
    for (five.rows) |row| if (row.encoding == encoding) return row.bytes;
    return error.FixtureMissing;
}

/// Whether `randomCodebookBlocks` serves the encoding: Q2_K and the
/// grid encodings (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
fn randomizable(encoding: u32) bool {
    return switch (encoding) {
        10, 16, 17, 18, 19, 21, 22, 29 => true,
        else => false,
    };
}
/// Fills a region of codebook-encoded blocks (see `randomizable`) with
/// seeded random bytes and F16 scales of 2^-6: every index is
/// in range, and the codebook reads spread over the table as a real
/// tensor's do, where the two tiled fixture blocks would reuse a few
/// entries and flatter a `constant` table. IQ1_M spreads its scale over the
/// top nibbles of the words at 48..55.
fn randomCodebookBlocks(region: []u8, encoding: u32) void {
    var prng: std.Random.DefaultPrng = .init(encoding);
    prng.random().bytes(region);
    const layout = inference.encoding.layout(encoding) orelse return;
    var offset: usize = 0;
    while (offset + layout.bytes_per_block <= region.len) : (offset += layout.bytes_per_block) {
        const block = region[offset..][0..layout.bytes_per_block];
        switch (encoding) {
            10 => for ([_]usize{ 80, 82 }) |at| std.mem.writeInt(u16, block[at..][0..2], 0x2400, .little),
            29 => for (0..4) |k| {
                const nibble: u8 = @truncate((@as(u16, 0x2400) >> @intCast(4 * k)) & 0xf);
                block[49 + 2 * k] = (block[49 + 2 * k] & 0x0f) | (nibble << 4);
            },
            else => std.mem.writeInt(u16, block[0..2], 0x2400, .little),
        }
    }
}

/// `--matvec-bench [ENCODING [SHAPE]]`: achieved weight bandwidth of the matvec kernels on
/// model-shaped matrices (GPU busy time per dispatch, one dispatch per command
/// buffer with `repeats` dispatches; best and mean over `rounds`), one encoding
/// when named (a full run heats the GPU progressively), and only the shapes
/// whose name contains SHAPE when given. A measurement aid for kernel work, not
/// an acceptance benchmark: it isolates one kernel from the token schedule.
fn matvecBench(alloc: std.mem.Allocator, only: ?[]const u8, only_shape: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 69632, .columns = 5120, .name = "69632x5120 (4 ffn_gate)" },
        .{ .rows = 20480, .columns = 17408, .name = "20480x17408 (4 ffn_down)" },
        .{ .rows = 248320, .columns = 5120, .name = "248320x5120 (output)" },
        // Actual down-projection geometry: fewer groups than the tiled cases.
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (ffn_down)" },
        // Muse Glimmer's row-poor shapes; the split sweep is
        // `--matvec-split`.
        .{ .rows = 6656, .columns = 19968, .name = "6656x19968 (muse ffn_down)" },
        .{ .rows = 6656, .columns = 4096, .name = "6656x4096 (muse attn_out)" },
        .{ .rows = 39936, .columns = 6656, .name = "39936x6656 (muse ffn_gate)" },
        .{ .rows = 202048, .columns = 6656, .name = "202048x6656 (muse head)" },
        // Inkling 2's eight selected experts as one dense matrix of the
        // same bytes: gate-up (2,304 columns) and down (1,152).
        .{ .rows = 18432, .columns = 2304, .name = "18432x2304 (inkling 8 gate_up)" },
        .{ .rows = 18432, .columns = 1152, .name = "18432x1152 (inkling 8 down)" },
        // Inkling 2's Q8_0 projections and head.
        .{ .rows = 3072, .columns = 2304, .name = "3072x2304 (inkling attn_q)" },
        .{ .rows = 2304, .columns = 3072, .name = "2304x3072 (inkling attn_out)" },
        .{ .rows = 1024, .columns = 2304, .name = "1024x2304 (inkling attn_k)" },
        .{ .rows = 201024, .columns = 2304, .name = "201024x2304 (inkling head)" },
    };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 11, .fixture = "k-signed", .name = "Q3_K" },
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 6, .fixture = "five-bit", .name = "Q5_0" },
        .{ .id = 7, .fixture = "five-bit", .name = "Q5_1" },
        .{ .id = 142, .fixture = "ternary", .name = "PQ2_0" },
        .{ .id = 143, .fixture = "ternary", .name = "PTQ1_0" },
        .{ .id = 10, .fixture = "codebook", .name = "Q2_K" },
        .{ .id = 16, .fixture = "codebook", .name = "IQ2_XXS" },
        .{ .id = 17, .fixture = "codebook", .name = "IQ2_XS" },
        .{ .id = 22, .fixture = "codebook", .name = "IQ2_S" },
        .{ .id = 18, .fixture = "codebook", .name = "IQ3_XXS" },
        .{ .id = 19, .fixture = "codebook", .name = "IQ1_S" },
        .{ .id = 29, .fixture = "codebook", .name = "IQ1_M" },
        .{ .id = 40, .fixture = "nvfp4", .name = "NVFP4" },
        .{ .id = 8, .fixture = "simple", .name = "Q8_0" },
    };
    const rounds = 5; // measured command buffers
    // One weight buffer for every case: fresh multi-GB buffers made timings swing
    // with driver residency work rather than kernel speed.
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(19968 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(248320 * 4);
    std.debug.print("{s:<8} {s:<26} {s:>9} {s:>8} {s:>9} {s:>9}  rounds (GB/s)\n", .{ "encoding", "shape", "MB", "path", "best", "mean" });
    inline for (.{ "k-affine", "k-signed", "iq", "simple", "ternary", "codebook", "five-bit", "nvfp4" }) |fixture_name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ fixture_name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (encodings) |enc| {
            if (!std.mem.eql(u8, enc.fixture, fixture_name)) continue;
            if (only) |name| if (!std.mem.eql(u8, name, enc.name)) continue;
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
                sample_bytes = sample.bytes;
                break;
            };
            const bytes = sample_bytes orelse return error.FixtureMissing;
            for (shapes) |shape| {
                if (only_shape) |name| if (std.mem.indexOf(u8, shape.name, name) == null) continue;
                // A shape whose columns are not whole blocks of the encoding does not apply to it.
                if (shape.columns % (inference.encoding.layout(enc.id) orelse return error.UnknownEncoding).elements_per_block != 0) continue;
                // Small matrices need longer batches to avoid measuring clock ramp-up.
                const repeats: usize = if (shape.rows < 8192) 64 else 8;
                const region = try tiledMatrixRows(alloc, bytes, enc.id, shape.rows, shape.columns);
                defer alloc.free(region);
                if (randomizable(enc.id)) randomCodebookBlocks(region, enc.id);
                @memcpy(weights.host[0..region.len], region);
                const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
                for ([_]bool{ false, true }) |generic| {
                    b.generic_only = generic;
                    // Back-to-back dispatches in one command buffer keep the GPU
                    // clocked as it is inside a token; isolated dispatches measure
                    // low-power ramp-up instead of the kernel.
                    const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
                    var best: f64 = 0;
                    var total: f64 = 0;
                    var samples: [rounds]f64 = undefined;
                    for (0..rounds + 2) |i| {
                        if (i == 1) {
                            var label: [96]u8 = undefined;
                            try captureCase(b, try std.fmt.bufPrint(&label, "matvec-{s}-{s}-{s}", .{ enc.name, shape.name, if (generic) "generic" else "block" }));
                        }
                        const before = b.gpuSeconds();
                        try b.begin();
                        for (0..repeats) |_| try b.matvec(weights, matrix, input, output);
                        try b.commit();
                        const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                        if (i < 2) continue; // warm-up
                        samples[i - 2] = rate;
                        best = @max(best, rate);
                        total += rate;
                    }
                    std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, shape.name, mb, if (generic) "generic" else "block", best, total / rounds });
                    for (samples) |r| std.debug.print(" {d:.0}", .{r});
                    std.debug.print("\n", .{});
                }
                // The gate shape also runs as the gate+up pair of a decode
                // step: merged (`matvecSegments`, SiLU pair mode) unless the
                // backend declines the merge, and as two standalone matvecs
                // and `siluMul` (the models' fallback), on two 17,408-row
                // halves of the same weights.
                if (shape.rows == 69632) {
                    b.generic_only = false;
                    const half_rows = 17408;
                    const stride = region.len / shape.rows;
                    const half_bytes = half_rows * stride;
                    const out = output.slice(0, half_rows * 4);
                    const up_out = output.slice(half_rows * 4, half_rows * 4);
                    const gate: Backend.Segment = .{ .weights = weights.slice(0, half_bytes), .matrix = .{ .rows = half_rows, .columns = shape.columns, .encoding = enc.id, .bytes = region[0..half_bytes] }, .output = out };
                    const up: Backend.Segment = .{ .weights = weights.slice(half_bytes, half_bytes), .matrix = .{ .rows = half_rows, .columns = shape.columns, .encoding = enc.id, .bytes = region[half_bytes .. 2 * half_bytes] }, .output = out };
                    const mb = @as(f64, @floatFromInt(2 * half_bytes)) / 1e6;
                    for ([_]bool{ true, false }) |merged| {
                        if (merged) {
                            try b.begin();
                            const declined = if (b.matvecSegments(&.{ gate, up }, input, .silu_mul_pair)) |_| false else |err| switch (err) {
                                error.MergeDeclined => true,
                                else => return err,
                            };
                            try b.commit();
                            if (declined) {
                                std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8}  declined\n", .{ enc.name, "34816x5120 (gate+up)", mb, "merged" });
                                continue;
                            }
                        }
                        var best: f64 = 0;
                        var total: f64 = 0;
                        var samples: [rounds]f64 = undefined;
                        for (0..rounds + 2) |i| {
                            if (i == 1) {
                                var label: [96]u8 = undefined;
                                try captureCase(b, try std.fmt.bufPrint(&label, "matvec-{s}-34816x5120 (gate+up)-{s}", .{ enc.name, if (merged) "merged" else "unmerged" }));
                            }
                            const before = b.gpuSeconds();
                            try b.begin();
                            for (0..repeats) |_| if (merged) {
                                try b.matvecSegments(&.{ gate, up }, input, .silu_mul_pair);
                            } else {
                                try b.matvec(gate.weights, gate.matrix, input, out);
                                try b.matvec(up.weights, up.matrix, input, up_out);
                                try b.siluMul(out, up_out, half_rows);
                            };
                            try b.commit();
                            const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                            if (i < 2) continue; // warm-up
                            samples[i - 2] = rate;
                            best = @max(best, rate);
                            total += rate;
                        }
                        std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, "34816x5120 (gate+up)", mb, if (merged) "merged" else "unmerged", best, total / rounds });
                        for (samples) |r| std.debug.print(" {d:.0}", .{r});
                        std.debug.print("\n", .{});
                    }
                }
            }
        }
    }
    b.generic_only = false;
}

/// `--matvec-split [ENCODING]`: the bounded split-K sweep that measured the
/// split path behind the single pass — the two row-poor Muse shapes, the Qwen down-projection geometry,
/// and the four-segment merged projection — at 1 (the single-pass control),
/// 2, 4, and 8 splits, for Q4_K and Q5_K, the encodings with a split body.
/// `--matvec-bench` measures the same kernels whole; this one stays on the
/// shapes the decision needed. Same methodology: back-to-back dispatches in
/// one command buffer, `repeats` per buffer by the clock policy above, best
/// and mean of three measured rounds after two warm-ups.
fn matvecSplitBench(alloc: std.mem.Allocator, only: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 6656, .columns = 19968, .name = "6656x19968 (muse ffn_down)" },
        .{ .rows = 6656, .columns = 4096, .name = "6656x4096 (muse attn_out)" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (qwen ffn_down)" },
    };
    const encodings = [_]struct { id: u32, name: []const u8 }{
        .{ .id = 12, .name = "Q4_K" },
        .{ .id = 13, .name = "Q5_K" },
    };
    if (only) |name| {
        var known = false;
        for (encodings) |enc| known = known or std.mem.eql(u8, name, enc.name);
        if (!known) return error.UnknownEncoding;
    }
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(19968 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(6656 * 4);
    const rounds = 3; // measured command buffers
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    std.debug.print("{s:<8} {s:<28} {s:>9} {s:>8} {s:>9} {s:>9}  rounds (GB/s)\n", .{ "encoding", "shape", "MB", "path", "best", "mean" });
    for (encodings) |enc| {
        if (only) |name| if (!std.mem.eql(u8, name, enc.name)) continue;
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
            sample_bytes = sample.bytes;
            break;
        };
        const bytes = sample_bytes orelse return error.FixtureMissing;
        for (shapes) |shape| {
            const region = try tiledMatrixRows(alloc, bytes, enc.id, shape.rows, shape.columns);
            defer alloc.free(region);
            @memcpy(weights.host[0..region.len], region);
            const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
            const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
            const repeats: usize = if (shape.rows < 8192) 64 else 8;
            for ([_]usize{ 1, 2, 4, 8 }) |splits| {
                var best: f64 = 0;
                var total: f64 = 0;
                var samples: [rounds]f64 = undefined;
                for (0..rounds + 2) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| try b.matvecSplits(weights, matrix, input, output, splits);
                    try b.commit();
                    const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                    if (i < 2) continue; // warm-up
                    samples[i - 2] = rate;
                    best = @max(best, rate);
                    total += rate;
                }
                var label_buf: [8]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "split{d}", .{splits}) catch unreachable;
                std.debug.print("{s:<8} {s:<28} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, shape.name, mb, label, best, total / rounds });
                for (samples) |r| std.debug.print(" {d:.0}", .{r});
                std.debug.print("\n", .{});
            }
        }
    }
    // The merged projection (Muse's q/k/v/gate: 4,096 + 256 + 256 + 4,096
    // Q4_K rows over 6,656 columns, plain mode). The split applies to the
    // whole merge; 1 forces the single-pass control through the same entry.
    if (only == null or std.mem.eql(u8, only orelse "", "Q4_K")) {
        const seg_rows = [_]usize{ 4096, 256, 256, 4096 };
        const columns: usize = 6656;
        const total: usize = 8704;
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
            sample_bytes = sample.bytes;
            break;
        };
        const region = try tiledMatrixRows(alloc, sample_bytes orelse return error.FixtureMissing, 12, total, columns);
        defer alloc.free(region);
        const stride = region.len / total;
        const seg_weights = try uploadBytes(b, region);
        const seg_out = try b.create(total * 4);
        var segs: [4]Backend.Segment = undefined;
        var start: usize = 0;
        for (seg_rows, 0..) |r, i| {
            segs[i] = .{
                .weights = seg_weights.slice(start * stride, r * stride),
                .matrix = .{ .rows = r, .columns = columns, .encoding = 12, .bytes = region[start * stride ..][0 .. r * stride] },
                .output = seg_out.slice(start * 4, r * 4),
            };
            start += r;
        }
        const seg_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
        for ([_]usize{ 1, 2, 4, 8 }) |splits| {
            var best: f64 = 0;
            var total_rate: f64 = 0;
            var samples: [rounds]f64 = undefined;
            const reps: usize = 8;
            for (0..rounds + 2) |i| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..reps) |_| try b.matvecSegmentsSplits(&segs, input, .plain, splits);
                try b.commit();
                const rate = seg_mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(reps)));
                if (i < 2) continue; // warm-up
                samples[i - 2] = rate;
                best = @max(best, rate);
                total_rate += rate;
            }
            var label_buf: [8]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "split{d}", .{splits}) catch unreachable;
            std.debug.print("{s:<8} {s:<28} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ "Q4_K", "8704x6656 (muse qkvg seg)", seg_mb, label, best, total_rate / rounds });
            for (samples) |r| std.debug.print(" {d:.0}", .{r});
            std.debug.print("\n", .{});
        }
    }
}

/// `--matmul-bench [tokens]`: throughput of the batched prefill matmul on
/// model shapes for a chunk of `tokens` (default 256). One command buffer
/// issues 64 dispatches at t <= 8 and 16 above (the batch keeps the GPU
/// clocked), five measured after two warm-ups; reports GPU ms per dispatch,
/// GFLOP/s of F32 multiply-adds (2 · rows · columns · tokens), and the weight
/// bytes per second the tile streams.
fn matmulBench(alloc: std.mem.Allocator, tokens: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120 (ffn_gate)" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (ffn_down)" },
        // Inkling 2's Q8_0 projections.
        .{ .rows = 3072, .columns = 2304, .name = "3072x2304 (inkling attn_q)" },
        .{ .rows = 2304, .columns = 3072, .name = "2304x3072 (inkling attn_out)" },
        .{ .rows = 1024, .columns = 2304, .name = "1024x2304 (inkling attn_k)" },
    };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 11, .fixture = "k-signed", .name = "Q3_K" },
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 6, .fixture = "five-bit", .name = "Q5_0" },
        .{ .id = 7, .fixture = "five-bit", .name = "Q5_1" },
        .{ .id = 142, .fixture = "ternary", .name = "PQ2_0" },
        .{ .id = 143, .fixture = "ternary", .name = "PTQ1_0" },
        .{ .id = 10, .fixture = "codebook", .name = "Q2_K" },
        .{ .id = 16, .fixture = "codebook", .name = "IQ2_XXS" },
        .{ .id = 17, .fixture = "codebook", .name = "IQ2_XS" },
        .{ .id = 22, .fixture = "codebook", .name = "IQ2_S" },
        .{ .id = 18, .fixture = "codebook", .name = "IQ3_XXS" },
        .{ .id = 19, .fixture = "codebook", .name = "IQ1_S" },
        .{ .id = 29, .fixture = "codebook", .name = "IQ1_M" },
        .{ .id = 8, .fixture = "simple", .name = "Q8_0" },
    };
    const rounds = 5;
    // Back-to-back dispatches per command buffer keep the clock where a token
    // keeps it; an isolated short dispatch measures ramp-up, not the kernel
    // (the matvec bench's note). 16 is the floor the slowest shape needs.
    const repeats: usize = if (tokens <= 8) 64 else 16;
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(Backend.matmulPadded(tokens) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(tokens) * 17408 * 4);
    std.debug.print("{s:<8} {s:<24} {s:<11} {s:>8} {s:>9} {s:>10} {s:>8} {s:>8}  rounds (ms), {d} tokens, {d}/round\n", .{ "encoding", "shape", "tile", "MB", "best ms", "GFLOP/s", "tok/s*", "GB/s", tokens, repeats });
    inline for (.{ "k-affine", "k-signed", "iq", "simple", "ternary", "codebook", "five-bit" }) |fixture_name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ fixture_name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (encodings) |enc| {
            if (!std.mem.eql(u8, enc.fixture, fixture_name)) continue;
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
                sample_bytes = sample.bytes;
                break;
            };
            const bytes = sample_bytes orelse return error.FixtureMissing;
            for (shapes) |shape| for ([_]bool{ true, false }) |generic| {
                const region = try tiledMatrix(alloc, bytes, enc.id, shape.rows, shape.columns);
                defer alloc.free(region);
                if (randomizable(enc.id)) randomCodebookBlocks(region, enc.id);
                @memcpy(weights.host[0..region.len], region);
                const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
                b.generic_only = generic;
                const kernel: inference.metal.Kernel = if (generic) .matmul else (Backend.specializedMatmul(enc.id, 0, region.len / shape.rows, tokens) orelse .matmul);
                const geometry = Backend.matmulGeometry(kernel);
                // A chunk spanning several token tiles reads the weights once
                // per tile, as `matmul`'s profile attribution counts them.
                const token_tiles = @divCeil(tokens, geometry.tokens);
                const weight_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
                var best: f64 = std.math.inf(f64);
                var samples: [rounds]f64 = undefined;
                for (0..rounds + 2) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| try b.matmul(weights, matrix, input, shape.columns, output, shape.rows, tokens);
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i < 2) continue; // warm-up
                    samples[i - 2] = ms;
                    best = @min(best, ms);
                }
                const flops = 2.0 * @as(f64, @floatFromInt(shape.rows * shape.columns * tokens));
                const gflops = flops / (best * 1e-3) / 1e9;
                const tile = if (geometry.rows == 16) "16x8" else switch (geometry.tokens) {
                    8 => "8x8",
                    16 => "8x16",
                    32 => "32x32",
                    64 => "64x64",
                    else => "specialized",
                };
                const gbps = weight_mb * @as(f64, @floatFromInt(token_tiles)) / best;
                std.debug.print("{s:<8} {s:<24} {s:<11} {d:>8.1} {d:>9.2} {d:>10.0} {d:>8.1} {d:>8.1} ", .{ enc.name, shape.name, if (generic) "generic" else tile, weight_mb, best, gflops, gflops / 54.0, gbps });
                for (samples) |ms| std.debug.print(" {d:.1}", .{ms});
                std.debug.print("\n", .{});
            };
        }
    }
    b.generic_only = false;
    std.debug.print("* tok/s if the whole 54 GFLOP/token model ran at this rate: a ceiling, not a prediction.\n", .{});
}

/// `--matmul-bench TOKENS cohere`: Cohere Transcribe's encoder products on
/// the generic F32 tile, the encoding's F32 tile, and Q8_0's half tile.
fn cohereMatmulBench(alloc: std.mem.Allocator, tokens: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const shapes = [_][2]usize{ .{ 2304, 768 }, .{ 768, 2304 }, .{ 768, 768 }, .{ 1536, 768 }, .{ 768, 4096 }, .{ 1024, 1024 }, .{ 256, 256 } };
    const weights = try b.create(768 * 4096 * 4);
    var prng = std.Random.DefaultPrng.init(0xc0e);
    const input = try b.create(Backend.matmulPadded(tokens) * 4096 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(tokens) * 2304 * 4);
    const repeats = 64;
    for ([_]struct { id: u32, kernels: []const inference.metal.Kernel }{
        .{ .id = 8, .kernels = &.{ .matmul, .matmul_q8_0_f32, .matmul_q8_0 } },
        .{ .id = 30, .kernels = &.{ .matmul, .tts_matmul_bf16 } },
        .{ .id = 0, .kernels = &.{.matmul} },
    }) |case| for (shapes) |shape| {
        const layout = inference.encoding.layout(case.id) orelse return error.UnknownEncoding;
        const region = weights.host[0 .. shape[0] * (shape[1] / layout.elements_per_block) * layout.bytes_per_block];
        prng.random().bytes(region);
        tameScales(region, case.id);
        const matrix: inference.cpu.Matrix = .{ .rows = shape[0], .columns = shape[1], .encoding = case.id, .bytes = region };
        std.debug.print("encoding {d:>2} {d:>4}x{d:<4} {d} rows:", .{ case.id, shape[0], shape[1], tokens });
        for (case.kernels) |kernel| {
            var best = std.math.inf(f64);
            for (0..6) |_| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..repeats) |_| try b.matmulKernel(kernel, weights, matrix, input, shape[1], output, shape[0], tokens);
                try b.commit();
                best = @min(best, (b.gpuSeconds() - before) / repeats);
            }
            std.debug.print("  {s} {d:.3} ms, {d:.2} TFLOP/s", .{ @tagName(kernel), best * 1e3, 2 * @as(f64, @floatFromInt(shape[0] * shape[1] * tokens)) / best / 1e12 });
        }
        std.debug.print("\n", .{});
    };
}

/// `--matvec-rows-bench [max_rows] [head]`: the multi-row matvec against the
/// 16×8 tile on the two FFN shapes at 1..`max_rows` token rows (default 8),
/// the sweep that settles `small_batch_rows` and `usesMatvecRows`. The 248,320-row head shape is
/// added only when a second argument is given, and only for the encodings with
/// a specialized multi-row body. Each path runs in one command buffer of
/// `repeats` dispatches; reports GPU ms per dispatch and GB/s of weight bytes
/// (both paths read the weights once at this size). A measurement aid.
fn matvecRowsBench(alloc: std.mem.Allocator, max_rows: usize, with_head: bool) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const ffn_shapes = [_]Shape{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408" },
    };
    const head_shape: Shape = .{ .rows = 248320, .columns = 5120, .name = "248320x5120" };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 11, .fixture = "k-signed", .name = "Q3_K" },
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 6, .fixture = "five-bit", .name = "Q5_0" },
        .{ .id = 7, .fixture = "five-bit", .name = "Q5_1" },
        .{ .id = 142, .fixture = "ternary", .name = "PQ2_0" },
        .{ .id = 143, .fixture = "ternary", .name = "PTQ1_0" },
        .{ .id = 16, .fixture = "codebook", .name = "IQ2_XXS" },
    };
    const rounds = 3;
    const repeats: usize = 16;
    var max_bytes: usize = 0;
    for (encodings) |enc| for (ffn_shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    if (with_head) for (encodings) |enc| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        const stride = (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block;
        if (Backend.specializedMatvecRows(enc.id, 2, 0, stride, 0) == null) continue;
        max_bytes = @max(max_bytes, head_shape.rows * (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    // `matmul` validates and writes against `matmulPadded` rows, so the shared
    // activation buffers are padded even though `matvecRows` reads only `tokens`.
    const input = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(max_rows) * (if (with_head) head_shape.rows else 17408) * 4);
    std.debug.print("{s:<8} {s:<13} {s:>5} {s:>10} {s:>8} {s:>10} {s:>8} {s:>10} {s:>8}  ms/dispatch, GB/s ({d} rounds, {d}/round)\n", .{ "encoding", "shape", "rows", "16x8 ms", "16x8 GB/s", "frag ms", "frag GB/s", "rows ms", "rows GB/s", rounds, repeats });
    inline for (.{ "k-affine", "k-signed", "iq", "simple", "ternary", "codebook", "five-bit" }) |fixture_name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ fixture_name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (encodings) |enc| {
            if (!std.mem.eql(u8, enc.fixture, fixture_name)) continue;
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
                sample_bytes = sample.bytes;
                break;
            };
            const bytes = sample_bytes orelse return error.FixtureMissing;
            const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
            const head_stride = (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block;
            const specialized = Backend.specializedMatvecRows(enc.id, 2, 0, head_stride, 0) != null;
            for (ffn_shapes) |shape| try matvecRowsShape(alloc, b, enc.name, enc.id, bytes, shape, max_rows, rounds, repeats, weights, input, output);
            if (with_head and specialized) try matvecRowsShape(alloc, b, enc.name, enc.id, bytes, head_shape, max_rows, rounds, repeats, weights, input, output);
        }
    }
    std.debug.print("The multi-row path reads the weights once for all rows; the tile reads them once per 8-row token tile (one tile here).\n", .{});
}

/// `--matvec-rows-bench <max_rows> gemma|inkling`: Gemma 4's dense
/// projections (Q4_0, both files' shapes, and the 26B-A4B's F32 router) or
/// Inkling 2 Mini's Q8_0 ones (the head included) at 1..`max_rows` rows,
/// three ways: what `matmul` routes today (the fragment
/// tile), R decode matvecs, one per row, and the generic multi-row matvec.
/// GPU ms per projection and GB/s of weight bytes; minimum of three command
/// buffers of 16 after a warm-up. A measurement aid.
fn denseRowsBench(alloc: std.mem.Allocator, max_rows: usize, inkling: bool) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, encoding: u32, name: []const u8 };
    const inkling_shapes = [_]Shape{
        .{ .rows = 3072, .columns = 2304, .encoding = 8, .name = "ink 3072x2304" },
        .{ .rows = 2304, .columns = 3072, .encoding = 8, .name = "ink 2304x3072" },
        .{ .rows = 1024, .columns = 2304, .encoding = 8, .name = "ink 1024x2304" },
        .{ .rows = 384, .columns = 2304, .encoding = 8, .name = "ink 384x2304" },
        .{ .rows = 9216, .columns = 2304, .encoding = 8, .name = "ink 9216x2304" },
        .{ .rows = 201024, .columns = 2304, .encoding = 8, .name = "ink head" },
    };
    const gemma_shapes = [_]Shape{
        .{ .rows = 2112, .columns = 2816, .encoding = 2, .name = "26b 2112x2816" },
        .{ .rows = 2816, .columns = 2112, .encoding = 2, .name = "26b 2816x2112" },
        .{ .rows = 4096, .columns = 2816, .encoding = 2, .name = "26b 4096x2816" },
        .{ .rows = 2816, .columns = 4096, .encoding = 2, .name = "26b 2816x4096" },
        .{ .rows = 2048, .columns = 2816, .encoding = 2, .name = "26b 2048x2816" },
        .{ .rows = 8192, .columns = 2816, .encoding = 2, .name = "26b 8192x2816" },
        .{ .rows = 2816, .columns = 8192, .encoding = 2, .name = "26b 2816x8192" },
        .{ .rows = 128, .columns = 2816, .encoding = 0, .name = "26b router F32" },
        .{ .rows = 10240, .columns = 2560, .encoding = 2, .name = "e4b 10240x2560" },
        .{ .rows = 2560, .columns = 10240, .encoding = 2, .name = "e4b 2560x10240" },
        .{ .rows = 2048, .columns = 2560, .encoding = 2, .name = "e4b 2048x2560" },
        .{ .rows = 2560, .columns = 2048, .encoding = 2, .name = "e4b 2560x2048" },
    };
    const shapes: []const Shape = if (inkling) &inkling_shapes else &gemma_shapes;
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    const quant_encoding: u32 = if (inkling) 8 else 2;
    var quant_sample: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == quant_encoding) {
        quant_sample = sample.bytes;
        break;
    };
    const sample = quant_sample orelse return error.FixtureMissing;
    var max_bytes: usize = 0;
    var max_dim: usize = 0;
    for (shapes) |shape| {
        const bytes = if (shape.encoding == 0) shape.rows * shape.columns * 4 else blk: {
            const layout = inference.encoding.layout(shape.encoding) orelse return error.UnknownEncoding;
            break :blk shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block;
        };
        max_bytes = @max(max_bytes, bytes);
        max_dim = @max(max_dim, shape.rows, shape.columns);
    }
    var prng = std.Random.DefaultPrng.init(0x6e3a);
    const random = prng.random();
    const weights = try b.create(max_bytes);
    const input = try b.create(Backend.matmulPadded(max_rows) * max_dim * 4);
    for (input.floats()) |*x| x.* = random.float(f32) * 2 - 1;
    const output = try b.create(Backend.matmulPadded(max_rows) * max_dim * 4);
    const rounds = 3;
    const repeats: usize = 16;
    std.debug.print("{s:<16} {s:>4} {s:>9} {s:>8} {s:>9} {s:>8} {s:>9} {s:>8}  ms per projection, GB/s of weights ({d} rounds of {d})\n", .{ "shape", "rows", "matmul ms", "GB/s", "R mv ms", "GB/s", "rows ms", "GB/s", rounds, repeats });
    for (shapes) |shape| {
        const region = if (shape.encoding == 0) blk: {
            const raw = try alloc.alloc(u8, shape.rows * shape.columns * 4);
            for (std.mem.bytesAsSlice(f32, raw)) |*v| v.* = (random.float(f32) * 2 - 1) * 0.05;
            break :blk raw;
        } else try tiledMatrix(alloc, sample, shape.encoding, shape.rows, shape.columns);
        defer alloc.free(region);
        @memcpy(weights.host[0..region.len], region);
        const w = weights.slice(0, region.len);
        const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = shape.encoding, .bytes = region };
        const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
        for (1..max_rows + 1) |tokens| {
            var best: [3]f64 = @splat(std.math.nan(f64));
            for (0..3) |path| {
                if (path == 2 and tokens < 2) continue;
                for (0..rounds + 1) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| switch (path) {
                        0 => try b.matmul(w, matrix, input, shape.columns, output, shape.rows, tokens),
                        1 => for (0..tokens) |t| try b.matvec(w, matrix, input.slice(t * shape.columns * 4, shape.columns * 4), output.slice(t * shape.rows * 4, shape.rows * 4)),
                        else => try b.matvecRows(w, matrix, input, shape.columns, output, shape.rows, tokens),
                    };
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i == 0) continue;
                    best[path] = if (i == 1) ms else @min(best[path], ms);
                }
            }
            std.debug.print("{s:<16} {d:>4}", .{ shape.name, tokens });
            for (best) |ms| {
                if (std.math.isNan(ms)) std.debug.print(" {s:>9} {s:>8}", .{ "—", "—" }) else std.debug.print(" {d:>9.3} {d:>8.1}", .{ ms, mb / ms });
            }
            std.debug.print("\n", .{});
        }
    }
}

/// The DSpark drafter's two kernels against `dspark.mixTaps` and
/// `dspark.markovStep` on random rows, with the bias the op adds.
fn checkDspark(alloc: std.mem.Allocator) !void {
    const dspark = inference.models.dspark;
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    var prng = std.Random.DefaultPrng.init(0xd5a7);
    const random = prng.random();
    const width = 96;
    const rows = 5;
    const stride = dspark.taps * width + 8;
    const input = try b.create(rows * stride * 4);
    const mix = try b.create(dspark.taps * 4);
    const output = try b.create(rows * width * 4);
    for (input.floats()) |*v| v.* = random.float(f32) * 4 - 2;
    for (mix.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    try b.begin();
    try b.dsparkMix(input, mix, output, rows, width, dspark.taps, stride, width);
    try b.commit();
    var worst: check_stats.Worst = .{};
    var expected: [width]f32 = undefined;
    for (0..rows) |r| {
        var features: [dspark.taps * width]f32 = undefined;
        @memcpy(&features, input.floats()[r * stride ..][0 .. dspark.taps * width]);
        dspark.mixTaps(&features, mix.floats()[0..dspark.taps], &expected);
        for (output.floats()[r * width ..][0..width], expected) |got, want| worst.observe(@abs(got - want));
    }
    const rank = dspark.markov_rank;
    const joint = try b.create(dspark.joint_output * 4);
    const bias = try b.create(dspark.joint_output * 4);
    const state = try b.create(rank * 4);
    const markov = try b.create(rank * 4);
    for (joint.floats()) |*v| v.* = random.float(f32) * 12 - 6;
    for (bias.floats()) |*v| v.* = random.float(f32) - 0.5;
    for (state.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    var want_state: [rank]f32 = undefined;
    @memcpy(&want_state, state.floats()[0..rank]);
    var want_markov: [rank]f32 = undefined;
    var biased: [dspark.joint_output]f32 = undefined;
    for (&biased, joint.floats()[0..dspark.joint_output], bias.floats()[0..dspark.joint_output]) |*o, j, x| o.* = j + x;
    dspark.markovStep(&biased, &want_state, &want_markov);
    try b.begin();
    try b.dsparkMarkov(joint, bias, state, markov, rank);
    try b.commit();
    if (inject_nan) markov.floats()[3] = std.math.nan(f32);
    for (state.floats()[0..rank], want_state) |got, want| worst.observe(@abs(got - want));
    for (markov.floats()[0..rank], want_markov) |got, want| worst.observe(@abs(got - want));
    if (!worst.within(1e-5)) {
        std.debug.print("dspark_mix / dspark_markov: max abs {e} (bound 1e-5)\n", .{worst.shown()});
        return error.MetalMismatch;
    }
    std.debug.print("DSpark tap mix and Markov step vs CPU: max abs {e:.3} (bound 1e-5)\n", .{worst.shown()});
}

/// DFlash2's convolution kernel against `dflash2.convolve` on random rows,
/// both halves, every block length.
fn checkDflashConv(alloc: std.mem.Allocator) !void {
    const dflash2 = inference.models.dflash2;
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    var prng = std.Random.DefaultPrng.init(0xdf1a5);
    const random = prng.random();
    const width = dflash2.embedding;
    const rows = dflash2.block_size;
    const base = try b.create(4 * width * 4);
    const taps = try b.create(rows * dflash2.conv_projection * 4);
    const input = try b.create(rows * width * 4);
    const output = try b.create(rows * width * 4);
    for (base.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    for (taps.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    for (input.floats()) |*v| v.* = random.float(f32) * 4 - 2;
    const expected = try alloc.alloc(f32, rows * width);
    defer alloc.free(expected);
    var worst: check_stats.Worst = .{};
    for (1..rows + 1) |count| for (0..2) |half| {
        dflash2.convolve(half, base.floats()[0 .. 4 * width], taps.floats(), input.floats(), expected, count);
        try b.begin();
        try b.dflashConv(base, taps, input, output, count, width, half, dflash2.conv_group, dflash2.conv_projection);
        try b.commit();
        if (inject_nan and count == rows and half == 1) output.floats()[width / 2] = std.math.nan(f32);
        for (output.floats()[0 .. count * width], expected[0 .. count * width]) |got, want| worst.observe(@abs(got - want));
    };
    if (!worst.within(1e-5)) {
        std.debug.print("dflash_conv: max abs {e} (bound 1e-5)\n", .{worst.shown()});
        return error.MetalMismatch;
    }
    std.debug.print("DFlash2 convolution vs CPU on 1-8 rows, both halves: max abs {e:.3} (bound 1e-5)\n", .{worst.shown()});

    // Q8_0's fragment tile (the drafter calls it by name) against the CPU
    // matvec of each token row, 1-24 tokens; weights are rounded to half in
    // the tile, so the bound is relative to the products' mass.
    const rows_q8: usize = 40;
    const columns: usize = 1024;
    const stride = columns / 32 * 34;
    const bytes = try alloc.alloc(u8, rows_q8 * stride);
    defer alloc.free(bytes);
    for (0..rows_q8 * columns / 32) |block| {
        const at = bytes[block * 34 ..][0..34];
        std.mem.writeInt(u16, at[0..2], @bitCast(@as(f16, @floatCast(random.float(f32) * 0.02 + 0.001))), .little);
        for (at[2..]) |*q| q.* = random.int(u8);
    }
    const weights_q8 = try b.create(bytes.len);
    @memcpy(weights_q8.host[0..bytes.len], bytes);
    const matrix: inference.cpu.Matrix = .{ .rows = rows_q8, .columns = columns, .encoding = 8, .bytes = bytes };
    const tokens_max = 24;
    const x = try b.create(Backend.matmulPadded(tokens_max) * columns * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const y = try b.create(Backend.matmulPadded(tokens_max) * rows_q8 * 4);
    const want = try alloc.alloc(f32, rows_q8);
    defer alloc.free(want);
    const row_scratch = try alloc.alloc(f32, inference.cpu.matvecScratch(columns));
    defer alloc.free(row_scratch);
    const decoded = try alloc.alloc(f32, columns);
    defer alloc.free(decoded);
    var worst_q8: check_stats.Worst = .{};
    for (1..tokens_max + 1) |tokens| {
        try b.begin();
        try b.matmulKernel(.matmul_q8_0_f2, weights_q8, matrix, x, columns, y, rows_q8, tokens);
        try b.commit();
        for (0..tokens) |t| {
            const xt = x.floats()[t * columns ..][0..columns];
            for (0..rows_q8) |r| {
                try inference.quant.row(8, bytes[r * stride ..][0..stride], decoded);
                var sum: f64 = 0;
                var mass: f64 = 0;
                for (decoded, xt) |w, v| {
                    sum += @as(f64, w) * v;
                    mass += @abs(@as(f64, w) * v);
                }
                worst_q8.observe(@abs(y.floats()[t * rows_q8 + r] - sum) / (mass + 1e-6));
            }
        }
    }
    if (!worst_q8.within(2e-4)) return error.MetalMismatch;
    std.debug.print("Q8_0 fragment tile vs CPU on 1-24 tokens: worst |difference| / mass {e:.3} (bound 2e-4, half weights)\n", .{worst_q8.shown()});
}

/// The `simdgroup_matrix` lane layout the register-fragment tiles assume:
/// lane l holds (row, col) and (row, col + 1), row = (l/4 & 4) + (l/2 % 4),
/// col = 2·((l/4 & 2) + l % 2).
fn checkFragmentLayout(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const out = try b.create(64 * 4);
    for (out.floats()) |*v| v.* = std.math.nan(f32);
    try b.begin();
    try b.fragmentLayout(out);
    try b.commit();
    for (0..32) |lane| {
        const row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const col = (((lane >> 2) & 2) + (lane & 1)) * 2;
        for (0..2) |i| {
            const got = out.floats()[8 * row + col + i];
            if (got != @as(f32, @floatFromInt(2 * lane + i))) {
                std.debug.print("fragment layout: lane {d} element {d} expected at ({d}, {d}), found {d}\n", .{ lane, i, row, col + i, got });
                return error.MetalMismatch;
            }
        }
    }
    std.debug.print("simdgroup_matrix lane layout: as the fragment tiles assume\n", .{});
}

/// `--matvec-rows-bench <max_rows> frag`: the register-fragment tiles
/// against the 16×8 tile on the two FFN shapes at 1..`max_rows` token rows,
/// GPU ms per dispatch and GB/s of weight bytes (minimum of three command
/// buffers of 16 dispatches after a warm-up). A measurement aid.
fn fragBench(alloc: std.mem.Allocator, max_rows: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Kernel = inference.metal.Kernel;
    const shapes = [_]struct { rows: usize, columns: usize, name: []const u8 }{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408" },
    };
    const cases = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 11, .fixture = "k-signed", .name = "Q3_K" },
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 6, .fixture = "five-bit", .name = "Q5_0" },
        .{ .id = 7, .fixture = "five-bit", .name = "Q5_1" },
        .{ .id = 142, .fixture = "ternary", .name = "PQ2_0" },
        .{ .id = 143, .fixture = "ternary", .name = "PTQ1_0" },
        .{ .id = 20, .fixture = "simple", .name = "IQ4_NL" },
    };
    const weights = try b.create(17408 * 5120);
    const input = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (cases) |case| {
        const json = if (std.mem.eql(u8, case.fixture, "k-affine")) @embedFile("src/quant/fixtures/k-affine.json") else if (std.mem.eql(u8, case.fixture, "k-signed")) @embedFile("src/quant/fixtures/k-signed.json") else if (std.mem.eql(u8, case.fixture, "iq")) @embedFile("src/quant/fixtures/iq.json") else if (std.mem.eql(u8, case.fixture, "simple")) @embedFile("src/quant/fixtures/simple.json") else @embedFile("src/quant/fixtures/ternary.json");
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, json, .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        const frag = Backend.specializedMatmulFrag(case.id, 0, 0, 1) orelse return error.UnknownEncoding;
        const kernels: []const Kernel = &.{frag};
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == case.id) {
            sample_bytes = sample.bytes;
            break;
        };
        for (shapes) |shape| {
            const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, case.id, shape.rows, shape.columns);
            defer alloc.free(region);
            @memcpy(weights.host[0..region.len], region);
            const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = case.id, .bytes = region };
            const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
            for (1..max_rows + 1) |tokens| {
                std.debug.print("{s:<7} {s:<11} {d:>2}", .{ case.name, shape.name, tokens });
                for (0..kernels.len + 1) |v| {
                    var best: f64 = std.math.inf(f64);
                    const label = if (v == 0) "tile" else @tagName(kernels[v - 1])["matmul_".len..];
                    for (0..4) |round| {
                        if (round == 0) {
                            var name: [96]u8 = undefined;
                            try captureCase(b, try std.fmt.bufPrint(&name, "frag-{s}-{s}-t{d}-{s}", .{ case.name, shape.name, tokens, label }));
                        }
                        const before = b.gpuSeconds();
                        try b.begin();
                        for (0..16) |_| if (v == 0)
                            try b.matmulTile(weights, matrix, input, shape.columns, output, shape.rows, tokens)
                        else
                            try b.matmulKernel(kernels[v - 1], weights, matrix, input, shape.columns, output, shape.rows, tokens);
                        try b.commit();
                        if (round > 0) best = @min(best, (b.gpuSeconds() - before) * 1e3 / 16);
                    }
                    std.debug.print("  {s} {d:.3} ms {d:.1}", .{ label, best, mb / best });
                }
                std.debug.print("\n", .{});
            }
        }
    }
}

fn captureRows(b: *Backend, path: []const u8, encoding: []const u8, shape: []const u8, tokens: usize) !void {
    var label: [96]u8 = undefined;
    try captureCase(b, try std.fmt.bufPrint(&label, "rows-{s}-{s}-t{d}-{s}", .{ encoding, shape, tokens, path }));
}

fn matvecRowsShape(alloc: std.mem.Allocator, b: *Backend, name: []const u8, encoding: u32, bytes: []const u8, shape: anytype, max_rows: usize, rounds: usize, repeats: usize, weights: Buffer, input: Buffer, output: Buffer) !void {
    const region = try tiledMatrix(alloc, bytes, encoding, shape.rows, shape.columns);
    defer alloc.free(region);
    @memcpy(weights.host[0..region.len], region);
    const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = encoding, .bytes = region };
    const bytes_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
    for (1..max_rows + 1) |tokens| {
        var tile_ms: f64 = std.math.inf(f64);
        for (0..rounds + 1) |i| {
            if (i == 0) try captureRows(b, "tile", name, shape.name, tokens);
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matmulTile(weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            tile_ms = @min(tile_ms, ms);
        }
        // The fragment tile, what `matmul` runs for a 4–8-row verify batch.
        var frag_ms: f64 = std.math.nan(f64);
        if (Backend.specializedMatmulFrag(encoding, weights.offset, region.len / shape.rows, tokens)) |kernel| for (0..rounds + 1) |i| {
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matmulKernel(kernel, weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            frag_ms = if (i == 1) ms else @min(frag_ms, ms);
        };
        var rows_ms: f64 = std.math.nan(f64);
        if (tokens >= 2) for (0..rounds + 1) |i| {
            if (i == 0) try captureRows(b, "rows", name, shape.name, tokens);
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matvecRows(weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            rows_ms = if (i == 1) ms else @min(rows_ms, ms);
        };
        std.debug.print("{s:<8} {s:<13} {d:>5} {d:>10.2} {d:>8.1} ", .{ name, shape.name, tokens, tile_ms, bytes_mb / tile_ms });
        if (std.math.isNan(frag_ms)) std.debug.print("{s:>10} {s:>8} ", .{ "—", "—" }) else std.debug.print("{d:>10.2} {d:>8.1} ", .{ frag_ms, bytes_mb / frag_ms });
        if (tokens >= 2) std.debug.print("{d:>10.2} {d:>8.1}\n", .{ rows_ms, bytes_mb / rows_ms }) else std.debug.print("{s:>10} {s:>8}\n", .{ "—", "—" });
    }
}

/// `--attention-bench`: GPU time per dispatch of the causal chunk attention
/// on the model geometry (24 query heads, 4 KV heads, 256-wide), the
/// row-split body against the register-reuse body, F16 and F32
/// caches. One command buffer issues `repeats` dispatches at 4K..32K visible
/// rows (the model's chunk of 256 queries) and at the verify-shaped counts;
/// three measured rounds after two warm-ups; reports GPU ms per dispatch,
/// TFLOP/s of the 8×8 matrix work (each query row's own causal prefix, both
/// products) and the logical cache bandwidth the math implies (every query
/// head reads its KV head's K and V; the reuse body issues a quarter of the
/// V loads for the same logical bytes). The verify body (`attentionVerify`,
/// F32 queries) runs at counts up to its limit. A measurement aid, not the
/// record.
/// `--attention-bench gemma [<label substring>]`: the attention dispatches
/// of Gemma 4's shapes on random-normal data, one case at a time, each
/// alone in its command buffers: the global and sliding prefill chunk on
/// both bodies, the few-row verify and the one-row decode at depth, and the
/// attribution shapes (value width, KV heads). Reports GPU ms per dispatch,
/// useful TFLOP/s (each pair once, `2·(key + value width)`), executed
/// TFLOP/s (the score product again per 256 value columns), and logical
/// GB/s (every query head reads its KV head's rows). A measurement aid,
/// not the record.
fn gemmaAttentionBench(alloc: std.mem.Allocator, filter: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0; // `split` must stay on the row-split body
    const Precision = inference.session.Precision;
    const Body = enum { split, reuse, verify, decode };
    const Case = struct { label: []const u8, qh: usize, kvh: usize, kw: usize, vw: usize, window: usize = 0, visible: usize, count: usize, body: Body, precision: Precision };
    var cases: std.ArrayList(Case) = .empty;
    defer cases.deinit(alloc);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Geometry = struct { name: []const u8, qh: usize, kvh: usize, kw: usize, vw: usize, window: usize = 0, count: usize };
    const chunk_geometries = [_]Geometry{
        .{ .name = "26b-global", .qh = 16, .kvh = 2, .kw = 512, .vw = 512, .count = 512 },
        .{ .name = "e4b-global", .qh = 8, .kvh = 2, .kw = 512, .vw = 512, .count = 256 },
        .{ .name = "26b-sliding", .qh = 16, .kvh = 8, .kw = 256, .vw = 256, .window = 1024, .count = 512 },
    };
    const add = struct {
        fn one(list: *std.ArrayList(Case), gpa: std.mem.Allocator, a: std.mem.Allocator, g: Geometry, visible: usize, count: usize, body: Body, precision: Precision) !void {
            const label = try std.fmt.allocPrint(a, "{s}-v{d}-c{d}-{s}-{s}", .{ g.name, visible, count, @tagName(body), @tagName(precision) });
            try list.append(gpa, .{ .label = label, .qh = g.qh, .kvh = g.kvh, .kw = g.kw, .vw = g.vw, .window = g.window, .visible = visible, .count = count, .body = body, .precision = precision });
        }
    }.one;
    // The prefill chunk on its model's shapes.
    for (chunk_geometries) |g| for ([_]usize{ 4096, 16384, 32768 }) |visible| for ([_]Body{ .split, .reuse }) |body| for ([_]Precision{ .f16, .f32 }) |precision| {
        try add(&cases, alloc, arena, g, visible, g.count, body, precision);
    };
    // An agent step's increment on the global shape.
    for ([_]usize{ 32, 128 }) |count| for ([_]Body{ .split, .reuse }) |body| try add(&cases, alloc, arena, chunk_geometries[0], 32768, count, body, .f16);
    // The few-row batch and the one-row decode at depth.
    for ([_]usize{ 16384, 32768 }) |visible| for ([_]usize{ 1, 2, 5, 8, 16 }) |count| for ([_]Precision{ .f16, .q8_0 }) |precision| {
        try add(&cases, alloc, arena, chunk_geometries[0], visible, count, .verify, precision);
    };
    for ([_]usize{ 16384, 32768, 65536 }) |visible| for ([_]Precision{ .f16, .q8_0 }) |precision| try add(&cases, alloc, arena, chunk_geometries[0], visible, 1, .decode, precision);
    // Attribution: (a) value width against the score product; (b) the reuse
    // body by count; (c) eight times the distinct cache bytes, same math.
    for ([_]usize{ 16384, 32768 }) |visible| {
        for ([_]Geometry{
            .{ .name = "attr-k512-v256", .qh = 16, .kvh = 2, .kw = 512, .vw = 256, .count = 512 },
            .{ .name = "attr-k256-v256", .qh = 16, .kvh = 2, .kw = 256, .vw = 256, .count = 512 },
            .{ .name = "attr-kv16", .qh = 16, .kvh = 16, .kw = 512, .vw = 512, .count = 512 },
        }) |g| try add(&cases, alloc, arena, g, visible, 512, .split, .f16);
        for ([_]usize{ 32, 64, 128 }) |count| try add(&cases, alloc, arena, chunk_geometries[0], visible, count, .reuse, .f16);
    }
    // One dispatch per command buffer, small enough to capture whole.
    try add(&cases, alloc, arena, .{ .name = "capture-26b-global", .qh = 16, .kvh = 2, .kw = 512, .vw = 512, .count = 64 }, 4096, 64, .split, .f16);

    var prng = std.Random.DefaultPrng.init(0x64a7);
    const random = prng.random();
    std.debug.print("{s:<40} {s:>9} {s:>8} {s:>8} {s:>8} {s:>5}\n", .{ "case", "ms", "useful", "executed", "GB/s", "reps" });
    for (cases.items) |c| {
        if (filter) |f| {
            if (std.mem.eql(u8, f, "list")) {
                std.debug.print("{s}\n", .{c.label});
                continue;
            }
            if (std.mem.indexOf(u8, c.label, f) == null) continue;
        }
        const rows = c.visible * c.kvh;
        const kv_elems = rows * @max(c.kw, c.vw);
        // Random normals: keys 0.3, values 0.5, queries 0.3, as the checks.
        const k32 = try b.create(kv_elems * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(kv_elems * 4);
        defer b.release(v32) catch {};
        for (k32.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        for (v32.floats()) |*x| x.* = 0.5 * random.floatNorm(f32);
        const keys, const values = switch (c.precision) {
            .f32 => .{ k32, v32 },
            .f16 => .{ try b.create(kv_elems * 2), try b.create(kv_elems * 2) },
            .q8_0 => .{ try b.create(kv_elems / 32 * 34), try b.create(kv_elems / 32 * 34) },
        };
        defer if (c.precision != .f32) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        if (c.precision != .f32) {
            try b.begin();
            const pairs = [_]Backend.Pack{ .{ .dst = keys, .src = k32, .count = kv_elems }, .{ .dst = values, .src = v32, .count = kv_elems } };
            if (c.precision == .f16) try b.packHalf(&pairs) else try b.packQ8(&pairs);
            try b.commit();
        }
        const q_stride = c.qh * c.kw;
        const out_stride = c.qh * c.vw;
        const q_rows = Backend.attentionChunkRows(c.count);
        const q32 = try b.create(q_rows * q_stride * 4);
        defer b.release(q32) catch {};
        for (q32.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        const q16 = try b.create(q_rows * q_stride * 2);
        defer b.release(q16) catch {};
        try b.begin();
        try b.packHalf(&.{.{ .dst = q16, .src = q32, .count = q_rows * q_stride }});
        try b.commit();
        const out = try b.create(q_rows * out_stride * 4);
        defer b.release(out) catch {};
        const partials = try b.create(@max(Backend.attentionVerifyPartials(@min(c.count, Backend.verify_max_rows), c.qh, c.vw), Backend.attentionDecodePartials(c.qh, c.vw)) * 4);
        defer b.release(partials) catch {};

        const position = c.visible - c.count;
        var pairs: usize = 0;
        for (0..c.count) |t| pairs += if (c.window > 0) @min(position + t + 1, c.window) else position + t + 1;
        const splits = (c.vw + 255) / 256;
        const useful = 2.0 * @as(f64, @floatFromInt(c.qh * pairs * (c.kw + c.vw)));
        const executed = switch (c.body) {
            .split, .reuse => 2.0 * @as(f64, @floatFromInt(c.qh * pairs * (c.kw * splits + c.vw))),
            .verify, .decode => useful,
        };
        const bytes = @as(f64, @floatFromInt(c.qh * pairs)) * @as(f64, @floatFromInt(c.precision.bytes(c.kw + c.vw)));
        const capture = std.mem.startsWith(u8, c.label, "capture");
        const repeats: usize = if (capture) 1 else @max(1, @as(usize, @intFromFloat(@ceil(2e10 / executed))));
        const query = if (c.precision == .f16 and (c.body == .split or c.body == .reuse)) q16 else q32;
        const shape: Backend.AttentionChunkShape = .{ .query_heads = c.qh, .kv_heads = c.kvh, .key_width = c.kw, .value_width = c.vw, .position = position, .count = c.count, .q_stride = q_stride, .out_stride = out_stride, .scale = 1.0, .precision = c.precision, .window = c.window };
        var best: f64 = std.math.inf(f64);
        for (0..5) |round| {
            if (round == 1) try captureCase(b, c.label);
            const before = b.gpuSeconds();
            try b.begin();
            var refused = false;
            for (0..repeats) |_| {
                const result = switch (c.body) {
                    .split => b.attentionChunk(keys, values, query, out, shape),
                    .reuse => b.attentionChunkReuse(keys, values, query, out, shape),
                    .verify => b.attentionVerify(keys, values, query, partials, out, shape),
                    .decode => b.attentionDecode(keys, values, query, partials, out, .{ .query_heads = c.qh, .kv_heads = c.kvh, .key_width = c.kw, .value_width = c.vw, .visible = c.visible, .scale = 1.0, .precision = c.precision }),
                };
                result catch |err| switch (err) {
                    error.InvalidShape => {
                        refused = true;
                        break;
                    },
                    else => return err,
                };
            }
            try b.commit();
            if (refused) {
                std.debug.print("{s:<40} refused by the shape check (the build's context ceiling?)\n", .{c.label});
                break;
            }
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (round >= 2) best = @min(best, ms);
        }
        if (best == std.math.inf(f64)) continue;
        const s = best * 1e-3;
        std.debug.print("{s:<40} {d:>9.3} {d:>8.2} {d:>8.2} {d:>8.1} {d:>5}\n", .{ c.label, best, useful / s / 1e12, executed / s / 1e12, bytes / s / 1e9, repeats });
    }
}

/// `--attention-bench materialized`: the three-dispatch materialized body
/// (`attentionSegmentsGrouped`) as the causal chunk of Gemma 4 26B-A4B's
/// global layer (16 / 2 / 512, F32): row r sees keys `[0, r]`, tiles for
/// the chunk's last rows only, beside the row-split body on the same data.
/// Each dispatch's GPU time comes from the profile. A measurement aid.
fn materializedAttentionBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0;
    var diagnostic: [512]u8 = @splat(0);
    try b.enableProfiling(4096, &diagnostic);
    const qh = 16;
    const kvh = 2;
    const width = 512;
    const q_stride = qh * width;
    const kv_stride = kvh * width;
    var prng = std.Random.DefaultPrng.init(0x64a8);
    const random = prng.random();
    std.debug.print("{s:<30} {s:>9} {s:>9} {s:>9} {s:>9} {s:>11} {s:>8}\n", .{ "case", "scores", "stats", "values", "total ms", "row-split", "strip MB" });
    for ([_]usize{ 4096, 16384, 32768 }) |visible| for ([_]usize{ 5, 16, 512 }) |count| {
        const keys = try b.create(visible * kv_stride * 4);
        defer b.release(keys) catch {};
        const values = try b.create(visible * kv_stride * 4);
        defer b.release(values) catch {};
        // Eight rows of slack: the row-split body's chunk view of the last
        // rows reaches past `visible` when the count is not a multiple of 8.
        const queries = try b.create((Backend.attentionChunkRows(visible) + 8) * q_stride * 4);
        defer b.release(queries) catch {};
        for (keys.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        for (values.floats()) |*x| x.* = 0.5 * random.floatNorm(f32);
        for (queries.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        const out = try b.create(Backend.attentionChunkRows(visible) * q_stride * 4);
        defer b.release(out) catch {};
        const bounds = try b.create(visible * 8);
        defer b.release(bounds) catch {};
        const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * visible];
        for (0..visible) |r| {
            pairs[2 * r] = 0;
            pairs[2 * r + 1] = @intCast(r + 1);
        }
        // Tiles start on a multiple of 8: a count of 5 computes 8 rows.
        const first = (visible - count) / 8 * 8;
        const tile_rows = std.mem.alignForward(usize, visible - first, 8);
        const tiles = try b.create(tile_rows / 8 * @sizeOf(Backend.AttentionTile));
        defer b.release(tiles) catch {};
        const list: []Backend.AttentionTile = @as([*]Backend.AttentionTile, @ptrCast(@alignCast(tiles.host)))[0 .. tile_rows / 8];
        var tile_count: usize = 0;
        try Backend.attentionTiles(pairs, visible, null, first, tile_rows, list, &tile_count);
        var strip_floats: usize = 0;
        for (list[0..tile_count]) |t| strip_floats += @as(usize, t.rows) * t.span;
        const capacity = qh * strip_floats + qh * strip_floats / 16; // the strips and their row statistics
        var chunks: [8]Backend.AttentionChunk = undefined;
        const chunk_count = try Backend.chunkTiles(list[0..tile_count], qh, capacity, &chunks);
        const strips = try b.create(capacity * 4);
        defer b.release(strips) catch {};
        const shape: Backend.AttentionSegmentsGroupedShape = .{ .query_heads = qh, .kv_heads = kvh, .width = width, .rows = visible, .q_stride = q_stride, .kv_stride = kv_stride, .out_stride = q_stride, .scale = 1 };
        var best: [3]f64 = @splat(std.math.inf(f64));
        for (0..4) |round| {
            b.profile.?.totals.clearRetainingCapacity();
            try b.begin();
            for (chunks[0..chunk_count]) |chunk| try b.attentionSegmentsGrouped(queries, keys, values, out, bounds, tiles.slice(chunk.first * @sizeOf(Backend.AttentionTile), chunk.count * @sizeOf(Backend.AttentionTile)), chunk, strips, shape);
            try b.commit();
            if (round == 0) continue;
            for ([_]inference.metal.Kernel{ .segments_scores, .segments_stats, .segments_values }, 0..) |kernel, i| {
                const total = b.profile.?.totals.get(.{ .kernel = kernel, .encoding = null, .rows = 0, .columns = 0 }) orelse continue;
                best[i] = @min(best[i], total.seconds * 1e3);
            }
        }
        // The row-split body on the same cache and the same rows.
        const position = visible - count;
        const chunk_queries = queries.slice(position * q_stride * 4, Backend.attentionChunkRows(count) * q_stride * 4);
        const chunk_out = out.slice(0, Backend.attentionChunkRows(count) * q_stride * 4);
        var split_best: f64 = std.math.inf(f64);
        for (0..4) |round| {
            const before = b.gpuSeconds();
            try b.begin();
            try b.attentionChunk(keys, values, chunk_queries, chunk_out, .{ .query_heads = qh, .kv_heads = kvh, .key_width = width, .value_width = width, .position = position, .count = count, .q_stride = q_stride, .out_stride = q_stride, .scale = 1 });
            try b.commit();
            if (round > 0) split_best = @min(split_best, (b.gpuSeconds() - before) * 1e3);
        }
        var label: [32]u8 = undefined;
        std.debug.print("{s:<30} {d:>9.3} {d:>9.3} {d:>9.3} {d:>9.3} {d:>11.3} {d:>8.1}\n", .{ try std.fmt.bufPrint(&label, "v{d}-c{d}", .{ visible, count }), best[0], best[1], best[2], best[0] + best[1] + best[2], split_best, @as(f64, @floatFromInt(strip_floats * qh * 4)) / 1e6 });
    };
}

/// `--decode-bench`: GPU time of one `attentionDecode` (Saluki's layer:
/// 24 query heads over 4 KV heads of 256) per cache precision and depth,
/// and the cache bytes it reads per second.
fn decodeBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const rows = 32640;
    const n = rows * 1024;
    const k32 = try b.create(n * 4);
    const v32 = try b.create(n * 4);
    for (k32.floats(), 0..) |*k, i| k.* = @as(f32, @floatFromInt(i % 17)) / 17 - 0.5;
    for (v32.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const k16 = try b.create(n * 2);
    const v16 = try b.create(n * 2);
    const k8 = try b.create(n / 32 * 34);
    const v8 = try b.create(n / 32 * 34);
    try b.begin();
    try b.packHalf(&.{ .{ .dst = k16, .src = k32, .count = n }, .{ .dst = v16, .src = v32, .count = n } });
    try b.packQ8(&.{ .{ .dst = k8, .src = k32, .count = n }, .{ .dst = v8, .src = v32, .count = n } });
    try b.commit();
    const queries = try b.create(24 * 256 * 4);
    for (queries.floats(), 0..) |*q, i| q.* = @as(f32, @floatFromInt(i % 11)) / 11 - 0.5;
    const partials = try b.create(Backend.attentionDecodePartials(24, 256) * 4);
    const out = try b.create(24 * 256 * 4);
    std.debug.print("{s:>8} {s:>5} {s:>9} {s:>8}\n", .{ "visible", "prec", "best ms", "GB/s" });
    for ([_]usize{ 4096, 16384, 32640 }) |visible| {
        for ([_]inference.session.Precision{ .f32, .f16, .q8_0 }) |precision| {
            const keys = switch (precision) {
                .f32 => k32,
                .f16 => k16,
                .q8_0 => k8,
            };
            const values = switch (precision) {
                .f32 => v32,
                .f16 => v16,
                .q8_0 => v8,
            };
            const repeats = 16;
            var best: f64 = std.math.inf(f64);
            for (0..5) |round| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..repeats) |_| try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = visible, .scale = 1.0 / 16.0, .precision = precision });
                try b.commit();
                const ms = (b.gpuSeconds() - before) * 1e3 / repeats;
                if (round > 0) best = @min(best, ms);
            }
            const bytes: f64 = @floatFromInt(visible * precision.bytes(2048));
            std.debug.print("{d:>8} {s:>5} {d:>9.3} {d:>8.1}\n", .{ visible, @tagName(precision), best, bytes / (best / 1e3) / 1e9 });
        }
    }
}

fn attentionBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0; // the row-split body must not route to the reuse body
    const qh = 24;
    const kvh = 4;
    const width = 256;
    const q_stride = qh * width;
    const max_rows = 32512 + 256; // the sweep's largest visible prefix
    const Case = struct { visible: usize, count: usize };
    const cases = [_]Case{
        .{ .visible = 512, .count = 256 },
        .{ .visible = 4096, .count = 256 },
        .{ .visible = 8192, .count = 256 },
        .{ .visible = 16384, .count = 256 },
        .{ .visible = 32512, .count = 256 },
        .{ .visible = 512, .count = 64 },
        .{ .visible = 4096, .count = 64 },
        .{ .visible = 16384, .count = 64 },
        .{ .visible = 512, .count = 8 },
        .{ .visible = 2048, .count = 8 },
        .{ .visible = 4096, .count = 8 },
        .{ .visible = 16384, .count = 8 },
        .{ .visible = 16384, .count = 1 },
        .{ .visible = 4096, .count = 4 },
        .{ .visible = 16384, .count = 4 },
        .{ .visible = 32640, .count = 4 },
        .{ .visible = 32640, .count = 8 },
    };
    const key_f32 = try b.create(max_rows * kvh * width * 4);
    const value_f32 = try b.create(max_rows * kvh * width * 4);
    const query_f32 = try b.create(256 * q_stride * 4);
    for (key_f32.floats(), 0..) |*k, i| k.* = @as(f32, @floatFromInt(i % 17)) / 17 - 0.5;
    for (value_f32.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    for (query_f32.floats(), 0..) |*q, i| q.* = @as(f32, @floatFromInt(i % 11)) / 11 - 0.5;
    const key_f16 = try b.create(max_rows * kvh * width * 2);
    const value_f16 = try b.create(max_rows * kvh * width * 2);
    const query_f16 = try b.create(256 * q_stride * 2);
    try b.begin();
    try b.packHalf(&.{ .{ .dst = key_f16, .src = key_f32, .count = max_rows * kvh * width }, .{ .dst = value_f16, .src = value_f32, .count = max_rows * kvh * width } });
    try b.packHalf(&.{.{ .dst = query_f16, .src = query_f32, .count = 256 * q_stride }});
    try b.commit();
    const out = try b.create(256 * q_stride * 4);
    const partials = try b.create(Backend.attentionVerifyPartials(Backend.verify_max_rows, qh, width) * 4);
    const rounds = 3;
    std.debug.print("{s:<9} {s:>6} {s:<15} {s:>5} {s:>10} {s:>11} {s:>10} {s:>10}\n", .{ "visible", "count", "body", "prec", "best ms", "GFLOP/s", "logical GB/s", "reps" });
    for (cases) |case| {
        const position = case.visible - case.count;
        // Each query row sees its own causal prefix: sum of position + t + 1.
        const key_rows = case.count * (position + 1) + case.count * (case.count + 1) / 2;
        const flops = 2.0 * @as(f64, @floatFromInt(qh * key_rows * 2 * width));
        const repeats: usize = @max(1, 65536 / case.visible);
        const Body = enum { split, reuse, verify };
        for ([_]Body{ .split, .reuse, .verify }) |body| {
            if (body == .verify and case.count > Backend.verify_max_rows) continue;
            for ([_]bool{ false, true }) |half| {
                const key = if (half) key_f16 else key_f32;
                const value = if (half) value_f16 else value_f32;
                // The verify body takes F32 queries over either cache.
                const query = if (half and body != .verify) query_f16 else query_f32;
                var best: f64 = std.math.inf(f64);
                for (0..rounds + 2) |i| {
                    if (i == 1) {
                        var label: [96]u8 = undefined;
                        try captureCase(b, try std.fmt.bufPrint(&label, "attention-{d}-c{d}-{s}-{s}", .{ case.visible, case.count, @tagName(body), if (half) "f16" else "f32" }));
                    }
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| {
                        const shape: Backend.AttentionChunkShape = .{ .query_heads = qh, .kv_heads = kvh, .key_width = width, .value_width = width, .position = position, .count = case.count, .q_stride = q_stride, .out_stride = q_stride, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 };
                        switch (body) {
                            .split => try b.attentionChunk(key, value, query, out, shape),
                            .reuse => try b.attentionChunkReuse(key, value, query, out, shape),
                            .verify => try b.attentionVerify(key, value, query, partials, out, shape),
                        }
                    }
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i < 2) continue;
                    best = @min(best, ms);
                }
                const bytes = @as(f64, @floatFromInt(qh * key_rows * 2 * width * 2));
                std.debug.print("{d:<9} {d:>6} {s:<15} {s:>5} {d:>10.3} {d:>11.0} {d:>10.0} {d:>10}\n", .{ case.visible, case.count, switch (body) {
                    .split => "row-split",
                    .reuse => "register-reuse",
                    .verify => "verify",
                }, if (half) "f16" else "f32", best, flops / (best * 1e-3) / 1e9, bytes / best / 1e6, repeats });
            }
        }
    }
}

/// NVFP4 (docs/engine/quantization.md). First every scale byte under every
/// code, 256 blocks: the GPU decoder (`embed`) bit for bit against the CPU,
/// and the specialized and generic matvec on one-hot inputs, exactly. Then
/// Inkling 2's expert projections: 128 experts of seeded random codes under
/// scales 2⁻³–2, gate-up 2,304 → 2,304 and down 1,152 → 2,304, eight slots a
/// token, through the gathered matvec (1, 2, and 9 tokens) and the gathered
/// tile (1, 2, 9, and 512), against the CPU matvec of each selected expert.
fn checkNvfp4(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    {
        var table: [256 * 36]u8 = undefined;
        for (0..256) |blk| {
            const block = table[blk * 36 ..][0..36];
            block[0..4].* = @splat(@intCast(blk));
            for (0..4) |s| for (0..8) |j| {
                block[4 + 8 * s + j] = @as(u8, @intCast(j)) | @as(u8, @intCast(j + 8)) << 4;
            };
        }
        const expected = try alloc.alloc(f32, 256 * 64);
        defer alloc.free(expected);
        try inference.quant.row(40, &table, expected);
        const weights = try uploadBytes(b, &table);
        const decoded = try b.create(expected.len * 4);
        try b.begin();
        try b.embed(weights, .{ .rows = 1, .columns = expected.len, .encoding = 40, .bytes = &table }, 0, decoded);
        try b.commit();
        for (decoded.floats()[0..expected.len], expected, 0..) |got, want, i| if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
            std.debug.print("NVFP4 decode, scale byte 0x{x:0>2} value {d}: {d} vs {d}\n", .{ i / 64, i % 64, got, want });
            return error.MetalDecodeMismatch;
        };
        const matrix: inference.cpu.Matrix = .{ .rows = 256, .columns = 64, .encoding = 40, .bytes = &table };
        if (Backend.specializedMatvec(40, 0, 36, 0) != .matvec_nvfp4) return error.SpecializedPathNotSelected;
        var input: [64]f32 = @splat(0);
        var output: [256]f32 = undefined;
        for ([_]bool{ false, true }) |generic| {
            b.generic_only = generic;
            for (0..64) |c| {
                input[c] = 1;
                try matvecOnce(b, matrix, weights, &input, &output);
                input[c] = 0;
                for (output, 0..) |got, r| if (got != expected[r * 64 + c]) {
                    std.debug.print("NVFP4 one-hot matvec ({s}), scale byte 0x{x:0>2} value {d}: {d} vs {d}\n", .{ if (generic) "generic" else "specialized", r, c, got, expected[r * 64 + c] });
                    return error.MetalDecodeMismatch;
                };
            }
        }
        b.generic_only = false;
    }

    const worst = try checkInklingExperts(alloc, io, b, 40, true);
    std.debug.print("NVFP4: 256 scale bytes x 16 codes bit-identical (decode) and exact (one-hot matvec); Inkling experts 128 x top 8, worst |difference| / sum|w*x|: matvec {e:.2}, tile {e:.2}\n", .{ worst[0], worst[1] });
}

/// Q8_0 on Inkling 2's shapes: the specialized matvec, the generic one
/// (`generic_only`), and a weight slice at an odd offset (which the generic
/// fallback takes) against the F64 CPU matvec, within 4e-6 · Σ|w·x| + 1e-6;
/// the 201,024-row head on every 97th row. Then the gathered experts, the
/// tile on half operands.
fn checkQ8_0(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x0808);
    const random = prng.random();
    const input = try alloc.alloc(f32, 3072);
    defer alloc.free(input);
    for (input) |*v| v.* = random.float(f32) * 2 - 1;
    const decoded = try alloc.alloc(f32, 3072);
    defer alloc.free(decoded);
    var worst: check_stats.Worst = .{};
    for ([_][2]usize{ .{ 3072, 2304 }, .{ 2304, 3072 }, .{ 1024, 2304 }, .{ 201024, 2304 } }) |shape| {
        const rows = shape[0];
        const columns = shape[1];
        const stride = columns / 32 * 34;
        // One spare byte ahead of the matrix: the slice at offset 1 is misaligned.
        const backing = try b.create(rows * stride + 1);
        randomBlocks(random, backing.host[1..][0 .. rows * stride], 8);
        const region = backing.host[1..][0 .. rows * stride];
        const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = 8, .bytes = region };
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        try inference.cpu.matvec(io, matrix, input[0..columns], expected, decoded[0..columns]);
        const aligned = try uploadBytes(b, region);
        const got = try alloc.alloc(f32, rows);
        defer alloc.free(got);
        const Path = struct { name: []const u8, generic: bool, weights: Buffer };
        for ([_]Path{
            .{ .name = "Q8_0 specialized matvec", .generic = false, .weights = aligned },
            .{ .name = "Q8_0 generic matvec", .generic = true, .weights = aligned },
            .{ .name = "Q8_0 matvec at an odd offset", .generic = false, .weights = backing.slice(1, rows * stride) },
        }) |path| {
            b.generic_only = path.generic;
            defer b.generic_only = false;
            try matvecOnce(b, matrix, path.weights, input[0..columns], got);
            var r: usize = 0;
            while (r < rows) : (r += if (rows > 4096) 97 else 1) {
                try inference.quant.row(8, region[r * stride ..][0..stride], decoded[0..columns]);
                var mass: f64 = 0;
                for (decoded[0..columns], input[0..columns]) |w, x| mass += @abs(@as(f64, w) * x);
                worst.observe(@abs(@as(f64, got[r]) - expected[r]) / mass);
                expectClose(path.name, got[r], expected[r], @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                    std.debug.print("  {d}x{d}, row {d}\n", .{ rows, columns, r });
                    return err;
                };
            }
        }
    }
    const experts = try checkInklingExperts(alloc, io, b, 8, true);
    std.debug.print("Q8_0 on Inkling's shapes (3072x2304, 2304x3072, 1024x2304, 201024x2304), specialized, generic, odd offset: worst |difference| / sum|w*x| {e:.2}; experts 128 x top 8: matvec {e:.2}, tile {e:.2}\n", .{ worst.shown(), experts[0], experts[1] });
}

/// Random blocks of `encoding` with scales that keep every product inside a
/// half: NVFP4 scale bytes 2⁻³–2, Q8_0 F16 scales 2⁻⁸–2⁻⁵.
fn randomBlocks(random: std.Random, region: []u8, encoding: u32) void {
    random.bytes(region);
    const layout = inference.encoding.layout(encoding).?;
    var at: usize = 0;
    while (at + layout.bytes_per_block <= region.len) : (at += layout.bytes_per_block) switch (encoding) {
        40 => for (region[at..][0..4]) |*scale| {
            scale.* = 0x20 + random.uintLessThan(u8, 0x20);
        },
        8 => std.mem.writeInt(u16, region[at..][0..2], @bitCast(@as(f16, @floatCast(std.math.ldexp(@as(f32, 1) + random.float(f32), -8 - @as(i32, random.uintLessThan(u8, 3)))))), .little),
        else => {},
    };
}

/// Inkling 2's expert geometry in `encoding`: 128 experts of seeded random
/// blocks, gate-up 2,304 → 2,304 and down 1,152 → 2,304, eight slots a token,
/// through the gathered matvec (1, 2, and 9 tokens) and the gathered tile (1,
/// 2, 9, and 512), against the CPU matvec of each selected expert. Returns
/// the worst |difference| / Σ|w·x| of the matvec and of the tile.
fn checkInklingExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend, encoding: u32, half_tile: bool) ![2]f64 {
    var prng = std.Random.DefaultPrng.init(0x4f4f + encoding);
    const random = prng.random();
    const experts: usize = 128;
    const k: usize = 8;
    const width: usize = 2304;
    const ff: usize = 1152;
    const Projection = struct { tensor: inference.cpu.ExpertMatrix, weights: Buffer };
    var projections: [2]Projection = undefined;
    var regions: [2][]u8 = undefined;
    for ([_][2]usize{ .{ 2 * ff, width }, .{ width, ff } }, 0..) |shape, which| {
        const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
        const region = try alloc.alloc(u8, experts * shape[0] * (shape[1] / layout.elements_per_block) * layout.bytes_per_block);
        randomBlocks(random, region, encoding);
        regions[which] = region;
        projections[which] = .{
            .tensor = .{ .encoding = encoding, .experts = experts, .rows = shape[0], .columns = shape[1], .bytes = region },
            .weights = try uploadBytes(b, region),
        };
    }
    defer for (regions) |region| alloc.free(region);
    const max_tokens: usize = 512;
    const indices = try b.create(max_tokens * k * 4);
    const idx = @as([*]u32, @ptrCast(@alignCast(indices.host)))[0 .. max_tokens * k];
    for (0..max_tokens) |t| {
        var taken: [experts]bool = @splat(false);
        for (idx[t * k ..][0..k]) |*e| {
            var pick = random.uintLessThan(u32, experts);
            while (taken[pick]) pick = random.uintLessThan(u32, experts);
            taken[pick] = true;
            e.* = pick;
        }
    }
    const x = try b.create(max_tokens * k * width * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const out = try b.create(max_tokens * k * width * 4);
    const lists = try b.create(Backend.expertListsLayout(max_tokens * k, experts).words * 4);
    const expected = try alloc.alloc(f32, width);
    defer alloc.free(expected);
    const decoded = try alloc.alloc(f32, width);
    defer alloc.free(decoded);
    var worst: [2]check_stats.Worst = .{ .{}, .{} };
    for (projections, 0..) |proj, which| {
        const t = proj.tensor;
        // Gate-up shares the token's row across its slots; down reads a row per slot.
        const in_group: usize = if (which == 0) k else 1;
        const in_stride = t.columns;
        for ([_]usize{ 1, 2, 9, 512 }) |tokens| for ([_]bool{ false, true }) |tile| {
            if (!tile and tokens > 9) continue;
            const n = tokens * k;
            for (out.floats()[0 .. n * t.rows]) |*v| v.* = std.math.nan(f32);
            try b.begin();
            if (tile) {
                try b.expertLists(indices, tokens, k, experts, lists);
                try b.matmulExperts(proj.weights, t, lists, tokens, k, x, in_stride, in_group, out, t.rows);
            } else try b.matvecExpertsGrouped(proj.weights, t, indices, n, x, in_stride, in_group, out, t.rows);
            try b.commit();
            // Every slot of the small batches; a spread of slots of the large one.
            var slot: usize = 0;
            while (slot < n) : (slot += if (tokens > 9) 37 else 1) {
                const matrix = try t.expert(idx[slot]);
                const row = x.floats()[slot / in_group * in_stride ..][0..t.columns];
                try inference.cpu.matvec(io, matrix, row, expected[0..t.rows], decoded[0..t.columns]);
                for (0..t.rows) |r| {
                    try inference.quant.row(encoding, matrix.bytes[r * (matrix.bytes.len / t.rows) ..][0 .. matrix.bytes.len / t.rows], decoded[0..t.columns]);
                    var mass: f64 = 0;
                    for (decoded[0..t.columns], row) |w, v| mass += @abs(@as(f64, w) * v);
                    const got = out.floats()[slot * t.rows + r];
                    worst[@intFromBool(tile)].observe(@abs(@as(f64, got) - expected[r]) / mass);
                    // A half tile rounds the activations (and NVFP4's weights not at all).
                    expectClose(if (tile) "expert tile" else "gathered matvec", got, expected[r], @floatCast(mass * @as(f64, if (tile and half_tile) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, projection {d}, tokens {d}, slot {d}, row {d}\n", .{ encoding, which, tokens, slot, r });
                        return err;
                    };
                }
            }
        };
    }
    return .{ worst[0].shown(), worst[1].shown() };
}

/// Mixture-of-experts kernels against `cpu.experts`: the router on rows with
/// ties and lanes past the expert count (indices exact), the gathered matvec
/// on both kernel paths with shared and per-slot inputs and NaN in every
/// unselected expert, the strided GELU pair and the weighted combine, the
/// whole decode chain over three tokens against the F64 reference, the
/// prefill lists and gathered tiles over a skewed chunk on both tile
/// kernels against the reference and the decode path, and the contract
/// rejections.
fn checkExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xe8e8);
    const random = prng.random();
    // Routing: 128 experts, k 8, six strided rows.
    {
        const experts: usize = 128;
        const k: usize = 8;
        const rows: usize = 6;
        const in_stride: usize = 130;
        const logits = try b.create(rows * in_stride * 4);
        for (logits.floats()) |*v| v.* = random.floatNorm(f32);
        const l = logits.floats();
        // Row 1: ties at the top and at the k boundary; row 2: all equal;
        // row 3: a wide spread so most probabilities underflow to zero.
        l[1 * in_stride + 5] = 3;
        l[1 * in_stride + 9] = 3;
        l[1 * in_stride + 70] = 3;
        for (0..experts) |i| if (l[1 * in_stride + i] < 2.5 and l[1 * in_stride + i] > 0.5) {
            l[1 * in_stride + i] = 1.25;
        };
        @memset(l[2 * in_stride ..][0..experts], 0.75);
        for (l[3 * in_stride ..][0..experts]) |*v| v.* *= 40;
        const indices = try b.create(rows * k * 4);
        const weights = try b.create(rows * k * 4);
        try b.begin();
        try b.route(logits, experts, k, rows, in_stride, indices, weights);
        try b.commit();
        var expected_indices: [8]u32 = undefined;
        var expected_weights: [8]f32 = undefined;
        var worst: check_stats.Worst = .{};
        for (0..rows) |r| {
            try inference.cpu.experts.route(l[r * in_stride ..][0..experts], &expected_indices, &expected_weights);
            const got_indices = @as([*]const u32, @ptrCast(@alignCast(indices.host)))[r * k ..][0..k];
            if (!std.mem.eql(u32, got_indices, &expected_indices)) {
                std.debug.print("route row {d}: got {any} want {any}\n", .{ r, got_indices, expected_indices });
                return error.MetalMismatch;
            }
            for (weights.floats()[r * k ..][0..k], expected_weights) |got, want| {
                worst.observe(@abs(@as(f64, got) - want));
                try expectClose("route weight", got, want, 1e-6);
            }
        }
        // Rows 2: all equal selects 0..7 with weight 1/8.
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[2 * k ..][0..k]);
        // An expert count that is not a multiple of 32, k 5, one row.
        var small_indices: [5]u32 = undefined;
        var small_weights: [5]f32 = undefined;
        try inference.cpu.experts.route(l[0..37], &small_indices, &small_weights);
        try b.begin();
        try b.route(logits, 37, 5, 1, in_stride, indices, weights);
        try b.commit();
        try std.testing.expectEqualSlices(u32, &small_indices, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[0..5]);
        for (weights.floats()[0..5], small_weights) |got, want| try expectClose("route weight (37 experts)", got, want, 1e-6);
        std.debug.print("Router vs CPU F64 on 128 and 37 experts with ties: indices exact, weights max abs {e:.3} (bound 1e-6)\n", .{worst.shown()});
        if (b.route(logits, experts, 129, 1, in_stride, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 257, 8, 1, 257, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 64, 8, rows, 63, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 128, 8, rows, in_stride, indices.slice(2, rows * k * 4 - 2), weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    // Gathered Q4_0 matvec: six experts of 40 × 1,280 (two full 16-row
    // groups plus a partial one), slots [5, 0, 5, 2], shared and per-slot
    // inputs, both kernel paths, then NaN in every unselected expert.
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var q4_0: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 2) {
        q4_0 = sample.bytes;
        break;
    };
    const sample_bytes = q4_0 orelse return error.FixtureMissing;
    // The chains below run their down projection (rows of 704, where K-quant
    // files fall back to 32-value blocks) in Q4_0, Q5_0, and Q5_1.
    const five = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/five-bit.json"), .{ .ignore_unknown_fields = true });
    defer five.deinit();
    {
        const experts: usize = 6;
        const rows: usize = 40;
        const columns: usize = 1280;
        const slots = [_]u32{ 5, 0, 5, 2 };
        const region = try tiledMatrix(alloc, sample_bytes, 2, experts * rows, columns);
        defer alloc.free(region);
        const tensor: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = rows, .columns = columns, .bytes = region };
        const weights = try uploadBytes(b, region);
        const indices = try b.create(slots.len * 4);
        @memcpy(@as([*]u32, @ptrCast(@alignCast(indices.host)))[0..slots.len], &slots);
        const input = try b.create(slots.len * columns * 4);
        for (input.floats()) |*v| v.* = random.float(f32) * 2 - 1;
        const output = try b.create(slots.len * rows * 4);
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        var clean: [slots.len * rows]f32 = undefined;
        // (in_stride, in_group): one shared input, one per slot, and two
        // slots per input row (a two-row batch of k = 2).
        for ([_][2]usize{ .{ 0, 1 }, .{ columns, 1 }, .{ columns, 2 } }) |shape| for ([_]bool{ false, true }) |generic| {
            const in_stride = shape[0];
            const in_group = shape[1];
            b.generic_only = generic;
            for (output.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.matvecExpertsGrouped(weights, tensor, indices, slots.len, input, in_stride, in_group, output, rows);
            try b.commit();
            for (slots, 0..) |e, s| {
                const x = input.floats()[s / in_group * in_stride ..][0..columns];
                const matrix = try tensor.expert(e);
                try inference.cpu.matvec(io, matrix, x, expected, decoded);
                const stride = matrix.bytes.len / rows;
                for (0..rows) |r| {
                    try inference.quant.row(2, matrix.bytes[r * stride ..][0..stride], decoded);
                    var mass: f64 = 0;
                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                    expectClose(if (generic) "gathered matvec (generic)" else "gathered matvec", output.floats()[s * rows + r], expected[r], @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                        std.debug.print("  in_stride {d}, in_group {d}, slot {d} (expert {d}), row {d}\n", .{ in_stride, in_group, s, e, r });
                        return err;
                    };
                }
            }
            if (in_stride == 0 and !generic) @memcpy(&clean, output.floats()[0 .. slots.len * rows]);
        };
        b.generic_only = false;
        // Poison: NaN scales in experts 1, 3, 4; the selected outputs are bit-identical.
        const poisoned = try alloc.dupe(u8, region);
        defer alloc.free(poisoned);
        const per_expert = region.len / experts;
        for ([_]usize{ 1, 3, 4 }) |e| {
            var offset: usize = e * per_expert;
            while (offset < (e + 1) * per_expert) : (offset += 18) std.mem.writeInt(u16, poisoned[offset..][0..2], 0x7e00, .little);
        }
        @memcpy(weights.host[0..poisoned.len], poisoned);
        for (output.floats()) |*v| v.* = std.math.nan(f32);
        try b.begin();
        try b.matvecExperts(weights, tensor, indices, slots.len, input, 0, output, rows);
        try b.commit();
        for (output.floats()[0 .. slots.len * rows], clean) |got, want| if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
            std.debug.print("gathered matvec read an unselected expert: {d} vs {d}\n", .{ got, want });
            return error.MetalMismatch;
        };
        @memcpy(weights.host[0..region.len], region);
        // Contract: slot inputs stay float4-aligned, indices word-aligned, one slot at least.
        if (b.matvecExperts(weights, tensor, indices, slots.len, input, columns + 1, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExperts(weights, tensor, indices.slice(2, 8), 2, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExperts(weights, tensor, indices, 0, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExpertsGrouped(weights, tensor, indices, slots.len, input, columns, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        var bad = tensor;
        bad.experts = 7;
        if (b.matvecExperts(weights, bad, indices, 1, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        // A dense F32 tensor of 3 experts × 8 rows through the generic branch (rows below one group).
        {
            const f_rows: usize = 8;
            const f_columns: usize = 32;
            const f_region = try alloc.alloc(u8, 3 * f_rows * f_columns * 4);
            defer alloc.free(f_region);
            for (0..3 * f_rows * f_columns) |i| std.mem.writeInt(u32, f_region[i * 4 ..][0..4], @bitCast(random.floatNorm(f32)), .little);
            const f_tensor: inference.cpu.ExpertMatrix = .{ .encoding = 0, .experts = 3, .rows = f_rows, .columns = f_columns, .bytes = f_region };
            const f_weights = try uploadBytes(b, f_region);
            const f_indices = try b.create(8);
            @as([*]u32, @ptrCast(@alignCast(f_indices.host)))[0] = 2;
            @as([*]u32, @ptrCast(@alignCast(f_indices.host)))[1] = 1;
            const f_out = try b.create(2 * f_rows * 4);
            try b.begin();
            try b.matvecExperts(f_weights, f_tensor, f_indices, 2, input, f_columns, f_out, f_rows);
            try b.commit();
            var f_expected: [8]f32 = undefined;
            for ([_]u32{ 2, 1 }, 0..) |e, s| {
                try inference.cpu.matvec(io, try f_tensor.expert(e), input.floats()[s * f_columns ..][0..f_columns], &f_expected, decoded);
                for (f_out.floats()[s * f_rows ..][0..f_rows], f_expected) |got, want| try expectClose("gathered dense matvec", got, want, 1e-5);
            }
        }
    }
    // The decode chain over three tokens: route → gathered gate-up →
    // gelu·up rows → gathered down → combine (with and without the
    // per-expert down scale) against `cpu.experts.ffn` per token. Six
    // experts of width 256 and the model's ff of 704 (the down projection's
    // 22-block rows on the specialized 32-value kernels), k 3.
    for ([_]u32{ 2, 6, 7 }) |down_encoding| {
        const down_bytes = try downSample(sample_bytes, five.value, down_encoding);
        const experts: usize = 6;
        const k: usize = 3;
        const tokens: usize = 3;
        const width: usize = 256;
        const ff: usize = 704;
        const gu_region = try tiledMatrix(alloc, sample_bytes, 2, experts * 2 * ff, width);
        defer alloc.free(gu_region);
        const down_region = try tiledMatrix(alloc, down_bytes, down_encoding, experts * width, ff);
        defer alloc.free(down_region);
        tameScales(gu_region, 2);
        tameScales(down_region, down_encoding);
        const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = 2 * ff, .columns = width, .bytes = gu_region };
        const down: inference.cpu.ExpertMatrix = .{ .encoding = down_encoding, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
        const gu_weights = try uploadBytes(b, gu_region);
        const down_weights = try uploadBytes(b, down_region);
        const scales = try b.create(experts * 4);
        for (scales.floats()) |*v| v.* = random.float(f32) + 0.5;
        const logits = try b.create(tokens * experts * 4);
        for (logits.floats()) |*v| v.* = random.floatNorm(f32);
        const x = try b.create(tokens * width * 4);
        for (x.floats()) |*v| v.* = random.floatNorm(f32) * 0.05;
        const indices = try b.create(tokens * k * 4);
        const weights = try b.create(tokens * k * 4);
        const gu_out = try b.create(tokens * k * 2 * ff * 4);
        const hidden = try b.create(tokens * k * ff * 4);
        const y = try b.create(tokens * k * width * 4);
        const out = try b.create(tokens * width * 4);
        const scratch = try alloc.alloc(f32, (inference.cpu.experts.Ffn{ .gate_up = gate_up, .down = down }).scratchLen());
        defer alloc.free(scratch);
        const acc = try alloc.alloc(f64, width);
        defer alloc.free(acc);
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        var worst: check_stats.Worst = .{};
        for ([_]bool{ true, false }) |scaled| {
            try b.begin();
            try b.route(logits, experts, k, tokens, experts, indices, weights);
            for (0..tokens) |t| {
                try b.matvecExperts(gu_weights, gate_up, indices.slice(t * k * 4, k * 4), k, x.slice(t * width * 4, width * 4), 0, gu_out.slice(t * k * 2 * ff * 4, k * 2 * ff * 4), 2 * ff);
            }
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, tokens * k, 2 * ff, 2 * ff, ff);
            for (0..tokens) |t| {
                try b.matvecExperts(down_weights, down, indices.slice(t * k * 4, k * 4), k, hidden.slice(t * k * ff * 4, k * ff * 4), ff, y.slice(t * k * width * 4, k * width * 4), width);
            }
            try b.combineExperts(y, weights, indices, if (scaled) scales else null, out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            var cpu_indices: [3]u32 = undefined;
            var cpu_weights: [3]f32 = undefined;
            for (0..tokens) |t| {
                try inference.cpu.experts.route(logits.floats()[t * experts ..][0..experts], &cpu_indices, &cpu_weights);
                try std.testing.expectEqualSlices(u32, &cpu_indices, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[t * k ..][0..k]);
                try inference.cpu.experts.ffn(io, .{ .gate_up = gate_up, .down = down, .down_scale = if (scaled) scales.floats() else null }, x.floats()[t * width ..][0..width], &cpu_indices, &cpu_weights, expected, scratch, acc);
                var magnitude: f64 = 0;
                for (expected) |v| magnitude = @max(magnitude, @abs(v));
                const tolerance: f64 = 2e-5 * (1 + magnitude);
                for (out.floats()[t * width ..][0..width], expected) |got, want| {
                    worst.observe(@abs(@as(f64, got) - want) / (1 + magnitude));
                    expectClose("expert chain", got, want, @floatCast(tolerance)) catch |err| {
                        std.debug.print("  token {d}, scaled {}\n", .{ t, scaled });
                        return err;
                    };
                }
            }
        }
        std.debug.print("Expert decode chain (route, gathered gate-up, gelu rows, gathered down {s}, combine) vs CPU F64 over 3 tokens: worst |difference| / (1 + max|y|) {e:.3} (bound 2e-5)\n", .{ inference.encoding.layout(down_encoding).?.name, worst.shown() });
        // Contract: the pair output must not alias its inputs; combine needs every slot's weight.
        if (b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), gu_out, ff, tokens * k, 2 * ff, 2 * ff, ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.combineExperts(y, weights.slice(0, 8), indices, null, out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.combineExperts(y, weights, indices, scales.slice(0, 8), out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    // The prefill path: route, expert lists, gathered gate-up tiles, gelu
    // rows, gathered down tiles, combine, over a chunk of 45 tokens (135
    // slot rows: not a multiple of 32), six experts, k 3, expert 0 taking
    // every token (two tiles, one partial) and expert 5 none; both tile
    // kernels against `cpu.experts.ffn` per token and against the decode
    // path row by row; then a chunk of one token; then the contracts.
    for ([_]u32{ 2, 6, 7 }) |down_encoding| {
        const down_bytes = try downSample(sample_bytes, five.value, down_encoding);
        const experts: usize = 6;
        const k: usize = 3;
        const width: usize = 256;
        const ff: usize = 704;
        const chunk: usize = 45;
        const n = chunk * k;
        const gu_region = try tiledMatrix(alloc, sample_bytes, 2, experts * 2 * ff, width);
        defer alloc.free(gu_region);
        const down_region = try tiledMatrix(alloc, down_bytes, down_encoding, experts * width, ff);
        defer alloc.free(down_region);
        tameScales(gu_region, 2);
        tameScales(down_region, down_encoding);
        const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = 2 * ff, .columns = width, .bytes = gu_region };
        const down: inference.cpu.ExpertMatrix = .{ .encoding = down_encoding, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
        const gu_weights = try uploadBytes(b, gu_region);
        const down_weights = try uploadBytes(b, down_region);
        const scales = try b.create(experts * 4);
        for (scales.floats()) |*v| v.* = random.float(f32) + 0.5;
        const logits = try b.create(chunk * experts * 4);
        for (0..chunk) |t| for (0..experts) |e| {
            logits.floats()[t * experts + e] = if (e == 0) 8 else if (e == 5) -50 else random.floatNorm(f32);
        };
        const x = try b.create(chunk * width * 4);
        for (x.floats()) |*v| v.* = random.floatNorm(f32);
        const layout = Backend.expertListsLayout(n, experts);
        const indices = try b.create(n * 4);
        const weights = try b.create(n * 4);
        const lists = try b.create(layout.words * 4);
        const gu_out = try b.create(n * 2 * ff * 4);
        const hidden = try b.create(n * ff * 4);
        const y = try b.create(n * width * 4);
        const out = try b.create(chunk * width * 4);
        const decode_out = try b.create(chunk * width * 4);
        const scratch = try alloc.alloc(f32, (inference.cpu.experts.Ffn{ .gate_up = gate_up, .down = down }).scratchLen());
        defer alloc.free(scratch);
        const acc = try alloc.alloc(f64, width);
        defer alloc.free(acc);
        const expected = try alloc.alloc(f32, chunk * width);
        defer alloc.free(expected);
        // The decode path on the same chunk: the tiles must agree with it row by row.
        try b.begin();
        try b.route(logits, experts, k, chunk, experts, indices, weights);
        for (0..chunk) |t| try b.matvecExperts(gu_weights, gate_up, indices.slice(t * k * 4, k * 4), k, x.slice(t * width * 4, width * 4), 0, gu_out.slice(t * k * 2 * ff * 4, k * 2 * ff * 4), 2 * ff);
        try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, n, 2 * ff, 2 * ff, ff);
        for (0..chunk) |t| try b.matvecExperts(down_weights, down, indices.slice(t * k * 4, k * 4), k, hidden.slice(t * k * ff * 4, k * ff * 4), ff, y.slice(t * k * width * 4, k * width * 4), width);
        try b.combineExperts(y, weights, indices, scales, decode_out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
        try b.commit();
        const idx = @as([*]const u32, @ptrCast(@alignCast(indices.host)))[0..n];
        var chunk_max: f64 = 0;
        {
            var cpu_indices: [3]u32 = undefined;
            var cpu_weights: [3]f32 = undefined;
            for (0..chunk) |t| {
                try inference.cpu.experts.route(logits.floats()[t * experts ..][0..experts], &cpu_indices, &cpu_weights);
                try std.testing.expectEqualSlices(u32, &cpu_indices, idx[t * k ..][0..k]);
                try inference.cpu.experts.ffn(io, .{ .gate_up = gate_up, .down = down, .down_scale = scales.floats() }, x.floats()[t * width ..][0..width], &cpu_indices, &cpu_weights, expected[t * width ..][0..width], scratch, acc);
            }
            for (expected) |v| chunk_max = @max(chunk_max, @abs(v));
        }
        const words = @as([*]u32, @ptrCast(@alignCast(lists.host)))[0..layout.words];
        var worst_cpu: [2]check_stats.Worst = .{ .{}, .{} };
        var worst_decode: [2]check_stats.Worst = .{ .{}, .{} };
        for ([_]bool{ false, true }, 0..) |generic, which| {
            b.generic_only = generic;
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            @memset(words, 0xffffffff);
            try b.begin();
            try b.expertLists(indices, chunk, k, experts, lists);
            try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width, k, gu_out, 2 * ff);
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, n, 2 * ff, 2 * ff, ff);
            try b.matmulExperts(down_weights, down, lists, chunk, k, hidden, ff, 1, y, width);
            try b.combineExperts(y, weights, indices, scales, out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            b.generic_only = false;
            // The lists: the skew, the offsets, every tile's (expert, first,
            // count), and the row list as a permutation grouped by expert.
            var counts: [experts]usize = @splat(0);
            for (idx) |e| counts[e] += 1;
            if (counts[0] != chunk or counts[5] != 0) return error.SkewNotProduced;
            var offset: usize = 0;
            var tiles: usize = 0;
            for (0..experts) |e| {
                if (words[2 + e] != offset) return error.ListsMismatch;
                var t: usize = 0;
                while (t < counts[e]) : (t += 32) {
                    const entry = words[layout.tiles_at + 3 * tiles ..][0..3];
                    if (entry[0] != e or entry[1] != offset + t or entry[2] != @min(32, counts[e] - t)) return error.ListsMismatch;
                    tiles += 1;
                }
                for (words[layout.rows_at + offset ..][0..counts[e]]) |s| if (s >= n or idx[s] != e) return error.ListsMismatch;
                offset += counts[e];
            }
            if (words[0] != tiles or words[1] != n or words[2 + experts] != n) return error.ListsMismatch;
            const seen = try alloc.alloc(bool, n);
            defer alloc.free(seen);
            @memset(seen, false);
            for (words[layout.rows_at..][0..n]) |s| {
                if (seen[s]) return error.ListsMismatch;
                seen[s] = true;
            }
            // Outputs: the F32 tiles differ from the CPU by rounding order;
            // the half tiles round both operands of both projections.
            const bound: f64 = if (generic) 2e-5 else 2e-3;
            for (out.floats(), expected, decode_out.floats(), 0..) |got, want, dec, i| {
                worst_cpu[which].observe(@abs(@as(f64, got) - want) / chunk_max);
                worst_decode[which].observe(@abs(@as(f64, got) - dec) / chunk_max);
                expectClose(if (generic) "expert prefill (generic tile)" else "expert prefill (half tile)", got, want, @floatCast(bound * chunk_max)) catch |err| {
                    std.debug.print("  token {d}, column {d}\n", .{ i / width, i % width });
                    return err;
                };
            }
        }
        std.debug.print("Expert prefill chain (lists, gathered gate-up and {s} down tiles) over 45 tokens vs CPU F64: worst |difference| / max|y| F32 tile {e:.3} (bound 2e-5), half tile {e:.3} (bound 2e-3); vs the decode path {e:.3} and {e:.3}\n", .{ inference.encoding.layout(down_encoding).?.name, worst_cpu[1].shown(), worst_cpu[0].shown(), worst_decode[1].shown(), worst_decode[0].shown() });
        // A chunk of one token: three slot rows, every tile partial; the
        // same token as row 0 of the chunk above.
        {
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.route(logits, experts, k, 1, experts, indices, weights);
            try b.expertLists(indices, 1, k, experts, lists);
            try b.matmulExperts(gu_weights, gate_up, lists, 1, k, x, width, k, gu_out, 2 * ff);
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, k, 2 * ff, 2 * ff, ff);
            try b.matmulExperts(down_weights, down, lists, 1, k, hidden, ff, 1, y, width);
            try b.combineExperts(y, weights, indices, scales, out, .{ .columns = width, .slots = k, .rows = 1, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            if (words[0] != k) return error.ListsMismatch;
            for (out.floats()[0..width], expected[0..width]) |got, want| try expectClose("expert prefill (one token)", got, want, @floatCast(2e-3 * chunk_max));
        }
        // Contracts: rows not a multiple of 8, a short lists buffer, an
        // unaligned input row stride, a zero input group, too many experts.
        var bad = gate_up;
        bad.rows = 2 * ff - 4;
        bad.bytes = gu_region[0 .. gu_region.len / (2 * ff) * (2 * ff - 4)];
        if (b.matmulExperts(gu_weights, bad, lists, chunk, k, x, width, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists.slice(0, layout.words * 4 - 4), chunk, k, x, width, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width + 2, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width, 0, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.expertLists(indices, chunk, k, 257, lists)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.expertLists(indices, chunk, k, experts, lists.slice(0, layout.words * 4 - 4))) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
}

/// The K-quant (Q4_K, Q5_K, Q6_K) gathered expert kernels on 16 experts of
/// random blocks with tamed scales: the decode matvec on 1,024 × 2,048 and
/// 512 × 2,048 (the wide geometry), 2,048 × 512 and 100 × 768 (the narrow
/// one; a partial row group, three blocks) over 1, 2, and 9 tokens of k 4,
/// and the prefill tiles on 2,048 × 512 and 512 × 2,048
/// over a 96-token chunk routed so every bucket (64, 32, 16) holds tiles,
/// each against the F64 CPU matvec of the selected expert and against the
/// generic kernels (`generic_only`); the tile's expert-order modes bit for
/// bit against the scattered tile. Every written output is checked finite.
fn checkKQuantExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    const experts: usize = 16;
    const k: usize = 4;
    const chunk: usize = 96;
    const n = chunk * k;
    const max_columns: usize = 2048;
    // Slot 0: expert 0 on 49 tokens (one 64-row tile, 49 valid), expert 1 on 47
    // (a 32-row and a 16-row tile); slot 1: expert 2 on all 96 (64 + 32);
    // slot 2: expert 3 on 17 (a 32-row tile), 4 on 16 (a 16-row tile), 5 on
    // 63; slot 3: experts 6..14 at random (16-row tiles), expert 15 never.
    var prng = std.Random.DefaultPrng.init(0x4b4b);
    const random = prng.random();
    const indices = try b.create(n * 4);
    const idx = @as([*]u32, @ptrCast(@alignCast(indices.host)))[0..n];
    for (0..chunk) |t| {
        idx[t * k + 0] = if (t < 49) 0 else 1;
        idx[t * k + 1] = 2;
        idx[t * k + 2] = if (t < 17) 3 else if (t < 33) 4 else 5;
        idx[t * k + 3] = 6 + random.uintLessThan(u32, 9);
    }
    const x = try b.create(n * max_columns * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const x_half = try b.create(n * max_columns * 2);
    const out = try b.create(n * max_columns * 4);
    const generic_out = try b.create(n * max_columns * 4);
    const mode_out = try b.create(n * max_columns * 4);
    const layout = Backend.expertListsLayout(n, experts);
    const lists = try b.create(layout.words * 4);
    try b.begin();
    try b.expertLists(indices, chunk, k, experts, lists);
    try b.commit();
    const words = @as([*]const u32, @ptrCast(@alignCast(lists.host)))[0..layout.words];
    for (0..3) |bucket| if (words[layout.counts_at + bucket] == 0) return error.BucketNotExercised;
    const row_list = words[layout.rows_at..][0..n];
    const expected = try alloc.alloc(f32, max_columns);
    defer alloc.free(expected);
    const decoded = try alloc.alloc(f32, max_columns);
    defer alloc.free(decoded);
    const mass = try alloc.alloc(f64, max_columns);
    defer alloc.free(mass);
    const decode_expected = try alloc.alloc(f32, 9 * k * max_columns);
    defer alloc.free(decode_expected);
    const decode_mass = try alloc.alloc(f64, 9 * k * max_columns);
    defer alloc.free(decode_mass);
    // 0 matvec, 1 generic matvec, 2 half tile, 3 generic tile, 4 half tile vs generic tile.
    var worst: [5]check_stats.Worst = @splat(.{});
    for ([_]u32{ 12, 13, 14 }) |encoding| {
        const layout_e = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
        for ([_][2]usize{ .{ 1024, 2048 }, .{ 2048, 512 }, .{ 512, 2048 }, .{ 100, 768 } }) |shape| {
            const rows = shape[0];
            const columns = shape[1];
            const region = try alloc.alloc(u8, experts * rows * (columns / layout_e.elements_per_block) * layout_e.bytes_per_block);
            defer alloc.free(region);
            random.bytes(region);
            tameScales(region, encoding);
            const tensor: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = rows, .columns = columns, .bytes = region };
            const weights = try uploadBytes(b, region);
            const stride = region.len / (experts * rows);
            if (Backend.specializedMatvec(encoding, 0, stride, 0) == null or !b.matmulExpertsSpecialized(weights, tensor)) return error.SpecializedPathNotSelected;
            const narrow: inference.metal.Kernel = switch (encoding) {
                12 => .matvec_experts_q4_k_8,
                13 => .matvec_experts_q5_k_8,
                else => .matvec_experts_q6_k_8,
            };
            if ((Backend.expertMatvecKernel(encoding, columns) == narrow) != (columns < 1024)) return error.SpecializedPathNotSelected;
            // Gate-like shapes share a token's row across its k slots; down reads one per slot.
            const in_group: usize = if (columns == 512) 1 else k;
            // The CPU product and Σ|w·x| of slot `s`'s expert at input row `s / in_group`.
            const Reference = struct {
                fn of(io_: std.Io, t: inference.cpu.ExpertMatrix, expert: u32, row: []const f32, want: []f32, scratch: []f32, sums: []f64) !void {
                    const matrix = try t.expert(expert);
                    try inference.cpu.matvec(io_, matrix, row, want[0..t.rows], scratch[0..t.columns]);
                    const row_bytes = matrix.bytes.len / t.rows;
                    for (0..t.rows) |r| {
                        try inference.quant.row(t.encoding, matrix.bytes[r * row_bytes ..][0..row_bytes], scratch[0..t.columns]);
                        var m: f64 = 0;
                        for (scratch[0..t.columns], row) |w, v| m += @abs(@as(f64, w) * v);
                        sums[r] = m;
                    }
                }
            };
            // Decode: 1, 2, and 9 tokens, both kernels, against the CPU (the
            // smaller batches' slots are the first of the 9-token one's).
            const decode_slots = 9 * k;
            for (0..decode_slots) |s| try Reference.of(io, tensor, idx[s], x.floats()[s / in_group * columns ..][0..columns], decode_expected[s * max_columns ..][0..max_columns], decoded, decode_mass[s * max_columns ..][0..max_columns]);
            for ([_]usize{ 1, 2, 9 }) |tokens| {
                const slots = tokens * k;
                for ([_]bool{ false, true }) |generic| {
                    b.generic_only = generic;
                    defer b.generic_only = false;
                    for (out.floats()[0 .. slots * rows]) |*v| v.* = std.math.nan(f32);
                    try b.begin();
                    try b.matvecExpertsGrouped(weights, tensor, indices, slots, x, columns, in_group, out, rows);
                    try b.commit();
                    for (0..slots) |s| for (0..rows) |r| {
                        const got = out.floats()[s * rows + r];
                        const want = decode_expected[s * max_columns + r];
                        const m = decode_mass[s * max_columns + r];
                        worst[@intFromBool(generic)].observe(@abs(@as(f64, got) - want) / m);
                        expectClose(if (generic) "K-quant gathered matvec (generic)" else "K-quant gathered matvec", got, want, @floatCast(m * 4e-6 + 1e-6)) catch |err| {
                            std.debug.print("  encoding {d}, {d}x{d}, tokens {d}, slot {d}, row {d}\n", .{ encoding, rows, columns, tokens, s, r });
                            return err;
                        };
                    };
                }
            }
            if (rows == 1024 or rows == 100) continue;
            // Prefill: the half tiles and the generic tile over the chunk.
            for (out.floats()[0 .. n * rows], generic_out.floats()[0 .. n * rows]) |*v, *g| {
                v.* = std.math.nan(f32);
                g.* = std.math.nan(f32);
            }
            try b.begin();
            try b.matmulExperts(weights, tensor, lists, chunk, k, x, columns, in_group, out, rows);
            try b.commit();
            b.generic_only = true;
            try b.begin();
            try b.matmulExperts(weights, tensor, lists, chunk, k, x, columns, in_group, generic_out, rows);
            try b.commit();
            b.generic_only = false;
            for (out.floats()[0 .. n * rows], generic_out.floats()[0 .. n * rows]) |v, g| if (!std.math.isFinite(v) or !std.math.isFinite(g)) return error.NonFiniteOutput;
            // Every seventh slot row (coprime to k: every slot position, and
            // rows of every bucket's tiles).
            var s: usize = 0;
            while (s < n) : (s += 7) {
                const row = x.floats()[s / in_group * columns ..][0..columns];
                try Reference.of(io, tensor, idx[s], row, expected, decoded, mass);
                for (0..rows) |r| {
                    const got = out.floats()[s * rows + r];
                    const gen = generic_out.floats()[s * rows + r];
                    worst[2].observe(@abs(@as(f64, got) - expected[r]) / mass[r]);
                    worst[3].observe(@abs(@as(f64, gen) - expected[r]) / mass[r]);
                    worst[4].observe(@abs(@as(f64, got) - gen) / mass[r]);
                    expectClose("K-quant expert tile (generic F32)", gen, expected[r], @floatCast(mass[r] * 4e-6 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                    expectClose("K-quant expert half tile", got, expected[r], @floatCast(mass[r] * 2e-4 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                    expectClose("K-quant expert half tile vs generic F32 tile", got, gen, @floatCast(mass[r] * 2e-4 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                }
            }
            // The expert-order modes: output at list position j instead of
            // `row_list[j]`, and/or F16 input rows in list order; the same
            // products, so bit-identical to the scattered tile.
            const h = @as([*]f16, @ptrCast(@alignCast(x_half.host)))[0 .. n * columns];
            for (0..n) |j| for (0..columns) |c| {
                h[j * columns + c] = @floatCast(x.floats()[row_list[j] / in_group * columns + c]);
            };
            for ([_]Backend.ExpertMatmulMode{ .{ .contiguous_out = true }, .{ .half_contiguous_in = true }, .{ .contiguous_out = true, .half_contiguous_in = true } }) |mode| {
                for (mode_out.floats()[0 .. n * rows]) |*v| v.* = std.math.nan(f32);
                try b.begin();
                try b.matmulExpertsMode(weights, tensor, lists, chunk, k, if (mode.half_contiguous_in) x_half else x, columns, in_group, mode_out, rows, mode);
                try b.commit();
                for (0..n) |j| {
                    const dst = if (mode.contiguous_out) j else row_list[j];
                    const got = mode_out.floats()[dst * rows ..][0..rows];
                    const want = out.floats()[row_list[j] * rows ..][0..rows];
                    for (got, want) |g, w| if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(w))) {
                        std.debug.print("K-quant expert tile mode (contiguous_out {}, half_contiguous_in {}): encoding {d}, {d}x{d}, position {d}: {d} vs {d}\n", .{ mode.contiguous_out, mode.half_contiguous_in, encoding, rows, columns, j, g, w });
                        return error.MetalMismatch;
                    };
                }
            }
        }
    }
    std.debug.print("K-quant gathered experts (Q4_K, Q5_K, Q6_K; 16 experts, k 4; 1024x2048, 2048x512, 512x2048, 100x768), worst |difference| / sum|w*x|: matvec {e:.2}, generic matvec {e:.2} (bound 4e-6); 96-token chunk over the 64/32/16 buckets: half tile {e:.2} (bound 2e-4), generic tile {e:.2} (bound 4e-6), half vs generic {e:.2} (bound 2e-4); expert-order modes bit-identical\n", .{ worst[0].shown(), worst[1].shown(), worst[2].shown(), worst[3].shown(), worst[4].shown() });
}

/// `--experts-bench [CHUNK] [ENCODING]`: achieved bandwidth of the gathered
/// expert kernels on model shapes (128 experts, 8 selected; the 26B-A4B
/// shape is gate-up 1,408 × 2,816 and down 2,816 × 704 per expert, Q4_0):
/// GB/s of the **selected** experts' bytes per dispatch, 64 dispatches per
/// command buffer, best and mean of five, beside a dense matvec over the
/// same byte count (the rate a gathered kernel could at most reach); then
/// the prefill tiles over a chunk of CHUNK tokens (256 by default), the
/// bytes counted once per tile. ENCODING (a name, `Q4_K`) keeps only its
/// geometries.
fn expertsBench(alloc: std.mem.Allocator, chunk: usize, only: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    // Gemma 4 26B-A4B's Q4_0 experts, then Inkling 2's NVFP4 ones and its
    // Q8_0 ones (stored blocks 20-23); then the K-quants on a 2,048-wide
    // model with 512-wide experts and separate gate and up projections
    // (gate 512 × 2,048, down 2,048 × 512). Those with the flag also run
    // through the generic kernels.
    inline for (.{
        .{ "simple", 2, 2816, 704, false, true },
        .{ "nvfp4", 40, 2304, 1152, false, true },
        .{ "simple", 8, 2304, 1152, true, true },
        .{ "k-affine", 12, 2048, 512, true, false },
        .{ "k-affine", 13, 2048, 512, true, false },
        .{ "k-signed", 14, 2048, 512, true, false },
    }) |g| if (only == null or std.ascii.eqlIgnoreCase(only.?, inference.encoding.layout(g[1]).?.name)) {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ g[0] ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var sample: ?[]const u8 = null;
        for (fixtures.value.rows) |row| if (row.encoding == g[1]) {
            sample = row.bytes;
            break;
        };
        for ([_]bool{ false, true }) |generic| {
            if (generic and !g[4]) continue;
            backend.generic_only = generic;
            if (generic) std.debug.print("generic kernels:\n", .{});
            try expertsBenchGeometry(alloc, &backend, chunk, sample orelse return error.FixtureMissing, g[1], g[2], g[3], g[5]);
        }
        backend.generic_only = false;
    };
}

/// One geometry of `expertsBench`. `fused`: the gate and up projections are
/// one `2·ff × width` tensor; otherwise each is `ff × width`, the gate-up
/// cases measure one of them, and the chains run it twice (gate, then up).
fn expertsBenchGeometry(alloc: std.mem.Allocator, b: *Backend, chunk: usize, sample_bytes: []const u8, encoding: u32, width: usize, ff: usize, fused: bool) !void {
    const experts: usize = 128;
    const k: usize = 8;
    const gu_rows = if (fused) 2 * ff else ff;
    const gu_region = try tiledMatrixRows(alloc, sample_bytes, encoding, experts * gu_rows, width);
    defer alloc.free(gu_region);
    const down_region = try tiledMatrixRows(alloc, sample_bytes, encoding, experts * width, ff);
    defer alloc.free(down_region);
    const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = gu_rows, .columns = width, .bytes = gu_region };
    const down: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
    const gu_weights = try uploadBytes(b, gu_region);
    const down_weights = try uploadBytes(b, down_region);
    const indices = try b.create(k * 4);
    @memcpy(@as([*]u32, @ptrCast(@alignCast(indices.host)))[0..k], &[_]u32{ 3, 17, 40, 41, 77, 90, 100, 127 });
    const weights = try b.create(k * 4);
    for (weights.floats()) |*v| v.* = 0.125;
    const x = try b.create(width * 4);
    for (x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const gu_out = try b.create(k * 2 * ff * 4);
    const hidden = try b.create(k * ff * 4);
    const y = try b.create(k * width * 4);
    const out = try b.create(width * 4);
    const gu_bytes = @as(f64, @floatFromInt(gu_region.len / experts * k));
    const down_bytes = @as(f64, @floatFromInt(down_region.len / experts * k));
    // Dense equivalents: one matrix holding the selected experts' bytes.
    const dense_gu: inference.cpu.Matrix = .{ .encoding = encoding, .rows = k * gu_rows, .columns = width, .bytes = gu_region[0 .. gu_region.len / experts * k] };
    const dense_down: inference.cpu.Matrix = .{ .encoding = encoding, .rows = width, .columns = k * ff, .bytes = down_region[0 .. down_region.len / experts * k] };
    const dense_x = try b.create(k * ff * 4);
    for (dense_x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const dense_out = try b.create(k * 2 * ff * 4);
    // Prefill: a chunk routed by the router over random logits (at 256
    // tokens 2,048 slot rows, every expert touched, 16 rows per expert on
    // average), the lists built once; the bytes are what the tiles read,
    // one expert matrix per tile.
    if (chunk == 0 or chunk > 4096) return error.InvalidChunk;
    const n = chunk * k;
    const layout = Backend.expertListsLayout(n, experts);
    const logits = try b.create(chunk * experts * 4);
    var prng = std.Random.DefaultPrng.init(0x26b);
    for (logits.floats()) |*v| v.* = prng.random().floatNorm(f32);
    const chunk_indices = try b.create(n * 4);
    const chunk_weights = try b.create(n * 4);
    const lists = try b.create(layout.words * 4);
    const chunk_x = try b.create(chunk * width * 4);
    for (chunk_x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const chunk_gu_out = try b.create(n * 2 * ff * 4);
    const chunk_hidden = try b.create(n * ff * 4);
    const chunk_y = try b.create(n * width * 4);
    const chunk_out = try b.create(chunk * width * 4);
    try b.begin();
    try b.route(logits, experts, k, chunk, experts, chunk_indices, chunk_weights);
    try b.expertLists(chunk_indices, chunk, k, experts, lists);
    try b.commit();
    const tiles = @as([*]const u32, @ptrCast(@alignCast(lists.host)))[0];
    const tile_gu_bytes = @as(f64, @floatFromInt(gu_region.len / experts)) * @as(f64, @floatFromInt(tiles));
    const tile_down_bytes = @as(f64, @floatFromInt(down_region.len / experts)) * @as(f64, @floatFromInt(tiles));
    const Case = struct { name: []const u8, bytes: f64, which: enum { gate_up, down, chain, dense_gate_up, dense_down, prefill_gate_up, prefill_down, prefill_chain }, tokens: usize = 0 };
    var names: [5][64]u8 = undefined;
    // An unfused chain reads the gate-up shape twice (gate, then up).
    const gu_reads: f64 = if (fused) 1 else 2;
    const cases = [_]Case{
        .{ .name = try std.fmt.bufPrint(&names[0], "gathered {s} 8 × ({d}×{d})", .{ if (fused) "gate-up" else "gate", gu_rows, width }), .bytes = gu_bytes, .which = .gate_up },
        .{ .name = try std.fmt.bufPrint(&names[1], "gathered down 8 × ({d}×{d})", .{ width, ff }), .bytes = down_bytes, .which = .down },
        .{ .name = if (fused) "expert chain (gate-up, gelu, down, combine)" else "expert chain (gate, up, gelu, down, combine)", .bytes = gu_reads * gu_bytes + down_bytes, .which = .chain },
        .{ .name = try std.fmt.bufPrint(&names[3], "dense {d}×{d} (same bytes as {s})", .{ k * gu_rows, width, if (fused) "gate-up" else "gate" }), .bytes = gu_bytes, .which = .dense_gate_up },
        .{ .name = try std.fmt.bufPrint(&names[4], "dense {d}×{d} (same bytes as down)", .{ width, k * ff }), .bytes = down_bytes, .which = .dense_down },
        .{ .name = if (fused) "prefill gate-up tiles" else "prefill gate tiles", .bytes = tile_gu_bytes, .which = .prefill_gate_up, .tokens = chunk },
        .{ .name = "prefill down tiles", .bytes = tile_down_bytes, .which = .prefill_down, .tokens = chunk },
        .{ .name = "prefill chain (lists, tiles, gelu, combine)", .bytes = gu_reads * tile_gu_bytes + tile_down_bytes, .which = .prefill_chain, .tokens = chunk },
    };
    // The up projection's output: the second half of each fused-layout row.
    const gu_up = gu_out.slice(ff * 4, gu_out.len - ff * 4);
    const chunk_gu_up = chunk_gu_out.slice(ff * 4, chunk_gu_out.len - ff * 4);
    const rounds = 5;
    const repeats = 64;
    std.debug.print("encoding {d}: prefill chunk of {d} tokens: {d} slot rows in {d} tiles of 32 over {d} experts\n", .{ encoding, chunk, n, tiles, experts });
    std.debug.print("decode kernels: gate-up nu_{t}, down nu_{t}; prefill tiles: {s}\n", .{
        if (b.generic_only) .matvec_experts else Backend.expertMatvecKernel(encoding, width),
        if (b.generic_only) .matvec_experts else Backend.expertMatvecKernel(encoding, ff),
        if (b.matmulExpertsSpecialized(gu_weights, gate_up)) "half 64/32/16 buckets" else "generic F32 32x32",
    });
    std.debug.print("{s:<46} {s:>7} {s:>9} {s:>9}  rounds (GB/s of the selected experts' bytes)\n", .{ "case", "MB", "best", "mean" });
    for (cases) |case| {
        var best: f64 = 0;
        var total: f64 = 0;
        var best_seconds: f64 = std.math.inf(f64);
        var samples: [rounds]f64 = undefined;
        for (0..rounds + 2) |i| {
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| switch (case.which) {
                .gate_up => try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_out, 2 * ff),
                .down => try b.matvecExperts(down_weights, down, indices, k, hidden, ff, y, width),
                .chain => {
                    try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_out, 2 * ff);
                    if (!fused) try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_up, 2 * ff);
                    try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, k, 2 * ff, 2 * ff, ff);
                    try b.matvecExperts(down_weights, down, indices, k, hidden, ff, y, width);
                    try b.combineExperts(y, weights, indices, null, out, .{ .columns = width, .slots = k, .experts = experts, .in_stride = width, .out_stride = width });
                },
                .dense_gate_up => try b.matvec(gu_weights, dense_gu, x, dense_out),
                .dense_down => try b.matvec(down_weights, dense_down, dense_x, dense_out),
                .prefill_gate_up => try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_out, 2 * ff),
                .prefill_down => try b.matmulExperts(down_weights, down, lists, chunk, k, chunk_hidden, ff, 1, chunk_y, width),
                .prefill_chain => {
                    try b.expertLists(chunk_indices, chunk, k, experts, lists);
                    try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_out, 2 * ff);
                    if (!fused) try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_up, 2 * ff);
                    try b.geluMulRows(chunk_gu_out, chunk_gu_out.slice(ff * 4, chunk_gu_out.len - ff * 4), chunk_hidden, ff, n, 2 * ff, 2 * ff, ff);
                    try b.matmulExperts(down_weights, down, lists, chunk, k, chunk_hidden, ff, 1, chunk_y, width);
                    try b.combineExperts(chunk_y, chunk_weights, chunk_indices, null, chunk_out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
                },
            };
            try b.commit();
            const seconds = (b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats));
            const rate = case.bytes / 1e9 / seconds;
            if (i < 2) continue; // warm-up
            samples[i - 2] = rate;
            best = @max(best, rate);
            best_seconds = @min(best_seconds, seconds);
            total += rate;
        }
        std.debug.print("{s:<46} {d:>7.1} {d:>9.1} {d:>9.1} ", .{ case.name, case.bytes / 1e6, best, total / rounds });
        for (samples) |r| std.debug.print(" {d:.0}", .{r});
        if (case.tokens != 0) std.debug.print("  ({d:.0} us per chunk; {d:.0} tok/s if 30 such layers were the whole cost)", .{ best_seconds * 1e6, @as(f64, @floatFromInt(case.tokens)) / (best_seconds * 30) });
        std.debug.print("\n", .{});
    }
}

/// Merging must preserve each standalone reduction, including heterogeneous
/// encodings and the generic alignment fallback. Packed outputs also exercise
/// multiple byte offsets into one binding, as used by DeltaNet and KV state.
/// The tick fires while a long command buffer runs and stays silent for a
/// short one: 600 back-to-back matvecs over a 200 MB Q4_0 matrix hold the GPU
/// about 600 ms, past several intervals; a single one completes before the first.
/// A discarded recording runs none of its dispatches, leaves the backend
/// able to record again, and drops its profile entries; a backend destroyed
/// mid-recording returns instead of waiting on a buffer never committed.
/// `unwrap` releases the bridge's no-copy buffer: a stale handle to the
/// range fails its dispatch, the map forgets it, and the range wraps again
/// (at another length) for as many rounds as a long-lived server re-plans.
fn checkUnwrap(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const page = std.heap.pageSize();
    const memory = try std.heap.page_allocator.alloc(u8, 4 * page);
    defer std.heap.page_allocator.free(memory);
    @memset(memory, 0);
    const other = try b.create(page);
    const rounds = 1000;
    var last: ?Buffer = null;
    for (0..rounds) |i| {
        const bytes = memory[0 .. page * (1 + i % 3)];
        const wrapped = try b.wrap(bytes);
        if (last) |stale| if (stale.id == wrapped.id) return error.WrappedIdReused;
        b.unwrap(bytes);
        last = wrapped;
    }
    if (b.wrapped.count() != 0) return error.UnwrapKeptEntry;
    try b.begin();
    if (b.copy(other, last.?, page / 4)) |_| return error.UnwrappedBufferStillBound else |err| if (err != error.MetalExecutionFailed) return err;
    b.discard();
    std.debug.print("wrap/unwrap x{d}: each round's no-copy buffer released, a stale handle refused\n", .{rounds});
}

/// `metal.Created` releases every buffer it recorded when a plan's `init`
/// fails part way: each record allocation fails in turn, inside `topk`'s six
/// creations among them, and the backend's created bytes return to their
/// baseline every time.
fn checkCreated(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const base = b.created_bytes;
    var failures: usize = 0;
    var part_way: usize = 0;
    var index: usize = 0;
    while (true) : (index += 1) {
        var failing: std.testing.FailingAllocator = .init(alloc, .{ .fail_index = index, .resize_fail_index = index });
        var created: inference.metal.Created = .init(failing.allocator(), b);
        defer created.deinit();
        const made: ?anyerror = blk: {
            _ = created.create(256) catch |err| break :blk err;
            for (0..3) |_| _ = created.topk(16) catch |err| break :blk err;
            _ = created.create(64) catch |err| break :blk err;
            break :blk null;
        };
        if (made) |err| {
            if (err != error.OutOfMemory) return err;
            failures += 1;
            if (created.buffers.items.len > 0) part_way += 1;
            created.releaseAll();
            if (b.created_bytes != base) return error.CreatedLeaked;
            continue;
        }
        if (created.buffers.items.len != 20) return error.CreatedMiscounted;
        created.releaseAll();
        if (b.created_bytes != base) return error.CreatedLeaked;
        break;
    }
    if (part_way == 0) return error.CreatedNotExercised;
    std.debug.print("Created: {d} failed inits ({d} part way), every buffer released\n", .{ failures, part_way });
}

fn checkDiscard(alloc: std.mem.Allocator) !void {
    const count = 1024;
    for ([_]bool{ false, true }) |profiled| {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        const b = &backend;
        if (profiled) {
            var diagnostic: [512]u8 = @splat(0);
            try b.enableProfiling(64, &diagnostic);
        }
        const x = try b.create(count * 4);
        const y = try b.create(count * 4);
        @memset(x.floats(), 1);
        @memset(y.floats(), 1);
        b.discard(); // idle: a no-op
        try b.begin();
        for (0..8) |_| try b.add(x, y, count);
        b.discard();
        if (b.recording) return error.DiscardStillRecording;
        for (x.floats()) |v| if (v != 1) return error.DiscardedWorkRan;
        try b.begin();
        try b.add(x, y, count);
        try b.commit();
        for (x.floats()) |v| if (v != 2) return error.MetalMismatch;
        if (b.profile) |p| {
            var dispatches: u64 = 0;
            var totals = p.totals.valueIterator();
            while (totals.next()) |t| dispatches += t.dispatches;
            if (dispatches + p.unsampled != 1 or p.command_buffers != 1) return error.DiscardLeakedProfile;
        }
    }
    var backend = try openBackend(alloc);
    const x = try backend.create(count * 4);
    try backend.begin();
    try backend.add(x, x, count);
    backend.deinit();
    std.debug.print("discard: recorded work dropped, plain and profiled; deinit while recording returns\n", .{});
}

fn checkTick(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var sample_bytes: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 2) {
        sample_bytes = sample.bytes;
        break;
    };
    const rows: usize = 69632;
    const columns: usize = 5120;
    const region = try tiledMatrixRows(alloc, sample_bytes orelse return error.FixtureMissing, 2, rows, columns);
    defer alloc.free(region);
    const weights = try b.create(region.len);
    @memcpy(weights.host[0..region.len], region);
    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = 2, .bytes = region };
    const input = try b.create(columns * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(rows * 4);
    const Counter = struct {
        calls: usize = 0,
        fn tick(context: *anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.calls += 1;
        }
    };
    var counter: Counter = .{};
    b.tick = .{ .context = &counter, .call = Counter.tick };
    try b.begin();
    for (0..600) |_| try b.matvec(weights, matrix, input, output);
    try b.commit();
    const long_calls = counter.calls;
    counter.calls = 0;
    try b.begin();
    try b.matvec(weights, matrix, input, output);
    try b.commit();
    b.tick = null;
    std.debug.print("tick: {d} calls over 600 matvecs ({d:.0} ms of GPU time), {d} over one\n", .{ long_calls, b.gpuSeconds() * 1e3, counter.calls });
    if (long_calls < 4) return error.TickDidNotFire;
    if (counter.calls != 0) return error.TickFiredOnShortWait;
}

/// Records a merge, or checks that the backend declined it exactly when a
/// segment's specialized kernel is one `mergeDeclined` names (nothing is
/// recorded then). Returns whether the merge was recorded.
fn mergeOrDecline(b: *Backend, segments: []const Backend.Segment, input: Buffer, mode: Backend.SegmentMode) !bool {
    var expect_decline = false;
    if (!b.generic_only) for (segments) |s| {
        const kernel = Backend.specializedMatvec(s.matrix.encoding, s.weights.offset, s.matrix.bytes.len / s.matrix.rows, input.offset) orelse continue;
        expect_decline = expect_decline or Backend.mergeDeclined(kernel);
    };
    b.matvecSegments(segments, input, mode) catch |err| switch (err) {
        error.MergeDeclined => return if (expect_decline) false else error.UnexpectedMergeDecline,
        else => return err,
    };
    return if (expect_decline) error.MissingMergeDecline else true;
}

fn checkSegments(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const columns = 1280;
    const rows = 48;
    const input = try b.create(columns * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 23)) / 23 - 0.5;
    const packed_output = try b.create(24 * rows * 4); // one slice per fixture encoding
    var list: std.ArrayList(Backend.Segment) = .empty;
    defer list.deinit(alloc);
    inline for (.{ "simple", "k-affine", "k-signed", "iq", "ternary", "codebook", "five-bit", "nvfp4" }) |name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var seen: [256]bool = @splat(false);
        for (fixtures.value.rows) |sample| {
            if (seen[sample.encoding]) continue;
            seen[sample.encoding] = true;
            const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
            defer alloc.free(region);
            const weights = try uploadBytes(b, region);
            try list.append(alloc, .{ .weights = weights, .matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = weights.host[0..region.len] }, .output = packed_output.slice(list.items.len * rows * 4, rows * 4) });
        }
    }
    const expected = try b.create(rows * 4);
    const second = try b.create(rows * 4);
    for ([_]bool{ false, true }) |generic| {
        b.generic_only = generic;
        for (list.items, 0..) |s, i| {
            const next = list.items[(i + 1) % list.items.len];
            const third = list.items[(i + 2) % list.items.len];
            const fourth = list.items[(i + 3) % list.items.len];
            try b.begin();
            try b.matvec(s.weights, s.matrix, input, expected);
            const merged = try mergeOrDecline(b, &.{ s, next, third, fourth }, input, .plain);
            try b.commit();
            if (merged) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedMatvecMismatch;
            var up = next;
            up.output = s.output;
            try b.begin();
            try b.matvec(next.weights, next.matrix, input, second);
            try b.siluMul(expected, second, rows);
            const silu = try mergeOrDecline(b, &.{ s, up }, input, .silu_mul_pair);
            try b.commit();
            if (silu) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedSiluMismatch;
            try b.begin();
            try b.matvec(s.weights, s.matrix, input, expected);
            try b.matvec(next.weights, next.matrix, input, second);
            try b.geluMul(expected, second, rows);
            const gelu = try mergeOrDecline(b, &.{ s, up }, input, .gelu_mul_pair);
            try b.commit();
            if (gelu) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedGeluMismatch;
        }
    }
    b.generic_only = false;
    // Misaligned specialized weights must use the identical generic arithmetic.
    var s = list.items[0];
    for (list.items) |item| if (item.matrix.encoding == 12) {
        s = item;
        break;
    };
    const unaligned = try b.create(s.matrix.bytes.len + 8);
    @memcpy(unaligned.host[8..][0..s.matrix.bytes.len], s.matrix.bytes);
    s.weights = unaligned.slice(8, s.matrix.bytes.len);
    try b.begin();
    try b.matvec(s.weights, s.matrix, input, expected);
    try b.matvecSegments(&.{s}, input, .plain);
    try b.commit();
    for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedAlignmentMismatch;
    // Plain mode accepts non-16-multiple row counts (e.g. 24-row sink projections).
    {
        var tail = s;
        const row_stride = s.matrix.bytes.len / s.matrix.rows;
        tail.matrix.rows = 24;
        tail.matrix.bytes = s.matrix.bytes[0 .. 24 * row_stride];
        tail.weights = s.weights.slice(0, tail.matrix.bytes.len);
        try b.begin();
        try b.matvec(tail.weights, tail.matrix, input, expected.slice(0, 24 * 4));
        try b.matvecSegments(&.{tail}, input, .plain);
        try b.commit();
        for (tail.output.floats()[0..24], expected.floats()[0..24]) |got, want| if (got != want) return error.MergedMatvecMismatch;
    }
    // Rejections happen before recording work, so no begin/commit is required.
    var bad = s;
    bad.matrix.rows = 40;
    bad.matrix.bytes = s.matrix.bytes[0 .. 40 * (s.matrix.bytes.len / s.matrix.rows)];
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ bad, bad }, input, .silu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, s }, input, .plain));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{s}, input, .silu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{s}, input, .gelu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{}, input, .plain));
    bad = s;
    bad.output = input;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{bad}, input, .plain));
    bad = s;
    bad.output.len = 4;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{bad}, input, .plain));
    bad = s;
    bad.matrix.columns += 16;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, bad }, input, .plain));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, s, s, s, s }, input, .plain));
    // Four independent weights and outputs exceed the six non-input bindings.
    var too_many = [4]Backend.Segment{ list.items[0], list.items[1], list.items[2], list.items[3] };
    for (&too_many) |*entry| entry.output = try b.create(rows * 4);
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&too_many, input, .plain));
    // Three independent outputs use all seven data slots (attention layout).
    var three = [3]Backend.Segment{ list.items[0], list.items[1], list.items[2] };
    for (&three) |*entry| entry.output = try b.create(rows * 4);
    var diagnostic: [8192]u8 = @splat(0);
    try b.enableProfiling(16, &diagnostic);
    try b.begin();
    try b.matvecSegments(&three, input, .plain);
    try b.commit();
    const total = b.profile.?.totals.get(.{ .kernel = .matvec_segments, .encoding = null, .rows = 3 * rows, .columns = columns }) orelse return error.ProfileKeyMissing;
    const expected_bytes = three[0].matrix.bytes.len + three[1].matrix.bytes.len + three[2].matrix.bytes.len;
    if (total.dispatches != 1 or total.bytes != expected_bytes) return error.ProfileTotalsMismatch;
    for (three) |entry| {
        try b.begin();
        try b.matvec(entry.weights, entry.matrix, input, expected);
        try b.commit();
        for (entry.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedMatvecMismatch;
    }
}

/// The attention geometry Gemma 4 adds — the sliding window on prefill
/// chunks (`window`), 16 query heads of 512 channels over one KV head (the
/// 12B) or two (the 26B-A4B): the wide decode instantiation and the chunk
/// kernel's value-column splits — against the F64 CPU reference per query
/// row, both cache precisions (F16 over the rounded operands, as in 8d).
/// Scores are unscaled as in the model. For the window, the reference sees
/// only the cache rows `[pos + 1 − window, pos]` of each row.
/// `--hadamard-bench`: GPU time of the transforms one Bonsai token needs
/// at batch 1 — per layer the four rotated activations (5,120, 6,144,
/// 5,120, 17,408) over 64 layers plus the embedding inverse and the
/// output-head input — as 258 dispatches in one command buffer, best and
/// mean of five after two warm-ups; and the time per 1,024-block from a
/// 17,408-wide, 64-row dispatch. What the separate kernel costs a token,
/// against which any fusion is judged.
fn hadamardBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const data = try b.create(17408 * 64 * 4);
    for (data.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const signs = try b.create(17408 * 4);
    for (signs.floats(), 0..) |*s, i| s.* = if (i % 3 == 0) -1 else 1;
    const rounds = 5;
    var best: f64 = 1e9;
    var total: f64 = 0;
    for (0..rounds + 2) |i| {
        const before = b.gpuSeconds();
        try b.begin();
        try b.hadamard(data, signs, 5120, 1, 5120, true);
        for (0..64) |_| {
            for ([_]usize{ 5120, 6144, 5120, 17408 }) |width| try b.hadamard(data, signs, width, 1, width, false);
        }
        try b.hadamard(data, signs, 5120, 1, 5120, false);
        try b.commit();
        const ms = (b.gpuSeconds() - before) * 1e3;
        if (i < 2) continue;
        best = @min(best, ms);
        total += ms;
    }
    var block_best: f64 = 1e9;
    for (0..rounds + 2) |i| {
        const before = b.gpuSeconds();
        try b.begin();
        for (0..8) |_| try b.hadamard(data, signs, 17408, 64, 17408, false);
        try b.commit();
        const us = (b.gpuSeconds() - before) * 1e6 / (8 * 64 * 17);
        if (i < 2) continue;
        block_best = @min(block_best, us);
    }
    std.debug.print("hadamard: one token's 258 transforms (64 x {{5120, 6144, 5120, 17408}} + 2 x 5120, 2,197,504 elements) best {d:.3} ms, mean {d:.3} ms over {d} command buffers; {d:.3} us per 1,024-block in a 64-row 17,408-wide dispatch\n", .{ best, total / rounds, rounds, block_best });
}

/// The Hadamard transform against `cpu.hadamard` on the model's three widths
/// over strided rows, forward and inverse, and the round trip; F32
/// butterflies against the F64 reference within rounding.
fn checkHadamard(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    var prng = std.Random.DefaultPrng.init(0x4ada);
    const random = prng.random();
    const rows: usize = 3;
    var worst: check_stats.Worst = .{};
    for ([_]usize{ 5120, 6144, 17408 }) |width| {
        const stride = width + 64;
        const signs = try alloc.alloc(f32, width);
        defer alloc.free(signs);
        for (signs) |*s| s.* = if (random.boolean()) 1 else -1;
        const original = try alloc.alloc(f32, rows * stride);
        defer alloc.free(original);
        for (original) |*x| x.* = random.float(f32) * 4 - 2;
        const expected = try alloc.dupe(f32, original);
        defer alloc.free(expected);
        for (0..rows) |r| try inference.cpu.hadamard.forward(expected[r * stride ..][0..width], signs, Backend.hadamard_block);
        const data = try upload(b, original);
        const sign_buffer = try upload(b, signs);
        try b.begin();
        try b.hadamard(data, sign_buffer, width, rows, stride, false);
        try b.commit();
        for (0..rows) |r| for (0..stride) |c| {
            const got = data.floats()[r * stride + c];
            const want = expected[r * stride + c];
            // Ten F32 butterfly stages over values up to 2 in magnitude, against F64.
            if (c < width) worst.observe(@abs(@as(f64, got) - want));
            try expectClose("hadamard forward", got, want, 3e-5);
        };
        try b.begin();
        try b.hadamard(data, sign_buffer, width, rows, stride, true);
        try b.commit();
        for (data.floats(), original) |got, want| try expectClose("hadamard round trip", got, want, 3e-5);
        // The inverse alone against the CPU (the embedding path).
        @memcpy(data.floats(), original);
        for (0..rows) |r| try inference.cpu.hadamard.inverse(expected[r * stride ..][0..width], signs, Backend.hadamard_block);
        @memcpy(expected[0..], original);
        for (0..rows) |r| try inference.cpu.hadamard.inverse(expected[r * stride ..][0..width], signs, Backend.hadamard_block);
        try b.begin();
        try b.hadamard(data, sign_buffer, width, rows, stride, true);
        try b.commit();
        for (data.floats(), expected) |got, want| try expectClose("hadamard inverse", got, want, 3e-5);
        if (b.hadamard(data, sign_buffer, width - 64, rows, stride, false)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.hadamard(data.slice(4, data.len - 4), sign_buffer, width, rows, stride, false)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    std.debug.print("Hadamard transform vs cpu.hadamard on 5,120 / 6,144 / 17,408 over strided rows, forward, inverse, and the round trip: max abs {e:.3} (bound 3e-5)\n", .{worst.shown()});
}

/// The row gather on the Bonsai value-head regrouping (48 heads of 128,
/// tiled `rep * 16 + nk` to grouped `nk * 3 + rep`) over strided rows,
/// exact, plus the overlap and map-size refusals.
fn checkGatherRows(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const width: usize = 128;
    const groups: usize = 48;
    const rows: usize = 3;
    const in_stride = groups * width + 64;
    const out_stride = groups * width + 128;
    var map: [48]u32 = undefined;
    for (&map, 0..) |*m, g| m.* = @intCast((g % 3) * 16 + g / 3);
    const src = try alloc.alloc(f32, rows * in_stride);
    defer alloc.free(src);
    for (src, 0..) |*x, i| x.* = @floatFromInt(i);
    const src_buffer = try upload(b, src);
    const dst_buffer = try b.create(rows * out_stride * 4);
    @memset(dst_buffer.floats(), -1);
    const map_buffer = try uploadBytes(b, std.mem.sliceAsBytes(&map));
    try b.begin();
    try b.gatherRows(dst_buffer, src_buffer, map_buffer, width, groups, rows, in_stride, out_stride);
    try b.commit();
    for (0..rows) |r| for (0..out_stride) |c| {
        const got = dst_buffer.floats()[r * out_stride + c];
        const want: f32 = if (c < groups * width) src[r * in_stride + map[c / width] * width + c % width] else -1;
        if (got != want) {
            std.debug.print("gather rows: row {d} column {d} got {d} want {d}\n", .{ r, c, got, want });
            return error.MetalMismatch;
        }
    };
    if (b.gatherRows(src_buffer, src_buffer, map_buffer, width, groups, rows, in_stride, in_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.gatherRows(dst_buffer, src_buffer, map_buffer.slice(0, 47 * 4), width, groups, rows, in_stride, out_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.gatherRows(dst_buffer, src_buffer, map_buffer, width, groups, rows, groups * width - 1, out_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    std.debug.print("row gather on the 48-head regrouping over strided rows: exact; overlap, short map, and short stride refused\n", .{});
}

/// Bidirectional attention over one window's row slice of shared q/k/v
/// buffers whose other rows are NaN, against F64 attention over the window
/// alone, on both kernels an image encoder uses: `attentionFull` (Qwen3-VL)
/// and `attentionChunk` with the window as its span (Muse Glimmer's
/// windows). Output rows outside the window keep their sentinel, except the
/// chunk kernel's padding rows up to the next multiple of 8.
fn checkWindowAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const heads: usize = 2;
    const width: usize = 96;
    const stride = heads * width;
    const total: usize = 70;
    const begin: usize = 23;
    const count: usize = 33;
    var prng = std.Random.DefaultPrng.init(0x3a11);
    const random = prng.random();
    var host: [3][]f32 = undefined;
    for (&host) |*h| {
        h.* = try alloc.alloc(f32, total * stride);
        for (h.*, 0..) |*x, i| x.* = if (i / stride >= begin and i / stride < begin + count) random.floatNorm(f32) else std.math.nan(f32);
    }
    defer for (host) |h| alloc.free(h);
    const q = try upload(b, host[0]);
    const k = try upload(b, host[1]);
    const v = try upload(b, host[2]);
    const out = try b.create(total * stride * 4);
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, width)));
    const offset = begin * stride * 4;
    const len = count * stride * 4;
    const padded_len = Backend.attentionChunkRows(count) * stride * 4;
    var scores: [count]f64 = undefined;
    for ([_]bool{ false, true }) |chunk| {
        @memset(out.floats(), -7);
        try b.begin();
        if (chunk)
            try b.attentionChunk(k.slice(offset, len), v.slice(offset, len), q.slice(offset, padded_len), out.slice(offset, padded_len), .{ .query_heads = heads, .kv_heads = heads, .key_width = width, .value_width = width, .position = 0, .count = count, .q_stride = stride, .out_stride = stride, .scale = scale, .span = .{ .begin = 0, .end = count } })
        else
            try b.attentionFull(q.slice(offset, len), k.slice(offset, len), v.slice(offset, len), out.slice(offset, len), .{ .heads = heads, .width = width, .rows = count, .q_stride = stride, .kv_stride = stride, .out_stride = stride, .scale = scale });
        try b.commit();
        const padding_end = begin + if (chunk) Backend.attentionChunkRows(count) else count;
        var worst: check_stats.Worst = .{};
        for (0..total) |row| for (0..heads) |h| {
            const got = out.floats()[row * stride + h * width ..][0..width];
            if (row < begin or row >= padding_end) {
                for (got) |x| if (x != -7) return error.MetalMismatch;
                continue;
            }
            if (row >= begin + count) continue;
            var max: f64 = -std.math.inf(f64);
            for (0..count) |j| {
                var dot: f64 = 0;
                for (0..width) |d| dot += @as(f64, host[0][row * stride + h * width + d]) * host[1][(begin + j) * stride + h * width + d];
                scores[j] = dot * scale;
                max = @max(max, scores[j]);
            }
            var sum: f64 = 0;
            for (&scores) |*x| {
                x.* = @exp(x.* - max);
                sum += x.*;
            }
            for (got, 0..) |x, d| {
                var want: f64 = 0;
                for (0..count) |j| want += scores[j] * host[2][(begin + j) * stride + h * width + d];
                worst.observe(@abs(want / sum - x));
            }
        };
        if (!worst.within(1e-5)) {
            std.debug.print("window attention ({s}): worst |difference| {e:.3}\n", .{ if (chunk) "chunk" else "full", worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("window attention ({s}) on a {d}-row slice of 96-wide heads, NaN outside it, vs F64: worst |difference| {e:.3} (bound 1e-5); rows outside untouched\n", .{ if (chunk) "chunk span" else "full", count, worst.shown() });
    }
}

/// Bidirectional attention over three packed sequences (lengths 1, 37, and
/// 90) of 64-wide heads in one fused q|k|v row, full and within windows 0,
/// 3, and 64, against F64 attention over each row's visible keys. Rows past
/// the batch are NaN (a bounds bug reads them); output rows past it keep
/// their sentinel.
fn checkSegmentAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const heads: usize = 3;
    const width: usize = 64;
    const row_floats = heads * width;
    const stride = 3 * row_floats;
    const lengths = [_]usize{ 1, 37, 90 };
    const rows: usize = 1 + 37 + 90;
    const total = rows + 5;
    var prng = std.Random.DefaultPrng.init(0x5e65);
    const random = prng.random();
    const host = try alloc.alloc(f32, total * stride);
    defer alloc.free(host);
    for (host, 0..) |*x, i| x.* = if (i / stride < rows) random.floatNorm(f32) else std.math.nan(f32);
    const qkv = try upload(b, host);
    const out = try b.create(total * row_floats * 4);
    const bounds = try b.create(rows * 8);
    const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * rows];
    var begin: usize = 0;
    for (lengths) |len| {
        for (begin..begin + len) |r| {
            pairs[2 * r] = @intCast(begin);
            pairs[2 * r + 1] = @intCast(begin + len);
        }
        begin += len;
    }
    const scale: f32 = 0.125;
    var scores: [rows]f64 = undefined;
    for ([_]?usize{ null, 0, 3, 64 }) |window| {
        @memset(out.floats(), -7);
        try b.begin();
        try b.attentionSegments(qkv, qkv.slice(row_floats * 4, qkv.len - row_floats * 4), qkv.slice(2 * row_floats * 4, qkv.len - 2 * row_floats * 4), out, bounds, .{ .heads = heads, .width = width, .rows = rows, .q_stride = stride, .kv_stride = stride, .out_stride = row_floats, .scale = scale, .window = window });
        try b.commit();
        var worst: check_stats.Worst = .{};
        for (0..total) |i| for (0..heads) |h| {
            const got = out.floats()[i * row_floats + h * width ..][0..width];
            if (i >= rows) {
                for (got) |x| if (x != -7) return error.MetalMismatch;
                continue;
            }
            const lo = if (window) |w| @max(pairs[2 * i], i -| w) else pairs[2 * i];
            const hi = if (window) |w| @min(pairs[2 * i + 1], i + w + 1) else pairs[2 * i + 1];
            var max: f64 = -std.math.inf(f64);
            for (lo..hi) |j| {
                var dot: f64 = 0;
                for (0..width) |d| dot += @as(f64, host[i * stride + h * width + d]) * host[j * stride + row_floats + h * width + d];
                scores[j] = dot * scale;
                max = @max(max, scores[j]);
            }
            var sum: f64 = 0;
            for (scores[lo..hi]) |*x| {
                x.* = @exp(x.* - max);
                sum += x.*;
            }
            for (got, 0..) |x, d| {
                var want: f64 = 0;
                for (lo..hi) |j| want += scores[j] * host[j * stride + 2 * row_floats + h * width + d];
                worst.observe(@abs(want / sum - x));
            }
        };
        if (!worst.within(1e-5)) {
            std.debug.print("segment attention (window {?d}): worst |difference| {e:.3}\n", .{ window, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("segment attention over packed sequences of 1/37/90 rows, window {?d}, NaN past the batch, vs F64: worst |difference| {e:.3} (bound 1e-5)\n", .{ window, worst.shown() });
    }
    if (b.attentionSegments(qkv, qkv, qkv, out, bounds.slice(0, 8), .{ .heads = heads, .width = width, .rows = rows, .q_stride = stride, .kv_stride = stride, .out_stride = row_floats, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}

/// Grouped-query segments attention against F64 attention over each row's
/// visible keys: EmbeddingGemma 2's geometries (4 query heads; 2 KV heads of 256
/// within window 512, or 1 KV head of 512 over everything) at scale 1, from
/// one row to 8192, and packed batches. Key rows past the batch and query
/// rows in the padding are NaN, so an out-of-range read shows in the output.
/// The bound is F32 score rounding: unit-variance 512-wide heads at scale 1
/// give scores of standard deviation about 22.
fn checkGroupedSegmentAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const Geometry = struct { kv_heads: usize, width: usize, window: ?usize };
    const sliding: Geometry = .{ .kv_heads = 2, .width = 256, .window = 512 };
    const global: Geometry = .{ .kv_heads = 1, .width = 512, .window = null };
    const Case = struct { geometry: Geometry, lengths: []const usize };
    const cases = [_]Case{
        .{ .geometry = sliding, .lengths = &.{1} },
        .{ .geometry = global, .lengths = &.{1} },
        .{ .geometry = sliding, .lengths = &.{ 1, 37, 300, 513, 1100 } },
        .{ .geometry = global, .lengths = &.{ 5, 256, 256, 1, 700 } },
        .{ .geometry = sliding, .lengths = &.{8192} },
        .{ .geometry = global, .lengths = &.{8192} },
    };
    const heads = 4;
    var prng = std.Random.DefaultPrng.init(0x6a5e);
    const random = prng.random();
    for (cases) |case| {
        const g = case.geometry;
        // Each sequence padded to 8 rows by a segment of its own, as the plan packs them.
        var rows: usize = 0;
        for (case.lengths) |len| rows += std.mem.alignForward(usize, len, 8);
        const padded = Backend.attentionChunkRows(rows);
        const q_floats = heads * g.width;
        const kv_floats = g.kv_heads * g.width;
        const q = try alloc.alloc(f32, padded * q_floats);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, (rows + 8) * kv_floats);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, (rows + 8) * kv_floats);
        defer alloc.free(v);
        for (q, 0..) |*x, i| x.* = if (i / q_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
        for (k, v, 0..) |*x, *y, i| {
            x.* = if (i / kv_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
            y.* = if (i / kv_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
        }
        const qb = try upload(b, q);
        const kb = try upload(b, k);
        const vb = try upload(b, v);
        const out = try b.create(padded * q_floats * 4);
        const bounds = try b.create(rows * 8);
        const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * rows];
        var begin: usize = 0;
        for (case.lengths) |len| {
            const end = begin + std.mem.alignForward(usize, len, 8);
            for (begin..end) |r| {
                pairs[2 * r] = @intCast(if (r < begin + len) begin else begin + len);
                pairs[2 * r + 1] = @intCast(if (r < begin + len) begin + len else end);
            }
            begin = end;
        }
        const tiles = try b.create(rows / 8 * @sizeOf(Backend.AttentionTile));
        const list: []Backend.AttentionTile = @as([*]Backend.AttentionTile, @ptrCast(@alignCast(tiles.host)))[0 .. rows / 8];
        var tile_count: usize = 0;
        begin = 0;
        for (case.lengths) |len| {
            const end = begin + std.mem.alignForward(usize, len, 8);
            try Backend.attentionTiles(pairs, rows, g.window, begin, end - begin, list, &tile_count);
            begin = end;
        }
        // A small score buffer on the long cases, so they run in several chunks.
        const capacity: usize = if (rows > 2048) 4 << 20 else 64 << 20;
        var chunks: [256]Backend.AttentionChunk = undefined;
        const chunk_count = try Backend.chunkTiles(list[0..tile_count], heads, capacity, &chunks);
        const strips = try b.create(capacity * 4);
        try b.begin();
        for (chunks[0..chunk_count]) |chunk| try b.attentionSegmentsGrouped(qb, kb, vb, out, bounds, tiles.slice(chunk.first * @sizeOf(Backend.AttentionTile), chunk.count * @sizeOf(Backend.AttentionTile)), chunk, strips, .{ .query_heads = heads, .kv_heads = g.kv_heads, .width = g.width, .rows = rows, .q_stride = q_floats, .kv_stride = kv_floats, .out_stride = q_floats, .scale = 1, .window = g.window });
        try b.commit();
        // F64 over every row of a short batch, every 61st row of a long one.
        const step: usize = if (rows > 2048) 61 else 1;
        const scores = try alloc.alloc(f64, rows);
        defer alloc.free(scores);
        var worst: check_stats.Worst = .{};
        var seq_begin: usize = 0;
        var seq_end: usize = case.lengths[0];
        var seq: usize = 0;
        var i: usize = 0;
        while (i < rows) : (i += step) {
            while (i >= std.mem.alignForward(usize, seq_end, 8) and seq + 1 < case.lengths.len) {
                seq_begin = std.mem.alignForward(usize, seq_end, 8);
                seq += 1;
                seq_end = seq_begin + case.lengths[seq];
            }
            if (i >= seq_end) continue; // padding rows
            const lo = if (g.window) |w| @max(seq_begin, i -| w) else seq_begin;
            const hi = if (g.window) |w| @min(seq_end, i + w + 1) else seq_end;
            for (0..heads) |h| {
                const kvh = h / (heads / g.kv_heads);
                const qi = q[i * q_floats + h * g.width ..][0..g.width];
                var max: f64 = -std.math.inf(f64);
                for (lo..hi) |j| {
                    var dot: f64 = 0;
                    for (qi, k[j * kv_floats + kvh * g.width ..][0..g.width]) |x, y| dot += @as(f64, x) * y;
                    scores[j] = dot;
                    max = @max(max, dot);
                }
                var sum: f64 = 0;
                for (scores[lo..hi]) |*x| {
                    x.* = @exp(x.* - max);
                    sum += x.*;
                }
                for (out.floats()[i * q_floats + h * g.width ..][0..g.width], 0..) |got, d| {
                    var want: f64 = 0;
                    for (lo..hi) |j| want += scores[j] * v[j * kv_floats + kvh * g.width + d];
                    worst.observe(@abs(want / sum - got));
                }
            }
        }
        if (!worst.within(2e-4)) {
            std.debug.print("grouped segment attention ({d} KV heads of {d}, lengths {any}): worst |difference| {e:.3}\n", .{ g.kv_heads, g.width, case.lengths, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("grouped segment attention, {d} KV heads of {d}, window {?d}, lengths {any}, {d} chunks, vs F64 (every {d}th row): worst |difference| {e:.3} (bound 2e-4)\n", .{ g.kv_heads, g.width, g.window, case.lengths, chunk_count, step, worst.shown() });
        for ([_]Buffer{ qb, kb, vb, out, bounds, tiles, strips }) |buffer| try b.release(buffer);
    }
    // Bad shapes and a tile list whose tiles overlap are refused.
    const small = try b.create(64 * 1024);
    defer b.release(small) catch {};
    var bad_tiles = [_]Backend.AttentionTile{ .{ .first = 0, .rows = 16, .key_lo = 0, .span = 32, .offset = 0 }, .{ .first = 8, .rows = 8, .key_lo = 0, .span = 32, .offset = 512 } };
    const t = try b.create(@sizeOf(@TypeOf(bad_tiles)));
    @memcpy(t.host[0..@sizeOf(@TypeOf(bad_tiles))], std.mem.asBytes(&bad_tiles));
    const qkv = try b.create(16 * 64 * 4);
    const o = try b.create(16 * 64 * 4);
    const chunk: Backend.AttentionChunk = .{ .first = 0, .count = 2, .head_stride = 768, .max_span = 32 };
    const ok: Backend.AttentionSegmentsGroupedShape = .{ .query_heads = 1, .kv_heads = 1, .width = 64, .rows = 16, .q_stride = 64, .kv_stride = 64, .out_stride = 64, .scale = 1 };
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, ok));
    var odd = ok;
    odd.kv_heads = 3;
    odd.query_heads = 4;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, odd));
    var wide = ok;
    wide.width = 576;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, wide));
    var ragged = ok;
    ragged.width = 68;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, ragged));
}

/// The vision encoders' attention (`vision.attention_metal.Spans`) against
/// F64 attention over each row's window: the E4B's 64-wide heads over its
/// 6,084 patches at scale 1 (several score chunks), Qwen3-VL's 72-wide and
/// Muse Glimmer's 96-wide heads (widths that are not a multiple of 64) over
/// one window and over windows of uneven lengths, rows not a multiple of 8.
/// Key rows past the patches and query rows in the padding are NaN; the
/// padding rows' output must come out zero.
fn checkVisionSpanAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const attention = inference.vision.attention_metal;
    const W = attention.Window;
    const Case = struct { heads: usize, width: usize, rows: usize, scale: f32, windows: []const W, step: usize };
    const cases = [_]Case{
        .{ .heads = 12, .width = 64, .rows = 6084, .scale = 1, .windows = &.{.{ .begin = 0, .count = 6084 }}, .step = 61 },
        .{ .heads = 4, .width = 72, .rows = 1003, .scale = 1.0 / @sqrt(72.0), .windows = &.{.{ .begin = 0, .count = 1003 }}, .step = 1 },
        .{ .heads = 4, .width = 96, .rows = 1003, .scale = 1.0 / @sqrt(96.0), .windows = &.{ .{ .begin = 0, .count = 300 }, .{ .begin = 300, .count = 1 }, .{ .begin = 301, .count = 517 }, .{ .begin = 818, .count = 185 } }, .step = 1 },
        .{ .heads = 4, .width = 72, .rows = 13, .scale = 1.0 / @sqrt(72.0), .windows = &.{ .{ .begin = 0, .count = 5 }, .{ .begin = 5, .count = 8 } }, .step = 1 },
    };
    var created: usize = 0;
    var spans = try attention.Spans.init(alloc, b, 8192, &created);
    defer spans.deinit(alloc);
    const scores_buffer = try b.create(attention.score_capacity * 4);
    defer b.release(scores_buffer) catch {};
    var prng = std.Random.DefaultPrng.init(0x715e);
    const random = prng.random();
    for (cases) |case| {
        const row_floats = case.heads * case.width;
        const padded = Backend.attentionChunkRows(case.rows);
        const q = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(v);
        for (q, k, v, 0..) |*x, *y, *z, i| {
            const real = i / row_floats < case.rows;
            x.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
            y.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
            z.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
        }
        const qb = try upload(b, q);
        const kb = try upload(b, k);
        const vb = try upload(b, v);
        const out = try b.create(padded * row_floats * 4);
        @memset(out.floats(), std.math.nan(f32));
        try spans.plan(case.windows, case.rows, case.heads);
        try b.begin();
        try spans.attend(b, qb, kb, vb, out, scores_buffer, .{ .width = case.width, .q_stride = row_floats, .kv_stride = row_floats, .out_stride = row_floats, .scale = case.scale });
        try b.commit();
        const got = out.floats();
        for (got[case.rows * row_floats .. padded * row_floats]) |x| if (x != 0) {
            std.debug.print("vision span attention: a padding row holds {d}\n", .{x});
            return error.MetalMismatch;
        };
        const scores = try alloc.alloc(f64, case.rows);
        defer alloc.free(scores);
        var worst: check_stats.Worst = .{};
        var i: usize = 0;
        while (i < case.rows) : (i += case.step) {
            var lo: usize = 0;
            var hi: usize = 0;
            for (case.windows) |w| if (i >= w.begin and i < w.begin + w.count) {
                lo = w.begin;
                hi = w.begin + w.count;
            };
            for (0..case.heads) |h| {
                const qi = q[i * row_floats + h * case.width ..][0..case.width];
                var max: f64 = -std.math.inf(f64);
                for (lo..hi) |j| {
                    var dot: f64 = 0;
                    for (qi, k[j * row_floats + h * case.width ..][0..case.width]) |x, y| dot += @as(f64, x) * y;
                    scores[j] = dot * case.scale;
                    max = @max(max, scores[j]);
                }
                var sum: f64 = 0;
                for (scores[lo..hi]) |*x| {
                    x.* = @exp(x.* - max);
                    sum += x.*;
                }
                for (got[i * row_floats + h * case.width ..][0..case.width], 0..) |x, d| {
                    var want: f64 = 0;
                    for (lo..hi) |j| want += scores[j] * v[j * row_floats + h * case.width + d];
                    worst.observe(@abs(want / sum - x));
                }
            }
        }
        if (!worst.within(2e-4)) {
            std.debug.print("vision span attention ({d} heads of {d}, {d} rows, {d} windows): worst |difference| {e:.3}\n", .{ case.heads, case.width, case.rows, case.windows.len, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("vision span attention, {d} heads of {d}, {d} rows in {d} windows, {d} chunks, vs F64 (every {d}th row): worst |difference| {e:.3} (bound 2e-4), padding rows zero\n", .{ case.heads, case.width, case.rows, case.windows.len, spans.chunk_count, case.step, worst.shown() });
        for ([_]Buffer{ qb, kb, vb, out }) |buffer| try b.release(buffer);
    }
    // Windows that leave a gap or overrun the rows are refused.
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{ .{ .begin = 0, .count = 4 }, .{ .begin = 5, .count = 4 } }, 9, 4));
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{.{ .begin = 0, .count = 10 }}, 9, 4));
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{.{ .begin = 0, .count = 8 }}, 9, 4));
}

/// The exact-GELU gate over the two halves of strided fused rows against
/// `cpu.geluErf(a) · g`, tails included.
fn checkGeluErfRows(alloc: std.mem.Allocator, b: *Backend) !void {
    const width: usize = 72;
    const rows: usize = 5;
    const in_stride = 2 * width + 8;
    var prng = std.Random.DefaultPrng.init(0x9e1);
    const random = prng.random();
    const host = try alloc.alloc(f32, rows * in_stride);
    defer alloc.free(host);
    for (host) |*x| x.* = random.floatNorm(f32) * 4;
    host[0] = 60;
    host[1] = -60;
    host[2] = 0;
    const input = try upload(b, host);
    const out = try b.create(rows * width * 4);
    try b.begin();
    try b.geluErfMulRows(input, input.slice(width * 4, input.len - width * 4), out, width, rows, in_stride, in_stride, width);
    try b.commit();
    for (0..rows) |r| for (0..width) |i| {
        const gelu = inference.cpu.geluErf(host[r * in_stride + i]);
        const gate = host[r * in_stride + width + i];
        // gelu_erf's own bound, scaled by the gate it multiplies.
        try expectClose("gelu_erf_mul_rows", out.floats()[r * width + i], gelu * gate, 1e-6 * @max(1, @abs(gelu)) * @max(1, @abs(gate)));
    };
    if (b.geluErfMulRows(input, input, input, width, rows, in_stride, in_stride, in_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    std.debug.print("exact-GELU gate over strided fused rows vs the CPU: within gelu_erf's bound times the gate; an aliased output refused\n", .{});
}

fn checkWindowedAndWideAttention(alloc: std.mem.Allocator, b: *Backend, reuse: bool) !void {
    const saved_max_rows = b.attention_reuse_max_rows;
    defer b.attention_reuse_max_rows = saved_max_rows;
    b.attention_reuse_max_rows = 0; // the row-split branch must not route to the reuse body
    var prng = std.Random.DefaultPrng.init(0x6e44a);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const global: Geometry = .{ .qh = 16, .kvh = 1, .hd = 512 };
    const global_two: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const projector: Geometry = .{ .qh = 16, .kvh = 16, .hd = 72 };
    const Case = struct { g: Geometry, position: usize, count: usize, window: usize, half: bool, span: Backend.Span = .{}, sample: usize = 1 };
    // Chunk cases: a window entirely before the chunk, a window opening
    // inside the chunk, a tiny window with fully hidden key tiles (the −∞
    // guard), and the wide geometries without a window (two value splits).
    // Then Gemma's image span (row-split body only): inside a long chunk
    // with poisoned rows after it, longer than a tiny window (keys above a
    // span row are not windowed), in F16, and a whole projector patch set
    // as one span (72-wide heads, no window).
    const cases = [_]Case{
        .{ .g = sliding, .position = 900, .count = 300, .window = 1024, .half = false, .span = .{ .begin = 40, .end = 260 } },
        .{ .g = sliding, .position = 0, .count = 40, .window = 8, .half = false, .span = .{ .begin = 4, .end = 36 } },
        .{ .g = sliding, .position = 33, .count = 70, .window = 8, .half = true, .span = .{ .begin = 10, .end = 64 } },
        .{ .g = projector, .position = 0, .count = 200, .window = 0, .half = false, .span = .{ .begin = 0, .end = 200 } },
        // The largest SigLIP patch set Gemma 4 feeds it, every 97th row compared.
        .{ .g = projector, .position = 0, .count = 9900, .window = 0, .half = false, .span = .{ .begin = 0, .end = 9900 }, .sample = 97 },
        .{ .g = sliding, .position = 1023, .count = 256, .window = 1024, .half = false },
        .{ .g = sliding, .position = 900, .count = 300, .window = 1024, .half = false },
        .{ .g = sliding, .position = 0, .count = 40, .window = 8, .half = false },
        .{ .g = sliding, .position = 33, .count = 70, .window = 8, .half = true },
        .{ .g = sliding, .position = 1023, .count = 64, .window = 1024, .half = true },
        .{ .g = global, .position = 5, .count = 37, .window = 0, .half = false },
        .{ .g = global, .position = 300, .count = 40, .window = 0, .half = true },
        .{ .g = global_two, .position = 7, .count = 41, .window = 0, .half = false },
        .{ .g = global_two, .position = 300, .count = 40, .window = 0, .half = true },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    var span_rows: usize = 0;
    for (cases) |case| {
        if (reuse and case.span.end != 0) continue;
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create(total * kvw * 4);
        const v32 = try b.create(total * kvw * 4);
        const q32 = try b.create(rows * qw * 4);
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        // Rows after the span: keys that would dominate and values far off,
        // so a span row that saw one would miss by far more than the bound.
        if (case.span.end != 0 and !case.half) for (case.position + case.span.end..total) |r| {
            for (k32.floats()[r * kvw ..][0..kvw]) |*k| k.* *= 4;
            for (v32.floats()[r * kvw ..][0..kvw]) |*v| v.* = 20;
        };
        const out = try b.create(rows * qw * 4);
        for (out.floats()) |*o| o.* = std.math.nan(f32);
        var keys = k32;
        var values = v32;
        var queries = q32;
        if (case.half) {
            keys = try b.create(total * kvw * 2);
            values = try b.create(total * kvw * 2);
            queries = try b.create(rows * qw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = total * kvw }, .{ .dst = values, .src = v32, .count = total * kvw } });
            try b.packHalf(&.{.{ .dst = queries, .src = q32, .count = rows * qw }});
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 }, .{ .h = queries, .f = q32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        try b.begin();
        if (reuse) {
            try b.attentionChunkReuse(keys, values, queries, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window });
        } else {
            try b.attentionChunk(keys, values, queries, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window, .span = case.span });
        }
        try b.commit();
        span_rows += case.span.end - case.span.begin;
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        var t: usize = 0;
        while (t < case.count) : (t += case.sample) {
            const pos = case.position + t;
            const lo = if (case.window != 0 and pos + 1 > case.window) pos + 1 - case.window else 0;
            const in_span = t >= case.span.begin and t < case.span.end;
            const visible = (if (in_span) case.position + case.span.end else pos + 1) - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q32.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw ..][0 .. visible * kvw], .values = v32.floats()[lo * kvw ..][0 .. visible * kvw] }, expected, scratch);
            for (expected, out.floats()[t * qw ..][0..qw]) |e, a| {
                const d = @abs(a - e);
                if (case.half) worst_f16.observe(d) else worst_f32.observe(d);
                // Relative past 1: rows after a span average the poisoned values.
                expectClose(if (case.half) "windowed/wide half chunk attention" else "windowed/wide chunk attention", a, e, if (case.half) 2e-3 else 1e-5 * @max(1, @abs(e))) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, window {d}, span {d}..{d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window, case.span.begin, case.span.end, t });
                    return err;
                };
            }
        }
    }
    std.debug.print("Windowed and wide chunk attention ({s} body) vs CPU F64 per row: F32 max abs {e:.3} (bound 1e-5, relative past 1), F16 over the rounded operands {e:.3} (bound 2e-3); {d} rows in bidirectional spans\n", .{ if (reuse) "register-reuse" else "row-split", worst_f32.shown(), worst_f16.shown(), span_rows });
    if (!reuse) {
        // Contract: a span past the chunk, inverted, or on the reuse body is refused.
        const any = try b.create(1 << 20);
        const shape: Backend.AttentionChunkShape = .{ .query_heads = 16, .kv_heads = 8, .key_width = 256, .value_width = 256, .position = 0, .count = 8, .q_stride = 4096, .out_stride = 4096, .scale = 1.0, .span = .{ .begin = 0, .end = 9 } };
        try std.testing.expectError(error.InvalidShape, b.attentionChunk(any, any, any, any, shape));
        var inverted = shape;
        inverted.span = .{ .begin = 5, .end = 4 };
        try std.testing.expectError(error.InvalidShape, b.attentionChunk(any, any, any, any, inverted));
        var fitting = shape;
        fitting.span = .{ .begin = 0, .end = 8 };
        try std.testing.expectError(error.InvalidShape, b.attentionChunkReuse(any, any, any, any, fitting));
        try b.release(any);
    }
    // Decode: 16 heads of 512 over one KV head (one head per SIMD group,
    // one row lane) and over two, the sliding geometry (groups of 2),
    // Muse Glimmer's 32 heads of 128 over two, and a width only the
    // general kernel takes (12 heads of 96 over 4), F32 and F16 (over the
    // rounded rows), at 257 (two splits) and 1,021 visible.
    const muse: Geometry = .{ .qh = 32, .kvh = 2, .hd = 128 };
    const general: Geometry = .{ .qh = 12, .kvh = 4, .hd = 96 };
    const partials = try b.create(Backend.attentionDecodePartials(32, 512) * 4);
    var worst_decode: check_stats.Worst = .{};
    for ([_]Geometry{ global, global_two, sliding, muse, general }) |g| for ([_]usize{ 257, 1021 }) |visible| {
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const keys = try b.create(visible * kvw * 4);
        const values = try b.create(visible * kvw * 4);
        const queries = try b.create(qw * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        const out = try b.create(qw * 4);
        const scratch = try alloc.alloc(f64, visible);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        for ([_]bool{ false, true }) |half| {
            var k = keys;
            var v = values;
            if (half) {
                k = try b.create(visible * kvw * 2);
                v = try b.create(visible * kvw * 2);
                try b.begin();
                try b.packHalf(&.{ .{ .dst = k, .src = keys, .count = visible * kvw }, .{ .dst = v, .src = values, .count = visible * kvw } });
                try b.commit();
                for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = k, .f = keys }, .{ .h = v, .f = values } }) |pair| {
                    const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                    for (halves, pair.f.floats()) |hv, *f| f.* = @as(f16, @bitCast(hv));
                }
            }
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, expected, scratch);
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            try b.begin();
            try b.attentionDecode(k, v, queries, partials, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .visible = visible, .scale = 1.0, .precision = if (half) .f16 else .f32 });
            try b.commit();
            for (expected, out.floats()) |e, a| {
                worst_decode.observe(@abs(a - e));
                expectClose("wide decode attention", a, e, 5e-5) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, visible {d}, half {}\n", .{ g.qh, g.kvh, g.hd, visible, half });
                    return err;
                };
            }
        }
    };
    std.debug.print("Wide and grouped decode attention vs CPU F64, 257 and 1,021 visible, both precisions: max abs {e:.3} (bound 5e-5)\n", .{worst_decode.shown()});
    // Contract: widths above 512 are refused in both kernels.
    const small = try b.create(64);
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, small, .{ .query_heads = 16, .kv_heads = 1, .key_width = 520, .value_width = 520, .visible = 1, .scale = 1.0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionChunk(small, small, small, small, .{ .query_heads = 16, .kv_heads = 1, .key_width = 512, .value_width = 520, .position = 0, .count = 1, .q_stride = 8192, .out_stride = 8192, .scale = 1.0 }));
}

/// The materialized chunk body against the CPU F64 reference on Gemma 4's
/// global geometries (16 / 2 / 512, 8 / 2 / 512), its sliding ones with a
/// window (16 / 8 / 256 at 1,024, 8 / 2 / 256 at 512, and odd windows), and
/// a 256-wide one, F32 and F16 caches (F32 queries), with 64 poisoned cache rows after the
/// chunk; each case runs with a scratch of one tile and with one that
/// takes the whole chunk, and the two outputs must be identical. Then the
/// contract's refusals.
fn checkChunkAttentionMaterialized(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x64b0);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const big: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const e4b: Geometry = .{ .qh = 8, .kvh = 2, .hd = 512 };
    const narrow: Geometry = .{ .qh = 24, .kvh = 4, .hd = 256 };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const e4b_sliding: Geometry = .{ .qh = 8, .kvh = 2, .hd = 256 };
    const Case = struct { g: Geometry, position: usize, count: usize, half: bool, sample: usize = 1, window: usize = 0 };
    const cases = [_]Case{
        .{ .g = big, .position = 5, .count = 37, .half = false },
        .{ .g = big, .position = 300, .count = 40, .half = true },
        .{ .g = big, .position = 0, .count = 512, .half = false, .sample = 7 },
        .{ .g = big, .position = 31, .count = 17, .half = true },
        .{ .g = big, .position = 64, .count = 33, .half = false },
        .{ .g = big, .position = 1000, .count = 100, .half = true, .sample = 3 },
        .{ .g = e4b, .position = 7, .count = 256, .half = true, .sample = 5 },
        .{ .g = e4b, .position = 2049, .count = 100, .half = false, .sample = 3 },
        .{ .g = narrow, .position = 129, .count = 64, .half = true },
        .{ .g = big, .position = 32256, .count = 512, .half = true, .sample = 61 },
        .{ .g = sliding, .position = 0, .count = 512, .half = true, .sample = 7, .window = 1024 },
        .{ .g = sliding, .position = 700, .count = 512, .half = true, .sample = 5, .window = 1024 },
        .{ .g = sliding, .position = 1500, .count = 512, .half = false, .sample = 9, .window = 1024 },
        .{ .g = sliding, .position = 32256, .count = 512, .half = true, .sample = 31, .window = 1024 },
        .{ .g = e4b_sliding, .position = 1000, .count = 256, .half = true, .sample = 3, .window = 512 },
        .{ .g = e4b_sliding, .position = 37, .count = 90, .half = false, .window = 100 },
        .{ .g = sliding, .position = 64, .count = 200, .half = true, .window = 33 },
        .{ .g = sliding, .position = 0, .count = 40, .half = false, .window = 8 },
    };
    const poison_rows = 64;
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for (cases) |case| {
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create((total + poison_rows) * kvw * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create((total + poison_rows) * kvw * 4);
        defer b.release(v32) catch {};
        const q = try b.create(rows * qw * 4);
        defer b.release(q) catch {};
        for (k32.floats()[0 .. total * kvw]) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()[0 .. total * kvw]) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q.floats()) |*x| x.* = random.floatNorm(f32) * 0.3;
        const poison: f32 = if (case.half) 6e4 else 1e30;
        @memset(k32.floats()[total * kvw ..], poison);
        @memset(v32.floats()[total * kvw ..], poison);
        var keys = k32;
        var values = v32;
        if (case.half) {
            keys = try b.create((total + poison_rows) * kvw * 2);
            values = try b.create((total + poison_rows) * kvw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = (total + poison_rows) * kvw }, .{ .dst = values, .src = v32, .count = (total + poison_rows) * kvw } });
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        defer if (case.half) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        const shape: Backend.AttentionChunkShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window };
        // One tile per group, then every tile in one.
        var outs: [2]Buffer = undefined;
        for (&outs, [_]usize{ 1, @divCeil(rows, 32) }) |*out, tiles| {
            out.* = try b.create(rows * qw * 4);
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            const scratch = try b.create(Backend.attentionChunkStripFloats(g.qh, tiles, Backend.attentionStripKeys(shape, @divCeil(rows, 32))) * 4);
            defer b.release(scratch) catch {};
            try b.begin();
            try b.attentionChunkMaterialized(keys, values, q, out.*, scratch, shape);
            try b.commit();
        }
        defer for (outs) |out| b.release(out) catch {};
        if (!std.mem.eql(f32, outs[0].floats()[0 .. case.count * qw], outs[1].floats()[0 .. case.count * qw])) {
            std.debug.print("materialized chunk: the result depends on the scratch's grouping (geometry {d}/{d}/{d}, position {d}, count {d}, window {d})\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window });
            return error.MetalMismatch;
        }
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        var t: usize = 0;
        while (t < case.count) : (t += case.sample) {
            const end = case.position + t + 1;
            const lo = if (case.window != 0 and end > case.window) end - case.window else 0;
            const visible = end - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw .. end * kvw], .values = v32.floats()[lo * kvw .. end * kvw] }, expected, scratch);
            for (expected, outs[0].floats()[t * qw ..][0..qw]) |e, a| {
                const d = @abs(a - e);
                if (case.half) worst_f16.observe(d) else worst_f32.observe(d);
                const tol: f32 = if (case.half) 2e-3 else 1e-5 * @max(1, @abs(e));
                expectClose("materialized chunk attention", a, e, tol) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, half {}, window {d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.half, case.window, t });
                    return err;
                };
            }
        }
    }
    std.debug.print("Materialized chunk attention vs CPU F64 per row, future rows poisoned: F32 max abs {e:.3} (bound 1e-5, relative past 1), F16 cache (half MMA) {e:.3} (bound 2e-3); one tile per group equals the whole chunk in one, bit for bit\n", .{ worst_f32.shown(), worst_f16.shown() });
    // Contract: a span, a Q8_0 cache, and a scratch smaller than one tile
    // are refused.
    const any = try b.create(1 << 20);
    defer b.release(any) catch {};
    const shape: Backend.AttentionChunkShape = .{ .query_heads = 2, .kv_heads = 1, .key_width = 64, .value_width = 64, .position = 0, .count = 8, .q_stride = 128, .out_stride = 128, .scale = 1.0 };
    var spanned = shape;
    spanned.span = .{ .begin = 0, .end = 8 };
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any, spanned));
    var quantized = shape;
    quantized.precision = .q8_0;
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any, quantized));
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any.slice(0, 64), shape));
}

/// Both chunk bodies against the CPU F64 reference on the model geometry,
/// with every cache row after `position + count` poisoned: the poison is
/// outside every compared row's visible prefix, so a kernel that reads a
/// future row cannot match. Covers the partial first and last 32-row tiles
/// (counts that are not multiples of 32, so whole SIMD groups find their
/// rows past the caller's padded count) and both precisions. The poison is
/// 1e30 in F32 and 6e4 (finite in half) in F16.
fn checkChunkAttentionReuse(alloc: std.mem.Allocator, b: *Backend) !void {
    const saved_max_rows = b.attention_reuse_max_rows;
    defer b.attention_reuse_max_rows = saved_max_rows;
    b.attention_reuse_max_rows = 0; // the row-split branch must not route to the reuse body
    var prng = std.Random.DefaultPrng.init(0x16a7);
    const random = prng.random();
    const Case = struct { position: usize, count: usize };
    const cases = [_]Case{
        .{ .position = 0, .count = 1 },
        .{ .position = 0, .count = 3 },
        .{ .position = 1, .count = 32 },
        .{ .position = 5, .count = 37 },
        .{ .position = 33, .count = 33 },
        .{ .position = 200, .count = 200 },
        .{ .position = 1792, .count = 256 },
        .{ .position = 16376, .count = 8 },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for ([_]bool{ false, true }) |reuse| {
        for ([_]bool{ false, true }) |half| {
            for (cases) |case| {
                const total = case.position + case.count;
                const capacity = total + 64; // poisoned memory after the visible range
                const rows = Backend.attentionChunkRows(case.count);
                const k32 = try b.create(capacity * 4 * 256 * 4);
                const v32 = try b.create(capacity * 4 * 256 * 4);
                const q32 = try b.create(rows * 6144 * 4);
                for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
                for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
                for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
                const poison: f32 = if (half) 6e4 else 1e30;
                @memset(k32.floats()[total * 1024 ..], poison);
                @memset(v32.floats()[total * 1024 ..], poison);
                var keys = k32;
                var values = v32;
                var queries = q32;
                if (half) {
                    keys = try b.create(capacity * 4 * 256 * 2);
                    values = try b.create(capacity * 4 * 256 * 2);
                    queries = try b.create(rows * 6144 * 2);
                    try b.begin();
                    try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = capacity * 1024 }, .{ .dst = values, .src = v32, .count = capacity * 1024 } });
                    try b.packHalf(&.{.{ .dst = queries, .src = q32, .count = rows * 6144 }});
                    try b.commit();
                    for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 }, .{ .h = queries, .f = q32 } }) |pair| {
                        const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                        for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
                    }
                }
                const out = try b.create(rows * 6144 * 4);
                for (out.floats()) |*o| o.* = std.math.nan(f32);
                try b.begin();
                if (reuse) {
                    try b.attentionChunkReuse(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
                } else {
                    try b.attentionChunk(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
                }
                try b.commit();
                const scratch = try alloc.alloc(f64, total);
                defer alloc.free(scratch);
                var expected: [24 * 256]f32 = undefined;
                for (0..case.count) |t| {
                    const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats()[0 .. total * 1024], .values = v32.floats()[0 .. total * 1024] };
                    try inference.cpu.attention.apply(input, &expected, scratch);
                    for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                        const d = @abs(a - e);
                        if (half) worst_f16.observe(d) else worst_f32.observe(d);
                        expectClose(if (half) "poisoned half chunk attention" else "poisoned chunk attention", a, e, if (half) 1e-3 else 1e-5) catch |err| {
                            std.debug.print("  {s} body, half {}, position {d}, count {d}, row {d}\n", .{ if (reuse) "register-reuse" else "row-split", half, case.position, case.count, t });
                            return err;
                        };
                    }
                }
            }
        }
    }
    std.debug.print("Chunk attention over a poisoned future range, both bodies, model geometry, up to 256-row chunks: F32 max abs {e:.3} (bound 1e-5), F16 over the rounded operands {e:.3} (bound 1e-3)\n", .{ worst_f32.shown(), worst_f16.shown() });
}

/// Few-query verify attention against the F64 CPU attention of each row's
/// own causal prefix, on the model geometry, at counts 1–16 and depths up to
/// the 32K cache, with the rows past the batch poisoned: the chunk rows
/// after a row's own are real values, so the per-row limit is what is tested.
fn checkAttentionVerify(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x21a7);
    const random = prng.random();
    const Case = struct { position: usize, count: usize };
    const cases = [_]Case{
        .{ .position = 0, .count = 1 },
        .{ .position = 0, .count = 8 },
        .{ .position = 3, .count = 4 },
        .{ .position = 255, .count = 2 },
        .{ .position = 509, .count = 5 },
        .{ .position = 4092, .count = 4 },
        .{ .position = 4095, .count = 16 },
        .{ .position = 16380, .count = 8 },
        .{ .position = 32639, .count = 4 },
        .{ .position = 32760, .count = 8 },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for ([_]bool{ false, true }) |half| {
        for (cases) |case| {
            const total = case.position + case.count;
            const capacity = total + 64; // poisoned memory after the visible range
            const rows = Backend.attentionChunkRows(case.count);
            const k32 = try b.create(capacity * 4 * 256 * 4);
            defer b.release(k32) catch {};
            const v32 = try b.create(capacity * 4 * 256 * 4);
            defer b.release(v32) catch {};
            const q32 = try b.create(rows * 6144 * 4);
            defer b.release(q32) catch {};
            for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
            for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
            for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
            const poison: f32 = if (half) 6e4 else 1e30;
            @memset(k32.floats()[total * 1024 ..], poison);
            @memset(v32.floats()[total * 1024 ..], poison);
            var keys = k32;
            var values = v32;
            if (half) {
                keys = try b.create(capacity * 4 * 256 * 2);
                values = try b.create(capacity * 4 * 256 * 2);
                try b.begin();
                try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = capacity * 1024 }, .{ .dst = values, .src = v32, .count = capacity * 1024 } });
                try b.commit();
                for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                    const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                    for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
                }
            }
            defer if (half) {
                b.release(keys) catch {};
                b.release(values) catch {};
            };
            const partials = try b.create(Backend.attentionVerifyPartials(case.count, 24, 256) * 4);
            defer b.release(partials) catch {};
            const out = try b.create(rows * 6144 * 4);
            defer b.release(out) catch {};
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            try b.begin();
            try b.attentionVerify(keys, values, q32, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
            try b.commit();
            const scratch = try alloc.alloc(f64, total);
            defer alloc.free(scratch);
            var expected: [24 * 256]f32 = undefined;
            for (0..case.count) |t| {
                const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats()[0 .. total * 1024], .values = v32.floats()[0 .. total * 1024] };
                try inference.cpu.attention.apply(input, &expected, scratch);
                for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                    const d = @abs(a - e);
                    if (half) worst_f16.observe(d) else worst_f32.observe(d);
                    expectClose("poisoned verify attention", a, e, 1e-5) catch |err| {
                        std.debug.print("  half {}, position {d}, count {d}, row {d}\n", .{ half, case.position, case.count, t });
                        return err;
                    };
                }
            }
        }
    }
    const any = try b.create(4096);
    defer b.release(any) catch {};
    const shape: Backend.AttentionChunkShape = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = 0, .count = Backend.verify_max_rows + 1, .q_stride = 6144, .out_stride = 6144, .scale = 1.0 / 16.0 };
    try std.testing.expectError(error.InvalidShape, b.attentionVerify(any, any, any, any, any, shape));
    var spanned = shape;
    spanned.count = 4;
    spanned.span = .{ .begin = 0, .end = 2 };
    try std.testing.expectError(error.InvalidShape, b.attentionVerify(any, any, any, any, any, spanned));
    const windowed = try checkAttentionVerifyWindowed(alloc, b);
    std.debug.print("Verify attention over a poisoned future range, model geometry, 1-16 rows to the 32K cache: F32 max abs {e:.3}, F16 cache over the rounded operands {e:.3}; windowed and wide geometries {e:.3} (bound 1e-5, F32 queries)\n", .{ worst_f32.shown(), worst_f16.shown(), windowed.shown() });
}

/// `attentionVerify` on Gemma's and Muse's geometries: sliding windows that
/// open inside the batch or hide most of the cache, and the 512-wide heads
/// through the wide instantiation, each row against the CPU over its own
/// window. Returns the worst absolute difference.
fn checkAttentionVerifyWindowed(alloc: std.mem.Allocator, b: *Backend) !check_stats.Worst {
    var prng = std.Random.DefaultPrng.init(0x21a8);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const global: Geometry = .{ .qh = 16, .kvh = 1, .hd = 512 };
    const global_two: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const Case = struct { g: Geometry, position: usize, count: usize, window: usize, half: bool };
    const cases = [_]Case{
        .{ .g = sliding, .position = 1022, .count = 4, .window = 1024, .half = false },
        .{ .g = sliding, .position = 5000, .count = 16, .window = 1024, .half = true },
        .{ .g = sliding, .position = 0, .count = 8, .window = 3, .half = false },
        .{ .g = sliding, .position = 700, .count = 5, .window = 8, .half = true },
        .{ .g = global, .position = 300, .count = 8, .window = 0, .half = false },
        .{ .g = global, .position = 4000, .count = 4, .window = 0, .half = true },
        .{ .g = global_two, .position = 7, .count = 5, .window = 0, .half = false },
    };
    var worst: check_stats.Worst = .{};
    for (cases) |case| {
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create(total * kvw * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(total * kvw * 4);
        defer b.release(v32) catch {};
        const q32 = try b.create(rows * qw * 4);
        defer b.release(q32) catch {};
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        var keys = k32;
        var values = v32;
        if (case.half) {
            keys = try b.create(total * kvw * 2);
            values = try b.create(total * kvw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = total * kvw }, .{ .dst = values, .src = v32, .count = total * kvw } });
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        defer if (case.half) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        const partials = try b.create(Backend.attentionVerifyPartials(case.count, g.qh, g.hd) * 4);
        defer b.release(partials) catch {};
        const out = try b.create(rows * qw * 4);
        defer b.release(out) catch {};
        for (out.floats()) |*o| o.* = std.math.nan(f32);
        try b.begin();
        try b.attentionVerify(keys, values, q32, partials, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window });
        try b.commit();
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        for (0..case.count) |t| {
            const pos = case.position + t;
            const lo = if (case.window != 0 and pos + 1 > case.window) pos + 1 - case.window else 0;
            const visible = pos + 1 - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q32.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw ..][0 .. visible * kvw], .values = v32.floats()[lo * kvw ..][0 .. visible * kvw] }, expected, scratch);
            for (expected, out.floats()[t * qw ..][0..qw]) |e, a| {
                worst.observe(@abs(a - e));
                expectClose("windowed/wide verify attention", a, e, 1e-5 * @max(1, @abs(e))) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, window {d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window, t });
                    return err;
                };
            }
        }
    }
    return worst;
}

/// The fused norm kernels against the CPU reference and against the unfused
/// pair they replace: `rmsNormAdd` (a post norm folded into the residual add
/// and scale), `addRmsNorm` (an add folded into the norm that consumes the
/// updated residual), and `rmsNormRope` (a q/k norm folded into the rotation).
/// Each case runs both paths on identical inputs; the printed worst absolute
/// differences are the fused-vs-unfused spread and the CPU agreement.
fn checkFusedNorms(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x18e4);
    const random = prng.random();
    const saved = b.fused_norms;
    defer b.fused_norms = saved;
    const positions: usize = 32768;
    var worst_fused: check_stats.Worst = .{};
    var worst_cpu: check_stats.Worst = .{};

    // rmsNormAdd: the post-norm pattern `(destination + norm(input)·w) ·
    // scale`, over the 5,120-wide hidden with a scale, then a strided
    // three-row case (destination stride 264 over a 256-wide input).
    {
        const width = 5120;
        const input = try b.create(width * 4);
        const weight = try b.create(width * 4);
        const base = try alloc.alloc(f32, width);
        defer alloc.free(base);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 3;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        for (base) |*v| v.* = random.floatNorm(f32);
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        try inference.cpu.rmsNorm(input.floats(), expected, 1e-6);
        for (expected, weight.floats(), base) |*e, w, d| e.* = (d + e.* * w) * 0.7;
        const fused = try b.create(width * 4);
        const unfused = try b.create(width * 4);
        @memcpy(fused.floats(), base);
        @memcpy(unfused.floats(), base);
        const spec: Backend.Norm = .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormAdd(fused, input, weight, 0.7, spec);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormAdd(unfused, input, weight, 0.7, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused.floats(), unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 3;
        const width = 256;
        const in_stride = 256;
        const out_stride = 264;
        const input = try b.create(rows * in_stride * 4);
        const weight = try b.create(width * 4);
        const base = try alloc.alloc(f32, rows * out_stride);
        defer alloc.free(base);
        for (input.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        for (base) |*v| v.* = random.floatNorm(f32);
        const expected = try alloc.alloc(f32, rows * out_stride);
        defer alloc.free(expected);
        @memcpy(expected, base);
        for (0..rows) |r| {
            const normed = expected[r * out_stride ..][0..width];
            try inference.cpu.rmsNorm(input.floats()[r * in_stride ..][0..width], normed, 1e-6);
            for (normed, weight.floats(), base[r * out_stride ..][0..width]) |*e, w, d| e.* = (d + e.* * w) * 0.5;
        }
        const fused = try b.create(rows * out_stride * 4);
        const unfused = try b.create(rows * out_stride * 4);
        @memcpy(fused.floats(), base);
        @memcpy(unfused.floats(), base);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = in_stride, .out_stride = out_stride };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormAdd(fused, input, weight, 0.5, spec);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormAdd(unfused, input, weight, 0.5, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused.floats(), unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    // addRmsNorm: `residual += input` then `output = norm(residual)·w`, over
    // the 5,120-wide hidden (residual restored between the two runs) and over
    // five 128-rows.
    {
        const width = 5120;
        const residual = try b.create(width * 4);
        const input = try b.create(width * 4);
        const weight = try b.create(width * 4);
        for (residual.floats()) |*v| v.* = random.floatNorm(f32);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        for (expected, residual.floats(), input.floats()) |*e, x, s| e.* = x + s;
        try inference.cpu.rmsNorm(expected, expected, 1e-6);
        for (expected, weight.floats()) |*e, w| e.* *= w;
        const residual0 = try alloc.alloc(f32, width);
        defer alloc.free(residual0);
        @memcpy(residual0, residual.floats());
        const fused_out = try b.create(width * 4);
        const unfused_out = try b.create(width * 4);
        const spec: Backend.Norm = .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, fused_out, spec);
        try b.commit();
        var fused_residual: [5120]f32 = undefined;
        @memcpy(&fused_residual, residual.floats());
        @memcpy(residual.floats(), residual0);
        b.fused_norms = false;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, unfused_out, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused_residual, residual.floats()) |f, u| worst_fused.observe(@abs(f - u));
        for (fused_out.floats(), unfused_out.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 5;
        const width = 128;
        const residual = try b.create(rows * width * 4);
        const input = try b.create(rows * width * 4);
        const weight = try b.create(width * 4);
        for (residual.floats()) |*v| v.* = random.floatNorm(f32);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |r| {
            const row = expected[r * width ..][0..width];
            for (row, residual.floats()[r * width ..][0..width], input.floats()[r * width ..][0..width]) |*e, x, s| e.* = x + s;
            try inference.cpu.rmsNorm(row, row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
        }
        const out = try b.create(rows * width * 4);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, out, spec);
        try b.commit();
        b.fused_norms = saved;
        for (out.floats(), expected) |f, e| worst_cpu.observe(@abs(f - e));
    }
    // rmsNormRope: the Qwen query geometry (24 heads packed with gates,
    // stride 512 -> 256, 64 rotated channels) and an in-place adjacent
    // rotation over 8 heads of 128.
    {
        const rows = 24;
        const width = 256;
        const in_stride = 512;
        const input = try b.create(rows * in_stride * 4);
        const weight = try b.create(width * 4);
        for (input.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const table = try b.create(positions * 32 * 8);
        try Backend.ropeTable(table, positions, 64, 1e7, null);
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |h| {
            const row = expected[h * width ..][0..width];
            try inference.cpu.rmsNorm(input.floats()[h * in_stride ..][0..width], row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
            try inference.cpu.rope.apply(row, row, .{ .dimensions = 64, .base = 1e7, .position = 32767 });
        }
        const out_fused = try b.create(rows * width * 4);
        const out_unfused = try b.create(rows * width * 4);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = in_stride, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormRope(input, weight, table, out_fused, spec, 64, 32767, .split_half);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormRope(input, weight, table, out_unfused, spec, 64, 32767, .split_half);
        try b.commit();
        b.fused_norms = saved;
        // The fused kernel rotates one pair per thread of 256: wider is refused.
        {
            const wide = try b.create(1024 * 4);
            const wide_table = try b.create(257 * 8);
            const wide_spec: Backend.Norm = .{ .rows = 1, .width = 1024, .in_stride = 1024, .out_stride = 1024 };
            try std.testing.expectError(error.InvalidShape, b.rmsNormRope(wide, wide, wide_table, wide, wide_spec, Backend.norm_rope_max_dims + 2, 0, .split_half));
            try b.release(wide);
            try b.release(wide_table);
        }
        for (out_fused.floats(), out_unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 8;
        const width = 128;
        const data = try b.create(rows * width * 4);
        const weight = try b.create(width * 4);
        for (data.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const table = try b.create(positions * 64 * 8);
        try Backend.ropeTable(table, positions, 128, 5e5, null);
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |h| {
            const row = expected[h * width ..][0..width];
            try inference.cpu.rmsNorm(data.floats()[h * width ..][0..width], row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
            try inference.cpu.rope.apply(row, row, .{ .dimensions = 128, .base = 5e5, .position = 100, .pairing = .adjacent });
        }
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormRope(data, weight, table, data, spec, 128, 100, .adjacent);
        try b.commit();
        b.fused_norms = saved;
        for (data.floats(), expected) |f, e| worst_cpu.observe(@abs(f - e));
    }
    // Contract: shapes the fused kernels cannot take are refused.
    const small = try b.create(4096);
    b.fused_norms = true;
    try std.testing.expectError(error.InvalidShape, b.rmsNormRope(small, small, small, small, .{ .rows = 1, .width = 256, .in_stride = 256, .out_stride = 256 }, 300, 0, .split_half));
    try std.testing.expectError(error.InvalidShape, b.rmsNormAdd(small, small, small, std.math.nan(f32), .{ .rows = 1, .width = 256, .in_stride = 256, .out_stride = 256 }));
    b.fused_norms = saved;
    if (!worst_fused.within(2e-5) or !worst_cpu.within(2e-4)) {
        std.debug.print("fused norm bounds missed: fused {e:.3}, cpu {e:.3}\n", .{ worst_fused.shown(), worst_cpu.shown() });
        return error.MetalMismatch;
    }
    std.debug.print("Fused norms vs the unfused pair and the CPU: max abs fused-vs-unfused {e:.3} (bound 2e-5), vs CPU {e:.3} (bound 2e-4)\n", .{ worst_fused.shown(), worst_cpu.shown() });
}

/// The dense encodings the quant fixtures lack (F32, F16, BF16: Bonsai's
/// recurrent gates, the vision projectors, the 26B-A4B router, Laya) through
/// matvec and every matmul tile size, against the F64 CPU matvec per token
/// row: 40 rows of random weights by 1,280 and 5,120 columns. Bound as the
/// fixture loops: Σ|w·x|·4e-6 for F32 arithmetic, 2e-4 for half tiles.
fn checkDenseEncodings(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xbf16);
    const random = prng.random();
    const rows: usize = 40;
    const token_counts = [_]usize{ 37, 20, 9, 1 };
    const padded = Backend.matmulPadded(37);
    var worst: check_stats.Worst = .{};
    for ([_]u32{ 0, 1, 30 }) |encoding| for ([_]usize{ 1280, 5120 }) |columns| {
        const width: usize = if (encoding == 0) 4 else 2;
        const region = try alloc.alloc(u8, rows * columns * width);
        defer alloc.free(region);
        for (0..rows * columns) |i| {
            const v = random.float(f32) * 2 - 1;
            switch (encoding) {
                0 => std.mem.writeInt(u32, region[i * 4 ..][0..4], @bitCast(v), .little),
                1 => std.mem.writeInt(u16, region[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                else => std.mem.writeInt(u16, region[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            }
        }
        const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = encoding, .bytes = region };
        const weights = try uploadBytes(b, region);
        const activations = try b.create(padded * columns * 4);
        for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
        const out = try b.create(padded * rows * 4);
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        const masses = try alloc.alloc(f64, rows);
        defer alloc.free(masses);
        for (token_counts) |tokens| {
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.matmul(weights, matrix, activations, columns, out, rows, tokens);
            try b.commit();
            const half = if (Backend.specializedMatmul(encoding, weights.offset, columns * width, tokens)) |k| Backend.matmulGeometry(k).half else false;
            for (0..tokens) |t| {
                const x = activations.floats()[t * columns ..][0..columns];
                try inference.cpu.matvec(io, matrix, x, expected, decoded);
                for (0..rows) |r| {
                    try inference.quant.row(encoding, region[r * columns * width ..][0 .. columns * width], decoded);
                    var mass: f64 = 0;
                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                    masses[r] = mass;
                    const got = out.floats()[t * rows + r];
                    if (mass > 0) worst.observe(@abs(@as(f64, got) - expected[r]) / mass);
                    expectClose("dense matmul token row", got, expected[r], @floatCast(mass * @as(f64, if (half) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, columns {d}, tokens {d}, token {d}, row {d}\n", .{ encoding, columns, tokens, t, r });
                        return err;
                    };
                }
                if (tokens == 1) {
                    try matvecOnce(b, matrix, weights, x, decoded[0..rows]);
                    for (decoded[0..rows], expected, masses) |got, want, mass| {
                        expectClose("dense matvec", got, want, @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                            std.debug.print("  encoding {d}, columns {d}\n", .{ encoding, columns });
                            return err;
                        };
                    }
                }
            }
        }
    };
    std.debug.print("Dense F32/F16/BF16 matvec and matmul tiles vs CPU F64: worst |difference| / Σ|w·x| {e:.2}\n", .{worst.shown()});
}

/// The vision towers' LayerNorm (weight and bias, strided rows, in place)
/// and per-row bias against the CPU: `dense.layerNorm` computes its
/// statistics in F64, the kernel in F32, so the bound is relative 1e-5.
fn checkVisionNorms(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const random = prng.random();
    const width: usize = 1152;
    const stride: usize = 1160;
    const rows: usize = 5;
    const input = try b.create(rows * stride * 4);
    const weight = try b.create(width * 4);
    const bias = try b.create(width * 4);
    for (input.floats()) |*v| v.* = random.floatNorm(f32) * 4 + 1;
    for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
    for (bias.floats()) |*v| v.* = random.floatNorm(f32);
    const expected = try alloc.alloc(f32, rows * stride);
    defer alloc.free(expected);
    @memcpy(expected, input.floats());
    for (0..rows) |r| {
        const row = expected[r * stride ..][0..width];
        try inference.cpu.dense.layerNorm(row, weight.floats(), bias.floats(), 1e-6, row);
        for (row, bias.floats(), weight.floats()) |*v, add, s| v.* = (v.* + add) * s;
    }
    try b.begin();
    try b.layerNorm(input, weight, bias, input, .{ .rows = rows, .width = width, .in_stride = stride, .out_stride = stride, .eps = 1e-6 });
    try b.addBiasRows(input, bias, width, rows, stride);
    try b.mulRows(input, weight, width, rows, stride);
    try b.commit();
    if (b.mulRows(input, weight.slice(0, width * 4 - 4), width, rows, stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    var worst: check_stats.Worst = .{};
    for (0..rows) |r| for (0..stride) |c| {
        const i = r * stride + c;
        const got = input.floats()[i];
        if (c >= width) {
            // Past the row's width the stride's padding is never written.
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(expected[i]))) return error.MetalMismatch;
            continue;
        }
        worst.observe(@abs(got - expected[i]));
        try expectClose("layerNorm, addBiasRows, mulRows", got, expected[i], 1e-5 * @max(1, @abs(expected[i])));
    };
    std.debug.print("LayerNorm, per-row bias, and per-channel scale vs CPU, {d} strided rows of {d}: max abs {e:.3} (bound 1e-5, relative past 1)\n", .{ rows, width, worst.shown() });
}

/// `NUCLIS_CAPTURE=<substring>`: the benchmarks record the last warm-up
/// command buffer of every case whose label contains it into
/// `.zig-cache/trace/kernels/<label>.gputrace`, for Xcode's counters. The
/// directory must exist and the process needs `MTL_CAPTURE_ENABLED=1`;
/// `make bench-* CAPTURE=…` provides both.
var capture_match: ?[]const u8 = null;

/// `NUCLIS_CHECK_INJECT_NAN=1`: a self-test of the comparisons, which poisons
/// one element of the DFlash2 convolution's output; the run must then fail.
var inject_nan = false;

/// Opens a capture for the next command buffer when `label` matches.
fn captureCase(b: *Backend, label: []const u8) !void {
    const match = capture_match orelse return;
    if (std.mem.indexOf(u8, label, match) == null) return;
    // File names without spaces or parentheses: "5120x17408 (ffn_down)"
    // becomes "5120x17408-ffn_down".
    var name: [128]u8 = undefined;
    var n: usize = 0;
    for (label) |c| switch (c) {
        '(', ')' => {},
        ' ', '/' => {
            if (n == name.len) return error.NoSpaceLeft;
            name[n] = '-';
            n += 1;
        },
        else => {
            if (n == name.len) return error.NoSpaceLeft;
            name[n] = c;
            n += 1;
        },
    };
    var path_buffer: [256]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buffer, ".zig-cache/trace/kernels/{s}.gputrace", .{name[0..n]}, 0);
    var diagnostic: [512]u8 = @splat(0);
    b.captureNext(path, &diagnostic) catch |err| {
        std.debug.print("capture {s}: {s}\n", .{ path, std.mem.sliceTo(&diagnostic, 0) });
        return err;
    };
    std.debug.print("capturing {s}\n", .{path});
}

/// Section 2's wide rows (see `main`): fixture blocks tiled into 35-row
/// matrices against the F64 CPU reference through the specialized and the
/// generic kernel. `only` restricts it to one encoding id
/// (`--wide-rows ID`, for kernel work).
fn checkWideRows(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random, only: ?u32) !void {
    const rows: usize = 35;
    const expected = try alloc.alloc(f32, rows);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, rows);
    defer alloc.free(actual);
    var checked: usize = 0;
    for ([_]usize{ 704, 1280, 5120, 17408 }) |columns| {
        const input = try alloc.alloc(f32, columns);
        defer alloc.free(input);
        for (input) |*x| x.* = random.float(f32) * 2 - 1;
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        inline for (.{ "simple", "k-affine", "k-signed", "iq", "ternary", "codebook", "five-bit", "nvfp4" }) |name| {
            const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
            defer fixtures.deinit();
            var seen: [256]bool = @splat(false);
            for (fixtures.value.rows) |sample| {
                if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                if (only) |id| if (sample.encoding != id) continue;
                if (columns % 256 != 0 and sample.encoding != 2) continue; // 704: Q4_0 alone
                seen[sample.encoding] = true;
                if (columns % 256 != 0 and Backend.specializedMatvec(sample.encoding, 0, columns / 32 * 18, 0) == null) return error.SpecializedPathNotSelected;
                // Codebook encodings run a second pass on seeded random
                // blocks: two fixture blocks reach few grid entries and
                // sign patterns.
                const passes: usize = if (comptime std.mem.eql(u8, name, "codebook")) 2 else 1;
                for (0..passes) |pass| {
                    const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
                    defer alloc.free(region);
                    if (pass == 1) randomCodebookBlocks(region, sample.encoding);
                    const stride = region.len / rows;
                    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                    try inference.cpu.matvec(io, matrix, input, expected, decoded);
                    const weights = try uploadBytes(b, region);
                    for ([_]bool{ false, true }) |generic| {
                        b.generic_only = generic;
                        try matvecOnce(b, matrix, weights, input, actual);
                        for (0..rows) |r| {
                            try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                            var mass: f64 = 0;
                            for (decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                            try expectClose(if (generic) "wide row (generic)" else "wide row", actual[r], expected[r], @floatCast(mass * 4e-6 + 1e-6));
                            checked += 1;
                        }
                    }
                    b.generic_only = false;
                }
            }
        }
    }
    if (checked == 0) {
        std.debug.print("wide rows: no fixture row has encoding {?d}\n", .{only});
        return error.NothingCompared;
    }
}

/// The `q8_0` cache (docs/engine/metal-attention.md § Q8_0 KV cache):
/// `packQ8` bit-identical to `quant_encode.q8_0Row` (zero, tiny, NaN, and
/// infinite blocks included); `unpackQ8` bit-identical to the CPU decoder
/// rounded to half; the Q8_0 split pass (decode, wide, verify rows)
/// against the CPU F64 reference over the dequantized rows at the F32
/// kernel's bounds (its own error: `d * q` is exact in F32), and the
/// rounding's cost against the original floats printed and bounded;
/// shape refusals.
fn checkQ8Cache(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x0880);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize, visible: usize, rows: usize };
    // Saluki's full-attention layer at three depths and a verify batch;
    // Gemma 4's global layer (16 heads of 512 over one KV head); Muse
    // Glimmer's 32 heads of 128 over two; a width only the general
    // kernel takes (12 heads of 96 over 4).
    const geometries = [_]Geometry{
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 257, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 1021, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 16385, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 4099, .rows = 5 },
        .{ .qh = 16, .kvh = 1, .hd = 512, .visible = 2049, .rows = 1 },
        .{ .qh = 32, .kvh = 2, .hd = 128, .visible = 1021, .rows = 1 },
        .{ .qh = 32, .kvh = 2, .hd = 128, .visible = 2051, .rows = 3 },
        .{ .qh = 12, .kvh = 4, .hd = 96, .visible = 1021, .rows = 1 },
    };
    // Edge blocks: all zero, tiny (a subnormal F16 scale), one NaN, one
    // infinity, and an ordinary one.
    {
        var edge: [160]f32 = undefined;
        for (&edge) |*x| x.* = random.floatNorm(f32) * 0.5;
        @memset(edge[0..32], 0);
        for (edge[32..64]) |*x| x.* *= 1e-6;
        edge[70] = std.math.nan(f32);
        edge[100] = std.math.inf(f32);
        const src = try upload(b, &edge);
        defer b.release(src) catch {};
        const dst = try b.create(5 * 34);
        defer b.release(dst) catch {};
        try b.begin();
        try b.packQ8(&.{.{ .dst = dst, .src = src, .count = 160 }});
        try b.commit();
        var want: [5 * 34]u8 = undefined;
        try inference.quant_encode.q8_0Row(&edge, &want);
        try std.testing.expectEqualSlices(u8, &want, dst.host[0 .. 5 * 34]);
        var back: [160]f32 = undefined;
        try inference.quant.row(8, &want, &back);
        for (back[0..32]) |x| try std.testing.expectEqual(@as(f32, 0), x);
        try std.testing.expect(std.mem.readInt(u16, want[34..36], .little) < 0x0400); // subnormal scale
        try std.testing.expectEqual(@as(f32, 0), back[70]);
        for (want[3 * 34 + 2 .. 4 * 34]) |code| try std.testing.expectEqual(@as(u8, 0), code); // infinite scale: zero codes
    }
    var worst_cost: check_stats.Worst = .{};
    for (geometries) |g| {
        const kvw = g.kvh * g.hd;
        const n = g.visible * kvw;
        const k32 = try b.create(n * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(n * 4);
        defer b.release(v32) catch {};
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        const bytes = n / 32 * 34;
        const k8 = try b.create(bytes);
        defer b.release(k8) catch {};
        const v8 = try b.create(bytes);
        defer b.release(v8) catch {};
        const kh = try b.create(n * 2);
        defer b.release(kh) catch {};
        const vh = try b.create(n * 2);
        defer b.release(vh) catch {};
        try b.begin();
        try b.packQ8(&.{ .{ .dst = k8, .src = k32, .count = n }, .{ .dst = v8, .src = v32, .count = n } });
        try b.unpackQ8(&.{ .{ .dst = kh, .src = k8, .count = n }, .{ .dst = vh, .src = v8, .count = n } });
        try b.commit();
        const want = try alloc.alloc(u8, bytes);
        defer alloc.free(want);
        const dequantized = try alloc.alloc(f32, n);
        defer alloc.free(dequantized);
        // The dequantized rows replace the originals in k32/v32 for the F32
        // kernel; the originals are kept for the cost.
        const originals = try alloc.alloc(f32, 2 * n);
        defer alloc.free(originals);
        @memcpy(originals[0..n], k32.floats());
        @memcpy(originals[n..], v32.floats());
        for ([_]struct { q: Buffer, h: Buffer, f: Buffer }{ .{ .q = k8, .h = kh, .f = k32 }, .{ .q = v8, .h = vh, .f = v32 } }) |pair| {
            try inference.quant_encode.q8_0Row(pair.f.floats(), want);
            if (!std.mem.eql(u8, want, pair.q.host[0..bytes])) {
                const at = std.mem.indexOfDiff(u8, want, pair.q.host[0..bytes]).?;
                std.debug.print("packQ8: byte {d} (block {d}) got {d} want {d}\n", .{ at, at / 34, pair.q.host[at], want[at] });
                return error.MetalMismatch;
            }
            try inference.quant.row(8, want, dequantized);
            const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0..n];
            for (halves, dequantized) |got, d| {
                const h: f16 = @floatCast(d);
                if (got != @as(u16, @bitCast(h))) return error.MetalMismatch;
            }
            @memcpy(pair.f.floats(), dequantized);
        }
        const qw = g.qh * g.hd;
        const padded = Backend.attentionChunkRows(g.rows);
        const queries = try b.create(padded * qw * 4);
        defer b.release(queries) catch {};
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const partials = try b.create(Backend.attentionVerifyPartials(g.rows, g.qh, g.hd) * 4);
        defer b.release(partials) catch {};
        const out8 = try b.create(padded * qw * 4);
        defer b.release(out8) catch {};
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(g.hd)));
        try b.begin();
        if (g.rows == 1) {
            const shape: Backend.AttentionShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .visible = g.visible, .scale = scale };
            var q8 = shape;
            q8.precision = .q8_0;
            try b.attentionDecode(k8, v8, queries, partials, out8, q8);
        } else {
            const shape: Backend.AttentionChunkShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = g.visible - g.rows, .count = g.rows, .q_stride = qw, .out_stride = qw, .scale = scale };
            var q8 = shape;
            q8.precision = .q8_0;
            try b.attentionVerify(k8, v8, queries, partials, out8, q8);
        }
        try b.commit();
        // Its own error: every row against the CPU over the dequantized rows.
        const scratch = try alloc.alloc(f64, g.visible);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        const bound: f32 = if (g.visible <= 1021) 2e-5 else 1e-4;
        var own: check_stats.Worst = .{};
        for (0..g.rows) |r| {
            const seen = g.visible - (g.rows - 1 - r);
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = g.visible, .visible_tokens = seen, .scale = scale, .queries = queries.floats()[r * qw ..][0..qw], .keys = k32.floats(), .values = v32.floats() }, expected, scratch);
            for (expected, out8.floats()[r * qw ..][0..qw]) |e, a| {
                own.observe(@abs(a - e));
                try expectClose("q8_0 split pass vs CPU over the dequantized rows", a, e, bound);
            }
        }
        // The cost: the CPU F64 reference over the original floats, last row.
        const last = g.rows - 1;
        try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = g.visible, .visible_tokens = g.visible, .scale = scale, .queries = queries.floats()[last * qw ..][0..qw], .keys = originals[0..n], .values = originals[n..] }, expected, scratch);
        var worst: check_stats.Worst = .{};
        for (expected, out8.floats()[last * qw ..][0..qw]) |e, a| {
            worst.observe(@abs(a - e));
            try expectClose("q8_0 decode attention vs the original floats", a, e, 2e-3);
        }
        worst_cost.merge(worst);
        std.debug.print("Q8_0 KV split pass, {d}×{d} heads of {d}, {d} visible, {d} row(s): vs CPU F64 over the dequantized rows {e:.3} (bound {e:.0}), over the original floats {e:.3}\n", .{ g.qh, g.kvh, g.hd, g.visible, g.rows, own.shown(), bound, worst.shown() });
    }
    std.debug.print("Q8_0 pack bit-identical to q8_0Row, unpack to the CPU decoder rounded to half; worst cost {e:.3} (bound 2e-3)\n", .{worst_cost.shown()});
    // Contract: block multiples, widths of whole blocks, alignment, overlap,
    // and the chunk bodies' refusal.
    const small = try b.create(256);
    defer b.release(small) catch {};
    const other = try b.create(256);
    defer b.release(other) catch {};
    try b.begin();
    try std.testing.expectError(error.InvalidShape, b.packQ8(&.{.{ .dst = small, .src = other, .count = 48 }}));
    try std.testing.expectError(error.InvalidShape, b.packQ8(&.{.{ .dst = small, .src = small, .count = 32 }}));
    try std.testing.expectError(error.InvalidShape, b.unpackQ8(&.{.{ .dst = other, .src = small.slice(1, 128), .count = 32 }}));
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 40, .value_width = 40, .visible = 1, .scale = 1.0, .precision = .q8_0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionChunk(small, small, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .position = 0, .count = 1, .q_stride = 32, .out_stride = 32, .scale = 1.0, .precision = .q8_0 }));
    try std.testing.expectError(error.InvalidShape, b.attention(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .visible = 1, .scale = 1.0, .precision = .q8_0 }));
    try b.commit();
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    capture_match = init.environ_map.get("NUCLIS_CAPTURE");
    inject_nan = if (init.environ_map.get("NUCLIS_CHECK_INJECT_NAN")) |v| std.mem.eql(u8, v, "1") else false;
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-bench")) return matvecBench(alloc, if (args.len > 2) args[2] else null, if (args.len > 3) args[3] else null);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-split")) return matvecSplitBench(alloc, if (args.len > 2) args[2] else null);
    if (args.len >= 4 and std.mem.eql(u8, args[1], "--matmul-bench") and std.mem.eql(u8, args[3], "cohere")) return cohereMatmulBench(alloc, try std.fmt.parseInt(usize, args[2], 10));
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matmul-bench")) return matmulBench(alloc, if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 256);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--matvec-rows-bench")) {
        const max_rows = if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 8;
        if (args.len > 3 and std.mem.eql(u8, args[3], "frag")) return fragBench(alloc, max_rows);
        if (args.len > 3 and std.mem.eql(u8, args[3], "gemma")) return denseRowsBench(alloc, max_rows, false);
        if (args.len > 3 and std.mem.eql(u8, args[3], "inkling")) return denseRowsBench(alloc, max_rows, true);
        const with_head = args.len > 3 and std.mem.eql(u8, args[3], "head");
        return matvecRowsBench(alloc, max_rows, with_head);
    }
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--hadamard-bench")) return hadamardBench(alloc);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--attention-bench") and std.mem.eql(u8, args[2], "gemma")) return gemmaAttentionBench(alloc, if (args.len > 3) args[3] else null);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--attention-bench") and std.mem.eql(u8, args[2], "materialized")) return materializedAttentionBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--attention-bench")) return attentionBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--decode-bench")) return decodeBench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--check-materialized")) {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        return checkChunkAttentionMaterialized(alloc, &backend);
    }
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--tts-bench")) return @import("tts-metal-check.zig").bench(alloc);
    if (args.len >= 2 and std.mem.eql(u8, args[1], "--experts-bench")) return expertsBench(alloc, if (args.len > 2) try std.fmt.parseInt(usize, args[2], 10) else 256, if (args.len > 3) args[3] else null);
    if (args.len >= 3 and std.mem.eql(u8, args[1], "--wide-rows")) {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        var prng = std.Random.DefaultPrng.init(0x5eed);
        return checkWideRows(alloc, io, &backend, prng.random(), try std.fmt.parseInt(u32, args[2], 10));
    }
    if (args.len != 1) return error.UnknownOption;
    try checkFragmentLayout(alloc);
    try checkUnwrap(alloc);
    try checkCreated(alloc);
    try checkDflashConv(alloc);
    try checkDspark(alloc);
    try checkDiscard(alloc);
    try checkTick(alloc);
    try checkSegments(alloc);
    try checkHadamard(alloc);
    try checkGatherRows(alloc);

    // 1. Every quantized fixture column through the GPU matvec, exact. The
    // backend is recreated per fixture file to exercise object cleanup.
    inline for (.{ "simple", "k-affine", "k-signed", "iq", "ternary", "codebook", "five-bit", "nvfp4" }) |name| {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (fixtures.value.rows) |sample| {
            const region = try uploadBytes(&backend, sample.bytes);
            const input = try alloc.alloc(f32, sample.values.len);
            defer alloc.free(input);
            @memset(input, 0);
            var output: [1]f32 = undefined;
            const matrix: inference.cpu.Matrix = .{ .columns = sample.values.len, .rows = 1, .encoding = sample.encoding, .bytes = sample.bytes };
            const in = try upload(&backend, input);
            const out = try backend.create(4);
            for (0..sample.values.len) |column| {
                in.floats()[column] = 1;
                try backend.begin();
                try backend.matvec(region, matrix, in, out);
                try backend.commit();
                output[0] = out.floats()[0];
                if ((sample.encoding == 11 or sample.encoding == 12 or sample.encoding == 21 or sample.encoding == 40) and output[0] != sample.values[column]) return error.MetalDecodeMismatch;
                try expectClose("fixture column", output[0], sample.values[column], 0.00001 * @max(1, @abs(sample.values[column])));
                in.floats()[column] = 0;
            }
            // The embedding kernel decodes the whole row: must be bit-identical to the CPU decoder.
            const decoded = try backend.create(sample.values.len * 4);
            try backend.begin();
            try backend.embed(region, matrix, 0, decoded);
            try backend.commit();
            for (decoded.floats()[0..sample.values.len], sample.values) |got, want| if (got != want) {
                std.debug.print("embed decode mismatch for encoding {d}: {d} vs {d}\n", .{ sample.encoding, got, want });
                return error.MetalDecodeMismatch;
            };
        }
    }

    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;

    // 2. Randomized rows: tile fixture blocks into matrices of 1,280, 5,120,
    // and 17,408 columns (5, 20, and 68 blocks: a partial and two whole final
    // iterations of the specialized kernels), plus 704 columns for Q4_0 alone
    // (22 of its 32-value blocks, the expert down projection's row: not a
    // whole 256-value stride), by 35 rows (two full threadgroups
    // plus a SIMD group with only three valid rows), and compare F32 GPU
    // accumulation against the F64 CPU reference through both the specialized
    // and the generic kernel. The tolerance is relative to the L1 mass of the
    // products: sum|w*x| * 4e-6 plus a floor.
    {
        var prng = std.Random.DefaultPrng.init(0x5eed);
        const random = prng.random();
        const rows: usize = 35;
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        const actual = try alloc.alloc(f32, rows);
        defer alloc.free(actual);
        try checkWideRows(alloc, io, b, random, null);
        // 2a. Split-K matvec: a 6,656-row matrix (the Muse row-poor
        // geometry) through the row-partial path at 2/4/8 splits, for every
        // encoding with a split body, against the F64 CPU reference at the
        // same bound as the single-pass kernel; the partials are summed in
        // split order, so the difference is F32 rounding order alone. The
        // merged path gets the same treatment: a four-segment 8,704-row plain
        // merge at 2/4 splits, each segment's rows against the CPU.
        {
            const split_rows: usize = 6656;
            const columns: usize = 5120;
            const input = try alloc.alloc(f32, columns);
            defer alloc.free(input);
            for (input) |*x| x.* = random.float(f32) * 2 - 1;
            const split_expected = try alloc.alloc(f32, split_rows);
            defer alloc.free(split_expected);
            const split_decoded = try alloc.alloc(f32, columns);
            defer alloc.free(split_decoded);
            var checked: usize = 0;
            inline for (.{ "k-affine", "k-signed" }) |name| {
                const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
                defer fixtures.deinit();
                var seen: [256]bool = @splat(false);
                for (fixtures.value.rows) |sample| {
                    if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                    seen[sample.encoding] = true;
                    const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, split_rows, columns);
                    defer alloc.free(region);
                    const stride = region.len / split_rows;
                    if (Backend.specializedMatvec(sample.encoding, 0, stride, 0) == null) continue;
                    const kernel = Backend.specializedMatvec(sample.encoding, 0, stride, 0).?;
                    if (Backend.matvecSplitKernel(kernel) == null) continue;
                    const matrix: inference.cpu.Matrix = .{ .rows = split_rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                    const weights = try uploadBytes(b, region);
                    const in_buf = try uploadBytes(b, std.mem.sliceAsBytes(input));
                    const out_buf = try b.create(split_rows * 4);
                    try inference.cpu.matvec(io, matrix, input, split_expected, split_decoded);
                    for ([_]usize{ 2, 4, 8 }) |splits| {
                        try b.begin();
                        try b.matvecSplits(weights, matrix, in_buf, out_buf, splits);
                        try b.commit();
                        for (0..split_rows) |r| {
                            try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], split_decoded);
                            var mass: f64 = 0;
                            for (split_decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                            try expectClose("split-K matvec", out_buf.floats()[r], split_expected[r], @floatCast(mass * 4e-6 + 1e-6));
                        }
                        checked += 1;
                    }
                }
            }
            if (checked == 0) return error.SpecializedPathNotSelected;
            // The merged q/k/v/gate shape: 4 Q4_K segments of 4,096 + 256 +
            // 256 + 4,096 rows.
            {
                const merge_rows = [_]usize{ 4096, 256, 256, 4096 };
                const total: usize = 8704;
                const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
                defer fixtures.deinit();
                var sample_bytes: ?[]const u8 = null;
                for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
                    sample_bytes = sample.bytes;
                    break;
                };
                const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, total, columns);
                defer alloc.free(region);
                const stride = region.len / total;
                const weights = try uploadBytes(b, region);
                const in_buf = try uploadBytes(b, std.mem.sliceAsBytes(input));
                const out = try b.create(total * 4);
                const merge_expected = try alloc.alloc(f32, total);
                defer alloc.free(merge_expected);
                var segs: [4]Backend.Segment = undefined;
                var start: usize = 0;
                for (merge_rows, 0..) |r, i| {
                    segs[i] = .{
                        .weights = weights.slice(start * stride, r * stride),
                        .matrix = .{ .rows = r, .columns = columns, .encoding = 12, .bytes = region[start * stride ..][0 .. r * stride] },
                        .output = out.slice(start * 4, r * 4),
                    };
                    inference.cpu.matvec(io, segs[i].matrix, input, merge_expected[start..][0..r], split_decoded) catch return error.InvalidShape;
                    start += r;
                }
                for ([_]usize{ 2, 4 }) |splits| {
                    try b.begin();
                    try b.matvecSegmentsSplits(&segs, in_buf, .plain, splits);
                    try b.commit();
                    for (0..total) |r| {
                        try inference.quant.row(12, region[r * stride ..][0..stride], split_decoded);
                        var mass: f64 = 0;
                        for (split_decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                        try expectClose("split-K merged segments", out.floats()[r], merge_expected[r], @floatCast(mass * 4e-6 + 1e-6));
                    }
                }
            }
        }
        // 2b. Batched matmul: 40 rows (a full 32-row tile plus a partial
        // one) by the same columns, 37 tokens (two token tiles, the second
        // partial), every fixture encoding. Each token's output row must match
        // the CPU matvec of that token's input within the same tolerance; the
        // padding rows past 37 are never read.
        {
            const mm_rows: usize = 40;
            // 37 tokens select the 64×64 tiles (one full and one partial token
            // tile of 32 under the old geometry; a partial one now), 20 the
            // 32×32 tiles, and 16/9/8/5/1 the 16×8 split-K tiles (8 on one full
            // token tile, 16 and 9 on two, 5 and 1 on a partial one); the buffers
            // hold the larger padding.
            const token_counts = [_]usize{ 37, 20, 16, 9, 8, 5, 1 };
            const padded = Backend.matmulPadded(37);
            const mm_expected = try alloc.alloc(f32, mm_rows);
            defer alloc.free(mm_expected);
            var mm_worst: check_stats.Worst = .{};
            var frag_worst: check_stats.Worst = .{};
            for ([_]usize{ 1280, 5120 }) |columns| {
                const activations = try b.create(padded * columns * 4);
                for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
                const out = try b.create(padded * mm_rows * 4);
                const generic_out = try b.create(padded * mm_rows * 4);
                const decoded = try alloc.alloc(f32, columns);
                defer alloc.free(decoded);
                inline for (.{ "simple", "k-affine", "k-signed", "iq", "ternary", "codebook", "five-bit", "nvfp4" }) |name| {
                    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
                    defer fixtures.deinit();
                    var seen: [256]bool = @splat(false);
                    for (fixtures.value.rows) |sample| {
                        if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                        seen[sample.encoding] = true;
                        for (token_counts) |mm_tokens| {
                            const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, mm_rows, columns);
                            defer alloc.free(region);
                            tameScales(region, sample.encoding);
                            const stride = region.len / mm_rows;
                            const matrix: inference.cpu.Matrix = .{ .rows = mm_rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                            const weights = try uploadBytes(b, region);
                            for (out.floats()) |*v| v.* = std.math.nan(f32);
                            try b.begin();
                            try b.matmul(weights, matrix, activations, columns, out, mm_rows, mm_tokens);
                            try b.commit();
                            // The specialized tile (when the encoding has one) is
                            // compared with the generic F32 tile on the same inputs: its
                            // error against that tile is the half rounding of both
                            // operands alone, bounded relative to Σ|w·x| below.
                            const specialized_kernel = Backend.specializedTile(sample.encoding, weights.offset, stride, mm_tokens);
                            if (specialized_kernel != null) {
                                for (generic_out.floats()) |*v| v.* = std.math.nan(f32);
                                b.generic_only = true;
                                try b.begin();
                                try b.matmul(weights, matrix, activations, columns, generic_out, mm_rows, mm_tokens);
                                try b.commit();
                                b.generic_only = false;
                            }
                            const half = if (specialized_kernel) |k| Backend.matmulGeometry(k).half else false;
                            for (0..mm_tokens) |t| {
                                const x = activations.floats()[t * columns ..][0..columns];
                                try inference.cpu.matvec(io, matrix, x, mm_expected, decoded);
                                for (0..mm_rows) |r| {
                                    try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                                    var mass: f64 = 0;
                                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                                    const got = out.floats()[t * mm_rows + r];
                                    // F32 tiles differ from the CPU by rounding order only; half
                                    // tiles round both operands to 11 bits (relative 2^-11 each).
                                    expectClose("matmul token row", got, mm_expected[r], @floatCast(mass * @as(f64, if (half) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                                        std.debug.print("  encoding {d}, token {d}, row {d}\n", .{ sample.encoding, t, r });
                                        return err;
                                    };
                                    if (specialized_kernel != null) {
                                        const generic = generic_out.floats()[t * mm_rows + r];
                                        if (half) {
                                            if (mass > 0) mm_worst.observe(@abs(@as(f64, got) - generic) / mass);
                                            try expectClose("matmul half tile vs generic F32 tile", got, generic, @floatCast(mass * 2e-4 + 1e-6));
                                        } else if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(generic))) {
                                            std.debug.print("matmul specialized tile differs from generic (encoding {d}, token {d}, row {d}): {d} vs {d}\n", .{ sample.encoding, t, r, got, generic });
                                            return error.MetalMismatch;
                                        }
                                    }
                                }
                            }
                            // The register-fragment tiles: the same rows within
                            // the half-tile bound, every variant of the encoding.
                            if (Backend.specializedMatmulFrag(sample.encoding, weights.offset, stride, mm_tokens)) |frag| {
                                for ([_]inference.metal.Kernel{frag}) |kernel| {
                                    for (out.floats()) |*v| v.* = std.math.nan(f32);
                                    try b.begin();
                                    try b.matmulKernel(kernel, weights, matrix, activations, columns, out, mm_rows, mm_tokens);
                                    try b.commit();
                                    for (0..mm_tokens) |t| {
                                        const x = activations.floats()[t * columns ..][0..columns];
                                        for (0..mm_rows) |r| {
                                            try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                                            var mass: f64 = 0;
                                            for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                                            const got = out.floats()[t * mm_rows + r];
                                            if (mass > 0) frag_worst.observe(@abs(@as(f64, got) - generic_out.floats()[t * mm_rows + r]) / mass);
                                            expectClose("matmul fragment tile vs generic F32 tile", got, generic_out.floats()[t * mm_rows + r], @floatCast(mass * 2e-4 + 1e-6)) catch |err| {
                                                std.debug.print("  {s}, token {d}/{d}, row {d}, columns {d}\n", .{ @tagName(kernel), t, mm_tokens, r, columns });
                                                return err;
                                            };
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            std.debug.print("Matmul half tiles vs the generic F32 tile: worst |difference| / Σ|w·x| {e:.2} (bound 2e-4)\n", .{mm_worst.shown()});
            std.debug.print("Matmul fragment tiles vs the generic F32 tile: worst |difference| / Σ|w·x| {e:.2} (bound 2e-4)\n", .{frag_worst.shown()});
            // Shape rules: rows must be a multiple of 8, columns of 64, and the
            // buffers must hold the padded token rows.
            const small = try b.create(32 * 64 * 4);
            const region = try alloc.alloc(u8, 40 * 64 * 4);
            defer alloc.free(region);
            @memset(region, 0);
            const w = try uploadBytes(b, region);
            const bad_rows: inference.cpu.Matrix = .{ .rows = 36, .columns = 64, .encoding = 0, .bytes = region[0 .. 36 * 64 * 4] };
            if (b.matmul(w, bad_rows, small, 64, small, 64, 1)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
            const ok: inference.cpu.Matrix = .{ .rows = 40, .columns = 64, .encoding = 0, .bytes = region };
            if (b.matmul(w, ok, small, 64, small, 64, 33)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        }
        // The specialized encodings must actually take the specialized path
        // when aligned, and fall back when the weight range or input is not.
        for ([_]u32{ 2, 11, 12, 13, 14, 21, 23 }) |encoding| {
            if (Backend.specializedMatvec(encoding, 0, 2880, 0) == null) return error.SpecializedPathNotSelected;
            if (Backend.specializedMatvec(encoding, 1, 2880, 0) != null) return error.MisalignedWeightsAccepted;
            if (Backend.specializedMatmul(encoding, 0, 2880, 64) == null) return error.SpecializedPathNotSelected;
            if (Backend.specializedMatmul(encoding, 1, 2880, 64) != null) return error.MisalignedWeightsAccepted;
            if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 8).?).tokens != 8) return error.SmallTileNotSelected;
            if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 24).?).tokens != 8) return error.SmallTileNotSelected;
            if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 25).?).tokens != 32) return error.SmallTileNotSelected;
            if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 32).?).tokens != 32) return error.SmallTileNotSelected;
            if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 33).?).tokens != 64) return error.LargeTileNotSelected;
            if (Backend.specializedMatvec(encoding, 0, 2880, 4) != null) return error.MisalignedInputAccepted;
        }
        for ([_]u32{ 11, 21 }) |encoding| {
            if (Backend.specializedMatvec(encoding, 2, 110, 0) == null) return error.AlignmentRuleMismatch;
            if (Backend.specializedMatvec(encoding, 0, 111, 0) != null) return error.MisalignedWeightsAccepted;
        }
        if (Backend.specializedMatvec(12, 8, 2880, 0) != null or Backend.specializedMatvec(23, 8, 2880, 0) == null or Backend.specializedMatvec(14, 2, 2880, 0) == null) return error.AlignmentRuleMismatch;
        // Ternary: any whole-block row at two-byte (PQ2_0) or four-byte (PTQ1_0) alignment.
        if (Backend.specializedMatvec(142, 0, 42 * 34, 0) == null or Backend.specializedMatvec(142, 2, 42 * 34, 0) == null or Backend.specializedMatvec(142, 1, 42 * 34, 0) != null) return error.AlignmentRuleMismatch;
        if (Backend.specializedMatvec(143, 0, 42 * 28, 0) == null or Backend.specializedMatvec(143, 4, 42 * 28, 0) == null or Backend.specializedMatvec(143, 2, 42 * 28, 0) != null) return error.AlignmentRuleMismatch;
        if (Backend.specializedMatmul(142, 0, 42 * 34, 64) == null or Backend.specializedMatmul(143, 0, 42 * 28, 32) == null or Backend.matmulGeometry(Backend.specializedMatmul(143, 0, 42 * 28, 32).?).tokens != 32) return error.AlignmentRuleMismatch;
        if (Backend.matmulGeometry(Backend.specializedMatmul(142, 0, 42 * 34, 8).?).tokens != 8 or Backend.matmulGeometry(Backend.specializedMatmul(143, 0, 42 * 28, 8).?).tokens != 8) return error.AlignmentRuleMismatch;
        // Q4_0: both kernels take any whole-block row (a 42-block row here), at 2-byte alignment.
        if (Backend.specializedMatvec(2, 0, 756, 0) == null or Backend.specializedMatmul(2, 0, 756, 64) == null or Backend.specializedMatvec(2, 2, 2880, 0) == null) return error.AlignmentRuleMismatch;
        // Q8_0: any whole-block row at 2-byte alignment (Inkling's 72-block row), none at an odd offset.
        if (Backend.specializedMatvec(8, 0, 72 * 34, 0) != .matvec_q8_0 or Backend.specializedMatvec(8, 1, 72 * 34, 0) != null) return error.AlignmentRuleMismatch;
        // Its tiles: the fragment tile to `small_chunk_tokens`, the generic one to 32, then 64×64.
        if (Backend.specializedTile(8, 0, 72 * 34, 8) != .matmul_q8_0_f2 or Backend.specializedTile(8, 0, 72 * 34, 32) != null or Backend.specializedTile(8, 0, 72 * 34, 256) != .matmul_q8_0) return error.AlignmentRuleMismatch;
        // F32 (16-byte) and BF16 (8-byte) have specialized matvecs and no specialized matmul tiles.
        if (Backend.specializedMatvec(0, 0, 4096, 0) != .matvec_f32 or Backend.specializedMatvec(0, 8, 4096, 0) != null or Backend.specializedMatmul(0, 0, 4096, 64) != null) return error.AlignmentRuleMismatch;
        if (Backend.specializedMatvec(30, 0, 4096, 0) != .matvec_bf16 or Backend.specializedMatvec(30, 4, 4096, 0) != null or Backend.specializedMatmul(30, 0, 4096, 64) != null) return error.AlignmentRuleMismatch;
        for ([_]u32{ 1, 20 }) |encoding| if (Backend.specializedMatvec(encoding, 0, 4096, 0) != null or Backend.specializedMatmul(encoding, 0, 4096, 64) != null) return error.GenericEncodingSpecialized;
        // A misaligned weight slice still computes correctly through the fallback:
        // the same Q4_K matrix copied 8 bytes into a larger buffer.
        {
            const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
            defer fixtures.deinit();
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
                sample_bytes = sample.bytes;
                break;
            };
            const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, rows, 1280);
            defer alloc.free(region);
            const shifted = try b.create(region.len + 16);
            @memcpy(shifted.host[8..][0..region.len], region);
            const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = 1280, .encoding = 12, .bytes = region };
            const input = try alloc.alloc(f32, 1280);
            defer alloc.free(input);
            for (input) |*x| x.* = random.float(f32) * 2 - 1;
            const decoded = try alloc.alloc(f32, 1280);
            defer alloc.free(decoded);
            try inference.cpu.matvec(io, matrix, input, expected, decoded);
            try matvecOnce(b, matrix, shifted.slice(8, region.len), input, actual);
            const stride = region.len / rows;
            for (0..rows) |r| {
                try inference.quant.row(12, region[r * stride ..][0..stride], decoded);
                var mass: f64 = 0;
                for (decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                try expectClose("misaligned fallback", actual[r], expected[r], @floatCast(mass * 4e-6 + 1e-6));
            }
        }

        // 2c. Multi-row matvec: 2, 5, and 8 activation rows against the CPU
        // matvec of each row, every fixture encoding, specialized and generic.
        // The multi-row bodies decode weights in F32 exactly as the single-row
        // matvec, so the same relative-to-mass bound applies; the routing is
        // pinned below.
        {
            var rows_worst: check_stats.Worst = .{};
            for ([_]usize{ 2, 5, 8 }) |row_tokens| {
                for ([_]usize{ 704, 1280, 5120 }) |columns| {
                    const activations = try b.create(row_tokens * columns * 4);
                    for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
                    const decoded = try alloc.alloc(f32, columns);
                    defer alloc.free(decoded);
                    inline for (.{ "simple", "k-affine", "k-signed", "iq", "ternary", "codebook", "five-bit", "nvfp4" }) |name| {
                        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
                        defer fixtures.deinit();
                        var seen: [256]bool = @splat(false);
                        for (fixtures.value.rows) |sample| {
                            if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                            if (columns % 256 != 0 and sample.encoding != 2) continue; // 704: Q4_0 alone
                            seen[sample.encoding] = true;
                            const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
                            defer alloc.free(region);
                            const stride = region.len / rows;
                            const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                            const weights = try uploadBytes(b, region);
                            const out = try b.create(row_tokens * rows * 4);
                            for ([_]bool{ false, true }) |generic| {
                                b.generic_only = generic;
                                try b.begin();
                                try b.matvecRows(weights, matrix, activations, columns, out, rows, row_tokens);
                                try b.commit();
                                b.generic_only = false;
                                for (0..row_tokens) |t| {
                                    const x = activations.floats()[t * columns ..][0..columns];
                                    try inference.cpu.matvec(io, matrix, x, expected, decoded);
                                    for (0..rows) |r| {
                                        try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                                        var mass: f64 = 0;
                                        for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                                        const got = out.floats()[t * rows + r];
                                        const bound = @as(f64, mass * 4e-6 + 1e-6);
                                        if (mass > 0) rows_worst.observe(@abs(@as(f64, got) - expected[r]) / mass);
                                        expectClose(if (generic) "matvec rows (generic)" else "matvec rows", got, expected[r], @floatCast(bound)) catch |err| {
                                            std.debug.print("  encoding {d}, tokens {d}, row {d}\n", .{ sample.encoding, row_tokens, r });
                                            return err;
                                        };
                                    }
                                }
                            }
                        }
                    }
                }
            }
            std.debug.print("Multi-row matvec vs CPU (2/5/8 rows): worst |difference| / Σ|w·x| {e:.2} (bound 4e-6)\n", .{rows_worst.shown()});
            // Selection: `matmul` routes 2-row batches to the multi-row matvec,
            // 3-row ones for the K-quants only; one row, more rows, or the
            // end of the instantiated range stay on the tile
            // (`matvec_rows_max` is the kernel range, not the routing one).
            for ([_]u32{ 12, 13, 14, 23 }) |encoding| {
                const three = encoding != 23;
                if (Backend.usesMatvecRows(encoding, 1) or !Backend.usesMatvecRows(encoding, 2) or Backend.usesMatvecRows(encoding, 3) != three or
                    Backend.usesMatvecRows(encoding, 4) or Backend.usesMatvecRows(encoding, Backend.matvec_rows_max)) return error.MatvecRowsSelection;
            }
            if (Backend.small_batch_rows != 3 or Backend.matvec_rows_max != 8) return error.MatvecRowsSelection;
            // Each encoding with a multi-row body selects the instantiation
            // of exactly its token count.
            for ([_]struct { u32, []const u8 }{ .{ 12, "q4_k" }, .{ 13, "q5_k" }, .{ 14, "q6_k" }, .{ 23, "iq4_xs" } }) |body| {
                for (2..Backend.matvec_rows_max + 1) |tokens| {
                    var want: [32]u8 = undefined;
                    const name = try std.fmt.bufPrint(&want, "matvec_rows_{s}_t{d}", .{ body[1], tokens });
                    const kernel = Backend.specializedMatvecRows(body[0], tokens, 0, 4096, 0) orelse return error.MatvecRowsSelection;
                    if (!std.mem.eql(u8, @tagName(kernel), name)) return error.MatvecRowsSelection;
                }
            }
            // One row is refused by the kernel itself, never silently served.
            const one_fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
            defer one_fixtures.deinit();
            var one_bytes: ?[]const u8 = null;
            for (one_fixtures.value.rows) |sample| if (sample.encoding == 12) {
                one_bytes = sample.bytes;
                break;
            };
            const one_region = try tiledMatrix(alloc, one_bytes orelse return error.FixtureMissing, 12, 8, 1280);
            defer alloc.free(one_region);
            const one_w = try uploadBytes(b, one_region);
            const one_x = try b.create(1280 * 4);
            const one_o = try b.create(8 * 4);
            if (b.matvecRows(one_w, .{ .rows = 8, .columns = 1280, .encoding = 12, .bytes = one_region }, one_x, 1280, one_o, 8, 1)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        }
    }

    // 3. Regression: Q4_K half subnormal scales must decode like the CPU.
    {
        var block: [144]u8 = @splat(0);
        block[0] = 1; // smallest positive half
        @memset(block[4..16], 1); // scale fields
        @memset(block[16..144], 0xff);
        var decoded: [256]f32 = undefined;
        try inference.quant.row(12, &block, &decoded);
        var input: [256]f32 = @splat(1);
        var actual: [1]f32 = undefined;
        try matvecOnce(b, .{ .columns = 256, .rows = 1, .encoding = 12, .bytes = &block }, try uploadBytes(b, &block), &input, &actual);
        var expected: f32 = 0;
        for (decoded) |value| expected += value;
        try expectClose("subnormal Q4_K", actual[0], expected, 1e-9);
    }

    // 4. Dense F32/F16 use the same dispatch geometry, including multiple rows.
    for ([_]u32{ 0, 1 }) |encoding| {
        const width: usize = if (encoding == 0) 4 else 2;
        const region = try alloc.alloc(u8, 3 * 32 * width);
        defer alloc.free(region);
        for (0..96) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 8;
            if (encoding == 0) std.mem.writeInt(u32, region[i * 4 ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, region[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
        }
        var x: [32]f32 = undefined;
        for (&x, 0..) |*value, i| value.* = @as(f32, @floatFromInt(i)) / 32;
        var expected_dense: [3]f32 = undefined;
        var actual_dense: [3]f32 = undefined;
        var row: [32]f32 = undefined;
        const matrix: inference.cpu.Matrix = .{ .rows = 3, .columns = 32, .encoding = encoding, .bytes = region };
        try inference.cpu.matvec(io, matrix, &x, &expected_dense, &row);
        try matvecOnce(b, matrix, try uploadBytes(b, region), &x, &actual_dense);
        for (expected_dense, actual_dense) |e, a| try expectClose("dense", a, e, 1e-6);
    }

    // 5. Pinned recurrent fixtures: carry GPU state through all DeltaNet steps
    // (one head, explicit scale) and all convolution steps (history in place).
    {
        const fixture = try std.json.parseFromSlice(RecurrentFixture, alloc, @embedFile("src/backends/cpu/fixtures/recurrent.json"), .{});
        defer fixture.deinit();
        const first = fixture.value.delta[0];
        const keys = first.key.len;
        const values = first.value.len;
        const state = try upload(b, first.state);
        const qkv = try b.create((2 * keys + values) * 4);
        const decay = try b.create(4);
        const beta = try b.create(4);
        const out = try b.create(values * 4);
        for (fixture.value.delta) |case| {
            @memcpy(qkv.floats()[0..keys], case.query);
            @memcpy(qkv.floats()[keys..][0..keys], case.key);
            @memcpy(qkv.floats()[2 * keys ..][0..values], case.value);
            decay.floats()[0] = case.log_decay;
            beta.floats()[0] = case.beta;
            try b.begin();
            try b.delta(state, qkv, decay, beta, out, .{ .qheads = 1, .vheads = 1, .keys = keys, .values = values, .scale = case.scale });
            try b.commit();
            for (out.floats()[0..values], case.output) |got, want| try expectClose("delta output", got, want, 1e-5);
            for (state.floats(), case.next_state) |got, want| try expectClose("delta state", got, want, 1e-5);
        }
        const conv_first = fixture.value.convolution[0];
        const history = try upload(b, conv_first.history);
        const weights = try b.create(conv_first.weights.len * 4);
        const input = try b.create(conv_first.input.len * 4);
        const conv_out = try b.create(conv_first.input.len * 4);
        for (fixture.value.convolution) |case| {
            @memcpy(weights.floats(), case.weights);
            @memcpy(input.floats(), case.input);
            try b.begin();
            try b.convolution(history, input, weights, conv_out, case.input.len, case.kernel);
            try b.commit();
            for (conv_out.floats(), case.output) |got, want| try expectClose("convolution output", got, want, 1e-6);
            for (history.floats(), case.next_history) |got, want| try expectClose("convolution history", got, want, 0);
        }
    }

    // 6. Two heads sharing Q/K, rectangular state, three recurrent updates
    // against the CPU reference with our own state carried on both sides.
    {
        var expected_state: [12]f32 = undefined;
        for (&expected_state, 0..) |*cpu, i| cpu.* = @as(f32, @floatFromInt(i)) / 20;
        const state = try upload(b, &expected_state);
        const qkv = try upload(b, &.{ 0.2, -0.3, 0.1, 0.4, 0.2, -0.1, 0.5, -0.2, 0.1, 0.8 });
        const decay = try upload(b, &.{ -0.2, -0.5 });
        const beta = try upload(b, &.{ 0.3, 0.7 });
        const gpu_out = try b.create(4 * 4);
        var cpu_out: [4]f32 = undefined;
        var scratch: [8]f64 = undefined;
        for (0..3) |_| {
            try b.begin();
            try b.delta(state, qkv, decay, beta, gpu_out, .{ .qheads = 1, .vheads = 2, .keys = 3, .values = 2, .scale = 1.0 / @sqrt(@as(f32, 3)) });
            try b.commit();
            const q = qkv.floats();
            for (0..2) |head| {
                const slice = expected_state[head * 6 ..][0..6];
                try inference.cpu.recurrent.delta(.{ .query = q[0..3], .key = q[3..6], .value = q[6 + head * 2 ..][0..2], .log_decay = decay.floats()[head], .beta = beta.floats()[head], .scale = 1.0 / @sqrt(@as(f32, 3)) }, slice, slice, cpu_out[head * 2 ..][0..2], &scratch);
            }
            for (state.floats(), expected_state) |g, c| try expectClose("multihead state", g, c, 1e-6);
            for (gpu_out.floats(), cpu_out) |g, c| try expectClose("multihead output", g, c, 1e-6);
        }
    }

    // 6b. Grouped value heads (value head h reads Q/K head h / 2): three
    // sequential steps against the CPU, then the same three tokens as one
    // chunk; the gated shared-expert add.
    {
        const qh = 2;
        const vh = 4;
        const keys = 8;
        const values = 32;
        const width = 2 * qh * keys + vh * values;
        var tokens: [3 * width]f32 = undefined;
        for (&tokens, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.5;
        var decays: [3 * vh]f32 = undefined;
        var betas: [3 * vh]f32 = undefined;
        for (&decays, &betas, 0..) |*d, *bt, i| {
            d.* = -0.1 - 0.05 * @as(f32, @floatFromInt(i % 5));
            bt.* = 0.2 + 0.1 * @as(f32, @floatFromInt(i % 7));
        }
        var expected_state: [vh * values * keys]f32 = @splat(0);
        var expected_out: [3 * vh * values]f32 = undefined;
        var scratch: [values * (keys + 1)]f64 = undefined;
        const scale = 1.0 / @sqrt(@as(f32, keys));
        for (0..3) |t| {
            const row = tokens[t * width ..][0..width];
            for (0..vh) |h| {
                const kh = h / (vh / qh);
                const slice = expected_state[h * values * keys ..][0 .. values * keys];
                try inference.cpu.recurrent.delta(.{ .query = row[kh * keys ..][0..keys], .key = row[qh * keys + kh * keys ..][0..keys], .value = row[2 * qh * keys + h * values ..][0..values], .log_decay = decays[t * vh + h], .beta = betas[t * vh + h], .scale = scale }, slice, slice, expected_out[(t * vh + h) * values ..][0..values], &scratch);
            }
        }
        const state = try b.create(expected_state.len * 4);
        const step_out = try b.create(vh * values * 4);
        for (0..3) |t| {
            const qkv = try upload(b, tokens[t * width ..][0..width]);
            const decay = try upload(b, decays[t * vh ..][0..vh]);
            const beta = try upload(b, betas[t * vh ..][0..vh]);
            try b.begin();
            try b.delta(state, qkv, decay, beta, step_out, .{ .qheads = qh, .vheads = vh, .keys = keys, .values = values, .scale = scale, .grouped = true });
            try b.commit();
            for (step_out.floats(), expected_out[t * vh * values ..][0 .. vh * values]) |g, c| try expectClose("grouped delta output", g, c, 1e-5);
        }
        for (state.floats(), expected_state) |g, c| try expectClose("grouped delta state", g, c, 1e-5);
        var padded: [32 * width]f32 = @splat(0);
        @memcpy(padded[0..tokens.len], &tokens);
        const chunk_state = try b.create(expected_state.len * 4);
        const chunk_out = try b.create(3 * vh * values * 4);
        try b.begin();
        try b.deltaChunk(chunk_state, try upload(b, &padded), try upload(b, &decays), try upload(b, &betas), chunk_out, .{ .qheads = qh, .vheads = vh, .keys = keys, .values = values, .count = 3, .in_stride = width, .gate_stride = vh, .out_stride = vh * values, .scale = scale, .grouped = true });
        try b.commit();
        for (chunk_out.floats(), expected_out) |g, c| try expectClose("grouped delta chunk output", g, c, 1e-5);
        for (chunk_state.floats(), expected_state) |g, c| try expectClose("grouped delta chunk state", g, c, 1e-5);

        const hidden = 300;
        var gate: [hidden]f32 = undefined;
        var input: [2 * hidden]f32 = undefined;
        var x: [2 * hidden]f32 = undefined;
        var y: [2 * hidden]f32 = undefined;
        for (&gate, 0..) |*g, i| g.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.05;
        for (&input, &x, &y, 0..) |*in, *xv, *yv, i| {
            const f: f32 = @floatFromInt(i);
            in.* = @sin(f * 0.07);
            xv.* = @cos(f * 0.03);
            yv.* = @sin(f * 0.05) * 2;
        }
        const x_buffer = try upload(b, &x);
        try b.begin();
        try b.sharedExpertAdd(x_buffer, try upload(b, &y), try upload(b, &gate), try upload(b, &input), hidden, 2, hidden, hidden);
        try b.commit();
        for (0..2) |r| {
            var dot: f64 = 0;
            for (gate, input[r * hidden ..][0..hidden]) |g, in| dot += @as(f64, g) * in;
            const s = 1 / (1 + @exp(-dot));
            for (x_buffer.floats()[r * hidden ..][0..hidden], x[r * hidden ..][0..hidden], y[r * hidden ..][0..hidden]) |got, x0, y0| try expectClose("shared expert add", got, @floatCast(x0 + s * y0), 1e-5);
        }
    }

    // 7. Pinned attention fixtures through the three-pass GPU attention.
    {
        const fixture = try std.json.parseFromSlice(AttentionFixture, alloc, @embedFile("src/backends/cpu/fixtures/attention.json"), .{});
        defer fixture.deinit();
        for (fixture.value.cases) |case| {
            const keys = try upload(b, case.keys);
            const values = try upload(b, case.values);
            const queries = try upload(b, case.queries);
            const scores = try b.create(case.query_heads * case.visible_tokens * 4);
            const out = try b.create(case.output.len * 4);
            try b.begin();
            try b.attention(keys, values, queries, scores, out, .{ .query_heads = case.query_heads, .kv_heads = case.kv_heads, .key_width = case.key_width, .value_width = case.value_width, .visible = case.visible_tokens, .scale = case.scale });
            try b.commit();
            for (out.floats(), case.output) |got, want| try expectClose("attention", got, want, 1e-5);
        }
    }

    // 8. Model-shaped attention at a long visible prefix against the CPU
    // reference: 24 query heads, 4 KV heads, width 256, 1,021 visible tokens.
    {
        var prng = std.Random.DefaultPrng.init(0xa77e);
        const random = prng.random();
        const tokens: usize = 1024;
        const keys = try b.create(tokens * 4 * 256 * 4);
        const values = try b.create(tokens * 4 * 256 * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        const queries = try b.create(24 * 256 * 4);
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens - 3, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() };
        var expected: [24 * 256]f32 = undefined;
        const scratch = try alloc.alloc(f64, tokens);
        defer alloc.free(scratch);
        try inference.cpu.attention.apply(input, &expected, scratch);
        const scores = try b.create(24 * tokens * 4);
        const out = try b.create(24 * 256 * 4);
        try b.begin();
        try b.attention(keys, values, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens - 3, .scale = 1.0 / 16.0 });
        try b.commit();
        for (expected, out.floats()) |e, a| try expectClose("long attention", a, e, 2e-5);
    }

    // 8b. Causal tiled attention for a prefill chunk against the CPU
    // reference per query row: 256 queries at positions 1,792..2,047 over a
    // 2,048-row cache (every row compared, F64 reference, its own visible
    // prefix), 8 queries over a 16,384-row cache, then tails and poison: a chunk whose count and total are not
    // multiples of 8 or 32, with 1e30 in every key/value row after query row
    // 20's horizon — rows 0..20 must match the clean reference and the later
    // rows (which legitimately see the poison) must stay finite — plus the
    // single-token and three-token prompts from an empty cache.
    {
        var prng = std.Random.DefaultPrng.init(0xe21);
        const random = prng.random();
        const Case = struct { position: usize, count: usize, poison_after: ?usize };
        const cases = [_]Case{ .{ .position = 1792, .count = 256, .poison_after = null }, .{ .position = 5, .count = 37, .poison_after = 20 }, .{ .position = 0, .count = 1, .poison_after = null }, .{ .position = 0, .count = 3, .poison_after = null }, .{ .position = 16376, .count = 8, .poison_after = null } };
        var worst: check_stats.Worst = .{};
        for (cases) |case| {
            const total = case.position + case.count;
            const rows = Backend.attentionChunkRows(case.count);
            const keys = try b.create(total * 4 * 256 * 4);
            const values = try b.create(total * 4 * 256 * 4);
            const queries = try b.create(rows * 24 * 256 * 4);
            const out = try b.create(rows * 6144 * 4);
            for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
            for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
            for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
            const checked_rows = if (case.poison_after) |t| t + 1 else case.count;
            if (case.poison_after) |t| {
                @memset(keys.floats()[(case.position + t + 1) * 1024 ..], 1e30);
                @memset(values.floats()[(case.position + t + 1) * 1024 ..], 1e30);
            }
            try b.begin();
            try b.attentionChunk(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 });
            try b.commit();
            const scratch = try alloc.alloc(f64, total);
            defer alloc.free(scratch);
            var expected: [24 * 256]f32 = undefined;
            for (0..checked_rows) |t| {
                const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = queries.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = keys.floats(), .values = values.floats() };
                try inference.cpu.attention.apply(input, &expected, scratch);
                for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                    worst.observe(@abs(a - e));
                    try expectClose("chunk attention", a, e, 1e-5);
                }
            }
            for (out.floats()[checked_rows * 6144 .. case.count * 6144]) |a| if (!std.math.isFinite(a)) return error.NonFiniteOutput;
        }
        std.debug.print("Chunk attention vs CPU F64 per row, up to 16,384 visible: max abs {e:.3} (bound 1e-5)\n", .{worst.shown()});
        // Contract: padded rows, widths, and cache coverage are validated before dispatch.
        const small = try b.create(8 * 4);
        try b.begin();
        if (b.attentionChunk(small, small, small, small, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = 0, .count = 1, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.attentionChunk(small, small, small, small, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 264, .position = 0, .count = 1, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        try b.commit();
    }

    // 8d. F16 KV cache. `nu_pack_half` must round exactly as the
    // CPU's `@floatCast` (nearest even), so a host conversion of the same
    // floats is bit-identical. The half decode attention (1,021 visible,
    // F32 queries) is checked two ways: against the CPU reference over the
    // *rounded* values (the kernel's own error, same bound as the F32
    // kernel) and against the reference over the original floats (what the
    // rounding costs, printed for the record). The half chunk attention
    // reads half keys, values, and queries and rounds its probability tile
    // to half (matrix operands share one type), so its bound against the
    // rounded reference allows a 2^-11 relative perturbation of every
    // softmax weight over values of magnitude up to about 2: 1e-3
    // absolute, reached only when few keys are visible (the errors average
    // out over long prefixes; the measured worst is printed). Its poison
    // value is 6e4 (finite in half).
    {
        var prng = std.Random.DefaultPrng.init(0xc13);
        const random = prng.random();
        const tokens: usize = 1024;
        const keys = try b.create(tokens * 1024 * 4);
        const values = try b.create(tokens * 1024 * 4);
        const queries = try b.create(24 * 256 * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const keys_h = try b.create(tokens * 1024 * 2);
        const values_h = try b.create(tokens * 1024 * 2);
        try b.begin();
        try b.packHalf(&.{ .{ .dst = keys_h, .src = keys, .count = tokens * 1024 }, .{ .dst = values_h, .src = values, .count = tokens * 1024 } });
        try b.commit();
        const rounded_keys = try alloc.alloc(f32, tokens * 1024);
        defer alloc.free(rounded_keys);
        const rounded_values = try alloc.alloc(f32, tokens * 1024);
        defer alloc.free(rounded_values);
        for ([_]struct { h: Buffer, f: Buffer, r: []f32 }{ .{ .h = keys_h, .f = keys, .r = rounded_keys }, .{ .h = values_h, .f = values, .r = rounded_values } }) |pair| {
            const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. tokens * 1024];
            for (halves, pair.f.floats(), pair.r) |got, original, *r| {
                const want: f16 = @floatCast(original);
                if (got != @as(u16, @bitCast(want))) return error.MetalPackMismatch;
                r.* = want;
            }
        }
        const visible = tokens - 3;
        var expected_rounded: [24 * 256]f32 = undefined;
        var expected_exact: [24 * 256]f32 = undefined;
        const scratch = try alloc.alloc(f64, tokens);
        defer alloc.free(scratch);
        try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = visible, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = rounded_keys, .values = rounded_values }, &expected_rounded, scratch);
        try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = visible, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected_exact, scratch);
        const scores = try b.create(24 * tokens * 4);
        const out = try b.create(24 * 256 * 4);
        try b.begin();
        try b.attention(keys_h, values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = visible, .scale = 1.0 / 16.0, .precision = .f16 });
        try b.commit();
        var worst_exact: check_stats.Worst = .{};
        var worst_rounded: check_stats.Worst = .{};
        var sum_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for (expected_rounded, expected_exact, out.floats()) |r, e, a| {
            try expectClose("half attention", a, r, 2e-5);
            worst_rounded.observe(@abs(a - r));
            worst_exact.observe(@abs(a - e));
            sum_sq += @as(f64, a - e) * (a - e);
            ref_sq += @as(f64, e) * e;
        }
        std.debug.print("F16 KV decode attention, 1,021 visible: vs CPU over the rounded cache max abs {e:.3} (bound 2e-5); vs CPU over the F32 cache max abs {e:.3}, relative RMS {e:.3}\n", .{ worst_rounded.shown(), worst_exact.shown(), @sqrt(sum_sq / ref_sq) });

        // Half chunk attention on the cases, against the CPU reference over
        // the rounded keys, values, and queries.
        const Case = struct { position: usize, count: usize, poison_after: ?usize };
        const cases = [_]Case{ .{ .position = 1792, .count = 256, .poison_after = null }, .{ .position = 5, .count = 37, .poison_after = 20 }, .{ .position = 0, .count = 1, .poison_after = null }, .{ .position = 0, .count = 3, .poison_after = null }, .{ .position = 16376, .count = 8, .poison_after = null } };
        var worst_chunk: check_stats.Worst = .{};
        for (cases) |case| {
            const total = case.position + case.count;
            const rows = Backend.attentionChunkRows(case.count);
            const k32 = try b.create(total * 1024 * 4);
            const v32 = try b.create(total * 1024 * 4);
            const q32 = try b.create(rows * 24 * 256 * 4);
            for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
            for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
            for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
            const checked_rows = if (case.poison_after) |t| t + 1 else case.count;
            if (case.poison_after) |t| {
                @memset(k32.floats()[(case.position + t + 1) * 1024 ..], 6e4);
                @memset(v32.floats()[(case.position + t + 1) * 1024 ..], 6e4);
            }
            const k16 = try b.create(total * 1024 * 2);
            const v16 = try b.create(total * 1024 * 2);
            const q16 = try b.create(rows * 24 * 256 * 2);
            const out_c = try b.create(rows * 6144 * 4);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = k16, .src = k32, .count = total * 1024 }, .{ .dst = v16, .src = v32, .count = total * 1024 } });
            try b.packHalf(&.{.{ .dst = q16, .src = q32, .count = rows * 24 * 256 }});
            try b.attentionChunk(k16, v16, q16, out_c, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = .f16 });
            try b.commit();
            // The rounded operands, read back from the packed buffers, are the reference's inputs.
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = k16, .f = k32 }, .{ .h = v16, .f = v32 }, .{ .h = q16, .f = q32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
            const chunk_scratch = try alloc.alloc(f64, total);
            defer alloc.free(chunk_scratch);
            var expected: [24 * 256]f32 = undefined;
            for (0..checked_rows) |t| {
                try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats(), .values = v32.floats() }, &expected, chunk_scratch);
                for (expected, out_c.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                    worst_chunk.observe(@abs(a - e));
                    try expectClose("half chunk attention", a, e, 1e-3);
                }
            }
            for (out_c.floats()[checked_rows * 6144 .. case.count * 6144]) |a| if (!std.math.isFinite(a)) return error.NonFiniteOutput;
        }
        std.debug.print("F16 KV chunk attention vs CPU over the rounded operands per row: max abs {e:.3} (bound 1e-3)\n", .{worst_chunk.shown()});
        // Contract: pair count, zero count, overlap, and half alignment are refused before dispatch.
        const small = try b.create(64);
        try b.begin();
        try std.testing.expectError(error.InvalidShape, b.packHalf(&.{}));
        try std.testing.expectError(error.InvalidShape, b.packHalf(&.{.{ .dst = small, .src = small, .count = 0 }}));
        try std.testing.expectError(error.InvalidShape, b.packHalf(&.{.{ .dst = small, .src = small, .count = 8 }}));
        try std.testing.expectError(error.InvalidShape, b.packHalf(&.{ .{ .dst = small, .src = keys, .count = 8 }, .{ .dst = small, .src = keys, .count = 8 }, .{ .dst = small, .src = keys, .count = 8 } }));
        try std.testing.expectError(error.InvalidShape, b.attention(keys_h.slice(1, keys_h.len - 1), values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0, .precision = .f16 }));
        try std.testing.expectError(error.InvalidShape, b.attention(keys_h, values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens + 1, .scale = 1.0 / 16.0, .precision = .f16 }));
        try b.commit();
    }

    // 8e. Flash-decoding attention: the pinned fixtures (tiny widths,
    // one split, mostly empty SIMD groups) at the three-pass tolerance, then
    // the model shape at 257 visible (two splits, the second short), 1,021,
    // 16,385 (64 uneven splits), and 32,000 rows against the F64 CPU
    // reference, F32 cache and F16 cache (over the rounded rows: this
    // kernel keeps queries and probabilities F32, so the F16 bound is the
    // F32 one). The bound widens with the row count: F32 online sums over
    // 32,000 terms.
    {
        const fixture = try std.json.parseFromSlice(AttentionFixture, alloc, @embedFile("src/backends/cpu/fixtures/attention.json"), .{});
        defer fixture.deinit();
        for (fixture.value.cases) |case| {
            const keys = try upload(b, case.keys);
            const values = try upload(b, case.values);
            const queries = try upload(b, case.queries);
            const partials = try b.create(Backend.attentionDecodePartials(case.query_heads, case.value_width) * 4);
            const out = try b.create(case.output.len * 4);
            try b.begin();
            try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = case.query_heads, .kv_heads = case.kv_heads, .key_width = case.key_width, .value_width = case.value_width, .visible = case.visible_tokens, .scale = case.scale });
            try b.commit();
            for (out.floats(), case.output) |got, want| try expectClose("decode attention fixture", got, want, 1e-5);
        }
        var prng = std.Random.DefaultPrng.init(0xc14);
        const random = prng.random();
        const partials = try b.create(Backend.attentionDecodePartials(24, 256) * 4);
        const out = try b.create(24 * 256 * 4);
        const queries = try b.create(24 * 256 * 4);
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const Case = struct { visible: usize, bound: f32 };
        for ([_]Case{ .{ .visible = 257, .bound = 2e-5 }, .{ .visible = 1021, .bound = 2e-5 }, .{ .visible = 16385, .bound = 1e-4 }, .{ .visible = 32000, .bound = 1e-4 } }) |case| {
            const tokens = case.visible;
            const keys = try b.create(tokens * 1024 * 4);
            const values = try b.create(tokens * 1024 * 4);
            for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
            for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
            const scratch = try alloc.alloc(f64, tokens);
            defer alloc.free(scratch);
            var expected: [24 * 256]f32 = undefined;
            try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected, scratch);
            try b.begin();
            try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens, .scale = 1.0 / 16.0 });
            try b.commit();
            var worst: check_stats.Worst = .{};
            for (expected, out.floats()) |e, a| {
                worst.observe(@abs(a - e));
                try expectClose("decode attention f32", a, e, case.bound);
            }
            // The same rows rounded to half, the reference over the rounded values.
            const keys_h = try b.create(tokens * 1024 * 2);
            const values_h = try b.create(tokens * 1024 * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys_h, .src = keys, .count = tokens * 1024 }, .{ .dst = values_h, .src = values, .count = tokens * 1024 } });
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys_h, .f = keys }, .{ .h = values_h, .f = values } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. tokens * 1024];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
            try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected, scratch);
            try b.begin();
            try b.attentionDecode(keys_h, values_h, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens, .scale = 1.0 / 16.0, .precision = .f16 });
            try b.commit();
            var worst_h: check_stats.Worst = .{};
            for (expected, out.floats()) |e, a| {
                worst_h.observe(@abs(a - e));
                try expectClose("decode attention f16", a, e, case.bound);
            }
            std.debug.print("Flash-decoding attention, {d} visible ({d} splits) vs CPU F64: F32 cache max abs {e:.3}, F16 cache over the rounded rows {e:.3} (bound {e:.0})\n", .{ tokens, Backend.attentionDecodeSplits(tokens), worst.shown(), worst_h.shown(), case.bound });
        }
        // Contract: group size, widths, partial and cache coverage are refused before dispatch.
        const small = try b.create(64);
        try b.begin();
        try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, out, .{ .query_heads = 36, .kv_heads = 5, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
        try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 264, .visible = 1, .scale = 1.0 / 16.0 }));
        try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, queries, small, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
        try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
        try b.commit();
    }

    // 8e'. The Q8_0 cache: pack, unpack, and the split pass.
    try checkQ8Cache(alloc, b);

    // 8f. The Gemma 4 attention geometry, both chunk bodies.
    try checkWindowedAndWideAttention(alloc, b, false);
    try checkWindowedAndWideAttention(alloc, b, true);
    try checkChunkAttentionReuse(alloc, b);
    try checkChunkAttentionMaterialized(alloc, b);
    try @import("attention-modes-metal-check.zig").check(alloc, b);
    try @import("inkling2-rowwise-metal-check.zig").check(alloc, io, b);
    try @import("hyper-metal-check.zig").check(alloc, io, b);
    try @import("sparse-metal-check.zig").check(alloc, b);
    try checkAttentionVerify(alloc, b);
    try checkWindowAttention(alloc, b);
    try checkSegmentAttention(alloc, b);
    try checkGroupedSegmentAttention(alloc, b);
    try checkVisionSpanAttention(alloc, b);
    try checkGeluErfRows(alloc, b);
    try checkFusedNorms(alloc, b);
    try checkDenseEncodings(alloc, io, b);
    try checkVisionNorms(alloc, b);
    try checkAudioKernels(alloc, b);
    try checkAsrKernels(alloc, b);
    try checkCohereKernels(alloc, b);
    try checkCohereHeads(alloc, io, b);
    try @import("tts-metal-check.zig").check(alloc, b);

    // 8c. Chunkwise DeltaNet: a 70-token layer chunk (sub-chunks of
    // 32, 32, and 6) on the model shape (16 Q/K heads broadcast to 48 value
    // heads by h % 16, 128×128 state per head, L2-normalized q/k) against the
    // CPU chunkwise reference per head (F64) and against 70 sequential CPU
    // steps per head (F32 state between steps). The qkv rows past `count`
    // are NaN: the kernel must never read them.
    {
        var prng = std.Random.DefaultPrng.init(0xde17a);
        const random = prng.random();
        const count: usize = 70;
        const rows = Backend.deltaChunkRows(count);
        const in_stride: usize = 10240;
        const qkv = try b.create(rows * in_stride * 4);
        const decays = try b.create(count * 48 * 4);
        const betas = try b.create(count * 48 * 4);
        const out = try b.create(count * 6144 * 4);
        const state = try b.create(48 * 128 * 128 * 4);
        for (qkv.floats()[0 .. count * in_stride]) |*x| x.* = random.floatNorm(f32);
        @memset(qkv.floats()[count * in_stride ..], std.math.nan(f32));
        for (0..count) |t| {
            const row = qkv.floats()[t * in_stride ..][0..in_stride];
            for (0..32) |h| { // q heads 0..16, k heads 16..32: L2-normalize each 128-wide head
                const v = row[h * 128 ..][0..128];
                var norm: f64 = 0;
                for (v) |x| norm += @as(f64, x) * x;
                const inv: f32 = @floatCast(1.0 / @sqrt(norm + 1e-6));
                for (v) |*x| x.* *= inv;
            }
        }
        for (decays.floats()) |*d| d.* = -random.float(f32) * 0.5;
        for (betas.floats()) |*x| x.* = random.float(f32);
        for (state.floats()) |*x| x.* = random.floatNorm(f32) * 0.1;
        const start = try alloc.dupe(f32, state.floats());
        defer alloc.free(start);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 128));
        // The two-dispatch form must give the one-dispatch form's bits.
        const split_state = try b.create(state.len);
        @memcpy(split_state.floats(), start);
        const split_out = try b.create(out.len);
        const gram = try b.create(Backend.deltaGramFloats(48, count) * 4);
        try b.begin();
        try b.deltaChunk(split_state, qkv, decays, betas, split_out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = count, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale, .gram = gram });
        try b.commit();
        try b.begin();
        try b.deltaChunk(state, qkv, decays, betas, out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = count, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale });
        try b.commit();
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(out.floats()), std.mem.sliceAsBytes(split_out.floats())) or
            !std.mem.eql(u8, std.mem.sliceAsBytes(state.floats()), std.mem.sliceAsBytes(split_state.floats()))) return error.DeltaChunkSplitMismatch;
        // Per head: gather contiguous rows for the CPU references.
        const q = try alloc.alloc(f32, count * 128);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, count * 128);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, count * 128);
        defer alloc.free(v);
        const ld = try alloc.alloc(f32, count);
        defer alloc.free(ld);
        const bt = try alloc.alloc(f32, count);
        defer alloc.free(bt);
        const chunk_state = try alloc.alloc(f32, 128 * 128);
        defer alloc.free(chunk_state);
        const chunk_out = try alloc.alloc(f32, count * 128);
        defer alloc.free(chunk_out);
        const seq_state = try alloc.alloc(f32, 128 * 128);
        defer alloc.free(seq_state);
        const seq_out = try alloc.alloc(f32, 128);
        defer alloc.free(seq_out);
        const step_scratch = try alloc.alloc(f64, 128 * 128 + 128);
        defer alloc.free(step_scratch);
        var worst_out: check_stats.Worst = .{};
        var worst_state: check_stats.Worst = .{};
        var worst_seq: check_stats.Worst = .{};
        for (0..48) |h| {
            const kh = h % 16;
            for (0..count) |t| {
                const row = qkv.floats()[t * in_stride ..][0..in_stride];
                @memcpy(q[t * 128 ..][0..128], row[kh * 128 ..][0..128]);
                @memcpy(k[t * 128 ..][0..128], row[2048 + kh * 128 ..][0..128]);
                @memcpy(v[t * 128 ..][0..128], row[4096 + h * 128 ..][0..128]);
                ld[t] = decays.floats()[t * 48 + h];
                bt[t] = betas.floats()[t * 48 + h];
            }
            const x: inference.cpu.recurrent.DeltaChunk = .{ .tokens = count, .key_width = 128, .value_width = 128, .queries = q, .keys = k, .values = v, .log_decays = ld, .betas = bt, .scale = scale };
            const scratch = try alloc.alloc(f64, try inference.cpu.recurrent.deltaChunkScratch(x));
            defer alloc.free(scratch);
            @memcpy(chunk_state, start[h * 128 * 128 ..][0 .. 128 * 128]);
            try inference.cpu.recurrent.deltaChunk(x, chunk_state, chunk_state, chunk_out, scratch);
            @memcpy(seq_state, start[h * 128 * 128 ..][0 .. 128 * 128]);
            for (0..count) |t| {
                try inference.cpu.recurrent.delta(.{ .query = q[t * 128 ..][0..128], .key = k[t * 128 ..][0..128], .value = v[t * 128 ..][0..128], .log_decay = ld[t], .beta = bt[t], .scale = scale }, seq_state, seq_state, seq_out, step_scratch);
                for (seq_out, out.floats()[t * 6144 + h * 128 ..][0..128]) |want, got| worst_seq.observe(@abs(got - want));
            }
            for (0..count) |t| for (chunk_out[t * 128 ..][0..128], out.floats()[t * 6144 + h * 128 ..][0..128]) |want, got| {
                worst_out.observe(@abs(got - want));
                try expectClose("delta chunk output", got, want, 1e-5);
            };
            for (chunk_state, state.floats()[h * 128 * 128 ..][0 .. 128 * 128]) |want, got| {
                worst_state.observe(@abs(got - want));
                try expectClose("delta chunk state", got, want, 1e-4);
            }
            for (seq_state, state.floats()[h * 128 * 128 ..][0 .. 128 * 128]) |want, got| worst_seq.observe(@abs(got - want));
        }
        if (!worst_seq.within(1e-4)) return error.DeltaChunkSequentialMismatch;
        std.debug.print("Chunk DeltaNet vs CPU chunkwise F64: output max abs {e:.3} (bound 1e-5), state {e:.3} (bound 1e-4); vs 70 sequential CPU steps: {e:.3} (bound 1e-4)\n", .{ worst_out.shown(), worst_state.shown(), worst_seq.shown() });
        // Verify rows and their replay against `delta` stepped on the GPU, bit
        // for bit: the rows' outputs equal the steps', the state is untouched,
        // and replaying the tape's first a rows equals a steps, for every a;
        // tiled and grouped value heads alike.
        for ([_]bool{ false, true }) |grouped| {
            const tape_rows: usize = 8;
            const shape: Backend.DeltaRowsShape = .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = tape_rows, .capacity = tape_rows, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale, .grouped = grouped };
            const tape = try b.create(Backend.deltaTapeFloats(shape) * 4);
            const stepped = try b.create(tape_rows * 48 * 128 * 128 * 4);
            const step_out = try b.create(tape_rows * 6144 * 4);
            const replayed = try b.create(48 * 128 * 128 * 4);
            @memset(tape.floats(), std.math.nan(f32));
            @memcpy(state.floats(), start);
            @memcpy(replayed.floats(), start);
            try b.begin();
            for (0..tape_rows) |t| {
                const after = stepped.slice(t * 48 * 128 * 128 * 4, 48 * 128 * 128 * 4);
                try b.copy(after, if (t == 0) replayed else stepped.slice((t - 1) * 48 * 128 * 128 * 4, 48 * 128 * 128 * 4), 48 * 128 * 128);
                try b.delta(after, qkv.slice(t * in_stride * 4, in_stride * 4), decays.slice(t * 48 * 4, 48 * 4), betas.slice(t * 48 * 4, 48 * 4), step_out.slice(t * 6144 * 4, 6144 * 4), .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .scale = scale, .grouped = grouped });
            }
            try b.deltaRows(state, qkv, decays, betas, out, tape, shape);
            try b.commit();
            if (!std.mem.eql(f32, state.floats(), start)) return error.DeltaRowsWroteState;
            if (!std.mem.eql(u32, @ptrCast(out.floats()[0 .. tape_rows * 6144]), @ptrCast(step_out.floats()))) return error.DeltaRowsOutputMismatch;
            for (1..tape_rows + 1) |accepted| {
                @memcpy(replayed.floats(), start);
                var replay = shape;
                replay.count = accepted;
                try b.begin();
                try b.deltaReplay(replayed, tape, replay);
                try b.commit();
                const want = stepped.floats()[(accepted - 1) * 48 * 128 * 128 ..][0 .. 48 * 128 * 128];
                if (!std.mem.eql(u32, @ptrCast(replayed.floats()), @ptrCast(want))) return error.DeltaReplayMismatch;
            }
            try b.begin();
            var over = shape;
            over.count = tape_rows + 1;
            if (b.deltaRows(state, qkv, decays, betas, out, tape, over)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
            over.count = 0;
            if (b.deltaReplay(state, tape, over)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
            try b.commit();
            std.debug.print("DeltaNet verify rows and tape replay ({s} value heads) vs {d} GPU decode steps: outputs and every prefix state bit-identical, state untouched\n", .{ if (grouped) "grouped" else "tiled", tape_rows });
        }
        const small = try b.create(8 * 4);
        try b.begin();
        if (b.deltaChunk(small, small, small, small, small, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 100, .count = 1, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.deltaChunk(state, qkv, decays, betas, out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = 0, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        try b.commit();
    }

    // 9. Elementwise, normalization, and rotary kernels against cpu.* references
    // on model-shaped vectors. Tolerances: 1e-5 absolute for norms of unit-scale
    // data, 1e-6 for activations, 2e-6 for rotation with F64-tabulated angles.
    {
        var prng = std.Random.DefaultPrng.init(0x0e1e);
        const random = prng.random();
        const width: usize = 5120;
        const x = try b.create(width * 4);
        const w = try b.create(width * 4);
        const y = try b.create(width * 4);
        const z = try b.create(width * 4);
        for (x.floats()) |*v| v.* = random.floatNorm(f32) * 3;
        for (w.floats()) |*v| v.* = random.float(f32) + 0.5;
        for (z.floats()) |*v| v.* = random.floatNorm(f32);
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        // Weighted RMSNorm, out of place.
        try inference.cpu.rmsNorm(x.floats(), expected, 1e-6);
        for (expected, w.floats()) |*e, ww| e.* *= ww;
        try b.begin();
        try b.rmsNorm(x, w, y, .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width });
        try b.commit();
        for (y.floats(), expected) |got, want| try expectClose("rmsnorm", got, want, 1e-5);
        // Strided multi-row RMSNorm with silu multiplier, in place: 48 rows of 128.
        const rows_in = try b.create(48 * 128 * 4);
        for (rows_in.floats()) |*v| v.* = random.floatNorm(f32);
        const rows_w = try b.create(128 * 4);
        for (rows_w.floats()) |*v| v.* = random.float(f32) + 0.5;
        const mult = try b.create(48 * 128 * 4);
        for (mult.floats()) |*v| v.* = random.floatNorm(f32);
        const rows_expected = try alloc.alloc(f32, 48 * 128);
        defer alloc.free(rows_expected);
        for (0..48) |r| {
            try inference.cpu.rmsNorm(rows_in.floats()[r * 128 ..][0..128], rows_expected[r * 128 ..][0..128], 1e-6);
            for (rows_expected[r * 128 ..][0..128], rows_w.floats(), mult.floats()[r * 128 ..][0..128]) |*e, ww, m| e.* *= ww * inference.cpu.silu(m);
        }
        try b.begin();
        try b.rmsNorm(rows_in, rows_w, rows_in, .{ .rows = 48, .width = 128, .in_stride = 128, .out_stride = 128, .silu_multiplier = .{ .buffer = mult, .stride = 128 } });
        try b.commit();
        for (rows_in.floats(), rows_expected) |got, want| try expectClose("rmsnorm rows", got, want, 1e-5);
        // Strided input rows (query heads packed with gates): 24 rows, stride 512 -> 256.
        const qg = try b.create(24 * 512 * 4);
        for (qg.floats()) |*v| v.* = random.floatNorm(f32);
        const qnorm = try b.create(256 * 4);
        for (qnorm.floats()) |*v| v.* = random.float(f32) + 0.5;
        const q = try b.create(24 * 256 * 4);
        const q_expected = try alloc.alloc(f32, 24 * 256);
        defer alloc.free(q_expected);
        for (0..24) |h| {
            try inference.cpu.rmsNorm(qg.floats()[h * 512 ..][0..256], q_expected[h * 256 ..][0..256], 1e-6);
            for (q_expected[h * 256 ..][0..256], qnorm.floats()) |*e, ww| e.* *= ww;
        }
        try b.begin();
        try b.rmsNorm(qg, qnorm, q, .{ .rows = 24, .width = 256, .in_stride = 512, .out_stride = 256 });
        try b.commit();
        for (q.floats(), q_expected) |got, want| try expectClose("rmsnorm strided", got, want, 1e-5);
        // RoPE on those heads at a late position, against cpu.rope.apply.
        const positions: usize = 32768;
        const table = try b.create(positions * 32 * 8);
        try Backend.ropeTable(table, positions, 64, 1e7, null);
        for (0..24) |h| try inference.cpu.rope.apply(q_expected[h * 256 ..][0..256], q_expected[h * 256 ..][0..256], .{ .dimensions = 64, .base = 1e7, .position = 32767 });
        try b.begin();
        try b.rope(q, table, 24, 256, 64, 32767, .split_half);
        try b.commit();
        for (q.floats(), q_expected) |got, want| try expectClose("rope", got, want, 2e-6 * @max(1, @abs(want)));
        // RoPE over a whole 512-wide head with per-pair factors (the
        // Gemma global layers' 64 unit factors then 192 of 1e30), 16 heads
        // at position 32767, against cpu.rope.apply with the same factors.
        {
            var factors: [256]f32 = @splat(1e30);
            @memset(factors[0..64], 1);
            const wide_table = try b.create(positions * 256 * 8);
            try Backend.ropeTable(wide_table, positions, 512, 1e6, &factors);
            const wide = try b.create(16 * 512 * 4);
            for (wide.floats()) |*v| v.* = random.floatNorm(f32);
            const wide_expected = try alloc.alloc(f32, 16 * 512);
            defer alloc.free(wide_expected);
            for (0..16) |h| try inference.cpu.rope.apply(wide.floats()[h * 512 ..][0..512], wide_expected[h * 512 ..][0..512], .{ .dimensions = 512, .base = 1e6, .position = 32767, .factors = &factors });
            try b.begin();
            try b.rope(wide, wide_table, 16, 512, 512, 32767, .split_half);
            try b.commit();
            for (wide.floats(), wide_expected, 0..) |got, want, i| {
                try expectClose("rope with factors", got, want, 2e-6 * @max(1, @abs(want)));
                // Pairs 64..255 are unrotated to F32 precision.
                const pair = i % 512 % 256;
                if (pair >= 64 and got != want) return error.RopeFactorsMismatch;
            }
            try std.testing.expectError(error.InvalidShape, Backend.ropeTable(wide_table, positions, 512, 1e6, factors[0..100]));
            factors[3] = 0;
            try std.testing.expectError(error.InvalidShape, Backend.ropeTable(wide_table, positions, 512, 1e6, &factors));
        }
        // Adjacent pairing (Muse Glimmer: the whole 128-wide head at base
        // 5e5), 32 heads at position 32767, against cpu.rope.apply in that
        // mode; the same table serves both pairings.
        {
            const adjacent_table = try b.create(positions * 64 * 8);
            try Backend.ropeTable(adjacent_table, positions, 128, 5e5, null);
            const adjacent = try b.create(32 * 128 * 4);
            for (adjacent.floats()) |*v| v.* = random.floatNorm(f32);
            const adjacent_expected = try alloc.alloc(f32, 32 * 128);
            defer alloc.free(adjacent_expected);
            for (0..32) |h| try inference.cpu.rope.apply(adjacent.floats()[h * 128 ..][0..128], adjacent_expected[h * 128 ..][0..128], .{ .dimensions = 128, .base = 5e5, .position = 32767, .pairing = .adjacent });
            try b.begin();
            try b.rope(adjacent, adjacent_table, 32, 128, 128, 32767, .adjacent);
            try b.commit();
            for (adjacent.floats(), adjacent_expected) |got, want| try expectClose("rope adjacent", got, want, 2e-6 * @max(1, @abs(want)));
        }
        // L2 norm over 32 rows of 128.
        const l2 = try b.create(32 * 128 * 4);
        for (l2.floats()) |*v| v.* = random.floatNorm(f32);
        const l2_expected = try alloc.alloc(f32, 32 * 128);
        defer alloc.free(l2_expected);
        for (0..32) |r| try inference.cpu.l2Norm(l2.floats()[r * 128 ..][0..128], l2_expected[r * 128 ..][0..128], 1e-6);
        try b.begin();
        try b.l2Norm(l2, 32, 128, 128, 1e-6);
        try b.commit();
        for (l2.floats(), l2_expected) |got, want| try expectClose("l2norm", got, want, 1e-6);
        // silu*mul, add, silu in place, delta gates, sigmoid gate.
        const g = try b.create(width * 4);
        const u = try b.create(width * 4);
        for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
        for (u.floats()) |*v| v.* = random.floatNorm(f32);
        for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.silu(gg) * uu;
        try b.begin();
        try b.siluMul(g, u, width);
        try b.commit();
        for (g.floats(), expected) |got, want| try expectClose("silu_mul", got, want, 1e-6 * @max(1, @abs(want)));
        for (expected, x.floats(), z.floats()) |*e, xx, zz| e.* = xx + zz;
        try b.begin();
        try b.add(x, z, width);
        try b.commit();
        for (x.floats(), expected) |got, want| try expectClose("add", got, want, 0);
        for (expected, z.floats()) |*e, zz| e.* = inference.cpu.silu(zz);
        try b.begin();
        try b.silu(z, width);
        try b.commit();
        for (z.floats(), expected) |got, want| try expectClose("silu", got, want, 1e-6 * @max(1, @abs(want)));
        // Epilogues: gelu·mul with values past tanh's F32 overflow (the
        // CPU saturates; the kernel must too), scale, add·scale, softcap.
        for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
        g.floats()[0] = 60;
        g.floats()[1] = -60;
        g.floats()[2] = 200;
        g.floats()[3] = -3e3;
        for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.gelu(gg) * uu;
        try b.begin();
        try b.geluMul(g, u, width);
        try b.commit();
        for (g.floats(), expected) |got, want| try expectClose("gelu_mul", got, want, 2e-6 * @max(1, @abs(want)));
        for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
        g.floats()[0] = 60;
        g.floats()[1] = -60;
        for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.geluQuick(gg) * uu;
        try b.begin();
        try b.geluQuickMul(g, u, width);
        try b.commit();
        for (g.floats(), expected) |got, want| try expectClose("gelu_quick_mul", got, want, 2e-6 * @max(1, @abs(want)));
        for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
        g.floats()[0] = 60;
        g.floats()[1] = -60;
        g.floats()[2] = 0;
        for (expected, g.floats()) |*e, gg| e.* = inference.cpu.geluErf(gg);
        try b.begin();
        try b.geluErf(g, width);
        try b.commit();
        for (g.floats(), expected) |got, want| try expectClose("gelu_erf", got, want, 1e-6 * @max(1, @abs(want)));
        for (expected, x.floats()) |*e, xx| e.* = xx * 61.967735;
        try b.begin();
        try b.scale(x, width, 61.967735);
        try b.commit();
        for (x.floats(), expected) |got, want| try expectClose("scale", got, want, 0);
        for (expected, x.floats(), z.floats()) |*e, xx, zz| e.* = (xx + zz) * 0.053;
        try b.begin();
        try b.addScale(x, z, width, 0.053);
        try b.commit();
        for (x.floats(), expected) |got, want| try expectClose("add_scale", got, want, 0);
        for (z.floats()) |*v| v.* = random.floatNorm(f32) * 40;
        z.floats()[0] = 3e3;
        z.floats()[1] = -3e3;
        for (expected, z.floats()) |*e, zz| e.* = 30.0 * std.math.tanh(zz / 30.0);
        try b.begin();
        try b.softcap(z, width, 30.0);
        try b.commit();
        for (z.floats(), expected) |got, want| try expectClose("softcap", got, want, 2e-6 * @max(1, @abs(want)));
        if (b.softcap(z, width, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        // The clipped linears' bounds: finite, or infinite on a missing side.
        for (expected, z.floats()) |*e, zz| e.* = std.math.clamp(zz, -12.5, 7.25);
        try b.begin();
        try b.clamp(z, width, -12.5, 7.25);
        try b.commit();
        for (z.floats(), expected) |got, want| try expectClose("clamp", got, want, 0);
        try b.begin();
        try b.clamp(z, width, -std.math.inf(f32), 3.0);
        try b.commit();
        for (z.floats(), expected) |got, want| try expectClose("clamp (open below)", got, @min(want, 3.0), 0);
        if (b.clamp(z, width, 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        const alpha = try b.create(48 * 4);
        const beta = try b.create(48 * 4);
        const a = try b.create(48 * 4);
        const bias = try b.create(48 * 4);
        var alpha_expected: [48]f32 = undefined;
        var beta_expected: [48]f32 = undefined;
        for (0..48) |h| {
            alpha.floats()[h] = random.floatNorm(f32) * 3;
            beta.floats()[h] = random.floatNorm(f32) * 3;
            a.floats()[h] = -random.float(f32);
            bias.floats()[h] = random.floatNorm(f32);
            alpha_expected[h] = a.floats()[h] * inference.cpu.softplus(alpha.floats()[h] + bias.floats()[h]);
            beta_expected[h] = inference.cpu.sigmoid(beta.floats()[h]);
        }
        try b.begin();
        try b.deltaGates(alpha, beta, a, bias, 48);
        try b.commit();
        for (alpha.floats(), alpha_expected) |got, want| try expectClose("delta gate alpha", got, want, 1e-6 * @max(1, @abs(want)));
        for (beta.floats(), beta_expected) |got, want| try expectClose("delta gate beta", got, want, 1e-6);
        const gated = try b.create(24 * 256 * 4);
        for (gated.floats()) |*v| v.* = random.floatNorm(f32);
        const gated_expected = try alloc.alloc(f32, 24 * 256);
        defer alloc.free(gated_expected);
        for (0..24) |h| for (0..256) |i| {
            gated_expected[h * 256 + i] = gated.floats()[h * 256 + i] * inference.cpu.sigmoid(qg.floats()[h * 512 + 256 + i]);
        };
        try b.begin();
        try b.sigmoidGate(gated, qg, 24, 256, 512, 256);
        try b.commit();
        for (gated.floats(), gated_expected) |got, want| try expectClose("sigmoid gate", got, want, 1e-6 * @max(1, @abs(want)));
        // Greedy argmax over a vocabulary-sized vector, with a tie at two indices.
        const logits = try b.create(248320 * 4);
        for (logits.floats()) |*v| v.* = random.floatNorm(f32);
        logits.floats()[123456] = 50;
        logits.floats()[200000] = 50;
        const values = try b.create(Backend.argmax_partials * 4);
        const indices = try b.create(Backend.argmax_partials * 4);
        const result = try b.create(4);
        try b.begin();
        try b.argmax(logits, 248320, values, indices, result);
        try b.commit();
        const chosen = @as(*const u32, @ptrCast(@alignCast(result.host))).*;
        if (chosen != 123456) {
            std.debug.print("argmax chose {d}\n", .{chosen});
            return error.MetalArgmaxMismatch;
        }
        // A NaN or an infinity anywhere is reported, not chosen: the result is
        // `argmax_nonfinite`, which every caller turns into NonFiniteResult.
        for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
            const kept = logits.floats()[777];
            logits.floats()[777] = bad;
            try b.begin();
            try b.argmax(logits, 248320, values, indices, result);
            try b.commit();
            logits.floats()[777] = kept;
            const got = @as(*const u32, @ptrCast(@alignCast(result.host))).*;
            if (got != Backend.argmax_nonfinite) {
                std.debug.print("argmax over a {d} logit chose {d}\n", .{ bad, got });
                return error.MetalArgmaxMismatch;
            }
        }
        // Partial top-k over the same vocabulary-sized vector, with the
        // two-way tie at the top and a run of equal values further down: the
        // 256 (value, index) pairs must equal the CPU sort's first 256 by
        // (value desc, index asc), and the exp-sum must match F64 within the
        // bound `sampling.total_band` relies on.
        for (0..64) |i| logits.floats()[1000 + 7 * i] = 12.5;
        const k = inference.sampling.TopK.capacity;
        const temperature: f32 = 0.7;
        const scratch = try b.topkBuffers(k);
        try b.begin();
        try b.topk(logits, 248320, k, temperature, scratch);
        try b.commit();
        const sorted = try alloc.alloc(inference.sampling.Candidate, 248320);
        defer alloc.free(sorted);
        for (sorted, logits.floats(), 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .weight = v };
        std.mem.sort(inference.sampling.Candidate, sorted, {}, struct {
            fn less(_: void, lhs: inference.sampling.Candidate, rhs: inference.sampling.Candidate) bool {
                return lhs.weight > rhs.weight or (lhs.weight == rhs.weight and lhs.id < rhs.id);
            }
        }.less);
        const ids = @as([*]const u32, @ptrCast(@alignCast(scratch.indices.host)))[0..k];
        for (ids, scratch.values.floats()[0..k], sorted[0..k], 0..) |id, value, want, i| {
            if (id != want.id or value != @as(f32, @floatCast(want.weight))) {
                std.debug.print("top-k entry {d}: got ({d}, {d}) want ({d}, {d})\n", .{ i, id, value, want.id, want.weight });
                return error.MetalTopKMismatch;
            }
        }
        const flags = @as([*]const u32, @ptrCast(@alignCast(scratch.flags.host)))[0..Backend.topk_partials];
        for (flags) |flag| if (flag != 0) return error.MetalTopKFlagMismatch;
        // The exp-sum bound is measured on a flat vector (no dominating
        // logits, temperature 1.5) where ~10^5 terms contribute; the peaked
        // vector above sums to ~2 and would hide the F32 reduction error.
        for (logits.floats()) |*v| v.* = random.floatNorm(f32) * 2;
        const flat_temperature: f32 = 1.5;
        try b.begin();
        try b.topk(logits, 248320, k, flat_temperature, scratch);
        try b.commit();
        var maximum: f32 = -std.math.inf(f32);
        for (logits.floats()) |v| maximum = @max(maximum, v);
        if (scratch.values.floats()[0] != maximum) return error.MetalTopKMismatch;
        var exact: f64 = 0;
        for (logits.floats()) |v| exact += @exp((@as(f64, v) - maximum) / flat_temperature);
        var total: f64 = 0;
        for (scratch.sums.floats()[0..Backend.topk_partials]) |partial| total += partial;
        const relative = @abs(total - exact) / exact;
        std.debug.print("top-k exp-sum over 248,320 flat logits: gpu {d:.6} exact {d:.6} relative error {e:.2} (bound 2e-6)\n", .{ total, exact, relative });
        if (!(relative <= 2e-6)) return error.MetalTopKSumTolerance;
        // A single NaN raises its partition's flag and never enters the list.
        logits.floats()[77777] = std.math.nan(f32);
        try b.begin();
        try b.topk(logits, 248320, k, temperature, scratch);
        try b.commit();
        var raised = false;
        for (flags) |flag| raised = raised or flag != 0;
        if (!raised) return error.MetalTopKFlagMismatch;
        for (ids) |id| if (id == 77777) return error.MetalTopKMismatch;
        // Shape rejection: too many logits for the register-resident partial pass, k out of range, bad temperature.
        if (b.topk(logits, Backend.topk_max_count + 1, k, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.topk(logits, 248320, 0, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.topk(logits, 248320, k, 0, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.topk(logits, k - 1, k, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;

        // Batched top-k over 4 rows (including massive ties > 2048 that exercise
        // the radix fallback, and -0.0 / +0.0 tie-breaking by lowest index) and k=1.
        {
            const batch_rows: usize = 4;
            const batch_n: usize = 16384;
            const batch_logits = try b.create(batch_rows * batch_n * 4);
            const batch_scratch = try b.topkBatchBuffers(k, batch_rows);
            // Row 0: normal random; Row 1: 8000 identical 12.5f + 10 higher (fallback);
            // Row 2: all -0.0f / +0.0f alternating (canonicalized zero tie-breaking);
            // Row 3: tight cluster 10.0 + tiny perturbation (fallback with distinct values).
            const bl = batch_logits.floats();
            for (0..batch_n) |i| bl[i] = random.floatNorm(f32) * 3;
            for (0..batch_n) |i| bl[batch_n + i] = if (i % 2 == 0) 12.5 else -1.0;
            for (0..10) |j| bl[batch_n + 500 + j * 137] = 15.0 + @as(f32, @floatFromInt(j)) * 0.25;
            for (0..batch_n) |i| bl[2 * batch_n + i] = if (i % 2 == 0) -0.0 else 0.0;
            for (0..batch_n) |i| bl[3 * batch_n + i] = 10.0 + @as(f32, @floatFromInt(i % 4096)) * 1e-6;
            try b.begin();
            try b.topkBatch(batch_logits, batch_n, batch_n, batch_rows, k, temperature, batch_scratch);
            try b.commit();
            const row_sorted = try alloc.alloc(inference.sampling.Candidate, batch_n);
            defer alloc.free(row_sorted);
            const batch_ids = @as([*]const u32, @ptrCast(@alignCast(batch_scratch.indices.host)));
            const batch_vals = batch_scratch.values.floats();
            for (0..batch_rows) |r| {
                for (row_sorted, bl[r * batch_n ..][0..batch_n], 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .weight = v };
                std.mem.sort(inference.sampling.Candidate, row_sorted, {}, struct {
                    fn less(_: void, lhs: inference.sampling.Candidate, rhs: inference.sampling.Candidate) bool {
                        return lhs.weight > rhs.weight or (lhs.weight == rhs.weight and lhs.id < rhs.id);
                    }
                }.less);
                for (0..k) |i| {
                    const got_id = batch_ids[r * k + i];
                    const got_val = batch_vals[r * k + i];
                    if (got_id != row_sorted[i].id or got_val != @as(f32, @floatCast(row_sorted[i].weight))) {
                        std.debug.print("batched top-k row {d} entry {d}: got ({d}, {d}) want ({d}, {d})\n", .{ r, i, got_id, got_val, row_sorted[i].id, row_sorted[i].weight });
                        return error.MetalTopKMismatch;
                    }
                }
            }
            // k == 1 path (used by drafters) with a NaN element.
            bl[1234] = std.math.nan(f32);
            const k1_scratch = try b.topkBuffers(1);
            try b.begin();
            try b.topk(batch_logits, batch_n, 1, temperature, k1_scratch);
            try b.commit();
            var k1_max: f32 = -std.math.inf(f32);
            var k1_idx: u32 = 0xffffffff;
            for (bl[0..batch_n], 0..) |v, i| if (!std.math.isNan(v) and (v > k1_max or (v == k1_max and i < k1_idx))) {
                k1_max = v;
                k1_idx = @intCast(i);
            };
            const k1_got_idx = @as(*const u32, @ptrCast(@alignCast(k1_scratch.indices.host))).*;
            if (k1_got_idx != k1_idx or k1_scratch.values.floats()[0] != k1_max) return error.MetalTopKMismatch;
            var k1_flagged = false;
            for (@as([*]const u32, @ptrCast(@alignCast(k1_scratch.flags.host)))[0..Backend.topk_partials]) |f| k1_flagged = k1_flagged or f != 0;
            if (!k1_flagged) return error.MetalTopKFlagMismatch;
        }
    }

    // 9c. The history penalties on the device: the kernel's vector equals
    // `sampling.Sampler.penalize` for every logit sign (positive, negative,
    // zero, negative zero, subnormal), both penalties alone and together
    // (including a rewarding pair), on a word layout from `writeWords`.
    {
        const count = 4096;
        const logits_buf = try b.create(count * 4);
        const words_buf = try b.create(@divCeil(count, 32) * 4);
        var history = try inference.sampling.History.init(alloc, count);
        defer history.deinit();
        for (0..64) |i| try history.observe(@intCast(i * 61 + 3));
        try history.observe(count - 1);
        _ = history.writeWords(@as([*]u32, @ptrCast(@alignCast(words_buf.host)))[0..@divCeil(count, 32)]);
        const options_list = [_]inference.sampling.Options{
            .{ .presence_penalty = 1.5 },
            .{ .repetition_penalty = 1.1 },
            .{ .repetition_penalty = 4.0, .presence_penalty = 0.5 },
            .{ .repetition_penalty = 0.5, .presence_penalty = -2.0 },
        };
        var prng = std.Random.DefaultPrng.init(0x9e3779b9);
        const random = prng.random();
        var raw: [count]f32 = undefined;
        var expected: [count]f32 = undefined;
        var seen_mismatch = false;
        for (0..8) |vector| {
            for (&raw) |*l| l.* = random.floatNorm(f32) * 4;
            for (0..64) |i| {
                const id = i * 61 + 3;
                raw[id] = switch (i % 5) {
                    0 => 2.5,
                    1 => -3.5,
                    2 => 0,
                    3 => -0.0,
                    else => std.math.floatMin(f32) * 0.5,
                };
            }
            raw[count - 1] = -1.25;
            for (options_list) |options| {
                // The kernel penalizes in place, so each option set starts from
                // the raw vector again.
                @memcpy(logits_buf.floats(), &raw);
                var sampler = try inference.sampling.Sampler.init(0, options);
                for (&expected, raw, 0..) |*e, value, id| e.* = sampler.penalize(value, id, &history);
                try b.begin();
                try b.penalize(logits_buf, count, words_buf, options.repetition_penalty, options.presence_penalty);
                try b.commit();
                for (logits_buf.floats(), expected, 0..) |got, want, id| {
                    if (@as(u32, @bitCast(got)) == @as(u32, @bitCast(want))) continue;
                    // Metal's fast math flushes subnormal operands to zero; the
                    // residual is below the smallest normal F32, which no
                    // softmax can resolve, and the CPU keeps the subnormal.
                    if (@abs(want) < std.math.floatMin(f32) and @abs(got) < std.math.floatMin(f32)) continue;
                    if (!seen_mismatch) {
                        std.debug.print("penalize logit {d} (vector {d}): got {e} want {e}\n", .{ id, vector, got, want });
                        seen_mismatch = true;
                    }
                    return error.MetalPenalizeMismatch;
                }
            }
        }
        // Shape rejection: a zero count, an empty history range, a bad rate.
        if (b.penalize(logits_buf, 0, words_buf, 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.penalize(logits_buf, count, words_buf.slice(0, 4), 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.penalize(logits_buf, count, words_buf, 0, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.penalize(logits_buf, count, words_buf, 1, std.math.nan(f32))) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }

    // 9b. Chunk kernels equal their sequential single-token forms bit
    // for bit: rope over rows, convolution over rows plus history update,
    // grouped L2 norm, repeated delta gates, and copy.
    {
        var prng = std.Random.DefaultPrng.init(0xc4);
        const random = prng.random();
        const rows: usize = 5;
        // Rope: 3 heads of 8 dims per row at row stride 32, positions 7..11.
        const table = try b.create(16 * 4 * 8);
        try Backend.ropeTable(table, 16, 8, 1e4, null);
        const seq = try b.create(rows * 32 * 4);
        const chunk = try b.create(rows * 32 * 4);
        for (seq.floats(), chunk.floats()) |*x, *y| {
            x.* = random.floatNorm(f32);
            y.* = x.*;
        }
        try b.begin();
        for (0..rows) |t| try b.rope(seq.slice(t * 32 * 4, 32 * 4), table, 3, 8, 8, 7 + t, .split_half);
        try b.ropeRows(chunk, table, 3, 8, 8, 7, rows, 32, .split_half);
        // The adjacent pairing on top: the composition is still bit-identical.
        for (0..rows) |t| try b.rope(seq.slice(t * 32 * 4, 32 * 4), table, 3, 8, 8, 7 + t, .adjacent);
        try b.ropeRows(chunk, table, 3, 8, 8, 7, rows, 32, .adjacent);
        try b.commit();
        if (!std.mem.eql(f32, seq.floats(), chunk.floats())) return error.RopeRowsMismatch;
        // Convolution: 6 channels, 4 taps, row stride 9 (channels 6..8 untouched).
        const channels: usize = 6;
        const history_seq = try b.create(channels * 3 * 4);
        const history_chunk = try b.create(channels * 3 * 4);
        const conv_w = try b.create(channels * 4 * 4);
        const conv_in = try b.create(rows * 9 * 4);
        const out_seq = try b.create(rows * 9 * 4);
        const out_chunk = try b.create(rows * 9 * 4);
        for (history_seq.floats(), history_chunk.floats()) |*x, *y| {
            x.* = random.floatNorm(f32);
            y.* = x.*;
        }
        for (conv_w.floats()) |*w| w.* = random.floatNorm(f32);
        for (conv_in.floats()) |*x| x.* = random.floatNorm(f32);
        for (out_seq.floats(), out_chunk.floats()) |*x, *y| {
            x.* = 7;
            y.* = 7;
        }
        const history_init = try alloc.dupe(f32, history_chunk.floats());
        defer alloc.free(history_init);
        try b.begin();
        for (0..rows) |t| try b.convolution(history_seq, conv_in.slice(t * 9 * 4, 9 * 4), conv_w, out_seq.slice(t * 9 * 4, 9 * 4), channels, 4);
        try b.convolutionRows(history_chunk, conv_in, conv_w, out_chunk, channels, 4, rows, 9);
        try b.convolutionHistory(history_chunk, conv_in, channels, 4, rows, 9);
        try b.commit();
        if (!std.mem.eql(f32, out_seq.floats(), out_chunk.floats())) return error.ConvolutionRowsMismatch;
        if (!std.mem.eql(f32, history_seq.floats(), history_chunk.floats())) return error.ConvolutionHistoryMismatch;
        // The history after each prefix of the rows (what a verify tape's
        // replay rebuilds): a pure gather of the initial history and the
        // rows before it, bit-equal to the reference.
        for (1..rows + 1) |kept| {
            @memcpy(history_chunk.floats(), history_init);
            try b.begin();
            try b.convolutionHistory(history_chunk, conv_in, channels, 4, kept, 9);
            try b.commit();
            for (0..channels) |c| for (0..3) |j| {
                const s = @as(isize, @intCast(kept)) - 3 + @as(isize, @intCast(j));
                const want = if (s < 0) history_init[c * 3 + @as(usize, @intCast(3 + s))] else conv_in.floats()[@as(usize, @intCast(s)) * 9 + c];
                if (history_chunk.floats()[c * 3 + j] != want) return error.ConvolutionHistoryPrefixMismatch;
            };
        }
        // Past one 16-row group, at 4 taps and at 3: the rows with and
        // without the fused SiLU against the steps, and `siluMul` over a
        // count with a tail against one value at a time.
        for ([_]usize{ 4, 3 }) |taps| {
            const many: usize = 37;
            const held = channels * (taps - 1);
            const before = try b.create(held * 4);
            const stepped = try b.create(held * 4);
            const stepped_silu = try b.create(held * 4);
            for (before.floats(), stepped.floats(), stepped_silu.floats()) |*x, *y, *z| {
                x.* = random.floatNorm(f32);
                y.* = x.*;
                z.* = x.*;
            }
            const w = try b.create(channels * taps * 4);
            for (w.floats()) |*x| x.* = random.floatNorm(f32);
            const in = try b.create(many * channels * 4);
            for (in.floats()) |*x| x.* = random.floatNorm(f32);
            var out: [5]Buffer = undefined;
            for (&out) |*o| o.* = try b.create(many * channels * 4);
            try b.begin();
            for (0..many) |t| {
                const at = t * channels * 4;
                try b.convolution(stepped, in.slice(at, channels * 4), w, out[0].slice(at, channels * 4), channels, taps);
                try b.convolutionSilu(stepped_silu, in.slice(at, channels * 4), w, out[1].slice(at, channels * 4), channels, taps);
            }
            try b.convolutionRows(before, in, w, out[2], channels, taps, many, channels);
            try b.convolutionRowsSilu(before, in, w, out[3], channels, taps, many, channels);
            try b.copy(out[4], out[0], many * channels);
            try b.silu(out[0], many * channels);
            try b.commit();
            if (!std.mem.eql(f32, out[4].floats(), out[2].floats())) return error.ConvolutionRowsMismatch;
            if (!std.mem.eql(f32, out[0].floats(), out[1].floats()) or !std.mem.eql(f32, out[0].floats(), out[3].floats())) return error.ConvolutionSiluMismatch;
            try b.begin();
            try b.copy(out[1], out[4], many * channels);
            for (0..many * channels) |i| try b.siluMul(out[1].slice(i * 4, 4), in.slice(i * 4, 4), 1);
            try b.siluMul(out[4], in, many * channels);
            try b.commit();
            if (!std.mem.eql(f32, out[1].floats(), out[4].floats())) return error.SiluMulMismatch;
        }
        // Q8_0's 32×32 half tile is the 64×64 one's bits, at a row count and
        // token counts that are whole numbers of neither.
        {
            const mm_rows = 264;
            const columns = 512;
            const bytes = try alloc.alloc(u8, mm_rows * columns / 32 * 34);
            defer alloc.free(bytes);
            random.bytes(bytes);
            var at: usize = 0;
            while (at < bytes.len) : (at += 34) std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(@as(f16, 0.01)), .little);
            const weights = try uploadBytes(b, bytes);
            const matrix: inference.cpu.Matrix = .{ .columns = columns, .rows = mm_rows, .encoding = 8, .bytes = bytes };
            const in = try b.create(128 * columns * 4);
            for (in.floats()) |*x| x.* = random.floatNorm(f32);
            const large = try b.create(128 * mm_rows * 4);
            const small = try b.create(128 * mm_rows * 4);
            for ([_]usize{ 37, 64, 101 }) |tokens| {
                try b.begin();
                try b.matmulKernel(.matmul_q8_0, weights, matrix, in, columns, large, mm_rows, tokens);
                try b.matmulKernel(.matmul_q8_0_32, weights, matrix, in, columns, small, mm_rows, tokens);
                try b.commit();
                if (!std.mem.eql(f32, large.floats()[0 .. tokens * mm_rows], small.floats()[0 .. tokens * mm_rows])) return error.SmallTileMismatch;
            }
            // A few rows of merged Q8_0 projections are each row's own bits,
            // plain and as a SiLU pair, over strided rows.
            const row_bytes = columns / 32 * 34;
            const stride = columns + 16;
            const cuts = [_]usize{ 0, 48, 206, 264 };
            for (2..Backend.segment_rows_max + 1) |tokens| {
                const merged = [2]Buffer{ try b.create(tokens * (mm_rows + 8) * 4), try b.create(tokens * 128 * 4) };
                const single = [2]Buffer{ try b.create(tokens * (mm_rows + 8) * 4), try b.create(tokens * 128 * 4) };
                var plain: [3]Backend.RowsSegment = undefined;
                for (&plain, cuts[0..3], cuts[1..4]) |*s, from, to| s.* = .{
                    .weights = weights.slice(from * row_bytes, (to - from) * row_bytes),
                    .matrix = .{ .columns = columns, .rows = to - from, .encoding = 8, .bytes = bytes[from * row_bytes .. to * row_bytes] },
                    .output = merged[0].slice(from * 4, merged[0].len - from * 4),
                    .out_stride = mm_rows + 8,
                };
                var pair: [2]Backend.RowsSegment = undefined;
                for (&pair, 0..) |*s, i| s.* = .{
                    .weights = weights.slice(i * 128 * row_bytes, 128 * row_bytes),
                    .matrix = .{ .columns = columns, .rows = 128, .encoding = 8, .bytes = bytes[i * 128 * row_bytes ..][0 .. 128 * row_bytes] },
                    .output = merged[1],
                    .out_stride = 128,
                };
                try b.begin();
                try b.matvecSegmentsRows(&plain, in, stride, tokens, .plain);
                try b.matvecSegmentsRows(&pair, in, stride, tokens, .silu_mul_pair);
                for (0..tokens) |t| {
                    const x = in.slice(t * stride * 4, columns * 4);
                    try b.matvec(weights, matrix, x, single[0].slice(t * (mm_rows + 8) * 4, mm_rows * 4));
                    const out = single[1].slice(t * 128 * 4, 128 * 4);
                    try b.matvecSegments(&.{ .{ .weights = pair[0].weights, .matrix = pair[0].matrix, .output = out }, .{ .weights = pair[1].weights, .matrix = pair[1].matrix, .output = out } }, x, .silu_mul_pair);
                }
                try b.commit();
                for (merged, single) |got, want| if (!std.mem.eql(f32, got.floats(), want.floats())) return error.SegmentRowsMismatch;
            }
        }
        // L2 norm: 2 heads of width 4 at stride 8 within rows of stride 20.
        const l2_seq = try b.create(rows * 20 * 4);
        const l2_chunk = try b.create(rows * 20 * 4);
        for (l2_seq.floats(), l2_chunk.floats()) |*x, *y| {
            x.* = random.floatNorm(f32);
            y.* = x.*;
        }
        try b.begin();
        for (0..rows) |t| try b.l2Norm(l2_seq.slice(t * 20 * 4, 20 * 4), 2, 4, 8, 1e-6);
        try b.l2NormRows(l2_chunk, rows, 2, 4, 8, 20, 1e-6);
        try b.commit();
        if (!std.mem.eql(f32, l2_seq.floats(), l2_chunk.floats())) return error.L2NormRowsMismatch;
        // Delta gates: 3 heads per row.
        const ga = try b.create(3 * 4);
        const gb = try b.create(3 * 4);
        const alpha_seq = try b.create(rows * 3 * 4);
        const alpha_chunk = try b.create(rows * 3 * 4);
        const beta_seq = try b.create(rows * 3 * 4);
        const beta_chunk = try b.create(rows * 3 * 4);
        for (ga.floats(), gb.floats()) |*x, *y| {
            x.* = random.floatNorm(f32);
            y.* = random.floatNorm(f32);
        }
        for (alpha_seq.floats(), alpha_chunk.floats(), beta_seq.floats(), beta_chunk.floats()) |*a1, *a2, *b1, *b2| {
            a1.* = random.floatNorm(f32);
            a2.* = a1.*;
            b1.* = random.floatNorm(f32);
            b2.* = b1.*;
        }
        try b.begin();
        for (0..rows) |t| try b.deltaGates(alpha_seq.slice(t * 12, 12), beta_seq.slice(t * 12, 12), ga, gb, 3);
        try b.deltaGatesRows(alpha_chunk, beta_chunk, ga, gb, 3, rows);
        try b.commit();
        if (!std.mem.eql(f32, alpha_seq.floats(), alpha_chunk.floats()) or !std.mem.eql(f32, beta_seq.floats(), beta_chunk.floats())) return error.DeltaGatesRowsMismatch;
        // Copy: exact, and overlapping ranges are rejected.
        const dst = try b.create(64 * 4);
        try b.begin();
        try b.copy(dst, l2_chunk, 64);
        try b.commit();
        if (!std.mem.eql(f32, dst.floats(), l2_chunk.floats()[0..64])) return error.CopyMismatch;
        if (b.copy(dst, dst.slice(16, 128), 32)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }

    // 9b. Mixture-of-experts kernels against the CPU references.
    try checkExperts(alloc, io, b);
    try checkKQuantExperts(alloc, io, b);
    try checkNvfp4(alloc, io, b);
    try checkQ8_0(alloc, io, b);

    // 10. Recording contract: dispatch outside begin/commit is rejected, and a
    // committed empty pass is fine.
    {
        const x = try b.create(64);
        if (b.add(x, x, 16)) |_| return error.ExpectedNotRecording else |err| if (err != error.MetalNotRecording) return err;
        try b.begin();
        try b.commit();
    }

    // 11. Profiling: with a capacity of three timed dispatches per command
    // buffer, five recorded dispatches (two matvecs on a 35x1280 Q4_K matrix,
    // three adds) must yield three timed and two unsampled, keyed by kernel
    // and shape, with weight bytes attributed to the matvecs and results
    // unchanged by the per-dispatch encoders. `clear` empties the totals.
    {
        var diagnostic: [512]u8 = @splat(0);
        b.enableProfiling(3, &diagnostic) catch |err| {
            std.debug.print("profiling: {s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
        if (b.enableProfiling(3, &diagnostic)) |_| return error.ProfilingEnabledTwice else |err| if (err != error.MetalAlreadyRecording) return err;
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("src/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
            sample_bytes = sample.bytes;
            break;
        };
        const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, 35, 1280);
        defer alloc.free(region);
        const matrix: inference.cpu.Matrix = .{ .rows = 35, .columns = 1280, .encoding = 12, .bytes = region };
        const weights = try uploadBytes(b, region);
        const input = try b.create(1280 * 4);
        for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 7)) / 7 - 0.5;
        const out = try b.create(35 * 4);
        const sum = try b.create(35 * 4);
        var expected: [35]f32 = undefined;
        var decoded: [1280]f32 = undefined;
        try inference.cpu.matvec(io, matrix, input.floats(), &expected, &decoded);
        try b.begin();
        try b.matvec(weights, matrix, input, out);
        try b.matvec(weights, matrix, input, sum);
        try b.add(sum, out, 35);
        try b.add(sum, out, 35);
        try b.add(sum, out, 35);
        try b.commit();
        for (sum.floats(), expected) |got, want| try expectClose("profiled matvec + adds", got, 4 * want, 1e-4 * @max(1, @abs(want)));
        const p = &b.profile.?;
        if (p.command_buffers != 1 or p.unsampled != 2 or p.pending.items.len != 0 or p.totals.count() != 2) {
            std.debug.print("profile: buffers {d} unsampled {d} pending {d} keys {d}\n", .{ p.command_buffers, p.unsampled, p.pending.items.len, p.totals.count() });
            return error.ProfileAccountingMismatch;
        }
        const mv = p.totals.get(.{ .kernel = .matvec_q4_k, .encoding = 12, .rows = 35, .columns = 1280 }) orelse return error.ProfileKeyMissing;
        const add = p.totals.get(.{ .kernel = .add, .encoding = null, .rows = 0, .columns = 0 }) orelse return error.ProfileKeyMissing;
        if (mv.dispatches != 2 or mv.bytes != 2 * region.len or !(mv.seconds > 0) or add.dispatches != 1 or add.bytes != 0 or !(add.seconds > 0)) {
            std.debug.print("profile: matvec {d} dispatches {d} bytes {d} s; add {d} dispatches {d} s\n", .{ mv.dispatches, mv.bytes, mv.seconds, add.dispatches, add.seconds });
            return error.ProfileTotalsMismatch;
        }
        // Encoder stamps lie inside the command buffer's GPU span, so their sum
        // cannot exceed it; the difference is the encoder-boundary cost.
        // Encoder stamps and the command buffer's GPUStart/EndTime come from
        // the same timeline but are sampled independently, and the overrun
        // grows with the span when the GPU runs slow: 22 µs on a 63 µs span,
        // 120 µs on a 597 µs one. Allow 40 µs or a quarter of the span.
        const attributed = mv.seconds + add.seconds;
        std.debug.print("profile check: command buffer {d:.1} us, attributed {d:.1} us\n", .{ p.gpu_seconds * 1e6, attributed * 1e6 });
        if (!(p.gpu_seconds + @max(40e-6, p.gpu_seconds / 4) >= attributed)) return error.ProfileExceedsCommandBuffer;
        p.clear();
        if (p.totals.count() != 0 or p.command_buffers != 0 or p.unsampled != 0) return error.ProfileClearFailed;
        // An empty pass commits nothing and must not count as a command buffer.
        try b.begin();
        try b.commit();
        if (p.command_buffers != 0) return error.ProfileCountedEmptyPass;

        // The benchmark control must remain a tile when production routes two
        // tokens to the multi-row matvec. Assert the dispatched kernels.
        const tile_matrix: inference.cpu.Matrix = .{ .rows = 32, .columns = 1280, .encoding = 12, .bytes = region[0 .. 32 * (region.len / 35)] };
        const batch_input = try b.create(Backend.matmulPadded(2) * 1280 * 4);
        for (batch_input.floats(), 0..) |*x, i| x.* = input.floats()[i % 1280];
        const batch_out = try b.create(Backend.matmulPadded(2) * 32 * 4);
        try b.begin();
        try b.matmulTile(weights, tile_matrix, batch_input, 1280, batch_out, 32, 2);
        try b.matmul(weights, tile_matrix, batch_input, 1280, batch_out, 32, 2);
        try b.commit();
        inline for (.{ .matmul_q4_k_8, .matvec_rows_q4_k_t2 }) |kernel| {
            const total = p.totals.get(.{ .kernel = kernel, .encoding = 12, .rows = 32, .columns = 1280 }) orelse return error.BenchmarkControlKernelMissing;
            if (total.dispatches != 1) return error.BenchmarkControlDispatchMismatch;
        }
    }

    std.debug.print("Metal fixtures passed: exact quantized decode for all encodings, randomized 1,280/5,120/17,408-column rows through specialized and generic matvec kernels with alignment fallback, subnormal Q4_K, dense F32/F16/BF16 through matvec and every matmul tile, LayerNorm and per-row bias, pinned DeltaNet/convolution steps, multihead state, grouped value heads through the step and the chunk, the gated shared-expert add, pinned and long attention, causal chunk attention against F64 per row with poisoned future rows, the F16 KV cache (exact half packing, half decode and chunk attention against the CPU over the rounded operands), flash-decoding attention on the pinned fixtures and up to 32,000 visible rows in both precisions, chunkwise DeltaNet against the F64 chunk reference and sequential steps with NaN past the chunk, the verify rows and their tape replay bit-identical to decode steps, the convolution history after every prefix, windowed and wide chunk attention with the wide decode instantiation and bidirectional image spans up to 9,900 rows, the windowed image attention on a slice with NaN outside it, attention over packed sequences with and without windows, norms, RoPE at 32767 with and without factors and in both pairings, activations (the quick GELU gate, the exact erf GELU, and its gate over fused rows among them) and the epilogues, buffer release, wrap/unwrap releasing the bridge's buffers, gates, argmax reporting non-finite logits, partial top-k with exp-sum, the history penalties on the device against the CPU sampler for every logit sign, the split-K matvec at 6,656 rows and the four-segment merge at 2 and 4 splits against the F64 reference, batched matmul tiles for every encoding (half tiles against the generic F32 tile), chunk kernels equal to their sequential forms, the expert router with ties, the gathered expert matvec on both paths with NaN in the unselected experts and the decode chain against the F64 reference, the prefill lists and gathered tiles over a skewed chunk against the F64 reference and the decode path, repeated bridge lifetimes, the signed Hadamard transform and its inverse against the CPU on the rotated widths, Gemma 4's audio attention and light convolution against the CPU, Nemotron ASR's kernels against the CPU functions, and per-dispatch profiling with capacity overflow.\n", .{});
}
