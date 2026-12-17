//! Cohere Transcribe's Metal kernels against the CPU reference: the encoder's
//! convolutions, activations, heads, and attention, the decoder step, the
//! few-row Q8_0 product, argmax and embedding by slot, and the word-time
//! boundary head.
const std = @import("std");
const inference = @import("inference");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const expectClose = common.expectClose;
const upload = common.upload;
const uploadBytes = common.uploadBytes;
const tameScales = common.tameScales;

/// Cohere Transcribe's kernels on its geometry against the CPU reference's
/// functions, or where those are inline in a forward, the same sums in F64.
pub fn checkCohereKernels(alloc: std.mem.Allocator, b: *Backend) !void {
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
pub fn checkCohereHeads(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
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
