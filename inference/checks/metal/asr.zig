//! Nemotron ASR's Metal kernels against the CPU reference's functions
//! (`audio.nemotron_encoder`, `nemotron_rnnt`).
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const expectClose = common.expectClose;
const upload = common.upload;
const uploadBytes = common.uploadBytes;

/// Nemotron ASR's kernels against the CPU reference's functions
/// (`audio.nemotron_encoder`, `nemotron_rnnt`), on random rows: the stem and
/// a depthwise subsampling convolution over a window that starts past row 0
/// and ends on the zero pad row; the attention with a full and a partial
/// cache at lookaheads 3 and 0; the GLU, the depthwise convolution, the
/// joint's input, and the row shifts and half-step add, which are exact.
pub fn checkAsrKernels(alloc: std.mem.Allocator, b: *Backend) !void {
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
    // Fused LayerNorm + SiLU matches separate LayerNorm then SiLU bit for bit.
    {
        const ln_in = try Fill.values(arena, random, n * h, 2);
        const ln_w = try Fill.values(arena, random, h, 1);
        const ln_b = try Fill.values(arena, random, h, 0.5);
        const ref_buf = try upload(b, ln_in);
        const fused_buf = try upload(b, ln_in);
        const w_buf = try upload(b, ln_w);
        const b_buf = try upload(b, ln_b);
        const spec: Backend.Norm = .{ .rows = n, .width = h, .in_stride = h, .out_stride = h, .eps = ne.epsilon };
        try b.begin();
        try b.layerNorm(ref_buf, w_buf, b_buf, ref_buf, spec);
        try b.silu(ref_buf, n * h);
        try b.asrLayerNormSilu(fused_buf, w_buf, b_buf, fused_buf, spec);
        try b.commit();
        for (fused_buf.floats()[0 .. n * h], ref_buf.floats()[0 .. n * h]) |got, w| if (got != w) return error.MetalMismatch;
    }
    // The few-rows product in F32, F16 and Q8_0: three matrices at once, each
    // epilogue (including fused bias and bias_relu), 1–8 rows (3 and 5 run
    // the next power of two over scratch rows), against F64 over the decoded
    // weights. A SIMD group takes 256 Q8_0 columns a pass, 128 of the others:
    // 256 columns are whole passes, 640 end in half a Q8_0 one, 4,352 are the
    // widest matrix. A sum's rounding grows with its terms, so every width is
    // also held relative to Σ|w·x|, carried through the epilogue.
    var product_worst: check_stats.Worst = .{};
    var terms_worst: check_stats.Worst = .{};
    {
        const rows = 48;
        const epilogue_bias = try Fill.values(arena, random, rows, 1);
        const epilogue_bias_buf = try upload(b, epilogue_bias);
        for ([_]usize{ 256, 640, 4352 }) |columns| for ([_]u32{ 0, 1, 8 }) |encoding| for ([_]usize{ 1, 3, 5, 8 }) |tokens| for ([_]Backend.AsrEpilogue{ .store, .silu, .{ .accumulate = 0.5 }, .glu, .{ .bias = epilogue_bias_buf }, .{ .bias_relu = epilogue_bias_buf } }) |epilogue| {
            const x_stride = columns + 4;
            const single = switch (epilogue) {
                .glu, .bias, .bias_relu => true,
                else => false,
            };
            const matrices: usize = if (single) 1 else 3;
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
                    .bias => s + epilogue_bias[r],
                    .bias_relu => @max(s + epilogue_bias[r], 0),
                };
                const got = products[m].output.floats()[t * width + r];
                if (columns == 256) product_worst.observe(@abs(got - w) / @max(1, @abs(w)));
                // The gate's error moves the GLU by at most a quarter of it times s.
                const scale: f64 = switch (epilogue) {
                    .store, .silu => terms[0],
                    .accumulate => |f| @abs(before[m][t * width + r]) + f * terms[0],
                    .glu => terms[0] + @abs(s) * terms[1] / 4,
                    .bias, .bias_relu => terms[0] + @abs(epilogue_bias[r]),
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
