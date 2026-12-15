//! Cohere Transcribe's encoder (`cohere_v2`), the CPU reference: normalized
//! log-mel frames through the dw-striding subsampling (8× fewer rows), 24
//! Conformer blocks (two half-step SwiGLU feed-forwards, bidirectional
//! attention with per-head RMS norms and NeoX RoPE, a depthwise convolution
//! with BatchNorm), the final RMSNorm, and the projection to the decoder's
//! width. One row per 80 ms. Written from the authors' `cohere_asr_v2`
//! (docs/models/cohere-transcribe.md); every matrix is decoded to F32 per use
//! and multiplied by `dense.matmul`, the convolutions sum in F64.
//!
//! The authors run a clip padded by one zeroed frame and mask what lies past
//! its `⌊L/160⌋` valid frames; the masked positions read as the zeros a
//! convolution pads with, so this runs on the valid frames alone and gives
//! the same valid rows.
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const weights = @import("../runtime/weights.zig");
const cpu = @import("../backends/cpu/root.zig");
const quant = @import("../quant/decode.zig");
const mel = @import("mel.zig");
const cohere = @import("cohere.zig");

const Tensor = gguf.Tensor;
const dense = cpu.dense;
const width = cohere.encoder_width;
const heads = cohere.encoder_heads;
const head_dim = cohere.encoder_head_dim;
const channels = cohere.subsampling_channels;

pub const Error = error{ InvalidShape, TensorMisaligned, TensorOutOfBounds, Overflow, OutOfMemory } || cpu.Error || quant.Error || std.Io.Cancelable;

/// One stride-2, kernel-3, pad-1 convolution's output length.
fn halve(n: usize) usize {
    return (n + 1) / 2;
}

/// The encoder rows `frames` valid mel frames give.
pub fn rowsFor(frames: usize) usize {
    return halve(halve(halve(frames)));
}

/// Shown each stage: `subsampling` (the linear's rows), `block-<i>` (each
/// block's output), `final` (after the final norm), `projector`.
pub const Observer = struct {
    context: *anyopaque,
    record: *const fn (context: *anyopaque, stage: []const u8, rows: []const f32) void,

    fn see(self: ?Observer, stage: []const u8, rows: []const f32) void {
        if (self) |o| o.record(o.context, stage, rows);
    }
};

/// Borrows `view` and `binding`; owns one decoded-matrix buffer.
pub const Encoder = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    view: weights.View,
    binding: *const cohere.Binding,
    /// Room for the largest matrix, the subsampling's 4096 → 768.
    matrix: []f32,

    pub fn init(alloc: std.mem.Allocator, io: std.Io, view: weights.View, binding: *const cohere.Binding) Error!Encoder {
        const largest = @max(cohere.subsampled_width * width, cohere.encoder_ff * width, cohere.decoder_width * width);
        return .{ .alloc = alloc, .io = io, .view = view, .binding = binding, .matrix = try alloc.alloc(f32, largest) };
    }

    pub fn deinit(self: *Encoder) void {
        self.alloc.free(self.matrix);
        self.* = undefined;
    }

    /// Encodes `frames` normalized mel rows (`frames × mel.filters`) into
    /// `out`: `rowsFor(frames) × decoder_width` rows for the cross-attention.
    pub fn encode(self: *Encoder, features: []const f32, frames: usize, out: []f32, observer: ?Observer) Error!void {
        const rows = rowsFor(frames);
        if (frames == 0 or features.len != frames * mel.filters or out.len != rows * cohere.decoder_width) return error.InvalidShape;
        var arena: std.heap.ArenaAllocator = .init(self.alloc);
        defer arena.deinit();
        const ws = arena.allocator();
        const b = self.binding;

        const flat = try ws.alloc(f32, rows * cohere.subsampled_width);
        try self.subsample(ws, features, frames, flat);
        const x = try ws.alloc(f32, rows * width);
        try self.linear(b.subsampling.out, try self.floats(b.subsampling.out_bias), flat, rows, x);
        Observer.see(observer, "subsampling", x);

        var scratch: Scratch = .{
            .n = try ws.alloc(f32, rows * width),
            .q = try ws.alloc(f32, rows * width),
            .k = try ws.alloc(f32, rows * width),
            .v = try ws.alloc(f32, rows * width),
            .gate = try ws.alloc(f32, rows * cohere.encoder_ff),
            .up = try ws.alloc(f32, rows * cohere.encoder_ff),
            .scores = try ws.alloc(f32, heads * rows),
        };
        for (&b.blocks, 0..) |*blk, i| {
            try self.block(blk, x, rows, &scratch);
            var name: [16]u8 = undefined;
            Observer.see(observer, std.fmt.bufPrint(&name, "block-{d}", .{i}) catch unreachable, x);
        }
        try self.norm(x, b.encoder_norm, width, x);
        Observer.see(observer, "final", x);
        try self.linear(b.projector, null, x, rows, out);
        Observer.see(observer, "projector", out);
    }

    const Scratch = struct { n: []f32, q: []f32, k: []f32, v: []f32, gate: []f32, up: []f32, scores: []f32 };

    fn block(self: *Encoder, blk: *const cohere.EncoderBlock, x: []f32, rows: usize, s: *Scratch) Error!void {
        try self.feedForward(&blk.ff1, x, rows, s);

        // Attention: q and k normed per head, then rotated by row.
        try self.norm(x, blk.attn_norm, width, s.n);
        try self.linear(blk.q, null, s.n, rows, s.q);
        try self.linear(blk.k, null, s.n, rows, s.k);
        try self.linear(blk.v, null, s.n, rows, s.v);
        try self.norm(s.q, blk.q_norm, head_dim, s.q);
        try self.norm(s.k, blk.k_norm, head_dim, s.k);
        for (0..rows) |r| for (0..heads) |h| {
            const at = r * width + h * head_dim;
            const options: cpu.rope.Options = .{ .dimensions = head_dim, .base = cohere.rope_theta, .position = @intCast(r) };
            try cpu.rope.apply(s.q[at..][0..head_dim], s.q[at..][0..head_dim], options);
            try cpu.rope.apply(s.k[at..][0..head_dim], s.k[at..][0..head_dim], options);
        };
        const scale: f32 = @floatCast(1 / @sqrt(@as(f64, head_dim)));
        try dense.attention(self.io, .{ .tokens = rows, .heads = heads, .head_dim = head_dim, .scale = scale, .stride = width, .q = s.q, .k = s.k, .v = s.v }, s.n, s.scores);
        try self.linear(blk.out, try self.floats(blk.out_bias), s.n, rows, s.q);
        for (x, s.q) |*a, d| a.* += d;

        // Convolution: pointwise to 2·width, GLU, depthwise over rows, BatchNorm, SiLU, pointwise.
        try self.norm(x, blk.conv_norm, width, s.n);
        const wide = s.gate[0 .. rows * 2 * width];
        try self.linear(blk.pointwise1, try self.floats(blk.pointwise1_bias), s.n, rows, wide);
        for (0..rows) |r| {
            const row = wide[r * 2 * width ..][0 .. 2 * width];
            for (s.q[r * width ..][0..width], row[0..width], row[width..]) |*o, a, g| o.* = a * cpu.sigmoid(g);
        }
        try depthwiseNorm(s.q, rows, .{
            .weight = try self.floats(blk.depthwise),
            .bias = try self.floats(blk.depthwise_bias),
            .bn_weight = try self.floats(blk.bn_weight),
            .bn_bias = try self.floats(blk.bn_bias),
            .bn_mean = try self.floats(blk.bn_mean),
            .bn_var = try self.floats(blk.bn_var),
        }, s.n);
        for (s.n) |*v| v.* = cpu.silu(v.*);
        try self.linear(blk.pointwise2, try self.floats(blk.pointwise2_bias), s.n, rows, s.q);
        for (x, s.q) |*a, d| a.* += d;

        try self.feedForward(&blk.ff2, x, rows, s);
    }

    /// x += ½ · W_down(silu(W_gate·n + b) ⊙ (W_up·n + b)) + b, n = rms(x).
    fn feedForward(self: *Encoder, ff: *const cohere.FeedForward, x: []f32, rows: usize, s: *Scratch) Error!void {
        try self.norm(x, ff.norm, width, s.n);
        try self.linear(ff.gate, try self.floats(ff.gate_bias), s.n, rows, s.gate);
        try self.linear(ff.up, try self.floats(ff.up_bias), s.n, rows, s.up);
        for (s.gate, s.up) |*g, u| g.* = cpu.silu(g.*) * u;
        try self.linear(ff.down, try self.floats(ff.down_bias), s.gate, rows, s.q);
        for (x, s.q) |*a, d| a.* += 0.5 * d;
    }

    /// The subsampling over `frames` rows, written `rowsFor(frames) ×
    /// subsampled_width`, each row channel-major (`c · 16 + f`) as the
    /// authors flatten it. Intermediates are `[t][f][c]`.
    fn subsample(self: *Encoder, ws: std.mem.Allocator, features: []const f32, frames: usize, out: []f32) Error!void {
        const s = &self.binding.subsampling;
        var t = halve(frames);
        var f: usize = mel.filters / 2;
        // Layer 0: one input channel to `channels`, then SiLU.
        var a = try ws.alloc(f32, t * f * channels);
        {
            const w = try self.floats(s.conv0);
            const bias = try self.floats(s.conv0_bias);
            for (0..t) |ot| for (0..f) |of| {
                const o = a[(ot * f + of) * channels ..][0..channels];
                for (o, 0..) |*v, c| {
                    var acc: f64 = bias[c];
                    for (0..3) |kh| for (0..3) |kw| {
                        const y = (2 * ot + kh) -% 1;
                        const xx = (2 * of + kw) -% 1;
                        if (y >= frames or xx >= mel.filters) continue;
                        acc += @as(f64, w[c * 9 + kh * 3 + kw]) * features[y * mel.filters + xx];
                    };
                    v.* = cpu.silu(@floatCast(acc));
                }
            };
        }
        // Twice: depthwise 3×3 stride 2, pointwise, SiLU.
        for (0..2) |layer| {
            const t2 = halve(t);
            const f2 = halve(f);
            const d = try ws.alloc(f32, t2 * f2 * channels);
            const w = try self.floats(s.depthwise[layer]);
            const bias = try self.floats(s.depthwise_bias[layer]);
            for (0..t2) |ot| for (0..f2) |of| {
                const o = d[(ot * f2 + of) * channels ..][0..channels];
                for (o, 0..) |*v, c| {
                    var acc: f64 = bias[c];
                    for (0..3) |kh| for (0..3) |kw| {
                        const y = (2 * ot + kh) -% 1;
                        const xx = (2 * of + kw) -% 1;
                        if (y >= t or xx >= f) continue;
                        acc += @as(f64, w[c * 9 + kh * 3 + kw]) * a[(y * f + xx) * channels + c];
                    };
                    v.* = @floatCast(acc);
                }
            };
            const p = try ws.alloc(f32, t2 * f2 * channels);
            try dense.matmul(self.io, .{ .rows = t2 * f2, .inner = channels, .outputs = channels, .x = d, .w = try self.floats(s.pointwise[layer]), .bias = try self.floats(s.pointwise_bias[layer]) }, p);
            for (p) |*v| v.* = cpu.silu(v.*);
            a = p;
            t = t2;
            f = f2;
        }
        std.debug.assert(f == cohere.subsampled_bins and t == rowsFor(frames));
        for (0..t) |r| for (0..f) |of| for (0..channels) |c| {
            out[r * cohere.subsampled_width + c * f + of] = a[(r * f + of) * channels + c];
        };
    }

    /// y = x · Wᵀ (+ bias) over `rows` rows.
    fn linear(self: *Encoder, tensor: *const Tensor, bias: ?[]const f32, x: []const f32, rows: usize, y: []f32) Error!void {
        const m = try self.view.matrix(tensor);
        if (m.rows * m.columns > self.matrix.len or m.bytes.len % m.rows != 0) return error.InvalidShape;
        const row_bytes = m.bytes.len / m.rows;
        for (0..m.rows) |r| try quant.row(m.encoding, m.bytes[r * row_bytes ..][0..row_bytes], self.matrix[r * m.columns ..][0..m.columns]);
        try dense.matmul(self.io, .{ .rows = rows, .inner = m.columns, .outputs = m.rows, .x = x[0 .. rows * m.columns], .w = self.matrix[0 .. m.rows * m.columns], .bias = bias }, y[0 .. rows * m.rows]);
    }

    /// RMSNorm of each `len`-wide piece of `x`, times `weight`. `out` may alias `x`.
    fn norm(self: *Encoder, x: []const f32, weight: *const Tensor, len: usize, out: []f32) Error!void {
        const w = try self.floats(weight);
        if (w.len != len) return error.InvalidShape;
        for (0..x.len / len) |r| {
            const o = out[r * len ..][0..len];
            try cpu.rmsNorm(x[r * len ..][0..len], o, cohere.rms_norm_eps);
            for (o, w) |*a, g| a.* *= g;
        }
    }

    /// An F32 tensor's values, borrowed from the mapping.
    fn floats(self: *Encoder, tensor: *const Tensor) Error![]const f32 {
        const bytes = self.view.bytes(tensor) catch return error.InvalidShape;
        if (tensor.encoding_id != 0 or bytes.len % 4 != 0) return error.InvalidShape;
        if (@intFromPtr(bytes.ptr) % @alignOf(f32) != 0) return error.TensorMisaligned;
        return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
    }
};

pub const DepthwiseNorm = struct {
    /// `[width][kernel]`.
    weight: []const f32,
    bias: []const f32,
    bn_weight: []const f32,
    bn_bias: []const f32,
    bn_mean: []const f32,
    bn_var: []const f32,
};

/// The convolution module's middle: per channel a centred `conv_kernel`-tap
/// convolution over the rows (zeros past either end), then BatchNorm with the
/// running statistics. `x` and `out` are `rows × width` and must not overlap.
pub fn depthwiseNorm(x: []const f32, rows: usize, p: DepthwiseNorm, out: []f32) error{InvalidShape}!void {
    const k = cohere.conv_kernel;
    if (x.len != rows * width or out.len != rows * width or p.weight.len != width * k or p.bias.len != width or
        p.bn_weight.len != width or p.bn_bias.len != width or p.bn_mean.len != width or p.bn_var.len != width) return error.InvalidShape;
    const half = k / 2;
    for (0..rows) |t| for (0..width) |c| {
        var acc: f64 = p.bias[c];
        for (0..k) |j| {
            const y = (t + j) -% half;
            if (y >= rows) continue;
            acc += @as(f64, p.weight[c * k + j]) * x[y * width + c];
        }
        const d: f32 = @floatCast(acc);
        const inv = 1 / @sqrt(@as(f64, p.bn_var[c]) + cohere.batch_norm_eps);
        out[t * width + c] = @floatCast((@as(f64, d) - p.bn_mean[c]) * inv * p.bn_weight[c] + p.bn_bias[c]);
    };
}

test "rows: three halvings, rounding up" {
    try std.testing.expectEqual(@as(usize, 64), rowsFor(505));
    try std.testing.expectEqual(@as(usize, 126), rowsFor(1002));
    try std.testing.expectEqual(@as(usize, 63), rowsFor(504));
    try std.testing.expectEqual(@as(usize, 1), rowsFor(1));
    try std.testing.expectEqual(@as(usize, 438), rowsFor(3500));
}

test "depthwiseNorm: centred taps with zeros past the ends, then BatchNorm" {
    const k = cohere.conv_kernel;
    const rows = 3;
    var x: [rows * width]f32 = undefined;
    for (&x, 0..) |*v, i| v.* = @floatFromInt(i % 13);
    var w: [width * k]f32 = @splat(0);
    var bias: [width]f32 = @splat(0.5);
    var ones: [width]f32 = @splat(1);
    var zeros: [width]f32 = @splat(0);
    var bn_var: [width]f32 = @splat(4 - cohere.batch_norm_eps);
    var bn_mean: [width]f32 = @splat(1);
    // Channel 0 sums every tap; channel 1 reads the row 4 before.
    for (0..k) |j| w[j] = 1;
    w[1 * k + 0] = 1;
    var out: [rows * width]f32 = undefined;
    try depthwiseNorm(&x, rows, .{ .weight = &w, .bias = &bias, .bn_weight = &ones, .bn_bias = &zeros, .bn_mean = &bn_mean, .bn_var = &bn_var }, &out);
    for (0..rows) |t| {
        var sum: f32 = 0.5;
        for (0..rows) |y| sum += x[y * width];
        try std.testing.expectApproxEqAbs((sum - 1) / 2, out[t * width], 1e-6);
        // Row t − 4 lies before the clip for t < 4: the bias alone.
        try std.testing.expectApproxEqAbs((0.5 - 1) / 2.0, out[t * width + 1], 1e-6);
        try std.testing.expectApproxEqAbs((0.5 - 1) / 2.0, out[t * width + 2], 1e-6);
    }
    try std.testing.expectError(error.InvalidShape, depthwiseNorm(x[0 .. 2 * width], rows, .{ .weight = &w, .bias = &bias, .bn_weight = &ones, .bn_bias = &zeros, .bn_mean = &bn_mean, .bn_var = &bn_var }, &out));
}
