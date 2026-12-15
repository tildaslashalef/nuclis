//! Cohere Transcribe's decoder (`cohere_v2`), the CPU reference: four
//! pre-RMSNorm layers of causal self-attention (8 query heads over 4 KV
//! heads of 128, per-head RMS norms, NeoX RoPE from position 0),
//! cross-attention over the projected encoder rows (8 heads, per-head RMS
//! norms, no rotation), and a SwiGLU feed-forward, then the final RMSNorm and
//! logits from the tied embedding. Written from the authors' `cohere_asr_v2`
//! (docs/models/cohere-transcribe.md).
//!
//! `start` computes a chunk's cross-attention keys and values once; `feed`
//! takes one token at the next position, so the prompt is fed token by
//! token. Projections of one row are `cpu.matvec` (F64 sums), of the encoder
//! rows a decoded matrix through `dense.matmul`; attention is the F64
//! reference `cpu.attention.apply`.
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const weights = @import("../runtime/weights.zig");
const cpu = @import("../backends/cpu/root.zig");
const quant = @import("../quant/decode.zig");
const cohere = @import("cohere.zig");

const Tensor = gguf.Tensor;
const width = cohere.decoder_width;
const heads = cohere.decoder_heads;
const kv_heads = cohere.decoder_kv_heads;
const head_dim = cohere.decoder_head_dim;
const kv_width = kv_heads * head_dim;
const layers = cohere.decoder_layers;

pub const Error = error{ InvalidShape, InvalidToken, ContextFull, TensorMisaligned, TensorOutOfBounds, Overflow, OutOfMemory } ||
    cpu.Error || cpu.attention.Error || quant.Error || std.Io.Cancelable;

/// Borrows `view` and `binding`; owns its caches and scratch (one arena).
pub const Decoder = struct {
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    view: weights.View,
    binding: *const cohere.Binding,
    max_rows: usize,
    /// Encoder rows of the current chunk.
    rows: usize = 0,
    /// Tokens fed since `start`.
    position: usize = 0,
    /// `[layer][max_rows][width]`: the cross-attention's normed keys, and values.
    cross_k: []f32,
    cross_v: []f32,
    /// `[layer][max_tokens][kv_width]`: the self-attention's rotated keys, and values.
    self_k: []f32,
    self_v: []f32,
    /// One decoded `width × width` matrix, for the cross projections.
    matrix: []f32,
    matvec: []f32,
    scores: []f64,
    x: []f32,
    n: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    attended: []f32,
    o: []f32,
    gate: []f32,
    up: []f32,

    /// Room for chunks of up to `max_rows` encoder rows.
    pub fn init(alloc: std.mem.Allocator, io: std.Io, view: weights.View, binding: *const cohere.Binding, max_rows: usize) Error!Decoder {
        if (max_rows == 0) return error.InvalidShape;
        var arena: std.heap.ArenaAllocator = .init(alloc);
        errdefer arena.deinit();
        const a = arena.allocator();
        return .{
            .io = io,
            .view = view,
            .binding = binding,
            .max_rows = max_rows,
            .cross_k = try a.alloc(f32, layers * max_rows * width),
            .cross_v = try a.alloc(f32, layers * max_rows * width),
            .self_k = try a.alloc(f32, layers * cohere.max_tokens * kv_width),
            .self_v = try a.alloc(f32, layers * cohere.max_tokens * kv_width),
            .matrix = try a.alloc(f32, width * width),
            .matvec = try a.alloc(f32, cpu.matvecScratch(cohere.decoder_ff)),
            .scores = try a.alloc(f64, @max(max_rows, cohere.max_tokens)),
            .x = try a.alloc(f32, width),
            .n = try a.alloc(f32, width),
            .q = try a.alloc(f32, width),
            .k = try a.alloc(f32, kv_width),
            .v = try a.alloc(f32, kv_width),
            .attended = try a.alloc(f32, width),
            .o = try a.alloc(f32, width),
            .gate = try a.alloc(f32, cohere.decoder_ff),
            .up = try a.alloc(f32, cohere.decoder_ff),
            .arena = arena,
        };
    }

    pub fn deinit(self: *Decoder) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Starts a chunk over `encoded`, `rows × decoder_width` projected
    /// encoder rows: each layer's cross keys (normed per head) and values.
    pub fn start(self: *Decoder, encoded: []const f32, rows: usize) Error!void {
        if (rows == 0 or rows > self.max_rows or encoded.len != rows * width) return error.InvalidShape;
        for (&self.binding.layers, 0..) |*l, i| {
            const k = self.cross_k[i * self.max_rows * width ..][0 .. rows * width];
            const v = self.cross_v[i * self.max_rows * width ..][0 .. rows * width];
            try self.project(l.cross_k, encoded, rows, k);
            try self.norm(k, l.cross_k_norm, head_dim, k);
            try self.project(l.cross_v, encoded, rows, v);
        }
        self.rows = rows;
        self.position = 0;
    }

    /// Feeds `id` at the next position; with `logits` (`vocab_size`),
    /// writes the scores of the token after it.
    pub fn feed(self: *Decoder, id: u32, logits: ?[]f32) Error!void {
        if (self.rows == 0) return error.InvalidShape;
        if (id >= cohere.vocab_size) return error.InvalidToken;
        if (self.position == cohere.max_tokens) return error.ContextFull;
        if (logits) |l| if (l.len != cohere.vocab_size) return error.InvalidShape;
        const b = self.binding;
        const p = self.position;
        try self.view.row(b.embedding, id, self.x);
        const scale: f32 = @floatCast(1 / @sqrt(@as(f64, head_dim)));
        for (&b.layers, 0..) |*l, i| {
            // Causal self-attention over the positions so far.
            try self.norm(self.x, l.self_norm, width, self.n);
            try self.linear(l.self_q, self.n, self.q);
            try self.linear(l.self_k, self.n, self.k);
            try self.linear(l.self_v, self.n, self.v);
            try self.norm(self.q, l.self_q_norm, head_dim, self.q);
            try self.norm(self.k, l.self_k_norm, head_dim, self.k);
            const options: cpu.rope.Options = .{ .dimensions = head_dim, .base = cohere.rope_theta, .position = @intCast(p) };
            for (0..heads) |h| try cpu.rope.apply(self.q[h * head_dim ..][0..head_dim], self.q[h * head_dim ..][0..head_dim], options);
            for (0..kv_heads) |h| try cpu.rope.apply(self.k[h * head_dim ..][0..head_dim], self.k[h * head_dim ..][0..head_dim], options);
            const keys = self.self_k[i * cohere.max_tokens * kv_width ..][0 .. (p + 1) * kv_width];
            const values = self.self_v[i * cohere.max_tokens * kv_width ..][0 .. (p + 1) * kv_width];
            @memcpy(keys[p * kv_width ..], self.k);
            @memcpy(values[p * kv_width ..], self.v);
            try cpu.attention.apply(.{
                .query_heads = heads,
                .kv_heads = kv_heads,
                .key_width = head_dim,
                .value_width = head_dim,
                .tokens = p + 1,
                .visible_tokens = p + 1,
                .scale = scale,
                .queries = self.q,
                .keys = keys,
                .values = values,
            }, self.attended, self.scores);
            try self.linear(l.self_out, self.attended, self.o);
            for (self.x, self.o) |*a, d| a.* += d;

            // Cross-attention over the chunk's encoder rows.
            try self.norm(self.x, l.cross_norm, width, self.n);
            try self.linear(l.cross_q, self.n, self.q);
            try self.norm(self.q, l.cross_q_norm, head_dim, self.q);
            try cpu.attention.apply(.{
                .query_heads = heads,
                .kv_heads = heads,
                .key_width = head_dim,
                .value_width = head_dim,
                .tokens = self.rows,
                .visible_tokens = self.rows,
                .scale = scale,
                .queries = self.q,
                .keys = self.cross_k[i * self.max_rows * width ..][0 .. self.rows * width],
                .values = self.cross_v[i * self.max_rows * width ..][0 .. self.rows * width],
            }, self.attended, self.scores);
            try self.linear(l.cross_out, self.attended, self.o);
            for (self.x, self.o) |*a, d| a.* += d;

            // SwiGLU feed-forward.
            try self.norm(self.x, l.ff_norm, width, self.n);
            try self.linear(l.gate, self.n, self.gate);
            try self.linear(l.up, self.n, self.up);
            for (self.gate, self.up) |*g, u| g.* = cpu.silu(g.*) * u;
            try self.linear(l.down, self.gate, self.o);
            for (self.x, self.o) |*a, d| a.* += d;
        }
        self.position = p + 1;
        if (logits) |out| {
            try self.norm(self.x, b.decoder_norm, width, self.n);
            try self.linear(b.embedding, self.n, out);
        }
    }

    /// y = W·x for one row.
    fn linear(self: *Decoder, tensor: *const Tensor, x: []const f32, y: []f32) Error!void {
        try cpu.matvec(self.io, try self.view.matrix(tensor), x, y, self.matvec);
    }

    /// y = x · Wᵀ over `rows` rows of a `width × width` matrix.
    fn project(self: *Decoder, tensor: *const Tensor, x: []const f32, rows: usize, y: []f32) Error!void {
        const m = try self.view.matrix(tensor);
        if (m.rows != width or m.columns != width or m.bytes.len % m.rows != 0) return error.InvalidShape;
        const row_bytes = m.bytes.len / m.rows;
        for (0..m.rows) |r| try quant.row(m.encoding, m.bytes[r * row_bytes ..][0..row_bytes], self.matrix[r * width ..][0..width]);
        try cpu.dense.matmul(self.io, .{ .rows = rows, .inner = width, .outputs = width, .x = x, .w = self.matrix }, y);
    }

    /// RMSNorm of each `len`-wide piece of `x`, times `weight`. `out` may alias `x`.
    fn norm(self: *Decoder, x: []const f32, weight: *const Tensor, len: usize, out: []f32) Error!void {
        const w = try self.floats(weight);
        if (w.len != len or x.len % len != 0 or out.len != x.len) return error.InvalidShape;
        for (0..x.len / len) |r| {
            const o = out[r * len ..][0..len];
            try cpu.rmsNorm(x[r * len ..][0..len], o, cohere.rms_norm_eps);
            for (o, w) |*a, g| a.* *= g;
        }
    }

    /// An F32 tensor's values, borrowed from the mapping.
    fn floats(self: *Decoder, tensor: *const Tensor) Error![]const f32 {
        const bytes = self.view.bytes(tensor) catch return error.InvalidShape;
        if (tensor.encoding_id != 0 or bytes.len % 4 != 0) return error.InvalidShape;
        if (@intFromPtr(bytes.ptr) % @alignOf(f32) != 0) return error.TensorMisaligned;
        return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
    }
};

/// The first index of the largest score, as `torch.argmax` picks.
pub fn argmax(logits: []const f32) u32 {
    var best: usize = 0;
    for (logits, 0..) |v, i| {
        if (v > logits[best]) best = i;
    }
    return @intCast(best);
}

test "argmax: the first of equal maxima" {
    try std.testing.expectEqual(@as(u32, 1), argmax(&.{ 0, 3, -1, 3 }));
    try std.testing.expectEqual(@as(u32, 0), argmax(&.{7}));
}
