//! F32 kernels for running an encoder on the CPU: `Y = X·Wᵀ + b` over
//! row-major operands, LayerNorm, and bidirectional multi-head attention over
//! one sequence, full or windowed. Unlike the reference kernels beside them
//! these are for speed: sums accumulate in F32 SIMD lanes (so results match
//! an F32 reference to rounding, not bit for bit) and the matmul and attention
//! split their work across `Io` tasks. No allocation; buffers must not overlap.
//! `product` is the matmul over weights in any encoding core/quant/decode.zig reads.
const std = @import("std");
const quant = @import("../../core/quant/decode.zig");
const Matrix = @import("root.zig").Matrix;

pub const Error = error{InvalidShape} || std.Io.Cancelable;

const lanes = 8;
const V = @Vector(lanes, f32);

fn load(values: []const f32, at: usize) V {
    return values[at..][0..lanes].*;
}

/// Tasks per call: enough to fill the cores, never more than there are work units.
fn taskCount(units: usize) usize {
    const cores = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(cores, units));
}

pub const Matmul = struct {
    rows: usize,
    inner: usize,
    outputs: usize,
    /// [rows][inner]
    x: []const f32,
    /// [outputs][inner], a PyTorch `Linear` weight.
    w: []const f32,
    /// [outputs] or null.
    bias: ?[]const f32 = null,
};

/// y[i][j] = Σ_c x[i][c]·w[j][c] + bias[j], y being [rows][outputs]. Output
/// columns split across tasks, each a whole number of 4-wide tiles.
pub fn matmul(io: std.Io, m: Matmul, y: []f32) Error!void {
    if (m.rows == 0 or m.inner == 0 or m.outputs == 0 or m.x.len != m.rows * m.inner or
        m.w.len != m.outputs * m.inner or y.len != m.rows * m.outputs) return error.InvalidShape;
    if (m.bias) |b| if (b.len != m.outputs) return error.InvalidShape;
    const tiles = @divCeil(m.outputs, 4);
    const tasks = taskCount(tiles);
    var group: std.Io.Group = .init;
    for (0..tasks) |t| {
        const first = @min(m.outputs, tiles * t / tasks * 4);
        const last = @min(m.outputs, tiles * (t + 1) / tasks * 4);
        if (first < last) group.async(io, matmulColumns, .{ m, y, first, last });
    }
    try group.await(io);
}

fn matmulColumns(m: Matmul, y: []f32, first: usize, last: usize) void {
    var i: usize = 0;
    while (i < m.rows) : (i += 4) {
        var j = first;
        while (j < last) : (j += 4) {
            if (i + 4 <= m.rows and j + 4 <= last) {
                tile(4, 4, m, y, i, j, 0);
            } else for (i..@min(i + 4, m.rows)) |r| for (j..@min(j + 4, last)) |q| tile(1, 1, m, y, r, q, 0);
        }
    }
}

/// `matmul` with the weights in their own encoding.
pub const Product = struct {
    rows: usize,
    /// [rows][w.columns]
    x: []const f32,
    w: Matrix,
    /// [w.rows] or null.
    bias: ?[]const f32 = null,
};

/// The widest encoded matrix `product` takes: a task decodes four rows on its stack.
pub const max_decoded_columns = 8192;
const max_tasks = 64;

/// The most rows of `x` (a live chunk's) whose weights are widened in the
/// registers; more share one decoding of each weight row.
const direct_rows = 4;

/// `matmul` of `x` and `w`'s decoded values, bit for bit, whatever the
/// encoding: aligned F32 is read in place, Q8_0 and F16 under a few rows are
/// widened as they are multiplied, the rest is decoded four rows at a time.
pub fn product(io: std.Io, p: Product, y: []f32) (Error || quant.Error)!void {
    const w = p.w;
    if (p.rows == 0 or w.rows == 0 or w.columns == 0 or p.x.len / p.rows != w.columns or p.x.len % p.rows != 0 or
        y.len / p.rows != w.rows or y.len % p.rows != 0) return error.InvalidShape;
    if (p.bias) |b| if (b.len != w.rows) return error.InvalidShape;
    if (w.bytes.len % w.rows != 0) return error.InvalidByteLength;
    try quant.validateRow(w.encoding, w.bytes.len / w.rows, w.columns);
    if (w.encoding == 0 and @intFromPtr(w.bytes.ptr) % @alignOf(f32) == 0) {
        const values = @as([*]const f32, @ptrCast(@alignCast(w.bytes.ptr)))[0 .. w.bytes.len / 4];
        return matmul(io, .{ .rows = p.rows, .inner = w.columns, .outputs = w.rows, .x = p.x, .w = values, .bias = p.bias }, y);
    }
    if (w.columns > max_decoded_columns) return error.InvalidShape;
    const tiles = @divCeil(w.rows, 4);
    const tasks = @min(max_tasks, taskCount(tiles));
    var failures: [max_tasks]?quant.Error = @splat(null);
    var group: std.Io.Group = .init;
    for (0..tasks) |t| {
        const first = @min(w.rows, tiles * t / tasks * 4);
        const last = @min(w.rows, tiles * (t + 1) / tasks * 4);
        if (first >= last) continue;
        if (p.rows <= direct_rows and (w.encoding == 8 or (w.encoding == 1 and w.columns % lanes == 0))) {
            group.async(io, directColumns, .{ p, y, first, last });
        } else group.async(io, productColumns, .{ p, y, first, last, &failures[t] });
    }
    try group.await(io);
    for (failures[0..tasks]) |failure| if (failure) |err| return err;
}

fn directColumns(p: Product, y: []f32, first: usize, last: usize) void {
    switch (p.w.encoding) {
        inline 1, 8 => |encoding| switch (p.rows) {
            inline 1...direct_rows => |R| {
                var j = first;
                while (j < last) : (j += 4) {
                    if (j + 4 <= last) directTile(encoding, R, 4, p, y, j) else for (j..last) |q| directTile(encoding, R, 1, p, y, q);
                }
            },
            else => unreachable, // `product` sends at most `direct_rows`.
        },
        else => unreachable, // And only these two encodings.
    }
}

/// `tile` of all R rows of x against Q encoded rows of w from `j`: the same
/// terms in the same lanes and order.
inline fn directTile(comptime encoding: u32, comptime R: usize, comptime Q: usize, p: Product, y: []f32, j: usize) void {
    const columns = p.w.columns;
    const stride = p.w.bytes.len / p.w.rows;
    const per_block = if (encoding == 8) 32 else lanes;
    const block_bytes = if (encoding == 8) 34 else 2 * lanes;
    var acc: [R][Q]V = @splat(@splat(@splat(0)));
    for (0..columns / per_block) |b| {
        var blocks: [Q]*const [block_bytes]u8 = undefined;
        inline for (0..Q) |q| blocks[q] = p.w.bytes[(j + q) * stride + b * block_bytes ..][0..block_bytes];
        inline for (0..per_block / lanes) |part| {
            var xs: [R]V = undefined;
            inline for (0..R) |r| xs[r] = load(p.x, r * columns + b * per_block + part * lanes);
            inline for (0..Q) |q| {
                const wv: V = if (encoding == 8) wide: {
                    const scale: f32 = @as(f16, @bitCast(std.mem.readInt(u16, blocks[q][0..2], .little)));
                    const codes: @Vector(lanes, i8) = @bitCast(blocks[q][2 + part * lanes ..][0..lanes].*);
                    break :wide @as(V, @splat(scale)) * @as(V, @floatFromInt(codes));
                } else @floatCast(@as(@Vector(lanes, f16), @bitCast(blocks[q].*)));
                inline for (0..R) |r| acc[r][q] += xs[r] * wv;
            }
        }
    }
    inline for (0..R) |r| inline for (0..Q) |q| {
        const sum = @reduce(.Add, acc[r][q]);
        y[r * p.w.rows + j + q] = if (p.bias) |b| sum + b[j + q] else sum;
    };
}

fn productColumns(p: Product, y: []f32, first: usize, last: usize, failure: *?quant.Error) void {
    const w = p.w;
    const stride = w.bytes.len / w.rows;
    var decoded: [4 * max_decoded_columns]f32 = undefined;
    const m: Matmul = .{ .rows = p.rows, .inner = w.columns, .outputs = w.rows, .x = p.x, .w = &decoded, .bias = p.bias };
    var j = first;
    while (j < last) : (j += 4) {
        const n = @min(4, last - j);
        for (0..n) |q| quant.row(w.encoding, w.bytes[(j + q) * stride ..][0..stride], decoded[q * w.columns ..][0..w.columns]) catch |err| {
            failure.* = err;
            return;
        };
        var i: usize = 0;
        while (i < p.rows) : (i += 4) {
            if (n == 4 and i + 4 <= p.rows) {
                tile(4, 4, m, y, i, j, j);
            } else for (i..@min(i + 4, p.rows)) |r| for (j..j + n) |q| tile(1, 1, m, y, r, q, j);
        }
    }
}

/// An R×Q block of outputs at (i, j): R rows of x against Q rows of w,
/// whose first row is output `held`'s.
inline fn tile(comptime R: usize, comptime Q: usize, m: Matmul, y: []f32, i: usize, j: usize, held: usize) void {
    var acc: [R][Q]V = @splat(@splat(@splat(0)));
    var c: usize = 0;
    while (c + lanes <= m.inner) : (c += lanes) {
        var xs: [R]V = undefined;
        inline for (0..R) |r| xs[r] = load(m.x, (i + r) * m.inner + c);
        inline for (0..Q) |q| {
            const wv = load(m.w, (j - held + q) * m.inner + c);
            inline for (0..R) |r| acc[r][q] += xs[r] * wv;
        }
    }
    inline for (0..R) |r| inline for (0..Q) |q| {
        var sum = @reduce(.Add, acc[r][q]);
        for (c..m.inner) |k| sum += m.x[(i + r) * m.inner + k] * m.w[(j - held + q) * m.inner + k];
        if (m.bias) |b| sum += b[j + q];
        y[(i + r) * m.outputs + j + q] = sum;
    };
}

/// LayerNorm of one row: (x − mean) / sqrt(var + eps) · weight (+ bias), the
/// biased variance, statistics in F64. `out` may alias `x`.
pub fn layerNorm(x: []const f32, weight: []const f32, bias: ?[]const f32, eps: f32, out: []f32) Error!void {
    if (x.len == 0 or weight.len != x.len or out.len != x.len) return error.InvalidShape;
    if (bias) |b| if (b.len != x.len) return error.InvalidShape;
    var sum: f64 = 0;
    for (x) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(x.len));
    var squares: f64 = 0;
    for (x) |v| squares += (v - mean) * (v - mean);
    const inv = 1.0 / @sqrt(squares / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, weight, out, 0..) |v, w, *o, k| {
        const normalized: f32 = @floatCast((v - mean) * inv);
        o.* = normalized * w + if (bias) |b| b[k] else 0;
    }
}

pub const Attention = struct {
    tokens: usize,
    heads: usize,
    head_dim: usize,
    /// Query i sees key j when |i − j| ≤ window; null sees every key.
    window: ?usize = null,
    scale: f32,
    /// Row `t` of q, k, and v starts at `t · stride`: [heads][head_dim] each,
    /// so they may be three column ranges of one fused projection.
    stride: usize,
    /// Grouped-query attention: k and v carry `kv_heads` heads, query head h
    /// reading kv head `h / (heads / kv_heads)`, their row `t` at
    /// `t · kv_stride`. Zero means `heads` and `stride`.
    kv_heads: usize = 0,
    kv_stride: usize = 0,
    q: []const f32,
    k: []const f32,
    v: []const f32,
};

/// out[t] = [heads][head_dim] of softmax(scale · q·k) v over the visible keys;
/// out rows are `heads · head_dim` apart. Heads split across tasks; `scratch`
/// needs `heads · tokens` values.
pub fn attention(io: std.Io, a: Attention, out: []f32, scratch: []f32) Error!void {
    const width = a.heads * a.head_dim;
    if (a.tokens == 0 or a.heads == 0 or a.head_dim == 0 or a.head_dim % lanes != 0 or a.stride < width or
        out.len != a.tokens * width or scratch.len < a.heads * a.tokens) return error.InvalidShape;
    const kv_heads = if (a.kv_heads == 0) a.heads else a.kv_heads;
    const kv_stride = if (a.kv_stride == 0) a.stride else a.kv_stride;
    if (a.heads % kv_heads != 0 or kv_stride < kv_heads * a.head_dim) return error.InvalidShape;
    const span = (a.tokens - 1) * a.stride + width;
    const kv_span = (a.tokens - 1) * kv_stride + kv_heads * a.head_dim;
    if (a.q.len < span or a.k.len < kv_span or a.v.len < kv_span) return error.InvalidShape;
    const tasks = taskCount(a.heads);
    var group: std.Io.Group = .init;
    for (0..tasks) |t| {
        const first = a.heads * t / tasks;
        const last = a.heads * (t + 1) / tasks;
        if (first < last) group.async(io, attentionHeads, .{ a, out, scratch, first, last });
    }
    try group.await(io);
}

fn attentionHeads(a: Attention, out: []f32, scratch: []f32, first: usize, last: usize) void {
    const width = a.heads * a.head_dim;
    const group = a.heads / (if (a.kv_heads == 0) a.heads else a.kv_heads);
    const kv_stride = if (a.kv_stride == 0) a.stride else a.kv_stride;
    for (first..last) |h| {
        const kv = h / group * a.head_dim;
        const scores = scratch[h * a.tokens ..][0..a.tokens];
        for (0..a.tokens) |i| {
            const lo = if (a.window) |w| i -| w else 0;
            const hi = if (a.window) |w| @min(a.tokens, i + w + 1) else a.tokens;
            const q = a.q[i * a.stride + h * a.head_dim ..][0..a.head_dim];
            var max: f32 = -std.math.inf(f32);
            for (lo..hi) |j| {
                const k = a.k[j * kv_stride + kv ..][0..a.head_dim];
                var acc: V = @splat(0);
                var c: usize = 0;
                while (c < a.head_dim) : (c += lanes) acc += load(q, c) * load(k, c);
                scores[j] = @reduce(.Add, acc) * a.scale;
                max = @max(max, scores[j]);
            }
            var total: f32 = 0;
            for (scores[lo..hi]) |*s| {
                s.* = @exp(s.* - max);
                total += s.*;
            }
            const o = out[i * width + h * a.head_dim ..][0..a.head_dim];
            @memset(o, 0);
            for (lo..hi) |j| {
                const p = scores[j] / total;
                const v = a.v[j * kv_stride + kv ..][0..a.head_dim];
                var c: usize = 0;
                while (c < a.head_dim) : (c += lanes) o[c..][0..lanes].* = load(o, c) + @as(V, @splat(p)) * load(v, c);
            }
        }
    }
}

fn naiveMatmul(m: Matmul, y: []f32) void {
    for (0..m.rows) |i| for (0..m.outputs) |j| {
        var sum: f64 = if (m.bias) |b| b[j] else 0;
        for (0..m.inner) |c| sum += @as(f64, m.x[i * m.inner + c]) * m.w[j * m.inner + c];
        y[i * m.outputs + j] = @floatCast(sum);
    };
}

fn fill(values: []f32, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (values) |*v| v.* = prng.random().float(f32) * 2 - 1;
}

test "matmul matches an F64 reference on ragged shapes, with and without bias" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    for ([_][3]usize{ .{ 1, 1, 1 }, .{ 5, 19, 7 }, .{ 8, 64, 12 }, .{ 13, 70, 33 } }) |shape| {
        const rows, const inner, const outputs = shape;
        const x = try gpa.alloc(f32, rows * inner);
        defer gpa.free(x);
        const w = try gpa.alloc(f32, outputs * inner);
        defer gpa.free(w);
        const b = try gpa.alloc(f32, outputs);
        defer gpa.free(b);
        const got = try gpa.alloc(f32, rows * outputs);
        defer gpa.free(got);
        const want = try gpa.alloc(f32, rows * outputs);
        defer gpa.free(want);
        fill(x, 1);
        fill(w, 2);
        fill(b, 3);
        for ([_]?[]const f32{ null, b }) |bias| {
            const m: Matmul = .{ .rows = rows, .inner = inner, .outputs = outputs, .x = x, .w = w, .bias = bias };
            try matmul(io, m, got);
            naiveMatmul(m, want);
            for (got, want) |g, e| try std.testing.expectApproxEqAbs(e, g, 1e-5);
        }
    }
    var y: [2]f32 = undefined;
    try std.testing.expectError(error.InvalidShape, matmul(io, .{ .rows = 1, .inner = 2, .outputs = 2, .x = &.{ 1, 2 }, .w = &.{ 1, 2, 3 } }, &y));
}

test "a product in any encoding is the matmul of the decoded weights, bit for bit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const columns = 64;
    const outputs = 23;
    var prng = std.Random.DefaultPrng.init(11);
    // F32, F16, Q8_0 and BF16, 64 columns a row.
    for ([_]struct { encoding: u32, stride: usize }{ .{ .encoding = 0, .stride = 256 }, .{ .encoding = 1, .stride = 128 }, .{ .encoding = 8, .stride = 68 }, .{ .encoding = 30, .stride = 128 } }) |case| {
        const storage = try gpa.alloc(u8, outputs * case.stride + 1);
        defer gpa.free(storage);
        // One byte off alignment, so F32 takes the decoding path too.
        const bytes = storage[1..];
        const decoded = try gpa.alloc(f32, outputs * columns);
        defer gpa.free(decoded);
        for (0..outputs) |r| {
            const row = bytes[r * case.stride ..][0..case.stride];
            switch (case.encoding) {
                0 => for (0..columns) |c| std.mem.writeInt(u32, row[c * 4 ..][0..4], @bitCast(prng.random().float(f32) - 0.5), .little),
                1 => for (0..columns) |c| std.mem.writeInt(u16, row[c * 2 ..][0..2], @bitCast(@as(f16, @floatCast(prng.random().float(f32) - 0.5))), .little),
                8 => {
                    prng.random().bytes(row);
                    for (0..2) |k| std.mem.writeInt(u16, row[k * 34 ..][0..2], @bitCast(@as(f16, 0.0125)), .little);
                },
                else => for (0..columns) |c| std.mem.writeInt(u16, row[c * 2 ..][0..2], @intCast(@as(u32, @bitCast(prng.random().float(f32) - 0.5)) >> 16), .little),
            }
            try quant.row(case.encoding, row, decoded[r * columns ..][0..columns]);
        }
        const w: Matrix = .{ .encoding = case.encoding, .rows = outputs, .columns = columns, .bytes = bytes };
        for ([_]usize{ 1, 2, 3, 4, 7 }) |rows| {
            const x = try gpa.alloc(f32, rows * columns);
            defer gpa.free(x);
            fill(x, rows);
            var bias: [outputs]f32 = undefined;
            fill(&bias, 5);
            const want = try gpa.alloc(f32, rows * outputs);
            defer gpa.free(want);
            const got = try gpa.alloc(f32, rows * outputs);
            defer gpa.free(got);
            try matmul(io, .{ .rows = rows, .inner = columns, .outputs = outputs, .x = x, .w = decoded, .bias = &bias }, want);
            try product(io, .{ .rows = rows, .x = x, .w = w, .bias = &bias }, got);
            try std.testing.expectEqualSlices(f32, want, got);
        }
    }
    var y: [2]f32 = undefined;
    const bytes: [8]u8 = @splat(0);
    const two: Matrix = .{ .encoding = 1, .rows = 2, .columns = 2, .bytes = &bytes };
    try std.testing.expectError(error.InvalidShape, product(io, .{ .rows = 1, .x = &.{1}, .w = two }, &y));
    var short = two;
    short.bytes = bytes[0..6];
    try std.testing.expectError(error.InvalidByteLength, product(io, .{ .rows = 1, .x = &.{ 1, 2 }, .w = short }, &y));
    short = two;
    short.encoding = 999;
    try std.testing.expectError(error.UnsupportedTensorEncoding, product(io, .{ .rows = 1, .x = &.{ 1, 2 }, .w = short }, &y));
}

test "layer norm with and without bias, in place" {
    var x = [_]f32{ 1, 2, 3, 6 };
    try layerNorm(&x, &.{ 1, 1, 2, 1 }, &.{ 0, 0, 0, 1 }, 0, &x);
    // mean 3, variance 3.5
    const s: f32 = @sqrt(3.5);
    const want = [_]f32{ -2 / s, -1 / s, 0, 3 / s + 1 };
    for (x, want) |g, e| try std.testing.expectApproxEqAbs(e, g, 1e-6);
    var y: [4]f32 = undefined;
    try layerNorm(&.{ 2, 2, 2, 2 }, &.{ 1, 1, 1, 1 }, null, 1e-5, &y);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 0, 0 }, &y);
}

test "windowed attention equals the single-query reference over each window" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const reference = @import("attention.zig");
    const tokens = 11;
    const heads = 2;
    const dim = 16;
    const width = heads * dim;
    const stride = 3 * width;
    const qkv = try gpa.alloc(f32, tokens * stride);
    defer gpa.free(qkv);
    fill(qkv, 4);
    var keys: [tokens * width]f32 = undefined;
    var values: [tokens * width]f32 = undefined;
    for (0..tokens) |t| {
        @memcpy(keys[t * width ..][0..width], qkv[t * stride + width ..][0..width]);
        @memcpy(values[t * width ..][0..width], qkv[t * stride + 2 * width ..][0..width]);
    }
    var out: [tokens * width]f32 = undefined;
    var scratch: [heads * tokens]f32 = undefined;
    var f64_scratch: [tokens]f64 = undefined;
    for ([_]?usize{ null, 0, 3 }) |window| {
        try attention(io, .{ .tokens = tokens, .heads = heads, .head_dim = dim, .window = window, .scale = 0.25, .stride = stride, .q = qkv, .k = qkv[width..], .v = qkv[2 * width ..] }, &out, &scratch);
        for (0..tokens) |i| {
            const lo: usize = if (window) |w| i -| w else 0;
            const hi: usize = if (window) |w| @min(tokens, i + w + 1) else tokens;
            var want: [width]f32 = undefined;
            try reference.apply(.{
                .query_heads = heads,
                .kv_heads = heads,
                .key_width = dim,
                .value_width = dim,
                .tokens = hi - lo,
                .visible_tokens = hi - lo,
                .scale = 0.25,
                .queries = qkv[i * stride ..][0..width],
                .keys = keys[lo * width .. hi * width],
                .values = values[lo * width .. hi * width],
            }, &want, &f64_scratch);
            for (out[i * width ..][0..width], want) |g, e| try std.testing.expectApproxEqAbs(e, g, 1e-5);
        }
    }
}

test "grouped-query attention equals the reference, with keys and values in their own rows" {
    const io = std.testing.io;
    const reference = @import("attention.zig");
    const tokens = 9;
    const heads = 4;
    const dim = 16;
    const width = heads * dim;
    var q: [tokens * width]f32 = undefined;
    fill(&q, 7);
    var out: [tokens * width]f32 = undefined;
    var scratch: [heads * tokens]f32 = undefined;
    var f64_scratch: [tokens]f64 = undefined;
    for ([_]usize{ 2, 1 }) |kv_heads| {
        const kv_width = kv_heads * dim;
        var k: [tokens * 2 * dim]f32 = undefined;
        var v: [tokens * 2 * dim]f32 = undefined;
        fill(k[0 .. tokens * kv_width], 8);
        fill(v[0 .. tokens * kv_width], 9);
        for ([_]?usize{ null, 2 }) |window| {
            try attention(io, .{ .tokens = tokens, .heads = heads, .head_dim = dim, .window = window, .scale = 1, .stride = width, .kv_heads = kv_heads, .kv_stride = kv_width, .q = &q, .k = k[0 .. tokens * kv_width], .v = v[0 .. tokens * kv_width] }, &out, &scratch);
            for (0..tokens) |i| {
                const lo: usize = if (window) |w| i -| w else 0;
                const hi: usize = if (window) |w| @min(tokens, i + w + 1) else tokens;
                var want: [width]f32 = undefined;
                try reference.apply(.{
                    .query_heads = heads,
                    .kv_heads = kv_heads,
                    .key_width = dim,
                    .value_width = dim,
                    .tokens = hi - lo,
                    .visible_tokens = hi - lo,
                    .scale = 1,
                    .queries = q[i * width ..][0..width],
                    .keys = k[lo * kv_width .. hi * kv_width],
                    .values = v[lo * kv_width .. hi * kv_width],
                }, &want, &f64_scratch);
                for (out[i * width ..][0..width], want) |g, e| try std.testing.expectApproxEqAbs(e, g, 1e-5);
            }
        }
    }
    // A kv head count that does not divide the query heads is refused.
    try std.testing.expectError(error.InvalidShape, attention(io, .{ .tokens = tokens, .heads = heads, .head_dim = dim, .scale = 1, .stride = width, .kv_heads = 3, .kv_stride = 3 * dim, .q = &q, .k = &q, .v = &q }, &out, &scratch));
}
