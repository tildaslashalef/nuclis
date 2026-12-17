//! The engram: a hashed n-gram embedding read once per token and injected
//! into a multi-stream residual (`hyper.zig`). `rows` hashes the token and
//! the two before it into one table row per head in exact integer
//! arithmetic; `gather` decodes those rows; `block` gates the gathered
//! value against each stream and runs a causal depthwise conv with
//! dilation over its own history. The equations, the segment reset after
//! the end-of-text token, and the history that does not reset are in
//! docs/models/qwen4.md § Forward pass.
const std = @import("std");
const cpu = @import("root.zig");
const hyper = @import("hyper.zig");
const vector = @import("vector.zig");
const quant = @import("../../core/quant/decode.zig");

pub const Error = hyper.Error || error{InvalidRow};

/// Heads per n-gram order; bigrams take heads 0–7 and trigrams 8–15.
pub const heads_per_ngram = 8;
pub const heads = 2 * heads_per_ngram;
/// Conv taps and their spacing: the taps read the current row and the rows
/// 3, 6, and 9 back.
pub const conv_taps = 4;
pub const conv_dilation = 3;
/// History rows the conv keeps per channel.
pub const history_rows = (conv_taps - 1) * conv_dilation;

/// The hash's constants, from the file's metadata.
pub const Hash = struct {
    multipliers: [3]u64,
    offsets: [heads]u64,
    sizes: [heads]u64,
    /// The token a segment ends after and the stand-in for a missing one.
    eos: u32,
};

/// The previous two tokens of the current segment, newest first; null where
/// the segment has none. Stored in a session as `token + 1`, 0 for null.
pub const History = [2]?u32;

/// The 16 table rows of `token` after `history`. A missing token hashes as
/// `hash.eos`. Every product fits in 64 bits for the pinned multipliers
/// (each below 2^45, token ids below 2^18); wrapping keeps it total anyway.
pub fn rows(hash: Hash, token: u32, history: History) [heads]u64 {
    const t = [3]u64{ token, history[0] orelse hash.eos, history[1] orelse hash.eos };
    const bigram = (t[0] *% hash.multipliers[0]) ^ (t[1] *% hash.multipliers[1]);
    const trigram = bigram ^ (t[2] *% hash.multipliers[2]);
    var out: [heads]u64 = undefined;
    for (&out, 0..) |*r, h| {
        const mix = if (h < heads_per_ngram) bigram else trigram;
        r.* = hash.offsets[h] + mix % hash.sizes[h];
    }
    return out;
}

/// The history after `token`: a segment ends after `hash.eos`, so the next
/// token starts with none.
pub fn advance(hash: Hash, history: History, token: u32) History {
    if (token == hash.eos) return .{ null, null };
    return .{ token, history[0] };
}

/// Decodes table row `rows[h]` into `out[h·width..]`, `width` = the table's
/// columns. A row past the table is `InvalidRow`.
pub fn gather(table: cpu.Matrix, row_ids: [heads]u64, out: []f32) Error!void {
    const width = table.columns;
    if (out.len != heads * width or table.rows == 0 or table.bytes.len % table.rows != 0) return error.InvalidShape;
    const row_bytes = table.bytes.len / table.rows;
    for (row_ids, 0..) |r, h| {
        if (r >= table.rows) return error.InvalidRow;
        const start: usize = @intCast(r); // checked: below `table.rows`, a usize
        try quant.row(table.encoding, table.bytes[start * row_bytes ..][0..row_bytes], out[h * width ..][0..width]);
    }
}

/// The block's weights, borrowed. `key` maps the gathered embedding to one
/// key per stream (`streams · width` rows), `value` to one shared value
/// (`width` rows); the norms are `streams · width` long, applied per stream;
/// `conv` is `[channel][tap]`, oldest tap first, over `streams · width`
/// channels.
pub const Block = struct {
    key: cpu.Matrix,
    value: cpu.Matrix,
    norm_key: []const f32,
    norm_query: []const f32,
    norm_conv: []const f32,
    conv: []const f32,
    streams: usize,
};

/// F32 scratch `block` needs at residual width `residual`.
pub fn scratchLen(b: Block, residual: usize) usize {
    return 4 * residual + b.value.rows + cpu.matvecScratch(b.key.columns);
}

/// What one `block` computed, for module checks; each optional slice
/// receives its stage when given.
pub const Stages = struct {
    value: ?[]f32 = null,
    gate: ?[]f32 = null,
    gated_value: ?[]f32 = null,
    conv_out: ?[]f32 = null,
};

/// residual += G + silu(conv(norm_conv(G))), G[c] = g_c · V, where
/// g_c = σ(sign(s) √max(|s|, 1e-6)), s = norm_query(H)[c] · norm_key(K)[c] / √width.
/// `embedding` is the gathered rows (`key.columns` values); `history` is
/// `history_rows` rows per channel, `[channel][row]` oldest first, and
/// gets this row appended on success. On error residual and history are
/// unchanged.
pub fn block(io: std.Io, b: Block, embedding: []const f32, residual: []f32, history: []f32, epsilon: f32, scratch: []f32, stages: Stages) Error!void {
    const streams = b.streams;
    const n = residual.len;
    if (streams == 0 or n % streams != 0) return error.InvalidShape;
    const width = n / streams;
    if (b.key.columns != embedding.len or b.value.columns != embedding.len or b.key.rows != n or b.value.rows != width) return error.InvalidShape;
    if (b.norm_key.len != n or b.norm_query.len != n or b.norm_conv.len != n or b.conv.len != n * conv_taps) return error.InvalidShape;
    if (history.len != n * history_rows) return error.InvalidShape;
    if (scratch.len < scratchLen(b, n)) return error.ScratchTooSmall;
    if (stages.value) |out| if (out.len != width) return error.InvalidShape;
    if (stages.gate) |out| if (out.len != streams) return error.InvalidShape;
    if (stages.gated_value) |out| if (out.len != n) return error.InvalidShape;
    if (stages.conv_out) |out| if (out.len != n) return error.InvalidShape;
    const key = scratch[0..n];
    const query = scratch[n..][0..n];
    const gated = scratch[2 * n ..][0..n];
    const conv_in = scratch[3 * n ..][0..n];
    const value = scratch[4 * n ..][0..width];
    const decode = scratch[4 * n + width ..];
    try cpu.matvec(io, b.key, embedding, key, decode);
    try hyper.groupedNorm(key, key, b.norm_key, streams, epsilon);
    try cpu.matvec(io, b.value, embedding, value, decode);
    try hyper.groupedNorm(residual, query, b.norm_query, streams, epsilon);
    const scale = 1 / @sqrt(@as(f64, @floatFromInt(width)));
    var gates: [hyper.max_streams]f32 = undefined;
    if (streams > hyper.max_streams) return error.InvalidShape;
    for (0..streams) |c| {
        var dot: f64 = 0;
        for (query[c * width ..][0..width], key[c * width ..][0..width]) |q, k| dot += @as(f64, q) * k;
        const s: f32 = @floatCast(dot * scale);
        const magnitude = @sqrt(@max(@abs(s), 1e-6));
        gates[c] = vector.sigmoid(if (s < 0) -magnitude else magnitude);
        for (gated[c * width ..][0..width], value) |*g, v| g.* = gates[c] * v;
    }
    try hyper.groupedNorm(gated, conv_in, b.norm_conv, streams, epsilon);
    // The query is spent: the conv writes into it, and history updates only
    // after every channel has read it, so a failure leaves it untouched.
    const conv_out = query;
    for (conv_out, conv_in, 0..) |*out, x, ch| {
        const w = b.conv[ch * conv_taps ..][0..conv_taps];
        const h = history[ch * history_rows ..][0..history_rows];
        var sum: f64 = @as(f64, w[conv_taps - 1]) * x;
        for (0..conv_taps - 1) |tap| sum += @as(f64, w[tap]) * h[tap * conv_dilation];
        out.* = vector.silu(@floatCast(sum));
        if (!std.math.isFinite(out.*)) return error.NonFiniteResult;
    }
    if (stages.value) |out| @memcpy(out, value);
    if (stages.gate) |out| @memcpy(out, gates[0..streams]);
    if (stages.gated_value) |out| @memcpy(out, gated);
    if (stages.conv_out) |out| @memcpy(out, conv_out);
    for (conv_in, 0..) |x, ch| {
        const h = history[ch * history_rows ..][0..history_rows];
        std.mem.copyForwards(f32, h[0 .. history_rows - 1], h[1..]);
        h[history_rows - 1] = x;
    }
    for (residual, gated, conv_out) |*r, g, c| r.* += g + c;
}

test "hashes are exact 64-bit products folded per head" {
    var hash: Hash = .{ .multipliers = .{ 3, 5, 7 }, .offsets = undefined, .sizes = undefined, .eos = 9 };
    for (&hash.offsets, &hash.sizes, 0..) |*o, *s, h| {
        s.* = 11 + h;
        o.* = 100 * h;
    }
    const r = rows(hash, 2, .{ 4, null });
    // Bigram (2·3) ^ (4·5) = 6 ^ 20 = 18; trigram 18 ^ (9·7) = 18 ^ 63 = 45.
    try std.testing.expectEqual(@as(u64, 0 + 18 % 11), r[0]);
    try std.testing.expectEqual(@as(u64, 700 + 18 % 18), r[7]);
    try std.testing.expectEqual(@as(u64, 800 + 45 % 19), r[8]);
    try std.testing.expectEqual(@as(u64, 1500 + 45 % 26), r[15]);
}

test "a segment ends after the end-of-text token, which still hashes with its own" {
    const hash: Hash = .{ .multipliers = .{ 1, 1, 1 }, .offsets = @splat(0), .sizes = @splat(1 << 40), .eos = 9 };
    var history: History = .{ null, null };
    history = advance(hash, history, 5);
    history = advance(hash, history, 6);
    try std.testing.expectEqual(History{ 6, 5 }, history);
    // The end token sees its segment: 9 ^ 6, then ^ 5.
    const at_end = rows(hash, 9, history);
    try std.testing.expectEqual(@as(u64, 9 ^ 6), at_end[0]);
    try std.testing.expectEqual(@as(u64, 9 ^ 6 ^ 5), at_end[8]);
    history = advance(hash, history, 9);
    try std.testing.expectEqual(History{ null, null }, history);
    const after = rows(hash, 7, history);
    try std.testing.expectEqual(@as(u64, 7 ^ 9 ^ 9), after[8]);
}

test "gather decodes each head's row and rejects rows past the table" {
    var table: [4 * 2]f32 = .{ 0, 1, 10, 11, 20, 21, 30, 31 };
    const m: cpu.Matrix = .{ .encoding = 0, .rows = 4, .columns = 2, .bytes = std.mem.sliceAsBytes(&table) };
    var ids: [heads]u64 = @splat(0);
    ids[1] = 3;
    ids[15] = 2;
    var out: [heads * 2]f32 = undefined;
    try gather(m, ids, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0, 1, 30, 31 }, out[0..4]);
    try std.testing.expectEqualSlices(f32, &.{ 20, 21 }, out[30..32]);
    ids[4] = 4;
    try std.testing.expectError(error.InvalidRow, gather(m, ids, &out));
}

test "the conv reads its taps three rows apart and its history shifts in the input" {
    // One stream of width 1, embedding of 1: key 1·e, value 1·e; unit norms.
    const one = [_]f32{1};
    const m: cpu.Matrix = .{ .encoding = 0, .rows = 1, .columns = 1, .bytes = std.mem.sliceAsBytes(&one) };
    const conv = [_]f32{ 1000, 100, 10, 1 };
    const b: Block = .{ .key = m, .value = m, .norm_key = &one, .norm_query = &one, .norm_conv = &one, .conv = &conv, .streams = 1 };
    var history: [history_rows]f32 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var residual = [_]f32{2};
    var scratch: [64]f32 = undefined;
    var conv_out: [1]f32 = undefined;
    var gate: [1]f32 = undefined;
    try block(std.testing.io, b, &.{0.5}, &residual, &history, 1e-6, &scratch, .{ .conv_out = &conv_out, .gate = &gate });
    // q = rms(2)·1 ≈ 1, k = rms(0.5) ≈ 1, s = 1 → g = σ(1); norm_conv(g·0.5) ≈ 1.
    const g = vector.sigmoid(1);
    try std.testing.expectApproxEqAbs(g, gate[0], 1e-5);
    const conv_in: f32 = 1;
    const expected_conv = 1000 * 1 + 100 * 4 + 10 * 7 + conv_in;
    try std.testing.expectApproxEqRel(vector.silu(expected_conv), conv_out[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1), history[history_rows - 1], 1e-5);
    try std.testing.expectEqual(@as(f32, 2), history[0]);
    try std.testing.expectApproxEqRel(2 + g * 0.5 + vector.silu(expected_conv), residual[0], 1e-5);
}
