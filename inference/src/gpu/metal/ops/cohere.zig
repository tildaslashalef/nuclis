//! Cohere Transcribe's kernels: the host side of `kernels/cohere.metal`.
//! Methods of `Backend`, which `root.zig` aliases so callers write
//! `backend.cohereResidual(…)`. Each checks its buffers against the shape.
const std = @import("std");
const root = @import("../root.zig");
const cpu = @import("../../../cpu/root.zig");
const quant = @import("../../../core/quant/decode.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const perElement = Backend.perElement;

/// `buffer` holds `floats` values at a float4 boundary.
fn fits(buffer: Buffer, floats: usize) bool {
    return buffer.offset % 16 == 0 and buffer.len >= floats * 4;
}
fn rowShape(width: usize, rows: usize) bool {
    return width > 0 and width % 4 == 0 and rows > 0 and rows <= std.math.maxInt(u32) / width;
}

pub const CohereRowsParams = extern struct { width: u32, rows: u32, factor: f32 };
/// `x[r][i] = silu(x[r][i] + bias[i])` over `rows` packed rows of `width`.
pub fn cohereBiasSilu(self: *Backend, x: Buffer, bias: Buffer, width: usize, rows: usize) !void {
    if (!rowShape(width, rows) or !fits(x, width * rows) or !fits(bias, width)) return error.InvalidShape;
    try self.dispatch(.cohere_bias_silu, &.{ x, bias }, CohereRowsParams{ .width = @intCast(width), .rows = @intCast(rows), .factor = 1 }, perElement(width * rows / 4), 256, .{});
}
pub const CohereFlattenParams = extern struct { rows: u32, bins: u32, channels: u32 };
/// The subsampling's last activation and its channel-major flattening:
/// `out[t][c · bins + f] = silu(x[t · bins + f][c] + bias[c])`.
pub fn cohereFlatten(self: *Backend, x: Buffer, bias: Buffer, output: Buffer, rows: usize, bins: usize, channels: usize) !void {
    if (bins == 0 or channels == 0 or !rowShape(bins * channels, rows)) return error.InvalidShape;
    const count = rows * bins * channels;
    if (!fits(x, count) or !fits(output, count) or !fits(bias, channels) or Buffer.overlaps(x, count * 4, output, count * 4)) return error.InvalidShape;
    try self.dispatch(.cohere_flatten, &.{ x, bias, output }, CohereFlattenParams{ .rows = @intCast(rows), .bins = @intCast(bins), .channels = @intCast(channels) }, perElement(count), 256, .{});
}
/// The SwiGLU with biases: `gate[r][i] = silu(gate[r][i] + gate_bias[i]) ·
/// (up[r][i] + up_bias[i])`.
pub fn cohereGateUp(self: *Backend, gate: Buffer, up: Buffer, gate_bias: Buffer, up_bias: Buffer, width: usize, rows: usize) !void {
    if (!rowShape(width, rows) or !fits(gate, width * rows) or !fits(up, width * rows) or !fits(gate_bias, width) or !fits(up_bias, width)) return error.InvalidShape;
    try self.dispatch(.cohere_gate_up, &.{ gate, up, gate_bias, up_bias }, CohereRowsParams{ .width = @intCast(width), .rows = @intCast(rows), .factor = 1 }, perElement(width * rows / 4), 256, .{});
}
/// `x[r][i] += factor · (y[r][i] + bias[i])`: a block part's residual.
pub fn cohereResidual(self: *Backend, x: Buffer, y: Buffer, bias: Buffer, width: usize, rows: usize, factor: f32) !void {
    if (!rowShape(width, rows) or !std.math.isFinite(factor) or !fits(x, width * rows) or !fits(y, width * rows) or !fits(bias, width)) return error.InvalidShape;
    try self.dispatch(.cohere_residual, &.{ x, y, bias }, CohereRowsParams{ .width = @intCast(width), .rows = @intCast(rows), .factor = factor }, perElement(width * rows / 4), 256, .{});
}
pub const CohereConvParams = extern struct { width: u32, rows: u32, taps: u32 };
/// The convolution module between its two products, `wide` the first one's
/// rows of `2 · width`: bias and GLU, the centred depthwise convolution of
/// `taps` (odd) taps, BatchNorm, SiLU. `weight` (`[taps][width]`) and
/// `bias` hold BatchNorm folded in (`cohere_metal.foldNorm`).
pub fn cohereConv(self: *Backend, wide: Buffer, wide_bias: Buffer, weight: Buffer, bias: Buffer, output: Buffer, width: usize, rows: usize, taps: usize) !void {
    if (!rowShape(width, rows) or taps % 2 == 0 or !fits(wide, 2 * width * rows) or !fits(wide_bias, 2 * width) or !fits(weight, taps * width) or !fits(bias, width) or !fits(output, width * rows)) return error.InvalidShape;
    if (Buffer.overlaps(output, width * rows * 4, wide, 2 * width * rows * 4)) return error.InvalidShape;
    try self.dispatch(.cohere_conv, &.{ wide, wide_bias, weight, bias, output }, CohereConvParams{ .width = @intCast(width), .rows = @intCast(rows), .taps = @intCast(taps) }, perElement(width * rows / 4), 256, .{});
}
pub const CohereHeadsParams = extern struct { heads: u32, width: u32, stride: u32, eps: f32 };
/// Per row and head of `q` and `k` (`heads` ≤ 8 of `width`, rows `stride`
/// apart): the RMS norm times the head's weight, then the split-half
/// rotation at the row's index by `table` (`ropeTable`), in place.
pub fn cohereHeads(self: *Backend, q: Buffer, k: Buffer, q_weight: Buffer, k_weight: Buffer, table: Buffer, rows: usize, heads: usize, width: usize, stride: usize, eps: f32) !void {
    if (rows == 0 or heads == 0 or heads > 8 or width == 0 or width % 8 != 0 or width > 256 or stride < heads * width or stride % 4 != 0 or !(eps > 0)) return error.InvalidShape;
    const count = (rows - 1) * stride + heads * width;
    if (!fits(q, count) or !fits(k, count) or !fits(q_weight, width) or !fits(k_weight, width) or !fits(table, rows * width)) return error.InvalidShape;
    if (Buffer.overlaps(q, count * 4, k, count * 4)) return error.InvalidShape;
    try self.dispatch(.cohere_heads, &.{ q, k, q_weight, k_weight, table }, CohereHeadsParams{ .heads = @intCast(heads), .width = @intCast(width), .stride = @intCast(stride), .eps = eps }, @intCast(rows), 256, .{});
}
/// Streams one `cohereAttend`, `cohereEmbed` or `cohereArgmax` serves.
pub const cohere_streams_max = 8;
pub const CohereAttendParams = extern struct { heads: u32, kv_heads: u32, position: u32, raw_stream: u32, cache_stream: u32, scale: f32, eps: f32, visible: [cohere_streams_max]u32 };
/// What `cohereAttend` attends with: `heads` query heads of 128 over
/// `kv_heads` key-value heads of cached rows.
pub const CohereAttend = struct {
    heads: usize,
    kv_heads: usize,
    /// Each stream's cached rows; 0 leaves the stream out, its output stale.
    visible: []const usize,
    /// Floats from one stream's row of products to the next's, and from one
    /// stream's cache to the next's.
    raw_stride: usize,
    cache_stride: usize,
    scale: f32,
    eps: f32,
    /// Self-attention's rotations (`ropeTable` over 128) and the streams'
    /// position, each one's last visible row; null in cross-attention, whose
    /// keys are normed and stored already.
    turns: ?struct { table: Buffer, position: usize } = null,
};
/// One token's attention for each stream from its products
/// (`cohere_decoder.Decoder.feed`): `raw` holds the query's, then in
/// self-attention the key's; `weights` the query norm's 128, then the key
/// norm's. Self-attention also writes each stream's key row; its value row is
/// already in `values`. `output` takes `heads · 128` packed floats a stream.
pub fn cohereAttend(self: *Backend, raw: Buffer, weights: Buffer, keys: Buffer, values: Buffer, output: Buffer, s: CohereAttend) !void {
    const own = s.turns != null;
    const streams = s.visible.len;
    if (streams == 0 or streams > cohere_streams_max or s.heads == 0 or s.kv_heads == 0 or s.heads % s.kv_heads != 0 or !(s.scale > 0) or !(s.eps > 0)) return error.InvalidShape;
    const products = (s.heads + if (own) s.kv_heads else 0) * 128;
    if (s.raw_stride % 4 != 0 or s.cache_stride % 4 != 0 or s.raw_stride < products) return error.InvalidShape;
    const spread = (streams - 1) * s.raw_stride + products;
    if (!fits(raw, spread) or !fits(weights, if (own) 256 else 128) or !fits(output, streams * s.heads * 128)) return error.InvalidShape;
    if (Buffer.overlaps(output, streams * s.heads * 512, raw, spread * 4)) return error.InvalidShape;
    var p: CohereAttendParams = .{ .heads = @intCast(s.heads), .kv_heads = @intCast(s.kv_heads), .position = 0, .raw_stream = @intCast(s.raw_stride / 4), .cache_stream = @intCast(s.cache_stride / 4), .scale = s.scale, .eps = s.eps, .visible = @splat(0) };
    var read: usize = 0;
    for (s.visible, 0..) |visible, i| {
        if (visible == 0) continue;
        const cache = visible * s.kv_heads * 128;
        if (cache > s.cache_stride or !fits(keys, i * s.cache_stride + cache) or !fits(values, i * s.cache_stride + cache)) return error.InvalidShape;
        if (s.turns) |t| if (visible != t.position + 1) return error.InvalidShape;
        p.visible[i] = @intCast(visible);
        read += 2 * cache * 4;
    }
    if (s.turns) |t| {
        if (!fits(t.table, (t.position + 1) * 128)) return error.InvalidShape;
        p.position = @intCast(t.position);
    }
    try self.dispatch(if (own) .cohere_attend_self else .cohere_attend_cross, &.{ raw, weights, if (s.turns) |t| t.table else weights, keys, values, output }, p, @intCast(streams * s.heads), 512, .{ .bytes = read });
}
/// Where each stream's ids lie: stream s's slot is `ids[slot + s · stride]`.
pub const CohereIds = struct { buffer: Buffer, slot: usize, stride: usize, streams: usize };
fn validIds(ids: CohereIds) bool {
    return ids.streams > 0 and ids.streams <= cohere_streams_max and ids.buffer.offset % 4 == 0 and (ids.streams - 1) * ids.stride + ids.slot < ids.buffer.len / 4;
}
pub const CohereEmbedParams = extern struct { columns: u32, encoding: u32, stride: u32, rows: u32, slot: u32, ids_stride: u32, streams: u32 };
/// `embed` of one packed row a stream, the row named by the stream's u32 slot
/// when the command buffer runs; an id past the table reads its last row.
pub fn cohereEmbed(self: *Backend, weights: Buffer, matrix: cpu.Matrix, ids: CohereIds, output: Buffer) !void {
    if (matrix.rows == 0 or matrix.columns == 0 or matrix.columns % 16 != 0 or matrix.bytes.len % matrix.rows != 0) return error.InvalidShape;
    const stride = matrix.bytes.len / matrix.rows;
    try quant.validateRow(matrix.encoding, stride, matrix.columns);
    if (weights.len < matrix.bytes.len or !validIds(ids) or !fits(output, ids.streams * matrix.columns)) return error.InvalidShape;
    const p: CohereEmbedParams = .{ .columns = @intCast(matrix.columns), .encoding = matrix.encoding, .stride = @intCast(stride), .rows = @intCast(matrix.rows), .slot = @intCast(ids.slot), .ids_stride = @intCast(ids.stride), .streams = @intCast(ids.streams) };
    try self.dispatch(.cohere_embed, &.{ weights, ids.buffer, output }, p, perElement(ids.streams * matrix.columns / 16), 256, .{ .encoding = matrix.encoding, .rows = @intCast(ids.streams), .columns = @intCast(matrix.columns), .bytes = ids.streams * stride });
}
pub const CohereArgmaxParams = extern struct { count: u32, slot: u32, ids_stride: u32 };
/// `argmax` of each stream's `count` packed logits (a multiple of 4) into
/// its slot, in one dispatch.
pub fn cohereArgmax(self: *Backend, logits: Buffer, count: usize, ids: CohereIds) !void {
    if (count == 0 or count % 4 != 0 or count >= Backend.argmax_nonfinite or !validIds(ids) or !fits(logits, ids.streams * count)) return error.InvalidShape;
    const p: CohereArgmaxParams = .{ .count = @intCast(count), .slot = @intCast(ids.slot), .ids_stride = @intCast(ids.stride) };
    try self.dispatch(.cohere_argmax, &.{ logits, ids.buffer }, p, @intCast(ids.streams), 256, .{});
}
/// `matvecRows` through the four-rows-a-SIMD-group Q8_0 kernel, which a
/// decoder's narrow matrices need; other encodings take `matvecRows`. Values
/// are bit for bit those of `matvec`.
pub fn cohereRows(self: *Backend, weights: Buffer, matrix: cpu.Matrix, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, tokens: usize) !void {
    if (matrix.encoding != 8 or self.generic_only) return self.matvecRows(weights, matrix, input, in_stride, output, out_stride, tokens);
    if (matrix.rows == 0 or matrix.columns == 0 or matrix.columns % 32 != 0 or matrix.bytes.len % matrix.rows != 0) return error.InvalidShape;
    const stride = matrix.bytes.len / matrix.rows;
    try quant.validateRow(matrix.encoding, stride, matrix.columns);
    if (weights.offset % 2 != 0 or stride % 2 != 0) return self.matvecRows(weights, matrix, input, in_stride, output, out_stride, tokens);
    if (tokens < 2 or tokens > Backend.matvec_rows_max or in_stride % 4 != 0 or in_stride < matrix.columns or out_stride < matrix.rows) return error.InvalidShape;
    if (weights.len < matrix.bytes.len or !fits(input, (tokens - 1) * in_stride + matrix.columns) or output.offset % 4 != 0 or output.len < ((tokens - 1) * out_stride + matrix.rows) * 4) return error.InvalidShape;
    const p: Backend.MatvecRowsParams = .{ .columns = @intCast(matrix.columns), .encoding = matrix.encoding, .stride = @intCast(stride), .rows = @intCast(matrix.rows), .tokens = @intCast(tokens), .in_stride = @intCast(in_stride), .out_stride = @intCast(out_stride) };
    const groups = @import("matvec.zig").simdgroups_per_matvec_group;
    try self.dispatch(.cohere_rows_q8_0, &.{ weights, input, output }, p, @intCast(@divCeil(matrix.rows, 4 * groups)), 32 * groups, .{ .encoding = matrix.encoding, .rows = @intCast(matrix.rows), .columns = @intCast(matrix.columns), .bytes = matrix.bytes.len });
}
