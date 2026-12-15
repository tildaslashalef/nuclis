//! Cohere Transcribe's kernels: the host side of `kernels/cohere.metal`.
//! Methods of `Backend`, which `root.zig` aliases so callers write
//! `backend.cohereResidual(…)`. Each checks its buffers against the shape.
const std = @import("std");
const root = @import("../root.zig");
const cpu = @import("../../cpu/root.zig");
const quant = @import("../../../quant/decode.zig");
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
pub const CohereAttendParams = extern struct { heads: u32, kv_heads: u32, visible: u32, position: u32, scale: f32, eps: f32 };
/// What `cohereAttend` attends with: `heads` query heads of 128 over
/// `kv_heads` key-value heads of `visible` cached rows.
pub const CohereAttend = struct {
    heads: usize,
    kv_heads: usize,
    visible: usize,
    scale: f32,
    eps: f32,
    /// Self-attention's rotations (`ropeTable` over 128), the token's row
    /// being the last visible one; null in cross-attention, whose keys are
    /// normed and stored already.
    turns: ?Buffer = null,
};
/// One token's attention from its products (`cohere_decoder.Decoder.feed`):
/// `raw` holds the query's, then in self-attention the key's; `weights` the
/// query norm's 128, then the key norm's. Self-attention also writes the
/// token's key row; its value row is already in `values`.
pub fn cohereAttend(self: *Backend, raw: Buffer, weights: Buffer, keys: Buffer, values: Buffer, output: Buffer, s: CohereAttend) !void {
    const own = s.turns != null;
    if (s.heads == 0 or s.kv_heads == 0 or s.heads % s.kv_heads != 0 or s.visible == 0 or !(s.scale > 0) or !(s.eps > 0)) return error.InvalidShape;
    const cache = s.visible * s.kv_heads * 128;
    const products = (s.heads + if (own) s.kv_heads else 0) * 128;
    if (!fits(raw, products) or !fits(weights, if (own) 256 else 128) or !fits(keys, cache) or !fits(values, cache) or !fits(output, s.heads * 128)) return error.InvalidShape;
    if (s.turns) |t| if (!fits(t, s.visible * 128)) return error.InvalidShape;
    if (Buffer.overlaps(output, s.heads * 512, raw, products * 4)) return error.InvalidShape;
    const p: CohereAttendParams = .{ .heads = @intCast(s.heads), .kv_heads = @intCast(s.kv_heads), .visible = @intCast(s.visible), .position = @intCast(s.visible - 1), .scale = s.scale, .eps = s.eps };
    try self.dispatch(if (own) .cohere_attend_self else .cohere_attend_cross, &.{ raw, weights, s.turns orelse weights, keys, values, output }, p, @intCast(s.heads), 512, .{ .bytes = 2 * cache * 4 });
}
pub const CohereEmbedParams = extern struct { columns: u32, encoding: u32, stride: u32, rows: u32, slot: u32 };
/// `embed` with the row named by the u32 `ids[slot]` when the command buffer
/// runs; an id past the table reads its last row.
pub fn cohereEmbed(self: *Backend, weights: Buffer, matrix: cpu.Matrix, ids: Buffer, slot: usize, output: Buffer) !void {
    if (matrix.rows == 0 or matrix.columns == 0 or matrix.columns % 16 != 0 or matrix.bytes.len % matrix.rows != 0) return error.InvalidShape;
    const stride = matrix.bytes.len / matrix.rows;
    try quant.validateRow(matrix.encoding, stride, matrix.columns);
    if (weights.len < matrix.bytes.len or ids.offset % 4 != 0 or ids.len / 4 <= slot or !fits(output, matrix.columns)) return error.InvalidShape;
    const p: CohereEmbedParams = .{ .columns = @intCast(matrix.columns), .encoding = matrix.encoding, .stride = @intCast(stride), .rows = @intCast(matrix.rows), .slot = @intCast(slot) };
    try self.dispatch(.cohere_embed, &.{ weights, ids, output }, p, perElement(matrix.columns / 16), 256, .{ .encoding = matrix.encoding, .rows = 1, .columns = @intCast(matrix.columns), .bytes = stride });
}
