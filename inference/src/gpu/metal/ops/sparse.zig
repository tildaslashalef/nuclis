//! Index-selected sparse attention's pieces: the host side of
//! `kernels/sparse.metal`. Methods of `Backend`, which `root.zig` aliases so
//! callers write `backend.sparseSelect(…)`. The references are `cpu.sparse`
//! and Qwen4's CPU `blockKey`; attention over the chosen rows is
//! `attentionVerify` with an `index` and `attentionChunkMaterialized` with a
//! `mask` (docs/engine/metal-attention.md § Index-selected attention).
const std = @import("std");
const root = @import("../root.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const Kernel = root.Kernel;

/// The widest index key `sparseBlockKeys` takes: its threadgroup stage.
pub const max_key_width = 1024;

fn fits(buffer: Buffer, rows: usize, stride: usize, width: usize, elem: usize) bool {
    return rows == 0 or (buffer.len >= ((rows - 1) * stride + width) * elem and buffer.offset % elem == 0);
}

pub const SparseKeysParams = extern struct { width: u32, ratio: u32, first: u32, raw_stride: u32, out_stride: u32, dims: u32, eps: f32 };
/// Block keys `first .. first + count`: block b's `ratio` raw rows (`raw`
/// holds `[row][raw_stride]` from row 0) pooled by their mean, RMS-normalized
/// and scaled by `weight`, then the leading `dims` channels rotated
/// split-half at row `b · ratio` (`table` as `ropeTable`), into `out`
/// (`[block][out_stride]` from block 0). The ranges read and written must
/// not overlap.
pub fn sparseBlockKeys(self: *Backend, raw: Buffer, weight: Buffer, table: Buffer, out: Buffer, width: usize, ratio: usize, first: usize, count: usize, raw_stride: usize, out_stride: usize, dims: usize, eps: f32) !void {
    if (count == 0 or width == 0 or width > max_key_width or ratio == 0 or raw_stride < width or out_stride < width or dims == 0 or dims % 2 != 0 or dims > width or !(eps > 0)) return error.InvalidShape;
    const end = first + count;
    if (end * ratio > std.math.maxInt(u32)) return error.InvalidShape;
    if (!fits(raw, end * ratio, raw_stride, width, 4) or !fits(out, end, out_stride, width, 4) or weight.len < width * 4) return error.InvalidShape;
    if (table.len < ((end - 1) * ratio + 1) * (dims / 2) * 8) return error.InvalidShape;
    const read_from = first * ratio * raw_stride * 4;
    const read = raw.slice(read_from, ((end * ratio - 1) * raw_stride + width) * 4 - read_from);
    const written = out.slice(first * out_stride * 4, ((count - 1) * out_stride + width) * 4);
    if (Buffer.overlaps(written, written.len, read, read.len)) return error.InvalidShape;
    const p: SparseKeysParams = .{ .width = @intCast(width), .ratio = @intCast(ratio), .first = @intCast(first), .raw_stride = @intCast(raw_stride), .out_stride = @intCast(out_stride), .dims = @intCast(dims), .eps = eps };
    try self.dispatch(.sparse_block_keys, &.{ raw, weight, table, out }, p, @intCast(count), 32, .{});
}

pub const SparseScoresParams = extern struct { heads: u32, width: u32, rows: u32, blocks: u32, q_stride: u32, k_stride: u32, out_stride: u32, scale: f32 };
/// `cpu.sparse.scores` for `rows` query rows (`queries` `[row][q_stride]`,
/// head h at h · width) against `blocks` keys (`[block][k_stride]`), into
/// `out` (`[row][out_stride]`), in F32: `heads` divides 32, `width` is a
/// multiple of 8.
pub fn sparseScores(self: *Backend, queries: Buffer, keys: Buffer, out: Buffer, heads: usize, width: usize, rows: usize, blocks: usize, q_stride: usize, k_stride: usize, out_stride: usize, scale: f32) !void {
    if (heads == 0 or 32 % heads != 0 or width == 0 or width % 8 != 0 or rows == 0 or blocks == 0) return error.InvalidShape;
    if (q_stride < heads * width or k_stride < width or out_stride < blocks or !std.math.isFinite(scale)) return error.InvalidShape;
    if (!fits(queries, rows, q_stride, heads * width, 4) or !fits(keys, blocks, k_stride, width, 4) or !fits(out, rows, out_stride, blocks, 4)) return error.InvalidShape;
    if (rows * out_stride > std.math.maxInt(u32)) return error.InvalidShape;
    const p: SparseScoresParams = .{ .heads = @intCast(heads), .width = @intCast(width), .rows = @intCast(rows), .blocks = @intCast(blocks), .q_stride = @intCast(q_stride), .k_stride = @intCast(k_stride), .out_stride = @intCast(out_stride), .scale = scale };
    try self.dispatch2(.sparse_scores, &.{ queries, keys, out }, p, @intCast(@divCeil(blocks, 32)), @intCast(@divCeil(rows * heads, 32)), 128);
}

/// Complete blocks a query row at cache position `row` scores.
pub fn completeBlocks(row: usize, ratio: usize) usize {
    return (row + 1) / ratio;
}

pub const SparseSelectParams = extern struct { position: u32, ratio: u32, budget: u32, score_stride: u32, list_stride: u32 };
/// `cpu.sparse.select` per query row: row r (cache position `position +
/// r`) keeps the `budget` best of its `completeBlocks` scores in
/// `scores[r]`, ascending, an equal score to the lower block, into
/// `lists[r]`; while they fit the budget its list is every block in order.
/// A NaN score ranks lowest where the CPU refuses it.
pub fn sparseSelect(self: *Backend, scores: Buffer, lists: Buffer, position: usize, rows: usize, ratio: usize, budget: usize, score_stride: usize, list_stride: usize) !void {
    if (rows == 0 or ratio == 0 or budget == 0 or list_stride < budget) return error.InvalidShape;
    const blocks = completeBlocks(position + rows - 1, ratio);
    if (score_stride < blocks or position + rows > std.math.maxInt(u32)) return error.InvalidShape;
    if (!fits(scores, rows, score_stride, blocks, 4) or !fits(lists, rows, list_stride, budget, 4)) return error.InvalidShape;
    const p: SparseSelectParams = .{ .position = @intCast(position), .ratio = @intCast(ratio), .budget = @intCast(budget), .score_stride = @intCast(score_stride), .list_stride = @intCast(list_stride) };
    // The kernel's scans hold one entry per SIMD group, 32 at most, and its
    // histogram one bin per thread of the first 256.
    const max = self.pipelineStats(@backingInt(Kernel.sparse_select)).max_threads;
    const threads = @min(1024, max / 32 * 32);
    if (threads < 256) return error.InvalidShape;
    try self.dispatch(.sparse_select, &.{ scores, lists }, p, @intCast(rows), threads, .{});
}

/// Words of one row's block mask over `capacity` cache rows.
pub fn sparseMaskWords(capacity: usize, ratio: usize) usize {
    return @divCeil(@divCeil(capacity, ratio), 32);
}
pub const SparseMaskParams = extern struct { position: u32, ratio: u32, budget: u32, list_stride: u32, words: u32 };
/// Each row's visible blocks as bits (`mask` `[row][words]`) for the
/// materialized body's `mask`: every block up to the row's own while its
/// complete blocks fit the budget, else its listed blocks and the partial
/// block holding its key.
pub fn sparseMask(self: *Backend, lists: Buffer, mask: Buffer, position: usize, rows: usize, ratio: usize, budget: usize, list_stride: usize, words: usize) !void {
    if (rows == 0 or ratio == 0 or budget == 0 or list_stride < budget or words < sparseMaskWords(position + rows, ratio)) return error.InvalidShape;
    if (position + rows > std.math.maxInt(u32) or !fits(lists, rows, list_stride, budget, 4) or !fits(mask, rows, words, words, 4)) return error.InvalidShape;
    const p: SparseMaskParams = .{ .position = @intCast(position), .ratio = @intCast(ratio), .budget = @intCast(budget), .list_stride = @intCast(list_stride), .words = @intCast(words) };
    try self.dispatch(.sparse_mask, &.{ lists, mask }, p, @intCast(rows), 256, .{});
}
