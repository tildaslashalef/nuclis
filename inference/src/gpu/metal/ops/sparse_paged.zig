//! Host-side Metal encoders for isolated MFlashKV paged sparse attention
//! (`kernels/sparse_paged.metal`). Aliased on `Backend` in `root.zig`.
const std = @import("std");
const root = @import("../root.zig");
const attention_ops = @import("attention.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const Kernel = root.Kernel;
const Precision = root.Precision;

fn fits(buffer: Buffer, rows: usize, stride: usize, width: usize, elem: usize) bool {
    return rows == 0 or (buffer.len >= ((rows - 1) * stride + width) * elem and buffer.offset % elem == 0);
}

fn elemBytes(precision: Precision) error{InvalidShape}!usize {
    return switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => error.InvalidShape,
    };
}

fn u32Exact(v: usize) error{InvalidShape}!u32 {
    return std.math.cast(u32, v) orelse error.InvalidShape;
}

fn mulChecked(a: usize, b: usize) error{InvalidShape}!usize {
    return std.math.mul(usize, a, b) catch error.InvalidShape;
}

pub const SparseBlendParams = extern struct { count: u32, alpha: f32 };
/// Blends two F32 query vectors: `dst[i] = alpha * a[i] + (1 - alpha) * b[i]`.
pub fn sparseBlendQuery(self: *Backend, a: Buffer, b: Buffer, dst: Buffer, count: usize, alpha: f32) !void {
    if (count == 0 or !std.math.isFinite(alpha)) return error.InvalidShape;
    const bytes = try mulChecked(count, 4);
    if (a.len < bytes or b.len < bytes or dst.len < bytes) return error.InvalidShape;
    if (a.offset % 4 != 0 or b.offset % 4 != 0 or dst.offset % 4 != 0) return error.InvalidShape;
    const p: SparseBlendParams = .{ .count = try u32Exact(count), .alpha = alpha };
    try self.dispatch(.sparse_blend_query, &.{ a, b, dst }, p, try u32Exact(@divCeil(count, 256)), 256, .{});
}

pub const SparseScoresCachedParams = extern struct {
    heads: u32,
    width: u32,
    rows: u32,
    blocks: u32,
    q_stride: u32,
    k_stride: u32,
    out_stride: u32,
    scale: f32,
    bonus: f32,
    resident_only: u32,
};

/// Scores `rows` index queries against `blocks` block keys with residency
/// lookup in `slot_table[0..blocks]`:
/// - `resident_only == false`: adds `bonus` to resident blocks (L-3 prefetch).
/// - `resident_only == true`: masks non-resident blocks to `-inf` (L reselect).
pub fn sparseScoresCached(
    self: *Backend,
    queries: Buffer,
    keys: Buffer,
    out: Buffer,
    slot_table: Buffer,
    heads: usize,
    width: usize,
    rows: usize,
    blocks: usize,
    q_stride: usize,
    k_stride: usize,
    out_stride: usize,
    scale: f32,
    bonus: f32,
    resident_only: bool,
    precision: Precision,
) !void {
    const elem = try elemBytes(precision);
    if (heads == 0 or 32 % heads != 0 or width == 0 or width % 8 != 0 or rows == 0 or blocks == 0) return error.InvalidShape;
    if (q_stride < try mulChecked(heads, width) or k_stride < width or out_stride < blocks) return error.InvalidShape;
    if (!std.math.isFinite(scale) or !std.math.isFinite(bonus)) return error.InvalidShape;
    if (!fits(queries, rows, q_stride, heads * width, 4) or !fits(keys, blocks, k_stride, width, elem) or !fits(out, rows, out_stride, blocks, 4)) return error.InvalidShape;
    if (slot_table.len < try mulChecked(blocks, 4) or slot_table.offset % 4 != 0) return error.InvalidShape;
    if (try mulChecked(rows, out_stride) > std.math.maxInt(u32)) return error.InvalidShape;
    const kernel: Kernel = switch (precision) {
        .f32 => .sparse_scores_cached,
        .f16 => .sparse_scores_cached_h,
        .fp8_e4m3 => .sparse_scores_cached_fp8,
        .q8_0 => unreachable,
    };
    const p: SparseScoresCachedParams = .{
        .heads = try u32Exact(heads),
        .width = try u32Exact(width),
        .rows = try u32Exact(rows),
        .blocks = try u32Exact(blocks),
        .q_stride = try u32Exact(q_stride),
        .k_stride = try u32Exact(k_stride),
        .out_stride = try u32Exact(out_stride),
        .scale = scale,
        .bonus = bonus,
        .resident_only = if (resident_only) 1 else 0,
    };
    try self.dispatch2(kernel, &.{ queries, keys, out, slot_table }, p, try u32Exact(@divCeil(blocks, 32)), try u32Exact(@divCeil(try mulChecked(rows, heads), 32)), 128);
}

pub const PagedTailPromoteParams = extern struct {
    tail_rows: u32,
    kv_width: u32,
    ratio: u32,
    block_id: u32,
    page_elems: u32,
};

/// Copies `tail_rows` already-packed rows from `tail_page` into
/// `pool_pages[slot_table[block_id]]` before completing a partial block.
pub fn pagedTailPromote(
    self: *Backend,
    tail_page: Buffer,
    pool_pages: Buffer,
    slot_table: Buffer,
    tail_rows: usize,
    kv_width: usize,
    ratio: usize,
    block_id: usize,
    precision: Precision,
) !void {
    const elem = try elemBytes(precision);
    if (tail_rows == 0 or tail_rows >= ratio or kv_width == 0 or ratio == 0) return error.InvalidShape;
    const page_elems = try mulChecked(try mulChecked(2, ratio), kv_width);
    const page_bytes = try mulChecked(page_elems, elem);
    const needed_blocks = std.math.add(usize, block_id, 1) catch return error.InvalidShape;
    if (tail_page.offset % elem != 0 or pool_pages.offset % elem != 0 or slot_table.offset % 4 != 0) return error.InvalidShape;
    if (tail_page.len < page_bytes or pool_pages.len < page_bytes or slot_table.len < try mulChecked(needed_blocks, 4)) return error.InvalidShape;
    const kernel: Kernel = switch (precision) {
        .f32 => .paged_tail_promote,
        .f16 => .paged_tail_promote_h,
        .fp8_e4m3 => .paged_tail_promote_fp8,
        .q8_0 => unreachable,
    };
    const n = try mulChecked(tail_rows, kv_width);
    const p: PagedTailPromoteParams = .{
        .tail_rows = try u32Exact(tail_rows),
        .kv_width = try u32Exact(kv_width),
        .ratio = try u32Exact(ratio),
        .block_id = try u32Exact(block_id),
        .page_elems = try u32Exact(page_elems),
    };
    try self.dispatch(kernel, &.{ tail_page, pool_pages, slot_table }, p, try u32Exact(@divCeil(n, 256)), 256, .{});
}

pub const PagedKvWriteParams = extern struct {
    position: u32,
    count: u32,
    kv_width: u32,
    ratio: u32,
    complete_after: u32,
    page_elems: u32,
};

/// Packs `count` F32 K/V rows (`position .. position + count`) into completed
/// pool slots (via `slot_table[b]` for `b < complete_after`) and `tail_page`
/// (for the trailing incomplete block).
pub fn pagedKvWrite(
    self: *Backend,
    k_src: Buffer,
    v_src: Buffer,
    pool_pages: Buffer,
    tail_page: Buffer,
    slot_table: Buffer,
    position: usize,
    count: usize,
    kv_width: usize,
    ratio: usize,
    precision: Precision,
) !void {
    const elem = try elemBytes(precision);
    if (count == 0 or kv_width == 0 or ratio == 0) return error.InvalidShape;
    const page_elems = try mulChecked(try mulChecked(2, ratio), kv_width);
    const page_bytes = try mulChecked(page_elems, elem);
    const end_pos = std.math.add(usize, position, count) catch return error.InvalidShape;
    const complete_after = end_pos / ratio;
    const kv_bytes = try mulChecked(try mulChecked(count, kv_width), 4);
    if (k_src.offset % 4 != 0 or v_src.offset % 4 != 0 or slot_table.offset % 4 != 0) return error.InvalidShape;
    if (pool_pages.offset % elem != 0 or tail_page.offset % elem != 0) return error.InvalidShape;
    if (k_src.len < kv_bytes or v_src.len < kv_bytes) return error.InvalidShape;
    if (tail_page.len < page_bytes or (complete_after > 0 and slot_table.len < try mulChecked(complete_after, 4))) return error.InvalidShape;
    if (complete_after > 0 and pool_pages.len < page_bytes) return error.InvalidShape;
    const kernel: Kernel = switch (precision) {
        .f32 => .paged_kv_write,
        .f16 => .paged_kv_write_h,
        .fp8_e4m3 => .paged_kv_write_fp8,
        .q8_0 => unreachable,
    };
    const p: PagedKvWriteParams = .{
        .position = try u32Exact(position),
        .count = try u32Exact(count),
        .kv_width = try u32Exact(kv_width),
        .ratio = try u32Exact(ratio),
        .complete_after = try u32Exact(complete_after),
        .page_elems = try u32Exact(page_elems),
    };
    try self.dispatch(kernel, &.{ k_src, v_src, pool_pages, tail_page, slot_table }, p, try u32Exact(count), 256, .{});
}

pub const AttentionPagedShape = struct {
    query_heads: usize,
    kv_heads: usize,
    head_size: usize,
    position: usize,
    count: usize,
    q_stride: usize,
    out_stride: usize,
    scale: f32,
    block_size: usize,
    budget: usize,
    complete_total: usize,
    precision: Precision,
};

pub const AttentionPagedParams = extern struct {
    query_heads: u32,
    kv_heads: u32,
    head_size: u32,
    visible: u32,
    splits: u32,
    scale: f32,
    rows: u32,
    q_stride: u32,
    position: u32,
    block_size: u32,
    budget: u32,
    complete_total: u32,
    page_elems: u32,
};

/// Flash-decoding attention over a paged LRU pool (`pool_pages` addressed via
/// `slot_table[block_id]`, plus `tail_page`) followed by `nu_attention_merge`.
pub fn attentionPaged(
    self: *Backend,
    pool_pages: Buffer,
    tail_page: Buffer,
    queries: Buffer,
    partials: Buffer,
    output: Buffer,
    lists: Buffer,
    slot_table: Buffer,
    s: AttentionPagedShape,
) !void {
    const elem = try elemBytes(s.precision);
    if (s.count == 0 or s.count > attention_ops.verify_max_rows) return error.InvalidShape;
    if (s.query_heads == 0 or s.kv_heads == 0 or s.query_heads % s.kv_heads != 0) return error.InvalidShape;
    if (s.head_size == 0 or s.head_size > 256 or s.block_size == 0 or s.budget == 0) return error.InvalidShape;
    const qw = try mulChecked(s.query_heads, s.head_size);
    const kw = try mulChecked(s.kv_heads, s.head_size);
    if (!std.math.isFinite(s.scale) or s.q_stride < qw or s.out_stride < qw) return error.InvalidShape;
    const page_elems = try mulChecked(try mulChecked(2, s.block_size), kw);
    const page_bytes = try mulChecked(page_elems, elem);
    if (pool_pages.offset % elem != 0 or tail_page.offset % elem != 0) return error.InvalidShape;
    if (tail_page.len < page_bytes or pool_pages.len < page_bytes) return error.InvalidShape;
    if (!fits(queries, s.count, s.q_stride, qw, 4) or !fits(output, s.count, s.out_stride, qw, 4)) return error.InvalidShape;
    if (lists.len < try mulChecked(try mulChecked(s.count, s.budget), 4) or lists.offset % 4 != 0) return error.InvalidShape;
    if (slot_table.offset % 4 != 0 or (s.complete_total > 0 and slot_table.len < try mulChecked(s.complete_total, 4))) return error.InvalidShape;
    if (partials.offset % 4 != 0) return error.InvalidShape;

    const end_pos = std.math.add(usize, s.position, s.count) catch return error.InvalidShape;
    if (end_pos / s.block_size > s.complete_total) return error.InvalidShape;
    var visible: usize = 0;
    for (0..s.count) |r| {
        const n = s.position + r + 1;
        const comp = n / s.block_size;
        const seen = @min(comp, s.budget) * s.block_size + (n - comp * s.block_size);
        visible = @max(visible, seen);
    }
    const g = s.query_heads / s.kv_heads;
    const use_256 = (s.head_size == 256 and g <= 8);
    const splits = chooseSplits(visible, s.kv_heads, use_256);
    const partial_bytes = try mulChecked(try mulChecked(try mulChecked(s.count, s.query_heads), splits), try mulChecked(2 + s.head_size, 4));
    if (partials.len < partial_bytes) return error.InvalidShape;

    const p: AttentionPagedParams = .{
        .query_heads = try u32Exact(s.query_heads),
        .kv_heads = try u32Exact(s.kv_heads),
        .head_size = try u32Exact(s.head_size),
        .visible = try u32Exact(visible),
        .splits = try u32Exact(splits),
        .scale = s.scale,
        .rows = try u32Exact(s.count),
        .q_stride = try u32Exact(s.q_stride),
        .position = try u32Exact(s.position),
        .block_size = try u32Exact(s.block_size),
        .budget = try u32Exact(s.budget),
        .complete_total = try u32Exact(s.complete_total),
        .page_elems = try u32Exact(page_elems),
    };
    const bytes: u64 = @as(u64, s.count) * @as(u64, visible) * @as(u64, elem) * 2 * @as(u64, kw);
    if (use_256) {
        const hg_count = @divCeil(g, 2);
        const rl_count: usize = if (hg_count * 2 * 32 <= 256) 2 else 1;
        const threads = try u32Exact(hg_count * rl_count * 32);
        const groups = try u32Exact(try mulChecked(try mulChecked(s.count, splits), s.kv_heads));
        const kernel: Kernel = switch (s.precision) {
            .f32 => .attention_paged_256,
            .f16 => .attention_paged_256_h,
            .fp8_e4m3 => .attention_paged_256_fp8,
            .q8_0 => unreachable,
        };
        try self.dispatch(kernel, &.{ pool_pages, tail_page, queries, partials, lists, slot_table }, p, groups, threads, .{ .bytes = bytes });
    } else {
        const head_groups = @divCeil(g, 8);
        const groups = try u32Exact(try mulChecked(try mulChecked(try mulChecked(s.count, splits), head_groups), s.kv_heads));
        const kernel: Kernel = switch (s.precision) {
            .f32 => .attention_paged,
            .f16 => .attention_paged_h,
            .fp8_e4m3 => .attention_paged_fp8,
            .q8_0 => unreachable,
        };
        try self.dispatch(kernel, &.{ pool_pages, tail_page, queries, partials, lists, slot_table }, p, groups, 128, .{ .bytes = bytes });
    }

    // Reuse `nu_attention_merge` unchanged (reads query_heads, value_width,
    // splits, rows, out_stride from `AttentionDecodeParams`).
    const mp: attention_ops.AttentionDecodeParams = .{
        .query_heads = p.query_heads,
        .kv_heads = p.kv_heads,
        .key_width = p.head_size,
        .value_width = p.head_size,
        .visible = p.visible,
        .splits = p.splits,
        .scale = s.scale,
        .rows = p.rows,
        .q_stride = p.q_stride,
        .out_stride = try u32Exact(s.out_stride),
        .window = 0,
        .bias_extent = 0,
        .rows_per_tg = 1,
        .rel_stride = 0,
        .q_clip = 0,
        .rel_clip = 0,
        .position = p.position,
        .log_floor = 0,
        .log_alpha = 0,
        .index_block = p.block_size,
        .index_budget = p.budget,
    };
    const merge_threads: u32 = if (s.head_size <= 128) 128 else 256;
    try self.dispatch(.attention_merge, &.{ partials, output }, mp, try u32Exact(try mulChecked(s.count, s.query_heads)), merge_threads, .{});
}

fn chooseSplits(visible: usize, kv_heads: usize, high_occ: bool) usize {
    const max_splits = attention_ops.decode_splits_max;
    if (visible < 128) return 1;
    const target_groups: usize = if (high_occ) 64 else 32;
    const by_heads = @divCeil(target_groups, @max(kv_heads, 1));
    const by_rows = @divCeil(visible, 64);
    return @max(1, @min(max_splits, @min(by_heads, by_rows)));
}

pub const PagedBlockMinMaxParams = extern struct {
    start_block: u32,
    block_count: u32,
    kv_width: u32,
    ratio: u32,
    page_elems: u32,
};

/// Summarizes `[K_min, K_max]` per completed block `[start_block .. start_block + block_count)`
/// from `pool_pages[slot_table[b]]` into `block_keys`.
pub fn pagedBlockMinMax(
    self: *Backend,
    pool_pages: Buffer,
    block_keys: Buffer,
    slot_table: Buffer,
    start_block: usize,
    block_count: usize,
    kv_width: usize,
    ratio: usize,
    precision: Precision,
) !void {
    if (block_count == 0) return;
    const elem = try elemBytes(precision);
    if (kv_width == 0 or ratio == 0) return error.InvalidShape;
    const end_block = std.math.add(usize, start_block, block_count) catch return error.InvalidShape;
    const page_elems = try mulChecked(try mulChecked(2, ratio), kv_width);
    const page_bytes = try mulChecked(page_elems, elem);
    const key_bytes = try mulChecked(try mulChecked(2, kv_width), elem);
    if (pool_pages.offset % elem != 0 or block_keys.offset % elem != 0 or slot_table.offset % 4 != 0) return error.InvalidShape;
    if (pool_pages.len < page_bytes or block_keys.len < try mulChecked(end_block, key_bytes) or slot_table.len < try mulChecked(end_block, 4)) return error.InvalidShape;
    const kernel: Kernel = switch (precision) {
        .f32 => .paged_block_minmax,
        .f16 => .paged_block_minmax_h,
        .fp8_e4m3 => .paged_block_minmax_fp8,
        .q8_0 => unreachable,
    };
    const p: PagedBlockMinMaxParams = .{
        .start_block = try u32Exact(start_block),
        .block_count = try u32Exact(block_count),
        .kv_width = try u32Exact(kv_width),
        .ratio = try u32Exact(ratio),
        .page_elems = try u32Exact(page_elems),
    };
    try self.dispatch(kernel, &.{ pool_pages, block_keys, slot_table }, p, try u32Exact(block_count), 256, .{});
}

pub const InklingBlockScoresParams = extern struct {
    heads: u32,
    kv_heads: u32,
    head_size: u32,
    rows: u32,
    blocks: u32,
    position: u32,
    ratio: u32,
    pinned_initial: u32,
    pinned_recent: u32,
    q_stride: u32,
    sink_stride: u32,
    out_stride: u32,
    scale: f32,
    bonus: f32,
    resident_only: u32,
};

pub const InklingBlockScoresShape = struct {
    heads: usize,
    kv_heads: usize,
    head_size: usize,
    rows: usize,
    blocks: usize,
    position: usize,
    ratio: usize,
    pinned_initial: usize,
    pinned_recent: usize,
    q_stride: usize,
    sink_stride: usize,
    out_stride: usize,
    scale: f32,
    bonus: f32,
    resident_only: bool,
    precision: Precision,
};

/// Scores `rows` Inkling 2 queries against `blocks` `[K_min, K_max]` summaries
/// with residency lookup in `slot_table` and pinned initial/recent blocks.
pub fn inklingBlockScoresCached(
    self: *Backend,
    queries: Buffer,
    sinks: Buffer,
    block_keys: Buffer,
    out: Buffer,
    slot_table: Buffer,
    s: InklingBlockScoresShape,
) !void {
    const elem = try elemBytes(s.precision);
    if (s.head_size != 128 or s.heads == 0 or s.kv_heads == 0 or s.heads % s.kv_heads != 0 or s.rows == 0 or s.blocks == 0 or s.ratio == 0) return error.InvalidShape;
    const kv_width = try mulChecked(s.kv_heads, s.head_size);
    if (kv_width > 1024) return error.InvalidShape;
    const qw = try mulChecked(s.heads, s.head_size);
    if (s.q_stride < qw or s.sink_stride < s.heads or s.out_stride < s.blocks) return error.InvalidShape;
    if (!std.math.isFinite(s.scale) or !std.math.isFinite(s.bonus)) return error.InvalidShape;
    if (!fits(queries, s.rows, s.q_stride, qw, 4) or !fits(sinks, s.rows, s.sink_stride, s.heads, 4) or !fits(out, s.rows, s.out_stride, s.blocks, 4)) return error.InvalidShape;
    const key_bytes = try mulChecked(try mulChecked(2, kv_width), elem);
    if (block_keys.offset % elem != 0 or block_keys.len < try mulChecked(s.blocks, key_bytes)) return error.InvalidShape;
    if (slot_table.offset % 4 != 0 or slot_table.len < try mulChecked(s.blocks, 4)) return error.InvalidShape;
    const p: InklingBlockScoresParams = .{
        .heads = try u32Exact(s.heads),
        .kv_heads = try u32Exact(s.kv_heads),
        .head_size = try u32Exact(s.head_size),
        .rows = try u32Exact(s.rows),
        .blocks = try u32Exact(s.blocks),
        .position = try u32Exact(s.position),
        .ratio = try u32Exact(s.ratio),
        .pinned_initial = try u32Exact(s.pinned_initial),
        .pinned_recent = try u32Exact(s.pinned_recent),
        .q_stride = try u32Exact(s.q_stride),
        .sink_stride = try u32Exact(s.sink_stride),
        .out_stride = try u32Exact(s.out_stride),
        .scale = s.scale,
        .bonus = s.bonus,
        .resident_only = if (s.resident_only) 1 else 0,
    };
    if (s.rows <= 4) {
        const kernel: Kernel = switch (s.precision) {
            .f32 => .inkling_block_scores_1,
            .f16 => .inkling_block_scores_1_h,
            .fp8_e4m3 => .inkling_block_scores_1_fp8,
            .q8_0 => unreachable,
        };
        try self.dispatch2(kernel, &.{ queries, sinks, block_keys, out, slot_table }, p, try u32Exact(@divCeil(s.blocks, 4)), try u32Exact(s.rows), 128);
    } else {
        const kernel: Kernel = switch (s.precision) {
            .f32 => .inkling_block_scores_tile,
            .f16 => .inkling_block_scores_tile_h,
            .fp8_e4m3 => .inkling_block_scores_tile_fp8,
            .q8_0 => unreachable,
        };
        try self.dispatch2(kernel, &.{ queries, sinks, block_keys, out, slot_table }, p, try u32Exact(s.blocks), try u32Exact(@divCeil(s.rows, 32)), 128);
    }
}

pub const AttentionPagedRelShape = struct {
    query_heads: usize,
    kv_heads: usize,
    head_size: usize,
    position: usize,
    count: usize,
    q_base_off: usize,
    q_stride: usize,
    rel_base_off: usize,
    rel_stride: usize,
    rel_extent: usize,
    out_stride: usize,
    scale: f32,
    block_size: usize,
    budget: usize,
    complete_total: usize,
    precision: Precision,
    sinks: ?Buffer = null,
    gate: ?Buffer = null,
};

pub const AttentionPagedRelParams = extern struct {
    query_heads: u32,
    kv_heads: u32,
    head_size: u32,
    visible: u32,
    splits: u32,
    scale: f32,
    rows: u32,
    q_base_off: u32,
    q_stride: u32,
    rel_base_off: u32,
    rel_stride: u32,
    rel_extent: u32,
    position: u32,
    block_size: u32,
    budget: u32,
    complete_total: u32,
    page_elems: u32,
};

/// Flash-decoding paged attention with Inkling 2 fused relative-position bias,
/// attention sinks, and optional output sigmoid gate (`head_size == 128`, `g <= 4`).
pub fn attentionPagedRel(
    self: *Backend,
    pool_pages: Buffer,
    tail_page: Buffer,
    qgrs: Buffer,
    partials: Buffer,
    output: Buffer,
    lists: Buffer,
    slot_table: Buffer,
    rel_weights: Buffer,
    s: AttentionPagedRelShape,
) !void {
    const elem = try elemBytes(s.precision);
    if (s.count == 0 or s.count > attention_ops.verify_max_rows) return error.InvalidShape;
    if (s.head_size != 128 or s.query_heads == 0 or s.kv_heads == 0 or s.query_heads % s.kv_heads != 0) return error.InvalidShape;
    const g = s.query_heads / s.kv_heads;
    if (g > 4 or s.block_size == 0 or s.budget == 0 or s.rel_extent == 0) return error.InvalidShape;
    const qw = try mulChecked(s.query_heads, s.head_size);
    const kw = try mulChecked(s.kv_heads, s.head_size);
    const rw = try mulChecked(s.query_heads, 16);
    if (!std.math.isFinite(s.scale) or s.q_stride < qw or s.rel_stride < rw or s.out_stride < qw) return error.InvalidShape;
    if (s.gate != null and s.sinks == null) return error.InvalidShape;
    const page_elems = try mulChecked(try mulChecked(2, s.block_size), kw);
    const page_bytes = try mulChecked(page_elems, elem);
    if (pool_pages.offset % elem != 0 or tail_page.offset % elem != 0 or qgrs.offset % 4 != 0 or rel_weights.offset % 16 != 0) return error.InvalidShape;
    if (tail_page.len < page_bytes or pool_pages.len < page_bytes) return error.InvalidShape;
    const q_rows_floats = std.math.add(usize, try mulChecked(s.count - 1, s.q_stride), qw) catch return error.InvalidShape;
    const q_end_floats = std.math.add(usize, s.q_base_off, q_rows_floats) catch return error.InvalidShape;
    const rel_rows_floats = std.math.add(usize, try mulChecked(s.count - 1, s.rel_stride), rw) catch return error.InvalidShape;
    const rel_end_floats = std.math.add(usize, s.rel_base_off, rel_rows_floats) catch return error.InvalidShape;
    if (qgrs.len < try mulChecked(@max(q_end_floats, rel_end_floats), 4)) return error.InvalidShape;
    if (!fits(output, s.count, s.out_stride, qw, 4)) return error.InvalidShape;
    if (rel_weights.len < try mulChecked(try mulChecked(s.rel_extent, 16), 4)) return error.InvalidShape;
    if (lists.len < try mulChecked(try mulChecked(s.count, s.budget), 4) or lists.offset % 4 != 0) return error.InvalidShape;
    if (slot_table.offset % 4 != 0 or (s.complete_total > 0 and slot_table.len < try mulChecked(s.complete_total, 4))) return error.InvalidShape;
    if (partials.offset % 4 != 0) return error.InvalidShape;
    if (s.sinks) |sk| if (sk.offset % 4 != 0 or sk.len < try mulChecked(try mulChecked(s.count, s.query_heads), 4)) return error.InvalidShape;
    if (s.gate) |gt| if (!fits(gt, s.count, s.out_stride, qw, 4)) return error.InvalidShape;

    const end_pos = std.math.add(usize, s.position, s.count) catch return error.InvalidShape;
    if (end_pos / s.block_size > s.complete_total) return error.InvalidShape;
    var visible: usize = 0;
    for (0..s.count) |r| {
        const n = s.position + r + 1;
        const comp = n / s.block_size;
        const seen = @min(comp, s.budget) * s.block_size + (n - comp * s.block_size);
        visible = @max(visible, seen);
    }
    const splits = chooseSplits(visible, s.kv_heads, true);
    const partial_bytes = try mulChecked(try mulChecked(try mulChecked(s.count, s.query_heads), splits), try mulChecked(2 + s.head_size, 4));
    if (partials.len < partial_bytes) return error.InvalidShape;

    const p: AttentionPagedRelParams = .{
        .query_heads = try u32Exact(s.query_heads),
        .kv_heads = try u32Exact(s.kv_heads),
        .head_size = try u32Exact(s.head_size),
        .visible = try u32Exact(visible),
        .splits = try u32Exact(splits),
        .scale = s.scale,
        .rows = try u32Exact(s.count),
        .q_base_off = try u32Exact(s.q_base_off),
        .q_stride = try u32Exact(s.q_stride),
        .rel_base_off = try u32Exact(s.rel_base_off),
        .rel_stride = try u32Exact(s.rel_stride),
        .rel_extent = try u32Exact(s.rel_extent),
        .position = try u32Exact(s.position),
        .block_size = try u32Exact(s.block_size),
        .budget = try u32Exact(s.budget),
        .complete_total = try u32Exact(s.complete_total),
        .page_elems = try u32Exact(page_elems),
    };
    const bytes: u64 = @as(u64, s.count) * @as(u64, visible) * @as(u64, elem) * 2 * @as(u64, kw);
    const groups = try u32Exact(try mulChecked(try mulChecked(s.count, splits), s.kv_heads));
    const kernel: Kernel = switch (s.precision) {
        .f32 => .attention_paged_rel,
        .f16 => .attention_paged_rel_h,
        .fp8_e4m3 => .attention_paged_rel_fp8,
        .q8_0 => unreachable,
    };
    try self.dispatch(kernel, &.{ pool_pages, tail_page, qgrs, partials, lists, slot_table, rel_weights }, p, groups, 128, .{ .bytes = bytes });

    const mp: attention_ops.AttentionDecodeParams = .{
        .query_heads = p.query_heads,
        .kv_heads = p.kv_heads,
        .key_width = p.head_size,
        .value_width = p.head_size,
        .visible = p.visible,
        .splits = p.splits,
        .scale = s.scale,
        .rows = p.rows,
        .q_stride = p.q_stride,
        .out_stride = try u32Exact(s.out_stride),
        .window = 0,
        .bias_extent = 0,
        .rows_per_tg = 1,
        .rel_stride = 0,
        .q_clip = 0,
        .rel_clip = 0,
        .position = p.position,
        .log_floor = 0,
        .log_alpha = 0,
        .index_block = p.block_size,
        .index_budget = p.budget,
    };
    const merge_groups = try u32Exact(try mulChecked(s.count, s.query_heads));
    if (s.sinks) |sk| {
        if (s.gate) |gt|
            try self.dispatch(.attention_merge_sink_gate, &.{ partials, output, sk, gt }, mp, merge_groups, 128, .{})
        else
            try self.dispatch(.attention_merge_sink, &.{ partials, output, sk }, mp, merge_groups, 128, .{});
    } else {
        try self.dispatch(.attention_merge, &.{ partials, output }, mp, merge_groups, 128, .{});
    }
}
