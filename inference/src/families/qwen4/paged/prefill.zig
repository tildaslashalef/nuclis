//! Layer-grouped prefill helpers for Qwen4 MFlashKV paged KV (`qwen4/paged/`).
//!
//! Splits Qwen4's 40 layers into 10 groups of 4 layers (3 GDN + 1 QSA). During
//! group `g`, the single active QSA layer borrows the entire `pool_storage`
//! (`paged_layers * slot_count` physical slots, e.g. 1 GiB = 1M FP8 tokens) so
//! prefill attends over in-RAM KV with zero SSD read-back and flushes completed
//! blocks sequentially to `Store` once per group. Inter-group 4-stream F32
//! residuals stay in RAM below `ram_threshold_bytes` (256 MiB = 8,192 Qwen4
//! tokens) and spill sequentially to an immediately unlinked `F_NOCACHE` file
//! past that threshold so peak RAM stays flat through 512K–1M tokens.
const std = @import("std");
const shared_residual = @import("../../../core/runtime/kv_paging_residual.zig");
const paged_gpu = @import("gpu.zig");

pub const paged_layers = paged_gpu.paged_layers;
pub const ratio = paged_gpu.ratio;
pub const budget = paged_gpu.budget;

pub const ram_threshold_bytes = shared_residual.ram_threshold_bytes;
pub const ResidualStore = shared_residual.ResidualStore;

/// Returns true when layer-grouped prefill is enabled, beneficial (multi-chunk),
/// and the entire prompt's KV blocks for one QSA layer fit inside `pool_storage`
/// with zero SSD read-back.
pub fn canUseGrouped(p: *const paged_gpu.State, start_pos: usize, tokens_len: usize, chunk: usize) bool {
    if (!p.cfg.layer_grouped_prefill) return false;
    if (tokens_len <= chunk) return false;
    const after_blocks = (start_pos + tokens_len) / ratio;
    return after_blocks <= p.totalPoolSlots();
}

/// Prepares QSA layer `qsa_idx` to borrow the full unified `pool_storage` with
/// identity slot mapping `slot_table[b] = b` for `0 ..< after_blocks`. When
/// `before_blocks > 0` (multi-turn prefill), restores prior completed blocks
/// `[0 ..< before_blocks)` from `Store` once into `pool_storage`.
pub fn prepareLayerGroup(p: *paged_gpu.State, qsa_idx: usize, before_blocks: usize, after_blocks: usize) !void {
    const l = &p.layers[qsa_idx];
    if (after_blocks > p.totalPoolSlots() or after_blocks > p.max_blocks) return error.InvalidShape;
    for (0..after_blocks) |b| {
        l.pool.slot_table[b] = @intCast(b);
    }
    if (before_blocks > 0) {
        p.fetches.clearRetainingCapacity();
        try p.fetches.ensureTotalCapacity(p.alloc, before_blocks);
        for (0..before_blocks) |b| {
            p.fetches.appendAssumeCapacity(.{ .logical_block = @intCast(b), .dst_slot = @intCast(b) });
        }
        try p.store.readBlocks(qsa_idx, p.fetches.items, p.pool_storage.host[0..p.pool_storage.len], p.page_bytes);
    }
}

/// Flushes newly completed blocks `[before_blocks ..< after_blocks)` of QSA
/// layer `qsa_idx` sequentially from `pool_storage` to `Store`, captures the
/// final prompt token's selected blocks (when `after_blocks > budget`), and
/// resets the layer's LRU table so the next group can safely borrow `pool_storage`.
pub fn finishLayerGroup(
    p: *paged_gpu.State,
    qsa_idx: usize,
    before_blocks: usize,
    after_blocks: usize,
    last_row_list: ?[]const u32,
    saved_selected: []u32,
) !bool {
    if (qsa_idx >= paged_layers or before_blocks > after_blocks or after_blocks > p.totalPoolSlots()) return error.InvalidShape;
    const l = &p.layers[qsa_idx];
    const newly_completed = after_blocks - before_blocks;
    if (newly_completed > 0) {
        const start_byte = before_blocks * p.page_bytes;
        const total_bytes = newly_completed * p.page_bytes;
        try p.store.writeBlocks(qsa_idx, @intCast(before_blocks), p.pool_storage.host[start_byte..][0..total_bytes]);
    }
    var captured = false;
    if (after_blocks > budget) {
        if (last_row_list) |list| {
            if (list.len < budget or saved_selected.len < budget) return error.InvalidShape;
            @memcpy(saved_selected[0..budget], list[0..budget]);
            captured = true;
        }
    }
    // Preserve cumulative telemetry and learned cache bonus across the per-layer LRU reset.
    const prior_stats = l.pool.stats;
    const prior_bonus = l.pool.bonus;
    l.pool.reset();
    l.pool.stats = prior_stats;
    l.pool.bonus = prior_bonus;
    l.pool.stats.prefill_blocks += newly_completed;
    return captured;
}

/// Populates every QSA layer's bounded decode LRU slice (`l.pool_buf`,
/// `slot_count` slots) from `Store` once all layer groups finish:
/// - When `after_blocks <= slot_count`: loads all `0 ..< after_blocks` (100% warm).
/// - Otherwise: loads the final prompt token's sparse selection (`saved_selected`)
///   plus trailing recent blocks up to `@min(slot_count, budget * 16)` (up to
///   32K trailing tokens/layer) so decode step 0 starts hot without cold misses.
pub fn seedDecodePools(
    p: *paged_gpu.State,
    after_blocks: usize,
    has_selected: *const [paged_layers]bool,
    saved_selected: []const u32,
) !void {
    if (after_blocks == 0) return;
    const cap = @min(after_blocks, @min(p.slot_count, budget * 16));
    for (0..paged_layers) |g| {
        const l = &p.layers[g];
        p.sub_blocks.clearRetainingCapacity();
        if (after_blocks <= p.slot_count) {
            try p.sub_blocks.ensureTotalCapacity(p.alloc, after_blocks);
            for (0..after_blocks) |b| p.sub_blocks.appendAssumeCapacity(@intCast(b));
        } else {
            p.seen_gen +%= 1;
            if (p.seen_gen == 0) {
                @memset(p.block_seen, 0);
                p.seen_gen = 1;
            }
            const gen = p.seen_gen;
            try p.sub_blocks.ensureTotalCapacity(p.alloc, cap);
            if (has_selected[g]) {
                const row_sel = saved_selected[g * budget ..][0..budget];
                for (row_sel) |b| {
                    if (b < after_blocks and p.block_seen[b] != gen and p.sub_blocks.items.len < cap) {
                        p.block_seen[b] = gen;
                        p.sub_blocks.appendAssumeCapacity(b);
                    }
                }
            }
            var b: usize = after_blocks;
            while (b > 0 and p.sub_blocks.items.len < cap) {
                b -= 1;
                if (p.block_seen[b] != gen) {
                    p.block_seen[b] = gen;
                    p.sub_blocks.appendAssumeCapacity(@intCast(b));
                }
            }
        }
        _ = try l.pool.prepareBatch(p.sub_blocks.items, &p.fetches, p.alloc, false);
        try p.store.readBlocks(g, p.fetches.items, l.pool_buf.host[0..l.pool_buf.len], p.page_bytes);
        if (has_selected[g]) {
            l.pool.touchSelected(saved_selected[g * budget ..][0..budget]);
        }
    }
}
