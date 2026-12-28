//! Layer-grouped prefill helpers for Inkling 2 paged KV (`inkling2/paged/`).
//!
//! Splits Inkling 2's 48 applications (24 in `tiny_models`) into `paged_layers`
//! groups of 6 applications (5 sliding + 1 global). During group `g`, the
//! single active global layer borrows the entire `pool_storage` (`paged_layers
//! * slot_count` physical slots, e.g. 1 GiB = 512K FP8 tokens) so prefill
//! runs with zero SSD read-back and flushes completed blocks sequentially to
//! `Store` once per group. Inter-group F32 residual planes (`embedding` floats
//! per token) reuse dead slots across loop passes and spill sequentially via
//! `ResidualStore` past `ram_threshold_bytes`.
const std = @import("std");
const model = @import("../model.zig");
const shared_residual = @import("../../../core/runtime/kv_paging_residual.zig");
const paged_gpu = @import("gpu.zig");

pub const paged_layers = paged_gpu.paged_layers;
pub const block_tokens = paged_gpu.block_tokens;
pub const budget = paged_gpu.budget;
pub const ResidualStore = shared_residual.ResidualStore;
pub const ram_threshold_bytes = shared_residual.ram_threshold_bytes;

pub const max_blocks = model.stored_blocks / model.residual_span;
pub const max_bank = model.core_blocks / model.residual_span;
/// Maximum simultaneously live inter-group `1 * E` planes (6 on full 3-loop
/// Inkling 2, 4 on 2-loop `tiny_models`).
pub const max_planes = 6;

/// Exact plane schedule for one 6-layer group `g` (`il = 6*g .. 6*g + 5`),
/// computed at comptime from Inkling 2's loop and residual-span constants.
pub const GroupPlan = struct {
    /// Number of closed `states` entries loaded on entry to the group.
    entry_closed: usize = 0,
    entry_state_planes: [max_blocks]u8 = @splat(0),
    /// Number of `bank` entries loaded on entry (`> 0` on looped core groups).
    entry_bank: usize = 0,
    entry_bank_planes: [max_bank]u8 = @splat(0),
    /// Plane loaded into `cur` on entry (unused on group 0, which embeds tokens).
    entry_cur_plane: u8 = 0,
    /// Plane index written from `states[0]` after group 0 (`null` on `g > 0`).
    save_state0_plane: ?u8 = null,
    /// Plane index written from `cur` after group `g` (`null` on last group).
    save_cur_plane: ?u8 = null,
    /// Closed block count left after the last application of the group.
    exit_closed: usize = 0,
};

/// Derives the exact inter-group plane schedule for both full (`8` groups,
/// `loops = 3`, `max_bank = 2`) and `tiny_models` (`4` groups, `loops = 2`,
/// `max_bank = 1`) by simulating Inkling 2's scalar residual/loop state machine.
pub const schedule: struct {
    groups: [paged_layers]GroupPlan,
    plane_count: usize,
} = blk: {
    var groups: [paged_layers]GroupPlan = undefined;
    var states: [max_blocks]u8 = @splat(0);
    var closed: usize = 0;
    var prelude_closed: usize = 0;
    var prelude_cur_plane: u8 = 0;
    var bank: [max_bank]u8 = @splat(0);
    var bank_len: usize = 0;
    var cur_plane: u8 = 0;
    var next_plane: u8 = 0;
    // Track the plane slot reserved for each core-pass output so pass 2+ can
    // recycle pass 0's retired bank planes instead of allocating new ones.
    var prev_pass_planes: [max_bank]u8 = @splat(0);
    var prev_pass_valid: bool = false;
    var cur_pass_planes: [max_bank]u8 = @splat(0);
    var cur_pass_idx: usize = 0;

    for (0..paged_layers) |g| {
        const il0 = g * model.attention_period;
        const ip0 = model.storedBlock(il0);
        // Handle loop pass transition at the start of core pass >= 1 (which
        // always aligns with a group boundary since `core_start % 6 == 0` and
        // `core_blocks % 6 == 0`).
        if (model.loops > 1 and ip0 == model.core_start and il0 >= model.core_start and il0 < model.core_start + model.loops * model.core_blocks) {
            const pass = (il0 - model.core_start) / model.core_blocks;
            if (pass == 0) {
                prelude_closed = closed;
                prelude_cur_plane = cur_plane;
            } else {
                const prev_bank_len = bank_len;
                const old_bank = bank;
                const bcount = closed - prelude_closed - 1;
                for (0..bcount) |bi| bank[bi] = states[prelude_closed + 1 + bi];
                bank[bcount] = cur_plane;
                bank_len = bcount + 1;
                closed = prelude_closed;
                cur_plane = prelude_cur_plane;
                if (pass >= 2) {
                    prev_pass_planes = old_bank;
                    prev_pass_valid = prev_bank_len == max_bank;
                }
                cur_pass_idx = 0;
            }
        }

        var gp: GroupPlan = .{};
        gp.entry_closed = closed;
        gp.entry_state_planes = states;
        gp.entry_bank = if (il0 >= model.core_start + model.core_blocks and il0 < model.core_start + model.loops * model.core_blocks) bank_len else 0;
        gp.entry_bank_planes = bank;
        gp.entry_cur_plane = cur_plane;

        // First application of every group has `ip0 % residual_span == 0`, so
        // it appends `cur` (or embedded `cur` on group 0) to `states[closed]`.
        if (g == 0) {
            const p0 = next_plane;
            next_plane += 1;
            gp.save_state0_plane = p0;
            states[0] = p0;
            closed = 1;
        } else {
            states[closed] = cur_plane;
            closed += 1;
        }

        gp.exit_closed = closed;
        if (g + 1 < paged_layers) {
            const in_core_pass2 = model.loops > 1 and il0 >= model.core_start + 2 * model.core_blocks and il0 < model.core_start + model.loops * model.core_blocks;
            const out_plane: u8 = if (in_core_pass2 and prev_pass_valid and cur_pass_idx < max_bank)
                prev_pass_planes[cur_pass_idx]
            else p: {
                const id = next_plane;
                next_plane += 1;
                break :p id;
            };
            if (il0 >= model.core_start and il0 < model.core_start + model.loops * model.core_blocks and cur_pass_idx < max_bank) {
                cur_pass_planes[cur_pass_idx] = out_plane;
                cur_pass_idx += 1;
            }
            gp.save_cur_plane = out_plane;
            cur_plane = out_plane;
        }
        groups[g] = gp;
    }
    std.debug.assert(next_plane <= max_planes);
    break :blk .{ .groups = groups, .plane_count = next_plane };
};

/// Returns true when layer-grouped prefill is enabled, beneficial (multi-chunk),
/// and the entire prompt's KV blocks for one global layer fit inside `pool_storage`
/// with zero SSD read-back.
pub fn canUseGrouped(p: *const paged_gpu.State, start_pos: usize, tokens_len: usize, chunk: usize) bool {
    if (!p.cfg.layer_grouped_prefill) return false;
    if (tokens_len <= chunk) return false;
    const after_blocks = (start_pos + tokens_len) / block_tokens;
    return after_blocks <= p.totalPoolSlots();
}

/// Prepares global layer `g` to borrow the unified `pool_storage` with identity
/// mapping `slot_table[b] = b` for `0 ..< after_blocks`. Restores prior blocks
/// `[0 ..< before_blocks)` from `Store` on multi-turn prefill.
pub fn prepareLayerGroup(p: *paged_gpu.State, g: usize, before_blocks: usize, after_blocks: usize) !void {
    const l = &p.layers[g];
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
        try p.store.readBlocks(g, p.fetches.items, p.pool_storage.host[0..p.pool_storage.len], p.page_bytes);
    }
}

/// Flushes newly completed blocks `[before_blocks ..< after_blocks)` of global
/// layer `g` sequentially from `pool_storage` to `Store`, captures the final
/// prompt token's selected blocks (when `after_blocks > budget`), and resets
/// `l.pool` so the next group can safely borrow `pool_storage`.
pub fn finishLayerGroup(
    p: *paged_gpu.State,
    g: usize,
    before_blocks: usize,
    after_blocks: usize,
    last_row_list: ?[]const u32,
    saved_selected: []u32,
) !bool {
    if (g >= paged_layers or before_blocks > after_blocks or after_blocks > p.totalPoolSlots()) return error.InvalidShape;
    const l = &p.layers[g];
    const newly_completed = after_blocks - before_blocks;
    if (newly_completed > 0) {
        const start_byte = before_blocks * p.page_bytes;
        const total_bytes = newly_completed * p.page_bytes;
        try p.store.writeBlocks(g, @intCast(before_blocks), p.pool_storage.host[start_byte..][0..total_bytes]);
    }
    var captured = false;
    if (after_blocks > budget) {
        if (last_row_list) |list| {
            if (list.len < budget or saved_selected.len < budget) return error.InvalidShape;
            @memcpy(saved_selected[0..budget], list[0..budget]);
            captured = true;
        }
    }
    const prior_stats = l.pool.stats;
    const prior_bonus = l.pool.bonus;
    l.pool.reset();
    l.pool.stats = prior_stats;
    l.pool.bonus = prior_bonus;
    l.pool.stats.prefill_blocks += newly_completed;
    return captured;
}

/// Populates every global layer's bounded decode LRU slice (`l.pool_buf`,
/// `slot_count` slots) from `Store` once all layer groups finish.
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

test "Inkling 2 layer-grouped prefill plane schedule stays within max_planes and matches loop structure" {
    try std.testing.expect(schedule.plane_count <= max_planes);
    try std.testing.expectEqual(@as(usize, 0), schedule.groups[0].entry_closed);
    try std.testing.expectEqual(@as(usize, 1), schedule.groups[0].exit_closed);
    try std.testing.expect(schedule.groups[0].save_state0_plane != null);
    try std.testing.expect(schedule.groups[paged_layers - 1].save_cur_plane == null);
    try std.testing.expectEqual(@as(usize, max_blocks), schedule.groups[paged_layers - 1].exit_closed);
}
