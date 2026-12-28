//! Per-layer bounded LRU page pool and adaptive cache bonus controller for
//! MFlashKV paged attention.
//!
//! Each QSA layer owns a `LayerPool` mapping `logical_block -> physical_slot`
//! (with `invalid_slot` for evicted/cold blocks). `slot_table` may be backed by
//! caller-provided shared GPU memory so Metal kernels read resident slot IDs
//! directly without copies. Pinning (`beginStep` + `pin`) guarantees an
//! eviction pass never evicts a block required by the active step.
const std = @import("std");
const Allocator = std.mem.Allocator;
const store_mod = @import("store.zig");
const shared_kv = @import("../../../core/runtime/kv_paging.zig");

/// Sentinel value in `slot_table` and `slot_owner` marking a non-resident block
/// or empty physical slot.
pub const invalid_slot: u32 = std.math.maxInt(u32);

/// Adaptive cache bonus controller parameters.
pub const BonusParams = struct {
    step_up: f32 = 0.25,
    step_down: f32 = 0.05,
    max_bonus: f32 = 16.0,
};

/// Cumulative paging statistics for one layer or aggregated across layers.
pub const Stats = shared_kv.Stats;

/// Bounded O(1) LRU page table for one QSA layer.
pub const LayerPool = struct {
    alloc: Allocator,
    max_blocks: usize,
    slot_count: usize,
    /// Borrowed when `owns_slot_table == false` (e.g. a shared GPU buffer),
    /// otherwise owned by `alloc`. Length is `max_blocks`.
    slot_table: []u32,
    owns_slot_table: bool,
    /// Maps physical slot `s` to its currently resident logical block, or `invalid_slot`.
    slot_owner: []u32,
    /// Doubly-linked LRU list over physical slots `0..slot_count` (`head` = MRU, `tail` = LRU).
    prev: []u32,
    next: []u32,
    head: u32 = invalid_slot,
    tail: u32 = invalid_slot,
    /// Number of physical slots currently populated (`<= slot_count`).
    used: usize = 0,
    /// Per-slot pin epoch; slots with `pin_epoch[s] == epoch` cannot be evicted.
    pin_epoch: []u64,
    epoch: u64 = 1,
    /// Per-layer adaptive cache bonus added to resident block scores at L-3 prefetch.
    bonus: f32 = 0.0,
    read_target: usize,
    bonus_params: BonusParams = .{},
    stats: Stats = .{},

    /// Initializes a pool with `slot_count` physical slots over `max_blocks`
    /// logical blocks. If `external_slot_table` is non-null (length must equal
    /// `max_blocks`), the pool writes residency updates directly into it.
    pub fn init(alloc: Allocator, max_blocks: usize, slot_count: usize, read_target: usize, external_slot_table: ?[]u32) !LayerPool {
        if (slot_count == 0 or read_target == 0) return error.InvalidShape;
        if (external_slot_table) |ext| {
            if (ext.len != max_blocks) return error.InvalidShape;
        }
        const owns = external_slot_table == null;
        const slot_table = external_slot_table orelse try alloc.alloc(u32, max_blocks);
        errdefer if (owns) alloc.free(slot_table);
        const slot_owner = try alloc.alloc(u32, slot_count);
        errdefer alloc.free(slot_owner);
        const prev = try alloc.alloc(u32, slot_count);
        errdefer alloc.free(prev);
        const next = try alloc.alloc(u32, slot_count);
        errdefer alloc.free(next);
        const pin_epoch = try alloc.alloc(u64, slot_count);
        errdefer alloc.free(pin_epoch);

        var self: LayerPool = .{
            .alloc = alloc,
            .max_blocks = max_blocks,
            .slot_count = slot_count,
            .slot_table = slot_table,
            .owns_slot_table = owns,
            .slot_owner = slot_owner,
            .prev = prev,
            .next = next,
            .pin_epoch = pin_epoch,
            .read_target = read_target,
        };
        self.reset();
        return self;
    }

    pub fn deinit(self: *LayerPool) void {
        self.alloc.free(self.pin_epoch);
        self.alloc.free(self.next);
        self.alloc.free(self.prev);
        self.alloc.free(self.slot_owner);
        if (self.owns_slot_table) self.alloc.free(self.slot_table);
        self.* = undefined;
    }

    pub fn reset(self: *LayerPool) void {
        @memset(self.slot_table, invalid_slot);
        @memset(self.slot_owner, invalid_slot);
        @memset(self.prev, invalid_slot);
        @memset(self.next, invalid_slot);
        @memset(self.pin_epoch, 0);
        self.head = invalid_slot;
        self.tail = invalid_slot;
        self.used = 0;
        self.epoch = 1;
        self.bonus = 0.0;
        self.stats = .{};
    }

    /// Starts a new pin epoch so previously pinned slots become evictable again.
    pub fn beginStep(self: *LayerPool) void {
        self.epoch +%= 1;
        if (self.epoch == 0) {
            @memset(self.pin_epoch, 0);
            self.epoch = 1;
        }
    }

    /// Returns the physical slot holding `logical_block`, or null if cold.
    pub fn slotOf(self: *const LayerPool, logical_block: u32) ?u32 {
        if (logical_block >= self.max_blocks) return null;
        const s = self.slot_table[logical_block];
        return if (s == invalid_slot) null else s;
    }

    /// Marks `slot` as most-recently-used.
    pub fn touch(self: *LayerPool, slot: u32) void {
        if (slot == self.head) return;
        self.unlink(slot);
        self.pushFront(slot);
    }

    /// Pins `slot` for the current epoch and moves it to MRU.
    pub fn pin(self: *LayerPool, slot: u32) void {
        self.pin_epoch[slot] = self.epoch;
        self.touch(slot);
    }

    /// Allocates (or reuses) a physical slot for `logical_block`, pinning it
    /// for the current epoch. If `logical_block` is already resident, pins and
    /// returns its existing slot with `was_resident = true`.
    pub fn insertPinned(self: *LayerPool, logical_block: u32) !struct { slot: u32, was_resident: bool, evicted: ?u32 } {
        if (logical_block >= self.max_blocks) return error.InvalidShape;
        if (self.slot_table[logical_block] != invalid_slot) {
            const s = self.slot_table[logical_block];
            self.pin(s);
            return .{ .slot = s, .was_resident = true, .evicted = null };
        }
        var slot: u32 = undefined;
        var evicted: ?u32 = null;
        if (self.tail != invalid_slot and self.slot_owner[self.tail] == invalid_slot) {
            slot = self.tail;
            self.touch(slot);
        } else if (self.used < self.slot_count) {
            slot = @intCast(self.used);
            self.used += 1;
            self.pushFront(slot);
        } else {
            slot = self.findUnpinnedLru() orelse return error.PoolExhausted;
            const old_block = self.slot_owner[slot];
            if (old_block != invalid_slot) {
                self.slot_table[old_block] = invalid_slot;
                evicted = old_block;
                self.stats.evictions += 1;
            }
            self.touch(slot);
        }
        self.slot_table[logical_block] = slot;
        self.slot_owner[slot] = logical_block;
        self.pin_epoch[slot] = self.epoch;
        return .{ .slot = slot, .was_resident = false, .evicted = evicted };
    }

    /// Ensures every block in `requested` is mapped to a pinned physical slot.
    /// First pins all already-resident blocks in `requested` so none of them
    /// can be evicted while allocating slots for misses. Appends every cold
    /// block that must be fetched from `Store` into `out_fetches`.
    pub fn prepareBatch(
        self: *LayerPool,
        requested: []const u32,
        out_fetches: *std.ArrayList(store_mod.Fetch),
        list_alloc: Allocator,
        record_decode_stats: bool,
    ) !struct { hits: usize, misses: usize } {
        self.beginStep();
        out_fetches.clearRetainingCapacity();

        // Pass 1: pin every already-resident block in the requested set and
        // count cold entries so `out_fetches` can reserve before mutating state.
        var hits: usize = 0;
        var cold_entries: usize = 0;
        for (requested) |b| {
            if (b >= self.max_blocks) return error.InvalidShape;
            const s = self.slot_table[b];
            if (s != invalid_slot) {
                if (self.pin_epoch[s] != self.epoch) {
                    self.pin(s);
                    hits += 1;
                }
            } else {
                cold_entries += 1;
            }
        }
        try out_fetches.ensureUnusedCapacity(list_alloc, cold_entries);

        // Pass 2: allocate unpinned LRU slots for cold blocks (deduplicated).
        var misses: usize = 0;
        for (requested) |b| {
            if (self.slot_table[b] != invalid_slot) continue;
            const res = try self.insertPinned(b);
            std.debug.assert(!res.was_resident);
            out_fetches.appendAssumeCapacity(.{ .logical_block = b, .dst_slot = res.slot });
            misses += 1;
        }

        if (record_decode_stats) {
            self.stats.decode_steps += 1;
            self.stats.hits += hits;
            self.stats.misses += misses;
            self.updateBonus(misses);
        }
        return .{ .hits = hits, .misses = misses };
    }

    /// Unmaps a logical block (e.g. a rejected speculative verify block) and
    /// moves its physical slot to the LRU tail as free for immediate reuse.
    pub fn invalidate(self: *LayerPool, logical_block: u32) void {
        if (logical_block >= self.max_blocks) return;
        const slot = self.slot_table[logical_block];
        if (slot == invalid_slot) return;
        self.slot_table[logical_block] = invalid_slot;
        self.slot_owner[slot] = invalid_slot;
        self.pin_epoch[slot] = 0;
        self.unlink(slot);
        self.pushBack(slot);
    }

    /// Unmaps every resident logical block `>= min_block` (used on CPU rewind).
    pub fn invalidateFrom(self: *LayerPool, min_block: u32) void {
        for (0..self.used) |s| {
            const b = self.slot_owner[s];
            if (b != invalid_slot and b >= min_block) self.invalidate(b);
        }
    }

    /// Touches every resident block in `selected` after layer L reselection.
    pub fn touchSelected(self: *LayerPool, selected: []const u32) void {
        for (selected) |b| {
            if (b < self.max_blocks) {
                const s = self.slot_table[b];
                if (s != invalid_slot) self.touch(s);
            }
        }
    }

    /// Updates the per-layer adaptive cache bonus by comparing `miss_count`
    /// against `read_target`.
    pub fn updateBonus(self: *LayerPool, miss_count: usize) void {
        if (miss_count > self.read_target) {
            const excess: f32 = @floatFromInt(miss_count - self.read_target);
            const target_f: f32 = @floatFromInt(self.read_target);
            const scale = @min(@as(f32, 4.0), excess / target_f);
            self.bonus = @min(self.bonus_params.max_bonus, self.bonus + self.bonus_params.step_up * scale);
        } else if (miss_count < self.read_target) {
            self.bonus = @max(@as(f32, 0.0), self.bonus - self.bonus_params.step_down);
        }
    }

    fn findUnpinnedLru(self: *const LayerPool) ?u32 {
        var cur = self.tail;
        while (cur != invalid_slot) : (cur = self.prev[cur]) {
            if (self.pin_epoch[cur] != self.epoch) return cur;
        }
        return null;
    }

    fn unlink(self: *LayerPool, slot: u32) void {
        const p = self.prev[slot];
        const n = self.next[slot];
        if (p != invalid_slot) self.next[p] = n else self.head = n;
        if (n != invalid_slot) self.prev[n] = p else self.tail = p;
        self.prev[slot] = invalid_slot;
        self.next[slot] = invalid_slot;
    }

    fn pushFront(self: *LayerPool, slot: u32) void {
        self.prev[slot] = invalid_slot;
        self.next[slot] = self.head;
        if (self.head != invalid_slot) self.prev[self.head] = slot else self.tail = slot;
        self.head = slot;
    }

    fn pushBack(self: *LayerPool, slot: u32) void {
        self.next[slot] = invalid_slot;
        self.prev[slot] = self.tail;
        if (self.tail != invalid_slot) self.next[self.tail] = slot else self.head = slot;
        self.tail = slot;
    }
};

/// Computes per-layer physical slot count from `cache_mb`, clamping between
/// `min_slots` (`budget + 2`) and `max_blocks` (unless `override_slots` is set
/// for synthetic stress tests).
pub fn slotsPerLayer(cache_mb: usize, paged_layers: usize, page_bytes: usize, max_blocks: usize, min_slots: usize, override_slots: ?usize) usize {
    if (override_slots) |n| return @max(n, min_slots);
    const total_bytes = cache_mb * 1024 * 1024;
    const per_layer_bytes = total_bytes / paged_layers;
    const from_budget = per_layer_bytes / page_bytes;
    const clamped_low = @max(from_budget, min_slots);
    return if (max_blocks > 0) @min(clamped_low, @max(max_blocks, min_slots)) else clamped_low;
}

test "LayerPool LRU evicts least-recently-used unpinned slot and protects pinned blocks" {
    const alloc = std.testing.allocator;
    var pool = try LayerPool.init(alloc, 32, 4, 2, null);
    defer pool.deinit();

    // Fill slots 0..3 with logical blocks 10, 11, 12, 13.
    for ([_]u32{ 10, 11, 12, 13 }, 0..) |b, i| {
        pool.beginStep();
        const r = try pool.insertPinned(b);
        try std.testing.expect(!r.was_resident);
        try std.testing.expectEqual(@as(u32, @intCast(i)), r.slot);
        try std.testing.expect(r.evicted == null);
    }
    // Touch block 10 so block 11 becomes the LRU victim.
    pool.touch(pool.slotOf(10).?);

    // Prepare a batch needing resident {11} and cold {20, 21}:
    // block 11 MUST stay pinned; LRU unpinned victims are 12 and 13.
    var fetches: std.ArrayList(store_mod.Fetch) = .empty;
    defer fetches.deinit(alloc);
    const counts = try pool.prepareBatch(&.{ 11, 20, 21 }, &fetches, alloc, true);
    try std.testing.expectEqual(@as(usize, 1), counts.hits);
    try std.testing.expectEqual(@as(usize, 2), counts.misses);
    try std.testing.expectEqual(@as(usize, 2), fetches.items.len);
    try std.testing.expect(pool.slotOf(11) != null);
    try std.testing.expect(pool.slotOf(10) != null);
    try std.testing.expect(pool.slotOf(20) != null);
    try std.testing.expect(pool.slotOf(21) != null);
    try std.testing.expect(pool.slotOf(12) == null);
    try std.testing.expect(pool.slotOf(13) == null);
    try std.testing.expectEqual(@as(u64, 2), pool.stats.evictions);
}

test "LayerPool adaptive cache bonus increases above read_target and decays below" {
    const alloc = std.testing.allocator;
    var pool = try LayerPool.init(alloc, 16, 4, 2, null);
    defer pool.deinit();

    try std.testing.expectEqual(@as(f32, 0.0), pool.bonus);
    pool.updateBonus(4); // overshoot by 2/2 = 1.0 -> +0.25
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), pool.bonus, 1e-6);
    pool.updateBonus(2); // exact target -> unchanged
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), pool.bonus, 1e-6);
    pool.updateBonus(0); // below target -> -0.05
    try std.testing.expectApproxEqAbs(@as(f32, 0.20), pool.bonus, 1e-6);
    for (0..20) |_| pool.updateBonus(0);
    try std.testing.expectEqual(@as(f32, 0.0), pool.bonus);
}

test "LayerPool invalidate frees rejected blocks for reuse without bogus evictions" {
    const alloc = std.testing.allocator;
    var pool = try LayerPool.init(alloc, 16, 4, 2, null);
    defer pool.deinit();

    pool.beginStep();
    const r0 = try pool.insertPinned(2);
    const r1 = try pool.insertPinned(3);
    try std.testing.expectEqual(@as(usize, 2), pool.used);

    // Invalidate block 3 (rejected draft block): slot is reused immediately.
    pool.invalidate(3);
    try std.testing.expect(pool.slotOf(3) == null);
    try std.testing.expect(pool.slotOf(2) != null);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions);

    pool.beginStep();
    const r2 = try pool.insertPinned(4);
    try std.testing.expectEqual(r1.slot, r2.slot);
    try std.testing.expectEqual(@as(usize, 2), pool.used);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions);

    // invalidateFrom removes blocks >= 4 while preserving block 2.
    pool.invalidateFrom(4);
    try std.testing.expect(pool.slotOf(4) == null);
    try std.testing.expectEqual(r0.slot, pool.slotOf(2).?);
}
