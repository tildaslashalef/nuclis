//! CPU reference implementation of paged KV attention for Inkling 2
//! (`kv_paging.mode == .memory` and `.ssd`).
//!
//! Serves as the numerical and algorithmic oracle for `paged/gpu.zig`: runs the
//! exact same `[K_block | V_block]` page layout, `[K_min | K_max]` training-free
//! block-key summaries, Quest upper-bound scoring relative to per-head attention
//! sinks, L-3 early query + sink prefetch blended with token t-1, per-layer LRU
//! pool + adaptive cache bonus, and resident-only reselection at layer L.
const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("../model.zig");
const session = @import("../../../core/runtime/session.zig");
const cpu = @import("../../../cpu/root.zig");
const quant_encode = @import("../../../core/quant/encode.zig");
const quant_decode = @import("../../../core/quant/decode.zig");
const config_mod = @import("config.zig");
const store_mod = @import("../../../core/runtime/kv_paging_store.zig");
const pool_mod = @import("../../../core/runtime/kv_paging_pool.zig");

pub const paged_layers = config_mod.paged_layers;
pub const block_tokens = config_mod.block_tokens;
pub const pinned_initial = config_mod.pinned_initial;
pub const pinned_recent = config_mod.pinned_recent;
pub const budget = config_mod.budget;
pub const pinned_score = config_mod.pinned_score;
pub const prefetch_blend_alpha = config_mod.prefetch_blend_alpha;
pub const kv_width = model.kv_width;
pub const query_width = model.query_width;
pub const heads = model.heads;
pub const kv_heads = model.kv_heads;
pub const head_size = model.head_size;
pub const max_selected_rows = budget * block_tokens + (block_tokens - 1);

/// Per-global-layer CPU paged state.
pub const Layer = struct {
    pool: pool_mod.LayerPool,
    /// Packed physical pages: `[slot_count][page_bytes]`.
    pool_pages: []u8,
    /// Trailing incomplete block (`0..block_tokens-1` tokens): `[page_bytes]`.
    tail_page: []u8,
    /// Training-free block summaries: `[max_blocks][2 * kv_width]` in `precision`.
    block_keys: []u8,
    /// Previous token's actual clipped + log-scaled layer-L query (`[query_width]`).
    prev_q: []f32,
    /// Previous token's actual layer-L attention sinks (`[heads]`).
    prev_sinks: []f32,
    has_prev_q: bool = false,
    /// Checkpoint copies for CPU speculative verify rollback.
    saved_tail_page: []u8,
    saved_prev_q: []f32,
    saved_prev_sinks: []f32,
    saved_has_prev_q: bool = false,
    saved_bonus: f32 = 0,
};

/// Isolated CPU paged KV state owned by `inkling2/cpu.Runtime` when `kv_paging`
/// is enabled.
pub const State = struct {
    alloc: Allocator,
    cfg: config_mod.Config,
    precision: session.Precision,
    page_bytes: usize,
    block_key_bytes: usize,
    max_blocks: usize,
    slot_count: usize,
    store: store_mod.Store,
    layers: [paged_layers]Layer,
    /// Scratch for L-3 prefetch query/sinks and block selection.
    early_in: []f32,
    early_msg: []f32,
    early_q: []f32,
    early_sinks: []f32,
    scores: []f32,
    order: []u32,
    blocks: []u32,
    gathered_keys: []f32,
    gathered_values: []f32,
    fetches: std.ArrayList(store_mod.Fetch),

    pub fn init(
        alloc: Allocator,
        io: std.Io,
        cfg: config_mod.Config,
        capacity: usize,
        precision: session.Precision,
        override_slots: ?usize,
        cache_dir: ?[]const u8,
    ) !*State {
        if (cfg.mode != .memory and cfg.mode != .ssd) return error.UnsupportedConfiguration;
        if (cfg.index_overlay != null) return error.UnsupportedConfiguration;
        try cfg.validate();
        const pb = try config_mod.pageBytes(precision);
        const kb = try config_mod.blockKeyBytes(precision);
        const max_blocks = capacity / block_tokens;
        const min_slots = budget + 4;
        const slots = pool_mod.slotsPerLayer(cfg.cache_mb, paged_layers, pb, max_blocks, min_slots, override_slots);

        const self = try alloc.create(State);
        errdefer alloc.destroy(self);

        const store = switch (cfg.mode) {
            .memory => (try store_mod.MemoryStore.init(alloc, paged_layers, max_blocks, pb)).store(),
            .ssd => (try store_mod.SsdStore.init(alloc, io, cache_dir, paged_layers, max_blocks, pb)).store(),
            .off => unreachable,
        };
        errdefer store.deinit();

        var init_layers: usize = 0;
        errdefer for (self.layers[0..init_layers]) |*l| {
            alloc.free(l.saved_prev_sinks);
            alloc.free(l.saved_prev_q);
            alloc.free(l.saved_tail_page);
            alloc.free(l.prev_sinks);
            alloc.free(l.prev_q);
            alloc.free(l.block_keys);
            alloc.free(l.tail_page);
            alloc.free(l.pool_pages);
            l.pool.deinit();
        };
        for (&self.layers) |*l| {
            var lp = try pool_mod.LayerPool.init(alloc, max_blocks, slots, cfg.read_target, null);
            errdefer lp.deinit();
            const pool_pages = try alloc.alloc(u8, slots * pb);
            errdefer alloc.free(pool_pages);
            @memset(pool_pages, 0);
            const tail_page = try alloc.alloc(u8, pb);
            errdefer alloc.free(tail_page);
            @memset(tail_page, 0);
            const block_keys = try alloc.alloc(u8, @max(1, max_blocks) * kb);
            errdefer alloc.free(block_keys);
            @memset(block_keys, 0);
            const prev_q = try alloc.alloc(f32, query_width);
            errdefer alloc.free(prev_q);
            @memset(prev_q, 0);
            const prev_sinks = try alloc.alloc(f32, heads);
            errdefer alloc.free(prev_sinks);
            @memset(prev_sinks, 0);
            const saved_tail_page = try alloc.alloc(u8, pb);
            errdefer alloc.free(saved_tail_page);
            @memset(saved_tail_page, 0);
            const saved_prev_q = try alloc.alloc(f32, query_width);
            errdefer alloc.free(saved_prev_q);
            @memset(saved_prev_q, 0);
            const saved_prev_sinks = try alloc.alloc(f32, heads);
            @memset(saved_prev_sinks, 0);
            l.* = .{
                .pool = lp,
                .pool_pages = pool_pages,
                .tail_page = tail_page,
                .block_keys = block_keys,
                .prev_q = prev_q,
                .prev_sinks = prev_sinks,
                .has_prev_q = false,
                .saved_tail_page = saved_tail_page,
                .saved_prev_q = saved_prev_q,
                .saved_prev_sinks = saved_prev_sinks,
                .saved_has_prev_q = false,
            };
            init_layers += 1;
        }

        const early_in = try alloc.alloc(f32, model.embedding);
        errdefer alloc.free(early_in);
        const early_msg = try alloc.alloc(f32, model.embedding);
        errdefer alloc.free(early_msg);
        const early_q = try alloc.alloc(f32, query_width);
        errdefer alloc.free(early_q);
        const early_sinks = try alloc.alloc(f32, heads);
        errdefer alloc.free(early_sinks);
        const scores = try alloc.alloc(f32, @max(1, max_blocks));
        errdefer alloc.free(scores);
        const order = try alloc.alloc(u32, @max(1, max_blocks));
        errdefer alloc.free(order);
        const blocks = try alloc.alloc(u32, budget);
        errdefer alloc.free(blocks);
        const gathered_keys = try alloc.alloc(f32, max_selected_rows * kv_width);
        errdefer alloc.free(gathered_keys);
        const gathered_values = try alloc.alloc(f32, max_selected_rows * kv_width);
        errdefer alloc.free(gathered_values);

        self.alloc = alloc;
        self.cfg = cfg;
        self.precision = precision;
        self.page_bytes = pb;
        self.block_key_bytes = kb;
        self.max_blocks = max_blocks;
        self.slot_count = slots;
        self.store = store;
        self.early_in = early_in;
        self.early_msg = early_msg;
        self.early_q = early_q;
        self.early_sinks = early_sinks;
        self.scores = scores;
        self.order = order;
        self.blocks = blocks;
        self.gathered_keys = gathered_keys;
        self.gathered_values = gathered_values;
        self.fetches = .empty;
        return self;
    }

    pub fn deinit(self: *State) void {
        const alloc = self.alloc;
        self.fetches.deinit(alloc);
        alloc.free(self.gathered_values);
        alloc.free(self.gathered_keys);
        alloc.free(self.blocks);
        alloc.free(self.order);
        alloc.free(self.scores);
        alloc.free(self.early_sinks);
        alloc.free(self.early_q);
        alloc.free(self.early_msg);
        alloc.free(self.early_in);
        for (&self.layers) |*l| {
            alloc.free(l.saved_prev_sinks);
            alloc.free(l.saved_prev_q);
            alloc.free(l.saved_tail_page);
            alloc.free(l.prev_sinks);
            alloc.free(l.prev_q);
            alloc.free(l.block_keys);
            alloc.free(l.tail_page);
            alloc.free(l.pool_pages);
            l.pool.deinit();
        }
        self.store.deinit();
        alloc.destroy(self);
    }

    pub fn reset(self: *State) void {
        self.store.reset();
        for (&self.layers) |*l| {
            l.pool.reset();
            @memset(l.pool_pages, 0);
            @memset(l.tail_page, 0);
            @memset(l.block_keys, 0);
            @memset(l.prev_q, 0);
            @memset(l.prev_sinks, 0);
            l.has_prev_q = false;
            @memset(l.saved_tail_page, 0);
            @memset(l.saved_prev_q, 0);
            @memset(l.saved_prev_sinks, 0);
            l.saved_has_prev_q = false;
            l.saved_bonus = 0;
        }
        self.fetches.clearRetainingCapacity();
    }

    pub fn checkpoint(self: *State) void {
        for (&self.layers) |*l| {
            @memcpy(l.saved_tail_page, l.tail_page);
            @memcpy(l.saved_prev_q, l.prev_q);
            @memcpy(l.saved_prev_sinks, l.prev_sinks);
            l.saved_has_prev_q = l.has_prev_q;
            l.saved_bonus = l.pool.bonus;
        }
    }

    pub fn rewind(self: *State, position: usize) void {
        const min_block: u32 = @intCast(position / block_tokens);
        for (&self.layers) |*l| {
            @memcpy(l.tail_page, l.saved_tail_page);
            @memcpy(l.prev_q, l.saved_prev_q);
            @memcpy(l.prev_sinks, l.saved_prev_sinks);
            l.has_prev_q = l.saved_has_prev_q;
            l.pool.bonus = l.saved_bonus;
            l.pool.invalidateFrom(min_block);
        }
    }

    pub fn totalStats(self: *const State) pool_mod.Stats {
        var total: pool_mod.Stats = .{};
        for (&self.layers) |*l| total.add(l.pool.stats);
        total.bytes_read = self.store.bytesRead();
        total.bytes_written = self.store.bytesWritten();
        return total;
    }

    pub fn poolBytes(self: *const State) u64 {
        const per_layer: u64 = @as(u64, self.slot_count + 1) * @as(u64, self.page_bytes) +
            @as(u64, @max(1, self.max_blocks)) * @as(u64, self.block_key_bytes);
        return @as(u64, paged_layers) * per_layer;
    }

    /// Blends `early_q` and `early_sinks` with `prev_q` and `prev_sinks` when
    /// available, scores `existing_complete` blocks with `bonus`, selects the
    /// top `budget`, and fetches misses from `Store` into `pool_pages`.
    pub fn prefetch(self: *State, g: usize, existing_complete: usize) !void {
        if (existing_complete <= budget) return;
        const l = &self.layers[g];
        if (l.has_prev_q) {
            for (self.early_q, l.prev_q) |*e, p| e.* = prefetch_blend_alpha * e.* + (1.0 - prefetch_blend_alpha) * p;
            for (self.early_sinks, l.prev_sinks) |*e, p| e.* = prefetch_blend_alpha * e.* + (1.0 - prefetch_blend_alpha) * p;
        }
        const scale = 1.0 / @sqrt(@as(f32, head_size));
        scoreBlocks(
            self.precision,
            self.early_q,
            self.early_sinks,
            l.block_keys,
            existing_complete,
            l.pool.slot_table,
            scale,
            l.pool.bonus,
            false,
            self.scores[0..existing_complete],
        );
        const sel = try cpu.sparse.select(self.scores[0..existing_complete], budget, self.blocks, self.order[0..existing_complete]);
        _ = try l.pool.prepareBatch(self.blocks[0..sel], &self.fetches, self.alloc, true);
        try self.store.readBlocks(g, self.fetches.items, l.pool_pages, self.page_bytes);
    }

    /// Writes `(k, v)` at `position` into `tail_page` or (when completing a
    /// block) into a pinned slot in `pool_pages`, updates `block_keys[b]`, and
    /// persists the completed page to `Store`.
    pub fn writeRow(self: *State, g: usize, position: usize, k_row: []const f32, v_row: []const f32) !void {
        const l = &self.layers[g];
        const block_id: u32 = @intCast(position / block_tokens);
        const in_blk = position % block_tokens;
        const elem = try config_mod.elemBytes(self.precision);
        const row_bytes = kv_width * elem;
        const v_half = block_tokens * row_bytes;
        packSlice(self.precision, k_row, l.tail_page[in_blk * row_bytes ..][0..row_bytes]);
        packSlice(self.precision, v_row, l.tail_page[v_half + in_blk * row_bytes ..][0..row_bytes]);

        if (in_blk + 1 == block_tokens) {
            if (position / block_tokens <= budget) l.pool.beginStep();
            const res = try l.pool.insertPinned(block_id);
            const dst_page = l.pool_pages[@as(usize, res.slot) * self.page_bytes ..][0..self.page_bytes];
            @memcpy(dst_page, l.tail_page);
            computeBlockMinMax(self.precision, dst_page, l.block_keys[@as(usize, block_id) * self.block_key_bytes ..][0..self.block_key_bytes]);
            try self.store.writeBlock(g, block_id, dst_page);
            l.pool.stats.prefill_blocks += 1;
        }
    }

    /// Selects resident blocks at layer L, records `(q, sinks)` as `prev` for
    /// the next step, gathers `(K, V)` rows into `gathered_keys`/`gathered_values`,
    /// and returns the count of visible rows `seen`.
    pub fn selectAndGather(self: *State, g: usize, position: usize, q_row: []const f32, sinks_row: []const f32) !usize {
        const l = &self.layers[g];
        @memcpy(l.prev_q, q_row);
        @memcpy(l.prev_sinks, sinks_row);
        l.has_prev_q = true;

        const n = position + 1;
        const complete = n / block_tokens;
        const partial = n % block_tokens;
        const chosen_blocks = @min(complete, budget);

        if (complete > budget) {
            const scale = 1.0 / @sqrt(@as(f32, head_size));
            scoreBlocks(
                self.precision,
                q_row,
                sinks_row,
                l.block_keys,
                complete,
                l.pool.slot_table,
                scale,
                0.0,
                true,
                self.scores[0..complete],
            );
            const sel = try cpu.sparse.select(self.scores[0..complete], budget, self.blocks, self.order[0..complete]);
            std.debug.assert(sel == budget);
            l.pool.touchSelected(self.blocks[0..sel]);
        }

        const elem = try config_mod.elemBytes(self.precision);
        const row_bytes = kv_width * elem;
        const v_half = block_tokens * row_bytes;
        var out_row: usize = 0;
        for (0..chosen_blocks) |i| {
            const logical_b: u32 = if (complete <= budget) @intCast(i) else self.blocks[i];
            const slot = l.pool.slotOf(logical_b) orelse return error.MissingBlock;
            const page = l.pool_pages[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
            for (0..block_tokens) |t| {
                unpackSlice(self.precision, page[t * row_bytes ..][0..row_bytes], self.gathered_keys[out_row * kv_width ..][0..kv_width]);
                unpackSlice(self.precision, page[v_half + t * row_bytes ..][0..row_bytes], self.gathered_values[out_row * kv_width ..][0..kv_width]);
                out_row += 1;
            }
        }
        for (0..partial) |t| {
            unpackSlice(self.precision, l.tail_page[t * row_bytes ..][0..row_bytes], self.gathered_keys[out_row * kv_width ..][0..kv_width]);
            unpackSlice(self.precision, l.tail_page[v_half + t * row_bytes ..][0..row_bytes], self.gathered_values[out_row * kv_width ..][0..kv_width]);
            out_row += 1;
        }
        return out_row;
    }
};

/// Summarizes `[K_min, K_max]` over `block_tokens` packed key rows of `page`.
pub fn computeBlockMinMax(precision: session.Precision, page: []const u8, out_key: []u8) void {
    const elem = config_mod.elemBytes(precision) catch unreachable;
    const row_bytes = kv_width * elem;
    var lo: [kv_width]f32 = undefined;
    var hi: [kv_width]f32 = undefined;
    var tmp: [kv_width]f32 = undefined;
    unpackSlice(precision, page[0..row_bytes], &lo);
    @memcpy(&hi, &lo);
    for (1..block_tokens) |t| {
        unpackSlice(precision, page[t * row_bytes ..][0..row_bytes], &tmp);
        for (0..kv_width) |c| {
            lo[c] = @min(lo[c], tmp[c]);
            hi[c] = @max(hi[c], tmp[c]);
        }
    }
    packSlice(precision, &lo, out_key[0..row_bytes]);
    packSlice(precision, &hi, out_key[row_bytes..][0..row_bytes]);
}

/// Exact CPU implementation of `nu_inkling_block_scores_*`: Quest min/max
/// upper-bound dot product per query head minus its attention sink, maxed
/// across query heads, with `pinned_score` for pinned initial/recent blocks.
pub fn scoreBlocks(
    precision: session.Precision,
    q_row: []const f32,
    sinks_row: []const f32,
    block_keys: []const u8,
    complete: usize,
    slot_table: []const u32,
    scale: f32,
    bonus: f32,
    resident_only: bool,
    out_scores: []f32,
) void {
    const elem = config_mod.elemBytes(precision) catch unreachable;
    const row_bytes = kv_width * elem;
    const key_bytes = 2 * row_bytes;
    const g = heads / kv_heads;
    var kmin: [kv_width]f32 = undefined;
    var kmax: [kv_width]f32 = undefined;

    for (0..complete) |b| {
        const resident = slot_table[b] != pool_mod.invalid_slot;
        if (resident_only and !resident) {
            out_scores[b] = -std.math.inf(f32);
            continue;
        }
        if (b < pinned_initial or complete - b <= pinned_recent) {
            out_scores[b] = pinned_score;
            continue;
        }
        const kb = block_keys[b * key_bytes ..][0..key_bytes];
        unpackSlice(precision, kb[0..row_bytes], &kmin);
        unpackSlice(precision, kb[row_bytes..][0..row_bytes], &kmax);
        var best: f32 = -std.math.inf(f32);
        for (0..kv_heads) |kv| {
            const klo = kmin[kv * head_size ..][0..head_size];
            const khi = kmax[kv * head_size ..][0..head_size];
            for (0..g) |j| {
                const h = kv * g + j;
                const qh = q_row[h * head_size ..][0..head_size];
                var dot: f32 = 0.0;
                for (0..head_size) |d| {
                    dot += @max(qh[d] * klo[d], qh[d] * khi[d]);
                }
                const u = dot * scale - sinks_row[h];
                if (u > best) best = u;
            }
        }
        if (!resident_only and resident) best += bonus;
        out_scores[b] = best;
    }
}

pub fn packSlice(precision: session.Precision, src: []const f32, dst: []u8) void {
    switch (precision) {
        .f32 => @memcpy(dst, std.mem.sliceAsBytes(src)),
        .f16 => for (src, 0..) |x, i| {
            const h: f16 = @floatCast(x);
            @memcpy(dst[i * 2 ..][0..2], std.mem.asBytes(&h));
        },
        .fp8_e4m3 => {
            for (dst, src) |*o, x| o.* = quant_encode.fp8E4m3Encode(x);
        },
        .q8_0 => unreachable,
    }
}

pub fn unpackSlice(precision: session.Precision, src: []const u8, dst: []f32) void {
    switch (precision) {
        .f32 => @memcpy(std.mem.sliceAsBytes(dst), src),
        .f16 => for (dst, 0..) |*o, i| {
            o.* = @floatCast(std.mem.bytesToValue(f16, src[i * 2 ..][0..2]));
        },
        .fp8_e4m3 => {
            for (dst, src) |*o, x| o.* = quant_decode.fp8E4m3Decode(x);
        },
        .q8_0 => unreachable,
    }
}

test "computeBlockMinMax and scoreBlocks upper-bound every token and respect pinning" {
    var page_f32: [2 * block_tokens * kv_width]f32 = @splat(0);
    // Token 2 inside block 1 has a strong positive key on head 0, channel 3.
    page_f32[2 * kv_width + 3] = 5.0;
    page_f32[0 * kv_width + 3] = -2.0;

    var key_bytes: [2 * kv_width * 4]u8 = undefined;
    computeBlockMinMax(.f32, std.mem.sliceAsBytes(&page_f32), &key_bytes);
    var key_f32: [2 * kv_width]f32 = undefined;
    unpackSlice(.f32, &key_bytes, &key_f32);
    try std.testing.expectEqual(@as(f32, -2.0), key_f32[3]);
    try std.testing.expectEqual(@as(f32, 5.0), key_f32[kv_width + 3]);

    // Build complete = pinned_initial + pinned_recent + 2 blocks; put the spike in block `pinned_initial`.
    const complete = pinned_initial + pinned_recent + 2;
    const all_keys = try std.testing.allocator.alloc(u8, complete * 2 * kv_width * 4);
    defer std.testing.allocator.free(all_keys);
    @memset(all_keys, 0);
    @memcpy(all_keys[pinned_initial * 2 * kv_width * 4 ..][0 .. 2 * kv_width * 4], &key_bytes);

    var slots: [pinned_initial + pinned_recent + 2]u32 = undefined;
    for (&slots, 0..) |*s, i| s.* = @intCast(i);
    var q: [query_width]f32 = @splat(0);
    q[3] = 2.0;
    var sinks: [heads]f32 = @splat(1.0);
    var scores: [pinned_initial + pinned_recent + 2]f32 = undefined;
    scoreBlocks(.f32, &q, &sinks, all_keys, complete, &slots, 0.5, 0.25, false, &scores);

    // Pinned initial and recent get `pinned_score`; needle block beats zero block.
    try std.testing.expectEqual(pinned_score, scores[0]);
    try std.testing.expectEqual(pinned_score, scores[complete - 1]);
    // upper = 2.0 * 5.0 * 0.5 - 1.0 + 0.25 (bonus) = 4.25 vs -1.0 + 0.25 = -0.75.
    try std.testing.expectApproxEqAbs(@as(f32, 4.25), scores[pinned_initial], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, -0.75), scores[pinned_initial + 1], 1e-5);
}
