//! CPU reference implementation of MFlashKV paged sparse attention for Qwen4.
//!
//! Used as the numerical and algorithmic oracle for `paged/gpu.zig` (`mode ==
//! .memory`): executes the exact same packed `[K_block | V_block]` page layout,
//! per-layer LRU pool + adaptive cache bonus, L-3 prefetch blended with token
//! t-1 actual L query, cold `MemoryStore` fetches, and L in-VRAM reselection.
const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("../model.zig");
const session = @import("../../../core/runtime/session.zig");
const cpu = @import("../../../cpu/root.zig");
const quant_encode = @import("../../../core/quant/encode.zig");
const quant_decode = @import("../../../core/quant/decode.zig");
const config_mod = @import("config.zig");
const store_mod = @import("store.zig");
const pool_mod = @import("pool.zig");
const index_overlay = @import("index_overlay.zig");

pub const paged_layers = config_mod.paged_layers;
pub const ratio = model.compress_ratio;
pub const budget = model.top_k / model.compress_ratio;
pub const kv_width = model.kv_width;
pub const index_query_width = model.indexer_heads * model.indexer_head_size;
/// Blend weight for L-3 early query vs. token t-1 actual L query.
pub const prefetch_blend_alpha: f32 = 0.5;

/// Bytes per element for a paged KV precision (`.f32`, `.f16`, or `.fp8_e4m3`).
pub fn elemBytes(precision: session.Precision) error{UnsupportedConfiguration}!usize {
    return switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => error.UnsupportedConfiguration,
    };
}

/// Bytes in one packed `[K_block | V_block]` page (`2 * ratio * kv_width * elem`).
pub fn pageBytes(precision: session.Precision) error{UnsupportedConfiguration}!usize {
    return 2 * ratio * kv_width * try elemBytes(precision);
}

/// Per-QSA-layer CPU paged state.
pub const Layer = struct {
    pool: pool_mod.LayerPool,
    /// Packed physical pages: `[slot_count][page_bytes]`.
    pool_pages: []u8,
    /// Trailing incomplete block (`0..ratio-1` tokens): `[page_bytes]`.
    tail_page: []u8,
    /// Previous token's actual layer-L index query (`[index_query_width]`).
    prev_index_q: []f32,
    has_prev_q: bool = false,
    /// Checkpoint copy for CPU speculative verify rollback.
    saved_tail_page: []u8,
    saved_prev_index_q: []f32,
    saved_has_prev_q: bool = false,
};

/// Isolated CPU paged KV state owned by `qwen4/cpu.Runtime` when `kv_paging`
/// is enabled.
pub const State = struct {
    alloc: Allocator,
    cfg: config_mod.Config,
    precision: session.Precision,
    page_bytes: usize,
    max_blocks: usize,
    slot_count: usize,
    store: store_mod.Store,
    overlay: ?index_overlay.Overlay = null,
    layers: [paged_layers]Layer,
    /// Scratch for L-3 prefetch query and scoring.
    early_input: []f32,
    early_alpha: []f32,
    early_q: []f32,
    pref_scores: []f32,
    pref_order: []u32,
    pref_blocks: []u32,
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
        try cfg.validate();
        const pb = try pageBytes(precision);
        const max_blocks = capacity / ratio;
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

        var overlay: ?index_overlay.Overlay = if (cfg.index_overlay) |path|
            try index_overlay.Overlay.open(alloc, io, path)
        else
            null;
        errdefer if (overlay) |*o| o.deinit();

        var init_layers: usize = 0;
        errdefer for (self.layers[0..init_layers]) |*l| {
            alloc.free(l.saved_prev_index_q);
            alloc.free(l.saved_tail_page);
            alloc.free(l.prev_index_q);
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
            const prev_index_q = try alloc.alloc(f32, index_query_width);
            errdefer alloc.free(prev_index_q);
            @memset(prev_index_q, 0);
            const saved_tail_page = try alloc.alloc(u8, pb);
            errdefer alloc.free(saved_tail_page);
            @memset(saved_tail_page, 0);
            const saved_prev_index_q = try alloc.alloc(f32, index_query_width);
            @memset(saved_prev_index_q, 0);
            l.* = .{
                .pool = lp,
                .pool_pages = pool_pages,
                .tail_page = tail_page,
                .prev_index_q = prev_index_q,
                .has_prev_q = false,
                .saved_tail_page = saved_tail_page,
                .saved_prev_index_q = saved_prev_index_q,
                .saved_has_prev_q = false,
            };
            init_layers += 1;
        }

        const early_input = try alloc.alloc(f32, model.hidden);
        errdefer alloc.free(early_input);
        const early_alpha = try alloc.alloc(f32, model.streams);
        errdefer alloc.free(early_alpha);
        const early_q = try alloc.alloc(f32, index_query_width);
        errdefer alloc.free(early_q);
        const pref_scores = try alloc.alloc(f32, @max(1, max_blocks));
        errdefer alloc.free(pref_scores);
        const pref_order = try alloc.alloc(u32, @max(1, max_blocks));
        errdefer alloc.free(pref_order);
        const pref_blocks = try alloc.alloc(u32, budget);
        errdefer alloc.free(pref_blocks);

        self.alloc = alloc;
        self.cfg = cfg;
        self.precision = precision;
        self.page_bytes = pb;
        self.max_blocks = max_blocks;
        self.slot_count = slots;
        self.store = store;
        self.overlay = overlay;
        self.early_input = early_input;
        self.early_alpha = early_alpha;
        self.early_q = early_q;
        self.pref_scores = pref_scores;
        self.pref_order = pref_order;
        self.pref_blocks = pref_blocks;
        self.fetches = .empty;
        return self;
    }

    pub fn deinit(self: *State) void {
        const alloc = self.alloc;
        self.fetches.deinit(alloc);
        alloc.free(self.pref_blocks);
        alloc.free(self.pref_order);
        alloc.free(self.pref_scores);
        alloc.free(self.early_q);
        alloc.free(self.early_alpha);
        alloc.free(self.early_input);
        for (&self.layers) |*l| {
            alloc.free(l.saved_prev_index_q);
            alloc.free(l.saved_tail_page);
            alloc.free(l.prev_index_q);
            alloc.free(l.tail_page);
            alloc.free(l.pool_pages);
            l.pool.deinit();
        }
        if (self.overlay) |*o| o.deinit();
        self.store.deinit();
        alloc.destroy(self);
    }

    pub fn overlayMatrix(self: *const State, qsa_idx: usize) ?cpu.Matrix {
        return if (self.overlay) |*o| o.matrix(qsa_idx) else null;
    }

    pub fn overlayDigest(self: *const State) ?[32]u8 {
        return if (self.overlay) |*o| o.digest else null;
    }

    pub fn reset(self: *State) void {
        self.store.reset();
        for (&self.layers) |*l| {
            l.pool.reset();
            @memset(l.pool_pages, 0);
            @memset(l.tail_page, 0);
            @memset(l.prev_index_q, 0);
            l.has_prev_q = false;
            @memset(l.saved_tail_page, 0);
            @memset(l.saved_prev_index_q, 0);
            l.saved_has_prev_q = false;
        }
        self.fetches.clearRetainingCapacity();
    }

    /// Saves each layer's trailing partial block and previous index query
    /// before a speculative verify batch so `rewind` can roll back cleanly.
    pub fn checkpoint(self: *State) void {
        for (&self.layers) |*l| {
            @memcpy(l.saved_tail_page, l.tail_page);
            @memcpy(l.saved_prev_index_q, l.prev_index_q);
            l.saved_has_prev_q = l.has_prev_q;
        }
    }

    /// Rolls back each layer's partial block, previous index query, and any
    /// blocks completed at or after `position / ratio`.
    pub fn rewind(self: *State, position: usize) void {
        const min_block: u32 = @intCast(position / ratio);
        for (&self.layers) |*l| {
            @memcpy(l.tail_page, l.saved_tail_page);
            @memcpy(l.prev_index_q, l.saved_prev_index_q);
            l.has_prev_q = l.saved_has_prev_q;
            l.pool.invalidateFrom(min_block);
        }
    }

    /// Aggregates paging statistics across all QSA layers.
    pub fn totalStats(self: *const State) pool_mod.Stats {
        var total: pool_mod.Stats = .{};
        for (&self.layers) |*l| total.add(l.pool.stats);
        total.bytes_read = self.store.bytesRead();
        total.bytes_written = self.store.bytesWritten();
        return total;
    }

    /// Executes L-3 cache-aware prefetch for QSA layer `qsa_idx`: blends
    /// `early_q` with token t-1's actual L query, scores `existing_complete`
    /// block keys with additive `bonus` on resident blocks, selects top-`budget`,
    /// allocates LRU slots for misses, and loads them from `Store`.
    pub fn prefetchLayer(
        self: *State,
        qsa_idx: usize,
        existing_complete: usize,
        block_keys: []const f32,
        early_q: []const f32,
    ) !void {
        if (existing_complete <= budget) return;
        const l = &self.layers[qsa_idx];
        if (l.has_prev_q) {
            for (self.early_q, early_q, l.prev_index_q) |*dst, cur, prev| {
                dst.* = prefetch_blend_alpha * cur + (1.0 - prefetch_blend_alpha) * prev;
            }
        } else {
            @memcpy(self.early_q, early_q);
        }

        const scores = self.pref_scores[0..existing_complete];
        try cpu.sparse.scores(self.early_q, model.indexer_heads, block_keys, scores);
        const bonus = l.pool.bonus;
        for (scores, 0..) |*sc, b| {
            if (l.pool.slot_table[b] != pool_mod.invalid_slot) sc.* += bonus;
        }
        const picked = try cpu.sparse.select(scores, budget, self.pref_blocks, self.pref_order[0..existing_complete]);
        _ = try l.pool.prepareBatch(self.pref_blocks[0..picked], &self.fetches, self.alloc, true);
        try self.store.readBlocks(qsa_idx, self.fetches.items, l.pool_pages, self.page_bytes);
    }

    /// Packs one token's K and V rows at `position` into `tail_page`, and when
    /// the 4-token block completes, promotes it into a pinned pool slot and
    /// persists the packed page to `Store`.
    pub fn writeToken(self: *State, qsa_idx: usize, position: usize, k: []const f32, v: []const f32, had_prefetch: bool) !void {
        const l = &self.layers[qsa_idx];
        const in_blk = position % ratio;
        packRow(self.precision, k, l.tail_page, in_blk);
        packRow(self.precision, v, l.tail_page, ratio + in_blk);
        if ((position + 1) % ratio == 0) {
            const b: u32 = @intCast(position / ratio);
            if (!had_prefetch) l.pool.beginStep();
            const res = try l.pool.insertPinned(b);
            const dst = l.pool_pages[@as(usize, res.slot) * self.page_bytes ..][0..self.page_bytes];
            @memcpy(dst, l.tail_page);
            try self.store.writeBlock(qsa_idx, b, dst);
            l.pool.stats.prefill_blocks += 1;
        }
    }

    /// Layer-L in-VRAM reselection without bonus: saves `actual_q` for token
    /// t+1, scores all `complete` block keys with non-resident blocks masked
    /// to `-inf`, selects top-`budget` resident blocks into `out_blocks`, and
    /// touches them in LRU.
    pub fn reselectResident(
        self: *State,
        qsa_idx: usize,
        complete: usize,
        block_keys: []const f32,
        actual_q: []const f32,
        scores_scratch: []f32,
        order_scratch: []u32,
        out_blocks: []u32,
    ) !usize {
        const l = &self.layers[qsa_idx];
        @memcpy(l.prev_index_q, actual_q);
        l.has_prev_q = true;

        const scores = scores_scratch[0..complete];
        try cpu.sparse.scores(actual_q, model.indexer_heads, block_keys, scores);
        for (scores, 0..) |*sc, b| {
            if (l.pool.slot_table[b] == pool_mod.invalid_slot) sc.* = -std.math.inf(f32);
        }
        const selected = try cpu.sparse.select(scores, out_blocks.len, out_blocks, order_scratch[0..complete]);
        l.pool.touchSelected(out_blocks[0..selected]);
        return selected;
    }

    /// Decodes selected complete blocks (via `slot_table`) plus the trailing
    /// partial block from `tail_page` into contiguous F32 `gathered_k` /
    /// `gathered_v` rows for `cpu.attention.apply`. Returns total row count.
    pub fn gatherAttentionRows(
        self: *const State,
        qsa_idx: usize,
        position: usize,
        complete: usize,
        selected_blocks: []const u32,
        gathered_k: []f32,
        gathered_v: []f32,
    ) !usize {
        const l = &self.layers[qsa_idx];
        var rows: usize = 0;
        if (complete <= budget) {
            for (0..complete) |b| {
                const slot = l.pool.slotOf(@intCast(b)) orelse return error.MissingBlock;
                const page = l.pool_pages[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
                unpackBlock(self.precision, page, ratio, gathered_k[rows * kv_width ..], gathered_v[rows * kv_width ..]);
                rows += ratio;
            }
        } else {
            for (selected_blocks) |b| {
                const slot = l.pool.slotOf(b) orelse return error.MissingBlock;
                const page = l.pool_pages[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
                unpackBlock(self.precision, page, ratio, gathered_k[rows * kv_width ..], gathered_v[rows * kv_width ..]);
                rows += ratio;
            }
        }
        const tail = (position + 1) - complete * ratio;
        if (tail > 0) {
            unpackBlock(self.precision, l.tail_page, tail, gathered_k[rows * kv_width ..], gathered_v[rows * kv_width ..]);
            rows += tail;
        }
        return rows;
    }
};

/// Packs one F32 row (`kv_width` values) into `page` at sub-row `row_in_page`
/// (`0..ratio-1` for K, `ratio..2*ratio-1` for V).
pub fn packRow(precision: session.Precision, src: []const f32, page: []u8, row_in_page: usize) void {
    switch (precision) {
        .f32 => {
            const dst = std.mem.bytesAsSlice(f32, page)[row_in_page * kv_width ..][0..kv_width];
            @memcpy(dst, src[0..kv_width]);
        },
        .f16 => {
            const dst = std.mem.bytesAsSlice(f16, page)[row_in_page * kv_width ..][0..kv_width];
            for (dst, src[0..kv_width]) |*d, x| d.* = @floatCast(x);
        },
        .fp8_e4m3 => {
            const dst = page[row_in_page * kv_width ..][0..kv_width];
            for (dst, src[0..kv_width]) |*d, x| d.* = quant_encode.fp8E4m3Encode(x);
        },
        .q8_0 => unreachable,
    }
}

/// Unpacks `row_count` (`<= ratio`) K and V rows from packed `page` into F32.
pub fn unpackBlock(precision: session.Precision, page: []const u8, row_count: usize, dst_k: []f32, dst_v: []f32) void {
    const elems = row_count * kv_width;
    const v_row0 = ratio * kv_width;
    switch (precision) {
        .f32 => {
            const src = std.mem.bytesAsSlice(f32, page);
            @memcpy(dst_k[0..elems], src[0..elems]);
            @memcpy(dst_v[0..elems], src[v_row0..][0..elems]);
        },
        .f16 => {
            const src = std.mem.bytesAsSlice(f16, page);
            for (dst_k[0..elems], src[0..elems]) |*d, x| d.* = @floatCast(x);
            for (dst_v[0..elems], src[v_row0..][0..elems]) |*d, x| d.* = @floatCast(x);
        },
        .fp8_e4m3 => {
            for (dst_k[0..elems], page[0..elems]) |*d, b| d.* = quant_decode.fp8E4m3Decode(b);
            for (dst_v[0..elems], page[v_row0..][0..elems]) |*d, b| d.* = quant_decode.fp8E4m3Decode(b);
        },
        .q8_0 => unreachable,
    }
}

test "paged CPU pack/unpack round-trips F32, F16, and FP8 E4M3FN exactly" {
    const alloc = std.testing.allocator;
    var k: [kv_width]f32 = undefined;
    var v: [kv_width]f32 = undefined;
    for (0..kv_width) |i| {
        k[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.5;
        v[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.25;
    }
    var out_k: [ratio * kv_width]f32 = undefined;
    var out_v: [ratio * kv_width]f32 = undefined;
    for ([_]session.Precision{ .f32, .f16, .fp8_e4m3 }) |prec| {
        const pb = try pageBytes(prec);
        const page = try alloc.alloc(u8, pb);
        defer alloc.free(page);
        @memset(page, 0);
        for (0..ratio) |r| {
            packRow(prec, &k, page, r);
            packRow(prec, &v, page, ratio + r);
        }
        unpackBlock(prec, page, ratio, &out_k, &out_v);
        for (0..ratio) |r| {
            for (0..kv_width) |i| {
                const want_k = switch (prec) {
                    .f32 => k[i],
                    .f16 => @as(f32, @as(f16, @floatCast(k[i]))),
                    .fp8_e4m3 => quant_decode.fp8E4m3Decode(quant_encode.fp8E4m3Encode(k[i])),
                    .q8_0 => unreachable,
                };
                try std.testing.expectEqual(want_k, out_k[r * kv_width + i]);
            }
        }
    }
}
