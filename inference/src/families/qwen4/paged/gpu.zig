//! Isolated Metal paged KV state for Qwen4 (`kv_paging.mode == .memory`
//! and later `.ssd`).
//!
//! Owns the per-QSA-layer bounded GPU LRU page pools (`pool_buf`), trailing
//! partial-block buffers (`tail_buf`), shared `slot_table` buffers read
//! directly by `sparse_paged.metal`, previous-step index queries (`prev_q_buf`),
//! and the cold backing `Store`. Default runs (`Plan.paged == null`) allocate
//! none of this state and execute zero paged code.
const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("../model.zig");
const metal = @import("../../../gpu/metal/root.zig");
const cpu = @import("../../../cpu/root.zig");
const session = @import("../../../core/runtime/session.zig");
const config_mod = @import("config.zig");
const store_mod = @import("store.zig");
const pool_mod = @import("pool.zig");
const index_overlay = @import("index_overlay.zig");
const paged_cpu = @import("cpu.zig");

const Buffer = metal.Buffer;

pub const paged_layers = paged_cpu.paged_layers;
pub const ratio = paged_cpu.ratio;
pub const budget = paged_cpu.budget;
pub const kv_width = paged_cpu.kv_width;
pub const index_query_width = paged_cpu.index_query_width;
pub const prefetch_blend_alpha = paged_cpu.prefetch_blend_alpha;

/// Per-QSA-layer GPU paged buffers and LRU pool state.
pub const Layer = struct {
    pool: pool_mod.LayerPool,
    /// Resident physical pages on GPU (`[slot_count][page_bytes]`, StorageModeShared).
    pool_buf: Buffer,
    /// Trailing incomplete block (`[page_bytes]`, StorageModeShared).
    tail_buf: Buffer,
    /// Shared `logical_block -> physical_slot` table (`[max_blocks] u32`).
    slot_table_buf: Buffer,
    /// Previous token's actual layer-L index query (`[index_query_width] f32`).
    prev_q_buf: Buffer,
    has_prev_q: bool = false,
    /// Block completed during the current single-token decode step, flushed to
    /// `Store` once the command buffer completes.
    pending_write: ?struct { block_id: u32, slot: u32 } = null,
    /// True when layer L ran sparse reselection during the current decode step.
    pending_touch: bool = false,
};

/// Isolated GPU paged state owned by `qwen4/gpu.Plan` when `kv_paging` is enabled.
pub const State = struct {
    alloc: Allocator,
    backend: *metal.Backend,
    cfg: config_mod.Config,
    precision: session.Precision,
    page_bytes: usize,
    max_blocks: usize,
    slot_count: usize,
    store: store_mod.Store,
    has_overlay: bool = false,
    overlay_digest: [32]u8 = undefined,
    overlay_matrices: [paged_layers]cpu.Matrix = undefined,
    overlay_buffers: [paged_layers]Buffer = undefined,
    layers: [paged_layers]Layer,
    /// Scratch buffers for L-3 prefetch without clobbering layer L-3 activations.
    early_input: Buffer,
    early_alpha: Buffer,
    early_q: Buffer,
    pref_list: Buffer,
    /// Per-layer selected block lists for decode-step LRU touches (`[paged_layers][budget] u32`).
    layer_lists: Buffer,
    /// Host scratch for miss batches and prefill sub-batch block deduplication.
    fetches: std.ArrayList(store_mod.Fetch),
    sub_blocks: std.ArrayList(u32),
    block_seen: []u32,
    seen_gen: u32 = 1,

    pub fn init(
        alloc: Allocator,
        io: std.Io,
        backend: *metal.Backend,
        cfg: config_mod.Config,
        capacity: usize,
        precision: session.Precision,
        override_slots: ?usize,
    ) !*State {
        if (cfg.mode != .memory) return error.UnsupportedConfiguration;
        try cfg.validate();
        const pb = try paged_cpu.pageBytes(precision);
        const max_blocks = capacity / ratio;
        const min_slots = budget + 2;
        const slots = pool_mod.slotsPerLayer(cfg.cache_mb, paged_layers, pb, max_blocks, min_slots, override_slots);

        const self = try alloc.create(State);
        errdefer alloc.destroy(self);

        const mem_store = try store_mod.MemoryStore.init(alloc, paged_layers, max_blocks, pb);
        const store = mem_store.store();
        errdefer store.deinit();

        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();

        // Copy optional index_overlay tensors into page-aligned shared GPU
        // buffers so Metal's specialized BF16/F16/F32 matvec/matmul kernels
        // always see aligned offsets regardless of safetensors header length.
        var has_overlay = false;
        var overlay_digest: [32]u8 = undefined;
        var overlay_matrices: [paged_layers]cpu.Matrix = undefined;
        var overlay_buffers: [paged_layers]Buffer = undefined;
        if (cfg.index_overlay) |path| {
            var ovl = try index_overlay.Overlay.open(alloc, io, path);
            defer ovl.deinit();
            has_overlay = true;
            overlay_digest = ovl.digest;
            for (0..paged_layers) |g| {
                const m = ovl.matrices[g];
                const buf = try created.create(m.bytes.len);
                @memcpy(buf.host[0..m.bytes.len], m.bytes);
                overlay_buffers[g] = buf;
                overlay_matrices[g] = .{
                    .columns = m.columns,
                    .rows = m.rows,
                    .encoding = m.encoding,
                    .bytes = buf.host[0..m.bytes.len],
                    .lora = null,
                };
            }
        }

        var init_layers: usize = 0;
        errdefer for (self.layers[0..init_layers]) |*l| l.pool.deinit();

        const pool_buf_bytes = slots * pb;
        const slot_table_bytes = @max(@as(usize, 4), max_blocks * 4);
        for (&self.layers) |*l| {
            const pool_buf = try created.create(pool_buf_bytes);
            const tail_buf = try created.create(pb);
            const slot_table_buf = try created.create(slot_table_bytes);
            const prev_q_buf = try created.create(index_query_width * 4);
            const slot_slice: []u32 = if (max_blocks > 0)
                @as([*]u32, @ptrCast(@alignCast(slot_table_buf.host)))[0..max_blocks]
            else
                &.{};
            const lp = try pool_mod.LayerPool.init(alloc, max_blocks, slots, cfg.read_target, slot_slice);
            l.* = .{
                .pool = lp,
                .pool_buf = pool_buf,
                .tail_buf = tail_buf,
                .slot_table_buf = slot_table_buf,
                .prev_q_buf = prev_q_buf,
                .has_prev_q = false,
                .pending_write = null,
                .pending_touch = false,
            };
            init_layers += 1;
        }

        const early_input = try created.create(model.hidden * 4);
        const early_alpha = try created.create(model.streams * 4);
        const early_q = try created.create(index_query_width * 4);
        const pref_list = try created.create(budget * 4);
        const layer_lists = try created.create(paged_layers * budget * 4);

        const block_seen = try alloc.alloc(u32, @max(1, max_blocks));
        errdefer alloc.free(block_seen);
        @memset(block_seen, 0);

        self.alloc = alloc;
        self.backend = backend;
        self.cfg = cfg;
        self.precision = precision;
        self.page_bytes = pb;
        self.max_blocks = max_blocks;
        self.slot_count = slots;
        self.store = store;
        self.has_overlay = has_overlay;
        self.overlay_digest = overlay_digest;
        self.overlay_matrices = overlay_matrices;
        self.overlay_buffers = overlay_buffers;
        self.early_input = early_input;
        self.early_alpha = early_alpha;
        self.early_q = early_q;
        self.pref_list = pref_list;
        self.layer_lists = layer_lists;
        self.fetches = .empty;
        self.sub_blocks = .empty;
        self.block_seen = block_seen;
        self.seen_gen = 1;
        return self;
    }

    pub fn deinit(self: *State) void {
        const alloc = self.alloc;
        const b = self.backend;
        self.fetches.deinit(alloc);
        self.sub_blocks.deinit(alloc);
        alloc.free(self.block_seen);
        b.release(self.layer_lists) catch {};
        b.release(self.pref_list) catch {};
        b.release(self.early_q) catch {};
        b.release(self.early_alpha) catch {};
        b.release(self.early_input) catch {};
        for (&self.layers) |*l| {
            l.pool.deinit();
            b.release(l.prev_q_buf) catch {};
            b.release(l.slot_table_buf) catch {};
            b.release(l.tail_buf) catch {};
            b.release(l.pool_buf) catch {};
        }
        if (self.has_overlay) {
            for (0..paged_layers) |g| b.release(self.overlay_buffers[g]) catch {};
        }
        self.store.deinit();
        alloc.destroy(self);
    }

    pub const OverlayWeight = struct { buffer: Buffer, matrix: cpu.Matrix };

    pub fn overlayWeight(self: *const State, qsa_idx: usize) ?OverlayWeight {
        if (!self.has_overlay) return null;
        std.debug.assert(qsa_idx < paged_layers);
        return .{ .buffer = self.overlay_buffers[qsa_idx], .matrix = self.overlay_matrices[qsa_idx] };
    }

    pub fn overlayDigest(self: *const State) ?[32]u8 {
        return if (self.has_overlay) self.overlay_digest else null;
    }

    pub fn reset(self: *State) void {
        self.store.reset();
        for (&self.layers) |*l| {
            l.pool.reset();
            @memset(l.pool_buf.host[0..l.pool_buf.len], 0);
            @memset(l.tail_buf.host[0..l.tail_buf.len], 0);
            @memset(l.prev_q_buf.host[0..l.prev_q_buf.len], 0);
            l.has_prev_q = false;
            l.pending_write = null;
            l.pending_touch = false;
        }
        self.fetches.clearRetainingCapacity();
        self.sub_blocks.clearRetainingCapacity();
    }

    /// Total GPU-resident buffer bytes held by the paged pool and tables.
    pub fn gpuBytes(self: *const State) u64 {
        var total: u64 = self.early_input.len + self.early_alpha.len + self.early_q.len + self.pref_list.len + self.layer_lists.len;
        for (&self.layers) |*l| {
            total += l.pool_buf.len + l.tail_buf.len + l.slot_table_buf.len + l.prev_q_buf.len;
        }
        if (self.has_overlay) {
            for (self.overlay_buffers) |buf| total += buf.len;
        }
        return total;
    }

    /// Aggregates paging statistics across all QSA layers.
    pub fn totalStats(self: *const State) pool_mod.Stats {
        var total: pool_mod.Stats = .{};
        for (&self.layers) |*l| total.add(l.pool.stats);
        return total;
    }

    /// Returns the slice of `layer_lists` for QSA layer `qsa_idx`.
    pub fn layerListBuf(self: *const State, qsa_idx: usize) Buffer {
        return self.layer_lists.slice(qsa_idx * budget * 4, budget * 4);
    }

    /// Host view of `pref_list` (`[budget] u32`).
    pub fn prefListHost(self: *const State) []const u32 {
        return @as([*]const u32, @ptrCast(@alignCast(self.pref_list.host)))[0..budget];
    }

    /// Host view of QSA layer `qsa_idx`'s selected list (`[budget] u32`).
    pub fn layerListHost(self: *const State, qsa_idx: usize) []const u32 {
        const buf = self.layerListBuf(qsa_idx);
        return @as([*]const u32, @ptrCast(@alignCast(buf.host)))[0..budget];
    }

    /// Host-side miss resolution after L-3 prefetch commit: pins resident hits,
    /// allocates LRU slots for misses, reads cold blocks from `Store` directly
    /// into `pool_buf`, and (when `(position + 1) % ratio == 0`) also reserves
    /// a pinned slot for the block completing at layer L.
    pub fn resolvePrefetchAndReserve(
        self: *State,
        qsa_idx: usize,
        position: usize,
        did_prefetch: bool,
    ) !void {
        const l = &self.layers[qsa_idx];
        if (did_prefetch) {
            const pref = self.prefListHost();
            _ = try l.pool.prepareBatch(pref, &self.fetches, self.alloc, true);
            try self.store.readBlocks(qsa_idx, self.fetches.items, l.pool_buf.host[0..l.pool_buf.len], self.page_bytes);
        }
        if ((position + 1) % ratio == 0) {
            const b_new: u32 = @intCast(position / ratio);
            if (!did_prefetch) l.pool.beginStep();
            const res = try l.pool.insertPinned(b_new);
            l.pending_write = .{ .block_id = b_new, .slot = res.slot };
        } else {
            l.pending_write = null;
        }
    }

    /// Finalizes a single-token decode step after the command buffer completes:
    /// persists any newly completed block to `Store` and updates LRU order for
    /// each layer's reselected blocks.
    pub fn finishDecodeStep(self: *State) !void {
        for (&self.layers, 0..) |*l, g| {
            if (l.pending_write) |pw| {
                const page = l.pool_buf.host[@as(usize, pw.slot) * self.page_bytes ..][0..self.page_bytes];
                try self.store.writeBlock(g, pw.block_id, page);
                l.pool.stats.prefill_blocks += 1;
                l.pending_write = null;
            }
            if (l.pending_touch) {
                l.pool.touchSelected(self.layerListHost(g));
                l.pending_touch = false;
            }
        }
    }

    /// Clears pending decode flags on a failed/discarded step.
    pub fn discardPending(self: *State) void {
        for (&self.layers) |*l| {
            l.pending_write = null;
            l.pending_touch = false;
        }
    }

    /// Allocates pool slots for every block in `[before, after)` completed by
    /// a prefill chunk so `pagedKvWrite` can pack them into `pool_buf`.
    pub fn reservePrefillBlocks(self: *State, qsa_idx: usize, before: usize, after: usize) !void {
        const l = &self.layers[qsa_idx];
        l.pool.beginStep();
        for (before..after) |b| {
            _ = try l.pool.insertPinned(@intCast(b));
        }
    }

    /// Persists completed blocks `[before, after)` from `pool_buf` to `Store`
    /// after a prefill chunk's `pagedKvWrite` command buffer completes.
    pub fn flushPrefillBlocks(self: *State, qsa_idx: usize, before: usize, after: usize) !void {
        const l = &self.layers[qsa_idx];
        for (before..after) |b| {
            const slot = l.pool.slotOf(@intCast(b)) orelse return error.MissingBlock;
            const page = l.pool_buf.host[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
            try self.store.writeBlock(qsa_idx, @intCast(b), page);
            l.pool.stats.prefill_blocks += 1;
        }
    }

    /// Packs the largest prefix of prefill rows `start_row .. end_row` (at most
    /// `max_rows` rows) whose union of needed complete blocks fits within
    /// `slot_count`, loads any missing blocks from `Store` into `pool_buf`, and
    /// returns the exclusive end row index `next_row > start_row`.
    pub fn loadPrefillSubBatch(
        self: *State,
        qsa_idx: usize,
        position: usize,
        count: usize,
        start_row: usize,
        max_rows: usize,
        lists_host: []const u32,
        complete_total: usize,
    ) !usize {
        const l = &self.layers[qsa_idx];
        self.sub_blocks.clearRetainingCapacity();
        self.seen_gen +%= 1;
        if (self.seen_gen == 0) {
            @memset(self.block_seen, 0);
            self.seen_gen = 1;
        }
        const gen = self.seen_gen;
        const limit_row = @min(count, start_row + max_rows);
        var end_row = start_row;

        while (end_row < limit_row) : (end_row += 1) {
            const n = position + end_row + 1;
            const complete = n / ratio;
            const need_tail_block = (n % ratio != 0) and (complete < complete_total);
            // Count how many NEW unique blocks this row would add.
            var extra: usize = 0;
            if (complete <= budget) {
                for (0..complete) |b| {
                    if (self.block_seen[b] != gen) extra += 1;
                }
            } else {
                const row_list = lists_host[end_row * budget ..][0..budget];
                for (row_list) |b| {
                    if (b >= self.max_blocks) return error.InvalidShape;
                    if (self.block_seen[b] != gen) extra += 1;
                }
            }
            if (need_tail_block and self.block_seen[complete] != gen) extra += 1;

            if (end_row > start_row and self.sub_blocks.items.len + extra > self.slot_count) break;

            if (complete <= budget) {
                for (0..complete) |b| {
                    if (self.block_seen[b] != gen) {
                        self.block_seen[b] = gen;
                        try self.sub_blocks.append(self.alloc, @intCast(b));
                    }
                }
            } else {
                const row_list = lists_host[end_row * budget ..][0..budget];
                for (row_list) |b| {
                    if (self.block_seen[b] != gen) {
                        self.block_seen[b] = gen;
                        try self.sub_blocks.append(self.alloc, b);
                    }
                }
            }
            if (need_tail_block and self.block_seen[complete] != gen) {
                self.block_seen[complete] = gen;
                try self.sub_blocks.append(self.alloc, @intCast(complete));
            }
        }
        std.debug.assert(end_row > start_row);
        _ = try l.pool.prepareBatch(self.sub_blocks.items, &self.fetches, self.alloc, false);
        try self.store.readBlocks(qsa_idx, self.fetches.items, l.pool_buf.host[0..l.pool_buf.len], self.page_bytes);
        return end_row;
    }
};
