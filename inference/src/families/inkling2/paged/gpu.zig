//! Isolated Metal paged KV state for Inkling 2 (`kv_paging.mode == .memory`
//! and `.ssd`).
//!
//! Owns the per-global-layer bounded GPU LRU page pools (`pool_buf`), trailing
//! partial-block buffers (`tail_buf`), `[K_min | K_max]` training-free block
//! key summaries (`block_keys_buf`), shared `slot_table` buffers read directly
//! by `sparse_paged.metal`, previous-step queries/sinks (`prev_q_buf`,
//! `prev_sinks_buf`), the `MTLSharedEvent` + persistent async overlap
//! coordinator for zero-bubble L-3 -> L decode/verify prefetching, and the
//! cold backing `Store`. Default runs (`Plan.paged == null`) allocate none of
//! this state and execute zero paged code.
const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("../model.zig");
const metal = @import("../../../gpu/metal/root.zig");
const session = @import("../../../core/runtime/session.zig");
const config_mod = @import("config.zig");
const store_mod = @import("../../../core/runtime/kv_paging_store.zig");
const pool_mod = @import("../../../core/runtime/kv_paging_pool.zig");

const Buffer = metal.Buffer;

pub const paged_layers = config_mod.paged_layers;
pub const block_tokens = config_mod.block_tokens;
pub const pinned_initial = config_mod.pinned_initial;
pub const pinned_recent = config_mod.pinned_recent;
pub const budget = config_mod.budget;
pub const prefetch_blend_alpha = config_mod.prefetch_blend_alpha;
pub const kv_width = model.kv_width;
pub const query_width = model.query_width;
pub const heads = model.heads;
pub const max_verify_rows = metal.Backend.verify_max_rows;

/// Metadata for an in-flight paged verify batch settled in `finishVerifyStep`.
pub const PendingVerify = struct {
    start_pos: usize,
    count: usize,
    before: usize,
    after: usize,
    did_select: bool,
};

/// Per-global-layer GPU paged buffers and LRU pool state.
pub const Layer = struct {
    pool: pool_mod.LayerPool,
    /// Resident physical pages on GPU (`[slot_count][page_bytes]`, StorageModeShared).
    pool_buf: Buffer,
    /// Trailing incomplete block (`[page_bytes]`, StorageModeShared).
    tail_buf: Buffer,
    /// Training-free `[K_min | K_max]` summaries (`[max_blocks][block_key_bytes]`).
    block_keys_buf: Buffer,
    /// Shared `logical_block -> physical_slot` table (`[max_blocks] u32`).
    slot_table_buf: Buffer,
    /// Previous token's clipped + log-scaled layer-L query (`[query_width] f32`).
    prev_q_buf: Buffer,
    /// Previous token's layer-L attention sinks (`[heads] f32`).
    prev_sinks_buf: Buffer,
    /// Per-row queries and sinks from active verify batch.
    verify_q_buf: Buffer,
    verify_sinks_buf: Buffer,
    has_prev_q: bool = false,
    /// Block completed during the current single-token decode step, flushed to
    /// `Store` once the command buffer completes.
    pending_write: ?struct { block_id: u32, slot: u32 } = null,
    /// True when layer L ran sparse reselection during the current decode step.
    pending_touch: bool = false,
    /// Active paged verify batch awaiting settlement (`replayRows` or `recoverCommitPropose`).
    pending_verify: ?PendingVerify = null,
};

/// One async L-3 -> L prefetch segment scheduled within a decode or verify command buffer.
const StepSegment = struct {
    g: usize = 0,
    sig_val: u64 = 0,
    wait_val: u64 = 0,
    position: usize = 0,
    count: usize = 1,
    is_verify: bool = false,
};

/// Isolated GPU paged state owned by `inkling2/gpu.Plan` when `kv_paging` is enabled.
pub const State = struct {
    alloc: Allocator,
    io: std.Io,
    backend: *metal.Backend,
    cfg: config_mod.Config,
    precision: session.Precision,
    page_bytes: usize,
    block_key_bytes: usize,
    max_blocks: usize,
    slot_count: usize,
    score_rows: usize,
    cache_dir: ?[]u8 = null,
    /// Single contiguous GPU pool backing all `paged_layers` slices. During
    /// decode each layer uses its own slice; during layer-grouped prefill the
    /// single active global layer borrows the full `paged_layers * slot_count`.
    pool_storage: Buffer,
    store: store_mod.Store,
    event: metal.Event,
    event_val: u64 = 0,
    layers: [paged_layers]Layer,
    /// Scratch buffers for L-3 early prefetch without clobbering layer L-3 state.
    early_in: Buffer,
    early_msg: Buffer,
    early_q: Buffer,
    early_sinks: Buffer,
    /// Block score staging (`[score_rows][max_blocks] f32`).
    block_scores: Buffer,
    /// Prefill chunk block lists (`[chunk][budget] u32`).
    chunk_lists: Buffer,
    /// Per-layer L-3 prefetch block lists (`[paged_layers][budget] u32`).
    pref_lists: Buffer,
    /// Per-layer selected block lists for decode-step LRU touches (`[paged_layers][budget] u32`).
    layer_lists: Buffer,
    /// Per-layer selected block lists for verify batches (`[paged_layers][max_verify_rows][budget] u32`).
    verify_lists: Buffer,
    /// Host scratch for miss batches and prefill sub-batch block deduplication.
    fetches: std.ArrayList(store_mod.Fetch),
    sub_blocks: std.ArrayList(u32),
    block_seen: []u32,
    seen_gen: u32 = 1,
    /// Async L-3 -> L coordinator state for single-CB decode/verify overlap.
    step_segments: [paged_layers]StepSegment = @splat(.{}),
    step_wait_vals: [paged_layers]u64 = @splat(0),
    step_count: usize = 0,
    step_end_val: u64 = 0,
    step_err: ?anyerror = null,
    step_abort: std.atomic.Value(bool) = .init(false),
    io_ns: u64 = 0,
    coord_mutex: std.Io.Mutex = .init,
    coord_cond: std.Io.Condition = .init,
    coord_gen: u64 = 0,
    coord_busy: bool = false,
    coord_stop: bool = false,
    coord_thread: ?std.Thread = null,

    pub fn init(
        alloc: Allocator,
        io: std.Io,
        backend: *metal.Backend,
        cfg: config_mod.Config,
        capacity: usize,
        chunk: usize,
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
        // Bound `block_scores` to <= 64 MiB while scoring at least `max_verify_rows` rows at once.
        const max_score_rows: usize = if (max_blocks > 0) @max(max_verify_rows, @min(chunk, (64 * 1024 * 1024) / (max_blocks * 4))) else chunk;
        const score_rows = @max(1, @min(@max(chunk, max_verify_rows), max_score_rows));

        const self = try alloc.create(State);
        errdefer alloc.destroy(self);

        const cache_dir_copy: ?[]u8 = if (cache_dir) |d| try alloc.dupe(u8, d) else null;
        errdefer if (cache_dir_copy) |d| alloc.free(d);

        const store = switch (cfg.mode) {
            .memory => (try store_mod.MemoryStore.init(alloc, paged_layers, max_blocks, pb)).store(),
            .ssd => (try store_mod.SsdStore.init(alloc, io, cache_dir_copy, paged_layers, max_blocks, pb)).store(),
            .off => unreachable,
        };
        errdefer store.deinit();

        const event = try backend.eventCreate();
        errdefer backend.eventDestroy(event);

        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();

        var init_layers: usize = 0;
        errdefer for (self.layers[0..init_layers]) |*l| l.pool.deinit();

        const pool_buf_bytes = slots * pb;
        const pool_storage = try created.create(paged_layers * pool_buf_bytes);
        const slot_table_bytes = @max(@as(usize, 4), max_blocks * 4);
        const keys_bytes = @max(@as(usize, kb), max_blocks * kb);
        for (&self.layers, 0..) |*l, g| {
            const pool_buf = pool_storage.slice(g * pool_buf_bytes, pool_buf_bytes);
            const tail_buf = try created.create(pb);
            const block_keys_buf = try created.create(keys_bytes);
            const slot_table_buf = try created.create(slot_table_bytes);
            const prev_q_buf = try created.create(query_width * 4);
            const prev_sinks_buf = try created.create(heads * 4);
            const verify_q_buf = try created.create(max_verify_rows * query_width * 4);
            const verify_sinks_buf = try created.create(max_verify_rows * heads * 4);
            const slot_slice: []u32 = if (max_blocks > 0)
                @as([*]u32, @ptrCast(@alignCast(slot_table_buf.host)))[0..max_blocks]
            else
                &.{};
            const lp = try pool_mod.LayerPool.init(alloc, max_blocks, slots, cfg.read_target, slot_slice);
            l.* = .{
                .pool = lp,
                .pool_buf = pool_buf,
                .tail_buf = tail_buf,
                .block_keys_buf = block_keys_buf,
                .slot_table_buf = slot_table_buf,
                .prev_q_buf = prev_q_buf,
                .prev_sinks_buf = prev_sinks_buf,
                .verify_q_buf = verify_q_buf,
                .verify_sinks_buf = verify_sinks_buf,
                .has_prev_q = false,
                .pending_write = null,
                .pending_touch = false,
                .pending_verify = null,
            };
            init_layers += 1;
        }

        const early_in = try created.create(model.embedding * 4);
        const early_msg = try created.create(model.embedding * 4);
        const early_q = try created.create(query_width * 4);
        const early_sinks = try created.create(heads * 4);
        const block_scores = try created.create(@max(@as(usize, 4), score_rows * @max(1, max_blocks) * 4));
        const chunk_lists = try created.create(@max(chunk, max_verify_rows) * budget * 4);
        const pref_lists = try created.create(paged_layers * budget * 4);
        const layer_lists = try created.create(paged_layers * budget * 4);
        const verify_lists = try created.create(paged_layers * max_verify_rows * budget * 4);

        const block_seen = try alloc.alloc(u32, @max(1, max_blocks));
        errdefer alloc.free(block_seen);
        @memset(block_seen, 0);

        self.alloc = alloc;
        self.io = io;
        self.backend = backend;
        self.cfg = cfg;
        self.precision = precision;
        self.page_bytes = pb;
        self.block_key_bytes = kb;
        self.max_blocks = max_blocks;
        self.slot_count = slots;
        self.score_rows = score_rows;
        self.cache_dir = cache_dir_copy;
        self.pool_storage = pool_storage;
        self.store = store;
        self.event = event;
        self.event_val = 0;
        self.early_in = early_in;
        self.early_msg = early_msg;
        self.early_q = early_q;
        self.early_sinks = early_sinks;
        self.block_scores = block_scores;
        self.chunk_lists = chunk_lists;
        self.pref_lists = pref_lists;
        self.layer_lists = layer_lists;
        self.verify_lists = verify_lists;
        self.fetches = .empty;
        self.sub_blocks = .empty;
        self.block_seen = block_seen;
        self.seen_gen = 1;
        self.step_segments = @splat(.{});
        self.step_wait_vals = @splat(0);
        self.step_count = 0;
        self.step_end_val = 0;
        self.step_err = null;
        self.step_abort = .init(false);
        self.io_ns = 0;
        self.coord_mutex = .init;
        self.coord_cond = .init;
        self.coord_gen = 0;
        self.coord_busy = false;
        self.coord_stop = false;
        self.coord_thread = null;
        return self;
    }

    pub fn deinit(self: *State) void {
        self.abortAsyncStep();
        if (self.coord_thread) |t| {
            self.coord_mutex.lockUncancelable(self.io);
            self.coord_stop = true;
            self.coord_cond.broadcast(self.io);
            self.coord_mutex.unlock(self.io);
            t.join();
            self.coord_thread = null;
        }
        const alloc = self.alloc;
        self.backend.eventDestroy(self.event);
        alloc.free(self.block_seen);
        self.sub_blocks.deinit(alloc);
        self.fetches.deinit(alloc);
        for (&self.layers) |*l| l.pool.deinit();
        self.store.deinit();
        if (self.cache_dir) |d| alloc.free(d);
        alloc.destroy(self);
    }

    pub fn reset(self: *State) void {
        self.abortAsyncStep();
        self.store.reset();
        self.io_ns = 0;
        for (&self.layers) |*l| {
            l.pool.reset();
            @memset(l.tail_buf.host[0..self.page_bytes], 0);
            @memset(l.prev_q_buf.floats()[0..query_width], 0);
            @memset(l.prev_sinks_buf.floats()[0..heads], 0);
            l.has_prev_q = false;
            l.pending_write = null;
            l.pending_touch = false;
            l.pending_verify = null;
        }
        self.fetches.clearRetainingCapacity();
        self.sub_blocks.clearRetainingCapacity();
    }

    /// Total GPU buffer bytes owned by the paged KV pools, block-key summaries,
    /// slot tables, and scratch lists.
    pub fn gpuBytes(self: *const State) u64 {
        var total: u64 = self.pool_storage.len +
            self.early_in.len + self.early_msg.len + self.early_q.len + self.early_sinks.len +
            self.block_scores.len + self.chunk_lists.len +
            self.pref_lists.len + self.layer_lists.len + self.verify_lists.len;
        for (&self.layers) |*l| {
            total += l.tail_buf.len + l.block_keys_buf.len + l.slot_table_buf.len +
                l.prev_q_buf.len + l.prev_sinks_buf.len +
                l.verify_q_buf.len + l.verify_sinks_buf.len;
        }
        return total;
    }

    pub fn totalPoolSlots(self: *const State) usize {
        return paged_layers * self.slot_count;
    }

    pub fn totalStats(self: *const State) pool_mod.Stats {
        var total: pool_mod.Stats = .{};
        for (&self.layers) |*l| total.add(l.pool.stats);
        total.bytes_read = self.store.bytesRead();
        total.bytes_written = self.store.bytesWritten();
        total.io_ns = self.io_ns;
        return total;
    }

    pub fn prefListBuf(self: *const State, g: usize) Buffer {
        return self.pref_lists.slice(g * budget * 4, budget * 4);
    }

    pub fn prefListHost(self: *const State, g: usize) []const u32 {
        return @as([*]const u32, @ptrCast(@alignCast(self.pref_lists.host)))[g * budget ..][0..budget];
    }

    pub fn layerListBuf(self: *const State, g: usize) Buffer {
        return self.layer_lists.slice(g * budget * 4, budget * 4);
    }

    pub fn layerListHost(self: *const State, g: usize) []const u32 {
        return @as([*]const u32, @ptrCast(@alignCast(self.layer_lists.host)))[g * budget ..][0..budget];
    }

    pub fn verifyListBuf(self: *const State, g: usize) Buffer {
        const stride = max_verify_rows * budget * 4;
        return self.verify_lists.slice(g * stride, stride);
    }

    pub fn verifyListHost(self: *const State, g: usize, row: usize) []const u32 {
        const base = (g * max_verify_rows + row) * budget;
        return @as([*]const u32, @ptrCast(@alignCast(self.verify_lists.host)))[base..][0..budget];
    }

    pub fn beginAsyncStep(self: *State) void {
        self.step_count = 0;
        @memset(&self.step_wait_vals, 0);
        self.step_err = null;
        self.step_abort.store(false, .release);
    }

    pub fn queueAsyncSegment(self: *State, g: usize, position: usize, count: usize, is_verify: bool) u64 {
        const sig_val = self.event_val + 1;
        const wait_val = self.event_val + 2;
        self.event_val = wait_val;
        self.step_segments[self.step_count] = .{
            .g = g,
            .sig_val = sig_val,
            .wait_val = wait_val,
            .position = position,
            .count = count,
            .is_verify = is_verify,
        };
        self.step_count += 1;
        self.step_wait_vals[g] = wait_val;
        return sig_val;
    }

    pub fn pendingWaitValue(self: *const State, g: usize) u64 {
        return self.step_wait_vals[g];
    }

    pub fn launchAsyncStep(self: *State) !void {
        if (self.step_count == 0) return;
        self.step_end_val = self.event_val;
        if (self.coord_thread == null) {
            self.coord_thread = try std.Thread.spawn(.{}, coordMain, .{self});
        }
        self.coord_mutex.lockUncancelable(self.io);
        self.coord_busy = true;
        self.coord_gen += 1;
        self.coord_cond.signal(self.io);
        self.coord_mutex.unlock(self.io);
    }

    pub fn waitAsyncStep(self: *State) !void {
        self.waitAsyncIdle();
        self.step_count = 0;
        @memset(&self.step_wait_vals, 0);
        if (self.step_err) |err| {
            self.step_err = null;
            return err;
        }
    }

    pub fn abortAsyncStep(self: *State) void {
        self.step_abort.store(true, .release);
        if (self.step_end_val > 0) {
            self.backend.eventSignalCpu(self.event, self.step_end_val) catch {};
        }
        self.waitAsyncIdle();
        self.step_count = 0;
        @memset(&self.step_wait_vals, 0);
        self.step_err = null;
    }

    fn waitAsyncIdle(self: *State) void {
        if (self.coord_thread == null) return;
        self.coord_mutex.lockUncancelable(self.io);
        while (self.coord_busy) {
            self.coord_cond.waitUncancelable(self.io, &self.coord_mutex);
        }
        self.coord_mutex.unlock(self.io);
    }

    fn coordMain(self: *State) void {
        var seen_gen: u64 = 0;
        while (true) {
            self.coord_mutex.lockUncancelable(self.io);
            while (self.coord_gen == seen_gen and !self.coord_stop) {
                self.coord_cond.waitUncancelable(self.io, &self.coord_mutex);
            }
            if (self.coord_stop) {
                self.coord_mutex.unlock(self.io);
                return;
            }
            seen_gen = self.coord_gen;
            const count = self.step_count;
            const end_val = self.step_end_val;
            self.coord_mutex.unlock(self.io);

            for (self.step_segments[0..count]) |seg| {
                const signaled = self.backend.eventWaitCpu(self.event, seg.sig_val, 30_000) catch |err| {
                    if (!self.step_abort.load(.acquire)) {
                        self.step_err = err;
                        self.backend.eventSignalCpu(self.event, end_val) catch {};
                    }
                    break;
                };
                if (self.step_abort.load(.acquire)) break;
                if (!signaled) {
                    self.step_err = error.MetalExecutionFailed;
                    self.backend.eventSignalCpu(self.event, end_val) catch {};
                    break;
                }
                const t0 = std.Io.Clock.awake.now(self.io);
                self.resolvePrefetchAndReserveRange(seg.g, seg.position, seg.count, true, seg.is_verify) catch |err| {
                    self.step_err = err;
                    self.backend.eventSignalCpu(self.event, end_val) catch {};
                    break;
                };
                const t1 = std.Io.Clock.awake.now(self.io);
                if (t1.nanoseconds > t0.nanoseconds) {
                    self.io_ns += @intCast(t1.nanoseconds - t0.nanoseconds);
                }
                if (self.step_abort.load(.acquire)) break;
                self.backend.eventSignalCpu(self.event, seg.wait_val) catch |err| {
                    self.step_err = err;
                    break;
                };
            }

            self.coord_mutex.lockUncancelable(self.io);
            self.coord_busy = false;
            self.coord_cond.broadcast(self.io);
            self.coord_mutex.unlock(self.io);
        }
    }

    pub fn resolvePrefetchAndReserveRange(
        self: *State,
        g: usize,
        position: usize,
        count: usize,
        did_prefetch: bool,
        is_verify: bool,
    ) !void {
        const l = &self.layers[g];
        if (did_prefetch) {
            const pref = self.prefListHost(g);
            _ = try l.pool.prepareBatch(pref, &self.fetches, self.alloc, true);
            try self.store.readBlocks(g, self.fetches.items, l.pool_buf.host[0..l.pool_buf.len], self.page_bytes);
        }
        const before = position / block_tokens;
        const after = (position + count) / block_tokens;
        if (after > before) {
            if (!did_prefetch) l.pool.beginStep();
            for (before..after) |b| {
                const res = try l.pool.insertPinned(@intCast(b));
                if (!is_verify) {
                    l.pending_write = .{ .block_id = @intCast(b), .slot = res.slot };
                }
            }
        } else if (!is_verify) {
            l.pending_write = null;
        }
    }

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

    pub fn finishVerifyStep(self: *State, kept: usize) !void {
        // Pre-validate every layer's residency before mutating any layer state.
        for (&self.layers) |*l| {
            const pv = l.pending_verify orelse continue;
            if (kept > pv.count) return error.InvalidShape;
            const end = pv.start_pos + kept;
            const kept_after = end / block_tokens;
            if (end % block_tokens != 0 and kept_after < pv.after) {
                if (l.pool.slotOf(@intCast(kept_after)) == null) return error.MissingBlock;
            }
            for (pv.before..kept_after) |b| {
                if (l.pool.slotOf(@intCast(b)) == null) return error.MissingBlock;
            }
        }
        for (&self.layers, 0..) |*l, g| {
            const pv = l.pending_verify orelse continue;
            l.pending_verify = null;
            const end = pv.start_pos + kept;
            const kept_after = end / block_tokens;

            if (end % block_tokens != 0 and kept_after < pv.after) {
                const slot = l.pool.slotOf(@intCast(kept_after)) orelse return error.MissingBlock;
                @memcpy(
                    l.tail_buf.host[0..self.page_bytes],
                    l.pool_buf.host[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes],
                );
            }
            for (pv.before..kept_after) |b| {
                const slot = l.pool.slotOf(@intCast(b)) orelse return error.MissingBlock;
                const page = l.pool_buf.host[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
                try self.store.writeBlock(g, @intCast(b), page);
                l.pool.stats.prefill_blocks += 1;
            }
            for (kept_after..pv.after) |b| {
                l.pool.invalidate(@intCast(b));
            }
            if (kept > 0) {
                const q_bytes = query_width * 4;
                const s_bytes = heads * 4;
                @memcpy(l.prev_q_buf.host[0..q_bytes], l.verify_q_buf.host[(kept - 1) * q_bytes ..][0..q_bytes]);
                @memcpy(l.prev_sinks_buf.host[0..s_bytes], l.verify_sinks_buf.host[(kept - 1) * s_bytes ..][0..s_bytes]);
                l.has_prev_q = true;
                if (pv.did_select) {
                    for (0..kept) |r| {
                        if ((pv.start_pos + r + 1) / block_tokens > budget) {
                            l.pool.touchSelected(self.verifyListHost(g, r));
                        }
                    }
                }
            }
        }
    }

    pub fn discardPending(self: *State) void {
        self.abortAsyncStep();
        for (&self.layers) |*l| {
            if (l.pending_verify) |pv| {
                for (pv.before..pv.after) |b| l.pool.invalidate(@intCast(b));
                l.pending_verify = null;
            }
            l.pending_write = null;
            l.pending_touch = false;
        }
    }

    pub fn reservePrefillBlocks(self: *State, g: usize, before: usize, after: usize) !void {
        const l = &self.layers[g];
        l.pool.beginStep();
        for (before..after) |b| {
            _ = try l.pool.insertPinned(@intCast(b));
        }
    }

    pub fn flushPrefillBlocks(self: *State, g: usize, before: usize, after: usize) !void {
        const l = &self.layers[g];
        for (before..after) |b| {
            const slot = l.pool.slotOf(@intCast(b)) orelse return error.MissingBlock;
            const page = l.pool_buf.host[@as(usize, slot) * self.page_bytes ..][0..self.page_bytes];
            try self.store.writeBlock(g, @intCast(b), page);
            l.pool.stats.prefill_blocks += 1;
        }
    }

    pub fn loadPrefillSubBatch(
        self: *State,
        g: usize,
        position: usize,
        count: usize,
        start_row: usize,
        max_rows: usize,
        lists_host: []const u32,
        complete_total: usize,
    ) !usize {
        const l = &self.layers[g];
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
            const complete = n / block_tokens;
            const need_tail_block = (n % block_tokens != 0) and (complete < complete_total);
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
        try self.store.readBlocks(g, self.fetches.items, l.pool_buf.host[0..l.pool_buf.len], self.page_bytes);
        return end_row;
    }
};
