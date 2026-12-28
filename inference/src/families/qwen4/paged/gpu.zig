//! Isolated Metal paged KV state for Qwen4 (`kv_paging.mode == .memory`
//! and `.ssd`).
//!
//! Owns the per-QSA-layer bounded GPU LRU page pools (`pool_buf`), trailing
//! partial-block buffers (`tail_buf`), shared `slot_table` buffers read
//! directly by `sparse_paged.metal`, previous-step index queries (`prev_q_buf`),
//! the `MTLSharedEvent` + persistent async overlap coordinator for zero-bubble
//! L-3 -> L decode prefetching, and the cold backing `Store`. Default runs
//! (`Plan.paged == null`) allocate none of this state and execute zero paged
//! code.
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
pub const max_verify_rows = metal.Backend.verify_max_rows;

/// Metadata for an in-flight paged verify batch settled in `finishVerifyStep`.
pub const PendingVerify = struct {
    start_pos: usize,
    count: usize,
    before: usize,
    after: usize,
    did_select: bool,
};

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
    /// Per-row index queries from the active verify batch (`[max_verify_rows][index_query_width] f32`).
    verify_q_buf: Buffer,
    has_prev_q: bool = false,
    /// Block completed during the current single-token decode step, flushed to
    /// `Store` once the command buffer completes.
    pending_write: ?struct { block_id: u32, slot: u32 } = null,
    /// True when layer L ran sparse reselection during the current decode step.
    pending_touch: bool = false,
    /// Active paged verify batch awaiting settlement (`replayRows` or immediate).
    pending_verify: ?PendingVerify = null,
};

/// One async L-3 -> L prefetch segment scheduled within a decode or verify command buffer.
const StepSegment = struct {
    qsa_idx: usize = 0,
    sig_val: u64 = 0,
    wait_val: u64 = 0,
    position: usize = 0,
    count: usize = 1,
    is_verify: bool = false,
};

/// Isolated GPU paged state owned by `qwen4/gpu.Plan` when `kv_paging` is enabled.
pub const State = struct {
    alloc: Allocator,
    io: std.Io,
    backend: *metal.Backend,
    cfg: config_mod.Config,
    precision: session.Precision,
    page_bytes: usize,
    max_blocks: usize,
    slot_count: usize,
    /// Owned copy of the ephemeral SSD cache directory (e.g. `$NUCLIS_HOME/cache/kv`),
    /// reused by layer-grouped prefill for its temporary residual spill file.
    cache_dir: ?[]u8 = null,
    /// Single contiguous GPU pool backing all `paged_layers` slices (`paged_layers
    /// * slot_count * page_bytes`). During decode each layer uses its own slice;
    /// during layer-grouped prefill the single active QSA layer borrows the full
    /// `paged_layers * slot_count` capacity with zero extra RAM allocation.
    pool_storage: Buffer,
    store: store_mod.Store,
    event: metal.Event,
    event_val: u64 = 0,
    has_overlay: bool = false,
    overlay_digest: [32]u8 = undefined,
    overlay_matrices: [paged_layers]cpu.Matrix = undefined,
    overlay_buffers: [paged_layers]Buffer = undefined,
    layers: [paged_layers]Layer,
    /// Scratch buffers for L-3 prefetch without clobbering layer L-3 activations.
    early_input: Buffer,
    early_alpha: Buffer,
    early_q: Buffer,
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
    /// Async L-3 -> L coordinator state for single-CB decode overlap.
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
        precision: session.Precision,
        override_slots: ?usize,
        cache_dir: ?[]const u8,
    ) !*State {
        if (cfg.mode != .memory and cfg.mode != .ssd) return error.UnsupportedConfiguration;
        try cfg.validate();
        const pb = try paged_cpu.pageBytes(precision);
        const max_blocks = capacity / ratio;
        const min_slots = budget + 4;
        const slots = pool_mod.slotsPerLayer(cfg.cache_mb, paged_layers, pb, max_blocks, min_slots, override_slots);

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
        const pool_storage = try created.create(paged_layers * pool_buf_bytes);
        const slot_table_bytes = @max(@as(usize, 4), max_blocks * 4);
        for (&self.layers, 0..) |*l, g| {
            const pool_buf = pool_storage.slice(g * pool_buf_bytes, pool_buf_bytes);
            const tail_buf = try created.create(pb);
            const slot_table_buf = try created.create(slot_table_bytes);
            const prev_q_buf = try created.create(index_query_width * 4);
            const verify_q_buf = try created.create(max_verify_rows * index_query_width * 4);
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
                .verify_q_buf = verify_q_buf,
                .has_prev_q = false,
                .pending_write = null,
                .pending_touch = false,
                .pending_verify = null,
            };
            init_layers += 1;
        }

        const early_input = try created.create(model.hidden * 4);
        const early_alpha = try created.create(model.streams * 4);
        const early_q = try created.create(index_query_width * 4);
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
        self.max_blocks = max_blocks;
        self.slot_count = slots;
        self.cache_dir = cache_dir_copy;
        self.pool_storage = pool_storage;
        self.store = store;
        self.event = event;
        self.event_val = 0;
        self.has_overlay = has_overlay;
        self.overlay_digest = overlay_digest;
        self.overlay_matrices = overlay_matrices;
        self.overlay_buffers = overlay_buffers;
        self.early_input = early_input;
        self.early_alpha = early_alpha;
        self.early_q = early_q;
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
        const b = self.backend;
        b.eventDestroy(self.event);
        self.fetches.deinit(alloc);
        self.sub_blocks.deinit(alloc);
        alloc.free(self.block_seen);
        b.release(self.verify_lists) catch {};
        b.release(self.layer_lists) catch {};
        b.release(self.pref_lists) catch {};
        b.release(self.early_q) catch {};
        b.release(self.early_alpha) catch {};
        b.release(self.early_input) catch {};
        for (&self.layers) |*l| {
            l.pool.deinit();
            b.release(l.verify_q_buf) catch {};
            b.release(l.prev_q_buf) catch {};
            b.release(l.slot_table_buf) catch {};
            b.release(l.tail_buf) catch {};
        }
        b.release(self.pool_storage) catch {};
        if (self.has_overlay) {
            for (0..paged_layers) |g| b.release(self.overlay_buffers[g]) catch {};
        }
        self.store.deinit();
        if (self.cache_dir) |d| alloc.free(d);
        alloc.destroy(self);
    }

    /// Total physical page slots across the unified `pool_storage` buffer
    /// (available to a single active QSA layer during layer-grouped prefill).
    pub fn totalPoolSlots(self: *const State) usize {
        return paged_layers * self.slot_count;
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
        self.abortAsyncStep();
        self.store.reset();
        for (&self.layers) |*l| {
            l.pool.reset();
            @memset(l.pool_buf.host[0..l.pool_buf.len], 0);
            @memset(l.tail_buf.host[0..l.tail_buf.len], 0);
            @memset(l.prev_q_buf.host[0..l.prev_q_buf.len], 0);
            @memset(l.verify_q_buf.host[0..l.verify_q_buf.len], 0);
            l.has_prev_q = false;
            l.pending_write = null;
            l.pending_touch = false;
            l.pending_verify = null;
        }
        self.fetches.clearRetainingCapacity();
        self.sub_blocks.clearRetainingCapacity();
        self.io_ns = 0;
    }

    /// Total GPU-resident buffer bytes held by the paged pool and tables.
    pub fn gpuBytes(self: *const State) u64 {
        var total: u64 = self.early_input.len + self.early_alpha.len + self.early_q.len + self.pref_lists.len + self.layer_lists.len + self.verify_lists.len;
        for (&self.layers) |*l| {
            total += l.pool_buf.len + l.tail_buf.len + l.slot_table_buf.len + l.prev_q_buf.len + l.verify_q_buf.len;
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
        total.bytes_read = self.store.bytesRead();
        total.bytes_written = self.store.bytesWritten();
        total.io_ns = self.io_ns;
        return total;
    }

    /// Returns the slice of `pref_lists` for QSA layer `qsa_idx`.
    pub fn prefListBuf(self: *const State, qsa_idx: usize) Buffer {
        return self.pref_lists.slice(qsa_idx * budget * 4, budget * 4);
    }

    /// Returns the slice of `layer_lists` for QSA layer `qsa_idx`.
    pub fn layerListBuf(self: *const State, qsa_idx: usize) Buffer {
        return self.layer_lists.slice(qsa_idx * budget * 4, budget * 4);
    }

    /// Returns the slice of `verify_lists` for QSA layer `qsa_idx` (`[max_verify_rows][budget] u32`).
    pub fn verifyListBuf(self: *const State, qsa_idx: usize) Buffer {
        return self.verify_lists.slice(qsa_idx * max_verify_rows * budget * 4, max_verify_rows * budget * 4);
    }

    /// Host view of QSA layer `qsa_idx`'s prefetch list (`[budget] u32`).
    pub fn prefListHost(self: *const State, qsa_idx: usize) []const u32 {
        const buf = self.prefListBuf(qsa_idx);
        return @as([*]const u32, @ptrCast(@alignCast(buf.host)))[0..budget];
    }

    /// Host view of QSA layer `qsa_idx`'s selected list (`[budget] u32`).
    pub fn layerListHost(self: *const State, qsa_idx: usize) []const u32 {
        const buf = self.layerListBuf(qsa_idx);
        return @as([*]const u32, @ptrCast(@alignCast(buf.host)))[0..budget];
    }

    /// Host view of QSA layer `qsa_idx`'s selected list for verify row `row`.
    pub fn verifyListHost(self: *const State, qsa_idx: usize, row: usize) []const u32 {
        const buf = self.verifyListBuf(qsa_idx);
        return @as([*]const u32, @ptrCast(@alignCast(buf.host)))[row * budget ..][0..budget];
    }

    /// Registers an L-3 -> L async prefetch segment for QSA layer `qsa_idx`
    /// and returns the event value the GPU should signal after writing
    /// `prefListBuf(qsa_idx)`.
    pub fn queueAsyncSegment(self: *State, qsa_idx: usize, position: usize, count: usize, is_verify: bool) u64 {
        const sig_val = self.event_val + 1;
        const wait_val = self.event_val + 2;
        self.event_val += 2;
        self.step_segments[self.step_count] = .{
            .qsa_idx = qsa_idx,
            .sig_val = sig_val,
            .wait_val = wait_val,
            .position = position,
            .count = count,
            .is_verify = is_verify,
        };
        self.step_count += 1;
        self.step_wait_vals[qsa_idx] = wait_val;
        self.step_end_val = wait_val;
        return sig_val;
    }

    /// Event value layer L must wait on before reading `pool_buf`/`slot_table_buf`,
    /// or null when layer L-3 did not schedule an async prefetch.
    pub fn waitValFor(self: *const State, qsa_idx: usize) ?u64 {
        const v = self.step_wait_vals[qsa_idx];
        return if (v != 0) v else null;
    }

    /// Arms the persistent coordinator thread to service all queued segments
    /// while the main thread blocks inside `Backend.commit()`.
    pub fn launchAsyncStep(self: *State) !void {
        if (self.step_count == 0) return;
        if (self.coord_thread == null) {
            self.coord_thread = try std.Thread.spawn(.{}, coordMain, .{self});
        }
        self.step_err = null;
        self.step_abort.store(false, .release);
        self.coord_mutex.lockUncancelable(self.io);
        self.coord_busy = true;
        self.coord_gen += 1;
        self.coord_cond.signal(self.io);
        self.coord_mutex.unlock(self.io);
    }

    /// Waits for the coordinator thread after `Backend.commit()` returns and
    /// propagates any I/O or pool error captured during overlap.
    pub fn waitAsyncStep(self: *State) !void {
        self.waitAsyncIdle();
        self.step_count = 0;
        @memset(&self.step_wait_vals, 0);
        if (self.step_err) |err| {
            self.step_err = null;
            return err;
        }
    }

    /// Aborts and drains any active async step (error path, `reset`, `deinit`).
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
                self.resolvePrefetchAndReserveRange(seg.qsa_idx, seg.position, seg.count, true, seg.is_verify) catch |err| {
                    self.step_err = err;
                    // Unblock every subsequent GPU wait in this command buffer
                    // so `commit()` returns instead of hanging.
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

    /// Host-side miss resolution after L-3 prefetch signal: pins resident hits,
    /// allocates LRU slots for misses, reads cold blocks from `Store` directly
    /// into `pool_buf`, and reserves pinned slots for every block completed by
    /// `[position, position + count)`.
    pub fn resolvePrefetchAndReserveRange(
        self: *State,
        qsa_idx: usize,
        position: usize,
        count: usize,
        did_prefetch: bool,
        is_verify: bool,
    ) !void {
        const l = &self.layers[qsa_idx];
        if (did_prefetch) {
            const pref = self.prefListHost(qsa_idx);
            _ = try l.pool.prepareBatch(pref, &self.fetches, self.alloc, true);
            try self.store.readBlocks(qsa_idx, self.fetches.items, l.pool_buf.host[0..l.pool_buf.len], self.page_bytes);
        }
        const before = position / ratio;
        const after = (position + count) / ratio;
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

    /// Settles a paged verify batch (`replayRows(kept)` or immediate for
    /// un-drafted `verifyGreedy`): restores `tail_buf` when a rejected draft
    /// promoted and overwrote a partial block, persists blocks completed by
    /// the accepted prefix `[start, start + kept)` to `Store`, invalidates
    /// rejected completed blocks from `pool`, and updates `prev_q_buf` + LRU.
    pub fn finishVerifyStep(self: *State, kept: usize) !void {
        for (&self.layers) |*l| {
            if (l.pending_verify) |pv| {
                if (kept > pv.count) return error.InvalidShape;
            }
        }
        for (&self.layers, 0..) |*l, g| {
            const pv = l.pending_verify orelse continue;
            l.pending_verify = null;
            const end = pv.start_pos + kept;
            const kept_after = end / ratio;

            // If block `kept_after` was completed during the verify batch (and
            // later rejected rows may have overwritten `tail_buf`), its packed
            // page in `pool_buf` still holds the exact accepted rows `0 .. end % ratio`.
            if (end % ratio != 0 and kept_after < pv.after) {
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
            if (pv.did_select and kept > 0) {
                const q_bytes = index_query_width * 4;
                @memcpy(
                    l.prev_q_buf.host[0..q_bytes],
                    l.verify_q_buf.host[(kept - 1) * q_bytes ..][0..q_bytes],
                );
                l.has_prev_q = true;
                for (0..kept) |r| {
                    if ((pv.start_pos + r + 1) / ratio > budget) {
                        l.pool.touchSelected(self.verifyListHost(g, r));
                    }
                }
            }
        }
    }

    /// Clears pending decode/verify flags and unlaunched async segments on a discarded step.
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
