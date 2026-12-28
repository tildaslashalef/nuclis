//! GPU execution of Qwen4 35B-A3B (`model.zig`): the schedule of
//! `cpu.zig`, the CPU reference it is compared against, recorded
//! as one command buffer per token (`step`) and per prompt chunk
//! (`prefill`). Both run `recordLayers`; a step is a one-row chunk, whose
//! projections take the decode matvec. The residual is four streams per
//! row (`Backend.hyperNorm` and its siblings). The engram's table (shard 2)
//! is never wrapped: its rows are hashed and decoded on the CPU into a
//! shared buffer before the command buffer runs. Sparse attention stores
//! each row's raw index key and each completed block's key in the session,
//! whose layout is the CPU runtime's; once a row's complete blocks exceed
//! the budget it scores and selects them on the GPU and attends over the
//! chosen rows. With a drafter the prediction block runs over its own caches
//! in the same session, and a verify batch leaves the recurrent state alone:
//! it tapes what `replayRows` needs to apply the accepted rows.
//! docs/models/qwen4.md § Metal.
//!
//! Ownership: the plan borrows the mapped weights and the `Backend`; it owns
//! the session and the buffers it creates, which the backend releases.
const std = @import("std");
const model = @import("model.zig");
const runtime = @import("cpu.zig");
const weights = @import("../../core/runtime/weights.zig");
const session = @import("../../core/runtime/session.zig");
const sampling = @import("../../text/sampling/root.zig");
const metal = @import("../../gpu/metal/root.zig");
const cpu = @import("../../cpu/root.zig");
const chat_plan = @import("../../blocks/chat_plan.zig");
const Tensor = @import("../../core/formats/gguf.zig").Tensor;
const Observer = runtime.Observer;
const observer_types = @import("../../core/runtime/observer.zig");
const draft_source = @import("../../core/runtime/draft.zig");
const paged_mod = @import("paged/root.zig");
const paged_gpu = paged_mod.gpu;
const paged_pool = paged_mod.pool;
const paged_prefill = paged_mod.prefill;
const Buffer = metal.Buffer;

const hidden = model.hidden;
const residual = model.residual;
const streams = model.streams;
const hs = model.head_size;
const k_used = model.experts_used;
const ff = model.expert_feed_forward;
const vh = model.ssm_value_heads;
const qkv = model.qkv_width;
const inner = model.ssm_inner;
const index_width = model.indexer_head_size;
const mixed_width = @max(model.query_width, inner);
/// A hyper-connection read's mix-down rows with the inject rows (`rank +
/// streams`, 260), padded to the matmul's multiple of 8.
const down_stride = std.mem.alignForward(usize, model.hc_rank + streams, 8);
/// Chunks of at most this many rows run each slot's gathered matvec; longer
/// ones group the slot rows by expert for the gathered tiles. Measured: the
/// matvec leads through 32 rows and ties at 48 (record/qwen4.md).
pub const matvec_expert_rows = 32;
/// The most rows `verifyGreedy` takes in one batch without a drafter.
pub const max_verify_rows = metal.Backend.verify_max_rows;
/// The most rows of a verify batch with one, which are also the tape's.
pub const max_draft_rows = model.max_draft_proposals + 1;
/// Rows of the prediction block one `commit` command buffer takes.
const draft_chunk = 256;
const delta_layers = model.layers - model.layers / 4;
const engram_taps = cpu.engram.history_rows + 1;

/// A DeltaNet layer's tape: `max_draft_rows` rows of convolution inputs,
/// then what `deltaReplay` reads.
const tape_shape: metal.Backend.DeltaRowsShape = .{ .qheads = model.ssm_groups, .vheads = vh, .keys = model.ssm_state, .values = model.ssm_state, .count = 0, .capacity = max_draft_rows, .in_stride = qkv, .gate_stride = vh, .out_stride = inner, .scale = 1.0 / @sqrt(@as(f32, model.ssm_state)) };
const tape_mixed_floats = max_draft_rows * qkv;
const tape_layer_floats = tape_mixed_floats + metal.Backend.deltaTapeFloats(tape_shape);

/// A weight matrix ready for dispatch: its device range and description.
const Weight = struct { buffer: Buffer, matrix: cpu.Matrix };
const ExpertWeight = struct { buffer: Buffer, tensor: cpu.ExpertMatrix };

/// One hyper-connection read's device weights.
const Hyper = struct { norm: Buffer, down: Weight, up: Weight };
const LayerConstants = struct {
    attention_hc: Hyper,
    ffn_hc: Hyper,
    shared_router: Buffer,
    mixer: union(enum) {
        delta_net: struct { conv: Buffer, a: Buffer, dt_bias: Buffer, norm: Buffer },
        sparse_attention: struct { query_norm: Buffer, key_norm: Buffer, index_query_norm: Buffer, index_key_norm: Buffer },
    },
};
/// The prediction block's weights beside its layer's, and its rows.
const Draft = struct {
    enorm: Buffer,
    hnorm: Buffer,
    head: Hyper,
    /// Rows a commit's command buffer takes.
    rows: usize,
    /// The residuals the rows pair with: the host's for a commit, one row
    /// the block's residuals accumulate in for a chain.
    trunk: Buffer,
    /// `eh_proj`'s inputs, `[row][stream][embedding | trunk]`.
    pair: Buffer,
    logits: Buffer,
    /// The DeltaNet layers' tapes in layer order, then the engram's conv
    /// inputs; `engram_history` is the copy a taped batch convolves over.
    tape: Buffer,
    engram_history: Buffer,
};
/// Blocks a row selects past the budget, and the indexer's widths.
const budget = model.top_k / model.compress_ratio;
const ratio = model.compress_ratio;
const index_query_width = model.indexer_heads * index_width;
/// A chunk ending past this many cache rows attends over each row's own
/// selection, 16 rows a dispatch; up to it the masked dense strips are
/// cheaper (docs/benchmarks/record/qwen4.md § Sparse prefill).
const masked_max_rows = 5120;
/// The most score scratch that body gets: a chunk's strips run in groups that
/// fit it, and larger groups were not faster.
const strip_bytes: usize = 64 << 20;
/// The 64×64 tiles up to which a Q8_0 projection of a chunk takes the 32×32
/// tile, which computes the same bits: fewer leave GPU cores idle.
const few_tiles = 128;
/// The most bytes of block scores one dispatch group writes: a chunk's rows
/// are scored and selected in groups that fit.
const score_scratch_bytes: usize = 64 << 20;

/// Up to `most` reader tasks that take one job after another: spawned by the
/// first job of at least `min_items` items, handed every later one, and
/// joined once by `deinit`. `work(job, reader, stride)` takes the job's items
/// `reader, reader + stride, …`. `start` first waits for the readers to be
/// done with the last job, so at most one is in flight; whatever a job
/// borrows must outlive the next `start`, `wait`, or `deinit`. Without an
/// `Io`, or where it has no concurrency, nothing runs and the caller's own
/// work is unaffected. The pool must not move after its first `start`.
fn Readers(comptime Job: type, comptime work: fn (Job, usize, usize) void, comptime most: usize, comptime min_items: usize) type {
    return struct {
        const Self = @This();
        io: ?std.Io,
        mutex: std.Io.Mutex = .init,
        changed: std.Io.Condition = .init,
        job: Job = undefined,
        /// Bumped under `mutex` once per job; each reader takes each one once.
        generation: u64 = 0,
        /// Readers not yet done with the current job.
        busy: usize = 0,
        stopping: bool = false,
        tasks: [most]std.Io.Future(void) = undefined,
        /// Live entries of `tasks`, the readers' stride; set before the first
        /// job is published and fixed until `deinit`.
        spawned: usize = 0,

        /// Waits for the last job, then hands `job` (`items` items) to the
        /// readers, spawning them, one per item up to `most`, the first time.
        fn start(self: *Self, job: Job, items: usize) void {
            self.wait();
            if (items < min_items) return;
            const io = self.io orelse return;
            if (self.spawned == 0) {
                const want = @min(most, items);
                while (self.spawned < want) : (self.spawned += 1) {
                    self.tasks[self.spawned] = io.concurrent(read, .{ self, self.spawned }) catch break;
                }
                if (self.spawned == 0) return;
            }
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.job = job;
            self.generation += 1;
            self.busy = self.spawned;
            self.changed.broadcast(io);
        }

        /// Returns once every reader is done with the last job.
        fn wait(self: *Self) void {
            if (self.spawned == 0) return;
            const io = self.io.?;
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            while (self.busy > 0) self.changed.waitUncancelable(io, &self.mutex);
        }

        /// Stops and joins the readers; a reader inside a job finishes its
        /// share first, one that has not taken it yet skips it.
        fn deinit(self: *Self) void {
            if (self.spawned == 0) return;
            const io = self.io.?;
            self.mutex.lockUncancelable(io);
            self.stopping = true;
            self.changed.broadcast(io);
            self.mutex.unlock(io);
            for (self.tasks[0..self.spawned]) |*task| task.cancel(io);
            self.spawned = 0;
        }

        fn read(self: *Self, reader: usize) void {
            const io = self.io.?;
            var taken: u64 = 0;
            while (true) {
                self.mutex.lockUncancelable(io);
                while (self.generation == taken and !self.stopping) self.changed.waitUncancelable(io, &self.mutex);
                if (self.stopping) {
                    self.mutex.unlock(io);
                    return;
                }
                taken = self.generation;
                const job = self.job;
                const stride = self.spawned;
                self.mutex.unlock(io);
                work(job, reader, stride);
                self.mutex.lockUncancelable(io);
                self.busy -= 1;
                if (self.busy == 0) self.changed.broadcast(io);
                self.mutex.unlock(io);
            }
        }
    };
}

/// Readers touching the engram rows a prompt chunk will gather, so that a
/// table not in the page cache is read many rows at a time: a fault takes
/// one, and the gather alone takes them in turn. Nothing is written and
/// `engramRows` decodes the same rows with or without it, so a reader that
/// does not start costs only time. One `Pool` serves a whole prompt; its
/// `deinit` must run before the table's view or the tokens go away.
const Warm = struct {
    const readers = 32;
    /// Fewer tokens are gathered directly: a step's 16 rows.
    const min_tokens = 16;
    const Job = struct { table: cpu.Matrix, hash: cpu.engram.Hash, tokens: []const u32, history: cpu.engram.History };
    const Pool = Readers(Job, touch, readers, min_tokens);

    fn touch(job: Job, reader: usize, stride: usize) void {
        const row_bytes = job.table.bytes.len / job.table.rows;
        var history = job.history;
        var seen: u8 = 0;
        for (job.tokens, 0..) |token, t| {
            if (t % stride == reader) for (cpu.engram.rows(job.hash, token, history)) |r| {
                if (r >= job.table.rows) continue; // `gather` refuses it
                const start_of: usize = @intCast(r);
                seen +%= job.table.bytes[start_of * row_bytes];
                seen +%= job.table.bytes[(start_of + 1) * row_bytes - 1];
            };
            history = cpu.engram.advance(job.hash, history, token);
        }
        std.mem.doNotOptimizeAway(seen);
    }
};

pub const Plan = struct {
    alloc: std.mem.Allocator,
    /// Runs the readers that warm a prompt's engram rows (`Warm`); null, as
    /// `init` leaves it until the engine sets it, gathers them cold.
    io: ?std.Io,
    backend: *metal.Backend,
    view: weights.View,
    binding: model.Binding,
    state: session.Session,
    state_buffer: Buffer,
    constants: []LayerConstants,
    output_hc: Hyper,
    engram: struct { norm_key: Buffer, norm_query: Buffer, norm_conv: Buffer, conv: Buffer },
    /// (cos, sin) pairs by cache row, `[row][pair]`: a row's own position,
    /// or its three-axis one in a session with image spans (`syncRope`).
    rope_table: Buffer,
    /// Rows of `rope_table` from here on were never written for a span.
    rope_text_from: usize,
    readout: chat_plan.Readout(model.vocabulary, max_draft_rows),
    chunk: usize,
    padded: usize,
    // Activations of up to `padded` rows ([row][feature]); a step uses row 0.
    // Widths in floats per row.
    x: Buffer, // hidden: the embedding rows
    streams_rows: Buffer, // residual
    normalized: Buffer, // residual
    down: Buffer, // down_stride
    alpha: Buffer, // streams
    mix: Buffer, // residual
    input: Buffer, // hidden
    output: Buffer, // hidden
    mixed: Buffer, // qkv
    z: Buffer, // inner
    beta: Buffer, // value heads
    gates: Buffer, // value heads
    convolved: Buffer, // qkv
    mixed_out: Buffer, // max(query, inner)
    /// `deltaChunk`'s token products for one layer's chunk.
    delta_gram: Buffer,
    qg: Buffer, // 2 · query
    q: Buffer, // query
    k: Buffer, // kv
    v: Buffer, // kv
    strips: Buffer,
    partials: Buffer,
    /// Half-precision staging for `fp8_e4m3` materialized prefill chunks
    /// (`total <= masked_max_rows`); null for `f32`/`f16`.
    kv_stage: ?Buffer,
    kv_stage_half: usize,
    index_rows: Buffer, // index width
    /// The indexer's queries, `[row][heads · width]`; with the buffers below
    /// a 4-byte stand-in when the capacity never passes the budget.
    index_query: Buffer,
    /// Block scores for `score_rows` rows, `[row][max_blocks]`.
    block_scores: Buffer,
    /// Each chunk row's chosen blocks, `[row][budget]` u32.
    lists: Buffer,
    /// Each chunk row's block mask, `[row][mask_words]` u32.
    mask: Buffer,
    score_rows: usize,
    max_blocks: usize,
    mask_words: usize,
    router_logits: Buffer, // experts
    indices: Buffer, // k (u32)
    route_weights: Buffer, // k
    expert_lists: Buffer,
    expert_gate: Buffer, // k · ff
    expert_up: Buffer, // k · ff
    expert_out: Buffer, // k · hidden
    shared_gate: Buffer, // ff
    shared_up: Buffer, // ff
    shared_out: Buffer, // hidden
    /// The engram's decoded table rows, written by the CPU before the
    /// command buffer runs.
    engram_rows: Buffer, // engram input
    engram_key: Buffer, // residual
    engram_value: Buffer, // hidden
    engram_query: Buffer, // residual
    engram_gated: Buffer, // residual
    engram_conv_in: Buffer, // residual
    head: Buffer, // hidden
    /// Every layer's routing for one batch (`layers × rows × k` u32),
    /// created when an observer first asks for it.
    expert_tap: ?Buffer,
    tapping: bool,
    /// A verify batch's logits and argmaxes without a drafter, created by
    /// the first one.
    verify_head: ?struct { logits: Buffer, choices: Buffer },
    has_draft: bool,
    draft: ?Draft,
    /// The block's hidden after its head's read, and the trunk residual of
    /// the last committed token, the first proposal's input; 4-byte
    /// stand-ins without a draft.
    draft_h: Buffer,
    draft_pending_h: Buffer,
    /// The token and position of the last proposal's first row while its
    /// input, `draft_pending_h`, and its cache row stand: `commit`'s first.
    draft_seed: ?struct { token: u32, position: usize } = null,
    /// The batch being recorded leaves the recurrent state as it is and
    /// writes the tape.
    taping: bool,
    /// The engram's prior ids after each row of the taped batch.
    taped_ids: [max_draft_rows]cpu.engram.History,
    /// Isolated paged KV state when `kv_paging.mode != .off`; null on default runs.
    paged: ?*paged_gpu.State = null,

    /// `verifyGreedy` runs without a drafter.
    pub const verifies_alone = true;
    /// With one, every verify batch is taped, so a checkpoint before it
    /// need not copy the recurrent state.
    pub const verify_uses_tape = true;

    /// `chunk` bounds a prefill command buffer's rows. `kv`
    /// is the attention caches' precision (`f32`, `f16`, or `fp8_e4m3`);
    /// the index keys and the recurrent state stay F32. A Q8_0 cache is
    /// refused: rounding the keys and values to it moves this model's logits
    /// by half their RMS (docs/models/qwen4.md § Metal). `draft` adds the
    /// prediction block, its caches, and the verify batch's rows and tape.
    pub fn init(alloc: std.mem.Allocator, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool) !Plan {
        return initImpl(alloc, null, backend, view, binding, capacity, chunk, kv, checkpoint, draft, .{}, null, null);
    }

    /// `init` with opt-in paged KV cache (`kv_paging.mode != .off`).
    pub fn initPaged(alloc: std.mem.Allocator, io: std.Io, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Plan {
        if (!kv_paging.isEnabled()) return init(alloc, backend, view, binding, capacity, chunk, kv, checkpoint, draft);
        return initImpl(alloc, io, backend, view, binding, capacity, chunk, kv, checkpoint, draft, kv_paging, override_slots, cache_dir);
    }

    fn initImpl(alloc: std.mem.Allocator, io: ?std.Io, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Plan {
        if (draft and binding.draft == null) return error.NoDraftBlock;
        if (kv == .q8_0) return error.UnsupportedConfiguration;
        if (chunk == 0 or chunk > 4096) return error.InvalidShape;
        const rows = capacity;
        var layouts = runtime.draftLayouts();
        const idx_prec = runtime.indexPrecision(kv);
        for (0..model.blocks) |il| if (il == model.mtp_block or model.isAttention(il)) {
            if (kv_paging.isEnabled() and il != model.mtp_block) {
                layouts[runtime.cacheSlot(il)] = .{ .recurrent = .{ .history = 1, .matrix = 1 } };
            } else {
                layouts[runtime.cacheSlot(il)].attention.precision = kv;
            }
            layouts[runtime.indexSlot(il)].attention.precision = idx_prec;
        };
        const used = if (draft) layouts.len else runtime.indexSlot(model.mtp_block);
        var state = try session.Session.init(alloc, layouts[0..used], rows, checkpoint);
        errdefer state.deinit();
        // The prediction block's constants sit at `mtp_block`.
        const constants = try alloc.alloc(LayerConstants, if (draft) model.blocks else model.layers);
        errdefer alloc.free(constants);
        var self: Plan = undefined;
        self.alloc = alloc;
        self.io = null;
        self.backend = backend;
        self.view = view;
        self.binding = binding;
        self.constants = constants;
        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();
        self.state_buffer = try backend.wrap(state.memory);
        errdefer backend.unwrap(state.memory);
        // Read a few rows per token: read-ahead would only fill the page
        // cache with rows no token asks for.
        view.adviseRandom(binding.engram_table);
        for (constants, 0..) |*c, il| {
            const layer = binding.layerAt(il);
            c.* = .{
                .attention_hc = try self.hyper(&created, layer.attention_hc),
                .ffn_hc = try self.hyper(&created, layer.ffn_hc),
                .shared_router = try self.constant(&created, layer.experts.shared_router),
                .mixer = switch (layer.mixer) {
                    .delta_net => |d| .{ .delta_net = .{ .conv = try self.constant(&created, d.conv), .a = try self.constant(&created, d.a), .dt_bias = try self.constant(&created, d.dt_bias), .norm = try self.constant(&created, d.norm) } },
                    .sparse_attention => |s| .{ .sparse_attention = .{
                        .query_norm = try self.constant(&created, s.query_norm),
                        .key_norm = try self.constant(&created, s.key_norm),
                        .index_query_norm = try self.constant(&created, s.indexer.query_norm),
                        .index_key_norm = try self.constant(&created, s.indexer.key_norm),
                    } },
                },
            };
        }
        self.output_hc = try self.hyper(&created, binding.output_hc);
        const e = binding.engram;
        self.engram = .{
            .norm_key = try self.constant(&created, e.norm_key),
            .norm_query = try self.constant(&created, e.norm_query),
            .norm_conv = try self.constant(&created, e.norm_conv),
            .conv = try created.create(cpu.engram.conv_taps * residual * 4),
        };
        // `[channel][tap]` in either stored encoding: a row per channel.
        const taps = self.engram.conv.floats();
        for (0..residual) |ch| try view.row(e.conv, ch, taps[ch * cpu.engram.conv_taps ..][0..cpu.engram.conv_taps]);
        self.rope_table = try created.create(rows * (model.rope_dimensions / 2) * 8);
        try metal.Backend.ropeTable(self.rope_table, rows, model.rope_dimensions, model.rope_base, null);
        self.rope_text_from = 0;
        self.expert_tap = null;
        self.tapping = false;
        self.verify_head = null;
        self.readout = try .init(&created, draft);
        const paged_state: ?*paged_gpu.State = if (kv_paging.isEnabled())
            try paged_gpu.State.init(alloc, io orelse return error.UnsupportedConfiguration, backend, kv_paging, capacity, kv, override_slots, cache_dir)
        else
            null;
        errdefer if (paged_state) |p| p.deinit();
        self.paged = paged_state;
        const paged_chunk_cap = if (paged_state) |p| (p.slot_count - 1) * ratio else chunk;
        self.chunk = @min(@min(chunk, rows), paged_chunk_cap);
        self.padded = metal.Backend.matmulPadded(self.chunk);
        const n = self.padded;
        const widths = .{
            .{ "x", hidden },                   .{ "streams_rows", residual },          .{ "normalized", residual },
            .{ "down", down_stride },           .{ "alpha", streams },                  .{ "mix", residual },
            .{ "input", hidden },               .{ "output", hidden },                  .{ "mixed", qkv },
            .{ "z", inner },                    .{ "beta", vh },                        .{ "gates", vh },
            .{ "convolved", qkv },              .{ "mixed_out", mixed_width },          .{ "qg", 2 * model.query_width },
            .{ "q", model.query_width },        .{ "k", model.kv_width },               .{ "v", model.kv_width },
            .{ "index_rows", index_width },     .{ "router_logits", model.experts },    .{ "indices", k_used },
            .{ "route_weights", k_used },       .{ "expert_gate", k_used * ff },        .{ "expert_up", k_used * ff },
            .{ "expert_out", k_used * hidden }, .{ "shared_gate", ff },                 .{ "shared_up", ff },
            .{ "shared_out", hidden },          .{ "engram_rows", model.engram_input }, .{ "engram_key", residual },
            .{ "engram_value", hidden },        .{ "engram_query", residual },          .{ "engram_gated", residual },
            .{ "engram_conv_in", residual },    .{ "head", hidden },
        };
        inline for (widths) |entry| @field(self, entry[0]) = try created.create(n * entry[1] * 4);
        self.delta_gram = try created.create(metal.Backend.deltaGramFloats(vh, self.chunk) * 4);
        self.strips = try created.create(@min(strip_bytes, metal.Backend.attentionStripScratch(model.heads, self.chunk, @min(rows, masked_max_rows))));
        self.partials = try created.create(metal.Backend.attentionVerifyPartials(metal.Backend.verify_max_rows, model.heads, hs) * 4);
        const stage_rows: usize = @min(rows, masked_max_rows);
        self.kv_stage_half = stage_rows * model.kv_width;
        self.kv_stage = if (kv == .fp8_e4m3 and paged_state == null) try created.create(2 * self.kv_stage_half * 2) else null;
        self.expert_lists = try created.create(metal.Backend.expertListsLayout(n * k_used, model.experts).words * 4);
        // Selection buffers exist when a row can pass the budget or when paged.
        self.max_blocks = rows / ratio;
        const sparse = rows > runtime.max_selected_rows;
        const need_lists = sparse or paged_state != null;
        self.score_rows = if (sparse) @max(1, @min(self.chunk, score_scratch_bytes / (self.max_blocks * 4))) else 1;
        self.mask_words = metal.Backend.sparseMaskWords(rows, ratio);
        self.index_query = try created.create(if (sparse) n * index_query_width * 4 else 4);
        self.block_scores = try created.create(if (sparse) self.score_rows * self.max_blocks * 4 else 4);
        self.lists = try created.create(if (need_lists) self.chunk * budget * 4 else 4);
        self.mask = try created.create(if (sparse and paged_state == null) self.chunk * self.mask_words * 4 else 4);
        self.has_draft = draft;
        self.draft = if (draft) try self.initDraft(&created, binding.draft.?) else null;
        self.draft_h = try created.create(if (draft) hidden * 4 else 4);
        self.draft_pending_h = try created.create(if (draft) residual * 4 else 4);
        @memset(self.draft_pending_h.floats(), 0);
        self.taping = false;
        self.state = state;
        return self;
    }
    fn initDraft(self: *Plan, created: *metal.Created, block: model.Mtp) !Draft {
        const rows = @min(self.chunk, draft_chunk);
        const n = metal.Backend.matmulPadded(rows);
        const d: Draft = .{
            .enorm = try self.constant(created, block.enorm),
            .hnorm = try self.constant(created, block.hnorm),
            .head = try self.hyper(created, block.head),
            .rows = rows,
            .trunk = try created.create(n * residual * 4),
            .pair = try created.create(n * 2 * residual * 4),
            .logits = try created.create(model.vocabulary * 4),
            .tape = try created.create((delta_layers * tape_layer_floats + max_draft_rows * residual) * 4),
            .engram_history = try created.create(runtime.engram_history * 4),
        };
        return d;
    }
    /// Prefill rows per command buffer: 1,024 measured 30 % faster than the
    /// engine's 256 at 1,920 tokens; 2,048 adds 4 % for twice the
    /// activations (record/qwen4.md).
    pub fn preferredChunk(binding: model.Binding, default: usize) usize {
        _ = binding;
        _ = default;
        return 1024;
    }
    pub fn deinit(self: *Plan) void {
        // GPU buffers are released with the backend; the session and the
        // constants table are ours.
        if (self.paged) |p| p.deinit();
        self.alloc.free(self.constants);
        self.backend.unwrap(self.state.memory);
        self.state.deinit();
        self.* = undefined;
    }
    /// Returns the plan to `init`'s state. The session reset zeroes the
    /// prediction block's cache rows, so the last proposal's seed goes too:
    /// a `commit` that matched it would skip writing its first row.
    pub fn reset(self: *Plan) void {
        if (self.paged) |p| p.reset();
        self.state.reset();
        @memset(self.draft_pending_h.floats(), 0);
        self.draft_seed = null;
        // Rows an image span turned hold their text angles again.
        if (self.rope_text_from > 0) {
            if (metal.Backend.ropeTable(self.rope_table, self.rope_text_from, model.rope_dimensions, model.rope_base, null)) |_| {
                self.rope_text_from = 0;
            } else |_| {}
        }
    }
    pub fn pagedBytes(self: *const Plan) u64 {
        return if (self.paged) |p| p.gpuBytes() else 0;
    }
    pub fn pagedStats(self: *const Plan) ?paged_pool.Stats {
        return if (self.paged) |p| p.totalStats() else null;
    }
    pub fn indexOverlayDigest(self: *const Plan) ?[32]u8 {
        return if (self.paged) |p| p.overlayDigest() else null;
    }
    fn indexerQueryWeight(self: *Plan, il: usize, fallback: *const Tensor) !Weight {
        if (il != model.mtp_block) {
            if (self.paged) |p| if (p.overlayWeight(il / 4)) |ov| {
                return .{ .buffer = ov.buffer, .matrix = ov.matrix };
            };
        }
        return self.weight(fallback);
    }

    /// A small F32 tensor copied into its own device buffer once.
    fn constant(self: *Plan, created: *metal.Created, tensor: *const Tensor) !Buffer {
        const values = try self.view.vector(self.alloc, tensor);
        defer self.alloc.free(values);
        if (values.len == 0) return error.InvalidShape;
        const buffer = try created.create(values.len * 4);
        @memcpy(buffer.floats(), values);
        return buffer;
    }
    /// Tensors are wrapped one at a time (cached by address), as in the
    /// other chat plans.
    fn weight(self: *Plan, tensor: *const Tensor) !Weight {
        const matrix = try self.view.matrix(tensor);
        return .{ .buffer = try self.backend.wrap(matrix.bytes), .matrix = matrix };
    }
    /// Rows `[first, first + count)` of a wrapped matrix: a view of the
    /// fused tensor, no copy.
    fn weightRows(self: *Plan, tensor: *const Tensor, first: usize, count: usize) !Weight {
        const w = try self.weight(tensor);
        if (first + count > w.matrix.rows or w.matrix.bytes.len % w.matrix.rows != 0) return error.InvalidShape;
        const stride = w.matrix.bytes.len / w.matrix.rows;
        var matrix = w.matrix;
        matrix.rows = count;
        matrix.bytes = w.matrix.bytes[first * stride ..][0 .. count * stride];
        return .{ .buffer = w.buffer.slice(first * stride, count * stride), .matrix = matrix };
    }
    /// The whole 3-D expert tensor, wrapped; the kernels read the selected
    /// experts' ranges.
    fn expertWeight(self: *Plan, tensor: *const Tensor) !ExpertWeight {
        const matrix = try self.view.expertMatrix(tensor);
        return .{ .buffer = try self.backend.wrap(matrix.bytes), .tensor = matrix };
    }
    /// A read's weights. A mix-down matrix whose rows are not a multiple of
    /// 8 (the inject rows make 260) is copied with zero rows after it, as
    /// the matmul tile reads whole 8-row groups; only the copy is wrapped.
    fn hyper(self: *Plan, created: *metal.Created, hc: model.Hyper) !Hyper {
        const down = try self.view.matrix(hc.down);
        if (down.rows == 0 or down.rows > down_stride or down.bytes.len % down.rows != 0) return error.InvalidShape;
        const padded_down: Weight = if (down.rows % 8 == 0) .{ .buffer = try self.backend.wrap(down.bytes), .matrix = down } else blk: {
            const stride = down.bytes.len / down.rows;
            const rows = std.mem.alignForward(usize, down.rows, 8);
            const buffer = try created.create(rows * stride);
            const host = buffer.host[0 .. rows * stride];
            @memcpy(host[0..down.bytes.len], down.bytes);
            break :blk .{ .buffer = buffer, .matrix = .{ .encoding = down.encoding, .rows = rows, .columns = down.columns, .bytes = host } };
        };
        return .{ .norm = try self.constant(created, hc.norm), .down = padded_down, .up = try self.weight(hc.up) };
    }
    /// The device range of one session region.
    fn stateSlice(self: *Plan, region: []const u8) Buffer {
        return self.state_buffer.slice(self.state.offsetOf(region), region.len);
    }
    fn stateFloats(self: *Plan, values: []const f32) Buffer {
        return self.stateSlice(std.mem.sliceAsBytes(values));
    }
    /// Row `row` of a `[row][width]` activation buffer.
    fn rowOf(buffer: Buffer, row: usize, width: usize) Buffer {
        return buffer.slice(row * width * 4, width * 4);
    }

    /// A projection over `count` rows: one row takes the decode matvec;
    /// more take the batched matmul, or a matvec per row where its tile
    /// does not fit the matrix (fewer than 64 columns, as the tiny model's
    /// rank-32 mix-up).
    fn project(self: *Plan, w: Weight, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, count: usize) !void {
        const b = self.backend;
        if (count == 1) return b.matvec(w.buffer, w.matrix, input, output);
        if (try self.fewRows(&.{.{ .weights = w.buffer, .matrix = w.matrix, .output = output, .out_stride = out_stride }}, input, in_stride, .plain, count)) return;
        if (w.matrix.columns % 64 == 0 and w.matrix.rows % 8 == 0) {
            const stride = w.matrix.bytes.len / w.matrix.rows;
            if (!b.generic_only and metal.Backend.specializedTile(w.matrix.encoding, w.buffer.offset, stride, count) == .matmul_q8_0 and
                @divCeil(w.matrix.rows, 64) * @divCeil(count, 64) <= few_tiles)
                return b.matmulKernel(.matmul_q8_0_32, w.buffer, w.matrix, input, in_stride, output, out_stride, count);
            return b.matmul(w.buffer, w.matrix, input, in_stride, output, out_stride, count);
        }
        for (0..count) |t| try b.matvec(w.buffer, w.matrix, input.slice(t * in_stride * 4, w.matrix.columns * 4), output.slice(t * out_stride * 4, w.matrix.rows * 4));
    }
    /// A verify batch's Q8_0 projections in one dispatch, each row with the
    /// bits a step gives it; false, with nothing recorded, for any other.
    fn fewRows(self: *Plan, segments: []const metal.Backend.RowsSegment, input: Buffer, in_stride: usize, mode: metal.Backend.SegmentMode, count: usize) !bool {
        if (count < 2 or count > metal.Backend.segment_rows_max) return false;
        self.backend.matvecSegmentsRows(segments, input, in_stride, count, mode) catch |err| switch (err) {
            error.InvalidShape => return false,
            else => return err,
        };
        return true;
    }
    const Projection = struct { weight: Weight, output: Buffer };
    /// Projections of the layer's input, each into rows as wide as its
    /// matrix: one merged pass for a step where the backend takes it, else
    /// one dispatch each. `silu_mul_pair` leaves silu(first) · second in the
    /// first's output.
    fn projections(self: *Plan, parts: []const Projection, mode: metal.Backend.SegmentMode, count: usize) !void {
        const b = self.backend;
        if (count == 1) merged: {
            var segments: [4]metal.Backend.Segment = undefined;
            for (parts, segments[0..parts.len]) |part, *s| s.* = .{ .weights = part.weight.buffer, .matrix = part.weight.matrix, .output = if (mode == .plain) part.output else parts[0].output };
            b.matvecSegments(segments[0..parts.len], self.input, mode) catch |err| switch (err) {
                error.InvalidShape, error.MergeDeclined => break :merged,
                else => return err,
            };
            return;
        }
        var segments: [4]metal.Backend.RowsSegment = undefined;
        for (parts, segments[0..parts.len]) |part, *s| s.* = .{ .weights = part.weight.buffer, .matrix = part.weight.matrix, .output = if (mode == .plain) part.output else parts[0].output, .out_stride = part.weight.matrix.rows };
        if (try self.fewRows(segments[0..parts.len], self.input, hidden, mode, count)) return;
        for (parts) |part| try self.project(part.weight, self.input, hidden, part.output, part.weight.matrix.rows, count);
        if (mode == .silu_mul_pair) try b.siluMul(parts[0].output, parts[1].output, count * parts[0].weight.matrix.rows);
    }
    fn mm(self: *Plan, tensor: *const Tensor, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, count: usize) !void {
        return self.project(try self.weight(tensor), input, in_stride, output, out_stride, count);
    }

    /// `cpu.hyper.read` over `count` residual rows of `source` into `out`
    /// (`count` rows of hidden); with `alpha`, the read's write gates.
    fn hyperRead(self: *Plan, hc: Hyper, source: Buffer, count: usize, alpha: ?Buffer, out: Buffer) !void {
        const b = self.backend;
        try b.hyperNorm(source, hc.norm, self.normalized, streams, hidden, count, residual, residual, model.rms_epsilon);
        try self.project(hc.down, self.normalized, residual, self.down, down_stride, count);
        try b.hyperGates(self.down, alpha, model.hc_rank, streams, count, down_stride);
        try self.project(hc.up, self.down, down_stride, self.mix, residual, count);
        try b.hyperMix(self.mix, self.normalized, out, streams, hidden, count, residual, hidden);
    }

    /// Records and runs one token: a chunk of one row. `logits` receives
    /// the vocabulary scores, `greedy` the argmax, `topk` the best logits
    /// and the softmax denominator, each when given. An observer's `layer`
    /// callback commits after every layer (for numerical traces only) and
    /// receives the four-stream residual.
    pub fn step(self: *Plan, token: u32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        if (topk) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        if (penalties) |p| try self.readout.syncPenalties(p);
        try self.settle();
        try self.state.begin();
        errdefer self.state.fail();
        try self.run(&.{token}, .{}, .decode, logits, greedy, topk, penalties, observer);
        try self.state.commit();
    }

    /// The projector's rows for the image spans of a prompt, `first` the
    /// prompt row a chunk starts at.
    const Images = struct {
        spans: []const model.VisionSpan = &.{},
        features: []const f32 = &.{},
        first: usize = 0,

        fn row(self: Images, t: usize) ?[]const f32 {
            return model.featureRow(self.spans, self.features, self.first + t);
        }
    };

    /// Consumes a prompt in chunks of at most `chunk` rows, one command
    /// buffer each, admitted whole before the first write. `logits`,
    /// `greedy`, and `topk` read the last row's head when given. Progress
    /// is reported after every chunk. `h_rows` (`tokens.len × residual`),
    /// when given, receives every row's four-stream residual, which
    /// `commit` reads.
    pub fn prefill(self: *Plan, tokens: []const u32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, h_rows: ?[]f32, observer: ?Observer) !void {
        return self.feed(tokens, &.{}, &.{}, logits, greedy, topk, penalties, h_rows, observer);
    }

    /// `prefill` of a prompt with image spans: each span is registered in
    /// the session so its rows carry three-axis rotary positions, and its
    /// rows take the projector's feature rows (`features`, `Σ span.count ×
    /// hidden`) in place of token embeddings. A chunk may hold text and
    /// image rows together: only the embedding differs.
    pub fn prefillVision(self: *Plan, tokens: []const u32, spans: []const model.VisionSpan, features: []const f32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        return self.feed(tokens, spans, features, logits, greedy, topk, penalties, null, observer);
    }
    /// Whether a multi-chunk speculative prompt commit can run through
    /// layer-grouped prefill, streaming Block 40 commits during Group 9 so
    /// 64K-512K prompts prefill without SSD read thrashing.
    pub fn canCommitPromptGrouped(self: *const Plan, tokens_len: usize, observer: ?Observer) bool {
        const p = self.paged orelse return false;
        if (!self.has_draft) return false;
        if (observer) |o| if (o.experts != null or o.layer != null) return false;
        return paged_prefill.canUseGrouped(p, self.state.position, tokens_len, self.chunk);
    }

    /// Prefills `tokens` via layer-grouped prefill and commits every chunk's
    /// trunk hidden rows to the embedded prediction block during Group 9,
    /// using caller-owned `h_scratch` (`>= min(tokens.len, chunk) * residual`).
    pub fn prefillCommitDraft(self: *Plan, tokens: []const u32, logits: ?[]f32, h_scratch: []f32, observer: ?Observer) !void {
        const p = self.paged orelse return error.UnsupportedConfiguration;
        if (!self.has_draft) return error.NoDraftBlock;
        if (tokens.len == 0 or h_scratch.len < @min(tokens.len, self.chunk) * residual) return error.InvalidShape;
        if (observer) |o| if (o.layer != null or o.experts != null) return error.InvalidShape;
        for (tokens) |t| if (t >= model.vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        try self.settle();
        return self.feedLayerGrouped(p, tokens, &.{}, &.{}, logits, null, null, null, null, h_scratch, observer);
    }

    fn feed(self: *Plan, tokens: []const u32, spans: []const model.VisionSpan, features: []const f32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, h_rows: ?[]f32, observer: ?Observer) !void {
        if (h_rows) |h| if (h.len != tokens.len * residual) return error.InvalidShape;
        if (tokens.len == 0 or features.len != try model.spanFloats(tokens.len, spans)) return error.InvalidShape;
        if (observer) |o| if (o.layer != null) return error.InvalidShape;
        for (tokens) |t| if (t >= model.vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        if (topk) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        if (penalties) |p| try self.readout.syncPenalties(p);
        try self.settle();
        try model.addSpans(&self.state, spans);
        if (self.paged) |p| if (paged_prefill.canUseGrouped(p, self.state.position, tokens.len, self.chunk)) {
            if (observer == null or observer.?.experts == null) {
                return self.feedLayerGrouped(p, tokens, spans, features, logits, greedy, topk, penalties, h_rows, null, observer);
            }
        };
        // The first chunk's table rows are read before it, each later one's
        // while the GPU runs the chunk before; `warmEngram` returns once the
        // readers are done with the chunk about to run. The readers are
        // joined before `tokens` and the view can go, on every path.
        var warm: Warm.Pool = .{ .io = self.io };
        defer warm.deinit();
        var ids = runtime.loadHistory(self.state.layers[runtime.engram_slot].recurrent.matrix);
        try self.warmEngram(&warm, tokens[0..@min(self.chunk, tokens.len)], ids);
        var offset: usize = 0;
        while (offset < tokens.len) {
            const count = @min(self.chunk, tokens.len - offset);
            const last = offset + count == tokens.len;
            for (tokens[offset..][0..count]) |t| ids = cpu.engram.advance(self.binding.hash, ids, t);
            try self.warmEngram(&warm, tokens[offset + count ..][0..@min(self.chunk, tokens.len - offset - count)], ids);
            try self.state.beginChunk(count);
            errdefer self.state.fail();
            try self.run(tokens[offset..][0..count], .{ .spans = spans, .features = features, .first = offset }, .prefill, if (last) logits else null, if (last) greedy else null, if (last) topk else null, if (last) penalties else null, observer);
            if (h_rows) |h| @memcpy(h[offset * residual ..][0 .. count * residual], self.streams_rows.floats()[0 .. count * residual]);
            try self.state.commitChunk(count);
            offset += count;
            if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = offset, .target = tokens.len });
        }
    }

    /// Records the admitted rows `tokens` (at the session's position) into
    /// one command buffer, the head on the last row when a readback is
    /// asked for, and runs it.
    fn run(self: *Plan, tokens: []const u32, images: Images, batch: observer_types.Batch, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        const count = tokens.len;
        try self.beginTap(observer);
        defer self.tapping = false;
        try self.engramRows(tokens);
        self.syncRope(self.state.position, count);
        for (0..count) |t| if (images.row(t)) |row| @memcpy(self.x.floats()[t * hidden ..][0..hidden], row);
        const b = self.backend;
        try b.begin();
        errdefer {
            b.discard();
            if (self.paged) |p| p.discardPending();
        }
        try self.recordLayers(tokens, images, if (batch == .decode) .decode else .prefill, observer);
        if (logits != null or greedy != null or topk != null) {
            try self.hyperRead(self.output_hc, rowOf(self.streams_rows, count - 1, residual), 1, null, self.head);
            try self.mm(self.binding.output, self.head, hidden, self.readout.logits, model.vocabulary, 1);
            try self.readout.select(b, greedy != null, topk, penalties);
        }
        if (batch == .decode) if (self.paged) |p| try p.launchAsyncStep();
        b.commit() catch |err| {
            if (batch == .decode) if (self.paged) |p| p.abortAsyncStep();
            return err;
        };
        if (batch == .decode) if (self.paged) |p| {
            try p.waitAsyncStep();
            try p.finishDecodeStep();
        };
        for (self.streams_rows.floats()[0 .. count * residual]) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        try self.reportTap(observer, batch, count);
        try self.readout.readOutputs(logits, greedy, topk, penalties != null);
    }

    /// Layer-grouped prefill for paged KV (`qwen4/paged/prefill.zig`): runs
    /// all prompt chunks through 10 groups of 4 layers (3 GDN + 1 QSA) so the
    /// single active QSA layer borrows the full `pool_storage` with zero SSD
    /// read-back, flushes completed blocks sequentially once per group, and
    /// spills inter-group 4-stream residuals to an unlinked `F_NOCACHE` file
    /// past `ram_threshold_bytes`.
    fn feedLayerGrouped(
        self: *Plan,
        p: *paged_gpu.State,
        tokens: []const u32,
        spans: []const model.VisionSpan,
        features: []const f32,
        logits: ?[]f32,
        greedy: ?*u32,
        topk: ?*sampling.TopK,
        penalties: ?sampling.Penalties,
        h_rows: ?[]f32,
        draft_scratch: ?[]f32,
        observer: ?Observer,
    ) !void {
        const b = self.backend;
        const start_pos = self.state.position;
        const before_blocks = start_pos / ratio;
        const after_blocks = (start_pos + tokens.len) / ratio;

        var res_store = try paged_prefill.ResidualStore.init(self.alloc, p.io, p.cache_dir, tokens.len, residual);
        defer res_store.deinit();
        const saved_selected = try self.alloc.alloc(u32, paged_prefill.paged_layers * budget);
        defer self.alloc.free(saved_selected);
        var has_selected: [paged_prefill.paged_layers]bool = @splat(false);

        try self.state.beginChunk(tokens.len);
        errdefer self.state.fail();
        self.syncRope(start_pos, tokens.len);

        var warm: Warm.Pool = .{ .io = self.io };
        defer warm.deinit();
        var ids = runtime.loadHistory(self.state.layers[runtime.engram_slot].recurrent.matrix);
        const embedding = try self.weight(self.binding.token_embedding);

        for (0..paged_prefill.paged_layers) |g| {
            const qsa_il = g * 4 + 3;
            const is_first = (g == 0);
            const is_last = (g + 1 == paged_prefill.paged_layers);
            try paged_prefill.prepareLayerGroup(p, g, before_blocks, after_blocks);
            if (is_first) {
                try self.warmEngram(&warm, tokens[0..@min(self.chunk, tokens.len)], ids);
            }

            var offset: usize = 0;
            var last_count: usize = 0;
            while (offset < tokens.len) {
                const count = @min(self.chunk, tokens.len - offset);
                const pos = start_pos + offset;
                const last_chunk = (offset + count == tokens.len);
                last_count = count;
                const chunk_tokens = tokens[offset..][0..count];
                const images: Images = .{ .spans = spans, .features = features, .first = offset };

                if (is_first) {
                    for (chunk_tokens) |t| ids = cpu.engram.advance(self.binding.hash, ids, t);
                    try self.warmEngram(&warm, tokens[offset + count ..][0..@min(self.chunk, tokens.len - offset - count)], ids);
                    try self.engramRows(chunk_tokens);
                    for (0..count) |t| if (images.row(t)) |row| @memcpy(self.x.floats()[t * hidden ..][0..hidden], row);
                } else {
                    try res_store.readChunk(offset, self.streams_rows.floats()[0 .. count * residual]);
                }

                try b.begin();
                errdefer b.discard();
                if (is_first) {
                    for (chunk_tokens, 0..) |token, t| if (images.row(t) == null) try b.embed(embedding.buffer, embedding.matrix, token, rowOf(self.x, t, hidden));
                    try b.hyperExpand(self.streams_rows, self.x, streams, hidden, count, residual, hidden);
                }
                for (g * 4..g * 4 + 4) |il| {
                    if (il == model.engram_layer) try self.engramBlock(count);
                    if (il == qsa_il) {
                        try self.recordLayerGroupedQsa(p, il, pos, count);
                    } else {
                        try self.recordLayer(il, pos, count, .prefill);
                    }
                    if (observer) |o| if (o.check) |check| try check(o.context);
                }
                if (is_last and last_chunk and (logits != null or greedy != null or topk != null)) {
                    try self.hyperRead(self.output_hc, rowOf(self.streams_rows, count - 1, residual), 1, null, self.head);
                    try self.mm(self.binding.output, self.head, hidden, self.readout.logits, model.vocabulary, 1);
                    try self.readout.select(b, greedy != null, topk, penalties);
                }
                try b.commit();

                const out_res = self.streams_rows.floats()[0 .. count * residual];
                for (out_res) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
                if (!is_last) {
                    try res_store.writeChunk(offset, out_res);
                } else {
                    if (last_chunk and draft_scratch != null) {
                        try self.readout.readOutputs(logits, greedy, topk, penalties != null);
                    }
                    if (h_rows) |h| {
                        @memcpy(h[offset * residual ..][0 .. count * residual], out_res);
                    }
                    if (draft_scratch) |scratch| {
                        const dst = scratch[0 .. count * residual];
                        @memcpy(dst, out_res);
                        try self.commitDraftRange(chunk_tokens, dst, pos);
                    }
                }

                offset += count;
                if (observer) |o| if (o.progress) |call| try call(o.context, .{
                    .phase = .prefill,
                    .position = (g * tokens.len + offset) / paged_prefill.paged_layers,
                    .target = tokens.len,
                });
            }

            if (is_first) warm.wait();
            const last_row_list: ?[]const u32 = if (after_blocks > budget and last_count > 0)
                @as([*]const u32, @ptrCast(@alignCast(self.lists.host)))[(last_count - 1) * budget ..][0..budget]
            else
                null;
            has_selected[g] = try paged_prefill.finishLayerGroup(p, g, before_blocks, after_blocks, last_row_list, saved_selected[g * budget ..][0..budget]);
        }

        try paged_prefill.seedDecodePools(p, after_blocks, &has_selected, saved_selected);
        if (draft_scratch == null) {
            try self.readout.readOutputs(logits, greedy, topk, penalties != null);
        }
        try self.state.commitChunk(tokens.len);
    }

    /// Records a QSA layer during layer-grouped prefill (one command buffer
    /// per chunk, attending over the active layer's in-RAM `pool_storage`).
    fn recordLayerGroupedQsa(self: *Plan, p: *paged_gpu.State, il: usize, position: usize, count: usize) !void {
        const b = self.backend;
        const layer = self.binding.layerAt(il);
        const c = self.constants[il];
        try self.hyperRead(c.attention_hc, self.streams_rows, count, self.alpha, self.input);
        try self.attentionPagedGrouped(p, layer.mixer.sparse_attention, c, il, position, count);
        try b.hyperWrite(self.streams_rows, self.output, self.alpha, streams, hidden, count, residual, hidden);
        try self.hyperRead(c.ffn_hc, self.streams_rows, count, self.alpha, self.input);
        try self.mixture(layer.experts, c, il, count);
        try b.hyperWrite(self.streams_rows, self.output, self.alpha, streams, hidden, count, residual, hidden);
    }

    /// In-RAM layer-grouped paged attention for one chunk: packs K/V directly
    /// into `p.pool_storage` via identity `slot_table` and runs 16-row paged
    /// attention dispatches inside the open command buffer with zero SSD reads.
    fn attentionPagedGrouped(self: *Plan, p: *paged_gpu.State, s: model.Attention, c: LayerConstants, il: usize, position: usize, count: usize) !void {
        const b = self.backend;
        const k = c.mixer.sparse_attention;
        const heads = model.heads;
        const kv_heads = model.kv_heads;
        const qw = model.query_width;
        const kw = model.kv_width;
        const dims = model.rope_dimensions;
        const qsa_idx = il / 4;
        const l = &p.layers[qsa_idx];

        const parts = [_]Projection{
            .{ .weight = try self.weight(s.key), .output = self.k },
            .{ .weight = try self.weight(s.value), .output = self.v },
            .{ .weight = try self.weight(s.query_gate), .output = self.qg },
        };
        try self.projections(&parts, .plain, count);
        try b.rmsNorm(self.qg, k.query_norm, self.q, .{ .rows = count * heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon });
        try b.rmsNorm(self.k, k.key_norm, self.k, .{ .rows = count * kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon });
        try b.ropeRows(self.q, self.rope_table, heads, hs, dims, position, count, qw, .split_half);
        try b.ropeRows(self.k, self.rope_table, kv_heads, hs, dims, position, count, kw, .split_half);

        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const ring = self.stateFloats(self.state.layers[runtime.ringSlot(il)].recurrent.history);
        try self.mm(s.indexer.key, self.input, hidden, self.index_rows, index_width, count);
        const total = position + count;
        const before = position / ratio;
        const after = total / ratio;
        if (after > before) {
            try b.sparseBlockKeysCompact(
                ring,
                self.index_rows,
                k.index_key_norm,
                self.rope_table,
                self.stateSlice(index.keys.range(0, after * ratio)),
                index_width,
                ratio,
                before,
                after - before,
                position,
                count,
                runtime.raw_ring_rows,
                index_width,
                index_width,
                model.rope_dimensions,
                model.rms_epsilon,
                index.keys.precision,
            );
        }
        try b.sparseRingWrite(self.index_rows, ring, index_width, position, count, runtime.raw_ring_rows, runtime.raw_ring_keep, index_width);

        if (after > budget) {
            try self.sparseIndex(s, k, il, position, count);
            try b.copy(l.prev_q_buf, rowOf(self.index_query, count - 1, index_query_width), index_query_width);
            l.has_prev_q = true;
        }
        if (position % ratio != 0 and after > before) {
            try b.pagedTailPromote(l.tail_buf, p.pool_storage, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
        }
        try b.pagedKvWrite(self.k, self.v, p.pool_storage, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);

        const scale = 1.0 / @sqrt(@as(f32, hs));
        const most: usize = metal.Backend.verify_max_rows;
        var start_row: usize = 0;
        while (start_row < count) : (start_row += most) {
            const sub: usize = @min(most, count - start_row);
            try b.attentionPaged(
                p.pool_storage,
                l.tail_buf,
                self.q.slice(start_row * qw * 4, sub * qw * 4),
                self.partials,
                self.mixed_out.slice(start_row * qw * 4, sub * qw * 4),
                self.lists.slice(start_row * budget * 4, sub * budget * 4),
                l.slot_table_buf,
                .{
                    .query_heads = heads,
                    .kv_heads = kv_heads,
                    .head_size = hs,
                    .position = position + start_row,
                    .count = sub,
                    .q_stride = qw,
                    .out_stride = qw,
                    .scale = scale,
                    .block_size = ratio,
                    .budget = budget,
                    .complete_total = after,
                    .precision = p.precision,
                },
            );
        }
        try b.sigmoidGate(self.mixed_out, self.qg, count * heads, hs, 2 * hs, hs);
        try self.mm(s.output, self.mixed_out, qw, self.output, hidden, count);
    }

    /// Feeds `tokens` as one batch with the output head over every row. Each
    /// row's full scores go to `rows` (`tokens.len × vocabulary`) or its
    /// best ones to `tops`, exactly one of them given; the scores stay
    /// resident for `readVerifyRow`. Needs a drafter: the batch is taped,
    /// and `replayRows` keeps the rows that were accepted. `h_rows`, when
    /// given, receives the rows' four-stream residuals.
    pub fn verify(self: *Plan, tokens: []const u32, rows: ?[]f32, tops: ?[]sampling.TopK, h_rows: ?[]f32, observer: ?Observer) !void {
        if (!self.has_draft) return error.NoDraftBlock;
        if ((rows == null) == (tops == null)) return error.InvalidShape;
        if (rows) |r| if (r.len != tokens.len * model.vocabulary) return error.InvalidShape;
        if (tops) |t| {
            if (t.len != tokens.len) return error.InvalidShape;
            for (t) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        }
        try self.verifyBatch(tokens, .{ .tops = tops }, h_rows, observer);
        const count = tokens.len;
        errdefer self.state.fail();
        if (rows) |r| {
            @memcpy(r, self.readout.verify_logits.floats()[0..r.len]);
            for (r) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        }
        if (tops) |out| for (out, 0..) |*top, i| try self.readout.readVerifyTopK(i, top);
        try self.state.commitChunk(count);
        try self.state.deferRows(count);
    }

    /// One row of the last `verify`'s scores, for a row its readback could
    /// not decide; valid until the next batch.
    pub fn readVerifyRow(self: *Plan, row: usize, out: []f32) !void {
        return self.readout.readVerifyRow(row, out);
    }

    /// `verify`'s greedy sibling: every row's argmax into `out`. Without a
    /// drafter it takes up to `max_verify_rows` rows, which stay consumed.
    pub fn verifyGreedy(self: *Plan, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
        if (out.len != tokens.len) return error.InvalidShape;
        try self.verifyBatch(tokens, .{ .greedy = true }, h_rows, observer);
        const count = tokens.len;
        errdefer self.state.fail();
        const choices = if (self.has_draft) self.readout.verify_argmax else self.verify_head.?.choices;
        for (@as([*]const u32, @ptrCast(@alignCast(choices.host)))[0..count], out) |id, *token| {
            if (id >= model.vocabulary) return error.NonFiniteResult;
            token.* = id;
        }
        try self.state.commitChunk(count);
        if (self.has_draft) try self.state.deferRows(count);
    }

    /// Runs one verify batch, taped with a drafter, and leaves its readback
    /// to the caller, which commits the admitted rows.
    fn verifyBatch(self: *Plan, tokens: []const u32, select: struct { greedy: bool = false, tops: ?[]const sampling.TopK = null }, h_rows: ?[]f32, observer: ?Observer) !void {
        if (observer) |o| if (o.layer != null) return error.InvalidShape;
        const count = tokens.len;
        const most: usize = if (self.has_draft) max_draft_rows else max_verify_rows;
        if (count == 0 or count > @min(self.chunk, most)) return error.InvalidShape;
        if (h_rows) |h| if (h.len != count * residual) return error.InvalidShape;
        for (tokens) |t| if (t >= model.vocabulary) return error.InvalidTokenId;
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        if (count > self.state.capacity - self.state.position) return error.ContextFull;
        const b = self.backend;
        if (!self.has_draft and self.verify_head == null) self.verify_head = .{
            .logits = try b.create(metal.Backend.matmulPadded(max_verify_rows) * model.vocabulary * 4),
            .choices = try b.create(max_verify_rows * 4),
        };
        const scores = if (self.has_draft) self.readout.verify_logits else self.verify_head.?.logits;
        const choices = if (self.has_draft) self.readout.verify_argmax else self.verify_head.?.choices;
        try self.state.beginChunk(count);
        errdefer self.state.fail();
        self.taping = self.has_draft;
        defer self.taping = false;
        try self.beginTap(observer);
        defer self.tapping = false;
        try self.engramRows(tokens);
        self.syncRope(self.state.position, count);
        try b.begin();
        errdefer {
            b.discard();
            if (self.paged) |p| p.discardPending();
        }
        try self.recordLayers(tokens, .{}, .verify, observer);
        try self.hyperRead(self.output_hc, self.streams_rows, count, null, self.head);
        try self.mm(self.binding.output, self.head, hidden, scores, model.vocabulary, count);
        const r = self.readout;
        if (select.greedy) for (0..count) |t| try b.argmax(rowOf(scores, t, model.vocabulary), model.vocabulary, r.argmax_values, r.argmax_indices, choices.slice(t * 4, 4));
        if (select.tops) |tops| try self.readout.selectVerifyTopK(b, tops);
        if (self.paged) |p| try p.launchAsyncStep();
        b.commit() catch |err| {
            if (self.paged) |p| p.abortAsyncStep();
            return err;
        };
        if (self.paged) |p| {
            try p.waitAsyncStep();
            if (!self.has_draft) try p.finishVerifyStep(count);
        }
        const residuals = self.streams_rows.floats()[0 .. count * residual];
        for (residuals) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        if (h_rows) |h| @memcpy(h, residuals);
        try self.reportTap(observer, .verify, count);
    }

    /// Applies the first `kept` rows of the last verify batch's tape to the
    /// DeltaNet layers and the engram's history and prior ids, and settles
    /// the session there; zero drops the batch. A failed replay leaves the
    /// session failed, as a failed forward does.
    pub fn replayRows(self: *Plan, kept: usize) !void {
        if (self.state.pending_rows == 0 or kept > self.state.pending_rows) return error.InvalidShape;
        errdefer self.state.fail();
        if (kept > 0) {
            const b = self.backend;
            // Each dispatch advances one state from its own tape.
            try b.beginIndependent();
            errdefer b.discard();
            var shape = tape_shape;
            shape.count = kept;
            for (self.binding.layersOf(), 0..) |layer, il| if (layer.mixer == .delta_net) {
                const state = self.state.layers[il].recurrent;
                const tape = self.tapeOf(il);
                try b.convolutionHistory(self.stateFloats(state.history), tape.mixed, qkv, model.ssm_conv, kept, qkv);
                try b.deltaReplay(self.stateFloats(state.matrix), tape.delta, shape);
            };
            const engram = self.state.layers[runtime.engram_slot].recurrent;
            try b.convolutionHistory(self.stateFloats(engram.history), self.engramTape(), residual, engram_taps, kept, residual);
            try b.commit();
            runtime.storeHistory(engram.matrix, self.taped_ids[kept - 1]);
        }
        if (self.paged) |p| try p.finishVerifyStep(kept);
        try self.state.settleRows(kept);
    }
    /// Applies every pending row: what a forward needs when no recovery
    /// chose a shorter prefix.
    fn settle(self: *Plan) !void {
        if (self.state.pending_rows > 0) try self.replayRows(self.state.pending_rows);
    }
    /// DeltaNet layer `il`'s tape; three of every four layers are one.
    fn tapeOf(self: *Plan, il: usize) struct { mixed: Buffer, delta: Buffer } {
        const layer = self.draft.?.tape.slice((il - il / 4) * tape_layer_floats * 4, tape_layer_floats * 4);
        return .{ .mixed = layer.slice(0, tape_mixed_floats * 4), .delta = layer.slice(tape_mixed_floats * 4, (tape_layer_floats - tape_mixed_floats) * 4) };
    }
    fn engramTape(self: *Plan) Buffer {
        return self.draft.?.tape.slice(delta_layers * tape_layer_floats * 4, max_draft_rows * residual * 4);
    }

    // --- the prediction block ------------------------------------------

    /// Records the block's layer over `tokens` at cache rows `position ..`,
    /// each paired with the residual of the row before it in `trunk`; the
    /// block's own residual rows are left in `streams_rows`.
    /// With `cache_only` only what later rows read of these is recorded, their
    /// keys and values, and `streams_rows` is left as scratch.
    fn recordDraft(self: *Plan, d: Draft, tokens: []const u32, position: usize, cache_only: bool) !void {
        const b = self.backend;
        const count = tokens.len;
        const eps = model.rms_epsilon;
        const embedding = try self.weight(self.binding.token_embedding);
        for (tokens, 0..) |token, t| try b.embed(embedding.buffer, embedding.matrix, token, rowOf(self.x, t, hidden));
        for (0..streams) |c| try b.rmsNorm(self.x, d.enorm, d.pair.slice(c * 2 * hidden * 4, d.pair.len - c * 2 * hidden * 4), .{ .rows = count, .width = hidden, .in_stride = hidden, .out_stride = 2 * residual, .eps = eps });
        // Grouped as the layers' norms are: one RMS a stream.
        for (0..streams) |c| {
            const at = (2 * c + 1) * hidden * 4;
            try b.rmsNorm(d.trunk.slice(c * hidden * 4, d.trunk.len - c * hidden * 4), d.hnorm.slice(c * hidden * 4, hidden * 4), d.pair.slice(at, d.pair.len - at), .{ .rows = count, .width = hidden, .in_stride = residual, .out_stride = 2 * residual, .eps = eps });
        }
        try self.mm(self.binding.draft.?.eh_proj, d.pair, 2 * hidden, self.streams_rows, hidden, count * streams);
        if (!cache_only) return self.recordLayer(model.mtp_block, position, count, .prefill);
        const c = self.constants[model.mtp_block];
        try self.hyperRead(c.attention_hc, self.streams_rows, count, self.alpha, self.input);
        try self.attention(self.binding.layerAt(model.mtp_block).mixer.sparse_attention, c, model.mtp_block, position, count, true, .prefill);
    }

    /// One row of the block at `position`, paired with the residual in
    /// `Draft.trunk`'s first row, to which the block's own is then added: a
    /// chained draft pairs with that sum. The shared output head's scores go to `logits`, their argmax to `greedy`, and its
    /// softmax probability to `pmax`, each when given; the head's input is
    /// left in `draft_h`.
    fn draftForward(self: *Plan, token: u32, position: usize, greedy: ?*u32, pmax: ?*f32, logits: ?[]f32) !void {
        const d = self.draft orelse return error.NoDraftBlock;
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (position >= self.state.capacity) return error.InvalidShape;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        self.draft_seed = null;
        self.syncRope(position, 1);
        const b = self.backend;
        const r = &self.readout;
        try b.begin();
        errdefer b.discard();
        try self.recordDraft(d, &.{token}, position, false);
        try b.add(d.trunk, self.streams_rows, residual);
        try self.hyperRead(d.head, self.streams_rows, 1, null, self.draft_h);
        try self.mm(self.binding.output, self.draft_h, hidden, d.logits, model.vocabulary, 1);
        if (greedy != null) try b.argmax(d.logits, model.vocabulary, r.argmax_values, r.argmax_indices, r.argmax_result);
        if (pmax != null) try b.topk(d.logits, model.vocabulary, 1, 1.0, r.topk);
        try b.commit();
        if (greedy) |out| {
            out.* = @as(*const u32, @ptrCast(@alignCast(r.argmax_result.host))).*;
            if (out.* >= model.vocabulary) return error.NonFiniteResult;
        }
        if (pmax) |out| {
            // The partials sum exp(l − max) at temperature 1.
            var total: f64 = 0;
            for (r.topk.sums.floats()[0..metal.Backend.topk_partials]) |partial| total += partial;
            for (@as([*]const u32, @ptrCast(@alignCast(r.topk.flags.host)))[0..metal.Backend.topk_partials]) |flag| if (flag != 0) return error.NonFiniteResult;
            if (!(total > 0)) return error.NonFiniteResult;
            out.* = @floatCast(1.0 / total);
        }
        if (logits) |out| {
            @memcpy(out, d.logits.floats()[0..model.vocabulary]);
            for (out) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        }
    }

    /// `draftForward` from a host row, which may be `chainRow`.
    pub fn draftForwardHost(self: *Plan, h_prev: []const f32, token: u32, position: usize, greedy: ?*u32, pmax: ?*f32, logits: ?[]f32) !void {
        if (h_prev.len != residual) return error.InvalidShape;
        const d = self.draft orelse return error.NoDraftBlock;
        const trunk = d.trunk.floats()[0..residual];
        if (h_prev.ptr != trunk.ptr) @memcpy(trunk, h_prev);
        try self.draftForward(token, position, greedy, pmax, logits);
    }

    /// The row `commit` reads for the last stepped token.
    pub fn commitRow(self: *Plan) []const f32 {
        return self.streams_rows.floats()[0..residual];
    }

    /// The row a chained draft pairs with after `draftForward`.
    pub fn chainRow(self: *Plan) []const f32 {
        return self.draft.?.trunk.floats()[0..residual];
    }

    /// Greedy candidates from the state after the last committed token, each
    /// after the first paired with `chainRow`. `out.len` bounds the count; `stop` ends the chain on the
    /// top candidate's probability.
    pub fn propose(self: *Plan, token: u32, out: []u32, stop: draft_source.Stop) !usize {
        const d = self.draft orelse return error.NoDraftBlock;
        if (!stop.valid()) return error.InvalidShape;
        try self.settle();
        @memcpy(d.trunk.floats()[0..residual], self.draft_pending_h.floats()[0..residual]);
        var next = token;
        var chain: f64 = 1;
        // Later rows leave the first one's cache row as it was.
        var seeded = false;
        defer if (seeded) {
            self.draft_seed = .{ .token = token, .position = self.state.position };
        };
        for (out, 0..) |*choice, i| {
            var pmax: f32 = 0;
            try self.draftForward(next, self.state.position + i, choice, if (stop.active()) &pmax else null, null);
            seeded = true;
            if (stop.active()) if (stop.cut(&chain, i, pmax)) |count| return count;
            next = choice.*;
        }
        return out.len;
    }

    /// Advances the block over tokens the model committed, whose four-stream
    /// residuals are `h_rows` (`tokens.len × residual`). The block's cache
    /// row is the token's position, so the accepted prefix ends at
    /// `state.position`; the caller has already recovered the session.
    pub fn commit(self: *Plan, tokens: []const u32, h_rows: []const f32) !void {
        if (self.draft == null) return error.NoDraftBlock;
        try self.settle();
        if (h_rows.len != tokens.len * residual or self.state.position < tokens.len) return error.InvalidShape;
        for (tokens) |t| if (t >= model.vocabulary) return error.InvalidTokenId;
        if (tokens.len == 0) return;
        try self.commitDraftRange(tokens, h_rows, self.state.position - tokens.len);
    }

    fn commitDraftRange(self: *Plan, tokens: []const u32, h_rows: []const f32, start: usize) !void {
        const d = self.draft orelse return error.NoDraftBlock;
        const pending = self.draft_pending_h.floats()[0..residual];
        const b = self.backend;
        var base: usize = 0;
        if (self.draft_seed) |seed| if (seed.token == tokens[0] and seed.position == start) {
            @memcpy(pending, h_rows[0..residual]);
            base = 1;
        };
        self.draft_seed = null;
        while (base < tokens.len) {
            const count = @min(d.rows, tokens.len - base);
            const trunk = d.trunk.floats()[0 .. count * residual];
            @memcpy(trunk[0..residual], pending);
            const rows = h_rows[base * residual ..][0 .. count * residual];
            @memcpy(trunk[residual..], rows[0 .. (count - 1) * residual]);
            @memcpy(pending, rows[(count - 1) * residual ..]);
            self.syncRope(start + base, count);
            try b.begin();
            errdefer b.discard();
            try self.recordDraft(d, tokens[base..][0..count], start + base, true);
            try b.commit();
            base += count;
        }
    }

    /// The contract value the engine holds, or null without a draft.
    pub fn drafter(self: *Plan) ?draft_source.Drafter {
        if (!self.has_draft) return null;
        return .{ .host = self, .hidden = residual, .max_proposals = model.max_draft_proposals, .propose_fn = proposeFn, .commit_fn = commitFn, .reset_fn = resetDraft, .carried_fn = carriedDraft, .bytes_fn = draftBytes };
    }
    fn proposeFn(host: *anyopaque, token: u32, out: []u32, stop: draft_source.Stop) anyerror!usize {
        const self: *Plan = @ptrCast(@alignCast(host));
        return self.propose(token, out, stop);
    }
    fn commitFn(host: *anyopaque, tokens: []const u32, h_rows: []const f32) anyerror!void {
        const self: *Plan = @ptrCast(@alignCast(host));
        return self.commit(tokens, h_rows);
    }
    fn resetDraft(host: *anyopaque) void {
        const self: *Plan = @ptrCast(@alignCast(host));
        self.draft_seed = null;
        @memset(self.draft_pending_h.floats(), 0);
    }
    fn carriedDraft(host: *anyopaque) []f32 {
        const self: *Plan = @ptrCast(@alignCast(host));
        self.draft_seed = null; // the caller may write the row
        return self.draft_pending_h.floats()[0..residual];
    }
    fn draftBytes(host: *anyopaque) usize {
        const self: *Plan = @ptrCast(@alignCast(host));
        const d = self.draft orelse return 0;
        return d.trunk.len + d.pair.len + d.logits.len + d.tape.len + d.engram_history.len + self.draft_h.len + self.draft_pending_h.len + self.readout.verify_logits.len;
    }

    /// Layer `il`'s slice of the routing tap for `count` rows, or null when
    /// not tapping.
    fn tapSlice(self: *Plan, il: usize, count: usize) ?Buffer {
        if (!self.tapping) return null;
        const tap = self.expert_tap orelse return null;
        return tap.slice(il * self.padded * k_used * 4, count * k_used * 4);
    }
    /// Starts tapping the routing when `observer` asks for it.
    fn beginTap(self: *Plan, observer: ?Observer) !void {
        const o = observer orelse return;
        if (o.experts == null) return;
        if (self.expert_tap == null) self.expert_tap = try self.backend.create(model.layers * self.padded * k_used * 4);
        self.tapping = true;
    }
    /// After the batch's command buffer: hands every layer's routing to the
    /// observer.
    fn reportTap(self: *Plan, observer: ?Observer, batch: observer_types.Batch, count: usize) !void {
        if (!self.tapping) return;
        const all = @as([*]const u32, @ptrCast(@alignCast(self.expert_tap.?.host)))[0 .. model.layers * self.padded * k_used];
        for (0..model.layers) |il| {
            const ids = all[il * self.padded * k_used ..][0 .. count * k_used];
            for (ids) |id| if (id >= model.experts) return error.NonFiniteResult;
            try observer.?.experts.?(observer.?.context, .{ .batch = batch, .layer = il, .rows = count, .k = k_used, .experts = model.experts, .indices = ids });
        }
    }

    /// Waits for the readers to finish the last chunk's table rows, then
    /// starts them on those of `tokens`, which follow `history`.
    fn warmEngram(self: *Plan, warm: *Warm.Pool, tokens: []const u32, history: cpu.engram.History) !void {
        const table = try self.view.matrix(self.binding.engram_table);
        warm.start(.{ .table = table, .hash = self.binding.hash, .tokens = tokens, .history = history }, if (table.rows == 0) 0 else tokens.len);
    }
    /// Hashes each row's token with its segment's prior ids and decodes the
    /// 16 table rows into `engram_rows`, advancing the ids in the session.
    /// The table is read in place on the CPU, never wrapped.
    fn engramRows(self: *Plan, tokens: []const u32) !void {
        const slot = self.state.layers[runtime.engram_slot].recurrent;
        var history = runtime.loadHistory(slot.matrix);
        const table = try self.view.matrix(self.binding.engram_table);
        const out = self.engram_rows.floats();
        for (tokens, 0..) |token, t| {
            const ids = cpu.engram.rows(self.binding.hash, token, history);
            try cpu.engram.gather(table, ids, out[t * model.engram_input ..][0..model.engram_input]);
            history = cpu.engram.advance(self.binding.hash, history, token);
            if (self.taping) self.taped_ids[t] = history;
        }
        if (!self.taping) runtime.storeHistory(slot.matrix, history);
    }

    /// Writes the rotary rows a forward over `count` rows at `position`
    /// reads, from the first row of the block `position` is in (a block's
    /// key turns at its first row), when the session has image spans or an
    /// earlier one left its positions there. Where the axes agree the values
    /// are `ropeTable`'s; inside a span pair i turns with axis i mod 3, as
    /// `cpu.rope.applyMultiAxis`. No command buffer may be in flight.
    fn syncRope(self: *Plan, position: usize, count: usize) void {
        const first = position / ratio * ratio;
        const spans = self.state.span_count != 0;
        if (!spans and first >= self.rope_text_from) return;
        const pairs = model.rope_dimensions / 2;
        const out = self.rope_table.floats();
        for (first..position + count) |row| {
            const triple = self.state.ropeTriple(row);
            for (0..pairs) |i| {
                const axis = i % 3;
                const text = triple[0] == triple[1] and triple[1] == triple[2];
                const at: f64 = if (text or i < 3 * model.rope_sections[axis]) @floatFromInt(triple[axis]) else 0;
                const theta = at * std.math.pow(f64, model.rope_base, -@as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(pairs)));
                out[(row * pairs + i) * 2] = @floatCast(@cos(theta));
                out[(row * pairs + i) * 2 + 1] = @floatCast(@sin(theta));
            }
        }
        if (spans) self.rope_text_from = @max(self.rope_text_from, position + count);
    }

    const PagedPass = enum { prefill, decode, verify };

    /// Records the embedding and every layer over the admitted rows, leaving
    /// the four-stream residual rows in `streams_rows`. Image rows are
    /// already in `x`.
    fn recordLayers(self: *Plan, tokens: []const u32, images: Images, paged_pass: PagedPass, observer: ?Observer) !void {
        const b = self.backend;
        const count = tokens.len;
        const position = self.state.position;
        const embedding = try self.weight(self.binding.token_embedding);
        for (tokens, 0..) |token, t| if (images.row(t) == null) try b.embed(embedding.buffer, embedding.matrix, token, rowOf(self.x, t, hidden));
        try b.hyperExpand(self.streams_rows, self.x, streams, hidden, count, residual, hidden);
        const async_overlap = (observer == null or observer.?.layer == null);
        for (0..model.layers) |il| {
            if (self.paged) |p| {
                if ((paged_pass == .decode or paged_pass == .verify) and il % 4 == 0) {
                    try self.pagedDecodePrefetch(p, il + 3, position, count, async_overlap, paged_pass == .verify);
                }
            }
            if (il == model.engram_layer) try self.engramBlock(count);
            try self.recordLayer(il, position, count, paged_pass);
            if (observer) |o| {
                if (o.check) |check| try check(o.context);
                if (o.layer) |report| {
                    try b.commit();
                    const values = self.streams_rows.floats()[0..residual];
                    for (values) |v| if (!std.math.isFinite(v)) return error.NonFiniteResult;
                    try report(o.context, il, values);
                    try b.begin();
                }
            }
        }
    }

    /// Records layer `il` over `streams_rows`: the mixer and the experts,
    /// each between a hyper-connection read and write.
    fn recordLayer(self: *Plan, il: usize, position: usize, count: usize, paged_pass: PagedPass) !void {
        const b = self.backend;
        const layer = self.binding.layerAt(il);
        const c = self.constants[il];
        try self.hyperRead(c.attention_hc, self.streams_rows, count, self.alpha, self.input);
        switch (layer.mixer) {
            .delta_net => |d| try self.deltaNet(d, c, il, count),
            .sparse_attention => |s| try self.attention(s, c, il, position, count, false, paged_pass),
        }
        try b.hyperWrite(self.streams_rows, self.output, self.alpha, streams, hidden, count, residual, hidden);
        try self.hyperRead(c.ffn_hc, self.streams_rows, count, self.alpha, self.input);
        try self.mixture(layer.experts, c, il, count);
        try b.hyperWrite(self.streams_rows, self.output, self.alpha, streams, hidden, count, residual, hidden);
    }

    /// Block 1's engram over the residual rows (`cpu.engram.block`): the
    /// decoded table rows (`engramRows`) projected to a key per stream and
    /// one value, the per-stream gate, the dilated conv, and the add.
    fn engramBlock(self: *Plan, count: usize) !void {
        const b = self.backend;
        const e = self.binding.engram;
        const eps = model.rms_epsilon;
        try self.mm(e.key, self.engram_rows, model.engram_input, self.engram_key, residual, count);
        try b.hyperNorm(self.engram_key, self.engram.norm_key, self.engram_key, streams, hidden, count, residual, residual, eps);
        try self.mm(e.value, self.engram_rows, model.engram_input, self.engram_value, hidden, count);
        try b.hyperNorm(self.streams_rows, self.engram.norm_query, self.engram_query, streams, hidden, count, residual, residual, eps);
        try b.engramGate(self.engram_query, self.engram_key, self.engram_value, self.engram_gated, streams, hidden, count, residual, hidden);
        try b.hyperNorm(self.engram_gated, self.engram.norm_conv, self.engram_conv_in, streams, hidden, count, residual, residual, eps);
        var history = self.stateFloats(self.state.layers[runtime.engram_slot].recurrent.history);
        if (self.taping) {
            // The conv advances the history it reads: give it a copy.
            const d = self.draft.?;
            try b.copy(d.engram_history, history, runtime.engram_history);
            try b.copy(self.engramTape(), self.engram_conv_in, count * residual);
            history = d.engram_history;
        }
        try b.engramConv(self.engram_conv_in, self.engram_gated, self.streams_rows, history, self.engram.conv, residual, count, residual, cpu.engram.conv_taps, cpu.engram.conv_dilation);
    }

    /// Gated DeltaNet over `input` rows into `output` rows. The fused
    /// projections are read as row views: `[q | k | v]`, `z`, then `β`, `α`.
    fn deltaNet(self: *Plan, d: model.DeltaNet, c: LayerConstants, il: usize, count: usize) !void {
        const b = self.backend;
        const k = c.mixer.delta_net;
        const state = self.state.layers[il].recurrent;
        try self.projections(&.{
            .{ .weight = try self.weightRows(d.qkv_gate, 0, qkv), .output = self.mixed },
            .{ .weight = try self.weightRows(d.qkv_gate, qkv, inner), .output = self.z },
            .{ .weight = try self.weightRows(d.beta_alpha, 0, vh), .output = self.beta },
            .{ .weight = try self.weightRows(d.beta_alpha, vh, vh), .output = self.gates },
        }, .plain, count);
        const history = self.stateFloats(state.history);
        const matrix = self.stateFloats(state.matrix);
        const scale = 1.0 / @sqrt(@as(f32, model.ssm_state));
        const width = model.ssm_state;
        if (self.taping) {
            const tape = self.tapeOf(il);
            var shape = tape_shape;
            shape.count = count;
            try b.convolutionRowsSilu(history, self.mixed, k.conv, self.convolved, qkv, model.ssm_conv, count, qkv);
            try b.copy(tape.mixed, self.mixed, count * qkv);
            try b.l2NormRows(self.convolved, count, 2 * model.ssm_groups, width, width, qkv, 1e-6);
            try b.deltaGatesRows(self.gates, self.beta, k.a, k.dt_bias, vh, count);
            try b.deltaRows(matrix, self.convolved, self.gates, self.beta, self.mixed_out, tape.delta, shape);
        } else if (count == 1) {
            try b.convolutionSilu(history, self.mixed, k.conv, self.convolved, qkv, model.ssm_conv);
            try b.l2Norm(self.convolved, 2 * model.ssm_groups, width, width, 1e-6);
            try b.deltaGates(self.gates, self.beta, k.a, k.dt_bias, vh);
            try b.delta(matrix, self.convolved, self.gates, self.beta, self.mixed_out, .{ .qheads = model.ssm_groups, .vheads = vh, .keys = width, .values = width, .scale = scale });
        } else {
            try b.convolutionRowsSilu(history, self.mixed, k.conv, self.convolved, qkv, model.ssm_conv, count, qkv);
            try b.convolutionHistory(history, self.mixed, qkv, model.ssm_conv, count, qkv);
            try b.l2NormRows(self.convolved, count, 2 * model.ssm_groups, width, width, qkv, 1e-6);
            try b.deltaGatesRows(self.gates, self.beta, k.a, k.dt_bias, vh, count);
            try b.deltaChunk(matrix, self.convolved, self.gates, self.beta, self.mixed_out, .{ .qheads = model.ssm_groups, .vheads = vh, .keys = width, .values = width, .count = count, .in_stride = qkv, .gate_stride = vh, .out_stride = inner, .scale = scale, .gram = self.delta_gram });
        }
        try b.rmsNorm(self.mixed_out, k.norm, self.mixed_out, .{ .rows = count * vh, .width = width, .in_stride = width, .out_stride = width, .eps = model.rms_epsilon });
        try b.sigmoidGate(self.mixed_out, self.z, count * vh, width, width, 0);
        try self.mm(d.output, self.mixed_out, inner, self.output, hidden, count);
    }

    /// Sparse attention layer `il` over the rows at `position`: stores the
    /// rows' K, V, and raw index keys, and the key of every block they
    /// complete; rows whose complete blocks fit the budget attend densely,
    /// and once the last row's pass it every row attends over its selection
    /// (`sparseIndex`): through the verify pass up to 16 rows, else the
    /// materialized body under each row's block mask.
    /// With `cache_only` it ends once the rows are in the cache.
    fn attention(self: *Plan, s: model.Attention, c: LayerConstants, il: usize, position: usize, count: usize, cache_only: bool, paged_pass: PagedPass) !void {
        if (self.paged) |p| if (il != model.mtp_block and !cache_only) {
            return switch (paged_pass) {
                .decode => self.attentionPagedDecode(p, s, c, il, position),
                .verify => self.attentionPagedVerify(p, s, c, il, position, count),
                .prefill => self.attentionPagedPrefill(p, s, c, il, position, count),
            };
        };
        const b = self.backend;
        const k = c.mixer.sparse_attention;
        const heads = model.heads;
        const kv_heads = model.kv_heads;
        const qw = model.query_width;
        const kw = model.kv_width;
        const dims = model.rope_dimensions;
        const parts = [_]Projection{
            .{ .weight = try self.weight(s.key), .output = self.k },
            .{ .weight = try self.weight(s.value), .output = self.v },
            .{ .weight = try self.weight(s.query_gate), .output = self.qg },
        };
        try self.projections(if (cache_only) parts[0..2] else &parts, .plain, count);
        if (count == 1) {
            if (!cache_only) try b.rmsNormRope(self.qg, k.query_norm, self.rope_table, self.q, .{ .rows = heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);
            try b.rmsNormRope(self.k, k.key_norm, self.rope_table, self.k, .{ .rows = kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);
        } else {
            if (!cache_only) try b.rmsNorm(self.qg, k.query_norm, self.q, .{ .rows = count * heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon });
            try b.rmsNorm(self.k, k.key_norm, self.k, .{ .rows = count * kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon });
            if (!cache_only) try b.ropeRows(self.q, self.rope_table, heads, hs, dims, position, count, qw, .split_half);
            try b.ropeRows(self.k, self.rope_table, kv_heads, hs, dims, position, count, kw, .split_half);
        }
        const cache = self.state.layers[runtime.cacheSlot(il)].attention;
        const precision = cache.keys.precision;
        try b.storeRows(&.{ .{ .dst = self.stateSlice(cache.keys.range(position, count)), .src = self.k, .count = count * kw }, .{ .dst = self.stateSlice(cache.values.range(position, count)), .src = self.v, .count = count * kw } }, precision);
        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const ring = self.stateFloats(self.state.layers[runtime.ringSlot(il)].recurrent.history);
        try self.mm(s.indexer.key, self.input, hidden, self.index_rows, index_width, count);
        const total = position + count;
        // Pool completed blocks BEFORE updating the ring so a long chunk cannot
        // wrap over the prior partial block's ring slots.
        const before = position / ratio;
        const after = total / ratio;
        if (after > before) {
            try b.sparseBlockKeysCompact(
                ring,
                self.index_rows,
                k.index_key_norm,
                self.rope_table,
                self.stateSlice(index.keys.range(0, after * ratio)),
                index_width,
                ratio,
                before,
                after - before,
                position,
                count,
                runtime.raw_ring_rows,
                index_width,
                index_width,
                model.rope_dimensions,
                model.rms_epsilon,
                index.keys.precision,
            );
        }
        try b.sparseRingWrite(self.index_rows, ring, index_width, position, count, runtime.raw_ring_rows, runtime.raw_ring_keep, index_width);
        if (cache_only) return;
        const sparse = after > budget;
        if (sparse) try self.sparseIndex(s, k, il, position, count);
        const keys = self.stateSlice(cache.keys.range(0, total));
        const values = self.stateSlice(cache.values.range(0, total));
        const scale = 1.0 / @sqrt(@as(f32, hs));
        const shape: metal.Backend.AttentionChunkShape = .{ .query_heads = heads, .kv_heads = kv_heads, .key_width = hs, .value_width = hs, .position = position, .count = count, .q_stride = qw, .out_stride = qw, .scale = scale, .precision = precision };
        if (count == 1 and !sparse) {
            try b.attentionDecode(keys, values, self.q, self.partials, self.mixed_out, .{ .query_heads = heads, .kv_heads = kv_heads, .key_width = hs, .value_width = hs, .visible = total, .scale = scale, .precision = precision });
        } else if (count <= metal.Backend.verify_max_rows) {
            var few = shape;
            if (sparse) few.index = .{ .blocks = self.lists, .block = ratio, .budget = budget };
            try b.attentionVerify(keys, values, self.q, self.partials, self.mixed_out, few);
        } else if (sparse and total > masked_max_rows) {
            // Each row reads its own selection, so the cost stops growing
            // with depth. The last slice is padded as the whole chunk is.
            const most = metal.Backend.verify_max_rows;
            var first: usize = 0;
            while (first < count) : (first += most) {
                var part = shape;
                part.position = position + first;
                part.count = @min(most, count - first);
                part.index = .{ .blocks = self.lists.slice(first * budget * 4, part.count * budget * 4), .block = ratio, .budget = budget };
                const rows = metal.Backend.attentionChunkRows(part.count);
                try b.attentionVerify(keys, values, self.q.slice(first * qw * 4, rows * qw * 4), self.partials, self.mixed_out.slice(first * qw * 4, rows * qw * 4), part);
            }
        } else {
            var chunk = shape;
            var chunk_keys = keys;
            var chunk_values = values;
            if (precision == .fp8_e4m3) {
                const stage = self.kv_stage orelse return error.InvalidShape;
                if (total * kw > self.kv_stage_half) return error.InvalidShape;
                const half_keys = stage.slice(0, total * kw * 2);
                const half_values = stage.slice(self.kv_stage_half * 2, total * kw * 2);
                try b.unpackFp8(&.{ .{ .dst = half_keys, .src = keys, .count = total * kw }, .{ .dst = half_values, .src = values, .count = total * kw } });
                chunk_keys = half_keys;
                chunk_values = half_values;
                chunk.precision = .f16;
            }
            if (sparse) {
                try b.sparseMask(self.lists, self.mask, position, count, ratio, budget, budget, self.mask_words);
                chunk.mask = .{ .words = self.mask, .stride = self.mask_words, .block = ratio };
            }
            try b.attentionChunkMaterialized(chunk_keys, chunk_values, self.q, self.mixed_out, self.strips, chunk);
        }
        try b.sigmoidGate(self.mixed_out, self.qg, count * heads, hs, 2 * hs, hs);
        try self.mm(s.output, self.mixed_out, qw, self.output, hidden, count);
    }

    /// L-3 early prefetch for QSA layer `target_il` during single-token paged
    /// decode or speculative verify (`self.paged != null`). When `async_overlap`
    /// is true (all normal runs), signals `p.event` and keeps recording GDN
    /// layers L-3..L-1 into the same command buffer for zero-bubble I/O overlap.
    fn pagedDecodePrefetch(self: *Plan, p: *paged_gpu.State, target_il: usize, position: usize, count: usize, async_overlap: bool, is_verify: bool) !void {
        const qsa_idx = target_il / 4;
        const existing_complete = position / ratio;
        if (existing_complete <= budget) {
            try p.resolvePrefetchAndReserveRange(qsa_idx, position, count, false, is_verify);
            return;
        }
        const b = self.backend;
        const l = &p.layers[qsa_idx];
        const target_layer = self.binding.layerAt(target_il);
        const target_c = self.constants[target_il];
        const ts = target_layer.mixer.sparse_attention;
        const tc = target_c.mixer.sparse_attention;
        try self.hyperRead(target_c.attention_hc, self.streams_rows, 1, p.early_alpha, p.early_input);
        try self.project(try self.indexerQueryWeight(target_il, ts.indexer.query), p.early_input, hidden, p.early_q, index_query_width, 1);
        const norm: metal.Backend.Norm = .{ .rows = model.indexer_heads, .width = index_width, .in_stride = index_width, .out_stride = index_width, .eps = model.rms_epsilon };
        try b.rmsNormRope(p.early_q, tc.index_query_norm, self.rope_table, p.early_q, norm, model.rope_dimensions, position, .split_half);
        if (l.has_prev_q) {
            try b.sparseBlendQuery(p.early_q, l.prev_q_buf, p.early_q, index_query_width, paged_gpu.prefetch_blend_alpha);
        }
        const index = self.state.layers[runtime.indexSlot(target_il)].attention;
        const block_keys = self.stateSlice(index.keys.range(0, existing_complete * ratio));
        const scale = 1.0 / @sqrt(@as(f32, index_width));
        try b.sparseScoresCached(
            p.early_q,
            block_keys,
            self.block_scores,
            l.slot_table_buf,
            model.indexer_heads,
            index_width,
            1,
            existing_complete,
            index_query_width,
            index_width,
            self.max_blocks,
            scale,
            l.pool.bonus,
            false,
            index.keys.precision,
        );
        try b.sparseSelect(self.block_scores, p.prefListBuf(qsa_idx), existing_complete * ratio - 1, 1, ratio, budget, self.max_blocks, budget);
        if (async_overlap) {
            const sig_val = p.queueAsyncSegment(qsa_idx, position, count, is_verify);
            try b.encodeSignalEvent(p.event, sig_val);
        } else {
            try b.commit();
            try p.resolvePrefetchAndReserveRange(qsa_idx, position, count, true, is_verify);
            try b.begin();
        }
    }

    /// Multi-row paged sparse attention for a speculative verify batch
    /// (`1 <= count <= max_verify_rows`) inside a single overlapped command buffer.
    fn attentionPagedVerify(self: *Plan, p: *paged_gpu.State, s: model.Attention, c: LayerConstants, il: usize, position: usize, count: usize) !void {
        const b = self.backend;
        const k = c.mixer.sparse_attention;
        const heads = model.heads;
        const kv_heads = model.kv_heads;
        const qw = model.query_width;
        const kw = model.kv_width;
        const dims = model.rope_dimensions;
        const qsa_idx = il / 4;
        const l = &p.layers[qsa_idx];

        const parts = [_]Projection{
            .{ .weight = try self.weight(s.key), .output = self.k },
            .{ .weight = try self.weight(s.value), .output = self.v },
            .{ .weight = try self.weight(s.query_gate), .output = self.qg },
        };
        try self.projections(&parts, .plain, count);
        if (count == 1) {
            try b.rmsNormRope(self.qg, k.query_norm, self.rope_table, self.q, .{ .rows = heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);
            try b.rmsNormRope(self.k, k.key_norm, self.rope_table, self.k, .{ .rows = kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);
        } else {
            try b.rmsNorm(self.qg, k.query_norm, self.q, .{ .rows = count * heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon });
            try b.rmsNorm(self.k, k.key_norm, self.k, .{ .rows = count * kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon });
            try b.ropeRows(self.q, self.rope_table, heads, hs, dims, position, count, qw, .split_half);
            try b.ropeRows(self.k, self.rope_table, kv_heads, hs, dims, position, count, kw, .split_half);
        }

        if (p.waitValFor(qsa_idx)) |wait_val| {
            try b.encodeWaitEvent(p.event, wait_val);
        }

        const total = position + count;
        const before = position / ratio;
        const after = total / ratio;
        if (position % ratio != 0 and after > before) {
            try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
        }
        try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);

        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const ring = self.stateFloats(self.state.layers[runtime.ringSlot(il)].recurrent.history);
        try self.mm(s.indexer.key, self.input, hidden, self.index_rows, index_width, count);
        if (after > before) {
            try b.sparseBlockKeysCompact(
                ring,
                self.index_rows,
                k.index_key_norm,
                self.rope_table,
                self.stateSlice(index.keys.range(0, after * ratio)),
                index_width,
                ratio,
                before,
                after - before,
                position,
                count,
                runtime.raw_ring_rows,
                index_width,
                index_width,
                model.rope_dimensions,
                model.rms_epsilon,
                index.keys.precision,
            );
        }
        try b.sparseRingWrite(self.index_rows, ring, index_width, position, count, runtime.raw_ring_rows, runtime.raw_ring_keep, index_width);

        const verify_list = p.verifyListBuf(qsa_idx);
        const did_select = after > budget;
        if (did_select) {
            const norm: metal.Backend.Norm = .{ .rows = count * model.indexer_heads, .width = index_width, .in_stride = index_width, .out_stride = index_width, .eps = model.rms_epsilon };
            try self.project(try self.indexerQueryWeight(il, s.indexer.query), self.input, hidden, self.index_query, index_query_width, count);
            if (count == 1) {
                try b.rmsNormRope(self.index_query, k.index_query_norm, self.rope_table, self.index_query, norm, model.rope_dimensions, position, .split_half);
            } else {
                try b.rmsNorm(self.index_query, k.index_query_norm, self.index_query, norm);
                try b.ropeRows(self.index_query, self.rope_table, model.indexer_heads, index_width, model.rope_dimensions, position, count, index_query_width, .split_half);
            }
            try b.copy(l.verify_q_buf, self.index_query, count * index_query_width);
            const idx_scale = 1.0 / @sqrt(@as(f32, index_width));
            var first: usize = 0;
            while (first < count) : (first += self.score_rows) {
                const rows = @min(self.score_rows, count - first);
                const at = position + first;
                const blocks = (at + rows) / ratio;
                const block_keys = self.stateSlice(index.keys.range(0, blocks * ratio));
                try b.sparseScoresCached(
                    self.index_query.slice(first * index_query_width * 4, rows * index_query_width * 4),
                    block_keys,
                    self.block_scores,
                    l.slot_table_buf,
                    model.indexer_heads,
                    index_width,
                    rows,
                    blocks,
                    index_query_width,
                    index_width,
                    self.max_blocks,
                    idx_scale,
                    0.0,
                    true,
                    index.keys.precision,
                );
                try b.sparseSelect(self.block_scores, verify_list.slice(first * budget * 4, rows * budget * 4), at, rows, ratio, budget, self.max_blocks, budget);
            }
        }
        l.pending_verify = .{
            .start_pos = position,
            .count = count,
            .before = before,
            .after = after,
            .did_select = did_select,
        };

        const scale = 1.0 / @sqrt(@as(f32, hs));
        try b.attentionPaged(l.pool_buf, l.tail_buf, self.q, self.partials, self.mixed_out, verify_list, l.slot_table_buf, .{
            .query_heads = heads,
            .kv_heads = kv_heads,
            .head_size = hs,
            .position = position,
            .count = count,
            .q_stride = qw,
            .out_stride = qw,
            .scale = scale,
            .block_size = ratio,
            .budget = budget,
            .complete_total = after,
            .precision = p.precision,
        });
        try b.sigmoidGate(self.mixed_out, self.qg, count * heads, hs, 2 * hs, hs);
        try self.mm(s.output, self.mixed_out, qw, self.output, hidden, count);
    }

    /// Single-token paged sparse attention at QSA layer `il` (`self.paged != null`).
    fn attentionPagedDecode(self: *Plan, p: *paged_gpu.State, s: model.Attention, c: LayerConstants, il: usize, position: usize) !void {
        const b = self.backend;
        const k = c.mixer.sparse_attention;
        const heads = model.heads;
        const kv_heads = model.kv_heads;
        const qw = model.query_width;
        const kw = model.kv_width;
        const dims = model.rope_dimensions;
        const qsa_idx = il / 4;
        const l = &p.layers[qsa_idx];

        const parts = [_]Projection{
            .{ .weight = try self.weight(s.key), .output = self.k },
            .{ .weight = try self.weight(s.value), .output = self.v },
            .{ .weight = try self.weight(s.query_gate), .output = self.qg },
        };
        try self.projections(&parts, .plain, 1);
        try b.rmsNormRope(self.qg, k.query_norm, self.rope_table, self.q, .{ .rows = heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);
        try b.rmsNormRope(self.k, k.key_norm, self.rope_table, self.k, .{ .rows = kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon }, dims, position, .split_half);

        // Wait for the async L-3 prefetch + slot_table update right before
        // touching `pool_buf` / `slot_table_buf`, maximizing overlap with the
        // 3 GDN layers and layer L's Q/K/V projections.
        if (p.waitValFor(qsa_idx)) |wait_val| {
            try b.encodeWaitEvent(p.event, wait_val);
        }

        if ((position + 1) % ratio == 0) {
            try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, ratio - 1, kw, ratio, position / ratio, p.precision);
        }
        try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, 1, kw, ratio, p.precision);

        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const ring = self.stateFloats(self.state.layers[runtime.ringSlot(il)].recurrent.history);
        try self.mm(s.indexer.key, self.input, hidden, self.index_rows, index_width, 1);
        const total = position + 1;
        const before = position / ratio;
        const after = total / ratio;
        if (after > before) {
            try b.sparseBlockKeysCompact(
                ring,
                self.index_rows,
                k.index_key_norm,
                self.rope_table,
                self.stateSlice(index.keys.range(0, after * ratio)),
                index_width,
                ratio,
                before,
                after - before,
                position,
                1,
                runtime.raw_ring_rows,
                index_width,
                index_width,
                model.rope_dimensions,
                model.rms_epsilon,
                index.keys.precision,
            );
        }
        try b.sparseRingWrite(self.index_rows, ring, index_width, position, 1, runtime.raw_ring_rows, runtime.raw_ring_keep, index_width);

        const layer_list = p.layerListBuf(qsa_idx);
        if (after > budget) {
            const norm: metal.Backend.Norm = .{ .rows = model.indexer_heads, .width = index_width, .in_stride = index_width, .out_stride = index_width, .eps = model.rms_epsilon };
            try self.project(try self.indexerQueryWeight(il, s.indexer.query), self.input, hidden, l.prev_q_buf, index_query_width, 1);
            try b.rmsNormRope(l.prev_q_buf, k.index_query_norm, self.rope_table, l.prev_q_buf, norm, model.rope_dimensions, position, .split_half);
            l.has_prev_q = true;
            const block_keys = self.stateSlice(index.keys.range(0, after * ratio));
            const idx_scale = 1.0 / @sqrt(@as(f32, index_width));
            try b.sparseScoresCached(
                l.prev_q_buf,
                block_keys,
                self.block_scores,
                l.slot_table_buf,
                model.indexer_heads,
                index_width,
                1,
                after,
                index_query_width,
                index_width,
                self.max_blocks,
                idx_scale,
                0.0,
                true,
                index.keys.precision,
            );
            try b.sparseSelect(self.block_scores, layer_list, position, 1, ratio, budget, self.max_blocks, budget);
            l.pending_touch = true;
        }
        const scale = 1.0 / @sqrt(@as(f32, hs));
        try b.attentionPaged(l.pool_buf, l.tail_buf, self.q, self.partials, self.mixed_out, layer_list, l.slot_table_buf, .{
            .query_heads = heads,
            .kv_heads = kv_heads,
            .head_size = hs,
            .position = position,
            .count = 1,
            .q_stride = qw,
            .out_stride = qw,
            .scale = scale,
            .block_size = ratio,
            .budget = budget,
            .complete_total = after,
            .precision = p.precision,
        });
        try b.sigmoidGate(self.mixed_out, self.qg, heads, hs, 2 * hs, hs);
        try self.mm(s.output, self.mixed_out, qw, self.output, hidden, 1);
    }

    /// Multi-row paged prefill at QSA layer `il` (`self.paged != null`): packs
    /// completed blocks to `Store` and attends in pool-bounded sub-batches so
    /// prefill stays exact at any `cache_mb`.
    fn attentionPagedPrefill(self: *Plan, p: *paged_gpu.State, s: model.Attention, c: LayerConstants, il: usize, position: usize, count: usize) !void {
        const b = self.backend;
        const k = c.mixer.sparse_attention;
        const heads = model.heads;
        const kv_heads = model.kv_heads;
        const qw = model.query_width;
        const kw = model.kv_width;
        const dims = model.rope_dimensions;
        const qsa_idx = il / 4;
        const l = &p.layers[qsa_idx];

        const parts = [_]Projection{
            .{ .weight = try self.weight(s.key), .output = self.k },
            .{ .weight = try self.weight(s.value), .output = self.v },
            .{ .weight = try self.weight(s.query_gate), .output = self.qg },
        };
        try self.projections(&parts, .plain, count);
        try b.rmsNorm(self.qg, k.query_norm, self.q, .{ .rows = count * heads, .width = hs, .in_stride = 2 * hs, .out_stride = hs, .eps = model.rms_epsilon });
        try b.rmsNorm(self.k, k.key_norm, self.k, .{ .rows = count * kv_heads, .width = hs, .in_stride = hs, .out_stride = hs, .eps = model.rms_epsilon });
        try b.ropeRows(self.q, self.rope_table, heads, hs, dims, position, count, qw, .split_half);
        try b.ropeRows(self.k, self.rope_table, kv_heads, hs, dims, position, count, kw, .split_half);

        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const ring = self.stateFloats(self.state.layers[runtime.ringSlot(il)].recurrent.history);
        try self.mm(s.indexer.key, self.input, hidden, self.index_rows, index_width, count);
        const total = position + count;
        const before = position / ratio;
        const after = total / ratio;
        if (after > before) {
            try b.sparseBlockKeysCompact(
                ring,
                self.index_rows,
                k.index_key_norm,
                self.rope_table,
                self.stateSlice(index.keys.range(0, after * ratio)),
                index_width,
                ratio,
                before,
                after - before,
                position,
                count,
                runtime.raw_ring_rows,
                index_width,
                index_width,
                model.rope_dimensions,
                model.rms_epsilon,
                index.keys.precision,
            );
        }
        try b.sparseRingWrite(self.index_rows, ring, index_width, position, count, runtime.raw_ring_rows, runtime.raw_ring_keep, index_width);

        if (after > budget) {
            try self.sparseIndex(s, k, il, position, count);
            try b.copy(l.prev_q_buf, rowOf(self.index_query, count - 1, index_query_width), index_query_width);
            l.has_prev_q = true;
        }
        // Finish projections, block keys, and selection before mutating slots.
        try b.commit();

        try p.reservePrefillBlocks(qsa_idx, before, after);
        try b.begin();
        if (position % ratio != 0 and after > before) {
            try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
        }
        try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);
        try b.commit();
        try p.flushPrefillBlocks(qsa_idx, before, after);

        const lists_host = @as([*]const u32, @ptrCast(@alignCast(self.lists.host)))[0 .. count * budget];
        const scale = 1.0 / @sqrt(@as(f32, hs));
        var start_row: usize = 0;
        while (start_row < count) {
            const end_row = try p.loadPrefillSubBatch(qsa_idx, position, count, start_row, metal.Backend.verify_max_rows, lists_host, after);
            const sub = end_row - start_row;
            try b.begin();
            try b.attentionPaged(
                l.pool_buf,
                l.tail_buf,
                self.q.slice(start_row * qw * 4, sub * qw * 4),
                self.partials,
                self.mixed_out.slice(start_row * qw * 4, sub * qw * 4),
                self.lists.slice(start_row * budget * 4, sub * budget * 4),
                l.slot_table_buf,
                .{
                    .query_heads = heads,
                    .kv_heads = kv_heads,
                    .head_size = hs,
                    .position = position + start_row,
                    .count = sub,
                    .q_stride = qw,
                    .out_stride = qw,
                    .scale = scale,
                    .block_size = ratio,
                    .budget = budget,
                    .complete_total = after,
                    .precision = p.precision,
                },
            );
            try b.commit();
            start_row = end_row;
        }

        try b.begin();
        try b.sigmoidGate(self.mixed_out, self.qg, count * heads, hs, 2 * hs, hs);
        try self.mm(s.output, self.mixed_out, qw, self.output, hidden, count);
    }

    /// The indexer over the rows at `position`: index queries normalized and
    /// rotated at each row's position, scored against the stored block keys,
    /// and each row's selection into `lists`, in groups of `score_rows`.
    fn sparseIndex(self: *Plan, s: model.Attention, k: anytype, il: usize, position: usize, count: usize) !void {
        const b = self.backend;
        const heads = model.indexer_heads;
        const norm: metal.Backend.Norm = .{ .rows = count * heads, .width = index_width, .in_stride = index_width, .out_stride = index_width, .eps = model.rms_epsilon };
        try self.project(try self.indexerQueryWeight(il, s.indexer.query), self.input, hidden, self.index_query, index_query_width, count);
        if (count == 1) {
            try b.rmsNormRope(self.index_query, k.index_query_norm, self.rope_table, self.index_query, norm, model.rope_dimensions, position, .split_half);
        } else {
            try b.rmsNorm(self.index_query, k.index_query_norm, self.index_query, norm);
            try b.ropeRows(self.index_query, self.rope_table, heads, index_width, model.rope_dimensions, position, count, index_query_width, .split_half);
        }
        const index = self.state.layers[runtime.indexSlot(il)].attention;
        const scale = 1.0 / @sqrt(@as(f32, index_width));
        var first: usize = 0;
        while (first < count) : (first += self.score_rows) {
            const rows = @min(self.score_rows, count - first);
            const at = position + first;
            const blocks = (at + rows) / ratio;
            const block_keys = self.stateSlice(index.keys.range(0, blocks * ratio));
            try b.sparseScoresPrecision(self.index_query.slice(first * index_query_width * 4, rows * index_query_width * 4), block_keys, self.block_scores, heads, index_width, rows, blocks, index_query_width, index_width, self.max_blocks, scale, index.keys.precision);
            try b.sparseSelect(self.block_scores, self.lists.slice(first * budget * 4, rows * budget * 4), at, rows, ratio, budget, self.max_blocks, budget);
        }
    }

    /// The routed experts (top `experts_used`, renormalized softmax) and the
    /// shared expert scaled by its sigmoid gate, over `input` rows into
    /// `output` rows. A few rows take each slot's gathered matvec; more are
    /// grouped by expert for the gathered tiles.
    fn mixture(self: *Plan, e: model.Experts, c: LayerConstants, il: usize, count: usize) !void {
        const b = self.backend;
        const n = count * k_used;
        const indices = self.tapSlice(il, count) orelse self.indices;
        try self.mm(e.router, self.input, hidden, self.router_logits, model.experts, count);
        try b.route(self.router_logits, model.experts, k_used, count, model.experts, indices, self.route_weights);
        const gate = try self.expertWeight(e.gate);
        const up = try self.expertWeight(e.up);
        const down = try self.expertWeight(e.down);
        if (count <= matvec_expert_rows) {
            try b.matvecExpertsGrouped(gate.buffer, gate.tensor, indices, n, self.input, hidden, k_used, self.expert_gate, ff);
            try b.matvecExpertsGrouped(up.buffer, up.tensor, indices, n, self.input, hidden, k_used, self.expert_up, ff);
            try b.siluMul(self.expert_gate, self.expert_up, n * ff);
            try b.matvecExperts(down.buffer, down.tensor, indices, n, self.expert_gate, ff, self.expert_out, hidden);
        } else {
            try b.expertLists(indices, count, k_used, model.experts, self.expert_lists);
            try b.matmulExperts(gate.buffer, gate.tensor, self.expert_lists, count, k_used, self.input, hidden, k_used, self.expert_gate, ff);
            try b.matmulExperts(up.buffer, up.tensor, self.expert_lists, count, k_used, self.input, hidden, k_used, self.expert_up, ff);
            try b.siluMul(self.expert_gate, self.expert_up, n * ff);
            try b.matmulExperts(down.buffer, down.tensor, self.expert_lists, count, k_used, self.expert_gate, ff, 1, self.expert_out, hidden);
        }
        try b.combineExperts(self.expert_out, self.route_weights, indices, null, self.output, .{ .columns = hidden, .slots = k_used, .rows = count, .experts = model.experts, .in_stride = hidden, .out_stride = hidden });
        try self.projections(&.{
            .{ .weight = try self.weight(e.shared_gate), .output = self.shared_gate },
            .{ .weight = try self.weight(e.shared_up), .output = self.shared_up },
        }, .silu_mul_pair, count);
        try self.mm(e.shared_down, self.shared_gate, ff, self.shared_out, hidden, count);
        try b.sharedExpertAdd(self.output, self.shared_out, c.shared_router, self.input, hidden, count, hidden, hidden);
    }

    /// Copies the last head's logits out of the shared buffer; valid after a
    /// `step` or `prefill` that computed them and until the next.
    pub fn readLogits(self: *Plan, out: []f32) !void {
        return self.readout.readLogits(out);
    }
};

/// A `Readers` job that counts each item it is handed.
const Counted = struct {
    hits: []std.atomic.Value(u32),

    fn work(job: Counted, reader: usize, stride: usize) void {
        var i = reader;
        while (i < job.hits.len) : (i += stride) _ = job.hits[i].fetchAdd(1, .monotonic);
    }
};
const CountedPool = Readers(Counted, Counted.work, 4, 3);

fn expectHits(hits: []std.atomic.Value(u32), want: u32) !void {
    for (hits) |*hit| try std.testing.expectEqual(want, hit.load(.monotonic));
}

test "readers: a job under the floor, or no Io, starts none" {
    var hits: [8]std.atomic.Value(u32) = @splat(.init(0));
    var pool: CountedPool = .{ .io = std.testing.io };
    defer pool.deinit();
    pool.start(.{ .hits = hits[0..2] }, 2);
    pool.start(.{ .hits = hits[0..0] }, 0);
    pool.wait();
    try std.testing.expectEqual(@as(usize, 0), pool.spawned);
    var cold: CountedPool = .{ .io = null };
    defer cold.deinit();
    cold.start(.{ .hits = &hits }, hits.len);
    cold.wait();
    try std.testing.expectEqual(@as(usize, 0), cold.spawned);
    try expectHits(&hits, 0);
}

test "readers: one job takes each item once, a reader per item up to the most" {
    // The Io may grant fewer tasks than asked for; the items are taken
    // exactly once all the same.
    for ([_]usize{ 3, 11 }) |items| {
        var hits: [11]std.atomic.Value(u32) = @splat(.init(0));
        var pool: CountedPool = .{ .io = std.testing.io };
        defer pool.deinit();
        pool.start(.{ .hits = hits[0..items] }, items);
        pool.wait();
        try std.testing.expect(pool.spawned >= 1 and pool.spawned <= @min(4, items));
        try expectHits(hits[0..items], 1);
        try expectHits(hits[items..], 0);
    }
}

test "readers: later jobs reuse the first job's readers, one job at a time" {
    var first: [3]std.atomic.Value(u32) = @splat(.init(0));
    var pool: CountedPool = .{ .io = std.testing.io };
    defer pool.deinit();
    pool.start(.{ .hits = &first }, first.len);
    const spawned = pool.spawned;
    try std.testing.expect(spawned >= 1 and spawned <= 3);
    var rounds: [5][10]std.atomic.Value(u32) = @splat(@splat(.init(0)));
    for (&rounds) |*round| {
        // `start` waits for the job before it.
        pool.start(.{ .hits = round }, round.len);
        try std.testing.expectEqual(spawned, pool.spawned);
    }
    pool.wait();
    try expectHits(&first, 1);
    for (&rounds) |*round| try expectHits(round, 1);
    // A job under the floor still waits for the one before it.
    var last: [10]std.atomic.Value(u32) = @splat(.init(0));
    pool.start(.{ .hits = &last }, last.len);
    pool.start(.{ .hits = last[0..0] }, 0);
    try expectHits(&last, 1);
}

test "readers: deinit right after start joins every reader" {
    for (0..8) |_| {
        var hits: [16]std.atomic.Value(u32) = @splat(.init(0));
        var pool: CountedPool = .{ .io = std.testing.io };
        pool.start(.{ .hits = &hits }, hits.len);
        pool.deinit();
        for (&hits) |*hit| try std.testing.expect(hit.load(.monotonic) <= 1);
        pool.deinit();
        try std.testing.expectEqual(@as(usize, 0), pool.spawned);
    }
}
