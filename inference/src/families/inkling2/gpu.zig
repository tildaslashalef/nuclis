//! Inkling 2 on Metal: one command buffer records the 48 applications of
//! the 24 stored blocks over a batch of rows, what
//! `cpu.zig`'s `Runtime.step` computes per token (that file is the
//! reference and names each stage). A decode step is a batch of one row on
//! the decode kernels; a prompt chunk and a verify batch take the tiles,
//! the gathered experts, and the materialized attention.
//!
//! The session is the CPU runtime's layout (`cpu.zig`'s `layouts`),
//! wrapped whole as one buffer: each application's KV rows and its
//! convolution history live there, so snapshots, rewinds, and resets are
//! the session's, and a chunk's convolutions read the history the last
//! chunk left. The residual bookkeeping (which blocks are open, the core's
//! bank) is host integers, the same for every row and every token.
//! A verify batch leaves the convolution histories at its start and copies
//! its rows' convolution inputs to the tape; `replayRows` shifts the kept
//! ones in (the history is a pure shift register of its inputs). A bound
//! DSpark drafter (`draft_gpu.zig`) reads each row's commit row, which
//! the forward captures while it records.
//! docs/models/inkling2.md § Metal says what the plan covers.
const std = @import("std");
const DraftStop = @import("../../core/runtime/draft.zig").Stop;
const model = @import("model.zig");
const models = @import("../../models/root.zig");
const runtime = @import("cpu.zig");
const weights = @import("../../core/runtime/weights.zig");
const session = @import("../../core/runtime/session.zig");
const sampling = @import("../../text/sampling/root.zig");
const metal = @import("../../gpu/metal/root.zig");
const chat_plan = @import("../../blocks/chat_plan.zig");
const cpu = @import("../../cpu/root.zig");
const Tensor = @import("../../core/formats/gguf.zig").Tensor;
const Buffer = metal.Buffer;
const observer_types = @import("../../core/runtime/observer.zig");
const dspark = @import("draft.zig");
const dspark_metal = @import("draft_gpu.zig");
const paged_mod = @import("paged/root.zig");
const paged_gpu = paged_mod.gpu;
const paged_prefill = paged_mod.prefill;

pub const Observer = observer_types.Observer;

pub const vocabulary = model.vocabulary;
/// Rows a verify batch may hold: the attention's few-row pass.
pub const max_verify_rows = metal.Backend.verify_max_rows;
/// Batches of at most this many rows run their experts through the
/// gathered matvec, one slot at a time, instead of the gathered tiles
/// (docs/models/inkling2.md § Metal).
pub const matvec_expert_rows = 32;

const E = model.embedding;
const hd = model.head_size;
const taps = model.conv_taps;
const ff = model.expert_feed_forward;
const k_used = model.experts_used;
const rl = model.relative_length;
const qw = model.query_width;
const kw = model.kv_width;
/// Closed blocks a residual holds at once, and the core's bank
/// (`cpu.zig`'s `max_blocks` and `max_bank`).
const max_blocks = model.stored_blocks / model.residual_span;
const max_bank = model.core_blocks / model.residual_span;
/// Floats of one row's states: the closed blocks, then `cur` while a mix
/// reads it.
const state_stride = (max_blocks + 1) * E;
const eps = model.rms_epsilon;
/// Floats of one application's convolution channels, K, V, attention out,
/// FFN out, as its history orders them; one tape row of an application.
const conv_channels = runtime.conv_channels;
/// Rows the verify tape holds: every verify batch.
const tape_rows = max_verify_rows;

const LoopSpan = struct {
    buffer: Buffer,
    down_off: [3]u32,
    gain_off: [3]u32,
    forget_off: [3]u32,
};

const LoopWeights = struct {
    down: [4]Weight,
    gain: [4]Weight,
    forget: [4]Weight,
    span: ?LoopSpan,
};

/// A stored block's 6 (sliding) or 8 (global) attention-input projection
/// matrices wrapped as one span for single-dispatch `matvecMulti` decode.
const AttnSpan = struct {
    buffer: Buffer,
    count: usize,
    /// Order: q, gate, relative, sink, key, value [, key_conv_proj, value_conv_proj].
    weight_off: [8]usize,
    encoding: [8]u32,
    stride: [8]usize,
    rows: [8]usize,
};

/// A stored block's small F32 tensors and pre-resolved weight handles.
const Constants = struct {
    /// Sliding: `[attn_norm]`; global: the q, k, and v input norms.
    norms: [3]?Buffer,
    /// Contiguous `[q_norm; k_norm; v_norm]` on global blocks, or `norms[0]` on sliding.
    norms_packed: Buffer,
    /// Contiguous `[query_clip; relative_clip]` (`qw + heads * rl` floats) for
    /// fused decode/verify attention clipping.
    qr_clip: Buffer,
    query_clip: Buffer,
    relative_clip: Buffer,
    /// Contiguous `[key_conv; value_conv]` (`2 * kw * taps` floats) for fused
    /// K/V decode; `key_conv` and `value_conv` are its two halves.
    kv_conv: Buffer,
    key_conv: Buffer,
    value_conv: Buffer,
    attention_post_conv: Buffer,
    ffn_post_conv: Buffer,
    attention_query: ?Buffer,
    /// Rows of `attention_query`: 3 on a global block, 1 on a sliding one.
    attention_queries: usize,
    ffn_query: Buffer,
    ffn_norm: Buffer,
    router_bias: Buffer,
    gate_up_scale: ?Buffer,
    down_scale: ?Buffer,
    loop_weights: ?LoopWeights,
    w_query: Weight,
    w_key: Weight,
    w_value: Weight,
    w_gate: Weight,
    w_output: Weight,
    w_relative: Weight,
    w_sink: Weight,
    w_relative_bias: Weight,
    w_key_conv_proj: ?Weight,
    w_value_conv_proj: ?Weight,
    w_router: Weight,
    w_gate_up: ExpertWeight,
    w_down: ExpertWeight,
    attn_span: ?AttnSpan,
};

const Weight = struct { buffer: Buffer, matrix: cpu.Matrix };
const ExpertWeight = struct { buffer: Buffer, tensor: cpu.ExpertMatrix };

/// Whether an attached adapter reaches one of a block's attention-input
/// projections: the span's merged dispatches add no delta, so such a block
/// projects one matrix at a time.
fn spanHasLora(b: *const metal.Backend, c: *const Constants) bool {
    if (b.lora == null) return false;
    for ([_]Weight{ c.w_query, c.w_gate, c.w_relative, c.w_sink, c.w_key, c.w_value }) |w| {
        if (b.hasLoraMatrix(w.matrix)) return true;
    }
    for ([_]?Weight{ c.w_key_conv_proj, c.w_value_conv_proj }) |maybe| if (maybe) |w| {
        if (b.hasLoraMatrix(w.matrix)) return true;
    };
    return false;
}

/// Whether an attached adapter reaches one of a core block's loop
/// controller matrices, which the fused controller kernels read raw.
fn loopHasLora(b: *const metal.Backend, lw: LoopWeights) bool {
    if (b.lora == null) return false;
    for (0..4) |m| for ([_]Weight{ lw.down[m], lw.gain[m], lw.forget[m] }) |w| {
        if (b.hasLoraMatrix(w.matrix)) return true;
    };
    return false;
}

pub const Plan = struct {
    /// Every `verify` / `verifyGreedy` records its convolution inputs onto the
    /// tape without mutating the recurrent histories, so the engine can skip
    /// copying the 3.7 MB recurrent state before verify.
    pub const verify_uses_tape = true;

    alloc: std.mem.Allocator,
    backend: *metal.Backend,
    view: weights.View,
    binding: model.Binding,
    state: session.Session,
    state_buffer: Buffer,
    constants: []Constants,
    token_norm: Buffer,
    output_norm: Buffer,
    output_query: Buffer,
    w_embed: Weight,
    w_output: Weight,
    /// Core blocks' 4 depth-mix queries each, in module order (q, k, v, ffn).
    loop_queries: Buffer,
    /// A row of ones: the per-head value norm has no weight.
    ones: Buffer, // hd
    /// One u32 zero: `gatherRows`'s map for a strided row copy.
    zero_map: Buffer,
    /// The prompt rows one command buffer records.
    chunk: usize,
    /// Rows every batch buffer holds: the chunk or a verify batch, padded
    /// to the matmul tile (`n` in the counts below).
    capacity_rows: usize,
    /// The verify head and the tape exist (a drafter was asked for).
    has_draft: bool,
    /// The DSpark drafter, when the binding carries one and a draft was
    /// asked for; its caches are session layers from `2 · block_count`.
    spark: ?dspark_metal.Draft,
    /// The verify tape: per application, `tape_rows` rows of the batch's
    /// convolution inputs (`conv_channels` each); a float without a drafter.
    tape: Buffer,
    /// The batch being recorded copies its convolution inputs to the tape
    /// instead of advancing the histories.
    taping: bool,
    /// Each row's commit row (`dspark.hidden_width`: `cur` entering the
    /// three tap applications, then the head's normed input) while
    /// `capturing`; a float without the drafter.
    capture: Buffer, // n × dspark.hidden_width
    capturing: bool,
    /// Rows currently valid in `self.capture` from the last taped verify.
    capture_rows: usize,
    /// Uniform float stride between consecutive applications' recurrent
    /// histories in `state_buffer` for 1-dispatch `convolutionHistoryBatch`,
    /// or 0 if non-uniform.
    history_layer_stride: usize,

    // A batch's activations, row-major (F32 counts in comments).
    cur: Buffer, // n × E
    projected: Buffer, // n × E
    convolved: Buffer, // n × E
    expert_out: Buffer, // n × E
    prelude_cur: Buffer, // n × E
    /// The experts' mixed input, and the head's.
    mixed: Buffer, // n × E
    states: Buffer, // n × state_stride
    bank: Buffer, // n × max_bank × E
    messages: Buffer, // n × 4 × E
    /// Each row's three attention inputs (q, k, v).
    inputs: Buffer, // n × 3 × E
    /// The normed inputs, one contiguous plane each, so the projections
    /// read rows of `E`.
    normed: Buffer, // 3 × n × E
    joined: Buffer, // n × 2E
    rank: Buffer, // n × gate_rank
    gains: Buffer, // n × E
    forgets: Buffer, // n × E
    /// Backing buffer for `q`, `gate`, `relative`, `sinks` (for `matvecMulti`).
    qgrs: Buffer,
    q: Buffer, // n × query_width (slice of packed qgrs buffer)
    gate: Buffer, // n × query_width (slice of packed qgrs buffer)
    mixed_out: Buffer, // n × query_width
    /// Backing buffer for `projected_k`, `projected_v`, `dynamic_k`, `dynamic_v`
    /// (for multi-row `matvecMultiRows` on verify batches).
    kv_proj: Buffer,
    projected_k: Buffer, // n × kv_width
    projected_v: Buffer, // n × kv_width
    /// Single-token contiguous `[k; v; dynamic_k; dynamic_v]` for merged
    /// projections and fused K/V conv+clip/norm+store.
    kv_proj_1: Buffer, // 2*kw + 2*kv_heads*taps
    /// The rows' keys and values before they are packed, when the cache is
    /// not F32 (an F32 cache takes them in place).
    k: Buffer, // n × kv_width
    v: Buffer, // n × kv_width
    relative: Buffer, // n × heads × rl (slice of packed qgrs buffer)
    sinks: Buffer, // n × heads (slice of packed qgrs buffer)
    dynamic_k: Buffer, // n × kv_heads × taps
    dynamic_v: Buffer, // n × kv_heads × taps
    partials: Buffer,
    /// The materialized attention's score strips; null when no batch is
    /// past the few-row pass.
    strips: ?Buffer,
    /// A Q8_0 cache's rows expanded to F16 for a chunk, keys then values,
    /// `capacity × kv_width` halves each; null otherwise.
    kv_stage: ?Buffer,
    router_logits: Buffer, // n × experts
    indices: Buffer, // n × k_used u32
    route_weights: Buffer, // n × k_used
    lists: Buffer,
    gate_up: Buffer, // n × k_used × 2·ff
    hidden: Buffer, // n × k_used × ff
    down: Buffer, // n × k_used × E
    /// The head's padded rows for one row; the first `vocabulary`,
    /// soft-capped, are the logits.
    padded_logits: Buffer, // padded_vocabulary
    /// The head's padded rows for a verify batch; a float when no drafter
    /// is bound.
    head_rows: Buffer, // matmulPadded(max_verify_rows) × padded_vocabulary
    readout: chat_plan.Readout(vocabulary, max_verify_rows),
    /// Every application's routing for the batch, while an observer asks.
    expert_tap: ?Buffer,
    tapping: bool,
    /// The projector's rows for the chunk being recorded, when it is an
    /// image span's; borrowed for that one chunk.
    image_rows: ?[]const f32,
    /// Isolated paged KV state when `kv_paging.mode != .off`; null on default runs.
    paged: ?*paged_gpu.State = null,
    paged_pass: PagedPass = .decode,
    grouped_pos: usize = 0,
    grouped_is_last_chunk: bool = false,

    const PagedPass = enum { prefill, decode, verify, grouped_prefill };

    /// The prompt chunk the engine should ask for (docs/models/inkling2.md
    /// § Metal).
    pub fn preferredChunk(binding: model.Binding, default: usize) usize {
        _ = binding;
        _ = default;
        return 1024;
    }

    /// `chunk` bounds the prompt rows one command buffer records and sizes
    /// the batch buffers. `kv` is every application's cache precision, the
    /// drafter's included. `draft` sizes the verify head and the tape, and
    /// loads the binding's DSpark drafter when it carries one; a plan
    /// without it refuses `verify`.
    pub fn init(alloc: std.mem.Allocator, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool) !Plan {
        return initImpl(alloc, null, backend, view, binding, capacity, chunk, kv, checkpoint, draft, .{}, null, null);
    }

    pub fn initPaged(alloc: std.mem.Allocator, io: std.Io, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Plan {
        if (!kv_paging.isEnabled()) return init(alloc, backend, view, binding, capacity, chunk, kv, checkpoint, draft);
        return initImpl(alloc, io, backend, view, binding, capacity, chunk, kv, checkpoint, draft, kv_paging, override_slots, cache_dir);
    }

    fn initImpl(alloc: std.mem.Allocator, io: ?std.Io, backend: *metal.Backend, view: weights.View, binding: model.Binding, capacity: usize, chunk: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Plan {
        if (chunk == 0 or chunk > metal.Backend.max_chunk_rows) return error.InvalidShape;
        const spark = draft and binding.dspark != null;
        var all: [2 * model.block_count + dspark.block_count]session.Layout = undefined;
        all[0 .. 2 * model.block_count].* = runtime.layouts(kv, chunk);
        if (kv_paging.isEnabled()) {
            for (0..model.block_count) |il| if (model.isGlobal(il)) {
                all[il] = .{ .recurrent = .{ .history = 1, .matrix = 1 } };
            };
        }
        // The drafter's caches keep every row: a block writes past the
        // position, ahead of what a windowed region's compaction admits.
        for (all[2 * model.block_count ..]) |*layout| layout.* = .{ .attention = .{ .key_row = dspark.kv_width, .value_row = dspark.kv_width, .precision = kv } };
        const used = 2 * model.block_count + @as(usize, if (spark) dspark.block_count else 0);
        var state = try session.Session.init(alloc, all[0..used], capacity, checkpoint);
        errdefer state.deinit();
        const paged_state: ?*paged_gpu.State = if (kv_paging.isEnabled())
            try paged_gpu.State.init(alloc, io orelse return error.UnsupportedConfiguration, backend, kv_paging, capacity, chunk, kv, override_slots, cache_dir)
        else
            null;
        errdefer if (paged_state) |p| p.deinit();
        const constants = try alloc.alloc(Constants, model.stored_blocks);
        errdefer alloc.free(constants);
        var self: Plan = undefined;
        self.alloc = alloc;
        self.backend = backend;
        self.view = view;
        self.binding = binding;
        self.state = state;
        self.constants = constants;
        self.chunk = chunk;
        self.has_draft = draft;
        self.spark = null;
        self.taping = false;
        self.capturing = false;
        self.capture_rows = 0;
        self.history_layer_stride = 0;
        self.expert_tap = null;
        self.tapping = false;
        self.image_rows = null;
        self.paged = paged_state;
        self.paged_pass = .decode;
        self.grouped_pos = 0;
        self.grouped_is_last_chunk = false;
        const rows: usize = if (draft) @max(chunk, max_verify_rows) else chunk;
        const n = metal.Backend.matmulPadded(rows);
        self.capacity_rows = n;
        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();
        self.state_buffer = try backend.wrap(state.memory);
        errdefer backend.unwrap(state.memory);
        // Verify uniform stride across the 48 applications' recurrent histories
        // so `replayRows` can advance all 48 in one 2-D dispatch.
        if (model.block_count > 1) {
            const base_off = state.offsetOf(std.mem.sliceAsBytes(state.layers[model.block_count].recurrent.history));
            const next_off = state.offsetOf(std.mem.sliceAsBytes(state.layers[model.block_count + 1].recurrent.history));
            if (next_off > base_off and (next_off - base_off) % 4 == 0) {
                const step_bytes = next_off - base_off;
                var uniform = true;
                for (0..model.block_count) |il| {
                    const off = state.offsetOf(std.mem.sliceAsBytes(state.layers[model.block_count + il].recurrent.history));
                    if (off != base_off + il * step_bytes) {
                        uniform = false;
                        break;
                    }
                }
                if (uniform) self.history_layer_stride = step_bytes / 4;
            }
        }
        for (&binding.blocks, constants) |*block, *c| {
            const query = block.attention_residual_query;
            const kv_conv = try created.create(2 * kw * taps * 4);
            try self.copyConstantInto(block.key_conv, kv_conv.floats()[0 .. kw * taps]);
            try self.copyConstantInto(block.value_conv, kv_conv.floats()[kw * taps ..][0 .. kw * taps]);
            var norms: [3]?Buffer = .{ null, null, null };
            var norms_packed: Buffer = undefined;
            switch (block.input) {
                .sliding => |s| {
                    const n0 = try self.constant(&created, s.norm);
                    norms = .{ n0, null, null };
                    norms_packed = n0;
                },
                .global => |g| {
                    norms_packed = try created.create(3 * E * 4);
                    try self.copyConstantInto(g.query_norm, norms_packed.floats()[0..E]);
                    try self.copyConstantInto(g.key_norm, norms_packed.floats()[E .. 2 * E]);
                    try self.copyConstantInto(g.value_norm, norms_packed.floats()[2 * E .. 3 * E]);
                    norms = .{
                        norms_packed.slice(0, E * 4),
                        norms_packed.slice(E * 4, E * 4),
                        norms_packed.slice(2 * E * 4, E * 4),
                    };
                },
            }
            const qr_clip = try created.create((qw + model.heads * rl) * 4);
            try self.copyConstantInto(block.query_clip, qr_clip.floats()[0..qw]);
            try self.copyConstantInto(block.relative_clip, qr_clip.floats()[qw..][0 .. model.heads * rl]);
            const attn_w = try self.initAttnWeights(block);
            c.* = .{
                .norms = norms,
                .norms_packed = norms_packed,
                .qr_clip = qr_clip,
                .query_clip = qr_clip.slice(0, qw * 4),
                .relative_clip = qr_clip.slice(qw * 4, model.heads * rl * 4),
                .kv_conv = kv_conv,
                .key_conv = kv_conv.slice(0, kw * taps * 4),
                .value_conv = kv_conv.slice(kw * taps * 4, kw * taps * 4),
                .attention_post_conv = try self.constant(&created, block.attention_post_conv),
                .ffn_post_conv = try self.constant(&created, block.ffn_post_conv),
                .attention_query = if (query) |t| try self.constant(&created, t) else null,
                .attention_queries = if (query) |t| @intCast(t.elements / E) else 0,
                .ffn_query = try self.constant(&created, block.ffn_residual_query),
                .ffn_norm = try self.constant(&created, block.ffn_norm),
                .router_bias = try self.constant(&created, block.router_bias),
                .gate_up_scale = if (block.gate_up_scale) |t| try self.constant(&created, t) else null,
                .down_scale = if (block.down_scale) |t| try self.constant(&created, t) else null,
                .loop_weights = if (block.loop) |loop| try self.initLoopWeights(loop) else null,
                .w_query = attn_w.query,
                .w_key = attn_w.key,
                .w_value = attn_w.value,
                .w_gate = attn_w.gate,
                .w_output = try self.weight(block.output),
                .w_relative = attn_w.relative,
                .w_sink = attn_w.sink,
                .w_relative_bias = blk: {
                    var w = try self.weight(block.relative_bias);
                    if (w.buffer.offset % 16 != 0) {
                        const aligned = try created.create(w.matrix.bytes.len);
                        @memcpy(aligned.host[0..w.matrix.bytes.len], w.matrix.bytes);
                        w.buffer = aligned;
                    }
                    break :blk w;
                },
                .w_key_conv_proj = attn_w.key_conv_proj,
                .w_value_conv_proj = attn_w.value_conv_proj,
                .w_router = try self.weight(block.router),
                .w_gate_up = try self.expertWeight(block.gate_up_experts),
                .w_down = try self.expertWeight(block.down_experts),
                .attn_span = attn_w.span,
            };
            if (query != null and c.attention_queries * E != query.?.elements) return error.InvalidShape;
        }
        self.token_norm = try self.constant(&created, binding.token_embedding_norm);
        self.output_norm = try self.constant(&created, binding.output_norm);
        self.output_query = try self.constant(&created, binding.output_residual_query);
        self.w_embed = try self.weight(binding.token_embedding);
        self.w_output = try self.weight(binding.output);
        self.loop_queries = try created.create(model.core_blocks * 4 * E * 4);
        for (0..model.core_blocks) |j| {
            const messages = binding.blocks[model.core_start + j].loop.?.messages;
            const raw = try view.bytes(messages);
            if (messages.encoding_id != 0 or raw.len != 4 * E * 4) return error.InvalidShape;
            const dst = self.loop_queries.floats()[j * 4 * E ..][0 .. 4 * E];
            for (dst, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        }
        self.ones = try created.create(hd * 4);
        @memset(self.ones.floats(), 1);
        self.zero_map = try created.create(4);
        @memset(self.zero_map.floats(), 0);
        inline for (.{ "cur", "projected", "convolved", "expert_out", "prelude_cur", "mixed", "gains", "forgets" }) |f| @field(self, f) = try created.create(n * E * 4);
        self.states = try created.create(n * state_stride * 4);
        self.bank = try created.create(n * max_bank * E * 4);
        self.messages = try created.create(n * 4 * E * 4);
        self.inputs = try created.create(n * 3 * E * 4);
        self.normed = try created.create(3 * n * E * 4);
        self.joined = try created.create(n * 2 * E * 4);
        self.rank = try created.create(n * model.gate_rank * 4);
        // Pack q, gate, relative, sinks into one buffer so 4-segment `matvecSegments`
        // binds a single output buffer (5 slots total <= 6).
        const q_bytes = n * qw * 4;
        const rel_bytes = n * model.heads * rl * 4;
        const sink_bytes = n * model.heads * 4;
        const qgrs = try created.create(2 * q_bytes + rel_bytes + sink_bytes);
        self.qgrs = qgrs;
        self.q = qgrs.slice(0, q_bytes);
        self.gate = qgrs.slice(q_bytes, q_bytes);
        self.relative = qgrs.slice(2 * q_bytes, rel_bytes);
        self.sinks = qgrs.slice(2 * q_bytes + rel_bytes, sink_bytes);
        self.mixed_out = try created.create(n * qw * 4);
        const kv_bytes = n * kw * 4;
        const dyn_bytes = n * model.kv_heads * taps * 4;
        const kv_proj = try created.create(2 * kv_bytes + 2 * dyn_bytes);
        self.kv_proj = kv_proj;
        self.projected_k = kv_proj.slice(0, kv_bytes);
        self.projected_v = kv_proj.slice(kv_bytes, kv_bytes);
        self.dynamic_k = kv_proj.slice(2 * kv_bytes, dyn_bytes);
        self.dynamic_v = kv_proj.slice(2 * kv_bytes + dyn_bytes, dyn_bytes);
        self.k = try created.create(kv_bytes);
        self.v = try created.create(kv_bytes);
        self.kv_proj_1 = try created.create((2 * kw + 2 * model.kv_heads * taps) * 4);
        self.partials = try created.create(metal.Backend.attentionVerifyPartials(metal.Backend.verify_max_rows, model.heads, hd) * 4);
        const materialized = chunk > metal.Backend.verify_max_rows;
        const strip_cap: usize = if (paged_state != null) @min(capacity, model.window + chunk) else capacity;
        self.strips = if (materialized) try created.create(metal.Backend.attentionStripScratch(model.heads, chunk, strip_cap)) else null;
        self.kv_stage = if (materialized and (kv == .q8_0 or kv == .fp8_e4m3)) try created.create(2 * strip_cap * kw * 2) else null;
        self.router_logits = try created.create(n * model.experts * 4);
        self.indices = try created.create(n * k_used * 4);
        self.route_weights = try created.create(n * k_used * 4);
        self.lists = try created.create(metal.Backend.expertListsLayout(n * k_used, model.experts).words * 4);
        self.gate_up = try created.create(n * k_used * 2 * ff * 4);
        self.hidden = try created.create(n * k_used * ff * 4);
        self.down = try created.create(n * k_used * E * 4);
        self.padded_logits = try created.create(model.padded_vocabulary * 4);
        self.head_rows = try created.create(if (draft) metal.Backend.matmulPadded(max_verify_rows) * model.padded_vocabulary * 4 else 4);
        self.readout = try .init(&created, draft);
        self.tape = try created.create(if (draft) model.block_count * tape_rows * conv_channels * 4 else 4);
        self.capture = try created.create(if (spark) n * dspark.hidden_width * 4 else 4);
        if (spark) self.spark = try .init(alloc, &created, binding.dspark.?, capacity, 2 * model.block_count);
        return self;
    }

    pub fn deinit(self: *Plan) void {
        // GPU buffers are released with the backend, except the tap made
        // on demand; the session and the constants table are ours.
        if (self.paged) |p| p.deinit();
        if (self.expert_tap) |tap| self.backend.release(tap) catch {};
        self.alloc.free(self.constants);
        self.backend.unwrap(self.state.memory);
        self.state.deinit();
        self.* = undefined;
    }

    pub fn reset(self: *Plan) void {
        if (self.paged) |p| p.reset();
        self.capture_rows = 0;
        self.state.reset();
        if (self.spark) |*d| d.reset();
    }

    pub fn pagedBytes(self: *const Plan) u64 {
        return if (self.paged) |p| p.gpuBytes() else 0;
    }

    pub fn pagedStats(self: *const Plan) ?paged_mod.Stats {
        return if (self.paged) |p| p.totalStats() else null;
    }

    /// Small F32 tensor copied into its own GPU buffer once at init.
    fn constant(self: *Plan, created: *metal.Created, tensor: *const Tensor) !Buffer {
        const values = try self.view.vector(self.alloc, tensor);
        defer self.alloc.free(values);
        if (values.len == 0) return error.InvalidShape;
        const buffer = try created.create(values.len * 4);
        @memcpy(buffer.floats(), values);
        return buffer;
    }
    fn copyConstantInto(self: *Plan, tensor: *const Tensor, dst: []f32) !void {
        const values = try self.view.vector(self.alloc, tensor);
        defer self.alloc.free(values);
        if (values.len != dst.len) return error.InvalidShape;
        @memcpy(dst, values);
    }
    /// A matrix wrapped in place (the backend caches by address).
    fn weight(self: *Plan, tensor: *const Tensor) !Weight {
        const matrix = try self.view.matrix(tensor);
        return .{ .buffer = try self.backend.wrap(matrix.bytes), .matrix = matrix };
    }
    fn expertWeight(self: *Plan, tensor: *const Tensor) !ExpertWeight {
        const matrix = try self.view.expertMatrix(tensor);
        return .{ .buffer = try self.backend.wrap(matrix.bytes), .tensor = matrix };
    }
    /// Resolves a core block's 12 F32 loop controller matrices once at init.
    /// When all 12 lie in one <= 64 MiB 16-byte-aligned mapped span (always
    /// true in GGUF), wraps that span once so `controlDown3`/`controlApply3`
    /// bind a single weight buffer with byte offsets.
    fn initLoopWeights(self: *Plan, loop: model.Loop) !LoopWeights {
        var down_m: [4]cpu.Matrix = undefined;
        var gain_m: [4]cpu.Matrix = undefined;
        var forget_m: [4]cpu.Matrix = undefined;
        var min_addr: usize = std.math.maxInt(usize);
        var max_end: usize = 0;
        var all_f32_aligned = true;
        for (0..4) |m| {
            down_m[m] = try self.view.matrix(loop.down[m]);
            gain_m[m] = try self.view.matrix(loop.gain[m]);
            forget_m[m] = try self.view.matrix(loop.forget[m]);
            for ([_]cpu.Matrix{ down_m[m], gain_m[m], forget_m[m] }) |mat| {
                const start = @intFromPtr(mat.bytes.ptr);
                const end = start + mat.bytes.len;
                min_addr = @min(min_addr, start);
                max_end = @max(max_end, end);
                if (mat.encoding != 0 or start % 16 != 0) all_f32_aligned = false;
            }
        }
        var out: LoopWeights = undefined;
        if (all_f32_aligned and max_end > min_addr and max_end - min_addr <= 64 * 1024 * 1024) {
            const span_bytes = @as([*]const u8, @ptrFromInt(min_addr))[0 .. max_end - min_addr];
            const span_buf = try self.backend.wrap(span_bytes);
            if (span_buf.offset % 16 == 0) {
                var span: LoopSpan = .{ .buffer = span_buf, .down_off = undefined, .gain_off = undefined, .forget_off = undefined };
                for (0..4) |m| {
                    const doff = @intFromPtr(down_m[m].bytes.ptr) - min_addr;
                    const goff = @intFromPtr(gain_m[m].bytes.ptr) - min_addr;
                    const foff = @intFromPtr(forget_m[m].bytes.ptr) - min_addr;
                    out.down[m] = .{ .buffer = span_buf.slice(doff, down_m[m].bytes.len), .matrix = down_m[m] };
                    out.gain[m] = .{ .buffer = span_buf.slice(goff, gain_m[m].bytes.len), .matrix = gain_m[m] };
                    out.forget[m] = .{ .buffer = span_buf.slice(foff, forget_m[m].bytes.len), .matrix = forget_m[m] };
                    if (m < 3) {
                        span.down_off[m] = @intCast(doff);
                        span.gain_off[m] = @intCast(goff);
                        span.forget_off[m] = @intCast(foff);
                    }
                }
                out.span = span;
                return out;
            }
        }
        for (0..4) |m| {
            out.down[m] = .{ .buffer = try self.backend.wrap(down_m[m].bytes), .matrix = down_m[m] };
            out.gain[m] = .{ .buffer = try self.backend.wrap(gain_m[m].bytes), .matrix = gain_m[m] };
            out.forget[m] = .{ .buffer = try self.backend.wrap(forget_m[m].bytes), .matrix = forget_m[m] };
        }
        out.span = null;
        return out;
    }

    const AttnWeights = struct {
        query: Weight,
        gate: Weight,
        relative: Weight,
        sink: Weight,
        key: Weight,
        value: Weight,
        key_conv_proj: ?Weight,
        value_conv_proj: ?Weight,
        span: ?AttnSpan,
    };

    /// Wraps a block's 6 (sliding) or 8 (global) attention-input projection
    /// matrices as one span when every matrix is Q8_0 or BF16, block-aligned,
    /// and within 128 MiB so decode runs all of them in one `matvecMulti` and
    /// individual projections slice that same wrapped buffer without re-wrapping.
    fn initAttnWeights(self: *Plan, block: *const model.Block) !AttnWeights {
        var mats: [8]cpu.Matrix = undefined;
        var count: usize = 6;
        mats[0] = try self.view.matrix(block.query);
        mats[1] = try self.view.matrix(block.gate);
        mats[2] = try self.view.matrix(block.relative);
        mats[3] = try self.view.matrix(block.sink_projection);
        mats[4] = try self.view.matrix(block.key);
        mats[5] = try self.view.matrix(block.value);
        switch (block.input) {
            .sliding => {},
            .global => |g| {
                mats[6] = try self.view.matrix(g.key_conv_projection);
                mats[7] = try self.view.matrix(g.value_conv_projection);
                count = 8;
            },
        }
        var min_addr: usize = std.math.maxInt(usize);
        var max_end: usize = 0;
        var can_span = true;
        for (mats[0..count]) |mat| {
            if ((mat.encoding != 8 and mat.encoding != 30) or mat.rows == 0 or mat.columns != E or mat.bytes.len % mat.rows != 0) {
                can_span = false;
                break;
            }
            const start = @intFromPtr(mat.bytes.ptr);
            const stride = mat.bytes.len / mat.rows;
            if (metal.Backend.specializedMatvec(mat.encoding, start, stride, 0) == null) {
                can_span = false;
                break;
            }
            min_addr = @min(min_addr, start);
            max_end = @max(max_end, start + mat.bytes.len);
        }
        if (can_span and max_end > min_addr and max_end - min_addr <= 128 * 1024 * 1024) {
            const span_bytes = @as([*]const u8, @ptrFromInt(min_addr))[0 .. max_end - min_addr];
            const span_buf = try self.backend.wrap(span_bytes);
            var span: AttnSpan = .{
                .buffer = span_buf,
                .count = count,
                .weight_off = @splat(0),
                .encoding = @splat(0),
                .stride = @splat(0),
                .rows = @splat(0),
            };
            var ws: [8]Weight = undefined;
            for (mats[0..count], 0..) |mat, i| {
                const off = @intFromPtr(mat.bytes.ptr) - min_addr;
                span.weight_off[i] = off;
                span.encoding[i] = mat.encoding;
                span.stride[i] = mat.bytes.len / mat.rows;
                span.rows[i] = mat.rows;
                ws[i] = .{ .buffer = span_buf.slice(off, mat.bytes.len), .matrix = mat };
            }
            return .{
                .query = ws[0],
                .gate = ws[1],
                .relative = ws[2],
                .sink = ws[3],
                .key = ws[4],
                .value = ws[5],
                .key_conv_proj = if (count == 8) ws[6] else null,
                .value_conv_proj = if (count == 8) ws[7] else null,
                .span = span,
            };
        }
        return .{
            .query = .{ .buffer = try self.backend.wrap(mats[0].bytes), .matrix = mats[0] },
            .gate = .{ .buffer = try self.backend.wrap(mats[1].bytes), .matrix = mats[1] },
            .relative = .{ .buffer = try self.backend.wrap(mats[2].bytes), .matrix = mats[2] },
            .sink = .{ .buffer = try self.backend.wrap(mats[3].bytes), .matrix = mats[3] },
            .key = .{ .buffer = try self.backend.wrap(mats[4].bytes), .matrix = mats[4] },
            .value = .{ .buffer = try self.backend.wrap(mats[5].bytes), .matrix = mats[5] },
            .key_conv_proj = if (count == 8) .{ .buffer = try self.backend.wrap(mats[6].bytes), .matrix = mats[6] } else null,
            .value_conv_proj = if (count == 8) .{ .buffer = try self.backend.wrap(mats[7].bytes), .matrix = mats[7] } else null,
            .span = null,
        };
    }

    /// A projection of `count` rows from a pre-resolved `Weight`.
    fn mmRowsWeight(self: *Plan, w: Weight, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, count: usize) !void {
        const m = w.matrix;
        const b = self.backend;
        if (count == 1) return b.matvec(w.buffer, m, input.slice(0, m.columns * 4), output.slice(0, m.rows * 4));
        if (m.rows % 8 == 0 and m.columns % 64 == 0) return b.matmul(w.buffer, m, input, in_stride, output, out_stride, count);
        var t: usize = 0;
        while (t < count) {
            const r: usize = @min(metal.Backend.matvec_rows_max, count - t);
            const in = input.slice(t * in_stride * 4, input.len - t * in_stride * 4);
            const out = output.slice(t * out_stride * 4, output.len - t * out_stride * 4);
            if (r == 1) try b.matvec(w.buffer, m, in.slice(0, m.columns * 4), out.slice(0, m.rows * 4)) else try b.matvecRows(w.buffer, m, in, in_stride, out, out_stride, r);
            t += r;
        }
    }

    /// A projection of `count` rows. One row takes the decode matvec; a
    /// shape the tiles refuse (the tiny model's) the multi-row matvec,
    /// eight rows a dispatch; every other batch the tiles.
    fn mmRows(self: *Plan, tensor: *const Tensor, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, count: usize) !void {
        return self.mmRowsWeight(try self.weight(tensor), input, in_stride, output, out_stride, count);
    }
    /// The GPU range of one session region.
    fn stateSlice(self: *Plan, region: []const u8) Buffer {
        return self.state_buffer.slice(self.state.offsetOf(region), region.len);
    }
    /// `buffer` from float `offset` to its end.
    fn from(buffer: Buffer, offset: usize) Buffer {
        return buffer.slice(offset * 4, buffer.len - offset * 4);
    }
    /// Row `j` of each row's three attention inputs (stride `3E`).
    fn inputRow(self: *Plan, j: usize) Buffer {
        return from(self.inputs, j * E);
    }
    /// Plane `j` of the normed inputs (`n × E`, contiguous).
    fn plane(self: *Plan, j: usize) Buffer {
        return self.normed.slice(j * self.capacity_rows * E * 4, self.capacity_rows * E * 4);
    }
    /// `count` rows of `width` floats from `src` (rows `src_stride` apart)
    /// to `dst` (`dst_stride` apart); the two must not overlap.
    fn copyRows(self: *Plan, dst: Buffer, dst_stride: usize, src: Buffer, src_stride: usize, width: usize, count: usize) !void {
        if (count == 1 or (dst_stride == width and src_stride == width)) return self.backend.copy(dst, src, count * width);
        try self.backend.gatherRows(dst, src, self.zero_map, width, 1, count, src_stride, dst_stride);
    }
    /// Application `il`'s convolution history for `count` channels from `first`.
    fn history(self: *Plan, il: usize, first: usize, count: usize) Buffer {
        const h = self.state.layers[model.block_count + il].recurrent.history[first * (taps - 1) ..][0 .. count * (taps - 1)];
        return self.stateSlice(std.mem.sliceAsBytes(h));
    }

    /// `cpu.recurrent.shortConvolution` of `count` contiguous rows, the
    /// history read for the rows before the batch and then advanced past it.
    /// A taped batch copies the inputs to the tape and leaves the history.
    fn convolve(self: *Plan, il: usize, first: usize, channels: usize, in: Buffer, w: Buffer, dynamic: ?metal.Backend.DynamicTaps, output: Buffer, count: usize) !void {
        const h = self.history(il, first, channels);
        if (self.taping) {
            try self.backend.shortConvolutionTaped(h, in, w, dynamic, output, from(self.tapeOf(il), first), channels, taps, count, channels, channels, conv_channels);
        } else {
            try self.backend.shortConvolution(h, in, w, dynamic, output, channels, taps, count, channels, channels);
            try self.backend.convolutionHistory(h, in, channels, taps, count, channels);
        }
    }
    /// Application `il`'s tape: `tape_rows` rows of `conv_channels`.
    fn tapeOf(self: *Plan, il: usize) Buffer {
        return self.tape.slice(il * tape_rows * conv_channels * 4, tape_rows * conv_channels * 4);
    }

    /// Records the tape replay for `kept` rows into an already-open command
    /// buffer: 1 dispatch via `convolutionHistoryBatch` when history stride is
    /// uniform, else per-application fallback.
    fn recordReplayRows(self: *Plan, kept: usize) !void {
        const b = self.backend;
        if (!b.generic_only and self.history_layer_stride > 0) {
            const base_off = self.state.offsetOf(std.mem.sliceAsBytes(self.state.layers[model.block_count].recurrent.history));
            const total_hist_bytes = ((model.block_count - 1) * self.history_layer_stride + conv_channels * (taps - 1)) * 4;
            const hist_all = self.state_buffer.slice(base_off, total_hist_bytes);
            try b.convolutionHistoryBatch(hist_all, self.tape, conv_channels, taps, kept, conv_channels, model.block_count, self.history_layer_stride, tape_rows * conv_channels);
            return;
        }
        for (0..model.block_count) |il| try b.convolutionHistory(self.history(il, 0, conv_channels), self.tapeOf(il), conv_channels, taps, kept, conv_channels);
    }

    /// Applies the first `kept` rows of the last verify's tape to every
    /// application's convolution history and settles the session at the
    /// batch's start plus `kept`. `kept` is at most the pending rows; zero
    /// replays nothing. A failed replay leaves the session failed, as a
    /// failed forward does.
    pub fn replayRows(self: *Plan, kept: usize) !void {
        if (self.state.pending_rows == 0 or kept > self.state.pending_rows) return error.InvalidShape;
        errdefer self.state.fail();
        if (kept > 0) {
            const b = self.backend;
            try b.begin();
            errdefer b.discard();
            try self.recordReplayRows(kept);
            try b.commit();
        }
        try self.state.settleRows(kept);
        if (self.paged) |p| try p.finishVerifyStep(kept);
    }

    /// Fused inter-batch transition in a single command buffer: replays `kept`
    /// taped convolution rows, commits the `kept` GPU-resident `capture` rows
    /// to DSpark without a host round trip, and proposes up to `out.len` next
    /// drafts from `seed`.
    pub fn recoverCommitPropose(self: *Plan, kept: usize, seed: u32, out: []u32, stop: DraftStop) !usize {
        const d = &(self.spark orelse return error.NoDraftBlock);
        if (seed >= vocabulary) return error.InvalidTokenId;
        if (!stop.valid()) return error.InvalidShape;
        if (self.state.pending_rows == 0 or kept == 0 or kept > self.state.pending_rows) return error.InvalidShape;
        if (self.capture_rows < kept) return error.InvalidShape;
        const start = self.state.position - self.state.pending_rows;
        const new_pos = start + kept;
        const target = try self.sparkTarget();
        const count: usize = if (new_pos + dspark.block_size <= self.state.capacity) @min(out.len, dspark.max_proposals) else 0;
        if (count > 0) d.setAnchor(seed);
        errdefer self.state.fail();
        const b = self.backend;
        try b.begin();
        errdefer b.discard();
        try self.recordReplayRows(kept);
        try d.recordCommitRows(target, self.capture, kept, start, true);
        if (count > 0) try d.recordBlock(target, seed, new_pos, count, stop.active(), false, false);
        try b.commit();
        try self.state.settleRows(kept);
        if (self.paged) |p| try p.finishVerifyStep(kept);
        self.capture_rows = 0;
        d.markCommitted(new_pos);
        if (count == 0) return 0;
        return d.finishPropose(out, count, stop);
    }
    /// Replays every pending row: what a forward needs before it reads or
    /// extends the state, when no `recover` chose a shorter prefix.
    fn settle(self: *Plan) !void {
        if (self.state.pending_rows > 0) try self.replayRows(self.state.pending_rows);
    }

    /// `mix` of each row's `closed` closed blocks and `cur` by `queries`
    /// shared query rows into `output` (rows `out_stride` apart), without
    /// staging `cur` into `states`.
    fn mixCur(self: *Plan, closed: usize, query: Buffer, queries: usize, output: Buffer, out_stride: usize, count: usize) !void {
        try self.backend.depthMixCur(self.states, self.cur, query, output, E, closed, queries, count, state_stride, E, out_stride, eps);
    }

    /// `cpu.depth.control` of `lw`'s `module` on `count` rows of `x`
    /// (`stride` apart) with their messages, in place. Small batches
    /// (`count <= max_verify_rows`) run the fused `controlApply` kernel.
    fn control(self: *Plan, lw: LoopWeights, module: usize, x: Buffer, stride: usize, count: usize) !void {
        const b = self.backend;
        const message = from(self.messages, module * E);
        try b.controlJoin(x, message, self.joined, E, count, stride, 4 * E, 2 * E, eps);
        try self.mmRowsWeight(lw.down[module], self.joined, 2 * E, self.rank, model.gate_rank, count);
        if (count <= max_verify_rows and !b.generic_only and lw.gain[module].buffer.offset % 16 == 0 and lw.forget[module].buffer.offset % 16 == 0 and !loopHasLora(b, lw)) {
            try b.controlApply(x, message, self.rank, lw.gain[module].buffer, lw.forget[module].buffer, x, E, model.gate_rank, count, stride, 4 * E, model.gate_rank, stride);
            return;
        }
        try self.mmRowsWeight(lw.gain[module], self.rank, model.gate_rank, self.gains, E, count);
        try self.mmRowsWeight(lw.forget[module], self.rank, model.gate_rank, self.forgets, E, count);
        try b.controlBlend(x, message, self.gains, self.forgets, x, E, count, stride, 4 * E, E, stride);
    }

    /// Batched 3-module attention controllers `(q, k, v)`: 3 dispatches total
    /// on decode and verify batches when the block's loop weights share a span.
    /// When `shared_input` is true (sliding looped block), all 3 modules read
    /// the single mixed input in `self.mixed` (`current_mod_stride = 0`) and
    /// write into `self.inputs`.
    fn controlAttention(self: *Plan, lw: LoopWeights, shared_input: bool, count: usize) !void {
        const b = self.backend;
        if (count <= max_verify_rows and 3 * count <= self.capacity_rows and !b.generic_only and !loopHasLora(b, lw)) if (lw.span) |span| {
            const cur_in = if (shared_input) self.mixed else self.inputs;
            const cur_stride: usize = if (shared_input) E else 3 * E;
            const cur_mod_stride: usize = if (shared_input) 0 else E;
            try b.controlJoin3(cur_in, self.messages, self.joined, E, count, cur_stride, cur_mod_stride, 4 * E, 2 * E, eps);
            try b.controlDown3(span.buffer, span.down_off, self.joined, self.rank, 2 * E, model.gate_rank, count, 2 * E, model.gate_rank);
            try b.controlApply3(cur_in, self.messages, self.rank, span.buffer, self.inputs, span.gain_off, span.forget_off, E, model.gate_rank, count, cur_stride, cur_mod_stride, 4 * E, model.gate_rank, 3 * E);
            return;
        };
        if (shared_input) for (0..3) |j| try self.copyRows(self.inputRow(j), 3 * E, self.mixed, E, E, count);
        for (0..3) |j| try self.control(lw, j, self.inputRow(j), 3 * E, count);
    }

    /// Records the embedding and the 48 applications over `tokens`, one
    /// row each, leaving the residuals in `cur`; returns the closed blocks
    /// each row holds. `layered` commits and reports after every
    /// application (a one-row step only). The caller owns the command
    /// buffer and the state admission.
    fn record(self: *Plan, tokens: []const u32, observer: ?Observer, layered: bool) !usize {
        const b = self.backend;
        const count = tokens.len;
        if (self.image_rows) |rows| {
            // Image rows skip the token norm. The previous command buffer
            // has completed, so the host may write the batch rows.
            @memcpy(self.cur.floats()[0 .. count * E], rows[0 .. count * E]);
        } else {
            const embedding = self.w_embed;
            for (tokens, 0..) |token, t| try b.embed(embedding.buffer, embedding.matrix, token, self.cur.slice(t * E * 4, E * 4));
            try b.rmsNorm(self.cur, self.token_norm, self.cur, .{ .rows = count, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
        }
        var closed: usize = 0;
        var prelude_closed: usize = 0;
        var bank_closed: usize = 0;
        for (0..model.block_count) |il| {
            const ip = model.storedBlock(il);
            const block = &self.binding.blocks[ip];
            const c = &self.constants[ip];
            var looped = false;
            if (model.loops > 1 and ip >= model.core_start and ip < model.core_end) {
                const pass = (il - model.core_start) / model.core_blocks;
                if (ip == model.core_start) {
                    if (pass == 0) {
                        prelude_closed = closed;
                        try b.copy(self.prelude_cur, self.cur, count * E);
                    } else {
                        bank_closed = closed - prelude_closed - 1;
                        if (bank_closed > 0) try self.copyRows(self.bank, max_bank * E, from(self.states, (prelude_closed + 1) * E), state_stride, bank_closed * E, count);
                        try self.copyRows(from(self.bank, bank_closed * E), max_bank * E, self.cur, E, E, count);
                        closed = prelude_closed;
                        try b.copy(self.cur, self.prelude_cur, count * E);
                    }
                }
                if (pass > 0) {
                    const at = 4 * (ip - model.core_start) * E * 4;
                    try b.depthMix(self.bank, self.loop_queries.slice(at, 4 * E * 4), self.messages, E, bank_closed + 1, 4, count, max_bank * E, 4 * E, eps);
                    looped = true;
                }
            }
            if (self.capturing) inline for (dspark.target_layers[0 .. dspark.taps - 1], 0..) |tap, slot| {
                if (il == tap) try self.copyRows(from(self.capture, slot * E), dspark.hidden_width, self.cur, E, E, count);
            };
            const save_state = ip % model.residual_span == 0;
            try self.attention(il, block, c, closed, looped, save_state, count);
            if (save_state) closed += 1;
            try self.feedForward(il, block, c, closed, looped, count);
            if (observer) |o| {
                if (o.check) |check| try check(o.context);
                if (layered) if (o.layer) |report| {
                    try b.commit();
                    try finite(self.cur, 1);
                    try report(o.context, il, self.cur.floats()[0..E]);
                    try b.begin();
                };
            }
            if (self.paged) |p| if ((self.paged_pass == .decode or self.paged_pass == .verify) and paged_mod.config.isPrefetchTrigger(il)) {
                const async_overlap = !(layered and observer != null and observer.?.layer != null);
                try self.pagedDecodePrefetch(p, il + 3, closed, bank_closed, self.state.position, count, async_overlap, self.paged_pass == .verify);
            };
        }
        return closed;
    }

    /// The head over row `row`: its mix, norm, padded logits, soft-cap,
    /// and the selections asked for. Greedy steps without logits or penalties
    /// run `argmax` directly on `padded_logits[0..vocabulary]` (soft-cap is
    /// strictly monotonic).
    fn head(self: *Plan, row: usize, closed: usize, want_logits: bool, greedy: bool, topk: ?*sampling.TopK, penalties: ?sampling.Penalties) !void {
        const b = self.backend;
        const states = self.states.slice(row * state_stride * 4, state_stride * 4);
        const y = self.mixed.slice(0, E * 4);
        if (!b.generic_only) {
            try b.depthMixCurNorm(states, self.cur.slice(row * E * 4, E * 4), self.output_query, self.output_norm, y, E, closed, 1, 1, state_stride, E, E, 0, 0, eps);
        } else {
            try b.depthMixCur(states, self.cur.slice(row * E * 4, E * 4), self.output_query, y, E, closed, 1, 1, state_stride, E, E, eps);
            try b.rmsNorm(y, self.output_norm, y, .{ .rows = 1, .width = E, .in_stride = E, .out_stride = E });
        }
        try self.headFromInput(y, want_logits, greedy, topk, penalties);
    }

    /// Projects a precomputed normed head input row `y` (`E` floats) into
    /// vocabulary logits and records the requested readout selections.
    fn headFromInput(self: *Plan, y: Buffer, want_logits: bool, greedy: bool, topk: ?*sampling.TopK, penalties: ?sampling.Penalties) !void {
        const b = self.backend;
        try self.mmRowsWeight(self.w_output, y, E, self.padded_logits, model.padded_vocabulary, 1);
        if (greedy and !want_logits and topk == null and penalties == null) {
            return b.argmax(self.padded_logits.slice(0, vocabulary * 4), vocabulary, self.readout.argmax_values, self.readout.argmax_indices, self.readout.argmax_result);
        }
        try b.copy(self.readout.logits, self.padded_logits, vocabulary);
        try b.softcap(self.readout.logits, vocabulary, model.final_softcap);
        try self.readout.select(b, greedy, topk, penalties);
    }

    /// The head over every row of a verify batch, into `head_rows`
    /// (padded rows, unsoftcapped).
    fn headRows(self: *Plan, closed: usize, count: usize) !void {
        try self.headInputs(closed, count);
        try self.mmRowsWeight(self.w_output, self.mixed, E, self.head_rows, model.padded_vocabulary, count);
    }
    /// Every row's mixed, normed head input into `mixed`, and into the
    /// commit rows while capturing.
    fn headInputs(self: *Plan, closed: usize, count: usize) !void {
        if (!self.backend.generic_only) {
            try self.backend.depthMixCurNorm(self.states, self.cur, self.output_query, self.output_norm, self.mixed, E, closed, 1, count, state_stride, E, E, 0, 0, eps);
        } else {
            try self.mixCur(closed, self.output_query, 1, self.mixed, E, count);
            try self.backend.rmsNorm(self.mixed, self.output_norm, self.mixed, .{ .rows = count, .width = E, .in_stride = E, .out_stride = E });
        }
        if (self.capturing) try self.copyRows(from(self.capture, (dspark.taps - 1) * E), dspark.hidden_width, self.mixed, E, E, count);
    }
    /// Copies `count` captured commit rows to the host.
    fn readCapture(self: *Plan, count: usize, out: []f32) void {
        @memcpy(out[0 .. count * dspark.hidden_width], self.capture.floats()[0 .. count * dspark.hidden_width]);
    }

    /// Records and runs one token. `logits` receives the vocabulary scores,
    /// `greedy` the argmax, and `topk` the best `TopK.capacity` logits, each
    /// when non-null (the selections on the GPU). An observer's `check` runs
    /// between recorded applications; its `layer` callback commits after
    /// every application (traces only). A successful step commits one
    /// token; an error after `begin` requires reset.
    pub fn step(self: *Plan, token: u32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        if (token >= vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != vocabulary) return error.InvalidShape;
        if (topk) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        try self.settle();
        if (penalties) |p| try self.readout.syncPenalties(p);
        try self.state.begin();
        errdefer self.state.fail();
        try self.beginTap(observer);
        defer self.tapping = false;
        const async_overlap = self.paged != null and (observer == null or observer.?.layer == null);
        if (self.paged) |p| p.beginAsyncStep();
        errdefer if (self.paged) |p| p.discardPending();
        self.paged_pass = .decode;
        const b = self.backend;
        try b.begin();
        errdefer b.discard();
        const closed = try self.record(&.{token}, observer, true);
        if (logits != null or greedy != null or topk != null) try self.head(0, closed, logits != null, greedy != null, topk, penalties);
        if (self.paged) |p| if (async_overlap) try p.launchAsyncStep();
        try b.commit();
        if (self.paged) |p| {
            if (async_overlap) try p.waitAsyncStep();
            try p.finishDecodeStep();
        }
        try finite(self.cur, 1);
        try self.reportTap(observer, .decode, 1);
        try self.readout.readOutputs(logits, greedy, topk, penalties != null);
        try self.state.commit();
    }

    /// The CPU forward fails a step whose residual leaves the finite range;
    /// the plan checks the last residual of every row, which any
    /// non-finite value reaches.
    fn finite(buffer: Buffer, count: usize) !void {
        for (buffer.floats()[0 .. count * E]) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
    }

    /// Tries a single-token merged projection over `segments` reading `input`;
    /// falls back to standalone matvecs if `matvecSegments` declines a segment.
    fn mergeOrSplit(self: *Plan, segments: []const metal.Backend.Segment, input: Buffer) !void {
        const b = self.backend;
        b.matvecSegments(segments, input, .plain) catch |err| switch (err) {
            error.MergeDeclined => {
                for (segments) |s| try b.matvec(s.weights, s.matrix, input.slice(0, s.matrix.columns * 4), s.output.slice(0, s.matrix.rows * 4));
            },
            else => return err,
        };
    }

    /// The attention of application `il` over each row's `cur` and its
    /// `closed` closed blocks, updating `cur` (and saving the prior `cur` into
    /// `states[closed]` when `save_state` is true); `looped` applies the
    /// pass's messages.
    fn attention(self: *Plan, il: usize, block: *const model.Block, c: *const Constants, closed: usize, looped: bool, save_state: bool, count: usize) !void {
        const b = self.backend;
        const global = block.kind() == .global;
        var shared_loop_input = false;
        var cur_direct = false;
        var normed_done = false;
        var ctrl_done = false;
        // Which normed plane feeds q, k, and v.
        var source: [3]usize = .{ 0, 1, 2 };
        if (c.attention_query) |query| {
            if (!looped and !b.generic_only and c.attention_queries == 3 and global) {
                try b.depthMixCurNorm(self.states, self.cur, query, c.norms_packed, self.normed, E, closed, 3, count, state_stride, E, E, self.capacity_rows * E, E, eps);
                normed_done = true;
            } else if (!looped and !b.generic_only and c.attention_queries == 1 and !global) {
                try b.depthMixCurNorm(self.states, self.cur, query, c.norms[0].?, self.plane(0), E, closed, 1, count, state_stride, E, E, 0, 0, eps);
                normed_done = true;
                source = .{ 0, 0, 0 };
            } else if (looped and count <= max_verify_rows and 3 * count <= self.capacity_rows and !b.generic_only and c.loop_weights != null and c.loop_weights.?.span != null and !loopHasLora(b, c.loop_weights.?)) {
                const lw = c.loop_weights.?;
                const span = lw.span.?;
                shared_loop_input = c.attention_queries == 1;
                const cur_in = if (shared_loop_input) self.mixed else self.inputs;
                const cur_stride: usize = if (shared_loop_input) E else 3 * E;
                const cur_mod_stride: usize = if (shared_loop_input) 0 else E;
                try b.depthMixCurJoin(self.states, self.cur, query, self.messages, cur_in, self.joined, E, closed, c.attention_queries, 3, count, state_stride, E, cur_stride, cur_mod_stride, 4 * E, 2 * E, eps);
                try b.controlDown3(span.buffer, span.down_off, self.joined, self.rank, 2 * E, model.gate_rank, count, 2 * E, model.gate_rank);
                try b.controlApply3(cur_in, self.messages, self.rank, span.buffer, self.inputs, span.gain_off, span.forget_off, E, model.gate_rank, count, cur_stride, cur_mod_stride, 4 * E, model.gate_rank, 3 * E);
                ctrl_done = true;
                try b.rmsNorm3(self.inputs, c.norms_packed, self.normed, E, count, 3 * E, E, if (global) E else 0, self.capacity_rows * E, E, eps);
                normed_done = true;
            } else if (c.attention_queries == 3) {
                try self.mixCur(closed, query, 3, self.inputs, 3 * E, count);
            } else if (looped) {
                // One shared query on a sliding looped block: mix once into
                // `mixed`, then `controlAttention` fans out into `inputs[0..3]`.
                try self.mixCur(closed, query, 1, self.mixed, E, count);
                shared_loop_input = true;
            } else {
                try self.mixCur(closed, query, 1, self.inputRow(0), 3 * E, count);
            }
        } else if (global or looped) {
            for (0..3) |j| try self.copyRows(self.inputRow(j), 3 * E, self.cur, E, E, count);
        } else {
            cur_direct = true;
        }
        if (looped and !ctrl_done) {
            const lw = c.loop_weights orelse return error.InvalidShape;
            try self.controlAttention(lw, shared_loop_input, count);
        }
        if (!normed_done) {
            const strided: metal.Backend.Norm = .{ .rows = count, .width = E, .in_stride = 3 * E, .out_stride = E };
            if ((global or looped) and !b.generic_only) {
                try b.rmsNorm3(self.inputs, c.norms_packed, self.normed, E, count, 3 * E, E, if (global) E else 0, self.capacity_rows * E, E, eps);
            } else if (global) {
                for (0..3) |j| try b.rmsNorm(self.inputRow(j), c.norms[j] orelse return error.InvalidShape, self.plane(j), strided);
            } else if (looped) {
                for (0..3) |j| try b.rmsNorm(self.inputRow(j), c.norms[0].?, self.plane(j), strided);
            } else if (cur_direct) {
                try b.rmsNorm(self.cur, c.norms[0].?, self.plane(0), .{ .rows = count, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
                source = .{ 0, 0, 0 };
            } else {
                try b.rmsNorm(self.inputRow(0), c.norms[0].?, self.plane(0), strided);
                source = .{ 0, 0, 0 };
            }
        }
        const in_q = self.plane(source[0]);
        const in_k = self.plane(source[1]);
        const in_v = self.plane(source[2]);
        const heads = model.heads;
        const dyn_w = model.kv_heads * taps;
        const pk1 = self.kv_proj_1.slice(0, kw * 4);
        const pv1 = self.kv_proj_1.slice(kw * 4, kw * 4);
        const dk1 = self.kv_proj_1.slice(2 * kw * 4, dyn_w * 4);
        const dv1 = self.kv_proj_1.slice((2 * kw + dyn_w) * 4, dyn_w * 4);
        const fast_decode = count == 1 and !b.generic_only;
        const attn_span: ?AttnSpan = if (spanHasLora(b, c)) null else c.attn_span;
        var dynamic_k: ?metal.Backend.DynamicTaps = null;
        var dynamic_v: ?metal.Backend.DynamicTaps = null;
        if (fast_decode) {
            if (attn_span) |span| {
                const plane_stride = self.capacity_rows * E;
                const q_in = source[0] * plane_stride;
                const k_in = source[1] * plane_stride;
                const v_in = source[2] * plane_stride;
                const q_floats = self.capacity_rows * qw;
                const rel_floats = self.capacity_rows * heads * rl;
                const segs = [8]metal.Backend.MultiSegment{
                    .{ .rows = span.rows[0], .weight_off = span.weight_off[0], .encoding = span.encoding[0], .stride = span.stride[0], .in_off = q_in, .out_buf = 0, .out_off = 0 },
                    .{ .rows = span.rows[1], .weight_off = span.weight_off[1], .encoding = span.encoding[1], .stride = span.stride[1], .in_off = q_in, .out_buf = 0, .out_off = q_floats },
                    .{ .rows = span.rows[2], .weight_off = span.weight_off[2], .encoding = span.encoding[2], .stride = span.stride[2], .in_off = q_in, .out_buf = 0, .out_off = 2 * q_floats },
                    .{ .rows = span.rows[3], .weight_off = span.weight_off[3], .encoding = span.encoding[3], .stride = span.stride[3], .in_off = q_in, .out_buf = 0, .out_off = 2 * q_floats + rel_floats },
                    .{ .rows = span.rows[4], .weight_off = span.weight_off[4], .encoding = span.encoding[4], .stride = span.stride[4], .in_off = k_in, .out_buf = 1, .out_off = 0 },
                    .{ .rows = span.rows[5], .weight_off = span.weight_off[5], .encoding = span.encoding[5], .stride = span.stride[5], .in_off = v_in, .out_buf = 1, .out_off = kw },
                    .{ .rows = span.rows[6], .weight_off = span.weight_off[6], .encoding = span.encoding[6], .stride = span.stride[6], .in_off = k_in, .out_buf = 1, .out_off = 2 * kw },
                    .{ .rows = span.rows[7], .weight_off = span.weight_off[7], .encoding = span.encoding[7], .stride = span.stride[7], .in_off = v_in, .out_buf = 1, .out_off = 2 * kw + dyn_w },
                };
                try b.matvecMulti(span.buffer, self.normed, self.qgrs, self.kv_proj_1, E, segs[0..span.count]);
                if (global) {
                    dynamic_k = .{ .taps = dk1, .heads = model.kv_heads, .stride = dyn_w };
                    dynamic_v = .{ .taps = dv1, .heads = model.kv_heads, .stride = dyn_w };
                }
            } else {
                try self.mergeOrSplit(&.{
                    .{ .weights = c.w_query.buffer, .matrix = c.w_query.matrix, .output = self.q.slice(0, qw * 4) },
                    .{ .weights = c.w_gate.buffer, .matrix = c.w_gate.matrix, .output = self.gate.slice(0, qw * 4) },
                    .{ .weights = c.w_relative.buffer, .matrix = c.w_relative.matrix, .output = self.relative.slice(0, heads * rl * 4) },
                    .{ .weights = c.w_sink.buffer, .matrix = c.w_sink.matrix, .output = self.sinks.slice(0, heads * 4) },
                }, in_q.slice(0, E * 4));
                if (global) {
                    const wk = c.w_key_conv_proj orelse return error.InvalidShape;
                    const wv = c.w_value_conv_proj orelse return error.InvalidShape;
                    try self.mergeOrSplit(&.{
                        .{ .weights = c.w_key.buffer, .matrix = c.w_key.matrix, .output = pk1 },
                        .{ .weights = wk.buffer, .matrix = wk.matrix, .output = dk1 },
                    }, in_k.slice(0, E * 4));
                    try self.mergeOrSplit(&.{
                        .{ .weights = c.w_value.buffer, .matrix = c.w_value.matrix, .output = pv1 },
                        .{ .weights = wv.buffer, .matrix = wv.matrix, .output = dv1 },
                    }, in_v.slice(0, E * 4));
                    dynamic_k = .{ .taps = dk1, .heads = model.kv_heads, .stride = dyn_w };
                    dynamic_v = .{ .taps = dv1, .heads = model.kv_heads, .stride = dyn_w };
                } else if (source[1] == source[2]) {
                    try self.mergeOrSplit(&.{
                        .{ .weights = c.w_key.buffer, .matrix = c.w_key.matrix, .output = pk1 },
                        .{ .weights = c.w_value.buffer, .matrix = c.w_value.matrix, .output = pv1 },
                    }, in_k.slice(0, E * 4));
                } else {
                    try self.mmRowsWeight(c.w_key, in_k, E, pk1, kw, 1);
                    try self.mmRowsWeight(c.w_value, in_v, E, pv1, kw, 1);
                }
            }
        } else if (count >= 2 and count <= 5 and !b.generic_only and attn_span != null) {
            const span = attn_span.?;
            const plane_stride = self.capacity_rows * E;
            const q_in = source[0] * plane_stride;
            const k_in = source[1] * plane_stride;
            const v_in = source[2] * plane_stride;
            const q_floats = self.capacity_rows * qw;
            const rel_floats = self.capacity_rows * heads * rl;
            const kv_floats = self.capacity_rows * kw;
            const dyn_floats = self.capacity_rows * dyn_w;
            const segs = [8]metal.Backend.MultiSegment{
                .{ .rows = span.rows[0], .weight_off = span.weight_off[0], .encoding = span.encoding[0], .stride = span.stride[0], .in_off = q_in, .out_buf = 0, .out_off = 0 },
                .{ .rows = span.rows[1], .weight_off = span.weight_off[1], .encoding = span.encoding[1], .stride = span.stride[1], .in_off = q_in, .out_buf = 0, .out_off = q_floats },
                .{ .rows = span.rows[2], .weight_off = span.weight_off[2], .encoding = span.encoding[2], .stride = span.stride[2], .in_off = q_in, .out_buf = 0, .out_off = 2 * q_floats },
                .{ .rows = span.rows[3], .weight_off = span.weight_off[3], .encoding = span.encoding[3], .stride = span.stride[3], .in_off = q_in, .out_buf = 0, .out_off = 2 * q_floats + rel_floats },
                .{ .rows = span.rows[4], .weight_off = span.weight_off[4], .encoding = span.encoding[4], .stride = span.stride[4], .in_off = k_in, .out_buf = 1, .out_off = 0 },
                .{ .rows = span.rows[5], .weight_off = span.weight_off[5], .encoding = span.encoding[5], .stride = span.stride[5], .in_off = v_in, .out_buf = 1, .out_off = kv_floats },
                .{ .rows = span.rows[6], .weight_off = span.weight_off[6], .encoding = span.encoding[6], .stride = span.stride[6], .in_off = k_in, .out_buf = 1, .out_off = 2 * kv_floats },
                .{ .rows = span.rows[7], .weight_off = span.weight_off[7], .encoding = span.encoding[7], .stride = span.stride[7], .in_off = v_in, .out_buf = 1, .out_off = 2 * kv_floats + dyn_floats },
            };
            try b.matvecMultiRows(span.buffer, self.normed, self.qgrs, self.kv_proj, E, count, segs[0..span.count]);
            if (global) {
                dynamic_k = .{ .taps = self.dynamic_k, .heads = model.kv_heads, .stride = dyn_w };
                dynamic_v = .{ .taps = self.dynamic_v, .heads = model.kv_heads, .stride = dyn_w };
            }
        } else {
            try self.mmRowsWeight(c.w_query, in_q, E, self.q, qw, count);
            try self.mmRowsWeight(c.w_key, in_k, E, self.projected_k, kw, count);
            try self.mmRowsWeight(c.w_value, in_v, E, self.projected_v, kw, count);
            try self.mmRowsWeight(c.w_relative, in_q, E, self.relative, heads * rl, count);
            try self.mmRowsWeight(c.w_gate, in_q, E, self.gate, qw, count);
            try self.mmRowsWeight(c.w_sink, in_q, E, self.sinks, heads, count);
            if (global) {
                try self.mmRowsWeight(c.w_key_conv_proj orelse return error.InvalidShape, in_k, E, self.dynamic_k, dyn_w, count);
                try self.mmRowsWeight(c.w_value_conv_proj orelse return error.InvalidShape, in_v, E, self.dynamic_v, dyn_w, count);
                dynamic_k = .{ .taps = self.dynamic_k, .heads = model.kv_heads, .stride = dyn_w };
                dynamic_v = .{ .taps = self.dynamic_v, .heads = model.kv_heads, .stride = dyn_w };
            }
        }
        const position = if (self.paged_pass == .grouped_prefill) self.grouped_pos else self.state.position;
        if (global) if (self.paged) |p| {
            return self.attentionPaged(p, il, c, closed, save_state, count, position, fast_decode, dynamic_k, dynamic_v);
        };
        const cache = self.state.layers[il].attention;
        const precision = cache.keys.precision;
        const k_slot = self.stateSlice(cache.keys.range(position, count));
        const v_slot = self.stateSlice(cache.values.range(position, count));
        const log_scale: ?metal.Backend.LogScale = if (global) .{ .position = position, .floor = model.log_scale_floor, .alpha = model.log_scale_alpha } else null;
        const few = count <= metal.Backend.verify_max_rows;
        const extent: usize = if (global) model.relative_extent else model.window;
        const bias = c.w_relative_bias;
        if (bias.matrix.rows != extent or bias.matrix.columns != rl) return error.InvalidShape;
        const fused_attn = few and !b.generic_only;
        if (!fused_attn) {
            try b.l2ClipRows(self.q, c.query_clip, model.qk_clip, log_scale, heads, hd, count, qw);
            try b.l2ClipRows(self.relative, c.relative_clip, model.relative_clip, log_scale, heads, rl, count, heads * rl);
        }
        if (fast_decode and !self.taping and (precision == .f32 or precision == .f16)) {
            const dyn_buf: ?Buffer = if (global) self.kv_proj_1.slice(2 * kw * 4, 2 * dyn_w * 4) else null;
            try b.kvConvNormStore(self.history(il, 0, 2 * kw), self.kv_proj_1.slice(0, 2 * kw * 4), c.kv_conv, k_slot, v_slot, dyn_buf, model.kv_heads, hd, taps, model.qk_clip, eps, precision);
        } else {
            // An F32 cache takes the convolved rows directly; F16 and Q8_0 take
            // them through F32 rows and one pack dispatch.
            const k_in = if (fast_decode) pk1 else self.projected_k;
            const v_in = if (fast_decode) pv1 else self.projected_v;
            const k_rows = if (precision == .f32) k_slot else self.k;
            const v_rows = if (precision == .f32) v_slot else self.v;
            try self.convolve(il, 0, kw, k_in, c.key_conv, dynamic_k, k_rows, count);
            try self.convolve(il, kw, kw, v_in, c.value_conv, dynamic_v, v_rows, count);
            try b.l2ClipRows(k_rows, null, model.qk_clip, null, model.kv_heads, hd, count, kw);
            if (!b.generic_only and hd <= 128) {
                try b.rmsNormUnweighted(v_rows, count * model.kv_heads, hd, hd, eps);
            } else {
                try b.rmsNorm(v_rows, self.ones, v_rows, .{ .rows = count * model.kv_heads, .width = hd, .in_stride = hd, .out_stride = hd });
            }
            if (precision != .f32) try b.storeRows(&.{ .{ .dst = k_slot, .src = k_rows, .count = count * kw }, .{ .dst = v_slot, .src = v_rows, .count = count * kw } }, precision);
        }
        const scale = 1.0 / @sqrt(@as(f32, hd));
        // A sliding application's row sees the last `window` rows, its own
        // included: the cache is sliced at the first row's earliest key and
        // the window mask hides the rest per row.
        const window: usize = if (global) 0 else model.window;
        const first = if (window != 0 and position + 1 > window) position + 1 - window else 0;
        const total = position + count - first;
        var keys = self.stateSlice(cache.keys.range(first, total));
        var values = self.stateSlice(cache.values.range(first, total));
        const fused_clip: ?metal.Backend.FusedClip = if (fused_attn) .{ .qr_clip = c.qr_clip, .q_threshold = model.qk_clip, .rel_threshold = model.relative_clip, .log_scale = log_scale } else null;
        if (count == 1) {
            const rel_bias: metal.Backend.RelativeBias = .{ .relative = self.relative.slice(0, heads * rl * 4), .weights = bias.buffer, .extent = extent, .rel_stride = heads * rl };
            try b.attentionDecode(keys, values, self.q.slice(0, qw * 4), self.partials, self.mixed_out.slice(0, qw * 4), .{
                .query_heads = heads,
                .kv_heads = model.kv_heads,
                .key_width = hd,
                .value_width = hd,
                .visible = total,
                .scale = scale,
                .precision = precision,
                .rel_bias = rel_bias,
                .clip = fused_clip,
                .sinks = self.sinks.slice(0, heads * 4),
                .gate = if (fused_attn) self.gate.slice(0, qw * 4) else null,
            });
        } else if (few) {
            const rel_bias: metal.Backend.RelativeBias = .{ .relative = self.relative, .weights = bias.buffer, .extent = extent, .rel_stride = heads * rl };
            const shape: metal.Backend.AttentionChunkShape = .{
                .query_heads = heads,
                .kv_heads = model.kv_heads,
                .key_width = hd,
                .value_width = hd,
                .position = position - first,
                .count = count,
                .q_stride = qw,
                .out_stride = qw,
                .scale = scale,
                .precision = precision,
                .window = window,
                .rel_bias = rel_bias,
                .clip = fused_clip,
                .sinks = self.sinks,
                .gate = if (fused_attn) self.gate else null,
            };
            try b.attentionVerify(keys, values, self.q, self.partials, self.mixed_out, shape);
        } else {
            var operands = precision;
            if (precision == .q8_0 or precision == .fp8_e4m3) {
                // The materialized body reads half rows: a Q8_0 or FP8 cache's
                // rows are expanded first.
                const stage = self.kv_stage orelse return error.InvalidShape;
                const half = stage.len / 2;
                const half_keys = stage.slice(0, total * kw * 2);
                const half_values = stage.slice(half, total * kw * 2);
                const pairs = [_]metal.Backend.Pack{ .{ .dst = half_keys, .src = keys, .count = total * kw }, .{ .dst = half_values, .src = values, .count = total * kw } };
                if (precision == .q8_0) try b.unpackQ8(&pairs) else try b.unpackFp8(&pairs);
                keys = half_keys;
                values = half_values;
                operands = .f16;
            }
            const rel_bias: metal.Backend.RelativeBias = .{ .relative = self.relative, .weights = bias.buffer, .extent = extent, .rel_stride = heads * rl };
            const shape: metal.Backend.AttentionChunkShape = .{ .query_heads = heads, .kv_heads = model.kv_heads, .key_width = hd, .value_width = hd, .position = position - first, .count = count, .q_stride = qw, .out_stride = qw, .scale = scale, .precision = operands, .window = window, .rel_bias = rel_bias, .sinks = self.sinks };
            try b.attentionChunkMaterialized(keys, values, self.q, self.mixed_out, self.strips orelse return error.InvalidShape, shape);
        }
        if (!fused_attn) try b.sigmoidGate(self.mixed_out, self.gate, count, qw, qw, 0);
        if (count == 2 and !b.generic_only and c.w_output.matrix.encoding == 8) {
            try b.matvecRows(c.w_output.buffer, c.w_output.matrix, self.mixed_out, qw, self.convolved, E, count);
        } else {
            try self.mmRowsWeight(c.w_output, self.mixed_out, qw, self.convolved, E, count);
        }
        if (fast_decode and !self.taping) {
            const slot: ?Buffer = if (save_state) from(self.states, closed * E) else null;
            try b.shortConvStepRes(self.history(il, 2 * kw, E), self.convolved, c.attention_post_conv, self.cur, slot, E, taps);
        } else {
            try self.convolve(il, 2 * kw, E, self.convolved, c.attention_post_conv, null, self.projected, count);
            if (save_state) {
                try self.copyRows(from(self.states, closed * E), state_stride, self.cur, E, E, count);
                try b.copy(self.cur, self.projected, count * E);
            } else {
                try b.add(self.cur, self.projected, count * E);
            }
        }
    }

    /// The experts of application `il` over each row's mixed residual, added
    /// into `cur` in place.
    fn feedForward(self: *Plan, il: usize, block: *const model.Block, c: *const Constants, closed: usize, looped: bool, count: usize) !void {
        _ = block;
        const b = self.backend;
        const f = self.mixed;
        if (!looped and !b.generic_only) {
            try b.depthMixCurNorm(self.states, self.cur, c.ffn_query, c.ffn_norm, f, E, closed, 1, count, state_stride, E, E, 0, 0, eps);
        } else if (looped and count <= max_verify_rows and !b.generic_only) {
            const lw = c.loop_weights orelse return error.InvalidShape;
            const message = from(self.messages, 3 * E);
            try b.depthMixCurJoin(self.states, self.cur, c.ffn_query, message, f, self.joined, E, closed, 1, 1, count, state_stride, E, E, 0, 4 * E, 2 * E, eps);
            try self.mmRowsWeight(lw.down[3], self.joined, 2 * E, self.rank, model.gate_rank, count);
            if (lw.gain[3].buffer.offset % 16 == 0 and lw.forget[3].buffer.offset % 16 == 0 and !loopHasLora(b, lw)) {
                try b.controlApply(f, message, self.rank, lw.gain[3].buffer, lw.forget[3].buffer, f, E, model.gate_rank, count, E, 4 * E, model.gate_rank, E);
            } else {
                try self.mmRowsWeight(lw.gain[3], self.rank, model.gate_rank, self.gains, E, count);
                try self.mmRowsWeight(lw.forget[3], self.rank, model.gate_rank, self.forgets, E, count);
                try b.controlBlend(f, message, self.gains, self.forgets, f, E, count, E, 4 * E, E, E);
            }
            try b.rmsNorm(f, c.ffn_norm, f, .{ .rows = count, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
        } else {
            try self.mixCur(closed, c.ffn_query, 1, f, E, count);
            if (looped) try self.control(c.loop_weights orelse return error.InvalidShape, 3, f, E, count);
            try b.rmsNorm(f, c.ffn_norm, f, .{ .rows = count, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
        }
        try self.mmRowsWeight(c.w_router, f, E, self.router_logits, model.experts, count);
        const indices = self.tapSlice(il, count) orelse self.indices;
        try b.routeBiased(self.router_logits, c.router_bias, model.experts, k_used, count, model.experts, model.expert_weights_scale, indices, self.route_weights);
        const gate_up = c.w_gate_up;
        const down = c.w_down;
        if (gate_up.tensor.experts != model.experts or down.tensor.experts != model.experts or gate_up.tensor.rows != 2 * ff or down.tensor.columns != ff) return error.InvalidShape;
        const slots = count * k_used;
        const tiles = count > matvec_expert_rows;
        // An adapter's delta follows its tensor's per-expert scale
        // (`cpu.experts.ffn`), so an adapted tensor's gathered product takes
        // the scale and the activation or combine that would apply it does not.
        const gu_lora_scaled = c.gate_up_scale != null and b.hasLora(gate_up.tensor.bytes.ptr);
        const down_lora_scaled = c.down_scale != null and b.hasLora(down.tensor.bytes.ptr);
        const gate_up_scale_product: ?Buffer = if (gu_lora_scaled) c.gate_up_scale else null;
        const gate_up_scale_rows: ?Buffer = if (gu_lora_scaled) null else c.gate_up_scale;
        const down_scale_product: ?Buffer = if (down_lora_scaled) c.down_scale else null;
        const down_scale_combine: ?Buffer = if (down_lora_scaled) null else c.down_scale;
        const fast_expert_chunk = tiles and
            b.matmulExpertsSpecialized(gate_up.buffer, gate_up.tensor) and
            b.matmulExpertsSpecialized(down.buffer, down.tensor) and
            ff % 4 == 0 and self.gate_up.offset % 16 == 0 and self.hidden.offset % 8 == 0;
        if (fast_expert_chunk) {
            try b.expertLists(indices, count, k_used, model.experts, self.lists);
            try b.matmulExpertsMode(gate_up.buffer, gate_up.tensor, self.lists, count, k_used, f, E, k_used, self.gate_up, 2 * ff, .{ .contiguous_out = true });
            const layout = metal.Backend.expertListsLayout(slots, model.experts);
            const pos_experts = self.lists.slice(layout.pos_experts_at * 4, slots * 4);
            const scaled: ?metal.Backend.RowScales = if (c.gate_up_scale) |s| .{ .indices = pos_experts, .scales = s, .experts = model.experts } else null;
            try b.situMulRowsHalf(self.gate_up, from(self.gate_up, ff), self.hidden, ff, slots, 2 * ff, 2 * ff, ff, model.situ_beta, model.situ_linear_beta, scaled);
            try b.matmulExpertsMode(down.buffer, down.tensor, self.lists, count, k_used, self.hidden, ff, 1, self.down, E, .{ .half_contiguous_in = true });
        } else if (count >= 2 and !tiles and !b.generic_only and
            (gate_up.tensor.encoding == 40 or gate_up.tensor.encoding == 8) and
            (down.tensor.encoding == 40 or down.tensor.encoding == 8))
        {
            // Small multi-row batch (verify): group slots by expert and read each
            // active expert's weights once across all tokens sharing it.
            try b.expertLists(indices, count, k_used, model.experts, self.lists);
            const fused_situ = try b.matvecExpertsDistinctSitu(
                gate_up.buffer,
                gate_up.tensor,
                self.lists,
                c.gate_up_scale,
                count,
                k_used,
                f,
                E,
                k_used,
                self.hidden,
                ff,
                model.situ_beta,
                model.situ_linear_beta,
            );
            if (!fused_situ) {
                try b.matvecExpertsGroupedScaled(gate_up.buffer, gate_up.tensor, indices, gate_up_scale_product, slots, f, E, k_used, self.gate_up, 2 * ff);
                const scaled: ?metal.Backend.RowScales = if (gate_up_scale_rows) |s| .{ .indices = indices, .scales = s, .experts = model.experts } else null;
                try b.situMulRows(self.gate_up, from(self.gate_up, ff), self.hidden, ff, slots, 2 * ff, 2 * ff, ff, model.situ_beta, model.situ_linear_beta, scaled);
            }
            if (!try b.matvecExpertsDistinct(down.buffer, down.tensor, self.lists, count, k_used, self.hidden, ff, 1, self.down, E)) {
                try b.matvecExpertsScaled(down.buffer, down.tensor, indices, down_scale_product, slots, self.hidden, ff, self.down, E);
            }
        } else {
            const fused_situ = !tiles and try b.matvecExpertsSitu(
                gate_up.buffer,
                gate_up.tensor,
                indices,
                c.gate_up_scale,
                slots,
                f,
                if (count == 1) 0 else E,
                if (count == 1) 1 else k_used,
                self.hidden,
                ff,
                model.situ_beta,
                model.situ_linear_beta,
            );
            if (!fused_situ) {
                if (count == 1) {
                    try b.matvecExpertsScaled(gate_up.buffer, gate_up.tensor, indices, gate_up_scale_product, k_used, f, 0, self.gate_up, 2 * ff);
                } else if (!tiles) {
                    // A few rows spread over nearly k experts each: the gathered
                    // tiles would run one- or two-row lists, so each slot takes the
                    // decode step's gathered matvec, its row shared by its k slots.
                    try b.matvecExpertsGroupedScaled(gate_up.buffer, gate_up.tensor, indices, gate_up_scale_product, slots, f, E, k_used, self.gate_up, 2 * ff);
                } else {
                    try b.expertLists(indices, count, k_used, model.experts, self.lists);
                    try b.matmulExpertsScaled(gate_up.buffer, gate_up.tensor, self.lists, gate_up_scale_product, count, k_used, f, E, k_used, self.gate_up, 2 * ff);
                }
                const scaled: ?metal.Backend.RowScales = if (gate_up_scale_rows) |s| .{ .indices = indices, .scales = s, .experts = model.experts } else null;
                try b.situMulRows(self.gate_up, from(self.gate_up, ff), self.hidden, ff, slots, 2 * ff, 2 * ff, ff, model.situ_beta, model.situ_linear_beta, scaled);
            }
            if (tiles) {
                try b.matmulExpertsScaled(down.buffer, down.tensor, self.lists, down_scale_product, count, k_used, self.hidden, ff, 1, self.down, E);
            } else try b.matvecExpertsScaled(down.buffer, down.tensor, indices, down_scale_product, slots, self.hidden, ff, self.down, E);
        }
        if (count == 1 and !self.taping and !b.generic_only) {
            try b.combineConvAdd(self.down, self.route_weights, indices, down_scale_combine, self.history(il, 2 * kw + E, E), c.ffn_post_conv, self.cur, E, k_used, E, model.experts, taps);
            return;
        }
        try b.combineExperts(self.down, self.route_weights, indices, down_scale_combine, self.expert_out, .{ .columns = E, .slots = k_used, .rows = count, .experts = model.experts, .in_stride = E, .out_stride = E });
        try self.convolve(il, 2 * kw + E, E, self.expert_out, c.ffn_post_conv, null, self.projected, count);
        try b.add(self.cur, self.projected, count * E);
    }

    /// Application `il`'s slice of the routing tap for `count` rows, or
    /// null when not tapping.
    fn tapSlice(self: *Plan, il: usize, count: usize) ?Buffer {
        if (!self.tapping) return null;
        const tap = self.expert_tap orelse return null;
        return tap.slice(il * self.capacity_rows * k_used * 4, count * k_used * 4);
    }
    /// Starts tapping the routing when `observer` asks for it, creating the
    /// tap on first use.
    fn beginTap(self: *Plan, observer: ?Observer) !void {
        self.tapping = false;
        const o = observer orelse return;
        if (o.experts == null) return;
        if (self.expert_tap == null) self.expert_tap = try self.backend.create(model.block_count * self.capacity_rows * k_used * 4);
        self.tapping = true;
    }
    /// After the batch's commit: hands every application's routing to the
    /// observer and stops tapping.
    fn reportTap(self: *Plan, observer: ?Observer, batch: observer_types.Batch, count: usize) !void {
        if (!self.tapping) return;
        self.tapping = false;
        const report = observer.?.experts.?;
        const stride = self.capacity_rows * k_used;
        const all = @as([*]const u32, @ptrCast(@alignCast(self.expert_tap.?.host)))[0 .. model.block_count * stride];
        for (0..model.block_count) |il| {
            const ids = all[il * stride ..][0 .. count * k_used];
            for (ids) |id| if (id >= model.experts) return error.NonFiniteResult;
            try report(observer.?.context, .{ .batch = batch, .layer = il, .rows = count, .k = k_used, .experts = model.experts, .indices = ids });
        }
    }

    /// Consumes a prompt in chunks of at most `chunk` rows, one command
    /// buffer each; only the last row runs the head. The whole prompt is
    /// admitted before the first chunk, and each chunk commits, so an error
    /// part way leaves the chunks before it consumed. A per-layer observer
    /// is a per-token contract (`step`), refused here. `hidden_rows`
    /// (`tokens.len` commit rows), when given, receives each row's commit
    /// row; only a plan with the drafter has them.
    pub fn prefill(self: *Plan, tokens: []const u32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, hidden_rows: ?[]f32, observer: ?Observer) !void {
        if (tokens.len == 0) return error.InvalidShape;
        if (hidden_rows) |h| {
            if (self.spark == null) return error.HiddenUnsupported;
            if (h.len != tokens.len * dspark.hidden_width) return error.InvalidShape;
        }
        if (observer) |o| if (o.layer != null) return error.InvalidShape;
        for (tokens) |t| if (t >= vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != vocabulary) return error.InvalidShape;
        if (topk) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        if (self.paged) |p| {
            if (hidden_rows == null and (observer == null or observer.?.experts == null) and paged_prefill.canUseGrouped(p, self.state.position, tokens.len, self.chunk)) {
                return self.prefillLayerGrouped(p, tokens, logits, greedy, topk, penalties, null, observer);
            }
        }
        self.capturing = hidden_rows != null;
        defer self.capturing = false;
        var offset: usize = 0;
        while (offset < tokens.len) {
            const count = @min(self.chunk, tokens.len - offset);
            const last = offset + count == tokens.len;
            try self.prefillChunk(tokens[offset..][0..count], if (last) logits else null, if (last) greedy else null, if (last) topk else null, if (last) penalties else null, observer);
            if (hidden_rows) |h| self.readCapture(count, h[offset * dspark.hidden_width ..][0 .. count * dspark.hidden_width]);
            offset += count;
            if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = offset, .target = tokens.len });
        }
    }

    /// True when a speculative prompt commit can stream DSpark commits through
    /// layer-grouped prefill without materializing the full prompt's hidden rows.
    pub fn canCommitPromptGrouped(self: *const Plan, tokens_len: usize, observer: ?Observer) bool {
        if (self.spark == null) return false;
        if (observer) |o| if (o.layer != null or o.experts != null) return false;
        const p = self.paged orelse return false;
        return paged_prefill.canUseGrouped(p, self.state.position, tokens_len, self.chunk);
    }

    /// Layer-grouped prefill that streams DSpark commit rows directly during
    /// the final layer group (`g == paged_layers - 1`).
    pub fn prefillCommitDraft(self: *Plan, tokens: []const u32, logits: ?[]f32, h_scratch: []f32, observer: ?Observer) !void {
        if (tokens.len == 0) return error.InvalidShape;
        if (self.spark == null) return error.HiddenUnsupported;
        const p = self.paged orelse return error.UnsupportedConfiguration;
        if (observer) |o| if (o.layer != null or o.experts != null) return error.InvalidShape;
        for (tokens) |t| if (t >= vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != vocabulary) return error.InvalidShape;
        const min_scratch = @min(self.chunk, tokens.len) * dspark.hidden_width;
        if (h_scratch.len < min_scratch) return error.InvalidShape;
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        try self.prefillLayerGrouped(p, tokens, logits, null, null, null, h_scratch, observer);
    }

    /// Prefills a prompt with image spans: text runs and image spans are
    /// chunked separately (a span never shares a chunk with text), and a
    /// span's rows take the projector's rows (`features`, `Σ span.count ×
    /// E`) in place of the token embedding and its norm. Attention over
    /// them is causal, as for text.
    pub fn prefillVision(self: *Plan, tokens: []const u32, spans: []const model.VisionSpan, features: []const f32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        if (tokens.len == 0) return error.InvalidShape;
        try models.checkSpans(tokens.len, spans);
        var span_rows: usize = 0;
        for (spans) |span| span_rows += span.count;
        if (features.len < span_rows * E) return error.InvalidShape;
        if (observer) |o| if (o.layer != null) return error.InvalidShape;
        for (tokens) |t| if (t >= vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != vocabulary) return error.InvalidShape;
        if (topk) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        var i: usize = 0;
        var si: usize = 0;
        var frow: usize = 0;
        defer self.image_rows = null;
        while (i < tokens.len) {
            const in_span = si < spans.len and spans[si].start == i;
            const end = if (in_span) i + spans[si].count else if (si < spans.len) spans[si].start else tokens.len;
            while (i < end) {
                const c = @min(self.chunk, end - i);
                const last = i + c == tokens.len;
                self.image_rows = if (in_span) features[frow * E ..][0 .. c * E] else null;
                if (in_span) frow += c;
                try self.prefillChunk(tokens[i..][0..c], if (last) logits else null, if (last) greedy else null, if (last) topk else null, if (last) penalties else null, observer);
                i += c;
                if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = i, .target = tokens.len });
            }
            if (in_span) si += 1;
        }
    }

    fn prefillChunk(self: *Plan, tokens: []const u32, logits: ?[]f32, greedy: ?*u32, topk: ?*sampling.TopK, penalties: ?sampling.Penalties, observer: ?Observer) !void {
        const count = tokens.len;
        std.debug.assert(count >= 1 and count <= self.chunk);
        if (penalties) |p| try self.readout.syncPenalties(p);
        try self.state.beginChunk(count);
        errdefer self.state.fail();
        try self.beginTap(observer);
        defer self.tapping = false;
        self.paged_pass = .prefill;
        const b = self.backend;
        try b.begin();
        errdefer b.discard();
        const closed = try self.record(tokens, observer, false);
        if (self.capturing) try self.headInputs(closed, count);
        if (logits != null or greedy != null or topk != null) try self.head(count - 1, closed, logits != null, greedy != null, topk, penalties);
        try b.commit();
        try finite(self.cur, count);
        try self.reportTap(observer, .prefill, count);
        try self.readout.readOutputs(logits, greedy, topk, penalties != null);
        try self.state.commitChunk(count);
    }

    /// Checks a verify batch of `tokens` (at most `max_verify_rows`) and
    /// settles the last one's pending rows. Refused without a drafter.
    fn beginVerify(self: *Plan, tokens: []const u32, h_rows: ?[]f32, observer: ?Observer) !void {
        if (!self.has_draft) return error.NoDraftBlock;
        if (h_rows) |h| {
            if (self.spark == null) return error.HiddenUnsupported;
            if (h.len != tokens.len * dspark.hidden_width) return error.InvalidShape;
        }
        if (observer) |o| if (o.layer != null) return error.InvalidShape;
        if (tokens.len == 0 or tokens.len > max_verify_rows) return error.InvalidShape;
        for (tokens) |t| if (t >= vocabulary) return error.InvalidTokenId;
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
    }

    /// Records a verify batch's applications with its convolution inputs on
    /// the tape and its commit rows captured when `h_rows` asks, and its
    /// head over every row into `head_rows`.
    fn recordVerify(self: *Plan, tokens: []const u32, capture: bool, observer: ?Observer) !void {
        self.taping = true;
        self.capturing = capture;
        defer {
            self.taping = false;
            self.capturing = false;
        }
        const closed = try self.record(tokens, observer, false);
        try self.headRows(closed, tokens.len);
    }

    /// Ends a verify batch: its rows are committed to the attention caches
    /// and pending on the tape for the recurrent histories.
    fn endVerify(self: *Plan, count: usize, h_rows: ?[]f32) !void {
        if (h_rows) |h| {
            self.readCapture(count, h);
            self.capture_rows = count;
        } else {
            self.capture_rows = 0;
        }
        try self.state.commitChunk(count);
        try self.state.deferRows(count);
    }

    /// Verifies a batch: records the applications once and runs the head
    /// over every row. Exactly one of `rows` (`tokens.len × vocabulary`)
    /// and `tops` (one `sampling.TopK` per row) is given; the soft-capped
    /// logits stay resident either way, so `readVerifyRow` serves a
    /// fallback. `h_rows` (`tokens.len` commit rows), when given, receives
    /// what the drafter's `commit` reads. The batch's recurrent update waits
    /// on the tape (`replayRows`).
    pub fn verify(self: *Plan, tokens: []const u32, rows: ?[]f32, tops: ?[]sampling.TopK, h_rows: ?[]f32, observer: ?Observer) !void {
        try self.beginVerify(tokens, h_rows, observer);
        if ((rows == null) == (tops == null)) return error.InvalidShape;
        const count = tokens.len;
        if (rows) |r| if (r.len != count * vocabulary) return error.InvalidShape;
        if (tops) |t| {
            if (t.len != count) return error.InvalidShape;
            for (t) |top| if (!std.math.isFinite(top.temperature) or top.temperature <= 0) return error.InvalidShape;
        }
        try self.state.beginChunk(count);
        errdefer self.state.fail();
        try self.beginTap(observer);
        defer self.tapping = false;
        if (self.paged) |p| p.beginAsyncStep();
        errdefer if (self.paged) |p| p.discardPending();
        self.paged_pass = .verify;
        const b = self.backend;
        try b.begin();
        errdefer b.discard();
        try self.recordVerify(tokens, h_rows != null, observer);
        const logits = self.readout.verify_logits;
        try self.copyRows(logits, vocabulary, self.head_rows, model.padded_vocabulary, vocabulary, count);
        // The rows are the distributions acceptance draws from, so they
        // carry the soft-cap `step` applies.
        try b.softcap(logits, count * vocabulary, model.final_softcap);
        if (tops) |out| try self.readout.selectVerifyTopK(b, out);
        if (self.paged) |p| try p.launchAsyncStep();
        try b.commit();
        if (self.paged) |p| try p.waitAsyncStep();
        try finite(self.cur, count);
        try self.reportTap(observer, .verify, count);
        if (rows) |r| @memcpy(r, logits.floats()[0 .. count * vocabulary]);
        if (tops) |out| {
            for (out, 0..) |*top, i| try self.readout.readVerifyTopK(i, top);
        }
        try self.endVerify(count, h_rows);
    }

    /// `verify`'s greedy sibling: per-row argmax read back, no logit
    /// readback (the soft-cap is monotonic, so it is skipped).
    pub fn verifyGreedy(self: *Plan, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
        try self.beginVerify(tokens, h_rows, observer);
        if (out.len != tokens.len) return error.InvalidShape;
        const count = tokens.len;
        try self.state.beginChunk(count);
        errdefer self.state.fail();
        try self.beginTap(observer);
        defer self.tapping = false;
        if (self.paged) |p| p.beginAsyncStep();
        errdefer if (self.paged) |p| p.discardPending();
        self.paged_pass = .verify;
        const b = self.backend;
        try b.begin();
        errdefer b.discard();
        try self.recordVerify(tokens, h_rows != null, observer);
        const r = self.readout;
        for (0..count) |i| try b.argmax(self.head_rows.slice(i * model.padded_vocabulary * 4, vocabulary * 4), vocabulary, r.argmax_values, r.argmax_indices, r.verify_argmax.slice(i * 4, 4));
        if (self.paged) |p| try p.launchAsyncStep();
        try b.commit();
        if (self.paged) |p| try p.waitAsyncStep();
        try finite(self.cur, count);
        try self.reportTap(observer, .verify, count);
        const ids = @as([*]const u32, @ptrCast(@alignCast(r.verify_argmax.host)))[0..count];
        for (ids, out) |id, *token| {
            if (id >= vocabulary) return error.NonFiniteResult;
            token.* = id;
        }
        try self.endVerify(count, h_rows);
    }

    // --- isolated paged KV execution (`self.paged != null`) --------------

    /// Applies loop controller module 0 on `x` (`E` floats) with `msg` (`E`
    /// floats) in place for L-3 early prefetch without touching `self.messages`.
    fn controlEarly(self: *Plan, lw: LoopWeights, x: Buffer, msg: Buffer) !void {
        const b = self.backend;
        try b.controlJoin(x, msg, self.joined, E, 1, E, E, 2 * E, eps);
        try self.mmRowsWeight(lw.down[0], self.joined, 2 * E, self.rank, model.gate_rank, 1);
        if (!b.generic_only and lw.gain[0].buffer.offset % 16 == 0 and lw.forget[0].buffer.offset % 16 == 0 and !loopHasLora(b, lw)) {
            try b.controlApply(x, msg, self.rank, lw.gain[0].buffer, lw.forget[0].buffer, x, E, model.gate_rank, 1, E, E, model.gate_rank, E);
            return;
        }
        try self.mmRowsWeight(lw.gain[0], self.rank, model.gate_rank, self.gains, E, 1);
        try self.mmRowsWeight(lw.forget[0], self.rank, model.gate_rank, self.forgets, E, 1);
        try b.controlBlend(x, msg, self.gains, self.forgets, x, E, 1, E, E, E, E);
    }

    /// L-3 early query + sink prefetch for global application `target_il`
    /// (`il + 3`) during paged decode or speculative verify. Overlaps NVMe
    /// `pread` with the two intervening sliding MoE layers (`L - 2`, `L - 1`)
    /// through `MTLSharedEvent`.
    fn pagedDecodePrefetch(
        self: *Plan,
        p: *paged_gpu.State,
        target_il: usize,
        closed: usize,
        bank_closed: usize,
        position: usize,
        count: usize,
        async_overlap: bool,
        is_verify: bool,
    ) !void {
        const g = paged_mod.config.globalIdx(target_il);
        const existing_complete = position / paged_gpu.block_tokens;
        if (existing_complete <= paged_gpu.budget) {
            try p.resolvePrefetchAndReserveRange(g, position, count, false, is_verify);
            return;
        }
        const b = self.backend;
        const l = &p.layers[g];
        const target_ip = model.storedBlock(target_il);
        const target_c = &self.constants[target_ip];
        const target_looped = model.loops > 1 and target_il >= model.core_start + model.core_blocks and target_il < model.core_start + model.loops * model.core_blocks;
        const q_query = (target_c.attention_query orelse return error.InvalidShape).slice(0, E * 4);
        // Row 0 of `self.states`, `self.cur`, `self.bank` holds position `position`.
        try b.depthMixCur(self.states, self.cur, q_query, p.early_in, E, closed, 1, 1, state_stride, E, E, eps);
        if (target_looped) {
            const at = 4 * (target_ip - model.core_start) * E * 4;
            try b.depthMix(self.bank, self.loop_queries.slice(at, E * 4), p.early_msg, E, bank_closed + 1, 1, 1, max_bank * E, E, eps);
            try self.controlEarly(target_c.loop_weights orelse return error.InvalidShape, p.early_in, p.early_msg);
        }
        try b.rmsNorm(p.early_in, target_c.norms[0] orelse return error.InvalidShape, p.early_in, .{ .rows = 1, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
        try self.mmRowsWeight(target_c.w_query, p.early_in, E, p.early_q, qw, 1);
        try self.mmRowsWeight(target_c.w_sink, p.early_in, E, p.early_sinks, model.heads, 1);
        const log_scale: metal.Backend.LogScale = .{ .position = position, .floor = model.log_scale_floor, .alpha = model.log_scale_alpha };
        try b.l2ClipRows(p.early_q, target_c.query_clip, model.qk_clip, log_scale, model.heads, hd, 1, qw);
        if (l.has_prev_q) {
            try b.sparseBlendQuery(p.early_q, l.prev_q_buf, p.early_q, qw, paged_gpu.prefetch_blend_alpha);
            try b.sparseBlendQuery(p.early_sinks, l.prev_sinks_buf, p.early_sinks, model.heads, paged_gpu.prefetch_blend_alpha);
        }
        const scale = 1.0 / @sqrt(@as(f32, hd));
        try b.inklingBlockScoresCached(p.early_q, p.early_sinks, l.block_keys_buf, p.block_scores, l.slot_table_buf, .{
            .heads = model.heads,
            .kv_heads = model.kv_heads,
            .head_size = hd,
            .rows = 1,
            .blocks = existing_complete,
            .position = existing_complete * paged_gpu.block_tokens - 1,
            .ratio = paged_gpu.block_tokens,
            .pinned_initial = paged_gpu.pinned_initial,
            .pinned_recent = paged_gpu.pinned_recent,
            .q_stride = qw,
            .sink_stride = model.heads,
            .out_stride = p.max_blocks,
            .scale = scale,
            .bonus = l.pool.bonus,
            .resident_only = false,
            .precision = p.precision,
        });
        try b.sparseSelect(p.block_scores, p.prefListBuf(g), existing_complete * paged_gpu.block_tokens - 1, 1, paged_gpu.block_tokens, paged_gpu.budget, p.max_blocks, paged_gpu.budget);
        if (async_overlap) {
            const sig_val = p.queueAsyncSegment(g, position, count, is_verify);
            try b.encodeSignalEvent(p.event, sig_val);
        } else {
            try b.commit();
            try p.resolvePrefetchAndReserveRange(g, position, count, true, is_verify);
            try b.begin();
        }
    }

    /// Scores `count` rows into `out_lists` in slices of `p.score_rows`.
    fn scoreChunkRows(
        self: *Plan,
        p: *paged_gpu.State,
        g: usize,
        position: usize,
        count: usize,
        complete_blocks: usize,
        out_lists: Buffer,
        resident_only: bool,
    ) !void {
        const b = self.backend;
        const l = &p.layers[g];
        const scale = 1.0 / @sqrt(@as(f32, hd));
        var row0: usize = 0;
        while (row0 < count) {
            const slice_rows = @min(p.score_rows, count - row0);
            const q_slice = self.q.slice(row0 * qw * 4, slice_rows * qw * 4);
            const s_slice = self.sinks.slice(row0 * model.heads * 4, slice_rows * model.heads * 4);
            const list_slice = out_lists.slice(row0 * paged_gpu.budget * 4, slice_rows * paged_gpu.budget * 4);
            try b.inklingBlockScoresCached(q_slice, s_slice, l.block_keys_buf, p.block_scores, l.slot_table_buf, .{
                .heads = model.heads,
                .kv_heads = model.kv_heads,
                .head_size = hd,
                .rows = slice_rows,
                .blocks = complete_blocks,
                .position = position + row0,
                .ratio = paged_gpu.block_tokens,
                .pinned_initial = paged_gpu.pinned_initial,
                .pinned_recent = paged_gpu.pinned_recent,
                .q_stride = qw,
                .sink_stride = model.heads,
                .out_stride = p.max_blocks,
                .scale = scale,
                .bonus = 0.0,
                .resident_only = resident_only,
                .precision = p.precision,
            });
            try b.sparseSelect(p.block_scores, list_slice, position + row0, slice_rows, paged_gpu.block_tokens, paged_gpu.budget, p.max_blocks, paged_gpu.budget);
            row0 += slice_rows;
        }
    }

    /// Global attention on paged KV (`self.paged != null`): packs K/V into the
    /// bounded pool / `tail_buf`, updates `[K_min | K_max]` summaries, selects
    /// active blocks, and attends with fused relative bias + sinks + sigmoid gate.
    fn attentionPaged(
        self: *Plan,
        p: *paged_gpu.State,
        il: usize,
        c: *const Constants,
        closed: usize,
        save_state: bool,
        count: usize,
        position: usize,
        fast_decode: bool,
        dynamic_k: ?metal.Backend.DynamicTaps,
        dynamic_v: ?metal.Backend.DynamicTaps,
    ) !void {
        const b = self.backend;
        const g = paged_mod.config.globalIdx(il);
        const l = &p.layers[g];
        const ratio = paged_gpu.block_tokens;
        const budget = paged_gpu.budget;
        const before = position / ratio;
        const after = (position + count) / ratio;
        const extent = model.relative_extent;
        const bias = c.w_relative_bias;
        if (bias.matrix.rows != extent or bias.matrix.columns != rl) return error.InvalidShape;

        const log_scale: metal.Backend.LogScale = .{ .position = position, .floor = model.log_scale_floor, .alpha = model.log_scale_alpha };
        try b.l2ClipRows(self.q, c.query_clip, model.qk_clip, log_scale, model.heads, hd, count, qw);
        try b.l2ClipRows(self.relative, c.relative_clip, model.relative_clip, log_scale, model.heads, rl, count, model.heads * rl);

        const pk1 = self.kv_proj_1.slice(0, kw * 4);
        const pv1 = self.kv_proj_1.slice(kw * 4, kw * 4);
        const k_in = if (fast_decode) pk1 else self.projected_k;
        const v_in = if (fast_decode) pv1 else self.projected_v;
        try self.convolve(il, 0, kw, k_in, c.key_conv, dynamic_k, self.k, count);
        try self.convolve(il, kw, kw, v_in, c.value_conv, dynamic_v, self.v, count);
        try b.l2ClipRows(self.k, null, model.qk_clip, null, model.kv_heads, hd, count, kw);
        if (!b.generic_only and hd <= 128) {
            try b.rmsNormUnweighted(self.v, count * model.kv_heads, hd, hd, eps);
        } else {
            try b.rmsNorm(self.v, self.ones, self.v, .{ .rows = count * model.kv_heads, .width = hd, .in_stride = hd, .out_stride = hd });
        }

        const scale = 1.0 / @sqrt(@as(f32, hd));
        const rel_base_0 = 2 * self.capacity_rows * qw;

        switch (self.paged_pass) {
            .decode => {
                std.debug.assert(count == 1);
                const wait_val = p.pendingWaitValue(g);
                if (wait_val > 0) try b.encodeWaitEvent(p.event, wait_val);
                if (position % ratio != 0 and after > before) {
                    try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
                }
                try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, 1, kw, ratio, p.precision);
                if (after > before) {
                    try b.pagedBlockMinMax(l.pool_buf, l.block_keys_buf, l.slot_table_buf, before, after - before, kw, ratio, p.precision);
                }
                try b.copy(l.prev_q_buf, self.q, qw);
                try b.copy(l.prev_sinks_buf, self.sinks, model.heads);
                l.has_prev_q = true;
                if (after > budget) {
                    try self.scoreChunkRows(p, g, position, 1, after, p.layerListBuf(g), true);
                    l.pending_touch = true;
                }
                try b.attentionPagedRel(l.pool_buf, l.tail_buf, self.qgrs, self.partials, self.mixed_out, p.layerListBuf(g), l.slot_table_buf, bias.buffer, .{
                    .query_heads = model.heads,
                    .kv_heads = model.kv_heads,
                    .head_size = hd,
                    .position = position,
                    .count = 1,
                    .q_base_off = 0,
                    .q_stride = qw,
                    .rel_base_off = rel_base_0,
                    .rel_stride = model.heads * rl,
                    .rel_extent = extent,
                    .out_stride = qw,
                    .scale = scale,
                    .block_size = ratio,
                    .budget = budget,
                    .complete_total = after,
                    .precision = p.precision,
                    .sinks = self.sinks,
                    .gate = self.gate,
                });
            },
            .verify => {
                const wait_val = p.pendingWaitValue(g);
                if (wait_val > 0) try b.encodeWaitEvent(p.event, wait_val);
                if (position % ratio != 0 and after > before) {
                    try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
                }
                try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);
                if (after > before) {
                    try b.pagedBlockMinMax(l.pool_buf, l.block_keys_buf, l.slot_table_buf, before, after - before, kw, ratio, p.precision);
                }
                try b.copy(l.verify_q_buf, self.q, count * qw);
                try b.copy(l.verify_sinks_buf, self.sinks, count * model.heads);
                if (after > budget) {
                    try self.scoreChunkRows(p, g, position, count, after, p.verifyListBuf(g), true);
                }
                try b.attentionPagedRel(l.pool_buf, l.tail_buf, self.qgrs, self.partials, self.mixed_out, p.verifyListBuf(g), l.slot_table_buf, bias.buffer, .{
                    .query_heads = model.heads,
                    .kv_heads = model.kv_heads,
                    .head_size = hd,
                    .position = position,
                    .count = count,
                    .q_base_off = 0,
                    .q_stride = qw,
                    .rel_base_off = rel_base_0,
                    .rel_stride = model.heads * rl,
                    .rel_extent = extent,
                    .out_stride = qw,
                    .scale = scale,
                    .block_size = ratio,
                    .budget = budget,
                    .complete_total = after,
                    .precision = p.precision,
                    .sinks = self.sinks,
                    .gate = self.gate,
                });
                l.pending_verify = .{
                    .start_pos = position,
                    .count = count,
                    .before = before,
                    .after = after,
                    .did_select = after > budget,
                };
            },
            .grouped_prefill => {
                const active_pool = p.pool_storage;
                if (position % ratio != 0 and after > before) {
                    try b.pagedTailPromote(l.tail_buf, active_pool, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
                }
                try b.pagedKvWrite(self.k, self.v, active_pool, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);
                if (after > before) {
                    try b.pagedBlockMinMax(active_pool, l.block_keys_buf, l.slot_table_buf, before, after - before, kw, ratio, p.precision);
                }
                if (after > budget) {
                    try self.scoreChunkRows(p, g, position, count, after, p.chunk_lists, false);
                }
                if (self.grouped_is_last_chunk) {
                    try b.copy(l.prev_q_buf, self.q.slice((count - 1) * qw * 4, qw * 4), qw);
                    try b.copy(l.prev_sinks_buf, self.sinks.slice((count - 1) * model.heads * 4, model.heads * 4), model.heads);
                    l.has_prev_q = true;
                }
                var first: usize = 0;
                while (first < count) {
                    const sub: usize = @min(max_verify_rows, count - first);
                    try b.attentionPagedRel(active_pool, l.tail_buf, self.qgrs, self.partials, self.mixed_out.slice(first * qw * 4, sub * qw * 4), p.chunk_lists.slice(first * budget * 4, sub * budget * 4), l.slot_table_buf, bias.buffer, .{
                        .query_heads = model.heads,
                        .kv_heads = model.kv_heads,
                        .head_size = hd,
                        .position = position + first,
                        .count = sub,
                        .q_base_off = first * qw,
                        .q_stride = qw,
                        .rel_base_off = rel_base_0 + first * model.heads * rl,
                        .rel_stride = model.heads * rl,
                        .rel_extent = extent,
                        .out_stride = qw,
                        .scale = scale,
                        .block_size = ratio,
                        .budget = budget,
                        .complete_total = after,
                        .precision = p.precision,
                        .sinks = self.sinks.slice(first * model.heads * 4, sub * model.heads * 4),
                        .gate = self.gate.slice(first * qw * 4, sub * qw * 4),
                    });
                    first += sub;
                }
            },
            .prefill => {
                // Non-grouped chunked prefill fallback (single-chunk or >pool_storage prompts).
                try b.commit();
                if (after > before) try p.reservePrefillBlocks(g, before, after);
                try b.begin();
                if (position % ratio != 0 and after > before) {
                    try b.pagedTailPromote(l.tail_buf, l.pool_buf, l.slot_table_buf, position % ratio, kw, ratio, before, p.precision);
                }
                try b.pagedKvWrite(self.k, self.v, l.pool_buf, l.tail_buf, l.slot_table_buf, position, count, kw, ratio, p.precision);
                if (after > before) {
                    try b.pagedBlockMinMax(l.pool_buf, l.block_keys_buf, l.slot_table_buf, before, after - before, kw, ratio, p.precision);
                }
                try b.copy(l.prev_q_buf, self.q.slice((count - 1) * qw * 4, qw * 4), qw);
                try b.copy(l.prev_sinks_buf, self.sinks.slice((count - 1) * model.heads * 4, model.heads * 4), model.heads);
                l.has_prev_q = true;
                if (after > budget) {
                    try self.scoreChunkRows(p, g, position, count, after, p.chunk_lists, false);
                }
                try b.commit();
                if (after > before) try p.flushPrefillBlocks(g, before, after);
                const lists_host = @as([*]const u32, @ptrCast(@alignCast(p.chunk_lists.host)))[0 .. count * budget];
                var start_row: usize = 0;
                while (start_row < count) {
                    const end_row = try p.loadPrefillSubBatch(g, position, count, start_row, max_verify_rows, lists_host, after);
                    const sub = end_row - start_row;
                    try b.begin();
                    try b.attentionPagedRel(l.pool_buf, l.tail_buf, self.qgrs, self.partials, self.mixed_out.slice(start_row * qw * 4, sub * qw * 4), p.chunk_lists.slice(start_row * budget * 4, sub * budget * 4), l.slot_table_buf, bias.buffer, .{
                        .query_heads = model.heads,
                        .kv_heads = model.kv_heads,
                        .head_size = hd,
                        .position = position + start_row,
                        .count = sub,
                        .q_base_off = start_row * qw,
                        .q_stride = qw,
                        .rel_base_off = rel_base_0 + start_row * model.heads * rl,
                        .rel_stride = model.heads * rl,
                        .rel_extent = extent,
                        .out_stride = qw,
                        .scale = scale,
                        .block_size = ratio,
                        .budget = budget,
                        .complete_total = after,
                        .precision = p.precision,
                        .sinks = self.sinks.slice(start_row * model.heads * 4, sub * model.heads * 4),
                        .gate = self.gate.slice(start_row * qw * 4, sub * qw * 4),
                    });
                    try b.commit();
                    start_row = end_row;
                }
                try b.begin();
            },
        }

        if (count == 2 and !b.generic_only and c.w_output.matrix.encoding == 8) {
            try b.matvecRows(c.w_output.buffer, c.w_output.matrix, self.mixed_out, qw, self.convolved, E, count);
        } else {
            try self.mmRowsWeight(c.w_output, self.mixed_out, qw, self.convolved, E, count);
        }
        if (fast_decode and !self.taping) {
            const slot: ?Buffer = if (save_state) from(self.states, closed * E) else null;
            try b.shortConvStepRes(self.history(il, 2 * kw, E), self.convolved, c.attention_post_conv, self.cur, slot, E, taps);
        } else {
            try self.convolve(il, 2 * kw, E, self.convolved, c.attention_post_conv, null, self.projected, count);
            if (save_state) {
                try self.copyRows(from(self.states, closed * E), state_stride, self.cur, E, E, count);
                try b.copy(self.cur, self.projected, count * E);
            } else {
                try b.add(self.cur, self.projected, count * E);
            }
        }
    }

    /// Compacts one sliding application's windowed KV region before advancing
    /// it across `[pos, pos + count)` during layer-grouped prefill.
    fn compactSlidingLayer(self: *Plan, il: usize, pos: usize, count: usize) !void {
        const a = &self.state.layers[il].attention;
        const w = a.keys.window orelse return;
        const slots = a.keys.slots();
        if (pos + count - a.keys.base <= slots) return;
        const keep = @max(a.keys.base, pos -| (w + session.window_margin));
        if (pos + count - keep > slots) return error.ContextFull;
        if (self.state.hold_position) |h| if (h < keep) {
            self.state.hold_position = null;
        };
        if (self.state.checkpoint_position) |cp| if (cp < keep) {
            self.state.checkpoint_position = null;
        };
        inline for (.{ &a.keys, &a.values }) |rows| {
            const n = (pos - keep) * rows.rowBytes();
            const from_off = (keep - rows.base) * rows.rowBytes();
            std.mem.copyForwards(u8, rows.bytes[0..n], rows.bytes[from_off..][0..n]);
            rows.base = keep;
        }
    }

    /// Layer-grouped prefill across Inkling 2's 8 (4 in `tiny_models`) groups
    /// of 6 applications (5 sliding + 1 global). During each group `g`, the
    /// active global layer borrows the unified `pool_storage` with zero SSD
    /// read-back, then flushes completed blocks sequentially to `Store`. When
    /// `draft_h_scratch` is non-null, captures DSpark's 3 tap rows across
    /// groups and streams DSpark commits during the final group.
    fn prefillLayerGrouped(
        self: *Plan,
        p: *paged_gpu.State,
        tokens: []const u32,
        logits: ?[]f32,
        greedy: ?*u32,
        topk: ?*sampling.TopK,
        penalties: ?sampling.Penalties,
        draft_h_scratch: ?[]f32,
        observer: ?Observer,
    ) !void {
        const b = self.backend;
        const start_pos = self.state.position;
        const total_end = start_pos + tokens.len;
        const before_blocks = start_pos / paged_gpu.block_tokens;
        const after_blocks = total_end / paged_gpu.block_tokens;
        const commit_draft = draft_h_scratch != null;

        if (penalties) |pen| try self.readout.syncPenalties(pen);
        self.state.status = .updating;
        errdefer self.state.fail();

        var planes: [paged_prefill.max_planes]?paged_prefill.ResidualStore = @splat(null);
        defer for (&planes) |*pl| if (pl.*) |*rs| rs.deinit();

        const tap_count = dspark.taps - 1;
        var tap_stores: [tap_count]?paged_prefill.ResidualStore = @splat(null);
        defer for (&tap_stores) |*ts| if (ts.*) |*rs| rs.deinit();

        const saved_selected = try self.alloc.alloc(u32, paged_gpu.paged_layers * paged_gpu.budget);
        defer self.alloc.free(saved_selected);
        @memset(saved_selected, 0);
        var has_selected: [paged_gpu.paged_layers]bool = @splat(false);

        const prev_pass = self.paged_pass;
        self.paged_pass = .grouped_prefill;
        defer {
            self.paged_pass = prev_pass;
            self.grouped_is_last_chunk = false;
        }

        const total_work = tokens.len * paged_gpu.paged_layers;
        var done_work: usize = 0;

        for (0..paged_gpu.paged_layers) |g| {
            const gp = paged_prefill.schedule.groups[g];
            const il0 = g * model.attention_period;
            try paged_prefill.prepareLayerGroup(p, g, before_blocks, after_blocks);

            if (gp.save_state0_plane) |p0| {
                if (planes[p0] == null) planes[p0] = try paged_prefill.ResidualStore.init(self.alloc, p.io, p.cache_dir, tokens.len, E);
            }
            if (gp.save_cur_plane) |pc| {
                if (planes[pc] == null) planes[pc] = try paged_prefill.ResidualStore.init(self.alloc, p.io, p.cache_dir, tokens.len, E);
            }
            if (commit_draft) {
                inline for (dspark.target_layers[0..tap_count], 0..) |tap, slot| {
                    if (tap >= il0 and tap < il0 + model.attention_period and tap_stores[slot] == null) {
                        tap_stores[slot] = try paged_prefill.ResidualStore.init(self.alloc, p.io, p.cache_dir, tokens.len, E);
                    }
                }
            }

            var last_chunk_rows: usize = 0;
            var offset: usize = 0;
            while (offset < tokens.len) {
                const count = @min(self.chunk, tokens.len - offset);
                const last_chunk = offset + count == tokens.len;
                const chunk_pos = start_pos + offset;
                self.grouped_pos = chunk_pos;
                self.grouped_is_last_chunk = last_chunk;
                last_chunk_rows = count;

                // Compact the 5 sliding layers of this group for `[chunk_pos, chunk_pos + count)`.
                for (il0..il0 + model.attention_period - 1) |il| {
                    try self.compactSlidingLayer(il, chunk_pos, count);
                }

                // Load inter-group states, bank, and cur on host (GPU is idle between commits).
                if (g > 0) {
                    const tmp = self.projected.floats()[0 .. count * E];
                    const states_host = self.states.floats();
                    for (0..gp.entry_closed) |s| {
                        try planes[gp.entry_state_planes[s]].?.readChunk(offset, tmp);
                        for (0..count) |r| {
                            @memcpy(states_host[r * state_stride + s * E ..][0..E], tmp[r * E ..][0..E]);
                        }
                    }
                    if (gp.entry_bank > 0) {
                        const bank_host = self.bank.floats();
                        for (0..gp.entry_bank) |bi| {
                            try planes[gp.entry_bank_planes[bi]].?.readChunk(offset, tmp);
                            for (0..count) |r| {
                                @memcpy(bank_host[r * max_bank * E + bi * E ..][0..E], tmp[r * E ..][0..E]);
                            }
                        }
                    }
                    try planes[gp.entry_cur_plane].?.readChunk(offset, self.cur.floats()[0 .. count * E]);
                }

                try b.begin();
                errdefer b.discard();
                if (g == 0) {
                    const embedding = self.w_embed;
                    for (tokens[offset..][0..count], 0..) |token, t| {
                        try b.embed(embedding.buffer, embedding.matrix, token, self.cur.slice(t * E * 4, E * 4));
                    }
                    try b.rmsNorm(self.cur, self.token_norm, self.cur, .{ .rows = count, .width = E, .in_stride = E, .out_stride = E, .vec4 = true });
                }

                var closed = gp.entry_closed;
                const looped_group = gp.entry_bank > 0;
                var captured_tap: ?usize = null;
                for (il0..il0 + model.attention_period) |il| {
                    const ip = model.storedBlock(il);
                    const block = &self.binding.blocks[ip];
                    const c = &self.constants[ip];
                    if (looped_group) {
                        const at = 4 * (ip - model.core_start) * E * 4;
                        try b.depthMix(self.bank, self.loop_queries.slice(at, 4 * E * 4), self.messages, E, gp.entry_bank, 4, count, max_bank * E, 4 * E, eps);
                    }
                    if (commit_draft) inline for (dspark.target_layers[0..tap_count], 0..) |tap, slot| {
                        if (il == tap) {
                            try b.copy(self.prelude_cur, self.cur, count * E);
                            captured_tap = slot;
                        }
                    };
                    const save_state = ip % model.residual_span == 0;
                    try self.attention(il, block, c, closed, looped_group, save_state, count);
                    if (save_state) closed += 1;
                    try self.feedForward(il, block, c, closed, looped_group, count);
                    if (observer) |o| if (o.check) |check| try check(o.context);
                }
                std.debug.assert(closed == gp.exit_closed);

                const is_last_group = g + 1 == paged_gpu.paged_layers;
                if (is_last_group and commit_draft) {
                    try self.headInputs(closed, count);
                }
                if (is_last_group and last_chunk and (logits != null or greedy != null or topk != null)) {
                    if (commit_draft) {
                        // Reuse row `count - 1` from `headInputs` so `self.mixed[0..count*E]`
                        // stays intact for DSpark's commit below.
                        try self.headFromInput(self.mixed.slice((count - 1) * E * 4, E * 4), logits != null, greedy != null, topk, penalties);
                    } else {
                        try self.head(count - 1, closed, logits != null, greedy != null, topk, penalties);
                    }
                }
                try b.commit();
                try finite(self.cur, count);

                // Persist inter-group planes and optional DSpark tap/commits.
                if (gp.save_state0_plane) |p0| {
                    const tmp = self.projected.floats()[0 .. count * E];
                    const states_host = self.states.floats();
                    for (0..count) |r| {
                        @memcpy(tmp[r * E ..][0..E], states_host[r * state_stride ..][0..E]);
                    }
                    try planes[p0].?.writeChunk(offset, tmp);
                }
                if (gp.save_cur_plane) |pc| {
                    try planes[pc].?.writeChunk(offset, self.cur.floats()[0 .. count * E]);
                }
                if (captured_tap) |slot| {
                    try tap_stores[slot].?.writeChunk(offset, self.prelude_cur.floats()[0 .. count * E]);
                }
                if (is_last_group and commit_draft) {
                    const d = &self.spark.?;
                    const h_buf = draft_h_scratch.?;
                    const tmp = self.projected.floats()[0 .. count * E];
                    for (0..tap_count) |slot| {
                        try tap_stores[slot].?.readChunk(offset, tmp);
                        for (0..count) |r| {
                            @memcpy(h_buf[r * dspark.hidden_width + slot * E ..][0..E], tmp[r * E ..][0..E]);
                        }
                    }
                    const head_in = self.mixed.floats()[0 .. count * E];
                    for (0..count) |r| {
                        @memcpy(h_buf[r * dspark.hidden_width + tap_count * E ..][0..E], head_in[r * E ..][0..E]);
                    }
                    // Stream to DSpark in slices of 256 rows (`d.stage` capacity).
                    const target = try self.sparkTarget();
                    var sub_off: usize = 0;
                    while (sub_off < count) {
                        const sub: usize = @min(@as(usize, 256), count - sub_off);
                        const sub_h = h_buf[sub_off * dspark.hidden_width ..][0 .. sub * dspark.hidden_width];
                        for (sub_h) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
                        @memcpy(d.stage.floats()[0..sub_h.len], sub_h);
                        try b.begin();
                        errdefer b.discard();
                        try d.recordCommitRows(target, d.stage, sub, chunk_pos + sub_off, last_chunk and sub_off + sub == count);
                        try b.commit();
                        sub_off += sub;
                    }
                }

                offset += count;
                done_work += count;
                if (observer) |o| if (o.progress) |call| {
                    const approx = @min(tokens.len, (done_work * tokens.len) / total_work);
                    try call(o.context, .{ .phase = .prefill, .position = approx, .target = tokens.len });
                };
            }

            const last_row_list: ?[]const u32 = if (after_blocks > paged_gpu.budget and last_chunk_rows > 0)
                @as([*]const u32, @ptrCast(@alignCast(p.chunk_lists.host)))[(last_chunk_rows - 1) * paged_gpu.budget ..][0..paged_gpu.budget]
            else
                null;
            has_selected[g] = try paged_prefill.finishLayerGroup(p, g, before_blocks, after_blocks, last_row_list, saved_selected[g * paged_gpu.budget ..][0..paged_gpu.budget]);
        }

        try paged_prefill.seedDecodePools(p, after_blocks, &has_selected, saved_selected);
        try self.readout.readOutputs(logits, greedy, topk, penalties != null);
        try self.state.commitChunk(tokens.len);
        if (commit_draft) {
            self.spark.?.markCommitted(self.state.position);
        }
    }

    // --- the DSpark drafter ---------------------------------------------

    /// What the drafter borrows from the plan for one call.
    pub fn sparkTarget(self: *Plan) !dspark_metal.Target {
        return .{
            .backend = self.backend,
            .state = &self.state,
            .state_buffer = self.state_buffer,
            .token_embedding = .{ .buffer = self.w_embed.buffer, .matrix = self.w_embed.matrix },
            .output = .{ .buffer = self.w_output.buffer, .matrix = self.w_output.matrix },
            .logits = self.head_rows,
        };
    }

    /// Greedy drafts from the state after the last committed token: one
    /// block from `token` at the session position and the Markov chain on
    /// the device (`dspark_metal.Draft.propose`).
    pub fn sparkPropose(self: *Plan, token: u32, out: []u32, stop: DraftStop) !usize {
        const d = &(self.spark orelse return error.NoDraftBlock);
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        return d.propose(try self.sparkTarget(), token, out, stop);
    }

    /// Advances the drafter over committed tokens, which end at the session
    /// position; the caller has already recovered the session.
    pub fn sparkCommit(self: *Plan, tokens: []const u32, h_rows: []const f32) !void {
        const d = &(self.spark orelse return error.NoDraftBlock);
        try self.settle();
        if (self.state.status != .ready) return error.SessionNotReady;
        return d.commit(try self.sparkTarget(), tokens, h_rows);
    }

    /// The contract value the engine holds, or null when no drafter is loaded.
    pub fn drafter(self: *Plan) ?@import("../../core/runtime/draft.zig").Drafter {
        if (self.spark == null) return null;
        return .{ .host = self, .hidden = dspark.hidden_width, .max_proposals = dspark.max_proposals, .propose_fn = proposeFn, .commit_fn = commitFn, .reset_fn = resetFn, .carried_fn = carriedFn, .bytes_fn = bytesFn };
    }
    fn proposeFn(host: *anyopaque, token: u32, out: []u32, stop: DraftStop) anyerror!usize {
        const self: *Plan = @ptrCast(@alignCast(host));
        return self.sparkPropose(token, out, stop);
    }
    fn commitFn(host: *anyopaque, tokens: []const u32, h_rows: []const f32) anyerror!void {
        const self: *Plan = @ptrCast(@alignCast(host));
        return self.sparkCommit(tokens, h_rows);
    }
    fn resetFn(host: *anyopaque) void {
        const self: *Plan = @ptrCast(@alignCast(host));
        if (self.spark) |*d| d.reset();
    }
    fn carriedFn(host: *anyopaque) []f32 {
        const self: *Plan = @ptrCast(@alignCast(host));
        return if (self.spark) |*d| d.carriedValues() else &.{};
    }
    fn bytesFn(host: *anyopaque) usize {
        const self: *Plan = @ptrCast(@alignCast(host));
        const d = &(self.spark orelse return 0);
        return d.bytes() + self.capture.len + self.tape.len;
    }

    /// Copies one row of the last `verify`'s logits out of the shared buffer:
    /// the fallback for a row whose readback could not decide.
    pub fn readVerifyRow(self: *Plan, row: usize, out: []f32) !void {
        return self.readout.readVerifyRow(row, out);
    }

    pub fn readLogits(self: *Plan, out: []f32) !void {
        return self.readout.readLogits(out);
    }
};
