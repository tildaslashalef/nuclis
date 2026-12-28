//! CPU execution of Qwen4 35B-A3B (`model.zig`): the numerical reference
//! the Metal plan is compared against. Weights borrow the loaded shard set;
//! this runtime owns its session and workspace. A failed step poisons the
//! session; `truncate` and `rewindTo` refuse, as for every recurrent family.
//!
//! The residual is four streams of the model width (`cpu.hyper`). Sparse
//! attention keeps one raw index key per token and, once a 4-token block
//! completes, the block's pooled key; once a query has more complete blocks
//! than the budget, it scores and selects them (`cpu.sparse`) and attends
//! over the chosen rows and the trailing partial block, otherwise over
//! every causal row, which is the same set.
//! The engram's table rows are gathered on the CPU from shard 2
//! (`cpu.engram`). The forward is
//! docs/models/qwen4.md § Forward pass.
const std = @import("std");
const model = @import("model.zig");
const weights = @import("../../core/runtime/weights.zig");
const session = @import("../../core/runtime/session.zig");
const cpu = @import("../../cpu/root.zig");
const quant_encode = @import("../../core/quant/encode.zig");
const quant_decode = @import("../../core/quant/decode.zig");
const Tensor = @import("../../core/formats/gguf.zig").Tensor;
const paged_mod = @import("paged/root.zig");
const paged_cpu = paged_mod.cpu;
const paged_pool = paged_mod.pool;

const draft_source = @import("../../core/runtime/draft.zig");

pub const Observer = @import("../../core/runtime/observer.zig").Observer;

/// The session layout's index of the engram's state, after the 40 layers.
pub const engram_slot = model.layers;
/// The session layout's index of attention layer `il`'s completed block keys
/// (keys-only, `block_key_share` elements per token), after the engram's state;
/// the prediction block's sits after the trunk's raw-key staging rings.
pub fn indexSlot(il: usize) usize {
    return if (il == model.mtp_block) engram_slot + 1 + 2 * attention_layers else engram_slot + 1 + il / 4;
}
/// The session layout's index of attention layer `il`'s raw index-key staging
/// ring (`raw_ring_rows` F32 rows for the trailing partial block and taped
/// verify batches).
pub fn ringSlot(il: usize) usize {
    return if (il == model.mtp_block) indexSlot(model.mtp_block) + 1 else engram_slot + 1 + attention_layers + il / 4;
}
/// The session layout's index of attention layer `il`'s keys and values:
/// the layer's own, or for the prediction block the last.
pub fn cacheSlot(il: usize) usize {
    return if (il == model.mtp_block) ringSlot(model.mtp_block) + 1 else il;
}
/// Raw index rows kept per QSA layer in its recurrent staging ring: holds the
/// trailing partial block (`<= compress_ratio - 1 = 3`) plus a full taped
/// verify batch (`max_draft_proposals + 1 = 8`) without overwriting prior
/// partial-block slots (`3 + 8 = 11 <= 16`, and `16 % compress_ratio == 0` so
/// every completed block's 4 rows sit contiguously in the ring).
pub const raw_ring_rows = 16;
/// Maximum trailing raw rows written per forward (`max_draft_proposals + 1`):
/// preserves the prior partial block during taped verify while always covering
/// the trailing partial block (`< compress_ratio`) after any prefill chunk.
pub const raw_ring_keep = model.max_draft_proposals + 1;
/// Storage precision for completed sparse block keys given the KV precision:
/// `.f32` and `.f16` keep F32 block keys (exact default-gate parity at 64K
/// while still dropping completed raw keys), and `.fp8_e4m3` stores FP8 E4M3FN.
pub fn indexPrecision(kv: session.Precision) session.Precision {
    return switch (kv) {
        .f32 => .f32,
        .f16 => .f32,
        .fp8_e4m3 => .fp8_e4m3,
        .q8_0 => .f32,
    };
}
/// Rows a sparse attention reads at most: the budget's blocks and a
/// partial trailing block.
pub const max_selected_rows = model.top_k + model.compress_ratio - 1;
const attention_layers = model.layers / 4;
const attention_scale = 1.0 / @sqrt(@as(f32, model.head_size));
/// Engram conv history: `history_rows` rows of every residual channel.
pub const engram_history = cpu.engram.history_rows * model.residual;

/// Floats of a block key each of its rows holds in its index region's
/// value slot: block b's key is the value slots of rows `b · ratio ..`,
/// written by the forward that writes the block's last row and read only
/// by rows past it, so rewinds and snapshots carry it as plain rows.
pub const block_key_share = model.indexer_head_size / model.compress_ratio;
comptime {
    std.debug.assert(model.indexer_head_size % model.compress_ratio == 0);
    std.debug.assert(raw_ring_rows % model.compress_ratio == 0);
    std.debug.assert(raw_ring_rows >= (model.compress_ratio - 1) + raw_ring_keep);
}

/// The session layouts: one per text layer (DeltaNet state or an F32 KV
/// cache), the engram's conv history with its two prior token ids in the
/// matrix slot, each attention layer's keys-only completed block keys
/// (`block_key_share` elements per token), then each attention layer's fixed
/// `raw_ring_rows` raw-key staging ring; no region is windowed.
pub fn layouts() [model.layers + 1 + 2 * attention_layers]session.Layout {
    var out: [model.layers + 1 + 2 * attention_layers]session.Layout = undefined;
    for (out[0..model.layers], 0..) |*layout, il| layout.* = if (model.isAttention(il))
        kv_layout
    else
        .{ .recurrent = .{ .history = (model.ssm_conv - 1) * model.qkv_width, .matrix = model.ssm_value_heads * model.ssm_state * model.ssm_state } };
    out[engram_slot] = .{ .recurrent = .{ .history = engram_history, .matrix = 2 } };
    for (out[engram_slot + 1 ..][0..attention_layers]) |*layout| layout.* = index_layout;
    for (out[engram_slot + 1 + attention_layers ..]) |*layout| layout.* = ring_layout;
    return out;
}
const kv_layout: session.Layout = .{ .attention = .{ .key_row = model.kv_width, .value_row = model.kv_width } };
const index_layout: session.Layout = .{ .attention = .{ .key_row = block_key_share, .value_row = 0 } };
const ring_layout: session.Layout = .{ .recurrent = .{ .history = raw_ring_rows * model.indexer_head_size, .matrix = 1 } };

/// `layouts` with the prediction block's index keys, raw staging ring, and KV
/// cache after them.
pub fn draftLayouts() [model.layers + 1 + 2 * attention_layers + 3]session.Layout {
    return layouts() ++ [3]session.Layout{ index_layout, ring_layout, kv_layout };
}
comptime {
    std.debug.assert(indexSlot(model.mtp_block) == model.layers + 1 + 2 * attention_layers);
    std.debug.assert(ringSlot(model.mtp_block) == indexSlot(model.mtp_block) + 1);
    std.debug.assert(cacheSlot(model.mtp_block) == ringSlot(model.mtp_block) + 1);
}

/// The engram's prior ids as stored: `id + 1`, 0 for none, so a zeroed
/// session means an empty segment.
pub fn loadHistory(slot: []const f32) cpu.engram.History {
    var out: cpu.engram.History = undefined;
    for (&out, slot[0..2]) |*id, raw| {
        const bits: u32 = @bitCast(raw);
        id.* = if (bits == 0) null else bits - 1;
    }
    return out;
}
pub fn storeHistory(slot: []f32, history: cpu.engram.History) void {
    for (slot[0..2], history) |*raw, id| raw.* = @bitCast(if (id) |t| t + 1 else 0);
}

/// Rotates the first `rope_dimensions` of `head` at a rotary triple: the
/// plain rotation when the three axes agree (a text row), else the
/// sectioned three-axis one.
pub fn ropeAt(head: []f32, triple: [3]usize) !void {
    if (triple[0] == triple[1] and triple[1] == triple[2]) {
        try cpu.rope.apply(head, head, .{ .dimensions = model.rope_dimensions, .base = model.rope_base, .position = @intCast(triple[0]) });
    } else {
        try cpu.rope.applyMultiAxis(head, head, .{ .dimensions = model.rope_dimensions, .base = model.rope_base, .position = 0 }, .{ @intCast(triple[0]), @intCast(triple[1]), @intCast(triple[2]) }, model.rope_sections);
    }
}

/// Small F32 weights decoded once at init.
/// The prediction block's weights beside its layer's, and its rows.
const Draft = struct {
    enorm: []f32,
    hnorm: []f32,
    head_norm: []f32,
    /// One stream's `eh_proj` input: the normed embedding, then the
    /// stream's normed trunk residual.
    pair: []f32,
    /// What the next draft of a chain pairs with: the trunk residual plus
    /// every block residual since it.
    chain: []f32,
    logits: []f32,
};

const LayerConstants = struct {
    attention_hc_norm: []f32,
    ffn_hc_norm: []f32,
    router: []f32,
    shared_router: []f32,
    mixer: union(enum) {
        delta_net: struct { conv: []f32, a: []f32, dt_bias: []f32, norm: []f32 },
        sparse_attention: struct { query_norm: []f32, key_norm: []f32, index_query_norm: []f32, index_key_norm: []f32 },
    },
};

pub const Runtime = struct {
    io: std.Io,
    storage: std.heap.ArenaAllocator,
    state: session.Session,
    view: weights.View,
    binding: model.Binding,
    constants: []LayerConstants,
    output_hc_norm: []f32,
    engram: struct { norm_key: []f32, norm_query: []f32, norm_conv: []f32, conv: []f32 },
    /// The four-stream residual.
    streams: []f32,
    /// A layer's input row and its output row.
    input: []f32,
    output: []f32,
    /// The last row's hidden after the output head's read: the input to
    /// `output.weight`.
    h: []f32,
    alpha: []f32,
    hyper_scratch: []f32,
    engram_rows: []f32,
    engram_scratch: []f32,
    row: []f32,
    qkv_gate: []f32,
    convolved: []f32,
    beta_alpha: []f32,
    mixed_out: []f32,
    qg: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    router_logits: []f32,
    indices: []u32,
    route_weights: []f32,
    gate: []f32,
    up: []f32,
    accumulator: []f64,
    attention_scratch: []f64,
    /// The last sparse attention's index queries (`indexer_heads` rows),
    /// scores (its complete blocks), and chosen blocks (`selected` of them,
    /// ascending); module checks read them.
    index_query: []f32,
    block_scores: []f32,
    block_order: []u32,
    blocks: []u32,
    selected: usize,
    /// The precision a GPU cache would store the attention keys and values
    /// at: each row is rounded to it before it is stored, so the CPU
    /// measures what that cache costs (`roundRow`). The index keys stay F32.
    cache_rounding: session.Precision = .f32,
    gathered_keys: []f32,
    gathered_values: []f32,
    delta_scratch: []f64,
    draft: ?Draft,
    /// The block's hidden after its head's read, and the trunk residual of
    /// the last committed token, the first proposal's input; empty without
    /// a draft.
    draft_h: []f32,
    draft_pending_h: []f32,
    /// Isolated paged KV state when `kv_paging.mode != .off`; null on default runs.
    paged: ?*paged_cpu.State = null,

    /// `checkpoint` sizes the session's rewind region; `draft` adds the
    /// prediction block with its own caches.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, checkpoint: bool, draft: bool) !Runtime {
        return initImpl(gpa, io, view, binding, capacity, .f32, checkpoint, draft, .{}, null, null);
    }

    /// `init` with opt-in paged KV cache (`kv_paging.mode != .off`).
    pub fn initPaged(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Runtime {
        if (!kv_paging.isEnabled()) return init(gpa, io, view, binding, capacity, checkpoint, draft);
        return initImpl(gpa, io, view, binding, capacity, kv, checkpoint, draft, kv_paging, override_slots, cache_dir);
    }

    fn initImpl(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Runtime {
        if (draft and binding.draft == null) return error.NoDraftBlock;
        var all = draftLayouts();
        if (kv_paging.isEnabled()) {
            for (0..model.layers) |il| if (model.isAttention(il)) {
                all[il] = .{ .recurrent = .{ .history = 1, .matrix = 1 } };
            };
        }
        var state = try session.Session.init(gpa, all[0..if (draft) all.len else indexSlot(model.mtp_block)], capacity, checkpoint);
        errdefer state.deinit();
        const paged_state: ?*paged_cpu.State = if (kv_paging.isEnabled())
            try paged_cpu.State.init(gpa, io, kv_paging, capacity, kv, override_slots, cache_dir)
        else
            null;
        errdefer if (paged_state) |p| p.deinit();
        var storage: std.heap.ArenaAllocator = .init(gpa);
        errdefer storage.deinit();
        const a = storage.allocator();
        var r: Runtime = undefined;
        r.streams = try a.alloc(f32, model.residual);
        inline for (.{ "input", "output", "h" }) |field| @field(r, field) = try a.alloc(f32, model.hidden);
        r.alpha = try a.alloc(f32, model.streams);
        r.hyper_scratch = try a.alloc(f32, 2 * model.residual + model.hc_rank + model.streams + cpu.matvecScratch(model.residual));
        r.engram_rows = try a.alloc(f32, model.engram_input);
        r.engram_scratch = try a.alloc(f32, 4 * model.residual + model.hidden + cpu.matvecScratch(model.engram_input));
        r.row = try a.alloc(f32, cpu.matvecScratch(@max(model.query_width, model.ssm_inner)));
        r.qkv_gate = try a.alloc(f32, model.qkv_gate_width);
        r.convolved = try a.alloc(f32, model.qkv_width);
        r.beta_alpha = try a.alloc(f32, 2 * model.ssm_value_heads);
        r.mixed_out = try a.alloc(f32, @max(model.query_width, model.ssm_inner));
        r.qg = try a.alloc(f32, 2 * model.query_width);
        r.q = try a.alloc(f32, model.query_width);
        r.k = try a.alloc(f32, model.kv_width);
        r.v = try a.alloc(f32, model.kv_width);
        r.router_logits = try a.alloc(f32, model.experts);
        r.indices = try a.alloc(u32, model.experts_used);
        r.route_weights = try a.alloc(f32, model.experts_used);
        r.gate = try a.alloc(f32, model.expert_feed_forward);
        r.up = try a.alloc(f32, model.expert_feed_forward);
        r.accumulator = try a.alloc(f64, model.hidden);
        r.attention_scratch = try a.alloc(f64, @min(capacity, max_selected_rows));
        const max_blocks = capacity / model.compress_ratio;
        r.index_query = try a.alloc(f32, model.indexer_heads * model.indexer_head_size);
        r.block_scores = try a.alloc(f32, max_blocks);
        r.block_order = try a.alloc(u32, max_blocks);
        r.blocks = try a.alloc(u32, model.top_k / model.compress_ratio);
        r.selected = 0;
        r.cache_rounding = if (paged_state != null) kv else .f32;
        r.paged = paged_state;
        // Gathered rows exist when a context can outgrow the budget or when paged.
        const gathered: usize = if (capacity > max_selected_rows or paged_state != null) max_selected_rows * model.kv_width else 0;
        r.gathered_keys = try a.alloc(f32, gathered);
        r.gathered_values = try a.alloc(f32, gathered);
        r.delta_scratch = try a.alloc(f64, model.ssm_state * (model.ssm_state + 1));
        r.output_hc_norm = try view.vector(a, binding.output_hc.norm);
        r.engram = .{
            .norm_key = try view.vector(a, binding.engram.norm_key),
            .norm_query = try view.vector(a, binding.engram.norm_query),
            .norm_conv = try view.vector(a, binding.engram.norm_conv),
            .conv = try a.alloc(f32, cpu.engram.conv_taps * model.residual),
        };
        // `[channel][tap]` in either stored encoding: a row per channel.
        for (0..model.residual) |ch| try view.row(binding.engram.conv, ch, r.engram.conv[ch * cpu.engram.conv_taps ..][0..cpu.engram.conv_taps]);
        r.draft = null;
        r.draft_h = &.{};
        r.draft_pending_h = &.{};
        if (draft) {
            const block = binding.draft.?;
            r.draft = .{
                .enorm = try view.vector(a, block.enorm),
                .hnorm = try view.vector(a, block.hnorm),
                .head_norm = try view.vector(a, block.head.norm),
                .pair = try a.alloc(f32, 2 * model.hidden),
                .chain = try a.alloc(f32, model.residual),
                .logits = try a.alloc(f32, model.vocabulary),
            };
            r.draft_h = try a.alloc(f32, model.hidden);
            r.draft_pending_h = try a.alloc(f32, model.residual);
            @memset(r.draft_pending_h, 0);
        }
        // The prediction block's constants sit at `mtp_block`.
        r.constants = try a.alloc(LayerConstants, if (draft) model.blocks else model.layers);
        for (r.constants, 0..) |*c, il| {
            const layer = binding.layerAt(il).*;
            c.* = .{
                .attention_hc_norm = try view.vector(a, layer.attention_hc.norm),
                .ffn_hc_norm = try view.vector(a, layer.ffn_hc.norm),
                .router = try view.vector(a, layer.experts.router),
                .shared_router = try view.vector(a, layer.experts.shared_router),
                .mixer = switch (layer.mixer) {
                    .delta_net => |d| .{ .delta_net = .{ .conv = try view.vector(a, d.conv), .a = try view.vector(a, d.a), .dt_bias = try view.vector(a, d.dt_bias), .norm = try view.vector(a, d.norm) } },
                    .sparse_attention => |s| .{ .sparse_attention = .{
                        .query_norm = try view.vector(a, s.query_norm),
                        .key_norm = try view.vector(a, s.key_norm),
                        .index_query_norm = try view.vector(a, s.indexer.query_norm),
                        .index_key_norm = try view.vector(a, s.indexer.key_norm),
                    } },
                },
            };
        }
        r.storage = storage;
        r.state = state;
        r.view = view;
        r.io = io;
        r.binding = binding;
        return r;
    }
    pub fn deinit(self: *Runtime) void {
        if (self.paged) |p| p.deinit();
        self.state.deinit();
        self.storage.deinit();
        self.* = undefined;
    }
    pub fn reset(self: *Runtime) void {
        if (self.paged) |p| p.reset();
        self.state.reset();
        @memset(self.draft_pending_h, 0);
    }
    pub fn checkpointPaged(self: *Runtime) void {
        if (self.paged) |p| p.checkpoint();
    }
    pub fn rewindPaged(self: *Runtime, position: usize) void {
        if (self.paged) |p| p.rewind(position);
    }
    pub fn pagedBytes(self: *const Runtime) u64 {
        const p = self.paged orelse return 0;
        return @as(u64, paged_cpu.paged_layers) * (@as(u64, p.slot_count) * p.page_bytes + p.page_bytes);
    }
    pub fn pagedStats(self: *const Runtime) ?paged_pool.Stats {
        const p = self.paged orelse return null;
        return p.totalStats();
    }
    pub fn indexOverlayDigest(self: *const Runtime) ?[32]u8 {
        const p = self.paged orelse return null;
        return p.overlayDigest();
    }

    fn matrix(self: *Runtime, tensor: *const Tensor) !cpu.Matrix {
        return self.view.matrix(tensor);
    }
    fn mm(self: *Runtime, tensor: *const Tensor, input: []const f32, output: []f32) !void {
        try cpu.matvec(self.io, try self.matrix(tensor), input, output, self.row);
    }
    fn norm(input: []const f32, output: []f32, weight: []const f32) !void {
        if (weight.len != output.len) return error.InvalidShape;
        try cpu.rmsNorm(input, output, model.rms_epsilon);
        for (output, weight) |*x, w| x.* *= w;
    }
    fn hyperWeights(self: *Runtime, hc: model.Hyper, norm_weight: []const f32) !cpu.hyper.Weights {
        return .{ .norm = norm_weight, .down = try self.matrix(hc.down), .up = try self.matrix(hc.up), .streams = model.streams, .rank = model.hc_rank };
    }

    /// Prefills a prompt with image spans, token by token: each span is
    /// registered in the session so its rows carry three-axis rotary
    /// positions, and its rows take the projector's feature rows
    /// (`features`, `Σ span.count × hidden`) in place of token embeddings.
    /// The engram hashes the placeholder ids as it does text. `logits`,
    /// when given, receives the last row's.
    pub fn prefillVision(self: *Runtime, tokens: []const u32, spans: []const model.VisionSpan, features: []const f32, logits: ?[]f32, observer: ?Observer) !void {
        if (tokens.len == 0 or features.len != try model.spanFloats(tokens.len, spans)) return error.InvalidShape;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        try model.addSpans(&self.state, spans);
        for (tokens, 0..) |token, i|
            try self.stepRow(token, model.featureRow(spans, features, i), if (i + 1 == tokens.len) logits else null, observer);
    }

    /// One token. `logits`, when given, must hold the vocabulary. A
    /// successful step commits one row.
    pub fn step(self: *Runtime, token: u32, logits: ?[]f32, observer: ?Observer) !void {
        return self.stepRow(token, null, logits, observer);
    }

    /// `step`, with the row's embedding replaced by `features` when given.
    fn stepRow(self: *Runtime, token: u32, features: ?[]const f32, logits: ?[]f32, observer: ?Observer) !void {
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        try self.state.begin();
        errdefer self.state.fail();
        if (features) |row| @memcpy(self.input, row) else try self.view.row(self.binding.token_embedding, token, self.input);
        for (0..model.streams) |c| @memcpy(self.streams[c * model.hidden ..][0..model.hidden], self.input);
        const position = self.state.position;
        for (0..model.layers) |il| {
            if (self.paged) |p| {
                if (il % 4 == 0) try self.pagedPrefetch(p, il + 3, position);
            }
            if (il == model.engram_layer) try self.engramBlock(token);
            try self.layerForward(il, position);
            for (self.streams) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
            if (observer) |o| {
                if (o.check) |check| try check(o.context);
                if (o.layer) |report| try report(o.context, il, self.streams);
            }
        }
        const head: cpu.hyper.Weights = .{ .norm = self.output_hc_norm, .down = try self.matrix(self.binding.output_hc.down), .up = try self.matrix(self.binding.output_hc.up), .streams = model.streams, .rank = model.hc_rank };
        try cpu.hyper.read(self.io, head, self.streams, model.rms_epsilon, self.h, null, self.hyper_scratch);
        if (logits) |out| {
            try self.mm(self.binding.output, self.h, out);
            for (out) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        }
        try self.state.commit();
    }

    /// Layer `il` over the streams at row `position`: the mixer and the
    /// experts, each between a hyper-connection read and write.
    fn layerForward(self: *Runtime, il: usize, position: usize) !void {
        const layer = self.binding.layerAt(il);
        const constants = self.constants[il];
        try cpu.hyper.read(self.io, try self.hyperWeights(layer.attention_hc, constants.attention_hc_norm), self.streams, model.rms_epsilon, self.input, self.alpha, self.hyper_scratch);
        switch (layer.mixer) {
            .delta_net => |d| try self.deltaNet(d, constants.mixer.delta_net, il),
            .sparse_attention => try self.sparseAttention(il, position),
        }
        try cpu.hyper.write(self.streams, self.output, self.alpha);
        try cpu.hyper.read(self.io, try self.hyperWeights(layer.ffn_hc, constants.ffn_hc_norm), self.streams, model.rms_epsilon, self.input, self.alpha, self.hyper_scratch);
        try self.mixture(layer.experts, constants);
        try cpu.hyper.write(self.streams, self.output, self.alpha);
    }

    /// Block 1's engram over the streams: hash `token` with the segment's
    /// prior ids, gather the 16 rows from shard 2, gate and convolve.
    fn engramBlock(self: *Runtime, token: u32) !void {
        const slot = self.state.layers[engram_slot].recurrent;
        const history = loadHistory(slot.matrix);
        const row_ids = cpu.engram.rows(self.binding.hash, token, history);
        try cpu.engram.gather(try self.matrix(self.binding.engram_table), row_ids, self.engram_rows);
        const e = self.binding.engram;
        const b: cpu.engram.Block = .{ .key = try self.matrix(e.key), .value = try self.matrix(e.value), .norm_key = self.engram.norm_key, .norm_query = self.engram.norm_query, .norm_conv = self.engram.norm_conv, .conv = self.engram.conv, .streams = model.streams };
        try cpu.engram.block(self.io, b, self.engram_rows, self.streams, slot.history, model.rms_epsilon, self.engram_scratch, .{});
        storeHistory(slot.matrix, cpu.engram.advance(self.binding.hash, history, token));
    }

    /// Gated DeltaNet over `self.input` into `self.output`. The fused
    /// projection is `[q | k | v | z]`; value heads are in the file's tiled
    /// order, so value head h reads key group h mod `ssm_groups`.
    fn deltaNet(self: *Runtime, d: model.DeltaNet, c: anytype, il: usize) !void {
        const heads = model.ssm_value_heads;
        const width = model.ssm_state;
        try self.mm(d.qkv_gate, self.input, self.qkv_gate);
        try self.mm(d.beta_alpha, self.input, self.beta_alpha);
        const state = self.state.layers[il].recurrent;
        try cpu.recurrent.convolution(self.qkv_gate[0..model.qkv_width], c.conv, state.history, self.convolved, model.ssm_conv);
        for (self.convolved) |*x| x.* = cpu.silu(x.*);
        for (0..2 * model.ssm_groups) |h| {
            const row = self.convolved[h * width ..][0..width];
            try cpu.l2Norm(row, row, 1e-6);
        }
        const beta = self.beta_alpha[0..heads];
        const alpha = self.beta_alpha[heads..][0..heads];
        for (alpha, beta, c.a, c.dt_bias) |*al, *be, a, bias| {
            al.* = a * cpu.softplus(al.* + bias);
            be.* = cpu.sigmoid(be.*);
        }
        const mixed = self.mixed_out[0 .. heads * width];
        const keys = model.ssm_groups * width;
        for (0..heads) |h| {
            const kh = h % model.ssm_groups;
            const s = state.matrix[h * width * width ..][0 .. width * width];
            try cpu.recurrent.delta(.{
                .query = self.convolved[kh * width ..][0..width],
                .key = self.convolved[keys + kh * width ..][0..width],
                .value = self.convolved[2 * keys + h * width ..][0..width],
                .log_decay = alpha[h],
                .beta = beta[h],
                .scale = 1.0 / @sqrt(@as(f32, width)),
            }, s, s, mixed[h * width ..][0..width], self.delta_scratch);
        }
        const z = self.qkv_gate[model.qkv_width..][0..model.ssm_inner];
        for (0..heads) |h| {
            const out = mixed[h * width ..][0..width];
            try norm(out, out, c.norm);
            for (out, z[h * width ..][0..width]) |*x, g| x.* *= cpu.sigmoid(g);
        }
        try self.mm(d.output, mixed, self.output);
    }

    /// Rotates one head at row `position`: the plain rotation for a text row,
    /// the three-axis one inside an image span.
    fn ropeHead(self: *Runtime, head: []f32, position: usize) !void {
        try ropeAt(head, self.state.ropeTriple(position));
    }

    /// Layer `il`'s sparse attention at row `position` over `self.input`,
    /// into `self.output`: stores the row's K, V, and raw index key, and its
    /// block's key when the row completes it, then attends over every causal
    /// row while the complete blocks fit the budget, else over the selected
    /// blocks and the trailing partial one.
    pub fn sparseAttention(self: *Runtime, il: usize, position: usize) !void {
        if (self.paged) |p| if (il != model.mtp_block) return self.sparseAttentionPaged(p, il, position);
        const s = self.binding.layerAt(il).mixer.sparse_attention;
        const c = self.constants[il].mixer.sparse_attention;
        const hs = model.head_size;
        try self.mm(s.query_gate, self.input, self.qg);
        try self.mm(s.key, self.input, self.k);
        try self.mm(s.value, self.input, self.v);
        for (0..model.heads) |h| {
            const q = self.q[h * hs ..][0..hs];
            try norm(self.qg[h * 2 * hs ..][0..hs], q, c.query_norm);
            try self.ropeHead(q, position);
        }
        for (0..model.kv_heads) |h| {
            const k = self.k[h * hs ..][0..hs];
            try norm(k, k, c.key_norm);
            try self.ropeHead(k, position);
        }
        const cache = self.state.layers[cacheSlot(il)].attention;
        try roundRow(self.cache_rounding, self.k);
        try roundRow(self.cache_rounding, self.v);
        @memcpy(cache.keys.floats(position, 1), self.k);
        @memcpy(cache.values.floats(position, 1), self.v);
        const index = self.state.layers[indexSlot(il)].attention;
        const ring = self.state.layers[ringSlot(il)].recurrent.history;
        const iw = model.indexer_head_size;
        try self.mm(s.indexer.key, self.input, ring[(position % raw_ring_rows) * iw ..][0..iw]);
        const complete = (position + 1) / model.compress_ratio;
        if ((position + 1) % model.compress_ratio == 0) {
            const first = position + 1 - model.compress_ratio;
            const ring_first = first % raw_ring_rows;
            const out_key = index.keys.floats(first, model.compress_ratio);
            try self.blockKeyFromRaw(il, ring[ring_first * iw ..][0 .. model.compress_ratio * iw], self.state.ropeTriple(first), out_key);
            try roundBlockKey(indexPrecision(self.cache_rounding), out_key);
        }
        var rows = position + 1;
        var keys = cache.keys.floats(0, rows);
        var values = cache.values.floats(0, rows);
        self.selected = 0;
        if (complete > self.blocks.len) {
            try self.selectBlocks(il, position, complete);
            rows = try self.gatherSelected(cache, position, complete);
            keys = self.gathered_keys[0 .. rows * model.kv_width];
            values = self.gathered_values[0 .. rows * model.kv_width];
        }
        const attended = self.mixed_out[0..model.query_width];
        try cpu.attention.apply(.{ .query_heads = model.heads, .kv_heads = model.kv_heads, .key_width = hs, .value_width = hs, .tokens = rows, .visible_tokens = rows, .scale = attention_scale, .queries = self.q, .keys = keys, .values = values }, attended, self.attention_scratch);
        for (0..model.heads) |h| for (0..hs) |i| {
            attended[h * hs + i] *= cpu.sigmoid(self.qg[h * 2 * hs + hs + i]);
        };
        try self.mm(s.output, attended, self.output);
    }

    /// L-3 early prefetch for QSA layer `target_il` (`target_il % 4 == 3`)
    /// when paged KV is active.
    fn pagedPrefetch(self: *Runtime, p: *paged_cpu.State, target_il: usize, position: usize) !void {
        const existing_complete = position / model.compress_ratio;
        if (existing_complete <= self.blocks.len) return;
        const qsa_idx = target_il / 4;
        const target_layer = self.binding.layerAt(target_il);
        const target_constants = self.constants[target_il];
        const s = target_layer.mixer.sparse_attention;
        const c = target_constants.mixer.sparse_attention;
        try cpu.hyper.read(self.io, try self.hyperWeights(target_layer.attention_hc, target_constants.attention_hc_norm), self.streams, model.rms_epsilon, p.early_input, p.early_alpha, self.hyper_scratch);
        const width = model.indexer_head_size;
        const q_mat = p.overlayMatrix(qsa_idx) orelse try self.matrix(s.indexer.query);
        try cpu.matvec(self.io, q_mat, p.early_input, self.index_query, self.row);
        const triple = self.state.ropeTriple(position);
        for (0..model.indexer_heads) |h| {
            const q = self.index_query[h * width ..][0..width];
            try norm(q, q, c.index_query_norm);
            try ropeAt(q, triple);
        }
        const block_keys = self.storedBlockKeys(target_il, existing_complete);
        try p.prefetchLayer(qsa_idx, existing_complete, block_keys, self.index_query);
    }

    /// Isolated paged sparse attention at QSA layer `il` (`self.paged != null`).
    fn sparseAttentionPaged(self: *Runtime, p: *paged_cpu.State, il: usize, position: usize) !void {
        const qsa_idx = il / 4;
        const s = self.binding.layerAt(il).mixer.sparse_attention;
        const c = self.constants[il].mixer.sparse_attention;
        const hs = model.head_size;
        try self.mm(s.query_gate, self.input, self.qg);
        try self.mm(s.key, self.input, self.k);
        try self.mm(s.value, self.input, self.v);
        for (0..model.heads) |h| {
            const q = self.q[h * hs ..][0..hs];
            try norm(self.qg[h * 2 * hs ..][0..hs], q, c.query_norm);
            try self.ropeHead(q, position);
        }
        for (0..model.kv_heads) |h| {
            const k = self.k[h * hs ..][0..hs];
            try norm(k, k, c.key_norm);
            try self.ropeHead(k, position);
        }
        const had_prefetch = (position / model.compress_ratio) > self.blocks.len;
        try p.writeToken(qsa_idx, position, self.k, self.v, had_prefetch);

        const index = self.state.layers[indexSlot(il)].attention;
        const ring = self.state.layers[ringSlot(il)].recurrent.history;
        const iw = model.indexer_head_size;
        try self.mm(s.indexer.key, self.input, ring[(position % raw_ring_rows) * iw ..][0..iw]);
        const complete = (position + 1) / model.compress_ratio;
        if ((position + 1) % model.compress_ratio == 0) {
            const first = position + 1 - model.compress_ratio;
            const ring_first = first % raw_ring_rows;
            const out_key = index.keys.floats(first, model.compress_ratio);
            try self.blockKeyFromRaw(il, ring[ring_first * iw ..][0 .. model.compress_ratio * iw], self.state.ropeTriple(first), out_key);
            try roundBlockKey(indexPrecision(p.precision), out_key);
        }

        self.selected = 0;
        if (complete > self.blocks.len) {
            try self.indexQuery(il, self.state.ropeTriple(position));
            const block_keys = self.storedBlockKeys(il, complete);
            self.selected = try p.reselectResident(
                qsa_idx,
                complete,
                block_keys,
                self.index_query,
                self.block_scores,
                self.block_order,
                self.blocks,
            );
        }
        const rows = try p.gatherAttentionRows(
            qsa_idx,
            position,
            complete,
            self.blocks[0..self.selected],
            self.gathered_keys,
            self.gathered_values,
        );
        const attended = self.mixed_out[0..model.query_width];
        try cpu.attention.apply(.{
            .query_heads = model.heads,
            .kv_heads = model.kv_heads,
            .key_width = hs,
            .value_width = hs,
            .tokens = rows,
            .visible_tokens = rows,
            .scale = attention_scale,
            .queries = self.q,
            .keys = self.gathered_keys[0 .. rows * model.kv_width],
            .values = self.gathered_values[0 .. rows * model.kv_width],
        }, attended, self.attention_scratch);
        for (0..model.heads) |h| for (0..hs) |i| {
            attended[h * hs + i] *= cpu.sigmoid(self.qg[h * 2 * hs + hs + i]);
        };
        try self.mm(s.output, attended, self.output);
    }

    /// Rounds a K or V row as a cache of `precision` stores it: F16 to
    /// nearest, Q8_0 through `quant_encode.q8_0Row` and back, FP8 E4M3FN
    /// through `quant_encode.fp8E4m3Encode` and back.
    fn roundRow(precision: session.Precision, values: []f32) !void {
        switch (precision) {
            .f32 => {},
            .f16 => for (values) |*x| {
                x.* = @as(f16, @floatCast(x.*));
            },
            .q8_0 => {
                var bytes: [model.kv_width / quant_encode.q8_0_block * quant_encode.q8_0_block_bytes]u8 = undefined;
                try quant_encode.q8_0Row(values, &bytes);
                try quant_decode.row(8, &bytes, values);
            },
            .fp8_e4m3 => for (values) |*x| {
                x.* = quant_decode.fp8E4m3Decode(quant_encode.fp8E4m3Encode(x.*));
            },
        }
    }

    fn roundBlockKey(precision: session.Precision, values: []f32) !void {
        switch (precision) {
            .f32, .q8_0 => {},
            .f16 => for (values) |*x| {
                x.* = @as(f16, @floatCast(x.*));
            },
            .fp8_e4m3 => for (values) |*x| {
                x.* = quant_decode.fp8E4m3Decode(quant_encode.fp8E4m3Encode(x.*));
            },
        }
    }

    /// Scores the `complete` blocks before row `position`, their stored
    /// keys, with the indexer's query and keeps the budget's best in
    /// `self.blocks`.
    fn selectBlocks(self: *Runtime, il: usize, position: usize, complete: usize) !void {
        try self.indexQuery(il, self.state.ropeTriple(position));
        const block_keys = self.storedBlockKeys(il, complete);
        const block_scores = self.block_scores[0..complete];
        try cpu.sparse.scores(self.index_query, model.indexer_heads, block_keys, block_scores);
        self.selected = try cpu.sparse.select(block_scores, self.blocks.len, self.blocks, self.block_order[0..complete]);
    }

    /// The `complete` finished block keys stored for layer `il` (`complete *
    /// indexer_head_size` floats).
    pub fn storedBlockKeys(self: *Runtime, il: usize, complete: usize) []f32 {
        return self.state.layers[indexSlot(il)].attention.keys.floats(0, complete * model.compress_ratio);
    }

    /// Layer `il`'s index query heads for `self.input` at rotary `triple`,
    /// into `self.index_query`.
    pub fn indexQuery(self: *Runtime, il: usize, triple: [3]usize) !void {
        const width = model.indexer_head_size;
        const s = self.binding.layerAt(il).mixer.sparse_attention;
        const c = self.constants[il].mixer.sparse_attention;
        const q_mat = if (il != model.mtp_block)
            (if (self.paged) |p| p.overlayMatrix(il / 4) else null) orelse try self.matrix(s.indexer.query)
        else
            try self.matrix(s.indexer.query);
        try cpu.matvec(self.io, q_mat, self.input, self.index_query, self.row);
        for (0..model.indexer_heads) |h| {
            const q = self.index_query[h * width ..][0..width];
            try norm(q, q, c.index_query_norm);
            try ropeAt(q, triple);
        }
    }

    /// Layer `il`'s block key from `compress_ratio` raw key rows: their mean,
    /// normalized, rotated at `triple` (the block's first row's).
    pub fn blockKeyFromRaw(self: *Runtime, il: usize, raw_rows: []const f32, triple: [3]usize, out: []f32) !void {
        const c = self.constants[il].mixer.sparse_attention;
        try cpu.sparse.pool(raw_rows, model.compress_ratio, out);
        try norm(out, out, c.index_key_norm);
        try ropeAt(out, triple);
    }

    /// Projects `self.input` through layer `il`'s raw index key matrix into `out`.
    pub fn rawIndexKey(self: *Runtime, il: usize, out: []f32) !void {
        const s = self.binding.layerAt(il).mixer.sparse_attention;
        try self.mm(s.indexer.key, self.input, out);
    }

    /// Copies the selected blocks' K and V rows, then the partial block
    /// ending at `position`, into the gathered buffers in ascending row
    /// order; returns the row count.
    fn gatherSelected(self: *Runtime, cache: anytype, position: usize, complete: usize) !usize {
        const w = model.kv_width;
        const ratio = model.compress_ratio;
        var rows: usize = 0;
        for (self.blocks[0..self.selected]) |b| {
            @memcpy(self.gathered_keys[rows * w ..][0 .. ratio * w], cache.keys.floats(b * ratio, ratio));
            @memcpy(self.gathered_values[rows * w ..][0 .. ratio * w], cache.values.floats(b * ratio, ratio));
            rows += ratio;
        }
        const tail = position + 1 - complete * ratio;
        if (tail > 0) {
            @memcpy(self.gathered_keys[rows * w ..][0 .. tail * w], cache.keys.floats(complete * ratio, tail));
            @memcpy(self.gathered_values[rows * w ..][0 .. tail * w], cache.values.floats(complete * ratio, tail));
            rows += tail;
        }
        return rows;
    }

    /// The routed experts (the top `experts_used`, renormalized softmax) and the
    /// shared expert scaled by its sigmoid gate, over `self.input`.
    fn mixture(self: *Runtime, e: model.Experts, c: LayerConstants) !void {
        const router: cpu.Matrix = .{ .encoding = 0, .rows = model.experts, .columns = model.hidden, .bytes = std.mem.sliceAsBytes(c.router), .lora = (try self.view.matrix(e.router)).lora };
        try cpu.matvec(self.io, router, self.input, self.router_logits, self.row);
        try cpu.experts.route(self.router_logits, self.indices, self.route_weights);
        const gate = try self.view.expertMatrix(e.gate);
        const up = try self.view.expertMatrix(e.up);
        const down = try self.view.expertMatrix(e.down);
        @memset(self.accumulator, 0);
        for (self.indices, self.route_weights) |expert, w| {
            try cpu.matvec(self.io, try gate.expert(expert), self.input, self.gate, self.row);
            try cpu.matvec(self.io, try up.expert(expert), self.input, self.up, self.row);
            for (self.gate, self.up) |*g, u| g.* = cpu.silu(g.*) * u;
            try cpu.matvec(self.io, try down.expert(expert), self.gate, self.output, self.row);
            for (self.accumulator, self.output) |*acc, y| acc.* += @as(f64, w) * y;
        }
        try self.mm(e.shared_gate, self.input, self.gate);
        try self.mm(e.shared_up, self.input, self.up);
        for (self.gate, self.up) |*g, u| g.* = cpu.silu(g.*) * u;
        try self.mm(e.shared_down, self.gate, self.output);
        var dot: f64 = 0;
        for (c.shared_router, self.input) |w, x| dot += @as(f64, w) * x;
        const shared_scale: f64 = cpu.sigmoid(@floatCast(dot));
        for (self.output, self.accumulator) |*y, acc| y.* = @floatCast(acc + shared_scale * y.*);
    }

    // --- the prediction block ------------------------------------------

    /// One row of the block at `position`: `token` paired with `h_prev`,
    /// the four-stream residual of the row before it, through the block's
    /// layer over its own caches. `h_prev` plus the block's residual is
    /// left for a chained draft in `chainRow` (`h_prev` may be that slice),
    /// the block's head read in `self.draft_h`, and the shared output
    /// head's scores in `logits`.
    pub fn draftForward(self: *Runtime, h_prev: []const f32, token: u32, position: usize, logits: ?[]f32) !void {
        const d = self.draft orelse return error.NoDraftBlock;
        const block = self.binding.draft.?;
        const w = model.hidden;
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (h_prev.len != model.residual or position >= self.state.capacity) return error.InvalidShape;
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        try self.view.row(self.binding.token_embedding, token, self.input);
        try norm(self.input, d.pair[0..w], d.enorm);
        for (0..model.streams) |c| {
            // Grouped as the layers' norms are: one RMS a stream.
            try norm(h_prev[c * w ..][0..w], d.pair[w..], d.hnorm[c * w ..][0..w]);
            try self.mm(block.eh_proj, d.pair, self.streams[c * w ..][0..w]);
        }
        try self.layerForward(model.mtp_block, position);
        for (self.streams) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        for (d.chain, h_prev, self.streams) |*next, trunk, x| next.* = trunk + x;
        try cpu.hyper.read(self.io, try self.hyperWeights(block.head, d.head_norm), self.streams, model.rms_epsilon, self.draft_h, null, self.hyper_scratch);
        if (logits) |out| {
            try self.mm(self.binding.output, self.draft_h, out);
            for (out) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
        }
    }

    /// The row `commit` reads for the last consumed token.
    pub fn commitRow(self: *Runtime) []const f32 {
        return self.streams;
    }

    /// The row a chained draft pairs with after `draftForward`.
    pub fn chainRow(self: *Runtime) []const f32 {
        return self.draft.?.chain;
    }

    /// Advances the block over tokens the model committed, whose four-stream
    /// residuals are `h_rows` (`tokens.len × residual`). The block's cache
    /// row is the token's position, so the accepted prefix ends at
    /// `state.position`; the caller has already recovered the session.
    pub fn commit(self: *Runtime, tokens: []const u32, h_rows: []const f32) !void {
        const n = model.residual;
        if (self.draft == null) return error.NoDraftBlock;
        if (h_rows.len != tokens.len * n or self.state.position < tokens.len) return error.InvalidShape;
        if (tokens.len == 0) return;
        const start = self.state.position - tokens.len;
        for (tokens, 0..) |token, i| try self.draftForward(if (i == 0) self.draft_pending_h else h_rows[(i - 1) * n ..][0..n], token, start + i, null);
        @memcpy(self.draft_pending_h, h_rows[h_rows.len - n ..]);
    }

    /// Greedy candidates from the state after the last committed token, each
    /// after the first paired with `chainRow`. `out.len` bounds the count; `stop` ends the chain on the
    /// top candidate's softmax probability.
    pub fn propose(self: *Runtime, token: u32, out: []u32, stop: draft_source.Stop) !usize {
        const d = self.draft orelse return error.NoDraftBlock;
        if (!stop.valid()) return error.InvalidShape;
        var h_prev: []const f32 = self.draft_pending_h;
        var next = token;
        var chain: f64 = 1;
        for (out, 0..) |*choice, i| {
            try self.draftForward(h_prev, next, self.state.position + i, d.logits);
            next = argmax(d.logits);
            choice.* = next;
            if (stop.active()) {
                var total: f64 = 0;
                for (d.logits) |x| total += @exp(@as(f64, x) - d.logits[next]);
                if (stop.cut(&chain, i, 1.0 / total)) |count| return count;
            }
            h_prev = d.chain;
        }
        return out.len;
    }

    /// Consumes `tokens` one step each, the last one's scores into
    /// `logits`; `h_rows`, when given, receives each row's four-stream
    /// residual, which `commit` reads.
    pub fn prefill(self: *Runtime, tokens: []const u32, logits: ?[]f32, h_rows: ?[]f32, observer: ?Observer) !void {
        const n = model.residual;
        if (tokens.len == 0) return error.InvalidShape;
        if (h_rows) |h| if (h.len != tokens.len * n) return error.InvalidShape;
        for (tokens, 0..) |token, i| {
            try self.step(token, if (i + 1 == tokens.len) logits else null, observer);
            if (h_rows) |h| @memcpy(h[i * n ..][0..n], self.streams);
        }
    }

    /// Reference verify: one step per token, every row's scores in `rows`
    /// and, when asked, its residual in `h_rows`.
    pub fn verify(self: *Runtime, tokens: []const u32, rows: []f32, h_rows: ?[]f32, observer: ?Observer) !void {
        const n = model.residual;
        if (rows.len != tokens.len * model.vocabulary) return error.InvalidShape;
        if (h_rows) |h| if (h.len != tokens.len * n) return error.InvalidShape;
        for (tokens, 0..) |token, i| {
            try self.step(token, rows[i * model.vocabulary ..][0..model.vocabulary], observer);
            if (h_rows) |h| @memcpy(h[i * n ..][0..n], self.streams);
        }
    }

    /// `verify`'s greedy sibling: each row's argmax.
    pub fn verifyGreedy(self: *Runtime, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
        const d = self.draft orelse return error.NoDraftBlock;
        const n = model.residual;
        if (out.len != tokens.len) return error.InvalidShape;
        if (h_rows) |h| if (h.len != tokens.len * n) return error.InvalidShape;
        for (tokens, out, 0..) |token, *choice, i| {
            try self.step(token, d.logits, observer);
            choice.* = argmax(d.logits);
            if (h_rows) |h| @memcpy(h[i * n ..][0..n], self.streams);
        }
    }

    fn argmax(values: []const f32) u32 {
        var best: usize = 0;
        for (values, 0..) |v, i| if (v > values[best]) {
            best = i;
        };
        return @intCast(best);
    }

    /// The contract value the engine holds, or null without a draft.
    pub fn drafter(self: *Runtime) ?draft_source.Drafter {
        if (self.draft == null) return null;
        return .{ .host = self, .hidden = model.residual, .max_proposals = model.max_draft_proposals, .propose_fn = proposeFn, .commit_fn = commitFn, .reset_fn = resetDraft, .carried_fn = carriedDraft, .bytes_fn = draftBytes };
    }
    fn proposeFn(host: *anyopaque, token: u32, out: []u32, stop: draft_source.Stop) anyerror!usize {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return self.propose(token, out, stop);
    }
    fn commitFn(host: *anyopaque, tokens: []const u32, h_rows: []const f32) anyerror!void {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return self.commit(tokens, h_rows);
    }
    fn resetDraft(host: *anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(host));
        @memset(self.draft_pending_h, 0);
    }
    fn carriedDraft(host: *anyopaque) []f32 {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return self.draft_pending_h;
    }
    fn draftBytes(host: *anyopaque) usize {
        const self: *Runtime = @ptrCast(@alignCast(host));
        const d = self.draft orelse return 0;
        return (d.enorm.len + d.hnorm.len + d.head_norm.len + d.pair.len + d.chain.len + d.logits.len + self.draft_h.len + self.draft_pending_h.len) * 4;
    }
};

test "the engram's prior ids survive the F32 slot, token 0 included" {
    var slot: [2]f32 = @splat(0);
    try std.testing.expectEqual(cpu.engram.History{ null, null }, loadHistory(&slot));
    storeHistory(&slot, .{ 0, 248319 });
    try std.testing.expectEqual(cpu.engram.History{ 0, 248319 }, loadHistory(&slot));
    storeHistory(&slot, .{ 7, null });
    try std.testing.expectEqual(cpu.engram.History{ 7, null }, loadHistory(&slot));
}

test "the session layout: DeltaNet state, KV every fourth layer, the engram last" {
    const all = layouts();
    try std.testing.expect(all[0] == .recurrent and all[3] == .attention and all[39] == .attention and all[38] == .recurrent);
    try std.testing.expectEqual(@as(usize, 9 * 8192), all[engram_slot].recurrent.history);
    try std.testing.expectEqual(@as(usize, 2), all[engram_slot].recurrent.matrix);
    try std.testing.expectEqual(@as(usize, 32 * 128 * 128), all[0].recurrent.matrix);
    try std.testing.expectEqual(@as(usize, 3 * 8192), all[0].recurrent.history);
    try std.testing.expectEqual(@as(usize, 61), all.len);
    // The prediction block adds its block keys, raw ring, then its KV cache.
    const drafted = draftLayouts();
    try std.testing.expectEqual(@as(usize, 64), drafted.len);
    try std.testing.expectEqual(@as(usize, 32), drafted[indexSlot(model.mtp_block)].attention.key_row);
    try std.testing.expectEqual(@as(usize, 0), drafted[indexSlot(model.mtp_block)].attention.value_row);
    try std.testing.expectEqual(@as(usize, raw_ring_rows * 128), drafted[ringSlot(model.mtp_block)].recurrent.history);
    try std.testing.expectEqual(@as(usize, 512), drafted[cacheSlot(model.mtp_block)].attention.key_row);
    try std.testing.expectEqual(@as(usize, 39), cacheSlot(39));
    for (0..model.layers) |il| if (model.isAttention(il)) {
        const index = all[indexSlot(il)].attention;
        try std.testing.expect(index.key_row == 32 and index.value_row == 0 and index.window == null);
        const ring = all[ringSlot(il)].recurrent;
        try std.testing.expectEqual(@as(usize, raw_ring_rows * 128), ring.history);
    };
}
