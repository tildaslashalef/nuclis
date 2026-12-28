//! CPU execution of the pinned Inkling 2 Mini schedule: the numerical
//! reference a GPU plan is compared against, written from the forward pass
//! in docs/models/inkling2.md. Weight views and the binding borrow the
//! loaded model; this runtime owns the session and its workspace. A failed
//! step poisons the session.
//!
//! The session is hybrid: application `il` owns attention layer `il` (a
//! window on sliding applications) and recurrent layer `block_count + il`,
//! whose history is the four short convolutions' last rows (card § Session
//! state). The depth residual (`blocks`, the loop's prelude and bank) lives
//! in the workspace, rebuilt from the token on every step, so it is never
//! session state. A bound DSpark drafter (`draft_cpu.zig`) adds three
//! attention layers after the target's and reads each step's commit row:
//! `cur` entering applications 5, 23 and 41, and the head's normed input.
const std = @import("std");
const DraftStop = @import("../../core/runtime/draft.zig").Stop;
const alloc_check = @import("../../alloc_check.zig");
const model = @import("model.zig");
const models = @import("../../models/root.zig");
const weights = @import("../../core/runtime/weights.zig");
const session = @import("../../core/runtime/session.zig");
const cpu = @import("../../cpu/root.zig");
const quant_encode = @import("../../core/quant/encode.zig");
const quant_decode = @import("../../core/quant/decode.zig");
const Tensor = @import("../../core/formats/gguf.zig").Tensor;
const dspark = @import("draft.zig");
const dspark_runtime = @import("draft_cpu.zig");
const Drafter = @import("../../core/runtime/draft.zig").Drafter;
const paged_mod = @import("paged/root.zig");
const paged_cpu = paged_mod.cpu;

pub const Observer = @import("../../core/runtime/observer.zig").Observer;

const E = model.embedding;
const hd = model.head_size;
const taps = model.conv_taps;
/// Blocks a token's residual can hold at once: one opened every
/// `residual_span` stored blocks along the path, the prelude's included.
const max_blocks = model.stored_blocks / model.residual_span;
/// The bank: the previous pass's blocks past the prelude and its first core
/// block, then that pass's final `cur`.
const max_bank = model.core_blocks / model.residual_span;
/// Channels of one application's convolution history, in the order K, V,
/// attention output, FFN output.
pub const conv_channels = 2 * model.kv_width + 2 * E;
const k_offset = 0;
const v_offset = model.kv_width;
const attention_offset = 2 * model.kv_width;
const ffn_offset = 2 * model.kv_width + E;
/// The recurrent layout's matrix region: the session refuses an empty one,
/// so the convolution-only state carries one value, unread.
const unused_matrix = 1;

/// The session layouts: attention `[0, block_count)`, recurrent after.
pub fn layouts(precision: session.Precision, room: usize) [2 * model.block_count]session.Layout {
    var result: [2 * model.block_count]session.Layout = undefined;
    for (0..model.block_count) |il| {
        result[il] = .{ .attention = .{
            .key_row = model.kv_width,
            .value_row = model.kv_width,
            .precision = precision,
            .window = if (model.isGlobal(il)) null else model.window,
            .room = room,
        } };
        result[model.block_count + il] = .{ .recurrent = .{ .history = (taps - 1) * conv_channels, .matrix = unused_matrix } };
    }
    return result;
}

/// A stored block's small F32 tensors, decoded once at init.
const Constants = struct {
    /// Sliding: `[attn_norm]`; global: the q, k and v input norms.
    norms: [3][]f32,
    query_clip: []f32,
    relative_clip: []f32,
    key_conv: []f32,
    value_conv: []f32,
    attention_post_conv: []f32,
    ffn_post_conv: []f32,
    /// One row, or three on a global block; null on block 0.
    attention_query: ?[]f32,
    ffn_query: []f32,
    ffn_norm: []f32,
    router_bias: []f32,
    gate_up_scale: ?[]f32,
    down_scale: ?[]f32,
};

pub const Runtime = struct {
    io: std.Io,
    storage: std.heap.ArenaAllocator,
    state: session.Session,
    view: weights.View,
    binding: model.Binding,
    /// The precision each key and value row is rounded through as it
    /// enters the F32 cache: what a Metal cache of that precision stores.
    /// F32, no rounding, is the reference; the lossy caches' checks set
    /// the others (docs/models/inkling2.md § Metal).
    cache_rounding: session.Precision = .f32,
    /// A Q8_0 rounding then takes each row through F16 too: what a Metal
    /// chunk's attention reads of a Q8_0 cache, its rows expanded to F16.
    /// The tiny check's chunked comparison sets it.
    cache_half_reads: bool = false,
    constants: []Constants,
    token_norm: []f32,
    output_norm: []f32,
    output_query: []f32,
    loop_query: []f32,
    loop_kv_query: []f32,

    cur: []f32,
    /// The layer's input residual (`inpSA`), then the FFN input (`ffn_inp`).
    residual: []f32,
    /// `max_blocks` closed blocks, then a slot for `cur` while a mix reads it.
    states: []f32,
    prelude_cur: []f32,
    /// `max_bank` rows: the bank, then its `cur`.
    bank: []f32,
    /// attn, k, v, mlp.
    messages: []f32,
    /// Three mix outputs or attention inputs; `normed` their normed rows.
    inputs: []f32,
    normed: []f32,
    q: []f32,
    k: []f32,
    v: []f32,
    projected_k: []f32,
    projected_v: []f32,
    relative: []f32,
    gate: []f32,
    sinks: []f32,
    bias_table: []f32,
    dynamic_k: []f32,
    dynamic_v: []f32,
    mixed_out: []f32,
    projected: []f32,
    convolved: []f32,
    router_logits: []f32,
    indices: []u32,
    route_weights: []f32,
    expert_out: []f32,
    expert_scratch: []f32,
    accumulator: []f64,
    control_scratch: []f32,
    mix_scratch: []f64,
    conv_scratch: []f64,
    attention_scratch: []f64,
    padded_logits: []f32,
    row: []f32,
    /// A verify row's logits when only its argmax is asked for.
    verify_logits: []f32,
    /// The DSpark drafter, when the binding carries one and a draft was
    /// asked for; its caches are session layers from `draft_layer`.
    spark: ?dspark_runtime.Draft,
    draft_layer: usize,
    /// The last step's commit row (`dspark.taps` rows of `embedding`), filled
    /// only while a drafter is loaded.
    capture: []f32,
    /// Isolated paged KV state when `kv_paging.mode != .off`; null on default runs.
    paged: ?*paged_cpu.State = null,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, checkpoint: bool, draft: bool) !Runtime {
        return initImpl(gpa, io, view, binding, capacity, .f32, checkpoint, draft, .{}, null, null);
    }

    pub fn initPaged(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Runtime {
        if (!kv_paging.isEnabled()) return init(gpa, io, view, binding, capacity, checkpoint, draft);
        return initImpl(gpa, io, view, binding, capacity, kv, checkpoint, draft, kv_paging, override_slots, cache_dir);
    }

    fn initImpl(gpa: std.mem.Allocator, io: std.Io, view: weights.View, binding: model.Binding, capacity: usize, kv: session.Precision, checkpoint: bool, draft: bool, kv_paging: paged_mod.Config, override_slots: ?usize, cache_dir: ?[]const u8) !Runtime {
        const spark = draft and binding.dspark != null;
        var all: [2 * model.block_count + dspark.block_count]session.Layout = undefined;
        all[0 .. 2 * model.block_count].* = layouts(.f32, 0);
        if (kv_paging.isEnabled()) {
            for (0..model.block_count) |il| if (model.isGlobal(il)) {
                all[il] = .{ .recurrent = .{ .history = 1, .matrix = 1 } };
            };
        }
        // The drafter's caches keep every row: a block writes past the
        // position, ahead of what a windowed region's compaction admits.
        for (all[2 * model.block_count ..]) |*layout| layout.* = .{ .attention = .{ .key_row = dspark.kv_width, .value_row = dspark.kv_width } };
        const used = 2 * model.block_count + @as(usize, if (spark) dspark.block_count else 0);
        var state = try session.Session.init(gpa, all[0..used], capacity, checkpoint);
        errdefer state.deinit();
        const paged_state: ?*paged_cpu.State = if (kv_paging.isEnabled())
            try paged_cpu.State.init(gpa, io, kv_paging, capacity, kv, override_slots, cache_dir)
        else
            null;
        errdefer if (paged_state) |p| p.deinit();
        var storage: std.heap.ArenaAllocator = .init(gpa);
        errdefer storage.deinit();
        const a = storage.allocator();
        // Finish allocations before transferring the arena, whose internal
        // linked-list head can change on each allocation.
        var r: Runtime = undefined;
        inline for (.{ "cur", "residual", "prelude_cur", "projected", "convolved", "expert_out" }) |f| @field(r, f) = try a.alloc(f32, E);
        r.states = try a.alloc(f32, (max_blocks + 1) * E);
        r.bank = try a.alloc(f32, max_bank * E);
        r.messages = try a.alloc(f32, 4 * E);
        r.inputs = try a.alloc(f32, 3 * E);
        r.normed = try a.alloc(f32, 3 * E);
        inline for (.{ "q", "gate", "mixed_out" }) |f| @field(r, f) = try a.alloc(f32, model.query_width);
        inline for (.{ "k", "v", "projected_k", "projected_v" }) |f| @field(r, f) = try a.alloc(f32, model.kv_width);
        r.relative = try a.alloc(f32, model.heads * model.relative_length);
        r.sinks = try a.alloc(f32, model.heads);
        r.bias_table = try a.alloc(f32, model.heads * @max(model.relative_extent, model.window));
        r.dynamic_k = try a.alloc(f32, model.kv_heads * taps);
        r.dynamic_v = try a.alloc(f32, model.kv_heads * taps);
        r.router_logits = try a.alloc(f32, model.experts);
        r.indices = try a.alloc(u32, model.experts_used);
        r.route_weights = try a.alloc(f32, model.experts_used);
        const ff = model.expert_feed_forward;
        // `Ffn.scratchLen` for gate_up `[2·ff, E]` and down `[E, ff]`.
        r.expert_scratch = try a.alloc(f32, 2 * ff + ff + E + cpu.matvecScratch(@max(E, ff)));
        r.accumulator = try a.alloc(f64, E);
        // `Controller.scratchLen` for down `[rank, 2·E]`, gain and forget `[E, rank]`.
        r.control_scratch = try a.alloc(f32, 2 * E + model.gate_rank + E + E + 2 * E);
        r.mix_scratch = try a.alloc(f64, 2 * (max_blocks + 1));
        r.conv_scratch = try a.alloc(f64, model.kv_width);
        r.attention_scratch = try a.alloc(f64, if (paged_state != null) @min(capacity, @max(model.window, paged_cpu.max_selected_rows)) else capacity);
        r.padded_logits = try a.alloc(f32, model.padded_vocabulary);
        r.verify_logits = try a.alloc(f32, model.vocabulary);
        r.spark = if (spark) try dspark_runtime.Draft.init(a, io, binding.dspark.?, capacity) else null;
        r.draft_layer = 2 * model.block_count;
        r.capture = try a.alloc(f32, if (spark) dspark.taps * E else 0);
        // The widest row a projection decodes: the controller's `2·E` input.
        r.row = try a.alloc(f32, cpu.matvecScratch(@max(2 * E, model.query_width)));
        r.token_norm = try view.vector(a, binding.token_embedding_norm);
        r.output_norm = try view.vector(a, binding.output_norm);
        r.output_query = try view.vector(a, binding.output_residual_query);
        r.loop_query = try a.alloc(f32, model.loop_queries * E);
        r.loop_kv_query = try a.alloc(f32, model.loop_queries * E);
        try model.loopQueries(view, &binding, r.loop_query, r.loop_kv_query);
        r.constants = try a.alloc(Constants, model.stored_blocks);
        for (&binding.blocks, r.constants) |*block, *c| {
            const opt = struct {
                fn f(v: weights.View, al: std.mem.Allocator, t: ?*const Tensor) !?[]f32 {
                    return if (t) |x| try v.vector(al, x) else null;
                }
            }.f;
            c.* = .{
                .norms = switch (block.input) {
                    .sliding => |s| .{ try view.vector(a, s.norm), &.{}, &.{} },
                    .global => |g| .{ try view.vector(a, g.query_norm), try view.vector(a, g.key_norm), try view.vector(a, g.value_norm) },
                },
                .query_clip = try view.vector(a, block.query_clip),
                .relative_clip = try view.vector(a, block.relative_clip),
                .key_conv = try view.vector(a, block.key_conv),
                .value_conv = try view.vector(a, block.value_conv),
                .attention_post_conv = try view.vector(a, block.attention_post_conv),
                .ffn_post_conv = try view.vector(a, block.ffn_post_conv),
                .attention_query = try opt(view, a, block.attention_residual_query),
                .ffn_query = try view.vector(a, block.ffn_residual_query),
                .ffn_norm = try view.vector(a, block.ffn_norm),
                .router_bias = try view.vector(a, block.router_bias),
                .gate_up_scale = try opt(view, a, block.gate_up_scale),
                .down_scale = try opt(view, a, block.down_scale),
            };
        }
        r.storage = storage;
        r.cache_rounding = if (paged_state != null) kv else .f32;
        r.cache_half_reads = false;
        r.paged = paged_state;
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
        if (self.spark) |*d| d.reset();
    }

    pub fn checkpointPaged(self: *Runtime) void {
        if (self.paged) |p| p.checkpoint();
    }

    pub fn rewindPaged(self: *Runtime, position: usize) void {
        if (self.paged) |p| p.rewind(position);
    }

    pub fn pagedBytes(self: *const Runtime) u64 {
        return if (self.paged) |p| p.poolBytes() else 0;
    }

    pub fn pagedStats(self: *const Runtime) ?paged_mod.Stats {
        return if (self.paged) |p| p.totalStats() else null;
    }

    fn mm(self: *Runtime, tensor: *const Tensor, input: []const f32, output: []f32) !void {
        try cpu.matvec(self.io, try self.view.matrix(tensor), input, output, self.row);
    }

    fn norm(input: []const f32, output: []f32, weight: []const f32) !void {
        if (weight.len != output.len) return error.InvalidShape;
        try cpu.rmsNorm(input, output, model.rms_epsilon);
        for (output, weight) |*x, w| x.* *= w;
    }

    fn rowOf(values: []f32, index: usize) []f32 {
        return values[index * E ..][0..E];
    }

    /// `mix(states[0..count] ∪ {cur}, queries)` into `output`.
    fn mixWithCur(self: *Runtime, count: usize, queries: []const f32, output: []f32) !void {
        @memcpy(rowOf(self.states, count), self.cur);
        try cpu.depth.mix(self.states[0 .. (count + 1) * E], queries, E, model.rms_epsilon, output, self.mix_scratch);
    }

    fn controller(self: *Runtime, loop: model.Loop, module: usize) !cpu.depth.Controller {
        return .{
            .down = try self.view.matrix(loop.down[module]),
            .gain = try self.view.matrix(loop.gain[module]),
            .forget = try self.view.matrix(loop.forget[module]),
        };
    }

    /// One application's convolution history for `count` channels from `first`.
    fn history(self: *Runtime, il: usize, first: usize, count: usize) []f32 {
        return self.state.layers[model.block_count + il].recurrent.history[first * (taps - 1) ..][0 .. count * (taps - 1)];
    }

    /// `logits` may be null for non-final prefill tokens, avoiding the head;
    /// otherwise it holds exactly the vocabulary. A successful step commits
    /// one token; an error after `begin` requires reset.
    pub fn step(self: *Runtime, token: u32, logits: ?[]f32, observer: ?Observer) !void {
        if (token >= model.vocabulary) return error.InvalidTokenId;
        return self.stepRow(.{ .token = token }, logits, observer);
    }

    /// Reference prefill with image spans: token rows step as `step`'s, a
    /// span's rows step with the projector's rows (`features`, `Σ span.count
    /// × embedding`) in place of the embedding, without the token norm, and
    /// causally like text.
    pub fn prefillVision(self: *Runtime, tokens: []const u32, spans: []const model.VisionSpan, features: []const f32, logits: ?[]f32, observer: ?Observer) !void {
        if (tokens.len == 0) return error.InvalidShape;
        try models.checkSpans(tokens.len, spans);
        var rows: usize = 0;
        for (spans) |span| rows += span.count;
        if (features.len < rows * E) return error.InvalidShape;
        if (tokens.len > self.state.capacity - self.state.position) return error.ContextFull;
        var si: usize = 0;
        var frow: usize = 0;
        for (tokens, 0..) |token, i| {
            const last = if (i + 1 == tokens.len) logits else null;
            if (si < spans.len and i >= spans[si].start and i < spans[si].start + spans[si].count) {
                try self.stepRow(.{ .features = features[frow * E ..][0..E] }, last, observer);
                frow += 1;
                if (i + 1 == spans[si].start + spans[si].count) si += 1;
            } else {
                if (token >= model.vocabulary) return error.InvalidTokenId;
                try self.stepRow(.{ .token = token }, last, observer);
            }
        }
    }

    const Input = union(enum) { token: u32, features: []const f32 };

    fn stepRow(self: *Runtime, input: Input, logits: ?[]f32, observer: ?Observer) !void {
        if (logits) |out| if (out.len != model.vocabulary) return error.InvalidShape;
        try self.state.begin();
        errdefer self.state.fail();
        switch (input) {
            .token => |token| {
                try self.view.row(self.binding.token_embedding, token, self.cur);
                try norm(self.cur, self.cur, self.token_norm);
            },
            // An image row skips the token norm.
            .features => |row| @memcpy(self.cur, row),
        }
        var count: usize = 0;
        var prelude_count: usize = 0;
        var bank_count: usize = 0;
        for (0..model.block_count) |il| {
            const ip = model.storedBlock(il);
            const block = &self.binding.blocks[ip];
            const c = &self.constants[ip];
            var looped = false;
            if (model.loops > 1 and ip >= model.core_start and ip < model.core_end) {
                const pass = (il - model.core_start) / model.core_blocks;
                if (ip == model.core_start) {
                    if (pass == 0) {
                        prelude_count = count;
                        @memcpy(self.prelude_cur, self.cur);
                    } else {
                        bank_count = count - prelude_count - 1;
                        @memcpy(self.bank[0 .. bank_count * E], self.states[(prelude_count + 1) * E ..][0 .. bank_count * E]);
                        @memcpy(rowOf(self.bank, bank_count), self.cur);
                        count = prelude_count;
                        @memcpy(self.cur, self.prelude_cur);
                    }
                }
                if (pass > 0) {
                    const at = 2 * (ip - model.core_start) * E;
                    const bank = self.bank[0 .. (bank_count + 1) * E];
                    try cpu.depth.mix(bank, self.loop_query[at..][0 .. 2 * E], E, model.rms_epsilon, self.inputs[0 .. 2 * E], self.mix_scratch);
                    @memcpy(rowOf(self.messages, 0), rowOf(self.inputs, 0));
                    @memcpy(rowOf(self.messages, 3), rowOf(self.inputs, 1));
                    try cpu.depth.mix(bank, self.loop_kv_query[at..][0 .. 2 * E], E, model.rms_epsilon, self.inputs[0 .. 2 * E], self.mix_scratch);
                    @memcpy(rowOf(self.messages, 1), rowOf(self.inputs, 0));
                    @memcpy(rowOf(self.messages, 2), rowOf(self.inputs, 1));
                    looped = true;
                }
            }
            if (self.spark != null) inline for (dspark.target_layers[0 .. dspark.taps - 1], 0..) |tap, slot| {
                if (il == tap) @memcpy(rowOf(self.capture, slot), self.cur);
            };
            @memcpy(self.residual, self.cur);
            try self.attention(il, block, c, count, looped);
            if (ip % model.residual_span == 0) {
                @memcpy(rowOf(self.states, count), self.residual);
                count += 1;
                @memcpy(self.cur, self.projected);
            } else {
                for (self.cur, self.residual, self.projected) |*x, base, add| x.* = base + add;
            }
            @memcpy(self.residual, self.cur);
            try self.feedForward(il, block, c, count, looped);
            for (self.cur, self.residual, self.projected) |*x, base, add| {
                x.* = base + add;
                if (!std.math.isFinite(x.*)) return error.NonFiniteResult;
            }
            if (observer) |o| {
                if (o.check) |check| try check(o.context);
                if (o.layer) |report| try report(o.context, il, self.cur);
            }
            if (self.paged) |p| if (paged_mod.config.isPrefetchTrigger(il)) {
                try self.pagedPrefetch(p, il + 3, count, bank_count);
            };
        }
        const y = rowOf(self.inputs, 0);
        if (logits != null or self.spark != null) {
            try self.mixWithCur(count, self.output_query, y);
            try norm(y, y, self.output_norm);
        }
        if (self.spark != null) @memcpy(rowOf(self.capture, dspark.taps - 1), y);
        if (logits) |out| {
            try self.mm(self.binding.output, y, self.padded_logits);
            for (out, self.padded_logits[0..model.vocabulary]) |*x, z| {
                x.* = model.final_softcap * std.math.tanh(z / model.final_softcap);
                if (!std.math.isFinite(x.*)) return error.NonFiniteResult;
            }
        }
        try self.state.commit();
    }

    /// The attention of application `il` over `cur` and the `count` closed
    /// blocks, into `projected`; `looped` applies the pass's messages.
    fn attention(self: *Runtime, il: usize, block: *const model.Block, c: *const Constants, count: usize, looped: bool) !void {
        const global = block.kind() == .global;
        if (c.attention_query) |query| {
            const rows = query.len / E;
            try self.mixWithCur(count, query, self.inputs[0 .. rows * E]);
            if (rows == 1) for (1..3) |j| @memcpy(rowOf(self.inputs, j), rowOf(self.inputs, 0));
        } else for (0..3) |j| @memcpy(rowOf(self.inputs, j), self.cur);
        if (looped) {
            const loop = block.loop orelse return error.InvalidShape;
            for (0..3) |j| {
                const x = rowOf(self.inputs, j);
                try cpu.depth.control(self.io, try self.controller(loop, j), x, rowOf(self.messages, j), model.rms_epsilon, x, self.control_scratch);
            }
        }
        // Which normed row feeds q, k, and v.
        var source: [3]usize = .{ 0, 1, 2 };
        if (global) {
            for (0..3) |j| try norm(rowOf(self.inputs, j), rowOf(self.normed, j), c.norms[j]);
        } else if (looped) {
            for (0..3) |j| try norm(rowOf(self.inputs, j), rowOf(self.normed, j), c.norms[0]);
        } else {
            try norm(rowOf(self.inputs, 0), rowOf(self.normed, 0), c.norms[0]);
            source = .{ 0, 0, 0 };
        }
        const in_q = rowOf(self.normed, source[0]);
        const in_k = rowOf(self.normed, source[1]);
        const in_v = rowOf(self.normed, source[2]);
        try self.mm(block.query, in_q, self.q);
        try self.mm(block.key, in_k, self.projected_k);
        try self.mm(block.value, in_v, self.projected_v);
        try self.mm(block.relative, in_q, self.relative);
        try self.mm(block.gate, in_q, self.gate);
        try self.mm(block.sink_projection, in_q, self.sinks);
        var dynamic_k: ?cpu.recurrent.DynamicTaps = null;
        var dynamic_v: ?cpu.recurrent.DynamicTaps = null;
        switch (block.input) {
            .sliding => {},
            .global => |g| {
                try self.mm(g.key_conv_projection, in_k, self.dynamic_k);
                try self.mm(g.value_conv_projection, in_v, self.dynamic_v);
                dynamic_k = .{ .taps = self.dynamic_k, .heads = model.kv_heads };
                dynamic_v = .{ .taps = self.dynamic_v, .heads = model.kv_heads };
            },
        }
        const kw = model.kv_width;
        try cpu.recurrent.shortConvolution(self.projected_k, c.key_conv, dynamic_k, self.history(il, k_offset, kw), self.k, taps, self.conv_scratch);
        try cpu.recurrent.shortConvolution(self.projected_v, c.value_conv, dynamic_v, self.history(il, v_offset, kw), self.v, taps, self.conv_scratch);
        const position = self.state.position;
        const lambda: f32 = if (global) cpu.logPositionScale(position, model.log_scale_floor, model.log_scale_alpha) else 1;
        const rl = model.relative_length;
        // The bias table's columns: the window on a sliding application
        // (the binder holds the tensor to it), the extent on a global one.
        const extent: usize = if (global) model.relative_extent else model.window;
        const table = self.bias_table[0 .. model.heads * extent];
        for (0..model.heads) |h| {
            const head = self.q[h * hd ..][0..hd];
            try cpu.l2Clip(head, c.query_clip[h * hd ..][0..hd], model.qk_clip, head);
            const r = self.relative[h * rl ..][0..rl];
            try cpu.l2Clip(r, c.relative_clip[h * rl ..][0..rl], model.relative_clip, r);
            if (global) {
                for (head) |*x| x.* *= lambda;
                for (r) |*x| x.* *= lambda;
            }
            try self.mm(block.relative_bias, r, table[h * extent ..][0..extent]);
        }
        for (0..model.kv_heads) |h| {
            const key = self.k[h * hd ..][0..hd];
            try cpu.l2Clip(key, null, model.qk_clip, key);
            const value = self.v[h * hd ..][0..hd];
            try cpu.rmsNorm(value, value, model.rms_epsilon);
        }
        if (global) if (self.paged) |p| {
            const g = paged_mod.config.globalIdx(il);
            try p.writeRow(g, position, self.k, self.v);
            const seen = try p.selectAndGather(g, position, self.q, self.sinks);
            try cpu.attention.apply(.{
                .query_heads = model.heads,
                .kv_heads = model.kv_heads,
                .key_width = hd,
                .value_width = hd,
                .tokens = seen,
                .visible_tokens = seen,
                .scale = 1.0 / @sqrt(@as(f32, hd)),
                .queries = self.q,
                .keys = p.gathered_keys[0 .. seen * kw],
                .values = p.gathered_values[0 .. seen * kw],
                .bias = .{ .table = table, .extent = extent },
                .sinks = self.sinks,
            }, self.mixed_out, self.attention_scratch);
            for (self.mixed_out, self.gate) |*o, g_val| o.* *= cpu.sigmoid(g_val);
            try self.mm(block.output, self.mixed_out, self.convolved);
            try cpu.recurrent.shortConvolution(self.convolved, c.attention_post_conv, null, self.history(il, attention_offset, E), self.projected, taps, &.{});
            return;
        };
        try roundRow(self.cache_rounding, self.cache_half_reads, self.k);
        try roundRow(self.cache_rounding, self.cache_half_reads, self.v);
        const cache = self.state.layers[il].attention;
        @memcpy(cache.keys.floats(position, 1), self.k);
        @memcpy(cache.values.floats(position, 1), self.v);
        // A sliding application sees the last `window` rows, its own included.
        const first = if (!global and position + 1 > model.window) position + 1 - model.window else 0;
        const visible = position + 1 - first;
        try cpu.attention.apply(.{
            .query_heads = model.heads,
            .kv_heads = model.kv_heads,
            .key_width = hd,
            .value_width = hd,
            .tokens = visible,
            .visible_tokens = visible,
            .scale = 1.0 / @sqrt(@as(f32, hd)),
            .queries = self.q,
            .keys = cache.keys.floats(first, visible),
            .values = cache.values.floats(first, visible),
            .bias = .{ .table = table, .extent = extent },
            .sinks = self.sinks,
        }, self.mixed_out, self.attention_scratch);
        for (self.mixed_out, self.gate) |*o, g| o.* *= cpu.sigmoid(g);
        try self.mm(block.output, self.mixed_out, self.convolved);
        try cpu.recurrent.shortConvolution(self.convolved, c.attention_post_conv, null, self.history(il, attention_offset, E), self.projected, taps, &.{});
    }

    /// L-3 early query + sink prefetch for global application `target_il`
    /// (`il + 3`), matching Metal `pagedDecodePrefetch` bit-for-bit.
    fn pagedPrefetch(self: *Runtime, p: *paged_cpu.State, target_il: usize, count: usize, bank_count: usize) !void {
        const existing_complete = self.state.position / paged_cpu.block_tokens;
        if (existing_complete <= paged_cpu.budget) return;
        const g = paged_mod.config.globalIdx(target_il);
        const target_ip = model.storedBlock(target_il);
        const target_block = &self.binding.blocks[target_ip];
        const target_c = &self.constants[target_ip];
        const target_looped = model.loops > 1 and target_il >= model.core_start + model.core_blocks and target_il < model.core_start + model.loops * model.core_blocks;
        const q_query = (target_c.attention_query orelse return error.InvalidShape)[0..E];
        try self.mixWithCur(count, q_query, p.early_in);
        if (target_looped) {
            const loop = target_block.loop orelse return error.InvalidShape;
            const at = 2 * (target_ip - model.core_start) * E;
            const bank = self.bank[0 .. (bank_count + 1) * E];
            try cpu.depth.mix(bank, self.loop_query[at..][0..E], E, model.rms_epsilon, p.early_msg, self.mix_scratch);
            try cpu.depth.control(self.io, try self.controller(loop, 0), p.early_in, p.early_msg, model.rms_epsilon, p.early_in, self.control_scratch);
        }
        try norm(p.early_in, p.early_in, target_c.norms[0]);
        try self.mm(target_block.query, p.early_in, p.early_q);
        try self.mm(target_block.sink_projection, p.early_in, p.early_sinks);
        const lambda = cpu.logPositionScale(self.state.position, model.log_scale_floor, model.log_scale_alpha);
        for (0..model.heads) |h| {
            const head = p.early_q[h * hd ..][0..hd];
            try cpu.l2Clip(head, target_c.query_clip[h * hd ..][0..hd], model.qk_clip, head);
            for (head) |*x| x.* *= lambda;
        }
        try p.prefetch(g, existing_complete);
    }

    /// `values` as a cache of `precision` holds them: F16 by round to
    /// nearest, Q8_0 through `quant_encode.q8_0Row` and back, then through
    /// F16 when `half_reads`.
    fn roundRow(precision: session.Precision, half_reads: bool, values: []f32) !void {
        switch (precision) {
            .f32 => {},
            .f16 => for (values) |*x| {
                x.* = @as(f16, @floatCast(x.*));
            },
            .q8_0 => {
                var bytes: [model.kv_width / quant_encode.q8_0_block * quant_encode.q8_0_block_bytes]u8 = undefined;
                try quant_encode.q8_0Row(values, &bytes);
                try quant_decode.row(8, &bytes, values);
                if (half_reads) for (values) |*x| {
                    x.* = @as(f16, @floatCast(x.*));
                };
            },
            .fp8_e4m3 => for (values) |*x| {
                // Every finite E4M3FN value is exact in F16, so `half_reads` is a no-op.
                x.* = quant_decode.fp8E4m3Decode(quant_encode.fp8E4m3Encode(x.*));
            },
        }
    }

    /// The experts of application `il` over the mixed residual, into
    /// `projected`, ready to add to `residual`.
    fn feedForward(self: *Runtime, il: usize, block: *const model.Block, c: *const Constants, count: usize, looped: bool) !void {
        const f = rowOf(self.inputs, 0);
        try self.mixWithCur(count, c.ffn_query, f);
        if (looped) {
            const loop = block.loop orelse return error.InvalidShape;
            try cpu.depth.control(self.io, try self.controller(loop, 3), f, rowOf(self.messages, 3), model.rms_epsilon, f, self.control_scratch);
        }
        try norm(f, f, c.ffn_norm);
        try self.mm(block.router, f, self.router_logits);
        try cpu.experts.routeBiased(self.router_logits, c.router_bias, model.expert_weights_scale, self.indices, self.route_weights);
        const spec: cpu.experts.Ffn = .{
            .gate_up = try self.view.expertMatrix(block.gate_up_experts),
            .down = try self.view.expertMatrix(block.down_experts),
            .gate_up_scale = c.gate_up_scale,
            .down_scale = c.down_scale,
            .activation = .{ .situ = .{ .beta = model.situ_beta, .linear_beta = model.situ_linear_beta } },
        };
        try cpu.experts.ffn(self.io, spec, f, self.indices, self.route_weights, self.expert_out, self.expert_scratch, self.accumulator);
        try cpu.recurrent.shortConvolution(self.expert_out, c.ffn_post_conv, null, self.history(il, ffn_offset, E), self.projected, taps, &.{});
    }

    // --- verification and the DSpark drafter ----------------------------

    /// The row a drafter's `commit` reads for the last consumed token: the
    /// four target rows, empty without a drafter.
    fn commitRow(self: *const Runtime) []const f32 {
        return self.capture;
    }

    /// Consumes `tokens` one step each, reading logits on the last; `hidden`
    /// (`tokens.len` commit rows), when given, receives each row's
    /// `commitRow` for the prompt commit.
    pub fn prefill(self: *Runtime, tokens: []const u32, logits: ?[]f32, hidden: ?[]f32, observer: ?Observer) !void {
        if (tokens.len == 0) return error.InvalidShape;
        const width = self.commitRow().len;
        if (hidden) |out| if (width == 0 or out.len != tokens.len * width) return error.InvalidShape;
        for (tokens, 0..) |token, i| {
            try self.step(token, if (i + 1 == tokens.len) logits else null, observer);
            if (hidden) |out| @memcpy(out[i * width ..][0..width], self.commitRow());
        }
    }

    /// Reference verify: one step per token, keeping every row's logits and,
    /// when asked, the commit row the drafter's `commit` reads.
    pub fn verify(self: *Runtime, tokens: []const u32, rows: []f32, h_rows: ?[]f32, observer: ?Observer) !void {
        const width = self.commitRow().len;
        if (rows.len != tokens.len * model.vocabulary) return error.InvalidShape;
        if (h_rows) |h| if (width == 0 or h.len != tokens.len * width) return error.InvalidShape;
        for (tokens, 0..) |token, i| {
            try self.step(token, rows[i * model.vocabulary ..][0..model.vocabulary], observer);
            if (h_rows) |h| @memcpy(h[i * width ..][0..width], self.commitRow());
        }
    }

    /// Reference verify, greedy: the same steps with a per-row argmax
    /// instead of full logits.
    pub fn verifyGreedy(self: *Runtime, tokens: []const u32, out: []u32, h_rows: ?[]f32, observer: ?Observer) !void {
        const width = self.commitRow().len;
        if (out.len != tokens.len) return error.InvalidShape;
        if (h_rows) |h| if (width == 0 or h.len != tokens.len * width) return error.InvalidShape;
        for (tokens, 0..) |token, i| {
            try self.step(token, self.verify_logits, observer);
            out[i] = argmax(self.verify_logits);
            if (h_rows) |h| @memcpy(h[i * width ..][0..width], self.commitRow());
        }
    }

    fn argmax(values: []const f32) u32 {
        var best: usize = 0;
        for (values, 0..) |v, i| {
            if (v > values[best]) best = i;
        }
        return @intCast(best);
    }

    pub fn sparkTarget(self: *const Runtime) dspark_runtime.Target {
        return .{ .view = self.view, .token_embedding = self.binding.token_embedding, .output = self.binding.output };
    }

    /// Advances the drafter over committed tokens: each commit row's keys
    /// and values enter its caches at the token's position, and the last
    /// row's context feature is carried. The accepted prefix ends at
    /// `state.position`; the caller has already `recover`ed the session.
    pub fn sparkCommit(self: *Runtime, tokens: []const u32, h_rows: []const f32) !void {
        const d = &(self.spark orelse return error.NoDraftBlock);
        if (h_rows.len != tokens.len * dspark.hidden_width) return error.InvalidShape;
        if (self.state.position < tokens.len) return error.InvalidShape;
        const start = self.state.position - tokens.len;
        for (0..tokens.len) |i| try d.commitRow(&self.state, self.draft_layer, start + i, h_rows[i * dspark.hidden_width ..][0..dspark.hidden_width]);
    }

    /// One block from `token` at the session position, then the greedy
    /// Markov chain; at most `max_proposals` drafts, none when the row
    /// before the position was never committed or the block's 8 rows do not
    /// fit in the context.
    pub fn sparkPropose(self: *Runtime, token: u32, out: []u32, stop: DraftStop) !usize {
        const d = &(self.spark orelse return error.NoDraftBlock);
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (!stop.valid()) return error.InvalidShape;
        const count: usize = @min(out.len, dspark.max_proposals);
        // A block that does not fit in the context drafts nothing.
        if (count == 0 or !d.ready(self.state.position) or self.state.position + dspark.block_size > self.state.capacity) return 0;
        try d.block(self.sparkTarget(), &self.state, self.draft_layer, token, self.state.position);
        return d.select(self.sparkTarget(), out[0..count], stop);
    }

    /// Runs the block from `token` at the session position without choosing:
    /// the caller walks its chain with `Draft.nextPosition`.
    pub fn sparkBlock(self: *Runtime, token: u32) !*dspark_runtime.Draft {
        const d = &(self.spark orelse return error.NoDraftBlock);
        if (token >= model.vocabulary) return error.InvalidTokenId;
        if (!d.ready(self.state.position)) return error.NoDraftContext;
        try d.block(self.sparkTarget(), &self.state, self.draft_layer, token, self.state.position);
        return d;
    }

    /// The contract value the engine holds, or null when no drafter is loaded.
    pub fn drafter(self: *Runtime) ?Drafter {
        if (self.spark == null) return null;
        return .{ .host = self, .hidden = dspark.hidden_width, .max_proposals = dspark.max_proposals, .propose_fn = proposeFn, .commit_fn = commitFn, .reset_fn = resetFn, .carried_fn = carriedFn, .bytes_fn = bytesFn };
    }
    fn proposeFn(host: *anyopaque, token: u32, out: []u32, stop: DraftStop) anyerror!usize {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return self.sparkPropose(token, out, stop);
    }
    fn commitFn(host: *anyopaque, tokens: []const u32, h_rows: []const f32) anyerror!void {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return self.sparkCommit(tokens, h_rows);
    }
    fn resetFn(host: *anyopaque) void {
        const self: *Runtime = @ptrCast(@alignCast(host));
        if (self.spark) |*d| d.reset();
    }
    fn carriedFn(host: *anyopaque) []f32 {
        const self: *Runtime = @ptrCast(@alignCast(host));
        return if (self.spark) |d| d.carried else &.{};
    }
    fn bytesFn(host: *anyopaque) usize {
        const self: *Runtime = @ptrCast(@alignCast(host));
        const d = self.spark orelse return 0;
        return d.bytes() + (self.capture.len + self.verify_logits.len) * @sizeOf(f32);
    }
};

test "the session layout: a window on sliding applications, a convolution history on each" {
    const all = layouts(.f32, 0);
    var sliding: usize = 0;
    for (all[0..model.block_count], 0..) |layout, il| {
        try std.testing.expectEqual(model.isGlobal(il), layout.attention.window == null);
        if (layout.attention.window != null) sliding += 1;
    }
    try std.testing.expectEqual(model.block_count - model.block_count / model.attention_period, sliding);
    for (all[model.block_count..]) |layout| try std.testing.expectEqual(3 * conv_channels, layout.recurrent.history);
    var state = try session.Session.init(std.testing.allocator, &all, 64, true);
    defer state.deinit();
    try std.testing.expect(state.hasRecurrent());
    try std.testing.expectError(error.RecurrentStateNotRewindable, state.rewindTo(0));
}

test "the session frees on every failed allocation" {
    try alloc_check.checkAll(std.testing.allocator, struct {
        fn f(gpa: std.mem.Allocator) !void {
            const all = layouts(.f32, 0);
            var state = try session.Session.init(gpa, &all, 4, true);
            state.deinit();
        }
    }.f, .{});
}
