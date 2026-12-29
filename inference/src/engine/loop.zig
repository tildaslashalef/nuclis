//! The prefill/decode loop over an opened `Engine`. `runLoop` is the
//! raw-token primitive (generate and the benchmarks); `complete` wraps it
//! with the profile's stream decoder and emits semantic events for agents.
//! The caller reaches in only through `Hooks` and the layer `Observer`.
//!
//! `runLoop` borrows the engine, the sampler, and caller-provided scratch
//! (`logits`, `candidates`, `generated`) and never allocates; `complete`
//! adds per-piece decoding scratch.
const std = @import("std");
const inference = @import("../root.zig");
const profiles = inference.profiles;
const Observer = inference.observer.Observer;
const Engine = @import("open.zig").Engine;
const speculative = @import("speculative.zig");
const max_draft_length = speculative.max_draft_length;
const Speculative = speculative.Speculative;
const SpeculativeScratch = speculative.SpeculativeScratch;
const draftsAt = speculative.draftsAt;
const speculativeBatch = speculative.speculativeBatch;
const commitKept = speculative.commitKept;
const recordRecovery = speculative.recordRecovery;
const ImagePrefill = @import("media.zig").ImagePrefill;

pub const StopReason = enum {
    eos,
    token_budget,
    context_limit,
    cancelled,
    failure,
};

/// One accepted length's recovery calls in a `Timing`: the accepted prefix
/// length is 1 (the seed alone) through `max_draft_length + 1` (every draft).
/// Full acceptance is counted too, with a zero replay.
pub const RecoverCall = struct {
    calls: usize = 0,
    rewind: std.Io.Duration = .zero,
    replay: std.Io.Duration = .zero,
};

/// Timings for one prefill+decode pass. Durations are wall clock from the
/// injected Io; GPU busy time comes from Metal timestamps when available.
pub const Timing = struct {
    prompt_tokens: usize = 0,
    generated_tokens: usize = 0,
    prefill: std.Io.Duration = .zero,
    /// Time to first token: from the first prompt step to the first sampled
    /// token, so it includes prefill.
    first_token: std.Io.Duration = .zero,
    /// From the first sampled token to the last: covers `generated_tokens - 1`
    /// model steps plus sampling.
    decode: std.Io.Duration = .zero,
    gpu_seconds: ?f64 = null,
    /// Present when the GPU partial top-k path sampled this run: how many
    /// tokens needed the full-logit fallback (see docs/engine/sampling.md).
    topk_fallbacks: ?usize = null,
    /// Speculative decoding: verify batches run, drafts accepted and
    /// proposed across them, and time spent in the model's `propose`,
    /// `verify`, the acceptance decision on the host (`accept`: the shaped
    /// distributions and draws of the sampled path), `recover`, and the
    /// drafter `commit` of the accepted prefix.
    speculative_steps: usize = 0,
    accepted_drafts: usize = 0,
    proposed_drafts: usize = 0,
    propose: std.Io.Duration = .zero,
    verify: std.Io.Duration = .zero,
    accept: std.Io.Duration = .zero,
    /// Every `recover` call, including the final one to the emitted count when
    /// a batch crosses the token budget; `recover_rewind` and `recover_replay`
    /// split it and `recover_by_length` attributes it.
    recover: std.Io.Duration = .zero,
    recover_rewind: std.Io.Duration = .zero,
    recover_replay: std.Io.Duration = .zero,
    recover_by_length: [max_draft_length + 2]RecoverCall = @splat(.{}),
    /// The verify batch's checkpoint copy, timed in `speculativeBatch`; no
    /// other field covers it.
    checkpoint: std.Io.Duration = .zero,
    commit: std.Io.Duration = .zero,
};

pub const Outcome = struct {
    stop: StopReason,
    timing: Timing,
    /// `complete` closed the reasoning at the budget (`CompletionBuffers.thinking_budget`).
    reasoning_cut: bool = false,
    /// Generated tokens `complete` decoded as reasoning.
    reasoning_tokens: usize = 0,
};

/// Callbacks observed by the loop. `prefill` runs once with the final prompt
/// logits before decoding; `token` runs for each generated token, including
/// the stop token, before the next step.
pub const Hooks = struct {
    context: *anyopaque,
    prefill: ?*const fn (*anyopaque, []const f32) anyerror!void = null,
    token: ?*const fn (*anyopaque, u32) anyerror!void = null,
    /// Runs after every completed model step (prompt and generated tokens)
    /// with the session position; interactive callers poll input and redraw here.
    step: ?*const fn (*anyopaque, usize) anyerror!void = null,
    /// Runs before every model step with the session position the step will
    /// occupy; trace writers name their per-layer files by it.
    before_step: ?*const fn (*anyopaque, usize) anyerror!void = null,
    /// Asked before each token the loop would sample, and before a
    /// speculative batch's correction (the one token of a batch not yet in
    /// the session): a token to emit in its place, or null to keep it.
    force: ?*const fn (*anyopaque) ?u32 = null,
    /// Points inside the prompt where the caller keeps the session's state.
    saves: ?Saves = null,
    /// A cancel abandons the step (`Model.abandon`) instead of resetting the
    /// session, for a caller that moves back to a state it kept.
    keep_cancelled: bool = false,
    /// Extra tokens past `limit` the decode loop may grant while `extend_budget`
    /// returns true (for example while an open tool call is still streaming).
    grace: usize = 0,
    extend_budget: ?*const fn (context: *anyopaque) bool = null,
};

/// Prompt offsets at which `runLoop` stops feeding and calls `save(context,
/// i)` with the session standing after `offsets[i]` prompt tokens, the
/// penalty history holding exactly those. Offsets ascend inside
/// `(0, tokens.len]`; an offset at `tokens.len` fires after the whole prompt
/// prefills and before the first generated token is fed. Refused with images
/// (`InvalidSaves`). A saved inner segment is fed by `prefill` (`commitPrompt`
/// when speculating), so the per-step hooks do not see its steps. A save
/// cannot fail the run: it keeps what it can.
pub const Saves = struct {
    offsets: []const usize,
    context: *anyopaque,
    save: *const fn (*anyopaque, usize) void,

    const Split = struct { inner: []const usize, end: ?usize };

    /// Validates `offsets` against `prompt_len` and separates an optional
    /// trailing save at `prompt_len` from inner segments that split prefill.
    fn split(self: Saves, prompt_len: usize) error{InvalidSaves}!Split {
        var prev: usize = 0;
        for (self.offsets, 0..) |offset, i| {
            if (offset <= prev or offset > prompt_len) return error.InvalidSaves;
            if (offset == prompt_len) {
                if (i + 1 != self.offsets.len) return error.InvalidSaves;
                return .{ .inner = self.offsets[0..i], .end = i };
            }
            prev = offset;
        }
        return .{ .inner = self.offsets, .end = null };
    }
};

test "Saves.split accepts ascending offsets in (0, prompt_len] and separates a prompt-end save" {
    const noop = struct {
        fn call(_: *anyopaque, _: usize) void {}
    }.call;
    var dummy: u8 = 0;
    const end_only = try (Saves{ .offsets = &.{10}, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqual(@as(usize, 0), end_only.inner.len);
    try std.testing.expectEqual(@as(?usize, 0), end_only.end);

    const both = try (Saves{ .offsets = &.{ 4, 10 }, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqualSlices(usize, &.{4}, both.inner);
    try std.testing.expectEqual(@as(?usize, 1), both.end);

    const inner_only = try (Saves{ .offsets = &.{ 4, 7 }, .context = &dummy, .save = noop }).split(10);
    try std.testing.expectEqualSlices(usize, &.{ 4, 7 }, inner_only.inner);
    try std.testing.expectEqual(@as(?usize, null), inner_only.end);

    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{0}, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{11}, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 5, 5 }, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 10, 10 }, .context = &dummy, .save = noop }).split(10));
    try std.testing.expectError(error.InvalidSaves, (Saves{ .offsets = &.{ 7, 4 }, .context = &dummy, .save = noop }).split(10));
}

fn forcedToken(hooks: ?Hooks) ?u32 {
    const h = hooks orelse return null;
    const call = h.force orelse return null;
    return call(h.context);
}

/// Extends `ceiling` by `step` (capped at `hard_cap`) when `count` reached it
/// and the caller's `extend_budget` hook asks to keep going (for an open tool
/// call). Returns true while decoding may continue past `count`.
fn extendLimit(count: usize, ceiling: *usize, hard_cap: usize, step: usize, hooks: ?Hooks) bool {
    if (count < ceiling.*) return true;
    if (ceiling.* >= hard_cap) return false;
    const h = hooks orelse return false;
    const ask = h.extend_budget orelse return false;
    if (!ask(h.context)) return false;
    ceiling.* = @min(hard_cap, ceiling.* + @max(step, 1));
    return count < ceiling.*;
}

test "extendLimit extends up to hard_cap while the hook asks and stops once it declines" {
    const State = struct {
        open: bool = true,
        tail: usize = 0,
        fn ask(ctx: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.open) {
                self.tail = 2;
                return true;
            }
            if (self.tail > 0) {
                self.tail -= 1;
                return true;
            }
            return false;
        }
    };
    var st: State = .{};
    const hooks: Hooks = .{ .context = &st, .grace = 10, .extend_budget = State.ask };
    var ceiling: usize = 8;
    try std.testing.expect(extendLimit(7, &ceiling, 18, 1, hooks));
    try std.testing.expectEqual(@as(usize, 8), ceiling);
    // Open call at limit extends ceiling.
    try std.testing.expect(extendLimit(8, &ceiling, 18, 4, hooks));
    try std.testing.expectEqual(@as(usize, 12), ceiling);
    // Call closes: allows the short EOS tail, then stops.
    st.open = false;
    try std.testing.expect(extendLimit(12, &ceiling, 18, 1, hooks));
    try std.testing.expect(extendLimit(13, &ceiling, 18, 1, hooks));
    try std.testing.expect(!extendLimit(14, &ceiling, 18, 1, hooks));
    // Hard cap always stops.
    st.open = true;
    ceiling = 18;
    try std.testing.expect(!extendLimit(18, &ceiling, 18, 4, hooks));
}

/// Caller-owned sampling scratch and request mode. The effort must match
/// the prompt's render: off, the completion never starts in reasoning;
/// otherwise the prompt's tail decides whether the channel is open.
pub const CompletionBuffers = struct {
    logits: []f32,
    candidates: []inference.sampling.Candidate,
    generated: []u32,
    effort: profiles.Effort,
    /// The most reasoning tokens the completion may spend before `complete`
    /// ends the reasoning itself: the bracket grammar's close token, or the
    /// channel grammar's end of message inside a `to=self` body. Null for no cap.
    thinking_budget: ?usize = null,
    /// States the caller keeps inside the prompt (`Saves`).
    saves: ?Saves = null,
    /// See `Hooks.keep_cancelled`.
    keep_cancelled: bool = false,
    /// Extra tokens past `limit` granted while an open tool call is streaming
    /// (plus a short tail so the stop token can follow the closing marker).
    tool_grace: usize = 0,
    /// Offered tool definitions borrowed for the duration of `complete`, used
    /// by profiles with schema-aware tool call parsers.
    tools: []const profiles.ToolDefinition = &.{},
};

/// Completes a rendered prompt as semantic events. `sink.send(Event)` is a
/// synchronous, fallible call; borrowed text expires when it returns. The
/// observer retains cancellation/progress without introducing logit readback.
/// A successful call emits exactly one final stop, including cancellation;
/// an inference or sink error propagates without a fabricated successful stop.
/// `runLoop` remains the raw-token primitive used by generate and benchmarks.
pub fn complete(
    eng: *Engine,
    tokens: []const u32,
    limit: usize,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    settings: Speculative,
    buffers: CompletionBuffers,
    images: ?ImagePrefill,
    observer: ?Observer,
    sink: anytype,
) !Outcome {
    if (limit > buffers.generated.len) return error.InvalidGenerationBudget;
    const profile = eng.profile orelse return error.UnsupportedPromptTemplate;
    const Bridge = struct {
        eng: *Engine,
        decoder: profiles.stream.Decoder,
        sink: @TypeOf(sink),
        budget: ?usize,
        reasoning: usize = 0,
        cut: bool = false,
        /// The token due right after a forced close (`Markers.close_trail`).
        trail: ?u32 = null,
        /// Tokens still granted after an in-tool grace call closes so EOS can emit.
        tool_grace_tail: usize = 0,

        fn extendBudget(context: *anyopaque) bool {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.decoder.in_tool) {
                self.tool_grace_tail = 8;
                return true;
            }
            if (self.tool_grace_tail > 0) {
                self.tool_grace_tail -= 1;
                return true;
            }
            return false;
        }

        fn token(context: *anyopaque, id: u32) !void {
            const self: *@This() = @ptrCast(@alignCast(context));
            // The trail is due only at the position right after the close;
            // a speculative batch may have written past it.
            if (id != self.decoder.markers.close) self.trail = null;
            if (self.eng.isStop(id)) return;
            if (self.decoder.thinking and !self.decoder.in_header) self.reasoning += 1;
            const piece = try inference.bpe.decode(self.eng.alloc, self.eng.vocab, &.{id}, true, .{});
            defer self.eng.alloc.free(piece);
            try self.decoder.feed(id, piece, self.sink);
        }

        /// The reasoning's own ending once it has spent its budget, never
        /// inside a call or a header being written; again each time the
        /// model reopens its reasoning, so a reopen past the budget is an
        /// empty block rather than unbounded thought. A channel message
        /// ends with `eom`, which is not a stop token.
        fn force(context: *anyopaque) ?u32 {
            const self: *@This() = @ptrCast(@alignCast(context));
            if (self.trail) |t| {
                self.trail = null;
                return t;
            }
            const forced = self.decoder.cutToken(self.reasoning, self.budget orelse return null) orelse return null;
            self.cut = true;
            if (forced == self.decoder.markers.close) self.trail = self.decoder.markers.close_trail;
            return forced;
        }
    };
    var bridge: Bridge = .{ .eng = eng, .decoder = try profile.decoderWithTools(eng.alloc, eng.vocab, buffers.effort, tokens, buffers.tools), .sink = sink, .budget = buffers.thinking_budget };
    defer bridge.decoder.deinit();
    var outcome = try runLoop(eng, tokens, limit, sampler, history, settings, images, buffers.logits, buffers.candidates, buffers.generated, observer, .{
        .context = &bridge,
        .token = Bridge.token,
        .force = Bridge.force,
        .saves = buffers.saves,
        .keep_cancelled = buffers.keep_cancelled,
        .grace = buffers.tool_grace,
        .extend_budget = if (buffers.tool_grace > 0) Bridge.extendBudget else null,
    });
    outcome.reasoning_cut = bridge.cut;
    outcome.reasoning_tokens = bridge.reasoning;
    try bridge.decoder.end(outcome, sink);
    return outcome;
}

/// Returns an attention-only model to the state after `position` tokens,
/// `last` being the one fed at `position - 1`. A loaded drafter keeps its
/// pending row outside the session, so the session moves back one more and
/// `last` is re-fed through `commitPrompt` (one step).
/// `RecurrentStateNotRewindable` on a recurrent model.
pub fn rewindSession(eng: *Engine, position: usize, last: u32) !void {
    if (position == 0) return error.RewindOutOfRange;
    if (eng.model.drafter() == null) return eng.model.rewindTo(position);
    try eng.model.rewindTo(position - 1);
    try commitPrompt(eng, &.{last}, null, null);
}

/// Commits a prompt to the loaded drafter: the target consumes it in
/// the plan's chunks and the block's cache is filled from the target
/// hidden of every committed position, so the drafter can `propose` from
/// after the last token. `logits`, when given, receives the last chunk's
/// last-token logits. Requires a loaded drafter and its scratch.
pub fn commitPrompt(eng: *Engine, tokens: []const u32, logits: ?[]f32, observer: ?Observer) !void {
    const drafter = eng.model.drafter() orelse return error.NoDrafter;
    const s = &(eng.spec orelse return error.NoSpeculativeScratch);
    if (eng.model.canCommitPromptGrouped(tokens.len, observer)) {
        return eng.model.prefillCommitDraft(tokens, logits, s.hidden, observer);
    }
    // `prefill` reports progress per internal chunk; strip it here so the
    // caller sees one cumulative position for the whole prompt.
    const inner: ?Observer = if (observer) |o| .{ .context = o.context, .check = o.check, .layer = o.layer } else null;
    var offset: usize = 0;
    while (offset < tokens.len) {
        const count = @min(tokens.len - offset, s.hidden.len / drafter.hidden);
        const chunk = tokens[offset..][0..count];
        const hidden = s.hidden[0 .. count * drafter.hidden];
        try eng.model.prefill(chunk, if (offset + count == tokens.len) logits else null, null, null, null, hidden, inner);
        try eng.model.commitDraft(chunk, hidden);
        offset += count;
        if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = offset, .target = tokens.len });
    }
}

/// Shared prefill/decode loop. Prompt token IDs must fit the session; the
/// loop stops at EOS, the token budget, the context limit, or cancellation.
/// A cancelled step poisons the session; the loop resets it so the engine is
/// immediately reusable (or abandons the step, `Hooks.keep_cancelled`), and
/// reports `cancelled` with the tokens completed.
///
/// `history` mirrors the session for the sampler's penalties: the loop
/// observes every prompt token once the prefill completes and every
/// generated token as it is chosen, and resets it whenever it resets the
/// session. Required when a penalty is active; a caller that never uses
/// penalties may pass null.
pub fn runLoop(
    eng: *Engine,
    prompt: []const u32,
    limit: usize,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    settings: Speculative,
    images: ?ImagePrefill,
    logits: []f32,
    candidates: []inference.sampling.Candidate,
    generated: []u32,
    observer: ?Observer,
    hooks: ?Hooks,
) !Outcome {
    const io = eng.io;
    if (sampler.options.penaltiesActive() and history == null) return error.HistoryRequired;
    if (settings.draft_length > max_draft_length) return error.InvalidDraftLength;
    const drafter = eng.model.drafter();
    // Speculation batches the step, so the per-token GPU greedy/top-k
    // shortcuts are off while it runs and the loop materializes every seed's
    // logits. A per-layer observer is a per-token contract and disables it.
    const can_speculate = settings.enabled and draftsAt(settings.max_position, eng.model.session().position + prompt.len) and drafter != null and (observer == null or observer.?.layer == null);
    // The loaded family's block, not the host maximum, is the effective cap.
    if (can_speculate and settings.draft_length > drafter.?.max_proposals) return error.InvalidDraftLength;
    // Greedy acceptance compares the target's argmax without penalties, so a
    // penalized greedy run takes the sampled path (its point masses).
    const greedy_verify = sampler.options.temperature == 0 and !sampler.options.penaltiesActive();
    var timing: Timing = .{ .prompt_tokens = prompt.len };
    const gpu_before = eng.gpuSeconds();
    const prefill_start = std.Io.Clock.awake.now(io);
    // Active penalties are the executor's on the GPU (one `nu_penalize`
    // dispatch before selection, so the readback is the vector the sampler
    // would sort); the CPU reference leaves them to the sampler. An executor
    // that cannot apply them keeps both GPU selection paths off, exactly as
    // before (see docs/engine/sampling.md).
    const penalties: ?inference.sampling.Penalties = if (sampler.options.penaltiesActive()) .{
        .history = history orelse return error.HistoryRequired,
        .repetition = sampler.options.repetition_penalty,
        .presence = sampler.options.presence_penalty,
    } else null;
    // Greedy decoding on the GPU selects the token without reading back
    // logits, and eligible sampling reads back only the partial top-k;
    // callers that need logits still receive them.
    const gpu_greedy = !can_speculate and sampler.options.temperature == 0 and eng.model.supportsGpuArgmax() and
        (penalties == null or eng.model.supportsGpuPenalties()) and !hooks_need_logits(hooks);
    const gpu_topk = !can_speculate and !gpu_greedy and sampler.gpuEligible() and eng.model.supportsGpuTopK() and
        (penalties == null or eng.model.supportsGpuPenalties()) and !hooks_need_logits(hooks);
    if (gpu_topk) timing.topk_fallbacks = 0;
    const spec: ?*SpeculativeScratch = if (can_speculate and images == null) &(eng.spec orelse return error.NoSpeculativeScratch) else null;
    // The saved segments first; the rest is the prompt the paths below feed.
    var tokens = prompt;
    var end_save: ?usize = null;
    if (hooks) |h| if (h.saves) |saves| {
        if (images != null and saves.offsets.len != 0) return error.InvalidSaves;
        const plan = try saves.split(prompt.len);
        end_save = plan.end;
        var start: usize = 0;
        for (plan.inner, 0..) |offset, i| {
            const segment = prompt[start..offset];
            if (history) |hist| for (segment) |token| try hist.observe(token);
            const fed = if (spec != null) commitPrompt(eng, segment, null, observer) else eng.model.prefill(segment, null, null, null, null, null, observer);
            fed catch |err| switch (err) {
                error.Cancelled => {
                    cancelAll(eng, history, hooks);
                    timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                    return .{ .stop = .cancelled, .timing = timing };
                },
                else => return err,
            };
            saves.save(saves.context, i);
            start = offset;
        }
        tokens = prompt[start..];
    };
    // The history is what the penalties read, so it must already hold the
    // whole prompt when the prefill computes the GPU's first selection; on
    // the CPU paths the sampler reads it only after the prefill completes.
    if (history) |h| for (tokens) |token| try h.observe(token);
    var chosen: u32 = 0;
    var top: inference.sampling.TopK = .{ .temperature = sampler.options.temperature };
    const want_logits = !gpu_greedy and !gpu_topk;
    const vocabulary = logits.len;
    if (images) |img| {
        // The vision prefill substitutes the projector's rows for the span's
        // placeholders and gives every row its M-RoPE position; speculation is
        // off on this path.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        eng.model.prefillVision(tokens, img.spans, img.features, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else if (spec != null) {
        // Speculation commits the prompt to the drafter too: the block's cache
        // is filled from the target hidden of every committed position, not
        // just the accepted drafts. The last chunk's logits seed decoding.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        commitPrompt(eng, tokens, if (want_logits) logits else null, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else if (eng.model.chunkedPrefill(observer)) {
        // One prefill call for the whole prompt; the per-token hooks fire once.
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        eng.model.prefill(tokens, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, null, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    } else for (tokens, 0..) |token, i| {
        if (hooks) |h| if (h.before_step) |call| try call(h.context, eng.model.session().position);
        const last = i + 1 == tokens.len;
        eng.model.step(token, if (last and want_logits) logits else null, if (last and gpu_greedy) &chosen else null, if (last and gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
                return .{ .stop = .cancelled, .timing = timing };
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
        // Token by token here (the CPU reference, or a GPU run with a layer
        // observer); the chunked path reports from inside the plan.
        if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .prefill, .position = i + 1, .target = tokens.len });
    }
    timing.prefill = prefill_start.durationTo(std.Io.Clock.awake.now(io));
    if (end_save) |i| if (hooks) |h| if (h.saves) |saves| saves.save(saves.context, i);
    if (hooks) |h| if (h.prefill) |call| try call(h.context, logits);
    var decode_start = std.Io.Clock.awake.now(io);
    var count: usize = 0;
    var ceiling = limit;
    const hard_cap = @min(generated.len, limit +| (if (hooks) |h| h.grace else 0));
    const grace_step: usize = if (spec != null) @max(settings.draft_length, 1) else 1;
    var stop: StopReason = .token_budget;
    // A batch's correction: already chosen and emitted, it seeds the next
    // batch without being sampled or emitted again. `next_proposed` carries
    // the count already proposed into `s.drafts` when the previous batch used
    // the fused `recoverCommitPropose` command buffer.
    var seed: ?u32 = null;
    var next_proposed: ?usize = null;
    while (count < ceiling) {
        var token: u32 = undefined;
        if (seed) |carried| {
            token = carried;
            seed = null;
        } else {
            next_proposed = null;
            token = if (forcedToken(hooks)) |f| f else if (gpu_greedy) chosen else if (gpu_topk) (try sampler.selectFrom(&top, candidates)) orelse blk: {
                // The readback could not decide exactly (nucleus beyond the
                // readback, a borderline denominator, or a non-finite logit):
                // read the full logits and take the reference path. With
                // penalties active the retained vector is already penalized
                // (it fed the readback), so the sampler must not apply them
                // again.
                timing.topk_fallbacks.? += 1;
                try eng.model.readLogits(logits);
                break :blk try sampler.select(logits, candidates, if (penalties != null) null else history);
            } else try sampler.select(logits, candidates, history);
            generated[count] = token;
            count += 1;
            if (history) |h| try h.observe(token);
            if (count == 1) {
                decode_start = std.Io.Clock.awake.now(io);
                timing.first_token = prefill_start.durationTo(decode_start);
            }
            if (hooks) |h| if (h.token) |call| try call(h.context, token);
            if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .decode, .position = count, .target = ceiling });
            if (eng.isStop(token)) {
                stop = .eos;
                break;
            }
            if (!extendLimit(count, &ceiling, hard_cap, grace_step, hooks)) break;
            if (eng.model.session().position >= eng.model.session().capacity) {
                stop = .context_limit;
                break;
            }
        }
        const position = eng.model.session().position;
        if (spec) |s| if (position + 1 < eng.model.session().capacity) {
            const room = eng.model.session().capacity - position - 1;
            const k = @min(settings.draft_length, @min(room, ceiling - count));
            const pre_proposed = next_proposed;
            next_proposed = null;
            if (hooks) |h| if (h.before_step) |call| try call(h.context, position);
            var result = speculativeBatch(eng, sampler, history, observer, s, token, k, pre_proposed, settings.stop, greedy_verify, vocabulary, drafter.?) catch |err| switch (err) {
                // A cancelled batch poisons the session exactly as a cancelled
                // step does; the loop resets it and reports cancellation.
                error.Cancelled => {
                    cancelAll(eng, history, hooks);
                    stop = .cancelled;
                    break;
                },
                else => return err,
            };
            timing.speculative_steps += 1;
            timing.accepted_drafts += result.accepted;
            timing.proposed_drafts += result.proposed;
            timing.topk_fallbacks = (timing.topk_fallbacks orelse 0) + result.fallbacks;
            timing.propose = .{ .nanoseconds = timing.propose.nanoseconds + result.propose.nanoseconds };
            timing.verify = .{ .nanoseconds = timing.verify.nanoseconds + result.verify.nanoseconds };
            timing.accept = .{ .nanoseconds = timing.accept.nanoseconds + result.accept.nanoseconds };
            timing.checkpoint = .{ .nanoseconds = timing.checkpoint.nanoseconds + result.checkpoint.nanoseconds };
            // The accepted drafts and the correction go through the ordinary
            // per-token checks in order; the correction is the next batch's
            // seed, so it is not sampled again. Recovery is deferred until
            // after this cut so a stop/budget/force cut still replays directly
            // from the verify tape without a rewind + full prefill.
            @memcpy(s.choices[0..result.accepted], s.drafts[0..result.accepted]);
            s.choices[result.accepted] = result.correction;
            const extras = s.choices[0 .. result.accepted + 1];
            var kept: usize = extras.len;
            var broke = false;
            // A forced token may replace an accepted draft as well as the
            // correction: it then ends the batch and seeds the next one.
            var forced_at: ?usize = null;
            for (extras, 0..) |*slot, i| {
                if (forcedToken(hooks)) |f| {
                    slot.* = f;
                    result.correction = f;
                    if (i < result.accepted) forced_at = i;
                }
                const extra = slot.*;
                generated[count] = extra;
                count += 1;
                if (history) |h| try h.observe(extra);
                if (hooks) |h| if (h.token) |call| try call(h.context, extra);
                if (observer) |o| if (o.progress) |call| try call(o.context, .{ .phase = .decode, .position = count, .target = ceiling });
                if (eng.isStop(extra)) {
                    stop = .eos;
                    kept = i;
                    broke = true;
                    break;
                }
                if (!extendLimit(count, &ceiling, hard_cap, grace_step, hooks)) {
                    stop = .token_budget;
                    kept = i;
                    broke = true;
                    break;
                }
                if (forced_at != null) break;
            }
            const kept_rows = 1 + ((if (broke) (if (kept < result.accepted) kept else null) else forced_at) orelse result.accepted);
            const next_pos = position + kept_rows;
            const can_fuse_next = !broke and next_pos + 1 < eng.model.session().capacity and
                eng.model.supportsRecoverCommitPropose() and eng.model.session().pending_rows > 0;
            const next_k: usize = if (can_fuse_next) @min(settings.draft_length, @min(eng.model.session().capacity - next_pos - 1, ceiling - count)) else 0;
            if (can_fuse_next and next_k > 0) {
                const rcp_start = std.Io.Clock.awake.now(eng.io);
                next_proposed = try eng.model.recoverCommitPropose(kept_rows, result.correction, s.drafts[0..next_k], settings.stop);
                const rcp_dur = rcp_start.durationTo(std.Io.Clock.awake.now(eng.io));
                timing.propose = .{ .nanoseconds = timing.propose.nanoseconds + rcp_dur.nanoseconds };
                recordRecovery(&timing, kept_rows, .zero, .{});
                if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
            } else {
                const recover_start = std.Io.Clock.awake.now(eng.io);
                const split = try eng.model.recover(eng.io, s.tokens[0..kept_rows]);
                recordRecovery(&timing, kept_rows, recover_start.durationTo(std.Io.Clock.awake.now(eng.io)), split);
                if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
                const committed = try commitKept(eng, s, kept_rows, drafter.?.hidden);
                timing.commit = .{ .nanoseconds = timing.commit.nanoseconds + committed.nanoseconds };
            }
            if (broke) break;
            if (eng.model.session().position >= eng.model.session().capacity) {
                stop = .context_limit;
                break;
            }
            seed = result.correction;
            continue;
        };
        if (hooks) |h| if (h.before_step) |call| try call(h.context, position);
        eng.model.step(token, if (want_logits) logits else null, if (gpu_greedy) &chosen else null, if (gpu_topk) &top else null, penalties, observer) catch |err| switch (err) {
            error.Cancelled => {
                cancelAll(eng, history, hooks);
                stop = .cancelled;
                break;
            },
            else => return err,
        };
        if (hooks) |h| if (h.step) |call| try call(h.context, eng.model.session().position);
    }
    timing.decode = decode_start.durationTo(std.Io.Clock.awake.now(io));
    timing.generated_tokens = count;
    if (eng.gpuSeconds()) |after| timing.gpu_seconds = after - (gpu_before orelse 0);
    return .{ .stop = stop, .timing = timing };
}

/// The session and its token history are reset together: the history is
/// meaningful only as a mirror of what the session has consumed.
/// A cancelled step's cleanup: the reset, or `Model.abandon` when the
/// caller keeps a state to move back to (`Hooks.keep_cancelled`).
fn cancelAll(eng: *Engine, history: ?*inference.sampling.History, hooks: ?Hooks) void {
    if (hooks) |h| if (h.keep_cancelled) {
        eng.model.abandon();
        if (history) |hist| hist.reset();
        return;
    };
    resetAll(eng, history);
}

fn resetAll(eng: *Engine, history: ?*inference.sampling.History) void {
    eng.model.reset();
    if (eng.model.drafter()) |d| d.reset();
    if (history) |h| h.reset();
}

fn hooks_need_logits(hooks: ?Hooks) bool {
    return if (hooks) |h| h.prefill != null else false;
}
