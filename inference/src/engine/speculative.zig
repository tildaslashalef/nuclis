//! Speculative decoding in the engine: the host bounds and runtime settings,
//! the scratch a loaded drafter needs, and one verify batch (propose,
//! checkpoint, verify, accept). `runLoop` drives the batches and cuts them
//! at a stop or a forced token; the acceptance rule itself is
//! `inference.speculative` (docs/spec.md § Speculative decoding).
const std = @import("std");
const inference = @import("../root.zig");
const Observer = inference.observer.Observer;
const Model = @import("model.zig").Model;
const VerifyOutput = @import("model.zig").VerifyOutput;
const Engine = @import("open.zig").Engine;
const Timing = @import("loop.zig").Timing;

/// The host bound on a draft block, above every shipped family's declared
/// proposal count (7). The static configuration and flag validation use it;
/// the effective bound of a loaded drafter is its own `max_proposals`, which
/// `runLoop` enforces (docs/spec.md § Speculative decoding).
pub const max_draft_length = 15;

/// The drafter's proposal threshold: a position whose top candidate's
/// probability falls below it stops the chain (the position itself is still
/// proposed). 0 proposes every requested position. Chosen from the
/// `--draft-stats` p_max bins: below 0.7 the drafts' acceptance measured
/// 14–22 %, while stopping there trims ~38 % of prose's proposed positions
/// and improves its decode rate; the adaptive-length half of the policy
/// closed negative and is not shipped. Not exposed, like the acceptance rule
/// and the recovery scheme.
pub const draft_p_min: f32 = 0.7;

/// The chain's stop when the draft file's verdict names none.
pub const draft_stop: inference.draft.Stop = .{ .p_min = draft_p_min };

/// Runtime speculative settings, resolved by the caller from the
/// configuration file and flags. `enabled` alone does nothing without a
/// loaded drafter.
pub const Speculative = struct {
    enabled: bool = false,
    draft_length: usize = 0,
    /// Where the drafter's chain stops: the draft file's verdict, else
    /// `draft_stop`; `bench --draft-p-min` and `--draft-chain-min` override it.
    stop: inference.draft.Stop = draft_stop,
    /// The session position drafting stops at: a run whose prompt reaches it
    /// decodes plainly; one that starts below drafts to its end. Null drafts
    /// at any depth.
    max_position: ?usize = null,
};

/// Engine-owned scratch for the speculative step, sized once when a drafter is
/// loaded: the proposed drafts, the target rows and hidden of a verify batch,
/// and the candidate buffer `distribution` writes. `runLoop` borrows it; it is
/// freed with the engine.
pub const SpeculativeScratch = struct {
    drafts: []u32,
    rows: []f32,
    tops: []inference.sampling.TopK,
    hidden: []f32,
    tokens: []u32,
    choices: []u32,
    p: []inference.sampling.Candidate,

    pub fn init(alloc: std.mem.Allocator, vocabulary: usize, hidden_width: usize, proposals: usize, chunk: usize) !SpeculativeScratch {
        const rows = proposals + 1;
        const drafts = try alloc.alloc(u32, proposals);
        errdefer alloc.free(drafts);
        const logits = try alloc.alloc(f32, rows * vocabulary);
        errdefer alloc.free(logits);
        const tops = try alloc.alloc(inference.sampling.TopK, rows);
        errdefer alloc.free(tops);
        // The prompt commit harvests a full prefill chunk's hidden rows at
        // once; the verify batch uses only the first `rows` of it.
        const hidden = try alloc.alloc(f32, @max(chunk, rows) * hidden_width);
        errdefer alloc.free(hidden);
        const tokens = try alloc.alloc(u32, rows);
        errdefer alloc.free(tokens);
        const choices = try alloc.alloc(u32, rows);
        errdefer alloc.free(choices);
        const p = try alloc.alloc(inference.sampling.Candidate, vocabulary);
        errdefer alloc.free(p);
        return .{ .drafts = drafts, .rows = logits, .tops = tops, .hidden = hidden, .tokens = tokens, .choices = choices, .p = p };
    }
    pub fn deinit(self: *SpeculativeScratch, alloc: std.mem.Allocator) void {
        alloc.free(self.drafts);
        alloc.free(self.rows);
        alloc.free(self.tops);
        alloc.free(self.hidden);
        alloc.free(self.tokens);
        alloc.free(self.choices);
        alloc.free(self.p);
        self.* = undefined;
    }
};

/// Whether a run whose prompt ends at `prompt_end` drafts under the cap. The
/// decision is the run's: a mid-run switch would sample every later token
/// from full logits, slower than a plain run, so a run that starts below the
/// cap drafts to its end.
pub fn draftsAt(max_position: ?usize, prompt_end: usize) bool {
    return if (max_position) |cap| prompt_end < cap else true;
}

test "a run drafts only when its prompt ends below the cap" {
    try std.testing.expect(draftsAt(null, 1 << 20));
    try std.testing.expect(draftsAt(32768, 32767));
    try std.testing.expect(!draftsAt(32768, 32768));
    try std.testing.expect(!draftsAt(32768, 65407));
}

/// The accepted length, the model's next token, and the timings of one verify
/// batch: `recover_split` carries the copy/replay split of `recover`, and
/// `fallbacks` counts sampled rows whose readback could not decide.
const BatchResult = struct { accepted: usize, correction: u32, proposed: usize, fallbacks: usize, propose: std.Io.Duration, verify: std.Io.Duration, accept: std.Io.Duration, recover: std.Io.Duration, recover_split: Model.Recovery, checkpoint: std.Io.Duration };

/// Proposes `k` drafts from `seed_token`, checkpoints, verifies `[seed] ++
/// drafts` on the main model, accepts the longest prefix (greedy: the row's
/// argmax equals the draft; sampled: the row's own draw equals the draft),
/// and recovers the session to the accepted prefix. The caller emits the
/// accepted drafts and the correction, cuts the batch at a stop or a forced
/// token, and then advances the drafter over what it kept (`commitKept`). A
/// `k` of 0 still runs the single-token batch so the drafter's cache stays
/// aligned with the committed token.
pub fn speculativeBatch(
    eng: *Engine,
    sampler: *inference.sampling.Sampler,
    history: ?*inference.sampling.History,
    observer: ?Observer,
    s: *SpeculativeScratch,
    seed_token: u32,
    k: usize,
    pre_proposed: ?usize,
    stop: inference.draft.Stop,
    greedy: bool,
    vocabulary: usize,
    drafter: inference.draft.Drafter,
) !BatchResult {
    var propose: std.Io.Duration = .zero;
    const n: usize = if (pre_proposed) |p| @min(p, k) else blk: {
        const propose_start = std.Io.Clock.awake.now(eng.io);
        const count = try eng.model.propose(seed_token, s.drafts[0..k], stop);
        propose = propose_start.durationTo(std.Io.Clock.awake.now(eng.io));
        break :blk count;
    };
    const checkpoint_start = std.Io.Clock.awake.now(eng.io);
    try eng.model.checkpointForVerify();
    const checkpoint = checkpoint_start.durationTo(std.Io.Clock.awake.now(eng.io));
    s.tokens[0] = seed_token;
    @memcpy(s.tokens[1 .. 1 + n], s.drafts[0..n]);
    const batch = s.tokens[0 .. 1 + n];
    const hidden = s.hidden[0 .. (1 + n) * drafter.hidden];
    var result: BatchResult = .{ .accepted = 0, .correction = 0, .proposed = n, .fallbacks = 0, .propose = propose, .verify = .zero, .accept = .zero, .recover = .zero, .recover_split = .{}, .checkpoint = checkpoint };
    const verify_start = std.Io.Clock.awake.now(eng.io);
    if (greedy) {
        try eng.model.verifyGreedy(batch, s.choices[0 .. 1 + n], hidden, observer);
        const accept_start = std.Io.Clock.awake.now(eng.io);
        result.verify = verify_start.durationTo(accept_start);
        while (result.accepted < n and s.choices[result.accepted] == s.drafts[result.accepted]) result.accepted += 1;
        result.correction = s.choices[result.accepted];
        result.accept = accept_start.durationTo(std.Io.Clock.awake.now(eng.io));
    } else {
        // A sampled batch whose options are eligible reads back each row's
        // partial top-k instead of the full vocabulary; the penalties, when
        // active, are applied by the sampler on those candidates with the
        // live history (which the accepted drafts advance), and a row the
        // readback cannot decide falls back to its full logits below.
        const use_topk = sampler.gpuEligible() and eng.model.supportsVerifyTopK();
        const out: VerifyOutput = if (use_topk) .{ .topk = s.tops[0 .. 1 + n] } else .{ .rows = s.rows[0 .. (1 + n) * vocabulary] };
        if (use_topk) {
            for (s.tops[0 .. 1 + n]) |*top| top.* = .{ .temperature = sampler.options.temperature };
        }
        try eng.model.verify(batch, vocabulary, out, hidden, observer);
        const accept_start = std.Io.Clock.awake.now(eng.io);
        result.verify = verify_start.durationTo(accept_start);
        // Row `i`'s shaped distribution sees the accepted drafts before it
        // through the history; its own draw is the draft when they agree and
        // the correction otherwise, so every emitted token is a target draw.
        var rejected = false;
        while (result.accepted < n) {
            const i = result.accepted;
            const row = s.rows[i * vocabulary ..][0..vocabulary];
            const drawn: ?u32 = if (use_topk) try sampler.selectFromHistory(&s.tops[i], s.p, history) else null;
            var verdict: inference.speculative.Verdict = undefined;
            if (drawn) |token| {
                verdict = if (token == s.drafts[i]) .accepted else .{ .correction = token };
            } else {
                if (use_topk) {
                    result.fallbacks += 1;
                    try eng.model.readVerifyRow(i, row);
                }
                const p = try sampler.distribution(row, s.p, history);
                verdict = inference.speculative.decide(sampler, p, s.drafts[i]);
            }
            switch (verdict) {
                .accepted => {
                    if (history) |h| try h.observe(s.drafts[i]);
                    result.accepted += 1;
                },
                .correction => |token| {
                    result.correction = token;
                    rejected = true;
                    break;
                },
            }
        }
        if (!rejected) {
            const row = s.rows[n * vocabulary ..][0..vocabulary];
            const drawn: ?u32 = if (use_topk) try sampler.selectFromHistory(&s.tops[n], s.p, history) else null;
            if (drawn) |token| {
                result.correction = token;
            } else {
                if (use_topk) {
                    result.fallbacks += 1;
                    try eng.model.readVerifyRow(n, row);
                }
                const p = try sampler.distribution(row, s.p, history);
                result.correction = inference.speculative.draw(sampler, p);
            }
        }
        result.accept = accept_start.durationTo(std.Io.Clock.awake.now(eng.io));
    }
    return result;
}

/// Advances the drafter over the batch's first `kept` rows, the seed and the
/// drafts the loop emitted, once a stop or a forced token has cut the batch
/// where it will: committing rows the session then drops would leave the
/// drafter's carried row ahead of it. Returns the time spent.
pub fn commitKept(eng: *Engine, s: *SpeculativeScratch, kept: usize, hidden: usize) !std.Io.Duration {
    const commit_start = std.Io.Clock.awake.now(eng.io);
    try eng.model.commitDraft(s.tokens[0..kept], s.hidden[0 .. kept * hidden]);
    return commit_start.durationTo(std.Io.Clock.awake.now(eng.io));
}

/// Attributes one `recover` call to the run's timing: the aggregate, the
/// copy/replay split, and the accepted length's cell.
pub fn recordRecovery(timing: *Timing, accepted_len: usize, total: std.Io.Duration, split: Model.Recovery) void {
    std.debug.assert(accepted_len > 0 and accepted_len < timing.recover_by_length.len);
    timing.recover = .{ .nanoseconds = timing.recover.nanoseconds + total.nanoseconds };
    timing.recover_rewind = .{ .nanoseconds = timing.recover_rewind.nanoseconds + split.rewind.nanoseconds };
    timing.recover_replay = .{ .nanoseconds = timing.recover_replay.nanoseconds + split.replay.nanoseconds };
    const cell = &timing.recover_by_length[accepted_len];
    cell.calls += 1;
    cell.rewind = .{ .nanoseconds = cell.rewind.nanoseconds + split.rewind.nanoseconds };
    cell.replay = .{ .nanoseconds = cell.replay.nanoseconds + split.replay.nanoseconds };
}
