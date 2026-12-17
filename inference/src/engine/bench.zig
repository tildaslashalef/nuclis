//! Measurement entry points for `bench`: one verify batch with fixed drafts
//! and a forced acceptance (`forcedBatch`), or the batch's greedy forward
//! without a drafter (`forwardBatch`), each timed by component and
//! optionally captured into a `.gputrace`. They borrow the engine's
//! speculative scratch and leave the session as a real batch would.
const std = @import("std");
const inference = @import("../root.zig");
const Engine = @import("open.zig").Engine;
const max_draft_length = @import("speculative.zig").max_draft_length;

/// A `.gputrace` to record one command buffer into, and where the device's
/// reason for a refusal is written.
pub const Capture = struct { path: [:0]const u8, diagnostic: []u8 };

/// The timed components of one `forcedBatch`, each wall clock.
pub const BatchCost = struct {
    propose: std.Io.Duration = .zero,
    checkpoint: std.Io.Duration = .zero,
    verify: std.Io.Duration = .zero,
    recover: std.Io.Duration = .zero,
    commit: std.Io.Duration = .zero,
    /// The whole batch, the components and the bookkeeping between them.
    total: std.Io.Duration = .zero,
    /// A seed for the next batch: the target's greedy choice at row
    /// `accepted`, or the batch's own seed when the rows were sampled.
    next: u32 = 0,
};

/// One verify batch with fixed drafts and a forced accepted count: the calls
/// `speculativeBatch` makes, in its order (propose, checkpoint, verify,
/// recover to `[seed] ++ drafts[0..accepted]`, commit), without the
/// acceptance decision, so the batch cost is measured at any depth free of
/// acceptance noise. The proposal runs over `drafts.len` positions with no
/// threshold and its output is discarded. `temperature` 0 verifies greedily
/// (per-row argmax); otherwise rows read back their partial top-k, the
/// sampled path's route. While a GPU profile is live, only the verify
/// command buffer is accounted in it; `capture`, when given, records that
/// command buffer into a new `.gputrace` (Metal only).
pub fn forcedBatch(eng: *Engine, seed: u32, drafts: []const u32, accepted: usize, temperature: f32, capture: ?Capture) !BatchCost {
    const drafter = eng.model.drafter() orelse return error.NoDrafter;
    const s = &(eng.spec orelse return error.NoSpeculativeScratch);
    const n = drafts.len;
    if (n > drafter.max_proposals or n > s.drafts.len or accepted > n) return error.InvalidDraftLength;
    const vocabulary = eng.vocab.tokens.len;
    const profile: ?*inference.metal.Profile = if (eng.model.gpu()) |b| (if (b.profile) |*p| p else null) else null;
    if (profile) |p| p.paused = true;
    defer if (profile) |p| {
        p.paused = false;
    };
    const io = eng.io;
    var cost: BatchCost = .{ .next = seed };
    const start = std.Io.Clock.awake.now(io);
    var mark = start;
    _ = try eng.model.propose(seed, s.drafts[0..n], .{});
    cost.propose = lap(io, &mark);
    try eng.model.checkpointForVerify();
    cost.checkpoint = lap(io, &mark);
    s.tokens[0] = seed;
    @memcpy(s.tokens[1 .. 1 + n], drafts);
    const batch = s.tokens[0 .. 1 + n];
    const hidden = s.hidden[0 .. (1 + n) * drafter.hidden];
    if (profile) |p| p.paused = false;
    if (capture) |c| try (eng.model.gpu() orelse return error.CaptureRequiresMetal).captureNext(c.path, c.diagnostic);
    if (temperature == 0) {
        try eng.model.verifyGreedy(batch, s.choices[0 .. 1 + n], hidden, null);
        cost.next = s.choices[accepted];
    } else if (eng.model.supportsVerifyTopK()) {
        for (s.tops[0 .. 1 + n]) |*top| top.* = .{ .temperature = temperature };
        try eng.model.verify(batch, vocabulary, .{ .topk = s.tops[0 .. 1 + n] }, hidden, null);
    } else {
        try eng.model.verify(batch, vocabulary, .{ .rows = s.rows[0 .. (1 + n) * vocabulary] }, hidden, null);
    }
    if (profile) |p| p.paused = true;
    cost.verify = lap(io, &mark);
    _ = try eng.model.recover(io, batch[0 .. 1 + accepted]);
    cost.recover = lap(io, &mark);
    try eng.model.commitDraft(batch[0 .. 1 + accepted], hidden[0 .. (1 + accepted) * drafter.hidden]);
    cost.commit = lap(io, &mark);
    cost.total = start.durationTo(mark);
    return cost;
}

/// `forcedBatch` without a drafter (`Model.verifiesAlone`): the batch's
/// greedy forward alone, every row kept, so a family's batch can be priced
/// before it has a draft source. `cost.verify` is the whole cost; what a
/// partial acceptance would add is not in it.
pub fn forwardBatch(eng: *Engine, seed: u32, drafts: []const u32, capture: ?Capture) !BatchCost {
    if (!eng.model.verifiesAlone()) return error.NoDrafter;
    if (drafts.len > max_draft_length) return error.InvalidDraftLength;
    var tokens: [max_draft_length + 1]u32 = undefined;
    var choices: [max_draft_length + 1]u32 = undefined;
    const count = drafts.len + 1;
    tokens[0] = seed;
    @memcpy(tokens[1..count], drafts);
    if (capture) |c| try (eng.model.gpu() orelse return error.CaptureRequiresMetal).captureNext(c.path, c.diagnostic);
    var cost: BatchCost = .{};
    const start = std.Io.Clock.awake.now(eng.io);
    try eng.model.verifyGreedy(tokens[0..count], choices[0..count], null, null);
    cost.verify = start.durationTo(std.Io.Clock.awake.now(eng.io));
    cost.total = cost.verify;
    cost.next = choices[count - 1];
    return cost;
}

/// The time since `mark`, which moves to now.
fn lap(io: std.Io, mark: *std.Io.Timestamp) std.Io.Duration {
    const now = std.Io.Clock.awake.now(io);
    defer mark.* = now;
    return mark.durationTo(now);
}
