//! Opt-in full-model reset/isolation/failure check. On the CPU this is
//! intentionally slow reference work; `--metal` runs the same protocol on the
//! GPU-resident plan, where results must also be bit-identical run to run.
//! The family is selected from the file's `general.architecture`: the
//! protocol is the same for every gated adapter, only the pinned token ids
//! and the recorded tolerances differ; an ungated family (Muse Glimmer) is
//! `error.UnsupportedFamily`.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const Observer = inference.observer.Observer;

/// What the protocol needs from a family: its adapter types, two pinned
/// tokens (a word, then a comma: the second exercises a nonzero position),
/// and the tolerances of the chunked-prefill and F16-cache comparisons
/// against the stepped F32 logits, recorded per family (metal-backend.md).
const Bounds = struct {
    /// Chunked prefill (half matmul tiles) vs per-token F32 steps.
    chunk_max_abs: f64,
    chunk_rel_rms: f64,
    /// F16 cache vs the F32 cache, stepped and chunked.
    half_max_abs: f64,
    half_rel_rms: f64,
    /// Q8_0 cache vs the F32 cache, stepped and chunked; null where the
    /// rounding moves the greedy token, so only finiteness is checked
    /// and perplexity measures the cost (metal-backend.md § Q8_0 KV cache).
    q8: ?struct { max_abs: f64, rel_rms: f64 },
    /// Whether the plan offers a Q8_0 cache at all; one that does not must
    /// refuse it at `init` (`UnsupportedConfiguration`).
    q8_offered: bool = true,
    /// Whether the half-tile comparisons must keep the greedy token; false
    /// where routing makes it chance (an expert configuration), so the
    /// F32-tile comparison alone holds it.
    greedy: bool = true,
};
/// The prediction block's pinned trace: the tokens of `Hello,` and the
/// reference's greedy draft per position, against the embedded hidden rows.
const Draft = struct {
    tokens: [2]u32,
    greedy: [2]u32,
    /// Floats of the block's hidden row, and of the target row it pairs
    /// with and `commit` reads.
    hidden: usize,
    commit: usize,
    p0_h: []const u8,
    p1_h: []const u8,
    p1_hprev: []const u8,
    /// The block's rows and logits against the trace and between its own
    /// paths, and the target rows of a prefill against a verify's.
    max_abs: f64 = 2e-2,
    rel_rms: f64 = 1e-3,
    rows_max_abs: f64 = 1e-3,
};
const Spec = struct {
    Family: type,
    vocabulary: usize,
    tokens: [2]u32,
    bounds: Bounds,
    /// The bounds of a mixture-of-experts configuration of the family, when
    /// it has one: discrete routing amplifies the tiles' rounding.
    expert_bounds: ?Bounds = null,
    /// The prediction block's trace to check, when the family has one.
    draft: ?Draft = null,
    /// Every configuration routes experts (no `binding.config.experts`):
    /// `bounds` are the expert ones, and the generic-tile pass runs.
    routed: bool = false,
    /// The plan verifies without a bound drafter (a verify head sized by
    /// `Plan.init`'s `draft`): its rows are checked against steps.
    verify_rows: bool = false,
    /// Index-selected attention's budget in rows: rows past it are checked
    /// stepped against chunked (`checkSparseChunks`).
    sparse_budget: ?usize = null,
};
const qwen35_spec: Spec = .{ .Family = inference.models.qwen35.family, .vocabulary = inference.models.qwen35_metal.vocabulary, .tokens = .{ 9419, 11 }, .bounds = .{ .chunk_max_abs = 2e-2, .chunk_rel_rms = 1e-3, .half_max_abs = 2e-2, .half_rel_rms = 1e-3, .q8 = .{ .max_abs = 6e-2, .rel_rms = 3e-3 } }, .draft = .{
    .tokens = .{ 9419, 11 },
    .greedy = .{ 9419, 271 },
    .hidden = 5120,
    .commit = 5120,
    .p0_h = @embedFile("src/models/fixtures/qwen35-mtp/p0-h.f32"),
    .p1_h = @embedFile("src/models/fixtures/qwen35-mtp/p1-h.f32"),
    .p1_hprev = @embedFile("src/models/fixtures/qwen35-mtp/p1-hprev.f32"),
} };
// Gemma's F16 tolerance is the model's own sensitivity to rounding keys
// (unscaled attention scores; gemma4.md), not the kernels': the same
// kernels are within 2e-4 of the CPU over the rounded operands (test-metal).
// The chunk tolerance covers the pinned dense files' half-operand tile
// rounding: the 12B K-quant file at 8.6e-2 / 2.5e-3, the 12B QAT file at
// 4.4e-1 / 1.4e-2, the E4B at 3.1e-1 / 1.9e-2 (its F32 tiles 2.4e-3 /
// 1.4e-4). On the 26B-A4B the same rounding moves router logits
// past near-ties and swaps whole experts for a token, so its chunked
// logits sit at 1.1e1 / 3.5e-1
// (docs/benchmarks/record/metal-backend.md § Gathered expert kernels), and
// their greedy token is chance: logits move by about 1 between chunk sizes
// against a top-two gap of 2.8 (record/gemma4.md § Sliding layers on the
// materialized body). The F32-tile comparison below, at its own unchanged
// bound and greedy token, is what proves the schedule.
const gemma4_spec: Spec = .{
    .Family = inference.models.gemma4.family,
    .vocabulary = inference.models.gemma4.vocabulary,
    .tokens = .{ 9259, 236764 },
    .bounds = .{ .chunk_max_abs = 6e-1, .chunk_rel_rms = 2e-2, .half_max_abs = 2.0, .half_rel_rms = 6e-2, .q8 = .{ .max_abs = 1.2e1, .rel_rms = 3.5e-1 } },
    .expert_bounds = .{ .chunk_max_abs = 2e1, .chunk_rel_rms = 5e-1, .half_max_abs = 2e1, .half_rel_rms = 5e-1, .q8 = null, .greedy = false },
};
// Inkling 2 routes 8 of 128 experts at each of 48 applications. Its chunk
// and F16 bounds are the half-operand tiles' and the cache's rounding,
// measured at 1.7e-1 / 9.9e-3 at worst (Q8_0 4.8e-1 / 3.5e-2), with the
// greedy token held; the F32 tiles sit at 1.8e-5 / 2.8e-7
// (record/inkling2.md § The chunked plan (2026-11-27)).
const inkling2_spec: Spec = .{
    .Family = inference.models.inkling2.family,
    .vocabulary = inference.models.inkling2.vocabulary,
    .tokens = .{ 32269, 11 },
    .bounds = .{ .chunk_max_abs = 5e-1, .chunk_rel_rms = 3e-2, .half_max_abs = 5e-1, .half_rel_rms = 3e-2, .q8 = .{ .max_abs = 1.5, .rel_rms = 1e-1 } },
    .routed = true,
    .verify_rows = true,
};
// Qwen4 routes 8 of 256 experts in each of 40 layers and does not offer the
// Q8_0 cache (qwen4.md § Metal). On these random tokens the half tiles' and
// the F16 cache's rounding swap near-tied experts (8th-9th margins under
// 1e-4 are common), and the swaps compound to 8.3e-2 relative RMS with the
// greedy token kept; the generic F32 pass holds the schedule to its own
// tight bound (record/qwen4.md).
const qwen4_spec: Spec = .{
    .Family = inference.models.qwen4.family,
    .vocabulary = inference.models.qwen4.vocabulary,
    .tokens = .{ 9419, 11 },
    .bounds = .{ .chunk_max_abs = 2.5, .chunk_rel_rms = 2.5e-1, .half_max_abs = 2, .half_rel_rms = 2.5e-1, .q8 = null, .q8_offered = false },
    .routed = true,
    .sparse_budget = inference.models.qwen4.top_k,
    .draft = .{
        .tokens = .{ 9419, 11 },
        .greedy = .{ 55173, 110867 },
        .hidden = inference.models.qwen4.hidden,
        .commit = inference.models.qwen4.residual,
        .p0_h = @embedFile("src/models/fixtures/qwen4-mtp/p0-h.f32"),
        .p1_h = @embedFile("src/models/fixtures/qwen4-mtp/p1-h.f32"),
        .p1_hprev = @embedFile("src/models/fixtures/qwen4-mtp/p1-residual.f32"),
    },
};
/// The bounds of the bound configuration: the expert ones when the family
/// declares them and the file is an expert configuration.
fn boundsOf(comptime spec: Spec, binding: spec.Family.Binding) Bounds {
    if (spec.expert_bounds) |expert| {
        if (binding.config.experts != null) return expert;
    }
    return spec.bounds;
}

/// Trace-style cancellation: after layer 3's values are available (the GPU
/// plan has committed that layer).
fn cancel(_: *anyopaque, layer: usize, _: []const f32) !void {
    if (layer == 3) return error.Cancelled;
}
/// Production-style cancellation through `check`: the fourth boundary, while
/// the GPU plan is still recording, so partially recorded work is what runs.
fn cancelCheck(context: *anyopaque) !void {
    const boundaries: *u8 = @ptrCast(context);
    boundaries.* += 1;
    if (boundaries.* == 4) return error.Cancelled;
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var use_metal = false;
    var draft_stats = false;
    var speculative_check = false;
    var draft_trace: ?[]const u8 = null;
    var draft_model: ?[]const u8 = null;
    var prompt_profile: ?inference.profiles.Profile = null;
    var flash_trace: ?[]const u8 = null;
    var generic_kernels = false;
    var vision_check: ?[]const u8 = null;
    var vision_image: ?[]const u8 = null;
    var vision_oracle: ?[]const u8 = null;
    var audio_check: ?[]const u8 = null;
    var audio_twin: ?[]const u8 = null;
    var audio_clips: std.ArrayList([]const u8) = .empty;
    defer audio_clips.deinit(alloc);
    var verify_depth: ?[]const u8 = null;
    var long_history: ?[]const u8 = null;
    var depth_capacity: usize = 32768;
    var prefill_identity: ?[]const u8 = null;
    var logits_out: ?[]const u8 = null;
    var prefix_dir: ?[]const u8 = null;
    var path: ?[]const u8 = null;
    var stats: SparkStatsOptions = .{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--metal")) {
            use_metal = true;
        } else if (std.mem.eql(u8, arg, "--draft-stats")) {
            draft_stats = true;
        } else if (std.mem.eql(u8, arg, "--speculative-check")) {
            speculative_check = true;
        } else if (std.mem.eql(u8, arg, "--draft-trace")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTraceDirectory;
            draft_trace = args[i];
        } else if (std.mem.eql(u8, arg, "--draft-model")) {
            i += 1;
            if (i >= args.len) return error.ExpectedDraftModel;
            draft_model = args[i];
        } else if (std.mem.eql(u8, arg, "--flash-trace")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTraceDirectory;
            flash_trace = args[i];
        } else if (std.mem.eql(u8, arg, "--generic-kernels")) {
            generic_kernels = true;
        } else if (std.mem.eql(u8, arg, "--prompt-profile")) {
            i += 1;
            if (i >= args.len) return error.ExpectedPromptProfile;
            prompt_profile = std.meta.stringToEnum(inference.profiles.Profile, args[i]) orelse return error.UnknownPromptProfile;
        } else if (std.mem.eql(u8, arg, "--vision-check")) {
            i += 1;
            if (i >= args.len) return error.ExpectedProjectorPath;
            vision_check = args[i];
        } else if (std.mem.eql(u8, arg, "--audio-check")) {
            i += 1;
            if (i >= args.len) return error.ExpectedProjectorPath;
            audio_check = args[i];
        } else if (std.mem.eql(u8, arg, "--audio-twin")) {
            i += 1;
            if (i >= args.len) return error.ExpectedProjectorPath;
            audio_twin = args[i];
        } else if (std.mem.eql(u8, arg, "--audio-clip")) {
            i += 1;
            if (i >= args.len) return error.ExpectedAudioPath;
            try audio_clips.append(alloc, args[i]);
        } else if (std.mem.eql(u8, arg, "--vision-image")) {
            i += 1;
            if (i >= args.len) return error.ExpectedImagePath;
            vision_image = args[i];
        } else if (std.mem.eql(u8, arg, "--long-history")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTokenArray;
            long_history = args[i];
        } else if (std.mem.eql(u8, arg, "--verify-depth")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTokenArray;
            verify_depth = args[i];
        } else if (std.mem.eql(u8, arg, "--capacity")) {
            i += 1;
            if (i >= args.len) return error.ExpectedCapacity;
            depth_capacity = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidCapacity;
        } else if (std.mem.eql(u8, arg, "--prefill-identity")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTokenArray;
            prefill_identity = args[i];
        } else if (std.mem.eql(u8, arg, "--logits-out")) {
            i += 1;
            if (i >= args.len) return error.ExpectedLogitsPath;
            logits_out = args[i];
        } else if (std.mem.eql(u8, arg, "--prefix-cache")) {
            i += 1;
            if (i >= args.len) return error.ExpectedPrefixDirectory;
            prefix_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--stats-tokens")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTokenCount;
            stats.tokens = std.fmt.parseInt(usize, args[i], 10) catch return error.InvalidTokenCount;
            if (stats.tokens == 0) return error.InvalidTokenCount;
        } else if (std.mem.eql(u8, arg, "--stats-seed")) {
            i += 1;
            if (i >= args.len) return error.ExpectedSeed;
            stats.seed = std.fmt.parseInt(u64, args[i], 10) catch return error.InvalidSeed;
        } else if (std.mem.eql(u8, arg, "--stats-kind")) {
            i += 1;
            if (i >= args.len) return error.ExpectedStatsKind;
            stats.kind = args[i];
        } else if (std.mem.eql(u8, arg, "--stats-prompt-tokens")) {
            i += 1;
            if (i >= args.len) return error.ExpectedTokenArray;
            stats.prompt_tokens = args[i];
        } else if (std.mem.eql(u8, arg, "--stats-sampling")) {
            i += 1;
            if (i >= args.len) return error.ExpectedStatsSampling;
            stats.sampling = std.meta.stringToEnum(SparkSampling, args[i]) orelse return error.UnknownStatsSampling;
        } else if (std.mem.eql(u8, arg, "--vision-profile")) {
            vision_profile = true;
        } else if (std.mem.eql(u8, arg, "--vision-pin")) {
            i += 1;
            if (i >= args.len) return error.ExpectedPinDirectory;
            vision_pin = args[i];
        } else if (std.mem.eql(u8, arg, "--vision-oracle")) {
            i += 1;
            if (i >= args.len) return error.ExpectedOracleDirectory;
            vision_oracle = args[i];
        } else if (path == null) {
            path = arg;
        } else return error.UnknownOption;
    }
    const model_path = path orelse return error.ExpectedModelPath;
    if (prefill_identity) |tokens_path| {
        if (!use_metal) return error.PrefillIdentityNeedsMetal;
        return prefillIdentity(alloc, init.io, model_path, tokens_path, logits_out orelse return error.ExpectedLogitsPath);
    }
    if (verify_depth) |tokens_path| {
        if (!use_metal) return error.VerifyDepthNeedsMetal;
        return verifyAtDepth(alloc, init.io, model_path, draft_model, tokens_path, prefix_dir orelse return error.ExpectedPrefixDirectory, depth_capacity);
    }
    var mapped = try inference.weights.Mapped.open(alloc, init.io, model_path);
    defer mapped.deinit(init.io);
    const architecture = mapped.document.string("general.architecture") orelse return error.MissingMetadata;
    switch (try inference.models.select(architecture)) {
        .qwen35 => if (vision_check) |projector|
            if (vision_image) |image|
                try visionCompare(alloc, init.io, projector, image, vision_oracle, use_metal, model_path)
            else
                try visionCheck(alloc, init.io, model_path, projector, use_metal)
        else if (flash_trace) |dir|
            try flashTrace(alloc, init.io, &mapped, use_metal, dir, draft_model orelse return error.ExpectedDraftModel)
        else if (draft_trace) |dir|
            try draftTrace(qwen35_spec, alloc, init.io, &mapped, use_metal, dir, draft_model)
        else if (draft_stats)
            try draftStats(qwen35_spec, alloc, init.io, &mapped, use_metal, draft_model)
        else if (speculative_check)
            try speculativeCheck(qwen35_spec, alloc, init.io, &mapped, model_path, use_metal, draft_model, prompt_profile)
        else
            try run(qwen35_spec, alloc, init.io, &mapped, use_metal),
        .gemma4 => if (audio_check) |projector|
            try audioCheck(alloc, init.io, model_path, projector, audio_twin, audio_clips.items, use_metal)
        else if (vision_check) |projector|
            if (vision_image) |image|
                try visionCompare(alloc, init.io, projector, image, vision_oracle, use_metal, model_path)
            else
                try visionCheck(alloc, init.io, model_path, projector, use_metal)
        else if (draft_trace) |dir|
            try gemmaDraftTrace(alloc, init.io, model_path, draft_model orelse return error.ExpectedDraftModel, use_metal, dir)
        else if (draft_stats or speculative_check) return error.DraftStatsUnsupported else try run(gemma4_spec, alloc, init.io, &mapped, use_metal),
        // No Muse Glimmer model file is gated, so none is checked.
        .@"muse-glimmer" => return error.UnsupportedFamily,
        .inkling2_loop => if (vision_check) |projector|
            if (vision_image) |image|
                try visionCompare(alloc, init.io, projector, image, vision_oracle, use_metal, null)
            else
                try visionCheck(alloc, init.io, model_path, projector, use_metal)
        else if (flash_trace) |dir|
            try sparkTrace(alloc, init.io, &mapped, use_metal, generic_kernels, dir, draft_model orelse return error.ExpectedDraftModel)
        else if (draft_stats)
            try sparkStats(alloc, init.io, &mapped, use_metal, draft_model orelse return error.ExpectedDraftModel, stats)
        else if (speculative_check)
            try speculativeLoop(alloc, init.io, model_path, use_metal, draft_model orelse return error.ExpectedDraftModel, prompt_profile)
        else if (draft_trace != null) return error.DraftStatsUnsupported else try run(inkling2_spec, alloc, init.io, &mapped, use_metal),
        .qwen4exp => if (vision_check) |projector|
            if (vision_image) |image|
                try visionCompare(alloc, init.io, projector, image, vision_oracle, use_metal, null)
            else
                try visionCheck(alloc, init.io, model_path, projector, use_metal)
        else if (audio_check != null or flash_trace != null or draft_model != null)
            return error.UnsupportedFamily
        else if (draft_trace) |dir|
            try draftTrace(qwen4_spec, alloc, init.io, &mapped, use_metal, dir, null)
        else if (draft_stats)
            try draftStats(qwen4_spec, alloc, init.io, &mapped, use_metal, null)
        else if (speculative_check)
            try speculativeCheck(qwen4_spec, alloc, init.io, &mapped, model_path, use_metal, null, prompt_profile)
        else if (long_history) |tokens_path|
            if (use_metal) return longHistory(qwen4_spec, alloc, init.io, &mapped, tokens_path) else return error.LongHistoryNeedsMetal
        else
            try run(qwen4_spec, alloc, init.io, &mapped, use_metal),
    }
    // The ordinary run's engine-level addition, backend-independent like
    // `speculativeLoop`, so the Metal run covers it.
    const ordinary = vision_check == null and audio_check == null and draft_trace == null and flash_trace == null and !draft_stats and !speculative_check;
    if (ordinary and use_metal) try promptSavesCheck(alloc, init.io, model_path);
}

/// The engine's states inside a prompt: a run that saves after `k` prompt
/// tokens (`engine.Saves`) emits what a run fed those `k` then the rest
/// emits; the saved snapshot restored, and on an attention-only model the
/// session moved back to `k` after the run (`engine.rewindSession`), emit it
/// again. Every run feeds the same segments, so each comparison is exact.
fn promptSavesCheck(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) !void {
    const engine = inference.engine;
    const generated = 8;
    var eng = try engine.Engine.open(alloc, io, model_path, .metal, 128, .f32, null, .none);
    defer eng.deinit();
    const prompt = try eng.encode("The three primary colors are red, yellow, and blue. Mixing two of them gives");
    defer alloc.free(prompt);
    const k = prompt.len / 2;
    const logits = try alloc.alloc(f32, eng.vocab.tokens.len);
    defer alloc.free(logits);
    var streams: [2][generated]u32 = undefined;
    var sampler = try inference.sampling.Sampler.init(0, .{});

    resetForRun(&eng);
    try eng.model.prefill(prompt[0..k], null, null, null, null, null, null);
    const reference = try engine.runLoop(&eng, prompt[k..], generated, &sampler, null, .{}, null, logits, &.{}, &streams[0], null, null);
    const expected = streams[0][0..reference.timing.generated_tokens];
    // Equal empty streams would prove nothing.
    if (expected.len == 0) return error.PromptSavesNothingGenerated;

    const Saver = struct {
        eng: *engine.Engine,
        alloc: std.mem.Allocator,
        snap: ?inference.session.Snapshot = null,
        fn save(context: *anyopaque, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.snap = self.eng.model.snapshot(self.alloc) catch null;
        }
    };
    var saver: Saver = .{ .eng = &eng, .alloc = alloc };
    defer if (saver.snap) |*snap| snap.deinit();
    resetForRun(&eng);
    const saves: engine.Saves = .{ .offsets = &.{k}, .context = &saver, .save = Saver.save };
    const saved = try engine.runLoop(&eng, prompt, generated, &sampler, null, .{}, null, logits, &.{}, &streams[1], null, .{ .context = &saver, .saves = saves });
    if (saved.timing.prompt_tokens != prompt.len) return error.PromptSavesTimingMismatch;
    if (!std.mem.eql(u32, expected, streams[1][0..saved.timing.generated_tokens])) return error.PromptSavesStreamMismatch;
    const snap = &(saver.snap orelse return error.PromptSavesNotSaved);
    if (snap.position != k) return error.PromptSavesPositionMismatch;

    const recurrent = eng.model.hasRecurrentState();
    if (recurrent) {
        if (engine.rewindSession(&eng, k, prompt[k - 1])) |_| return error.RecurrentRewound else |err| if (err != error.RecurrentStateNotRewindable) return err;
        // The recurrent copy alone, over the attention rows left in place,
        // returns to the same point after a generation past it.
        resetForRun(&eng);
        try eng.model.prefill(prompt[0..k], null, null, null, null, null, null);
        var copy = try eng.model.saveRecurrent(alloc);
        defer copy.deinit();
        _ = try engine.runLoop(&eng, prompt[k..], generated, &sampler, null, .{}, null, logits, &.{}, &streams[1], null, null);
        try eng.model.restoreRecurrent(&copy);
        const copied = try engine.runLoop(&eng, prompt[k..], generated, &sampler, null, .{}, null, logits, &.{}, &streams[1], null, null);
        if (!std.mem.eql(u32, expected, streams[1][0..copied.timing.generated_tokens])) return error.RecurrentCopyStreamMismatch;
    } else {
        try engine.rewindSession(&eng, k, prompt[k - 1]);
        const rewound = try engine.runLoop(&eng, prompt[k..], generated, &sampler, null, .{}, null, logits, &.{}, &streams[1], null, null);
        if (!std.mem.eql(u32, expected, streams[1][0..rewound.timing.generated_tokens])) return error.RewoundStreamMismatch;
    }

    resetForRun(&eng);
    try eng.model.restore(snap);
    const restored = try engine.runLoop(&eng, prompt[k..], generated, &sampler, null, .{}, null, logits, &.{}, &streams[1], null, null);
    if (!std.mem.eql(u32, expected, streams[1][0..restored.timing.generated_tokens])) return error.RestoredStreamMismatch;
    std.debug.print("Prompt saves passed: saving after {d} of {d} prompt tokens, restoring{s} emit the same {d} tokens.\n", .{ k, prompt.len, if (recurrent) " the save, and restoring its recurrent copy," else ", and rewinding to it,", expected.len });
}

fn run(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool) !void {
    const Family = spec.Family;
    const Runtime = Family.Runtime;
    const Plan = Family.Plan;
    // Either executor behind one step/reset surface for this check.
    const Model = union(enum) {
        cpu: Runtime,
        metal: Plan,
        fn step(self: *@This(), token: u32, logits: ?[]f32, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => |*r| try r.step(token, logits, observer),
                .metal => |*p| try p.step(token, logits, null, null, null, observer),
            }
        }
        /// The whole batch is admitted before the first write, as the plans
        /// do; the CPU reference steps token by token.
        fn prefill(self: *@This(), tokens: []const u32, logits: ?[]f32, observer: ?Observer) !void {
            switch (self.*) {
                .cpu => |*r| {
                    if (tokens.len > r.state.capacity - r.state.position) return error.ContextFull;
                    for (tokens, 0..) |token, i| try r.step(token, if (i + 1 == tokens.len) logits else null, observer);
                },
                .metal => |*p| try p.prefill(tokens, logits, null, null, null, null, observer),
            }
        }
        /// Consumes one batch. The Metal plan with a drafter runs its greedy
        /// verify path, which keeps the batch's recurrent update on its tape;
        /// everything else steps token by token or prefills.
        fn batch(self: *@This(), tokens: []const u32) !void {
            switch (self.*) {
                .cpu => |*r| for (tokens) |token| try r.step(token, null, null),
                .metal => |*p| {
                    if (@hasField(@TypeOf(p.*), "has_draft")) {
                        if (p.has_draft) {
                            var choices: [16]u32 = undefined;
                            try p.verifyGreedy(tokens, choices[0..tokens.len], null, null);
                            return;
                        }
                    }
                    try self.prefill(tokens, null, null);
                },
            }
        }
        fn reset(self: *@This()) void {
            switch (self.*) {
                .cpu => |*r| r.reset(),
                .metal => |*p| p.reset(),
            }
        }
        fn deinit(self: *@This()) void {
            switch (self.*) {
                .cpu => |*r| r.deinit(),
                .metal => |*p| p.deinit(),
            }
        }
        fn state(self: *@This()) *inference.session.Session {
            return switch (self.*) {
                .cpu => |*r| &r.state,
                .metal => |*p| &p.state,
            };
        }
        fn checkpoint(self: *@This()) !void {
            return self.state().checkpoint();
        }
        fn replayRows(self: *@This(), kept: usize) !void {
            switch (self.*) {
                .cpu => return error.InvalidShape,
                .metal => |*p| if (comptime @hasDecl(@TypeOf(p.*), "replayRows")) try p.replayRows(kept) else return error.InvalidShape,
            }
        }
        fn rewind(self: *@This()) !void {
            return self.state().rewind();
        }
        fn truncate(self: *@This(), position: usize) !void {
            return self.state().truncate(position);
        }
        /// The accepted-prefix operation, mirroring `engine.Model.recover`:
        /// a batch that kept a tape replays the accepted rows, recurrent
        /// state without one is rewound and prefilled, attention alone is
        /// truncated.
        fn recover(self: *@This(), accepted: []const u32) !void {
            const at = self.state().checkpoint_position orelse return error.NoCheckpoint;
            if (self.state().hasRecurrent()) {
                const pending = self.state().pending_rows;
                if (pending > 0 and accepted.len <= pending and self.state().position - pending == at) return self.replayRows(accepted.len);
                // The batch already fed the accepted prefix when every draft
                // was accepted; nothing is rewound or replayed then.
                if (accepted.len == self.state().position - at) return;
                try self.rewind();
                if (accepted.len > 0) try self.prefill(accepted, null, null);
            } else try self.truncate(at + accepted.len);
        }
        fn sequence(self: *@This(), logits: []f32) !void {
            try self.step(spec.tokens[0], null, null);
            try self.step(spec.tokens[1], logits, null); // exercises a nonzero position
        }
    };
    const binding = try Family.bind(alloc, &mapped.document);
    var backend: ?inference.metal.Backend = null;
    defer if (backend) |*b| b.deinit();
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
    }
    // A checkpoint region so the recovery check can take and undo a verify
    // batch; 16 positions hold the header, an 8-row batch, and its correction.
    // The Metal plan also takes a drafter when the family has one, so the
    // recovery check can run verify batches and restore their row checkpoints.
    // The family may embed a draft block that a particular file drops
    // (Bonsai 2's re-encoding of Qwen3.8 has none), so the draft checks
    // follow the file, not the family.
    const has_draft = if (comptime spec.draft != null) binding.draft != null else false;
    // A family whose verify keeps a tape without a bound drafter (Inkling 2)
    // takes the verify path too, so recovery replays the tape.
    const first_draft = use_metal and (has_draft or spec.verify_rows);
    var first: Model = if (backend) |*b| .{ .metal = try Plan.init(alloc, b, mapped.view(), binding, 16, 16, .f32, true, first_draft) } else .{ .cpu = try Runtime.init(alloc, io, mapped.view(), binding, 16, true, false) };
    defer first.deinit();
    var second: Model = if (backend) |*b| .{ .metal = try Plan.init(alloc, b, mapped.view(), binding, 16, 16, .f32, true, false) } else .{ .cpu = try Runtime.init(alloc, io, mapped.view(), binding, 16, true, false) };
    defer second.deinit();
    const expected = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(actual);
    try first.sequence(expected);
    // A separate session must produce identical results while the first remains
    // populated, detecting accidental shared mutable storage.
    try second.sequence(actual);
    if (!std.mem.eql(f32, expected, actual)) return error.SessionIsolationMismatch;
    // A loaded drafter must not perturb decode while it is never asked to
    // propose: the block's cache and workspace are idle, so the same two
    // tokens decode identically (both executors).
    if (comptime spec.draft != null) if (has_draft) {
        var with_draft: Model = if (backend) |*b|
            .{ .metal = try Plan.init(alloc, b, mapped.view(), binding, 16, 16, .f32, true, true) }
        else
            .{ .cpu = try Runtime.init(alloc, io, mapped.view(), binding, 16, true, true) };
        defer with_draft.deinit();
        try with_draft.sequence(actual);
        if (!std.mem.eql(f32, expected, actual)) return error.DraftLoadedDecodeMismatch;
    };
    var context: u8 = 0;
    // Both cancellation paths must poison the session and recover on reset.
    for ([_]Observer{
        .{ .context = &context, .layer = cancel },
        .{ .context = &context, .check = cancelCheck },
    }) |observer| {
        first.reset();
        context = 0;
        if (first.step(spec.tokens[0], null, observer)) |_| {
            return error.ExpectedCancellation;
        } else |err| if (err != error.Cancelled) return err;
        if (first.step(spec.tokens[0], null, null)) |_| {
            return error.ExpectedPoisonedSession;
        } else |err| if (err != error.SessionNotReady) return err;
        first.reset();
        try first.sequence(actual);
        if (!std.mem.eql(f32, expected, actual)) return error.ResetMismatch;
    }
    std.debug.print("Generation check passed ({s}, {s}): two-token logits identical across independent sessions and reset after partial-step cancellation through both the layer and the check callbacks.\n", .{ Family.architecture, if (use_metal) "metal" else "cpu" });
    var other: Model = if (backend) |*b| .{ .metal = try Plan.init(alloc, b, mapped.view(), binding, 8, 4, .f32, true, false) } else .{ .cpu = try Runtime.init(alloc, io, mapped.view(), binding, 8, true, false) };
    defer other.deinit();
    try checkSnapshot(spec, Model, alloc, &first, &second, &other, expected, actual);
    if (comptime spec.draft != null) if (has_draft) {
        try checkDraft(spec, alloc, io, mapped.view(), binding, spec.draft.?, if (backend) |*b| b else null);
        try draftRecoveryCheck(spec, alloc, io, if (backend) |*b| b else null, mapped.view(), binding, spec.draft.?);
        if (backend) |*b| try draftBatchCommitCheck(spec, alloc, b, mapped.view(), binding);
    } else std.debug.print("Draft block checks skipped: the file carries no embedded block.\n", .{});
    const routed = spec.routed or if (comptime spec.expert_bounds != null) binding.config.experts != null else false;
    try recoveryCheck(spec, Model, alloc, io, &first, &second, &other, 4, use_metal, boundsOf(spec, binding), !routed);
    if (use_metal) try recoveryCheck(spec, Model, alloc, io, &first, &second, &other, 8, true, boundsOf(spec, binding), !routed);
    if (routed) if (backend) |*b| {
        b.generic_only = true;
        defer b.generic_only = false;
        var exact = boundsOf(spec, binding);
        exact.chunk_max_abs = 5e-3;
        exact.chunk_rel_rms = 2e-4;
        std.debug.print("Recovery through the generic F32 tiles and matvecs:\n", .{});
        try recoveryCheck(spec, Model, alloc, io, &first, &second, &other, 4, true, exact, true);
        try recoveryCheck(spec, Model, alloc, io, &first, &second, &other, 8, true, exact, true);
    };
    if (backend) |*b| try checkChunkedPrefill(spec, alloc, b, mapped.view(), binding, expected, actual);
    if (comptime spec.verify_rows) if (backend) |*b| try checkVerifyRows(spec, alloc, b, mapped.view(), binding);
}

/// A verify batch of 8 rows after a stepped prefix: each row's soft-capped
/// logits against the stepped run's at the same position (the chunk
/// bounds), and the greedy sibling's ids against those rows' argmax.
fn checkVerifyRows(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding) !void {
    const Plan = spec.Family.Plan;
    const v = spec.vocabulary;
    var tokens: [18]u32 = undefined;
    var seed: u32 = 777;
    for (&tokens) |*t| {
        seed = seed *% 1664525 +% 1013904223;
        t.* = seed % 150000;
    }
    const prefix = tokens[0..10];
    const batch = tokens[10..];
    const expected = try alloc.alloc(f32, batch.len * v);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, batch.len * v);
    defer alloc.free(actual);
    var stepped = try Plan.init(alloc, b, view, binding, 32, 16, .f32, false, false);
    defer stepped.deinit();
    for (prefix) |t| try stepped.step(t, null, null, null, null, null);
    for (batch, 0..) |t, i| try stepped.step(t, expected[i * v ..][0..v], null, null, null, null);
    var verified = try Plan.init(alloc, b, view, binding, 32, 16, .f32, false, true);
    defer verified.deinit();
    for (prefix) |t| try verified.step(t, null, null, null, null, null);
    try verified.verify(batch, actual, null, null, null);
    if (verified.state.position != tokens.len) return error.PositionMismatch;
    try compareLogitRows("Verify (8 rows)", v, expected, actual, boundsOf(spec, binding).chunk_max_abs, boundsOf(spec, binding).chunk_rel_rms);
    var greedy = try Plan.init(alloc, b, view, binding, 32, 16, .f32, false, true);
    defer greedy.deinit();
    for (prefix) |t| try greedy.step(t, null, null, null, null, null);
    var ids: [8]u32 = undefined;
    try greedy.verifyGreedy(batch, &ids, null, null);
    for (ids, 0..) |id, i| if (id != argmaxOf(actual[i * v ..][0..v])) return error.VerifyGreedyMismatch;
    // A plan without the verify head refuses the batch untouched.
    if (stepped.verify(batch[0..1], actual[0..v], null, null, null)) |_| return error.ExpectedNoDraftBlock else |err| if (err != error.NoDraftBlock) return err;
    std.debug.print("Verify check passed: 8 rows after a stepped prefix match the steps, and the greedy batch their argmax.\n", .{});
}

/// Step token 1, snapshot, step token 2 → logits A; restore, step
/// token 2 → logits B; A == B bit for bit. A third step after the restore
/// equals the same step of a never-snapshotted run. A session of another
/// capacity refuses the snapshot untouched, and a poisoned session refuses
/// to snapshot until reset.
fn checkSnapshot(comptime spec: Spec, comptime Model: type, alloc: std.mem.Allocator, first: *Model, second: *Model, other: *Model, a: []f32, b: []f32) !void {
    const word = spec.tokens[0];
    const comma = spec.tokens[1];
    const c = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(c);
    const d = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(d);
    first.reset();
    second.reset();
    try first.step(word, null, null);
    var snap = try first.state().snapshot(alloc);
    defer snap.deinit();
    if (snap.position != 1) return error.SnapshotPositionMismatch;
    try first.step(comma, a, null);
    try first.state().restore(&snap);
    if (first.state().position != 1) return error.RestorePositionMismatch;
    try first.step(comma, b, null);
    if (!std.mem.eql(f32, a, b)) return error.SnapshotRestoreMismatch;
    try first.step(word, c, null);
    try second.step(word, null, null);
    try second.step(comma, null, null);
    try second.step(word, d, null);
    if (!std.mem.eql(f32, c, d) or first.state().position != 3 or second.state().position != 3) return error.SnapshotContinuationMismatch;
    // Another capacity: typed refusal, session untouched.
    if (other.state().restore(&snap)) |_| return error.ExpectedSnapshotMismatch else |err| if (err != error.SnapshotMismatch) return err;
    if (other.state().position != 0) return error.RestoreTouchedSession;
    // A poisoned session has no committed state to keep.
    first.reset();
    var context: u8 = 0;
    if (first.step(word, null, .{ .context = &context, .check = cancelCheck })) |_| return error.ExpectedCancellation else |err| if (err != error.Cancelled) return err;
    if (first.state().snapshot(alloc)) |_| return error.ExpectedPoisonedSession else |err| if (err != error.SessionNotReady) return err;
    first.reset();
    std.debug.print("Snapshot check passed: restore reproduces the next step's logits bit for bit ({d} bytes at position 1), the continuation matches an unsnapshotted run, other capacities and poisoned sessions are refused.\n", .{snap.bytes()});
}

/// The accepted-prefix recovery contract. Step a header token, checkpoint,
/// then consume a `rows`-token batch. For every accepted length `a` in
/// `[0, rows]`, rewind, consume the batch again, recover the accepted prefix
/// (a Metal tape replays it, otherwise the prefix is replayed after a
/// rewind), and step the next token; the logits must match a second executor that consumed the same
/// tokens one by one from scratch. Replay is the same sequential arithmetic on
/// the CPU (bit-identical); on Metal the batch is chunked, so the family's
/// configuration's chunk-versus-step tolerance (`boundsOf`) applies and the difference is printed. Then the
/// refusals: rewind without a checkpoint, truncate on a recurrent layout, a
/// cancelled batch poisoning the session, and an over-capacity batch refused
/// before any write. `same_argmax` also holds the greedy token; an expert
/// configuration drops it on the specialized kernels, where a router
/// near-tie in the reference swaps an expert, and holds it in a second pass
/// through the generic F32 kernels at a tight bound.
fn recoveryCheck(comptime spec: Spec, comptime Model: type, alloc: std.mem.Allocator, io: std.Io, first: *Model, second: *Model, other: *Model, rows: usize, use_metal: bool, bounds: Bounds, same_argmax: bool) !void {
    const count = rows + 1;
    const capacity = first.state().capacity;
    const tokens = try alloc.alloc(u32, @max(count + 1, capacity + 1));
    defer alloc.free(tokens);
    var seed: u32 = 0x9e3779b9;
    for (tokens) |*t| {
        seed = seed *% 1664525 +% 1013904223;
        t.* = seed % @as(u32, @intCast(spec.vocabulary));
    }
    const a = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(a);
    const b = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(b);

    first.reset();
    second.reset();
    try first.step(tokens[0], null, null);
    const checkpoint_start = std.Io.Clock.awake.now(io);
    try first.checkpoint();
    const checkpoint_time = checkpoint_start.durationTo(std.Io.Clock.awake.now(io));
    for (0..rows + 1) |accepted| {
        if (accepted > 0) try first.rewind();
        try first.batch(tokens[1 .. 1 + rows]);
        try first.recover(tokens[1 .. 1 + accepted]);
        try first.step(tokens[1 + accepted], a, null);
        second.reset();
        for (tokens[0 .. 1 + accepted]) |t| try second.step(t, null, null);
        try second.step(tokens[1 + accepted], b, null);
        if (use_metal) {
            try compareRecovery(rows, b, a, bounds.chunk_max_abs, bounds.chunk_rel_rms, same_argmax);
        } else if (!std.mem.eql(f32, a, b)) return error.RecoveryMismatch;
    }
    // A taped batch keeps its rows pending: a checkpoint is refused until a
    // recovery settles them, and a replay past the batch is refused.
    try first.rewind();
    try first.batch(tokens[1 .. 1 + rows]);
    const taped = first.state().pending_rows > 0;
    if (taped) {
        if (first.checkpoint()) |_| return error.ExpectedReplayPending else |err| if (err != error.ReplayPending) return err;
        if (first.replayRows(rows + 1)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    const rewind_start = std.Io.Clock.awake.now(io);
    try first.rewind();
    const rewind_time = rewind_start.durationTo(std.Io.Clock.awake.now(io));
    std.debug.print("Recovery check passed ({d} rows{s}): checkpoint {d:.3} ms, rewind {d:.3} ms, region {d} bytes.\n", .{
        rows, if (taped) ", tape replay" else "", checkpoint_time.toMilliseconds(), rewind_time.toMilliseconds(), first.state().checkpoint_region.len,
    });

    // Rewind without a live checkpoint; a replay without a batch is refused.
    first.reset();
    if (first.rewind()) |_| return error.ExpectedNoCheckpoint else |err| if (err != error.NoCheckpoint) return err;
    if (taped) if (first.replayRows(0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;

    // Position truncate: a recurrent layout refuses, an attention-only one accepts.
    first.reset();
    try first.step(tokens[0], null, null);
    try first.checkpoint();
    try first.step(tokens[1], null, null);
    if (first.state().hasRecurrent()) {
        if (first.truncate(1)) |_| return error.ExpectedRecurrentRefusal else |err| if (err != error.RecurrentStateNotRewindable) return err;
    } else {
        try first.truncate(1);
        if (first.state().position != 1) return error.TruncatePositionMismatch;
    }

    // A cancelled batch poisons the session exactly as a cancelled step does.
    first.reset();
    try first.step(tokens[0], null, null);
    try first.checkpoint();
    var context: u8 = 0;
    if (first.prefill(tokens[1 .. 1 + rows], null, .{ .context = &context, .check = cancelCheck })) |_| return error.ExpectedCancellation else |err| if (err != error.Cancelled) return err;
    if (first.checkpoint()) |_| return error.ExpectedPoisonedSession else |err| if (err != error.SessionNotReady) return err;
    if (first.rewind()) |_| return error.ExpectedPoisonedSession else |err| if (err != error.SessionNotReady) return err;
    first.reset();
    if (first.rewind()) |_| return error.ExpectedNoCheckpoint else |err| if (err != error.NoCheckpoint) return err;

    // A batch past the capacity is refused before the first write.
    other.reset();
    try other.step(tokens[0], null, null);
    const before = other.state().position;
    if (other.prefill(tokens[0..other.state().capacity], null, null)) |_| return error.ExpectedContextFull else |err| if (err != error.ContextFull) return err;
    if (other.state().position != before) return error.OverflowTouchedSession;
}

/// The prediction block against the reference's pinned trace, on the CPU
/// reference or, when a backend is given, on the Metal plan: at position 0
/// pair the first token with a zero hidden, at position 1 pair the second with
/// the first position's target hidden. Both the block's `h_nextn` and its
/// greedy token must match. The trace was captured from the pinned reference
/// with an F32 cache; the tolerances are the bring-up block tolerances
/// (docs/engine/speculative-decoding.md).
fn checkDraft(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, view: inference.weights.View, binding: spec.Family.Binding, draft: Draft, backend: ?*inference.metal.Backend) !void {
    const Runtime = spec.Family.Runtime;
    const hidden = draft.hidden;
    const width = draft.commit;
    const logits = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits);
    const zeros = try alloc.alloc(f32, width);
    defer alloc.free(zeros);
    @memset(zeros, 0);
    const h_prev = try alloc.alloc(f32, width);
    defer alloc.free(h_prev);
    for (h_prev, 0..) |*v, i| v.* = std.mem.bytesToValue(f32, draft.p1_hprev[i * 4 ..][0..4]);

    // One executor per run: the CPU reference, or the plan alone when a
    // backend is given (the CPU half is the CPU tier's gate).
    if (backend == null) {
        var runtime = try Runtime.init(alloc, io, view, binding, 4, false, true);
        defer runtime.deinit();
        try runtime.draftForward(zeros, draft.tokens[0], 0, logits);
        try compareDraft("cpu position 0", draft.p0_h, runtime.draft_h, draft.max_abs, draft.rel_rms);
        if (argmax(logits) != draft.greedy[0]) return error.DraftGreedyMismatch;
        try runtime.draftForward(h_prev, draft.tokens[1], 1, logits);
        try compareDraft("cpu position 1", draft.p1_h, runtime.draft_h, draft.max_abs, draft.rel_rms);
        if (argmax(logits) != draft.greedy[1]) return error.DraftGreedyMismatch;
    }

    if (backend) |b| {
        const Plan = spec.Family.Plan;
        var plan = try Plan.init(alloc, b, view, binding, 4, 4, .f32, false, true);
        defer plan.deinit();
        try plan.draftForwardHost(zeros, draft.tokens[0], 0, null, null, logits);
        try compareDraft("metal f32 position 0", draft.p0_h, plan.draft_h.floats()[0..hidden], draft.max_abs, draft.rel_rms);
        if (argmax(logits) != draft.greedy[0]) return error.DraftGreedyMismatch;
        try plan.draftForwardHost(h_prev, draft.tokens[1], 1, null, null, logits);
        try compareDraft("metal f32 position 1", draft.p1_h, plan.draft_h.floats()[0..hidden], draft.max_abs, draft.rel_rms);
        if (argmax(logits) != draft.greedy[1]) return error.DraftGreedyMismatch;

        // The F16 cache's rounding of the block's keys and values at the
        // family's recorded tolerance, the same rows.
        const bounds = spec.bounds;
        var half = try Plan.init(alloc, b, view, binding, 4, 4, .f16, false, true);
        defer half.deinit();
        try half.draftForwardHost(zeros, draft.tokens[0], 0, null, null, logits);
        try compareDraft("metal f16 position 0", draft.p0_h, half.draft_h.floats()[0..hidden], bounds.half_max_abs, bounds.half_rel_rms);
        if (argmax(logits) != draft.greedy[0]) return error.DraftGreedyMismatch;
        try half.draftForwardHost(h_prev, draft.tokens[1], 1, null, null, logits);
        try compareDraft("metal f16 position 1", draft.p1_h, half.draft_h.floats()[0..hidden], bounds.half_max_abs, bounds.half_rel_rms);
        if (argmax(logits) != draft.greedy[1]) return error.DraftGreedyMismatch;

        // `prefill` yields the target row of every token (the
        // drafter's commit input); it must reproduce `verify`'s rows, which
        // are already checked.
        const rows = draft.tokens.len;
        const prefill_hidden = try alloc.alloc(f32, rows * width);
        defer alloc.free(prefill_hidden);
        const verify_hidden = try alloc.alloc(f32, rows * width);
        defer alloc.free(verify_hidden);
        const verify_rows = try alloc.alloc(f32, rows * spec.vocabulary);
        defer alloc.free(verify_rows);
        var chunked = try Plan.init(alloc, b, view, binding, 4, 4, .f32, false, true);
        defer chunked.deinit();
        try chunked.prefill(&draft.tokens, null, null, null, null, prefill_hidden, null);
        var verified = try Plan.init(alloc, b, view, binding, 4, 4, .f32, false, true);
        defer verified.deinit();
        try verified.verify(&draft.tokens, verify_rows, null, verify_hidden, null);
        var hidden_max_abs: check_stats.Worst = .{};
        for (verify_hidden, prefill_hidden) |e, a| hidden_max_abs.observe(@abs(@as(f64, e) - a));
        if (!hidden_max_abs.within(draft.rows_max_abs)) {
            std.debug.print("Prefill hidden rows differ from verify's: max abs {e:.3} (bound {e:.0}).\n", .{ hidden_max_abs.shown(), draft.rows_max_abs });
            return error.PrefillHiddenMismatch;
        }
        std.debug.print("Prefill hidden check passed: {d} rows match verify (max abs {e:.3}).\n", .{ rows, hidden_max_abs.shown() });
    }
    std.debug.print("Draft block check passed ({s}): positions 0 and 1 match the pinned trace; greedy tokens {d} and {d}.\n", .{ if (backend != null) "metal" else "cpu", draft.greedy[0], draft.greedy[1] });
}

/// The block's cache rides the session's recovery: `reset` clears it and a
/// checkpoint/rewind leaves it rewritable, so the same row reproduces its
/// hidden. `propose` is deterministic across two independently reset runners.
/// Runs on the CPU reference or the Metal plan (whichever backend is given;
/// null selects the CPU reference).
fn draftRecoveryCheck(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, backend: ?*inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding, draft: Draft) !void {
    const Family = spec.Family;
    const width = draft.commit;
    const zeros = try alloc.alloc(f32, width);
    defer alloc.free(zeros);
    @memset(zeros, 0);
    const h_prev = try alloc.alloc(f32, width);
    defer alloc.free(h_prev);
    for (h_prev, 0..) |*v, i| v.* = std.mem.bytesToValue(f32, draft.p1_hprev[i * 4 ..][0..4]);
    const before = try alloc.alloc(f32, draft.hidden);
    defer alloc.free(before);

    var first: DraftRunner(spec) = if (backend) |b|
        .{ .metal = try Family.Plan.init(alloc, b, view, binding, 8, 8, .f32, true, true) }
    else
        .{ .cpu = try Family.Runtime.init(alloc, io, view, binding, 8, true, true) };
    defer first.deinit();
    var second: DraftRunner(spec) = if (backend) |b|
        .{ .metal = try Family.Plan.init(alloc, b, view, binding, 8, 8, .f32, true, true) }
    else
        .{ .cpu = try Family.Runtime.init(alloc, io, view, binding, 8, true, true) };
    defer second.deinit();

    // Reset clears both the block's cache and its pending target hidden.
    try first.forward(zeros, draft.tokens[0], 0, null, null);
    @memcpy(before, first.blockHidden());
    first.reset();
    try first.forward(zeros, draft.tokens[0], 0, null, null);
    if (!std.mem.eql(f32, before, first.blockHidden())) return error.DraftResetMismatch;

    // A checkpoint/rewind leaves the block's row rewritable to the same bytes.
    first.reset();
    try first.forward(zeros, draft.tokens[0], 0, null, null);
    try first.checkpoint();
    try first.forward(h_prev, draft.tokens[1], 1, null, null);
    @memcpy(before, first.blockHidden());
    try first.rewind();
    try first.forward(h_prev, draft.tokens[1], 1, null, null);
    if (!std.mem.eql(f32, before, first.blockHidden())) return error.DraftRewindMismatch;

    // Two reset runners propose the same greedy chain.
    var one: [4]u32 = undefined;
    var two: [4]u32 = undefined;
    first.reset();
    second.reset();
    _ = try first.propose(draft.tokens[0], &one, .{});
    _ = try second.propose(draft.tokens[0], &two, .{});
    if (!std.mem.eql(u32, &one, &two)) return error.DraftProposeMismatch;
    std.debug.print("Draft recovery check passed ({s}): reset and rewind reproduce the block's hidden; propose is deterministic.\n", .{if (backend != null) "metal" else "cpu"});
}

/// `Plan.commit` over a 16-token prefix in one batched forward against
/// committing the same rows one at a time (`draftForwardHost`): the proposed
/// chains must match and the block logits agree within the block's bound
/// (2e-2 max abs / 1e-3 relative RMS). The two plans consume the same prefix,
/// so the batched `prefill` also yields the target hidden the serial path is
/// driven with.
fn draftBatchCommitCheck(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding) !void {
    const Plan = spec.Family.Plan;
    const hidden = spec.draft.?.commit;
    const count = 16;
    const draft_n = 4;
    const tokens = try alloc.alloc(u32, count);
    defer alloc.free(tokens);
    var seed: u32 = 0xc0ffee;
    for (tokens) |*t| {
        seed = seed *% 1664525 +% 1013904223;
        t.* = seed % 150000;
    }
    const hidden_rows = try alloc.alloc(f32, count * hidden);
    defer alloc.free(hidden_rows);

    var batched = try Plan.init(alloc, b, view, binding, 2 * count, count, .f32, false, true);
    defer batched.deinit();
    var serial = try Plan.init(alloc, b, view, binding, 2 * count, count, .f32, false, true);
    defer serial.deinit();
    try batched.prefill(tokens, null, null, null, null, hidden_rows, null);
    try serial.prefill(tokens, null, null, null, null, null, null);
    try batched.commit(tokens, hidden_rows);
    for (tokens, 0..) |token, i| {
        const h_prev: []const f32 = if (i == 0) serial.draft_pending_h.floats()[0..hidden] else hidden_rows[(i - 1) * hidden ..][0..hidden];
        try serial.draftForwardHost(h_prev, token, i, null, null, null);
    }
    @memcpy(serial.draft_pending_h.floats()[0..hidden], hidden_rows[hidden_rows.len - hidden ..][0..hidden]);

    const seed_token = tokens[count - 1];
    var a: [draft_n]u32 = undefined;
    var c: [draft_n]u32 = undefined;
    const na = try batched.propose(seed_token, &a, .{});
    const nc = try serial.propose(seed_token, &c, .{});
    if (na != nc or !std.mem.eql(u32, a[0..na], c[0..nc])) return error.BatchedCommitDraftMismatch;

    const logits_a = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits_a);
    const logits_b = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits_b);
    try batched.draftForwardHost(batched.draft_pending_h.floats()[0..hidden], seed_token, count, null, null, logits_a);
    try serial.draftForwardHost(serial.draft_pending_h.floats()[0..hidden], seed_token, count, null, null, logits_b);
    try compareDraft("batched vs serial commit", std.mem.sliceAsBytes(logits_b), logits_a, spec.draft.?.max_abs, spec.draft.?.rel_rms);
    std.debug.print("Batched commit check passed: {d} tokens batched match the serial commit ({d} drafts identical).\n", .{ count, na });
}

/// Greedy speculation against ordinary greedy decoding. Two seeded sessions
/// consume the pinned prompt; the first decodes token by token, the second
/// proposes a draft block, verifies it greedily, recovers the accepted prefix,
/// and continues from the correction. On the CPU reference the outputs must be
/// token for token identical (the replay is the same sequential arithmetic);
/// on Metal the verify batch uses the chunk tiles, so the first divergence is
/// recorded by position rather than failed.
fn speculativeCheck(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, model_path: []const u8, use_metal: bool, draft_model: ?[]const u8, prompt_profile: ?inference.profiles.Profile) !void {
    // The runner-level half drives the prediction block; a DFlash2 drafter is
    // checked through the engine's loop alone, on either executor.
    if (draft_model) |path| {
        var peek = try inference.weights.Mapped.open(alloc, io, path);
        const flash = inference.models.dflash2.isDflash2(&peek.document);
        peek.deinit(io);
        if (flash) return speculativeLoop(alloc, io, model_path, use_metal, draft_model, prompt_profile);
    }
    const Family = spec.Family;
    const draft = spec.draft.?;
    const hidden = draft.commit;
    const block_drafts = 4;
    const generated = 12;
    const capacity = spec.tokens.len + generated + block_drafts + 2;
    var backend: ?inference.metal.Backend = null;
    defer if (backend) |*b| b.deinit();
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
    }
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(Family, alloc, io, mapped, draft_model, &companion);
    const view = mapped.view();
    const Runner = DraftRunner(spec);
    var sequential: Runner = if (backend) |*b|
        .{ .metal = try Family.Plan.init(alloc, b, view, binding, capacity, 8, .f32, true, false) }
    else
        .{ .cpu = try Family.Runtime.init(alloc, io, view, binding, capacity, true, false) };
    defer sequential.deinit();
    var speculative: Runner = if (backend) |*b|
        .{ .metal = try Family.Plan.init(alloc, b, view, binding, capacity, 8, .f32, true, true) }
    else
        .{ .cpu = try Family.Runtime.init(alloc, io, view, binding, capacity, true, true) };
    defer speculative.deinit();
    const logits = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits);
    const prompt = [_]u32{ draft.tokens[0], draft.tokens[1] };
    const prompt_hidden = try alloc.alloc(f32, prompt.len * hidden);
    defer alloc.free(prompt_hidden);
    const base = try alloc.alloc(u32, generated);
    defer alloc.free(base);
    const result = try alloc.alloc(u32, generated);
    defer alloc.free(result);
    const drafts = try alloc.alloc(u32, block_drafts);
    defer alloc.free(drafts);
    const batch = try alloc.alloc(u32, block_drafts + 1);
    defer alloc.free(batch);
    const choices = try alloc.alloc(u32, block_drafts + 1);
    defer alloc.free(choices);
    const h_rows = try alloc.alloc(f32, (block_drafts + 1) * hidden);
    defer alloc.free(h_rows);

    // The token-by-token baseline.
    try sequential.prefill(&prompt, logits);
    var base_count: usize = 0;
    var next = argmax(logits);
    while (base_count < generated) : (base_count += 1) {
        base[base_count] = next;
        if (base_count + 1 == generated) break;
        try sequential.step(next, logits);
        next = argmax(logits);
    }

    // The speculative run: commit the prompt, then batch-verify each position.
    for (prompt, 0..) |token, i| {
        try speculative.step(token, logits);
        @memcpy(prompt_hidden[i * hidden ..][0..hidden], speculative.lastHidden());
    }
    try speculative.commit(&prompt, prompt_hidden);
    var count: usize = 0;
    var seed = argmax(logits);
    var accepted_total: usize = 0;
    var proposed_total: usize = 0;
    // The correction is already emitted when a batch ends; the next iteration
    // uses it as the seed without emitting it again.
    var carried = false;
    while (count < generated) {
        if (!carried) {
            result[count] = seed;
            count += 1;
            if (count == generated) break;
        }
        carried = false;
        const room = speculative.state().capacity - speculative.state().position - 1;
        const k = @min(block_drafts, room);
        const n = try speculative.propose(seed, drafts[0..k], .{});
        try speculative.checkpoint();
        batch[0] = seed;
        @memcpy(batch[1 .. 1 + n], drafts[0..n]);
        try speculative.verifyGreedy(batch[0 .. 1 + n], choices[0 .. 1 + n], h_rows[0 .. (1 + n) * hidden]);
        var accepted: usize = 0;
        while (accepted < n and choices[accepted] == drafts[accepted]) accepted += 1;
        accepted_total += accepted;
        proposed_total += n;
        const correction = choices[accepted];
        try speculative.recover(batch[0 .. 1 + accepted]);
        try speculative.commit(batch[0 .. 1 + accepted], h_rows[0 .. (1 + accepted) * hidden]);
        for (drafts[0..accepted]) |token| {
            if (count == generated) break;
            result[count] = token;
            count += 1;
        }
        if (count == generated) break;
        result[count] = correction;
        count += 1;
        seed = correction;
        carried = true;
    }

    var divergence: ?usize = null;
    for (base, result, 0..) |expected, actual, i| {
        if (expected != actual) {
            divergence = i;
            break;
        }
    }
    if (divergence) |at| {
        std.debug.print("Speculative greedy diverges from ordinary greedy at position {d} ({s}): sequential {d}, speculative {d}.\n", .{ at, if (backend != null) "metal chunk-versus-step" else "cpu", base[at], result[at] });
        if (backend == null) return error.SpeculativeMismatch;
    } else {
        std.debug.print("Speculative greedy passed ({s}): {d} tokens identical to ordinary greedy decoding; accepted {d}/{d} drafts.\n", .{ if (backend != null) "metal" else "cpu", generated, accepted_total, proposed_total });
    }
    // The same comparison through the engine's loop, which owns the seed,
    // batch, recover, and emission control flow the primitives above do not.
    // Backend-independent, so the Metal run covers it and the slow CPU oracle
    // stays on the primitives.
    if (use_metal) try speculativeLoop(alloc, io, model_path, use_metal, draft_model, prompt_profile);
    if (backend) |*b| try penaltyCheck(spec, alloc, b, view, binding);
    if (backend) |*b| try verifyTopKCheck(spec, alloc, b, view, binding);
}

/// The last rows of a long prompt from one history: the Metal plan prefills
/// all but the last three tokens in its own chunks (F32 cache), its session
/// is restored into the CPU reference, and both step the last three. The
/// logits of each step are held to the trace gates' bounds. A fixture trace
/// cannot be held to them this deep: Metal's and the CPU's histories part
/// within the prompt, most likely at a router near-tie their rounding
/// decides (record/qwen4.md § Long context on Metal (2026-12-15)).
fn longHistory(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, tokens_path: []const u8) !void {
    const Family = spec.Family;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tokens_path, alloc, .limited(16 << 20));
    defer alloc.free(bytes);
    const parsed = try std.json.parseFromSlice([]const u32, alloc, bytes, .{});
    defer parsed.deinit();
    const tokens = parsed.value;
    const tail = 3;
    if (tokens.len <= tail or tokens.len > inference.max_capacity) return error.InvalidTokenArray;
    const cut = tokens.len - tail;
    const capacity = tokens.len + 8;
    const binding = try Family.bind(alloc, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
        return err;
    };
    defer backend.deinit();
    var plan = try Family.Plan.init(alloc, &backend, mapped.view(), binding, capacity, Family.Plan.preferredChunk(binding, 256), .f32, false, false);
    defer plan.deinit();
    const started = std.Io.Clock.awake.now(io);
    try plan.prefill(tokens[0..cut], null, null, null, null, null, null);
    const took = started.durationTo(std.Io.Clock.awake.now(io));
    var snapshot = try plan.state.snapshot(alloc);
    defer snapshot.deinit();
    var reference = try Family.Runtime.init(alloc, io, mapped.view(), binding, capacity, false, false);
    defer reference.deinit();
    try reference.state.restore(&snapshot);
    const expected = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(actual);
    std.debug.print("Long history: {d} tokens prefilled on Metal in {d} ms, restored into the CPU reference\n", .{ cut, took.toMilliseconds() });
    for (tokens[cut..], cut..) |t, at| {
        try plan.step(t, actual, null, null, null, null);
        try reference.step(t, expected, null);
        const d = Difference.of(expected, actual);
        std.debug.print("  position {d}: Metal against the CPU from the same history: max abs {e:.3}, relative RMS {e:.3}, argmax {d}/{d} (bounds 2e-3 / 1e-4)\n", .{ at, d.max_abs, d.rel_rms, d.arg_expected, d.arg_actual });
        if (d.max_abs > 2e-3 or d.rel_rms > 1e-4 or d.arg_expected != d.arg_actual) return error.LongHistoryMismatch;
    }
}

/// Prefills a token array on Metal in the plan's own chunks, F16 cache,
/// no drafter, and writes the last row's logits to `out_path` as
/// little-endian f32: two builds' files are compared byte for byte (`cmp`)
/// to show a change to prefill leaves its arithmetic identical.
fn prefillIdentity(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, tokens_path: []const u8, out_path: []const u8) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tokens_path, alloc, .limited(16 << 20));
    defer alloc.free(bytes);
    const parsed = try std.json.parseFromSlice([]const u32, alloc, bytes, .{});
    defer parsed.deinit();
    const tokens = parsed.value;
    if (tokens.len == 0 or tokens.len > inference.max_capacity) return error.InvalidTokenArray;
    var eng = try inference.engine.Engine.open(alloc, io, model_path, .metal, @max(tokens.len, 32768), .f16, null, .none);
    defer eng.deinit();
    const logits = try alloc.alloc(f32, eng.vocab.tokens.len);
    defer alloc.free(logits);
    const started = std.Io.Clock.awake.now(io);
    try eng.model.prefill(tokens, logits, null, null, null, null, null);
    const took = started.durationTo(std.Io.Clock.awake.now(io));
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
    const file = try std.Io.Dir.cwd().createFile(io, out_path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    for (logits) |value| try writer.interface.writeInt(u32, @bitCast(value), .little);
    try writer.interface.flush();
    std.debug.print("Prefilled {d} tokens in {d:.1} s; the last row's {d} logits are in {s}\n", .{ tokens.len, @as(f64, @floatFromInt(took.nanoseconds)) / 1e9, logits.len, out_path });
}

/// A depth pass's bounds: every row's logits within both, and, when
/// `same_argmax`, on the stepped decode's greedy token.
const DepthBounds = struct { max_abs: f64, rel_rms: f64, same_argmax: bool };
/// One comparison of the depth check: `generic` runs both sides through the
/// generic F32 tiles and matvecs instead of the specialized kernels.
/// `routed` holds the rows before the first whose experts differ from the
/// step's, and at least one: past it the two run different experts, and
/// every later row reads what that row left in the caches.
const DepthPass = struct { label: []const u8, generic: bool, bounds: DepthBounds, routed: bool = false };
// Twice the worst measured on both attention routes (1.8e-2 max abs at 4K,
// 1.02e-3 relative RMS at 32K: the multi-row weight tiles' half operands,
// flat with depth); a causal limit off by the batch reads 4.7e-2 relative
// RMS with the greedy token unchanged.
const qwen35_depth = [_]DepthPass{.{ .label = "specialized", .generic = false, .bounds = .{ .max_abs = 4e-2, .rel_rms = 2e-3, .same_argmax = true } }};
// Twice the worst over 512, 4,096, 16,384, and 32,639 tokens
// (docs/benchmarks/record/metal-backend.md § Verify rows at depth on
// Gemma 4). On the 26B-A4B a verify row's experts go through the same
// gathered matvec as a step, so the chunked prefill's router near-ties do
// not arise; the generic F32 pass bounds the schedule without the
// half-operand tiles.
const gemma4_dense_depth = [_]DepthPass{.{ .label = "specialized", .generic = false, .bounds = .{ .max_abs = 1.5e-1, .rel_rms = 1.6e-2, .same_argmax = true } }};
const gemma4_expert_depth = [_]DepthPass{
    .{ .label = "specialized", .generic = false, .bounds = .{ .max_abs = 3e-2, .rel_rms = 1.5e-3, .same_argmax = true } },
    .{ .label = "generic F32", .generic = true, .bounds = .{ .max_abs = 1.5e-2, .rel_rms = 8e-4, .same_argmax = true } },
};

// Twice the worst over 512 to 65,407 tokens (docs/benchmarks/record/qwen4.md
// § The prediction block). The specialized tiles' rounding swaps a nearly
// tied expert on some rows, which moves the logits by up to half their RMS,
// so that pass stops at the first swap; the generic pass holds every row.
const qwen4_depth = [_]DepthPass{
    .{ .label = "specialized", .generic = false, .bounds = .{ .max_abs = 8.5e-2, .rel_rms = 4.7e-3, .same_argmax = true }, .routed = true },
    .{ .label = "generic F32", .generic = true, .bounds = .{ .max_abs = 2e-3, .rel_rms = 1.4e-4, .same_argmax = true } },
};

/// A batch's and its steps' experts, one sorted set a layer and row.
const DepthRouting = struct {
    const rows = 4;
    const max_layers = 64;
    const max_k = 16;
    const Sets = [max_layers][rows][max_k]u32;
    sets: *Sets,
    row: usize = 0,

    fn experts(context: *anyopaque, routing: inference.observer.Routing) !void {
        const self: *DepthRouting = @ptrCast(@alignCast(context));
        if (routing.layer >= max_layers or routing.k > max_k or self.row + routing.rows > rows) return error.InvalidShape;
        for (0..routing.rows) |r| {
            const set = self.sets[routing.layer][self.row + r][0..routing.k];
            @memcpy(set, routing.indices[r * routing.k ..][0..routing.k]);
            std.mem.sort(u32, set, {}, std.sort.asc(u32));
        }
    }

    /// The first row and layer whose sets differ.
    fn firstSwap(a: *const Sets, b: *const Sets) ?struct { row: usize, layer: usize } {
        for (0..rows) |r| for (0..max_layers) |il| if (!std.mem.eql(u32, &a[il][r], &b[il][r])) return .{ .row = r, .layer = il };
        return null;
    }
};

/// The depth check's passes for the file: the family from its architecture,
/// and on Gemma whether it is an expert configuration.
fn depthPasses(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8) ![]const DepthPass {
    var mapped = try inference.weights.Mapped.open(alloc, io, model_path);
    defer mapped.deinit(io);
    const architecture = mapped.document.string("general.architecture") orelse return error.MissingMetadata;
    return switch (try inference.models.select(architecture)) {
        .qwen35 => &qwen35_depth,
        .gemma4 => if (mapped.document.get("gemma4.expert_count") != null) &gemma4_expert_depth else &gemma4_dense_depth,
        .qwen4exp => &qwen4_depth,
        else => error.VerifyDepthUnsupported,
    };
}

/// A 4-row verify batch against stepped decode from the same restored state
/// at the depth of a token array (its tokens less the last, a saved prefix
/// under `prefix_dir`, keyed as `bench --speculative on` keys it so the
/// speed loop's files serve): the seed and three fixed drafts, each row's
/// logits within the family's depth bounds (`depthPasses`). Metal, F16
/// cache, `capacity` rows (`--capacity`, 32,768 unless the gate names
/// another), the drafter loaded (`draft_path` as the
/// catalogue entry names it; Qwen loads its embedded block).
fn verifyAtDepth(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, draft_path: ?[]const u8, tokens_path: []const u8, prefix_dir: []const u8, capacity: usize) !void {
    const engine = inference.engine;
    const prefix_cache = inference.prefix_cache;
    const rows = 4;
    const passes = try depthPasses(alloc, io, model_path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, tokens_path, alloc, .limited(16 << 20));
    defer alloc.free(bytes);
    const parsed = try std.json.parseFromSlice([]const u32, alloc, bytes, .{});
    defer parsed.deinit();
    const tokens = parsed.value;
    if (tokens.len < rows or tokens.len + rows > capacity) return error.InvalidTokenArray;
    var eng = try engine.Engine.open(alloc, io, model_path, .metal, capacity, .f16, null, .{ .preferred = draft_path });
    defer eng.deinit();
    if (eng.model.drafter() == null) return error.DraftSourceMissing;
    const gpu = eng.model.gpu() orelse return error.VerifyDepthNeedsMetal;
    const prefix = tokens[0 .. tokens.len - 1];
    const key: prefix_cache.Key = .{ .model = try prefix_cache.modelDigest(io, model_path, draft_path), .tokens = prefix_cache.tokenDigest(prefix), .layout = eng.model.session().layout_digest };
    const dir = try std.Io.Dir.cwd().createDirPathOpen(io, prefix_dir, .{});
    defer dir.close(io);
    const started = std.Io.Clock.awake.now(io);
    const saved = prefix_cache.load(alloc, io, dir, key) catch |err| switch (err) {
        error.PrefixMismatch, error.PrefixCorrupt => null,
        else => return err,
    };
    const restored = saved != null;
    var snap = saved orelse blk: {
        eng.model.reset();
        try engine.commitPrompt(&eng, prefix, null, null);
        const fresh = try eng.model.snapshot(alloc);
        prefix_cache.save(io, dir, key, &fresh) catch |err| std.debug.print("could not save the prefix: {s}\n", .{@errorName(err)});
        break :blk fresh;
    };
    defer snap.deinit();
    const prepared = started.durationTo(std.Io.Clock.awake.now(io));
    std.debug.print("Verify rows vs stepped decode at depth {d} (F16 cache; prefix {s} in {d:.1} s):\n", .{ prefix.len, if (restored) "restored" else "prefilled and saved", @as(f64, @floatFromInt(prepared.nanoseconds)) / 1e9 });
    const batch = [rows]u32{ tokens[tokens.len - 1], tokens[0], tokens[1], tokens[2] };
    const vocabulary = eng.vocab.tokens.len;
    const verified = try alloc.alloc(f32, rows * vocabulary);
    defer alloc.free(verified);
    const stepped = try alloc.alloc(f32, rows * vocabulary);
    defer alloc.free(stepped);
    const routing = try alloc.create([2]DepthRouting.Sets);
    defer alloc.destroy(routing);
    var failed = false;
    for (passes) |pass| {
        gpu.generic_only = pass.generic;
        defer gpu.generic_only = false;
        routing.* = @splat(@splat(@splat(@splat(0))));
        var taps = [2]DepthRouting{ .{ .sets = &routing[0] }, .{ .sets = &routing[1] } };
        const observers: [2]?inference.observer.Observer = if (pass.routed) .{ .{ .context = &taps[0], .experts = DepthRouting.experts }, .{ .context = &taps[1], .experts = DepthRouting.experts } } else .{ null, null };
        try eng.model.restore(&snap);
        try eng.model.verify(&batch, vocabulary, .{ .rows = verified }, null, observers[0]);
        try eng.model.restore(&snap);
        for (batch, 0..) |token, i| {
            taps[1].row = i;
            try eng.model.step(token, stepped[i * vocabulary ..][0..vocabulary], null, null, null, observers[1]);
        }
        const swap = DepthRouting.firstSwap(&routing[0], &routing[1]);
        const held = if (swap) |s| s.row else rows;
        var max_abs: f64 = 0;
        var rel_rms: f64 = 0;
        var flipped: usize = 0;
        for (0..held) |i| {
            const d = Difference.of(stepped[i * vocabulary ..][0..vocabulary], verified[i * vocabulary ..][0..vocabulary]);
            if (!(d.max_abs <= max_abs)) max_abs = d.max_abs;
            if (!(d.rel_rms <= rel_rms)) rel_rms = d.rel_rms;
            flipped += @intFromBool(d.arg_expected != d.arg_actual);
        }
        const b = pass.bounds;
        const ok = held > 0 and max_abs <= b.max_abs and rel_rms <= b.rel_rms and (!b.same_argmax or flipped == 0);
        failed = failed or !ok;
        if (swap) |s| std.debug.print("  {s}: row {d} takes another expert than its step from layer {d} on; the rows before it are held\n", .{ pass.label, s.row, s.layer });
        std.debug.print("  {s}: {d} rows, worst max abs {e:.3}, relative RMS {e:.3}, argmax differs on {d} (bounds {e:.1} / {e:.1}{s}){s}\n", .{ pass.label, held, max_abs, rel_rms, flipped, b.max_abs, b.rel_rms, if (b.same_argmax) ", same argmax" else "", if (ok) "" else " FAILED" });
    }
    if (failed) return error.VerifyDepthMismatch;
}

/// The verify batch's per-row top-k readback against the same batch's full
/// rows: two identically configured plans consume the same four tokens, one
/// verifies into full rows and the other into the device readback. For every
/// row and a fixed seed — a nucleus with and without the history penalties,
/// and the full distribution — the
/// readback path must select the token the rows path's `select` selects; a
/// row the readback cannot decide must fall back to the resident logits,
/// which must be bit-identical to the rows plan's, and `select` on those must
/// agree. Exercises the whole readback-or-resident-logits seam on real
/// logits.
fn verifyTopKCheck(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding) !void {
    const Plan = spec.Family.Plan;
    const draft = spec.draft.?;
    const count = 4;
    const capacity = 64;
    var rows_plan = try Plan.init(alloc, b, view, binding, capacity, 8, .f32, false, true);
    defer rows_plan.deinit();
    var topk_plan = try Plan.init(alloc, b, view, binding, capacity, 8, .f32, false, true);
    defer topk_plan.deinit();
    const batch = [count]u32{ draft.tokens[0], draft.tokens[1], 9419, 271 };
    const rows = try alloc.alloc(f32, count * spec.vocabulary);
    defer alloc.free(rows);
    const resident = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(resident);
    const candidates = try alloc.alloc(inference.sampling.Candidate, spec.vocabulary);
    defer alloc.free(candidates);
    var tops: [count]inference.sampling.TopK = undefined;
    const options_sets = [_]inference.sampling.Options{
        .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8 },
        .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8, .presence_penalty = 1.5, .repetition_penalty = 1.1 },
        // The full distribution: a draw inside the readback's mass decides.
        .{ .temperature = 0.7 },
    };
    try rows_plan.verify(&batch, rows, null, null, null);
    for (&tops) |*top| top.* = .{ .temperature = 0.7 };
    try topk_plan.verify(&batch, null, &tops, null, null);
    var decided: usize = 0;
    var fallbacks: usize = 0;
    for (options_sets, 0..) |options, set| {
        var history = try inference.sampling.History.init(alloc, spec.vocabulary);
        defer history.deinit();
        try history.observe(0);
        try history.observe(1);
        try history.observe(draft.tokens[0]);
        for (0..count) |i| {
            const row = rows[i * spec.vocabulary ..][0..spec.vocabulary];
            var topk_sampler = try inference.sampling.Sampler.init(0x51 + set * count + i, options);
            var rows_sampler = try inference.sampling.Sampler.init(0x51 + set * count + i, options);
            const expected = try rows_sampler.select(row, candidates, &history);
            if (try topk_sampler.selectFromHistory(&tops[i], candidates, &history)) |token| {
                decided += 1;
                if (token != expected) return error.VerifyTopKMismatch;
            } else {
                fallbacks += 1;
                try topk_plan.readVerifyRow(i, resident);
                if (!std.mem.eql(f32, resident, row)) return error.VerifyRowMismatch;
                if (try topk_sampler.select(resident, candidates, &history) != expected) return error.VerifyTopKFallbackMismatch;
            }
        }
    }
    std.debug.print("Verify top-k check (metal): {d}/{d} rows decided by the readback, {d} fell back to the resident logits, all equal to the rows path.\n", .{ decided, decided + fallbacks, fallbacks });
}

/// The device history penalties against the sampler on the same logits: two
/// plans consume the same tokens, one steps with the partial top-k readback
/// taken after `nu_penalize`, the other reads full logits back and lets the
/// sampler apply the penalties itself. With one seed each, every selected
/// token must be identical — sampled (the top-k path) and greedy (the argmax
/// path), both with penalties active. Each plan's arithmetic is identical, so
/// the logits the two sides decide on are the same vector.
fn penaltyCheck(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding) !void {
    const Plan = spec.Family.Plan;
    const draft = spec.draft.?;
    const capacity = 64;
    const steps = 8;
    var topk_plan = try Plan.init(alloc, b, view, binding, capacity, 8, .f32, false, false);
    defer topk_plan.deinit();
    var full_plan = try Plan.init(alloc, b, view, binding, capacity, 8, .f32, false, false);
    defer full_plan.deinit();
    const logits = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits);
    const candidates = try alloc.alloc(inference.sampling.Candidate, spec.vocabulary);
    defer alloc.free(candidates);
    var history = try inference.sampling.History.init(alloc, spec.vocabulary);
    defer history.deinit();
    // A history with both ends of the vocabulary and the pinned tokens, so
    // the penalty reaches the ids the head proposes and the id-ordered ties.
    try history.observe(0);
    try history.observe(1);
    try history.observe(spec.vocabulary - 1);
    try history.observe(draft.tokens[0]);
    try history.observe(draft.tokens[1]);

    const options: inference.sampling.Options = .{ .temperature = 0.7, .top_k = 20, .top_p = 0.8, .presence_penalty = 1.5, .repetition_penalty = 1.1 };
    const penalties: inference.sampling.Penalties = .{ .history = &history, .repetition = options.repetition_penalty, .presence = options.presence_penalty };
    try topk_plan.step(draft.tokens[0], null, null, null, null, null);
    try full_plan.step(draft.tokens[0], null, null, null, null, null);
    try topk_plan.step(draft.tokens[1], null, null, null, null, null);
    try full_plan.step(draft.tokens[1], logits, null, null, null, null);

    var top: inference.sampling.TopK = .{ .temperature = options.temperature };
    var topk_sampler = try inference.sampling.Sampler.init(0x9e37, options);
    var full_sampler = try inference.sampling.Sampler.init(0x9e37, options);
    // The seeds come from their own sampler so the two compared streams both
    // start fresh at the first loop draw.
    var seed_sampler = try inference.sampling.Sampler.init(0x9e37, options);
    var token = try seed_sampler.select(logits, candidates, &history);
    for (0..steps) |_| {
        try topk_plan.step(token, null, null, &top, penalties, null);
        const from_topk = (try topk_sampler.selectFrom(&top, candidates)) orelse return error.PenaltyTopKFallback;
        try full_plan.step(token, logits, null, null, null, null);
        const from_full = try full_sampler.select(logits, candidates, &history);
        if (from_topk != from_full) return error.PenaltySampledMismatch;
        try history.observe(token);
        token = from_topk;
    }
    std.debug.print("Penalty check (metal, sampled): {d} tokens identical between the device top-k readback and the full-logit sampler.\n", .{steps});

    // The greedy sibling: the device argmax after the same penalties versus
    // the sampler's penalized argmax, stepped independently from scratch.
    topk_plan.reset();
    full_plan.reset();
    history.reset();
    try history.observe(0);
    try history.observe(1);
    try history.observe(spec.vocabulary - 1);
    try history.observe(draft.tokens[0]);
    try history.observe(draft.tokens[1]);
    var chosen: u32 = undefined;
    try topk_plan.step(draft.tokens[0], null, null, null, null, null);
    try full_plan.step(draft.tokens[0], null, null, null, null, null);
    try topk_plan.step(draft.tokens[1], null, null, null, null, null);
    try full_plan.step(draft.tokens[1], logits, null, null, null, null);
    var greedy_sampler = try inference.sampling.Sampler.init(0, .{ .presence_penalty = options.presence_penalty, .repetition_penalty = options.repetition_penalty });
    var expected = try greedy_sampler.select(logits, candidates, &history);
    for (0..steps) |_| {
        try history.observe(expected);
        try topk_plan.step(expected, null, &chosen, null, penalties, null);
        try full_plan.step(expected, logits, null, null, null, null);
        expected = try greedy_sampler.select(logits, candidates, &history);
        if (chosen != expected) return error.PenaltyGreedyMismatch;
    }
    std.debug.print("Penalty check (metal, greedy): {d} tokens identical between the device argmax and the penalized sampler.\n", .{steps + 1});
}

/// Runs `inference.engine.runLoop` twice on one loaded engine, ordinary greedy
/// then speculative greedy, and requires identical token streams. This is the
/// loop-level check: propose, checkpoint, verify, recover, commit, emission.
/// `prompt_profile` forces the profile of a file whose template is not
/// pinned (Saluki), as its registry entry does.
fn speculativeLoop(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, use_metal: bool, draft_model: ?[]const u8, prompt_profile: ?inference.profiles.Profile) !void {
    const engine = inference.engine;
    const generated = 12;
    // The EOS run's budget: Inkling 2 reasons for about 45 tokens before
    // its reply even at effort off.
    const max_limit = 96;
    const capacity = 160;
    const backend: engine.Backend = if (use_metal) .metal else .cpu;
    const draft: engine.DraftRequest = if (draft_model) |path| .{ .file = path } else .embedded;
    var eng = try engine.Engine.open(alloc, io, model_path, backend, capacity, .f32, prompt_profile, draft);
    defer eng.deinit();
    const prompt = try eng.encode("Hello,");
    defer alloc.free(prompt);
    const vocab = eng.vocab.tokens.len;
    const logits = try alloc.alloc(f32, vocab);
    defer alloc.free(logits);
    const a = try alloc.alloc(u32, max_limit);
    defer alloc.free(a);
    const b = try alloc.alloc(u32, max_limit);
    defer alloc.free(b);
    var sampler = try inference.sampling.Sampler.init(0, .{});
    const no_candidates: []inference.sampling.Candidate = &.{};

    resetForRun(&eng);
    const first = try engine.runLoop(&eng, prompt, generated, &sampler, null, .{}, null, logits, no_candidates, a, null, null);
    resetForRun(&eng);
    const second = try engine.runLoop(&eng, prompt, generated, &sampler, null, .{ .enabled = true, .draft_length = 4 }, null, logits, no_candidates, b, null, null);
    if (first.timing.generated_tokens != second.timing.generated_tokens) return error.SpeculativeLoopLengthMismatch;
    if (!std.mem.eql(u32, a[0..first.timing.generated_tokens], b[0..second.timing.generated_tokens])) return error.SpeculativeLoopMismatch;
    // Partial acceptance: the run rejected at least one draft, so the
    // correction path ran.
    if (second.timing.accepted_drafts >= second.timing.proposed_drafts) return error.SpeculativeNoPartialAcceptance;
    std.debug.print("Speculative loop passed ({s}): {d} tokens identical to ordinary greedy through engine.runLoop; accepted {d}/{d} drafts.\n", .{ if (use_metal) "metal" else "cpu", first.timing.generated_tokens, second.timing.accepted_drafts, second.timing.proposed_drafts });

    const spec: engine.Speculative = .{ .enabled = true, .draft_length = 4 };

    // A forced token: speculation may replace only a batch's correction, so
    // it lands at the first correction from `at` on; the ordinary loop
    // forced at that same index must then emit the identical stream.
    var spec_force: Forcer = .{ .at = 3, .token = prompt[0] };
    resetForRun(&eng);
    const forced_spec = try engine.runLoop(&eng, prompt, generated, &sampler, null, spec, null, logits, no_candidates, b, null, spec_force.hooks());
    const where = spec_force.where orelse return error.ForceNeverApplied;
    if (b[where] != prompt[0]) return error.ForceNotEmitted;
    var plain_force: Forcer = .{ .at = where, .token = prompt[0] };
    resetForRun(&eng);
    const forced_plain = try engine.runLoop(&eng, prompt, generated, &sampler, null, .{}, null, logits, no_candidates, a, null, plain_force.hooks());
    if (plain_force.where != where) return error.ForcePositionMismatch;
    if (!std.mem.eql(u32, a[0..forced_plain.timing.generated_tokens], b[0..forced_spec.timing.generated_tokens])) return error.ForcedStreamMismatch;
    std.debug.print("Forced token passed: token {d} at index {d}, speculative and ordinary streams identical over {d} tokens.\n", .{ prompt[0], where, forced_plain.timing.generated_tokens });

    // Budget inside a batch: a limit below what the first batch would emit.
    resetForRun(&eng);
    const short = try engine.runLoop(&eng, prompt, 3, &sampler, null, spec, null, logits, no_candidates, a, null, null);
    if (short.stop != .token_budget or short.timing.generated_tokens != 3) return error.SpeculativeBudgetMismatch;
    std.debug.print("Speculative budget passed: stopped at {d} tokens inside a batch.\n", .{short.timing.generated_tokens});

    // EOS inside a batch: the rendered turn ends with the profile's stop
    // token, which speculation must emit and then stop on.
    const rendered = try eng.prompt("Hello,", false, .off);
    defer alloc.free(rendered);
    const eos_tokens = try eng.encode(rendered);
    defer alloc.free(eos_tokens);
    resetForRun(&eng);
    const eos = try engine.runLoop(&eng, eos_tokens, max_limit, &sampler, null, spec, null, logits, no_candidates, a, null, null);
    if (eos.stop != .eos) return error.SpeculativeEosMismatch;
    std.debug.print("Speculative EOS passed: stopped after {d} tokens.\n", .{eos.timing.generated_tokens});

    // Cancellation mid-batch: the observer's check fires during the first
    // decode verify (the prompt commit leaves the position at its end), and
    // the loop resets the poisoned session and reports cancellation.
    var canceller = CancelAt{ .eng = &eng, .at = prompt.len };
    resetForRun(&eng);
    const cancelled = try engine.runLoop(&eng, prompt, 24, &sampler, null, spec, null, logits, no_candidates, a, .{ .context = &canceller, .check = CancelAt.check }, null);
    if (cancelled.stop != .cancelled) return error.SpeculativeCancellationMismatch;
    if (eng.model.session().position != 0) return error.SpeculativeCancellationNotReset;
    std.debug.print("Speculative cancellation passed: a cancelled verify reset the session.\n", .{});

    // Context limit at a batch: a session with room for the prompt and two
    // tokens cannot hold a verify batch plus its correction.
    var small = try engine.Engine.open(alloc, io, model_path, backend, prompt.len + 2, .f32, prompt_profile, draft);
    defer small.deinit();
    const full = try engine.runLoop(&small, prompt, 24, &sampler, null, spec, null, logits, no_candidates, a, null, null);
    if (full.stop != .context_limit) return error.SpeculativeContextMismatch;
    std.debug.print("Speculative context passed: stopped at the {d}-token context.\n", .{prompt.len + 2});
}

/// Forces `token` once, at the first chance from `at` emitted tokens on,
/// and records the index it landed at.
const Forcer = struct {
    at: usize,
    token: u32,
    emitted: usize = 0,
    where: ?usize = null,
    fn hooks(self: *Forcer) inference.engine.Hooks {
        return .{ .context = self, .token = counted, .force = force };
    }
    fn counted(context: *anyopaque, _: u32) !void {
        const self: *Forcer = @ptrCast(@alignCast(context));
        self.emitted += 1;
    }
    fn force(context: *anyopaque) ?u32 {
        const self: *Forcer = @ptrCast(@alignCast(context));
        if (self.where != null or self.emitted < self.at) return null;
        self.where = self.emitted;
        return self.token;
    }
};

/// Cancels a turn once the session position reaches `at`, which during a
/// verify batch is the batch's start: the prompt commit stays below it.
const CancelAt = struct {
    eng: *inference.engine.Engine,
    at: usize,
    fn check(context: *anyopaque) !void {
        const self: *CancelAt = @ptrCast(@alignCast(context));
        if (self.eng.model.session().position >= self.at) return error.Cancelled;
    }
};

fn resetForRun(eng: *inference.engine.Engine) void {
    eng.model.reset();
    if (eng.model.drafter()) |drafter| drafter.reset();
}

/// A per-depth acceptance statistic for the embedded prediction head. It
/// decodes a fixed coding prompt greedily, records the target hidden of every
/// token, and at each step proposes `max_drafts` chained candidates from the
/// state after the committed prefix, then counts whether draft `i` equals the
/// token the target chose `i` steps later. The table bounds the verification
/// theme cares about; a low rate is a measurement, not a failure. Draft
/// latency per position and the block's own bytes are reported alongside.
const max_drafts = 4;
const draft_generated = 32;
const draft_prompts = [_][]const u8{
    "Write a Zig function that reverses a string.",
    "def fibonacci(n):",
};

/// The block's top-candidate probability at temperature 1: the exact F64
/// softmax maximum over the row. The Metal policy reads the same quantity
/// from one top-1 pass (`1 / Σ exp(l − max)`).
fn draftPmax(logits: []const f32) f64 {
    var maximum: f64 = -std.math.inf(f64);
    for (logits) |v| maximum = @max(maximum, v);
    var total: f64 = 0;
    for (logits) |v| total += @exp(@as(f64, v) - maximum);
    return if (total > 0) 1.0 / total else 1.0;
}

/// The proposal policy's probability bins: `≥ 0.9`, `0.7–0.9`, `0.5–0.7`,
/// `< 0.5`.
fn pmaxBin(p: f64) u8 {
    if (p >= 0.9) return 0;
    if (p >= 0.7) return 1;
    if (p >= 0.5) return 2;
    return 3;
}

/// Either executor behind one step/hidden/propose surface for the draft
/// statistics and traces.
fn DraftRunner(comptime spec: Spec) type {
    const Family = spec.Family;
    const hidden = spec.draft.?.hidden;
    const commit_width = spec.draft.?.commit;
    // A block fed the target's residual streams declares the row itself.
    const residual = @hasDecl(Family.Runtime, "commitRow");
    return union(enum) {
        cpu: Family.Runtime,
        metal: Family.Plan,
        fn step(self: *@This(), token: u32, logits: []f32) !void {
            switch (self.*) {
                .cpu => |*r| try r.step(token, logits, null),
                .metal => |*p| try p.step(token, logits, null, null, null, null),
            }
        }
        /// The target row of the last step: the block's `h`.
        fn lastHidden(self: *@This()) []const f32 {
            return switch (self.*) {
                .cpu => |*r| if (comptime residual) r.commitRow() else r.h,
                .metal => |*p| if (comptime residual) p.commitRow() else p.normalized.floats()[0..hidden],
            };
        }
        /// What the last block row hands the next one of a chain.
        fn chainHidden(self: *@This()) []const f32 {
            if (comptime !residual) return self.blockHidden();
            return switch (self.*) {
                inline else => |*x| x.chainRow(),
            };
        }
        /// Runs one block row with a host `h_prev`, the block's hidden
        /// landing in `blockHidden`. `pmax`, when given, receives the row's
        /// top-candidate probability (the device's top-1 readback on Metal,
        /// the host softmax on the CPU).
        fn forward(self: *@This(), h_prev: []const f32, token: u32, position: usize, logits: ?[]f32, pmax: ?*f32) !void {
            switch (self.*) {
                .cpu => |*r| {
                    try r.draftForward(h_prev, token, position, logits);
                    if (pmax) |out| out.* = @floatCast(draftPmax(logits.?));
                },
                .metal => |*p| try p.draftForwardHost(h_prev, token, position, null, pmax, logits),
            }
        }
        fn blockHidden(self: *@This()) []const f32 {
            return switch (self.*) {
                .cpu => |*r| r.draft_h,
                .metal => |*p| p.draft_h.floats()[0..hidden],
            };
        }
        /// The target hidden of the last committed token: the first proposed
        /// position's `h_prev`.
        fn pendingHidden(self: *@This()) []const f32 {
            return switch (self.*) {
                .cpu => |*r| r.draft_pending_h,
                .metal => |*p| p.draft_pending_h.floats()[0..commit_width],
            };
        }
        fn propose(self: *@This(), token: u32, out: []u32, stop: inference.draft.Stop) !usize {
            return switch (self.*) {
                .cpu => |*r| r.propose(token, out, stop),
                .metal => |*p| p.propose(token, out, stop),
            };
        }
        fn commit(self: *@This(), tokens: []const u32, h_rows: []const f32) !void {
            return switch (self.*) {
                .cpu => |*r| r.commit(tokens, h_rows),
                .metal => |*p| p.commit(tokens, h_rows),
            };
        }
        /// One prefill over `tokens`, keeping only the last row's logits; the
        /// batch is admitted before the first write on both executors.
        fn prefill(self: *@This(), tokens: []const u32, logits: ?[]f32) !void {
            switch (self.*) {
                .cpu => |*r| {
                    if (tokens.len > r.state.capacity - r.state.position) return error.ContextFull;
                    for (tokens, 0..) |token, i| try r.step(token, if (i + 1 == tokens.len) logits else null, null);
                },
                .metal => |*p| try p.prefill(tokens, logits, null, null, null, null, null),
            }
        }
        fn verify(self: *@This(), tokens: []const u32, rows: []f32, h_rows: ?[]f32) !void {
            switch (self.*) {
                .cpu => |*r| try r.verify(tokens, rows, h_rows, null),
                .metal => |*p| try p.verify(tokens, rows, null, h_rows, null),
            }
        }
        fn verifyGreedy(self: *@This(), tokens: []const u32, out: []u32, h_rows: ?[]f32) !void {
            switch (self.*) {
                .cpu => |*r| try r.verifyGreedy(tokens, out, h_rows, null),
                .metal => |*p| try p.verifyGreedy(tokens, out, h_rows, null),
            }
        }
        fn state(self: *@This()) *inference.session.Session {
            return switch (self.*) {
                .cpu => |*r| &r.state,
                .metal => |*p| &p.state,
            };
        }
        fn truncate(self: *@This(), position: usize) !void {
            return self.state().truncate(position);
        }
        /// The accepted-prefix operation, mirroring `engine.Model.recover`.
        fn recover(self: *@This(), accepted: []const u32) !void {
            const at = self.state().checkpoint_position orelse return error.NoCheckpoint;
            if (self.state().hasRecurrent()) {
                // The batch already fed the accepted prefix when every draft
                // was accepted; nothing is rewound or replayed then.
                if (accepted.len == self.state().position - at) return;
                try self.rewind();
                if (accepted.len > 0) try self.prefill(accepted, null);
            } else try self.truncate(at + accepted.len);
        }
        fn bytes(self: *@This()) usize {
            return switch (self.*) {
                .cpu => |*r| r.drafter().?.bytes(),
                .metal => |*p| p.drafter().?.bytes(),
            };
        }
        fn reset(self: *@This()) void {
            switch (self.*) {
                .cpu => |*r| r.reset(),
                .metal => |*p| p.reset(),
            }
        }
        fn checkpoint(self: *@This()) !void {
            return switch (self.*) {
                .cpu => |*r| r.state.checkpoint(),
                .metal => |*p| p.state.checkpoint(),
            };
        }
        fn rewind(self: *@This()) !void {
            return switch (self.*) {
                .cpu => |*r| r.state.rewind(),
                .metal => |*p| p.state.rewind(),
            };
        }
        fn deinit(self: *@This()) void {
            switch (self.*) {
                .cpu => |*r| r.deinit(),
                .metal => |*p| p.deinit(),
            }
        }
    };
}

fn draftStats(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool, draft_model: ?[]const u8) !void {
    const Family = spec.Family;
    const hidden = spec.draft.?.commit;
    var backend: ?inference.metal.Backend = null;
    defer if (backend) |*b| b.deinit();
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
    }
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(Family, alloc, io, mapped, draft_model, &companion);
    var vocab = try inference.vocabulary.load(alloc, mapped.document, mapped.directory(), .{});
    defer vocab.deinit();
    var encoder = try inference.tokenizer.Encoder.init(alloc, &vocab);
    defer encoder.deinit();

    const Runner = DraftRunner(spec);

    for (draft_prompts) |text| {
        const prompt = try encoder.encode(alloc, text, true, .{});
        defer alloc.free(prompt);
        const capacity = prompt.len + draft_generated + max_drafts + 1;
        var runner: Runner = if (backend) |*b|
            .{ .metal = try Family.Plan.init(alloc, b, mapped.view(), binding, capacity, @min(capacity, 256), .f32, false, true) }
        else
            .{ .cpu = try Family.Runtime.init(alloc, io, mapped.view(), binding, capacity, false, true) };
        defer runner.deinit();
        const logits = try alloc.alloc(f32, spec.vocabulary);
        defer alloc.free(logits);
        const sequence = try alloc.alloc(u32, capacity);
        defer alloc.free(sequence);
        const hidden_rows = try alloc.alloc(f32, capacity * hidden);
        defer alloc.free(hidden_rows);
        const seeds = try alloc.alloc(usize, draft_generated);
        defer alloc.free(seeds);
        const drafts = try alloc.alloc(u32, draft_generated * max_drafts);
        defer alloc.free(drafts);
        const counts = try alloc.alloc(usize, draft_generated);
        defer alloc.free(counts);
        @memset(counts, 0);
        // The proposal policy's bins: each proposed position's probability
        // bin, kept per draft so the acceptance loop can count both.
        const bins = 4;
        var bin_total: [bins]usize = @splat(0);
        var bin_accepted: [bins]usize = @splat(0);
        const bin_of_draft = try alloc.alloc(u8, draft_generated * max_drafts);
        defer alloc.free(bin_of_draft);
        @memset(bin_of_draft, 0);
        var pmax_worst: check_stats.Worst = .{};

        // The prompt, then the greedy continuation; every step's target
        // hidden is kept for the drafter's `commit`.
        var len: usize = 0;
        for (prompt) |token| {
            try runner.step(token, logits);
            sequence[len] = token;
            @memcpy(hidden_rows[len * hidden ..][0..hidden], runner.lastHidden());
            len += 1;
        }
        try runner.commit(sequence[0..len], hidden_rows[0 .. len * hidden]);
        var next = argmax(logits);
        var propose_ns: i64 = 0;
        var proposed: usize = 0;
        var j: usize = 0;
        while (j < draft_generated) : (j += 1) {
            const start = std.Io.Clock.awake.now(io);
            // Propose position by position so each draft's p_max is known:
            // the device's top-1 probability on Metal, the host softmax on
            // the CPU; the proposed chain is the same greedy one `propose`
            // builds.
            var h_prev: []const f32 = runner.pendingHidden();
            var next_draft = next;
            var k: usize = 0;
            while (k < max_drafts) : (k += 1) {
                var device_pmax: f32 = 0;
                try runner.forward(h_prev, next_draft, len + k, logits, &device_pmax);
                const pmax = draftPmax(logits);
                pmax_worst.observe(@abs(@as(f64, device_pmax) - pmax));
                const draft = argmax(logits);
                drafts[j * max_drafts + k] = draft;
                bin_of_draft[j * max_drafts + k] = pmaxBin(pmax);
                next_draft = draft;
                h_prev = runner.chainHidden();
            }
            propose_ns += @intCast(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
            proposed += k;
            counts[j] = k;
            seeds[j] = len; // the seed token is appended next; its index is `len`.
            try runner.step(next, logits);
            sequence[len] = next;
            @memcpy(hidden_rows[len * hidden ..][0..hidden], runner.lastHidden());
            len += 1;
            next = argmax(logits);
            try runner.commit(sequence[len - 1 .. len], hidden_rows[(len - 1) * hidden ..][0..hidden]);
        }

        var accepted: [max_drafts]usize = @splat(0);
        var total: [max_drafts]usize = @splat(0);
        for (0..draft_generated) |step| {
            for (0..counts[step]) |i| {
                const at = seeds[step] + 1 + i;
                if (at >= len) break;
                total[i] += 1;
                const bin = bin_of_draft[step * max_drafts + i];
                bin_total[bin] += 1;
                if (drafts[step * max_drafts + i] == sequence[at]) {
                    accepted[i] += 1;
                    bin_accepted[bin] += 1;
                }
            }
        }
        std.debug.print("Draft acceptance ({s}, \"{s}\", {d} prompt + {d} greedy):\n", .{ if (use_metal) "metal" else "cpu", text, prompt.len, draft_generated });
        for (accepted, total, 0..) |a, t, depth| {
            const rate: f64 = if (t == 0) 0 else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(t));
            std.debug.print("  depth {d}: {d}/{d} = {d:.1} %\n", .{ depth, a, t, rate * 100 });
        }
        const bin_names = [_][]const u8{ ">= 0.9", "0.7-0.9", "0.5-0.7", "< 0.5" };
        std.debug.print("  p_max bins (draft vs the target's next token):\n", .{});
        for (bin_names, bin_total, bin_accepted) |bin_name, t, a| {
            const rate: f64 = if (t == 0) 0 else @as(f64, @floatFromInt(a)) / @as(f64, @floatFromInt(t));
            std.debug.print("    {s:<8} {d}/{d} = {d:.1} %\n", .{ bin_name, a, t, rate * 100 });
        }
        const millis = @as(f64, @floatFromInt(propose_ns)) / std.time.ns_per_ms;
        std.debug.print("  drafts {d}, propose {d:.3} ms total, {d:.3} ms/position; device vs host p_max worst |diff| {e:.2}; block workspace {d} bytes.\n", .{ proposed, millis, millis / @as(f64, @floatFromInt(@max(proposed, 1))), pmax_worst.shown(), runner.bytes() });
    }
}

/// The DFlash2 drafter's trace on `Hello,`: the prompt is prefilled with its
/// commit rows and committed, then one 8-row noise block from the prompt's
/// greedy token writes every row's final hidden (`p{r}-h.f32`), and a
/// proposal at `p_min` 0 writes the anchor and its 7 drafts (`greedy.txt`).
/// Metal is compared against the CPU's rows (`nuclis-gates compare --draft
/// --positions 8`).
fn flashTrace(alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool, directory: []const u8, draft_model: []const u8) !void {
    const qwen35 = inference.models.qwen35;
    const dflash2 = inference.models.dflash2;
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(qwen35.family, alloc, io, mapped, draft_model, &companion);
    if (binding.dflash == null) return error.DraftSourceMismatch;
    const tokens = [_]u32{ 9419, 11 };
    const rows = dflash2.block_size;
    const capacity = tokens.len + rows + 2;
    const logits = try alloc.alloc(f32, inference.models.qwen35_metal.vocabulary);
    defer alloc.free(logits);
    var hidden: [tokens.len * dflash2.hidden_width]f32 = undefined;
    const block = try alloc.alloc(f32, rows * dflash2.embedding);
    defer alloc.free(block);
    var drafts: [rows - 1]u32 = undefined;
    var anchor: u32 = 0;
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        var backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
        defer backend.deinit();
        var plan = try qwen35.family.Plan.init(alloc, &backend, mapped.view(), binding, capacity, 8, .f32, false, true);
        defer plan.deinit();
        try plan.prefill(&tokens, logits, null, null, null, &hidden, null);
        anchor = argmax(logits);
        try plan.flashCommit(&tokens, &hidden);
        try plan.flashBlockTrace(anchor, rows, block);
        _ = try plan.flashPropose(anchor, &drafts, .{});
    } else {
        var runtime = try qwen35.family.Runtime.init(alloc, io, mapped.view(), binding, capacity, false, true);
        defer runtime.deinit();
        try runtime.prefill(&tokens, logits, &hidden, null);
        anchor = argmax(logits);
        try runtime.flashCommit(&tokens, &hidden);
        try runtime.flashBlockTrace(anchor, rows, block);
        _ = try runtime.flashPropose(anchor, &drafts, .{});
    }
    for (0..rows) |r| {
        var name: [32]u8 = undefined;
        try writeFloats(io, directory, try std.fmt.bufPrint(&name, "p{d}-h.f32", .{r}), block[r * dflash2.embedding ..][0..dflash2.embedding]);
    }
    var path: [4096]u8 = undefined;
    const file = try std.Io.Dir.cwd().createFile(io, try std.fmt.bufPrint(&path, "{s}/greedy.txt", .{directory}), .{});
    defer file.close(io);
    var buffer: [256]u8 = undefined;
    var writer = file.writer(io, &buffer);
    try writer.interface.print("{d}\n", .{anchor});
    for (drafts) |d| try writer.interface.print("{d}\n", .{d});
    try writer.interface.flush();
    std.debug.print("DFlash2 trace ({s}) written to {s}: anchor {d}, drafts {any}.\n", .{ if (use_metal) "metal" else "cpu", directory, anchor, drafts });
}

/// The family's binding with a companion's prediction block bound in when
/// `draft_model` names one, replacing an embedded block. `companion` holds
/// the companion's mapping, which must outlive the binding.
fn bindDraftSource(comptime Family: type, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, draft_model: ?[]const u8, companion: *?inference.weights.Mapped) !Family.Binding {
    var binding = try Family.bind(alloc, &mapped.document);
    const path = draft_model orelse return binding;
    if (comptime !@hasDecl(Family, "attachDraft")) return error.DraftSourceUnsupported;
    companion.* = try inference.weights.Mapped.open(alloc, io, path);
    const c = &companion.*.?;
    _ = try Family.attachDraft(alloc, &c.document, c.view(), mapped.view(), &binding, true);
    return binding;
}

/// Writes the native prediction-block trace for the pinned `Hello,` tokens
/// (`p0-h.f32`, `p1-h.f32`, `p1-hprev.f32`, `greedy.txt`) so
/// `nuclis-gates compare --draft` can compare it against the reference's
/// captured rows. The target is stepped live for each position's hidden, so
/// this is an independent capture, not a replay of the pinned `hprev`.
fn draftTrace(comptime spec: Spec, alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool, directory: []const u8, draft_model: ?[]const u8) !void {
    const Family = spec.Family;
    const hidden = spec.draft.?.commit;
    const tokens = spec.draft.?.tokens;
    var backend: ?inference.metal.Backend = null;
    defer if (backend) |*b| b.deinit();
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
    }
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(Family, alloc, io, mapped, draft_model, &companion);
    const capacity = tokens.len + max_drafts + 2;
    var runner: DraftRunner(spec) = if (backend) |*b|
        .{ .metal = try Family.Plan.init(alloc, b, mapped.view(), binding, capacity, 8, .f32, false, true) }
    else
        .{ .cpu = try Family.Runtime.init(alloc, io, mapped.view(), binding, capacity, false, true) };
    defer runner.deinit();
    const logits = try alloc.alloc(f32, spec.vocabulary);
    defer alloc.free(logits);
    const zeros = try alloc.alloc(f32, hidden);
    defer alloc.free(zeros);
    @memset(zeros, 0);
    const h_prev = try alloc.alloc(f32, hidden);
    defer alloc.free(h_prev);
    var greedy: [2]u32 = undefined;

    try runner.step(tokens[0], logits);
    @memcpy(h_prev, runner.lastHidden());
    try runner.forward(zeros, tokens[0], 0, logits, null);
    try writeFloats(io, directory, "p0-h.f32", runner.blockHidden());
    greedy[0] = argmax(logits);

    try runner.step(tokens[1], logits);
    try runner.forward(h_prev, tokens[1], 1, logits, null);
    try writeFloats(io, directory, "p1-h.f32", runner.blockHidden());
    // The gate compares the rows of the block's own width.
    try writeFloats(io, directory, if (comptime spec.draft.?.commit == spec.draft.?.hidden) "p1-hprev.f32" else "p1-residual.f32", h_prev);
    greedy[1] = argmax(logits);

    var path: [4096]u8 = undefined;
    const gpath = try std.fmt.bufPrint(&path, "{s}/greedy.txt", .{directory});
    const file = try std.Io.Dir.cwd().createFile(io, gpath, .{});
    defer file.close(io);
    var buffer: [128]u8 = undefined;
    var writer = file.writer(io, &buffer);
    try writer.interface.print("{d}\n{d}\n", .{ greedy[0], greedy[1] });
    try writer.interface.flush();
    std.debug.print("Draft trace ({s}) written to {s}: greedy {d}, {d}.\n", .{ if (use_metal) "metal" else "cpu", directory, greedy[0], greedy[1] });
}

fn writeFloats(io: std.Io, directory: []const u8, name: []const u8, values: []const f32) !void {
    var path: [4096]u8 = undefined;
    const full = try std.fmt.bufPrint(&path, "{s}/{s}", .{ directory, name });
    const file = try std.Io.Dir.cwd().createFile(io, full, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    for (values) |value| try writer.interface.writeInt(u32, @bitCast(value), .little);
    try writer.interface.flush();
}

/// `ids` space-separated on one line, as `directory/name`.
fn writeIds(io: std.Io, directory: []const u8, name: []const u8, ids: []const u32) !void {
    var path: [4096]u8 = undefined;
    const full = try std.fmt.bufPrint(&path, "{s}/{s}", .{ directory, name });
    const file = try std.Io.Dir.cwd().createFile(io, full, .{});
    defer file.close(io);
    var buffer: [256]u8 = undefined;
    var writer = file.writer(io, &buffer);
    for (ids, 0..) |id, i| try writer.interface.print("{s}{d}", .{ if (i == 0) "" else " ", id });
    try writer.interface.writeByte('\n');
    try writer.interface.flush();
}

fn compareDraft(label: []const u8, expected: []const u8, actual: []const f32, max_abs_bound: f64, rel_rms_bound: f64) !void {
    var max_abs: check_stats.Worst = .{};
    var sum_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (actual, 0..) |a, i| {
        const e: f32 = std.mem.bytesToValue(f32, expected[i * 4 ..][0..4]);
        const d = @abs(@as(f64, e) - a);
        max_abs.observe(d);
        sum_sq += d * d;
        ref_sq += @as(f64, e) * e;
    }
    const rel_rms = @sqrt(sum_sq / ref_sq);
    std.debug.print("Draft block ({s}): max abs {e:.3}, relative RMS {e:.3} (bounds {e:.0} / {e:.0})\n", .{ label, max_abs.shown(), rel_rms, max_abs_bound, rel_rms_bound });
    if (!max_abs.within(max_abs_bound) or !(rel_rms <= rel_rms_bound)) return error.DraftBlockMismatch;
}

/// The Gemma 4 assistant head against the pinned trace: the target consumes
/// `Hello, world` (9259, 236764, 1902) one token at a time, and before each
/// token the head runs at that token's proposal position with the previous
/// position's target hidden (the pinned `hprev` rows). Both the head's
/// `h_next` and its greedy token must match, and a `propose` seeded from the
/// committed prefix must return the pinned draft. The pinned rows are the
/// E4B's, the one Gemma 4 target with a draft gate. The run's own rows go to
/// `directory` under the fixture's names, with its greedy ids in
/// `greedy.txt`, before they are compared.
const GemmaDraftFixture = struct { greedy: [2]u32, hprev: [2][]const u8, h: [2][]const u8 };
const gemma_draft_e4b: GemmaDraftFixture = .{
    .greedy = .{ 26352, 236764 },
    .hprev = .{ @embedFile("src/models/fixtures/gemma4-mtp-e4b/token-1-mtp-hprev.f32"), @embedFile("src/models/fixtures/gemma4-mtp-e4b/token-2-mtp-hprev.f32") },
    .h = .{ @embedFile("src/models/fixtures/gemma4-mtp-e4b/token-1-mtp-h.f32"), @embedFile("src/models/fixtures/gemma4-mtp-e4b/token-2-mtp-h.f32") },
};
fn gemmaDraftTrace(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, draft_path: []const u8, use_metal: bool, directory: []const u8) !void {
    const Family = inference.models.gemma4.family;
    var mapped = try inference.weights.Mapped.open(alloc, io, model_path);
    defer mapped.deinit(io);
    var draft_mapped = try inference.weights.Mapped.open(alloc, io, draft_path);
    defer draft_mapped.deinit(io);
    var binding = try Family.bind(alloc, &mapped.document);
    binding.draft = try Family.bindDraft(alloc, &draft_mapped.document, draft_mapped.view(), mapped.view(), &binding);
    const tokens = [3]u32{ 9259, 236764, 1902 };
    if (binding.config != &inference.models.gemma4.config_e4b) return error.DraftFixtureMismatch;
    const fixture = gemma_draft_e4b;
    const greedy = fixture.greedy;
    const hprev_files = fixture.hprev;
    const h_files = fixture.h;
    const hidden = binding.config.embedding;
    if (hprev_files[0].len != hidden * 4) return error.DraftFixtureMismatch;
    const h_prev = try alloc.alloc(f32, hidden);
    defer alloc.free(h_prev);
    const h_rows = try alloc.alloc(f32, 2 * hidden);
    defer alloc.free(h_rows);
    var drafted: [2]u32 = .{ 0, 0 };
    // One executor per run: the CPU reference, or with `--metal` the plan
    // alone (the CPU half is the CPU tier's gate).
    var runtime: ?Family.Runtime = if (use_metal) null else try Family.Runtime.init(alloc, io, mapped.view(), binding, 32, false, true);
    defer if (runtime) |*r| r.deinit();
    // The plan must go before the backend it borrows (LIFO defers: register
    // the backend's first).
    var gpu: ?*inference.metal.Backend = null;
    defer if (gpu) |b| {
        b.deinit();
        alloc.destroy(b);
    };
    var plan: ?Family.Plan = null;
    defer if (plan) |*p| p.deinit();
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        gpu = try alloc.create(inference.metal.Backend);
        gpu.?.* = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
        plan = try Family.Plan.init(alloc, gpu.?, mapped.view(), binding, 32, 32, .f32, false, true);
    }
    for (0..2) |row| {
        for (h_prev, 0..) |*v, j| v.* = std.mem.bytesToValue(f32, hprev_files[row][j * 4 ..][0..4]);
        const h_out = h_rows[row * hidden ..][0..hidden];
        // The row's proposal position is `row + 1`, so the target consumes
        // tokens `0 .. row` first: its cache must hold those rows, exactly as
        // it does in the driver when `draft()` runs.
        if (runtime) |*r| {
            try r.step(tokens[row], null, null);
            try r.draftForwardTrace(h_prev, tokens[row + 1], row + 1, h_out, &drafted[row], null);
        }
        if (plan) |*p| {
            try p.step(tokens[row], null, null, null, null, null);
            try p.draftForwardTrace(h_prev, tokens[row + 1], row + 1, h_out, &drafted[row], null);
        }
        var name: [32]u8 = undefined;
        try writeFloats(io, directory, try std.fmt.bufPrint(&name, "token-{d}-mtp-hprev.f32", .{row + 1}), h_prev);
        try writeFloats(io, directory, try std.fmt.bufPrint(&name, "token-{d}-mtp-h.f32", .{row + 1}), h_out);
    }
    try writeIds(io, directory, "greedy.txt", &drafted);
    const labels: [2][]const u8 = if (use_metal) .{ "gemma metal position 1", "gemma metal position 2" } else .{ "gemma cpu position 1", "gemma cpu position 2" };
    for (0..2) |row| {
        try compareDraft(labels[row], h_files[row], h_rows[row * hidden ..][0..hidden], 1e-2, 1e-4);
        if (drafted[row] != greedy[row]) return error.DraftGreedyMismatch;
    }
    // `verify`'s rows are the distributions sampled acceptance draws from:
    // each must be the stepped logits at its position, soft-cap included,
    // through the generic tiles where only summation order differs.
    if (gpu) |b| {
        b.generic_only = true;
        defer b.generic_only = false;
        const vocabulary = inference.models.gemma4.vocabulary;
        const expected = try alloc.alloc(f32, tokens.len * vocabulary);
        defer alloc.free(expected);
        const actual = try alloc.alloc(f32, tokens.len * vocabulary);
        defer alloc.free(actual);
        var stepped = try Family.Plan.init(alloc, b, mapped.view(), binding, 32, 32, .f32, false, true);
        defer stepped.deinit();
        for (tokens, 0..) |t, i| try stepped.step(t, expected[i * vocabulary ..][0..vocabulary], null, null, null, null);
        var verified = try Family.Plan.init(alloc, b, mapped.view(), binding, 32, 32, .f32, false, true);
        defer verified.deinit();
        try verified.verify(&tokens, actual, null, null, null);
        try compareLogitRows("gemma verify rows (F32 tiles)", vocabulary, expected, actual, 5e-3, 2e-4);
    }
    // `propose` from the committed prefix equals the pinned draft at row 2:
    // the prompt's hidden rows come from `prefill`, as the loop's prompt
    // commit supplies them. The plan prefills through the F32 tiles, so
    // only summation order separates its rows from the reference's.
    var proposed: [4]u32 = undefined;
    const prompt_hidden = try alloc.alloc(f32, 2 * hidden);
    defer alloc.free(prompt_hidden);
    const count = if (gpu) |b| count: {
        var fresh = try Family.Plan.init(alloc, b, mapped.view(), binding, 32, 32, .f32, false, true);
        defer fresh.deinit();
        {
            b.generic_only = true;
            defer b.generic_only = false;
            try fresh.prefill(tokens[0..2], null, null, null, null, prompt_hidden, null);
        }
        try fresh.commit(tokens[0..2], prompt_hidden);
        break :count try fresh.propose(tokens[2], &proposed, .{});
    } else count: {
        var fresh = try Family.Runtime.init(alloc, io, mapped.view(), binding, 32, false, true);
        defer fresh.deinit();
        try fresh.prefill(tokens[0..2], null, prompt_hidden, null);
        try fresh.commit(tokens[0..2], prompt_hidden);
        break :count try fresh.propose(tokens[2], &proposed, .{});
    };
    if (count < 1 or proposed[0] != greedy[1]) return error.DraftGreedyMismatch;
    std.debug.print("Gemma assistant draft check passed ({s}): both rows match the pinned trace; propose returns {d}.\n", .{ if (use_metal) "metal" else "cpu", proposed[0] });
}

fn argmax(values: []const f32) u32 {
    var best: usize = 0;
    for (values, 0..) |v, i| {
        if (v > values[best]) best = i;
    }
    return @intCast(best);
}

/// A 70-token prompt through per-token steps and through `prefill` with
/// 32-token chunks (two full chunks and a partial one, crossing chunk
/// boundaries inside attention and any recurrent state) must agree on the
/// final logits within the recorded tolerance, and a chunk that would
/// overflow the context must be refused whole. The tile matmul accumulates
/// in a different order than the matvec and rounds its operands to
/// half, so bit-identity is not expected; the observed maximum is printed
/// for the record. Chunks of 48 and 64 repeat the comparison through the
/// 64×64 tiles (a partial and a full token tile); chunks of at most 32
/// tokens take the 32×32 tiles.
fn checkChunkedPrefill(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding, expected: []f32, actual: []f32) !void {
    const Plan = spec.Family.Plan;
    var tokens: [70]u32 = undefined;
    var seed: u32 = 12345;
    for (&tokens) |*t| {
        seed = seed *% 1664525 +% 1013904223;
        t.* = seed % 150000;
    }
    const bounds = boundsOf(spec, binding);
    var stepped = try Plan.init(alloc, b, view, binding, 128, 32, .f32, false, false);
    defer stepped.deinit();
    for (tokens, 0..) |t, i| try stepped.step(t, if (i + 1 == tokens.len) expected else null, null, null, null, null);
    for ([_]usize{ 64, 48 }) |chunk| {
        var big = try Plan.init(alloc, b, view, binding, 128, chunk, .f32, false, false);
        defer big.deinit();
        try big.prefill(&tokens, actual, null, null, null, null, null);
        try compareChunked("chunk", chunk, tokens.len, expected, actual, bounds.chunk_max_abs, bounds.chunk_rel_rms, bounds.greedy);
    }
    var chunked = try Plan.init(alloc, b, view, binding, 128, 32, .f32, false, false);
    defer chunked.deinit();
    try chunked.prefill(&tokens, actual, null, null, null, null, null);
    if (chunked.state.position != tokens.len or stepped.state.position != tokens.len) return error.PositionMismatch;
    try compareChunked("chunk", 32, tokens.len, expected, actual, bounds.chunk_max_abs, bounds.chunk_rel_rms, bounds.greedy);
    {
        // The same comparison through the generic F32 tiles and matvecs
        // (`generic_only`): what remains is summation order alone, so this
        // separates the half-operand rounding of the specialized tiles (the
        // family's `chunk_*` tolerance) from any error in the chunk schedule.
        // 40 tokens still cross a 32-token chunk boundary; the generic tiles
        // are the slowest path, so the prefix is kept short.
        const prefix = tokens[0..40];
        b.generic_only = true;
        defer b.generic_only = false;
        // One stepped run keeps every row: the last is the chunked prefill's
        // reference, all of them the evaluation path's (`prefillRows`).
        const every_expected = try alloc.alloc(f32, prefix.len * spec.vocabulary);
        defer alloc.free(every_expected);
        var generic_stepped = try Plan.init(alloc, b, view, binding, 128, 32, .f32, false, false);
        defer generic_stepped.deinit();
        for (prefix, 0..) |t, i| try generic_stepped.step(t, every_expected[i * spec.vocabulary ..][0..spec.vocabulary], null, null, null, null);
        const generic_expected = every_expected[(prefix.len - 1) * spec.vocabulary ..];
        var generic_chunked = try Plan.init(alloc, b, view, binding, 128, 32, .f32, false, false);
        defer generic_chunked.deinit();
        try generic_chunked.prefill(prefix, actual, null, null, null, null, null);
        try compareChunked("F32 tiles, chunk", 32, prefix.len, generic_expected, actual, 5e-3, 2e-4, true);
        // The evaluation path keeps every row: each must be the stepped
        // logits at its position, so the head (scale and soft-cap included)
        // runs on every row as `step` runs it on one.
        if (@hasDecl(Plan, "prefillRows")) {
            const every_actual = try alloc.alloc(f32, prefix.len * spec.vocabulary);
            defer alloc.free(every_actual);
            var every_chunked = try Plan.init(alloc, b, view, binding, 128, 32, .f32, false, false);
            defer every_chunked.deinit();
            try every_chunked.prefillRows(prefix, every_actual, null);
            if (every_chunked.state.position != prefix.len) return error.PositionMismatch;
            try compareLogitRows("prefillRows (40 tokens, F32 tiles, chunk 32)", spec.vocabulary, every_expected, every_actual, 5e-3, 2e-4);
        }
    }
    // The same 70 tokens through an F16 cache, stepped and chunked,
    // against the F32 stepped logits (the session holds half the bytes).
    var half_stepped = try Plan.init(alloc, b, view, binding, 128, 32, .f16, false, false);
    defer half_stepped.deinit();
    if (half_stepped.state.bytes() >= stepped.state.bytes()) return error.HalfCacheNotSmaller;
    for (tokens, 0..) |t, i| try half_stepped.step(t, if (i + 1 == tokens.len) actual else null, null, null, null, null);
    try compareChunked("F16 KV stepped", 1, tokens.len, expected, actual, bounds.half_max_abs, bounds.half_rel_rms, bounds.greedy);
    var half_chunked = try Plan.init(alloc, b, view, binding, 128, 32, .f16, false, false);
    defer half_chunked.deinit();
    try half_chunked.prefill(&tokens, actual, null, null, null, null, null);
    try compareChunked("F16 KV chunk", 32, tokens.len, expected, actual, bounds.half_max_abs, bounds.half_rel_rms, bounds.greedy);
    if (!bounds.q8_offered) {
        if (Plan.init(alloc, b, view, binding, 128, 32, .q8_0, false, false)) |refused| {
            var plan = refused;
            plan.deinit();
            return error.ExpectedQ8Refusal;
        } else |err| if (err != error.UnsupportedConfiguration) return err;
    } else try checkQ8Cache(spec, alloc, b, view, binding, &tokens, expected, actual, half_stepped.state.bytes());
    // 60 more tokens do not fit the remaining 58 positions: refused before any work.
    if (chunked.prefill(tokens[0..60], null, null, null, null, null, null)) |_| return error.ExpectedContextFull else |err| if (err != error.ContextFull) return err;
    if (chunked.state.position != tokens.len) return error.PositionMismatch;
    try chunked.prefill(tokens[0..58], null, null, null, null, null, null);
    if (chunked.state.position != 128) return error.PositionMismatch;
    // A per-layer observer is a per-token contract: prefill refuses it.
    var context: u8 = 0;
    if (stepped.prefill(tokens[0..1], null, null, null, null, null, .{ .context = &context, .layer = cancel })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (spec.sparse_budget) |rows| try checkSparseChunks(spec, alloc, b, view, binding, rows, expected, actual);
}

/// Rows across index-selected attention's budget, on the generic F32 tiles:
/// one prefix, prefilled once and restored into every plan, then 64 rows
/// from 18 below the budget's last dense row, as chunks of 32 (the
/// materialized body under block masks) and of 16 (the indexed verify
/// pass), and stepped (the decode pass). The two chunked paths read the same
/// selections and are held to each other tightly at the rows both end a
/// chunk on; the steps round the index queries and routers in matvecs, which
/// may decide a near-tie the other way, so they are held to the family's chunk
/// tolerance (record/qwen4.md § Long context on Metal (2026-12-15)).
fn checkSparseChunks(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding, budget_rows: usize, expected: []f32, actual: []f32) !void {
    const Plan = spec.Family.Plan;
    const bounds = boundsOf(spec, binding);
    const prefix_len = budget_rows - 18;
    const tail_len = 64;
    const tokens = try alloc.alloc(u32, prefix_len + tail_len);
    defer alloc.free(tokens);
    var seed: u32 = 777;
    for (tokens) |*t| {
        seed = seed *% 1664525 +% 1013904223;
        t.* = seed % 150000;
    }
    const capacity = tokens.len + 8;
    b.generic_only = true;
    defer b.generic_only = false;
    const prefix = tokens[0..prefix_len];
    const tail = tokens[prefix_len..];
    const v = spec.vocabulary;
    const stepped_rows = try alloc.alloc(f32, tail_len * v);
    defer alloc.free(stepped_rows);
    const masked_rows = try alloc.alloc(f32, tail_len / 32 * v);
    defer alloc.free(masked_rows);
    var stepped = try Plan.init(alloc, b, view, binding, capacity, 256, .f32, false, false);
    defer stepped.deinit();
    try stepped.prefill(prefix, null, null, null, null, null, null);
    var history = try stepped.state.snapshot(alloc);
    defer history.deinit();
    for (tail, 0..) |t, i| try stepped.step(t, stepped_rows[i * v ..][0..v], null, null, null, null);
    for ([_]usize{ 32, 16 }) |chunk| {
        var chunked = try Plan.init(alloc, b, view, binding, capacity, chunk, .f32, false, false);
        defer chunked.deinit();
        try chunked.state.restore(&history);
        var at: usize = 0;
        while (at < tail_len) : (at += chunk) {
            try chunked.prefill(tail[at..][0..chunk], actual, null, null, null, null, null);
            const end = at + chunk;
            @memcpy(expected, stepped_rows[(end - 1) * v ..][0..v]);
            const label = if (chunk > 16) "sparse rows, F32 tiles, masked chunk" else "sparse rows, F32 tiles, indexed chunk";
            try compareChunked(label, chunk, prefix_len + end, expected, actual, bounds.chunk_max_abs, bounds.chunk_rel_rms, true);
            if (chunk == 32) {
                @memcpy(masked_rows[(end / 32 - 1) * v ..][0..v], actual);
            } else if (end % 32 == 0) {
                const d = Difference.of(masked_rows[(end / 32 - 1) * v ..][0..v], actual);
                std.debug.print("Indexed chunks against masked chunks at row {d}: max abs {e:.3}, relative RMS {e:.3} (bounds 5e-3 / 2e-4)\n", .{ prefix_len + end, d.max_abs, d.rel_rms });
                if (d.max_abs > 5e-3 or d.rel_rms > 2e-4 or d.arg_expected != d.arg_actual) return error.SparsePathMismatch;
            }
        }
    }
}

/// The 70 tokens through a Q8_0 cache, stepped and chunked, against the F32
/// stepped logits: decode reads the blocks, the chunk an F16 expansion of
/// them (the session holds about half the F16 bytes).
fn checkQ8Cache(comptime spec: Spec, alloc: std.mem.Allocator, b: *inference.metal.Backend, view: inference.weights.View, binding: spec.Family.Binding, tokens: []const u32, expected: []f32, actual: []f32, half_bytes: usize) !void {
    const Plan = spec.Family.Plan;
    const bounds = boundsOf(spec, binding);
    var q8_stepped = try Plan.init(alloc, b, view, binding, 128, 32, .q8_0, false, false);
    defer q8_stepped.deinit();
    if (q8_stepped.state.bytes() >= half_bytes) return error.Q8CacheNotSmaller;
    for (tokens, 0..) |t, i| try q8_stepped.step(t, if (i + 1 == tokens.len) actual else null, null, null, null, null);
    try compareQ8("Q8_0 KV stepped", 1, tokens.len, expected, actual, bounds);
    var q8_chunked = try Plan.init(alloc, b, view, binding, 128, 32, .q8_0, false, false);
    defer q8_chunked.deinit();
    try q8_chunked.prefill(tokens, actual, null, null, null, null, null);
    try compareQ8("Q8_0 KV chunk", 32, tokens.len, expected, actual, bounds);
}

/// The distance between two logit rows: max abs, relative RMS, and each
/// argmax. Shared by the chunked-prefill and recovery comparisons.
const Difference = struct {
    max_abs: f64,
    rel_rms: f64,
    arg_expected: usize,
    arg_actual: usize,

    fn of(expected: []const f32, actual: []const f32) Difference {
        var max_abs: check_stats.Worst = .{};
        var sum_sq: f64 = 0;
        var ref_sq: f64 = 0;
        for (expected, actual) |e, a| {
            const d = @abs(@as(f64, e) - a);
            max_abs.observe(d);
            sum_sq += d * d;
            ref_sq += @as(f64, e) * e;
        }
        var arg_expected: usize = 0;
        var arg_actual: usize = 0;
        for (expected, 0..) |v, i| if (v > expected[arg_expected]) {
            arg_expected = i;
        };
        for (actual, 0..) |v, i| if (v > actual[arg_actual]) {
            arg_actual = i;
        };
        return .{ .max_abs = max_abs.shown(), .rel_rms = @sqrt(sum_sq / ref_sq), .arg_expected = arg_expected, .arg_actual = arg_actual };
    }
    fn within(self: Difference, max_abs_bound: f64, rel_rms_bound: f64) bool {
        return self.max_abs <= max_abs_bound and self.rel_rms <= rel_rms_bound and self.arg_expected == self.arg_actual;
    }
};

/// A Q8_0 run against the stepped F32 logits at the family's bound, or,
/// where it has none, printed and checked finite only.
fn compareQ8(label: []const u8, chunk: usize, tokens: usize, expected: []const f32, actual: []const f32, bounds: Bounds) !void {
    if (bounds.q8) |q8| return compareChunked(label, chunk, tokens, expected, actual, q8.max_abs, q8.rel_rms, true);
    for (actual) |v| if (!std.math.isFinite(v)) return error.NonFiniteLogits;
    const d = Difference.of(expected, actual);
    std.debug.print("Prefill ({d} tokens, {s} {d}) vs per-token F32 steps: max abs {e:.3}, relative RMS {e:.3}, argmax {d}/{d} (not bounded: perplexity measures it)\n", .{ tokens, label, chunk, d.max_abs, d.rel_rms, d.arg_expected, d.arg_actual });
}

/// Final logits of a chunked prefill against the stepped ones: max abs,
/// relative RMS, and, when `greedy`, the greedy choice, within the family's
/// recorded bound.
fn compareChunked(label: []const u8, chunk: usize, tokens: usize, expected: []const f32, actual: []const f32, max_abs_bound: f64, rel_rms_bound: f64, greedy: bool) !void {
    const d = Difference.of(expected, actual);
    std.debug.print("Prefill ({d} tokens, {s} {d}) vs per-token F32 steps: max abs {e:.3}, relative RMS {e:.3}, argmax {d}/{d} (bounds {e:.0} / {e:.0}{s})\n", .{ tokens, label, chunk, d.max_abs, d.rel_rms, d.arg_expected, d.arg_actual, max_abs_bound, rel_rms_bound, if (greedy) "" else ", greedy not bounded" });
    const kept = d.max_abs <= max_abs_bound and d.rel_rms <= rel_rms_bound;
    if (!kept or (greedy and d.arg_expected != d.arg_actual)) return error.ChunkedPrefillMismatch;
}

/// Every row of a multi-row readback against the stepped logits at the same
/// position; reports the worst row and fails past the bounds.
fn compareLogitRows(label: []const u8, vocabulary: usize, expected: []const f32, actual: []const f32, max_abs_bound: f64, rel_rms_bound: f64) !void {
    const rows = expected.len / vocabulary;
    var worst: Difference = .{ .max_abs = 0, .rel_rms = 0, .arg_expected = 0, .arg_actual = 0 };
    var worst_row: usize = 0;
    for (0..rows) |i| {
        const d = Difference.of(expected[i * vocabulary ..][0..vocabulary], actual[i * vocabulary ..][0..vocabulary]);
        if (!d.within(max_abs_bound, rel_rms_bound)) {
            std.debug.print("{s}: row {d} max abs {e:.3}, relative RMS {e:.3}, argmax {d}/{d} (bounds {e:.0} / {e:.0})\n", .{ label, i, d.max_abs, d.rel_rms, d.arg_expected, d.arg_actual, max_abs_bound, rel_rms_bound });
            return error.RowsMismatch;
        }
        if (!(d.rel_rms <= worst.rel_rms)) {
            worst = d;
            worst_row = i;
        }
    }
    std.debug.print("{s} vs per-token F32 steps: {d} rows, worst row {d} max abs {e:.3}, relative RMS {e:.3} (bounds {e:.0} / {e:.0})\n", .{ label, rows, worst_row, worst.max_abs, worst.rel_rms, max_abs_bound, rel_rms_bound });
}

/// A recovered verify batch's correction logits against the sequential run's:
/// the same metrics, recorded at the family's chunk-versus-step bound.
fn compareRecovery(rows: usize, expected: []const f32, actual: []const f32, max_abs_bound: f64, rel_rms_bound: f64, same_argmax: bool) !void {
    const d = Difference.of(expected, actual);
    std.debug.print("Recovery (batch {d} rows) vs sequential F32 steps: max abs {e:.3}, relative RMS {e:.3}, argmax {d}/{d} (bounds {e:.0} / {e:.0})\n", .{ rows, d.max_abs, d.rel_rms, d.arg_expected, d.arg_actual, max_abs_bound, rel_rms_bound });
    if (d.max_abs > max_abs_bound or d.rel_rms > rel_rms_bound) return error.RecoveryMismatch;
    if (same_argmax and d.arg_expected != d.arg_actual) return error.RecoveryMismatch;
}

/// A pinned vision fixture: the reference's projector rows for the
/// synthetic image, its first greedy tokens, and (Gemma 4) its prompt
/// tokens and best logits, with the bounds its own CPU/Metal spread sets.
const VisionFixture = struct {
    features: []const u8,
    greedy: []const u8,
    /// The oracle's `prompt-tokens.json`, compared with our rendering.
    prompt_tokens: ?[]const u8 = null,
    /// `id value` lines of the oracle's 16 best last-position logits.
    top_logits: ?[]const u8 = null,
    /// A token minimum below the reference's, pinned by the oracle run.
    min_tokens: ?u32 = null,
    /// Bound on the best logits' difference; a span that is not
    /// bidirectional misses it (1.80 on the 12B, 0.41 on the 26B-A4B).
    logits_max_abs: f64 = 0,
    /// Bound on steps after the image against one prefill: the family's
    /// chunk-against-step spread.
    decode_max_abs: f64 = 2e-2,
    max_abs: f64,
    rel_rms: f64,
};

fn visionFixture(projector: *const inference.vision.Projector) error{UnsupportedFamily}!VisionFixture {
    return switch (projector.family) {
        // The reference's own CPU and Metal projectors differ by 0.36 max
        // abs / 4.6e-3 relative RMS on this fixture (vision.md).
        // nuclis's own CPU rows and greedy tokens (`--vision-pin`) at Qwen4's
        // width; decode after the image against one prefill is the family's
        // chunk-against-step spread (`qwen4_spec.bounds`).
        .qwen3vl => |b| if (b.output_width == 2048)
            .{ .features = @embedFile("src/vision/fixtures/qwen4v-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/qwen4v-synthetic/greedy.txt"), .decode_max_abs = qwen4_spec.bounds.chunk_max_abs, .max_abs = 1e-5, .rel_rms = 1e-5 }
        else
            .{ .features = @embedFile("src/vision/fixtures/qwen3vl-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/qwen3vl-synthetic/greedy.txt"), .max_abs = 0.5, .rel_rms = 1e-2 },
        // `--image-min-tokens 4`: 3×2 tokens. The reference's own spread is
        // 0.058 / 1.2e-3 (12B) and 0.092 / 1.3e-2 (26B-A4B).
        .gemma4 => |b| switch (b.kind) {
            .unified => .{ .features = @embedFile("src/vision/fixtures/gemma4uv-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/gemma4uv-synthetic/greedy.txt"), .prompt_tokens = @embedFile("src/vision/fixtures/gemma4uv-synthetic/prompt-tokens.json"), .top_logits = @embedFile("src/vision/fixtures/gemma4uv-synthetic/top-logits.txt"), .min_tokens = 4, .logits_max_abs = 0.4, .max_abs = 0.1, .rel_rms = 3e-3 },
            // nuclis's own CPU rows and greedy tokens at the file's tanh gate
            // (`--vision-pin`): the oracle's fixtures are another checkpoint's.
            .siglip => if (b.net.siglip.gate_recorded)
                .{ .features = @embedFile("src/vision/fixtures/medgemma2v-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/medgemma2v-synthetic/greedy.txt"), .min_tokens = 4, .max_abs = medgemma_rows_max_abs, .rel_rms = medgemma_rows_rel_rms }
            else if (b.net.siglip.geometry == &inference.vision.gemma4.siglip.small)
                .{ .features = @embedFile("src/vision/fixtures/gemma4v-e4b-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/gemma4v-e4b-synthetic/greedy.txt"), .prompt_tokens = @embedFile("src/vision/fixtures/gemma4v-e4b-synthetic/prompt-tokens.json"), .top_logits = @embedFile("src/vision/fixtures/gemma4v-e4b-synthetic/top-logits.txt"), .min_tokens = 4, .logits_max_abs = 0.1, .max_abs = 0.2, .rel_rms = 2.5e-2 }
            else
                .{ .features = @embedFile("src/vision/fixtures/gemma4v-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/gemma4v-synthetic/greedy.txt"), .prompt_tokens = @embedFile("src/vision/fixtures/gemma4v-synthetic/prompt-tokens.json"), .top_logits = @embedFile("src/vision/fixtures/gemma4v-synthetic/top-logits.txt"), .min_tokens = 4, .logits_max_abs = 0.1, .max_abs = 0.2, .rel_rms = 2.5e-2 },
        },
        // nuclis's own CPU rows and greedy tokens; the Metal plan differs
        // by 2.5e-6 relative RMS. Its prefill tiles and step matvecs differ
        // as on text (`inkling2_spec.bounds.chunk_max_abs`).
        .inkling => .{ .features = @embedFile("src/vision/fixtures/inkling2v-synthetic/features.f32"), .greedy = @embedFile("src/vision/fixtures/inkling2v-synthetic/greedy.txt"), .decode_max_abs = 5e-1, .max_abs = 1e-4, .rel_rms = 1e-4 },
        .muse => error.UnsupportedFamily,
    };
}

/// `--vision-profile`: time every projector dispatch on Metal and print the
/// totals by kernel and shape after an encode.
var vision_profile = false;
/// `--vision-pin <dir>`: on the CPU, write the synthetic image's rows
/// (`features.f32`) and the greedy tokens after them (`greedy.txt`) as a
/// family's own fixture instead of checking against one.
var vision_pin: ?[]const u8 = null;
/// MedGemma 2's Metal rows against its CPU fixture: first run 6.9e-6 max
/// abs, 2.4e-6 relative RMS (docs/models/gemma4.md § MedGemma 2 E4B).
const medgemma_rows_max_abs = 1e-4;
const medgemma_rows_rel_rms = 1e-4;

/// A projector on the executor under test; `backend` is null on the CPU.
const LoadedProjector = struct {
    mapped: inference.weights.Mapped,
    projector: inference.vision.Projector,
    backend: ?*inference.metal.Backend,

    fn open(self: *LoadedProjector, alloc: std.mem.Allocator, io: std.Io, path: []const u8, use_metal: bool) !void {
        self.mapped = try inference.weights.Mapped.open(alloc, io, path);
        errdefer self.mapped.deinit(io);
        self.backend = null;
        if (use_metal) {
            const b = try alloc.create(inference.metal.Backend);
            errdefer alloc.destroy(b);
            var diagnostic: [8192]u8 = @splat(0);
            b.* = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
                std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
                return err;
            };
            self.backend = b;
            if (vision_profile) try b.enableProfiling(8192, &diagnostic);
        }
        errdefer if (self.backend) |b| {
            b.deinit();
            alloc.destroy(b);
        };
        try self.projector.init(alloc, io, &self.mapped.document, self.mapped.view(), self.backend);
    }
    fn close(self: *LoadedProjector, alloc: std.mem.Allocator, io: std.Io) void {
        self.projector.deinit();
        if (self.backend) |b| {
            b.deinit();
            alloc.destroy(b);
        }
        self.mapped.deinit(io);
    }
    /// Decodes, resizes, and encodes `source` at `grid`, reporting the time.
    fn encode(self: *LoadedProjector, alloc: std.mem.Allocator, io: std.Io, source: inference.vision.image.Rgb8, grid: inference.vision.Grid) ![]f32 {
        var patches = try self.projector.prepare(alloc, source, grid);
        defer patches.deinit(alloc);
        const features = try alloc.alloc(f32, grid.tokens() * self.projector.outputWidth());
        errdefer alloc.free(features);
        const started = std.Io.Clock.awake.now(io);
        try self.projector.encode(patches, grid, features);
        const seconds = @as(f64, @floatFromInt(started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / std.time.ns_per_s;
        std.debug.print("Projector ({s}): {d} patches -> {d}x{d} tokens in {d:.3} s.\n", .{ if (self.backend != null) "metal" else "cpu", patches.count(), grid.width_tokens, grid.height_tokens, seconds });
        if (self.backend) |b| if (b.profile) |*p| printProfile(alloc, p);
        return features;
    }
};

/// The profiled dispatches, largest total first (kernel, encoding, shape).
fn printProfile(alloc: std.mem.Allocator, p: *const inference.metal.Profile) void {
    const Row = struct { key: inference.metal.Profile.Key, total: inference.metal.Profile.Total };
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(alloc);
    var sum: f64 = 0;
    var it = p.totals.iterator();
    while (it.next()) |e| {
        rows.append(alloc, .{ .key = e.key_ptr.*, .total = e.value_ptr.* }) catch return;
        sum += e.value_ptr.seconds;
    }
    std.mem.sort(Row, rows.items, {}, struct {
        fn less(_: void, a: Row, b: Row) bool {
            return a.total.seconds > b.total.seconds;
        }
    }.less);
    std.debug.print("Profile: {d:.3} s over {d} command buffers ({d:.3} s timed dispatches, {d} unsampled)\n", .{ p.gpu_seconds, p.command_buffers, sum, p.unsampled });
    for (rows.items) |r| std.debug.print("  {s: <22} enc {?d: >3} {d: >6}x{d: <6} {d: >6} dispatches {d: >8.3} s {d: >5.1}%\n", .{ @tagName(r.key.kernel), r.key.encoding, r.key.rows, r.key.columns, r.total.dispatches, r.total.seconds, 100 * r.total.seconds / sum });
}

/// A projector against its pinned oracle fixture (llama.cpp `7620399f5`):
/// the synthetic image's feature rows on the executor under test within
/// the reference's own CPU/Metal spread; then, on the pinned rows (so the
/// language-model path is isolated from the projector's tolerance), the
/// rendered prompt's tokens against the oracle's, the last position's best
/// logits, the first greedy tokens, and decode after the image against
/// one batched prefill of the same tokens.
fn visionCheck(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, projector_path: []const u8, use_metal: bool) !void {
    const vision = inference.vision;
    var loaded: LoadedProjector = undefined;
    try loaded.open(alloc, io, projector_path, use_metal);
    defer loaded.close(alloc, io);
    const fixture = try visionFixture(&loaded.projector);
    if (fixture.min_tokens) |m| loaded.projector.min_tokens = m;
    // The oracle ran Gemma 4's SigLIP files that name no gate with its
    // quick-GELU default; the checkpoints' own gate is tanh (vision.md).
    switch (loaded.projector.family) {
        .gemma4 => |*b| switch (b.net) {
            .siglip => |s| if (!s.gate_recorded) {
                b.activation = .gelu_quick;
            },
            .unified => {},
        },
        else => {},
    }
    var source = try vision.image.decodePpm(alloc, @embedFile("src/vision/fixtures/synthetic-96x64.ppm"));
    defer source.deinit(alloc);
    const grid = loaded.projector.grid(.{ .width = source.width, .height = source.height });
    const width = loaded.projector.outputWidth();
    const rows = grid.tokens();
    const features = try loaded.encode(alloc, io, source, grid);
    defer alloc.free(features);
    if (vision_pin) |dir| {
        if (use_metal) return error.VisionPinNeedsCpu;
        return pinVision(alloc, io, model_path, grid, features, dir);
    }
    if (fixture.features.len != rows * width * 4) return error.FixtureMismatch;
    try compareRows("projector rows", fixture.features, features, fixture.max_abs, fixture.rel_rms);

    const pinned = try alloc.alloc(f32, rows * width);
    defer alloc.free(pinned);
    for (pinned, 0..) |*v, i| v.* = std.mem.bytesToValue(f32, fixture.features[i * 4 ..][0..4]);
    var eng = try inference.engine.Engine.open(alloc, io, model_path, if (use_metal) .metal else .cpu, 64, .f32, null, .none);
    defer eng.deinit();
    const refs = [_]inference.profiles.ImageRef{.{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens }};
    const prompt = try eng.render(&.{.{ .role = .user, .content = "describe this image", .images = &refs }}, &.{}, .off);
    defer alloc.free(prompt);
    const tokens = try eng.encode(prompt);
    defer alloc.free(tokens);
    if (fixture.prompt_tokens) |json| {
        const expected = try oracleTokens(alloc, json, eng.imagePadId() orelse return error.MissingImageToken);
        defer alloc.free(expected);
        if (!std.mem.eql(u32, expected, tokens)) {
            std.debug.print("Prompt tokens differ from the oracle's: ours {any}\n  oracle {any}\n", .{ tokens, expected });
            return error.VisionPromptMismatch;
        }
        std.debug.print("Prompt tokens equal the oracle's ({d}, a {d}-row span).\n", .{ tokens.len, rows });
    }
    const spans = try eng.locateImageSpans(tokens, &.{.{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens, .features = pinned }});
    defer alloc.free(spans);
    const vocabulary = eng.vocab.tokens.len;
    const logits = try alloc.alloc(f32, vocabulary);
    defer alloc.free(logits);
    const stepped = try alloc.alloc(f32, vocabulary);
    defer alloc.free(stepped);

    // One prefill, then greedy steps: the last position's best logits, the
    // greedy tokens, and the logits after the last step for the check below.
    const count = 8;
    var generated: [count]u32 = undefined;
    try eng.model.prefillVision(tokens, spans, pinned, stepped, null, null, null, null);
    if (fixture.top_logits) |text| {
        var lines = std.mem.tokenizeScalar(u8, text, '\n');
        var max_abs: check_stats.Worst = .{};
        var first: ?u32 = null;
        while (lines.next()) |line| {
            var fields = std.mem.tokenizeScalar(u8, line, ' ');
            const id = try std.fmt.parseInt(u32, fields.next() orelse return error.FixtureMismatch, 10);
            const want = try std.fmt.parseFloat(f64, fields.next() orelse return error.FixtureMismatch);
            if (first == null) first = id;
            max_abs.observe(@abs(want - stepped[id]));
        }
        std.debug.print("Last-position logits on the pinned rows: max abs {e:.3} over the oracle's best 16 (bound {e:.1}), argmax {d} vs {d}\n", .{ max_abs.shown(), fixture.logits_max_abs, argmaxOf(stepped), first.? });
        if (!max_abs.within(fixture.logits_max_abs)) return error.VisionLogitsMismatch;
    }
    for (&generated, 0..) |*g, k| {
        if (k > 0) try eng.model.step(generated[k - 1], stepped, null, null, null, null);
        g.* = argmaxOf(stepped);
    }
    var it = std.mem.tokenizeScalar(u8, fixture.greedy, '\n');
    var mismatch = false;
    std.debug.print("Vision greedy ({s}):", .{if (use_metal) "metal" else "cpu"});
    for (generated) |got| {
        const want = try std.fmt.parseInt(u32, it.next() orelse return error.FixtureMismatch, 10);
        std.debug.print(" {d}{s}", .{ got, if (got == want) "" else "!" });
        if (got != want) mismatch = true;
    }
    std.debug.print("\n", .{});
    if (mismatch) return error.VisionGreedyMismatch;

    // Decode after an image: the steps through the greedy tokens must give
    // the logits one batched prefill of the same tokens gives. A step that
    // confused its cache row with its rotary position (Qwen's span advances
    // the position by less than its rows) would differ here.
    var extended: std.ArrayList(u32) = .empty;
    defer extended.deinit(alloc);
    try extended.appendSlice(alloc, tokens);
    try extended.appendSlice(alloc, generated[0 .. count - 1]);
    eng.model.reset();
    try eng.model.prefillVision(extended.items, spans, pinned, logits, null, null, null, null);
    var max_abs: check_stats.Worst = .{};
    for (stepped, logits) |a, b| max_abs.observe(@abs(@as(f64, a) - b));
    std.debug.print("Decode after the image, {d} steps vs one prefill: max abs {e:.3} (bound {e:.1})\n", .{ count - 1, max_abs.shown(), fixture.decode_max_abs });
    if (!max_abs.within(fixture.decode_max_abs)) return error.VisionDecodeMismatch;

    // The engine's loop over the same prompt, with the device's greedy
    // selection on Metal (the chat's path), must choose the same tokens.
    if (use_metal) {
        eng.model.reset();
        var looped: [count]u32 = undefined;
        var sampler = try inference.sampling.Sampler.init(0, .{ .temperature = 0, .top_p = 1, .top_k = 0, .min_p = 0, .presence_penalty = 0, .repetition_penalty = 1 });
        const outcome = try inference.engine.runLoop(&eng, tokens, count, &sampler, null, .{}, .{ .spans = spans, .features = pinned }, logits, &.{}, &looped, null, null);
        if (!std.mem.eql(u32, looped[0..outcome.timing.generated_tokens], generated[0..outcome.timing.generated_tokens])) return error.VisionGreedyMismatch;
        std.debug.print("The engine loop chose the same {d} tokens.\n", .{outcome.timing.generated_tokens});
    }
}

/// `--vision-pin`: `features` (the CPU reference's rows) and the eight
/// greedy tokens the CPU model gives after them, written into `dir`.
fn pinVision(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, grid: inference.vision.Grid, features: []f32, dir: []const u8) !void {
    var eng = try inference.engine.Engine.open(alloc, io, model_path, .cpu, 64, .f32, null, .none);
    defer eng.deinit();
    const refs = [_]inference.profiles.ImageRef{.{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens }};
    const prompt = try eng.render(&.{.{ .role = .user, .content = "describe this image", .images = &refs }}, &.{}, .off);
    defer alloc.free(prompt);
    const tokens = try eng.encode(prompt);
    defer alloc.free(tokens);
    const spans = try eng.locateImageSpans(tokens, &.{.{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens, .features = features }});
    defer alloc.free(spans);
    const logits = try alloc.alloc(f32, eng.vocab.tokens.len);
    defer alloc.free(logits);
    try eng.model.prefillVision(tokens, spans, features, logits, null, null, null, null);
    var greedy: std.ArrayList(u8) = .empty;
    defer greedy.deinit(alloc);
    var token = argmaxOf(logits);
    for (0..8) |k| {
        if (k > 0) {
            try eng.model.step(token, logits, null, null, null, null);
            token = argmaxOf(logits);
        }
        try greedy.print(alloc, "{d}\n", .{token});
    }
    var out = try std.Io.Dir.cwd().createDirPathOpen(io, dir, .{});
    defer out.close(io);
    try out.writeFile(io, .{ .sub_path = "features.f32", .data = std.mem.sliceAsBytes(features) });
    try out.writeFile(io, .{ .sub_path = "greedy.txt", .data = greedy.items });
    std.debug.print("Pinned {d} rows and the greedy tokens {s}into {s}.\n", .{ grid.tokens(), greedy.items, dir });
}

/// Bounds of E4B's audio rows on the Metal plan against the CPU reference:
/// the first run's worst (the tone, 5.4e-4 / 9.7e-6) with about 4× headroom
/// (docs/models/gemma4.md § Audio input on the E4B).
const audio_rows_max_abs = 2e-3;
const audio_rows_rel_rms = 4e-5;

/// Gemma 4 E4B hears audio. Per clip: the companion's encoder on the CPU
/// reference, whose rows before the embedder must equal `twin`'s
/// (EmbeddingGemma 2's companion, the same 751 tensors, validated against
/// Google's) bit for bit; with `use_metal`, the engine's clip on the Metal
/// plan against the CPU rows. Then the first clip in a chat prompt: greedy
/// steps after it must give the logits one prefill of the same tokens gives.
fn audioCheck(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, projector_path: []const u8, twin_path: ?[]const u8, clips: []const []const u8, use_metal: bool) !void {
    const audio = inference.audio;
    const a = audio.gemma4a;
    if (clips.len == 0) return error.ExpectedAudioPath;
    var mapped = try inference.weights.Mapped.open(alloc, io, projector_path);
    defer mapped.deinit(io);
    const binding = try a.bind(alloc, &mapped.document);
    var runtime = try a.Runtime.init(alloc, io, mapped.view(), &binding);
    defer runtime.deinit();
    var twin_mapped: ?inference.weights.Mapped = if (twin_path) |t| try inference.weights.Mapped.open(alloc, io, t) else null;
    defer if (twin_mapped) |*m| m.deinit(io);
    const twin_binding: ?a.Binding = if (twin_mapped) |*m| try a.bind(alloc, &m.document) else null;
    var twin: ?a.Runtime = if (twin_binding) |*b| try a.Runtime.init(alloc, io, twin_mapped.?.view(), b) else null;
    defer if (twin) |*t| t.deinit();
    const bank = try alloc.create(audio.mel.Bank);
    defer alloc.destroy(bank);
    bank.init(.gemma);

    var eng = try inference.engine.Engine.open(alloc, io, model_path, if (use_metal) .metal else .cpu, 1024, .f32, null, .none);
    defer eng.deinit();
    try eng.loadAudio(projector_path);
    const width = binding.output_width;
    std.debug.print("E4B audio: {d} tensors, {d} MB, projection to {d}\n", .{ binding.tensors, binding.bytes / 1_000_000, width });

    var first: ?[]f32 = null;
    defer if (first) |rows| alloc.free(rows);
    var failures: usize = 0;
    for (clips) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(audio.audio.max_bytes));
        defer alloc.free(bytes);
        var pcm = try audio.audio.decode(alloc, bytes, inference.engine.max_audio_seconds * audio.mel.sample_rate);
        defer pcm.deinit(alloc);
        const frames = audio.mel.Spec.gemma.frameCount(pcm.samples.len);
        const features = try alloc.alloc(f32, frames * audio.mel.filters);
        defer alloc.free(features);
        try bank.features(pcm.samples, features);
        const n = a.tokensFor(frames);
        const cpu_rows = try alloc.alloc(f32, n * width);
        defer alloc.free(cpu_rows);
        var ours: Capture = .{ .alloc = alloc, .stage = "output" };
        defer ours.deinit();
        try runtime.encodeObserved(features, frames, cpu_rows, ours.observer());
        const name = std.fs.path.basename(path);
        if (twin) |*t| {
            const twin_rows = try alloc.alloc(f32, n * t.binding.output_width);
            defer alloc.free(twin_rows);
            var theirs: Capture = .{ .alloc = alloc, .stage = "output" };
            defer theirs.deinit();
            try t.encodeObserved(features, frames, twin_rows, theirs.observer());
            const equal = std.mem.eql(f32, ours.rows.?, theirs.rows.?);
            std.debug.print("{s}: {d} rows; encoder output against EmbeddingGemma 2's: {s}\n", .{ name, n, if (equal) "bit for bit" else "DIFFERENT" });
            if (!equal) failures += 1;
        }
        if (use_metal) {
            const heard = try eng.encodeAudio(bytes);
            defer alloc.free(heard.features);
            if (heard.tokens != n) return error.AudioRowsMismatch;
            const d = differences(cpu_rows, heard.features);
            const ok = d.max_abs <= audio_rows_max_abs and d.rel_rms <= audio_rows_rel_rms;
            std.debug.print("{s}: Metal rows against the CPU's: max abs {e:.3}, relative RMS {e:.3} (bounds {e:.0} / {e:.0}){s}\n", .{ name, d.max_abs, d.rel_rms, audio_rows_max_abs, audio_rows_rel_rms, if (ok) "" else " FAILED" });
            if (!ok) failures += 1;
        }
        if (first == null) first = try alloc.dupe(f32, cpu_rows);
    }
    if (failures > 0) return error.AudioMismatch;

    // The first clip in a chat prompt, on the CPU rows.
    const rows = first.?;
    const clip = [_]inference.profiles.AudioRef{.{ .tokens = @intCast(rows.len / width) }};
    const prompt = try eng.render(&.{.{ .role = .user, .content = "Transcribe this audio.", .audio = &clip }}, &.{}, .off);
    defer alloc.free(prompt);
    const tokens = try eng.encode(prompt);
    defer alloc.free(tokens);
    var prefill = try eng.mediaSpans(alloc, tokens, &.{}, &.{.{ .width_tokens = clip[0].tokens, .height_tokens = 1, .features = rows }});
    defer prefill.deinit(alloc);
    if (prefill.spans.len != 1 or prefill.spans[0].count != clip[0].tokens) return error.AudioSpanMismatch;
    const vocabulary = eng.vocab.tokens.len;
    const stepped = try alloc.alloc(f32, vocabulary);
    defer alloc.free(stepped);
    const logits = try alloc.alloc(f32, vocabulary);
    defer alloc.free(logits);
    const count = 12;
    var generated: [count]u32 = undefined;
    try eng.model.prefillVision(tokens, prefill.spans, prefill.features, stepped, null, null, null, null);
    for (&generated, 0..) |*g, k| {
        if (k > 0) try eng.model.step(generated[k - 1], stepped, null, null, null, null);
        g.* = argmaxOf(stepped);
    }
    const text = try inference.bpe.decode(alloc, eng.vocab, &generated, false, .{});
    defer alloc.free(text);
    std.debug.print("{d}-token prompt, a {d}-row clip; greedy: {s}\n", .{ tokens.len, clip[0].tokens, text });
    var extended: std.ArrayList(u32) = .empty;
    defer extended.deinit(alloc);
    try extended.appendSlice(alloc, tokens);
    try extended.appendSlice(alloc, generated[0 .. count - 1]);
    eng.model.reset();
    try eng.model.prefillVision(extended.items, prefill.spans, prefill.features, logits, null, null, null, null);
    var max_abs: check_stats.Worst = .{};
    for (stepped, logits) |x, y| max_abs.observe(@abs(@as(f64, x) - y));
    std.debug.print("Decode after the clip, {d} steps vs one prefill: max abs {e:.3} (bound 2e-2)\n", .{ count - 1, max_abs.shown() });
    if (!max_abs.within(2e-2)) return error.AudioDecodeMismatch;
}

/// Keeps a copy of one stage's rows from a `gemma4a` observer.
const Capture = struct {
    alloc: std.mem.Allocator,
    stage: []const u8,
    rows: ?[]f32 = null,

    fn observer(self: *Capture) inference.audio.gemma4a.Observer {
        return .{ .context = self, .record = record };
    }
    fn record(context: *anyopaque, stage: []const u8, rows: []const f32) void {
        const self: *Capture = @ptrCast(@alignCast(context));
        if (!std.mem.eql(u8, stage, self.stage) or self.rows != null) return;
        self.rows = self.alloc.dupe(f32, rows) catch null;
    }
    fn deinit(self: *Capture) void {
        if (self.rows) |r| self.alloc.free(r);
    }
};

const Differences = struct { max_abs: f64, rel_rms: f64 };

fn differences(expected: []const f32, actual: []const f32) Differences {
    var max_abs: check_stats.Worst = .{};
    var sum_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (expected, actual) |e, x| {
        const d = @abs(@as(f64, e) - x);
        max_abs.observe(d);
        sum_sq += d * d;
        ref_sq += @as(f64, e) * e;
    }
    return .{ .max_abs = max_abs.shown(), .rel_rms = @sqrt(sum_sq / ref_sq) };
}

fn argmaxOf(values: []const f32) u32 {
    var best: usize = 0;
    for (values, 0..) |v, i| {
        if (v > values[best]) best = i;
    }
    return @intCast(best);
}

/// The oracle's prompt tokens (`prompt-tokens.json`) with each image chunk
/// expanded to `pad` placeholders, as our rendering encodes it. Caller owns.
fn oracleTokens(alloc: std.mem.Allocator, json: []const u8, pad: u32) ![]u32 {
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
    defer parsed.deinit();
    var tokens: std.ArrayList(u32) = .empty;
    errdefer tokens.deinit(alloc);
    for (parsed.value.object.get("chunks").?.array.items) |chunk| {
        if (std.mem.eql(u8, chunk.object.get("type").?.string, "text")) {
            for (chunk.object.get("tokens").?.array.items) |t| try tokens.append(alloc, @intCast(t.integer));
        } else {
            const n: usize = @intCast(chunk.object.get("n_tokens").?.integer);
            try tokens.appendNTimes(alloc, pad, n);
        }
    }
    return tokens.toOwnedSlice(alloc);
}

/// Any image against an oracle directory (`scripts/reference-vision.cpp`'s
/// `image-embd.f32`): the whole-image numbers, then the relative RMS per
/// block of the token grid, so a fault that lives in one region or one
/// row band shows where it is. Reports; never gates. Without an oracle it
/// only encodes (with `--vision-profile`, the per-kernel times).
fn visionCompare(alloc: std.mem.Allocator, io: std.Io, projector_path: []const u8, image_path: []const u8, oracle_dir: ?[]const u8, use_metal: bool, model_path: ?[]const u8) !void {
    const vision = inference.vision;
    var loaded: LoadedProjector = undefined;
    try loaded.open(alloc, io, projector_path, use_metal);
    defer loaded.close(alloc, io);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, image_path, alloc, .limited(vision.image.max_bytes));
    defer alloc.free(bytes);
    var source = try vision.image.decode(alloc, bytes);
    defer source.deinit(alloc);
    const grid = loaded.projector.grid(.{ .width = source.width, .height = source.height });
    const oracle = oracle_dir orelse {
        std.debug.print("Image {d}x{d} -> grid {d}x{d} tokens.\n", .{ source.width, source.height, grid.width_tokens, grid.height_tokens });
        alloc.free(try loaded.encode(alloc, io, source, grid));
        return;
    };
    const oracle_path = try std.fs.path.join(alloc, &.{ oracle, "image-embd.f32" });
    defer alloc.free(oracle_path);
    const expected = try std.Io.Dir.cwd().readFileAlloc(io, oracle_path, alloc, .limited(256 << 20));
    defer alloc.free(expected);
    const rows = grid.tokens();
    const width = loaded.projector.outputWidth();
    std.debug.print("Image {d}x{d} -> grid {d}x{d} tokens; oracle holds {d} rows.\n", .{ source.width, source.height, grid.width_tokens, grid.height_tokens, expected.len / 4 / width });
    if (expected.len != rows * width * 4) return error.FixtureMismatch;
    const features = try loaded.encode(alloc, io, source, grid);
    defer alloc.free(features);
    compareRows("projector rows", expected, features, 0.5, 1e-2) catch {};
    // Relative RMS per block of the token grid, row-major like the rows.
    const wt = grid.width_tokens;
    const ht = grid.height_tokens;
    const block = @max(1, @max(wt, ht) / 8);
    var by: usize = 0;
    while (by < ht) : (by += block) {
        var bx: usize = 0;
        while (bx < wt) : (bx += block) {
            var d2: f64 = 0;
            var r2: f64 = 0;
            var y = by;
            while (y < @min(by + block, ht)) : (y += 1) {
                var x = bx;
                while (x < @min(bx + block, wt)) : (x += 1) {
                    const row = y * wt + x;
                    for (0..width) |c| {
                        const e: f64 = std.mem.bytesToValue(f32, expected[(row * width + c) * 4 ..][0..4]);
                        const d = e - features[row * width + c];
                        d2 += d * d;
                        r2 += e * e;
                    }
                }
            }
            std.debug.print(" {d:6.3}", .{@sqrt(d2 / r2)});
        }
        std.debug.print("\n", .{});
    }
    if (model_path) |mp| {
        try visionLanguageCompare(alloc, io, mp, oracle, std.mem.bytesAsSlice(f32, expected), grid, use_metal, "the oracle's rows");
        try visionLanguageCompare(alloc, io, mp, oracle, features, grid, use_metal, "our rows");
    }
}

/// The language model on the oracle's own prompt tokens and the given
/// feature rows (the oracle's, which tests the span apart from the
/// projector, or ours): the last position's logits against `logits.f32`,
/// the greedy tokens, and teacher forcing through `greedy.txt`.
fn visionLanguageCompare(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, oracle: []const u8, rows: []align(1) const f32, grid: inference.vision.Grid, use_metal: bool, label: []const u8) !void {
    std.debug.print("-- the language model on {s}\n", .{label});
    const json_path = try std.fs.path.join(alloc, &.{ oracle, "prompt-tokens.json" });
    defer alloc.free(json_path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, json_path, alloc, .limited(16 << 20));
    defer alloc.free(json);
    // Room for the oracle's prompt and its continuation.
    const oracle_positions: usize = blk: {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json, .{});
        defer parsed.deinit();
        break :blk @intCast(parsed.value.object.get("n_past").?.integer);
    };
    var eng = try inference.engine.Engine.open(alloc, io, model_path, if (use_metal) .metal else .cpu, @max(4096, oracle_positions + 512), .f32, null, .none);
    defer eng.deinit();
    const tokens = try oracleTokens(alloc, json, eng.imagePadId() orelse return error.MissingImageToken);
    defer alloc.free(tokens);
    const features = try alloc.alloc(f32, rows.len);
    defer alloc.free(features);
    for (features, rows) |*v, r| v.* = r;
    const prepared = [_]inference.engine.PreparedImage{.{ .width_tokens = grid.width_tokens, .height_tokens = grid.height_tokens, .features = features }};
    const spans = try eng.locateImageSpans(tokens, &prepared);
    defer alloc.free(spans);
    const logits = try alloc.alloc(f32, eng.vocab.tokens.len);
    defer alloc.free(logits);
    try eng.model.prefillVision(tokens, spans, features, logits, null, null, null, null);
    const logits_path = try std.fs.path.join(alloc, &.{ oracle, "logits.f32" });
    defer alloc.free(logits_path);
    const want = try std.Io.Dir.cwd().readFileAlloc(io, logits_path, alloc, .limited(16 << 20));
    defer alloc.free(want);
    var max_abs: check_stats.Worst = .{};
    var best_ours: usize = 0;
    var best_ref: usize = 0;
    for (logits, 0..) |got, i| {
        const w = std.mem.bytesToValue(f32, want[i * 4 ..][0..4]);
        max_abs.observe(@abs(@as(f64, w) - got));
        if (got > logits[best_ours]) best_ours = i;
        if (w > std.mem.bytesToValue(f32, want[best_ref * 4 ..][0..4])) best_ref = i;
    }
    std.debug.print("Last-position logits on the oracle's rows ({d} tokens): max abs {e:.3}, argmax {d}/{d}\n", .{ tokens.len, max_abs.shown(), best_ours, best_ref });
    eng.model.reset();
    const generated = try alloc.alloc(u32, 16);
    defer alloc.free(generated);
    var sampler = try inference.sampling.Sampler.init(0, .{ .temperature = 0, .top_p = 1, .top_k = 0, .min_p = 0, .presence_penalty = 0, .repetition_penalty = 1 });
    const outcome = try inference.engine.runLoop(&eng, tokens, 16, &sampler, null, .{}, .{ .spans = spans, .features = features }, logits, &.{}, generated, null, null);
    const greedy_path = try std.fs.path.join(alloc, &.{ oracle, "greedy.txt" });
    defer alloc.free(greedy_path);
    const greedy_text = try std.Io.Dir.cwd().readFileAlloc(io, greedy_path, alloc, .limited(1 << 16));
    defer alloc.free(greedy_text);
    std.debug.print("Greedy, ours:  ", .{});
    for (generated[0..outcome.timing.generated_tokens]) |t| std.debug.print(" {d}", .{t});
    std.debug.print("\n", .{});
    // Teacher forcing: the oracle's own greedy continuation fed one token at
    // a time; where our argmax is not the oracle's next token, the margin
    // says whether it was a close call.
    var want_ids: std.ArrayList(u32) = .empty;
    defer want_ids.deinit(alloc);
    var lines = std.mem.tokenizeScalar(u8, greedy_text, '\n');
    while (lines.next()) |line| try want_ids.append(alloc, try std.fmt.parseInt(u32, std.mem.trim(u8, line, " \r"), 10));
    eng.model.reset();
    try eng.model.prefillVision(tokens, spans, features, logits, null, null, null, null);
    var agree: usize = 0;
    for (want_ids.items, 0..) |next, k| {
        var best: usize = 0;
        for (logits, 0..) |v, i| if (v > logits[best]) {
            best = i;
        };
        // The margin: how far the oracle's token is below our best.
        if (best == next) agree += 1 else std.debug.print("  step {d}: ours {d} ({d:.2}) vs oracle {d} ({d:.2}), margin {d:.2}\n", .{ k, best, logits[best], next, logits[next], logits[best] - logits[next] });
        if (k + 1 < want_ids.items.len) try eng.model.step(next, logits, null, null, null, null);
    }
    std.debug.print("Teacher-forced agreement with the oracle's continuation: {d}/{d}\n", .{ agree, want_ids.items.len });
}

fn compareRows(label: []const u8, expected: []const u8, actual: []const f32, max_abs_bound: f64, rel_rms_bound: f64) !void {
    var max_abs: check_stats.Worst = .{};
    var sum_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (actual, 0..) |a, i| {
        const e: f32 = std.mem.bytesToValue(f32, expected[i * 4 ..][0..4]);
        const d = @abs(@as(f64, e) - a);
        max_abs.observe(d);
        sum_sq += d * d;
        ref_sq += @as(f64, e) * e;
    }
    const rel_rms = @sqrt(sum_sq / ref_sq);
    std.debug.print("{s}: max abs {e:.3}, relative RMS {e:.3} (bounds {e:.0} / {e:.0})\n", .{ label, max_abs.shown(), rel_rms, max_abs_bound, rel_rms_bound });
    if (!max_abs.within(max_abs_bound) or !(rel_rms <= rel_rms_bound)) return error.VisionMismatch;
}

// --- Inkling 2's DSpark drafter -----------------------------------------

/// The pinned prompt of the DSpark trace: `inkling2-quick-brown`'s ids.
const spark_trace_tokens = [_]u32{ 371, 157021, 161319, 220, 32329, 160581, 82, 150053 };

/// The DSpark drafter's trace on the pinned prompt: the prompt's commit
/// rows committed, then one block from the prompt's greedy token writes
/// every row's final hidden (`p{r}-h.f32`), and the greedy chain at `p_min`
/// 0 writes the anchor and its 7 drafts (`greedy.txt`). The CPU reference
/// pinned the rows in `tests/fixtures/inkling2-dspark`; the Metal plan
/// (F32 cache) is compared against them (`nuclis-gates compare --draft
/// --positions 8`), through the specialized kernels or, with `generic`
/// (`--generic-kernels`), the generic F32 ones.
fn sparkTrace(alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool, generic: bool, directory: []const u8, draft_model: []const u8) !void {
    const inkling2 = inference.models.inkling2;
    const dspark = inference.models.dspark;
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(inkling2.family, alloc, io, mapped, draft_model, &companion);
    if (binding.dspark == null) return error.DraftSourceMismatch;
    const tokens = spark_trace_tokens;
    const capacity = tokens.len + dspark.block_size + 2;
    const logits = try alloc.alloc(f32, inkling2.vocabulary);
    defer alloc.free(logits);
    const hidden = try alloc.alloc(f32, tokens.len * dspark.hidden_width);
    defer alloc.free(hidden);
    const rows = try alloc.alloc(f32, dspark.block_size * dspark.embedding);
    defer alloc.free(rows);
    var drafts: [dspark.max_proposals]u32 = undefined;
    var anchor: u32 = 0;
    if (use_metal) {
        var diagnostic: [8192]u8 = @splat(0);
        var backend = inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
        defer backend.deinit();
        backend.generic_only = generic;
        var plan = try inkling2.Plan.init(alloc, &backend, mapped.view(), binding, capacity, 16, .f32, false, true);
        defer plan.deinit();
        try plan.prefill(&tokens, logits, null, null, null, hidden, null);
        anchor = argmax(logits);
        try plan.sparkCommit(&tokens, hidden);
        if (try plan.sparkPropose(anchor, &drafts, .{}) != drafts.len) return error.DraftLengthMismatch;
        @memcpy(rows, plan.spark.?.hidden.floats()[0..rows.len]);
    } else {
        var runtime = try inkling2.Runtime.init(alloc, io, mapped.view(), binding, capacity, false, true);
        defer runtime.deinit();
        try runtime.prefill(&tokens, logits, hidden, null);
        anchor = argmax(logits);
        try runtime.sparkCommit(&tokens, hidden);
        const d = try runtime.sparkBlock(anchor);
        @memcpy(rows, d.hidden[0..rows.len]);
        _ = try d.select(runtime.sparkTarget(), &drafts, .{});
    }
    for (0..dspark.block_size) |r| {
        var name: [32]u8 = undefined;
        try writeFloats(io, directory, try std.fmt.bufPrint(&name, "p{d}-h.f32", .{r}), rows[r * dspark.embedding ..][0..dspark.embedding]);
    }
    var path: [4096]u8 = undefined;
    const file = try std.Io.Dir.cwd().createFile(io, try std.fmt.bufPrint(&path, "{s}/greedy.txt", .{directory}), .{});
    defer file.close(io);
    var buffer: [256]u8 = undefined;
    var writer = file.writer(io, &buffer);
    try writer.interface.print("{d}\n", .{anchor});
    for (drafts) |t| try writer.interface.print("{d}\n", .{t});
    try writer.interface.flush();
    std.debug.print("DSpark trace ({s}) written to {s}: anchor {d}, drafts {any}.\n", .{ if (use_metal) "metal" else "cpu", directory, anchor, drafts });
}

const SparkSampling = enum { greedy, sampled };
const SparkStatsOptions = struct {
    /// Positions measured per kind: the continuation is this long plus the
    /// deepest draft.
    tokens: usize = 128,
    seed: u64 = 1,
    /// One kind by name, or every kind.
    kind: ?[]const u8 = null,
    /// One sampling, or greedy then temperature 1.
    sampling: ?SparkSampling = null,
    /// A JSON token array measured as one more kind, `tokens`, taken raw.
    prompt_tokens: ?[]const u8 = null,
};

const spark_prose =
    \\The lighthouse keeper had kept the same routine for thirty-one years. Each evening, an hour before dusk,
    \\he climbed the hundred and twelve steps of the tower, wiped the salt from the great lens with a linen cloth,
    \\and trimmed the wick until the flame burned clean and steady. The village below had long since stopped
    \\noticing the light, the way a person stops hearing a clock that has always ticked in the hall. But the
    \\fishermen noticed. On the nights when fog rolled in from the open sea and swallowed the harbor whole,
    \\they steered by that single point of brightness, and more than one of them owed his life to it. When the
    \\letter from the maritime office arrived in the spring, announcing that the station would be automated by
    \\the end of the year, the keeper read it twice, folded it carefully, and placed it in the drawer beside his bed.
;
const SparkKind = struct { name: []const u8, text: []const u8, chat: bool };
const spark_kinds = [_]SparkKind{
    .{ .name = "prose", .text = spark_prose, .chat = false },
    .{ .name = "code", .text = "Write a Python function that parses an ISO 8601 date string and returns a datetime object. Handle time zones and invalid input, and include a docstring and two short usage examples.", .chat = true },
    .{ .name = "explanation", .text = "Explain how a hash table handles collisions. Compare separate chaining with open addressing, and say when you would choose each.", .chat = true },
};

/// The proposal policy's probability bins, as `draftStats` names them.
const spark_bins = [_][]const u8{ ">= 0.9", "0.7-0.9", "0.5-0.7", "< 0.5" };

/// A full-vocabulary softmax at temperature 1, in F64: its maximum and
/// normalizer, so each probability costs one exponential.
const Softmax = struct {
    logits: []const f32,
    maximum: f64,
    total: f64,
    fn of(logits: []const f32) Softmax {
        var maximum: f64 = -std.math.inf(f64);
        for (logits) |v| maximum = @max(maximum, v);
        var total: f64 = 0;
        for (logits) |v| total += @exp(@as(f64, v) - maximum);
        return .{ .logits = logits, .maximum = maximum, .total = total };
    }
    fn at(self: Softmax, id: u32) f64 {
        return @exp(@as(f64, self.logits[id]) - self.maximum) / self.total;
    }
};

/// A draw from the full-vocabulary softmax at temperature 1.
fn drawFrom(logits: []const f32, random: std.Random) u32 {
    var maximum: f64 = -std.math.inf(f64);
    for (logits) |v| maximum = @max(maximum, v);
    var total: f64 = 0;
    for (logits) |v| total += @exp(@as(f64, v) - maximum);
    var u = random.float(f64) * total;
    for (logits, 0..) |v, t| {
        u -= @exp(@as(f64, v) - maximum);
        if (u < 0) return @intCast(t);
    }
    return argmax(logits);
}

/// Acceptance sums over a run's positions: `reach[i]` the probability that
/// drafts `0 … i - 1` were accepted (`reach[0]` the positions), `kept[i]`
/// that `0 … i` were. Bins count the greedy chain's draft at each depth by
/// its top probability, weighted by its reach.
const SparkTally = struct {
    reach: [max_spark]f64 = @splat(0),
    kept: [max_spark]f64 = @splat(0),
    bin_reach: [spark_bins.len]f64 = @splat(0),
    bin_kept: [spark_bins.len]f64 = @splat(0),
    const max_spark = inference.models.dspark.max_proposals;

    /// One position: `accept[i]` the probability draft `i` is accepted given
    /// the drafts before it were; `bins[i]` its bin, null to skip the bins.
    fn add(self: *SparkTally, accept: []const f64, bins: ?[]const u8) void {
        var reach: [max_spark]f64 = undefined;
        var r: f64 = 1;
        for (accept, 0..) |a, i| {
            reach[i] = r;
            r *= a;
        }
        self.addReached(reach[0..accept.len], accept, bins);
    }

    /// One position with each draft's reach estimated apart from its
    /// acceptance: draft `i` is kept with `reach[i] * accept[i]`.
    fn addReached(self: *SparkTally, reach: []const f64, accept: []const f64, bins: ?[]const u8) void {
        for (reach, accept, 0..) |r, a, i| {
            self.reach[i] += r;
            self.kept[i] += r * a;
            if (bins) |b| {
                self.bin_reach[b[i]] += r;
                self.bin_kept[b[i]] += r * a;
            }
        }
    }

    fn print(self: *const SparkTally, label: []const u8, with_bins: bool) void {
        std.debug.print("  {s}:\n    depth  accepted given the drafts before   E(k) = tokens kept per verify\n", .{label});
        var e: f64 = 1;
        for (0..max_spark) |i| {
            const conditional = if (self.reach[i] > 0) self.kept[i] / self.reach[i] else 0;
            e += self.kept[i] / self.reach[0];
            std.debug.print("    {d}      {d:>6.1} %  ({d:.1} / {d:.1})          E({d}) = {d:.3}\n", .{ i + 1, conditional * 100, self.kept[i], self.reach[i], i + 1, e });
        }
        if (!with_bins) return;
        std.debug.print("    top-probability bins (reached drafts, accepted):\n", .{});
        for (spark_bins, self.bin_reach, self.bin_kept) |name, r, k| {
            std.debug.print("      {s:<8} {d:>6.1} %  ({d:.1} / {d:.1})\n", .{ name, if (r > 0) k / r * 100 else 0, k, r });
        }
    }
};

/// Whether `id` ranks among the `k` largest of `values` (strictly larger
/// ones fewer than `k`).
fn inTop(values: []const f32, id: u32, k: usize) bool {
    var larger: usize = 0;
    for (values) |v| {
        if (v > values[id]) larger += 1;
    }
    return larger < k;
}

/// `--draft-stats` on Inkling 2 with its DSpark companion, on the CPU: per
/// kind (raw prose, a chat code request, a chat explanation at the
/// profile's default effort) and per sampling, the target decodes
/// `tokens + 7` tokens (greedy, or temperature 1 with `seed`) keeping every
/// row's logits and commit row; then at each of the first `tokens`
/// positions the drafter, committed up to it, runs one block from the
/// token chosen there. Reported per depth and per draft length k:
/// - greedy: draft `i` accepted when it and the drafts before it equal the
///   continuation;
/// - temperature 1, target draws (spec § 5.6): the greedy chain, draft `i`
///   accepted with the target's probability of it once the drafts before it
///   matched the continuation (the expectation of the draw-equals-draft
///   rule over that draw);
/// - temperature 1, `min(1, p/q)`: a chain drawn from the drafter's own
///   distribution, by the coupling `P(accepted | emitted x) = min(1,
///   q(x)/p(x))` along the continuation, with the Markov chain fed the
///   continuation's tokens.
/// And the base-256 containment: how often each chain position's capped
/// argmax lies among the 256 largest of its base logits (the target head on
/// the block row, before the Markov bias), and at temperature 1 the share
/// of the drafter's probability outside them.
fn sparkStats(alloc: std.mem.Allocator, io: std.Io, mapped: *inference.weights.Mapped, use_metal: bool, draft_model: []const u8, options: SparkStatsOptions) !void {
    const inkling2 = inference.models.inkling2;
    var companion: ?inference.weights.Mapped = null;
    defer if (companion) |*c| c.deinit(io);
    const binding = try bindDraftSource(inkling2.family, alloc, io, mapped, draft_model, &companion);
    if (binding.dspark == null) return error.DraftSourceMismatch;
    var vocab = try inference.vocabulary.load(alloc, mapped.document, mapped.directory(), .{});
    defer vocab.deinit();
    var encoder = try inference.tokenizer.Encoder.init(alloc, &vocab);
    defer encoder.deinit();
    const profile = inference.profiles.forDocument(mapped.document) orelse return error.UnsupportedPromptTemplate;
    var diagnostic: [8192]u8 = @splat(0);
    var backend: ?inference.metal.Backend = if (use_metal) inference.metal.Backend.init(alloc, &diagnostic) catch |err| {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
        return err;
    } else null;
    defer if (backend) |*b| b.deinit();
    var ran = false;
    var array: ?std.json.Parsed([]const u32) = null;
    defer if (array) |*a| a.deinit();
    if (options.prompt_tokens) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(16 << 20));
        defer alloc.free(bytes);
        array = try std.json.parseFromSlice([]const u32, alloc, bytes, .{});
        if (array.?.value.len == 0) return error.InvalidTokenArray;
    }
    for (spark_kinds ++ [_]SparkKind{.{ .name = "tokens", .text = "", .chat = false }}) |kind| {
        if (options.kind) |only| if (!std.mem.eql(u8, only, kind.name)) continue;
        const is_array = std.mem.eql(u8, kind.name, "tokens");
        if (is_array and array == null) continue;
        const text = if (kind.chat)
            try profile.render(alloc, &.{.{ .role = .user, .content = kind.text }}, &.{}, .medium, .{ .literal_marks = true })
        else
            try alloc.dupe(u8, kind.text);
        defer alloc.free(text);
        const prompt = if (is_array) try alloc.dupe(u32, array.?.value) else try encoder.encode(alloc, text, true, .{});
        defer alloc.free(prompt);
        for ([_]SparkSampling{ .greedy, .sampled }) |sampling| {
            if (options.sampling) |only| if (only != sampling) continue;
            if (backend) |*b|
                try sparkStatsMetal(alloc, io, b, mapped.view(), binding, kind.name, prompt, sampling, options)
            else
                try sparkStatsRun(alloc, io, mapped.view(), binding, kind.name, prompt, sampling, options);
            ran = true;
        }
    }
    if (!ran) return error.UnknownStatsKind;
}

/// `sparkStatsRun` on the Metal plan and drafter, F16 cache: the target's
/// continuation and its rows from `Plan.step`, the commit rows from one
/// prefill of the prompt and the continuation, then per position the
/// drafter committed up to it, its greedy chain and, sampled, the chain fed
/// the continuation. Reports E(k) per rule as the CPU run does (no
/// base-256 containment: the device chain does not keep the base logits).
fn sparkStatsMetal(alloc: std.mem.Allocator, io: std.Io, backend: *inference.metal.Backend, view: inference.weights.View, binding: inference.models.inkling2.Binding, name: []const u8, prompt: []const u32, sampling: SparkSampling, options: SparkStatsOptions) !void {
    const inkling2 = inference.models.inkling2;
    const dspark = inference.models.dspark;
    const V = inkling2.vocabulary;
    const W = dspark.hidden_width;
    const k_max = dspark.max_proposals;
    const steps = options.tokens + k_max;
    const capacity = prompt.len + steps + dspark.block_size + 1;
    var plan = try inkling2.Plan.init(alloc, backend, view, binding, capacity, 256, .f16, false, true);
    defer plan.deinit();
    const first = try alloc.alloc(f32, V);
    defer alloc.free(first);
    const rows = try alloc.alloc(f32, steps * V);
    defer alloc.free(rows);
    const all = try alloc.alloc(u32, prompt.len + steps);
    defer alloc.free(all);
    const commit_rows = try alloc.alloc(f32, all.len * W);
    defer alloc.free(commit_rows);
    const continuation = try alloc.alloc(u32, steps + 1);
    defer alloc.free(continuation);
    var prng = std.Random.DefaultPrng.init(options.seed);
    const random = prng.random();
    const choose = struct {
        fn f(logits: []const f32, s: SparkSampling, r: std.Random) u32 {
            return if (s == .greedy) argmax(logits) else drawFrom(logits, r);
        }
    }.f;

    const decode_start = std.Io.Clock.awake.now(io);
    try plan.prefill(prompt, first, null, null, null, null, null);
    continuation[0] = choose(first, sampling, random);
    for (0..steps) |j| {
        try plan.step(continuation[j], rows[j * V ..][0..V], null, null, null, null);
        continuation[j + 1] = choose(rows[j * V ..][0..V], sampling, random);
    }
    const decode_ms = msSince(io, decode_start);
    // The commit rows of every position, from one prefill as a run's
    // `commitPrompt` takes them.
    plan.reset();
    @memcpy(all[0..prompt.len], prompt);
    @memcpy(all[prompt.len..], continuation[0..steps]);
    try plan.prefill(all, null, null, null, null, commit_rows, null);

    // The drafter alone from here, the session position moved to each
    // measured position: its caches and carried feature advance row by row
    // as a run's commits would, and a block's rows past it are rewritten by
    // the next commit.
    const end = plan.state.position;
    defer plan.state.position = end;
    const d = &plan.spark.?;
    const target = try plan.sparkTarget();
    var greedy_tally: SparkTally = .{};
    var draw_tally: SparkTally = .{};
    var ratio_tally: SparkTally = .{};
    var draft_ns: u64 = 0;
    plan.state.position = prompt.len;
    try d.commit(target, prompt, commit_rows[0 .. prompt.len * W]);
    for (0..options.tokens) |s| {
        const base = prompt.len + s;
        plan.state.position = base;
        if (s > 0) try d.commit(target, all[base - 1 .. base], commit_rows[(base - 1) * W ..][0..W]);
        const start = std.Io.Clock.awake.now(io);
        var drafts: [k_max]u32 = undefined;
        @memcpy(&drafts, try d.statsChain(target, continuation[s], k_max, null));
        draft_ns += @intCast(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
        var bins: [k_max]u8 = undefined;
        for (0..k_max) |i| bins[i] = pmaxBin(Softmax.of(d.chainLogits(target, i)).at(drafts[i]));
        var accept: [k_max]f64 = undefined;
        if (sampling == .greedy) {
            for (0..k_max) |i| accept[i] = if (drafts[i] == continuation[s + 1 + i]) 1 else 0;
            greedy_tally.add(&accept, &bins);
            continue;
        }
        var reach: [k_max]f64 = undefined;
        var r: f64 = 1;
        for (0..k_max) |i| {
            reach[i] = r;
            accept[i] = if (r > 0) Softmax.of(rows[(s + i) * V ..][0..V]).at(drafts[i]) else 0;
            if (drafts[i] != continuation[s + 1 + i]) r = 0;
        }
        draw_tally.addReached(&reach, &accept, &bins);
        // min(1, p/q) along the continuation, the chain fed its tokens.
        _ = try d.statsChain(target, continuation[s], k_max, continuation[s + 1 ..][0 .. k_max - 1]);
        for (0..k_max) |i| {
            const x = continuation[s + 1 + i];
            const q = Softmax.of(d.chainLogits(target, i)).at(x);
            const p = Softmax.of(rows[(s + i) * V ..][0..V]).at(x);
            accept[i] = if (p > 0) @min(1.0, q / p) else 1.0;
        }
        ratio_tally.add(&accept, null);
    }
    const draft_ms = @as(f64, @floatFromInt(draft_ns)) / std.time.ns_per_ms;
    std.debug.print("DSpark draft statistics (metal, {s}, {s}, {d} prompt tokens, {d} positions, seed {d}):\n", .{ name, if (sampling == .greedy) "greedy" else "temperature 1", prompt.len, options.tokens, options.seed });
    if (sampling == .greedy) {
        greedy_tally.print("greedy", true);
    } else {
        draw_tally.print("temperature 1, every emitted token a target draw (greedy chain)", true);
        ratio_tally.print("temperature 1, min(1, p/q) (chain drawn from the drafter)", false);
    }
    std.debug.print("  target decode {d:.0} ms for {d} tokens; drafter {d:.1} ms a block with its chain\n", .{ decode_ms, prompt.len + steps, draft_ms / @as(f64, @floatFromInt(options.tokens)) });
}

fn sparkStatsRun(alloc: std.mem.Allocator, io: std.Io, view: inference.weights.View, binding: inference.models.inkling2.Binding, name: []const u8, prompt: []const u32, sampling: SparkSampling, options: SparkStatsOptions) !void {
    const inkling2 = inference.models.inkling2;
    const dspark = inference.models.dspark;
    const V = inkling2.vocabulary;
    const W = dspark.hidden_width;
    const k_max = dspark.max_proposals;
    const steps = options.tokens + k_max;
    const capacity = prompt.len + steps + dspark.block_size + 1;
    var runtime = try inkling2.Runtime.init(alloc, io, view, binding, capacity, false, true);
    defer runtime.deinit();
    // Row j of `rows` is the target's logits after continuation token j
    // (predicting j + 1); `first` the prompt's, predicting token 0.
    const first = try alloc.alloc(f32, V);
    defer alloc.free(first);
    const rows = try alloc.alloc(f32, steps * V);
    defer alloc.free(rows);
    const commit_rows = try alloc.alloc(f32, (prompt.len + steps) * W);
    defer alloc.free(commit_rows);
    const continuation = try alloc.alloc(u32, steps + 1);
    defer alloc.free(continuation);
    var prng = std.Random.DefaultPrng.init(options.seed);
    const random = prng.random();
    const choose = struct {
        fn f(logits: []const f32, s: SparkSampling, r: std.Random) u32 {
            return if (s == .greedy) argmax(logits) else drawFrom(logits, r);
        }
    }.f;

    const decode_start = std.Io.Clock.awake.now(io);
    try runtime.prefill(prompt, first, commit_rows[0 .. prompt.len * W], null);
    continuation[0] = choose(first, sampling, random);
    for (0..steps) |j| {
        try runtime.step(continuation[j], rows[j * V ..][0..V], null);
        @memcpy(commit_rows[(prompt.len + j) * W ..][0..W], runtime.capture);
        continuation[j + 1] = choose(rows[j * V ..][0..V], sampling, random);
    }
    const decode_ms = msSince(io, decode_start);

    // The drafter alone from here: its caches and carried feature advance
    // row by row as a run's commits would.
    const d = &runtime.spark.?;
    const target = runtime.sparkTarget();
    const bases = try alloc.alloc(f32, k_max * dspark.padded_vocabulary);
    defer alloc.free(bases);
    var top_values: [256]f32 = undefined;
    var top_ids: [256]u32 = undefined;
    var greedy_tally: SparkTally = .{};
    var draw_tally: SparkTally = .{};
    var ratio_tally: SparkTally = .{};
    var chain_positions: usize = 0;
    var contained: usize = 0;
    var forced_contained: usize = 0;
    var outside_mass: f64 = 0;
    var draft_ns: u64 = 0;
    for (0..prompt.len) |t| try d.commitRow(&runtime.state, runtime.draft_layer, t, commit_rows[t * W ..][0..W]);
    for (0..options.tokens) |s| {
        const base = prompt.len + s;
        if (s > 0) try d.commitRow(&runtime.state, runtime.draft_layer, base - 1, commit_rows[(base - 1) * W ..][0..W]);
        const start = std.Io.Clock.awake.now(io);
        try d.block(target, &runtime.state, runtime.draft_layer, continuation[s], base);
        for (0..k_max) |i| try d.baseLogits(target, i + 1, bases[i * dspark.padded_vocabulary ..][0..dspark.padded_vocabulary]);
        var drafts: [k_max]u32 = undefined;
        var bins: [k_max]u8 = undefined;
        var previous = continuation[s];
        for (0..k_max) |i| {
            const b = bases[i * dspark.padded_vocabulary ..][0..V];
            const t = try d.chainStep(b, previous);
            drafts[i] = t;
            bins[i] = pmaxBin(inference.models.dspark_runtime.topProbability(d.logits));
            if (inTop(b, t, 256)) contained += 1;
            chain_positions += 1;
            previous = t;
        }
        draft_ns += @intCast(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
        // Draft i predicts continuation token s + 1 + i, from row s + i.
        var accept: [k_max]f64 = undefined;
        if (sampling == .greedy) {
            for (0..k_max) |i| accept[i] = if (drafts[i] == continuation[s + 1 + i]) 1 else 0;
            greedy_tally.add(&accept, &bins);
            continue;
        }
        // The target-draw rule: draft i is reached when the continuation's
        // draws matched the drafts before it (an unbiased estimate of the
        // chance they would), and kept with the target's probability of it
        // there, which the continuation's row gives only once reached.
        var reach: [k_max]f64 = undefined;
        var r: f64 = 1;
        for (0..k_max) |i| {
            reach[i] = r;
            accept[i] = if (r > 0) Softmax.of(rows[(s + i) * V ..][0..V]).at(drafts[i]) else 0;
            if (drafts[i] != continuation[s + 1 + i]) r = 0;
        }
        draw_tally.addReached(&reach, &accept, &bins);
        // min(1, p/q) along the continuation, the chain fed its tokens.
        d.restart();
        for (0..k_max) |i| {
            const b = bases[i * dspark.padded_vocabulary ..][0..V];
            const previous_token = continuation[s + i];
            const top = try d.chainStep(b, previous_token);
            const x = continuation[s + 1 + i];
            const q_soft = Softmax.of(d.logits);
            const q = q_soft.at(x);
            const p = Softmax.of(rows[(s + i) * V ..][0..V]).at(x);
            accept[i] = if (p > 0) @min(1.0, q / p) else 1.0;
            if (inTop(b, top, 256)) forced_contained += 1;
            inference.models.dflash2_runtime.topK(b, &top_values, &top_ids);
            var inside: f64 = 0;
            for (top_ids) |id| inside += q_soft.at(id);
            outside_mass += @max(0, 1 - inside);
        }
        ratio_tally.add(&accept, null);
    }
    const draft_ms = @as(f64, @floatFromInt(draft_ns)) / std.time.ns_per_ms;
    std.debug.print("DSpark draft statistics (cpu, {s}, {s}, {d} prompt tokens, {d} positions, seed {d}):\n", .{ name, if (sampling == .greedy) "greedy" else "temperature 1", prompt.len, options.tokens, options.seed });
    if (sampling == .greedy) {
        greedy_tally.print("greedy", true);
    } else {
        draw_tally.print("temperature 1, every emitted token a target draw (greedy chain)", true);
        ratio_tally.print("temperature 1, min(1, p/q) (chain drawn from the drafter)", false);
    }
    const n: f64 = @floatFromInt(chain_positions);
    std.debug.print("  base-256 containment of the chain's argmax: {d}/{d} = {d:.3} %\n", .{ contained, chain_positions, @as(f64, @floatFromInt(contained)) / n * 100 });
    if (sampling == .sampled) {
        std.debug.print("  along the continuation: argmax contained {d}/{d} = {d:.3} %; drafter probability outside the base top-256, mean {e:.3}\n", .{ forced_contained, chain_positions, @as(f64, @floatFromInt(forced_contained)) / n * 100, outside_mass / n });
    }
    std.debug.print("  target decode {d:.0} ms for {d} tokens; drafter {d:.1} ms a block with its chain (cpu reference)\n", .{ decode_ms, prompt.len + steps, draft_ms / @as(f64, @floatFromInt(options.tokens)) });
}

fn msSince(io: std.Io, start: anytype) f64 {
    return @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / std.time.ns_per_ms;
}
