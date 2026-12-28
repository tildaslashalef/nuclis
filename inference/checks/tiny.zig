//! Tiny-model checks: generated random-weight models through the real load
//! and forward paths, no download (docs/models/README.md § Tiny models).
//! Built against the `tiny_models` instance of the inference module.
//!
//! As a test binary (part of `zig build test`): each family loads on the CPU,
//! with no GPU, and its forward is finite and deterministic; a family with
//! no executor loads and is refused at the executor; a hybrid family's
//! session splits, restores, rewinds, and resets bit for bit.
//! As an executable (`zig build test-tiny -Dmetal=true -- [variant|all] [seed]`):
//! active catalogue variants by default (or every variant under `all`, or one
//! named variant), against the CPU reference, with a negative control per variant.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const tiny = inference.models.tiny;
const Engine = inference.engine.Engine;
const Precision = inference.session.Precision;
const Allocator = std.mem.Allocator;

/// Long enough to pass the tiny window of 8, under a single chunk.
const prompt = "Hello world, it's tiny. 12345 helloWorld and more of it, again";
const capacity = 64;
const default_seed = 0x7a11;

/// Writes the bytes into `dir`; the path the engine opens is `prefix` joined
/// with the name. Caller owns the path.
fn writeFile(gpa: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, name: []const u8, bytes: []const u8) ![]u8 {
    try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
    return std.fs.path.join(gpa, &.{ prefix, name });
}

fn promptTokens(gpa: Allocator, engine: *const Engine) ![]u32 {
    const ids = try engine.encoder.encode(gpa, prompt, false, .{});
    errdefer gpa.free(ids);
    if (ids.len < 12 or ids.len > capacity) return error.InvalidShape;
    return ids;
}

fn expectFinite(values: []const f32) !void {
    for (values) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
}

fn same(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

/// Loads a file through `Engine.open`, then asserts that two rows of forward
/// are finite, differ, and repeat bit for bit after a reset. Two rows, because
/// `zig build test` runs the reference unoptimized: the second row reads an
/// attention cache and a recurrent state; the check goes past the window.
fn cpuRun(gpa: Allocator, io: std.Io, path: []const u8) !void {
    var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
    defer engine.deinit();
    const tokens = try promptTokens(gpa, &engine);
    defer gpa.free(tokens);
    const logits = try gpa.alloc(f32, engine.vocab.tokens.len);
    defer gpa.free(logits);
    const next = try gpa.alloc(f32, logits.len);
    defer gpa.free(next);
    try engine.model.step(tokens[0], logits, null, null, null, null);
    try expectFinite(logits);
    try engine.model.step(tokens[1], next, null, null, null, null);
    try expectFinite(next);
    try std.testing.expect(!same(logits, next));
    engine.model.reset();
    try engine.model.step(tokens[0], next, null, null, null, null);
    if (!same(logits, next)) return error.NondeterministicForward;
}

test {
    _ = check_stats;
}

test "each family loads on the CPU, and its forward is finite and deterministic" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    for (&tiny.variants) |*variant| {
        if (variant.cycle.len != 0 or variant.forward != .both) continue;
        errdefer std.debug.print("tiny variant {s}\n", .{variant.name});
        const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
        defer gpa.free(bytes);
        const path = try writeFile(gpa, io, tmp.dir, prefix, variant.name, bytes);
        defer gpa.free(path);
        try cpuRun(gpa, io, path);
    }
}

/// Parses, binds, and builds the vocabulary through `Engine.open`; the
/// executor's refusal is the only failure allowed.
fn loadRun(gpa: Allocator, io: std.Io, path: []const u8, backend: inference.engine.Backend) !void {
    // By name: which refusals a registry can return depends on the
    // families it holds. Only Metal may refuse for want of a plan.
    var engine = Engine.open(gpa, io, path, backend, capacity, .f32, null, .none) catch |err| {
        const name = @errorName(err);
        if (std.mem.eql(u8, name, "InferenceUnavailable")) return;
        if (backend == .metal and std.mem.eql(u8, name, "MetalPlanUnavailable")) return;
        return err;
    };
    engine.deinit();
    return error.UnexpectedExecutor;
}

test "a family without a Metal plan loads, and runs on the CPU when it has a forward, in each encoding" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    for (&tiny.variants) |*variant| {
        if (variant.forward == .both) continue;
        for (variant.encodings) |encoding| {
            errdefer std.debug.print("tiny variant {s}, encoding {d}\n", .{ variant.name, encoding });
            const bytes = try tiny.generate(gpa, variant, encoding, default_seed);
            defer gpa.free(bytes);
            const path = try writeFile(gpa, io, tmp.dir, prefix, variant.name, bytes);
            defer gpa.free(path);
            switch (variant.forward) {
                .none => try loadRun(gpa, io, path, .cpu),
                .cpu => try cpuRun(gpa, io, path),
                .both => unreachable,
            }
        }
    }
}

/// Inkling 2's hybrid session through its CPU forward over `tokens`, each
/// case bit for bit against one uninterrupted run: the head skipped on the
/// row before `split`, a snapshot at `split` restored, a checkpoint there
/// rewound and replayed, and a reset. Every step runs the whole looped
/// schedule, so each crosses the core's pass boundaries. The runtime is
/// opened directly, with the checkpoint region the engine sizes only for a
/// verify.
fn hybridRun(gpa: Allocator, io: std.Io, path: []const u8, tokens: []const u32, split: usize) !void {
    const family = inference.models.inkling2;
    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var runtime = try family.Runtime.init(gpa, io, mapped.view(), binding, capacity, true, false);
    defer runtime.deinit();
    const state = &runtime.state;
    const run = struct {
        fn f(r: *family.Runtime, ids: []const u32, logits: ?[]f32) !void {
            for (ids, 0..) |id, i| try r.step(id, if (i + 1 == ids.len) logits else null, null);
        }
    }.f;
    const whole = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(whole);
    const again = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(again);
    const half = split;
    try run(&runtime, tokens, whole);
    try expectFinite(whole);

    runtime.reset();
    try run(&runtime, tokens[0..half], null);
    try run(&runtime, tokens[half..], again);
    if (!same(whole, again)) return error.SkippedHeadDiffers;

    runtime.reset();
    try run(&runtime, tokens[0..half], null);
    var snap = try state.snapshot(gpa);
    defer snap.deinit();
    try run(&runtime, tokens[half..], again);
    try state.restore(&snap);
    // The window restores above row 0, so the replay reads past `base`.
    for (state.layers[0..inference.models.inkling2.block_count]) |layer| {
        if (layer.attention.keys.window != null) try std.testing.expect(layer.attention.keys.base > 0);
    }
    @memset(again, 0);
    try run(&runtime, tokens[half..], again);
    if (!same(whole, again)) return error.RestoreDiffers;

    runtime.reset();
    try run(&runtime, tokens[0..half], null);
    try state.checkpoint();
    try run(&runtime, tokens[half..], again);
    // A position alone cannot move the convolution history back.
    try std.testing.expectError(error.RecurrentStateNotRewindable, state.truncate(half));
    try std.testing.expectError(error.RecurrentStateNotRewindable, state.rewindTo(half));
    try state.rewind();
    try std.testing.expectEqual(half, state.position);
    @memset(again, 0);
    try run(&runtime, tokens[half..], again);
    if (!same(whole, again)) return error.ReplayDiffers;

    runtime.reset();
    try run(&runtime, tokens, again);
    if (!same(whole, again)) return error.ResetDiffers;
}

test "Inkling 2's hybrid CPU session splits, restores, rewinds, and resets exactly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const variant = for (&tiny.variants) |*v| {
        if (std.mem.eql(u8, v.name, "inkling2")) break v;
    } else return error.UnknownVariant;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, variant.name, bytes);
    defer gpa.free(path);
    // Past the tiny window of 8 and relative extent of 16; the split past
    // the window and its margin, so a restore moves the window's base.
    var tokens: [32]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 97 + 3) % inference.models.inkling2.vocabulary);
    try hybridRun(gpa, io, path, &tokens, 26);
}

test "Inkling 2's CPU runtime frees on every failed allocation" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const family = inference.models.inkling2;
    const variant = for (&tiny.variants) |*v| {
        if (std.mem.eql(u8, v.name, "inkling2")) break v;
    } else return error.UnknownVariant;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, variant.name, bytes);
    defer gpa.free(path);
    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    try inference.alloc_check.checkAll(gpa, struct {
        fn f(a: Allocator, m: *const inference.weights.Mapped, b: family.Binding) !void {
            var runtime = try family.Runtime.init(a, std.testing.io, m.view(), b, 16, true, false);
            runtime.deinit();
        }
    }.f, .{ &mapped, binding });
}

test "Inkling 2 paged CPU runtime matches exact below budget and rolls back speculative verify cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const family = inference.models.inkling2;
    const variant = tiny.find("inkling2").?;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, variant.name, bytes);
    defer gpa.free(path);

    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);

    const vocabulary = family.vocabulary;
    var tokens: [56]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 53 + 7) % vocabulary);

    // 1. Below budget (<= 32 tokens): CPU paged F32 matches unpaged CPU closely.
    var exact_rt = try inference.models.inkling2_runtime.Runtime.init(gpa, io, mapped.view(), binding, capacity, true, false);
    defer exact_rt.deinit();
    const cfg: inference.kv_paging.Config = .{ .mode = .memory, .read_target = 2 };
    var paged_rt = try inference.models.inkling2_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .f32, true, false, cfg, 16, null);
    defer paged_rt.deinit();

    const exact_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(exact_logits);
    const paged_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(paged_logits);
    const replay_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(replay_logits);

    for (tokens[0..28]) |tok| {
        try exact_rt.step(tok, exact_logits, null);
        try paged_rt.step(tok, paged_logits, null);
    }
    try expectFinite(paged_logits);
    try std.testing.expect(Deviation.of(paged_logits, exact_logits).max_abs < 1e-5);

    // 2. Past budget with enough slots to avoid bogus-draft evictions:
    // checkpoint at mid-block position 51, step 5 bogus tokens crossing block
    // 13, rewind, and verify the real continuation produces bit-identical logits.
    for (tokens[28..51]) |tok| try paged_rt.step(tok, null, null);
    try paged_rt.state.checkpoint();
    paged_rt.checkpointPaged();
    for (0..5) |i| try paged_rt.step(@intCast((i * 31 + 5) % vocabulary), null, null);
    try paged_rt.state.rewind();
    paged_rt.rewindPaged(paged_rt.state.position);
    for (tokens[51..]) |tok| try paged_rt.step(tok, paged_logits, null);
    try expectFinite(paged_logits);

    paged_rt.reset();
    for (tokens) |tok| try paged_rt.step(tok, replay_logits, null);
    try std.testing.expect(same(paged_logits, replay_logits));

    // 3. Tight pool (override_slots = 12 < 14 blocks): exercise active
    // evictions and rollback across block boundaries cleanly.
    var evict_rt = try inference.models.inkling2_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .f32, true, false, cfg, 12, null);
    defer evict_rt.deinit();
    for (tokens[0..51]) |tok| try evict_rt.step(tok, null, null);
    try evict_rt.state.checkpoint();
    evict_rt.checkpointPaged();
    for (0..5) |i| try evict_rt.step(@intCast((i * 31 + 5) % vocabulary), null, null);
    try evict_rt.state.rewind();
    evict_rt.rewindPaged(evict_rt.state.position);
    for (tokens[51..]) |tok| try evict_rt.step(tok, paged_logits, null);
    try expectFinite(paged_logits);
    const st = evict_rt.pagedStats() orelse return error.MissingPagedStats;
    try std.testing.expect(st.evictions > 0 and st.decode_steps > 0 and st.hits > 0);
}

test "a tiny file is a function of its seed" {
    const gpa = std.testing.allocator;
    const variant = tiny.find("inkling2").?;
    const a = try tiny.generate(gpa, variant, 8, default_seed);
    defer gpa.free(a);
    const b = try tiny.generate(gpa, variant, 8, default_seed);
    defer gpa.free(b);
    const c = try tiny.generate(gpa, variant, 8, default_seed + 1);
    defer gpa.free(c);
    try std.testing.expectEqualSlices(u8, a, b);
    try std.testing.expect(!std.mem.eql(u8, a, c));
}

test "a two-shard tiny model matches the single file bit for bit" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);

    const variant = tiny.find("gemma4-e4b").?;
    const single_bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(single_bytes);
    const split_bytes = try tiny.generateSplit(gpa, variant, variant.encodings[0], default_seed, null);
    defer gpa.free(split_bytes[0]);
    defer gpa.free(split_bytes[1]);

    const single_path = try writeFile(gpa, io, tmp.dir, prefix, "tiny.gguf", single_bytes);
    defer gpa.free(single_path);
    const shard1_path = try writeFile(gpa, io, tmp.dir, prefix, "tiny-00001-of-00002.gguf", split_bytes[0]);
    defer gpa.free(shard1_path);
    const shard2_path = try writeFile(gpa, io, tmp.dir, prefix, "tiny-00002-of-00002.gguf", split_bytes[1]);
    defer gpa.free(shard2_path);

    var eng_single = try Engine.open(gpa, io, single_path, .cpu, capacity, .f32, null, .none);
    defer eng_single.deinit();
    var eng_split = try Engine.open(gpa, io, shard1_path, .cpu, capacity, .f32, null, .none);
    defer eng_split.deinit();

    const tokens = try promptTokens(gpa, &eng_single);
    defer gpa.free(tokens);
    const logits_single = try gpa.alloc(f32, eng_single.vocab.tokens.len);
    defer gpa.free(logits_single);
    const logits_split = try gpa.alloc(f32, eng_split.vocab.tokens.len);
    defer gpa.free(logits_split);

    for (tokens[0..4]) |tok| {
        try eng_single.model.step(tok, logits_single, null, null, null, null);
        try eng_split.model.step(tok, logits_split, null, null, null, null);
        try expectFinite(logits_single);
        try std.testing.expect(same(logits_single, logits_split));
    }
}

// Qwen4 over its two shards, the engram table alone in the second, through
// `Engine.open` on the CPU: every row finite, then a reset and the same
// logits bit for bit. The run crosses the engram's empty history (rows 0
// to 2) and its reset after `eos_segment`, and ends past the sparse
// attention budget, where selection drops blocks.
test "Qwen4's two-shard set runs on the CPU, past the sparse selection budget" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const family = inference.models.qwen4;
    const engram_slot = inference.models.qwen4_runtime.engram_slot;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const variant = tiny.find("qwen4").?;
    const shards = try tiny.generateSplit(gpa, variant, variant.encodings[0], default_seed, try tiny.tensorCount(gpa, variant) - 1);
    defer for (shards) |shard| gpa.free(shard);
    const path = try writeFile(gpa, io, tmp.dir, prefix, "qwen4-00001-of-00002.gguf", shards[0]);
    defer gpa.free(path);
    gpa.free(try writeFile(gpa, io, tmp.dir, prefix, "qwen4-00002-of-00002.gguf", shards[1]));

    var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
    defer engine.deinit();
    try std.testing.expectEqual(@as(usize, family.vocabulary), engine.vocab.tokens.len);
    try std.testing.expectEqualStrings(tiny.end_marker, engine.vocab.tokens[family.eos_segment].text);
    const runtime = &engine.model.exec.qwen4exp.cpu;
    try std.testing.expectEqual(@as(u32, 1), runtime.binding.engram_table.shard);

    var tokens: [24]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = @intCast((i * 97 + 3) % family.vocabulary);
    const eos_at = 12;
    tokens[eos_at] = family.eos_segment;
    const vocabulary = family.vocabulary;
    const rows = try gpa.alloc(f32, tokens.len * vocabulary);
    defer gpa.free(rows);
    for (tokens, 0..) |token, i| {
        const row = rows[i * vocabulary ..][0..vocabulary];
        try engine.model.step(token, row, null, null, null, null);
        try expectFinite(row);
        // The engram's prior ids, stored `id + 1`: none right after the end of
        // a segment.
        const prior: [2]u32 = @bitCast(runtime.state.layers[engram_slot].recurrent.matrix[0..2].*);
        const expected: [2]u32 = if (i == eos_at) .{ 0, 0 } else if (i == eos_at + 1) .{ token + 1, 0 } else .{ token + 1, if (i == 0) 0 else tokens[i - 1] + 1 };
        try std.testing.expectEqual(expected, prior);
    }
    try std.testing.expect(!same(rows[0..vocabulary], rows[vocabulary..][0..vocabulary]));
    // The last row has 6 complete blocks against a budget of 4.
    const complete = tokens.len / family.compress_ratio;
    const budget = family.top_k / family.compress_ratio;
    try std.testing.expect(complete > budget);
    try std.testing.expectEqual(@as(usize, budget), runtime.selected);
    for (runtime.blocks[0..runtime.selected]) |b| try std.testing.expect(b < complete);

    engine.model.reset();
    const again = try gpa.alloc(f32, vocabulary);
    defer gpa.free(again);
    for (tokens, 0..) |token, i| {
        try engine.model.step(token, again, null, null, null, null);
        if (!same(rows[i * vocabulary ..][0..vocabulary], again)) return error.NondeterministicForward;
    }

    // Block keys live in the index regions' value slots: other tokens
    // stepped past a snapshot complete blocks and leave their keys in rows
    // the restore drops, which no row may read again. From two positions
    // inside a block (below the budget and past it), the reference tokens
    // after the restore give the reference logits bit for bit.
    for ([_]usize{ 14, 18 }) |at| {
        engine.model.reset();
        for (tokens[0..at]) |token| try engine.model.step(token, null, null, null, null, null);
        var snap = try engine.model.snapshot(gpa);
        defer snap.deinit();
        for (0..6) |i| try engine.model.step(@intCast((i * 31 + 5) % vocabulary), null, null, null, null, null);
        try engine.model.restore(&snap);
        for (tokens[at..], at..) |token, i| {
            try engine.model.step(token, again, null, null, null, null);
            if (!same(rows[i * vocabulary ..][0..vocabulary], again)) return error.StaleBlockKey;
        }
    }
}

/// What one `draftRun` leaves: the logits of a step after its last
/// recovery, the prediction block's at the same position, and every
/// proposal it made.
const DraftRun = struct {
    const family = inference.models.qwen4;
    const prefix = 6;
    /// Rows of each verify batch the target "accepts", and those it feeds.
    const rounds = [_][2]usize{ .{ 1, 5 }, .{ 4, 8 }, .{ 2, 2 }, .{ 5, 6 }, .{ 1, 1 }, .{ 3, 8 } };
    const proposed = 3;
    logits: []f32,
    block: []f32,
    proposals: [rounds.len * proposed]u32,

    fn tokenAt(i: usize) u32 {
        return @intCast((i * 97 + 3) % family.vocabulary);
    }
    fn deinit(self: DraftRun, gpa: Allocator) void {
        gpa.free(self.logits);
        gpa.free(self.block);
    }
};

/// Qwen4's speculative calls over a fixed token stream, as the generation
/// loop makes them: the prompt's rows committed to the prediction block,
/// then rounds of propose, a verify batch whose rows past the accepted ones
/// are wrong tokens, recovery, and commit. Every accepted row must choose
/// `greedy`'s token. `serial` feeds and commits the same tokens one at a
/// time instead, the reference for the state the rounds leave; both end
/// past the selection budget.
fn draftRun(gpa: Allocator, io: std.Io, path: []const u8, backend: inference.engine.Backend, greedy: ?[]const u32, serial: bool) !DraftRun {
    const family = DraftRun.family;
    const n = family.residual;
    var engine = try Engine.open(gpa, io, path, backend, capacity, .f32, null, .embedded);
    defer engine.deinit();
    const model = &engine.model;
    if (model.gpu()) |gpu| gpu.generic_only = true;
    var run: DraftRun = .{ .logits = try gpa.alloc(f32, family.vocabulary), .block = &.{}, .proposals = undefined };
    errdefer run.deinit(gpa);
    run.block = try gpa.alloc(f32, family.vocabulary);
    const h_rows = try gpa.alloc(f32, 8 * n);
    defer gpa.free(h_rows);
    var tokens: [8]u32 = undefined;
    for (tokens[0..DraftRun.prefix], 0..) |*token, i| token.* = DraftRun.tokenAt(i);
    var at: usize = DraftRun.prefix;
    if (serial) {
        for (tokens[0..at]) |token| {
            try model.prefill(&.{token}, null, null, null, null, h_rows[0..n], null);
            try model.commitDraft(&.{token}, h_rows[0..n]);
        }
    } else {
        try model.prefill(tokens[0..at], null, null, null, null, h_rows[0 .. at * n], null);
        try model.commitDraft(tokens[0..at], h_rows[0 .. at * n]);
    }
    for (DraftRun.rounds, 0..) |round, r| {
        const kept, const count = round;
        if (try model.propose(DraftRun.tokenAt(at), run.proposals[r * DraftRun.proposed ..][0..DraftRun.proposed], .{}) != DraftRun.proposed) return error.ShortProposal;
        for (tokens[0..count], 0..) |*token, i| token.* = if (i < kept) DraftRun.tokenAt(at + i) else @intCast((i * 31 + 5) % family.vocabulary);
        if (serial) {
            for (tokens[0..kept]) |token| {
                try model.prefill(&.{token}, null, null, null, null, h_rows[0..n], null);
                try model.commitDraft(&.{token}, h_rows[0..n]);
            }
        } else {
            var choices: [8]u32 = undefined;
            try model.checkpointForVerify();
            try model.verifyGreedy(tokens[0..count], choices[0..count], h_rows[0 .. count * n], null);
            if (greedy) |expected| if (!std.mem.eql(u32, choices[0..kept], expected[at..][0..kept])) return error.GreedyMismatch;
            _ = try model.recover(io, tokens[0..kept]);
            try model.commitDraft(tokens[0..kept], h_rows[0 .. kept * n]);
        }
        at += kept;
        if (model.session().position != at) return error.PositionMismatch;
    }
    const next = DraftRun.tokenAt(at);
    switch (model.exec.qwen4exp) {
        .cpu => |*runtime| try runtime.draftForward(runtime.draft_pending_h, next, at, run.block),
        .metal => |*m| try m.plan.draftForwardHost(model.drafter().?.carried(), next, at, null, null, run.block),
    }
    try model.step(next, run.logits, null, null, null, null);
    try expectFinite(run.logits);
    return run;
}

/// The greedy choice after each of the stream's tokens, stepped on the CPU
/// with no drafter, and the last row's logits.
fn draftGreedy(gpa: Allocator, io: std.Io, path: []const u8, choices: []u32, last: []f32) !void {
    var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
    defer engine.deinit();
    for (choices, 0..) |*choice, i| {
        try engine.model.step(DraftRun.tokenAt(i), last, null, null, null, null);
        choice.* = @intCast(std.mem.findMax(f32, last));
    }
}
const draft_rows = blk: {
    var total: usize = DraftRun.prefix + 1;
    for (DraftRun.rounds) |round| total += round[0];
    break :blk total;
};

test "Qwen4's prediction block on the CPU: speculative rounds leave what serial commits leave" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const variant = tiny.find("qwen4").?;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, "qwen4.gguf", bytes);
    defer gpa.free(path);
    var greedy: [draft_rows]u32 = undefined;
    const last = try gpa.alloc(f32, inference.models.qwen4.vocabulary);
    defer gpa.free(last);
    try draftGreedy(gpa, io, path, &greedy, last);
    const serial = try draftRun(gpa, io, path, .cpu, null, true);
    defer serial.deinit(gpa);
    const rounds = try draftRun(gpa, io, path, .cpu, &greedy, false);
    defer rounds.deinit(gpa);
    // The drafter and the rejected rows leave no mark on the target, and
    // the same arithmetic gives the block the same state bit for bit.
    try std.testing.expect(same(last, serial.logits) and same(last, rounds.logits));
    try std.testing.expect(same(serial.block, rounds.block));
    try std.testing.expectEqual(serial.proposals, rounds.proposals);
    try std.testing.expect(!same(serial.block, serial.logits));
    try std.testing.expect(draft_rows / DraftRun.family.compress_ratio > DraftRun.family.top_k / DraftRun.family.compress_ratio);
}

test "Qwen4's prediction block with paged KV on CPU: speculative rounds match serial commits" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const variant = tiny.find("qwen4").?;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, "qwen4.gguf", bytes);
    defer gpa.free(path);

    const family = DraftRun.family;
    const n = family.residual;
    const kv_paging: inference.kv_paging.Config = .{ .mode = .memory, .read_target = 2 };
    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);

    var serial_rt = try inference.models.qwen4_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .fp8_e4m3, true, true, kv_paging, 16, null);
    defer serial_rt.deinit();
    var rounds_rt = try inference.models.qwen4_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .fp8_e4m3, true, true, kv_paging, 16, null);
    defer rounds_rt.deinit();

    const h_rows = try gpa.alloc(f32, 8 * n);
    defer gpa.free(h_rows);
    var tokens: [8]u32 = undefined;
    for (tokens[0..DraftRun.prefix], 0..) |*token, i| token.* = DraftRun.tokenAt(i);
    var at: usize = DraftRun.prefix;
    try serial_rt.prefill(tokens[0..at], null, h_rows[0 .. at * n], null);
    try serial_rt.commit(tokens[0..at], h_rows[0 .. at * n]);
    try rounds_rt.prefill(tokens[0..at], null, h_rows[0 .. at * n], null);
    try rounds_rt.commit(tokens[0..at], h_rows[0 .. at * n]);

    var serial_prop: [DraftRun.proposed]u32 = undefined;
    var rounds_prop: [DraftRun.proposed]u32 = undefined;
    for (DraftRun.rounds) |round| {
        const kept, const count = round;
        try std.testing.expectEqual(DraftRun.proposed, try serial_rt.propose(DraftRun.tokenAt(at), &serial_prop, .{}));
        try std.testing.expectEqual(DraftRun.proposed, try rounds_rt.propose(DraftRun.tokenAt(at), &rounds_prop, .{}));
        try std.testing.expectEqualSlices(u32, &serial_prop, &rounds_prop);

        for (tokens[0..count], 0..) |*token, i| token.* = if (i < kept) DraftRun.tokenAt(at + i) else @intCast((i * 31 + 5) % family.vocabulary);
        // Serial commits only the kept tokens.
        for (tokens[0..kept]) |token| {
            try serial_rt.prefill(&.{token}, null, h_rows[0..n], null);
            try serial_rt.commit(&.{token}, h_rows[0..n]);
        }
        // Rounds runs full verify with rejected drafts, rewinds paged + recurrent state, replays kept, and commits.
        var choices: [8]u32 = undefined;
        try rounds_rt.state.checkpoint();
        rounds_rt.checkpointPaged();
        try rounds_rt.verifyGreedy(tokens[0..count], choices[0..count], h_rows[0 .. count * n], null);
        try rounds_rt.state.rewind();
        rounds_rt.rewindPaged(rounds_rt.state.position);
        try rounds_rt.prefill(tokens[0..kept], null, h_rows[0 .. kept * n], null);
        try rounds_rt.commit(tokens[0..kept], h_rows[0 .. kept * n]);
        at += kept;
        try std.testing.expectEqual(at, rounds_rt.state.position);
    }
    const next = DraftRun.tokenAt(at);
    const s_logits = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(s_logits);
    const r_logits = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(r_logits);
    const s_block = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(s_block);
    const r_block = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(r_block);
    try serial_rt.draftForward(serial_rt.draft_pending_h, next, at, s_block);
    try rounds_rt.draftForward(rounds_rt.draft_pending_h, next, at, r_block);
    try serial_rt.step(next, s_logits, null);
    try rounds_rt.step(next, r_logits, null);
    try std.testing.expect(same(s_logits, r_logits));
    try std.testing.expect(same(s_block, r_block));
}

/// A prompt with one image span for Qwen4's tiny model: text, 12 rows of
/// made-up features on a 4 × 3 grid that start inside a block, then text.
/// The span crosses the selection budget (4 blocks of 4 rows), and block
/// keys turn at first rows before, inside, and after it.
const ImagePrompt = struct {
    const family = inference.models.qwen4;
    const spans = [_]inference.vision.Span{.{ .start = 6, .count = 12, .width_tokens = 4, .height_tokens = 3 }};
    tokens: [32]u32,
    features: []f32,

    fn init(gpa: Allocator) !ImagePrompt {
        var self: ImagePrompt = .{ .tokens = undefined, .features = try gpa.alloc(f32, spans[0].count * family.hidden) };
        for (&self.tokens, 0..) |*t, i| t.* = if (i >= spans[0].start and i < spans[0].start + spans[0].count) family.image_token else @intCast((i * 97 + 3) % family.vocabulary);
        var prng = std.Random.DefaultPrng.init(0x1a6e);
        for (self.features) |*x| x.* = prng.random().floatNorm(f32) * 0.05;
        return self;
    }
    fn deinit(self: ImagePrompt, gpa: Allocator) void {
        gpa.free(self.features);
    }
};

test "Qwen4's image rows on the CPU: positions, the engram's ids, and refusals" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const family = inference.models.qwen4;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(prefix);
    const bytes = try tiny.generate(gpa, tiny.find("qwen4").?, tiny.find("qwen4").?.encodings[0], default_seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, tmp.dir, prefix, "qwen4.gguf", bytes);
    defer gpa.free(path);
    var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
    defer engine.deinit();
    const image: ImagePrompt = try .init(gpa);
    defer image.deinit(gpa);
    const model = &engine.model;
    const logits = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(logits);
    const text = try gpa.alloc(f32, family.vocabulary);
    defer gpa.free(text);
    // Enough rows to leave the span, not the whole prompt: this build is
    // unoptimized.
    const rows = image.tokens[0..20];

    // Refused before any row runs, with no span left behind.
    try std.testing.expectError(error.InvalidShape, model.prefillVision(rows, &ImagePrompt.spans, image.features[1..], logits, null, null, null, null));
    try std.testing.expectError(error.InvalidShape, model.prefillVision(rows[0..10], &ImagePrompt.spans, image.features, logits, null, null, null, null));
    try std.testing.expectEqual(@as(usize, 0), model.session().span_count);

    try model.prefillVision(rows, &ImagePrompt.spans, image.features, logits, null, null, null, null);
    try expectFinite(logits);
    const state = model.session();
    try std.testing.expectEqual(rows.len, state.position);
    // The span's 12 rows advance the text position by its longer side, 4.
    try std.testing.expectEqual([3]usize{ 6, 7, 8 }, state.ropeTriple(6 + 4 + 2));
    try std.testing.expectEqual([3]usize{ 10, 10, 10 }, state.ropeTriple(18));
    // The engram hashes the placeholder ids; the last row's are text.
    const prior: [2]u32 = @bitCast(state.layers[inference.models.qwen4_runtime.engram_slot].recurrent.matrix[0..2].*);
    try std.testing.expectEqual([2]u32{ rows[19] + 1, rows[18] + 1 }, prior);

    // The same ids as text, from the same session reset, are another prompt.
    model.reset();
    try model.prefillVision(rows, &.{}, &.{}, text, null, null, null, null);
    try std.testing.expect(!same(logits, text));
}

/// A generated file's vocabulary and encoder, the path `Engine.open` takes.
const Tokenizer = struct {
    vocabulary: inference.vocabulary.Vocabulary,
    encoder: inference.tokenizer.Encoder,

    fn init(self: *Tokenizer, gpa: Allocator, bytes: []const u8) !void {
        var reader: std.Io.Reader = .fixed(bytes);
        var doc = try inference.gguf.parse(gpa, &reader, bytes.len, .{});
        defer doc.deinit();
        self.vocabulary = try inference.vocabulary.load(gpa, doc, bytes[0..@intCast(doc.directory_bytes)], .{});
        errdefer self.vocabulary.deinit();
        self.encoder = try inference.tokenizer.Encoder.init(gpa, &self.vocabulary);
    }
    fn deinit(self: *Tokenizer) void {
        self.encoder.deinit();
        self.vocabulary.deinit();
    }
    fn expectRoundTrip(self: *const Tokenizer, gpa: Allocator, text: []const u8) !void {
        const ids = try self.encoder.encode(gpa, text, false, .{});
        defer gpa.free(ids);
        const decoded = try inference.bpe.decode(gpa, &self.vocabulary, ids, true, .{});
        defer gpa.free(decoded);
        try std.testing.expectEqualStrings(text, decoded);
    }
    fn id(self: *const Tokenizer, text: []const u8) u32 {
        return self.vocabulary.tokenId(text).?;
    }
};

test "each tokenizer path decodes what it encoded" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{ "gemma4-e4b", "inkling2", "qwen4" }) |name| {
        const variant = tiny.find(name).?;
        const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
        defer gpa.free(bytes);
        var tokenizer: Tokenizer = undefined;
        try tokenizer.init(gpa, bytes);
        defer tokenizer.deinit();
        for ([_][]const u8{ prompt, "double  spaces\n\n\ttabs\r\n", "h\u{e9}llo \u{1f600} \u{4e16}\u{754c}" }) |text|
            try tokenizer.expectRoundTrip(gpa, text);
    }
}

test "the o200k splitter keeps its cuts through the loaded vocabulary" {
    const gpa = std.testing.allocator;
    const variant = tiny.find("inkling2").?;
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], default_seed);
    defer gpa.free(bytes);
    var tokenizer: Tokenizer = undefined;
    try tokenizer.init(gpa, bytes);
    defer tokenizer.deinit();
    try std.testing.expectEqualStrings("inkling2", tokenizer.vocabulary.pre);
    const t = &tokenizer;
    const cases = [_]struct { text: []const u8, ids: []const u32 }{
        // Merges inside one piece reach the whole word, across the prefix space.
        .{ .text = "Hello world", .ids = &.{ t.id("Hello"), t.id("\u{120}world") } },
        // Digits cut every three: `3 4` ranks first and must not fire.
        .{ .text = "12345", .ids = &.{ t.id("123"), t.id("4"), t.id("5") } },
        // A capital opens a new word: `o W` ranks second and must not fire.
        .{ .text = "oW", .ids = &.{ t.id("o"), t.id("W") } },
        // The contraction stays with its word.
        .{ .text = "it's", .ids = &.{ t.id("i"), t.id("t"), t.id("'s") } },
    };
    for (cases) |case| {
        const ids = try t.encoder.encode(gpa, case.text, false, .{});
        defer gpa.free(ids);
        try std.testing.expectEqualSlices(u32, case.ids, ids);
    }
    const marked = try t.encoder.encode(gpa, "o" ++ tiny.end_marker, true, .{});
    defer gpa.free(marked);
    try std.testing.expectEqualSlices(u32, &.{ t.id("o"), t.vocabulary.eos.? }, marked);
}

/// How far Metal may sit from the CPU reference.
const Deviation = struct {
    max_abs: f64 = 0,
    rel_rms: f64 = 0,

    fn of(actual: []const f32, reference: []const f32) Deviation {
        var largest: check_stats.Worst = .{};
        var error_energy: f64 = 0;
        var energy: f64 = 0;
        for (actual, reference) |a, r| {
            const difference = @as(f64, a) - r;
            largest.observe(difference);
            error_energy += difference * difference;
            energy += @as(f64, r) * r;
        }
        return .{ .max_abs = largest.shown(), .rel_rms = @sqrt(error_energy / @max(energy, 1e-30)) };
    }
    /// The worse of each field; NaN stays NaN.
    fn merge(a: Deviation, b: Deviation) Deviation {
        var max_abs: check_stats.Worst = .{};
        var rel_rms: check_stats.Worst = .{};
        for ([_]Deviation{ a, b }) |d| {
            max_abs.observe(d.max_abs);
            rel_rms.observe(d.rel_rms);
        }
        return .{ .max_abs = max_abs.shown(), .rel_rms = rel_rms.shown() };
    }
    fn within(self: Deviation, bound: Deviation) bool {
        return self.max_abs <= bound.max_abs and self.rel_rms <= bound.rel_rms;
    }
};

/// Bounds per family: about three times the worst of three seeds, every
/// encoding (docs/models/README.md § Tiny models has the measurements). The
/// stepped row is the schedule: F32 activations on both sides, so what is
/// left is rounding. The chunked row adds the half-operand tiles', and the
/// F16 and Q8_0 rows their caches'.
const Bounds = struct {
    step: Deviation,
    chunk: Deviation,
    half: Deviation,
    q8: Deviation,
    fp8: Deviation,
    /// The chunked prefill runs on the generic F32 tiles: where the router's
    /// top-k turns the half tiles' rounding into swaps the size of a
    /// corruption, the row then holds the chunk schedule alone.
    generic_chunk: bool = false,
    /// The plan refuses a Q8_0 cache (`UnsupportedConfiguration`), which
    /// the row then checks in place of `q8`.
    q8_refused: bool = false,
};

const gemma_bounds: Bounds = .{
    .step = .{ .max_abs = 1.5e-4, .rel_rms = 3e-5 },
    .chunk = .{ .max_abs = 2e-2, .rel_rms = 6e-3 },
    .half = .{ .max_abs = 3e-2, .rel_rms = 6e-3 },
    .q8 = .{ .max_abs = 1.5e-1, .rel_rms = 5e-2 },
    .fp8 = .{ .max_abs = 3e-2, .rel_rms = 6e-3 },
};

/// The stepped plan is the schedule's rounding, and so is the chunked one
/// on the generic tiles; the caches are held to a reference rounded the
/// same way (a Q8_0 chunk's through its F16 expansion too), and the
/// rounding still crosses a code or the router's top-k boundary on some
/// seeds, so they bound one swap.
const inkling_bounds: Bounds = .{
    .step = .{ .max_abs = 3e-5, .rel_rms = 7e-6 },
    .chunk = .{ .max_abs = 3e-5, .rel_rms = 7e-6 },
    .generic_chunk = true,
    .half = .{ .max_abs = 2e0, .rel_rms = 5e-1 },
    .q8 = .{ .max_abs = 2e0, .rel_rms = 5e-1 },
    .fp8 = .{ .max_abs = 3e0, .rel_rms = 8e-1 },
};

/// Qwen4's prompt passes its 4-block budget (16 rows here), so the steps
/// select blocks and the chunks attend under block masks. No seed measured
/// swapped an expert. The Q8_0 cache is not offered.
const qwen4_bounds: Bounds = .{
    .step = .{ .max_abs = 6e-5, .rel_rms = 3e-5 },
    .chunk = .{ .max_abs = 5e-2, .rel_rms = 3e-2 },
    .half = .{ .max_abs = 4e-2, .rel_rms = 2e-2 },
    .q8 = .{},
    .fp8 = .{ .max_abs = 4e-2, .rel_rms = 2e-2 },
    .q8_refused = true,
};

fn boundsOf(variant: *const tiny.Variant) *const Bounds {
    if (std.mem.eql(u8, variant.name, "qwen4")) return &qwen4_bounds;
    if (std.mem.eql(u8, variant.name, "inkling2")) return &inkling_bounds;
    return &gemma_bounds;
}

/// The reference's logits at every prompt position, row after row.
const Reference = struct {
    tokens: []u32,
    rows: []f32,
    vocabulary: usize,

    /// `rounding` other than F32 rounds the cache rows as a lossy cache
    /// does, in a family whose runtime can (`cache_rounding`); null when
    /// it cannot. `half_reads` adds the F16 expansion a chunk's attention
    /// reads a Q8_0 cache through.
    fn init(gpa: Allocator, io: std.Io, path: []const u8, rounding: Precision, half_reads: bool) !?Reference {
        var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
        defer engine.deinit();
        if (rounding != .f32) switch (engine.model.exec) {
            inline else => |*e| {
                if (!@hasField(@TypeOf(e.cpu), "cache_rounding")) return null;
                e.cpu.cache_rounding = rounding;
                if (@hasField(@TypeOf(e.cpu), "cache_half_reads")) e.cpu.cache_half_reads = half_reads else if (half_reads) return null;
            },
        };
        const tokens = try promptTokens(gpa, &engine);
        errdefer gpa.free(tokens);
        const vocabulary = engine.vocab.tokens.len;
        const rows = try gpa.alloc(f32, tokens.len * vocabulary);
        errdefer gpa.free(rows);
        for (tokens, 0..) |token, i| try engine.model.step(token, rows[i * vocabulary ..][0..vocabulary], null, null, null, null);
        try expectFinite(rows);
        return .{ .tokens = tokens, .rows = rows, .vocabulary = vocabulary };
    }
    fn deinit(self: Reference, gpa: Allocator) void {
        gpa.free(self.tokens);
        gpa.free(self.rows);
    }
    fn row(self: Reference, index: usize) []const f32 {
        return self.rows[index * self.vocabulary ..][0..self.vocabulary];
    }
};

/// Counts a prefill's progress reports. Everything that shares the GPU with a
/// generation runs on them, so every family's every prefill path must report.
const Beats = struct {
    reached: usize = 0,

    fn observer(self: *Beats) inference.observer.Observer {
        return .{ .context = self, .progress = progress };
    }

    fn progress(context: *anyopaque, p: inference.observer.Progress) anyerror!void {
        const self: *Beats = @ptrCast(@alignCast(context));
        self.reached = p.position;
    }

    fn expectReached(self: *const Beats, tokens: usize) !void {
        if (self.reached != tokens) return error.PrefillUnreported;
    }
};

const Run = struct { stepped: Deviation = .{}, chunked: Deviation = .{}, greedy_agrees: bool = true };

/// Where a generic-tile chunked run splits its prompt: 10 rows from 0, then
/// 5 (the verify attention) and 17 (the materialized one) whose windows
/// start past position 0.
const split_ends = [_]usize{ 10, 15, 32 };

/// The prompt on Metal, stepped and then chunked, against the reference. A
/// GPU argmax that disagrees with the reference's fails the row.
fn metalRun(gpa: Allocator, io: std.Io, path: []const u8, reference: Reference, chunk_reference: ?Reference, kv: Precision, generic_chunk: bool) !Run {
    var engine = try Engine.open(gpa, io, path, .metal, capacity, kv, null, .none);
    defer engine.deinit();
    const logits = try gpa.alloc(f32, reference.vocabulary);
    defer gpa.free(logits);
    var run: Run = .{};
    for (reference.tokens, 0..) |token, i| {
        var greedy: u32 = undefined;
        try engine.model.step(token, logits, &greedy, null, null, null);
        try expectFinite(logits);
        run.stepped = run.stepped.merge(.of(logits, reference.row(i)));
        run.greedy_agrees = run.greedy_agrees and greedy == std.mem.indexOfMax(f32, reference.row(i));
    }
    engine.model.reset();
    const gpu = engine.model.gpu().?;
    gpu.generic_only = generic_chunk;
    defer gpu.generic_only = false;
    var beats: Beats = .{};
    if (generic_chunk) {
        if (reference.tokens.len <= split_ends[split_ends.len - 1]) return error.PromptTooShort;
        var start: usize = 0;
        for (split_ends ++ [_]usize{reference.tokens.len}) |end| {
            try engine.model.prefill(reference.tokens[start..end], if (end == reference.tokens.len) logits else null, null, null, null, null, beats.observer());
            start = end;
        }
    } else try engine.model.prefill(reference.tokens, logits, null, null, null, null, beats.observer());
    try expectFinite(logits);
    run.chunked = .of(logits, (chunk_reference orelse reference).row(reference.tokens.len - 1));
    // Each call reports its own rows.
    try beats.expectReached(if (generic_chunk) reference.tokens.len - split_ends[split_ends.len - 1] else reference.tokens.len);
    engine.model.reset();
    beats = .{};
    engine.model.prefillVision(reference.tokens, &.{}, &.{}, logits, null, null, null, beats.observer()) catch |err| switch (err) {
        error.VisionUnsupported => return run,
        else => return err,
    };
    try beats.expectReached(reference.tokens.len);
    return run;
}

/// Qwen4's image rows on Metal against the CPU reference: the prompt of
/// `ImagePrompt` stepped out on the CPU, then on Metal as one chunk, in
/// chunks that split the span, and with its last rows stepped; then a text
/// prompt in the same session after a reset, whose rotary rows the span
/// had overwritten.
fn imageRun(gpa: Allocator, io: std.Io, path: []const u8) !Deviation {
    const family = inference.models.qwen4;
    const image: ImagePrompt = try .init(gpa);
    defer image.deinit(gpa);
    const vocabulary = family.vocabulary;
    const rows = try gpa.alloc(f32, 3 * vocabulary);
    defer gpa.free(rows);
    const want_image, const want_text, const got = .{ rows[0..vocabulary], rows[vocabulary..][0..vocabulary], rows[2 * vocabulary ..] };
    {
        var cpu = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
        defer cpu.deinit();
        try cpu.model.prefillVision(&image.tokens, &ImagePrompt.spans, image.features, want_image, null, null, null, null);
        cpu.model.reset();
        for (image.tokens, 0..) |token, i| try cpu.model.step(token, if (i + 1 == image.tokens.len) want_text else null, null, null, null, null);
    }
    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();
    backend.generic_only = true;
    var worst: Deviation = .{};
    for ([_]usize{ capacity, 10 }) |chunk| {
        var plan = try inference.models.qwen4_metal.Plan.init(gpa, &backend, mapped.view(), binding, capacity, chunk, .f32, false, false);
        defer plan.deinit();
        try plan.prefillVision(&image.tokens, &ImagePrompt.spans, image.features, got, null, null, null, null);
        worst = worst.merge(.of(got, want_image));
        plan.reset();
        const stepped = 5;
        const cut = image.tokens.len - stepped;
        try plan.prefillVision(image.tokens[0..cut], &ImagePrompt.spans, image.features, null, null, null, null, null);
        for (image.tokens[cut..]) |token| try plan.step(token, got, null, null, null, null);
        worst = worst.merge(.of(got, want_image));
        plan.reset();
        try plan.prefill(&image.tokens, got, null, null, null, null, null);
        worst = worst.merge(.of(got, want_text));
    }
    return worst;
}

/// Qwen4's batched greedy verify on Metal: a batch after a stepped prefix
/// must choose what the CPU's steps choose at every row, report its routing,
/// and leave the session where those steps leave it (the next step's
/// logits).
fn verifyRun(gpa: Allocator, io: std.Io, path: []const u8) !Deviation {
    const family = inference.models.qwen4;
    const prefix = 6;
    const batch = 4;
    var tokens: [prefix + batch + 1]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast((i * 37 + 11) % family.vocabulary);
    const rows = try gpa.alloc(f32, 2 * family.vocabulary);
    defer gpa.free(rows);
    const want, const got = .{ rows[0..family.vocabulary], rows[family.vocabulary..] };
    var choices: [batch]u32 = undefined;
    {
        var cpu = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
        defer cpu.deinit();
        for (tokens, 0..) |token, i| {
            try cpu.model.step(token, want, null, null, null, null);
            if (i >= prefix and i < prefix + batch) choices[i - prefix] = @intCast(std.mem.findMax(f32, want));
        }
    }
    var metal = try Engine.open(gpa, io, path, .metal, capacity, .f32, null, .none);
    defer metal.deinit();
    if (!metal.model.verifiesAlone()) return error.UnsupportedVerify;
    metal.model.gpu().?.generic_only = true;
    for (tokens[0..prefix]) |token| try metal.model.step(token, null, null, null, null, null);
    var routed: usize = 0;
    const Tap = struct {
        fn experts(context: *anyopaque, routing: inference.observer.Routing) !void {
            const total: *usize = @ptrCast(@alignCast(context));
            if (routing.batch != .verify or routing.layer * batch * routing.k != total.*) return error.RoutingMismatch;
            total.* += routing.indices.len;
        }
    };
    var chosen: [batch]u32 = undefined;
    try metal.model.verifyGreedy(tokens[prefix..][0..batch], &chosen, null, .{ .context = &routed, .experts = Tap.experts });
    if (!std.mem.eql(u32, &chosen, &choices)) return error.GreedyMismatch;
    if (routed != family.layers * batch * family.experts_used) return error.RoutingMismatch;
    try metal.model.step(tokens[prefix + batch], got, null, null, null, null);
    return .of(got, want);
}

/// Qwen4's speculative rounds on Metal against the CPU's serial commits: the
/// taped batches, their replay, and the block's batched commits.
fn draftDeviation(gpa: Allocator, io: std.Io, path: []const u8) !Deviation {
    var greedy: [draft_rows]u32 = undefined;
    const last = try gpa.alloc(f32, DraftRun.family.vocabulary);
    defer gpa.free(last);
    try draftGreedy(gpa, io, path, &greedy, last);
    const serial = try draftRun(gpa, io, path, .cpu, null, true);
    defer serial.deinit(gpa);
    const rounds = try draftRun(gpa, io, path, .metal, &greedy, false);
    defer rounds.deinit(gpa);
    if (!std.mem.eql(u32, &serial.proposals, &rounds.proposals)) return error.ProposalMismatch;
    return Deviation.of(rounds.logits, serial.logits).merge(.of(rounds.block, serial.block));
}

/// Qwen4's prediction block on Metal after a reset: a proposal at position 0
/// leaves its first row's seed, and the reset zeroes the row it stands for,
/// so the prompt's commit, starting at that token and position, must write
/// the row again. The block's logits past the prompt must be a fresh plan's.
fn resetDraftRun(gpa: Allocator, io: std.Io, path: []const u8) !Deviation {
    const family = inference.models.qwen4;
    const n = family.residual;
    const vocabulary = family.vocabulary;
    const length = 6;
    var tokens: [length]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = DraftRun.tokenAt(i);
    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();
    backend.generic_only = true;
    const h_rows = try gpa.alloc(f32, length * n);
    defer gpa.free(h_rows);
    const rows = try gpa.alloc(f32, 2 * vocabulary);
    defer gpa.free(rows);
    const fresh, const reset = .{ rows[0..vocabulary], rows[vocabulary..] };
    for ([_]bool{ false, true }, [_][]f32{ fresh, reset }) |proposed, out| {
        var plan = try inference.models.qwen4_metal.Plan.init(gpa, &backend, mapped.view(), binding, capacity, capacity, .f32, true, true);
        defer plan.deinit();
        if (proposed) {
            var proposals: [DraftRun.proposed]u32 = undefined;
            if (try plan.propose(tokens[0], &proposals, .{}) != proposals.len) return error.ShortProposal;
            plan.reset();
        }
        try plan.prefill(&tokens, null, null, null, null, h_rows, null);
        try plan.commit(&tokens, h_rows);
        try plan.draftForwardHost(plan.drafter().?.carried(), DraftRun.tokenAt(length), length, null, null, out);
        try expectFinite(out);
    }
    return .of(reset, fresh);
}

/// Qwen4's MFlashKV paged KV (`mode = .memory`, `override_slots = 8` on tiny's
/// `budget = 4`, forcing real LRU evictions, misses, L-3 blended prefetch with
/// adaptive bonus, `MemoryStore` fetches, and L in-VRAM reselection):
/// - Metal paged stepped matches CPU paged stepped across F32/F16/FP8;
/// - Metal paged multi-chunk prefill (with mid-block tail promotion and
///   pool-bounded sub-batches) matches unpaged CPU exact rounded prefill.
fn pagedRun(gpa: Allocator, io: std.Io, path: []const u8, kv: Precision, mode: inference.kv_paging.Config.Mode, cache_dir: ?[]const u8) !Run {
    const family = inference.models.qwen4;
    const vocabulary = family.vocabulary;
    const length = 44; // 11 complete blocks > override_slots (8) > budget (4)
    var tokens: [length]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast((i * 53 + 7) % vocabulary);
    const kv_paging: inference.kv_paging.Config = .{ .mode = mode, .read_target = 2 };
    const override_slots: usize = 8;

    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();
    backend.generic_only = true;

    const cpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(cpu_logits);
    const gpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(gpu_logits);
    const exact_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(exact_logits);

    var cpu_rt = try inference.models.qwen4_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, kv, false, false, kv_paging, override_slots, cache_dir);
    defer cpu_rt.deinit();
    var gpu_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 24, kv, false, false, kv_paging, override_slots, cache_dir);
    defer gpu_plan.deinit();

    var run: Run = .{};
    for (tokens) |token| {
        var greedy: u32 = undefined;
        try cpu_rt.step(token, cpu_logits, null);
        try gpu_plan.step(token, gpu_logits, &greedy, null, null, null);
        try expectFinite(cpu_logits);
        try expectFinite(gpu_logits);
        run.stepped = run.stepped.merge(.of(gpu_logits, cpu_logits));
        run.greedy_agrees = run.greedy_agrees and greedy == std.mem.indexOfMax(f32, cpu_logits);
    }
    const cpu_stats = cpu_rt.pagedStats() orelse return error.MissingPagedStats;
    const gpu_stats = gpu_plan.pagedStats() orelse return error.MissingPagedStats;
    if (cpu_stats.evictions == 0 or gpu_stats.evictions == 0 or gpu_stats.misses == 0 or gpu_stats.hits == 0 or gpu_stats.decode_steps != cpu_stats.decode_steps) {
        std.debug.print("paged tiny stats ({s}): cpu(steps={d}, hits={d}, misses={d}, evict={d}) gpu(steps={d}, hits={d}, misses={d}, evict={d})\n", .{
            @tagName(kv),           cpu_stats.decode_steps, cpu_stats.hits,   cpu_stats.misses,    cpu_stats.evictions,
            gpu_stats.decode_steps, gpu_stats.hits,         gpu_stats.misses, gpu_stats.evictions,
        });
        return error.PagedStatsMismatch;
    }

    // Exact paged prefill in two uneven mid-block chunks (chunk=24 -> second
    // call has 25 > 24 tokens starting mid-block at position 19, exercising
    // multi-turn layer-grouped prefill) vs. unpaged CPU rounded oracle.
    var exact_rt = try inference.models.qwen4_runtime.Runtime.init(gpa, io, mapped.view(), binding, capacity, false, false);
    defer exact_rt.deinit();
    exact_rt.cache_rounding = kv;
    try exact_rt.prefill(&tokens, exact_logits, null, null);

    gpu_plan.reset();
    try gpu_plan.prefill(tokens[0..19], null, null, null, null, null, null);
    try gpu_plan.prefill(tokens[19..], gpu_logits, null, null, null, null, null);
    try expectFinite(gpu_logits);
    run.chunked = .of(gpu_logits, exact_logits);

    // Verify layer-grouped single-call multi-chunk prefill (44 tokens, chunk=12)
    // matches standard chunked prefill (`layer_grouped_prefill = false`) and
    // transitions cleanly into paged decode steps.
    if (mode == .ssd) {
        const std_cfg: inference.kv_paging.Config = .{ .mode = .ssd, .read_target = 2, .layer_grouped_prefill = false };
        const grp_cfg: inference.kv_paging.Config = .{ .mode = .ssd, .read_target = 2, .layer_grouped_prefill = true };
        var std_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, std_cfg, override_slots, cache_dir);
        defer std_plan.deinit();
        var grp_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, grp_cfg, override_slots, cache_dir);
        defer grp_plan.deinit();
        const std_logits = try gpa.alloc(f32, vocabulary);
        defer gpa.free(std_logits);
        const grp_logits = try gpa.alloc(f32, vocabulary);
        defer gpa.free(grp_logits);
        try std_plan.prefill(&tokens, std_logits, null, null, null, null, null);
        try grp_plan.prefill(&tokens, grp_logits, null, null, null, null, null);
        try expectFinite(std_logits);
        try expectFinite(grp_logits);
        const grp_prefill_diff = Deviation.of(grp_logits, std_logits);
        run.chunked = run.chunked.merge(grp_prefill_diff);
        // Verify 4 decode steps after layer-grouped prefill run cleanly with
        // seeded LRU pools (with evictions active) and zero non-finite logits;
        // also check exact post-prefill decode parity when all 11 blocks fit.
        for (0..4) |s| {
            const tok: u32 = @intCast((s * 17 + 3) % vocabulary);
            var grp_g: u32 = undefined;
            try grp_plan.step(tok, grp_logits, &grp_g, null, null, null);
            try expectFinite(grp_logits);
        }
        var std_full = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, std_cfg, 16, cache_dir);
        defer std_full.deinit();
        var grp_full = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, grp_cfg, 16, cache_dir);
        defer grp_full.deinit();
        try std_full.prefill(&tokens, std_logits, null, null, null, null, null);
        try grp_full.prefill(&tokens, grp_logits, null, null, null, null, null);
        run.chunked = run.chunked.merge(.of(grp_logits, std_logits));
        for (0..4) |s| {
            const tok: u32 = @intCast((s * 17 + 3) % vocabulary);
            var std_g: u32 = undefined;
            var grp_g: u32 = undefined;
            try std_full.step(tok, std_logits, &std_g, null, null, null);
            try grp_full.step(tok, grp_logits, &grp_g, null, null, null);
            try expectFinite(std_logits);
            try expectFinite(grp_logits);
            run.chunked = run.chunked.merge(.of(grp_logits, std_logits));
            run.greedy_agrees = run.greedy_agrees and (grp_g == std_g);
        }
    }
    return run;
}

/// Qwen4's optional `kv_paging.index_overlay` safetensors loader on CPU and
/// Metal: mounts distinct BF16 `indexer.q_proj` weights over both tiny QSA
/// layers, verifies Metal paged stepped matches CPU paged stepped with
/// identical overlay digests, and confirms the overlay shifts logits relative
/// to the unoverlaid paged run.
fn pagedOverlayRun(gpa: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, path: []const u8) !struct { parity: Run, moved: Deviation } {
    const family = inference.models.qwen4;
    const ovl_mod = inference.families.qwen4.paged.index_overlay;
    const vocabulary = family.vocabulary;
    const length = 44;
    var tokens: [length]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast((i * 53 + 7) % vocabulary);
    const override_slots: usize = 8;

    // Synthesize distinct BF16 weights for every QSA layer (`L = 3, 7`).
    var prng = std.Random.DefaultPrng.init(0x0b1a_5e3d);
    const random = prng.random();
    const shape = [_]u64{ ovl_mod.query_rows, ovl_mod.query_cols };
    const tensor_bytes = ovl_mod.query_rows * ovl_mod.query_cols * 2;
    var payloads: [ovl_mod.paged_layers][]u8 = undefined;
    var alloc_count: usize = 0;
    defer for (payloads[0..alloc_count]) |buf| gpa.free(buf);
    var names: [ovl_mod.paged_layers][64]u8 = undefined;
    var entries: [ovl_mod.paged_layers]ovl_mod.TestEntry = undefined;
    for (0..ovl_mod.paged_layers) |g| {
        const buf = try gpa.alloc(u8, tensor_bytes);
        payloads[g] = buf;
        alloc_count += 1;
        var i: usize = 0;
        while (i < tensor_bytes) : (i += 2) {
            const val: f32 = random.floatNorm(f32) * 0.5;
            const bits: u32 = @bitCast(val);
            std.mem.writeInt(u16, buf[i..][0..2], @truncate(bits >> 16), .little);
        }
        entries[g] = .{
            .name = std.fmt.bufPrint(&names[g], "model.layers.{d}.self_attn.indexer.q_proj.weight", .{g * 4 + 3}) catch unreachable,
            .dtype = "BF16",
            .shape = &shape,
            .bytes = buf,
        };
    }
    const img = try ovl_mod.buildTestImage(gpa, &entries);
    defer gpa.free(img);
    const overlay_path = try writeFile(gpa, io, dir, prefix, "qwen4-index.safetensors", img);
    defer gpa.free(overlay_path);

    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();

    const base_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(base_logits);
    const cpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(cpu_logits);
    const gpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(gpu_logits);

    const base_cfg: inference.kv_paging.Config = .{ .mode = .memory, .read_target = 2 };
    const ovl_cfg: inference.kv_paging.Config = .{ .mode = .memory, .read_target = 2, .index_overlay = overlay_path };

    var base_rt = try inference.models.qwen4_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .f32, false, false, base_cfg, override_slots, null);
    defer base_rt.deinit();
    var cpu_rt = try inference.models.qwen4_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, .f32, false, false, ovl_cfg, override_slots, null);
    defer cpu_rt.deinit();
    var gpu_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 24, .f32, false, false, ovl_cfg, override_slots, null);
    defer gpu_plan.deinit();

    const cpu_digest = cpu_rt.indexOverlayDigest() orelse return error.MissingOverlayDigest;
    const gpu_digest = gpu_plan.indexOverlayDigest() orelse return error.MissingOverlayDigest;
    if (!std.mem.eql(u8, &cpu_digest, &gpu_digest) or base_rt.indexOverlayDigest() != null) return error.OverlayDigestMismatch;

    var parity: Run = .{};
    var moved: Deviation = .{};
    for (tokens) |token| {
        var greedy: u32 = undefined;
        try base_rt.step(token, base_logits, null);
        try cpu_rt.step(token, cpu_logits, null);
        try gpu_plan.step(token, gpu_logits, &greedy, null, null, null);
        try expectFinite(cpu_logits);
        try expectFinite(gpu_logits);
        parity.stepped = parity.stepped.merge(.of(gpu_logits, cpu_logits));
        parity.greedy_agrees = parity.greedy_agrees and greedy == std.mem.indexOfMax(f32, cpu_logits);
        moved = moved.merge(.of(cpu_logits, base_logits));
    }
    // Exercise multi-row prefill `sparseIndex` with the aligned overlay buffer too.
    gpu_plan.reset();
    try gpu_plan.prefill(tokens[0..19], null, null, null, null, null, null);
    try gpu_plan.prefill(tokens[19..], gpu_logits, null, null, null, null, null);
    try expectFinite(gpu_logits);
    return .{ .parity = parity, .moved = moved };
}

/// Qwen4's embedded MTP drafter (block 40) with `kv_paging.mode = .ssd` on
/// Metal: verifies layer-grouped prompt commit (`prefillCommitDraft`), single-CB
/// overlapped `verifyGreedy`, and `replayRows` rollback across block boundaries
/// against an unpaged FP8-rounded CPU serial reference, plus active LRU eviction
/// with zero cache-dir leaks.
fn pagedDraftRun(gpa: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, path: []const u8) !Deviation {
    const family = inference.models.qwen4;
    const n = family.residual;
    const vocabulary = family.vocabulary;
    const prompt_len = 25; // > chunk (12) -> exercises layer-grouped `prefillCommitDraft`
    const total_cap = 64;

    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();
    backend.generic_only = true;

    const ssd_dir = try std.fs.path.join(gpa, &.{ prefix, "kv-ssd-draft" });
    defer gpa.free(ssd_dir);
    const ssd_cfg: inference.kv_paging.Config = .{ .mode = .ssd, .read_target = 2, .layer_grouped_prefill = true };

    // 1. Exact parity check (`override_slots = 16` so all blocks fit): compare
    // Metal SSD-paged speculative rounds against CPU FP8-rounded serial commits.
    var cpu_rt = try inference.models.qwen4_runtime.Runtime.init(gpa, io, mapped.view(), binding, total_cap, true, true);
    defer cpu_rt.deinit();
    cpu_rt.cache_rounding = .fp8_e4m3;

    var gpu_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, total_cap, 12, .fp8_e4m3, true, true, ssd_cfg, 16, ssd_dir);
    defer gpu_plan.deinit();

    var prefix_tokens: [prompt_len]u32 = undefined;
    for (&prefix_tokens, 0..) |*t, i| t.* = DraftRun.tokenAt(i);
    const h_scratch = try gpa.alloc(f32, 12 * n);
    defer gpa.free(h_scratch);
    const cpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(cpu_logits);
    const gpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(gpu_logits);
    const cpu_block = try gpa.alloc(f32, vocabulary);
    defer gpa.free(cpu_block);
    const gpu_block = try gpa.alloc(f32, vocabulary);
    defer gpa.free(gpu_block);

    for (prefix_tokens, 0..) |tok, i| {
        try cpu_rt.prefill(&.{tok}, if (i + 1 == prefix_tokens.len) cpu_logits else null, h_scratch[0..n], null);
        try cpu_rt.commit(&.{tok}, h_scratch[0..n]);
    }
    if (!gpu_plan.canCommitPromptGrouped(prefix_tokens.len, null)) return error.ExpectedGroupedCommit;
    try gpu_plan.prefillCommitDraft(&prefix_tokens, gpu_logits, h_scratch, null);
    try expectFinite(gpu_logits);
    var worst = Deviation.of(gpu_logits, cpu_logits);

    var at: usize = prefix_tokens.len;
    var batch_tokens: [8]u32 = undefined;
    for (DraftRun.rounds) |round| {
        const kept, const count = round;
        var cpu_prop: [DraftRun.proposed]u32 = undefined;
        var gpu_prop: [DraftRun.proposed]u32 = undefined;
        if (try cpu_rt.propose(DraftRun.tokenAt(at), &cpu_prop, .{}) != DraftRun.proposed) return error.ShortProposal;
        if (try gpu_plan.propose(DraftRun.tokenAt(at), &gpu_prop, .{}) != DraftRun.proposed) return error.ShortProposal;
        if (!std.mem.eql(u32, &cpu_prop, &gpu_prop)) return error.ProposalMismatch;

        for (batch_tokens[0..count], 0..) |*t, i| t.* = if (i < kept) DraftRun.tokenAt(at + i) else @intCast((i * 31 + 5) % vocabulary);
        for (batch_tokens[0..kept]) |tok| {
            try cpu_rt.prefill(&.{tok}, null, h_scratch[0..n], null);
            try cpu_rt.commit(&.{tok}, h_scratch[0..n]);
        }
        var choices: [8]u32 = undefined;
        try gpu_plan.state.checkpointPositionOnly();
        try gpu_plan.verifyGreedy(batch_tokens[0..count], choices[0..count], h_scratch[0 .. count * n], null);
        try gpu_plan.replayRows(kept);
        try gpu_plan.commit(batch_tokens[0..kept], h_scratch[0 .. kept * n]);
        at += kept;
        if (gpu_plan.state.position != at) return error.PositionMismatch;
    }
    const next = DraftRun.tokenAt(at);
    try cpu_rt.draftForward(cpu_rt.draft_pending_h, next, at, cpu_block);
    try gpu_plan.draftForwardHost(gpu_plan.drafter().?.carried(), next, at, null, null, gpu_block);
    try cpu_rt.step(next, cpu_logits, null);
    try gpu_plan.step(next, gpu_logits, null, null, null, null);
    try expectFinite(gpu_logits);
    try expectFinite(gpu_block);
    worst = worst.merge(.of(gpu_logits, cpu_logits)).merge(.of(gpu_block, cpu_block));

    // 2. Evicting SSD-paged speculative stress (`override_slots = 8` < 11 blocks):
    // verifies active LRU evictions + cold SsdStore reads during verify batches
    // and zero leaked files in `kv-ssd-draft`.
    {
        var evict_plan = try inference.models.qwen4_metal.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, total_cap, 12, .fp8_e4m3, true, true, ssd_cfg, 8, ssd_dir);
        defer evict_plan.deinit();
        try evict_plan.prefillCommitDraft(&prefix_tokens, gpu_logits, h_scratch, null);
        var evict_at: usize = prefix_tokens.len;
        for (DraftRun.rounds) |round| {
            const kept, const count = round;
            var prop: [DraftRun.proposed]u32 = undefined;
            if (try evict_plan.propose(DraftRun.tokenAt(evict_at), &prop, .{}) != DraftRun.proposed) return error.ShortProposal;
            for (batch_tokens[0..count], 0..) |*t, i| t.* = if (i < kept) DraftRun.tokenAt(evict_at + i) else @intCast((i * 31 + 5) % vocabulary);
            var choices: [8]u32 = undefined;
            try evict_plan.state.checkpointPositionOnly();
            try evict_plan.verifyGreedy(batch_tokens[0..count], choices[0..count], h_scratch[0 .. count * n], null);
            try evict_plan.replayRows(kept);
            try evict_plan.commit(batch_tokens[0..kept], h_scratch[0 .. kept * n]);
            evict_at += kept;
        }
        try evict_plan.step(DraftRun.tokenAt(evict_at), gpu_logits, null, null, null, null);
        try expectFinite(gpu_logits);
        const st = evict_plan.pagedStats() orelse return error.MissingPagedStats;
        if (st.evictions == 0 or st.decode_steps == 0 or st.hits == 0) return error.PagedStatsMismatch;
    }
    var d = try dir.openDir(io, "kv-ssd-draft", .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    if ((try it.next(io)) != null) return error.LeakedCacheFile;
    return worst;
}

/// Inkling 2's isolated paged KV (`mode = .memory` and `.ssd`, `override_slots = 12`
/// on tiny's `budget = 8` / `block_tokens = 4`, forcing active LRU evictions,
/// L-3 early query + sink prefetch, `Store` fetches, and layer-L resident
/// reselection):
/// - Metal paged stepped matches CPU paged stepped across F32/F16/FP8;
/// - Below-budget multi-chunk prefill matches unpaged CPU rounded oracle;
/// - Under `mode = .ssd`, layer-grouped prefill matches chunked prefill,
///   transitions cleanly into decode, and taped `verifyGreedy` + `replayRows`
///   rollback matches CPU paged serial across block boundaries with zero leaks.
fn inkling2PagedRun(gpa: Allocator, io: std.Io, path: []const u8, kv: Precision, mode: inference.kv_paging.Config.Mode, cache_dir: ?[]const u8) !Run {
    const family = inference.models.inkling2;
    const vocabulary = family.vocabulary;
    const length = 60; // 15 complete blocks > override_slots (12) > budget (8)
    var tokens: [length]u32 = undefined;
    for (&tokens, 0..) |*token, i| token.* = @intCast((i * 53 + 7) % vocabulary);
    const kv_paging: inference.kv_paging.Config = .{ .mode = mode, .read_target = 2 };
    const override_slots: usize = 12;

    var mapped = try inference.weights.Mapped.open(gpa, io, path);
    defer mapped.deinit(io);
    const binding = try family.bind(gpa, &mapped.document);
    var diagnostic: [8192]u8 = @splat(0);
    var backend = try inference.metal.Backend.init(gpa, &diagnostic);
    defer backend.deinit();
    backend.generic_only = true;

    const cpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(cpu_logits);
    const gpu_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(gpu_logits);
    const exact_logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(exact_logits);

    var cpu_rt = try inference.models.inkling2_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, kv, false, false, kv_paging, override_slots, cache_dir);
    defer cpu_rt.deinit();
    var gpu_plan = try family.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 16, kv, false, false, kv_paging, override_slots, cache_dir);
    defer gpu_plan.deinit();

    var run: Run = .{};
    for (tokens) |token| {
        var greedy: u32 = undefined;
        try cpu_rt.step(token, cpu_logits, null);
        try gpu_plan.step(token, gpu_logits, &greedy, null, null, null);
        try expectFinite(cpu_logits);
        try expectFinite(gpu_logits);
        run.stepped = run.stepped.merge(.of(gpu_logits, cpu_logits));
        run.greedy_agrees = run.greedy_agrees and greedy == std.mem.indexOfMax(f32, cpu_logits);
    }
    const cpu_stats = cpu_rt.pagedStats() orelse return error.MissingPagedStats;
    const gpu_stats = gpu_plan.pagedStats() orelse return error.MissingPagedStats;
    if (cpu_stats.evictions == 0 or gpu_stats.evictions == 0 or gpu_stats.misses == 0 or gpu_stats.hits == 0 or gpu_stats.decode_steps != cpu_stats.decode_steps) {
        return error.PagedStatsMismatch;
    }

    // Below-budget uneven mid-block prefill (`31` tokens <= `budget * block_tokens = 32`)
    // must match the unpaged CPU rounded oracle.
    var exact_rt = try inference.models.inkling2_runtime.Runtime.init(gpa, io, mapped.view(), binding, capacity, false, false);
    defer exact_rt.deinit();
    exact_rt.cache_rounding = kv;
    try exact_rt.prefill(tokens[0..31], exact_logits, null, null);

    gpu_plan.reset();
    try gpu_plan.prefill(tokens[0..19], null, null, null, null, null, null);
    try gpu_plan.prefill(tokens[19..31], gpu_logits, null, null, null, null, null);
    try expectFinite(gpu_logits);
    run.chunked = .of(gpu_logits, exact_logits);

    if (mode == .ssd) {
        // Layer-grouped prefill (60 tokens, chunk=12 across all 4 tiny groups)
        // vs chunked prefill (`layer_grouped_prefill = false`), plus post-prefill decode.
        const std_cfg: inference.kv_paging.Config = .{ .mode = .ssd, .read_target = 2, .layer_grouped_prefill = false };
        const grp_cfg: inference.kv_paging.Config = .{ .mode = .ssd, .read_target = 2, .layer_grouped_prefill = true };
        var std_plan = try family.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, std_cfg, 16, cache_dir);
        defer std_plan.deinit();
        var grp_plan = try family.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, false, false, grp_cfg, 16, cache_dir);
        defer grp_plan.deinit();
        const std_logits = try gpa.alloc(f32, vocabulary);
        defer gpa.free(std_logits);
        const grp_logits = try gpa.alloc(f32, vocabulary);
        defer gpa.free(grp_logits);

        try std_plan.prefill(&tokens, std_logits, null, null, null, null, null);
        try grp_plan.prefill(&tokens, grp_logits, null, null, null, null, null);
        try expectFinite(std_logits);
        try expectFinite(grp_logits);
        run.chunked = run.chunked.merge(.of(grp_logits, std_logits));

        for (0..4) |s| {
            const tok: u32 = @intCast((s * 17 + 3) % vocabulary);
            var std_g: u32 = undefined;
            var grp_g: u32 = undefined;
            try std_plan.step(tok, std_logits, &std_g, null, null, null);
            try grp_plan.step(tok, grp_logits, &grp_g, null, null, null);
            try expectFinite(std_logits);
            try expectFinite(grp_logits);
            run.chunked = run.chunked.merge(.of(grp_logits, std_logits));
            run.greedy_agrees = run.greedy_agrees and (grp_g == std_g);
        }

        // Taped verify + `replayRows` rollback across block boundaries (`draft = true`,
        // `override_slots = 16` exact parity vs CPU paged serial, plus evicting `override_slots = 12`).
        var v_cpu = try inference.models.inkling2_runtime.Runtime.initPaged(gpa, io, mapped.view(), binding, capacity, kv, true, true, grp_cfg, 16, cache_dir);
        defer v_cpu.deinit();
        var v_gpu = try family.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, true, true, grp_cfg, 16, cache_dir);
        defer v_gpu.deinit();
        try v_cpu.prefill(tokens[0..35], null, null, null);
        try v_gpu.prefill(tokens[0..35], null, null, null, null, null, null);

        const rounds = [_][2]usize{ .{ 2, 5 }, .{ 3, 6 }, .{ 1, 4 } };
        var at: usize = 35;
        var batch: [8]u32 = undefined;
        var choices: [8]u32 = undefined;
        for (rounds) |round| {
            const kept, const count = round;
            for (batch[0..count], 0..) |*t, i| t.* = if (i < kept) tokens[at + i] else @intCast((i * 31 + 5) % vocabulary);
            for (batch[0..kept]) |tok| try v_cpu.step(tok, null, null);
            try v_gpu.state.checkpointPositionOnly();
            try v_gpu.verifyGreedy(batch[0..count], choices[0..count], null, null);
            try v_gpu.replayRows(kept);
            at += kept;
            if (v_gpu.state.position != at) return error.PositionMismatch;
        }
        try v_cpu.step(tokens[at], cpu_logits, null);
        try v_gpu.step(tokens[at], gpu_logits, null, null, null, null);
        try expectFinite(gpu_logits);
        run.chunked = run.chunked.merge(.of(gpu_logits, cpu_logits));

        // Active eviction stress during verify + replayRows.
        var ev_gpu = try family.Plan.initPaged(gpa, io, &backend, mapped.view(), binding, capacity, 12, kv, true, true, grp_cfg, override_slots, cache_dir);
        defer ev_gpu.deinit();
        try ev_gpu.prefill(tokens[0..48], null, null, null, null, null, null);
        var ev_at: usize = 48;
        for (rounds) |round| {
            const kept, const count = round;
            for (batch[0..count], 0..) |*t, i| t.* = if (i < kept) tokens[ev_at + i] else @intCast((i * 31 + 5) % vocabulary);
            try ev_gpu.state.checkpointPositionOnly();
            try ev_gpu.verifyGreedy(batch[0..count], choices[0..count], null, null);
            try ev_gpu.replayRows(kept);
            ev_at += kept;
        }
        try ev_gpu.step(tokens[ev_at], gpu_logits, null, null, null, null);
        try expectFinite(gpu_logits);
    }
    return run;
}

/// A run of 64 bytes in the middle of `blk.0.ffn_up.weight` changed (of
/// `blk.0.attn_q.weight` in a family without one), a block or so of one
/// early matrix: what a decoder wrong in a corner would do. The stepped
/// bound must catch it.
fn corruptBlock(gpa: Allocator, bytes: []u8) !void {
    var reader: std.Io.Reader = .fixed(bytes);
    var doc = try inference.gguf.parse(gpa, &reader, bytes.len, .{});
    defer doc.deinit();
    for ([_][]const u8{ "blk.0.ffn_up.weight", "blk.0.attn_q.weight", "blk.0.ffn_up_shexp.weight" }) |name| for (doc.tensors) |tensor| {
        if (!std.mem.eql(u8, tensor.name, name)) continue;
        const middle: usize = @intCast(doc.data_offset + tensor.offset + tensor.bytes / 2);
        for (bytes[middle..][0..64]) |*byte| byte.* ^= 0x10;
        return;
    };
    return error.MissingTensor;
}

fn checkVariant(gpa: Allocator, io: std.Io, out: *std.Io.Writer, dir: std.Io.Dir, prefix: []const u8, variant: *const tiny.Variant, seed: u64) !bool {
    const bounds = boundsOf(variant);
    var passed = true;
    for (variant.encodings, 0..) |encoding, index| {
        const encoding_name = if (variant.cycle.len != 0) "mix" else inference.encoding.layout(encoding).?.name;
        const bytes = try tiny.generate(gpa, variant, encoding, seed);
        defer gpa.free(bytes);
        const path = try writeFile(gpa, io, dir, prefix, "model.gguf", bytes);
        defer gpa.free(path);
        const reference = (try Reference.init(gpa, io, path, .f32, false)).?;
        defer reference.deinit(gpa);
        const run = metalRun(gpa, io, path, reference, null, .f32, bounds.generic_chunk) catch |err| {
            try out.print("{s:<16} {s:>8} {t}\n", .{ variant.name, encoding_name, err });
            try out.flush();
            passed = false;
            continue;
        };
        const ok = run.stepped.within(bounds.step) and run.chunked.within(bounds.chunk) and run.greedy_agrees;
        passed = passed and ok;
        try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, encoding_name, run.stepped.max_abs, run.stepped.rel_rms, run.chunked.max_abs, run.chunked.rel_rms, if (ok) "ok" else "OUT OF BOUNDS" });
        if (index == 0) {
            // The lossy caches, once per variant.
            for ([_]Precision{ .f16, .q8_0, .fp8_e4m3 }, [_]Deviation{ bounds.half, bounds.q8, bounds.fp8 }) |kv, bound| {
                if (kv == .q8_0 and bounds.q8_refused) {
                    const refused = if (metalRun(gpa, io, path, reference, null, kv, bounds.generic_chunk)) |_| false else |err| err == error.UnsupportedConfiguration;
                    passed = passed and refused;
                    try out.print("{s:<16} {s:>8} {s:>39} {s}\n", .{ variant.name, @tagName(kv), "", if (refused) "refused" else "NOT REFUSED" });
                    continue;
                }
                // Against a reference whose cache rounds the same way, where
                // the family can: Inkling 2's clipped keys amplify a cache's
                // rounding past anything a bound against F32 could hold.
                const rounded = try Reference.init(gpa, io, path, kv, false);
                defer if (rounded) |r| r.deinit(gpa);
                // A chunk past the few-row pass reads a Q8_0 cache through
                // an F16 expansion; decode reads the codes.
                const expanded = kv == .q8_0 and rounded != null and reference.tokens.len > inference.metal.Backend.verify_max_rows;
                const half_reads = if (expanded) try Reference.init(gpa, io, path, kv, true) else null;
                defer if (half_reads) |r| r.deinit(gpa);
                const cached = try metalRun(gpa, io, path, rounded orelse reference, half_reads, kv, bounds.generic_chunk);
                const worst = cached.stepped.merge(cached.chunked);
                const fine = worst.within(bound);
                passed = passed and fine;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, @tagName(kv), worst.max_abs, worst.rel_rms, "", if (fine) "ok" else "OUT OF BOUNDS" });
            }
            if (std.mem.eql(u8, variant.name, "qwen4")) {
                const image = try imageRun(gpa, io, path);
                // Generic tiles, so the steps' bound holds the chunks too.
                const fine = image.within(bounds.step);
                passed = passed and fine;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "image", image.max_abs, image.rel_rms, "", if (fine) "ok" else "OUT OF BOUNDS" });
                const batch = try verifyRun(gpa, io, path);
                const held = batch.within(bounds.step);
                const drafted = try draftDeviation(gpa, io, path);
                const kept = drafted.within(bounds.step);
                passed = passed and kept;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "draft", drafted.max_abs, drafted.rel_rms, "", if (kept) "ok" else "OUT OF BOUNDS" });
                passed = passed and held;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "verify", batch.max_abs, batch.rel_rms, "", if (held) "ok" else "OUT OF BOUNDS" });
                const reseeded = try resetDraftRun(gpa, io, path);
                const clean = reseeded.within(bounds.step);
                passed = passed and clean;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "reset", reseeded.max_abs, reseeded.rel_rms, "", if (clean) "ok" else "OUT OF BOUNDS" });
                for ([_]Precision{ .f32, .f16, .fp8_e4m3 }, [_]Deviation{ bounds.step, bounds.half, bounds.fp8 }, [_][]const u8{ "pg-f32", "pg-f16", "pg-fp8" }) |kv, bound, label| {
                    const paged = try pagedRun(gpa, io, path, kv, .memory, null);
                    const pg_ok = paged.stepped.within(bound) and paged.chunked.within(bound) and paged.greedy_agrees;
                    passed = passed and pg_ok;
                    try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, label, paged.stepped.max_abs, paged.stepped.rel_rms, paged.chunked.max_abs, paged.chunked.rel_rms, if (pg_ok) "ok" else "OUT OF BOUNDS" });
                }
                // Verify `mode = ssd` (direct-I/O SsdStore + MTLSharedEvent async L-3 overlap)
                // matches CPU reference across FP8 and leaves zero files in its cache dir.
                const ssd_dir = try std.fs.path.join(gpa, &.{ prefix, "kv-ssd" });
                defer gpa.free(ssd_dir);
                const ssd_run = try pagedRun(gpa, io, path, .fp8_e4m3, .ssd, ssd_dir);
                var ssd_leaked = false;
                {
                    var d = try dir.openDir(io, "kv-ssd", .{ .iterate = true });
                    defer d.close(io);
                    var it = d.iterate();
                    if ((try it.next(io)) != null) ssd_leaked = true;
                }
                const ssd_ok = ssd_run.stepped.within(bounds.fp8) and ssd_run.chunked.within(bounds.fp8) and ssd_run.greedy_agrees and !ssd_leaked;
                passed = passed and ssd_ok;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, "pg-ssd", ssd_run.stepped.max_abs, ssd_run.stepped.rel_rms, ssd_run.chunked.max_abs, ssd_run.chunked.rel_rms, if (ssd_ok) "ok" else "OUT OF BOUNDS" });
                const ovl = try pagedOverlayRun(gpa, io, dir, prefix, path);
                const ovl_ok = ovl.parity.stepped.within(bounds.step) and ovl.parity.greedy_agrees and ovl.moved.max_abs > 1e-4;
                passed = passed and ovl_ok;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, "pg-ovl", ovl.parity.stepped.max_abs, ovl.parity.stepped.rel_rms, ovl.moved.max_abs, ovl.moved.rel_rms, if (ovl_ok) "ok" else "OUT OF BOUNDS" });
                const pg_draft = try pagedDraftRun(gpa, io, dir, prefix, path);
                const pg_draft_ok = pg_draft.within(bounds.fp8);
                passed = passed and pg_draft_ok;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "pg-dft", pg_draft.max_abs, pg_draft.rel_rms, "", if (pg_draft_ok) "ok" else "OUT OF BOUNDS" });
            }
            if (std.mem.eql(u8, variant.name, "inkling2")) {
                for ([_]Precision{ .f32, .f16, .fp8_e4m3 }, [_]Deviation{ bounds.step, bounds.half, bounds.fp8 }, [_][]const u8{ "pg-f32", "pg-f16", "pg-fp8" }) |kv, bound, label| {
                    const paged = try inkling2PagedRun(gpa, io, path, kv, .memory, null);
                    // Lossy caches on random-weight tiny Inkling 2 can cross a single router top-k boundary (`inkling_bounds`).
                    const pg_ok = paged.stepped.within(bound) and paged.chunked.within(bound) and (kv != .f32 or paged.greedy_agrees);
                    passed = passed and pg_ok;
                    try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, label, paged.stepped.max_abs, paged.stepped.rel_rms, paged.chunked.max_abs, paged.chunked.rel_rms, if (pg_ok) "ok" else "OUT OF BOUNDS" });
                }
                const ssd_dir = try std.fs.path.join(gpa, &.{ prefix, "kv-ssd-inkling2" });
                defer gpa.free(ssd_dir);
                const ssd_run = try inkling2PagedRun(gpa, io, path, .fp8_e4m3, .ssd, ssd_dir);
                var ssd_leaked = false;
                {
                    var d = try dir.openDir(io, "kv-ssd-inkling2", .{ .iterate = true });
                    defer d.close(io);
                    var it = d.iterate();
                    if ((try it.next(io)) != null) ssd_leaked = true;
                }
                const ssd_ok = ssd_run.stepped.within(bounds.fp8) and ssd_run.chunked.within(bounds.fp8) and !ssd_leaked;
                passed = passed and ssd_ok;
                try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, "pg-ssd", ssd_run.stepped.max_abs, ssd_run.stepped.rel_rms, ssd_run.chunked.max_abs, ssd_run.chunked.rel_rms, if (ssd_ok) "ok" else "OUT OF BOUNDS" });
            }
            try corruptBlock(gpa, bytes);
            const mutated = try writeFile(gpa, io, dir, prefix, "mutated.gguf", bytes);
            defer gpa.free(mutated);
            const control = try metalRun(gpa, io, mutated, reference, null, .f32, bounds.generic_chunk);
            const seen = !control.stepped.within(bounds.step);
            passed = passed and seen;
            try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "control", control.stepped.max_abs, control.stepped.rel_rms, "", if (seen) "seen" else "MISSED" });
        }
        try out.flush();
    }
    return passed;
}

/// One factor of a synthetic adapter: GGUF-order dimensions, F32 or F16.
const LoraFactor = struct { name: []const u8, dimensions: []const u64, encoding: u32, values: []const f32 };

fn appendInt(gpa: Allocator, list: *std.ArrayList(u8), comptime T: type, value: T) Allocator.Error!void {
    var word: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &word, value, .little);
    try list.appendSlice(gpa, &word);
}

fn appendString(gpa: Allocator, list: *std.ArrayList(u8), text: []const u8) Allocator.Error!void {
    try appendInt(gpa, list, u64, text.len);
    try list.appendSlice(gpa, text);
}

fn padTo32(gpa: Allocator, list: *std.ArrayList(u8)) Allocator.Error!void {
    while (list.items.len % 32 != 0) try list.append(gpa, 0);
}

/// A GGUF v3 LoRA adapter for `architecture` holding `factors`, the data
/// at the default 32-byte alignment. Caller owns the image.
fn adapterImage(gpa: Allocator, architecture: []const u8, factors: []const LoraFactor) ![]u8 {
    var list: std.ArrayList(u8) = .empty;
    errdefer list.deinit(gpa);
    try list.appendSlice(gpa, "GGUF");
    try appendInt(gpa, &list, u32, 3);
    try appendInt(gpa, &list, u64, factors.len);
    const metadata = [_][2][]const u8{ .{ "general.architecture", architecture }, .{ "general.type", "adapter" }, .{ "adapter.type", "lora" } };
    try appendInt(gpa, &list, u64, metadata.len);
    for (metadata) |entry| {
        try appendString(gpa, &list, entry[0]);
        try appendInt(gpa, &list, u32, 8); // GGUF's string value type
        try appendString(gpa, &list, entry[1]);
    }
    var offset: u64 = 0;
    for (factors) |factor| {
        try appendString(gpa, &list, factor.name);
        try appendInt(gpa, &list, u32, @intCast(factor.dimensions.len));
        for (factor.dimensions) |dimension| try appendInt(gpa, &list, u64, dimension);
        try appendInt(gpa, &list, u32, factor.encoding);
        try appendInt(gpa, &list, u64, offset);
        const width: u64 = if (factor.encoding == 1) 2 else 4;
        offset = std.mem.alignForward(u64, offset + factor.values.len * width, 32);
    }
    try padTo32(gpa, &list);
    for (factors) |factor| {
        for (factor.values) |x| switch (factor.encoding) {
            0 => try appendInt(gpa, &list, u32, @bitCast(x)),
            1 => try appendInt(gpa, &list, u16, @bitCast(@as(f16, @floatCast(x)))),
            else => return error.UnsupportedTensorType,
        };
        try padTo32(gpa, &list);
    }
    return list.toOwnedSlice(gpa);
}

fn tensorNamed(doc: *const inference.gguf.Document, name: []const u8) ?*const inference.gguf.Tensor {
    for (doc.tensors) |*tensor| if (std.mem.eql(u8, tensor.name, name)) return tensor;
    return null;
}

/// A rank-2 adapter for the tiny model in `base`: the token embedding with
/// F16 factors, block 0's first projection of `projections`, and its down
/// experts where the family has them, with F32 ones. Caller owns the image.
fn loraAdapter(gpa: Allocator, base: []const u8, seed: u64) ![]u8 {
    const rank = 2;
    const projections = [_][]const u8{ "blk.0.attn_output.weight", "blk.0.ssm_out.weight", "blk.0.attn_qkv_gate.weight" };
    var reader: std.Io.Reader = .fixed(base);
    var doc = try inference.gguf.parse(gpa, &reader, base.len, .{});
    defer doc.deinit();
    const architecture = doc.string("general.architecture") orelse return error.MissingMetadata;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var prng = std.Random.DefaultPrng.init(seed ^ 0x10a0);
    const random = prng.random();
    var factors: std.ArrayList(LoraFactor) = .empty;
    const projection: ?[]const u8 = for (projections) |name| {
        if (tensorNamed(&doc, name) != null) break name;
    } else null;
    for ([_]?[]const u8{ "token_embd.weight", projection, "blk.0.ffn_down_exps.weight" }) |target| {
        const name = target orelse continue;
        const tensor = tensorNamed(&doc, name) orelse continue;
        const d = tensor.dimensions;
        const embedding = std.mem.eql(u8, name, "token_embd.weight");
        // Per the adapter format: an embedding's A is [rank, vocab] and its B
        // [rank, hidden]; a projection's A is [in, rank(, experts)] and its
        // B [rank, out(, experts)].
        const a_dims: []const u64 = if (embedding) &.{ rank, d[1] } else if (d.len == 2) &.{ d[0], rank } else &.{ d[0], rank, d[2] };
        const b_dims: []const u64 = if (embedding) &.{ rank, d[0] } else if (d.len == 2) &.{ rank, d[1] } else &.{ rank, d[1], d[2] };
        for ([_][]const u8{ "lora_a", "lora_b" }, [_][]const u64{ a_dims, b_dims }) |role, dims| {
            var count: usize = 1;
            for (dims) |dimension| count *= @intCast(dimension);
            const values = try arena.alloc(f32, count);
            for (values) |*x| x.* = random.floatNorm(f32) * 0.1;
            try factors.append(arena, .{
                .name = try std.fmt.allocPrint(arena, "{s}.{s}", .{ name, role }),
                .dimensions = try arena.dupe(u64, dims),
                .encoding = if (embedding) 1 else 0,
                .values = values,
            });
        }
    }
    if (factors.items.len < 4) return error.MissingTensor;
    return adapterImage(gpa, architecture, factors.items);
}

/// An engine's logits over `tokens` through `openWithLoras`: a row per step,
/// then the last row of a fresh prefill on Metal (on the CPU, the last
/// step's again). Caller owns the rows.
fn adaptedRows(gpa: Allocator, io: std.Io, path: []const u8, backend: inference.engine.Backend, specs: []const inference.lora.Spec, tokens: []const u32, vocabulary: usize, generic_chunk: bool) ![]f32 {
    var engine = try Engine.openWithLoras(gpa, io, path, backend, capacity, .f32, null, .none, specs);
    defer engine.deinit();
    if (specs.len != 0 and engine.lora_set == null) return error.AdapterNotLoaded;
    if (engine.vocab.tokens.len != vocabulary) return error.InvalidShape;
    const rows = try gpa.alloc(f32, (tokens.len + 1) * vocabulary);
    errdefer gpa.free(rows);
    for (tokens, 0..) |token, i| try engine.model.step(token, rows[i * vocabulary ..][0..vocabulary], null, null, null, null);
    const last = rows[tokens.len * vocabulary ..];
    if (engine.model.gpu()) |gpu| {
        if (specs.len != 0 and gpu.lora == null) return error.AdapterNotAttached;
        engine.model.reset();
        gpu.generic_only = generic_chunk;
        defer gpu.generic_only = false;
        try engine.model.prefill(tokens, last, null, null, null, null, null);
    } else @memcpy(last, rows[(tokens.len - 1) * vocabulary ..][0..vocabulary]);
    try expectFinite(rows);
    return rows;
}

/// A synthetic adapter on the embedding (and so a tied head), a block-0
/// projection, and block 0's down experts, opened through `openWithLoras`:
/// Metal at scale 1.5 against the CPU at 1.5 within the family's bounds, the
/// adapter moving the CPU's logits by ten times the stepped bound, the CPU at
/// scale 0 bit for bit its base, and Metal at scale 0 within the bounds of
/// the CPU's base.
fn checkLoraParity(gpa: Allocator, io: std.Io, out: *std.Io.Writer, dir: std.Io.Dir, prefix: []const u8, variant: *const tiny.Variant, seed: u64) !bool {
    const bounds = boundsOf(variant);
    const bytes = try tiny.generate(gpa, variant, variant.encodings[0], seed);
    defer gpa.free(bytes);
    const path = try writeFile(gpa, io, dir, prefix, "lora-base.gguf", bytes);
    defer gpa.free(path);
    const adapter = try loraAdapter(gpa, bytes, seed);
    defer gpa.free(adapter);
    const adapter_path = try writeFile(gpa, io, dir, prefix, "lora.gguf", adapter);
    defer gpa.free(adapter_path);
    const tokens, const vocabulary = blk: {
        var engine = try Engine.open(gpa, io, path, .cpu, capacity, .f32, null, .none);
        defer engine.deinit();
        break :blk .{ try promptTokens(gpa, &engine), engine.vocab.tokens.len };
    };
    defer gpa.free(tokens);
    const adapted = [_]inference.lora.Spec{.{ .path = adapter_path, .scale = 1.5 }};
    const muted = [_]inference.lora.Spec{.{ .path = adapter_path, .scale = 0 }};
    const cpu_base = try adaptedRows(gpa, io, path, .cpu, &.{}, tokens, vocabulary, false);
    defer gpa.free(cpu_base);
    const cpu_lora = try adaptedRows(gpa, io, path, .cpu, &adapted, tokens, vocabulary, false);
    defer gpa.free(cpu_lora);
    const cpu_zero = try adaptedRows(gpa, io, path, .cpu, &muted, tokens, vocabulary, false);
    defer gpa.free(cpu_zero);
    const metal_lora = try adaptedRows(gpa, io, path, .metal, &adapted, tokens, vocabulary, bounds.generic_chunk);
    defer gpa.free(metal_lora);
    const metal_zero = try adaptedRows(gpa, io, path, .metal, &muted, tokens, vocabulary, bounds.generic_chunk);
    defer gpa.free(metal_zero);

    const steps = tokens.len * vocabulary;
    const stepped = Deviation.of(metal_lora[0..steps], cpu_lora[0..steps]);
    const chunked = Deviation.of(metal_lora[steps..], cpu_lora[steps..]);
    const moved = Deviation.of(cpu_lora[0..steps], cpu_base[0..steps]);
    const muted_stepped = Deviation.of(metal_zero[0..steps], cpu_base[0..steps]);
    const muted_chunked = Deviation.of(metal_zero[steps..], cpu_base[steps..]);
    const parity = stepped.within(bounds.step) and chunked.within(bounds.chunk);
    const effective = moved.max_abs > 10 * bounds.step.max_abs;
    const zero = same(cpu_zero, cpu_base) and muted_stepped.within(bounds.step) and muted_chunked.within(bounds.chunk);
    try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, "lora", stepped.max_abs, stepped.rel_rms, chunked.max_abs, chunked.rel_rms, if (parity) "ok" else "OUT OF BOUNDS" });
    try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {s:>19} {s}\n", .{ variant.name, "lora moved", moved.max_abs, moved.rel_rms, "", if (effective) "moved" else "NOT MOVED" });
    try out.print("{s:<16} {s:>8} {e:>9.2} {e:>9.2} {e:>9.2} {e:>9.2} {s}\n", .{ variant.name, "lora 0", muted_stepped.max_abs, muted_stepped.rel_rms, muted_chunked.max_abs, muted_chunked.rel_rms, if (zero) "ok" else "NOT BASE" });
    try out.flush();
    return parity and effective and zero;
}

/// The variants `checkLoraParity` covers, under the default run, `all`, or
/// their own name.
const lora_variants = [_][]const u8{ "qwen4", "inkling2", "gemma4-e4b" };

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const only: ?[]const u8 = if (args.len > 1) args[1] else null;
    const seed: u64 = if (args.len > 2) try std.fmt.parseInt(u64, args[2], 0) else default_seed;
    const cwd = std.Io.Dir.cwd();
    const prefix = ".zig-cache/tiny";
    var dir = try cwd.createDirPathOpen(io, prefix, .{});
    defer dir.close(io);
    defer cwd.deleteTree(io, prefix) catch {};
    var buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writerStreaming(io, &buffer);
    const out = &stdout.interface;
    const known = for (&tiny.variants) |*variant| {
        if (only == null or std.mem.eql(u8, only.?, "all") or std.mem.eql(u8, only.?, variant.name)) break true;
    } else false;
    if (!known) {
        try out.print("no variant named {s}; the variants are all", .{only.?});
        for (&tiny.variants) |*variant| try out.print(", {s}", .{variant.name});
        try out.print("\n", .{});
        try out.flush();
        return error.UnknownVariant;
    }
    try out.print("{s:<16} {s:>8} {s:>9} {s:>9} {s:>9} {s:>9}\n", .{ "variant", "encoding", "step abs", "step rms", "chunk abs", "chunk rms" });
    var passed = true;
    var checked: usize = 0;
    for (&tiny.variants) |*variant| {
        if (only) |name| {
            if (!std.mem.eql(u8, name, "all") and !std.mem.eql(u8, name, variant.name)) continue;
        } else if (!variant.active) continue;
        checked += 1;
        if (variant.forward != .both) {
            // Nothing runs on Metal: the file loads up to the executor.
            const bytes = try tiny.generate(gpa, variant, variant.encodings[0], seed);
            defer gpa.free(bytes);
            const path = try writeFile(gpa, io, dir, prefix, "model.gguf", bytes);
            defer gpa.free(path);
            const loaded = if (loadRun(gpa, io, path, .metal)) "loads, no Metal plan" else |err| @errorName(err);
            passed = passed and std.mem.eql(u8, loaded, "loads, no Metal plan");
            try out.print("{s:<16} {s:>8} {s}\n", .{ variant.name, "", loaded });
            try out.flush();
            continue;
        }
        passed = try checkVariant(gpa, io, out, dir, prefix, variant, seed) and passed;
        for (lora_variants) |name| if (std.mem.eql(u8, name, variant.name)) {
            passed = checkLoraParity(gpa, io, out, dir, prefix, variant, seed) catch |err| blk: {
                try out.print("{s:<16} {s:>8} {t}\n", .{ variant.name, "lora", err });
                try out.flush();
                break :blk false;
            } and passed;
        };
    }
    try out.print("{d} variants checked\n", .{checked});
    try out.flush();
    if (!passed) return error.TinyCheckFailed;
}
