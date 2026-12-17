//! Explicit full-model check of Cohere Transcribe, on the CPU reference or
//! with `--metal` on Metal, against the trace pinned from the authors' code
//! (scripts/fixtures/cohere-trace.py, tests/fixtures/cohere-transcribe/).
//! First the file's own mel filter bank and window against nuclis's. Then per
//! clip: the normalized log-mel features of its WAV; the encoder from the
//! pinned features, stage by stage at the pinned rows; the encoder from
//! nuclis's own features, which adds the front end's error; and greedy
//! decoding under the clip's language and under detection, from the pinned
//! features and from the samples: every step's token, and the logits of the
//! trace's five largest. A Q8_0 file's logits differ from the trace's by its
//! requantization, so its decoder's and two timestamp heads' largest logits and
//! its word times are also held, tightly and on both engines, to those of its
//! own CPU run in FIXTURES/q8_0.json, which `--pin` writes to the standard
//! output. On Metal each encoder stage is held to the CPU's
//! rows too, and so are the stages and tokens of one full chunk
//! (`checkFullChunk`), after which a short clip must come out unchanged.
//! `--part encoder` or `--part decoder` checks one half (the bank, front end
//! and stages, or the decoding), and `--part times` the words: the labels of
//! pinned texts, the two timestamp heads' logits, and each clip's word times
//! against the authors' (`times.json`); on Metal also the heads' logits and
//! a full chunk's words against the CPU's. Without `--part` the CPU checks
//! everything, Metal everything but the words. FIXTURES defaults to
//! `tests/fixtures/cohere-transcribe`, read at run time.
//!
//! `--bench` times the front end, the encoder and the decoder instead, over
//! the trace's clips or each `--clip FILE`; with `--metal`, `--steps K` sets
//! the decoder steps per command buffer, `--profile` adds the GPU time per
//! kernel, and `--capture PATH` records one decoder command buffer. With
//! `--part times` it times the words: transcription with and without them.
//! `--compare` decodes each `--clip FILE` on both backends and reports the
//! first differing token of a chunk, and with `--part times` each word whose
//! time moved. `--batch` holds groups of chunks to each chunk alone, on Metal
//! (`batched`), with `--part times` their words too; `--group B` limits the
//! bench's table to one group size. `--clips DIR` names every .flac and .wav of
//! a directory, and `--minutes M` adds to `--batch` a recording of that length
//! joined from the clips. `--half` runs the encoder's Q8_0 products on the half
//! tile, for an A/B. `--language CODE` is the clips' prompt (detection by
//! default). Results: docs/benchmarks/record/cohere-transcribe.md.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const audio = inference.audio;
const mel = audio.mel;
const cohere = audio.cohere;
const encoder_mod = audio.cohere_encoder;
const transcribe = audio.cohere_transcribe;
const heads_mod = audio.cohere_heads;
const alignment = audio.cohere_align;

/// Bounds relative to magnitude: the largest difference over the largest
/// reference value, and the difference's RMS over the reference's. What no
/// matrix touches is held to the trace tightly, about five times the first
/// run's worst (2026-12-15), 2.8e-5 and 1.8e-6: the authors' F32 STFT against
/// nuclis's F64 one.
const Bound = struct { max: f64, rms: f64 };
const bank_bound: f64 = 1e-6;
const features_bound: Bound = .{ .max = 1.5e-4, .rms = 1e-5 };
/// Numbers of the file's requantized matrices against the authors' BF16
/// ones. A stage: about three times the Q8_0 file's first run's worst
/// (2026-12-15), 1.6e-2 both, after the 24 blocks.
const stage_bound: Bound = .{ .max = 5e-2, .rms = 5e-2 };
/// The logits at the trace's five largest of each step: 4.1e-3 and 2.4e-3 in
/// that run, times five and more.
const logits_bound: Bound = .{ .max = 2e-2, .rms = 2e-2 };
/// The timestamp heads' logits from the pinned features: 9.7e-3 and 5.0e-3
/// in that run, both the boundary head's, times five.
const heads_bound: Bound = .{ .max = 5e-2, .rms = 2.5e-2 };
/// Either engine over the Q8_0 file against its own pinned CPU run (`Pins`),
/// which is what finds a damaged matrix under the bounds above: a step's
/// logits, a row's of the CTC head, a clip's of the boundary head. About five
/// times the first runs' worst (2026-12-15): 3.4e-6 and 3.2e-6, the pinned
/// values' rounding; 1.5e-5 and 9.7e-6, then 1.7e-5 and 7.6e-6, both Metal's.
const pinned_logits_bound: Bound = .{ .max = 2e-5, .rms = 2e-5 };
const pinned_ctc_bound: Bound = .{ .max = 7.5e-5, .rms = 5e-5 };
const pinned_boundary_bound: Bound = .{ .max = 8.5e-5, .rms = 4e-5 };
/// Metal's rows against the CPU's over every row of every stage: the first
/// run's worst (2026-12-15), 4.2e-5 and 2.8e-5 in block 16's unpinned rows,
/// times five.
const device_bound: Bound = .{ .max = 2e-4, .rms = 1.5e-4 };

const Array = struct { name: []const u8, file: []const u8, shape: []const usize, dtype: []const u8, sha256: []const u8, rows: ?[]const usize = null };
const Clip = struct {
    name: []const u8,
    wav: []const u8,
    wav_sha256: []const u8,
    samples: usize,
    frames: usize,
    valid_frames: usize,
    rows: usize,
    language: []const u8,
    arrays: []const Array,
    /// By prompt language: what the authors' `generate` returned.
    decodes: std.json.ArrayHashMap(Decode),
};
const Decode = struct { prompt: []const u32, ids: []const u32, text: []const u8 };
const Index = struct { clips: []const Clip };

const Stats = struct {
    diff: check_stats.Worst = .{},
    reference: check_stats.Worst = .{},
    diff2: f64 = 0,
    ref2: f64 = 0,

    fn add(self: *Stats, got: []const f32, want: []const f32) void {
        for (got, want) |g, w| {
            const d = @as(f64, g) - w;
            self.diff.observe(d);
            self.reference.observe(w);
            self.diff2 += d * d;
            self.ref2 += @as(f64, w) * w;
        }
    }

    /// NaN when a value was not finite or nothing was added.
    fn scaled(self: Stats) f64 {
        if (self.diff.non_finite or self.reference.non_finite or self.diff.count == 0) return std.math.nan(f64);
        return self.diff.value / self.reference.value;
    }

    fn rms(self: Stats) f64 {
        return @sqrt(self.diff2 / self.ref2);
    }
};

const Check = struct {
    arena: std.mem.Allocator,
    io: std.Io,
    fixtures: []const u8,
    failed: bool = false,

    /// An array of 4-byte little-endian F32 values, its digest checked.
    fn read(self: *Check, array: Array) ![]const f32 {
        const path = try std.fs.path.join(self.arena, &.{ self.fixtures, array.file });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.arena, .limited(64 << 20));
        try expectDigest(bytes, array.sha256, path);
        if (!std.mem.eql(u8, array.dtype, "f32") or bytes.len % 4 != 0) return error.UnsupportedFixture;
        var elements: usize = 1;
        for (array.shape) |d| elements *= d;
        if (elements * 4 != bytes.len) return error.UnsupportedFixture;
        const values = try self.arena.alloc(f32, elements);
        for (values, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        return values;
    }

    /// An array of 4-byte little-endian I32 values, its digest checked.
    fn readIds(self: *Check, array: Array) ![]const u32 {
        const path = try std.fs.path.join(self.arena, &.{ self.fixtures, array.file });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.arena, .limited(1 << 20));
        try expectDigest(bytes, array.sha256, path);
        if (!std.mem.eql(u8, array.dtype, "i32") or bytes.len % 4 != 0) return error.UnsupportedFixture;
        const values = try self.arena.alloc(u32, bytes.len / 4);
        for (values, 0..) |*v, i| v.* = std.math.cast(u32, std.mem.readInt(i32, bytes[i * 4 ..][0..4], .little)) orelse return error.UnsupportedFixture;
        return values;
    }

    /// Greedy steps against the trace's: each step's token is its first id
    /// (the last `<|endoftext|>`), and the logits at its five ids within
    /// `bound`.
    fn compareSteps(self: *Check, label: []const u8, logits: []const []const f32, tokens: []const u32, truncated: bool, ids: []const u32, top: []const f32, bound: Bound) !void {
        const k = 5;
        if (ids.len % k != 0 or top.len != ids.len) return error.UnsupportedFixture;
        const steps = ids.len / k;
        var stats: Stats = .{};
        var mismatch: ?usize = null;
        for (0..@min(steps, logits.len)) |s| {
            const want = if (s < tokens.len) tokens[s] else cohere.eos_token;
            if (mismatch == null and want != ids[s * k]) mismatch = s;
            for (0..k) |j| stats.add(&.{logits[s][ids[s * k + j]]}, &.{top[s * k + j]});
        }
        if (mismatch == null and (truncated or logits.len != steps)) mismatch = @min(steps, logits.len);
        if (mismatch) |s| {
            self.failed = true;
            std.debug.print("  {s:<22} token {d} of {d}: {d}, the trace's {d}  DIFFERS\n", .{ label, s, steps, if (s < tokens.len) tokens[s] else cohere.eos_token, if (s < steps) ids[s * k] else cohere.eos_token });
        } else std.debug.print("  {s:<22} {d} tokens as the trace's\n", .{ label, steps });
        self.report(label, stats, bound);
    }

    fn report(self: *Check, label: []const u8, stats: Stats, bound: Bound) void {
        const bad = check_stats.exceeds(stats.scaled(), bound.max) or check_stats.exceeds(stats.rms(), bound.rms);
        if (bad) self.failed = true;
        std.debug.print("  {s:<22} max |Δ| {e:.2} of max |ref| {e:.2} ({e:.2}, bound {e:.1})  rel RMS {e:.2} (bound {e:.1}){s}\n", .{ label, stats.diff.shown(), stats.reference.shown(), stats.scaled(), bound.max, stats.rms(), bound.rms, if (bad) "  OVER" else "" });
    }
};

fn expectDigest(bytes: []const u8, hex: []const u8, path: []const u8) !void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const got = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, &got, hex)) {
        std.debug.print("{s}: SHA-256 {s}, the index pins {s}\n", .{ path, &got, hex });
        return error.FixtureDigest;
    }
}

fn find(clip: Clip, name: []const u8) !Array {
    for (clip.arrays) |a| if (std.mem.eql(u8, a.name, name)) return a;
    return error.MissingFixture;
}

/// Every stage's rows as the encoder shows them.
const Recorder = struct {
    arena: std.mem.Allocator,
    stages: std.StringHashMapUnmanaged([]const f32) = .empty,

    fn observer(self: *Recorder) encoder_mod.Observer {
        return .{ .context = self, .record = record };
    }

    fn record(context: *anyopaque, stage: []const u8, rows: []const f32) void {
        const self: *Recorder = @ptrCast(@alignCast(context));
        const name = self.arena.dupe(u8, stage) catch @panic("out of memory");
        self.stages.put(self.arena, name, self.arena.dupe(f32, rows) catch @panic("out of memory")) catch @panic("out of memory");
    }

    /// The pinned rows of `stage`, `row_width` values each.
    fn pick(self: *Recorder, stage: []const u8, rows: []const usize, row_width: usize) ![]const f32 {
        const all = self.stages.get(stage) orelse return error.StageNotTraced;
        const out = try self.arena.alloc(f32, rows.len * row_width);
        for (rows, 0..) |r, i| {
            if ((r + 1) * row_width > all.len) return error.ClipMismatch;
            @memcpy(out[i * row_width ..][0..row_width], all[r * row_width ..][0..row_width]);
        }
        return out;
    }
};

/// Every greedy step's logits.
const Steps = struct {
    arena: std.mem.Allocator,
    logits: std.ArrayList([]const f32) = .empty,

    fn observer(self: *Steps) transcribe.StepObserver {
        return .{ .context = self, .step = step };
    }

    fn step(context: *anyopaque, index: usize, logits: []const f32) void {
        const self: *Steps = @ptrCast(@alignCast(context));
        std.debug.assert(index == self.logits.items.len);
        self.logits.append(self.arena, self.arena.dupe(f32, logits) catch @panic("out of memory")) catch @panic("out of memory");
    }
};

/// The trace's stages and the names the encoder shows them under.
const stages = [_]struct { trace: []const u8, shown: []const u8, width: usize }{
    .{ .trace = "subsampling", .shown = "subsampling", .width = cohere.encoder_width },
    .{ .trace = "block0", .shown = "block-0", .width = cohere.encoder_width },
    .{ .trace = "block8", .shown = "block-8", .width = cohere.encoder_width },
    .{ .trace = "block18", .shown = "block-18", .width = cohere.encoder_width },
    .{ .trace = "block23", .shown = "block-23", .width = cohere.encoder_width },
    .{ .trace = "final", .shown = "final", .width = cohere.encoder_width },
    .{ .trace = "projector", .shown = "projector", .width = cohere.decoder_width },
};

/// The `cohere-transcribe` subcommand; `args[0]` is its name, the arguments follow.
pub fn execute(init: std.process.Init, args: []const []const u8) !void {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var positional: std.ArrayList([]const u8) = .empty;
    var mode: enum { check, bench, compare, batch } = .check;
    var part: Part = .all;
    var pin = false;
    var backend: transcribe.Backend = .cpu;
    var options: BenchOptions = .{};
    var files: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench")) {
            mode = .bench;
        } else if (std.mem.eql(u8, a, "--pin")) {
            pin = true;
        } else if (std.mem.eql(u8, a, "--compare")) {
            mode = .compare;
        } else if (std.mem.eql(u8, a, "--batch")) {
            mode = .batch;
        } else if (std.mem.eql(u8, a, "--group") and i + 1 < args.len) {
            i += 1;
            options.group = try std.fmt.parseInt(usize, args[i], 10);
            if (options.group.? == 0 or options.group.? > transcribe.max_group) return error.InvalidGroup;
        } else if (std.mem.eql(u8, a, "--metal")) {
            backend = .metal;
        } else if (std.mem.eql(u8, a, "--profile")) {
            options.profile = true;
        } else if (std.mem.eql(u8, a, "--clip") and i + 1 < args.len) {
            i += 1;
            try files.append(arena, args[i]);
        } else if (std.mem.eql(u8, a, "--clips") and i + 1 < args.len) {
            i += 1;
            try listClips(arena, io, args[i], &files);
        } else if (std.mem.eql(u8, a, "--minutes") and i + 1 < args.len) {
            i += 1;
            options.minutes = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, a, "--language") and i + 1 < args.len) {
            i += 1;
            options.language = args[i];
        } else if (std.mem.eql(u8, a, "--capture") and i + 1 < args.len) {
            i += 1;
            options.capture = args[i];
        } else if (std.mem.eql(u8, a, "--half")) {
            options.half = true;
        } else if (std.mem.eql(u8, a, "--steps") and i + 1 < args.len) {
            i += 1;
            options.steps = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, a, "--part") and i + 1 < args.len) {
            i += 1;
            part = std.meta.stringToEnum(Part, args[i]) orelse return error.UnknownPart;
        } else if (std.mem.startsWith(u8, a, "--")) {
            return error.UnknownOption;
        } else try positional.append(arena, a);
    }
    if (positional.items.len < 1 or positional.items.len > 2) {
        std.debug.print("usage: cohere-transcribe-check MODEL.gguf [FIXTURES] [--metal] [--part encoder|decoder|times] [--bench [--steps K] [--group B] [--profile] [--capture PATH] | --compare | --batch [--minutes M] | --pin] [--half] [--clip FILE | --clips DIR]... [--language CODE]\n", .{});
        return error.ExpectedModelFile;
    }
    const fixtures = if (positional.items.len == 2) positional.items[1] else "tests/fixtures/cohere-transcribe";

    const model = try transcribe.Model.open(gpa, io, positional.items[0]);
    defer model.close(io);
    const binding = &model.binding;
    const view = model.view();
    if (backend == .metal or mode == .compare or mode == .batch) try model.openMetal();
    if (model.metal) |plan| plan.half_products = options.half;
    if (mode == .compare) return if (part == .times) compareTimes(io, model, files.items, options) else compare(io, model, files.items, options);
    if (mode == .batch) return batched(io, model, files.items, options, part == .times);
    var transcriber: transcribe.Transcriber = try .init(gpa, io, model, backend);
    defer transcriber.deinit();
    const bank = transcriber.bank;

    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
    const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
    if (index.clips.len == 0) return error.NoClips;
    var check: Check = .{ .arena = arena, .io = io, .fixtures = fixtures };
    if (mode == .bench) {
        var clips: std.ArrayList(Timed) = .empty;
        for (files.items) |path| try clips.append(arena, .{ .name = std.fs.path.basename(path), .samples = try readFile(arena, io, path), .language = options.language });
        if (files.items.len == 0) for (index.clips) |clip| try clips.append(arena, .{ .name = clip.name, .samples = try readClip(&check, clip), .language = clip.language });
        if (part == .times) {
            if (files.items.len == 0) try clips.append(arena, .{ .name = "the clips repeated", .samples = try fullChunk(&check, index.clips), .language = null });
            return benchmarkTimes(arena, io, &transcriber, clips.items, options.group);
        }
        for (clips.items) |clip| try benchmark(arena, io, &transcriber, clip, options);
        return;
    }
    if (pin) return writePins(&check, index, &transcriber, positional.items[0]);
    const pins: ?Pins = switch (binding.blocks[0].q.encoding_id) {
        8 => try std.json.parseFromSliceLeaky(Pins, arena, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "q8_0.json" }), arena, .limited(1 << 20)), .{}),
        else => null,
    };
    if (pins == null) std.debug.print("not Q8_0: no pinned CPU run to hold it to\n", .{});

    if (part == .times) {
        try checkTimes(&check, index, &transcriber, pins);
        if (check.failed) return error.CheckFailed;
        std.debug.print("ok\n", .{});
        return;
    }

    // The file's bank (`[filters][bins]`) and window are the authors' F32
    // rounding of the same formulas.
    if (part != .decoder) {
        const file_bank = try view.vector(arena, binding.mel_filterbank);
        var worst: check_stats.Worst = .{};
        var largest: f64 = 0;
        for (0..mel.bins) |k| for (0..mel.filters) |m| {
            const want = bank.weights[k * mel.filters + m];
            worst.observe(file_bank[m * mel.bins + k] - want);
            largest = @max(largest, want);
        };
        const file_window = try view.vector(arena, binding.window);
        const at = Spec.window_at;
        var window_worst: check_stats.Worst = .{};
        for (file_window, bank.window[at..][0..file_window.len]) |got, want| window_worst.observe(@as(f64, got) - want);
        const bad = !worst.within(bank_bound * largest) or !window_worst.within(bank_bound);
        if (bad) check.failed = true;
        std.debug.print("the file's mel bank: max |Δ| {e:.2} of {e:.2}; window: max |Δ| {e:.2} (bound {e:.0} relative){s}\n", .{ worst.shown(), largest, window_worst.shown(), bank_bound, if (bad) "  OVER" else "" });
    }

    for (index.clips) |clip| {
        std.debug.print("{s}: {d} samples, {d} mel frames, {d} rows ({s})\n", .{ clip.name, clip.samples, clip.valid_frames, clip.rows, clip.language });
        const pcm = try readClip(&check, clip);
        const frames = Spec.frameCount(pcm.len);
        if (frames != clip.valid_frames or clip.frames != frames + 1 or encoder_mod.rowsFor(frames) != clip.rows) return error.ClipMismatch;
        const want_features = try check.read(try find(clip, "features"));
        // The authors' last frame is the zeroed one past the mask.
        if (want_features.len != clip.frames * mel.filters) return error.ClipMismatch;
        for (want_features[frames * mel.filters ..]) |v| if (v != 0) return error.ClipMismatch;
        const pinned = want_features[0 .. frames * mel.filters];
        if (part != .decoder) try checkEncoder(&check, &transcriber, clip, pcm, frames, pinned);
        if (part == .encoder) continue;

        for ([_][]const u8{ clip.language, "auto" }) |key| {
            const prompt: transcribe.Prompt = .{ .language = if (std.mem.eql(u8, key, "auto")) null else model.names.language(key) orelse return error.ClipMismatch };
            const ids = try check.readIds(try find(clip, try std.fmt.allocPrint(arena, "top_ids_{s}", .{key})));
            const top = try check.read(try find(clip, try std.fmt.allocPrint(arena, "top_logits_{s}", .{key})));
            for ([_]bool{ true, false }) |from_pinned| {
                var steps: Steps = .{ .arena = arena };
                var tokens: std.ArrayList(u32) = .empty;
                defer tokens.deinit(gpa);
                const truncated = if (from_pinned)
                    try transcriber.decodeFeatures(pinned, frames, prompt, &tokens, steps.observer())
                else
                    try transcriber.decodeSamples(pcm, prompt, &tokens, steps.observer());
                const label = try std.fmt.allocPrint(arena, "decode {s}{s}", .{ key, if (from_pinned) "" else " (samples)" });
                try check.compareSteps(label, steps.logits.items, tokens.items, truncated, ids, top, logits_bound);
                if (pins) |p| try p.holdSteps(&check, label, clip.name, key, steps.logits.items);
                // The prompt, the ids and the text as the authors' generate gave them.
                const decode = clip.decodes.map.get(key) orelse return error.MissingFixture;
                const prompt_ids = model.promptIds(prompt);
                const text = try transcribe.textOf(arena, &model.table, tokens.items);
                const same = std.mem.eql(u32, &prompt_ids, decode.prompt) and decode.ids.len == tokens.items.len + 1 and
                    std.mem.eql(u32, decode.ids[0..tokens.items.len], tokens.items) and std.mem.eql(u8, text, decode.text);
                if (!same) {
                    check.failed = true;
                    std.debug.print("    \"{s}\", the authors' \"{s}\"  DIFFERS\n", .{ text, decode.text });
                } else if (from_pinned) std.debug.print("    \"{s}\" as the authors'\n", .{text});
            }
        }
    }
    if (part == .all and transcriber.run == .cpu) try checkTimes(&check, index, &transcriber, pins);
    if (transcriber.run == .metal) try checkFullChunk(&check, &transcriber, index.clips, part);
    if (check.failed) return error.CheckFailed;
    std.debug.print("ok\n", .{});
}

/// What one clip gives on a transcriber: each stage's rows and, unless only
/// the encoder is checked, the tokens and every step's logits.
const Outcome = struct {
    recorder: Recorder,
    steps: Steps,
    tokens: std.ArrayList(u32) = .empty,
    truncated: bool = false,

    fn of(arena: std.mem.Allocator, transcriber: *transcribe.Transcriber, features: []const f32, frames: usize, part: Part) !Outcome {
        var self: Outcome = .{ .recorder = .{ .arena = arena }, .steps = .{ .arena = arena } };
        const out = try arena.alloc(f32, encoder_mod.rowsFor(frames) * cohere.decoder_width);
        if (part != .decoder) try encode(transcriber, features, frames, out, self.recorder.observer());
        // `decodeFeatures` allocates the tokens with the transcriber's allocator.
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(transcriber.gpa);
        if (part != .encoder) self.truncated = try transcriber.decodeFeatures(features, frames, .{}, &tokens, self.steps.observer());
        try self.tokens.appendSlice(arena, tokens.items);
        return self;
    }

    /// Bit for bit.
    fn same(self: *const Outcome, other: *const Outcome) bool {
        if (self.recorder.stages.size != other.recorder.stages.size or self.steps.logits.items.len != other.steps.logits.items.len or
            self.truncated != other.truncated or !std.mem.eql(u32, self.tokens.items, other.tokens.items)) return false;
        for (self.steps.logits.items, other.steps.logits.items) |a, b| if (!std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b))) return false;
        var it = self.recorder.stages.iterator();
        while (it.next()) |e| {
            const b = other.recorder.stages.get(e.key_ptr.*) orelse return false;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(e.value_ptr.*), std.mem.sliceAsBytes(b))) return false;
        }
        return true;
    }
};

/// The longest chunk, the clips' samples repeated to `chunk_samples`, against
/// the CPU: every stage's rows and every token. The first clip runs on the
/// plan before it and after it, and must not change.
fn checkFullChunk(check: *Check, transcriber: *transcribe.Transcriber, clips: []const Clip, part: Part) !void {
    const arena = check.arena;
    const samples = try fullChunk(check, clips);
    const short = try featuresOf(arena, transcriber, try readClip(check, clips[0]));
    const long = try featuresOf(arena, transcriber, samples);
    const frames = long.len / mel.filters;
    const rows = encoder_mod.rowsFor(frames);
    if (rows != transcribe.max_rows) return error.ClipMismatch;
    std.debug.print("full chunk: {d} samples, {d} mel frames, {d} rows (auto)\n", .{ samples.len, frames, rows });

    const before: Outcome = try .of(arena, transcriber, short, short.len / mel.filters, part);
    var got: Outcome = try .of(arena, transcriber, long, frames, part);
    const after: Outcome = try .of(arena, transcriber, short, short.len / mel.filters, part);

    var cpu: transcribe.Transcriber = try .init(transcriber.gpa, check.io, transcriber.model, .cpu);
    defer cpu.deinit();
    var want: Outcome = try .of(arena, &cpu, long, frames, part);
    if (part != .decoder) try checkStages(check, &got.recorder, &want.recorder);
    if (part != .encoder) {
        const a = got.tokens.items;
        const b = want.tokens.items;
        const differs = std.mem.findDiff(u32, a, b);
        if (differs) |s| {
            check.failed = true;
            std.debug.print("  {s:<22} token {d} of {d}  DIFFERS from the CPU's\n", .{ "decode auto", s, b.len });
        } else if (got.truncated != want.truncated) {
            check.failed = true;
            std.debug.print("  {s:<22} truncated {}, the CPU's {}  DIFFERS\n", .{ "decode auto", got.truncated, want.truncated });
        } else std.debug.print("  {s:<22} {d} tokens as the CPU's\n", .{ "decode auto", b.len });
        // Equal tokens, so equal inputs: every step's whole row compares.
        if (differs == null and got.truncated == want.truncated) {
            var stats: Stats = .{};
            for (got.steps.logits.items, want.steps.logits.items) |g, w| stats.add(g, w);
            check.report("decode auto", stats, device_bound);
        }
    }
    const unchanged = before.same(&after);
    if (!unchanged) check.failed = true;
    std.debug.print("  {s} after it: {d} stages, {d} steps {s}\n", .{ clips[0].name, after.recorder.stages.size, after.steps.logits.items.len, if (unchanged) "bit for bit as before" else "CHANGED" });
}

/// The clips' samples repeated to `chunk_samples`.
fn fullChunk(check: *Check, clips: []const Clip) ![]const f32 {
    const samples = try check.arena.alloc(f32, transcribe.chunk_samples);
    var filled: usize = 0;
    var next: usize = 0;
    while (filled < samples.len) : (next += 1) {
        const pcm = try readClip(check, clips[next % clips.len]);
        const n = @min(pcm.len, samples.len - filled);
        @memcpy(samples[filled..][0..n], pcm[0..n]);
        filled += n;
    }
    return samples;
}

/// The normalized log-mel rows of `pcm`.
fn featuresOf(arena: std.mem.Allocator, transcriber: *const transcribe.Transcriber, pcm: []const f32) ![]const f32 {
    const frames = Spec.frameCount(pcm.len);
    const features = try arena.alloc(f32, frames * mel.filters);
    try transcriber.bank.features(pcm, features);
    try mel.normalize(features, frames);
    return features;
}

/// Every row of every stage against the CPU's, under `device_bound`; prints
/// the worst stage.
fn checkStages(check: *Check, got: *const Recorder, want: *const Recorder) !void {
    if (want.stages.size == 0 or got.stages.size != want.stages.size) return error.StageNotTraced;
    var worst: ?struct { name: []const u8, stats: Stats } = null;
    var it = want.stages.iterator();
    while (it.next()) |e| {
        var stats: Stats = .{};
        const rows = got.stages.get(e.key_ptr.*) orelse return error.StageNotTraced;
        if (rows.len != e.value_ptr.len) return error.ClipMismatch;
        stats.add(rows, e.value_ptr.*);
        if (!(stats.scaled() <= if (worst) |w| w.stats.scaled() else 0)) worst = .{ .name = e.key_ptr.*, .stats = stats };
        if (check_stats.exceeds(stats.scaled(), device_bound.max) or check_stats.exceeds(stats.rms(), device_bound.rms)) check.failed = true;
    }
    if (worst) |w| check.report(try std.fmt.allocPrint(check.arena, "CPU's, worst {s}", .{w.name}), w.stats, device_bound);
}

/// `times.json`: the authors' words (`cohere-trace.py --times`).
const Times = struct {
    clips: []const TimesClip,
    labels: []const struct { language: ?[]const u8, text: []const u8, words: []const struct { text: []const u8, labels: []const u32 } },
};
const TimesClip = struct {
    name: []const u8,
    wav: []const u8,
    wav_sha256: []const u8,
    samples: usize,
    /// Texts the clip does not say, aligned to it: more labels than rows.
    given: []const struct { text: []const u8, source: alignment.Source, words: []const TimedWord, path: ?Path = null } = &.{},
    prompts: std.json.ArrayHashMap(struct { text: []const u8, words: []const TimedWord }),
};
/// The authors' CTC path of a text whose rows are cut in `steps`: their F32
/// log probabilities, a row of `columns` (labels, the blank last) each 80 ms,
/// and `forced_align`'s span of each label, in steps.
const Path = struct { columns: []const u32, steps: usize, log_probs: []const []const f32, spans: []const [2]u32 };
const TimedWord = struct { text: []const u8, labels: []const u32, start: i64, end: i64 };

/// How far a pinned clip's word may start or end from the authors', in 10 ms
/// frames: on the Q8_0 file none does (2026-12-15).
const times_bound = 0;
/// The same for Metal from the CPU over other audio.
const device_times_bound = 1;

fn readTimes(check: *Check) !Times {
    const text = try std.Io.Dir.cwd().readFileAlloc(check.io, try std.fs.path.join(check.arena, &.{ check.fixtures, "times.json" }), check.arena, .limited(16 << 20));
    return std.json.parseFromSliceLeaky(Times, check.arena, text, .{ .ignore_unknown_fields = true });
}

/// The words: the labels of the pinned texts, the two heads' logits from the
/// pinned features, and every clip's words and times from its samples.
fn checkTimes(check: *Check, index: Index, transcriber: *transcribe.Transcriber, pins: ?Pins) !void {
    const arena = check.arena;
    const model = transcriber.model;
    var timing = try model.timing(transcriber.gpa, check.io);
    defer timing.deinit();
    const times = try readTimes(check);
    if (times.clips.len == 0 or times.labels.len == 0) return error.NoClips;

    var labelled: usize = 0;
    for (times.labels) |want| {
        const prompt: transcribe.Prompt = .{ .language = if (want.language) |l| model.names.language(l) orelse return error.ClipMismatch else null };
        const words = try timing.labeler.words(arena, want.text, model.spaced(prompt, want.text));
        var n: usize = 0;
        for (words) |w| {
            if (w.labels.len == 0) continue;
            if (n < want.words.len and std.mem.eql(u8, w.text, want.words[n].text) and std.mem.eql(u32, w.labels, want.words[n].labels)) {
                n += 1;
                continue;
            }
            check.failed = true;
            std.debug.print("  \"{s}\": word {d} is \"{s}\" {any}, the authors' \"{s}\" {any}  DIFFERS\n", .{ want.text, n, w.text, w.labels, if (n < want.words.len) want.words[n].text else "", if (n < want.words.len) want.words[n].labels else &.{} });
            break;
        } else if (n != want.words.len) {
            check.failed = true;
            std.debug.print("  \"{s}\": {d} labelled words, the authors' {d}  DIFFERS\n", .{ want.text, n, want.words.len });
        }
        labelled += n;
    }
    std.debug.print("labels: {d} words of {d} texts\n", .{ labelled, times.labels.len });

    const metal = transcriber.run == .metal;
    var cpu: ?transcribe.Transcriber = if (metal) try .init(transcriber.gpa, check.io, model, .cpu) else null;
    defer if (cpu) |*t| t.deinit();
    for (index.clips) |clip| {
        std.debug.print("{s}: the heads from the pinned features\n", .{clip.name});
        const features = (try check.read(try find(clip, "features")))[0 .. clip.valid_frames * mel.filters];
        const got: HeadLogits = try .of(arena, transcriber, &timing, features, clip.valid_frames);
        const ids = try check.readIds(try find(clip, "ctc_top_ids"));
        const top = try check.read(try find(clip, "ctc_top_logits"));
        if (ids.len != top.len or ids.len % clip.rows != 0) return error.UnsupportedFixture;
        var ctc: Stats = .{};
        const k = ids.len / clip.rows;
        for (ids, top, 0..) |id, want, i| ctc.add(&.{got.ctc[i / k * cohere.ctc_classes + id]}, &.{want});
        check.report("ctc, five largest", ctc, heads_bound);
        var stats: Stats = .{};
        stats.add(got.boundary, (try check.read(try find(clip, "boundary")))[0..got.boundary.len]);
        check.report("boundary", stats, heads_bound);
        if (pins) |p| try p.holdHeads(check, clip.name, got);
        if (cpu) |*t| got.compare(check, try .of(arena, t, &timing, features, clip.valid_frames));
    }
    // Before the clips' words, so that they follow the longest chunk.
    if (cpu) |*t| try checkFullTimes(check, transcriber, t, &timing, index.clips);

    transcriber.timing = &timing;
    defer transcriber.timing = null;
    for (times.clips) |clip| {
        const pcm = try readWav(check, clip.wav, clip.wav_sha256, clip.samples);
        for (clip.prompts.map.keys(), clip.prompts.map.values()) |key, want| {
            const prompt: transcribe.Prompt = .{ .language = if (std.mem.eql(u8, key, "auto")) null else model.names.language(key) orelse return error.ClipMismatch };
            const got = try transcriber.transcribe(arena, pcm, prompt);
            if (got.chunks.len != 1) return error.ClipMismatch;
            const aligned = got.chunks[0].aligned orelse return error.ClipMismatch;
            compareWords(check, try std.fmt.allocPrint(arena, "{s} {s}", .{ clip.name, key }), aligned, .boundary, "the authors'", want.words, std.mem.eql(u8, got.text, want.text), times_bound);
            if (pins) |p| try p.holdWords(check, clip.name, key, try timedWords(arena, aligned));
        }
        for (clip.given, 0..) |want, i| {
            // The clip's rows are those of the last transcription.
            const aligned = try timing.alignText(arena, want.text, true);
            if (want.path) |path| try checkPath(check, arena, path, aligned.words, want.words, @intCast(timing.frames));
            compareWords(check, try std.fmt.allocPrint(arena, "{s} given {d} ({s})", .{ clip.name, i, @tagName(want.source) }), aligned, want.source, "the authors'", want.words, true, times_bound);
            if (want.source != .boundary) continue;
            if (pins) |p| try p.holdWords(check, clip.name, try givenName(arena, i), try timedWords(arena, aligned));
        }
    }
}

/// Block 8's rows of a chunk, the CTC head's logits of every class from them,
/// computed on the CPU whatever encoded the chunk, and the boundary head's.
const HeadLogits = struct {
    block8: []const f32,
    ctc: []const f32,
    boundary: []const f32,

    fn of(arena: std.mem.Allocator, transcriber: *transcribe.Transcriber, timing: *heads_mod.Timing, features: []const f32, frames: usize) !HeadLogits {
        const rows = encoder_mod.rowsFor(frames);
        const ctc = try arena.alloc(f32, rows * cohere.ctc_classes);
        switch (transcriber.run) {
            .cpu => |*r| {
                const out = try arena.alloc(f32, rows * cohere.decoder_width);
                try r.encoder.encode(features, frames, out, try timing.watch(features, frames));
                const boundary = try arena.alloc(f32, frames * 2);
                try timing.heads.ctcLogits(timing.block8.items, ctc);
                try timing.heads.boundaryLogits(timing.block18.items, features, frames, boundary);
                return .{ .block8 = try arena.dupe(f32, timing.block8.items), .ctc = ctc, .boundary = boundary };
            },
            .metal => |plan| {
                try plan.openHeads(&transcriber.model.binding);
                plan.timed = true;
                defer plan.timed = false;
                try plan.encode(0, features, frames, null);
                const s = plan.times.?.scored(0, frames);
                try timing.heads.ctcLogits(s.block8, ctc);
                return .{ .block8 = try arena.dupe(f32, s.block8), .ctc = ctc, .boundary = try arena.dupe(f32, s.boundary) };
            },
        }
    }

    /// The CTC logits, a row of every class each.
    fn ctcRows(self: HeadLogits, arena: std.mem.Allocator) ![]const []const f32 {
        const rows = try arena.alloc([]const f32, self.ctc.len / cohere.ctc_classes);
        for (rows, 0..) |*row, r| row.* = self.ctc[r * cohere.ctc_classes ..][0..cohere.ctc_classes];
        return rows;
    }

    /// Every value against the CPU's.
    fn compare(self: HeadLogits, check: *Check, want: HeadLogits) void {
        for ([_][]const u8{ "CPU's block 8", "ctc from each", "CPU's boundary" }, [_][]const f32{ self.block8, self.ctc, self.boundary }, [_][]const f32{ want.block8, want.ctc, want.boundary }) |label, g, w| {
            var stats: Stats = .{};
            stats.add(g, w);
            check.report(label, stats, device_bound);
        }
    }
};

/// `q8_0.json`: what a CPU run of the Q8_0 file gives from each clip's pinned
/// features, and its word times from the samples. The file they come from is
/// named there; `--pin` writes it.
const Pins = struct {
    source: []const u8,
    sha256: []const u8,
    clips: []const struct { name: []const u8, decodes: []const Decoded, ctc: Top, boundary: []const f64 },
    /// Without the times kept from the CTC head, which rounding alone moves
    /// (`compareWords`).
    words: []const Words,

    const largest = 5;

    const Decoded = struct { language: []const u8, steps: Top };
    /// The `largest` largest logits of each row, largest first, to 1e-4.
    const Top = struct {
        ids: []const u32,
        logits: []const f64,

        fn of(arena: std.mem.Allocator, rows: []const []const f32) !Top {
            const ids = try arena.alloc(u32, rows.len * largest);
            const logits = try arena.alloc(f64, ids.len);
            for (rows, 0..) |row, r| for (0..largest) |k| {
                const taken = ids[r * largest ..][0..k];
                var best: ?usize = null;
                for (row, 0..) |v, id| {
                    if (std.mem.indexOfScalar(u32, taken, @intCast(id)) == null and (best == null or v > row[best.?])) best = id;
                }
                ids[r * largest + k] = @intCast(best.?);
                logits[r * largest + k] = rounded(row[best.?]);
            };
            return .{ .ids = ids, .logits = logits };
        }

        /// Each row relative to its own largest, so that a quiet row counts.
        fn hold(self: Top, check: *Check, label: []const u8, rows: []const []const f32, bound: Bound) !void {
            if (self.ids.len != self.logits.len or self.ids.len % largest != 0) return error.UnsupportedFixture;
            var max: check_stats.Worst = .{};
            var rms: check_stats.Worst = .{};
            if (rows.len * largest == self.ids.len) for (rows, 0..) |row, r| {
                var stats: Stats = .{};
                for (self.ids[r * largest ..][0..largest], self.logits[r * largest ..][0..largest]) |id, logit| {
                    if (id >= row.len) return error.UnsupportedFixture;
                    stats.add(&.{row[id]}, &.{@floatCast(logit)});
                }
                max.observe(stats.scaled());
                rms.observe(stats.rms());
            };
            const good = max.count > 0 and max.within(bound.max) and rms.within(bound.rms);
            if (!good) check.failed = true;
            std.debug.print("  {s}: the pinned logits of {d} rows, worst row {e:.2} (bound {e:.1}), rel RMS {e:.2} (bound {e:.1}){s}\n", .{ label, max.count, max.shown(), bound.max, rms.shown(), bound.rms, if (good) "" else "  OVER" });
        }
    };
    /// Start and end in 10 ms frames; `run` is the prompt's language, or a
    /// given text's `givenName`.
    const Words = struct { clip: []const u8, run: []const u8, times: []const [2]i64 };

    fn rounded(v: f32) f64 {
        return @round(@as(f64, v) * 1e4) / 1e4;
    }

    fn holdSteps(self: Pins, check: *Check, label: []const u8, name: []const u8, language: []const u8, steps: []const []const f32) !void {
        for (self.clips) |clip| if (std.mem.eql(u8, clip.name, name)) {
            for (clip.decodes) |d| if (std.mem.eql(u8, d.language, language)) return d.steps.hold(check, label, steps, pinned_logits_bound);
        };
        return error.MissingFixture;
    }

    fn holdHeads(self: Pins, check: *Check, name: []const u8, got: HeadLogits) !void {
        for (self.clips) |clip| if (std.mem.eql(u8, clip.name, name)) {
            try clip.ctc.hold(check, "ctc", try got.ctcRows(check.arena), pinned_ctc_bound);
            if (clip.boundary.len != got.boundary.len) return error.UnsupportedFixture;
            var stats: Stats = .{};
            for (got.boundary, clip.boundary) |g, w| stats.add(&.{g}, &.{@floatCast(w)});
            return check.report("boundary, pinned", stats, pinned_boundary_bound);
        };
        return error.MissingFixture;
    }

    fn holdWords(self: Pins, check: *Check, name: []const u8, run: []const u8, words: []const TimedWord) !void {
        for (self.words) |pinned| if (std.mem.eql(u8, pinned.clip, name) and std.mem.eql(u8, pinned.run, run)) {
            var same = words.len == pinned.times.len;
            if (same) for (words, pinned.times) |w, t| {
                if (w.start != t[0] or w.end != t[1]) same = false;
            };
            if (!same) {
                check.failed = true;
                std.debug.print("  {s} {s}: not the pinned word times  DIFFERS\n", .{ name, run });
            }
            return;
        };
        return error.MissingFixture;
    }
};

fn givenName(arena: std.mem.Allocator, index: usize) ![]const u8 {
    return std.fmt.allocPrint(arena, "given {d}", .{index});
}

/// Writes the `Pins` of the transcriber's file to the standard output.
fn writePins(check: *Check, index: Index, transcriber: *transcribe.Transcriber, path: []const u8) !void {
    if (transcriber.run != .cpu) return error.PinsAreTheCpus;
    const arena = check.arena;
    const model = transcriber.model;
    var timing = try model.timing(transcriber.gpa, check.io);
    defer timing.deinit();
    const Clips = @typeInfo(@FieldType(Pins, "clips")).pointer.child;
    var clips: std.ArrayList(Clips) = .empty;
    for (index.clips) |clip| {
        const features = (try check.read(try find(clip, "features")))[0 .. clip.valid_frames * mel.filters];
        var decodes: std.ArrayList(Pins.Decoded) = .empty;
        for ([_][]const u8{ clip.language, "auto" }) |key| {
            const prompt: transcribe.Prompt = .{ .language = if (std.mem.eql(u8, key, "auto")) null else model.names.language(key) orelse return error.ClipMismatch };
            var steps: Steps = .{ .arena = arena };
            var tokens: std.ArrayList(u32) = .empty;
            defer tokens.deinit(transcriber.gpa);
            _ = try transcriber.decodeFeatures(features, clip.valid_frames, prompt, &tokens, steps.observer());
            try decodes.append(arena, .{ .language = key, .steps = try .of(arena, steps.logits.items) });
        }
        const heads: HeadLogits = try .of(arena, transcriber, &timing, features, clip.valid_frames);
        const boundary = try arena.alloc(f64, heads.boundary.len);
        for (boundary, heads.boundary) |*to, from| to.* = Pins.rounded(from);
        try clips.append(arena, .{ .name = clip.name, .decodes = decodes.items, .ctc = try .of(arena, try heads.ctcRows(arena)), .boundary = boundary });
    }
    var words: std.ArrayList(Pins.Words) = .empty;
    transcriber.timing = &timing;
    defer transcriber.timing = null;
    for ((try readTimes(check)).clips) |clip| {
        const pcm = try readWav(check, clip.wav, clip.wav_sha256, clip.samples);
        for (clip.prompts.map.keys()) |key| {
            const prompt: transcribe.Prompt = .{ .language = if (std.mem.eql(u8, key, "auto")) null else model.names.language(key) orelse return error.ClipMismatch };
            const got = try transcriber.transcribe(arena, pcm, prompt);
            try words.append(arena, .{ .clip = clip.name, .run = key, .times = try pairs(arena, got.chunks[0].aligned orelse return error.ClipMismatch) });
        }
        for (clip.given, 0..) |given, i| {
            if (given.source != .boundary) continue;
            try words.append(arena, .{ .clip = clip.name, .run = try givenName(arena, i), .times = try pairs(arena, try timing.alignText(arena, given.text, true)) });
        }
    }
    const file = model.mapped.view().file;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(file, &digest, .{});
    var buffer: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(check.io, &buffer);
    try std.json.Stringify.value(Pins{ .source = std.fs.path.basename(path), .sha256 = &std.fmt.bytesToHex(digest, .lower), .clips = clips.items, .words = words.items }, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
}

fn pairs(arena: std.mem.Allocator, aligned: alignment.Aligned) ![]const [2]i64 {
    const timed = try timedWords(arena, aligned);
    const out = try arena.alloc([2]i64, timed.len);
    for (out, timed) |*p, w| p.* = .{ w.start, w.end };
    return out;
}

/// The longest chunk on Metal: block 8's rows, the boundary head's logits and
/// the words the CPU's, and the transcript bit for bit what it is without them.
fn checkFullTimes(check: *Check, transcriber: *transcribe.Transcriber, cpu: *transcribe.Transcriber, timing: *heads_mod.Timing, clips: []const Clip) !void {
    const arena = check.arena;
    const samples = try fullChunk(check, clips);
    const features = try featuresOf(arena, transcriber, samples);
    const frames = features.len / mel.filters;
    std.debug.print("full chunk: {d} mel frames, {d} rows (auto)\n", .{ frames, encoder_mod.rowsFor(frames) });
    const got: HeadLogits = try .of(arena, transcriber, timing, features, frames);
    got.compare(check, try .of(arena, cpu, timing, features, frames));

    const plain: Outcome = try .of(arena, transcriber, features, frames, .decoder);
    transcriber.timing = timing;
    defer transcriber.timing = null;
    const timed: Outcome = try .of(arena, transcriber, features, frames, .decoder);
    const unchanged = plain.same(&timed);
    if (!unchanged) check.failed = true;
    std.debug.print("  with the heads: {d} steps {s}\n", .{ timed.steps.logits.items.len, if (unchanged) "bit for bit as without" else "CHANGED" });

    const words = (try transcriber.transcribe(arena, samples, .{})).chunks[0];
    cpu.timing = timing;
    defer cpu.timing = null;
    const want = (try cpu.transcribe(arena, samples, .{})).chunks[0];
    const reference = want.aligned orelse return error.ClipMismatch;
    compareWords(check, "full chunk", words.aligned orelse return error.ClipMismatch, reference.source, "the CPU's", try timedWords(arena, reference), std.mem.eql(u8, words.text, want.text), device_times_bound);
}

fn sourceName(aligned: alignment.Aligned) []const u8 {
    return if (aligned.source) |s| @tagName(s) else "no labels";
}

/// Whether two alignments hold the same words at the same frames.
fn sameWords(a: alignment.Aligned, b: alignment.Aligned) bool {
    if (a.source != b.source or a.words.len != b.words.len) return false;
    for (a.words, b.words) |x, y| if (!std.mem.eql(u8, x.text, y.text) or !std.mem.eql(u32, x.labels, y.labels) or !std.meta.eql(x.time, y.time)) return false;
    return true;
}

/// The words that have a time.
fn timedWords(arena: std.mem.Allocator, aligned: alignment.Aligned) ![]const TimedWord {
    var out: std.ArrayList(TimedWord) = .empty;
    for (aligned.words) |w| if (w.time) |t| try out.append(arena, .{ .text = w.text, .labels = w.labels, .start = t.start, .end = t.end });
    return out.items;
}

/// `viterbi` on the authors' own log probabilities: every label's span theirs,
/// and the words' times cut from those theirs too.
fn checkPath(check: *Check, arena: std.mem.Allocator, want: Path, words: []const alignment.Word, timed: []const TimedWord, frames: u32) !void {
    var labels: std.ArrayList(u32) = .empty;
    for (words) |w| try labels.appendSlice(arena, w.labels);
    if (want.spans.len != labels.items.len or timed.len == 0 or want.columns.len == 0) return error.UnsupportedFixture;
    const scores = try arena.alloc(f32, want.log_probs.len * (labels.items.len + 1));
    for (want.log_probs, 0..) |from, r| {
        if (from.len != want.columns.len) return error.UnsupportedFixture;
        const to = scores[r * (labels.items.len + 1) ..][0 .. labels.items.len + 1];
        for (to[0..labels.items.len], labels.items) |*s, label| s.* = from[std.mem.indexOfScalar(u32, want.columns, label) orelse return error.UnsupportedFixture];
        to[labels.items.len] = from[from.len - 1];
    }
    var same = alignment.stepsPerRow(want.log_probs.len, labels.items) == want.steps;
    const path = try alignment.viterbi(arena, scores, want.log_probs.len, want.steps, labels.items);
    var moved: usize = 0;
    for (path, want.spans) |got, span| moved += @intFromBool(got.start != span[0] or got.end != span[1]);
    const spans = try alignment.wordSpans(arena, words, path, @intCast(cohere.subsampling_factor / want.steps));
    if (spans.len != timed.len) return error.UnsupportedFixture;
    for (spans, timed) |anchor, w| {
        const got = anchor.within(frames);
        if (got.start != w.start or got.end != w.end) same = false;
    }
    same = same and moved == 0;
    if (!same) check.failed = true;
    std.debug.print("  the authors' log probabilities: {d} labels on {d} rows cut in {d}, {d} moved (bound 0){s}\n", .{ path.len, want.log_probs.len, want.steps, moved, if (same) "" else "  DIFFERS" });
}

/// Aligned words against `whose`, the authors' or the CPU's: texts and labels exactly, times
/// within `bound`. Times kept from the CTC head on rows cut in two are
/// held to their order alone: the halves of a row score the same, so noise
/// of 1e-7 on the logits moves the authors' own by hundreds of milliseconds
/// (`checkPath` pins them). `same_text`: the transcript was theirs.
fn compareWords(check: *Check, label: []const u8, got: alignment.Aligned, source: ?alignment.Source, whose: []const u8, want: []const TimedWord, same_text: bool, bound: u64) void {
    const ordered_only = source == .ctc;
    var last: u32 = 0;
    var worst: u64 = 0;
    var moved: usize = 0;
    var n: usize = 0;
    var same = same_text and got.source == source;
    for (got.words) |w| {
        const time = w.time orelse {
            if (w.unaligned() and source != .none) same = false;
            continue;
        };
        if (n == want.len or !std.mem.eql(u8, w.text, want[n].text) or !std.mem.eql(u32, w.labels, want[n].labels)) {
            same = false;
            break;
        }
        if (time.start < last or time.end < time.start) same = false;
        last = time.end;
        n += 1;
        if (ordered_only) continue;
        const theirs = want[n - 1];
        const off = @max(@abs(time.start - theirs.start), @abs(time.end - theirs.end));
        moved += @intFromBool(off > 0);
        if (off > bound) std.debug.print("    \"{s}\" {d}-{d}, {s} {d}-{d}\n", .{ w.text, time.start, time.end, whose, theirs.start, theirs.end });
        worst = @max(worst, off);
    }
    if (n != want.len) same = false;
    const bad = !same or worst > bound;
    if (bad) check.failed = true;
    const verdict = if (!same) "  DIFFERS" else if (bad) "  OVER" else "";
    if (ordered_only)
        std.debug.print("  {s}: {d} of {d} words {s}, in order{s}\n", .{ label, n, want.len, whose, verdict })
    else
        std.debug.print("  {s}: {d} of {d} words {s}, {d} moved, at most {d} frames (bound {d}){s}\n", .{ label, n, want.len, whose, moved, worst, bound, verdict });
}

/// What the words cost: each clip transcribed with and without them, the
/// encoder's command buffer with and without the heads on Metal, and for the
/// last chunk the alignment and, on the CPU, each head. Best of five.
fn benchmarkTimes(arena: std.mem.Allocator, io: std.Io, transcriber: *transcribe.Transcriber, clips: []const Timed, only: ?usize) !void {
    const gpa = transcriber.gpa;
    const model = transcriber.model;
    const started = std.Io.Clock.awake.now(io);
    var timing = try model.timing(gpa, io);
    defer timing.deinit();
    std.debug.print("vocabularies read in {d:.1} ms\n", .{elapsedMs(io, started)});
    defer transcriber.timing = null;
    for (clips) |clip| {
        const prompt = try promptOf(model, clip.language);
        const spans = try transcribe.split(arena, clip.samples);
        if (transcriber.run == .metal and spans.len > 1) {
            for ([_]usize{ 1, 2, 4, 8 }) |size| {
                if (only) |o| if (o != size) continue;
                for ([_]?*heads_mod.Timing{ null, &timing }) |t| {
                    transcriber.timing = t;
                    try benchmarkGroups(io, transcriber, clip, spans, prompt, size, 5);
                }
            }
            continue;
        }
        // Without the words, then with them.
        var whole: [2]f64 = @splat(std.math.inf(f64));
        var encoder: [2]f64 = @splat(std.math.inf(f64));
        var gpu: [2]f64 = @splat(std.math.inf(f64));
        var aligned = std.math.inf(f64);
        var ctc = std.math.inf(f64);
        var boundary = std.math.inf(f64);
        var words: usize = 0;
        for (0..5) |_| {
            var each: std.heap.ArenaAllocator = .init(gpa);
            defer each.deinit();
            const scratch = each.allocator();
            var last: transcribe.Chunk = undefined;
            for (0..2) |i| {
                transcriber.timing = if (i == 0) null else &timing;
                if (transcriber.run == .metal) transcriber.run.metal.stats = .{};
                const t0 = std.Io.Clock.awake.now(io);
                const result = try transcriber.transcribe(scratch, clip.samples, prompt);
                whole[i] = @min(whole[i], elapsedMs(io, t0));
                last = result.chunks[result.chunks.len - 1];
                if (transcriber.run == .metal) {
                    encoder[i] = @min(encoder[i], nsToMs(transcriber.run.metal.stats.encoder_ns));
                    gpu[i] = @min(gpu[i], transcriber.run.metal.stats.encoder_gpu * 1000);
                }
            }
            var t0 = std.Io.Clock.awake.now(io);
            const again = try timing.alignText(scratch, last.text, model.spaced(prompt, last.text));
            aligned = @min(aligned, elapsedMs(io, t0));
            words = again.words.len;
            if (transcriber.run != .cpu) continue;
            var labels: std.ArrayList(u32) = .empty;
            for (again.words) |w| try labels.appendSlice(scratch, w.labels);
            t0 = std.Io.Clock.awake.now(io);
            _ = try timing.heads.labelScores(scratch, timing.block8.items, labels.items);
            ctc = @min(ctc, elapsedMs(io, t0));
            const logits = try scratch.alloc(f32, timing.frames * 2);
            t0 = std.Io.Clock.awake.now(io);
            try timing.heads.boundaryLogits(timing.block18.items, timing.features.items, timing.frames, logits);
            boundary = @min(boundary, elapsedMs(io, t0));
        }
        std.debug.print("{s}: {d:.2} s transcribed in {d:.1} ms, with words {d:.1} ms ({d:.1} % more); its last chunk's {d} words: ", .{ clip.name, @as(f64, @floatFromInt(clip.samples.len)) / mel.sample_rate, whole[0], whole[1], (whole[1] / whole[0] - 1) * 100, words });
        if (transcriber.run == .metal)
            std.debug.print("encoder {d:.1} ms ({d:.1} GPU), with the heads {d:.1} ({d:.1} GPU), labels and alignment {d:.2} ms\n", .{ encoder[0], gpu[0], encoder[1], gpu[1], aligned })
        else
            std.debug.print("labels, heads and alignment {d:.1} ms, the CTC head {d:.1}, the boundary head {d:.1}\n", .{ aligned, ctc, boundary });
    }
}

/// The front end against the pinned features, each encoder stage from the
/// pinned features, and the projector from nuclis's own.
fn checkEncoder(check: *Check, transcriber: *transcribe.Transcriber, clip: Clip, pcm: []const f32, frames: usize, pinned: []const f32) !void {
    const arena = check.arena;
    const features = try arena.alloc(f32, pinned.len);
    try transcriber.bank.features(pcm, features);
    try mel.normalize(features, frames);
    var feature_stats: Stats = .{};
    feature_stats.add(features, pinned);
    check.report("features", feature_stats, features_bound);

    // From the pinned features: each stage alone.
    var recorder: Recorder = .{ .arena = arena };
    const out = try arena.alloc(f32, clip.rows * cohere.decoder_width);
    try encode(transcriber, pinned, frames, out, recorder.observer());
    const metal = transcriber.run == .metal;
    for (stages) |stage| {
        const array = try find(clip, stage.trace);
        const rows = array.rows orelse return error.UnsupportedFixture;
        const want = try check.read(array);
        if (want.len != rows.len * stage.width) return error.UnsupportedFixture;
        var stats: Stats = .{};
        stats.add(try recorder.pick(stage.shown, rows, stage.width), want);
        check.report(stage.trace, stats, stage_bound);
    }
    if (metal) {
        var reference: Recorder = .{ .arena = arena };
        var encoder: encoder_mod.Encoder = try .init(arena, check.io, transcriber.model.view(), &transcriber.model.binding);
        try encoder.encode(pinned, frames, out, reference.observer());
        try checkStages(check, &recorder, &reference);
    }

    // From nuclis's own features: the front end's error carried through.
    var own: Recorder = .{ .arena = arena };
    try encode(transcriber, features, frames, out, own.observer());
    const array = try find(clip, "projector");
    var stats: Stats = .{};
    stats.add(try own.pick("projector", array.rows.?, cohere.decoder_width), try check.read(array));
    check.report("projector (own features)", stats, stage_bound);
}

/// The encoder on the transcriber's backend; `out` gets the projector's rows.
fn encode(transcriber: *transcribe.Transcriber, features: []const f32, frames: usize, out: []f32, observer: ?encoder_mod.Observer) !void {
    switch (transcriber.run) {
        .cpu => |*r| try r.encoder.encode(features, frames, out, observer),
        .metal => |plan| {
            try plan.encode(0, features, frames, observer);
            @memcpy(out, plan.projected.floats()[0..out.len]);
        },
    }
}

const Part = enum { all, encoder, decoder, times };

const Spec = mel.Spec.cohere;

fn readClip(check: *Check, clip: Clip) ![]const f32 {
    return readWav(check, clip.wav, clip.wav_sha256, clip.samples);
}

/// A clip's samples, its WAV's digest checked against the index.
fn readWav(check: *Check, name: []const u8, sha256: []const u8, samples: usize) ![]const f32 {
    const path = try std.fs.path.join(check.arena, &.{ check.fixtures, name });
    const wav = try std.Io.Dir.cwd().readFileAlloc(check.io, path, check.arena, .limited(16 << 20));
    try expectDigest(wav, sha256, path);
    const pcm = try audio.audio.decodeWav(check.arena, wav, std.math.maxInt(u32));
    if (pcm.samples.len != samples) return error.ClipMismatch;
    return pcm.samples;
}

const BenchOptions = struct {
    language: ?[]const u8 = null,
    /// Decoder steps per command buffer; the plan's own by default.
    steps: ?usize = null,
    profile: bool = false,
    capture: ?[]const u8 = null,
    /// The length of `--batch`'s joined recording; 0 for none.
    minutes: usize = 0,
    /// The bench's only group size; null for 1, 2, 4 and 8.
    group: ?usize = null,
    /// The encoder's Q8_0 products on the half tile.
    half: bool = false,
};
const Timed = struct { name: []const u8, samples: []const f32, language: ?[]const u8 };

/// Appends the .flac and .wav files of `dir`, in name order.
fn listClips(arena: std.mem.Allocator, io: std.Io, dir: []const u8, files: *std.ArrayList([]const u8)) !void {
    const first = files.items.len;
    var opened = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer opened.close(io);
    var it = opened.iterate();
    while (try it.next(io)) |entry| if (std.mem.endsWith(u8, entry.name, ".flac") or std.mem.endsWith(u8, entry.name, ".wav")) try files.append(arena, try std.fs.path.join(arena, &.{ dir, entry.name }));
    if (files.items.len == first) return error.NoClips;
    std.mem.sort([]const u8, files.items[first..], {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
}

/// A recording decoded to 16 kHz mono samples.
fn readFile(arena: std.mem.Allocator, io: std.Io, path: []const u8) ![]const f32 {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(audio.audio.max_bytes));
    return (try audio.audio.decode(arena, bytes, std.math.maxInt(u32))).samples;
}

fn promptOf(model: *const transcribe.Model, code: ?[]const u8) !transcribe.Prompt {
    const name = code orelse return .{};
    return .{ .language = model.names.language(name) orelse return error.UnknownLanguage };
}

/// A recording's chunks, each part timed alone: the fastest of five rounds
/// of each chunk, summed.
fn benchmark(arena: std.mem.Allocator, io: std.Io, transcriber: *transcribe.Transcriber, clip: Timed, options: BenchOptions) !void {
    const gpa = transcriber.gpa;
    const rounds = 5;
    const prompt = try promptOf(transcriber.model, clip.language);
    const spans = try transcribe.split(arena, clip.samples);
    const seconds = @as(f64, @floatFromInt(clip.samples.len)) / mel.sample_rate;
    var front: f64 = 0;
    var encoder_ms: f64 = 0;
    var encoder_gpu: f64 = 0;
    var cross: f64 = 0;
    var cross_gpu: f64 = 0;
    var decoder_ms: f64 = 0;
    var decoder_gpu: f64 = 0;
    var frames: usize = 0;
    var kept: usize = 0;
    var run_steps: usize = 0;
    var batches: usize = 0;
    if (transcriber.run == .metal) if (options.steps) |k| {
        transcriber.run.metal.steps_per_batch = k;
    };
    var tokens: std.ArrayList(u32) = .empty;
    defer tokens.deinit(gpa);
    for (spans) |span| {
        const pcm = clip.samples[span.start..span.end];
        const n = Spec.frameCount(pcm.len);
        if (n < 2) continue;
        frames += n;
        const features = try gpa.alloc(f32, n * mel.filters);
        defer gpa.free(features);
        const out = try gpa.alloc(f32, encoder_mod.rowsFor(n) * cohere.decoder_width);
        defer gpa.free(out);
        var best: [7]f64 = @splat(std.math.inf(f64));
        for (0..rounds) |_| {
            var t0 = std.Io.Clock.awake.now(io);
            try transcriber.bank.features(pcm, features);
            try mel.normalize(features, n);
            best[0] = @min(best[0], elapsedMs(io, t0));
            tokens.clearRetainingCapacity();
            switch (transcriber.run) {
                // The whole chunk less its encoder: decoding is the rest.
                .cpu => |*r| {
                    t0 = std.Io.Clock.awake.now(io);
                    try r.encoder.encode(features, n, out, null);
                    best[1] = @min(best[1], elapsedMs(io, t0));
                    t0 = std.Io.Clock.awake.now(io);
                    _ = try transcriber.decodeFeatures(features, n, prompt, &tokens, null);
                    best[5] = @min(best[5], elapsedMs(io, t0) - best[1]);
                },
                .metal => |plan| {
                    plan.split_cross = true;
                    defer plan.split_cross = false;
                    plan.stats = .{};
                    _ = try transcriber.decodeFeatures(features, n, prompt, &tokens, null);
                    const s = plan.stats;
                    for (best[1..], [_]f64{ nsToMs(s.encoder_ns), s.encoder_gpu * 1000, nsToMs(s.cross_ns), s.cross_gpu * 1000, nsToMs(s.decoder_ns), s.decoder_gpu * 1000 }) |*b, v| b.* = @min(b.*, v);
                },
            }
        }
        front += best[0];
        encoder_ms += best[1];
        encoder_gpu += best[2];
        cross += best[3];
        cross_gpu += best[4];
        decoder_ms += best[5];
        decoder_gpu += best[6];
        kept += tokens.items.len + 1;
        if (transcriber.run == .metal) {
            run_steps += transcriber.run.metal.stats.steps;
            batches += transcriber.run.metal.stats.batches;
        }
    }
    const steps = @as(f64, @floatFromInt(kept));
    if (transcriber.run == .cpu) {
        const whole = front + encoder_ms + decoder_ms;
        std.debug.print("{s}: {d:.2} s in {d} chunks; front end {d:.2} ms ({d:.2} µs a frame), CPU encoder {d:.1} ms, CPU decoder {d:.1} ms for {d} steps after the prompt ({d:.1} ms a step); {d:.1} ms, real-time factor {d:.4} (best of {d} a part)\n", .{ clip.name, seconds, spans.len, front, front * 1000 / @as(f64, @floatFromInt(frames)), encoder_ms, decoder_ms, kept, decoder_ms / steps, whole, whole / 1000 / seconds, rounds });
        return;
    }
    const plan = transcriber.run.metal;
    for ([_]usize{ 1, 2, 4, 8 }) |size| {
        if (options.group) |only| if (only != size) continue;
        try benchmarkGroups(io, transcriber, clip, spans, prompt, size, rounds);
    }

    // The whole recording as a caller runs it.
    var whole = std.math.inf(f64);
    for (0..rounds) |_| {
        var each: std.heap.ArenaAllocator = .init(gpa);
        defer each.deinit();
        const t0 = std.Io.Clock.awake.now(io);
        _ = try transcriber.transcribe(each.allocator(), clip.samples, prompt);
        whole = @min(whole, elapsedMs(io, t0));
    }
    const parts = front + encoder_ms + cross + decoder_ms;
    std.debug.print(
        \\{s}: {d:.2} s in {d} chunks: {d:.1} ms whole (real-time factor {d:.5}, best of {d})
        \\  front end {d:.2} ms; encoder {d:.1} ms ({d:.1} GPU); cross keys and values {d:.2} ms ({d:.2} GPU); decoder {d:.1} ms ({d:.1} GPU), {d:.1} % of the parts
        \\  {d} tokens with the end's, {d:.3} ms each; {d} steps in {d} command buffers of {d}, {d:.3} ms a step ({d:.3} GPU)
        \\
    , .{ clip.name, seconds, spans.len, whole, whole / 1000 / seconds, rounds, front, encoder_ms, encoder_gpu, cross, cross_gpu, decoder_ms, decoder_gpu, 100 * decoder_ms / parts, kept, decoder_ms / steps, run_steps, batches, plan.steps_per_batch, decoder_ms / @as(f64, @floatFromInt(run_steps)), decoder_gpu / @as(f64, @floatFromInt(run_steps)) });

    const span = spans[0];
    const pcm = clip.samples[span.start..span.end];
    const n = Spec.frameCount(pcm.len);
    const features = try arena.alloc(f32, n * mel.filters);
    try transcriber.bank.features(pcm, features);
    try mel.normalize(features, n);
    var diagnostic: [512]u8 = @splat(0);
    if (options.capture) |path| {
        try plan.encode(0, features, n, null);
        plan.backend.captureNext(try arena.dupeSentinel(u8, path, 0), &diagnostic) catch |err| {
            std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
            return err;
        };
        tokens.clearRetainingCapacity();
        var streams = [_]audio.cohere_metal.Stream{.{ .tokens = &tokens }};
        try plan.generate(gpa, transcriber.model.promptIds(prompt), plan.steps_per_batch, &streams);
    }
    if (!options.profile) return;
    if (plan.backend.profile == null) try plan.backend.enableProfiling(8192, &diagnostic);
    const profile = &plan.backend.profile.?;
    profile.clear();
    try plan.encode(0, features, n, null);
    try printProfile(arena, profile, "encoder and cross keys and values, the first chunk");
    profile.clear();
    tokens.clearRetainingCapacity();
    var streams = [_]audio.cohere_metal.Stream{.{ .tokens = &tokens }};
    try plan.generate(gpa, transcriber.model.promptIds(prompt), transcribe.max_generated, &streams);
    try printProfile(arena, profile, "decoder, the first chunk");
    const size = @min(options.group orelse transcribe.max_group, spans.len);
    if (size == 1) return;
    const group = try arena.alloc(audio.cohere_metal.Stream, size);
    try plan.reserve(size);
    for (group, spans[0..size], 0..) |*g, s, i| {
        const held = clip.samples[s.start..s.end];
        const rows = try arena.alloc(f32, Spec.frameCount(held.len) * mel.filters);
        try transcriber.bank.features(held, rows);
        try mel.normalize(rows, rows.len / mel.filters);
        try plan.encode(i, rows, rows.len / mel.filters, null);
        const ids = try arena.create(std.ArrayList(u32));
        ids.* = .empty;
        g.* = .{ .tokens = ids };
    }
    defer for (group) |g| g.tokens.deinit(gpa);
    profile.clear();
    try plan.generate(gpa, transcriber.model.promptIds(prompt), transcribe.max_generated, group);
    try printProfile(arena, profile, try std.fmt.allocPrint(arena, "decoder, the first {d} chunks together", .{size}));
}

/// A recording in groups of `size` chunks, the front end in its own task and
/// the words timed when the transcriber has its `timing`: the round with the fastest whole, its longest group, and the first chunk's
/// latency when it is a group of its own.
fn benchmarkGroups(io: std.Io, transcriber: *transcribe.Transcriber, clip: Timed, spans: []const transcribe.Span, prompt: transcribe.Prompt, size: usize, rounds: usize) !void {
    const plan = transcriber.run.metal;
    var group: [transcribe.max_group]transcribe.Decoded = @splat(.{});
    defer for (&group) |*d| d.tokens.deinit(transcriber.gpa);
    var best: struct { whole: f64 = std.math.inf(f64), longest: f64 = 0, stats: audio.cohere_metal.Stats = .{}, tokens: usize = 0 } = .{};
    var first = std.math.inf(f64);
    var arena_state: std.heap.ArenaAllocator = .init(transcriber.gpa);
    defer arena_state.deinit();
    for (0..rounds) |_| for ([_]bool{ false, true }) |only_first| {
        _ = arena_state.reset(.retain_capacity);
        var slices: transcribe.Slices = .{ .samples = clip.samples, .spans = spans };
        plan.stats = .{};
        const began = std.Io.Clock.awake.now(io);
        var recording: transcribe.Recording = undefined;
        recording.start(transcriber, slices.source(), prompt);
        defer recording.finish();
        var longest: f64 = 0;
        var tokens: usize = 0;
        while (true) {
            for (&group) |*d| {
                d.tokens.clearRetainingCapacity();
                d.arena = arena_state.allocator();
            }
            const t0 = std.Io.Clock.awake.now(io);
            const n = try recording.next(group[0..if (only_first) 1 else size]);
            if (only_first) {
                first = @min(first, elapsedMs(io, began));
                break;
            }
            if (n == 0) break;
            longest = @max(longest, elapsedMs(io, t0));
            for (group[0..n]) |d| tokens += d.tokens.items.len + @intFromBool(!d.truncated);
        }
        const whole = elapsedMs(io, began);
        if (!only_first and whole < best.whole) best = .{ .whole = whole, .longest = longest, .stats = plan.stats, .tokens = tokens };
    };
    const s = best.stats;
    const decoder = nsToMs(s.decoder_ns);
    std.debug.print("  groups of {d}{s}: {d:.1} ms whole ({d:.1}x real time, best of {d}); longest group {d:.1} ms, first chunk alone {d:.1} ms; encoder {d:.1} ms, decoder {d:.1} ms ({d:.1} GPU) for {d} tokens, {d:.3} ms each; {d} steps, {d:.3} ms each; {d:.1} MB of device buffers\n", .{
        size,         if (transcriber.timing != null) " with words" else "", best.whole,           @as(f64, @floatFromInt(clip.samples.len)) / mel.sample_rate / best.whole * 1000, rounds,
        best.longest, first,                                                 nsToMs(s.encoder_ns), decoder,                                                                         s.decoder_gpu * 1000,
        best.tokens,  decoder / @as(f64, @floatFromInt(best.tokens)),        s.steps,              decoder / @as(f64, @floatFromInt(@max(1, s.steps))),                             @as(f64, @floatFromInt(plan.backend.created_bytes)) / 1e6,
    });
}

/// GPU time per kernel and shape (each dispatch in its own encoder, so the
/// sum exceeds an unprofiled run's); a tile's floating-point rate follows from
/// the weight bytes it reads once per 32 rows.
fn printProfile(arena: std.mem.Allocator, profile: *const inference.metal.Profile, label: []const u8) !void {
    const Row = struct { key: inference.metal.Profile.Key, total: inference.metal.Profile.Total };
    var rows: std.ArrayList(Row) = .empty;
    var it = profile.totals.iterator();
    while (it.next()) |e| try rows.append(arena, .{ .key = e.key_ptr.*, .total = e.value_ptr.* });
    std.mem.sort(Row, rows.items, {}, struct {
        fn more(_: void, a: Row, b: Row) bool {
            return a.total.seconds > b.total.seconds;
        }
    }.more);
    var sum: f64 = 0;
    for (rows.items) |r| sum += r.total.seconds;
    std.debug.print("  {s}: {d:.1} ms of dispatches, {d:.1} ms GPU, {d} command buffers\n", .{ label, sum * 1000, profile.gpu_seconds * 1000, profile.command_buffers });
    for (rows.items[0..@min(rows.items.len, 24)]) |r| {
        const bytes = @as(f64, @floatFromInt(r.total.bytes));
        std.debug.print("    {s:<20} {d:>5}x{d:<5} {d:>6} calls {d:>8.2} ms  {d:>6.1} GB/s", .{ @tagName(r.key.kernel), r.key.rows, r.key.columns, r.total.dispatches, r.total.seconds * 1000, bytes / r.total.seconds / 1e9 });
        if (std.mem.indexOf(u8, @tagName(r.key.kernel), "matmul") != null) if (r.key.encoding) |id| {
            const layout = inference.encoding.layout(id) orelse return error.UnknownEncoding;
            const values = bytes / @as(f64, @floatFromInt(layout.bytes_per_block)) * @as(f64, @floatFromInt(layout.elements_per_block));
            const tile = inference.metal.Backend.matmulGeometry(r.key.kernel).tokens;
            std.debug.print("  {d:>5.2} TFLOP/s of whole tiles", .{2 * values * @as(f64, @floatFromInt(tile)) / r.total.seconds / 1e12});
        };
        std.debug.print("\n", .{});
    }
}

/// Each file's chunks decoded on both backends: every token, and where one
/// differs the two largest logits of that step on each.
fn compare(io: std.Io, model: *transcribe.Model, files: []const []const u8, options: BenchOptions) !void {
    const gpa = model.gpa;
    if (files.len == 0) return error.NoClips;
    var engines: [2]transcribe.Transcriber = .{ try .init(gpa, io, model, .cpu), try .init(gpa, io, model, .metal) };
    defer for (&engines) |*e| e.deinit();
    if (options.steps) |k| model.metal.?.steps_per_batch = k;
    const prompt = try promptOf(model, options.language);
    var chunks: usize = 0;
    var compared: usize = 0;
    var differing: usize = 0;
    var smallest = std.math.inf(f64);
    for (files) |path| {
        var each: std.heap.ArenaAllocator = .init(gpa);
        defer each.deinit();
        const samples = try readFile(each.allocator(), io, path);
        for (try transcribe.split(each.allocator(), samples), 0..) |span, index| {
            var tokens: [2]std.ArrayList(u32) = @splat(.empty);
            defer for (&tokens) |*t| t.deinit(gpa);
            var tops: [2]Tops = .{ .{ .arena = each.allocator() }, .{ .arena = each.allocator() } };
            for (&engines, &tokens, &tops) |*e, *t, *top| _ = try e.decodeSamples(samples[span.start..span.end], prompt, t, top.observer());
            chunks += 1;
            compared += tops[0].steps.items.len;
            for (tops[0].steps.items) |s| smallest = @min(smallest, s.margin());
            const same = std.mem.eql(u32, tokens[0].items, tokens[1].items) and tops[0].steps.items.len == tops[1].steps.items.len;
            if (same) continue;
            differing += 1;
            const at = for (tops[0].steps.items, tops[1].steps.items[0..@min(tops[0].steps.items.len, tops[1].steps.items.len)], 0..) |a, b, s| {
                if (a.ids[0] != b.ids[0]) break s;
            } else 0;
            const a = tops[0].steps.items[at];
            const b = tops[1].steps.items[at];
            std.debug.print("{s} chunk {d} ({d:.2} s) step {d} of {d} DIFFERS: CPU {d} over {d} by {e:.2}, Metal {d} over {d} by {e:.2}\n", .{ std.fs.path.basename(path), index, @as(f64, @floatFromInt(span.start)) / mel.sample_rate, at, tops[0].steps.items.len, a.ids[0], a.ids[1], a.margin(), b.ids[0], b.ids[1], b.margin() });
        }
    }
    std.debug.print("{d} files, {d} chunks, {d} steps: {d} chunks differ; the CPU's smallest margin {e:.2}\n", .{ files.len, chunks, compared, differing, smallest });
    if (differing > 0) return error.CheckFailed;
}

/// Every chunk of the files decoded alone, then in groups of 2, 4 and 8 and,
/// of 8 again, with fewer tokens allowed and with the first chunk's first
/// token ending a stream too, so that one ends at once: the same ids and the
/// same end, or the first differing step with its two largest logits on each
/// path. Ahead of the files' chunks come the first one's opening second,
/// silence and a piece too short to decode, so every group size meets unequal
/// lengths and a chunk without frames; their count is kept odd, so every size
/// has a last group that is not full. A group must also take the decoder steps
/// of its longest stream, not of all, and on Q8_0 and BF16 every step's largest
/// logit must be the same float.
///
/// With `timed`, every chunk's words are timed too: each time and where it
/// comes from must be the ones the chunk gives alone, the tokens still those
/// without the words, and in a last run of groups of 8 every third chunk asks
/// for none and gets none.
fn batched(io: std.Io, model: *transcribe.Model, files: []const []const u8, options: BenchOptions, timed: bool) !void {
    const gpa = model.gpa;
    if (files.len == 0) return error.NoClips;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var transcriber: transcribe.Transcriber = try .init(gpa, io, model, .metal);
    defer transcriber.deinit();
    if (options.steps) |k| model.metal.?.steps_per_batch = k;
    const prompt = try promptOf(model, options.language);

    var chunks: std.ArrayList([]const f32) = .empty;
    const silence = try arena.alloc(f32, mel.sample_rate / 2);
    @memset(silence, 0);
    var recordings: std.ArrayList([]const f32) = .empty;
    for (files) |path| try recordings.append(arena, try readFile(arena, io, path));
    if (options.minutes > 0) {
        const joined = try arena.alloc(f32, options.minutes * 60 * mel.sample_rate);
        var filled: usize = 0;
        var from: usize = 0;
        while (filled < joined.len) : (from += 1) {
            const samples = recordings.items[from % files.len];
            if (samples.len == 0) return error.EmptyClip;
            const n = @min(samples.len, joined.len - filled);
            @memcpy(joined[filled..][0..n], samples[0..n]);
            filled += n;
        }
        try recordings.append(arena, joined);
    }
    for (recordings.items) |samples| {
        for (try transcribe.split(arena, samples)) |span| {
            const chunk = samples[span.start..span.end];
            if (chunks.items.len == 0) try chunks.appendSlice(arena, &.{ chunk, chunk[0..@min(chunk.len, mel.sample_rate)], silence, silence[0..mel.hop] });
            try chunks.append(arena, chunk);
        }
    }
    if (chunks.items.len % 2 == 0) try chunks.append(arena, silence);

    var timing = try model.timing(gpa, io);
    defer timing.deinit();
    const Alone = struct { tokens: []const u32, truncated: bool, steps: []const Tops.Top, aligned: ?alignment.Aligned = null };
    const alone = try arena.alloc(Alone, chunks.items.len);
    var steps: usize = 0;
    var smallest = std.math.inf(f64);
    for (chunks.items, alone) |chunk, *a| {
        var tops: Tops = .{ .arena = arena };
        var tokens: std.ArrayList(u32) = .empty;
        defer tokens.deinit(gpa);
        const truncated = try transcriber.decodeSamples(chunk, prompt, &tokens, tops.observer());
        a.* = .{ .tokens = try arena.dupe(u32, tokens.items), .truncated = truncated, .steps = tops.steps.items };
        steps += tops.steps.items.len;
        for (tops.steps.items) |s| smallest = @min(smallest, s.margin());
    }
    std.debug.print("{d} chunks of {d} files alone: {d} steps, the smallest margin {e:.2}\n", .{ chunks.items.len, files.len, steps, smallest });
    if (timed) {
        transcriber.timing = &timing;
        var words: usize = 0;
        for (chunks.items, alone) |chunk, *a| {
            var d: transcribe.Decoded = .{ .arena = arena };
            defer d.tokens.deinit(gpa);
            try transcriber.decodeBatch(&.{chunk}, prompt, (&d)[0..1]);
            if (!std.mem.eql(u32, a.tokens, d.tokens.items)) return error.CheckFailed;
            a.aligned = d.aligned;
            for (d.aligned.?.words) |w| words += @intFromBool(w.time != null);
        }
        std.debug.print("{d} words timed\n", .{words});
        if (words == 0) return error.NoTokens;
    }
    const plan = model.metal.?;
    if (alone[0].tokens.len == 0) return error.NoTokens;
    defer plan.also_end = null;

    // The kernels of these two sum a row's terms in one order whatever the
    // number of rows; another encoding takes the generic multi-row kernel.
    const same_sums = switch (model.binding.blocks[0].q.encoding_id) {
        8, 30 => true,
        else => false,
    };

    var failed = false;
    for ([_]struct { size: usize, limit: usize = transcribe.max_generated, end: ?u32 = null, some: bool = false }{ .{ .size = 2 }, .{ .size = 4 }, .{ .size = 8 }, .{ .size = 8, .limit = 20 }, .{ .size = 8, .end = alone[0].tokens[0] }, .{ .size = 8, .some = true } }) |run| {
        if (run.some and !timed) continue;
        transcriber.limit = run.limit;
        plan.also_end = run.end;
        var at_once: usize = 0;
        var differing: usize = 0;
        var truncated: usize = 0;
        var moved: usize = 0;
        var untimed: usize = 0;
        var worst: f64 = 0;
        var group_steps: usize = 0;
        var first: usize = 0;
        while (first < chunks.items.len) : (first += run.size) {
            const n = @min(run.size, chunks.items.len - first);
            var tops: [transcribe.max_group]Tops = @splat(.{ .arena = arena });
            var out: [transcribe.max_group]transcribe.Decoded = @splat(.{});
            defer for (&out) |*d| d.tokens.deinit(gpa);
            for (out[0..n], tops[0..n], first..) |*d, *t, index| {
                d.observer = t.observer();
                if (timed and (!run.some or index % 3 != 2)) d.arena = arena;
            }
            plan.stats = .{};
            try transcriber.decodeBatch(chunks.items[first..][0..n], prompt, out[0..n]);
            // Together, a group runs its longest stream's steps, in whole
            // command buffers; one after another, the sum of them all.
            var longest: usize = 0;
            for (tops[0..n]) |t| longest = @max(longest, t.steps.items.len);
            const k = plan.steps_per_batch;
            const together = if (longest == 0) 0 else transcribe.prompt_length - 1 + @min(run.limit, std.mem.alignForward(usize, longest, k));
            if (plan.stats.steps != together) {
                failed = true;
                std.debug.print("  groups of {d}, chunks {d} to {d}: {d} decoder steps, {d} when decoded together  NOT TOGETHER\n", .{ run.size, first, first + n - 1, plan.stats.steps, together });
            }
            group_steps += plan.stats.steps;
            for (out[0..n], tops[0..n], alone[first..][0..n], first..) |d, t, a, index| {
                if (d.truncated) truncated += 1;
                const shared = @min(t.steps.items.len, a.steps.len);
                for (t.steps.items[0..shared], a.steps[0..shared]) |x, y| if (x.ids[0] == y.ids[0]) {
                    worst = @max(worst, @abs(@as(f64, x.values[0]) - y.values[0]));
                };
                // What the chunk alone gives up to this run's end.
                const ends = if (run.end) |id| std.mem.findScalar(u32, a.tokens, id) orelse a.tokens.len else a.tokens.len;
                const want = a.tokens[0..@min(ends, run.limit)];
                const cut = ends >= run.limit;
                if (t.steps.items.len == 1) at_once += 1;
                if (timed) {
                    if (d.arena == null) untimed += 1;
                    const same = if (d.arena == null) d.aligned == null else want.len < a.tokens.len or sameWords(d.aligned.?, a.aligned.?);
                    if (!same) {
                        moved += 1;
                        std.debug.print("  groups of {d}, chunk {d}: its words are not those it gives alone  DIFFERS\n", .{ run.size, index });
                    }
                }
                if (std.mem.eql(u32, want, d.tokens.items) and d.truncated == cut) continue;
                differing += 1;
                const s = std.mem.findDiff(u32, want, d.tokens.items) orelse want.len;
                if (s >= shared) {
                    std.debug.print("  groups of {d}, chunk {d}: {d} tokens (truncated {}), alone {d} ({})  DIFFERS\n", .{ run.size, index, d.tokens.items.len, d.truncated, want.len, cut });
                    continue;
                }
                const x = t.steps.items[s];
                const y = a.steps[s];
                std.debug.print("  groups of {d}, chunk {d} step {d}: {d} over {d} by {e:.2}, alone {d} over {d} by {e:.2}  DIFFERS\n", .{ run.size, index, s, x.ids[0], x.ids[1], x.margin(), y.ids[0], y.ids[1], y.margin() });
            }
        }
        if (differing > 0) failed = true;
        std.debug.print("groups of {d}, at most {d} tokens, also ended by {?d}: {d} of {d} chunks differ, {d} cut at the limit, {d} ended at once; {d} decoder steps, the largest logit within {e:.2}\n", .{ run.size, run.limit, run.end, differing, chunks.items.len, truncated, at_once, group_steps, worst });
        if (timed) std.debug.print("  the words of {d} chunks differ; {d} chunks asked for none\n", .{ moved, untimed });
        if (moved > 0 or (run.some and untimed == 0)) failed = true;
        if (same_sums and worst != 0) {
            std.debug.print("a step's largest logit is not the float it is alone\n", .{});
            failed = true;
        }
        if (run.limit < transcribe.max_generated and truncated == 0) {
            std.debug.print("no chunk reached the limit\n", .{});
            failed = true;
        }
        if (run.end != null and at_once == 0) {
            std.debug.print("no chunk ended at its first step\n", .{});
            failed = true;
        }
    }
    if (failed) return error.CheckFailed;
    std.debug.print("ok\n", .{});
}

/// Each recording's words on both backends: those Metal moved, and fails
/// past `device_times_bound` or when the words themselves differ.
fn compareTimes(io: std.Io, model: *transcribe.Model, files: []const []const u8, options: BenchOptions) !void {
    const gpa = model.gpa;
    if (files.len == 0) return error.NoClips;
    var engines: [2]transcribe.Transcriber = .{ try .init(gpa, io, model, .cpu), try .init(gpa, io, model, .metal) };
    defer for (&engines) |*e| e.deinit();
    var timing = try model.timing(gpa, io);
    defer timing.deinit();
    for (&engines) |*e| e.timing = &timing;
    const prompt = try promptOf(model, options.language);
    var chunks: usize = 0;
    var differing: usize = 0;
    var words: usize = 0;
    var moved: usize = 0;
    var worst: u64 = 0;
    for (files) |path| {
        var each: std.heap.ArenaAllocator = .init(gpa);
        defer each.deinit();
        const arena = each.allocator();
        const samples = try readFile(arena, io, path);
        const want = (try engines[0].transcribe(arena, samples, prompt)).chunks;
        const got = (try engines[1].transcribe(arena, samples, prompt)).chunks;
        for (want, got, 0..) |w, g, i| {
            chunks += 1;
            const theirs = try timedWords(arena, w.aligned.?);
            const ours = try timedWords(arena, g.aligned.?);
            if (!std.mem.eql(u32, w.tokens, g.tokens) or w.aligned.?.source != g.aligned.?.source or ours.len != theirs.len) {
                differing += 1;
                std.debug.print("{s} chunk {d} DIFFERS: {d} words ({s}), the CPU's {d} ({s})\n", .{ std.fs.path.basename(path), i, ours.len, sourceName(g.aligned.?), theirs.len, sourceName(w.aligned.?) });
                continue;
            }
            words += theirs.len;
            for (ours, theirs, 0..) |a, b, n| {
                const off = @max(@abs(a.start - b.start), @abs(a.end - b.end));
                if (off == 0) continue;
                moved += 1;
                worst = @max(worst, off);
                std.debug.print("{s} chunk {d} word {d}: {d}-{d}, the CPU's {d}-{d}\n", .{ std.fs.path.basename(path), i, n, a.start, a.end, b.start, b.end });
            }
        }
    }
    std.debug.print("{d} files, {d} chunks, {d} words: {d} chunks differ, {d} words moved, at most {d} frames (bound {d})\n", .{ files.len, chunks, words, differing, moved, worst, device_times_bound });
    if (differing > 0 or worst > device_times_bound) return error.CheckFailed;
}

/// The two largest logits of every step.
const Tops = struct {
    arena: std.mem.Allocator,
    steps: std.ArrayList(Top) = .empty,

    const Top = struct {
        ids: [2]u32,
        values: [2]f32,

        fn margin(self: Top) f64 {
            return @as(f64, self.values[0]) - self.values[1];
        }
    };

    fn observer(self: *Tops) transcribe.StepObserver {
        return .{ .context = self, .step = step };
    }

    fn step(context: *anyopaque, index: usize, logits: []const f32) void {
        const self: *Tops = @ptrCast(@alignCast(context));
        std.debug.assert(index == self.steps.items.len);
        var top: Top = .{ .ids = @splat(0), .values = @splat(-std.math.inf(f32)) };
        for (logits, 0..) |v, i| {
            if (v > top.values[0]) {
                // Copied first: the literal below writes `top` in place.
                const second = top;
                top = .{ .ids = .{ @intCast(i), second.ids[0] }, .values = .{ v, second.values[0] } };
            } else if (v > top.values[1]) {
                top.ids[1] = @intCast(i);
                top.values[1] = v;
            }
        }
        self.steps.append(self.arena, top) catch @panic("out of memory");
    }
};

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}

fn elapsedMs(io: std.Io, t0: std.Io.Timestamp) f64 {
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}
