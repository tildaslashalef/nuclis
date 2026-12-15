//! Explicit full-model check of Cohere Transcribe, on the CPU reference or
//! with `--metal` on Metal, against the trace pinned from the authors' code
//! (scripts/fixtures/cohere-trace.py, tests/fixtures/cohere-transcribe/).
//! First the file's own mel filter bank and window against nuclis's. Then per
//! clip: the normalized log-mel features of its WAV; the encoder from the
//! pinned features, stage by stage at the pinned rows; the encoder from
//! nuclis's own features, which adds the front end's error; and greedy
//! decoding under the clip's language and under detection, from the pinned
//! features and from the samples: every step's token, and the logits of the
//! trace's five largest. On Metal each encoder stage is held to the CPU's
//! rows too, and so are the stages and tokens of one full chunk
//! (`checkFullChunk`), after which a short clip must come out unchanged. `--part encoder` or `--part decoder` checks one half (the bank,
//! front end and stages, or the decoding). FIXTURES defaults to
//! `tests/fixtures/cohere-transcribe`, read at run time.
//!
//! `--bench` times the front end, the encoder and the decoder instead, over
//! the trace's clips or each `--clip FILE`; with `--metal`, `--steps K` sets
//! the decoder steps per command buffer, `--profile` adds the GPU time per
//! kernel, and `--capture PATH` records one decoder command buffer.
//! `--compare` decodes each `--clip FILE` on both backends and reports the
//! first differing token of a chunk. `--batch` holds groups of chunks to each
//! chunk alone, on Metal (`batched`); `--group B` limits the bench's table to
//! one group size. `--clips DIR` names every .flac and .wav of a directory,
//! and `--minutes M` adds to `--batch` a recording of that length joined from
//! the clips. `--half` runs the encoder's Q8_0 products on the half tile, for
//! an A/B. `--language CODE` is the clips' prompt (detection by default).
//! Results: docs/benchmarks/record/cohere-transcribe.md.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const audio = inference.audio;
const mel = audio.mel;
const cohere = audio.cohere;
const encoder_mod = audio.cohere_encoder;
const transcribe = audio.cohere_transcribe;

/// Bounds relative to magnitude: the largest difference over the largest
/// reference value, and the difference's RMS over the reference's. About
/// five times the BF16 file's first run's worst (2026-12-15): features
/// 2.8e-5 and 1.8e-6 (the authors' F32 STFT against nuclis's F64 one), the
/// stages 4.1e-6 and 3.7e-6, from nuclis's own features 4.1e-6 and 4.9e-6.
const Bound = struct { max: f64, rms: f64 };
const bank_bound: f64 = 1e-6;
const features_bound: Bound = .{ .max = 1.5e-4, .rms = 1e-5 };
const stage_bound: Bound = .{ .max = 2e-5, .rms = 2e-5 };
const own_bound: Bound = .{ .max = 2.5e-5, .rms = 2.5e-5 };
/// A file whose matrices are requantized (Q8_0, F16) against the BF16
/// checkpoint: each matrix within relative RMS 1.0e-2 of BF16's
/// (`zig build test-cross-encoding -- Q8_0 BF16`), compounding over 24
/// blocks to 1.6e-2 at the projector on the first run (2026-12-15); about
/// three times that. Tokens hold it in the decoder's gate.
const requantized_bound: Bound = .{ .max = 5e-2, .rms = 5e-2 };
/// The logits at the trace's five largest of each step: about six times
/// the BF16 file's first run's worst (2026-12-15), 7.9e-7 and 3.5e-7.
const logits_bound: Bound = .{ .max = 5e-6, .rms = 5e-6 };
/// Q8_0's first run: 4.1e-3 and 2.4e-3; about five times that.
const requantized_logits_bound: Bound = .{ .max = 2e-2, .rms = 2e-2 };
/// Metal's rows against the CPU's over every row of every stage, either
/// file: the first run's worst (2026-12-15), 4.2e-5 and 2.8e-5 in block 16's
/// unpinned rows, times five. At the pinned rows Metal keeps the CPU's bounds.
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
        std.debug.print("  {s:<22} max |Δ| {e:.2} of max |ref| {e:.2} ({e:.2}, bound {e:.0})  rel RMS {e:.2} (bound {e:.0}){s}\n", .{ label, stats.diff.shown(), stats.reference.shown(), stats.scaled(), bound.max, stats.rms(), bound.rms, if (bad) "  OVER" else "" });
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

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var positional: std.ArrayList([]const u8) = .empty;
    var mode: enum { check, bench, compare, batch } = .check;
    var part: Part = .all;
    var backend: transcribe.Backend = .cpu;
    var options: BenchOptions = .{};
    var files: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--bench")) {
            mode = .bench;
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
        std.debug.print("usage: cohere-transcribe-check MODEL.gguf [FIXTURES] [--metal] [--part encoder|decoder] [--bench [--steps K] [--group B] [--profile] [--capture PATH] | --compare | --batch [--minutes M]] [--half] [--clip FILE | --clips DIR]... [--language CODE]\n", .{});
        return error.ExpectedModelFile;
    }
    const fixtures = if (positional.items.len == 2) positional.items[1] else "tests/fixtures/cohere-transcribe";

    const model = try transcribe.Model.open(gpa, io, positional.items[0]);
    defer model.close(io);
    const binding = &model.binding;
    const view = model.view();
    if (backend == .metal or mode == .compare or mode == .batch) try model.openMetal();
    if (model.metal) |plan| plan.half_products = options.half;
    if (mode == .compare) return compare(io, model, files.items, options);
    if (mode == .batch) return batched(io, model, files.items, options);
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
        for (clips.items) |clip| try benchmark(arena, io, &transcriber, clip, options);
        return;
    }
    // The checkpoint's own values are BF16; F32 holds them exactly.
    const exact = switch (binding.blocks[0].q.encoding_id) {
        0, 30 => true,
        else => false,
    };
    std.debug.print("matrices {s}: {s} bounds\n", .{ if (exact) "as the checkpoint's" else "requantized", if (exact) "the trace's" else "requantized" });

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
        if (part != .decoder) try checkEncoder(&check, &transcriber, clip, pcm, frames, pinned, exact);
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
                try check.compareSteps(label, steps.logits.items, tokens.items, truncated, ids, top, if (exact) logits_bound else requantized_logits_bound);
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
    const samples = try arena.alloc(f32, transcribe.chunk_samples);
    var filled: usize = 0;
    var next: usize = 0;
    while (filled < samples.len) : (next += 1) {
        const pcm = try readClip(check, clips[next % clips.len]);
        const n = @min(pcm.len, samples.len - filled);
        @memcpy(samples[filled..][0..n], pcm[0..n]);
        filled += n;
    }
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

/// The front end against the pinned features, each encoder stage from the
/// pinned features, and the projector from nuclis's own.
fn checkEncoder(check: *Check, transcriber: *transcribe.Transcriber, clip: Clip, pcm: []const f32, frames: usize, pinned: []const f32, exact: bool) !void {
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
    const bound: Bound = if (exact) stage_bound else requantized_bound;
    for (stages) |stage| {
        const array = try find(clip, stage.trace);
        const rows = array.rows orelse return error.UnsupportedFixture;
        const want = try check.read(array);
        if (want.len != rows.len * stage.width) return error.UnsupportedFixture;
        var stats: Stats = .{};
        stats.add(try recorder.pick(stage.shown, rows, stage.width), want);
        check.report(stage.trace, stats, bound);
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
    check.report("projector (own features)", stats, if (exact) own_bound else requantized_bound);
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

const Part = enum { all, encoder, decoder };

const Spec = mel.Spec.cohere;

/// The clip's samples, its WAV's digest checked against the index.
fn readClip(check: *Check, clip: Clip) ![]const f32 {
    const path = try std.fs.path.join(check.arena, &.{ check.fixtures, clip.wav });
    const wav = try std.Io.Dir.cwd().readFileAlloc(check.io, path, check.arena, .limited(16 << 20));
    try expectDigest(wav, clip.wav_sha256, path);
    const pcm = try audio.audio.decodeWav(check.arena, wav, std.math.maxInt(u32));
    if (pcm.samples.len != clip.samples) return error.ClipMismatch;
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

/// A recording in groups of `size` chunks, the front end in its own task:
/// the round with the fastest whole, its longest group, and the first chunk's
/// latency when it is a group of its own.
fn benchmarkGroups(io: std.Io, transcriber: *transcribe.Transcriber, clip: Timed, spans: []const transcribe.Span, prompt: transcribe.Prompt, size: usize, rounds: usize) !void {
    const plan = transcriber.run.metal;
    var group: [transcribe.max_group]transcribe.Decoded = @splat(.{});
    defer for (&group) |*d| d.tokens.deinit(transcriber.gpa);
    var best: struct { whole: f64 = std.math.inf(f64), longest: f64 = 0, stats: audio.cohere_metal.Stats = .{}, tokens: usize = 0 } = .{};
    var first = std.math.inf(f64);
    for (0..rounds) |_| for ([_]bool{ false, true }) |only_first| {
        var slices: transcribe.Slices = .{ .samples = clip.samples, .spans = spans };
        plan.stats = .{};
        const began = std.Io.Clock.awake.now(io);
        var recording: transcribe.Recording = undefined;
        recording.start(transcriber, slices.source(), prompt);
        defer recording.finish();
        var longest: f64 = 0;
        var tokens: usize = 0;
        while (true) {
            for (&group) |*d| d.tokens.clearRetainingCapacity();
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
    std.debug.print("  groups of {d}: {d:.1} ms whole ({d:.1}x real time, best of {d}); longest group {d:.1} ms, first chunk alone {d:.1} ms; encoder {d:.1} ms, decoder {d:.1} ms ({d:.1} GPU) for {d} tokens, {d:.3} ms each; {d} steps, {d:.3} ms each; {d:.1} MB of device buffers\n", .{
        size,                                                best.whole,                                                @as(f64, @floatFromInt(clip.samples.len)) / mel.sample_rate / best.whole * 1000, rounds,
        best.longest,                                        first,                                                     nsToMs(s.encoder_ns),                                                            decoder,
        s.decoder_gpu * 1000,                                best.tokens,                                               decoder / @as(f64, @floatFromInt(best.tokens)),                                  s.steps,
        decoder / @as(f64, @floatFromInt(@max(1, s.steps))), @as(f64, @floatFromInt(plan.backend.created_bytes)) / 1e6,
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
fn batched(io: std.Io, model: *transcribe.Model, files: []const []const u8, options: BenchOptions) !void {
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

    const Alone = struct { tokens: []const u32, truncated: bool, steps: []const Tops.Top };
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
    for ([_]struct { size: usize, limit: usize = transcribe.max_generated, end: ?u32 = null }{ .{ .size = 2 }, .{ .size = 4 }, .{ .size = 8 }, .{ .size = 8, .limit = 20 }, .{ .size = 8, .end = alone[0].tokens[0] } }) |run| {
        transcriber.limit = run.limit;
        plan.also_end = run.end;
        var at_once: usize = 0;
        var differing: usize = 0;
        var truncated: usize = 0;
        var worst: f64 = 0;
        var group_steps: usize = 0;
        var first: usize = 0;
        while (first < chunks.items.len) : (first += run.size) {
            const n = @min(run.size, chunks.items.len - first);
            var tops: [transcribe.max_group]Tops = @splat(.{ .arena = arena });
            var out: [transcribe.max_group]transcribe.Decoded = @splat(.{});
            defer for (&out) |*d| d.tokens.deinit(gpa);
            for (out[0..n], tops[0..n]) |*d, *t| d.observer = t.observer();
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
