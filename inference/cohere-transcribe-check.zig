//! Explicit full-model check of Cohere Transcribe's front end and encoder
//! (CPU reference) against the trace pinned from the authors' code
//! (scripts/fixtures/cohere-trace.py, tests/fixtures/cohere-transcribe/).
//! First the file's own mel filter bank and window against nuclis's. Then per
//! clip: the normalized log-mel features of its WAV; the encoder from the
//! pinned features, stage by stage at the pinned rows; and the encoder from
//! nuclis's own features, which adds the front end's error. `--bench` times
//! the front end and the encoder instead. Needs a cohere_v2 GGUF; FIXTURES
//! defaults to `tests/fixtures/cohere-transcribe`, read at run time.
//! Results: docs/benchmarks/record/cohere-transcribe.md § Front end and
//! encoder against the trace.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const audio = inference.audio;
const mel = audio.mel;
const cohere = audio.cohere;
const encoder_mod = audio.cohere_encoder;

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
};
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
    var bench = false;
    for (args[1..]) |a| {
        if (std.mem.eql(u8, a, "--bench")) {
            bench = true;
        } else try positional.append(arena, a);
    }
    if (positional.items.len < 1 or positional.items.len > 2) {
        std.debug.print("usage: cohere-transcribe-check MODEL.gguf [FIXTURES] [--bench]\n", .{});
        return error.ExpectedModelFile;
    }
    const fixtures = if (positional.items.len == 2) positional.items[1] else "tests/fixtures/cohere-transcribe";

    var mapped = try inference.weights.Mapped.open(gpa, io, positional.items[0]);
    defer mapped.deinit(io);
    const binding = try cohere.bind(gpa, &mapped.document);
    const view = mapped.view();
    var encoder = try encoder_mod.Encoder.init(gpa, io, view, &binding);
    defer encoder.deinit();
    const bank = try arena.create(mel.Bank);
    bank.init(.cohere);

    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
    const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
    if (index.clips.len == 0) return error.NoClips;
    var check: Check = .{ .arena = arena, .io = io, .fixtures = fixtures };
    if (bench) return benchmark(arena, io, &check, index, bank, &encoder);
    // The checkpoint's own values are BF16; F32 holds them exactly.
    const exact = switch (binding.blocks[0].q.encoding_id) {
        0, 30 => true,
        else => false,
    };
    std.debug.print("matrices {s}: {s} bounds\n", .{ if (exact) "as the checkpoint's" else "requantized", if (exact) "the trace's" else "requantized" });

    // The file's bank (`[filters][bins]`) and window are the authors' F32
    // rounding of the same formulas.
    {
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
        const features = try arena.alloc(f32, pinned.len);
        try bank.features(pcm, features);
        try mel.normalize(features, frames);
        var feature_stats: Stats = .{};
        feature_stats.add(features, pinned);
        check.report("features", feature_stats, features_bound);

        // From the pinned features: each stage alone.
        var recorder: Recorder = .{ .arena = arena };
        const out = try arena.alloc(f32, clip.rows * cohere.decoder_width);
        try encoder.encode(pinned, frames, out, recorder.observer());
        for (stages) |stage| {
            const array = try find(clip, stage.trace);
            const rows = array.rows orelse return error.UnsupportedFixture;
            const want = try check.read(array);
            if (want.len != rows.len * stage.width) return error.UnsupportedFixture;
            var stats: Stats = .{};
            stats.add(try recorder.pick(stage.shown, rows, stage.width), want);
            check.report(stage.trace, stats, if (exact) stage_bound else requantized_bound);
        }

        // From nuclis's own features: the front end's error carried through.
        var own: Recorder = .{ .arena = arena };
        try encoder.encode(features, frames, out, own.observer());
        const array = try find(clip, "projector");
        var stats: Stats = .{};
        stats.add(try own.pick("projector", array.rows.?, cohere.decoder_width), try check.read(array));
        check.report("projector (own features)", stats, if (exact) own_bound else requantized_bound);
    }
    if (check.failed) return error.CheckFailed;
    std.debug.print("ok\n", .{});
}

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

fn benchmark(arena: std.mem.Allocator, io: std.Io, check: *Check, index: Index, bank: *const mel.Bank, encoder: *encoder_mod.Encoder) !void {
    const rounds = 5;
    for (index.clips) |clip| {
        const pcm = try readClip(check, clip);
        const frames = Spec.frameCount(pcm.len);
        const features = try arena.alloc(f32, frames * mel.filters);
        var front = std.math.inf(f64);
        for (0..rounds) |_| {
            const t0 = std.Io.Clock.awake.now(io);
            try bank.features(pcm, features);
            try mel.normalize(features, frames);
            front = @min(front, elapsedMs(io, t0));
        }
        const out = try arena.alloc(f32, encoder_mod.rowsFor(frames) * cohere.decoder_width);
        var encode = std.math.inf(f64);
        for (0..3) |_| {
            const t0 = std.Io.Clock.awake.now(io);
            try encoder.encode(features, frames, out, null);
            encode = @min(encode, elapsedMs(io, t0));
        }
        const seconds = @as(f64, @floatFromInt(pcm.len)) / mel.sample_rate;
        std.debug.print("{s}: {d:.2} s, {d} frames; front end {d:.2} ms ({d:.2} µs a frame), CPU encoder {d:.1} ms (best of {d} and 3)\n", .{ clip.name, seconds, frames, front, front * 1000 / @as(f64, @floatFromInt(frames)), encode, rounds });
    }
}

fn elapsedMs(io: std.Io, t0: std.Io.Timestamp) f64 {
    const ns = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
}
