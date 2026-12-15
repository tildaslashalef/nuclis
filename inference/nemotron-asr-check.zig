//! Explicit full-model check of Nemotron 3.5 ASR's front end and encoder
//! (CPU reference) against the trace pinned from the authors' code
//! (scripts/speech-traces/nemotron_trace.py at tag v0.11.0, tests/fixtures/nemotron-asr/).
//! Per clip: the log-mel frames of its WAV; then at each pinned lookahead
//! the whole-clip pass and the authors' chunks fed as a stream, both from
//! the pinned features, stage by stage at the pinned rows; then the clip's
//! samples streamed in 80 ms pieces, which adds the front end's error.
//! `--transducer` checks the rest instead: the projector rows, every greedy
//! step's row, argmax and top logits, and the final tokens and text, from
//! the pinned features as one pass and from the samples in 80 ms pieces.
//! `--metal` runs that check on the Metal plan, adding the encoder's stages;
//! `--bench` times the clips instead (with `--metal`, on the device).
//! `--agree` holds Metal's tokens to the CPU's over the `--clip` files.
//! `--against OTHER` compares two files of the model instead, tensor by
//! tensor, with their pieces, prompts and tags.
//! A file whose matrices are Q8_0 or F16 is held to the trace's texts, and
//! loosely to its numbers; tightly to a CPU run of its own: on Metal every
//! stage, the projector and every logit, and for Q8_0 on both the tokens
//! and top logits pinned in FIXTURES/q8_0.json, which `--pin` writes.
//! MODEL is a checkpoint directory or a GGUF; FIXTURES defaults to
//! `tests/fixtures/nemotron-asr`, read at run time. Results:
//! docs/benchmarks/record/nemotron-asr.md § Front end and encoder against the trace,
//! § Transducer against the trace, and word error rate, § On Metal.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("check_stats.zig");
const audio = inference.audio;
const mel = audio.mel;
const nemotron = audio.nemotron_encoder;
const rnnt = audio.nemotron_rnnt;
const asr = audio.nemotron_asr;

/// Bounds relative to magnitude: the largest difference over the largest
/// reference value, and the difference's RMS over the reference's. About
/// five times the first run's worst (2026-10-27): the authors' F32 STFT
/// against the reference's F64 one, and F32 summation order in the encoder.
const Bound = struct { max: f64, rms: f64 };
const features_bound: Bound = .{ .max = 1e-4, .rms = 5e-6 };
const encoder_bound: Bound = .{ .max = 1e-5, .rms = 2e-5 };
const samples_bound: Bound = .{ .max = 1e-5, .rms = 2e-5 };

/// A file whose matrices are requantized (Q8_0, F16) against the F32 trace,
/// every number: about 2.5 times the worst of the Q8_0 file's first run
/// (2026-12-15), 2.0e-2 at the prompt block's rows.
const requantized_bound: Bound = .{ .max = 5e-2, .rms = 5e-2 };
/// The same of the logits: 8.4e-2 and 4.1e-2 in that run, at rows of a
/// confident blank, whose logits all sink by hundreds and shift together.
const requantized_logit_bound: Bound = .{ .max = 2e-1, .rms = 1e-1 };

/// Metal against the CPU over one requantized file: each stage's rows, the
/// projector's, and every logit of each step, a step's relative to itself.
/// About five times the worst of the first runs on the Q8_0 and F16 files
/// (2026-12-15): stages 3.1e-6 and 3.0e-6, projector 8.5e-6 and 2.3e-6,
/// logits 7.9e-6 and 7.0e-6.
const own_bound: Bound = .{ .max = 1.5e-5, .rms = 1.5e-5 };
const own_projector_bound: Bound = .{ .max = 4e-5, .rms = 1.2e-5 };
const own_logit_bound: Bound = .{ .max = 4e-5, .rms = 3.5e-5 };
/// Either engine over the Q8_0 file against its pinned top logits, relative
/// to their step's: about five times the first run's worst (2026-12-15),
/// 1.6e-5 and 1.5e-5, from the trace's features; from the samples 6.9e-6.
const pinned_logit_bound: Bound = .{ .max = 7.5e-5, .rms = 7.5e-5 };

const Array = struct { name: []const u8, file: []const u8, shape: []const usize, dtype: []const u8, sha256: []const u8, rows: ?[]const usize = null };
const Transcript = struct { ids: []const u32, rows: []const u32, steps: usize, text: []const u8 };
const Clip = struct {
    name: []const u8,
    wav: []const u8,
    wav_sha256: []const u8,
    samples: usize,
    frames: usize,
    rows: usize,
    prompt_id: usize,
    arrays: []const Array,
    transcripts: ?std.json.ArrayHashMap(Transcript) = null,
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
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    fixtures: []const u8,
    failed: bool = false,
    /// The file's matrices are Q8_0 or F16: `requantized_bound` holds the
    /// numbers, and the tokens are held to the CPU's on the same file.
    requantized: bool = false,

    fn read(self: *Check, array: Array) ![]const f32 {
        return self.readAs(f32, "f32", array);
    }

    /// An array of 4-byte little-endian `T` whose dtype is `dtype`.
    fn readAs(self: *Check, comptime T: type, dtype: []const u8, array: Array) ![]const T {
        const path = try std.fs.path.join(self.arena, &.{ self.fixtures, array.file });
        const bytes = try std.Io.Dir.cwd().readFileAlloc(self.io, path, self.arena, .limited(64 << 20));
        try expectDigest(bytes, array.sha256, path);
        if (!std.mem.eql(u8, array.dtype, dtype) or bytes.len % 4 != 0) return error.UnsupportedFixture;
        var elements: usize = 1;
        for (array.shape) |d| elements *= d;
        if (elements * 4 != bytes.len) return error.UnsupportedFixture;
        const values = try self.arena.alloc(T, elements);
        for (values, 0..) |*v, i| v.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        return values;
    }

    fn report(self: *Check, label: []const u8, stats: Stats, traced: Bound) void {
        self.hold(label, stats, if (self.requantized) requantized_bound else traced);
    }

    fn hold(self: *Check, label: []const u8, stats: Stats, bound: Bound) void {
        const bad = check_stats.exceeds(stats.scaled(), bound.max) or check_stats.exceeds(stats.rms(), bound.rms);
        if (bad) self.failed = true;
        std.debug.print("  {s:<26} max |Δ| {e:.2} of max |ref| {e:.2} ({e:.2}, bound {e:.1})  rel RMS {e:.2} (bound {e:.1}){s}\n", .{ label, stats.diff.shown(), stats.reference.shown(), stats.scaled(), bound.max, stats.rms(), bound.rms, if (bad) "  OVER" else "" });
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

/// Collects every stage's rows as the encoder shows them.
const Recorder = struct {
    hidden: usize,
    rows: usize,
    stages: std.StringHashMapUnmanaged([]f32) = .empty,
    arena: std.mem.Allocator,

    fn init(arena: std.mem.Allocator, hidden: usize, rows: usize) Recorder {
        return .{ .hidden = hidden, .rows = rows, .arena = arena };
    }

    fn observer(self: *Recorder) nemotron.Observer {
        return .{ .context = self, .record = record };
    }

    fn record(context: *anyopaque, stage: nemotron.Stage, first: usize, rows: []const f32) void {
        const self: *Recorder = @ptrCast(@alignCast(context));
        var buffer: [32]u8 = undefined;
        const name = switch (stage) {
            .subsampling => "subsampling",
            .block => |i| std.fmt.bufPrint(&buffer, "block.{d}", .{i}) catch unreachable,
            .prompt => "prompt",
        };
        const slot = self.stages.getOrPut(self.arena, name) catch @panic("out of memory");
        if (!slot.found_existing) {
            slot.key_ptr.* = self.arena.dupe(u8, name) catch @panic("out of memory");
            slot.value_ptr.* = self.arena.alloc(f32, self.rows * self.hidden) catch @panic("out of memory");
            @memset(slot.value_ptr.*, std.math.nan(f32));
        }
        const end = @min(self.rows, first + rows.len / self.hidden);
        if (first < end) @memcpy(slot.value_ptr.*[first * self.hidden .. end * self.hidden], rows[0 .. (end - first) * self.hidden]);
    }

    /// The pinned rows of `stage`.
    fn pick(self: *Recorder, stage: []const u8, rows: []const usize) ![]const f32 {
        const all = self.stages.get(stage) orelse return error.StageNotTraced;
        const out = try self.arena.alloc(f32, rows.len * self.hidden);
        for (rows, 0..) |r, i| @memcpy(out[i * self.hidden ..][0..self.hidden], all[r * self.hidden ..][0..self.hidden]);
        return out;
    }
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var positional: std.ArrayList([]const u8) = .empty;
    var transducer = false;
    var engine: asr.Engine = .cpu;
    var bench = false;
    var pin = false;
    var agree = false;
    var against: ?[]const u8 = null;
    var clips: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--transducer")) {
            transducer = true;
        } else if (std.mem.eql(u8, a, "--metal")) {
            engine = .metal;
        } else if (std.mem.eql(u8, a, "--bench")) {
            bench = true;
        } else if (std.mem.eql(u8, a, "--agree")) {
            agree = true;
        } else if (std.mem.eql(u8, a, "--pin")) {
            pin = true;
        } else if (std.mem.eql(u8, a, "--against")) {
            i += 1;
            if (i == args.len) return error.ExpectedModelPath;
            against = args[i];
        } else if (std.mem.eql(u8, a, "--clip")) {
            i += 1;
            if (i == args.len) return error.ExpectedClipPath;
            try clips.append(arena, args[i]);
        } else try positional.append(arena, a);
    }
    if (positional.items.len < 1 or positional.items.len > 2) return error.ExpectedModelPath;
    const model_path = positional.items[0];
    const fixtures = if (positional.items.len == 2) positional.items[1] else "tests/fixtures/nemotron-asr";
    if (agree) return checkAgreement(gpa, io, arena, model_path, clips.items);
    if (pin) return pinTokens(gpa, io, arena, model_path, fixtures);
    if (against) |other| return compareModels(gpa, io, model_path, other);
    if (bench) return benchmark(gpa, io, arena, model_path, fixtures, clips.items, engine);
    if (transducer or engine == .metal) return checkTransducer(gpa, io, arena, model_path, fixtures, engine);

    const model = try asr.Model.open(gpa, io, model_path);
    defer model.close();
    const encoder = &model.encoder;
    const config = encoder.weights.config;
    const bank = encoder.bank orelse return error.NoFrontEnd;

    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
    const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
    var check: Check = .{ .gpa = gpa, .arena = arena, .io = io, .fixtures = fixtures };
    check.requantized = encoder.weights.linear.weight.encoding != 0;
    const h = config.hidden;
    if (index.clips.len == 0) return error.NoClips;

    for (index.clips) |clip| {
        std.debug.print("{s}: {d} samples, {d} mel frames, {d} rows, prompt {d}\n", .{ clip.name, clip.samples, clip.frames, clip.rows, clip.prompt_id });
        // The front end, from the WAV the trace read.
        const wav_path = try std.fs.path.join(arena, &.{ fixtures, clip.wav });
        const wav = try std.Io.Dir.cwd().readFileAlloc(io, wav_path, arena, .limited(16 << 20));
        try expectDigest(wav, clip.wav_sha256, wav_path);
        var pcm = try audio.audio.decodeWav(gpa, wav, std.math.maxInt(u32));
        defer pcm.deinit(gpa);
        if (pcm.samples.len != clip.samples or mel.Spec.nemotron.frameCount(pcm.samples.len) != clip.frames) return error.ClipMismatch;
        const want_features = try check.read(try find(clip, "features"));
        // The authors' last frame is the zeroed one past the mask.
        if (want_features.len != (clip.frames + 1) * mel.filters) return error.ClipMismatch;
        for (want_features[clip.frames * mel.filters ..]) |v| if (v != 0) return error.ClipMismatch;
        const pinned = want_features[0 .. clip.frames * mel.filters];
        const features = try arena.alloc(f32, pinned.len);
        try bank.features(pcm.samples, features);
        var feature_stats: Stats = .{};
        feature_stats.add(features, pinned);
        check.report("features", feature_stats, features_bound);

        const lookaheads = [_]usize{ 0, 3 };
        for (lookaheads) |r| {
            var whole = Recorder.init(arena, h, clip.rows);
            const start = std.Io.Clock.awake.now(io);
            const rows = try encoder.encode(gpa, pinned, r, clip.prompt_id, whole.observer());
            gpa.free(rows);
            const ms = start.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds();
            std.debug.print(" r = {d}: whole clip in {d} ms\n", .{ r, ms });
            if (r == lookaheads[0]) try compare(&check, &whole, clip, "subsampling", "subsampling", "subsampling", encoder_bound);
            var label: [64]u8 = undefined;
            var name: [64]u8 = undefined;
            for ([_][]const u8{ "block.0", "block.11", "block.23", "prompt" }) |stage| {
                try compare(&check, &whole, clip, try std.fmt.bufPrint(&name, "r{d}/whole/{s}", .{ r, stage }), stage, try std.fmt.bufPrint(&label, "whole {s}", .{stage}), encoder_bound);
            }

            // The authors' chunks of the pinned features, fed as a stream.
            var chunked = Recorder.init(arena, h, clip.rows);
            var stream = try nemotron.Stream.init(gpa, encoder, r, clip.prompt_id);
            defer stream.deinit();
            stream.observer = chunked.observer();
            var out: std.ArrayList(f32) = .empty;
            defer out.deinit(gpa);
            var at: usize = 0;
            var size = 1 + 8 * r;
            while (at < clip.frames) : (size = 8 * (r + 1)) {
                const n = @min(size, clip.frames - at);
                try stream.pushFeatures(pinned[at * mel.filters ..][0 .. n * mel.filters], &out);
                at += n;
            }
            try stream.finish(&out);
            if (out.items.len != clip.rows * h) return error.RowCount;
            for ([_][]const u8{ "block.0", "block.23", "prompt" }) |stage| {
                try compare(&check, &chunked, clip, try std.fmt.bufPrint(&name, "r{d}/stream/{s}", .{ r, stage }), stage, try std.fmt.bufPrint(&label, "chunked {s}", .{stage}), encoder_bound);
            }

            // The clip's samples in 80 ms pieces: the front end's error included.
            var heard = Recorder.init(arena, h, clip.rows);
            var live = try nemotron.Stream.init(gpa, encoder, r, clip.prompt_id);
            defer live.deinit();
            live.observer = heard.observer();
            var spoken: std.ArrayList(f32) = .empty;
            defer spoken.deinit(gpa);
            at = 0;
            while (at < pcm.samples.len) : (at += 1280) try live.push(pcm.samples[at..@min(pcm.samples.len, at + 1280)], &spoken);
            try live.finish(&spoken);
            if (spoken.items.len != clip.rows * h) return error.RowCount;
            for ([_][]const u8{ "block.23", "prompt" }) |stage| {
                try compare(&check, &heard, clip, try std.fmt.bufPrint(&name, "r{d}/stream/{s}", .{ r, stage }), stage, try std.fmt.bufPrint(&label, "samples {s}", .{stage}), samples_bound);
            }
        }
    }
    if (check.failed) return error.OutsideTolerance;
    std.debug.print("Nemotron ASR encoder check passed ({d} clips).\n", .{index.clips.len});
}

fn compare(check: *Check, recorder: *Recorder, clip: Clip, fixture: []const u8, stage: []const u8, label: []const u8, bound: Bound) !void {
    const array = try find(clip, fixture);
    const want = try check.read(array);
    const got = try recorder.pick(stage, array.rows orelse return error.UnsupportedFixture);
    var stats: Stats = .{};
    stats.add(got, want);
    check.report(label, stats, bound);
}

// ---- --against: two files of the model, tensor by tensor ----

/// Counts over the tensors of two opened models.
const Tensors = struct {
    gpa: std.mem.Allocator,
    count: usize = 0,
    values: u64 = 0,
    /// Tensors with a value that differs, and the widest difference seen
    /// over the largest value of its tensor.
    differing: usize = 0,
    worst: f64 = 0,
    /// A difference where both sides hold F32 values, or another shape.
    failed: bool = false,

    fn floats(self: *Tensors, name: []const u8, got: []const f32, want: []const f32, exact: bool) void {
        self.count += 1;
        if (got.len != want.len) {
            std.debug.print("  {s}: {d} values against {d}\n", .{ name, got.len, want.len });
            self.failed = true;
            return;
        }
        self.values += got.len;
        var different: usize = 0;
        var diff: check_stats.Worst = .{};
        var reference: check_stats.Worst = .{};
        for (got, want) |g, w| {
            different += @intFromBool(g != w);
            diff.observe(@as(f64, g) - w);
            reference.observe(w);
        }
        if (diff.non_finite or reference.non_finite) self.failed = true;
        if (different == 0) return;
        self.differing += 1;
        self.worst = @max(self.worst, diff.value / reference.value);
        if (!exact) return;
        self.failed = true;
        std.debug.print("  {s}: {d} of {d} values differ, worst {e:.2}\n", .{ name, different, got.len, diff.shown() });
    }

    fn matrix(self: *Tensors, name: []const u8, got: inference.cpu.Matrix, want: inference.cpu.Matrix) !void {
        if (got.rows != want.rows or got.columns != want.columns) {
            std.debug.print("  {s}: {d} x {d} against {d} x {d}\n", .{ name, got.rows, got.columns, want.rows, want.columns });
            self.count += 1;
            self.failed = true;
            return;
        }
        const a = try decoded(self.gpa, got);
        defer self.gpa.free(a);
        const b = try decoded(self.gpa, want);
        defer self.gpa.free(b);
        self.floats(name, a, b, got.encoding == 0 and want.encoding == 0);
    }

    fn norm(self: *Tensors, name: []const u8, got: nemotron.Norm, want: nemotron.Norm) void {
        self.floats(name, got.weight, want.weight, true);
        self.floats(name, got.bias, want.bias, true);
    }

    fn linear(self: *Tensors, name: []const u8, got: nemotron.Linear, want: nemotron.Linear) !void {
        try self.matrix(name, got.weight, want.weight);
        self.floats(name, got.bias.?, want.bias.?, true);
    }

    fn decoded(gpa: std.mem.Allocator, m: inference.cpu.Matrix) ![]f32 {
        const out = try gpa.alloc(f32, m.rows * m.columns);
        errdefer gpa.free(out);
        const stride = m.bytes.len / m.rows;
        for (0..m.rows) |r| try inference.quant.row(m.encoding, m.bytes[r * stride ..][0..stride], out[r * m.columns ..][0..m.columns]);
        return out;
    }
};

/// Every tensor of `path` against `other`'s: equal value for value where both
/// hold F32, measured otherwise; an LSTM layer's biases as their sum, which is
/// all a GGUF holds. Then the pieces, prompts and tags, which must be equal.
fn compareModels(gpa: std.mem.Allocator, io: std.Io, path: []const u8, other: []const u8) !void {
    const a = try asr.Model.open(gpa, io, path);
    defer a.close();
    const b = try asr.Model.open(gpa, io, other);
    defer b.close();
    var t: Tensors = .{ .gpa = gpa };

    const ea = &a.encoder_binding.weights;
    const eb = &b.encoder_binding.weights;
    const ta = &a.transducer_binding.weights;
    const tb = &b.transducer_binding.weights;
    if (!std.meta.eql(ea.config, eb.config) or !std.meta.eql(ta.config, tb.config)) return error.ConfigurationsDiffer;
    t.floats("conv_in", ea.conv_in.weight, eb.conv_in.weight, true);
    t.floats("conv_in bias", ea.conv_in.bias, eb.conv_in.bias, true);
    for (0..2) |i| {
        t.floats("subsampling depthwise", ea.depthwise[i].weight, eb.depthwise[i].weight, true);
        t.floats("subsampling depthwise bias", ea.depthwise[i].bias, eb.depthwise[i].bias, true);
        try t.linear("subsampling pointwise", ea.pointwise[i], eb.pointwise[i]);
    }
    try t.linear("subsampling linear", ea.linear, eb.linear);
    for (ea.blocks, eb.blocks, 0..) |x, y, i| {
        inline for (comptime std.meta.fieldNames(nemotron.Block)) |field| {
            var buffer: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&buffer, "block {d} {s}", .{ i, field });
            switch (@FieldType(nemotron.Block, field)) {
                nemotron.Matrix => try t.matrix(name, @field(x, field), @field(y, field)),
                nemotron.Norm => t.norm(name, @field(x, field), @field(y, field)),
                else => t.floats(name, @field(x, field), @field(y, field), true),
            }
        }
    }
    try t.linear("prompt linear_1", ea.prompt_in, eb.prompt_in);
    try t.linear("prompt linear_2", ea.prompt_out, eb.prompt_out);
    try t.linear("encoder projector", ta.projector, tb.projector);
    try t.matrix("embedding", ta.embedding, tb.embedding);
    for (ta.layers, tb.layers, 0..) |x, y, i| {
        var buffer: [64]u8 = undefined;
        try t.matrix(try std.fmt.bufPrint(&buffer, "LSTM {d} input", .{i}), x.input.weight, y.input.weight);
        try t.matrix(try std.fmt.bufPrint(&buffer, "LSTM {d} recurrent", .{i}), x.recurrent.weight, y.recurrent.weight);
        const sums = .{ try biasSum(gpa, x), try biasSum(gpa, y) };
        defer gpa.free(sums[0]);
        defer gpa.free(sums[1]);
        t.floats(try std.fmt.bufPrint(&buffer, "LSTM {d} summed bias", .{i}), sums[0], sums[1], true);
    }
    try t.linear("decoder projector", ta.output, tb.output);
    try t.linear("joint head", ta.head, tb.head);
    std.debug.print("{d} tensors, {d} values: {d} tensors differ, worst |Δ| over its tensor's largest value {e:.2}\n", .{ t.count, t.values, t.differing, t.worst });

    // The joint's outputs, which are all a decoder emits. The blank is never
    // written, and the two files name it differently: special is enough.
    var pieces: usize = 0;
    for (0..ta.config.vocab) |n| {
        const id: u32 = @intCast(n);
        const same = (id == ta.config.blank or std.mem.eql(u8, a.table.piece(id) orelse "", b.table.piece(id) orelse "")) and a.table.isSpecial(id) == b.table.isSpecial(id) and
            std.mem.eql(u8, a.tags[id] orelse "", b.tags[id] orelse "");
        if (same) continue;
        pieces += 1;
        if (pieces <= 5) std.debug.print("  piece {d}: \"{s}\" special {} against \"{s}\" special {}\n", .{ id, a.table.piece(id) orelse "", a.table.isSpecial(id), b.table.piece(id) orelse "", b.table.isSpecial(id) });
    }
    const blank = ta.config.blank;
    std.debug.print("blank {d}: \"{s}\" against \"{s}\"", .{ blank, a.table.piece(blank) orelse "", b.table.piece(blank) orelse "" });
    for ([_]*const asr.Model{ a, b }) |m| for (ta.config.vocab..m.table.count()) |id| std.debug.print("; piece {d} \"{s}\" is past the joint's outputs", .{ id, m.table.piece(@intCast(id)) orelse "" });
    std.debug.print("\n", .{});
    const same_rules = std.mem.eql(u8, a.table.replacement, b.table.replacement) and a.table.strip_first == b.table.strip_first and std.mem.eql(bool, ta.word_start, tb.word_start);
    var prompts: usize = 0;
    if (a.prompts.len != b.prompts.len or a.default_prompt != b.default_prompt) prompts += 1;
    for (a.prompts[0..@min(a.prompts.len, b.prompts.len)], b.prompts[0..@min(a.prompts.len, b.prompts.len)]) |x, y| {
        if (x.id != y.id or !std.mem.eql(u8, x.locale, y.locale)) prompts += 1;
    }
    std.debug.print("{d} pieces and tags, {d} differ; decoding rules {s}; {d} prompts against {d}, {d} differ\n", .{ ta.config.vocab, pieces, if (same_rules) "equal" else "DIFFER", a.prompts.len, b.prompts.len, prompts });
    if (t.failed or pieces > 0 or prompts > 0 or !same_rules) return error.ModelsDiffer;
}

fn biasSum(gpa: std.mem.Allocator, layer: rnnt.Layer) ![]f32 {
    const out = try gpa.dupe(f32, layer.input.bias.?);
    if (layer.recurrent.bias) |more| for (out, more) |*v, m| {
        v.* += m;
    };
    return out;
}

// ---- --transducer: the projector, the greedy steps, the tokens and text ----

/// Relative bounds as above, about five times the first run's worst
/// (2026-10-27): projector 3.2e-6 and 2.4e-6, the logits at the trace's top
/// five ids 1.4e-5 and 6.8e-6 (the 80 ms pieces, the front end's error
/// included), the margins (top one minus top two) 1.7e-3 apart.
const projector_bound: Bound = .{ .max = 2e-5, .rms = 2e-5 };
const logit_bound: Bound = .{ .max = 1e-4, .rms = 5e-5 };
const margin_bound: f64 = 1e-2;
/// The language tags `tokenizer.json` marks special (nemotron-asr.md § Tokenizer).
const language_tags = 39;

/// Every greedy step as the decoder shows it: the row, the token, a copy of the logits.
const Steps = struct {
    arena: std.mem.Allocator,
    rows: std.ArrayList(usize) = .empty,
    tokens: std.ArrayList(u32) = .empty,
    logits: std.ArrayList([]const f32) = .empty,

    fn observer(self: *Steps) rnnt.Observer {
        return .{ .context = self, .record = record };
    }

    fn record(context: *anyopaque, step: rnnt.Step) void {
        const self: *Steps = @ptrCast(@alignCast(context));
        self.rows.append(self.arena, step.row) catch @panic("out of memory");
        self.tokens.append(self.arena, step.token) catch @panic("out of memory");
        self.logits.append(self.arena, self.arena.dupe(f32, step.logits) catch @panic("out of memory")) catch @panic("out of memory");
    }
};

/// Bounds of the Metal encoder's rows against the trace, relative as
/// above: F32 tiles and norms on the device against the authors' F32 on
/// the CPU. About five times the first run's worst (2026-10-27): 2.4e-6
/// and 3.7e-6, the prompt block's rows. The other bounds are the CPU's.
const metal_encoder_bound: Bound = .{ .max = 2e-5, .rms = 2e-5 };

fn checkTransducer(gpa: std.mem.Allocator, io: std.Io, arena: std.mem.Allocator, model_path: []const u8, fixtures: []const u8, engine: asr.Engine) !void {
    const model = try asr.Model.open(gpa, io, model_path);
    defer model.close();
    if (engine == .metal) try model.openMetal();
    const weights = &model.transducer_binding.weights;
    const c = weights.config;
    var check: Check = .{ .gpa = gpa, .arena = arena, .io = io, .fixtures = fixtures };
    const pins: ?Pins = switch (weights.projector.weight.encoding) {
        8 => try std.json.parseFromSliceLeaky(Pins, arena, try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "q8_0.json" }), arena, .limited(1 << 20)), .{}),
        else => null,
    };
    check.requantized = weights.projector.weight.encoding != 0;
    if (check.requantized) std.debug.print("requantized matrices: the trace's texts and its numbers loosely, the tokens {s}, {s}\n", .{
        if (pins != null) "pinned from the CPU's run" else "of a CPU run",
        if (engine == .metal) "every number the CPU's" else if (pins != null) "the logits too" else "no other number of its own",
    });
    const stage_bound = if (engine == .metal) metal_encoder_bound else encoder_bound;

    var tags: usize = 0;
    for (model.tags) |t| tags += @intFromBool(t != null);
    std.debug.print("{s}; piece table: {d} ids, {d} language tags, blank {d} special: {}\n", .{ @tagName(engine), model.table.count(), tags, c.blank, model.table.isSpecial(c.blank) });
    if (tags != language_tags or !model.table.isSpecial(c.blank)) return error.TokenizerMismatch;

    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
    const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
    const h = model.encoder.weights.config.hidden;
    if (index.clips.len == 0) return error.NoClips;

    for (index.clips, 0..) |clip, n| {
        std.debug.print("{s}: {d} rows, prompt {d}\n", .{ clip.name, clip.rows, clip.prompt_id });
        if (n == 0) {
            var decoder = try rnnt.Decoder.init(gpa, io, weights);
            defer decoder.deinit();
            var stats: Stats = .{};
            stats.add(decoder.g, try check.read(try find(clip, "decoder_start")));
            check.report("prediction of the start", stats, projector_bound);
        }
        const transcripts = clip.transcripts orelse return error.MissingFixture;
        const pinned = (try check.read(try find(clip, "features")))[0 .. clip.frames * mel.filters];
        const wav = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, clip.wav }), arena, .limited(16 << 20));
        try expectDigest(wav, clip.wav_sha256, clip.wav);
        var pcm = try audio.audio.decodeWav(gpa, wav, std.math.maxInt(u32));
        defer pcm.deinit(gpa);

        for ([_]usize{ 0, 3 }) |r| {
            var name: [64]u8 = undefined;
            var label: [64]u8 = undefined;
            // The whole clip from the pinned features, as one push.
            var steps: Steps = .{ .arena = arena };
            var stages = Recorder.init(arena, h, clip.rows);
            var tokens: std.ArrayList(rnnt.Token) = .empty;
            defer tokens.deinit(gpa);
            var rows: std.ArrayList(f32) = .empty;
            defer rows.deinit(gpa);
            // Requantized weights may split a text into other pieces than the
            // trace's; every path over the file must still give one answer,
            // the pinned one where its encoding has one.
            const pin: ?Pins.Run = if (pins) |p| for (p.runs) |run| {
                if (run.lookahead == r and std.mem.eql(u8, run.clip, clip.name)) break run;
            } else return error.MissingFixture else null;
            // What the device is held to: the CPU over the same file and input.
            const device = check.requantized and engine == .metal;
            const own_whole: ?Own = if (device) try ownOfFeatures(&check, model, r, clip, pinned) else null;
            const own_heard: ?Own = if (device or (check.requantized and pin == null)) try ownOfSamples(&check, model, r, clip, pcm.samples) else null;
            const reference: ?[]const rnnt.Token = if (pin) |p| try p.tokens(arena) else if (own_heard) |o| o.tokens else null;
            var projected: Projected = undefined;
            if (device) projected = try .init(arena, &stages, model.metal.?);
            var start = std.Io.Clock.awake.now(io);
            switch (engine) {
                .cpu => {
                    const encoded = try model.encoder.encode(gpa, pinned, r, clip.prompt_id, stages.observer());
                    defer gpa.free(encoded);
                    try rows.appendSlice(gpa, encoded);
                    var decoder = try rnnt.Decoder.init(gpa, io, weights);
                    defer decoder.deinit();
                    decoder.observer = steps.observer();
                    try decoder.push(rows.items, &tokens);
                },
                .metal => {
                    var stream = try audio.nemotron_metal.Stream.init(gpa, model.metal.?, r, clip.prompt_id);
                    defer stream.deinit();
                    stream.observer = if (device) projected.observer() else stages.observer();
                    stream.decoder.observer = steps.observer();
                    stream.rows_out = &rows;
                    try stream.pushFeatures(pinned, &tokens);
                    try stream.finish(&tokens);
                },
            }
            std.debug.print(" r = {d}, whole: {d} ms\n", .{ r, start.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds() });
            if (rows.items.len != clip.rows * h) return error.RowCount;
            if (r == 0) try compare(&check, &stages, clip, "subsampling", "subsampling", "subsampling", stage_bound);
            for ([_][]const u8{ "block.0", "block.11", "block.23", "prompt" }) |stage| {
                try compare(&check, &stages, clip, try std.fmt.bufPrint(&name, "r{d}/whole/{s}", .{ r, stage }), stage, try std.fmt.bufPrint(&label, "whole {s}", .{stage}), stage_bound);
            }
            const whole = try std.fmt.bufPrint(&name, "r{d}/whole", .{r});
            try compareProjector(&check, weights, clip, whole, rows.items, h);
            try compareSteps(&check, clip, whole, &steps, tokens.items, model, transcripts.map.get(whole) orelse return error.MissingFixture, reference);
            if (own_whole) |*own| try holdOwn(&check, whole, &stages, projected.rows, &steps, own);
            if (pin) |p| try p.hold(&check, whole, &steps);

            // The samples in 80 ms pieces through a transcriber.
            var heard = Recorder.init(arena, h, clip.rows);
            var live: Steps = .{ .arena = arena };
            var transcriber = try asr.Transcriber.init(gpa, model, r, clip.prompt_id, engine);
            defer transcriber.deinit();
            if (device) projected = try .init(arena, &heard, model.metal.?);
            transcriber.observe(if (device) projected.observer() else heard.observer(), live.observer());
            start = std.Io.Clock.awake.now(io);
            var at: usize = 0;
            while (at < pcm.samples.len) : (at += 1280) _ = try transcriber.push(pcm.samples[at..@min(pcm.samples.len, at + 1280)]);
            _ = try transcriber.finish();
            std.debug.print(" r = {d}, 80 ms pieces: {d} ms\n", .{ r, start.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds() });
            for ([_][]const u8{ "block.23", "prompt" }) |stage| {
                try compare(&check, &heard, clip, try std.fmt.bufPrint(&name, "r{d}/stream/{s}", .{ r, stage }), stage, try std.fmt.bufPrint(&label, "samples {s}", .{stage}), if (engine == .metal) metal_encoder_bound else samples_bound);
            }
            const streamed = try std.fmt.bufPrint(&name, "r{d}/stream", .{r});
            const all = heard.stages.get("prompt") orelse return error.StageNotTraced;
            try compareProjector(&check, weights, clip, streamed, all, h);
            const want = transcripts.map.get(streamed) orelse return error.MissingFixture;
            try compareSteps(&check, clip, streamed, &live, transcriber.tokens.items, model, want, reference);
            if (device) try holdOwn(&check, streamed, &heard, projected.rows, &live, &own_heard.?);
            if (pin) |p| try p.hold(&check, streamed, &live);
            var text: std.Io.Writer.Allocating = .init(arena);
            try transcriber.writeText(&text.writer);
            if (!std.mem.eql(u8, text.written(), want.text)) {
                std.debug.print("  transcriber text differs: {s}\n", .{text.written()});
                check.failed = true;
            }
            // After a reset, pieces that end mid-frame give the same tokens.
            transcriber.observe(null, null);
            try transcriber.reset();
            at = 0;
            while (at < pcm.samples.len) : (at += 1000) _ = try transcriber.push(pcm.samples[at..@min(pcm.samples.len, at + 1000)]);
            _ = try transcriber.finish();
            const same = if (reference) |tokens_| sameTokens(transcriber.tokens.items, tokens_) else asTraced(transcriber.tokens.items, want);
            std.debug.print("  {s}: after a reset, 1000-sample pieces: {d} tokens{s}\n", .{ streamed, transcriber.tokens.items.len, if (!same) " DIFFER" else if (reference != null) " as the CPU's" else " as traced" });
            if (!same) check.failed = true;
        }
    }
    if (check.failed) return error.OutsideTolerance;
    std.debug.print("Nemotron ASR transducer check passed ({s}, {d} clips).\n", .{ @tagName(engine), index.clips.len });
}

// ---- A requantized file against its own CPU run ----

/// One CPU run of a clip: every stage's rows, the projector's, the steps.
const Own = struct {
    stages: Recorder,
    projected: []const f32,
    steps: Steps,
    tokens: []const rnnt.Token,

    fn init(check: *Check, model: *const asr.Model, stages: Recorder, steps: Steps, tokens: []const rnnt.Token) !Own {
        const weights = &model.transducer_binding.weights;
        const rows = stages.stages.get("prompt") orelse return error.StageNotTraced;
        const projected = try check.arena.alloc(f32, stages.rows * weights.config.hidden);
        try inference.cpu.dense.product(check.io, .{ .rows = stages.rows, .x = rows, .w = weights.projector.weight, .bias = weights.projector.bias }, projected);
        return .{ .stages = stages, .projected = projected, .steps = steps, .tokens = try check.arena.dupe(rnnt.Token, tokens) };
    }
};

fn ownOfFeatures(check: *Check, model: *const asr.Model, r: usize, clip: Clip, features: []const f32) !Own {
    var stages = Recorder.init(check.arena, model.encoder.weights.config.hidden, clip.rows);
    var steps: Steps = .{ .arena = check.arena };
    var tokens: std.ArrayList(rnnt.Token) = .empty;
    defer tokens.deinit(check.gpa);
    const rows = try model.encoder.encode(check.gpa, features, r, clip.prompt_id, stages.observer());
    defer check.gpa.free(rows);
    var decoder = try rnnt.Decoder.init(check.gpa, check.io, &model.transducer_binding.weights);
    defer decoder.deinit();
    decoder.observer = steps.observer();
    try decoder.push(rows, &tokens);
    return .init(check, model, stages, steps, tokens.items);
}

fn ownOfSamples(check: *Check, model: *asr.Model, r: usize, clip: Clip, samples: []const f32) !Own {
    var stages = Recorder.init(check.arena, model.encoder.weights.config.hidden, clip.rows);
    var steps: Steps = .{ .arena = check.arena };
    var transcriber = try asr.Transcriber.init(check.gpa, model, r, clip.prompt_id, .cpu);
    defer transcriber.deinit();
    transcriber.observe(stages.observer(), steps.observer());
    _ = try transcriber.push(samples);
    _ = try transcriber.finish();
    return .init(check, model, stages, steps, transcriber.tokens.items);
}

/// A `Recorder` that also keeps the device's projector rows, which the plan
/// holds until the next command buffer.
const Projected = struct {
    recorder: *Recorder,
    plan: *audio.nemotron_metal.Plan,
    width: usize,
    rows: []f32,

    fn init(arena: std.mem.Allocator, recorder: *Recorder, plan: *audio.nemotron_metal.Plan) !Projected {
        const width = plan.transducer.config.hidden;
        const rows = try arena.alloc(f32, recorder.rows * width);
        @memset(rows, std.math.nan(f32));
        return .{ .recorder = recorder, .plan = plan, .width = width, .rows = rows };
    }

    fn observer(self: *Projected) nemotron.Observer {
        return .{ .context = self, .record = record };
    }

    fn record(context: *anyopaque, stage: nemotron.Stage, first: usize, rows: []const f32) void {
        const self: *Projected = @ptrCast(@alignCast(context));
        Recorder.record(self.recorder, stage, first, rows);
        if (stage != .prompt) return;
        const end = @min(self.recorder.rows, first + rows.len / self.recorder.hidden);
        if (first < end) @memcpy(self.rows[first * self.width .. end * self.width], self.plan.e.floats()[0 .. (end - first) * self.width]);
    }
};

/// Metal's rows and logits against the CPU's over the same file and input.
fn holdOwn(check: *Check, run: []const u8, stages: *const Recorder, projected: []const f32, steps: *const Steps, own: *const Own) !void {
    var label: [64]u8 = undefined;
    for ([_][]const u8{ "subsampling", "block.0", "block.11", "block.23", "prompt" }) |stage| {
        var stats: Stats = .{};
        stats.add(stages.stages.get(stage) orelse return error.StageNotTraced, own.stages.stages.get(stage) orelse return error.StageNotTraced);
        check.hold(try std.fmt.bufPrint(&label, "{s} {s}, CPU", .{ run, stage }), stats, own_bound);
    }
    var stats: Stats = .{};
    stats.add(projected, own.projected);
    check.hold(try std.fmt.bufPrint(&label, "{s} projector, CPU", .{run}), stats, own_projector_bound);

    var logits: PerStep = .{};
    if (steps.logits.items.len != own.steps.logits.items.len) {
        std.debug.print("  {s}: {d} steps, the CPU {d}  OVER\n", .{ run, steps.logits.items.len, own.steps.logits.items.len });
        check.failed = true;
        return;
    }
    for (steps.logits.items, own.steps.logits.items) |got, want| logits.add(got, want);
    logits.hold(check, run, "every logit, the CPU's", own_logit_bound);
}

/// Each step's logits relative to that step's largest: the rows of a
/// confident blank are tens of times the others', and would hide them.
const PerStep = struct {
    max: check_stats.Worst = .{},
    rms: check_stats.Worst = .{},

    fn add(self: *PerStep, got: []const f32, want: []const f32) void {
        var stats: Stats = .{};
        stats.add(got, want);
        self.max.observe(stats.scaled());
        self.rms.observe(stats.rms());
    }

    fn hold(self: PerStep, check: *Check, run: []const u8, what: []const u8, bound: Bound) void {
        const good = self.max.count > 0 and self.max.within(bound.max) and self.rms.within(bound.rms);
        if (!good) check.failed = true;
        std.debug.print("  {s}: {s}, {d} steps: worst step {e:.2} (bound {e:.1}), rel RMS {e:.2} (bound {e:.1}){s}\n", .{ run, what, self.max.count, self.max.shown(), bound.max, self.rms.shown(), bound.rms, if (good) "" else "  OVER" });
    }
};

// ---- --agree: Metal's tokens against the CPU's ----

/// Every `--clip` under `auto` at every lookahead: on Metal at once and in
/// 80 ms pieces, the ids and rows the CPU gives for the clip at once.
fn checkAgreement(gpa: std.mem.Allocator, io: std.Io, arena: std.mem.Allocator, model_path: []const u8, paths: []const []const u8) !void {
    if (paths.len == 0) return error.ExpectedClipPath;
    const model = try asr.Model.open(gpa, io, model_path);
    defer model.close();
    try model.openMetal();
    var disagreements: usize = 0;
    for (nemotron.lookaheads) |r| {
        var tokens: usize = 0;
        var differ: [2]usize = .{ 0, 0 };
        for (paths) |path| {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(audio.audio.max_bytes));
            var pcm = try audio.audio.decode(gpa, bytes, std.math.maxInt(u32));
            defer pcm.deinit(gpa);
            var cpu = try asr.Transcriber.init(gpa, model, r, model.default_prompt, .cpu);
            defer cpu.deinit();
            _ = try cpu.push(pcm.samples);
            _ = try cpu.finish();
            tokens += cpu.tokens.items.len;
            for (&differ, [_]usize{ pcm.samples.len, 1280 }) |*count, piece| {
                var device = try asr.Transcriber.init(gpa, model, r, model.default_prompt, .metal);
                defer device.deinit();
                var at: usize = 0;
                while (at < pcm.samples.len) : (at += piece) _ = try device.push(pcm.samples[at..@min(pcm.samples.len, at + piece)]);
                _ = try device.finish();
                if (sameTokens(device.tokens.items, cpu.tokens.items)) continue;
                count.* += 1;
                const got = device.tokens.items;
                const want = cpu.tokens.items;
                const at_token = for (0..@min(got.len, want.len)) |k| {
                    if (got[k].id != want[k].id or got[k].row != want[k].row) break k;
                } else @min(got.len, want.len);
                const same_text = std.mem.eql(u8, try textOf(arena, got, model), try textOf(arena, want, model));
                std.debug.print("  r = {d}, {s}, pieces of {d} samples: {d} tokens, the CPU {d}, other from token {d}; text {s}\n", .{ r, std.fs.path.basename(path), piece, got.len, want.len, at_token, if (same_text) "equal" else "DIFFERS" });
                if (at_token < got.len and at_token < want.len) std.debug.print("    {s} at row {d}, the CPU {s} at row {d}\n", .{ model.table.piece(got[at_token].id) orelse "", got[at_token].row, model.table.piece(want[at_token].id) orelse "", want[at_token].row });
            }
        }
        std.debug.print("r = {d}: {d} clips, {d} tokens; Metal differs on {d} whole, {d} streamed\n", .{ r, paths.len, tokens, differ[0], differ[1] });
        disagreements += differ[0] + differ[1];
    }
    if (disagreements > 0) return error.TokensDiffer;
}

// ---- --bench: time per chunk, real-time factors, the final delay ----

/// Times each clip on `engine` (the trace's, or the `--clip` files under
/// `auto`; after one warm-up pass): the whole clip at once; then 80 ms
/// pieces back to back and paced at real time, each push timed (a push that
/// completes a chunk runs the encoder), and the final transcript's delay
/// after the audio ends: the last push and `finish`.
fn benchmark(gpa: std.mem.Allocator, io: std.Io, arena: std.mem.Allocator, model_path: []const u8, fixtures: []const u8, paths: []const []const u8, engine: asr.Engine) !void {
    const opening = std.Io.Clock.awake.now(io);
    const model = try asr.Model.open(gpa, io, model_path);
    defer model.close();
    const opened = elapsedMs(io, opening);
    if (engine == .metal) try model.openMetal();
    std.debug.print("opened in {d:.0} ms, the Metal plan in {d:.0} ms more, {d:.1} MB of device buffers beside the mapped file\n", .{ opened, elapsedMs(io, opening) - opened, @as(f64, @floatFromInt(model.deviceBytes())) / 1e6 });
    const Timed = struct { name: []const u8, file: []const u8, prompt: usize };
    var clips: std.ArrayList(Timed) = .empty;
    if (paths.len == 0) {
        const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
        const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
        for (index.clips) |c| try clips.append(arena, .{ .name = c.name, .file = try std.fs.path.join(arena, &.{ fixtures, c.wav }), .prompt = c.prompt_id });
    } else for (paths) |path| try clips.append(arena, .{ .name = std.fs.path.basename(path), .file = path, .prompt = model.default_prompt });
    const rounds = 3;
    for (clips.items) |clip| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, clip.file, arena, .limited(audio.audio.max_bytes));
        var pcm = try audio.audio.decode(gpa, bytes, std.math.maxInt(u32));
        defer pcm.deinit(gpa);
        const seconds = @as(f64, @floatFromInt(pcm.samples.len)) / mel.sample_rate;
        for ([_]usize{ 0, 3 }) |r| {
            var transcriber = try asr.Transcriber.init(gpa, model, r, clip.prompt, engine);
            defer transcriber.deinit();
            // Warm-up: pipelines, page-ins, the first command buffers.
            _ = try transcriber.push(pcm.samples);
            _ = try transcriber.finish();
            var best_whole: f64 = std.math.inf(f64);
            for (0..rounds) |_| {
                try transcriber.reset();
                const t0 = std.Io.Clock.awake.now(io);
                _ = try transcriber.push(pcm.samples);
                _ = try transcriber.finish();
                best_whole = @min(best_whole, elapsedMs(io, t0));
            }
            std.debug.print("{s} {s} r = {d}: {d:.2} s of audio; whole clip {d:.1} ms (RTF {d:.4})\n", .{ @tagName(engine), clip.name, r, seconds, best_whole, best_whole / 1000 / seconds });
            for ([_]bool{ false, true }) |paced| {
                var chunk_ms: std.ArrayList(f64) = .empty;
                var other_ms: std.ArrayList(f64) = .empty;
                var busy: f64 = 0;
                var finals: std.ArrayList(f64) = .empty;
                var encode_ms: f64 = 0;
                var joint_ms: f64 = 0;
                var lstm_ms: f64 = 0;
                var chunks: usize = 0;
                for (0..rounds) |_| {
                    try transcriber.reset();
                    const t0 = std.Io.Clock.awake.now(io);
                    var at: usize = 0;
                    var last: f64 = 0;
                    while (at < pcm.samples.len) : (at += 1280) {
                        if (paced) {
                            // The piece's audio ends at (at + 1280) / 16000 s after t0.
                            const due: i96 = @intCast(@divTrunc(@as(i128, at + 1280) * std.time.ns_per_s, mel.sample_rate));
                            const elapsed = t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
                            if (due > elapsed) try io.sleep(.fromNanoseconds(due - elapsed), .awake);
                        }
                        const rows_before = transcriber.rowsDecoded();
                        const p0 = std.Io.Clock.awake.now(io);
                        _ = try transcriber.push(pcm.samples[at..@min(pcm.samples.len, at + 1280)]);
                        const took = elapsedMs(io, p0);
                        busy += took;
                        last = took;
                        try (if (transcriber.rowsDecoded() > rows_before) &chunk_ms else &other_ms).append(arena, took);
                    }
                    const f0 = std.Io.Clock.awake.now(io);
                    _ = try transcriber.finish();
                    const tail = elapsedMs(io, f0);
                    try finals.append(arena, last + tail);
                    busy += tail;
                    if (engine == .metal) {
                        const s = transcriber.run.metal.stats;
                        encode_ms += nsToMs(s.encode_ns);
                        joint_ms += nsToMs(s.joint_ns);
                        lstm_ms += nsToMs(s.lstm_ns);
                        chunks += s.chunks;
                    }
                }
                std.mem.sortUnstable(f64, chunk_ms.items, {}, std.sort.asc(f64));
                std.mem.sortUnstable(f64, other_ms.items, {}, std.sort.asc(f64));
                std.mem.sortUnstable(f64, finals.items, {}, std.sort.asc(f64));
                const per = @as(f64, @floatFromInt(rounds));
                std.debug.print("  80 ms pieces{s}: chunk push median {d:.2} ms, p90 {d:.2}, max {d:.2} ({d} per round); other pushes median {d:.2} ms; final delay median {d:.1} ms; busy {d:.1} ms (RTF {d:.4})\n", .{
                    if (paced) " at real time" else " back to back",
                    percentile(chunk_ms.items, 50),
                    percentile(chunk_ms.items, 90),
                    percentile(chunk_ms.items, 100),
                    chunk_ms.items.len / rounds,
                    percentile(other_ms.items, 50),
                    percentile(finals.items, 50),
                    busy / per,
                    busy / per / 1000 / seconds,
                });
                if (engine == .metal) std.debug.print("    split per round: encoder (with the first joint batch) {d:.1} ms over {d} command buffers, later joint batches {d:.1} ms, LSTM {d:.1} ms\n", .{ encode_ms / per, chunks / rounds, joint_ms / per, lstm_ms / per });
            }
            if (engine == .metal) try profileRound(arena, &transcriber, pcm.samples);
        }
    }
}

/// One round in 80 ms pieces with every dispatch timed: where a chunk's
/// GPU time goes, by kernel and shape (dispatches each in their own
/// encoder, so the sum exceeds an unprofiled round's).
fn profileRound(arena: std.mem.Allocator, transcriber: *asr.Transcriber, samples: []const f32) !void {
    const backend = &transcriber.model.metal.?.backend;
    if (backend.profile == null) {
        var diagnostic: [512]u8 = @splat(0);
        try backend.enableProfiling(4096, &diagnostic);
    }
    const profile = &backend.profile.?;
    try transcriber.reset();
    profile.clear();
    var at: usize = 0;
    while (at < samples.len) : (at += 1280) _ = try transcriber.push(samples[at..@min(samples.len, at + 1280)]);
    _ = try transcriber.finish();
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
    std.debug.print("  profile: {d:.1} ms of dispatches, {d:.1} ms GPU, {d} command buffers\n", .{ sum * 1000, profile.gpu_seconds * 1000, profile.command_buffers });
    for (rows.items[0..@min(rows.items.len, 16)]) |r| std.debug.print("    {s:<20} {d:>5}x{d:<5} {d:>6} calls {d:>8.2} ms  {d:>6.1} GB/s\n", .{ @tagName(r.key.kernel), r.key.rows, r.key.columns, r.total.dispatches, r.total.seconds * 1000, @as(f64, @floatFromInt(r.total.bytes)) / r.total.seconds / 1e9 });
}

fn elapsedMs(io: std.Io, since: std.Io.Timestamp) f64 {
    return nsToMs(@intCast(since.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds()));
}

fn nsToMs(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

/// The `p`-th percentile of sorted `values` (nearest rank), 0 when empty.
fn percentile(values: []const f64, p: usize) f64 {
    if (values.len == 0) return 0;
    const rank = @max(1, (p * values.len + 99) / 100);
    return values[@min(values.len, rank) - 1];
}

/// `encoder_projector` of the encoder's `rows` at the pinned rows, against the trace.
fn compareProjector(check: *Check, weights: *const rnnt.Weights, clip: Clip, run: []const u8, rows: []const f32, h: usize) !void {
    const c = weights.config;
    var name: [64]u8 = undefined;
    const array = try find(clip, try std.fmt.bufPrint(&name, "{s}/projector", .{run}));
    const want = try check.read(array);
    const picked = array.rows orelse return error.UnsupportedFixture;
    const x = try check.arena.alloc(f32, picked.len * h);
    for (picked, 0..) |r, i| @memcpy(x[i * h ..][0..h], rows[r * h ..][0..h]);
    const got = try check.arena.alloc(f32, picked.len * c.hidden);
    try inference.cpu.dense.product(check.io, .{ .rows = picked.len, .x = x, .w = weights.projector.weight, .bias = weights.projector.bias }, got);
    var stats: Stats = .{};
    stats.add(got, want);
    check.report(try std.fmt.bufPrint(&name, "{s} projector", .{run}), stats, projector_bound);
}

/// Step for step against the trace: the row, the argmax (exactly), the
/// logits at the trace's top five ids, the margins; then the tokens and text.
/// With `reference` (requantized weights) the logits are compared up to the
/// first other step, the tokens against it, and only the text against the trace.
fn compareSteps(check: *Check, clip: Clip, run: []const u8, steps: *const Steps, tokens: []const rnnt.Token, model: *const asr.Model, want: Transcript, reference: ?[]const rnnt.Token) !void {
    var name: [64]u8 = undefined;
    const step_rows = try check.readAs(i32, "i32", try find(clip, try std.fmt.bufPrint(&name, "{s}/step_rows", .{run})));
    const top_ids = try check.readAs(i32, "i32", try find(clip, try std.fmt.bufPrint(&name, "{s}/top_ids", .{run})));
    const top_logits = try check.read(try find(clip, try std.fmt.bufPrint(&name, "{s}/top_logits", .{run})));
    if (step_rows.len == 0) return error.UnsupportedFixture;
    const top = top_ids.len / step_rows.len;
    if (step_rows.len != want.steps or (reference == null and steps.rows.items.len != step_rows.len)) {
        std.debug.print("  {s}: {d} steps, the trace {d}  OVER\n", .{ run, steps.rows.items.len, step_rows.len });
        check.failed = true;
        return;
    }
    var stats: Stats = .{};
    var mismatched: usize = 0;
    var ours_smallest: check_stats.Least = .{};
    var theirs_smallest: check_stats.Least = .{};
    var margin_gap: check_stats.Worst = .{};
    var compared: usize = 0;
    for (0..@min(step_rows.len, steps.rows.items.len)) |s| {
        const logits = steps.logits.items[s];
        if (steps.rows.items[s] != step_rows[s] or steps.tokens.items[s] != top_ids[s * top]) mismatched += 1;
        // Past another token the prediction network's history differs.
        if (reference != null and mismatched > 0) break;
        compared += 1;
        for (0..top) |k| stats.add(&.{logits[@intCast(top_ids[s * top + k])]}, &.{top_logits[s * top + k]});
        // Our runner-up over the whole row, against theirs.
        const best = rnnt.argmax(logits);
        var second: f32 = -std.math.inf(f32);
        for (logits, 0..) |v, i| if (i != best) {
            // A NaN anywhere poisons the margin rather than being skipped.
            second = if (std.math.isNan(v) or std.math.isNan(second)) std.math.nan(f32) else @max(second, v);
        };
        const ours = @as(f64, logits[best]) - second;
        const theirs = @as(f64, top_logits[s * top]) - top_logits[s * top + 1];
        ours_smallest.observe(ours);
        theirs_smallest.observe(theirs);
        margin_gap.observe(ours - theirs);
    }
    var label: [64]u8 = undefined;
    check.hold(try std.fmt.bufPrint(&label, "{s} top-{d} logits", .{ run, top }), stats, if (check.requantized) requantized_logit_bound else logit_bound);
    if (reference) |tokens_| {
        const same = sameTokens(tokens, tokens_);
        const traced = asTraced(tokens, want);
        const text = try textOf(check.arena, tokens, model);
        const text_same = std.mem.eql(u8, text, want.text);
        std.debug.print("  {s}: {d} of the trace's {d} steps before another token; {d} tokens{s}{s}, text \"{s}\"{s}\n", .{ run, compared, step_rows.len, tokens.len, if (same) " as the CPU's" else " DIFFER from the CPU's", if (traced) " and as traced" else ", split otherwise than traced", text, if (text_same) "" else "  DIFFERS" });
        if (!same or !text_same) check.failed = true;
        return;
    }
    // Margins agree with the trace's, and the smallest exceeds their
    // disagreement: no argmax matched by luck.
    const sane = margin_gap.within(margin_bound) and !ours_smallest.non_finite and ours_smallest.value > margin_gap.value;
    std.debug.print("  {s}: {d} steps, {d} differ; smallest margin {d:.4} (trace {d:.4}), margins within {e:.2} (bound {e:.1}){s}\n", .{ run, step_rows.len, mismatched, ours_smallest.shown(), theirs_smallest.shown(), margin_gap.shown(), margin_bound, if (mismatched > 0 or !sane) "  OVER" else "" });
    if (mismatched > 0 or !sane) check.failed = true;

    const same = asTraced(tokens, want);
    const text = try textOf(check.arena, tokens, model);
    const text_same = std.mem.eql(u8, text, want.text);
    std.debug.print("  {s}: {d} tokens{s}, text \"{s}\"{s}\n", .{ run, tokens.len, if (same) " as traced" else " DIFFER", text, if (text_same) "" else "  DIFFERS" });
    if (!same or !text_same) check.failed = true;
}

/// `q8_0.json`: what a CPU run of the Q8_0 file gives per clip and
/// lookahead, whole and streamed alike: the tokens, and each greedy step's
/// `pinned_top` largest logits. The file they come from is named there.
const Pins = struct {
    source: []const u8,
    sha256: []const u8,
    runs: []const Run,

    const pinned_top = 5;

    const Run = struct {
        clip: []const u8,
        lookahead: usize,
        ids: []const u32,
        rows: []const u32,
        /// `pinned_top` a step, largest first; the logits to 1e-4.
        top_ids: []const u32,
        top_logits: []const f64,

        fn tokens(self: Run, arena: std.mem.Allocator) ![]const rnnt.Token {
            if (self.ids.len != self.rows.len) return error.UnsupportedFixture;
            const out = try arena.alloc(rnnt.Token, self.ids.len);
            for (out, self.ids, self.rows) |*token, id, row| token.* = .{ .id = id, .row = row };
            return out;
        }

        fn hold(self: Run, check: *Check, run: []const u8, steps: *const Steps) !void {
            const n = self.top_ids.len / pinned_top;
            if (self.top_ids.len != n * pinned_top or self.top_logits.len != self.top_ids.len) return error.UnsupportedFixture;
            if (steps.logits.items.len != n) {
                std.debug.print("  {s}: {d} steps, pinned {d}  OVER\n", .{ run, steps.logits.items.len, n });
                check.failed = true;
                return;
            }
            var logits: PerStep = .{};
            for (steps.logits.items, 0..) |row, s| {
                var got: [pinned_top]f32 = undefined;
                var want: [pinned_top]f32 = undefined;
                for (&got, &want, self.top_ids[s * pinned_top ..][0..pinned_top], self.top_logits[s * pinned_top ..][0..pinned_top]) |*g, *w, id, logit| {
                    if (id >= row.len) return error.UnsupportedFixture;
                    g.* = row[id];
                    w.* = @floatCast(logit);
                }
                logits.add(&got, &want);
            }
            logits.hold(check, run, "top logits, the pinned", pinned_logit_bound);
        }
    };
};

/// Writes `Pins` of a GGUF to the standard output.
fn pinTokens(gpa: std.mem.Allocator, io: std.Io, arena: std.mem.Allocator, model_path: []const u8, fixtures: []const u8) !void {
    const model = try asr.Model.open(gpa, io, model_path);
    defer model.close();
    if (model.source != .gguf) return error.UnsupportedFixture;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(model.source.gguf.mapping.memory, &digest, .{});
    const index_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, "index.json" }), arena, .limited(1 << 20));
    const index = try std.json.parseFromSliceLeaky(Index, arena, index_text, .{ .ignore_unknown_fields = true });
    var runs: std.ArrayList(Pins.Run) = .empty;
    for (index.clips) |clip| {
        const wav = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ fixtures, clip.wav }), arena, .limited(16 << 20));
        try expectDigest(wav, clip.wav_sha256, clip.wav);
        var pcm = try audio.audio.decodeWav(gpa, wav, std.math.maxInt(u32));
        defer pcm.deinit(gpa);
        for ([_]usize{ 0, 3 }) |r| {
            var transcriber = try asr.Transcriber.init(gpa, model, r, clip.prompt_id, .cpu);
            defer transcriber.deinit();
            var steps: Steps = .{ .arena = arena };
            transcriber.observe(null, steps.observer());
            _ = try transcriber.push(pcm.samples);
            _ = try transcriber.finish();
            const tokens = transcriber.tokens.items;
            const top_ids = try arena.alloc(u32, steps.logits.items.len * Pins.pinned_top);
            const top_logits = try arena.alloc(f64, top_ids.len);
            for (steps.logits.items, 0..) |row, s| for (0..Pins.pinned_top) |k| {
                const taken = top_ids[s * Pins.pinned_top ..][0..k];
                var best: ?usize = null;
                for (row, 0..) |v, id| {
                    if (std.mem.indexOfScalar(u32, taken, @intCast(id)) == null and (best == null or v > row[best.?])) best = id;
                }
                top_ids[s * Pins.pinned_top + k] = @intCast(best.?);
                top_logits[s * Pins.pinned_top + k] = @round(@as(f64, row[best.?]) * 1e4) / 1e4;
            };
            const ids = try arena.alloc(u32, tokens.len);
            const rows = try arena.alloc(u32, tokens.len);
            for (tokens, ids, rows) |token, *id, *row| {
                id.* = token.id;
                row.* = token.row;
            }
            try runs.append(arena, .{ .clip = clip.name, .lookahead = r, .ids = ids, .rows = rows, .top_ids = top_ids, .top_logits = top_logits });
        }
    }
    var buffer: [4096]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &buffer);
    try std.json.Stringify.value(Pins{ .source = std.fs.path.basename(model_path), .sha256 = &std.fmt.bytesToHex(digest, .lower), .runs = runs.items }, .{}, &out.interface);
    try out.interface.writeByte('\n');
    try out.interface.flush();
}

fn asTraced(tokens: []const rnnt.Token, want: Transcript) bool {
    if (tokens.len != want.ids.len) return false;
    for (tokens, want.ids, want.rows) |t, id, row| if (t.id != id or t.row != row) return false;
    return true;
}

fn sameTokens(tokens: []const rnnt.Token, want: []const rnnt.Token) bool {
    if (tokens.len != want.len) return false;
    for (tokens, want) |t, w| if (t.id != w.id or t.row != w.row) return false;
    return true;
}

fn textOf(arena: std.mem.Allocator, tokens: []const rnnt.Token, model: *const asr.Model) ![]const u8 {
    const ids = try arena.alloc(u32, tokens.len);
    for (tokens, ids) |t, *id| id.* = t.id;
    var text: std.Io.Writer.Allocating = .init(arena);
    try model.table.decode(ids, &text.writer);
    return text.written();
}
