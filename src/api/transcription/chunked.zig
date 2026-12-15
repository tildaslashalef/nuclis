//! A whole recording through Cohere Transcribe for the file route, a group
//! of chunks of at most 35 s a step, with the text and the segments
//! `nuclis transcribe` gives. Holds one chunk's samples, a few chunks'
//! features and the transcript, never the recording. Runs on the GPU
//! worker, the file read by a task of its own.
//! docs/guide/api-transcription.md § Long recordings.
const std = @import("std");
const inference = @import("inference");
const transcript = @import("../../audio/transcript.zig");

const audio = inference.audio.audio;
const cohere = inference.audio.cohere_transcribe;
const Timing = inference.audio.cohere_heads.Timing;

/// The longest recording: a small upload can hold far more silence.
pub const max_hours = 24;
pub const max_samples: u64 = max_hours * std.time.s_per_hour * audio.sample_rate;

/// The texts of the chunks so far, joined with a space and without: which
/// of the two is the transcript depends on the whole text (`Model.spaced`).
pub const Texts = struct {
    gpa: std.mem.Allocator,
    spaced: std.ArrayList(u8) = .empty,
    tight: std.ArrayList(u8) = .empty,
    separated: bool = true,
    /// What each chunk of the last group with text added, in `spaced`.
    added: [cohere.max_group]struct { start: usize, end: usize } = undefined,
    added_count: usize = 0,

    pub fn deinit(self: *Texts) void {
        self.spaced.deinit(self.gpa);
        self.tight.deinit(self.gpa);
        self.* = undefined;
    }

    /// A group begins: `delta` counts from its first text.
    fn begin(self: *Texts) void {
        self.added_count = 0;
    }

    /// Adds a chunk's text, not empty; at most `max_group` after `begin`.
    fn add(self: *Texts, model: *const cohere.Model, prompt: cohere.Prompt, chunk: []const u8) !void {
        const first = self.spaced.items.len == 0;
        if (!first) try self.spaced.append(self.gpa, ' ');
        const bare = self.spaced.items.len;
        try self.spaced.appendSlice(self.gpa, chunk);
        try self.tight.appendSlice(self.gpa, chunk);
        self.separated = model.spaced(prompt, self.tight.items);
        self.added[self.added_count] = .{ .start = if (!first and self.separated) bare - 1 else bare, .end = self.spaced.items.len };
        self.added_count += 1;
    }

    /// The transcript so far.
    pub fn text(self: *const Texts) []const u8 {
        return if (self.separated) self.spaced.items else self.tight.items;
    }

    /// What the group's text `i` added to it.
    pub fn delta(self: *const Texts, i: usize) []const u8 {
        const a = self.added[i];
        return self.spaced.items[a.start..a.end];
    }
};

/// A file's chunks, refused where the file is at fault: `failure` says
/// why once `next` gave `SourceFailed`.
const Guard = struct {
    reader: cohere.ReaderSource,
    /// The most samples a recording may hold.
    limit: u64,
    failure: ?(audio.Error || error{ AudioTooLong, SamplesOutOfRange }) = null,

    fn source(self: *Guard) cohere.Source {
        return .{ .context = self, .next = next };
    }

    fn next(context: *anyopaque) cohere.Source.Error!?[]const f32 {
        const self: *Guard = @ptrCast(@alignCast(context));
        const inner = self.reader.source();
        const samples = inner.next(inner.context) catch |err| {
            self.failure = self.reader.failure;
            return err;
        };
        self.failure = if (self.reader.samples > self.limit)
            error.AudioTooLong
        else if (samples != null and overflows(samples.?)) // checked: the same condition tests it
            error.SamplesOutOfRange
        else
            return samples;
        return error.SourceFailed;
    }
};

/// Whether the difference of two samples can pass `f32`, as the features'
/// pre-emphasis takes it.
fn overflows(samples: []const f32) bool {
    for (samples) |x| if (@abs(x) > std.math.floatMax(f32) / 2) return true;
    return false;
}

/// Borrows the model, the reader, the texts, and the segmenter. Must not
/// move between `start` and `deinit`: the task that reads the file points
/// into it.
pub const Run = struct {
    gpa: std.mem.Allocator,
    model: *const cohere.Model,
    texts: *Texts,
    segmenter: *transcript.Segmenter,
    prompt: cohere.Prompt,
    transcriber: cohere.Transcriber,
    guard: Guard,
    /// Set when the request needs word times: nothing is spent on them for any other.
    timing: ?Timing,
    recording: cohere.Recording,
    group: [cohere.max_group]cohere.Decoded = @splat(.{}),
    /// A group's texts, or with `timing` every chunk's text and words: the
    /// segments are made at the end, when it is known how chunks join.
    arena: std.heap.ArenaAllocator,
    timed: std.ArrayList(cohere.Chunk) = .empty,
    /// Samples transcribed.
    fed: u64 = 0,
    chunks: usize = 0,
    /// The most chunks one step took.
    largest_group: usize = 0,
    /// Chunks that stopped at the token limit, before their end.
    truncated: usize = 0,
    finished: bool = false,

    /// Begins reading; `self` is undefined after an error.
    pub fn start(self: *Run, gpa: std.mem.Allocator, io: std.Io, model: *const cohere.Model, reader: *audio.Reader, texts: *Texts, segmenter: *transcript.Segmenter, prompt: cohere.Prompt, timed: bool, limit: u64) !void {
        self.* = .{ .gpa = gpa, .model = model, .texts = texts, .segmenter = segmenter, .prompt = prompt, .transcriber = undefined, .guard = undefined, .timing = null, .recording = undefined, .arena = .init(gpa) };
        self.transcriber = try .init(gpa, io, model, if (model.metal != null) .metal else .cpu);
        errdefer self.transcriber.deinit();
        self.guard = .{ .reader = try .init(gpa, reader), .limit = limit };
        errdefer self.guard.reader.deinit();
        if (timed) {
            self.timing = try model.timing(gpa, io);
            self.transcriber.timing = &self.timing.?; // checked: assigned above
        }
        self.recording.start(&self.transcriber, self.guard.source(), prompt);
    }

    /// Joins the reading task: at most one chunk's decoding away.
    pub fn deinit(self: *Run) void {
        self.recording.finish();
        if (self.timing) |*t| t.deinit();
        self.guard.reader.deinit();
        self.transcriber.deinit();
        for (&self.group) |*d| d.tokens.deinit(self.gpa);
        self.timed.deinit(self.gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Whether `step` would wait for the file to decode.
    pub fn waits(self: *Run) bool {
        return self.recording.ready() == 0;
    }

    /// The samples before `step` failed with `err`: those read when the file
    /// was at fault (its task has ended), else those transcribed.
    pub fn read(self: *const Run, err: anyerror) u64 {
        return switch (err) {
            error.UnsupportedAudioFormat, error.AudioTooLong, error.SamplesOutOfRange => self.guard.reader.samples,
            else => self.fed,
        };
    }

    /// Transcribes the chunks that are ready, at least one and at most
    /// `most`; how many had text. With `timing` the last step also gives
    /// the segmenter every segment. `UnsupportedAudioFormat` when the file
    /// stops decoding midway, `AudioTooLong` past the limit,
    /// `SamplesOutOfRange` when samples are too large for the features.
    pub fn step(self: *Run, most: usize) !usize {
        std.debug.assert(!self.finished); // checked: the job ends once `finished`
        self.texts.begin();
        const group = self.group[0..groupSize(self.recording.ready(), most)];
        if (self.timing == null) _ = self.arena.reset(.retain_capacity);
        const arena = self.arena.allocator();
        for (group) |*d| {
            d.tokens.clearRetainingCapacity();
            d.arena = arena;
        }
        const n = self.recording.next(group) catch |err| return if (err == error.SourceFailed) self.guard.failure.? else err; // checked: the guard sets it before it fails
        self.largest_group = @max(self.largest_group, n);
        for (group[0..n]) |d| {
            if (d.text.len > 0) try self.texts.add(self.model, self.prompt, d.text);
            const end = self.fed + d.samples;
            if (self.timing != null) try self.timed.append(self.gpa, .{ .span = .{ .start = @intCast(self.fed), .end = @intCast(end) }, .tokens = &.{}, .text = d.text, .truncated = d.truncated, .aligned = d.aligned }); // checked: at most `limit` samples
            self.fed = end;
            self.chunks += 1;
            self.truncated += @intFromBool(d.truncated);
        }
        self.finished = n == 0 or self.recording.ready() == null;
        if (self.finished and self.timing != null)
            try self.segmenter.takeChunks(self.timed.items, self.model.spaced(self.prompt, self.texts.text()));
        return self.texts.added_count;
    }
};

/// The chunks to take at once: those `ready`, so that the worker never
/// waits for more than one to decode, at least one and at most `most`.
fn groupSize(ready: ?usize, most: usize) usize {
    return std.math.clamp(ready orelse 1, 1, @min(most, cohere.max_group));
}

test "a group: what is ready, never none, never past what was asked" {
    try std.testing.expectEqual(@as(usize, 1), groupSize(null, 8));
    try std.testing.expectEqual(@as(usize, 1), groupSize(0, 8));
    try std.testing.expectEqual(@as(usize, 5), groupSize(5, 8));
    try std.testing.expectEqual(@as(usize, 1), groupSize(5, 1));
    try std.testing.expectEqual(cohere.max_group, groupSize(100, 100));
}

test "texts: the transcript and each chunk's addition, with a space or without" {
    var model: cohere.Model = undefined;
    model.names.languages = @splat("en");
    model.names.languages[1] = "ja";
    model.names.no_space = @splat("ja");
    model.names.no_space_count = 1;
    const cases = [_]struct { prompt: cohere.Prompt, chunks: []const []const u8, deltas: []const []const u8, text: []const u8 }{
        .{ .prompt = .{ .language = 0 }, .chunks = &.{ "One two.", "Three." }, .deltas = &.{ "One two.", " Three." }, .text = "One two. Three." },
        .{ .prompt = .{ .language = 1 }, .chunks = &.{ "東京。", "大阪。" }, .deltas = &.{ "東京。", "大阪。" }, .text = "東京。大阪。" },
        .{ .prompt = .{}, .chunks = &.{ "東京。", "大阪。" }, .deltas = &.{ "東京。", "大阪。" }, .text = "東京。大阪。" },
        // Detected: the whole text decides, and the script's majority may turn.
        .{ .prompt = .{}, .chunks = &.{ "東京。", "大阪。", "And now in English." }, .deltas = &.{ "東京。", "大阪。", " And now in English." }, .text = "東京。 大阪。 And now in English." },
    };
    for (cases) |case| for ([_]usize{ 1, 2, 3 }) |group| {
        var texts: Texts = .{ .gpa = std.testing.allocator };
        defer texts.deinit();
        try std.testing.expectEqualStrings("", texts.text());
        for (case.chunks, 0..) |chunk, i| {
            if (i % group == 0) texts.begin();
            try texts.add(&model, case.prompt, chunk);
            // The deltas of a group are read once it is whole.
            if (i + 1 < case.chunks.len and (i + 1) % group != 0) continue;
            for (0..texts.added_count) |k| try std.testing.expectEqualStrings(case.deltas[i / group * group + k], texts.delta(k));
        }
        try std.testing.expectEqualStrings(case.text, texts.text());
    };
}

/// A 16 kHz mono float WAV of `samples`.
fn testWav(gpa: std.mem.Allocator, samples: []const f32) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    const w = &out.writer;
    const bytes: u32 = @intCast(4 * samples.len);
    try w.writeAll("RIFF");
    try w.writeInt(u32, 36 + bytes, .little);
    try w.writeAll("WAVEfmt ");
    try w.writeInt(u32, 16, .little);
    try w.writeInt(u16, 3, .little);
    try w.writeInt(u16, 1, .little);
    try w.writeInt(u32, audio.sample_rate, .little);
    try w.writeInt(u32, 4 * audio.sample_rate, .little);
    try w.writeInt(u16, 4, .little);
    try w.writeInt(u16, 32, .little);
    try w.writeAll("data");
    try w.writeInt(u32, bytes, .little);
    for (samples) |x| try w.writeInt(u32, @bitCast(x), .little);
    return out.toOwnedSlice();
}

/// The samples `guard` gives until it ends or fails.
fn drain(bytes: []const u8, limit: u64) !usize {
    const gpa = std.testing.allocator;
    var reader = try audio.Reader.open(bytes);
    defer reader.close();
    reader.total = 1;
    var guard: Guard = .{ .reader = try .init(gpa, &reader), .limit = limit };
    defer guard.reader.deinit();
    const source = guard.source();
    var samples: usize = 0;
    while (source.next(source.context) catch |err| return guard.failure orelse err) |chunk| samples += chunk.len;
    return samples;
}

test "the limit holds for the samples read, whatever the header said" {
    const gpa = std.testing.allocator;
    const bytes = try testWav(gpa, &@as([1600]f32, @splat(0)));
    defer gpa.free(bytes);
    try std.testing.expectEqual(@as(usize, 1600), try drain(bytes, 1600));
    try std.testing.expectError(error.AudioTooLong, drain(bytes, 1599));
}

test "samples whose difference passes f32 are the file's fault" {
    const gpa = std.testing.allocator;
    const loud = try testWav(gpa, &.{ 0, 1, -1.6e38 });
    defer gpa.free(loud);
    try std.testing.expectEqual(@as(usize, 3), try drain(loud, 100));
    const too_loud = try testWav(gpa, &.{ 0, -3e38 });
    defer gpa.free(too_loud);
    try std.testing.expectError(error.SamplesOutOfRange, drain(too_loud, 100));
}
