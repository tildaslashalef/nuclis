//! Cohere Transcribe 2.0 Nano (`cohere_v2`), samples to text: the front end
//! (`mel.zig`, per-clip normalized), the encoder, and greedy decoding, on the
//! CPU reference (cohere_encoder.zig, cohere_decoder.zig) or on Metal
//! (cohere_metal.zig, once `Model.openMetal`), from the
//! prompt `[13764, 7, 4, 5, style, language]` to `<|endoftext|>` or 512
//! tokens. A recording over 35 s is split as the authors' extractor splits
//! it (`split`), each chunk transcribed alone and the texts joined.
//! docs/models/cohere-transcribe.md.
//!
//! `Model` owns the mapped file and the Metal plan; the binding, the names and the piece table
//! borrow it, so it lives behind a pointer and outlives every `Transcriber`.
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const weights = @import("../runtime/weights.zig");
const pieces = @import("../tokenizer/pieces.zig");
const mel = @import("mel.zig");
const cohere = @import("cohere.zig");
const encoder_mod = @import("cohere_encoder.zig");
const decoder_mod = @import("cohere_decoder.zig");
const cohere_metal = @import("cohere_metal.zig");
const audio = @import("audio.zig");
const heads_mod = @import("cohere_heads.zig");
const alignment = @import("cohere_align.zig");

pub const sample_rate = cohere.sample_rate;
/// The longest chunk: 35 s.
pub const chunk_samples = 35 * sample_rate;
/// Where a split may fall: the last 5 s of a chunk.
pub const boundary_samples = 5 * sample_rate;
/// The split falls at the start of the quietest of these windows.
pub const energy_window = 1600;
/// Encoder rows of the longest chunk.
pub const max_rows = encoder_mod.rowsFor(mel.Spec.cohere.frameCount(chunk_samples));
/// Tokens a chunk may generate: `max_tokens` less the prompt.
pub const max_generated = cohere.max_tokens - prompt_length;
pub const prompt_length = cohere.prompt_prefix.len + 2;

pub const Style = enum { verbatim, clean };

pub const Prompt = struct {
    /// An index into `Names.languages`; null lets the model detect the
    /// language (`<|unklang|>`).
    language: ?usize = null,
    style: Style = .verbatim,
};

pub const OpenError = error{NotCohereTranscribe} || cohere.Error || gguf.Error || pieces.Error;

pub const Model = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mapped: weights.Mapped,
    binding: cohere.Binding,
    names: cohere.Names,
    table: pieces.Table,
    /// The device weights and scratch, once `openMetal` built them.
    metal: ?*cohere_metal.Plan = null,

    /// Maps the GGUF at `path`, checks its facts, and binds it.
    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*Model {
        const self = try gpa.create(Model);
        errdefer gpa.destroy(self);
        self.gpa = gpa;
        self.io = io;
        self.metal = null;
        self.mapped = try weights.Mapped.open(gpa, io, path);
        errdefer self.mapped.deinit(io);
        const doc = &self.mapped.document;
        const arch = doc.string("general.architecture") orelse "";
        if (!std.mem.eql(u8, arch, cohere.architecture)) return error.NotCohereTranscribe;
        self.binding = try cohere.bind(gpa, doc);
        const directory = self.mapped.mapping.memory[0..@intCast(doc.directory_bytes)];
        self.names = try cohere.Names.read(doc, directory, .{});
        self.table = try readTable(gpa, doc, directory);
        return self;
    }

    /// Builds the Metal plan on a new backend, once: what a `.metal`
    /// `Transcriber` runs on.
    pub fn openMetal(self: *Model) cohere_metal.Error!void {
        if (self.metal != null) return;
        self.metal = try cohere_metal.Plan.create(self.gpa, self.io, self.view(), &self.binding, max_rows);
    }

    /// Device memory the Metal plan created (its folded weights, caches and
    /// scratch), beside the mapping it reads in place.
    pub fn deviceBytes(self: *const Model) u64 {
        return if (self.metal) |plan| plan.backend.created_bytes else 0;
    }

    pub fn close(self: *Model, io: std.Io) void {
        if (self.metal) |plan| plan.destroy();
        self.table.deinit();
        self.mapped.deinit(io);
        self.gpa.destroy(self);
    }

    pub fn view(self: *const Model) weights.View {
        return self.mapped.view();
    }

    /// What times words for a `Transcriber` of this model; the caller owns it.
    pub fn timing(self: *const Model, gpa: std.mem.Allocator, io: std.Io) heads_mod.Error!heads_mod.Timing {
        const doc = &self.mapped.document;
        return .init(gpa, io, doc, self.mapped.mapping.memory[0..@intCast(doc.directory_bytes)], self.view(), &self.binding);
    }

    /// The decoder prompt's six ids.
    pub fn promptIds(self: *const Model, prompt: Prompt) [prompt_length]u32 {
        const p = self.binding.prompt;
        return cohere.prompt_prefix ++ [2]u32{
            p.style_ids[@backingInt(prompt.style)],
            if (prompt.language) |l| p.language_ids[l] else p.auto_language,
        };
    }

    /// Whether chunks of `text`, transcribed under `prompt`, join with a
    /// space: not for a no-space language, nor under detection for text that
    /// is mostly Chinese characters or kana.
    pub fn spaced(self: *const Model, prompt: Prompt, text: []const u8) bool {
        if (prompt.language) |l| return self.names.spaced(self.names.languages[l]);
        return !mostlyChineseOrJapanese(text);
    }
};

/// The piece table from `tokenizer.ggml.tokens` and `token_type`: control,
/// unknown and unused pieces are skipped in text, byte pieces join.
fn readTable(gpa: std.mem.Allocator, doc: *const gguf.Document, directory: []const u8) OpenError!pieces.Table {
    const tokens = switch (doc.get("tokenizer.ggml.tokens") orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    const types = switch (doc.get("tokenizer.ggml.token_type") orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    if (tokens.count != cohere.vocab_size or types.count != cohere.vocab_size) return error.UnsupportedConfiguration;
    const words = try gpa.alloc([]const u8, cohere.vocab_size);
    defer gpa.free(words);
    const kinds = try gpa.alloc(pieces.Kind, cohere.vocab_size);
    defer gpa.free(kinds);
    var word_reader = try gguf.ArrayReader.init(tokens, directory, .{});
    var type_reader = try gguf.ArrayReader.init(types, directory, .{});
    for (words, kinds) |*w, *k| {
        w.* = (try word_reader.nextString()) orelse return error.InvalidMetadata;
        k.* = switch ((try type_reader.nextInt32()) orelse return error.InvalidMetadata) {
            1, 4 => .normal,
            2, 3, 5 => .special,
            6 => .byte,
            else => return error.InvalidMetadata,
        };
    }
    return pieces.fromList(gpa, words, kinds, "\u{2581}", .{});
}

/// A chunk's samples, `[start, end)` of the recording.
pub const Span = struct { start: usize, end: usize };

/// The chunks of a recording of `samples`, as the authors' extractor cuts
/// them: one when it lasts at most `chunk_samples`; else each chunk ends at
/// the start of the quietest `energy_window` (lowest RMS, the first of
/// equals) among those that fit in its last `boundary_samples`, and the
/// last takes the rest. Caller owns the slice.
pub fn split(gpa: std.mem.Allocator, samples: []const f32) error{OutOfMemory}![]Span {
    var spans: std.ArrayList(Span) = .empty;
    errdefer spans.deinit(gpa);
    const total = samples.len;
    if (total <= chunk_samples) {
        try spans.append(gpa, .{ .start = 0, .end = total });
        return spans.toOwnedSlice(gpa);
    }
    var at: usize = 0;
    while (at < total) {
        if (at + chunk_samples >= total) {
            try spans.append(gpa, .{ .start = at, .end = total });
            break;
        }
        const point = at + cut(samples[at..][0..chunk_samples]);
        try spans.append(gpa, .{ .start = at, .end = point });
        at = point;
    }
    return spans.toOwnedSlice(gpa);
}

/// Where a chunk ends that more samples than `window`, a whole chunk's, follow.
fn cut(window: *const [chunk_samples]f32) usize {
    return @max(1, quietest(window, chunk_samples - boundary_samples, chunk_samples));
}

/// The start of the quietest whole window in `[first, last)`, its last
/// `energy_window` samples never a window's start (as the authors' range
/// excludes it); the middle when the span holds no more than one window.
fn quietest(samples: []const f32, first: usize, last: usize) usize {
    const len = last - first;
    if (len <= energy_window) return (first + last) / 2;
    // Equal-length windows: the sum of squares orders them as RMS does.
    var best = std.math.inf(f64);
    var at = first;
    var i: usize = 0;
    while (i < len - energy_window) : (i += energy_window) {
        var sum: f64 = 0;
        for (samples[first + i ..][0..energy_window]) |s| sum += @as(f64, s) * s;
        if (sum < best) {
            best = sum;
            at = first + i;
        }
    }
    return at;
}

/// Shown each greedy step's logits, the first after the prompt.
pub const StepObserver = struct {
    context: *anyopaque,
    step: *const fn (context: *anyopaque, index: usize, logits: []const f32) void,
};

/// One chunk's transcription.
pub const Chunk = struct {
    span: Span,
    /// The generated ids, `<|endoftext|>` excluded.
    tokens: []const u32,
    /// Their text, trimmed.
    text: []const u8,
    /// Whether it stopped at `max_generated` without `<|endoftext|>`.
    truncated: bool,
    /// The text's words with their times from the chunk's start; null
    /// without `Transcriber.timing`.
    aligned: ?alignment.Aligned = null,
};

pub const Transcript = struct {
    text: []const u8,
    chunks: []const Chunk,
};

pub const Error = encoder_mod.Error || decoder_mod.Error || cohere_metal.Error || heads_mod.Error || error{ ClipTooShort, MetalNotOpen } || Source.Error || std.Io.Writer.Error;

/// The most chunks decoded together.
pub const max_group = cohere_metal.max_streams;

/// One chunk of a group. The caller owns `tokens`, which grows with the
/// transcriber's allocator.
pub const Decoded = struct {
    /// Samples the chunk held.
    samples: usize = 0,
    /// The generated ids, `<|endoftext|>` excluded.
    tokens: std.ArrayList(u32) = .empty,
    /// Whether it stopped at `max_generated` without `<|endoftext|>`.
    truncated: bool = false,
    observer: ?StepObserver = null,
    /// An arena for `text` and `aligned`; without it neither is given.
    arena: ?std.mem.Allocator = null,
    /// The text of `tokens`.
    text: []const u8 = "",
    /// The text's words with their times from the chunk's start, with the
    /// transcriber's `timing`.
    aligned: ?alignment.Aligned = null,
};

/// A recording's chunks in order, cut as `split` cuts them.
pub const Source = struct {
    /// `SourceFailed`: the reason stays with the source.
    pub const Error = error{ SourceFailed, OutOfMemory, Canceled };

    context: *anyopaque,
    /// The next chunk (at most `chunk_samples`), valid until the next call;
    /// null past the last. Called from the front end's task.
    next: *const fn (context: *anyopaque) Source.Error!?[]const f32,
};

/// The chunks of samples already in memory.
pub const Slices = struct {
    samples: []const f32,
    spans: []const Span,
    at: usize = 0,

    pub fn source(self: *Slices) Source {
        return .{ .context = self, .next = next };
    }
    fn next(context: *anyopaque) Source.Error!?[]const f32 {
        const self: *Slices = @ptrCast(@alignCast(context));
        if (self.at == self.spans.len) return null;
        defer self.at += 1;
        const span = self.spans[self.at];
        return self.samples[span.start..span.end];
    }
};
const Pieces = struct {
    chunks: []const []const f32,
    at: usize = 0,

    fn source(self: *Pieces) Source {
        return .{ .context = self, .next = next };
    }
    fn next(context: *anyopaque) Source.Error!?[]const f32 {
        const self: *Pieces = @ptrCast(@alignCast(context));
        if (self.at == self.chunks.len) return null;
        defer self.at += 1;
        return self.chunks[self.at];
    }
};

/// The chunks of a file as it decodes: `split`'s, holding one chunk's
/// samples whatever the file's length.
pub const ReaderSource = struct {
    gpa: std.mem.Allocator,
    reader: *audio.Reader,
    /// One sample past a chunk, which tells a last chunk from a full one.
    buffer: []f32,
    held: usize = 0,
    /// Samples of the chunk last given, dropped by the next call.
    given: usize = 0,
    started: bool = false,
    /// Samples read so far; with `failure`, where the file stopped decoding.
    samples: usize = 0,
    failure: ?audio.Error = null,

    /// Borrows `reader`.
    pub fn init(gpa: std.mem.Allocator, reader: *audio.Reader) error{OutOfMemory}!ReaderSource {
        return .{ .gpa = gpa, .reader = reader, .buffer = try gpa.alloc(f32, chunk_samples + 1) };
    }
    pub fn deinit(self: *ReaderSource) void {
        self.gpa.free(self.buffer);
        self.* = undefined;
    }
    pub fn source(self: *ReaderSource) Source {
        return .{ .context = self, .next = next };
    }

    fn next(context: *anyopaque) Source.Error!?[]const f32 {
        const self: *ReaderSource = @ptrCast(@alignCast(context));
        std.mem.copyForwards(f32, self.buffer, self.buffer[self.given..self.held]);
        self.held -= self.given;
        self.given = 0;
        while (self.held < self.buffer.len) {
            const n = self.reader.read(self.buffer[self.held..]) catch |err| {
                self.failure = err;
                return error.SourceFailed;
            };
            if (n == 0) break;
            self.held += n;
            self.samples += n;
        }
        // An empty file is one empty chunk, as `split` gives it.
        if (self.held == 0 and self.started) return null;
        self.started = true;
        self.given = if (self.held > chunk_samples) cut(self.buffer[0..chunk_samples]) else self.held;
        return self.buffer[0..self.given];
    }
};

/// The normalized log-mel rows of a source's chunks, computed ahead of the
/// decoder by a task of its own in a ring of `max_group` slots. The task
/// writes only slots that are not queued, the decoder reads only the first
/// queued one, and `mutex` guards which are.
const FrontEnd = struct {
    const Slot = struct {
        /// Owned, grown to the longest chunk it held.
        buffer: []f32 = &.{},
        frames: usize = 0,
        samples: usize = 0,

        fn features(self: *const Slot) []const f32 {
            return self.buffer[0 .. self.frames * mel.filters];
        }
    };

    gpa: std.mem.Allocator,
    io: std.Io,
    bank: *const mel.Bank,
    source: Source,
    slots: [max_group]Slot = @splat(.{}),
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    first: usize = 0,
    queued: usize = 0,
    /// Nothing more will be queued: the source ended, or failed with `failure`.
    closed: bool = false,
    failure: ?FrontEnd.Error = null,
    /// The decoder is gone.
    abandoned: bool = false,
    /// Null where the `Io` has no concurrency: then `take` computes.
    task: ?std.Io.Future(void) = null,

    const Error = Source.Error || error{ InvalidShape, ClipTooShort };

    /// `self` must not move until `finish`.
    fn start(self: *FrontEnd) void {
        self.task = self.io.concurrent(run, .{self}) catch null;
    }

    /// Joins the task, then frees the slots. The source is free after it.
    fn finish(self: *FrontEnd) void {
        if (self.task) |*task| {
            self.mutex.lockUncancelable(self.io);
            self.abandoned = true;
            self.changed.broadcast(self.io);
            self.mutex.unlock(self.io);
            task.cancel(self.io);
        }
        for (self.slots) |slot| self.gpa.free(slot.buffer);
        self.* = undefined;
    }

    fn run(self: *FrontEnd) void {
        while (self.free()) |slot| if (!self.fill(slot)) return;
    }

    /// Waits for a slot that is not queued; null once the decoder has gone.
    fn free(self: *FrontEnd) ?*Slot {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.queued == self.slots.len and !self.abandoned) self.changed.waitUncancelable(self.io, &self.mutex);
        return if (self.abandoned) null else &self.slots[(self.first + self.queued) % self.slots.len];
    }

    /// Computes the next chunk into `slot` and queues it; false at the end.
    fn fill(self: *FrontEnd, slot: *Slot) bool {
        const more = self.compute(slot) catch |err| {
            self.close(err);
            return false;
        };
        if (!more) {
            self.close(null);
            return false;
        }
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.queued += 1;
        self.changed.broadcast(self.io);
        return true;
    }

    fn close(self: *FrontEnd, failure: ?FrontEnd.Error) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.closed = true;
        self.failure = failure;
        self.changed.broadcast(self.io);
    }

    fn compute(self: *FrontEnd, slot: *Slot) FrontEnd.Error!bool {
        const samples = try self.source.next(self.source.context) orelse return false;
        if (samples.len > chunk_samples) return error.InvalidShape;
        const frames = mel.Spec.cohere.frameCount(samples.len);
        slot.samples = samples.len;
        // Fewer than two frames have no variance to normalize by: no text.
        slot.frames = if (frames < 2) 0 else frames;
        if (slot.frames == 0) return true;
        const len = frames * mel.filters;
        if (slot.buffer.len < len) {
            self.gpa.free(slot.buffer);
            slot.buffer = &.{};
            slot.buffer = try self.gpa.alloc(f32, len);
        }
        self.bank.features(samples, slot.buffer[0..len]) catch return error.InvalidShape;
        try mel.normalize(slot.buffer[0..len], frames);
        return true;
    }

    /// The first queued chunk, waited for, until `drop`; null past the last.
    /// What was queued before a failure comes first.
    fn take(self: *FrontEnd) FrontEnd.Error!?*const Slot {
        if (self.task == null and self.queued == 0 and !self.closed) _ = self.fill(&self.slots[self.first]);
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        while (self.queued == 0) {
            if (self.closed) return self.failure orelse null;
            try self.changed.wait(self.io, &self.mutex);
        }
        return &self.slots[self.first];
    }

    fn drop(self: *FrontEnd) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        self.first = (self.first + 1) % self.slots.len;
        self.queued -= 1;
        self.changed.broadcast(self.io);
    }
};

/// A recording decoded a group of chunks at a time while a task of its own
/// reads the source and computes the next group's front end. Between two
/// `next` calls nothing runs on the device, so a caller stops, or lets other
/// work in, there. Must not move between `start` and `finish`.
pub const Recording = struct {
    transcriber: *Transcriber,
    prompt: Prompt,
    front: FrontEnd,

    /// Begins reading `source`, which `finish` gives back. One recording
    /// or chunk at a time on a transcriber.
    pub fn start(self: *Recording, transcriber: *Transcriber, source: Source, prompt: Prompt) void {
        self.* = .{ .transcriber = transcriber, .prompt = prompt, .front = .{ .gpa = transcriber.gpa, .io = transcriber.model.io, .bank = transcriber.bank, .source = source } };
        self.front.start();
    }

    /// Joins the front end's task; also after an error.
    pub fn finish(self: *Recording) void {
        self.front.finish();
        self.* = undefined;
    }

    /// How many chunks `next` can take without waiting for the source: at
    /// least one when it would compute them itself or fail, null past the
    /// last.
    pub fn ready(self: *Recording) ?usize {
        const front = &self.front;
        front.mutex.lockUncancelable(front.io);
        defer front.mutex.unlock(front.io);
        if (front.queued > 0) return front.queued;
        if (front.closed) return if (front.failure == null) null else 1;
        return if (front.task == null) 1 else 0;
    }

    /// Decodes the next chunks, as many as `out` holds (at most
    /// `max_group`; one on the CPU) and the source still has, and returns
    /// how many; 0 past the last. Appends to each `tokens`, and gives the
    /// text and the words where there is an `arena`.
    pub fn next(self: *Recording, out: []Decoded) Error!usize {
        if (out.len == 0 or out.len > max_group) return error.InvalidShape;
        const t = self.transcriber;
        const plan = switch (t.run) {
            .cpu => {
                const slot = try self.front.take() orelse return 0;
                defer self.front.drop();
                out[0].samples = slot.samples;
                out[0].truncated = if (slot.frames == 0) false else try t.decodeFeatures(slot.features(), slot.frames, self.prompt, &out[0].tokens, out[0].observer);
                try t.describe(self.prompt, &out[0]);
                return 1;
            },
            .metal => |plan| plan,
        };
        // The streams of the chunks that have frames to decode.
        var of: [max_group]usize = undefined;
        var frames: [max_group]usize = undefined;
        var streams: usize = 0;
        var count: usize = 0;
        while (count < out.len) : (count += 1) {
            try t.model.io.checkCancel();
            const slot = try self.front.take() orelse break;
            defer self.front.drop();
            out[count].samples = slot.samples;
            out[count].truncated = false;
            if (slot.frames == 0) continue;
            // 1, 2, 4, 8 as streams arrive: the caches stay with the plan, so
            // a short recording must not allocate a full group's.
            try plan.reserve(std.math.ceilPowerOfTwoAssert(usize, streams + 1));
            plan.timed = t.timing != null and out[count].arena != null;
            if (plan.timed) try plan.openHeads(&t.model.binding);
            try plan.encode(streams, slot.features(), slot.frames, null);
            of[streams] = count;
            frames[streams] = slot.frames;
            streams += 1;
        }
        if (streams > 0) {
            var group: [max_group]cohere_metal.Stream = undefined;
            for (group[0..streams], of[0..streams]) |*g, i| g.* = .{ .tokens = &out[i].tokens, .observer = out[i].observer };
            try plan.generate(t.gpa, t.model.promptIds(self.prompt), t.limit, group[0..streams]);
            for (group[0..streams], of[0..streams]) |g, i| out[i].truncated = g.truncated;
        }
        var stream: usize = 0;
        for (out[0..count], 0..) |*d, i| {
            const decoded = stream < streams and of[stream] == i;
            if (decoded and d.arena != null) if (t.timing) |timing| timing.take(plan.times.?.scored(stream, frames[stream]));
            try t.describe(self.prompt, d);
            if (decoded) stream += 1;
        }
        return count;
    }
};

pub const Backend = enum { cpu, metal };

/// The CPU reference's encoder and decoder, and one step's logits.
pub const Reference = struct {
    encoder: encoder_mod.Encoder,
    decoder: decoder_mod.Decoder,
    logits: []f32,

    fn init(gpa: std.mem.Allocator, io: std.Io, model: *const Model) Error!Reference {
        var encoder: encoder_mod.Encoder = try .init(gpa, io, model.view(), &model.binding);
        errdefer encoder.deinit();
        var decoder: decoder_mod.Decoder = try .init(gpa, io, model.view(), &model.binding, max_rows);
        errdefer decoder.deinit();
        return .{ .encoder = encoder, .decoder = decoder, .logits = try gpa.alloc(f32, cohere.vocab_size) };
    }

    fn deinit(self: *Reference, gpa: std.mem.Allocator) void {
        gpa.free(self.logits);
        self.decoder.deinit();
        self.encoder.deinit();
    }
};

/// Borrows `model`; owns the front end's bank and, on the CPU, the encoder
/// and the decoder. On Metal it runs on the model's plan, which holds one
/// group of chunks at a time: transcribers of one model must not run at once.
pub const Transcriber = struct {
    gpa: std.mem.Allocator,
    model: *const Model,
    bank: *mel.Bank,
    run: union(Backend) { cpu: Reference, metal: *cohere_metal.Plan },
    /// Tokens a chunk may generate, at most `max_generated`; less only in a
    /// check.
    limit: usize = max_generated,
    /// Times the words of every chunk that has an `arena`, and of every chunk
    /// of a `Transcript`, when set (`Model.timing`); borrowed. The Metal
    /// plan makes its boundary head for the first one and keeps it.
    timing: ?*heads_mod.Timing = null,

    /// `.metal` needs `model.openMetal()` first.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, model: *const Model, backend: Backend) Error!Transcriber {
        const bank = try gpa.create(mel.Bank);
        errdefer gpa.destroy(bank);
        bank.init(.cohere);
        return .{ .gpa = gpa, .model = model, .bank = bank, .run = switch (backend) {
            .cpu => .{ .cpu = try .init(gpa, io, model) },
            .metal => .{ .metal = model.metal orelse return error.MetalNotOpen },
        } };
    }

    pub fn deinit(self: *Transcriber) void {
        switch (self.run) {
            .cpu => |*r| r.deinit(self.gpa),
            .metal => {},
        }
        self.gpa.destroy(self.bank);
        self.* = undefined;
    }

    /// Greedy decoding over `frames` normalized mel frames: the generated
    /// ids, `<|endoftext|>` excluded, appended to `tokens`. Returns
    /// whether it stopped at `max_generated` instead.
    pub fn decodeFeatures(self: *Transcriber, features: []const f32, frames: usize, prompt: Prompt, tokens: *std.ArrayList(u32), observer: ?StepObserver) Error!bool {
        const rows = encoder_mod.rowsFor(frames);
        if (rows > max_rows) return error.InvalidShape;
        const ids = self.model.promptIds(prompt);
        const r = switch (self.run) {
            .cpu => |*r| r,
            .metal => |plan| {
                if (self.timing != null) try plan.openHeads(&self.model.binding);
                plan.timed = self.timing != null;
                try plan.encode(0, features, frames, null);
                if (self.timing) |t| t.take(plan.times.?.scored(0, frames));
                var streams = [_]cohere_metal.Stream{.{ .tokens = tokens, .observer = observer }};
                try plan.generate(self.gpa, ids, self.limit, &streams);
                return streams[0].truncated;
            },
        };
        const encoded = try self.gpa.alloc(f32, rows * cohere.decoder_width);
        defer self.gpa.free(encoded);
        try r.encoder.encode(features, frames, encoded, if (self.timing) |t| try t.watch(features, frames) else null);
        try r.decoder.start(encoded, rows);
        for (ids, 0..) |id, i| try r.decoder.feed(id, if (i + 1 == ids.len) r.logits else null);
        var step: usize = 0;
        while (true) : (step += 1) {
            if (observer) |o| o.step(o.context, step, r.logits);
            const next = decoder_mod.argmax(r.logits);
            if (next == cohere.eos_token) return false;
            try tokens.append(self.gpa, next);
            if (step + 1 == self.limit) return true;
            try r.decoder.feed(next, r.logits);
        }
    }

    /// One chunk's samples (at most `chunk_samples`) to ids, as
    /// `decodeFeatures`; fewer than two mel frames give none.
    pub fn decodeSamples(self: *Transcriber, samples: []const f32, prompt: Prompt, tokens: *std.ArrayList(u32), observer: ?StepObserver) Error!bool {
        if (samples.len > chunk_samples) return error.InvalidShape;
        const frames = mel.Spec.cohere.frameCount(samples.len);
        if (frames < 2) return false;
        const features = try self.gpa.alloc(f32, frames * mel.filters);
        defer self.gpa.free(features);
        self.bank.features(samples, features) catch return error.InvalidShape;
        try mel.normalize(features, frames);
        return self.decodeFeatures(features, frames, prompt, tokens, observer);
    }

    /// Decodes 1 to `max_group` ready chunks (each at most `chunk_samples`)
    /// as one group, `out[i]` chunk i's: the ids each gives alone. `chunks`
    /// is borrowed until it returns.
    pub fn decodeBatch(self: *Transcriber, chunks: []const []const f32, prompt: Prompt, out: []Decoded) Error!void {
        if (chunks.len == 0 or chunks.len > max_group or out.len != chunks.len) return error.InvalidShape;
        var pieces_left: Pieces = .{ .chunks = chunks };
        var recording: Recording = undefined;
        recording.start(self, pieces_left.source(), prompt);
        defer recording.finish();
        var done: usize = 0;
        while (done < out.len) done += try recording.next(out[done..]);
    }

    /// Fills in what `d.arena` asks for, its chunk being the last that
    /// `timing` watched or took.
    fn describe(self: *Transcriber, prompt: Prompt, d: *Decoded) Error!void {
        d.text = "";
        d.aligned = null;
        const arena = d.arena orelse return;
        d.text = try textOf(arena, &self.model.table, d.tokens.items);
        if (self.timing) |t| d.aligned = try t.alignText(arena, d.text, self.model.spaced(prompt, d.text));
    }

    /// A whole recording, split into chunks; strings and slices in `arena`.
    pub fn transcribe(self: *Transcriber, arena: std.mem.Allocator, samples: []const f32, prompt: Prompt) Error!Transcript {
        var slices: Slices = .{ .samples = samples, .spans = try split(arena, samples) };
        return self.transcribeFrom(arena, slices.source(), prompt, null);
    }

    /// Told after each group how many samples are done; its error ends the
    /// transcription.
    pub const Progress = struct {
        context: *anyopaque,
        done: *const fn (context: *anyopaque, samples: usize) error{Canceled}!void,
    };

    /// As `transcribe`, the chunks from `source` as it gives them.
    pub fn transcribeFrom(self: *Transcriber, arena: std.mem.Allocator, source: Source, prompt: Prompt, progress: ?Progress) Error!Transcript {
        var recording: Recording = undefined;
        recording.start(self, source, prompt);
        defer recording.finish();
        var chunks: std.ArrayList(Chunk) = .empty;
        var group: [max_group]Decoded = @splat(.{});
        defer for (&group) |*d| d.tokens.deinit(self.gpa);
        var at: usize = 0;
        while (true) {
            for (&group) |*d| {
                d.tokens.clearRetainingCapacity();
                d.arena = arena;
            }
            const n = try recording.next(&group);
            if (n == 0) break;
            for (group[0..n]) |d| {
                const span: Span = .{ .start = at, .end = at + d.samples };
                at = span.end;
                try chunks.append(arena, .{ .span = span, .tokens = try arena.dupe(u32, d.tokens.items), .text = d.text, .truncated = d.truncated, .aligned = d.aligned });
            }
            if (progress) |p| try p.done(p.context, at);
        }
        return .{ .text = try join(arena, self.model, prompt, chunks.items), .chunks = chunks.items };
    }
};

/// The text of `ids`, trimmed of white space as Python's `str.strip` does.
pub fn textOf(arena: std.mem.Allocator, table: *const pieces.Table, ids: []const u32) (std.mem.Allocator.Error || std.Io.Writer.Error)![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    try table.decode(ids, &out.writer);
    return trim(out.written());
}

/// The chunks' non-empty texts joined, with a space where `Model.spaced`
/// says (judged on the texts joined without one).
fn join(arena: std.mem.Allocator, model: *const Model, prompt: Prompt, chunks: []const Chunk) std.mem.Allocator.Error![]const u8 {
    var tight: std.ArrayList(u8) = .empty;
    var spaced: std.ArrayList(u8) = .empty;
    for (chunks) |c| {
        if (c.text.len == 0) continue;
        if (spaced.items.len > 0) try spaced.append(arena, ' ');
        try spaced.appendSlice(arena, c.text);
        try tight.appendSlice(arena, c.text);
    }
    return if (model.spaced(prompt, tight.items)) spaced.items else tight.items;
}

/// `text` without leading and trailing white space: Python's `str.isspace`
/// characters.
pub fn trim(text: []const u8) []const u8 {
    var start: usize = 0;
    while (start < text.len) {
        const n = std.unicode.utf8ByteSequenceLength(text[start]) catch break;
        if (start + n > text.len) break;
        const cp = std.unicode.utf8Decode(text[start..][0..n]) catch break;
        if (!isSpace(cp)) break;
        start += n;
    }
    var end = text.len;
    while (end > start) {
        var begin = end - 1;
        while (begin > start and text[begin] & 0xC0 == 0x80) begin -= 1;
        const cp = std.unicode.utf8Decode(text[begin..end]) catch break;
        if (!isSpace(cp)) break;
        end = begin;
    }
    return text[start..end];
}

fn isSpace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x1C...0x20, 0x85, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

/// Whether more than half the letters of `text` are Chinese characters or
/// kana, as the authors' processor judges a detected-language transcript.
/// Letters are approximated without Unicode tables: everything but ASCII
/// non-letters, white space, combining marks, the punctuation, symbol and
/// digit blocks the model's languages write, and private use.
pub fn mostlyChineseOrJapanese(text: []const u8) bool {
    var letters: usize = 0;
    var cjk: usize = 0;
    var it = (std.unicode.Utf8View.init(text) catch return false).iterator();
    while (it.nextCodepoint()) |cp| {
        if (!isLetter(cp)) continue;
        letters += 1;
        if (isChineseOrJapanese(cp)) cjk += 1;
    }
    return 2 * cjk > letters;
}

fn isChineseOrJapanese(cp: u21) bool {
    return switch (cp) {
        0x4E00...0x9FFF, 0x3400...0x4DBF, 0x20000...0x2A6DF, 0x2A700...0x2B73F, 0x2B740...0x2B81F, 0x2B820...0x2CEAF, 0xF900...0xFAFF, 0x2F800...0x2FA1F, 0x3040...0x30FF, 0x31F0...0x31FF, 0xFF66...0xFF9F => true,
        else => false,
    };
}

fn isLetter(cp: u21) bool {
    if (cp < 0x80) return std.ascii.isAlphabetic(@intCast(cp));
    return switch (cp) {
        // Latin-1 punctuation and symbols but ª µ º; × and ÷.
        0x80...0xA9, 0xAB...0xB4, 0xB6...0xB9, 0xBB...0xBF, 0xD7, 0xF7 => false,
        // Combining marks: Latin, Arabic, kana voicing.
        0x0300...0x036F, 0x064B...0x065F, 0x0670, 0x3099...0x309C => false,
        // Arabic punctuation and digits.
        0x060C, 0x061B, 0x061F, 0x0660...0x066D, 0x06D4, 0x06F0...0x06F9 => false,
        // General punctuation to miscellaneous symbols; CJK punctuation but 々 〆.
        0x2000...0x2BFF, 0x3000...0x3004, 0x3007...0x303F, 0x30A0, 0x30FB => false,
        // Fullwidth punctuation and digits, CJK compatibility forms, private use.
        0xFF00...0xFF20, 0xFF3B...0xFF40, 0xFF5B...0xFF65, 0xFE30...0xFE4F, 0xE000...0xF8FF => false,
        // Emoji and other symbols.
        0x1F000...0x1FFFF => false,
        else => true,
    };
}

test "split: one chunk to 35 s; past it, cuts at the quietest window of each chunk's last 5 s" {
    const gpa = std.testing.allocator;
    const short = try gpa.alloc(f32, chunk_samples);
    defer gpa.free(short);
    @memset(short, 0.5);
    const one = try split(gpa, short);
    defer gpa.free(one);
    try std.testing.expectEqualSlices(Span, &.{.{ .start = 0, .end = chunk_samples }}, one);

    // 80 s of a steady tone with two quiet windows: at 33.0 s, and at 33.1 s
    // after the first cut, both in their chunk's last 5 s.
    const total = 80 * sample_rate;
    const long = try gpa.alloc(f32, total);
    defer gpa.free(long);
    @memset(long, 0.5);
    const first = 33 * sample_rate;
    @memset(long[first..][0..energy_window], 0.01);
    const second = first + 33 * sample_rate + 1600;
    @memset(long[second..][0..energy_window], 0.01);
    const spans = try split(gpa, long);
    defer gpa.free(spans);
    try std.testing.expectEqualSlices(Span, &.{
        .{ .start = 0, .end = first },
        .{ .start = first, .end = second },
        .{ .start = second, .end = total },
    }, spans);

    // A steady tone: the first window of the search, 30 s into the chunk.
    @memset(long, 0.5);
    const steady = try split(gpa, long);
    defer gpa.free(steady);
    try std.testing.expectEqual(@as(usize, 30 * sample_rate), steady[0].end);
    try std.testing.expectEqual(@as(usize, 3), steady.len);
}

test "trim: Python's white space, multibyte included" {
    try std.testing.expectEqualStrings("a b", trim(" \t a b\u{3000}\n"));
    try std.testing.expectEqualStrings("", trim("  "));
    try std.testing.expectEqualStrings("\u{3042}", trim("\u{3042}\u{A0}"));
}

test "mostly Chinese or Japanese: letters only, kana and Han against the rest" {
    try std.testing.expect(mostlyChineseOrJapanese("これはペンです。"));
    try std.testing.expect(mostlyChineseOrJapanese("東京は大きい big"));
    try std.testing.expect(!mostlyChineseOrJapanese("東京 is a big city"));
    try std.testing.expect(!mostlyChineseOrJapanese("1234、。"));
    try std.testing.expect(!mostlyChineseOrJapanese("안녕하세요"));
}

/// A source of `count` tones of different lengths, then its end or a failure.
const Tones = struct {
    buffer: []f32,
    count: usize,
    fails: bool = false,
    at: usize = 0,

    fn length(i: usize) usize {
        return 1600 + 800 * ((i * 5) % 7);
    }
    fn fill(i: usize, out: []f32) void {
        for (out, 0..) |*s, n| s.* = @floatCast(0.3 * @sin(0.01 * @as(f64, @floatFromInt((i + 3) * n))));
    }
    fn source(self: *Tones) Source {
        return .{ .context = self, .next = next };
    }
    fn next(context: *anyopaque) Source.Error!?[]const f32 {
        const self: *Tones = @ptrCast(@alignCast(context));
        if (self.at == self.count) return if (self.fails) error.SourceFailed else null;
        defer self.at += 1;
        const out = self.buffer[0..length(self.at)];
        fill(self.at, out);
        return out;
    }
};

fn testFront(gpa: std.mem.Allocator, bank: *const mel.Bank, source: Source) FrontEnd {
    return .{ .gpa = gpa, .io = std.testing.io, .bank = bank, .source = source };
}

test "the front end gives every chunk's rows in order, with and without a task" {
    const gpa = std.testing.allocator;
    const bank = try gpa.create(mel.Bank);
    defer gpa.destroy(bank);
    bank.init(.cohere);
    const buffer = try gpa.alloc(f32, 8000);
    defer gpa.free(buffer);
    const samples = try gpa.alloc(f32, 8000);
    defer gpa.free(samples);
    const want = try gpa.alloc(f32, 8000);
    defer gpa.free(want);
    for ([_]bool{ true, false }) |concurrent| {
        // Past the ring's slots, so it wraps.
        var tones: Tones = .{ .buffer = buffer, .count = 2 * max_group + 3 };
        var front = testFront(gpa, bank, tones.source());
        defer front.finish();
        if (concurrent) front.start();
        for (0..tones.count) |i| {
            const slot = (try front.take()).?;
            defer front.drop();
            const n = Tones.length(i);
            Tones.fill(i, samples[0..n]);
            const frames = mel.Spec.cohere.frameCount(n);
            try bank.features(samples[0..n], want[0 .. frames * mel.filters]);
            try mel.normalize(want[0 .. frames * mel.filters], frames);
            try std.testing.expectEqual(n, slot.samples);
            try std.testing.expectEqualSlices(f32, want[0 .. frames * mel.filters], slot.features());
        }
        try std.testing.expectEqual(null, try front.take());
        try std.testing.expectEqual(null, try front.take());
    }
}

test "the front end: a failure comes after the chunks before it; leaving early joins the task" {
    const gpa = std.testing.allocator;
    const bank = try gpa.create(mel.Bank);
    defer gpa.destroy(bank);
    bank.init(.cohere);
    const buffer = try gpa.alloc(f32, 8000);
    defer gpa.free(buffer);
    for ([_]bool{ true, false }) |concurrent| {
        var tones: Tones = .{ .buffer = buffer, .count = 3, .fails = true };
        var front = testFront(gpa, bank, tones.source());
        defer front.finish();
        if (concurrent) front.start();
        for (0..3) |_| {
            try std.testing.expect(try front.take() != null);
            front.drop();
        }
        try std.testing.expectError(error.SourceFailed, front.take());
    }
    {
        // Out of memory for the first chunk's rows.
        var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = 0 });
        var tones: Tones = .{ .buffer = buffer, .count = 3 };
        var front = testFront(failing.allocator(), bank, tones.source());
        defer front.finish();
        front.start();
        try std.testing.expectError(error.OutOfMemory, front.take());
    }
    for (0..3) |taken| {
        // The task still fills the ring, or waits on a full one.
        var tones: Tones = .{ .buffer = buffer, .count = 1000 };
        var front = testFront(gpa, bank, tones.source());
        front.start();
        for (0..taken) |_| {
            _ = try front.take();
            front.drop();
        }
        front.finish();
    }
}

test "the front end: canceling the decoder while the source waits ends both" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const bank = try gpa.create(mel.Bank);
    defer gpa.destroy(bank);
    bank.init(.cohere);
    const Waiting = struct {
        entered: std.Io.Event = .unset,
        never: std.Io.Event = .unset,

        fn next(context: *anyopaque) Source.Error!?[]const f32 {
            const self: *@This() = @ptrCast(@alignCast(context));
            self.entered.set(std.testing.io);
            try self.never.wait(std.testing.io);
            return null;
        }
        fn decode(self: *@This(), alloc: std.mem.Allocator, b: *const mel.Bank) FrontEnd.Error!void {
            var front = testFront(alloc, b, .{ .context = self, .next = next });
            front.start();
            defer front.finish();
            _ = try front.take();
        }
    };
    var waiting: Waiting = .{};
    var decoder = try io.concurrent(Waiting.decode, .{ &waiting, gpa, bank });
    waiting.entered.waitUncancelable(io);
    try std.testing.expectError(error.Canceled, decoder.cancel(io));
}

test "a recording says what is ready: nothing yet, some, a failure, the end" {
    const gpa = std.testing.allocator;
    const bank = try gpa.create(mel.Bank);
    defer gpa.destroy(bank);
    bank.init(.cohere);
    const buffer = try gpa.alloc(f32, 8000);
    defer gpa.free(buffer);
    for ([_]bool{ false, true }) |fails| {
        var tones: Tones = .{ .buffer = buffer, .count = 2, .fails = fails };
        var recording: Recording = .{ .transcriber = undefined, .prompt = .{}, .front = testFront(gpa, bank, tones.source()) };
        const front = &recording.front;
        defer front.finish();
        // Without a task `next` computes the chunk itself.
        try std.testing.expectEqual(@as(?usize, 1), recording.ready());
        front.task = .{ .any_future = null, .result = {} };
        try std.testing.expectEqual(@as(?usize, 0), recording.ready());
        for (0..2) |i| {
            try std.testing.expect(front.fill(&front.slots[i]));
            try std.testing.expectEqual(@as(?usize, i + 1), recording.ready());
        }
        try std.testing.expect(!front.fill(&front.slots[2]));
        for (0..2) |i| {
            try std.testing.expectEqual(@as(?usize, 2 - i), recording.ready());
            front.drop();
        }
        try std.testing.expectEqual(@as(?usize, if (fails) 1 else null), recording.ready());
    }
}

test "a file's chunks as it decodes are `split`'s" {
    const gpa = std.testing.allocator;
    for ([_]usize{ 0, 1600, chunk_samples, chunk_samples + 1, 80 * sample_rate }) |total| {
        const bytes = try gpa.alloc(u8, 44 + 2 * total);
        defer gpa.free(bytes);
        @memcpy(bytes[0..44], "RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x00\x00\x00\x00");
        std.mem.writeInt(u32, bytes[4..8], @intCast(36 + 2 * total), .little);
        std.mem.writeInt(u32, bytes[40..44], @intCast(2 * total), .little);
        // Louder away from 31.5 s and 63 s, so the cuts fall inside.
        for (0..total) |i| std.mem.writeInt(i16, bytes[44 + 2 * i ..][0..2], @intFromFloat(@as(f64, @floatFromInt(1 + (i % 504_000) / 64)) * @sin(@as(f64, @floatFromInt(i)))), .little);
        var reader = audio.Reader.open(bytes) catch |err| if (total == 0) continue else return err;
        defer reader.close();
        const samples = try gpa.alloc(f32, total);
        defer gpa.free(samples);
        {
            var whole = try audio.Reader.open(bytes);
            defer whole.close();
            try std.testing.expectEqual(total, try whole.read(samples));
        }
        const spans = try split(gpa, samples);
        defer gpa.free(spans);
        var file: ReaderSource = try .init(gpa, &reader);
        defer file.deinit();
        const source = file.source();
        for (spans) |span| try std.testing.expectEqualSlices(f32, samples[span.start..span.end], (try source.next(source.context)).?);
        try std.testing.expectEqual(null, try source.next(source.context));
        try std.testing.expectEqual(total, file.samples);
    }
}
