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
        const search_start = at + chunk_samples - boundary_samples;
        const search_end = at + chunk_samples;
        const point = @max(at + 1, quietest(samples, search_start, search_end));
        try spans.append(gpa, .{ .start = at, .end = point });
        at = point;
    }
    return spans.toOwnedSlice(gpa);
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
};

pub const Transcript = struct {
    text: []const u8,
    chunks: []const Chunk,
};

pub const Error = encoder_mod.Error || decoder_mod.Error || cohere_metal.Error || error{ ClipTooShort, MetalNotOpen } || std.Io.Writer.Error;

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
/// chunk at a time: transcribers of one model must not run at once.
pub const Transcriber = struct {
    gpa: std.mem.Allocator,
    model: *const Model,
    bank: *mel.Bank,
    run: union(Backend) { cpu: Reference, metal: *cohere_metal.Plan },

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
                try plan.encode(features, frames, null);
                return plan.generate(self.gpa, ids, max_generated, tokens, observer);
            },
        };
        const encoded = try self.gpa.alloc(f32, rows * cohere.decoder_width);
        defer self.gpa.free(encoded);
        try r.encoder.encode(features, frames, encoded, null);
        try r.decoder.start(encoded, rows);
        for (ids, 0..) |id, i| try r.decoder.feed(id, if (i + 1 == ids.len) r.logits else null);
        var step: usize = 0;
        while (true) : (step += 1) {
            if (observer) |o| o.step(o.context, step, r.logits);
            const next = decoder_mod.argmax(r.logits);
            if (next == cohere.eos_token) return false;
            try tokens.append(self.gpa, next);
            if (step + 1 == max_generated) return true;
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

    /// A whole recording, split into chunks; strings and slices in `arena`.
    pub fn transcribe(self: *Transcriber, arena: std.mem.Allocator, samples: []const f32, prompt: Prompt) Error!Transcript {
        const spans = try split(arena, samples);
        const chunks = try arena.alloc(Chunk, spans.len);
        for (spans, chunks) |span, *c| {
            var tokens: std.ArrayList(u32) = .empty;
            defer tokens.deinit(self.gpa);
            const truncated = try self.decodeSamples(samples[span.start..span.end], prompt, &tokens, null);
            c.* = .{ .span = span, .tokens = try arena.dupe(u32, tokens.items), .text = try textOf(arena, &self.model.table, tokens.items), .truncated = truncated };
        }
        return .{ .text = try join(arena, self.model, prompt, chunks), .chunks = chunks };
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
