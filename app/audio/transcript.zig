//! Transcripts of whole recordings, shared by `nuclis transcribe` and
//! `POST /v1/audio/transcriptions` so both give the same text: a `Run`
//! decodes and feeds a recording in pieces of `piece_samples`, a
//! `Segmenter` groups the transcriber's timed tokens into segments and
//! words as they become final, and `writeSrt`/`writeVtt` write subtitles.
//! Nemotron's times are the rows that emitted the tokens (80 ms each);
//! Cohere Transcribe's are a forced alignment's, taken chunk by chunk
//! (`Segmenter.takeChunks`). docs/guide/api-transcription.md § Transcription (files).
const std = @import("std");
const inference = @import("inference");

const audio = inference.media.audio;
const asr = inference.transcription.stream;
const cohere = inference.transcription.file;
const alignment = inference.transcription.alignment;

/// One encoder row, the unit of a transducer's times.
pub const row_ms = 80;
/// One mel frame, the unit of an aligner's.
pub const frame_ms = 10;
/// A pause between words that ends a segment: 1.04 s. At 0.8 s, 14 of the
/// speech corpus's 60 one-sentence clips split mid-sentence; at 1.04 s, 4
/// (docs/guide/api-transcription.md § Segments).
pub const pause_rows = 13;
/// How long a segment without terminal punctuation waits for a late
/// comma or period before it is final: 4 s (the corpus's latest was 2.6 s).
pub const settle_rows = 50;
/// A segment ends at the next word once it is this long: 30 s.
pub const max_segment_rows = 375;
/// The same two bounds from the end of the last word's sound and from the
/// segment's start: a token sounds for one row.
const pause_ms = (pause_rows - 1) * row_ms;
const max_segment_ms = max_segment_rows * row_ms;
/// Samples decoded and pushed per step: 2.56 s, 32 rows.
pub const piece_samples = 32 * 1280;
/// Encoded bytes `nuclis transcribe` reads, and the route's default bound.
pub const max_file_bytes: usize = 256 << 20;

pub const Word = struct {
    /// Owned by the segmenter; trimmed, never empty.
    word: []const u8,
    start_ms: u64,
    end_ms: u64,
};

pub const Segment = struct {
    id: usize,
    start_ms: u64,
    end_ms: u64,
    /// Owned by the segmenter; spaces collapsed and trimmed.
    text: []const u8,
    /// The locale of the language tag the model emitted in the segment,
    /// else the last one before it, else the prompt's; owned.
    language: ?[]const u8,
    /// `Segmenter.words[first_word..][0..words]`.
    first_word: usize,
    words: usize,
};

/// One token as the segmenter reads it.
pub const Piece = struct {
    row: u32,
    /// The text with the replacement as spaces; empty for a special token.
    text: []const u8,
    /// A language tag's locale.
    tag: ?[]const u8 = null,
};

/// Segments: a new one starts at a word after terminal punctuation, after
/// a pause of `pause_rows` or more since the last word's sound, or once the
/// open one reached `max_segment_rows`. Times follow the pieces that hold
/// a letter or digit: the model emits punctuation late, after the pause it
/// marks. A segment is final once the next one starts, at the end, or once
/// the decoder is past its last token by `pause_rows` (it ends a sentence)
/// or `settle_rows` (it does not).
pub const Segmenter = struct {
    gpa: std.mem.Allocator,
    /// Owns every segment's and word's text and language.
    arena: std.heap.ArenaAllocator,
    segments: std.ArrayList(Segment) = .empty,
    words: std.ArrayList(Word) = .empty,
    /// Tokens of the transcriber already taken.
    consumed: usize = 0,
    /// The language a segment without a tag of its own takes: the last tag
    /// seen, at first the prompt's locale (null under `auto`).
    language: ?[]const u8,
    open: ?Open = null,
    /// The open segment's text and its open word's, in `gpa`.
    text: std.ArrayList(u8) = .empty,
    word: std.ArrayList(u8) = .empty,
    scratch: std.ArrayList(u8) = .empty,
    /// Aligned text without a time that the next word's segment begins with,
    /// and the span of the chunks it came in.
    lead: std.ArrayList(u8) = .empty,
    lead_start_ms: u64 = 0,
    lead_end_ms: u64 = 0,
    /// What `writeText` puts between segments; none in Chinese and Japanese.
    separator: []const u8 = " ",

    const Open = struct {
        first_ms: u64,
        /// When the last token came, and the end of the last one with a
        /// letter or digit.
        last_ms: u64,
        sound_ms: u64,
        language: ?[]const u8 = null,
        first_word: usize,
        /// The text ends a sentence.
        closed: bool = false,
        /// A piece of spaces alone came since the last word piece.
        space: bool = false,
        word_open: bool = false,
        word_ms: u64 = 0,
        word_end_ms: u64 = row_ms,
    };

    /// `language`: the prompt's locale when it is not `auto`; borrowed.
    pub fn init(gpa: std.mem.Allocator, language: ?[]const u8) Segmenter {
        return .{ .gpa = gpa, .arena = .init(gpa), .language = language };
    }

    pub fn deinit(self: *Segmenter) void {
        self.segments.deinit(self.gpa);
        self.words.deinit(self.gpa);
        self.text.deinit(self.gpa);
        self.word.deinit(self.gpa);
        self.scratch.deinit(self.gpa);
        self.lead.deinit(self.gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    /// Takes the transcriber's tokens not yet taken; `rows` is how many
    /// rows it decoded, `final` that the stream ended. Returns how many
    /// segments became final.
    pub fn update(self: *Segmenter, model: *const asr.Model, tokens: []const asr.Token, rows: usize, final: bool) !usize {
        const before = self.segments.items.len;
        for (tokens[self.consumed..]) |t| {
            if (model.table.isSpecial(t.id)) {
                const tag = if (t.id < model.tags.len) model.tags[t.id] else null;
                try self.take(.{ .row = t.row, .text = "", .tag = tag });
                continue;
            }
            // The piece with the replacement as spaces, as the table writes it.
            self.scratch.clearRetainingCapacity();
            var rest = model.table.piece(t.id) orelse "";
            while (std.mem.indexOf(u8, rest, model.table.replacement)) |at| {
                try self.scratch.appendSlice(self.gpa, rest[0..at]);
                try self.scratch.append(self.gpa, ' ');
                rest = rest[at + model.table.replacement.len ..];
            }
            try self.scratch.appendSlice(self.gpa, rest);
            try self.take(.{ .row = t.row, .text = self.scratch.items });
        }
        self.consumed = tokens.len;
        try self.settle(rows, final);
        return self.segments.items.len - before;
    }

    /// One token. Tags and other special tokens carry no text.
    pub fn take(self: *Segmenter, piece: Piece) !void {
        if (piece.text.len == 0) {
            if (piece.tag) |tag| {
                if (self.open) |*o| o.language = tag;
                self.language = tag;
            }
            return;
        }
        const blank = std.mem.trim(u8, piece.text, " ").len == 0;
        if (blank) {
            if (self.open) |*o| o.space = true;
            return;
        }
        const starts = piece.text[0] == ' ' or (if (self.open) |o| o.space else false);
        const start_ms = @as(u64, piece.row) * row_ms;
        const end_ms = start_ms + row_ms;
        if (self.open) |o| if (starts and (o.closed or breaks(o, start_ms))) try self.close();
        if (self.open == null) self.open = .{ .first_ms = start_ms, .last_ms = start_ms, .sound_ms = end_ms, .first_word = self.words.items.len };
        const o = &self.open.?;
        if (starts or !o.word_open) {
            try self.closeWord();
            o.word_open = true;
            o.word_ms = start_ms;
        }
        try appendCollapsed(self.gpa, &self.text, piece.text, starts);
        try appendCollapsed(self.gpa, &self.word, piece.text, false);
        o.last_ms = start_ms;
        if (sounds(piece.text)) {
            o.sound_ms = end_ms;
            o.word_end_ms = end_ms;
        }
        o.space = false;
        o.closed = endsSentence(self.text.items);
    }

    /// Whether a word at `start_ms` comes after a pause, or once the open
    /// segment is as long as one may be.
    fn breaks(o: Open, start_ms: u64) bool {
        return start_ms >= o.sound_ms + pause_ms or start_ms >= o.first_ms + max_segment_ms;
    }

    /// The aligned chunks of a whole recording, so every segment is final;
    /// segments break as `take`'s do, across chunks too. A word without
    /// labels (punctuation alone) stays in the text and out of `words`. A
    /// chunk whose words could not be aligned is one segment over
    /// its span without words, so that no time is made up and no text lost.
    /// `spaced`: the chunks join with a space.
    pub fn takeChunks(self: *Segmenter, chunks: []const cohere.Chunk, spaced: bool) !void {
        if (!spaced) self.separator = "";
        for (chunks) |c| {
            const start_ms = @as(u64, c.span.start) * 1000 / cohere.sample_rate;
            const end_ms = @as(u64, c.span.end) * 1000 / cohere.sample_rate;
            const words = if (c.aligned) |a| a.words else &.{};
            const unaligned = for (words) |w| {
                if (w.unaligned()) break true;
            } else c.aligned == null;
            if (unaligned) {
                try self.takeUntimed(c.text, start_ms, end_ms);
                continue;
            }
            if (self.lead.items.len == 0) self.lead_start_ms = start_ms;
            self.lead_end_ms = end_ms;
            for (words, 0..) |w, i| try self.takeWord(w, if (i == 0) spaced else w.space, start_ms);
        }
        try self.finishTimed();
    }

    /// One aligned word of a chunk that begins at `offset_ms`.
    fn takeWord(self: *Segmenter, w: alignment.Word, space: bool, offset_ms: u64) !void {
        const time = w.time orelse {
            // Closing punctuation belongs to the open segment, an opening
            // bracket after a sentence to the next one.
            if (self.lead.items.len == 0) if (self.open) |*o| if (!o.closed or !opens(w.text)) {
                try appendCollapsed(self.gpa, &self.text, w.text, space);
                o.closed = o.closed or endsSentence(self.text.items);
                return;
            };
            return appendCollapsed(self.gpa, &self.lead, w.text, space);
        };
        const start_ms = offset_ms + @as(u64, time.start) * frame_ms;
        const end_ms = offset_ms + @as(u64, time.end) * frame_ms;
        if (self.open) |o| {
            const decimal = !space and self.lead.items.len == 0 and splitsNumber(self.text.items, w.text);
            if ((o.closed and !decimal) or breaks(o, start_ms)) try self.close();
        }
        if (self.open == null) self.open = .{ .first_ms = start_ms, .last_ms = start_ms, .sound_ms = end_ms, .first_word = self.words.items.len };
        const o = &self.open.?;
        const led = self.lead.items.len > 0;
        if (led) try appendCollapsed(self.gpa, &self.text, self.lead.items, space);
        self.lead.clearRetainingCapacity();
        try appendCollapsed(self.gpa, &self.text, w.text, space);
        o.last_ms = start_ms;
        o.sound_ms = end_ms;
        o.closed = endsSentence(self.text.items);
        try self.words.append(self.gpa, .{ .word = try self.arena.allocator().dupe(u8, w.text), .start_ms = start_ms, .end_ms = end_ms });
    }

    /// Text whose words have no time, over the span it was heard in.
    fn takeUntimed(self: *Segmenter, text: []const u8, start_ms: u64, end_ms: u64) !void {
        if (text.len == 0) return;
        if (self.open != null) try self.finishTimed();
        const led = self.lead.items.len > 0;
        const whole = try std.mem.concat(self.arena.allocator(), u8, &.{ self.lead.items, if (led) self.separator else "", text });
        self.lead.clearRetainingCapacity();
        try self.appendUntimed(whole, start_ms, end_ms);
    }

    /// `text` is the arena's.
    fn appendUntimed(self: *Segmenter, text: []const u8, start_ms: u64, end_ms: u64) !void {
        try self.segments.append(self.gpa, .{
            .id = self.segments.items.len,
            .start_ms = start_ms,
            .end_ms = end_ms,
            .text = text,
            .language = if (self.language) |l| try self.arena.allocator().dupe(u8, l) else null,
            .first_word = self.words.items.len,
            .words = 0,
        });
    }

    /// Closes the open segment with the punctuation after it. Without one the
    /// punctuation goes to the last segment, or, when no word was heard at
    /// all, is one itself.
    fn finishTimed(self: *Segmenter) !void {
        if (self.open != null) {
            try appendCollapsed(self.gpa, &self.text, self.lead.items, self.lead.items.len > 0 and self.separator.len > 0);
            self.lead.clearRetainingCapacity();
            return self.close();
        }
        if (self.lead.items.len == 0) return;
        defer self.lead.clearRetainingCapacity();
        const arena = self.arena.allocator();
        if (self.segments.items.len == 0) return self.appendUntimed(try arena.dupe(u8, self.lead.items), self.lead_start_ms, self.lead_end_ms);
        const last = &self.segments.items[self.segments.items.len - 1];
        last.text = try std.mem.concat(arena, u8, &.{ last.text, self.separator, self.lead.items });
    }

    /// Closes the open segment once no later token can join it, or at the end.
    pub fn settle(self: *Segmenter, rows: usize, final: bool) !void {
        const o = self.open orelse return;
        const wait: usize = if (o.closed) pause_rows else settle_rows;
        if (final or rows * row_ms >= o.last_ms + wait * row_ms) try self.close();
    }

    fn closeWord(self: *Segmenter) !void {
        const o = &self.open.?;
        if (!o.word_open) return;
        o.word_open = false;
        defer self.word.clearRetainingCapacity();
        const text = std.mem.trim(u8, self.word.items, " ");
        if (text.len == 0) return;
        try self.words.append(self.gpa, .{
            .word = try self.arena.allocator().dupe(u8, text),
            .start_ms = o.word_ms,
            .end_ms = o.word_end_ms,
        });
    }

    fn close(self: *Segmenter) !void {
        try self.closeWord();
        const o = self.open.?;
        defer {
            self.open = null;
            self.text.clearRetainingCapacity();
        }
        const arena = self.arena.allocator();
        const language = o.language orelse self.language;
        try self.segments.append(self.gpa, .{
            .id = self.segments.items.len,
            .start_ms = o.first_ms,
            .end_ms = o.sound_ms,
            .text = try arena.dupe(u8, std.mem.trim(u8, self.text.items, " ")),
            .language = if (language) |l| try arena.dupe(u8, l) else null,
            .first_word = o.first_word,
            .words = self.words.items.len - o.first_word,
        });
    }

    pub fn wordsOf(self: *const Segmenter, segment: Segment) []const Word {
        return self.words.items[segment.first_word..][0..segment.words];
    }

    /// The final segments' texts joined by `separator`: the transcript.
    pub fn writeText(self: *const Segmenter, out: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.segments.items, 0..) |s, i| {
            if (i > 0) try out.writeAll(self.separator);
            try out.writeAll(s.text);
        }
    }
};

/// `text` appended with every run of spaces as one and none at the start;
/// `space` puts one before it.
fn appendCollapsed(gpa: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8, space: bool) !void {
    if (space and out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
    for (text) |c| {
        if (c == ' ' and (out.items.len == 0 or out.items[out.items.len - 1] == ' ')) continue;
        try out.append(gpa, c);
    }
}

/// Whether a piece holds anything but spaces and punctuation: a letter or
/// a digit, of any script.
fn sounds(text: []const u8) bool {
    var it = (std.unicode.Utf8View.init(text) catch return true).iterator();
    while (it.nextCodepoint()) |c| {
        if (c < 0x80) {
            if (std.ascii.isAlphanumeric(@intCast(c))) return true;
            continue;
        }
        const punctuation = c == 0xA1 or c == 0xAB or c == 0xBB or c == 0xBF or
            c == 0x060C or c == 0x061B or c == 0x061F or c == 0x06D4 or c == 0x0964 or c == 0x0965 or
            (c >= 0x2000 and c <= 0x206F) or (c >= 0x3000 and c <= 0x303F) or (c >= 0xFF01 and c <= 0xFF0F);
        if (!punctuation) return true;
    }
    return false;
}

/// Whether `text` ends a sentence: terminal punctuation, then perhaps
/// closing quotes or brackets.
fn endsSentence(text: []const u8) bool {
    const closers = [_][]const u8{ "\"", "'", ")", "]", "”", "’", "»" };
    const terminals = [_][]const u8{ ".", "?", "!", "…", "。", "？", "！", "؟", "۔", "।", "॥" };
    var rest = std.mem.trimEnd(u8, text, " ");
    strip: while (true) {
        for (closers) |c| if (std.mem.endsWith(u8, rest, c)) {
            rest = rest[0 .. rest.len - c.len];
            continue :strip;
        };
        break;
    }
    for (terminals) |t| if (std.mem.endsWith(u8, rest, t)) return true;
    return false;
}

/// Whether `text` opens what comes after it: a bracket, a quote, a dash.
fn opens(text: []const u8) bool {
    const openers = [_][]const u8{ "(", "[", "{", "\"", "'", "¿", "¡", "«", "„", "“", "‘", "–", "—", "-", "「", "『", "（", "【", "《", "〈", "〔", "［" };
    for (openers) |o| if (std.mem.startsWith(u8, text, o)) return true;
    return false;
}

/// Whether `next` goes on with the number `text` ends in: "3." then "5".
fn splitsNumber(text: []const u8, next: []const u8) bool {
    return text.len >= 2 and text[text.len - 1] == '.' and std.ascii.isDigit(text[text.len - 2]) and
        next.len > 0 and std.ascii.isDigit(next[0]);
}

/// A recording fed to a transcriber a piece at a time, each piece
/// segmented as it is decoded. Borrows the reader, the transcriber, and
/// the segmenter; owns the piece buffer.
pub const Run = struct {
    reader: *audio.Reader,
    transcriber: *asr.Transcriber,
    segmenter: *Segmenter,
    samples: []f32,
    /// Samples pushed so far.
    fed: u64 = 0,
    finished: bool = false,

    pub fn init(gpa: std.mem.Allocator, reader: *audio.Reader, transcriber: *asr.Transcriber, segmenter: *Segmenter) !Run {
        return .{ .reader = reader, .transcriber = transcriber, .segmenter = segmenter, .samples = try gpa.alloc(f32, piece_samples) };
    }

    pub fn deinit(self: *Run, gpa: std.mem.Allocator) void {
        gpa.free(self.samples);
        self.* = undefined;
    }

    /// Decodes and pushes the next piece, finishing the stream at the end
    /// of the audio; returns how many segments became final.
    /// `UnsupportedAudioFormat` when the file stops decoding midway.
    pub fn step(self: *Run) !usize {
        std.debug.assert(!self.finished);
        const n = try self.reader.read(self.samples);
        if (n > 0) _ = try self.transcriber.push(self.samples[0..n]);
        self.fed += n;
        if (n < self.samples.len) {
            _ = try self.transcriber.finish();
            self.finished = true;
        }
        // Several languages may write no tag: the one chosen is the language.
        if (self.transcriber.languageCount() > 1) if (self.transcriber.language()) |l| {
            self.segmenter.language = l;
        };
        const t = self.transcriber;
        return self.segmenter.update(t.model, t.tokens.items[0..t.settled()], t.settledRows(), self.finished);
    }

    /// The audio pushed so far, in seconds.
    pub fn seconds(self: *const Run) f64 {
        return @as(f64, @floatFromInt(self.fed)) / audio.sample_rate;
    }
};

pub fn seconds(ms: u64) f64 {
    return @as(f64, @floatFromInt(ms)) / 1000;
}

/// SubRip: numbered from 1, times `HH:MM:SS,mmm`.
pub fn writeSrt(out: *std.Io.Writer, segments: []const Segment) std.Io.Writer.Error!void {
    for (segments, 1..) |s, n| {
        try out.print("{d}\n", .{n});
        try writeCue(out, s, ',', false);
    }
}

/// WebVTT: the header, then cues with times `HH:MM:SS.mmm`. Cue text is
/// markup there, so `&`, `<` and `>` are escaped.
pub fn writeVtt(out: *std.Io.Writer, segments: []const Segment) std.Io.Writer.Error!void {
    try out.writeAll("WEBVTT\n\n");
    for (segments) |s| try writeCue(out, s, '.', true);
}

/// WebVTT wants every cue to end after it starts. A last word cut at its
/// chunk's end can have no length: its cue starts a frame earlier, so it ends
/// inside the recording.
fn writeCue(out: *std.Io.Writer, s: Segment, separator: u8, escape: bool) std.Io.Writer.Error!void {
    const instant = s.end_ms < s.start_ms + frame_ms;
    try writeTime(out, if (instant) s.end_ms -| frame_ms else s.start_ms, separator);
    try out.writeAll(" --> ");
    try writeTime(out, if (instant) @max(s.end_ms, frame_ms) else s.end_ms, separator);
    try out.writeByte('\n');
    // A blank line ends a cue, so line breaks in the text become one space.
    for (s.text, 0..) |c, i| switch (c) {
        '\r', '\n' => if (i == 0 or (s.text[i - 1] != '\r' and s.text[i - 1] != '\n')) try out.writeByte(' '),
        '&' => try out.writeAll(if (escape) "&amp;" else "&"),
        '<' => try out.writeAll(if (escape) "&lt;" else "<"),
        '>' => try out.writeAll(if (escape) "&gt;" else ">"),
        else => try out.writeByte(c),
    };
    try out.writeAll("\n\n");
}

pub fn writeTime(out: *std.Io.Writer, ms: u64, separator: u8) std.Io.Writer.Error!void {
    try out.print("{d:0>2}:{d:0>2}:{d:0>2}{c}{d:0>3}", .{ ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, separator, ms % 1000 });
}

/// A segment as JSON fields of the object `w` has open: `id`, `start`,
/// `end` (seconds), `text`, `language`, and `words` when asked.
pub fn writeSegmentFields(w: *std.json.Stringify, segmenter: *const Segmenter, s: Segment, words: bool) std.Io.Writer.Error!void {
    try w.objectField("id");
    try w.write(s.id);
    try w.objectField("start");
    try w.write(seconds(s.start_ms));
    try w.objectField("end");
    try w.write(seconds(s.end_ms));
    try w.objectField("text");
    try w.write(s.text);
    try w.objectField("language");
    try w.write(s.language);
    if (words) {
        try w.objectField("words");
        try writeWords(w, segmenter.wordsOf(s));
    }
}

/// `[{word, start, end}, …]`.
pub fn writeWords(w: *std.json.Stringify, words: []const Word) std.Io.Writer.Error!void {
    try w.beginArray();
    for (words) |word| {
        try w.beginObject();
        try w.objectField("word");
        try w.write(word.word);
        try w.objectField("start");
        try w.write(seconds(word.start_ms));
        try w.objectField("end");
        try w.write(seconds(word.end_ms));
        try w.endObject();
    }
    try w.endArray();
}

/// `[{language, text, tokens, text_rows, (tag)}, …]`: each listed language's
/// reading of the utterance, shared by the CLI and both transcription routes.
pub fn writeAlternatives(w: *std.json.Stringify, alts: []const asr.Alternative) std.Io.Writer.Error!void {
    try w.beginArray();
    for (alts) |a| {
        try w.beginObject();
        try w.objectField("language");
        try w.write(a.language);
        try w.objectField("text");
        try w.write(a.text);
        try w.objectField("tokens");
        try w.write(a.tokens);
        try w.objectField("text_rows");
        try w.write(a.text_rows);
        if (a.tag) |tag| {
            try w.objectField("tag");
            try w.write(tag);
        }
        try w.endObject();
    }
    try w.endArray();
}

// ----- tests: pieces as the model emits them, no model file -----

fn feed(s: *Segmenter, pieces: []const Piece) !void {
    for (pieces) |p| try s.take(p);
}

test "segments end at terminal punctuation, a pause, or the length bound; tags name them" {
    var s: Segmenter = .init(std.testing.allocator, null);
    defer s.deinit();
    // "Hello world. How are" + a pause + "you?" then a tag.
    try feed(&s, &.{
        .{ .row = 2, .text = "Hel" },
        .{ .row = 3, .text = "lo" },
        .{ .row = 5, .text = " world" },
        .{ .row = 6, .text = "." },
        .{ .row = 6, .text = " " },
        .{ .row = 6, .text = "", .tag = "en-US" },
        .{ .row = 9, .text = " How" },
        .{ .row = 10, .text = " are" },
        .{ .row = 23, .text = " you" },
        .{ .row = 24, .text = "?\"" },
        .{ .row = 25, .text = " " },
        .{ .row = 25, .text = "", .tag = "de-DE" },
    });
    try std.testing.expectEqual(@as(usize, 2), s.segments.items.len);
    const first = s.segments.items[0];
    try std.testing.expectEqualStrings("Hello world.", first.text);
    try std.testing.expectEqualStrings("en-US", first.language.?);
    try std.testing.expectEqual(@as(u64, 160), first.start_ms);
    // The period came with the last word's row; a late one would not move the end.
    try std.testing.expectEqual(@as(u64, 480), first.end_ms);
    const words = s.wordsOf(first);
    try std.testing.expectEqual(@as(usize, 2), words.len);
    try std.testing.expectEqualStrings("Hello", words[0].word);
    try std.testing.expectEqual(@as(u64, 160), words[0].start_ms);
    try std.testing.expectEqual(@as(u64, 320), words[0].end_ms);
    try std.testing.expectEqualStrings("world.", words[1].word);
    try std.testing.expectEqual(@as(u64, 480), words[1].end_ms);
    // The pause split "How are" from "you?", which carries no tag of its own yet.
    try std.testing.expectEqualStrings("How are", s.segments.items[1].text);
    try std.testing.expectEqualStrings("en-US", s.segments.items[1].language.?);
    try s.settle(36, false);
    try std.testing.expectEqual(@as(usize, 2), s.segments.items.len);
    try s.settle(37, false);
    try std.testing.expectEqual(@as(usize, 3), s.segments.items.len);
    try std.testing.expectEqualStrings("you?\"", s.segments.items[2].text);
    try std.testing.expectEqualStrings("de-DE", s.segments.items[2].language.?);
    try std.testing.expectEqual(@as(usize, 2), s.segments.items[2].id);

    var text: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer text.deinit();
    try s.writeText(&text.writer);
    try std.testing.expectEqualStrings("Hello world. How are you?\"", text.written());

    // A late period joins its sentence, which waits for it before it is final.
    var late: Segmenter = .init(std.testing.allocator, null);
    defer late.deinit();
    try feed(&late, &.{ .{ .row = 0, .text = " Fin" }, .{ .row = 1, .text = "al" } });
    try late.settle(1 + pause_rows, false);
    try std.testing.expectEqual(@as(usize, 0), late.segments.items.len);
    try feed(&late, &.{ .{ .row = 30, .text = "…" }, .{ .row = 30, .text = " " } });
    try std.testing.expect(late.open.?.closed);
    try late.settle(30 + pause_rows, false);
    try std.testing.expectEqualStrings("Final…", late.segments.items[0].text);
    try std.testing.expectEqual(@as(u64, 160), late.segments.items[0].end_ms);
    try std.testing.expect(sounds("é") and sounds("в") and sounds("7") and !sounds("。") and !sounds("”.") and !sounds("¿"));

    // A decimal point continues a sentence; a pause inside a word does not split it.
    var d: Segmenter = .init(std.testing.allocator, "fr");
    defer d.deinit();
    try feed(&d, &.{ .{ .row = 0, .text = " 3" }, .{ .row = 1, .text = "." }, .{ .row = 2, .text = "5" }, .{ .row = 40, .text = "0" }, .{ .row = 41, .text = " ok" } });
    try d.settle(0, true);
    try std.testing.expectEqual(@as(usize, 1), d.segments.items.len);
    try std.testing.expectEqualStrings("3.50 ok", d.segments.items[0].text);
    try std.testing.expectEqualStrings("fr", d.segments.items[0].language.?);
    try std.testing.expectEqualStrings("3.50", d.wordsOf(d.segments.items[0])[0].word);

    // Unbroken speech is cut at the next word after 30 s.
    var long: Segmenter = .init(std.testing.allocator, null);
    defer long.deinit();
    var row: u32 = 0;
    while (row < 400) : (row += 5) try long.take(.{ .row = row, .text = " la" });
    try long.settle(row, true);
    try std.testing.expectEqual(@as(usize, 2), long.segments.items.len);
    try std.testing.expectEqual(@as(u64, max_segment_rows * row_ms), long.segments.items[1].start_ms);
    try std.testing.expect(long.segments.items[0].language == null);
}

test "segments end at Arabic question mark and Urdu/Devanagari full stops" {
    var s: Segmenter = .init(std.testing.allocator, "ar");
    defer s.deinit();
    try feed(&s, &.{
        .{ .row = 0, .text = " أين" },
        .{ .row = 2, .text = " المفتاح" },
        .{ .row = 5, .text = "؟" }, // late punctuation must not move word end_ms
        .{ .row = 7, .text = " المفتاح" },
        .{ .row = 9, .text = " هنا" },
        .{ .row = 10, .text = "." },
        .{ .row = 12, .text = " جواب" },
        .{ .row = 13, .text = "۔" },
        .{ .row = 15, .text = " अंत" },
        .{ .row = 16, .text = "।" },
    });
    try s.settle(16, true);
    try std.testing.expectEqual(@as(usize, 4), s.segments.items.len);
    try std.testing.expectEqualStrings("أين المفتاح؟", s.segments.items[0].text);
    try std.testing.expectEqual(@as(u64, 0), s.segments.items[0].start_ms);
    try std.testing.expectEqual(@as(u64, 240), s.segments.items[0].end_ms);
    try std.testing.expectEqualStrings("المفتاح هنا.", s.segments.items[1].text);
    try std.testing.expectEqualStrings("جواب۔", s.segments.items[2].text);
    try std.testing.expectEqualStrings("अंत।", s.segments.items[3].text);
    try std.testing.expect(!sounds("؟") and !sounds("۔") and !sounds("।") and !sounds("،"));
}

test "words: a leading space starts one, punctuation joins it, times span its sounding rows" {
    var s: Segmenter = .init(std.testing.allocator, null);
    defer s.deinit();
    try feed(&s, &.{
        .{ .row = 3, .text = "He" }, .{ .row = 4, .text = "llo" }, .{ .row = 4, .text = "," },
        .{ .row = 6, .text = " " },  .{ .row = 7, .text = "wor" }, .{ .row = 9, .text = " ld" },
        .{ .row = 10, .text = "." },
    });
    try s.settle(0, true);
    const words = s.words.items;
    try std.testing.expectEqual(@as(usize, 3), words.len);
    try std.testing.expectEqualStrings("Hello,", words[0].word);
    try std.testing.expectEqual(@as(u64, 240), words[0].start_ms);
    try std.testing.expectEqual(@as(u64, 400), words[0].end_ms);
    // A bare space starts the word; its text, and its time, begin after.
    try std.testing.expectEqualStrings("wor", words[1].word);
    try std.testing.expectEqual(@as(u64, 560), words[1].start_ms);
    // The period, emitted a row late, does not move the end.
    try std.testing.expectEqualStrings("ld.", words[2].word);
    try std.testing.expectEqual(@as(u64, 800), words[2].end_ms);
}

fn alignedAs(words: []const alignment.Word, source: alignment.Source) alignment.Aligned {
    return .{ .words = words, .source = source };
}

test "aligned chunks: words at 10 ms, punctuation kept in the text, segments across the cut" {
    var s: Segmenter = .init(std.testing.allocator, "de");
    defer s.deinit();
    const label = [_]u32{7};
    const first = [_]alignment.Word{
        .{ .text = "–", .space = false, .labels = &.{} },
        .{ .text = "Ja,", .space = true, .labels = &label, .time = .{ .start = 12, .end = 30 } },
        .{ .text = "gut.", .space = true, .labels = &label, .time = .{ .start = 30, .end = 61 } },
        .{ .text = "–", .space = true, .labels = &.{} },
        .{ .text = "Und", .space = true, .labels = &label, .time = .{ .start = 70, .end = 90 } },
    };
    const second = [_]alignment.Word{
        .{ .text = "dann?", .space = false, .labels = &label, .time = .{ .start = 5, .end = 40 } },
        .{ .text = "Später", .space = true, .labels = &label, .time = .{ .start = 60, .end = 80 } },
        .{ .text = "mehr", .space = true, .labels = &label, .time = .{ .start = 176, .end = 190 } },
    };
    try s.takeChunks(&.{
        .{ .span = .{ .start = 0, .end = 16_000 }, .tokens = &.{}, .text = "", .truncated = false, .aligned = alignedAs(&first, .boundary) },
        .{ .span = .{ .start = 16_000, .end = 48_000 }, .tokens = &.{}, .text = "", .truncated = false, .aligned = alignedAs(&second, .ctc) },
    }, true);
    const segments = s.segments.items;
    try std.testing.expectEqual(@as(usize, 4), segments.len);
    try std.testing.expectEqualStrings("– Ja, gut.", segments[0].text);
    try std.testing.expectEqual(@as(u64, 120), segments[0].start_ms);
    try std.testing.expectEqual(@as(u64, 610), segments[0].end_ms);
    try std.testing.expectEqual(@as(usize, 2), segments[0].words);
    // The second chunk's times are from its own start.
    try std.testing.expectEqualStrings("– Und dann?", segments[1].text);
    try std.testing.expectEqual(@as(u64, 700), segments[1].start_ms);
    try std.testing.expectEqual(@as(u64, 1400), segments[1].end_ms);
    try std.testing.expectEqualStrings("dann?", s.wordsOf(segments[1])[1].word);
    try std.testing.expectEqual(@as(u64, 1050), s.wordsOf(segments[1])[1].start_ms);
    // 0.96 s without sound ends a segment, as 13 rows do.
    try std.testing.expectEqualStrings("Später", segments[2].text);
    try std.testing.expectEqualStrings("mehr", segments[3].text);
    try std.testing.expectEqualStrings("de", segments[3].language.?);
}

test "aligned chunks without spaces, and one that could not be aligned" {
    var s: Segmenter = .init(std.testing.allocator, null);
    defer s.deinit();
    const label = [_]u32{7};
    const words = [_]alignment.Word{
        .{ .text = "約", .space = false, .labels = &label, .time = .{ .start = 0, .end = 8 } },
        .{ .text = "3.", .space = false, .labels = &label, .time = .{ .start = 8, .end = 16 } },
        .{ .text = "5", .space = false, .labels = &label, .time = .{ .start = 16, .end = 24 } },
        .{ .text = "。", .space = false, .labels = &.{} },
        .{ .text = "」", .space = false, .labels = &.{} },
        .{ .text = "「", .space = false, .labels = &.{} },
        .{ .text = "AI", .space = false, .labels = &label, .time = .{ .start = 24, .end = 40 } },
        .{ .text = "と", .space = true, .labels = &label, .time = .{ .start = 40, .end = 48 } },
        .{ .text = "。", .space = false, .labels = &.{} },
        .{ .text = "「", .space = false, .labels = &.{} },
    };
    const lost = [_]alignment.Word{.{ .text = "話", .space = false, .labels = &label }};
    try s.takeChunks(&.{
        .{ .span = .{ .start = 0, .end = 16_000 }, .tokens = &.{}, .text = "", .truncated = false, .aligned = alignedAs(&words, .boundary) },
        .{ .span = .{ .start = 16_000, .end = 17_600 }, .tokens = &.{}, .text = "話", .truncated = false, .aligned = alignedAs(&lost, .none) },
        .{ .span = .{ .start = 17_600, .end = 17_700 }, .tokens = &.{}, .text = "", .truncated = false, .aligned = alignedAs(&.{}, .boundary) },
    }, false);
    const segments = s.segments.items;
    try std.testing.expectEqual(@as(usize, 3), segments.len);
    try std.testing.expectEqualStrings("約3.5。」", segments[0].text);
    try std.testing.expectEqualStrings("「AI と。「", segments[1].text);
    // Its own span, and no words.
    try std.testing.expectEqualStrings("話", segments[2].text);
    try std.testing.expectEqual(@as(u64, 1000), segments[2].start_ms);
    try std.testing.expectEqual(@as(u64, 1100), segments[2].end_ms);
    try std.testing.expectEqual(@as(usize, 0), segments[2].words);
    var text: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer text.deinit();
    try s.writeText(&text.writer);
    try std.testing.expectEqualStrings("約3.5。」「AI と。「話", text.written());
}

test "aligned chunks of punctuation alone: no cue of their own beside words, no text lost" {
    const label = [_]u32{7};
    const dots = [_]alignment.Word{.{ .text = "...", .space = false, .labels = &.{} }};
    const yes = [_]alignment.Word{.{ .text = "Ja", .space = false, .labels = &label, .time = .{ .start = 10, .end = 40 } }};
    const no = [_]alignment.Word{.{ .text = "Nein.", .space = false, .labels = &label, .time = .{ .start = 10, .end = 40 } }};
    const lost = [_]alignment.Word{.{ .text = "Doch", .space = false, .labels = &label }};
    const Case = struct { chunks: []const struct { []const u8, []const alignment.Word, alignment.Source }, segments: []const struct { []const u8, u64, u64 } };
    const cases = [_]Case{
        // Between words: the open segment goes on over the chunk.
        .{ .chunks = &.{ .{ "Ja", &yes, .boundary }, .{ "...", &dots, .boundary } }, .segments = &.{.{ "Ja ...", 100, 400 }} },
        .{ .chunks = &.{ .{ "...", &dots, .boundary }, .{ "Nein.", &no, .boundary } }, .segments = &.{.{ "... Nein.", 1100, 1400 }} },
        // Nothing else was heard: one cue over the chunks it came in.
        .{ .chunks = &.{ .{ "...", &dots, .boundary }, .{ "...", &dots, .boundary } }, .segments = &.{.{ "... ...", 0, 2000 }} },
        // Beside words without times.
        .{ .chunks = &.{ .{ "Doch", &lost, .none }, .{ "...", &dots, .boundary } }, .segments = &.{.{ "Doch ...", 0, 1000 }} },
        .{ .chunks = &.{ .{ "...", &dots, .boundary }, .{ "Doch", &lost, .none } }, .segments = &.{.{ "... Doch", 1000, 2000 }} },
    };
    for (cases) |case| {
        var s: Segmenter = .init(std.testing.allocator, "de");
        defer s.deinit();
        var chunks: [2]cohere.Chunk = undefined;
        for (&chunks, case.chunks, 0..) |*c, given, i| c.* = .{ .span = .{ .start = i * 16_000, .end = (i + 1) * 16_000 }, .tokens = &.{}, .text = given[0], .truncated = false, .aligned = alignedAs(given[1], given[2]) };
        try s.takeChunks(&chunks, true);
        try std.testing.expectEqual(case.segments.len, s.segments.items.len);
        for (case.segments, s.segments.items) |want, got| {
            try std.testing.expectEqualStrings(want[0], got.text);
            try std.testing.expectEqual(want[1], got.start_ms);
            try std.testing.expectEqual(want[2], got.end_ms);
        }
    }
}

test "srt and vtt: numbered cues, times by separator, the WEBVTT header" {
    const segments = [_]Segment{
        .{ .id = 0, .start_ms = 0, .end_ms = 1520, .text = "Hello world.", .language = "en-US", .first_word = 0, .words = 0 },
        .{ .id = 1, .start_ms = 3_725_080, .end_ms = 3_727_000, .text = "Später.", .language = null, .first_word = 0, .words = 0 },
    };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeSrt(&out.writer, &segments);
    try std.testing.expectEqualStrings("1\n00:00:00,000 --> 00:00:01,520\nHello world.\n\n2\n01:02:05,080 --> 01:02:07,000\nSpäter.\n\n", out.written());
    out.clearRetainingCapacity();
    try writeVtt(&out.writer, &segments);
    try std.testing.expectEqualStrings("WEBVTT\n\n00:00:00.000 --> 00:00:01.520\nHello world.\n\n01:02:05.080 --> 01:02:07.000\nSpäter.\n\n", out.written());
    out.clearRetainingCapacity();
    try writeVtt(&out.writer, &.{});
    try std.testing.expectEqualStrings("WEBVTT\n\n", out.written());
    // Cue text is markup in WebVTT alone.
    const marked = [_]Segment{.{ .id = 0, .start_ms = 0, .end_ms = 1000, .text = "R&D: a <b> --> c", .language = null, .first_word = 0, .words = 0 }};
    out.clearRetainingCapacity();
    try writeVtt(&out.writer, &marked);
    try std.testing.expectEqualStrings("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\nR&amp;D: a &lt;b&gt; --&gt; c\n\n", out.written());
    out.clearRetainingCapacity();
    try writeSrt(&out.writer, &marked);
    try std.testing.expectEqualStrings("1\n00:00:00,000 --> 00:00:01,000\nR&D: a <b> --> c\n\n", out.written());
}

test "srt and vtt: line breaks in the text do not end the cue" {
    const segments = [_]Segment{
        .{ .id = 0, .start_ms = 0, .end_ms = 1000, .text = "one\n\ntwo\r\nthree\rfour", .language = null, .first_word = 0, .words = 0 },
        .{ .id = 1, .start_ms = 1000, .end_ms = 2000, .text = "\n五\n", .language = null, .first_word = 0, .words = 0 },
    };
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try writeSrt(&out.writer, &segments);
    try std.testing.expectEqualStrings("1\n00:00:00,000 --> 00:00:01,000\none two three four\n\n2\n00:00:01,000 --> 00:00:02,000\n 五 \n\n", out.written());
    out.clearRetainingCapacity();
    try writeVtt(&out.writer, &segments);
    try std.testing.expectEqualStrings("WEBVTT\n\n00:00:00.000 --> 00:00:01.000\none two three four\n\n00:00:01.000 --> 00:00:02.000\n 五 \n\n", out.written());
}

test "srt and vtt: a word without length still makes a cue of 10 ms that ends where it does" {
    const gpa = std.testing.allocator;
    // 420 ms: the second word, cut at the chunk's end, is empty there.
    var words = [_]alignment.Word{
        .{ .text = "One.", .space = false, .labels = &.{1}, .time = .{ .start = 10, .end = 42 } },
        .{ .text = "Two.", .space = true, .labels = &.{2}, .time = .{ .start = 42, .end = 42 } },
    };
    const chunks = [_]cohere.Chunk{.{ .span = .{ .start = 0, .end = 6720 }, .tokens = &.{}, .text = "One. Two.", .truncated = false, .aligned = .{ .words = &words, .source = .ctc } }};
    var s: Segmenter = .init(gpa, null);
    defer s.deinit();
    try s.takeChunks(&chunks, true);
    const segments = s.segments.items;
    try std.testing.expectEqual(@as(usize, 2), segments.len);
    try std.testing.expectEqual(segments[1].start_ms, segments[1].end_ms);
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try writeVtt(&out.writer, segments);
    try std.testing.expectEqualStrings("WEBVTT\n\n00:00:00.100 --> 00:00:00.420\nOne.\n\n00:00:00.410 --> 00:00:00.420\nTwo.\n\n", out.written());
    out.clearRetainingCapacity();
    try writeSrt(&out.writer, segments[1..]);
    try std.testing.expectEqualStrings("1\n00:00:00,410 --> 00:00:00,420\nTwo.\n\n", out.written());
}

test "a segment as JSON, with and without its words" {
    var s: Segmenter = .init(std.testing.allocator, null);
    defer s.deinit();
    try feed(&s, &.{ .{ .row = 1, .text = " J" }, .{ .row = 3, .text = "a" }, .{ .row = 5, .text = "." } });
    try s.settle(0, true);
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{ .writer = &out.writer };
    try w.beginObject();
    try writeSegmentFields(&w, &s, s.segments.items[0], true);
    try w.endObject();
    try std.testing.expectEqualStrings("{\"id\":0,\"start\":0.08,\"end\":0.32,\"text\":\"Ja.\",\"language\":null,\"words\":[{\"word\":\"Ja.\",\"start\":0.08,\"end\":0.32}]}", out.written());
}
