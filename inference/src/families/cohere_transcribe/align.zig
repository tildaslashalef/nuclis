//! Forced alignment of a Cohere Transcribe text to its audio: the words of
//! the text with their CTC labels (`Labeler`), the best path of the labels
//! over the CTC head's rows (`viterbi`), and the word boundaries placed near
//! it by the boundary head's scores (`place`). Pure: the heads that give the
//! scores are heads.zig's.
//!
//! The labels are the alignment tokenizer's of the authors' processor, not
//! the file's `ctc.token_to_label`, which lowercases token by token: each
//! word is normalized, case-folded, stripped of punctuation and encoded again. That
//! tokenizer is in the GGUF: its vocabulary is the pieces of
//! `stt.cohere_v2.ctc.vocab` the decoder also has, its merges the decoder's
//! among those. docs/benchmarks/record/cohere-transcribe.md § Word times.
const std = @import("std");
const gguf = @import("../../core/formats/gguf.zig");
const vocabulary = @import("../../text/tokenizer/vocabulary.zig");
const bpe = @import("../../text/tokenizer/bpe.zig");
const nfc = @import("../../text/tokenizer/nfc.zig");
const pre = @import("../../text/tokenizer/pre.zig");
const case = @import("../../text/tokenizer/fold.zig");
const cohere = @import("bind.zig");

const Allocator = std.mem.Allocator;
const Vocabulary = vocabulary.Vocabulary;

/// SentencePiece's word start, alone the blank of the CTC vocabulary.
const word_start = "\u{2581}";
/// How far a boundary may move from where the CTC path puts it, in frames.
pub const window_frames = 48;
/// Score lost per frame moved.
pub const penalty = 0.05;
/// The shortest word the boundary scores may place.
pub const min_frames = 6;

pub const LabelError = vocabulary.Error || bpe.Error || error{InvalidUtf8};

/// `[start, end)` in 10 ms frames, or in rows for a label's path.
pub const Span = struct {
    start: u32,
    end: u32,

    /// Cut at `frames`: the last row may pass the chunk's end, so a word
    /// wholly past it is empty there.
    pub fn within(self: Span, frames: u32) Span {
        return .{ .start = @min(self.start, frames), .end = @min(self.end, frames) };
    }
};

/// A head gave NaN or an infinity, which no path or placement can follow.
pub const ScoreError = error{NonFiniteScores};

pub const Word = struct {
    /// Without the space before it; punctuation kept.
    text: []const u8,
    /// White space comes before it in the text.
    space: bool,
    /// Its CTC labels; none for punctuation alone or a byte-fallback piece,
    /// which is never timed.
    labels: []const u32,
    /// From the chunk's start; null without labels, or when the chunk could
    /// not be aligned.
    time: ?Span = null,

    /// It has labels and no time: the audio has too few rows for the text.
    pub fn unaligned(self: Word) bool {
        return self.labels.len > 0 and self.time == null;
    }
};

/// Where a chunk's word times come from.
pub const Source = enum {
    /// The boundary head's, to 10 ms.
    boundary,
    /// The CTC path's, to 80 ms: no placement kept every word long enough.
    ctc,
    /// None: more labels than the rows can hold.
    none,
};

pub const Aligned = struct {
    /// Every word of the text in order, those without labels included.
    words: []const Word,
    /// Null when no word has a label: there is no time to come from anywhere.
    source: ?Source,
};

/// The decoder's vocabulary and the CTC head's, as BPE encoders. Owns their
/// tables, whose strings borrow the GGUF's directory bytes.
pub const Labeler = struct {
    decoder: Vocabulary,
    /// Token ids are CTC labels; `cohere.ctc_blank` is "▁".
    ctc: Vocabulary,

    /// `directory`: the file's bytes `[0..doc.directory_bytes]`, which must
    /// outlive the labeler.
    pub fn init(gpa: Allocator, doc: *const gguf.Document, directory: []const u8) LabelError!Labeler {
        var decoder = try decoderVocabulary(gpa, doc, directory);
        errdefer decoder.deinit();
        return .{ .ctc = try ctcVocabulary(gpa, doc, directory, &decoder), .decoder = decoder };
    }

    pub fn deinit(self: *Labeler) void {
        self.ctc.deinit();
        self.decoder.deinit();
        self.* = undefined;
    }

    /// The words of `text`: split at white space when `spaced`, else
    /// (Chinese and Japanese) the decoder's pieces of it. Slices in `arena`
    /// or `text`.
    pub fn words(self: *const Labeler, arena: Allocator, text: []const u8, spaced: bool) LabelError![]Word {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        var out: std.ArrayList(Word) = .empty;
        if (!spaced) {
            try self.pieces(arena, text, &out);
            return out.items;
        }
        var at: usize = 0;
        while (at < text.len) {
            const first = pre.charAt(text, at);
            if (first.space()) {
                at += first.len;
                continue;
            }
            const start = at;
            while (at < text.len) {
                const c = pre.charAt(text, at);
                if (c.space()) break;
                at += c.len;
            }
            const word = text[start..at];
            try out.append(arena, .{ .text = word, .space = out.items.len > 0, .labels = try self.labelsOf(arena, word) });
        }
        return out.items;
    }

    fn pieces(self: *const Labeler, arena: Allocator, text: []const u8, out: *std.ArrayList(Word)) LabelError!void {
        const ids = try encode(arena, &self.decoder, text);
        var space = false;
        var i: usize = 0;
        while (i < ids.len) {
            const token = self.decoder.tokens[ids[i]];
            var piece: std.ArrayList(u8) = .empty;
            if (token.kind == .byte) {
                // Characters of byte pieces stay whole and have no labels, as
                // the processor labels each byte alone, which is none; but
                // it replaces the compatible ones before it splits.
                while (i < ids.len and self.decoder.tokens[ids[i]].kind == .byte) : (i += 1)
                    try piece.append(arena, std.fmt.parseInt(u8, self.decoder.tokens[ids[i]].text[3..5], 16) catch return error.InvalidToken);
                const labels = if (allCompatible(piece.items)) try self.labelsOf(arena, piece.items) else &.{};
                try out.append(arena, .{ .text = piece.items, .space = space and out.items.len > 0, .labels = labels });
                space = false;
                continue;
            }
            i += 1;
            var rest = token.text;
            if (std.mem.startsWith(u8, rest, word_start)) {
                space = true;
                rest = rest[word_start.len..];
            }
            if (rest.len == 0) continue;
            while (std.mem.indexOf(u8, rest, word_start)) |gap| {
                try piece.appendSlice(arena, rest[0..gap]);
                try piece.append(arena, ' ');
                rest = rest[gap + word_start.len ..];
            }
            try piece.appendSlice(arena, rest);
            try out.append(arena, .{ .text = piece.items, .space = space and out.items.len > 0, .labels = try self.labelsOf(arena, piece.items) });
            space = false;
        }
    }

    /// The CTC labels of one word, case-folded, without punctuation, symbols
    /// and control characters but a decimal point between digits.
    fn labelsOf(self: *const Labeler, arena: Allocator, word: []const u8) LabelError![]const u32 {
        const folded = try normalized(arena, word);
        var kept: std.ArrayList(u8) = .empty;
        var before: pre.Char = .{};
        var at: usize = 0;
        while (at < folded.len) {
            const c = pre.charAt(folded, at);
            at += c.len;
            // U+066B is the Arabic decimal separator.
            const point = (c.cp == '.' or c.cp == 0x066B) and before.number() and pre.charAt(folded, at).number();
            if (point) try kept.append(arena, '.') else if (c.letter() or c.mark() or c.number() or c.space()) try appendScalar(arena, &kept, c.cp);
            before = c;
        }
        const text = std.mem.trim(u8, kept.items, " ");
        if (text.len == 0) return &.{};
        const ids = try encode(arena, &self.ctc, text);
        var n: usize = 0;
        for (ids) |id| if (id != cohere.ctc_blank) {
            ids[n] = id;
            n += 1;
        };
        return ids[0..n];
    }
};

/// `word` in NFC with `compatible`'s characters replaced, then case-folded.
/// Folding may take a letter from its marks: the processor joins a letter
/// and one mark again ("ῶ"), and leaves a letter and two apart ("ΐ").
fn normalized(arena: Allocator, word: []const u8) LabelError![]const u8 {
    var cased: std.ArrayList(u8) = .empty;
    var it: std.unicode.Utf8Iterator = .{ .bytes = try nfc.normalize(arena, word) orelse word, .i = 0 };
    while (it.nextCodepointSlice()) |slice| {
        const cp = std.unicode.utf8Decode(slice) catch return error.InvalidUtf8;
        var plain: std.unicode.Utf8Iterator = .{ .bytes = compatible(cp) orelse slice, .i = 0 };
        while (plain.nextCodepoint()) |p| {
            var buffer: [1]u21 = undefined;
            for (case.fold(p, &buffer)) |c| try appendScalar(arena, &cased, c);
        }
    }
    var out: std.ArrayList(u8) = .empty;
    var at: usize = 0;
    while (at < cased.items.len) {
        const start = at;
        const letter = pre.charAt(cased.items, at);
        at += letter.len;
        const mark = pre.charAt(cased.items, at);
        if (letter.mark() or !mark.mark() or pre.charAt(cased.items, at + mark.len).mark()) {
            try out.appendSlice(arena, cased.items[start..at]);
            continue;
        }
        at += mark.len;
        const pair = cased.items[start..at];
        try out.appendSlice(arena, try nfc.normalize(arena, pair) orelse pair);
    }
    return out.items;
}

/// What NFKC writes for the compatibility characters a transcript is likely
/// to hold: ordinals, raised and lowered digits, fractions, a few signs and
/// full-width ASCII. Null for any other.
fn compatible(cp: u21) ?[]const u8 {
    return switch (cp) {
        'ª' => "a",
        'º' => "o",
        '⁰', '₀' => "0",
        '¹', '₁' => "1",
        '²', '₂' => "2",
        '³', '₃' => "3",
        '⁴', '₄' => "4",
        '⁵', '₅' => "5",
        '⁶', '₆' => "6",
        '⁷', '₇' => "7",
        '⁸', '₈' => "8",
        '⁹', '₉' => "9",
        '¼' => "1⁄4",
        '½' => "1⁄2",
        '¾' => "3⁄4",
        '⅐' => "1⁄7",
        '⅑' => "1⁄9",
        '⅒' => "1⁄10",
        '⅓' => "1⁄3",
        '⅔' => "2⁄3",
        '⅕' => "1⁄5",
        '⅖' => "2⁄5",
        '⅗' => "3⁄5",
        '⅘' => "4⁄5",
        '⅙' => "1⁄6",
        '⅚' => "5⁄6",
        '⅛' => "1⁄8",
        '⅜' => "3⁄8",
        '⅝' => "5⁄8",
        '⅞' => "7⁄8",
        '№' => "No",
        '™' => "TM",
        '℃' => "°C",
        '℉' => "°F",
        '！'...'～' => ascii[cp - '！' ..][0..1],
        else => null,
    };
}

fn allCompatible(text: []const u8) bool {
    var it = (std.unicode.Utf8View.init(text) catch return false).iterator();
    while (it.nextCodepoint()) |cp| if (compatible(cp) == null) return false;
    return true;
}

/// `!` to `~`.
const ascii = blk: {
    var all: [94]u8 = undefined;
    for (&all, '!'..) |*c, i| c.* = i;
    const fixed = all;
    break :blk fixed;
};

fn appendScalar(arena: Allocator, out: *std.ArrayList(u8), cp: u21) LabelError!void {
    var bytes: [4]u8 = undefined;
    const n = std.unicode.utf8Encode(cp, &bytes) catch return error.InvalidUtf8;
    try out.appendSlice(arena, bytes[0..n]);
}

/// BPE ids of `text` behind a word start, its spaces as word starts.
fn encode(arena: Allocator, vocab: *const Vocabulary, text: []const u8) LabelError![]u32 {
    var escaped: std.ArrayList(u8) = .empty;
    try escaped.appendSlice(arena, word_start);
    for (text) |c| if (c == ' ') try escaped.appendSlice(arena, word_start) else try escaped.append(arena, c);
    const limits: bpe.Limits = .{};
    var work = limits.work_bytes;
    return bpe.encodeSpmBudget(arena, vocab, escaped.items, limits, &work);
}

fn strings(doc: *const gguf.Document, directory: []const u8, key: []const u8, kind: gguf.Type) LabelError!gguf.ArrayReader {
    const value = switch (doc.get(key) orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidTokenizerMetadata,
    };
    if (value.element_type != kind) return error.InvalidTokenizerMetadata;
    return .init(value, directory, .{});
}

fn decoderVocabulary(gpa: Allocator, doc: *const gguf.Document, directory: []const u8) LabelError!Vocabulary {
    var words = try strings(doc, directory, "tokenizer.ggml.tokens", .string);
    var kinds = try strings(doc, directory, "tokenizer.ggml.token_type", .int32);
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    if (words.remaining != cohere.vocab_size or kinds.remaining != cohere.vocab_size) return error.InvalidTokenizerMetadata;
    const tokens = try alloc.alloc(vocabulary.Token, cohere.vocab_size);
    var ids: std.StringHashMapUnmanaged(u32) = .empty;
    try ids.ensureTotalCapacity(alloc, cohere.vocab_size);
    for (tokens, 0..) |*t, id| {
        t.* = .{
            .text = (try words.nextString()) orelse return error.InvalidTokenizerMetadata,
            .kind = std.enums.fromInt(vocabulary.TokenType, (try kinds.nextInt32()) orelse return error.InvalidTokenizerMetadata) orelse return error.InvalidToken,
        };
        if (t.text.len == 0 or !std.unicode.utf8ValidateSlice(t.text)) return error.InvalidToken;
        // Text never encodes to a special token.
        if (t.kind != .normal and t.kind != .byte) continue;
        if (t.kind == .byte and t.text.len != 6) return error.InvalidToken;
        const entry = ids.getOrPutAssumeCapacity(t.text);
        if (entry.found_existing) return error.DuplicateToken;
        entry.value_ptr.* = @intCast(id);
    }
    const ranks = try mergesWithin(alloc, doc, directory, &ids);
    return .{ .storage = arena, .tokens = tokens, .pre = "gemma4", .bos = null, .eos = null, .padding = null, .token_ids = ids, .merge_ranks = ranks };
}

/// The labels text encodes to: those that are decoder pieces, and the blank.
fn ctcVocabulary(gpa: Allocator, doc: *const gguf.Document, directory: []const u8, decoder: *const Vocabulary) LabelError!Vocabulary {
    var words = try strings(doc, directory, "stt.cohere_v2.ctc.vocab", .string);
    if (words.remaining != cohere.ctc_blank) return error.InvalidTokenizerMetadata;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    const tokens = try alloc.alloc(vocabulary.Token, cohere.ctc_classes);
    var ids: std.StringHashMapUnmanaged(u32) = .empty;
    try ids.ensureTotalCapacity(alloc, cohere.ctc_classes);
    for (tokens, 0..) |*t, label| {
        const text = if (label == cohere.ctc_blank) word_start else (try words.nextString()) orelse return error.InvalidTokenizerMetadata;
        t.* = .{ .text = text, .kind = .unused };
        const id = decoder.tokenId(text) orelse continue;
        t.* = decoder.tokens[id];
        const entry = ids.getOrPutAssumeCapacity(t.text);
        if (entry.found_existing) return error.DuplicateToken;
        entry.value_ptr.* = @intCast(label);
    }
    const ranks = try mergesWithin(alloc, doc, directory, &ids);
    return .{ .storage = arena, .tokens = tokens, .pre = "gemma4", .bos = null, .eos = null, .padding = null, .token_ids = ids, .merge_ranks = ranks };
}

/// The file's merges whose parts and result `ids` holds, at their ranks.
fn mergesWithin(alloc: Allocator, doc: *const gguf.Document, directory: []const u8, ids: *const std.StringHashMapUnmanaged(u32)) LabelError!std.StringHashMapUnmanaged(u32) {
    var merges = try strings(doc, directory, "tokenizer.ggml.merges", .string);
    var ranks: std.StringHashMapUnmanaged(u32) = .empty;
    const limits: vocabulary.Limits = .{};
    if (merges.remaining > limits.merges) return error.LimitExceeded;
    var joined: std.ArrayList(u8) = .empty;
    var rank: u32 = 0;
    while (try merges.nextString()) |text| : (rank += 1) {
        const space = std.mem.indexOfScalar(u8, text, ' ') orelse return error.InvalidMerge;
        const left, const right = .{ text[0..space], text[space + 1 ..] };
        if (left.len == 0 or right.len == 0 or std.mem.indexOfScalar(u8, right, ' ') != null) return error.InvalidMerge;
        joined.clearRetainingCapacity();
        try joined.appendSlice(alloc, left);
        try joined.appendSlice(alloc, right);
        if (!ids.contains(left) or !ids.contains(right) or !ids.contains(joined.items)) continue;
        const entry = try ranks.getOrPut(alloc, text);
        if (entry.found_existing) return error.DuplicateMerge;
        entry.value_ptr.* = rank;
    }
    return ranks;
}

/// Into how many steps each of `rows` is cut so the labels fit: one step a
/// label and one between equal neighbours. 1, or 2 for fast speech; null when
/// 2 do not hold them.
pub fn stepsPerRow(rows: usize, labels: []const u32) ?usize {
    const need = stepsNeeded(labels);
    for ([_]usize{ 1, 2 }) |steps| if (rows * steps >= need) return steps;
    return null;
}

fn stepsNeeded(labels: []const u32) usize {
    var need = labels.len;
    for (1..labels.len) |i| need += @intFromBool(labels[i] == labels[i - 1]);
    return need;
}

/// From the first label's start to the last one's end, for every word that
/// has labels: `path` is `viterbi`'s over all of them, a step `frames` long.
/// Caller owns the slice.
pub fn wordSpans(gpa: Allocator, words: []const Word, path: []const Span, frames: u32) error{OutOfMemory}![]Span {
    var out: std.ArrayList(Span) = .empty;
    errdefer out.deinit(gpa);
    var at: usize = 0;
    for (words) |w| {
        if (w.labels.len == 0) continue;
        try out.append(gpa, .{ .start = path[at].start * frames, .end = path[at + w.labels.len - 1].end * frames });
        at += w.labels.len;
    }
    return out.toOwnedSlice(gpa);
}

/// The CTC path through all of `labels`, as the steps each
/// label is on. `scored` is `rows × (labels.len + 1)`: column `i` the score of
/// `labels[i]`, the last the blank's, log probabilities up to a constant a row
/// (every path visits each row `steps` times, so it decides nothing). The path moves on only for a score above the other two, as the
/// authors' `forced_align`: where entering a label from the blank and from
/// the label before score the same, which rows counted twice often do, it
/// stays, so the path is then not quite the best. The labels must fit
/// (`stepsPerRow`). Caller owns the slice.
pub fn viterbi(gpa: Allocator, scored: []const f32, rows: usize, steps: usize, labels: []const u32) (ScoreError || error{ InvalidShape, OutOfMemory })![]Span {
    const n = labels.len;
    const columns = n + 1;
    if (n == 0 or rows == 0 or steps == 0 or scored.len != rows * columns) return error.InvalidShape;
    const total = rows * steps;
    if (total < stepsNeeded(labels)) return error.InvalidShape;
    // State 2i + 1 is label i, the even ones the blanks around the labels.
    const states = 2 * n + 1;
    const moves = try gpa.alloc(u2, total * states);
    defer gpa.free(moves);
    const scores = try gpa.alloc(f32, 2 * states);
    defer gpa.free(scores);
    var now = scores[0..states];
    var last = scores[states..];
    const none = -std.math.inf(f32);
    @memset(now, none);
    now[0] = scored[n];
    now[1] = scored[0];
    for (1..total) |t| {
        std.mem.swap([]f32, &now, &last);
        const row = scored[t / steps * columns ..][0..columns];
        const back = moves[t * states ..][0..states];
        for (now, back, 0..) |*score, *move, s| {
            const stay = last[s];
            const next = if (s >= 1) last[s - 1] else none;
            // The blank between two different labels may be skipped.
            const skip = if (s % 2 == 1 and s >= 3 and labels[s / 2] != labels[s / 2 - 1]) last[s - 2] else none;
            const best, move.* = if (skip > next and skip > stay)
                .{ skip, 2 }
            else if (next > stay and (next > skip or stay == none))
                .{ next, 1 }
            else
                .{ stay, 0 };
            score.* = best + row[if (s % 2 == 0) n else s / 2];
        }
    }
    var state = if (now[states - 1] > now[states - 2]) states - 1 else states - 2;
    if (!std.math.isFinite(now[state])) return error.NonFiniteScores;
    const spans = try gpa.alloc(Span, n);
    errdefer gpa.free(spans);
    @memset(spans, .{ .start = 0, .end = 0 });
    var t = total;
    while (t > 0) {
        t -= 1;
        if (state % 2 == 1) {
            const span = &spans[state / 2];
            if (span.end == 0) span.end = @intCast(t + 1);
            span.start = @intCast(t);
        }
        if (t > 0) state -= moves[t * states + state];
    }
    return spans;
}

/// The start and end of every word, `start₁ < end₁ ≤ start₂ < …`, each
/// within `window_frames` of its anchor and each word at least `min_frames`
/// long, that maximize the boundary scores less `penalty` a frame moved.
/// `scores` holds each frame's start and end score and the last frame's
/// again, where the last word may end. Null when no placement satisfies all
/// three. Caller owns the slice.
pub fn place(gpa: Allocator, scores: []const [2]f64, anchors: []const Span) (ScoreError || error{OutOfMemory})!?[]Span {
    for (scores) |s| if (!std.math.isFinite(s[0]) or !std.math.isFinite(s[1])) return error.NonFiniteScores;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Boundary = struct {
        low: i64,
        /// By position from `low`: the best score ending there or earlier,
        /// where it is (the latest of equals), and where the boundary before
        /// this one then is.
        best: []f64,
        best_at: []u32,
        before: []u32,
    };
    const none = -std.math.inf(f64);
    const boundaries = try arena.alloc(Boundary, 2 * anchors.len);
    var last_value: usize = 0;
    for (boundaries, 0..) |*b, i| {
        const side = i % 2;
        const anchor: i64 = if (side == 0) anchors[i / 2].start else anchors[i / 2].end;
        const low = @max(0, anchor - window_frames);
        const high = @min(@as(i64, @intCast(scores.len)) - 1, anchor + window_frames);
        if (low > high) return null;
        const len: usize = @intCast(high - low + 1);
        b.* = .{ .low = low, .best = try arena.alloc(f64, len), .best_at = try arena.alloc(u32, len), .before = try arena.alloc(u32, len) };
        var top = none;
        var top_at: u32 = 0;
        var first_top: usize = 0;
        for (0..len) |k| {
            const position = low + @as(i64, @intCast(k));
            var value = scores[@intCast(position)][side] - penalty * @as(f64, @floatFromInt(@abs(position - anchor)));
            b.before[k] = 0;
            if (i > 0) {
                const p = &boundaries[i - 1];
                const gap: i64 = if (side == 1) min_frames else 0;
                const latest = @min(position - gap - p.low, @as(i64, @intCast(p.best.len)) - 1);
                if (latest < 0) value = none else {
                    value += p.best[@intCast(latest)];
                    b.before[k] = p.best_at[@intCast(latest)];
                }
            }
            if (value > top) first_top = k;
            if (value >= top) {
                top = value;
                top_at = @intCast(k);
            }
            b.best[k] = top;
            b.best_at[k] = top_at;
        }
        if (top == none) return null;
        last_value = first_top;
    }
    const spans = try gpa.alloc(Span, anchors.len);
    var at = last_value;
    var i = boundaries.len;
    while (i > 0) {
        i -= 1;
        const b = &boundaries[i];
        const position: u32 = @intCast(b.low + @as(i64, @intCast(at)));
        if (i % 2 == 0) spans[i / 2].start = position else spans[i / 2].end = position;
        at = b.before[at];
    }
    return spans;
}

/// log σ(x), without overflow at either end.
pub fn logSigmoid(x: f64) f64 {
    return if (x < 0) x - std.math.log1p(@exp(x)) else -std.math.log1p(@exp(-x));
}

test "stepsPerRow: one a label and one between equal neighbours, rows halved once" {
    try std.testing.expectEqual(@as(?usize, 1), stepsPerRow(4, &.{ 1, 2, 2 }));
    try std.testing.expectEqual(@as(?usize, 2), stepsPerRow(3, &.{ 1, 2, 2 }));
    try std.testing.expectEqual(@as(?usize, 2), stepsPerRow(2, &.{ 1, 2, 2 }));
    try std.testing.expectEqual(@as(?usize, null), stepsPerRow(1, &.{ 1, 2, 2 }));
}

/// Rows of scores where `on[t]` (a column) is likely.
fn emissions(comptime columns: usize, comptime on: []const usize) [on.len * columns]f32 {
    var out: [on.len * columns]f32 = @splat(-5);
    for (on, 0..) |c, t| out[t * columns + c] = -0.1;
    return out;
}

test "viterbi: labels on their rows, a blank between equal labels, rows cut in two" {
    const gpa = std.testing.allocator;
    const path = comptime emissions(4, &.{ 3, 0, 0, 3, 1, 2, 3 });
    const spans = try viterbi(gpa, &path, 7, 1, &.{ 7, 8, 9 });
    defer gpa.free(spans);
    try std.testing.expectEqualSlices(Span, &.{ .{ .start = 1, .end = 3 }, .{ .start = 4, .end = 5 }, .{ .start = 5, .end = 6 } }, spans);

    // Equal labels: the row between them is the blank's though the label is likelier.
    const repeat = comptime emissions(3, &.{ 0, 0, 1 });
    const twice = try viterbi(gpa, &repeat, 3, 1, &.{ 7, 7 });
    defer gpa.free(twice);
    try std.testing.expectEqualSlices(Span, &.{ .{ .start = 0, .end = 1 }, .{ .start = 2, .end = 3 } }, twice);

    // A constant a row changes no path.
    var shifted = path;
    for (&shifted, 0..) |*v, i| v.* += ([_]f32{ 8, -64, 0.5, 1024, -3, 16, -256 })[i / 4];
    const same = try viterbi(gpa, &shifted, 7, 1, &.{ 7, 8, 9 });
    defer gpa.free(same);
    try std.testing.expectEqualSlices(Span, spans, same);

    // Two rows hold three labels once each row counts twice.
    const fast = comptime emissions(4, &.{ 0, 2 });
    const cut = try viterbi(gpa, &fast, 2, 2, &.{ 7, 8, 9 });
    defer gpa.free(cut);
    try std.testing.expectEqual(@as(u32, 0), cut[0].start);
    try std.testing.expectEqual(@as(u32, 4), cut[2].end);
    for (cut[0..2], cut[1..]) |a, b| try std.testing.expect(a.start < a.end and a.end <= b.start);

    // Entering the second label from the blank and from the first label tie:
    // the path stays, as `forced_align`'s, though a move scores 1 more.
    const tie = [_]f32{ -2, -3.5, -1.5, -1, -1.5, -0.5 };
    const tied = try viterbi(gpa, &tie, 2, 2, &.{ 7, 8 });
    defer gpa.free(tied);
    try std.testing.expectEqualSlices(Span, &.{ .{ .start = 0, .end = 1 }, .{ .start = 1, .end = 2 } }, tied);

    try std.testing.expectError(error.InvalidShape, viterbi(gpa, &fast, 2, 1, &.{ 7, 8, 9 }));
    try std.testing.expectError(error.InvalidShape, viterbi(gpa, &fast, 3, 1, &.{ 7, 8, 9 }));
}

test "scores that are not finite give an error, not times" {
    const gpa = std.testing.allocator;
    const nan = std.math.nan(f32);
    const path = comptime emissions(3, &.{ 0, 2, 1, 2 });
    for (0..4) |row| for ([_]f32{ nan, -std.math.inf(f32) }) |bad| {
        var broken = path;
        @memset(broken[row * 3 ..][0..3], bad);
        try std.testing.expectError(error.NonFiniteScores, viterbi(gpa, &broken, 4, 1, &.{ 7, 8 }));
    };
    var scores: [41][2]f64 = @splat(.{ -5, -5 });
    for (0..2) |side| for ([_]f64{ nan, std.math.inf(f64) }) |bad| {
        scores[20][side] = bad;
        try std.testing.expectError(error.NonFiniteScores, place(gpa, &scores, &.{.{ .start = 8, .end = 32 }}));
        scores[20][side] = -5;
    };
}

test "wordSpans: a word from its first label to its last; cut at the chunk's end, never reversed" {
    const gpa = std.testing.allocator;
    const words = [_]Word{
        .{ .text = "ab", .space = false, .labels = &.{ 7, 8 } },
        .{ .text = "–", .space = true, .labels = &.{} },
        .{ .text = "c", .space = true, .labels = &.{9} },
        .{ .text = "d", .space = true, .labels = &.{7} },
    };
    // Six rows cut in two for 41 to 43 frames: the last step begins past them.
    const spans = try wordSpans(gpa, &words, &.{ .{ .start = 0, .end = 1 }, .{ .start = 3, .end = 5 }, .{ .start = 10, .end = 11 }, .{ .start = 11, .end = 12 } }, 4);
    defer gpa.free(spans);
    try std.testing.expectEqualSlices(Span, &.{ .{ .start = 0, .end = 20 }, .{ .start = 40, .end = 44 }, .{ .start = 44, .end = 48 } }, spans);
    for (41..44) |frames| {
        const n: u32 = @intCast(frames);
        try std.testing.expectEqual(Span{ .start = 0, .end = 20 }, spans[0].within(n));
        try std.testing.expectEqual(Span{ .start = 40, .end = n }, spans[1].within(n));
        try std.testing.expectEqual(Span{ .start = n, .end = n }, spans[2].within(n));
    }
}

test "normalized: NFC first, likely compatibility characters, folding, one mark joined again" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cases = [_][2][]const u8{
        .{ "Straße", "strasse" },
        .{ "e\u{301}", "é" },
        // A letter and two marks stay apart, a letter and one are joined.
        .{ "Μαΐου", "μαι\u{308}\u{301}ου" },
        .{ "πραΰνω", "πραυ\u{308}\u{301}νω" },
        .{ "τῶν", "τῶν" },
        .{ "ᾷ", "ᾶι" },
        .{ "ẗ", "ẗ" },
        .{ "H\u{331}", "ẖ" },
        .{ "n.º", "n.o" },
        .{ "1.ª", "1.a" },
        .{ "m²", "m2" },
        .{ "3.½", "3.1⁄2" },
        .{ "Ａ５～", "a5~" },
        .{ "№", "no" },
    };
    for (cases) |c| try std.testing.expectEqualStrings(c[1], try normalized(arena, c[0]));
}

test "place: boundaries move to the scores' peaks, keep their order and the shortest word" {
    const gpa = std.testing.allocator;
    var scores: [101][2]f64 = @splat(.{ -5, -5 });
    scores[12][0] = 0;
    scores[30][1] = 0;
    scores[33][0] = 0;
    const spans = (try place(gpa, &scores, &.{ .{ .start = 16, .end = 32 }, .{ .start = 32, .end = 100 } })).?;
    defer gpa.free(spans);
    // The last end has no peak near: it stays on its anchor, the repeated last frame.
    try std.testing.expectEqualSlices(Span, &.{ .{ .start = 12, .end = 30 }, .{ .start = 33, .end = 100 } }, spans);

    // A peak past the window does not pull.
    var far: [101][2]f64 = @splat(.{ -5, -5 });
    far[70][0] = 100;
    const kept = (try place(gpa, &far, &.{.{ .start = 20, .end = 40 }})).?;
    defer gpa.free(kept);
    try std.testing.expectEqualSlices(Span, &.{.{ .start = 20, .end = 40 }}, kept);

    // A word on one row is stretched to the shortest; more than fit have no placement.
    const flat: [9][2]f64 = @splat(.{ -1, -1 });
    const short = (try place(gpa, &flat, &.{.{ .start = 2, .end = 4 }})).?;
    defer gpa.free(short);
    try std.testing.expectEqual(@as(u32, min_frames), short[0].end - short[0].start);
    try std.testing.expectEqual(@as(?[]Span, null), try place(gpa, &flat, &.{ .{ .start = 0, .end = 4 }, .{ .start = 4, .end = 8 } }));
    const nothing = (try place(gpa, &flat, &.{})).?;
    defer gpa.free(nothing);
    try std.testing.expectEqual(@as(usize, 0), nothing.len);
}

test "logSigmoid: exact in the middle, finite far out" {
    try std.testing.expectApproxEqAbs(@log(0.5), logSigmoid(0), 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, -1000), logSigmoid(-1000), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0), logSigmoid(1000), 1e-9);
}
