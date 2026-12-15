//! A decode-only piece table from a GGUF vocabulary: ids to text, never text
//! to ids (a speech recognizer's output side). Decoding follows Hugging
//! Face's `Metaspace` decoder: special tokens are skipped, U+2581 becomes a
//! space, and the first piece loses one leading space. `decode` joins
//! `<0xNN>` pieces into bytes as the library's `ByteFallback` does.
//! docs/engine/tokenizer.md.
const std = @import("std");

pub const Limits = struct {
    tokens: u32 = 1_000_000,
    /// Total copied piece bytes.
    text_bytes: usize = 64 * 1024 * 1024,
};

pub const Error = std.mem.Allocator.Error || error{
    InvalidToken,
    LimitExceeded,
};

pub const Table = struct {
    arena: std.heap.ArenaAllocator,
    /// By id. Arena-owned.
    pieces: []const []const u8,
    /// By id: skipped in text.
    special: []const bool,
    /// What stands for a space, usually U+2581; the first decoded piece
    /// loses one leading.
    replacement: []const u8,
    /// By id: the byte a byte-fallback piece (`<0xNN>`) stands for.
    bytes: []const ?u8,

    pub fn deinit(self: *Table) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn count(self: *const Table) usize {
        return self.pieces.len;
    }

    pub fn piece(self: *const Table, id: u32) ?[]const u8 {
        return if (id < self.pieces.len) self.pieces[id] else null;
    }

    pub fn isSpecial(self: *const Table, id: u32) bool {
        return id < self.special.len and self.special[id];
    }

    /// The byte a byte-fallback piece stands for, if `id` is one.
    pub fn byteOf(self: *const Table, id: u32) ?u8 {
        return if (id < self.bytes.len) self.bytes[id] else null;
    }

    /// Writes the text of `ids`: special and unknown ids skipped. A run of
    /// byte pieces (specials between them skipped) is written as its bytes
    /// when they are UTF-8, else as one U+FFFD a byte.
    pub fn decode(self: *const Table, ids: []const u32, out: *std.Io.Writer) std.Io.Writer.Error!void {
        var started = false;
        var i: usize = 0;
        while (i < ids.len) {
            if (self.byteOf(ids[i]) == null) {
                try self.decodeNext(ids[i], &started, out);
                i += 1;
                continue;
            }
            var end = i;
            while (end < ids.len and (self.byteOf(ids[end]) != null or self.isSpecial(ids[end]) or self.piece(ids[end]) == null)) end += 1;
            try self.writeBytes(ids[i..end], out);
            started = true;
            i = end;
        }
    }

    fn writeBytes(self: *const Table, run: []const u32, out: *std.Io.Writer) std.Io.Writer.Error!void {
        var valid = true;
        var sequence: [4]u8 = undefined;
        var have: usize = 0;
        var need: usize = 0;
        for (run) |id| {
            const b = self.byteOf(id) orelse continue;
            if (!valid) break;
            if (have == 0) need = std.unicode.utf8ByteSequenceLength(b) catch {
                valid = false;
                break;
            };
            sequence[have] = b;
            have += 1;
            if (have == need) {
                _ = std.unicode.utf8Decode(sequence[0..need]) catch {
                    valid = false;
                };
                have = 0;
            }
        }
        if (have != 0) valid = false;
        for (run) |id| {
            const b = self.byteOf(id) orelse continue;
            if (valid) try out.writeByte(b) else try out.writeAll("\u{FFFD}");
        }
    }

    /// One id of a decoding in progress; `started` (false at the start)
    /// records whether a piece has been written yet. Byte pieces are written
    /// as their text: `decode` joins them.
    pub fn decodeNext(self: *const Table, id: u32, started: *bool, out: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.isSpecial(id)) return;
        var text = self.piece(id) orelse return;
        if (!started.* and std.mem.startsWith(u8, text, self.replacement)) text = text[self.replacement.len..];
        started.* = true;
        try self.writePiece(text, out);
    }

    /// One piece's text with the replacement as spaces, nothing stripped.
    pub fn writePiece(self: *const Table, text: []const u8, out: *std.Io.Writer) std.Io.Writer.Error!void {
        var rest = text;
        while (std.mem.indexOf(u8, rest, self.replacement)) |at| {
            try out.writeAll(rest[0..at]);
            try out.writeByte(' ');
            rest = rest[at + self.replacement.len ..];
        }
        try out.writeAll(rest);
    }
};

/// How a listed piece decodes.
pub const Kind = enum { normal, special, byte };

/// A table from a vocabulary listed by id (a GGUF's `tokenizer.ggml.tokens`
/// and its types): `special` ids are skipped, `byte` ones are `<0xNN>`.
/// `words` may be freed after.
pub fn fromList(gpa: std.mem.Allocator, words: []const []const u8, kinds: []const Kind, replacement: []const u8, limits: Limits) Error!Table {
    if (words.len == 0 or words.len > limits.tokens) return error.LimitExceeded;
    if (kinds.len != words.len or replacement.len == 0) return error.InvalidToken;
    var table: Table = .{ .arena = .init(gpa), .pieces = &.{}, .special = &.{}, .replacement = &.{}, .bytes = &.{} };
    errdefer table.arena.deinit();
    const alloc = table.arena.allocator();
    var remaining = limits.text_bytes;
    const pieces = try alloc.alloc([]const u8, words.len);
    const special = try alloc.alloc(bool, words.len);
    const bytes = try alloc.alloc(?u8, words.len);
    for (words, kinds, 0..) |word, kind, id| {
        if (word.len == 0 or !std.unicode.utf8ValidateSlice(word)) return error.InvalidToken;
        if (word.len > remaining) return error.LimitExceeded;
        remaining -= word.len;
        pieces[id] = try alloc.dupe(u8, word);
        special[id] = kind == .special;
        bytes[id] = if (kind == .byte) try byteValue(word) else null;
    }
    table.pieces = pieces;
    table.special = special;
    table.bytes = bytes;
    table.replacement = try alloc.dupe(u8, replacement);
    return table;
}

/// The byte `<0xNN>` names.
fn byteValue(word: []const u8) error{InvalidToken}!u8 {
    if (word.len != 6 or !std.mem.startsWith(u8, word, "<0x") or word[5] != '>') return error.InvalidToken;
    return std.fmt.parseInt(u8, word[3..5], 16) catch error.InvalidToken;
}

test "Metaspace decoding: specials skipped, U+2581 a space, the first one dropped" {
    const gpa = std.testing.allocator;
    const words = [_][]const u8{ "<unk>", "<de-DE>", "▁", "▁Hal", "lo", ".", "<pad>" };
    const kinds = [_]Kind{ .special, .special, .normal, .normal, .normal, .normal, .special };
    var table = try fromList(gpa, &words, &kinds, "▁", .{});
    defer table.deinit();
    try std.testing.expectEqual(@as(usize, 7), table.count());
    try std.testing.expect(table.isSpecial(1) and table.isSpecial(6) and !table.isSpecial(3));
    try std.testing.expectEqualStrings("<de-DE>", table.piece(1).?);
    var buffer: [64]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    try table.decode(&.{ 0, 3, 4, 3, 4, 5, 1, 6, 99 }, &out);
    try std.testing.expectEqualStrings("Hallo Hallo.", out.buffered());
    // The first piece decoded, not the first id, loses its space.
    out = .fixed(&buffer);
    try table.decode(&.{ 1, 2, 3, 4 }, &out);
    try std.testing.expectEqualStrings(" Hallo", out.buffered());
}

test "a listed vocabulary: byte pieces join into UTF-8, else one U+FFFD a byte" {
    const gpa = std.testing.allocator;
    const words = [_][]const u8{ "<unk>", "<|en|>", "▁", "▁Ha", "llo", "<0xE3>", "<0x81>", "<0x82>", "<0xFF>" };
    const kinds = [_]Kind{ .special, .special, .normal, .normal, .normal, .byte, .byte, .byte, .byte };
    var table = try fromList(gpa, &words, &kinds, "▁", .{});
    defer table.deinit();
    try std.testing.expectEqual(@as(?u8, 0xE3), table.byteOf(5));
    try std.testing.expectEqual(@as(?u8, null), table.byteOf(4));
    var buffer: [64]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    // あ is E3 81 82; a special between its bytes does not break the run.
    try table.decode(&.{ 1, 3, 4, 5, 6, 1, 7, 3 }, &out);
    try std.testing.expectEqualStrings("Hallo\u{3042} Ha", out.buffered());
    out = .fixed(&buffer);
    try table.decode(&.{ 5, 6, 3, 8, 5 }, &out);
    try std.testing.expectEqualStrings("\u{FFFD}\u{FFFD} Ha\u{FFFD}\u{FFFD}", out.buffered());
    const bad = [_][]const u8{ "<0xZZ>", "a" };
    try std.testing.expectError(error.InvalidToken, fromList(gpa, &bad, &.{ .byte, .normal }, "▁", .{}));
    try std.testing.expectError(error.InvalidToken, fromList(gpa, &bad, &.{.byte}, "▁", .{}));
    try std.testing.expectError(error.InvalidToken, fromList(gpa, &.{ "", "a" }, &.{ .normal, .normal }, "▁", .{}));
    try std.testing.expectError(error.LimitExceeded, fromList(gpa, &words, &kinds, "▁", .{ .tokens = 4 }));
    try std.testing.expectError(error.LimitExceeded, fromList(gpa, &words, &kinds, "▁", .{ .text_bytes = 4 }));
}
