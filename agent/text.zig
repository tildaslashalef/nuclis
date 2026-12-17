//! The agent's own text helpers: thousands grouping for the counts its
//! results and notices state, control-byte stripping for model text bound
//! for a pipe, and a one-row cut for a call's argument.
//!
//! The agent never imports `term`, so these stand alone. `fit` measures in
//! code points with a small wide-character table, not grapheme clusters: it
//! bounds a description, and the terminal surface does the exact layout.
const std = @import("std");

/// A count of anything with thousands separators: `65,536`.
pub const Grouped = struct {
    n: u64,

    pub fn format(g: Grouped, w: *std.Io.Writer) std.Io.Writer.Error!void {
        var digits: [20]u8 = undefined;
        const s = std.fmt.bufPrint(&digits, "{d}", .{g.n}) catch unreachable;
        for (s, 0..) |c, i| {
            if (i > 0 and (s.len - i) % 3 == 0) try w.writeByte(',');
            try w.writeByte(c);
        }
    }
};

pub fn grouped(n: anytype) Grouped {
    return .{ .n = @intCast(n) };
}

/// `s` repeated `n` times as a comptime string, sentinel-terminated like a
/// literal. Zig has no repetition operator, and `@splat` repeats one byte.
pub inline fn repeat(comptime s: []const u8, comptime n: usize) *const [s.len * n:0]u8 {
    comptime {
        var out: [s.len * n:0]u8 = undefined;
        for (0..n) |i| @memcpy(out[i * s.len ..][0..s.len], s);
        const final = out;
        return &final;
    }
}

/// Writes `text` without control characters: C0 but newline, DEL, and the
/// C1 controls (`U+0080`–`U+009F`, which a terminal may read as CSI or ST).
pub fn safe(out: *std.Io.Writer, text: []const u8) !void {
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const b = text[i];
        if (isC1(text[i..])) {
            i += 1;
        } else if ((b >= 32 and b != 127) or b == '\n') try out.writeByte(b);
    }
}

fn isC1(text: []const u8) bool {
    return text.len >= 2 and text[0] == 0xc2 and text[1] >= 0x80 and text[1] <= 0x9f;
}

/// The longest prefix of `text` that fits in `columns` cells, cut on a code
/// point boundary; a slice of `text`. A character wider than the row is kept
/// when nothing visible precedes it, so a non-empty text never fits to
/// nothing. Bytes that are not UTF-8 count one cell each.
pub fn fit(text: []const u8, columns: usize) []const u8 {
    var used: usize = 0;
    var offset: usize = 0;
    while (offset < text.len) {
        const len: usize = std.unicode.utf8ByteSequenceLength(text[offset]) catch 1;
        const whole = offset + len <= text.len;
        const end = if (whole) offset + len else offset + 1;
        const cells: usize = if (!whole or len == 1) 1 else if (std.unicode.utf8Decode(text[offset..end])) |cp| cellsOf(cp) else |_| 1;
        if (used + cells > columns and used > 0) break;
        used += cells;
        offset = end;
    }
    return text[0..offset];
}

/// Terminal cells of one code point: none for a combining mark, a joiner or a
/// variation selector, two for East Asian wide and emoji ranges, else one.
fn cellsOf(cp: u21) usize {
    return switch (cp) {
        0x0300...0x036f, 0x200b...0x200f, 0x20d0...0x20ff, 0xfe00...0xfe0f, 0xe0100...0xe01ef => 0,
        0x1100...0x115f,
        0x2e80...0x303e,
        0x3041...0x33ff,
        0x3400...0x4dbf,
        0x4e00...0x9fff,
        0xa000...0xa4cf,
        0xac00...0xd7a3,
        0xf900...0xfaff,
        0xfe30...0xfe4f,
        0xff00...0xff60,
        0xffe0...0xffe6,
        0x1f300...0x1f64f,
        0x1f900...0x1f9ff,
        0x20000...0x3fffd,
        => 2,
        else => 1,
    };
}

const testing = std.testing;

test grouped {
    var buffer: [32]u8 = undefined;
    try testing.expectEqualStrings("0", try std.fmt.bufPrint(&buffer, "{f}", .{grouped(0)}));
    try testing.expectEqualStrings("999", try std.fmt.bufPrint(&buffer, "{f}", .{grouped(999)}));
    try testing.expectEqualStrings("65,536", try std.fmt.bufPrint(&buffer, "{f}", .{grouped(65536)}));
    try testing.expectEqualStrings("1,000,000", try std.fmt.bufPrint(&buffer, "{f}", .{grouped(1_000_000)}));
}

test repeat {
    try testing.expectEqualStrings("", repeat("ab", 0));
    try testing.expectEqualStrings("ababab", repeat("ab", 3));
    try testing.expectEqual(0, repeat("x", 4)[4]);
}

test "safe drops C0, DEL and C1 controls and keeps newlines" {
    var buffer: [64]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);
    try safe(&writer, "a\x07b\x7f\n\u{9b}31mc\u{a0}d\t");
    try testing.expectEqualStrings("ab\n31mc\u{a0}d", writer.buffered());
}

test "fit cuts on a code point and counts wide characters as two cells" {
    try testing.expectEqualStrings("abc", fit("abcdef", 3));
    try testing.expectEqualStrings("abcdef", fit("abcdef", 72));
    try testing.expectEqualStrings("", fit("", 3));
    try testing.expectEqualStrings("中文", fit("中文字", 5));
    try testing.expectEqualStrings("e\u{301}x", fit("e\u{301}xy", 2));
    // A first character wider than the row is kept rather than dropped.
    try testing.expectEqualStrings("中", fit("中a", 1));
    // Bytes that are not UTF-8 are one cell each and never read past the end.
    try testing.expectEqualStrings("\xff\xfe", fit("\xff\xfe\xfd", 2));
    try testing.expectEqualStrings("a\xe4", fit("a\xe4", 5));
}
