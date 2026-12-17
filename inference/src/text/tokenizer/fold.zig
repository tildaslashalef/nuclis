//! Full Unicode case folding of one character (CaseFolding.txt, statuses C
//! and F): what Python's `str.casefold` gives, "ß" to "ss" and "ς" to "σ"
//! included. The table is generated (scripts/fixtures/tokenizer-fold.py).
const std = @import("std");
const table = @import("fold_table.zig");

/// Characters one character folds to, at most.
pub const max_length = 3;

/// The folding of `cp`, itself when it has none; borrows `buffer` or the table.
pub fn fold(cp: u21, buffer: *[1]u21) []const u21 {
    buffer[0] = cp;
    if (cp < 'A') return buffer;
    if (std.sort.binarySearch(table.Run, &table.runs, cp, inRun)) |i| {
        const first, _, const step, const offset = table.runs[i];
        if ((cp - first) % step == 0) {
            buffer[0] = @intCast(@as(i32, cp) + offset);
            return buffer;
        }
    }
    const i = std.sort.binarySearch(table.Several, &table.several, cp, isEntry) orelse return buffer;
    return table.several[i][1];
}

fn inRun(cp: u21, run: table.Run) std.math.Order {
    if (cp < run[0]) return .lt;
    return if (cp > run[1]) .gt else .eq;
}

fn isEntry(cp: u21, entry: table.Several) std.math.Order {
    return std.math.order(cp, entry[0]);
}

test "folds: ASCII, accents, Greek, Cyrillic, Vietnamese, and to several characters" {
    var buffer: [1]u21 = undefined;
    const pairs = [_][2][]const u8{
        .{ "A", "a" }, .{ "z", "z" },
        .{ "É", "é" },
        .{ "Ł", "ł" },
        .{ "ł", "ł" },
        .{ "Ω", "ω" },
        .{ "ς", "σ" },
        .{ "Ж", "ж" },
        .{ "Ổ", "ổ" },
        .{ "Đ", "đ" },
        .{ "Œ", "œ" },
        .{ "ß", "ss" },
        .{ "ẞ", "ss" },
        .{ "日", "日" },
        .{ "ع", "ع" },
    };
    for (pairs) |pair| {
        const folded = fold(try std.unicode.utf8Decode(pair[0]), &buffer);
        var text: [16]u8 = undefined;
        var n: usize = 0;
        for (folded) |cp| n += try std.unicode.utf8Encode(cp, text[n..]);
        try std.testing.expectEqualStrings(pair[1], text[0..n]);
    }
}

test "the table: runs and entries sorted and apart, folds within the bound and already folded" {
    var buffer: [1]u21 = undefined;
    for (table.runs, 0..) |run, i| {
        try std.testing.expect(run[0] <= run[1] and run[2] >= 1);
        if (i > 0) try std.testing.expect(table.runs[i - 1][1] < run[0]);
        const to: u21 = @intCast(@as(i32, run[0]) + run[3]);
        try std.testing.expectEqual(to, fold(to, &buffer)[0]);
    }
    for (table.several, 0..) |entry, i| {
        if (i > 0) try std.testing.expect(table.several[i - 1][0] < entry[0]);
        try std.testing.expect(entry[1].len <= max_length);
        try std.testing.expectEqualSlices(u21, entry[1], fold(entry[0], &buffer));
    }
}
