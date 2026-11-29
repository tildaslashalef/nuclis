//! A look inside a tool call the model is still writing, for the live row:
//! its tool name, the string arguments decoded so far, and which of them is
//! still open. The body is a prefix of the profile's native syntax, so
//! nothing here validates it; the profile parses the finished call. Two
//! shapes are read: a JSON object (`{"name":…,"args":{…}}` and the flat
//! `{"name":…,"arguments":{…}}`), and the `<function=NAME><parameter=KEY>`
//! form. Anything else peeks as nothing, and the row falls back to the size.
const std = @import("std");

const Allocator = std.mem.Allocator;

/// The most bytes one argument value keeps: the tail of a long `content` is
/// what the row shows, so a value past this keeps its last bytes.
pub const max_value_bytes = 16 * 1024;

pub const Field = struct {
    key: []const u8,
    /// Decoded, possibly the tail of the value (`clipped`).
    value: []const u8,
    /// The value's newlines, counted over all of it.
    lines: usize = 0,
    clipped: bool = false,
};

/// What the body says so far. Slices are owned by the arena given to `peek`.
pub const Peek = struct {
    name: []const u8 = "",
    fields: []const Field = &.{},
    /// The field whose value is still being written, if one is.
    open: ?usize = null,

    pub fn get(self: Peek, key: []const u8) ?Field {
        for (self.fields) |f| if (std.mem.eql(u8, f.key, key)) return f;
        return null;
    }
};

/// Reads `body` as far as it goes. `arena` owns everything returned.
pub fn peek(arena: Allocator, body: []const u8) Allocator.Error!Peek {
    const text = std.mem.trimStart(u8, body, " \t\r\n");
    if (text.len > 0 and text[0] == '{') return json(arena, text);
    if (std.mem.indexOf(u8, text, "<function=")) |at| return tagged(arena, text[at..]);
    return .{};
}

const Builder = struct {
    arena: Allocator,
    fields: std.ArrayList(Field) = .empty,
    value: std.ArrayList(u8) = .empty,
    lines: usize = 0,
    clipped: bool = false,

    fn byte(self: *Builder, b: u8) !void {
        if (b == '\n') self.lines += 1;
        if (self.value.items.len >= max_value_bytes) {
            // Keep the tail: drop the first half, at a line when one is near.
            const half = self.value.items.len / 2;
            const cut = if (std.mem.indexOfScalarPos(u8, self.value.items, half, '\n')) |nl| nl + 1 else half;
            const rest = self.value.items.len - cut;
            std.mem.copyForwards(u8, self.value.items[0..rest], self.value.items[cut..]);
            self.value.shrinkRetainingCapacity(rest);
            self.clipped = true;
        }
        try self.value.append(self.arena, b);
    }

    fn bytes(self: *Builder, s: []const u8) !void {
        for (s) |b| try self.byte(b);
    }

    fn finish(self: *Builder, key: []const u8) !void {
        try self.fields.append(self.arena, .{ .key = key, .value = try self.arena.dupe(u8, self.value.items), .lines = self.lines, .clipped = self.clipped });
        self.value.clearRetainingCapacity();
        self.lines = 0;
        self.clipped = false;
    }
};

/// A JSON prefix: string values at depth 1 and under an `args` or
/// `arguments` object at depth 2. `name` at depth 1 is the tool.
fn json(arena: Allocator, text: []const u8) Allocator.Error!Peek {
    var b: Builder = .{ .arena = arena };
    var out: Peek = .{};
    // The keys of the open objects, innermost last; depth is its length.
    var keys: [8][]const u8 = @splat("");
    var depth: usize = 0;
    var arrays: usize = 0;
    var key: []const u8 = "";
    var expect_key = false;
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        switch (c) {
            '{' => {
                if (arrays == 0 and depth < keys.len) keys[depth] = key;
                depth += 1;
                expect_key = true;
                i += 1;
            },
            '}' => {
                depth -|= 1;
                expect_key = false;
                i += 1;
            },
            '[' => {
                arrays += 1;
                i += 1;
            },
            ']' => {
                arrays -|= 1;
                i += 1;
            },
            ',' => {
                expect_key = arrays == 0;
                i += 1;
            },
            ':' => {
                expect_key = false;
                i += 1;
            },
            '"' => {
                i += 1;
                var closed = false;
                while (i < text.len) {
                    const s = text[i];
                    if (s == '"') {
                        closed = true;
                        i += 1;
                        break;
                    }
                    if (s == '\\') {
                        if (i + 1 >= text.len) break;
                        const e = text[i + 1];
                        switch (e) {
                            'n' => try b.byte('\n'),
                            't' => try b.byte('\t'),
                            'r' => {},
                            'b', 'f' => {},
                            'u' => {
                                if (i + 6 > text.len) break;
                                const code = std.fmt.parseInt(u21, text[i + 2 .. i + 6], 16) catch '?';
                                var buf: [4]u8 = undefined;
                                const n = std.unicode.utf8Encode(code, &buf) catch 0;
                                try b.bytes(buf[0..n]);
                                i += 6;
                                continue;
                            },
                            else => try b.byte(e),
                        }
                        i += 2;
                        continue;
                    }
                    try b.byte(s);
                    i += 1;
                }
                if (expect_key and arrays == 0) {
                    key = try arena.dupe(u8, b.value.items);
                    b.value.clearRetainingCapacity();
                    b.lines = 0;
                    b.clipped = false;
                    expect_key = false;
                    if (!closed) break;
                    continue;
                }
                const wanted = arrays == 0 and (depth == 1 or (depth == 2 and (std.mem.eql(u8, keys[1], "args") or std.mem.eql(u8, keys[1], "arguments"))));
                if (wanted and depth == 1 and std.mem.eql(u8, key, "name")) {
                    if (closed) out.name = try arena.dupe(u8, b.value.items);
                    b.value.clearRetainingCapacity();
                    b.lines = 0;
                } else if (wanted) {
                    try b.finish(key);
                    if (!closed) out.open = b.fields.items.len - 1;
                } else {
                    b.value.clearRetainingCapacity();
                    b.lines = 0;
                    b.clipped = false;
                }
                if (!closed) break;
            },
            else => i += 1,
        }
    }
    out.fields = b.fields.items;
    return out;
}

/// `<function=NAME>` then `<parameter=KEY>VALUE</parameter>` pairs, the
/// last one possibly open. Values are literal; one leading and trailing
/// newline (the template's own) is not part of them.
fn tagged(arena: Allocator, text: []const u8) Allocator.Error!Peek {
    var out: Peek = .{};
    const name_start = "<function=".len;
    const name_end = std.mem.indexOfScalarPos(u8, text, name_start, '>') orelse return out;
    out.name = try arena.dupe(u8, text[name_start..name_end]);
    var b: Builder = .{ .arena = arena };
    var i = name_end + 1;
    while (std.mem.indexOfPos(u8, text, i, "<parameter=")) |at| {
        const key_start = at + "<parameter=".len;
        const key_end = std.mem.indexOfScalarPos(u8, text, key_start, '>') orelse break;
        const key = try arena.dupe(u8, text[key_start..key_end]);
        var value_start = key_end + 1;
        if (value_start < text.len and text[value_start] == '\n') value_start += 1;
        if (std.mem.indexOfPos(u8, text, value_start, "</parameter>")) |close| {
            var value = text[value_start..close];
            if (value.len > 0 and value[value.len - 1] == '\n') value = value[0 .. value.len - 1];
            try b.bytes(value);
            try b.finish(key);
            i = close + "</parameter>".len;
        } else {
            try b.bytes(text[value_start..]);
            try b.finish(key);
            out.open = b.fields.items.len - 1;
            break;
        }
    }
    out.fields = b.fields.items;
    return out;
}

/// The last `n` lines of `value`, an empty last line (a value ending in a
/// newline) left out. Borrows `value`.
pub fn tailLines(value: []const u8, n: usize) []const u8 {
    var end = value.len;
    if (end > 0 and value[end - 1] == '\n') end -= 1;
    var start = end;
    var seen: usize = 0;
    while (start > 0) {
        if (value[start - 1] == '\n') {
            seen += 1;
            if (seen == n) break;
        }
        start -= 1;
    }
    return value[start..end];
}

const testing = std.testing;

test "an Inkling call body peeks its name, a closed argument, and the open one" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try peek(a, "{\"name\":\"write_file\",\"args\":{\"content\":\"line one\\nline \\\"two\\\"\\n\\u00e9 three");
    try testing.expectEqualStrings("write_file", p.name);
    try testing.expectEqual(@as(?usize, 0), p.open);
    const content = p.get("content").?;
    try testing.expectEqualStrings("line one\nline \"two\"\né three", content.value);
    try testing.expectEqual(@as(usize, 2), content.lines);
    try testing.expectEqualStrings("line \"two\"\né three", tailLines(content.value, 2));

    const done = try peek(a, "{\"name\":\"bash\",\"args\":{\"command\":\"ls -la\",\"timeout\":5}}");
    try testing.expectEqualStrings("ls -la", done.get("command").?.value);
    try testing.expectEqual(@as(?usize, null), done.open);
}

test "a key still being written, nested values, and a cut escape peek safely" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const half_key = try peek(a, "{\"name\":\"edit_file\",\"args\":{\"new_str");
    try testing.expectEqualStrings("edit_file", half_key.name);
    try testing.expectEqual(@as(usize, 0), half_key.fields.len);
    const nested = try peek(a, "{\"name\":\"f\",\"args\":{\"o\":{\"deep\":\"no\"},\"list\":[\"x\",\"y\"],\"path\":\"a.txt\"}}");
    try testing.expectEqual(@as(usize, 1), nested.fields.len);
    try testing.expectEqualStrings("a.txt", nested.get("path").?.value);
    const cut = try peek(a, "{\"name\":\"bash\",\"args\":{\"command\":\"echo \\");
    try testing.expectEqualStrings("echo ", cut.get("command").?.value);
    try testing.expectEqual(@as(usize, 0), (try peek(a, "not a call")).fields.len);
}

test "the tagged form peeks its function and parameters" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const p = try peek(a, "<function=write_file>\n<parameter=path>\nsrc/a.py\n</parameter>\n<parameter=content>\nimport os\nprint(1)");
    try testing.expectEqualStrings("write_file", p.name);
    try testing.expectEqualStrings("src/a.py", p.get("path").?.value);
    try testing.expectEqualStrings("import os\nprint(1)", p.get("content").?.value);
    try testing.expectEqual(@as(?usize, 1), p.open);
}

test "a long value keeps its tail and its full line count" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(a, "{\"name\":\"write_file\",\"args\":{\"content\":\"");
    for (0..3000) |i| try body.print(a, "line {d}\\n", .{i});
    try body.appendSlice(a, "last");
    const p = try peek(a, body.items);
    const content = p.get("content").?;
    try testing.expect(content.clipped and content.value.len <= max_value_bytes);
    try testing.expectEqual(@as(usize, 3000), content.lines);
    try testing.expectEqualStrings("line 2999\nlast", tailLines(content.value, 2));
}
