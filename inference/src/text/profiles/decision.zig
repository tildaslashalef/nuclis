//! What a decision request carries whatever model answers it: the question
//! as the request defines it (`Question`, its `Kind`, validation
//! `Diagnostic`s), and Python's `json.dumps` text, which structured values
//! are rendered in since the model read that text in training. The model's
//! profile parses a question definition into a `Question` (families/laya/profile.zig).
const std = @import("std");

pub const Kind = enum(u2) {
    choice = 0,
    score = 1,
    noul = 2,

    pub fn name(self: Kind) []const u8 {
        return @tagName(self);
    }
};

/// A validation failure's reason, naming the question.
pub const Diagnostic = struct {
    buffer: [512]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buffer[0..self.len];
    }

    pub fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        self.len = if (std.fmt.bufPrint(&self.buffer, fmt, args)) |text| text.len else |_| self.buffer.len;
    }
};

pub const QuestionError = std.mem.Allocator.Error || error{InvalidQuestion};

/// One question, validated and rendered by the model's profile.
pub const Question = struct {
    kind: Kind,
    /// As the model reads it: non-string instructions are JSON.
    instructions: []const u8,
    /// Answer keys in the model's option order (Laya: choice keys, score
    /// `"0"`…, noul `"false"`, `"true"`).
    keys: []const []const u8,
    /// Option texts in the same order, as the profile renders them.
    texts: []const []const u8,
    /// A score question's criteria as given (the answer's `legend`); empty otherwise.
    legend: []const std.json.Value = &.{},
};

/// `json.dumps(value, ensure_ascii=False)`: separators `", "` and `": "`,
/// non-ASCII kept, floats in Python's `repr` form, keys in their order.
pub fn pythonJson(arena: std.mem.Allocator, value: std.json.Value) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    writePythonJson(&out.writer, value) catch return error.OutOfMemory;
    return out.written();
}

pub fn writePythonJson(w: *std.Io.Writer, value: std.json.Value) std.Io.Writer.Error!void {
    switch (value) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try writePythonFloat(w, f),
        .number_string => |s| try w.writeAll(s),
        .string => |s| try writePythonString(w, s),
        .array => |a| {
            try w.writeByte('[');
            for (a.items, 0..) |item, i| {
                if (i > 0) try w.writeAll(", ");
                try writePythonJson(w, item);
            }
            try w.writeByte(']');
        },
        .object => |o| {
            try w.writeByte('{');
            for (o.keys(), o.values(), 0..) |key, item, n| {
                if (n > 0) try w.writeAll(", ");
                try writePythonString(w, key);
                try w.writeAll(": ");
                try writePythonJson(w, item);
            }
            try w.writeByte('}');
        },
    }
}

fn writePythonString(w: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        0x08 => try w.writeAll("\\b"),
        0x0c => try w.writeAll("\\f"),
        0...0x07, 0x0b, 0x0e...0x1f => try w.print("\\u{x:0>4}", .{c}),
        else => try w.writeByte(c),
    };
    try w.writeByte('"');
}

/// Python's `repr(float)`: the shortest round-trip digits, positional for
/// decimal exponents −4…15 (always with a fraction), else `d.ddde±XX`.
pub fn writePythonFloat(w: *std.Io.Writer, x: f64) std.Io.Writer.Error!void {
    if (!std.math.isFinite(x)) return w.writeAll(if (std.math.isNan(x)) "NaN" else if (x > 0) "Infinity" else "-Infinity");
    var buffer: [64]u8 = undefined;
    const scientific = std.fmt.bufPrint(&buffer, "{e}", .{@abs(x)}) catch unreachable;
    const e_at = std.mem.indexOfScalar(u8, scientific, 'e').?;
    const exponent = std.fmt.parseInt(i32, scientific[e_at + 1 ..], 10) catch unreachable;
    var digits_buffer: [32]u8 = undefined;
    var n: usize = 0;
    for (scientific[0..e_at]) |c| if (c != '.') {
        digits_buffer[n] = c;
        n += 1;
    };
    const digits = digits_buffer[0..n];
    if (std.math.signbit(x)) try w.writeByte('-');
    if (exponent < -4 or exponent >= 16) {
        try w.writeByte(digits[0]);
        if (digits.len > 1) try w.print(".{s}", .{digits[1..]});
        return w.print("e{c}{d:0>2}", .{ @as(u8, if (exponent < 0) '-' else '+'), @abs(exponent) });
    }
    if (exponent < 0) {
        try w.writeAll("0.");
        for (0..@intCast(-exponent - 1)) |_| try w.writeByte('0');
        return w.writeAll(digits);
    }
    const whole: usize = @intCast(exponent + 1);
    if (whole >= digits.len) {
        try w.writeAll(digits);
        for (0..whole - digits.len) |_| try w.writeByte('0');
        return w.writeAll(".0");
    }
    try w.print("{s}.{s}", .{ digits[0..whole], digits[whole..] });
}

test "json.dumps text: spaced separators, keys in their order, non-ASCII kept" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const value = try std.json.parseFromSliceLeaky(std.json.Value, arena, "{\"b\":[1,2.5,\"ü\"],\"a\":{\"z\":null,\"y\":true}}", .{});
    try std.testing.expectEqualStrings("{\"b\": [1, 2.5, \"ü\"], \"a\": {\"z\": null, \"y\": true}}", try pythonJson(arena, value));
}
