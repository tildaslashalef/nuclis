//! Gate-name patterns: `*` matches any run of bytes and `?` any one byte, as
//! in a shell. Used by `--gate PATTERN`.
const std = @import("std");

/// True when `name` matches `pattern` in full.
pub fn matches(pattern: []const u8, name: []const u8) bool {
    // Iterative with one backtrack point: linear in practice, never recursive,
    // so a hostile pattern cannot exhaust the stack.
    var p: usize = 0;
    var n: usize = 0;
    var star: ?usize = null;
    var resume_at: usize = 0;
    while (n < name.len) {
        if (p < pattern.len and (pattern[p] == '?' or pattern[p] == name[n])) {
            p += 1;
            n += 1;
        } else if (p < pattern.len and pattern[p] == '*') {
            star = p;
            p += 1;
            resume_at = n;
        } else if (star) |s| {
            p = s + 1;
            resume_at += 1;
            n = resume_at;
        } else {
            return false;
        }
    }
    while (p < pattern.len and pattern[p] == '*') p += 1;
    return p == pattern.len;
}

/// True when any of `patterns` matches `name`.
pub fn matchesAny(patterns: []const []const u8, name: []const u8) bool {
    for (patterns) |pattern| {
        if (matches(pattern, name)) return true;
    }
    return false;
}

const expect = std.testing.expect;

test "star matches any run, question mark one byte" {
    try expect(matches("gemma4-*", "gemma4-trace-metal-f16"));
    try expect(matches("*-metal", "laya-metal"));
    try expect(matches("laya-?etal", "laya-metal"));
    try expect(matches("laya-metal", "laya-metal"));
    try expect(matches("*", ""));
    try expect(matches("*", "anything"));
    try expect(matches("a*b*c", "aXXbYYc"));
    try expect(matches("a*b*c", "abc"));
    try expect(matches("**x", "x"));
    try expect(matches("", ""));
}

test "a pattern must cover the whole name" {
    try expect(!matches("gemma4-*", "qwen4-trace"));
    try expect(!matches("laya", "laya-metal"));
    try expect(!matches("laya-metal", "laya"));
    try expect(!matches("?", ""));
    try expect(!matches("a*b*c", "aXXbYY"));
    try expect(!matches("", "a"));
}

test "any of several patterns" {
    try expect(matchesAny(&.{ "x-*", "gemma4-*" }, "gemma4-trace"));
    try expect(!matchesAny(&.{ "x-*", "y-*" }, "gemma4-trace"));
    try expect(!matchesAny(&.{}, "gemma4-trace"));
}
