//! `glob` — workspace-relative file paths matching one pattern.
//!
//! Supports `*` (any run within a segment), `?` (one character), `[...]`
//! classes, and `**` (zero or more path segments). Hidden entries, `.gitignore`
//! rules (`ignore.zig`), and generated trees (`node_modules`, `target`, …) are
//! skipped unless the pattern names them. At most `max_results` paths, sorted,
//! with no symlink following — the host constants keep a deep tree from
//! consuming the turn. A symlink the pattern could reach is counted and named
//! in the note, so an empty list is not read as "nothing there".
const std = @import("std");
const root = @import("root.zig");
const ignore = @import("ignore.zig");

pub const tool: root.Tool = .{
    .name = "glob",
    .description = "List workspace-relative file paths matching one glob pattern (`*`, `?`, `[...]`, `**`). Hidden entries are excluded unless the pattern names them.",
    .parameters = "{\"type\":\"object\",\"properties\":{\"pattern\":{\"type\":\"string\",\"description\":\"A glob relative to the workspace, such as src/**/*.ts.\"}},\"required\":[\"pattern\"]}",
    .label = "Listing",
    .display = "Glob",
    .subject = "pattern",
    .run = run,
};

const max_results: usize = 200;
/// Paths collected before sorting: the shown 200 are the first sorted ones
/// of these, and a walk that reaches this many stops.
const max_collected: usize = 10_000;
/// Generated trees skipped unless named explicitly in the pattern (matches `grep.zig`).
const skip_dirs = [_][]const u8{ "node_modules", "target", "zig-out", "vendor", "dist", "__pycache__" };

const Args = struct { pattern: []const u8 };

fn run(workspace: root.Workspace, alloc: std.mem.Allocator, arguments: []const u8) std.mem.Allocator.Error!root.Result {
    const parsed = std.json.parseFromSlice(Args, alloc, arguments, .{ .ignore_unknown_fields = true }) catch {
        return root.fail(alloc, "glob: arguments must be a JSON object with a \"pattern\" string", .{});
    };
    defer parsed.deinit();
    const pattern = parsed.value.pattern;
    if (pattern.len == 0) return root.fail(alloc, "glob: pattern is empty", .{});

    var found: std.ArrayList([]u8) = .empty;
    defer {
        for (found.items) |path| alloc.free(path);
        found.deinit(alloc);
    }
    var walker: Walker = .{
        .alloc = alloc,
        .io = workspace.io,
        .pattern = pattern,
        .found = &found,
        .allow_hidden = namesHidden(pattern),
        .rules = .{ .alloc = alloc },
    };
    defer walker.rules.deinit();
    try walker.walk(workspace.dir, "", false);
    std.mem.sort([]u8, found.items, {}, lessThan);

    const shown = found.items[0..@min(found.items.len, max_results)];
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    for (shown, 0..) |path, i| {
        if (i != 0) try out.append(alloc, '\n');
        try out.appendSlice(alloc, path);
    }
    const truncated = found.items.len > max_results;
    const summary = try summarize(alloc, found.items.len, walker.capped, walker.unreadable, walker.symlinks);
    errdefer alloc.free(summary);
    // The model reads the summary only when the list alone would mislead it.
    if (truncated or walker.unreadable > 0 or walker.symlinks > 0) try out.print(alloc, "{s}[{s}]", .{ if (out.items.len > 0) "\n" else "", summary });
    return .{ .text = try out.toOwnedSlice(alloc), .truncated = truncated or walker.capped, .summary = summary };
}

/// The detail row: how many paths, whether the bound cut the list, the
/// directories that could not be read, and the symlinks left unfollowed.
fn summarize(alloc: std.mem.Allocator, count: usize, capped: bool, unreadable: usize, symlinks: usize) std.mem.Allocator.Error![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    switch (count) {
        0 => try out.appendSlice(alloc, "no files"),
        1 => try out.appendSlice(alloc, "1 file"),
        else => try out.print(alloc, "{s}{d} files", .{ if (capped) "over " else "", count }),
    }
    if (count > max_results) try out.print(alloc, " · first {d} shown; narrow the pattern", .{max_results});
    if (unreadable > 0) try out.print(alloc, " · {d} director{s} could not be read", .{ unreadable, if (unreadable == 1) "y" else "ies" });
    if (symlinks > 0) try out.print(alloc, " · {d} symlink{s} skipped", .{ symlinks, if (symlinks == 1) "" else "s" });
    return out.toOwnedSlice(alloc);
}

fn lessThan(_: void, a: []u8, b: []u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Whether the pattern asks for hidden entries: a leading `.` or a `/.`
/// segment start.
fn namesHidden(pattern: []const u8) bool {
    return std.mem.startsWith(u8, pattern, ".") or std.mem.indexOf(u8, pattern, "/.") != null;
}

/// Whether `pattern` contains a literal directory segment (before the final
/// `/`) equal to `name`.
fn namesDirSegment(pattern: []const u8, name: []const u8) bool {
    const last_slash = std.mem.lastIndexOfScalar(u8, pattern, '/') orelse return false;
    var segs = std.mem.splitScalar(u8, pattern[0..last_slash], '/');
    while (segs.next()) |seg| if (std.mem.eql(u8, seg, name)) return true;
    return false;
}

fn skipped(name: []const u8) bool {
    for (skip_dirs) |dir| if (std.mem.eql(u8, name, dir)) return true;
    return false;
}

const Walker = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    pattern: []const u8,
    found: *std.ArrayList([]u8),
    allow_hidden: bool,
    rules: ignore.Rules,
    collect_limit: usize = max_collected,
    /// The walk stopped at `collect_limit`.
    capped: bool = false,
    unreadable: usize = 0,
    /// Symlinks the pattern could reach, as a file or as a directory to walk.
    symlinks: usize = 0,

    fn walk(self: *Walker, dir: std.Io.Dir, prefix: []const u8, in_explicit: bool) std.mem.Allocator.Error!void {
        const pushed = try self.rules.push(self.io, dir, prefix);
        defer if (pushed) self.rules.pop();
        var iterable = dir.openDir(self.io, if (prefix.len == 0) "." else prefix, .{ .iterate = true }) catch {
            self.unreadable += 1;
            return;
        };
        defer iterable.close(self.io);
        var it = iterable.iterate();
        while (true) {
            const entry = (it.next(self.io) catch {
                self.unreadable += 1;
                return;
            }) orelse return;
            if (self.found.items.len >= self.collect_limit) {
                self.capped = true;
                return;
            }
            if (entry.name.len == 0) continue;
            if (entry.name[0] == '.' and !self.allow_hidden) continue;
            const path = try std.fs.path.join(self.alloc, &.{ prefix, entry.name });
            defer self.alloc.free(path);
            switch (entry.kind) {
                .directory => {
                    if (!couldDescend(self.pattern, 0, path, 0)) continue;
                    const explicit = in_explicit or namesDirSegment(self.pattern, entry.name);
                    if (!explicit and (skipped(entry.name) or self.rules.ignored(path, true))) continue;
                    try self.walk(dir, path, explicit);
                },
                .file => {
                    const explicit = in_explicit or std.mem.eql(u8, self.pattern, path);
                    if (!explicit and self.rules.ignored(path, false)) continue;
                    if (matchPattern(self.pattern, path)) {
                        const owned = try self.alloc.dupe(u8, path);
                        errdefer self.alloc.free(owned);
                        try self.found.append(self.alloc, owned);
                    }
                },
                .sym_link => if (matchPattern(self.pattern, path) or couldDescend(self.pattern, 0, path, 0)) {
                    self.symlinks += 1;
                },
                else => {},
            }
        }
    }
};

// ----- pattern matching -----

/// Whether a workspace-relative `path` matches `pattern` (the `glob` syntax:
/// `*` and `?` within a segment, `[...]`, `**` across segments).
pub fn matchPattern(pattern: []const u8, path: []const u8) bool {
    return matchFrom(pattern, 0, path, 0);
}

/// Whether some path under the directory `path` (`path/...`) could match
/// `pattern`: every segment of `path` matches and pattern is left over.
fn couldDescend(pattern: []const u8, pi: usize, path: []const u8, si: usize) bool {
    if (si >= path.len) return pi < pattern.len;
    if (pi >= pattern.len) return false;
    const pe = segmentEnd(pattern, pi);
    if (std.mem.eql(u8, pattern[pi..pe], "**")) return true;
    const se = segmentEnd(path, si);
    if (!matchSegment(pattern[pi..pe], path[si..se])) return false;
    return couldDescend(pattern, afterSegment(pattern, pe), path, afterSegment(path, se));
}

fn segmentEnd(text: []const u8, start: usize) usize {
    return std.mem.indexOfScalarPos(u8, text, start, '/') orelse text.len;
}

fn afterSegment(text: []const u8, end: usize) usize {
    return if (end < text.len) end + 1 else end;
}

fn matchFrom(pattern: []const u8, pi: usize, path: []const u8, si: usize) bool {
    if (pi >= pattern.len) return si >= path.len;
    const pe = segmentEnd(pattern, pi);
    if (std.mem.eql(u8, pattern[pi..pe], "**")) {
        const next = afterSegment(pattern, pe);
        var k = si;
        while (true) {
            if (matchFrom(pattern, next, path, k)) return true;
            if (k >= path.len) return false;
            k = afterSegment(path, segmentEnd(path, k));
        }
    }
    if (si >= path.len) return false;
    const se = segmentEnd(path, si);
    if (!matchSegment(pattern[pi..pe], path[si..se])) return false;
    return matchFrom(pattern, afterSegment(pattern, pe), path, afterSegment(path, se));
}

/// One path segment: `*`, `?`, and `[...]` within it.
fn matchSegment(pattern: []const u8, name: []const u8) bool {
    var pi: usize = 0;
    var ni: usize = 0;
    var star: ?usize = null;
    var star_name: usize = 0;
    while (ni < name.len) {
        if (pi < pattern.len and pattern[pi] == '*') {
            star = pi;
            star_name = ni;
            pi += 1;
            continue;
        }
        if (pi < pattern.len and matchOne(pattern, &pi, name[ni])) {
            ni += 1;
            continue;
        }
        if (star) |at| {
            pi = at + 1;
            star_name += 1;
            ni = star_name;
            continue;
        }
        return false;
    }
    while (pi < pattern.len and pattern[pi] == '*') pi += 1;
    return pi == pattern.len;
}

/// Whether `pattern[pi]` matches `ch`, advancing `pi` past one pattern unit.
fn matchOne(pattern: []const u8, pi: *usize, ch: u8) bool {
    const c = pattern[pi.*];
    if (c == '?') {
        pi.* += 1;
        return true;
    }
    if (c != '[') {
        pi.* += 1;
        return c == ch;
    }
    const close = std.mem.indexOfScalarPos(u8, pattern, pi.* + 1, ']') orelse {
        pi.* += 1;
        return c == ch;
    };
    var i = pi.* + 1;
    var negate = false;
    if (i < close and (pattern[i] == '!' or pattern[i] == '^')) {
        negate = true;
        i += 1;
    }
    var matched = false;
    while (i < close) {
        if (i + 2 < close and pattern[i + 1] == '-') {
            if (ch >= pattern[i] and ch <= pattern[i + 2]) matched = true;
            i += 3;
        } else {
            if (ch == pattern[i]) matched = true;
            i += 1;
        }
    }
    pi.* = close + 1;
    return matched != negate;
}

// ----- tests -----

const testing = std.testing;

test "segment matching covers stars, questions, and classes" {
    try testing.expect(matchPattern("*.zig", "main.zig"));
    try testing.expect(!matchPattern("*.zig", "src/main.zig"));
    try testing.expect(matchPattern("src/*.zig", "src/main.zig"));
    try testing.expect(matchPattern("src/**/*.zig", "src/a/b/main.zig"));
    try testing.expect(matchPattern("src/**/*.zig", "src/main.zig"));
    try testing.expect(matchPattern("a?c", "abc"));
    try testing.expect(!matchPattern("a?c", "ac"));
    try testing.expect(matchPattern("[a-c]x", "bx"));
    try testing.expect(!matchPattern("[!a-c]x", "bx"));
}

test "glob lists matching files, sorted and bounded" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root_path);
    const ws: root.Workspace = .{ .io = testing.io, .dir = tmp.dir, .root = root_path };
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "b.zig", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "a.zig", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".hidden.zig", .data = "" });
    try tmp.dir.createDir(testing.io, "sub", .default_dir);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "sub/c.zig", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "sub/notes.txt", .data = "" });

    var result = try run(ws, testing.allocator, "{\"pattern\":\"**/*.zig\"}");
    defer result.deinit(testing.allocator);
    try testing.expectEqualStrings("a.zig\nb.zig\nsub/c.zig", result.text);
    try testing.expect(!result.truncated);

    var hidden = try run(ws, testing.allocator, "{\"pattern\":\".*.zig\"}");
    defer hidden.deinit(testing.allocator);
    try testing.expectEqualStrings(".hidden.zig", hidden.text);

    var bad = try run(ws, testing.allocator, "{}");
    defer bad.deinit(testing.allocator);
    try testing.expect(bad.is_error);
}

test "glob shows the first 200 sorted, and says when more matched" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root_path);
    const ws: root.Workspace = .{ .io = testing.io, .dir = tmp.dir, .root = root_path };
    var name: [16]u8 = undefined;
    // Exactly the bound is not truncated.
    for (0..max_results) |i| try tmp.dir.writeFile(testing.io, .{ .sub_path = try std.fmt.bufPrint(&name, "f{d:0>4}.txt", .{i}), .data = "" });
    var exact = try run(ws, testing.allocator, "{\"pattern\":\"*.txt\"}");
    defer exact.deinit(testing.allocator);
    try testing.expect(!exact.truncated);
    try testing.expectEqual(@as(usize, max_results), std.mem.count(u8, exact.text, "\n") + 1);
    // One more: the first 200 in sorted order, marked.
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "a.txt", .data = "" });
    var over = try run(ws, testing.allocator, "{\"pattern\":\"*.txt\"}");
    defer over.deinit(testing.allocator);
    try testing.expect(over.truncated);
    try testing.expect(std.mem.startsWith(u8, over.text, "a.txt\nf0000.txt\n"));
    try testing.expect(std.mem.indexOf(u8, over.text, "f0199.txt") == null);
    try testing.expect(std.mem.endsWith(u8, over.text, "[201 files · first 200 shown; narrow the pattern]"));
}

test "glob counts the symlinks the pattern could reach, and does not follow them" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root_path);
    const ws: root.Workspace = .{ .io = testing.io, .dir = tmp.dir, .root = root_path };
    try tmp.dir.createDir(testing.io, "real", .default_dir);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "real/hosts", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "notes.md", .data = "" });
    try tmp.dir.createDir(testing.io, "links", .default_dir);
    try tmp.dir.symLink(testing.io, "../real", "links/etc", .{ .is_directory = true });
    try tmp.dir.symLink(testing.io, "notes.md", "alias.md", .{});

    // `**` reaches both links; the linked directory's file is not listed.
    var all = try run(ws, testing.allocator, "{\"pattern\":\"**\"}");
    defer all.deinit(testing.allocator);
    try testing.expectEqualStrings("notes.md\nreal/hosts\n[2 files · 2 symlinks skipped]", all.text);
    try testing.expect(!all.truncated);

    // A pattern into the linked directory: no files, and the reason.
    var into = try run(ws, testing.allocator, "{\"pattern\":\"links/etc/*\"}");
    defer into.deinit(testing.allocator);
    try testing.expectEqualStrings("[no files · 1 symlink skipped]", into.text);

    // A pattern neither link could satisfy says nothing about them.
    var real = try run(ws, testing.allocator, "{\"pattern\":\"real/*\"}");
    defer real.deinit(testing.allocator);
    try testing.expectEqualStrings("real/hosts", real.text);
}

test "glob skips .gitignore matches and generated trees unless named explicitly" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_path = try tmp.dir.realPathFileAlloc(testing.io, ".", testing.allocator);
    defer testing.allocator.free(root_path);
    const ws: root.Workspace = .{ .io = testing.io, .dir = tmp.dir, .root = root_path };
    try tmp.dir.writeFile(testing.io, .{ .sub_path = ".gitignore", .data = "*.log\nbuild/*\n" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "debug.log", .data = "" });
    try tmp.dir.createDirPath(testing.io, "build");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "build/package.json", .data = "" });
    try tmp.dir.createDirPath(testing.io, "node_modules/rootpkg");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "node_modules/rootpkg/package.json", .data = "" });
    try tmp.dir.createDirPath(testing.io, "web/node_modules/pkg");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "web/package.json", .data = "" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "web/node_modules/pkg/package.json", .data = "" });

    var pkgs = try run(ws, testing.allocator, "{\"pattern\":\"**/package.json\"}");
    defer pkgs.deinit(testing.allocator);
    try testing.expectEqualStrings("web/package.json", pkgs.text);

    var logs = try run(ws, testing.allocator, "{\"pattern\":\"*.log\"}");
    defer logs.deinit(testing.allocator);
    try testing.expectEqualStrings("", logs.text);

    // Explicitly naming a skipped or gitignored directory walks into it
    // without descending into unrelated subtrees of the same name.
    var explicit = try run(ws, testing.allocator, "{\"pattern\":\"web/node_modules/**/package.json\"}");
    defer explicit.deinit(testing.allocator);
    try testing.expectEqualStrings("web/node_modules/pkg/package.json", explicit.text);

    var ignored_dir = try run(ws, testing.allocator, "{\"pattern\":\"build/*.json\"}");
    defer ignored_dir.deinit(testing.allocator);
    try testing.expectEqualStrings("build/package.json", ignored_dir.text);
}
