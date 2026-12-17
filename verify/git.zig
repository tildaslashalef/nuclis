//! What the runner asks git and the toolchain: the main checkout's root, the
//! files a change touches, the revision, and the compiler's version. Paths
//! are repository-relative; `cwd` null is the process's directory.
const std = @import("std");
const Allocator = std.mem.Allocator;

const max_output_bytes = 64 << 20;

pub const Error = Allocator.Error || std.process.RunError;

/// Standard output of `argv`, or null when it exits non-zero.
fn output(arena: Allocator, io: std.Io, cwd: ?[]const u8, argv: []const []const u8) Error!?[]const u8 {
    const result = try std.process.run(arena, io, .{
        .argv = argv,
        .cwd = if (cwd) |path| .{ .path = path } else .inherit,
        .stdout_limit = .limited(max_output_bytes),
        .stderr_limit = .limited(1 << 20),
    });
    return switch (result.term) {
        .exited => |code| if (code == 0) result.stdout else null,
        else => null,
    };
}

fn git(arena: Allocator, io: std.Io, cwd: ?[]const u8, args: []const []const u8) Error!?[]const u8 {
    return output(arena, io, cwd, try std.mem.concat(arena, []const u8, &.{ &.{"git"}, args }));
}

/// Appends each NUL-separated path of `text` to `list`.
pub fn splitPaths(arena: Allocator, list: *std.ArrayList([]const u8), text: []const u8) Allocator.Error!void {
    var it = std.mem.tokenizeScalar(u8, text, 0);
    while (it.next()) |path| try list.append(arena, path);
}

/// Sorts `items` and drops repeats.
pub fn sortUnique(items: *std.ArrayList([]const u8)) void {
    std.mem.sort([]const u8, items.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    var kept: usize = 0;
    for (items.items) |path| {
        if (kept > 0 and std.mem.eql(u8, items.items[kept - 1], path)) continue;
        items.items[kept] = path;
        kept += 1;
    }
    items.items.len = kept;
}

/// Files that differ from `rev` in the working tree, untracked ones included,
/// sorted. Null when git refuses `rev`.
pub fn changedFiles(arena: Allocator, io: std.Io, rev: []const u8) Error!?[]const []const u8 {
    const diff = try git(arena, io, null, &.{ "diff", "--name-only", "--no-renames", "-z", rev }) orelse return null;
    const untracked = try git(arena, io, null, &.{ "ls-files", "--others", "--exclude-standard", "-z" }) orelse return null;
    var out: std.ArrayList([]const u8) = .empty;
    try splitPaths(arena, &out, diff);
    try splitPaths(arena, &out, untracked);
    sortUnique(&out);
    return out.items;
}

/// The main checkout's root, which its linked worktrees share; null outside
/// a repository.
pub fn mainRoot(arena: Allocator, io: std.Io, cwd: ?[]const u8) Error!?[]const u8 {
    const text = try git(arena, io, cwd, &.{ "rev-parse", "--path-format=absolute", "--git-common-dir" }) orelse return null;
    return std.fs.path.dirname(std.mem.trim(u8, text, " \r\n"));
}

/// `git rev-parse --short HEAD`, or "unknown".
pub fn revision(arena: Allocator, io: std.Io) Error![]const u8 {
    const text = try git(arena, io, null, &.{ "rev-parse", "--short", "HEAD" }) orelse return "unknown";
    return std.mem.trim(u8, text, " \r\n");
}

/// `zig version`, or "unknown"; a cached pass outlives no compiler change.
pub fn zigVersion(arena: Allocator, io: std.Io) Allocator.Error![]const u8 {
    const text = output(arena, io, null, &.{ "zig", "version" }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return "unknown",
    };
    return std.mem.trim(u8, text orelse return "unknown", " \r\n");
}

const testing = std.testing;

test "paths split on NUL, sorted and unique" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var list: std.ArrayList([]const u8) = .empty;
    try splitPaths(a, &list, "b.zig\x00a.zig\x00");
    try splitPaths(a, &list, "c.zig\x00a.zig\x00");
    sortUnique(&list);
    try testing.expectEqual(@as(usize, 3), list.items.len);
    try testing.expectEqualStrings("a.zig", list.items[0]);
    try testing.expectEqualStrings("b.zig", list.items[1]);
    try testing.expectEqualStrings("c.zig", list.items[2]);
}

fn runGit(arena: Allocator, cwd: []const u8, args: []const []const u8) ![]const u8 {
    const identity = [_][]const u8{ "-c", "user.name=t", "-c", "user.email=t@t" };
    const text = try git(arena, testing.io, cwd, try std.mem.concat(arena, []const u8, &.{ &identity, args }));
    return std.mem.trim(u8, text orelse return error.GitFailed, " \r\n");
}

test "a linked worktree and its main checkout name the same main root" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd = try a.print(".zig-cache/tmp/{s}/main", .{tmp.sub_path});
    try tmp.dir.createDirPath(testing.io, "main");
    _ = try runGit(a, cwd, &.{ "init", "-q" });
    _ = try runGit(a, cwd, &.{ "commit", "-q", "--allow-empty", "-m", "base" });
    _ = try runGit(a, cwd, &.{ "worktree", "add", "-q", "../linked" });
    const root = (try mainRoot(a, testing.io, cwd)).?;
    try testing.expectEqualStrings("main", std.fs.path.basename(root));
    const linked = try a.print(".zig-cache/tmp/{s}/linked", .{tmp.sub_path});
    try testing.expectEqualStrings(root, (try mainRoot(a, testing.io, linked)).?);
}
