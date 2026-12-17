//! Small, attributable test fixtures shared by every package's unit tests
//! (`@import("fixtures")`). `provenance.zon` records where each fixture came
//! from; `parseProvenance` reads it and `check` holds it to its schema, so a
//! fixture without a source does not pass the tests. The tree is held to a
//! byte budget (`max_total_bytes`, `max_trace_bytes`); a test run from the
//! repository root walks `fixtures/` and refuses a tree over it.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// The registry as embedded at build time.
pub const provenance_source: [:0]const u8 = @embedFile("provenance.zon");

/// Every fixture file's bytes together, `root.zig` and `provenance.zon` aside.
pub const max_total_bytes: u64 = 70 * 1024 * 1024;
/// One `.nutr` trace container's bytes.
pub const max_trace_bytes: u64 = 6 * 1024 * 1024;
/// The tree's directory, relative to the repository root.
pub const tree_dir = "fixtures";
/// A trace container's extension.
pub const trace_extension = ".nutr";

pub const ProvenanceEntry = struct {
    /// Relative to `fixtures/`.
    path: []const u8,
    source: []const u8,
    revision: []const u8,
    /// `YYYY-MM-DD`.
    date: []const u8,
    /// The model file the fixture was computed from, as 64 lowercase hex.
    model_sha256: ?[]const u8 = null,
};

pub const Provenance = struct {
    entries: []const ProvenanceEntry = &.{},
};

pub const ParseError = error{ InvalidZon, OutOfMemory };

/// The embedded registry; strings and slices live in `arena`.
pub fn parseProvenance(gpa: Allocator, arena: Allocator) ParseError!Provenance {
    return parseProvenanceText(gpa, arena, provenance_source);
}

/// A registry from `source`; strings and slices live in `arena`.
pub fn parseProvenanceText(gpa: Allocator, arena: Allocator, source: [:0]const u8) ParseError!Provenance {
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(Provenance, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| return switch (@as(anyerror, err)) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidZon,
    };
}

pub const CheckError = error{
    EmptyField,
    BadPath,
    DuplicatePath,
    BadDate,
    BadDigest,
};

/// Holds every entry to the schema: fields present, paths relative and
/// unique, dates and digests well formed. `bad` names the offending path.
pub fn check(provenance: Provenance, bad: *[]const u8) CheckError!void {
    for (provenance.entries, 0..) |entry, i| {
        bad.* = entry.path;
        if (entry.path.len == 0 or entry.source.len == 0 or entry.revision.len == 0) return error.EmptyField;
        if (std.fs.path.isAbsolute(entry.path) or std.mem.indexOf(u8, entry.path, "..") != null) return error.BadPath;
        for (provenance.entries[0..i]) |earlier| {
            if (std.mem.eql(u8, earlier.path, entry.path)) return error.DuplicatePath;
        }
        if (!validDate(entry.date)) return error.BadDate;
        if (entry.model_sha256) |digest| {
            if (!validDigest(digest)) return error.BadDigest;
        }
    }
    bad.* = "";
}

fn validDate(text: []const u8) bool {
    if (text.len != 10 or text[4] != '-' or text[7] != '-') return false;
    for (text, 0..) |c, i| {
        if (i == 4 or i == 7) continue;
        if (c < '0' or c > '9') return false;
    }
    const month = (text[5] - '0') * 10 + (text[6] - '0');
    const day = (text[8] - '0') * 10 + (text[9] - '0');
    return month >= 1 and month <= 12 and day >= 1 and day <= 31;
}

fn validDigest(text: []const u8) bool {
    if (text.len != 64) return false;
    for (text) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

const testing = std.testing;

test "the embedded registry parses and holds to its schema" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const provenance = try parseProvenance(testing.allocator, state.allocator());
    var bad: []const u8 = "";
    try check(provenance, &bad);
}

test "a registry with entries parses field by field" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const text =
        \\.{ .entries = .{
        \\    .{ .path = "tiny/logits.f32", .source = "nuclis run --trace", .revision = "11015650", .date = "2026-12-17",
        \\       .model_sha256 = "173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08" },
        \\    .{ .path = "text/prompt.txt", .source = "written by hand", .revision = "11015650", .date = "2026-12-17" },
        \\} }
    ;
    const provenance = try parseProvenanceText(testing.allocator, state.allocator(), text);
    try testing.expectEqual(@as(usize, 2), provenance.entries.len);
    try testing.expectEqualStrings("tiny/logits.f32", provenance.entries[0].path);
    try testing.expect(provenance.entries[1].model_sha256 == null);
    var bad: []const u8 = "";
    try check(provenance, &bad);
}

fn listed(provenance: Provenance, path: []const u8) bool {
    for (provenance.entries) |entry| {
        if (std.mem.eql(u8, entry.path, path)) return true;
    }
    return false;
}

/// True when the working directory is a checkout's root, as under `zig build
/// test`; a test binary run elsewhere (copied to another machine) has no tree.
fn atRepositoryRoot(io: std.Io) bool {
    std.Io.Dir.cwd().access(io, "build.zig", .{}) catch return false;
    return true;
}

test "every registered fixture exists under fixtures/" {
    if (!atRepositoryRoot(testing.io)) return error.SkipZigTest;
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const provenance = try parseProvenance(testing.allocator, a);
    for (provenance.entries) |entry| {
        const path = try std.fs.path.join(a, &.{ tree_dir, entry.path });
        std.Io.Dir.cwd().access(testing.io, path, .{}) catch |err| {
            std.debug.print("fixtures/provenance.zon names {s}, which is absent: {s}\n", .{ path, @errorName(err) });
            return err;
        };
    }
}

test "the tree holds to its byte budget, and every trace container is registered" {
    if (!atRepositoryRoot(testing.io)) return error.SkipZigTest;
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const provenance = try parseProvenance(testing.allocator, a);
    var dir = try std.Io.Dir.cwd().openDir(testing.io, tree_dir, .{ .iterate = true });
    defer dir.close(testing.io);
    var walker = try dir.walk(testing.allocator);
    defer walker.deinit();
    var total: u64 = 0;
    var traces: usize = 0;
    while (try walker.next(testing.io)) |entry| {
        if (entry.kind != .file) continue;
        if (std.mem.eql(u8, entry.path, "root.zig") or std.mem.eql(u8, entry.path, "provenance.zon")) continue;
        const size = (try dir.statFile(testing.io, entry.path, .{})).size;
        total += size;
        if (!std.mem.endsWith(u8, entry.path, trace_extension)) continue;
        traces += 1;
        if (size > max_trace_bytes) {
            std.debug.print("fixtures/{s}: {d} bytes, over the {d}-byte trace budget\n", .{ entry.path, size, max_trace_bytes });
            return error.TraceOverBudget;
        }
        if (!listed(provenance, entry.path)) {
            std.debug.print("fixtures/{s} has no entry in fixtures/provenance.zon\n", .{entry.path});
            return error.UnregisteredTrace;
        }
    }
    if (total > max_total_bytes) {
        std.debug.print("fixtures/: {d} bytes, over the {d}-byte budget\n", .{ total, max_total_bytes });
        return error.TreeOverBudget;
    }
    try testing.expect(traces > 0);
}

test "malformed ZON and an unknown field are refused" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectError(error.InvalidZon, parseProvenanceText(testing.allocator, a, ".{ .entries = .{ "));
    try testing.expectError(error.InvalidZon, parseProvenanceText(testing.allocator, a, ".{ .entries = .{}, .extra = 1 }"));
    try testing.expectError(error.InvalidZon, parseProvenanceText(testing.allocator, a, ".{ .entries = .{ .{ .path = \"a\" } } }"));
}

test "check refuses bad paths, duplicates, dates, and digests" {
    const entry: ProvenanceEntry = .{ .path = "a.f32", .source = "s", .revision = "r", .date = "2026-12-17" };
    var bad: []const u8 = "";
    var with_path = entry;
    with_path.path = "../a.f32";
    try testing.expectError(error.BadPath, check(.{ .entries = &.{with_path} }, &bad));
    try testing.expectError(error.DuplicatePath, check(.{ .entries = &.{ entry, entry } }, &bad));
    try testing.expectEqualStrings("a.f32", bad);
    var with_date = entry;
    with_date.date = "2026-13-01";
    try testing.expectError(error.BadDate, check(.{ .entries = &.{with_date} }, &bad));
    var with_digest = entry;
    with_digest.model_sha256 = "ABC";
    try testing.expectError(error.BadDigest, check(.{ .entries = &.{with_digest} }, &bad));
    var empty = entry;
    empty.source = "";
    try testing.expectError(error.EmptyField, check(.{ .entries = &.{empty} }, &bad));
}
