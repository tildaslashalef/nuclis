//! What `nuclis model pull --full-catalogue` chooses from, as data: the
//! catalogue's entries grouped by kind, which are ticked at first, what a
//! selection fetches, and whether the disk holds it. No terminal here: the
//! checklist that draws and edits the choice is the executable's
//! (`term.checklist`), which fills its rows from these.
//!
//! The free-space check asks `statvfs(3)` on macOS and Linux and knows
//! nothing elsewhere (`null`), where the pull goes ahead unchecked.
const std = @import("std");
const builtin = @import("builtin");
const catalog = @import("catalog.zig");
const Allocator = std.mem.Allocator;

/// The order the picker groups the catalogue in.
pub const kind_order = [_]catalog.ModelKind{ .generation, .decision, .embedding, .speech, .transcription };

/// One catalogue entry as the picker shows it.
pub const Entry = struct {
    artifact: *const catalog.Artifact,
    /// The kind's group heading (`catalog.groupName`); borrowed.
    group: []const u8,
    total_bytes: u64,
    /// Bytes already here and verified.
    present_bytes: u64,
    ticked: bool,

    /// What pulling the entry downloads: all of it with `force`, else
    /// what is not here yet.
    pub fn bytesToFetch(self: Entry, force: bool) u64 {
        return if (force) self.total_bytes else self.total_bytes -| self.present_bytes;
    }
};

/// The rank of `kind` in `kind_order`.
fn kindRank(kind: catalog.ModelKind) usize {
    return for (kind_order, 0..) |k, i| {
        if (k == kind) break i;
    } else kind_order.len;
}

/// `entries` reordered by `kind_order`, catalogue order kept within a kind;
/// a new slice in `arena`.
pub fn groupEntries(arena: Allocator, entries: []const Entry) ![]Entry {
    const grouped = try arena.alloc(Entry, entries.len);
    var n: usize = 0;
    for (0..kind_order.len + 1) |rank| {
        for (entries) |e| if (kindRank(e.artifact.kind) == rank) {
            grouped[n] = e;
            n += 1;
        };
    }
    return grouped;
}

/// Whether the picker ticks `a` before the person changes anything: each
/// kind's default.
pub fn defaultTicked(a: *const catalog.Artifact) bool {
    return a.role == .default;
}

/// Bytes the ticked entries fetch.
pub fn selectedToFetch(entries: []const Entry, force: bool) u64 {
    var sum: u64 = 0;
    for (entries) |e| if (e.ticked) {
        sum +|= e.bytesToFetch(force);
    };
    return sum;
}

pub fn selectedCount(entries: []const Entry) usize {
    var n: usize = 0;
    for (entries) |e| n += @intFromBool(e.ticked);
    return n;
}

const Statvfs = switch (builtin.os.tag) {
    .macos => extern struct {
        f_bsize: c_ulong,
        f_frsize: c_ulong,
        f_blocks: u32,
        f_bfree: u32,
        f_bavail: u32,
        f_files: u32,
        f_ffree: u32,
        f_favail: u32,
        f_fsid: c_ulong,
        f_flag: c_ulong,
        f_namemax: c_ulong,
    },
    .linux => extern struct {
        f_bsize: c_ulong,
        f_frsize: c_ulong,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: c_ulong,
        f_flag: c_ulong,
        f_namemax: c_ulong,
        __f_spare: [6]c_int,
    },
    // Never passed to the C library: `has_statvfs` stops the call first.
    else => extern struct { f_bsize: c_ulong, f_frsize: c_ulong, f_bavail: u64 },
};

const has_statvfs = builtin.os.tag == .macos or builtin.os.tag == .linux;

extern "c" fn statvfs(path: [*:0]const u8, buf: *Statvfs) c_int;

/// Bytes an unprivileged writer may still use on the filesystem holding
/// `path`, asked of its nearest existing ancestor (the working directory
/// for a relative path none of whose ancestors exist); null where the
/// platform or the call does not say.
pub fn freeSpaceBytes(io: std.Io, path: []const u8) ?u64 {
    if (comptime !has_statvfs) return null;
    var dir: []const u8 = path;
    while (dir.len > 0) {
        if (std.Io.Dir.cwd().access(io, dir, .{})) |_| break else |_| {}
        dir = std.fs.path.dirname(dir) orelse "";
    }
    if (dir.len == 0) dir = ".";
    var buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    if (dir.len >= buf.len) return null;
    @memcpy(buf[0..dir.len], dir);
    buf[dir.len] = 0;
    var st: Statvfs = undefined;
    if (statvfs(buf[0..dir.len :0], &st) != 0) return null;
    const unit: u64 = if (st.f_frsize > 0) st.f_frsize else st.f_bsize;
    return @as(u64, st.f_bavail) *| unit;
}

/// Refuses a fetch of `to_fetch` bytes that `free_bytes` cannot hold; an
/// unknown free space (null) passes.
pub fn checkSpace(to_fetch: u64, free_bytes: ?u64) error{InsufficientSpace}!void {
    if (free_bytes) |free| if (to_fetch > free) return error.InsufficientSpace;
}

const testing = std.testing;

fn entriesOf(arena: Allocator) ![]Entry {
    var list: std.ArrayList(Entry) = .empty;
    for (&catalog.artifacts) |*a| {
        if (a.support == .archived) continue;
        try list.append(arena, .{ .artifact = a, .group = catalog.groupName(a.kind), .total_bytes = 10, .present_bytes = 0, .ticked = defaultTicked(a) });
    }
    return list.items;
}

test "the picker ticks each kind's default and nothing else" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    var ticked: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |*a| if (defaultTicked(a)) try ticked.append(arena_state.allocator(), a.name);
    try testing.expectEqual(@as(usize, 5), ticked.items.len);
    for ([_][]const u8{ "inkling-2-mini", "laya", "embeddinggemma-2", "qwen3-tts-1.7b-customvoice", "nemotron-asr-0.6b" }) |name| {
        const found = for (ticked.items) |t| {
            if (std.mem.eql(u8, t, name)) break true;
        } else false;
        try testing.expect(found);
    }
    const entries = try entriesOf(arena_state.allocator());
    try testing.expectEqual(@as(usize, 5), selectedCount(entries));
    try testing.expectEqual(@as(u64, 50), selectedToFetch(entries, false));
}

test "entries group by kind in the picker's order, catalogue order within a kind" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const entries = try entriesOf(arena);
    const grouped = try groupEntries(arena, entries);
    try testing.expectEqual(entries.len, grouped.len);
    for (grouped[0 .. grouped.len - 1], grouped[1..]) |a, b| {
        const ra = kindRank(a.artifact.kind);
        const rb = kindRank(b.artifact.kind);
        try testing.expect(ra <= rb);
        // Within a kind, catalogue order holds.
        if (ra == rb) try testing.expect(@intFromPtr(a.artifact) < @intFromPtr(b.artifact));
    }
    // Within a kind the input's order holds, whatever it is.
    const reversed = try arena.dupe(Entry, entries);
    std.mem.reverse(Entry, reversed);
    const regrouped = try groupEntries(arena, reversed);
    for (regrouped[0 .. regrouped.len - 1], regrouped[1..]) |a, b| {
        if (a.artifact.kind == b.artifact.kind) try testing.expect(@intFromPtr(a.artifact) > @intFromPtr(b.artifact));
    }
    try testing.expectEqual(catalog.ModelKind.generation, grouped[0].artifact.kind);
    try testing.expectEqual(catalog.ModelKind.transcription, grouped[grouped.len - 1].artifact.kind);
    try testing.expectEqual(@as(usize, 0), (try groupEntries(arena, &.{})).len);
}

test "an entry fetches what is missing, or all of it with force" {
    const e: Entry = .{ .artifact = &catalog.artifacts[0], .group = "chat", .total_bytes = 100, .present_bytes = 40, .ticked = true };
    try testing.expectEqual(@as(u64, 60), e.bytesToFetch(false));
    try testing.expectEqual(@as(u64, 100), e.bytesToFetch(true));
    var here = e;
    here.present_bytes = 100;
    try testing.expectEqual(@as(u64, 0), here.bytesToFetch(false));
    try testing.expectEqual(@as(u64, 100), here.bytesToFetch(true));
    var unticked = e;
    unticked.ticked = false;
    const both = [_]Entry{ e, unticked };
    try testing.expectEqual(@as(u64, 60), selectedToFetch(&both, false));
    try testing.expectEqual(@as(u64, 100), selectedToFetch(&both, true));
    try testing.expectEqual(@as(usize, 1), selectedCount(&both));
}

test "the space check refuses only a fetch larger than what is free" {
    try checkSpace(0, 0);
    try checkSpace(100, 100);
    try checkSpace(100, null);
    try checkSpace(std.math.maxInt(u64), null);
    try testing.expectError(error.InsufficientSpace, checkSpace(101, 100));
    try testing.expectError(error.InsufficientSpace, checkSpace(1, 0));
}

test "free space is known for the working directory and a path not made yet" {
    if (!has_statvfs) return error.SkipZigTest;
    const io = testing.io;
    try testing.expect(freeSpaceBytes(io, ".") != null);
    try testing.expect(freeSpaceBytes(io, "no/such/dir/yet") != null);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const abs = try tmp.dir.realPathFileAlloc(io, ".", arena_state.allocator());
    const missing = try std.fs.path.join(arena_state.allocator(), &.{ abs, "models", "deeper" });
    try testing.expect(freeSpaceBytes(io, missing) != null);
}
