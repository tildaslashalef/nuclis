//! `nuclis cache ls` and `nuclis cache clear`: the token cache's saved
//! states (`app.completer.cache`) as text or JSON, both from the same
//! `Listing`.
const std = @import("std");
const kit = @import("term").ui;
const cache = @import("app").completer.cache;
const Allocator = std.mem.Allocator;

/// `nuclis cache ls`: the states under `<root>/cache/prefix/` and the
/// budget they count against. A missing directory lists nothing.
pub fn ls(alloc: Allocator, io: std.Io, root_dir: []const u8, budget: u64, json: bool, out: *std.Io.Writer, ui: kit.Ui) !void {
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const listing = try cache.list(a, io, root_dir, budget);
    try render(listing, a, out, json, ui, std.Io.Timestamp.now(io, .real).toSeconds());
}

/// The text form: a header with the count and the budget, then one row
/// per state, its age against `now` (seconds since the epoch).
pub fn render(self: cache.Listing, arena: Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui, now: i64) !void {
    if (json) {
        try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    const v = kit.values;
    try kit.blocks.header(out, ui, "token cache", try std.fmt.allocPrint(arena, "{s} · {f}, {f} of {f}", .{ try kit.text.clean(arena, self.dir), v.count(self.states.len, "state"), v.size(self.total_bytes), v.size(self.budget_bytes) }));
    if (self.states.len == 0) {
        try kit.blocks.result(out, ui, .not_checked, "no saved states", "the agent saves one per conversation it can continue");
        return;
    }
    const columns = [_]kit.table.Column{
        .{ .title = "SIZE", .alignment = .right },
        .{ .title = "LAST USED", .drop = 1 },
        .{ .title = "FILE" },
    };
    const rows = try arena.alloc([]const kit.table.Cell, self.states.len);
    for (self.states, rows) |state, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.size(state.bytes)}) },
        .{ .text = if (v.parseUtc(state.last_used)) |t| try std.fmt.allocPrint(arena, "{f}", .{v.ago(now - t)}) else state.last_used },
        .{ .text = try kit.text.clean(arena, state.file), .role = .muted },
    });
    try kit.table.render(out, ui, arena, 0, &columns, rows);
    try out.writeByte('\n');
    try kit.blocks.hint(out, ui, "past cache.disk_bytes the least recently used goes first; ", "nuclis cache clear", " removes them all");
}

/// `nuclis cache clear`: deletes every saved state; says how many and how
/// much.
pub fn clear(alloc: Allocator, io: std.Io, root_dir: []const u8, out: *std.Io.Writer, ui: kit.Ui) !void {
    const cleared = try cache.clearAll(alloc, io, root_dir);
    var buffer: [64]u8 = undefined;
    const what = std.fmt.bufPrint(&buffer, "removed {f}", .{kit.values.count(cleared.removed, "state")}) catch "removed";
    var freed_buffer: [32]u8 = undefined;
    try kit.blocks.result(out, ui, .ok, what, std.fmt.bufPrint(&freed_buffer, "{f} freed", .{kit.values.size(cleared.freed)}) catch "");
}

const testing = std.testing;

test "cache ls lists the states newest first and clear removes them" {
    const io = testing.io;
    const alloc = testing.allocator;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    // No directory yet: an empty listing, not an error.
    try ls(alloc, io, root, 1 << 30, false, &out.writer, .plain);
    try testing.expect(std.mem.startsWith(u8, out.written(), "◆ token cache · "));
    try testing.expect(std.mem.endsWith(u8, out.written(), "/cache/prefix · 0 states, 0 B of 1.07 GB\n\n– no saved states  the agent saves one per conversation it can continue\n"));
    try tmp.dir.createDirPath(io, "cache/prefix");
    try tmp.dir.writeFile(io, .{ .sub_path = "cache/prefix/a.snap", .data = "xx" });
    try tmp.dir.writeFile(io, .{ .sub_path = "cache/prefix/b.snap", .data = "xxx" });
    try tmp.dir.setTimestamps(io, "cache/prefix/a.snap", .{ .modify_timestamp = .{ .new = .{ .nanoseconds = 2 * std.time.ns_per_s } } });
    try tmp.dir.setTimestamps(io, "cache/prefix/b.snap", .{ .modify_timestamp = .{ .new = .{ .nanoseconds = 1 * std.time.ns_per_s } } });
    out.clearRetainingCapacity();
    try ls(alloc, io, root, 1 << 30, true, &out.writer, .plain);
    const parsed = try std.json.parseFromSlice(cache.Listing, alloc, out.written(), .{});
    defer parsed.deinit();
    try testing.expectEqual(@as(u64, 5), parsed.value.total_bytes);
    try testing.expectEqualStrings("a.snap", parsed.value.states[0].file);
    try testing.expectEqualStrings("1970-01-01T00:00:02Z", parsed.value.states[0].last_used);
    // The text form: newest first, each state's age.
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    out.clearRetainingCapacity();
    try render(parsed.value, arena_state.allocator(), &out.writer, false, .plain, 2 + 5 * 60);
    try testing.expect(std.mem.indexOf(u8, out.written(), "\n\nSIZE  LAST USED  FILE\n 2 B  5m ago     a.snap\n 3 B  5m ago     b.snap\n\n→ ") != null);
    out.clearRetainingCapacity();
    try clear(alloc, io, root, &out.writer, .plain);
    try testing.expectEqualStrings("✓ removed 2 states  5 B freed\n", out.written());
    try testing.expectError(error.FileNotFound, tmp.dir.statFile(io, "cache/prefix/a.snap", .{}));
}
