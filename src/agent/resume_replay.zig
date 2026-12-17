//! The terminal side of a resume: `nuclis agent ls` drawn as a table, and a
//! stored conversation replayed into the chat surface's transcript.
//!
//! Loading, listing, and rebuilding the conversation are the headless
//! `agent.resume_mod`'s; this file only draws what it returns, so it is the
//! part that imports `term` and `src/tui/`.
const std = @import("std");
const agent = @import("agent");
const tui = @import("../tui/root.zig");
const kit = @import("term").ui;

const resume_mod = agent.resume_mod;
const session = agent.session;
const tools = agent.tools;
const Allocator = std.mem.Allocator;
const transcript = tui.transcript;
const screen = tui.screen;

/// `nuclis agent ls`: the sessions recorded for `cwd`.
pub fn ls(alloc: Allocator, io: std.Io, root_dir: []const u8, cwd: []const u8, json: bool, out: *std.Io.Writer, ui: kit.Ui) !void {
    const sessions = try resume_mod.list(alloc, io, root_dir, cwd);
    defer resume_mod.freeList(alloc, sessions);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const listing: resume_mod.Listing = .{ .cwd = cwd, .sessions = sessions };
    try render(listing, arena_state.allocator(), out, json, ui, std.Io.Timestamp.now(io, .real).toSeconds());
}

/// The listing as JSON, or as text: a header with the workspace, one row per
/// session (its age against `now`, seconds since the epoch), and how to resume.
pub fn render(listing: resume_mod.Listing, arena: Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui, now: i64) !void {
    if (json) return listing.writeJson(out);
    const v = kit.values;
    try kit.blocks.header(out, ui, "sessions", try std.fmt.allocPrint(arena, "{s} · {f}", .{ try kit.text.clean(arena, listing.cwd), v.count(listing.sessions.len, "session") }));
    if (listing.sessions.len == 0) {
        try kit.blocks.result(out, ui, .not_checked, "no saved sessions for this workspace", "");
        return kit.blocks.hint(out, ui, "", "nuclis agent", " starts one");
    }
    const columns = [_]kit.table.Column{
        .{ .title = "ID", .truncate = false },
        .{ .title = "STARTED" },
        .{ .title = "MODEL", .drop = 3 },
        .{ .title = "EFFORT", .drop = 2 },
        .{ .title = "CTX", .alignment = .right, .drop = 1 },
        .{ .title = "PROMPT", .min = 12 },
    };
    const rows = try arena.alloc([]const kit.table.Cell, listing.sessions.len);
    for (listing.sessions, rows) |s, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try kit.text.clean(arena, s.id[0..@min(8, s.id.len)]), .role = .id },
        .{ .text = if (v.parseUtc(s.time)) |t| try std.fmt.allocPrint(arena, "{f}", .{v.ago(now - t)}) else try kit.text.clean(arena, s.time) },
        .{ .text = try kit.text.clean(arena, s.model) },
        .{ .text = try kit.text.clean(arena, s.effort) },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.grouped(s.ctx_size)}) },
        .{ .text = try kit.text.clean(arena, s.first_prompt), .role = .muted },
    });
    try kit.table.render(out, ui, arena, 0, &columns, rows);
    try out.writeByte('\n');
    try kit.blocks.hint(out, ui, "", "nuclis agent --resume <id>", " continues one; -c the newest, --resume alone picks");
}

/// Applies a stored conversation to a transcript and returns the rows it
/// closed, for the caller to insert above the live region. The turn boundary
/// is recovered from the user entries: the live path emits one `turn_end` at
/// the true end of a turn, which the file records only as the next `user`.
pub fn replay(alloc: Allocator, tr: *transcript.Transcript, loaded: session.Loaded, options: transcript.Render) ![]const screen.Row {
    var out: std.ArrayList(screen.Row) = .empty;
    errdefer out.deinit(alloc);
    var open_turn = false;
    for (loaded.records) |record| {
        switch (record.entry) {
            .user => |u| {
                if (open_turn) try tr.apply(.{ .turn_end = .{ .stop = .eos } });
                try tr.apply(.{ .user = u.text });
                for (u.images, 1..) |image, n| {
                    const label = try alloc.print("image #{d}: {s} ({d}×{d} → {d}×{d} tokens)", .{ n, image.path, image.width, image.height, image.width_tokens, image.height_tokens });
                    defer alloc.free(label);
                    try tr.apply(.{ .attachment = .{ .label = label } });
                }
                for (u.audio, 1..) |clip, n| {
                    const label = try alloc.print("audio #{d}: {s} ({d:.1} s → {d} tokens)", .{ n, clip.path, clip.seconds(), clip.tokens });
                    defer alloc.free(label);
                    try tr.apply(.{ .attachment = .{ .label = label } });
                }
                open_turn = true;
            },
            .assistant => |a| {
                if (a.thinking.len > 0) {
                    try tr.apply(.{ .thinking_delta = a.thinking });
                    try tr.apply(.{ .thinking_end = a.stats.thinking_seconds });
                }
                if (a.answer.len > 0) try tr.apply(.{ .answer_delta = a.answer });
                for (a.tool_calls) |call| {
                    var described = try tools.describe(alloc, call.name, call.arguments);
                    defer described.deinit(alloc);
                    try tr.apply(.{ .tool_call = .{ .id = call.id, .name = call.name, .summary = described.summary, .detail = described.detail } });
                }
                tr.closeOpen();
                open_turn = true;
            },
            .tool_result => |r| try tr.apply(.{ .tool_result = .{
                .id = std.fmt.parseInt(u32, r.call, 10) catch 0,
                .text = r.text,
                .truncated = r.truncated,
                .is_error = r.is_error,
                .cancelled = r.cancelled,
                .summary = r.summary,
                .exit_code = r.exit_code,
            } }),
            // Display only: the rows above stay, the model resumes from here.
            .handoff => try tr.apply(.{ .notice = "  — handed off here: the model continues from a summary of the above" }),
            else => {},
        }
        try out.appendSlice(alloc, try tr.takeClosed(alloc, options));
    }
    if (open_turn) try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    try out.appendSlice(alloc, try tr.takeClosed(alloc, options));
    return out.toOwnedSlice(alloc);
}

// ----- tests -----

const testing = std.testing;

fn sampleSession(alloc: Allocator) !session.Loaded {
    const text = "{\"type\":\"session\",\"version\":1,\"id\":\"abc\",\"time\":\"2026-09-14T10:00:00Z\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m.gguf\"},\"effort\":\"low\",\"ctx_size\":8192}\n" ++
        "{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"t1\",\"text\":\"add a greeting\"}\n" ++
        "{\"type\":\"assistant\",\"id\":2,\"parent\":1,\"time\":\"t2\",\"thinking\":\"read it first\",\"answer\":\"Let me look.\\n\"," ++
        "\"tool_calls\":[{\"id\":4,\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"main.zig\\\"}\"}],\"stop\":\"eos\",\"stats\":{\"generated\":5}}\n" ++
        "{\"type\":\"tool_result\",\"id\":3,\"parent\":2,\"time\":\"t3\",\"call\":\"4\",\"text\":\"pub fn main() {}\",\"truncated\":false,\"is_error\":false,\"summary\":\"lines 1 to 1 of 1\"}\n" ++
        "{\"type\":\"assistant\",\"id\":4,\"parent\":3,\"time\":\"t4\",\"answer\":\"Added it.\\n\",\"stop\":\"eos\",\"stats\":{\"generated\":3}}\n";
    return session.parseText(alloc, text, null);
}

test "the replay renders the saved conversation, tool call and result included" {
    const alloc = testing.allocator;
    const loaded = try sampleSession(alloc);
    defer loaded.deinit();
    var tr: transcript.Transcript = .{ .alloc = alloc };
    defer tr.deinit();
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const rows = try replay(arena.allocator(), &tr, loaded, .{ .width = 60, .th = .{ .kind = .plain } });
    var text: std.ArrayList(u8) = .empty;
    for (rows) |row| {
        try text.appendSlice(arena.allocator(), row.text);
        try text.append(arena.allocator(), '\n');
    }
    const s = text.items;
    try testing.expect(std.mem.indexOf(u8, s, "add a greeting") != null);
    try testing.expect(std.mem.indexOf(u8, s, "Let me look.") != null);
    try testing.expect(std.mem.indexOf(u8, s, "Read(main.zig)") != null);
    // The result's text stays in the file; the transcript shows its summary.
    try testing.expect(std.mem.indexOf(u8, s, "pub fn main() {}") == null);
    try testing.expect(std.mem.indexOf(u8, s, "lines 1 to 1 of 1") != null);
    try testing.expect(std.mem.indexOf(u8, s, "Added it.") != null);
    // The tool result follows the call it answers.
    const answer_at = std.mem.indexOf(u8, s, "Let me look.") orelse return error.TestUnexpectedResult;
    const call_at = std.mem.indexOf(u8, s, "Read(main.zig)") orelse return error.TestUnexpectedResult;
    const result_at = std.mem.indexOf(u8, s, "lines 1 to 1 of 1") orelse return error.TestUnexpectedResult;
    try testing.expect(answer_at < call_at);
    try testing.expect(call_at < result_at);
}

test "a resumed command's output view ends with its exit status, an older file's with the note" {
    const alloc = testing.allocator;
    const call = "{\"type\":\"assistant\",\"id\":2,\"parent\":1,\"time\":\"t\",\"answer\":\"\",\"tool_calls\":[{\"id\":4,\"name\":\"bash\",\"arguments\":\"{\\\"command\\\":\\\"make\\\"}\"}],\"stop\":\"eos\"}\n";
    const result = "{\"type\":\"tool_result\",\"id\":3,\"parent\":2,\"time\":\"t\",\"call\":\"4\",\"text\":\"boom\\n[bash: exit code 2]\",\"is_error\":true,\"summary\":\"exit 2 · 1 line\"";
    const head = "{\"type\":\"session\",\"version\":2,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n" ++
        "{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"t\",\"text\":\"build\"}\n" ++ call;
    for ([_]struct { line: []const u8, status: bool }{
        .{ .line = result ++ ",\"exit_code\":2}\n", .status = true },
        .{ .line = result ++ "}\n", .status = false },
    }) |case| {
        const text = try std.mem.concat(alloc, u8, &.{ head, case.line });
        defer alloc.free(text);
        const loaded = try session.parseText(alloc, text, null);
        defer loaded.deinit();
        var tr: transcript.Transcript = .{ .alloc = alloc, .tools = .output };
        defer tr.deinit();
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const rows = try replay(arena.allocator(), &tr, loaded, .{ .width = 60, .th = .{ .kind = .plain } });
        var shown: std.ArrayList(u8) = .empty;
        for (rows) |row| {
            try shown.appendSlice(arena.allocator(), row.text);
            try shown.append(arena.allocator(), '\n');
        }
        try testing.expect(std.mem.indexOf(u8, shown.items, "boom") != null);
        try testing.expectEqual(case.status, std.mem.indexOf(u8, shown.items, "  exit 2\n") != null);
        try testing.expectEqual(!case.status, std.mem.indexOf(u8, shown.items, "[bash: exit code 2]") != null);
    }
}

test "the listing's text form: newest first, each start as an age" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const summary = struct {
        fn of(arena: Allocator, id: []const u8, time: []const u8, effort: []const u8, ctx_size: usize) !resume_mod.Summary {
            return .{
                .id = try arena.dupe(u8, id),
                .time = try arena.dupe(u8, time),
                .cwd = try arena.dupe(u8, "/work/proj"),
                .effort = try arena.dupe(u8, effort),
                .ctx_size = ctx_size,
                .model = try arena.dupe(u8, "m"),
                .bytes = 0,
                .path = try arena.dupe(u8, ""),
                .first_prompt = try arena.dupe(u8, ""),
            };
        }
    }.of;
    const sessions = [_]resume_mod.Summary{
        try summary(a, "bbbb", "2026-09-14T11:30:00Z", "medium", 16384),
        try summary(a, "aaaa", "2026-09-14T09:00:00Z", "low", 8192),
    };
    var text: std.Io.Writer.Allocating = .init(testing.allocator);
    defer text.deinit();
    const listing: resume_mod.Listing = .{ .cwd = "/work/proj", .sessions = &sessions };
    try render(listing, a, &text.writer, false, .plain, kit.values.parseUtc("2026-09-14T11:32:00Z").?);
    try testing.expectEqualStrings(
        \\◆ sessions · /work/proj · 2 sessions
        \\
        \\ID    STARTED  MODEL  EFFORT     CTX
        \\bbbb  2m ago   m      medium  16,384
        \\aaaa  2h ago   m      low      8,192
        \\
        \\→ nuclis agent --resume <id> continues one; -c the newest, --resume alone picks
        \\
    , text.written());
}
