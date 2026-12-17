//! `nuclis voice`: the saved-voice store (`app.audio.voices`) driven from
//! the command line, its results as text or JSON.
const std = @import("std");
const inference = @import("inference");
const kit = @import("term").ui;
const app = @import("app");
const config = app.config;
const paths = app.paths;
const voices = app.audio.voices;
const Allocator = std.mem.Allocator;
const audio = inference.media.audio;
const Store = voices.Store;
const parseArgs = voices.parseArgs;
const explain = voices.explain;

/// `nuclis voice`: saves a clip under a name, lists the saved voices, or
/// removes one. No model is opened: a voice is encoded on its first use.
pub fn run(alloc: Allocator, io: std.Io, root: ?[]const u8, words: []const []const u8, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    const options = try parseArgs(words, diag);
    const home = root orelse return error.MissingHome;
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const store: Store = .{ .io = io, .path = try paths.voicesPath(arena, home) };
    switch (options.command) {
        .add => |a| {
            const bytes = std.Io.Dir.cwd().readFileAlloc(io, a.audio, arena, .limited(audio.max_bytes)) catch |err| {
                diag.set("{s}: {s}", .{ a.audio, if (err == error.StreamTooLong) "larger than 64 MiB" else @errorName(err) });
                return err;
            };
            const now = std.Io.Timestamp.now(io, .real).toSeconds();
            const added = store.add(arena, a.name, bytes, a.text, now) catch |err| {
                explain(err, a.name, a.audio, diag);
                return err;
            };
            if (options.json) return writeJson(out, added);
            try renderAdded(arena, out, ui, added);
        },
        .list => {
            const listed = try store.list(arena);
            if (options.json) return writeJson(out, listed);
            try renderList(arena, out, ui, store.path, listed, std.Io.Timestamp.now(io, .real).toSeconds());
        },
        .rm => |name| {
            store.remove(name) catch |err| {
                explain(err, name, "", diag);
                return err;
            };
            if (options.json) return out.print("{{\"removed\":\"{s}\"}}\n", .{name});
            try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(arena, "removed {s}", .{name}), "");
        },
    }
}

/// `voice add`: what was saved, and the command that first encodes it.
fn renderAdded(arena: Allocator, out: *std.Io.Writer, ui: kit.Ui, added: anytype) !void {
    const detail = if (added.reference_text) |t|
        try std.fmt.allocPrint(arena, "{f} · transcript {s}", .{ kit.values.duration(added.seconds), try kit.text.clean(arena, t) })
    else
        try std.fmt.allocPrint(arena, "{f} · no transcript (the speaker embedding alone)", .{kit.values.duration(added.seconds)});
    try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(arena, "saved {s}", .{added.name}), detail);
    try kit.blocks.hint(out, ui, "", try std.fmt.allocPrint(arena, "nuclis speak --model Qwen/Qwen3-TTS-12Hz-1.7B-Base --voice {s} \"…\" -o out.wav", .{added.name}), " encodes it on first use");
}

/// `voice list`: one row per saved voice, its age against `now`.
fn renderList(arena: Allocator, out: *std.Io.Writer, ui: kit.Ui, dir: []const u8, listed: anytype, now: i64) !void {
    const v = kit.values;
    try kit.blocks.header(out, ui, "voices", try std.fmt.allocPrint(arena, "{s} · {f}", .{ try kit.text.clean(arena, dir), v.count(listed.len, "voice") }));
    if (listed.len == 0) {
        try kit.blocks.result(out, ui, .not_checked, "no saved voices", "");
        return kit.blocks.hint(out, ui, "", "nuclis voice add <name> <audio> --text <transcript>", " saves one");
    }
    const columns = [_]kit.table.Column{
        .{ .title = "NAME", .truncate = false },
        .{ .title = "LENGTH", .alignment = .right },
        .{ .title = "SAVED", .drop = 1 },
        .{ .title = "TRANSCRIPT", .min = 12 },
    };
    const rows = try arena.alloc([]const kit.table.Cell, listed.len);
    for (listed, rows) |voice, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = voice.name, .role = .id },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.duration(voice.seconds)}) },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{v.ago(now - voice.created_at)}) },
        .{ .text = if (voice.reference_text) |t| try kit.text.clean(arena, t) else v.missing, .role = .muted },
    });
    try kit.table.render(out, ui, arena, 0, &columns, rows);
}

fn writeJson(out: *std.Io.Writer, value: anytype) !void {
    var w: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
    try w.write(value);
    try out.writeByte('\n');
}
