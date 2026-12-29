//! `load_skill` — loads a discovered skill's `SKILL.md` instructions or one of
//! its supporting files (`references/`, `scripts/`, etc.) on demand.
//!
//! Offered only when the session has at least one model-visible skill. Reads
//! stay strictly inside the chosen skill's canonical directory; workspace file
//! tools (`read_file`, `write_file`, `edit_file`) keep their own jail untouched.
const std = @import("std");
const root = @import("root.zig");
const skills_mod = @import("../skills.zig");

pub const tool: root.Tool = .{
    .name = "load_skill",
    .description = "Load a skill's instructions by name from <available_skills>, or read a supporting file inside that skill's directory. Only load a skill when the user's request clearly matches its description.",
    .parameters = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"description\":\"The skill name from <available_skills>.\"},\"file\":{\"type\":\"string\",\"description\":\"Optional relative path to a supporting file inside the skill directory.\"}},\"required\":[\"name\"]}",
    .label = "Loading skill",
    .display = "Skill",
    .subject = "name",
    .run = run,
};

const Args = struct {
    name: []const u8,
    file: ?[]const u8 = null,
};

fn run(workspace: root.Workspace, alloc: std.mem.Allocator, arguments: []const u8) std.mem.Allocator.Error!root.Result {
    const parsed = std.json.parseFromSlice(Args, alloc, arguments, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return root.fail(alloc, "load_skill: arguments must be a JSON object with a \"name\" string", .{}),
    };
    defer parsed.deinit();

    const catalog = workspace.skills orelse return root.fail(alloc, "load_skill: no skills are available in this session", .{});
    const found = catalog.find(parsed.value.name);
    const skill = if (found) |s| if (!s.disable_model_invocation) s else null else null;
    const active = skill orelse {
        var names: std.ArrayList(u8) = .empty;
        defer names.deinit(alloc);
        var count: usize = 0;
        for (catalog.skills) |s| {
            if (s.disable_model_invocation) continue;
            if (count > 0) try names.appendSlice(alloc, ", ");
            try names.appendSlice(alloc, s.name);
            count += 1;
        }
        if (count == 0) return root.fail(alloc, "load_skill: unknown skill \"{s}\"; no skills are available", .{parsed.value.name});
        return root.fail(alloc, "load_skill: unknown skill \"{s}\"; available: {s}", .{ parsed.value.name, names.items });
    };

    if (parsed.value.file) |rel| if (rel.len > 0) {
        var loaded = skills_mod.loadFile(alloc, workspace.io, active, rel) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.OutsideSkill => return root.fail(alloc, "load_skill: \"{s}\" is outside skill \"{s}\", so it was not read", .{ rel, active.name }),
            error.IsDir => return root.fail(alloc, "load_skill: \"{s}\" in skill \"{s}\" is a directory", .{ rel, active.name }),
            error.NotRegularFile => return root.fail(alloc, "load_skill: \"{s}\" in skill \"{s}\" is not a regular file", .{ rel, active.name }),
            error.InvalidUtf8 => return root.fail(alloc, "load_skill: \"{s}\" in skill \"{s}\" is not valid UTF-8 text", .{ rel, active.name }),
            else => return root.fail(alloc, "load_skill: {s}/{s}: {s}", .{ active.name, rel, @errorName(err) }),
        };
        errdefer loaded.deinit(alloc);
        const summary = try alloc.print("{s} · {d} line{s}", .{ rel, loaded.lines, if (loaded.lines == 1) "" else "s" });
        return .{ .text = loaded.text, .truncated = loaded.truncated, .summary = summary };
    };

    var loaded = skills_mod.loadBody(alloc, workspace.io, active) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.OutsideSkill => return root.fail(alloc, "load_skill: skill \"{s}\" points outside its directory, so it was not read", .{active.name}),
        error.NotRegularFile => return root.fail(alloc, "load_skill: skill \"{s}\" is not a regular file", .{active.name}),
        error.InvalidUtf8 => return root.fail(alloc, "load_skill: skill \"{s}\" is not valid UTF-8 text", .{active.name}),
        else => return root.fail(alloc, "load_skill: {s}: {s}", .{ active.name, @errorName(err) }),
    };
    errdefer loaded.deinit(alloc);
    const summary = try alloc.print("{d} line{s}", .{ loaded.lines, if (loaded.lines == 1) "" else "s" });
    return .{ .text = loaded.text, .truncated = loaded.truncated, .summary = summary };
}

// ----- tests -----

const testing = std.testing;

test "load_skill reads skill bodies and supporting files and rejects unknown names or escapes" {
    const alloc = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, ".agents/skills/tracker/references");
    try tmp.dir.writeFile(io, .{ .sub_path = ".agents/skills/tracker/SKILL.md", .data = "---\nname: tracker\ndescription: Issue tracker.\n---\nUse forgejo.\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".agents/skills/tracker/references/proto.md", .data = "Protocol details.\n" });
    try tmp.dir.createDirPath(io, ".agents/skills/manual");
    try tmp.dir.writeFile(io, .{ .sub_path = ".agents/skills/manual/SKILL.md", .data = "---\nname: manual\ndescription: Manual only.\ndisable-model-invocation: true\n---\nSecret.\n" });

    var catalog = try skills_mod.discover(alloc, io, tmp.dir, .{ .setting = skills_mod.setting_project });
    defer catalog.deinit(alloc);
    const ws_root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(ws_root);
    const ws: root.Workspace = .{ .io = io, .dir = tmp.dir, .root = ws_root, .skills = &catalog };

    var body = try run(ws, alloc, "{\"name\":\"tracker\"}");
    defer body.deinit(alloc);
    try testing.expect(!body.is_error);
    try testing.expect(std.mem.startsWith(u8, body.text, "Use forgejo."));
    try testing.expect(std.mem.indexOf(u8, body.text, "references/proto.md") != null);

    var ref = try run(ws, alloc, "{\"name\":\"tracker\",\"file\":\"references/proto.md\"}");
    defer ref.deinit(alloc);
    try testing.expect(!ref.is_error);
    try testing.expectEqualStrings("Protocol details.", ref.text);

    var unknown = try run(ws, alloc, "{\"name\":\"missing\"}");
    defer unknown.deinit(alloc);
    try testing.expect(unknown.is_error);
    try testing.expect(std.mem.indexOf(u8, unknown.text, "available: tracker") != null);

    var escaped = try run(ws, alloc, "{\"name\":\"tracker\",\"file\":\"../../etc/hosts\"}");
    defer escaped.deinit(alloc);
    try testing.expect(escaped.is_error);
    try testing.expect(std.mem.indexOf(u8, escaped.text, "outside skill") != null);

    // Manual-only skills cannot be invoked by the model through load_skill.
    var manual = try run(ws, alloc, "{\"name\":\"manual\"}");
    defer manual.deinit(alloc);
    try testing.expect(manual.is_error);
    try testing.expect(std.mem.indexOf(u8, manual.text, "unknown skill") != null);
}
