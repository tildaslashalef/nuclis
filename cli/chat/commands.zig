//! Slash commands and what the completion list offers.
//!
//! A line the user submits is a prompt unless it is unmistakably a command:
//! it starts with `/`, and its first word is nothing but ASCII letters. That
//! rule is what keeps `/usr/bin/env is fine` a question and `/model qwen` an
//! instruction, without a mode, a prefix key, or an escape (docs/spec.md
//! § 7.2). A line that starts with `!` is a shell command: `!cmd` runs it and
//! sends its output to the model, `!!cmd` runs it for the user alone; a
//! server either starts runs on in the background, listed by `/jobs`.
//!
//! A command is an *action* (no argument, acts now) or a *chooser* (no
//! argument opens its picker; the choice typed as the argument skips it).
//! Parsing is pure and lives here; executing belongs to the agent. The table
//! is also the help text and the completion list, so the three agree.
const std = @import("std");
const fuzzy = @import("term").fuzzy;
const inference = @import("inference");
const catalog = @import("app").catalog;
const status = @import("status.zig");

const Allocator = std.mem.Allocator;

pub const Kind = enum { clear, compact, resume_session, model, skill, steps, jobs, help, shell };

pub const Form = enum { action, chooser };

pub const Spec = struct {
    kind: Kind,
    name: []const u8,
    form: Form = .action,
    /// How a chooser's argument is written in help.
    argument: []const u8 = "",
    summary: []const u8,
    /// The keys that do the same, listed beside the command in help.
    keys: []const u8 = "",
};

pub const table = [_]Spec{
    .{ .kind = .model, .name = "model", .form = .chooser, .argument = "[name]", .summary = "switch the model, its effort, and its context window" },
    .{ .kind = .skill, .name = "skill", .form = .chooser, .argument = "[name]", .summary = "load or stage a skill (or /skill <name> <prompt>)" },
    .{ .kind = .resume_session, .name = "resume", .form = .chooser, .argument = "[id]", .summary = "continue a saved session (Ctrl-D in the list deletes one)" },
    .{ .kind = .compact, .name = "compact", .form = .chooser, .argument = "[focus]", .summary = "replace the conversation with a hand-off summary, to continue with room" },
    .{ .kind = .steps, .name = "steps", .form = .chooser, .argument = "[n]", .summary = "show or set the steps one turn may take (1..128)" },
    .{ .kind = .jobs, .name = "jobs", .form = .chooser, .argument = "[stop [n]]", .summary = "list what ! commands left running in the background; stop ends one or all" },
    .{ .kind = .clear, .name = "clear", .summary = "start over; the old session stays resumable", .keys = "Ctrl-N" },
    .{ .kind = .help, .name = "help", .summary = "this page" },
};

/// The `!` form, described like a command but not in the table: it is not
/// a `/word`, so it is neither completed nor listed among them.
pub const shell_spec: Spec = .{ .kind = .shell, .name = "!", .argument = "<command>", .summary = "run a shell command and send its output; !! runs it without sending" };

/// Commands that no longer exist and where their job went, so muscle memory
/// gets a pointer rather than a bare "not a command".
pub const retired = [_]struct { name: []const u8, instead: []const u8 }{
    .{ .name = "new", .instead = "/clear (Ctrl-N)" },
    .{ .name = "think", .instead = "/model, or Ctrl-T" },
    .{ .name = "ctx", .instead = "/model, or Ctrl-W" },
    .{ .name = "list", .instead = "/resume" },
    .{ .name = "delete", .instead = "/resume, then Ctrl-D" },
    .{ .name = "save", .instead = "nuclis agent export <id> [path]" },
    .{ .name = "image", .instead = "drop the file onto the window, or type its path" },
};

/// A shell line: the command after the `!`, and whether its output is
/// sent to the model as the next message (`!`) or only shown (`!!`).
pub const Shell = struct { command: []const u8, send: bool };

pub const Command = union(enum) {
    clear,
    /// What the hand-off should focus on, or null.
    compact: ?[]const u8,
    /// An id or id prefix, or null to pick the session interactively.
    resume_session: ?[]const u8,
    /// A model name (or a fuzzy query for one), or null to pick it.
    model: ?[]const u8,
    /// A skill name (and optional prompt), or null to pick one.
    skill: ?[]const u8,
    /// The new step budget as typed, or null to show the current one.
    steps: ?[]const u8,
    /// `stop` and an optional job number as typed, or null to list them.
    jobs: ?[]const u8,
    help,
    shell: Shell,
};

pub const Result = union(enum) {
    command: Command,
    /// A `/word` that names nothing.
    unknown: []const u8,
    /// A retired command and what replaced it.
    retired: struct { name: []const u8, instead: []const u8 },
    /// A known command whose argument is missing or unwanted.
    usage: Spec,
};

/// Whether a line, submitted or still being typed, is a `!` shell command.
pub fn isShell(line: []const u8) bool {
    const trimmed = std.mem.trimStart(u8, line, " \t\r\n");
    return trimmed.len >= 1 and trimmed[0] == '!';
}

/// Parses a submitted line. Null means "this is a prompt, not a command".
pub fn parse(line: []const u8) ?Result {
    const trimmed = std.mem.trim(u8, line, " \t\r\n");
    if (isShell(trimmed)) {
        const send = !(trimmed.len >= 2 and trimmed[1] == '!');
        const command = std.mem.trim(u8, trimmed[if (send) 1 else 2..], " \t");
        if (command.len == 0) return .{ .usage = shell_spec };
        return .{ .command = .{ .shell = .{ .command = command, .send = send } } };
    }
    if (trimmed.len == 0 or trimmed[0] != '/') return null;
    const word_end = std.mem.indexOfAny(u8, trimmed, " \t") orelse trimmed.len;
    const word = trimmed[1..word_end];
    // A bare slash is a command not finished, never a prompt for the model.
    if (word.len == 0) return .{ .unknown = word };
    // A path, a fraction, or a date is not a command attempt.
    for (word) |c| if (!std.ascii.isAlphabetic(c)) return null;
    if (word.len > 16) return null;
    const rest = std.mem.trim(u8, trimmed[word_end..], " \t");
    const argument: ?[]const u8 = if (rest.len == 0) null else rest;
    for (table) |spec| {
        if (!std.ascii.eqlIgnoreCase(spec.name, word)) continue;
        // An action takes no argument: one given is a mistake, not ignored.
        if (spec.form == .action and argument != null) return .{ .usage = spec };
        return .{
            .command = switch (spec.kind) {
                .clear => .clear,
                .compact => .{ .compact = argument },
                .help => .help,
                .resume_session => .{ .resume_session = argument },
                .model => .{ .model = argument },
                .skill => .{ .skill = argument },
                .steps => .{ .steps = argument },
                .jobs => .{ .jobs = argument },
                .shell => unreachable, // never in the table
            },
        };
    }
    for (retired) |r| if (std.ascii.eqlIgnoreCase(r.name, word)) return .{ .retired = .{ .name = r.name, .instead = r.instead } };
    return .{ .unknown = word };
}

/// The commands whose names start with `prefix` (given without the slash).
/// Writes into `out` and returns the used part, so the caller needs no
/// allocation for a list this small.
pub fn matching(prefix: []const u8, out: *[table.len]Spec) []const Spec {
    var count: usize = 0;
    for (table) |spec| {
        if (!std.mem.startsWith(u8, spec.name, prefix)) continue;
        out[count] = spec;
        count += 1;
    }
    return out[0..count];
}

/// The help text, as the rows an `info` block renders: a title, the
/// commands with the keys that do the same beside them, then the keys by
/// when they apply (a running turn, the model, the input, the transcript),
/// and a line on the status bar. Every command and key is spelled once; the
/// same `table` drives completion. `continue_steps` is what Enter adds at a
/// budget stop. Caller owns the strings (an arena, in the agent).
pub fn help(alloc: Allocator, ascii: bool, continue_steps: usize) ![]const []const u8 {
    var rows: std.ArrayList([]const u8) = .empty;
    try rows.append(alloc, "");
    try rows.append(alloc, if (ascii) "nuclis agent - keys and commands" else "nuclis agent — keys and commands");
    try rows.append(alloc, "");
    try rows.append(alloc, "  commands");
    for (table) |spec| {
        const name = if (spec.argument.len > 0)
            try alloc.print("/{s} {s}", .{ spec.name, spec.argument })
        else
            try alloc.print("/{s}", .{spec.name});
        const keys_note = if (spec.keys.len > 0) try alloc.print(" ({s})", .{spec.keys}) else "";
        try rows.append(alloc, try alloc.print("    {s: <17}  {s}{s}", .{ name, spec.summary, keys_note }));
    }
    try rows.append(alloc, try alloc.print("    {s: <17}  {s}", .{ "!<command>", shell_spec.summary }));
    const groups = [_]struct { title: []const u8, keys: []const [2][]const u8 }{
        .{ .title = "while a turn runs", .keys = &.{
            .{ "Enter", "steer it: the message joins at the next step" },
            .{ "Alt-Enter", "queue the message for the next turn" },
            .{ "Esc", "cancel it (Ctrl-C too; a second Ctrl-C quits)" },
        } },
        .{ .title = "the model", .keys = &.{
            .{ "Ctrl-T", "cycle the reasoning effort" },
            .{ "Ctrl-W", "cycle the context window (re-opens the model)" },
            .{ "Ctrl-S", "speculative decoding on or off (on loads the drafter)" },
        } },
        .{ .title = "the input", .keys = &.{
            .{ "Shift-Enter", "newline (Ctrl-J too)" },
            .{ "Up / Down", "move in the input; history at the first and last row" },
            .{ "Tab", "complete a /command, /skill, or @path; else fold thinking" },
            .{ "Ctrl-E", "expand a paste, file, image, or audio chip into editable text" },
            .{ "Ctrl-G", "edit the input in $VISUAL or $EDITOR" },
        } },
        .{ .title = "the transcript", .keys = &.{
            .{ "Ctrl-O", "cycle the last turn's tool rows: summary, output, folded" },
            .{ "Ctrl-X", "copy the last answer to the clipboard" },
            .{ "Esc", "close a list or picker" },
            .{ "Ctrl-C / Ctrl-D", "quit" },
        } },
    };
    for (groups) |group| {
        try rows.append(alloc, "");
        try rows.append(alloc, try alloc.print("  {s}", .{group.title}));
        for (group.keys) |pair| try rows.append(alloc, try alloc.print("    {s: <17}  {s}", .{ pair[0], pair[1] }));
        if (std.mem.eql(u8, group.title, "while a turn runs"))
            try rows.append(alloc, try alloc.print("    {s: <17}  {s}", .{ "Enter, empty", try alloc.print("after the step budget stopped it, continue with {d} more steps", .{continue_steps}) }));
    }
    try rows.append(alloc, "");
    try rows.append(alloc, "  Attach a file by dropping it onto the window or typing @path (@\"a b.png\" with");
    try rows.append(alloc, try alloc.print("  spaces): text, images, and audio clips up to {d} s on a model that hears ({s}).", .{ inference.engine.max_audio_seconds, if (catalog.hearing()) |e| e.name else "none" }));
    try rows.append(alloc, "  The bar's gauge is the window used, marked near compaction; ↓ and ↑ are the");
    try rows.append(alloc, "  rates the prompt is read and the answer written at; \"re-read N tokens\"");
    try rows.append(alloc, try alloc.print("  means the last step read the conversation again (from {d} tokens).", .{status.replay_shown}));
    return rows.toOwnedSlice(alloc);
}

// ----- path completion -----

/// Entries offered for an `@prefix` token, workspace-relative. Directories
/// keep their trailing separator so the next Tab continues inside them.
/// Hidden entries are offered only when the prefix asks for them, and the
/// count is bounded: a completion list is not a directory listing.
pub const max_paths = 50;

pub fn workspacePaths(alloc: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    errdefer names.deinit(alloc);
    const cut = if (std.mem.lastIndexOfScalar(u8, prefix, '/')) |i| i + 1 else 0;
    const parent = if (cut == 0) "." else prefix[0 .. cut - 1];
    const base = prefix[cut..];
    var opened = dir.openDir(io, if (parent.len == 0) "/" else parent, .{ .iterate = true }) catch return names.toOwnedSlice(alloc);
    defer opened.close(io);
    var iterator = opened.iterate();
    while (try iterator.next(io)) |entry| {
        if (entry.name.len == 0) continue;
        if (entry.name[0] == '.' and !(base.len > 0 and base[0] == '.')) continue;
        if (!std.mem.startsWith(u8, entry.name, base)) continue;
        const suffix: []const u8 = if (entry.kind == .directory) "/" else "";
        try names.append(alloc, try alloc.print("{s}{s}{s}", .{ prefix[0..cut], entry.name, suffix }));
        if (names.items.len >= max_paths) break;
    }
    std.mem.sort([]const u8, names.items, {}, lessThan);
    return names.toOwnedSlice(alloc);
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// What an `@` token offers: a query with a `/` (or none) lists that
/// directory by prefix, so Tab walks into it; a bare word is matched
/// fuzzily against the whole tree, so `@faq` finds `docs/faq.md`.
pub fn completePaths(alloc: Allocator, io: std.Io, dir: std.Io.Dir, query: []const u8) ![]const []const u8 {
    if (query.len == 0 or std.mem.indexOfScalar(u8, query, '/') != null) return workspacePaths(alloc, io, dir, query);
    return fuzzyPaths(alloc, io, dir, query);
}

/// Entries the tree walk visits at most per completion: the list is rebuilt
/// on every key, so a large tree is cut rather than slowing the editor.
pub const max_walk = 20_000;

/// Directories never walked: version control and build output, which hold
/// nothing a prompt names and can hold most of a tree's entries.
const skipped_dirs = [_][]const u8{ ".git", "node_modules", "zig-out", ".zig-cache", "__pycache__" };

/// Workspace entries whose path matches `query` (`fuzzyScore`), best first,
/// at most `max_paths`, directories with their trailing separator. Hidden
/// entries take part only when the query starts with a dot.
pub fn fuzzyPaths(alloc: Allocator, io: std.Io, dir: std.Io.Dir, query: []const u8) ![]const []const u8 {
    const Hit = struct { path: []const u8, score: i32 };
    var hits: std.ArrayList(Hit) = .empty;
    defer hits.deinit(alloc);
    errdefer for (hits.items) |hit| alloc.free(hit.path);
    const hidden = query.len > 0 and query[0] == '.';
    var root = dir.openDir(io, ".", .{ .iterate = true }) catch return &.{};
    defer root.close(io);
    var walker = try root.walkSelectively(alloc);
    defer walker.deinit();
    var visited: usize = 0;
    while (visited < max_walk) : (visited += 1) {
        const entry = (walker.next(io) catch continue) orelse break;
        const name = entry.basename;
        if (name.len == 0) continue;
        if (entry.kind == .directory) {
            const skip = for (skipped_dirs) |s| {
                if (std.mem.eql(u8, name, s)) break true;
            } else false;
            if (skip or (name[0] == '.' and !hidden)) continue;
            walker.enter(io, entry) catch {};
        } else if (name[0] == '.' and !hidden) continue;
        const score = fuzzyScore(query, entry.path) orelse continue;
        const suffix: []const u8 = if (entry.kind == .directory) "/" else "";
        const path = try alloc.print("{s}{s}", .{ entry.path, suffix });
        hits.append(alloc, .{ .path = path, .score = score }) catch |err| {
            alloc.free(path);
            return err;
        };
    }
    std.mem.sort(Hit, hits.items, {}, struct {
        fn better(_: void, a: Hit, b: Hit) bool {
            if (a.score != b.score) return a.score > b.score;
            if (a.path.len != b.path.len) return a.path.len < b.path.len;
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.better);
    const kept = @min(hits.items.len, max_paths);
    for (hits.items[kept..]) |hit| alloc.free(hit.path);
    const out = try alloc.alloc([]const u8, kept);
    for (hits.items[0..kept], out) |hit, *o| o.* = hit.path;
    hits.clearRetainingCapacity();
    return out;
}

/// The surface's fuzzy matcher (`term.fuzzy`), shared with the pickers.
pub const fuzzyScore = fuzzy.score;

// ----- tests -----

const testing = std.testing;

test "a line is a command only when it is unmistakably one" {
    try testing.expectEqual(Command.clear, parse("/clear").?.command);
    try testing.expectEqual(Command.help, parse("  /help  ").?.command);
    try testing.expect(parse("/resume").?.command.resume_session == null);
    try testing.expectEqualStrings("1a2b", parse("/resume 1a2b").?.command.resume_session.?);
    try testing.expect(parse("/model").?.command.model == null);
    try testing.expectEqualStrings("gemma 12b", parse("/model  gemma 12b ").?.command.model.?);
    try testing.expect(parse("/skill").?.command.skill == null);
    try testing.expectEqualStrings("tracker check issues", parse("/skill  tracker check issues ").?.command.skill.?);
    // An action given an argument is a usage error, not an ignored word.
    try testing.expectEqual(Kind.clear, parse("/clear everything").?.usage.kind);
    // Anything else is a prompt, including the paths that start with a slash.
    try testing.expect(parse("/usr/bin/env is fine") == null);
    try testing.expect(parse("/2 of them") == null);
    try testing.expect(parse("what is 1/2?") == null);
    try testing.expect(parse("") == null);
    // A bare slash is an unfinished command, never a prompt.
    try testing.expectEqualStrings("", parse("/").?.unknown);
    try testing.expectEqualStrings("", parse(" / ").?.unknown);
    // A `/word` that names nothing is reported rather than sent to the model.
    try testing.expectEqualStrings("nope", parse("/nope").?.unknown);
    // A retired command says where its job went.
    try testing.expectEqualStrings("/model, or Ctrl-T", parse("/think high").?.retired.instead);
    try testing.expectEqualStrings("save", parse("/save").?.retired.name);
}

test "every chooser takes an argument and no action does" {
    for (table) |spec| {
        try testing.expectEqual(spec.form == .chooser, spec.argument.len > 0);
        try testing.expect(spec.summary.len > 0);
    }
    for (retired) |r| for (table) |spec| try testing.expect(!std.mem.eql(u8, r.name, spec.name));
}

test "a line that starts with ! is a shell command, sent or shown" {
    const sent = parse("!ls -la").?.command.shell;
    try testing.expectEqualStrings("ls -la", sent.command);
    try testing.expect(sent.send);
    const shown = parse("!! make check ").?.command.shell;
    try testing.expectEqualStrings("make check", shown.command);
    try testing.expect(!shown.send);
    // Leading space is trimmed on both forms; the marker is not a command.
    try testing.expectEqualStrings("git status", parse("!  git status").?.command.shell.command);
    try testing.expectEqual(Kind.shell, parse("!").?.usage.kind);
    try testing.expectEqual(Kind.shell, parse("!!").?.usage.kind);
    try testing.expectEqual(Kind.shell, parse("!!   ").?.usage.kind);
    try testing.expect(isShell("  !python3 -m http.server"));
    try testing.expect(isShell("!"));
    try testing.expect(!isShell("run ! twice"));
    try testing.expect(!isShell(""));
    // Only at the start: an exclamation elsewhere is prose.
    try testing.expect(parse("what!") == null);
    try testing.expect(parse("really? ! yes") == null);
}

test "completion offers the commands that start with what was typed" {
    var buffer: [table.len]Spec = undefined;
    try testing.expectEqual(table.len, matching("", &buffer).len);
    const n = matching("m", &buffer);
    try testing.expectEqual(@as(usize, 1), n.len);
    try testing.expectEqualStrings("model", n[0].name);
    try testing.expectEqual(@as(usize, 0), matching("zzz", &buffer).len);
}

test "the help text names every key and every command once" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const rows = try help(arena.allocator(), false, 16);
    var joined: std.ArrayList(u8) = .empty;
    for (rows) |row| {
        try joined.appendSlice(arena.allocator(), row);
        try joined.append(arena.allocator(), '\n');
    }
    for (table) |spec| {
        var needle: [32]u8 = undefined;
        try testing.expect(std.mem.indexOf(u8, joined.items, try std.fmt.bufPrint(&needle, "/{s}", .{spec.name})) != null);
    }
    try testing.expect(std.mem.indexOf(u8, joined.items, "Shift-Enter") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "queue the message") != null);
    // An accelerator sits beside its command; the model's keys have a group.
    try testing.expect(std.mem.indexOf(u8, joined.items, "(Ctrl-N)") != null);
    for ([_][]const u8{ "Ctrl-T", "Ctrl-W", "Ctrl-S", "16 more steps" }) |needle| try testing.expect(std.mem.indexOf(u8, joined.items, needle) != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "!<command>") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "Ctrl-O") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "re-read") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "Ctrl-G") != null);
    try testing.expect(std.mem.indexOf(u8, joined.items, "Ctrl-X") != null);
}

test "path completion is workspace-relative, bounded, and hides dotfiles unless asked" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = testing.io;
    const alloc = testing.allocator;
    try tmp.dir.writeFile(io, .{ .sub_path = "alpha.zig", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "alphabet.txt", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = "beta.zig", .data = "" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".hidden", .data = "" });
    try tmp.dir.createDirPath(io, "sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "sub/inner.zig", .data = "" });

    const all = try workspacePaths(alloc, io, tmp.dir, "");
    defer free(alloc, all);
    try testing.expectEqual(@as(usize, 4), all.len); // the dotfile is not offered
    try testing.expectEqualStrings("alpha.zig", all[0]);
    try testing.expectEqualStrings("sub/", all[3]);

    const alphas = try workspacePaths(alloc, io, tmp.dir, "alpha");
    defer free(alloc, alphas);
    try testing.expectEqual(@as(usize, 2), alphas.len);

    const inside = try workspacePaths(alloc, io, tmp.dir, "sub/");
    defer free(alloc, inside);
    try testing.expectEqual(@as(usize, 1), inside.len);
    try testing.expectEqualStrings("sub/inner.zig", inside[0]);

    const hidden = try workspacePaths(alloc, io, tmp.dir, ".");
    defer free(alloc, hidden);
    try testing.expectEqual(@as(usize, 1), hidden.len);
    try testing.expectEqualStrings(".hidden", hidden[0]);

    // A directory that is not there offers nothing rather than failing.
    const missing = try workspacePaths(alloc, io, tmp.dir, "nowhere/x");
    defer free(alloc, missing);
    try testing.expectEqual(@as(usize, 0), missing.len);
}

test "a bare @ word matches fuzzily across the tree, best first" {
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const io = testing.io;
    const alloc = testing.allocator;
    for ([_][]const u8{ "docs/faq.md", "docs/design.md", "src/shapes/polygon.py", "tests/test_polygon.py", "README.md", ".git/config", "node_modules/faq/index.js" }) |path| {
        if (std.fs.path.dirname(path)) |parent| try tmp.dir.createDirPath(io, parent);
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = "" });
    }

    const faq = try completePaths(alloc, io, tmp.dir, "faq");
    defer free(alloc, faq);
    // Skipped directories are not walked: the one match is the document.
    try testing.expectEqual(@as(usize, 1), faq.len);
    try testing.expectEqualStrings("docs/faq.md", faq[0]);

    // A basename match outranks one spread across directories.
    const poly = try completePaths(alloc, io, tmp.dir, "poly");
    defer free(alloc, poly);
    try testing.expectEqualStrings("src/shapes/polygon.py", poly[0]);
    try testing.expectEqualStrings("tests/test_polygon.py", poly[1]);

    // Out of order is no match; case does not matter.
    const none = try completePaths(alloc, io, tmp.dir, "qaf");
    defer free(alloc, none);
    try testing.expectEqual(@as(usize, 0), none.len);
    const upper = try completePaths(alloc, io, tmp.dir, "DESIGN");
    defer free(alloc, upper);
    try testing.expectEqualStrings("docs/design.md", upper[0]);

    // Directories match too, and a slash keeps the walk-into behaviour.
    const docs = try completePaths(alloc, io, tmp.dir, "docs");
    defer free(alloc, docs);
    try testing.expectEqualStrings("docs/", docs[0]);
    const inside = try completePaths(alloc, io, tmp.dir, "docs/f");
    defer free(alloc, inside);
    try testing.expectEqual(@as(usize, 1), inside.len);
    try testing.expectEqualStrings("docs/faq.md", inside[0]);
}

fn free(alloc: Allocator, items: []const []const u8) void {
    for (items) |item| alloc.free(item);
    alloc.free(items);
}
