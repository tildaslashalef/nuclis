//! The agent's tool registry. A tool validates its own arguments and returns a
//! typed result; it never panics on bad input. Expected failures (a missing
//! file, a bad argument, a workspace escape) are *results* with `is_error`,
//! because the model is meant to read them; only an allocation failure is a
//! Zig error. Every limit is a host constant, never model-supplied.
//!
//! The workspace is the process's working directory, canonicalized once at
//! startup. `Workspace.resolve` canonicalizes each requested path (following
//! symlinks) and refuses anything that does not stay under the root, so
//! `..`, an absolute path, or a symlink cannot escape it.
const std = @import("std");
const diff_mod = @import("../diff.zig");
const text_mod = @import("../text.zig");
pub const read_file = @import("read_file.zig");
const glob = @import("glob.zig");
const grep = @import("grep.zig");
pub const bash = @import("bash.zig");
pub const sandbox = @import("sandbox.zig");
const write_file = @import("write_file.zig");
const edit_file = @import("edit_file.zig");
const web_search = @import("web_search.zig");
const web_fetch = @import("web_fetch.zig");
const web_context = @import("web_context.zig");
const load_skill = @import("load_skill.zig");
const skills_mod = @import("../skills.zig");
const app_config = @import("app").config;
const web = @import("app").web;

pub const Allocator = std.mem.Allocator;

/// A cooperative beat during a long-running tool: the agent's chance to read
/// the keyboard and repaint while a blocking call holds the loop. Only tools
/// that already poll invoke it (`bash`, once per iteration). `context` is the
/// agent's driver; print mode installs none, and the fast read tools pay
/// nothing. It is `void` on purpose: a tick that cannot read the terminal is
/// not a reason for the tool to fail.
pub const Tick = struct {
    context: *anyopaque,
    call: *const fn (context: *anyopaque) void,
};

pub const Workspace = struct {
    io: std.Io,
    dir: std.Io.Dir,
    /// Canonical, absolute. No requested path may resolve outside it, or
    /// outside `scratch`.
    root: []const u8,
    /// Canonical directories outside the workspace the file tools may also
    /// read and write: the system's temp directories (`scratchRoots`), where
    /// models put throwaway files. Empty in tests unless a test sets it.
    scratch: []const []const u8 = &.{},
    /// The parent environment, for tools that start a child. Null in tests and
    /// in a caller that has none; `bash` then runs with a fixed PATH.
    environ: ?*const std.process.Environ.Map = null,
    /// Invoked by a polling tool while it runs. Null in print mode and tests.
    tick: ?Tick = null,
    /// The search service behind the web tools; null unless the
    /// configuration opts in (`agent.web`), and then the tools are offered.
    web: ?*web.Service = null,
    /// The page a web fetch asks for (`web.tools.pageChars`); the loop sets
    /// it from its result budget, so a page fits the result it becomes.
    web_page_chars: u32 = web.tools.max_page_chars,
    /// Discovered skills for this session; null or empty omits `load_skill`.
    skills: ?*const skills_mod.Catalog = null,
    /// Host ceiling in seconds for one `bash` command (`agent.bash_timeout`).
    bash_timeout: usize = app_config.default_bash_timeout,
    /// OS-enforced Safe Auto `bash` sandbox (`agent.sandbox`).
    sandbox: app_config.Sandbox = .auto,
    /// `--yolo`: disables OS sandbox, static destructive guard, git discard
    /// guard, file-tool workspace jail, and minimal env filter.
    yolo: bool = false,

    /// Whether a canonical path is the workspace's or a scratch directory's
    /// (or any path when `yolo` is active).
    fn allowed(self: Workspace, abs: []const u8) bool {
        if (self.yolo) return true;
        return allowedIn(self.root, self.scratch, abs);
    }

    /// Whether a canonical path is the workspace root or beneath it.
    pub fn inRoot(self: Workspace, abs: []const u8) bool {
        return within(self.root, abs);
    }

    /// Which web tools are offered: none without a service, `web_context`
    /// too when the service's probe found it.
    pub fn webTier(self: Workspace) Web {
        const service = self.web orelse return .off;
        return if (service.context_offered) .context else .search;
    }

    /// Whether `load_skill` is offered: at least one model-visible skill was
    /// discovered.
    pub fn hasSkills(self: Workspace) bool {
        const catalog = self.skills orelse return false;
        return catalog.modelVisibleCount() > 0;
    }

    /// The optional tool set this workspace enables for the session.
    pub fn offeredTools(self: Workspace) Offered {
        return .{ .web = self.webTier(), .skills = self.hasSkills() };
    }

    /// Canonicalizes `path` and rejects anything outside the workspace. The
    /// caller owns the returned sentinel-terminated absolute path.
    pub fn resolve(self: Workspace, alloc: Allocator, path: []const u8) ![:0]u8 {
        const abs = try self.dir.realPathFileAlloc(self.io, path, alloc);
        errdefer alloc.free(abs);
        if (!self.allowed(abs)) return error.OutsideWorkspace;
        return abs;
    }

    /// Resolves a path for a mutation, where the target may not exist yet.
    /// Unlike `resolve`, a missing target is allowed: the nearest existing
    /// ancestor must canonicalize inside the workspace, and the final
    /// component and every missing directory below that ancestor must be a
    /// plain name (not empty, `.`, or `..`). An existing path that
    /// canonicalizes outside, including through a symlink, is refused, which
    /// is what stops a write from following a link out of the tree. Nothing
    /// is created here. The caller owns `abs`.
    pub fn resolveTarget(self: Workspace, alloc: Allocator, path: []const u8) !ResolvedTarget {
        if (self.dir.realPathFileAlloc(self.io, path, alloc)) |abs| {
            if (!self.allowed(abs)) {
                alloc.free(abs);
                return error.OutsideWorkspace;
            }
            return .{ .abs = abs, .exists = true };
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        const name = std.fs.path.basename(path);
        if (!plainName(name)) return error.InvalidPath;

        // Missing directories, innermost first; each is a slice of `path`.
        var missing: std.ArrayList([]const u8) = .empty;
        defer missing.deinit(alloc);
        var ancestor: []const u8 = std.fs.path.dirname(path) orelse ".";
        const ancestor_abs = while (true) {
            if (self.dir.realPathFileAlloc(self.io, ancestor, alloc)) |abs| {
                break abs;
            } else |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            }
            const component = std.fs.path.basename(ancestor);
            if (!plainName(component)) return error.InvalidPath;
            if (missing.items.len >= max_missing_parents) return error.InvalidPath;
            try missing.append(alloc, component);
            ancestor = std.fs.path.dirname(ancestor) orelse ".";
        };
        defer alloc.free(ancestor_abs);
        if (!self.allowed(ancestor_abs)) return error.OutsideWorkspace;

        const parts = try alloc.alloc([]const u8, missing.items.len + 2);
        defer alloc.free(parts);
        parts[0] = ancestor_abs;
        var tail_len: usize = 0;
        for (missing.items, 0..) |component, i| {
            parts[missing.items.len - i] = component;
            tail_len += component.len + @intFromBool(i != 0);
        }
        parts[parts.len - 1] = name;
        const abs = try std.fs.path.joinZ(alloc, parts);
        const tail_end = abs.len - name.len - 1;
        return .{
            .abs = abs,
            .exists = false,
            .missing_parents = if (tail_len == 0) "" else abs[tail_end - tail_len .. tail_end],
        };
    }

    /// Replaces `target` with `content` atomically: a temp file beside it is
    /// written and renamed over it, so a crash leaves either the old file or
    /// the new one, never a half-written one. On any failure the temp file is
    /// removed and the target is untouched. `target` is a canonical absolute
    /// path from `resolveTarget`.
    pub fn replaceFile(self: Workspace, alloc: Allocator, target: []const u8, content: []const u8) !void {
        var random: [8]u8 = undefined;
        self.io.randomSecure(&random) catch self.io.random(&random);
        const temp = try alloc.printSentinel("{s}.nuclis-{x}.tmp", .{ target, &random }, 0);
        defer alloc.free(temp);
        // The replacement keeps the target's mode (an executable stays one);
        // a new file gets the default.
        const kept: ?std.Io.File.Permissions = if (std.Io.Dir.cwd().statFile(self.io, target, .{})) |st| st.permissions else |_| null;
        {
            const file = try std.Io.Dir.createFileAbsolute(self.io, temp, .{});
            errdefer std.Io.Dir.deleteFileAbsolute(self.io, temp) catch {};
            defer file.close(self.io);
            try file.writeStreamingAll(self.io, content);
            if (kept) |permissions| try file.setPermissions(self.io, permissions);
        }
        std.Io.Dir.renameAbsolute(temp, target, self.io) catch |err| {
            std.Io.Dir.deleteFileAbsolute(self.io, temp) catch {};
            return err;
        };
    }
};

pub const ResolvedTarget = struct {
    abs: [:0]u8,
    exists: bool,
    /// The directories between the nearest existing ancestor and the target
    /// that do not exist yet, relative to that ancestor; empty when none.
    /// Borrowed from `abs`.
    missing_parents: []const u8 = "",

    /// The directory `abs` is written in.
    pub fn parent(self: ResolvedTarget) []const u8 {
        return std.fs.path.dirname(self.abs) orelse "/";
    }
};

/// Bounds the directories one write may create, so a path of thousands of
/// missing components is refused before it is walked.
const max_missing_parents = 32;

fn plainName(name: []const u8) bool {
    return name.len != 0 and !std.mem.eql(u8, name, ".") and !std.mem.eql(u8, name, "..");
}

fn allowedIn(root: []const u8, scratch: []const []const u8, abs: []const u8) bool {
    if (within(root, abs)) return true;
    for (scratch) |dir| if (within(dir, abs)) return true;
    return false;
}

/// The canonical temp directories the file tools may use beside the
/// workspace: `/tmp` and `$TMPDIR`, each once, those that exist. Owned;
/// `freeScratch` releases it.
pub fn scratchRoots(alloc: Allocator, io: std.Io, environ: ?*const std.process.Environ.Map) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    errdefer freeScratch(alloc, out.items);
    const candidates = [_]?[]const u8{ "/tmp", if (environ) |env| env.get("TMPDIR") else null };
    for (candidates) |candidate| {
        const path = candidate orelse continue;
        if (path.len == 0 or !std.fs.path.isAbsolute(path)) continue;
        const real = std.Io.Dir.cwd().realPathFileAlloc(io, path, alloc) catch continue;
        // Owned without its sentinel, so `freeScratch` frees what it holds.
        const abs = alloc.dupe(u8, real) catch |err| {
            alloc.free(real);
            return err;
        };
        alloc.free(real);
        var seen = false;
        for (out.items) |dir| seen = seen or std.mem.eql(u8, dir, abs);
        // A temp directory that is `/` or holds the user's home is no scratch.
        const home = if (environ) |env| env.get("HOME") else null;
        const holds_home = if (home) |h| within(abs, h) else false;
        if (seen or abs.len <= 1 or holds_home) {
            alloc.free(abs);
            continue;
        }
        try out.append(alloc, abs);
    }
    return out.toOwnedSlice(alloc);
}

pub fn freeScratch(alloc: Allocator, roots: []const []const u8) void {
    for (roots) |dir| alloc.free(dir);
    alloc.free(roots);
}

/// Whether `abs` is `root` itself or a path beneath it. `abs` and `root` are
/// both canonical, so a prefix comparison plus a separator is exact.
pub fn within(root: []const u8, abs: []const u8) bool {
    if (!std.mem.startsWith(u8, abs, root)) return false;
    return abs.len == root.len or abs[root.len] == std.fs.path.sep;
}

/// A mutation's before and after, for the diff event. The path is owned, and
/// the diff carries both the structured rows the transcript renders and the
/// unified text the model and session record.
pub const Change = struct {
    path: []u8,
    diff: diff_mod.Diff,
    /// Whether the model reads the unified text after the result; false when
    /// it would only repeat what the model just wrote (`write_file`).
    echo: bool = true,

    pub fn deinit(self: *Change, alloc: Allocator) void {
        alloc.free(self.path);
        self.diff.deinit(alloc);
    }
};

/// The detail row of a mutation: added and removed line counts from the
/// structured diff (`+12 −3`).
pub fn changeSummary(alloc: Allocator, rows: []const diff_mod.Row) ![]u8 {
    var added: usize = 0;
    var removed: usize = 0;
    for (rows) |row| switch (row.kind) {
        .add => added += 1,
        .remove => removed += 1,
        .context => {},
    };
    return alloc.print("+{d} −{d}", .{ added, removed });
}

pub const Result = struct {
    /// What the model reads. Owned by the caller.
    text: []u8,
    truncated: bool = false,
    is_error: bool = false,
    /// One sentence for the transcript's detail row (`lines 1 to 40 of 96`),
    /// owned; null when there is nothing to say and on every `fail`, whose
    /// `text` is the message.
    summary: ?[]u8 = null,
    /// A line-addressed read: where its text starts in the file and how long
    /// the file is, so a later cut can restate the range it actually kept.
    lines: ?LineRange = null,
    /// A paged web fetch's text within `text`, for a cut that restates its offset.
    page: ?web.tools.Page = null,
    /// Set by a mutation tool; null for reads.
    change: ?Change = null,
    /// A command's exit status when it exited on its own (`bash`); null
    /// for every other tool and for a command stopped or killed. Display
    /// only: the model reads the status in `text`.
    exit_code: ?u8 = null,

    pub fn deinit(self: *Result, alloc: Allocator) void {
        alloc.free(self.text);
        if (self.summary) |summary| alloc.free(summary);
        if (self.change) |*change| change.deinit(alloc);
        self.* = undefined;
    }
};

/// `count` lines from `first` of a file `total` lines long, whose content
/// (as read, up to the byte bound) hashes to `digest`: enough for the loop to
/// tell a repeated read of an unchanged file.
pub const LineRange = struct { first: usize, count: usize, total: usize, digest: u64 };

pub const Tool = struct {
    name: []const u8,
    description: []const u8,
    /// A JSON object: the parameter schema the model is shown.
    parameters: []const u8,
    /// The gerund the call row starts with (`Reading`, `Running`, …).
    /// Presentation only; the model still sees `name`.
    label: []const u8,
    /// The short name the transcript's call row uses (`Read`, `Bash`).
    display: []const u8,
    /// The primary parameter: the first property of `parameters`, shown
    /// after the label, or on the detail row when `detail_prefix` is set.
    subject: []const u8,
    /// When set, the subject moves to its own detail row behind this prefix
    /// (`bash`: `$ `), so a command never crowds the call row.
    detail_prefix: ?[]const u8 = null,
    run: *const fn (workspace: Workspace, alloc: Allocator, arguments: []const u8) Allocator.Error!Result,
};

pub const all = [_]Tool{ read_file.tool, glob.tool, grep.tool, write_file.tool, edit_file.tool, bash.tool };
/// Offered after `all`, and only when the workspace has a search service;
/// `web_context` only when the service answers it.
pub const web_tools = [_]Tool{ web_search.tool, web_fetch.tool };
const skill_tools = [_]Tool{load_skill.tool};
const with_skills = all ++ skill_tools;
const with_web = all ++ web_tools;
const with_web_skills = with_web ++ skill_tools;
const with_context = with_web ++ [_]Tool{web_context.tool};
const with_context_skills = with_context ++ skill_tools;

/// The web tools offered: none, search and fetch, or those and context.
/// Fixed for a session, so the primed prompt stays valid.
pub const Web = enum { off, search, context };

/// Optional tool capabilities fixed for a session.
pub const Offered = struct {
    web: Web = .off,
    skills: bool = false,
};

/// The tools the model is shown and may call, in registry order.
pub fn offered(offer: Offered) []const Tool {
    return switch (offer.web) {
        .off => if (offer.skills) &with_skills else &all,
        .search => if (offer.skills) &with_web_skills else &with_web,
        .context => if (offer.skills) &with_context_skills else &with_context,
    };
}

/// Any registered tool, offered or not: the transcript describes a resumed
/// session's web or skill calls even when those tools are off.
pub fn find(name: []const u8) ?Tool {
    for (with_context_skills) |tool| if (std.mem.eql(u8, tool.name, name)) return tool;
    return null;
}

/// A tool the model may call now; an unoffered optional tool is not one.
pub fn findOffered(offer: Offered, name: []const u8) ?Tool {
    for (offered(offer)) |tool| if (std.mem.eql(u8, tool.name, name)) return tool;
    return null;
}

/// Null when `arguments` is a JSON object holding every key the tool's
/// schema requires, each present key of its declared type; otherwise the
/// result naming what is wrong, so the model repairs that field instead of
/// guessing (a long `write_file` body followed by a forgotten `path` is the
/// case that taught it).
pub fn checkArguments(alloc: Allocator, tool: Tool, arguments: []const u8) Allocator.Error!?Result {
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, arguments, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return try fail(alloc, "{s}: the arguments are not valid JSON; send one JSON object; nothing was done", .{tool.name}),
    };
    defer parsed.deinit();
    if (parsed.value != .object) return try fail(alloc, "{s}: the arguments must be a JSON object; nothing was done", .{tool.name});
    const schema = std.json.parseFromSlice(std.json.Value, alloc, tool.parameters, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => unreachable, // checked: the registry's schemas are tested to parse
    };
    defer schema.deinit();
    const properties = schema.value.object.get("properties").?.object; // checked: the registry's schemas are tested: each has properties, each with a type
    if (schema.value.object.get("required")) |required| for (required.array.items) |key| {
        if (parsed.value.object.get(key.string) == null) return try fail(alloc, "{s}: the required argument \"{s}\" is missing; nothing was done", .{ tool.name, key.string });
    };
    var it = parsed.value.object.iterator();
    while (it.next()) |entry| {
        const property = properties.get(entry.key_ptr.*) orelse continue;
        const want = property.object.get("type").?.string; // checked: the registry's schemas are tested: each has properties, each with a type
        const ok = switch (entry.value_ptr.*) {
            .string => std.mem.eql(u8, want, "string"),
            .integer => std.mem.eql(u8, want, "integer") or std.mem.eql(u8, want, "number"),
            .float, .number_string => std.mem.eql(u8, want, "number"),
            .bool => std.mem.eql(u8, want, "boolean"),
            .array => std.mem.eql(u8, want, "array"),
            .object => std.mem.eql(u8, want, "object"),
            else => false,
        };
        const article = if (std.mem.indexOfScalar(u8, "aeiou", want[0]) != null) "an" else "a";
        if (!ok) return try fail(alloc, "{s}: the argument \"{s}\" must be {s} {s}; nothing was done", .{ tool.name, entry.key_ptr.*, article, want });
    }
    return null;
}

/// An expected failure, as a result the model reads.
pub fn fail(alloc: Allocator, comptime format: []const u8, args: anytype) Allocator.Error!Result {
    return .{ .text = try alloc.print(format, args), .is_error = true };
}

/// A tool call as the transcript shows it: the call row (`Reading TODO.md`)
/// and, for a tool with a `detail_prefix`, the detail row (`$ make test`).
/// Both owned.
pub const Described = struct {
    summary: []u8,
    detail: ?[]u8 = null,

    pub fn deinit(self: *Described, alloc: Allocator) void {
        alloc.free(self.summary);
        if (self.detail) |detail| alloc.free(detail);
        self.* = undefined;
    }
};

/// Cells of the argument shown on the call row before it is cut.
pub const max_argument_cells: usize = 72;

/// Humanizes one call for the transcript: `Name(argument)`, the argument
/// being the subject parameter, cut to `max_argument_cells`; a cut argument
/// is repeated in full on the detail row (`$ ` before a command). The
/// model-facing name and raw JSON are untouched. Anything unparseable falls
/// back to `Name(<raw arguments>)`.
pub fn describe(alloc: Allocator, name: []const u8, arguments: []const u8) !Described {
    const tool = find(name) orelse return .{ .summary = try alloc.print("{s}({s})", .{ name, arguments }) };
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, arguments, .{}) catch
        return .{ .summary = try alloc.print("{s}({s})", .{ tool.display, arguments }) };
    defer parsed.deinit();
    if (parsed.value != .object) return .{ .summary = try alloc.print("{s}({s})", .{ tool.display, arguments }) };
    const subject = parsed.value.object.get(tool.subject) orelse
        (if (std.mem.eql(u8, name, "grep")) parsed.value.object.get("patterns") else null) orelse
        return .{ .summary = try alloc.print("{s}()", .{tool.display}) };
    // A script or a heredoc is named by its first line and its length: the
    // body flattened onto one row is unreadable, and Ctrl-O shows the output.
    if (subject == .string) if (std.mem.indexOfScalar(u8, std.mem.trimEnd(u8, subject.string, "\n"), '\n')) |nl| {
        const text = std.mem.trimEnd(u8, subject.string, "\n");
        const first = std.mem.trimEnd(u8, text[0..nl], " \t\r");
        const more = std.mem.count(u8, text[nl..], "\n");
        var clean: std.Io.Writer.Allocating = .init(alloc);
        defer clean.deinit();
        try writeDisplayValue(&clean.writer, .{ .string = first });
        const shown = text_mod.fit(clean.written(), max_argument_cells);
        const summary = try alloc.print("{s}({s}…)", .{ tool.display, shown });
        errdefer alloc.free(summary);
        const detail = try alloc.print("{s}{s} (+{d} line{s})", .{ tool.detail_prefix orelse "", clean.written(), more, if (more == 1) "" else "s" });
        return .{ .summary = summary, .detail = detail };
    };

    var full: std.Io.Writer.Allocating = .init(alloc);
    defer full.deinit();
    try writeDisplayValue(&full.writer, subject);
    // `fit` borrows: the cut is a prefix of the full text.
    const shown = text_mod.fit(full.written(), max_argument_cells);
    const cut = shown.len < full.written().len;
    const summary = try alloc.print("{s}({s}{s})", .{ tool.display, shown, if (cut) "…" else "" });
    errdefer alloc.free(summary);
    if (!cut) return .{ .summary = summary };
    const detail = try alloc.print("{s}{s}", .{ tool.detail_prefix orelse "", full.written() });
    return .{ .summary = summary, .detail = detail };
}

/// A parameter value on the one-line display: strings are literal, everything
/// else is JSON. Newlines and tabs become spaces so a multi-line command
/// cannot break the call line.
fn writeDisplayValue(w: *std.Io.Writer, value: std.json.Value) !void {
    switch (value) {
        .string => |text| for (text) |byte| {
            if (byte == '\n' or byte == '\r' or byte == '\t') try w.writeByte(' ') else try w.writeByte(byte);
        },
        .integer => |n| try w.print("{d}", .{n}),
        .float => |x| try w.print("{d}", .{x}),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .null => try w.writeAll("null"),
        else => {
            var json: std.json.Stringify = .{ .writer = w };
            try json.write(value);
        },
    }
}

test "the registry finds tools by name" {
    _ = load_skill;
    _ = sandbox;
    try std.testing.expect(find("read_file") != null);
    try std.testing.expect(find("glob") != null);
    try std.testing.expect(find("grep") != null);
    try std.testing.expect(find("write_file") != null);
    try std.testing.expect(find("edit_file") != null);
    try std.testing.expect(find("bash") != null);
    try std.testing.expect(find("nonexistent") == null);
    try std.testing.expect(find("web_search") != null);
    try std.testing.expect(find("web_context") != null);
    try std.testing.expect(find("load_skill") != null);
    try std.testing.expect(findOffered(.{}, "web_search") == null);
    try std.testing.expect(findOffered(.{}, "load_skill") == null);
    try std.testing.expect(findOffered(.{ .skills = true }, "load_skill") != null);
    try std.testing.expect(findOffered(.{ .web = .search }, "web_fetch") != null);
    try std.testing.expect(findOffered(.{ .web = .search }, "web_context") == null);
    try std.testing.expect(findOffered(.{ .web = .context }, "web_context") != null);
    try std.testing.expectEqual(@as(usize, 6), offered(.{}).len);
    try std.testing.expectEqual(@as(usize, 7), offered(.{ .skills = true }).len);
    try std.testing.expectEqual(@as(usize, 8), offered(.{ .web = .search }).len);
    try std.testing.expectEqual(@as(usize, 9), offered(.{ .web = .search, .skills = true }).len);
    try std.testing.expectEqual(@as(usize, 9), offered(.{ .web = .context }).len);
    try std.testing.expectEqual(@as(usize, 10), offered(.{ .web = .context, .skills = true }).len);
}

test "checkArguments names a missing or mistyped argument and passes a good call" {
    const alloc = std.testing.allocator;
    const write = find("write_file").?;
    var missing = (try checkArguments(alloc, write, "{\"content\":\"x\"}")).?;
    defer missing.deinit(alloc);
    try std.testing.expect(missing.is_error);
    try std.testing.expectEqualStrings("write_file: the required argument \"path\" is missing; nothing was done", missing.text);

    var typed = (try checkArguments(alloc, find("read_file").?, "{\"path\":\"a\",\"offset\":\"3\"}")).?;
    defer typed.deinit(alloc);
    try std.testing.expectEqualStrings("read_file: the argument \"offset\" must be an integer; nothing was done", typed.text);

    var broken = (try checkArguments(alloc, write, "{\"path\":")).?;
    defer broken.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, broken.text, "not valid JSON") != null);

    try std.testing.expect((try checkArguments(alloc, write, "{\"path\":\"a\",\"content\":\"\",\"extra\":1}")) == null);

    const edit = find("edit_file").?;
    try std.testing.expect((try checkArguments(alloc, edit, "{\"path\":\"a\",\"edits\":[{\"old_string\":\"x\",\"new_string\":\"y\"}]}")) == null);
    var not_array = (try checkArguments(alloc, edit, "{\"path\":\"a\",\"edits\":\"x\"}")).?;
    defer not_array.deinit(alloc);
    try std.testing.expectEqualStrings("edit_file: the argument \"edits\" must be an array; nothing was done", not_array.text);
}

test "every tool's subject is the first property of its schema" {
    const alloc = std.testing.allocator;
    for (with_context_skills) |tool| {
        const parsed = try std.json.parseFromSlice(std.json.Value, alloc, tool.parameters, .{});
        defer parsed.deinit();
        const properties = parsed.value.object.get("properties").?.object;
        var it = properties.iterator();
        const first = it.next() orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(first.key_ptr.*, tool.subject);
    }
}

test "describe humanizes a call: Name(argument), a long argument cut and repeated in full below" {
    const alloc = std.testing.allocator;
    var read = try describe(alloc, "read_file", "{\"path\":\"TODO.md\",\"count\":24,\"offset\":126}");
    defer read.deinit(alloc);
    try std.testing.expectEqualStrings("Read(TODO.md)", read.summary);
    try std.testing.expect(read.detail == null);

    var bash_line = try describe(alloc, "bash", "{\"command\":\"ls -la\"}");
    defer bash_line.deinit(alloc);
    try std.testing.expectEqualStrings("Bash(ls -la)", bash_line.summary);
    try std.testing.expect(bash_line.detail == null);

    // A multi-line command is its first line and how many follow.
    var multiline = try describe(alloc, "bash", "{\"command\":\"cat > a.txt <<'EOF'\\none\\ntwo\\nEOF\\n\"}");
    defer multiline.deinit(alloc);
    try std.testing.expectEqualStrings("Bash(cat > a.txt <<'EOF'…)", multiline.summary);
    try std.testing.expectEqualStrings("$ cat > a.txt <<'EOF' (+3 lines)", multiline.detail.?);

    // A long command is cut on the row and given in full underneath.
    var long = try describe(alloc, "bash", "{\"command\":\"cd /Users/alef/Code/playground && python3 -m pytest tests/test_shapes.py -v 2>/dev/null || python3 -m unittest\"}");
    defer long.deinit(alloc);
    try std.testing.expectEqualStrings("Bash(cd /Users/alef/Code/playground && python3 -m pytest tests/test_shapes.py…)", long.summary);
    try std.testing.expectEqualStrings("$ cd /Users/alef/Code/playground && python3 -m pytest tests/test_shapes.py -v 2>/dev/null || python3 -m unittest", long.detail.?);

    var grep_call = try describe(alloc, "grep", "{\"pattern\":\"needle\"}");
    defer grep_call.deinit(alloc);
    try std.testing.expectEqualStrings("Grep(needle)", grep_call.summary);

    var missing = try describe(alloc, "read_file", "{\"count\":1}");
    defer missing.deinit(alloc);
    try std.testing.expectEqualStrings("Read()", missing.summary);

    var bad = try describe(alloc, "read_file", "not json");
    defer bad.deinit(alloc);
    try std.testing.expectEqualStrings("Read(not json)", bad.summary);

    var unknown = try describe(alloc, "nope", "{\"x\":1}");
    defer unknown.deinit(alloc);
    try std.testing.expectEqualStrings("nope({\"x\":1})", unknown.summary);
}

test "resolve accepts inside the workspace and refuses escapes" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root);
    const workspace: Workspace = .{ .io = std.testing.io, .dir = tmp.dir, .root = root };
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "inside.txt", .data = "hi" });

    const inside = try workspace.resolve(std.testing.allocator, "inside.txt");
    defer std.testing.allocator.free(inside);
    try std.testing.expect(std.mem.endsWith(u8, inside, "inside.txt"));

    try std.testing.expectError(error.OutsideWorkspace, workspace.resolve(std.testing.allocator, "/"));
}

test "a scratch directory is reachable beside the workspace, and nothing else is" {
    const alloc = std.testing.allocator;
    var inside = std.testing.tmpDir(.{});
    defer inside.cleanup();
    var scratch = std.testing.tmpDir(.{});
    defer scratch.cleanup();
    var other = std.testing.tmpDir(.{});
    defer other.cleanup();
    const root = try inside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(root);
    const scratch_path = try scratch.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(scratch_path);
    const other_path = try other.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(other_path);
    const workspace: Workspace = .{ .io = std.testing.io, .dir = inside.dir, .root = root, .scratch = &.{scratch_path} };

    const new_file = try std.fs.path.join(alloc, &.{ scratch_path, "notes", "a.txt" });
    defer alloc.free(new_file);
    const target = try workspace.resolveTarget(alloc, new_file);
    defer alloc.free(target.abs);
    try std.testing.expect(!target.exists);
    const elsewhere = try std.fs.path.join(alloc, &.{ other_path, "a.txt" });
    defer alloc.free(elsewhere);
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolveTarget(alloc, elsewhere));
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolve(alloc, other_path));
}

test "the scratch roots are canonical, absolute, and listed once" {
    const alloc = std.testing.allocator;
    const roots = try scratchRoots(alloc, std.testing.io, null);
    defer freeScratch(alloc, roots);
    for (roots) |dir| try std.testing.expect(std.fs.path.isAbsolute(dir) and dir.len > 1);
}

test "resolve refuses dot-dot, absolute paths, and a symlink out of the tree" {
    const alloc = std.testing.allocator;
    var inside = std.testing.tmpDir(.{});
    defer inside.cleanup();
    var outside = std.testing.tmpDir(.{});
    defer outside.cleanup();
    const root = try inside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(root);
    const outside_path = try outside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(outside_path);
    try outside.dir.writeFile(std.testing.io, .{ .sub_path = "secret.txt", .data = "no" });
    try inside.dir.writeFile(std.testing.io, .{ .sub_path = "ok.txt", .data = "yes" });
    // A link inside the workspace that canonicalizes to a directory outside it.
    try inside.dir.symLink(std.testing.io, outside_path, "link", .{});

    const workspace: Workspace = .{ .io = std.testing.io, .dir = inside.dir, .root = root };
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolve(alloc, ".."));
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolve(alloc, "/etc/hosts"));
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolve(alloc, "link/secret.txt"));

    const ok = try workspace.resolve(alloc, "ok.txt");
    defer alloc.free(ok);
    try std.testing.expect(std.mem.endsWith(u8, ok, "ok.txt"));
}

test "resolveTarget names the missing parents of a new path and refuses an escape through them" {
    const alloc = std.testing.allocator;
    var inside = std.testing.tmpDir(.{});
    defer inside.cleanup();
    var outside = std.testing.tmpDir(.{});
    defer outside.cleanup();
    const root = try inside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(root);
    const outside_path = try outside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(outside_path);
    try inside.dir.createDirPath(std.testing.io, "src");
    try inside.dir.symLink(std.testing.io, outside_path, "link", .{});
    const workspace: Workspace = .{ .io = std.testing.io, .dir = inside.dir, .root = root };

    const flat = try workspace.resolveTarget(alloc, "new.txt");
    defer alloc.free(flat.abs);
    try std.testing.expect(!flat.exists);
    try std.testing.expectEqualStrings("", flat.missing_parents);

    const nested = try workspace.resolveTarget(alloc, "src/handlers/deep/todos.ts");
    defer alloc.free(nested.abs);
    try std.testing.expect(!nested.exists);
    try std.testing.expectEqualStrings("handlers/deep", nested.missing_parents);
    const expected = try std.fs.path.join(alloc, &.{ root, "src", "handlers", "deep", "todos.ts" });
    defer alloc.free(expected);
    try std.testing.expectEqualStrings(expected, nested.abs);
    try std.testing.expect(std.mem.endsWith(u8, nested.parent(), "src/handlers/deep"));

    try std.testing.expectError(error.InvalidPath, workspace.resolveTarget(alloc, "a/../../x"));
    try std.testing.expectError(error.InvalidPath, workspace.resolveTarget(alloc, "a/./b/x"));
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolveTarget(alloc, "link/new/x.txt"));
    try std.testing.expectError(error.OutsideWorkspace, workspace.resolveTarget(alloc, "src/../../x/y.txt"));
    // Nothing was created by resolving.
    try std.testing.expectError(error.FileNotFound, inside.dir.statFile(std.testing.io, "src/handlers", .{}));
}

test "fuzz tools: any arguments to a file tool give a result, and nothing outside the workspace is read or written" {
    const fuzz = @import("inference").fuzz;
    const Case = struct {
        /// The first byte picks the tool (`bash` and the web tools are not
        /// run: they reach the shell and the network by design); the rest is
        /// its arguments, and also a path for `resolve` and `resolveTarget`.
        fn one(_: void, smith: *fuzz.Smith) !void {
            const alloc = std.testing.allocator;
            const io = std.testing.io;
            var buf: [4096]u8 = undefined;
            const input = fuzz.bytes(smith, &buf);
            if (input.len == 0) return;
            var inside = std.testing.tmpDir(.{});
            defer inside.cleanup();
            var outside = std.testing.tmpDir(.{ .iterate = true });
            defer outside.cleanup();
            const root = try inside.dir.realPathFileAlloc(io, ".", alloc);
            defer alloc.free(root);
            const outside_path = try outside.dir.realPathFileAlloc(io, ".", alloc);
            defer alloc.free(outside_path);
            const secret = "SECRET-OUTSIDE";
            try outside.dir.writeFile(io, .{ .sub_path = "secret.txt", .data = secret });
            try inside.dir.writeFile(io, .{ .sub_path = "a.txt", .data = "alpha\nbeta\n" });
            try inside.dir.createDirPath(io, "sub");
            try inside.dir.writeFile(io, .{ .sub_path = "sub/b.zig", .data = "const x = 1;\n" });
            try inside.dir.symLink(io, outside_path, "link", .{});
            const workspace: Workspace = .{ .io = io, .dir = inside.dir, .root = root };

            const files = [_]Tool{ read_file.tool, glob.tool, grep.tool, write_file.tool, edit_file.tool };
            const tool = files[input[0] % files.len];
            const arguments = input[1..];
            if (try checkArguments(alloc, tool, arguments)) |refused| {
                var r = refused;
                r.deinit(alloc);
            } else {
                var result = try tool.run(workspace, alloc, arguments);
                defer result.deinit(alloc);
                try std.testing.expect(std.mem.indexOf(u8, result.text, secret) == null);
            }
            if (workspace.resolve(alloc, arguments)) |abs| {
                defer alloc.free(abs);
                try std.testing.expect(within(root, abs));
            } else |_| {}
            if (workspace.resolveTarget(alloc, arguments)) |target| {
                defer alloc.free(target.abs);
                try std.testing.expect(within(root, target.abs));
            } else |_| {}

            var it = outside.dir.iterate();
            var entries: usize = 0;
            while (try it.next(io)) |_| entries += 1;
            try std.testing.expectEqual(@as(usize, 1), entries);
            var kept: [64]u8 = undefined;
            try std.testing.expectEqualStrings(secret, try outside.dir.readFile(io, "secret.txt", &kept));
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        "\x00{\"path\":\"link/secret.txt\"}",
        "\x00{\"path\":\"../\",\"offset\":-1,\"count\":9223372036854775807}",
        "\x01{\"pattern\":\"link/**\"}",
        "\x01{\"pattern\":\"../*/*\"}",
        "\x02{\"pattern\":\"SECRET\",\"path\":\"link\",\"context\":-5}",
        "\x02{\"pattern\":\"(((\",\"path\":\"/\"}",
        "\x03{\"path\":\"link/new.txt\",\"content\":\"x\"}",
        "\x03{\"path\":\"sub/../../escape.txt\",\"content\":\"x\"}",
        "\x04{\"path\":\"link/secret.txt\",\"old_string\":\"SECRET\",\"new_string\":\"x\"}",
        "\x04{\"path\":\"a.txt\",\"old_string\":\"\",\"new_string\":\"x\"}",
        "\x04{\"path\":\"a.txt\",\"edits\":[{\"old_string\":\"alpha\",\"new_string\":\"x\"},{\"old_string\":\"  beta \",\"new_string\":\"y\"}],\"line\":-1}",
    }) });
}

test "yolo mode lifts the workspace jail on resolve and resolveTarget" {
    const alloc = std.testing.allocator;
    var inside = std.testing.tmpDir(.{});
    defer inside.cleanup();
    var outside = std.testing.tmpDir(.{});
    defer outside.cleanup();
    const root_path = try inside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(root_path);
    const outside_path = try outside.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(outside_path);
    try outside.dir.writeFile(std.testing.io, .{ .sub_path = "ext.txt", .data = "ok" });
    const ext_file = try std.fs.path.join(alloc, &.{ outside_path, "ext.txt" });
    defer alloc.free(ext_file);
    const new_file = try std.fs.path.join(alloc, &.{ outside_path, "new.txt" });
    defer alloc.free(new_file);

    const jailed: Workspace = .{ .io = std.testing.io, .dir = inside.dir, .root = root_path };
    try std.testing.expectError(error.OutsideWorkspace, jailed.resolve(alloc, ext_file));
    try std.testing.expectError(error.OutsideWorkspace, jailed.resolveTarget(alloc, new_file));

    const yolo: Workspace = .{ .io = std.testing.io, .dir = inside.dir, .root = root_path, .yolo = true };
    const resolved = try yolo.resolve(alloc, ext_file);
    defer alloc.free(resolved);
    try std.testing.expectEqualStrings(ext_file, resolved);
    const target = try yolo.resolveTarget(alloc, new_file);
    defer alloc.free(target.abs);
    try std.testing.expect(!target.exists);
    try std.testing.expectEqualStrings(new_file, target.abs);
}
