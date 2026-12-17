//! User-directory policy belongs to the application, not the inference library.
//! Pass environment values in as data so resolution can be tested without changing
//! the process environment or touching the user's filesystem.
const std = @import("std");
const catalog = @import("catalog.zig");
const config = @import("config.zig");
const Allocator = std.mem.Allocator;

pub const config_file = "nuclis.json";

/// The user root: `NUCLIS_HOME` when set (absolute, non-empty), else
/// `$HOME/.nuclis`. Null when neither variable is set; commands that need
/// the root then fail with `MissingHome`, while an explicit `--model` still
/// works. Caller-owned storage.
pub fn root(alloc: Allocator, override: ?[]const u8, home: ?[]const u8) !?[]u8 {
    if (override) |dir| {
        if (dir.len == 0 or !std.fs.path.isAbsolute(dir)) return error.InvalidNuclisHome;
        return try alloc.dupe(u8, dir);
    }
    const dir = home orelse return null;
    if (dir.len == 0 or !std.fs.path.isAbsolute(dir)) return error.InvalidHome;
    return try std.fs.path.join(alloc, &.{ dir, ".nuclis" });
}

/// `<root>/nuclis.json`. Caller-owned storage.
pub fn configPath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, config_file });
}

/// The agent's data root, `<root>/agent`, optionally joined with a relative
/// path inside it (`"history.jsonl"`, `"sessions"`, `"exports"`; see
/// docs/spec.md § Sessions and storage). Nothing here creates a
/// directory: the caller decides when the agent's state is written, so a
/// command that never stores anything leaves the filesystem untouched.
/// Caller-owned storage.
pub fn agentPath(alloc: Allocator, root_dir: []const u8, inside: ?[]const u8) ![]u8 {
    const relative = inside orelse return std.fs.path.join(alloc, &.{ root_dir, agent_dir });
    if (relative.len == 0 or std.fs.path.isAbsolute(relative)) return error.InvalidAgentPath;
    return std.fs.path.join(alloc, &.{ root_dir, agent_dir, relative });
}

/// `<root>/cache/prefix`, the agent's saved model states (`completer/cache.zig`).
/// Not created here. Caller-owned storage.
pub fn prefixCachePath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, "cache", "prefix" });
}

/// `<root>/cache/memory.json`, what each model counted against `nuclis
/// serve`'s budget once open (`api/memory.zig`). Caller-owned storage.
pub fn memoryRecordPath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, "cache", "memory.json" });
}

/// `<root>/voices`, the saved voices (`voices.zig`). Not created here.
/// Caller-owned storage.
pub fn voicesPath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, "voices" });
}

/// Named beside `config_file` so the layout is stated once.
pub const agent_dir = "agent";
pub const history_file = "history.jsonl";
pub const sessions_dir = "sessions";
pub const exports_dir = "exports";

/// The model file to open. `explicit` (a `--model` flag) or, without it,
/// `configured` (the file's `engine.model`) is tried in order as a
/// registry entry name (`registry`, the file's `models` map: its `path`
/// under `<root>/models` unless absolute, or `<root>/models/<repo>/<file>`),
/// as a catalogue name (`qwen4-35b-a3b` → the entry's file under
/// `<root>/models`), and last as a path: an explicit value is a path as
/// given, relative to the working directory like any command-line path
/// and needing no root, and a configured value resolves against
/// `<root>/models` unless it is absolute. Caller-owned storage.
pub fn modelPath(alloc: Allocator, explicit: ?[]const u8, configured: []const u8, root_dir: ?[]const u8, registry: config.Models) ![]u8 {
    const value = explicit orelse configured;
    if (value.len == 0) return error.EmptyModelPath;
    // An entry that locates nothing is overrides on the catalogue model of
    // the same name, which the next step finds.
    if (registry.find(value)) |entry| located: {
        if (entry.path) |path| {
            if (std.fs.path.isAbsolute(path)) return alloc.dupe(u8, path);
            const dir = root_dir orelse return error.MissingHome;
            return std.fs.path.join(alloc, &.{ dir, "models", path });
        }
        const repo = entry.repo orelse break :located;
        const file = entry.file orelse break :located;
        const dir = root_dir orelse return error.MissingHome;
        return std.fs.path.join(alloc, &.{ dir, "models", repo, file });
    }
    if (catalog.find(value)) |entry| {
        const dir = root_dir orelse return error.MissingHome;
        const models = try std.fs.path.join(alloc, &.{ dir, "models" });
        defer alloc.free(models);
        return catalog.localPath(alloc, models, entry, entry.main());
    }
    if (explicit != null or std.fs.path.isAbsolute(value)) return alloc.dupe(u8, value);
    const dir = root_dir orelse return error.MissingHome;
    return std.fs.path.join(alloc, &.{ dir, "models", value });
}

/// The registry entry whose model file is the absolute `path`, so a model
/// named by its file still gets its entry's settings (its drafter, effort,
/// budgets). Null for a relative path, a name the registry or catalogue
/// already knows, or a file no entry locates. Borrows the registry's name.
pub fn registryName(alloc: Allocator, path: []const u8, root_dir: ?[]const u8, registry: config.Models) !?[]const u8 {
    if (!std.fs.path.isAbsolute(path) or registry.find(path) != null or catalog.find(path) != null) return null;
    const wanted = try std.fs.path.resolve(alloc, &.{path});
    defer alloc.free(wanted);
    for (registry.entries) |named| {
        const located = modelPath(alloc, named.name, "", root_dir, registry) catch continue;
        defer alloc.free(located);
        if (!std.fs.path.isAbsolute(located)) continue;
        const candidate = try std.fs.path.resolve(alloc, &.{located});
        defer alloc.free(candidate);
        if (std.mem.eql(u8, candidate, wanted)) return named.name;
    }
    return null;
}

/// The `--model` value that opens `path` with its entry's settings (drafter,
/// draft length, sampling): the name a `/model` switch recorded, the registry
/// entry, or the index artifact, whichever locates exactly this file; else
/// the path. Owned.
pub fn modelArgFor(alloc: Allocator, path: []const u8, recorded: ?[]const u8, root_dir: ?[]const u8, registry: config.Models) ![]u8 {
    const candidates = [_]?[]const u8{ recorded, try registryName(alloc, path, root_dir, registry), if (catalog.ofPath(path)) |a| a.name else null };
    for (candidates) |candidate| if (candidate) |name| {
        const located = modelPath(alloc, name, "", root_dir, registry) catch continue;
        defer alloc.free(located);
        if (std.mem.eql(u8, located, path)) return alloc.dupe(u8, name);
    };
    return alloc.dupe(u8, path);
}

test "a session's model file is reopened by the name that locates exactly it" {
    const alloc = std.testing.allocator;
    const entries = [_]config.NamedModel{
        .{ .name = "qwen", .entry = .{ .repo = "o/r", .file = "q.gguf" } },
        .{ .name = "other-quant", .entry = .{ .repo = "o/r", .file = "q8.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    const cases = [_]struct { path: []const u8, recorded: ?[]const u8, want: []const u8 }{
        // The registry entry that locates the file.
        .{ .path = "/root/models/o/r/q.gguf", .recorded = null, .want = "qwen" },
        // A recorded name wins when it locates the same file.
        .{ .path = "/root/models/o/r/q8.gguf", .recorded = "other-quant", .want = "other-quant" },
        // A recorded name that now locates another file is not used.
        .{ .path = "/root/models/o/r/q.gguf", .recorded = "other-quant", .want = "qwen" },
        // No entry locates it: the path itself.
        .{ .path = "/elsewhere/x.gguf", .recorded = null, .want = "/elsewhere/x.gguf" },
    };
    for (cases) |case| {
        const got = try modelArgFor(alloc, case.path, case.recorded, "/root", registry);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(case.want, got);
    }
}

test "a model file named by path finds the registry entry that locates it" {
    const alloc = std.testing.allocator;
    const entries = [_]config.NamedModel{
        .{ .name = "qwen", .entry = .{ .repo = "o/r", .file = "q.gguf" } },
        .{ .name = "local", .entry = .{ .path = "/abs/l.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    try std.testing.expectEqualStrings("qwen", (try registryName(alloc, "/root/models/o/r/q.gguf", "/root", registry)).?);
    try std.testing.expectEqualStrings("qwen", (try registryName(alloc, "/root/models/o/r/../r/q.gguf", "/root", registry)).?);
    try std.testing.expectEqualStrings("local", (try registryName(alloc, "/abs/l.gguf", "/root", registry)).?);
    try std.testing.expect((try registryName(alloc, "/root/models/other.gguf", "/root", registry)) == null);
    try std.testing.expect((try registryName(alloc, "models/o/r/q.gguf", "/root", registry)) == null);
    try std.testing.expect((try registryName(alloc, "/root/models/o/r/q.gguf", null, registry)) == null);
}

test "explicit model path takes precedence without needing a root" {
    const path = try modelPath(std.testing.allocator, "relative.gguf", "qwen/x.gguf", null, .{});
    defer std.testing.allocator.free(path);
    try std.testing.expectEqualStrings("relative.gguf", path);
    try std.testing.expectError(error.EmptyModelPath, modelPath(std.testing.allocator, "", "qwen/x.gguf", "/r", .{}));
    try std.testing.expectError(error.MissingHome, modelPath(std.testing.allocator, null, "qwen/x.gguf", null, .{}));
}

test "resolve the root from HOME or the override" {
    const alloc = std.testing.allocator;
    const normal = (try root(alloc, null, "/users/example")).?;
    defer alloc.free(normal);
    try std.testing.expectEqualStrings("/users/example/.nuclis", normal);
    const alternate = (try root(alloc, "/tmp/nuclis", "/users/example")).?;
    defer alloc.free(alternate);
    try std.testing.expectEqualStrings("/tmp/nuclis", alternate);
    try std.testing.expect((try root(alloc, null, null)) == null);
    try std.testing.expectError(error.InvalidNuclisHome, root(alloc, "", null));
    try std.testing.expectError(error.InvalidNuclisHome, root(alloc, "relative", null));
    try std.testing.expectError(error.InvalidHome, root(alloc, null, "relative"));
    const settings_path = try configPath(alloc, normal);
    defer alloc.free(settings_path);
    try std.testing.expectEqualStrings("/users/example/.nuclis/nuclis.json", settings_path);
}

test "the agent's data root is <root>/agent, with its files inside it" {
    const alloc = std.testing.allocator;
    const dir = try agentPath(alloc, "/users/example/.nuclis", null);
    defer alloc.free(dir);
    try std.testing.expectEqualStrings("/users/example/.nuclis/agent", dir);
    const history = try agentPath(alloc, "/users/example/.nuclis", history_file);
    defer alloc.free(history);
    try std.testing.expectEqualStrings("/users/example/.nuclis/agent/history.jsonl", history);
    const sessions = try agentPath(alloc, "/users/example/.nuclis", sessions_dir);
    defer alloc.free(sessions);
    try std.testing.expectEqualStrings("/users/example/.nuclis/agent/sessions", sessions);
    // The root is the only place the agent writes: an absolute or empty
    // inner path is a caller mistake, not a path outside the root.
    try std.testing.expectError(error.InvalidAgentPath, agentPath(alloc, "/r", "/etc/passwd"));
    try std.testing.expectError(error.InvalidAgentPath, agentPath(alloc, "/r", ""));
}

test "catalogue names resolve to the entry's file under <root>/models, flagged or configured" {
    const alloc = std.testing.allocator;
    const flagged = try modelPath(alloc, "qwen4-35b-a3b", "other.gguf", "/tmp/nuclis", .{});
    defer alloc.free(flagged);
    try std.testing.expectEqualStrings("/tmp/nuclis/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", flagged);
    const configured = try modelPath(alloc, null, "qwen4-35b-a3b", "/tmp/nuclis", .{});
    defer alloc.free(configured);
    try std.testing.expectEqualStrings(flagged, configured);
    try std.testing.expectError(error.MissingHome, modelPath(alloc, "qwen4-35b-a3b", "x", null, .{}));
    try std.testing.expectError(error.MissingHome, modelPath(alloc, null, "qwen4-35b-a3b", null, .{}));
}

test "configured model names resolve under <root>/models unless absolute" {
    const alloc = std.testing.allocator;
    const relative = try modelPath(alloc, null, "qwen/x.gguf", "/tmp/nuclis", .{});
    defer alloc.free(relative);
    try std.testing.expectEqualStrings("/tmp/nuclis/models/qwen/x.gguf", relative);
    const absolute = try modelPath(alloc, null, "/models/y.gguf", "/tmp/nuclis", .{});
    defer alloc.free(absolute);
    try std.testing.expectEqualStrings("/models/y.gguf", absolute);
    try std.testing.expectError(error.EmptyModelPath, modelPath(alloc, null, "", "/tmp/nuclis", .{}));
}

test "registry entries resolve before the catalogue and before paths" {
    const alloc = std.testing.allocator;
    const entries = [_]config.NamedModel{
        .{ .name = "gemma", .entry = .{ .repo = "unsloth/gemma-4-E4B-it-GGUF", .file = "g.gguf" } },
        .{ .name = "rel", .entry = .{ .path = "custom/m.gguf" } },
        .{ .name = "abs", .entry = .{ .path = "/scratch/m.gguf" } },
        // Shadows the catalogue name on purpose: the file wins.
        .{ .name = "qwen4-35b-a3b", .entry = .{ .path = "mine/q.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    const by_repo = try modelPath(alloc, null, "gemma", "/tmp/nuclis", registry);
    defer alloc.free(by_repo);
    try std.testing.expectEqualStrings("/tmp/nuclis/models/unsloth/gemma-4-E4B-it-GGUF/g.gguf", by_repo);
    const relative = try modelPath(alloc, "rel", "x", "/tmp/nuclis", registry);
    defer alloc.free(relative);
    try std.testing.expectEqualStrings("/tmp/nuclis/models/custom/m.gguf", relative);
    const absolute = try modelPath(alloc, null, "abs", null, registry);
    defer alloc.free(absolute);
    try std.testing.expectEqualStrings("/scratch/m.gguf", absolute);
    const shadowed = try modelPath(alloc, null, "qwen4-35b-a3b", "/tmp/nuclis", registry);
    defer alloc.free(shadowed);
    try std.testing.expectEqualStrings("/tmp/nuclis/models/mine/q.gguf", shadowed);
    try std.testing.expectError(error.MissingHome, modelPath(alloc, "gemma", "x", null, registry));
    try std.testing.expectError(error.MissingHome, modelPath(alloc, "rel", "x", null, registry));
    // A name the registry does not know falls through to the catalogue, then to a path.
    const fallthrough = try modelPath(alloc, "other.gguf", "x", "/tmp/nuclis", registry);
    defer alloc.free(fallthrough);
    try std.testing.expectEqualStrings("other.gguf", fallthrough);
}

test "an entry of overrides on a catalogue model resolves to the catalogue's file" {
    const alloc = std.testing.allocator;
    const entries = [_]config.NamedModel{.{ .name = "qwen4-35b-a3b", .entry = .{ .ctx_size = 16384 } }};
    const registry: config.Models = .{ .entries = &entries };
    const overridden = try modelPath(alloc, null, "qwen4-35b-a3b", "/tmp/nuclis", registry);
    defer alloc.free(overridden);
    const plain = try modelPath(alloc, null, "qwen4-35b-a3b", "/tmp/nuclis", .{});
    defer alloc.free(plain);
    try std.testing.expectEqualStrings(plain, overridden);
    // The file is still found by its path, under the entry's name.
    try std.testing.expectEqualStrings("qwen4-35b-a3b", (try registryName(alloc, plain, "/tmp/nuclis", registry)) orelse "");
}
