//! User-directory policy belongs to the application, not the inference library.
//! Pass environment values in as data so resolution can be tested without changing
//! the process environment or touching the user's filesystem.
const std = @import("std");
const catalog = @import("catalog.zig");
const config = @import("config.zig");
const sidecar_suffix = @import("registry.zig").sidecar_suffix;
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

/// The user's global skills directory (`$HOME/.agents/skills`), shared across
/// coding agents and independent of `NUCLIS_HOME`. Null when `home` is unset;
/// `InvalidHome` when `home` is empty or relative. Caller-owned storage.
pub fn globalSkillsPath(alloc: Allocator, home: ?[]const u8) !?[]u8 {
    const dir = home orelse return null;
    if (dir.len == 0 or !std.fs.path.isAbsolute(dir)) return error.InvalidHome;
    return try std.fs.path.join(alloc, &.{ dir, ".agents", "skills" });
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

/// `<root>/cache/kv`, ephemeral SSD-paged KV backing files (`SsdStore`).
/// Not created here. Caller-owned storage.
pub fn kvCachePath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, "cache", "kv" });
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

/// `<root>/loras`, the saved LoRA adapters (`<owner>/<repo>/<file>` for a
/// Hub download, any layout for a file put there by hand). Not created
/// here. Caller-owned storage.
pub fn lorasPath(alloc: Allocator, root_dir: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root_dir, loras_dir });
}

/// Directory levels below `<root>/loras` a bare adapter name is searched.
pub const max_lora_depth = 4;

/// The adapter file a `--lora` value or a `models.<name>.loras` path names:
/// an absolute or `./`/`../` path as given; a path that exists relative to
/// the working directory as given; else `<root>/loras/<ref>`. A bare name
/// (no `/`) that is not a file there is looked up below `<root>/loras` by
/// file name or by stem (`name` for `name.gguf`): one match is its path,
/// several are `AmbiguousLoraName`, none leaves `<root>/loras/<ref>` for
/// the open to report. A `..` segment cannot leave the directory
/// (`InvalidLoraPath`). Caller-owned storage.
pub fn loraPath(alloc: Allocator, io: std.Io, ref: []const u8, root_dir: ?[]const u8) ![]u8 {
    return loraPathFrom(alloc, io, .cwd(), ref, root_dir);
}

/// `loraPath` with `base` standing in for the working directory.
fn loraPathFrom(alloc: Allocator, io: std.Io, base: std.Io.Dir, ref: []const u8, root_dir: ?[]const u8) ![]u8 {
    if (ref.len == 0) return error.EmptyLoraPath;
    if (std.fs.path.isAbsolute(ref) or std.mem.startsWith(u8, ref, "./") or std.mem.startsWith(u8, ref, "../")) return alloc.dupe(u8, ref);
    // Only a regular file: `.` and `..` exist too, as directories.
    if (base.statFile(io, ref, .{})) |st| {
        if (st.kind == .file) return alloc.dupe(u8, ref);
    } else |_| {}
    const dir = root_dir orelse return error.MissingHome;
    var segments = std.mem.splitScalar(u8, ref, '/');
    while (segments.next()) |segment| if (std.mem.eql(u8, segment, "..")) return error.InvalidLoraPath;

    const loras = try lorasPath(alloc, dir);
    defer alloc.free(loras);
    const joined = try std.fs.path.join(alloc, &.{ loras, ref });
    errdefer alloc.free(joined);
    if (std.mem.indexOfScalar(u8, ref, '/') != null) return joined;
    if (std.Io.Dir.cwd().access(io, joined, .{})) |_| return joined else |_| {}

    var handle = std.Io.Dir.cwd().openDir(io, loras, .{ .iterate = true }) catch return joined;
    defer handle.close(io);
    var search: LoraSearch = .{ .name = ref };
    defer if (search.found) |f| alloc.free(f);
    try search.walk(alloc, io, handle, loras, 0);
    if (search.count > 1) return error.AmbiguousLoraName;
    const found = search.found orelse return joined;
    search.found = null;
    alloc.free(joined);
    return found;
}

/// A bounded walk of `<root>/loras` for `*.gguf` files named `name` or
/// `name.gguf`; hidden entries, partial downloads, and sidecars are skipped.
const LoraSearch = struct {
    name: []const u8,
    /// The first match's full path, owned.
    found: ?[]u8 = null,
    count: usize = 0,

    fn walk(self: *LoraSearch, alloc: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, depth: usize) !void {
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (!isListedLoraEntry(entry.name)) continue;
            switch (entry.kind) {
                .directory => {
                    if (depth + 1 > max_lora_depth) continue;
                    var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                    defer child.close(io);
                    const child_prefix = try std.fs.path.join(alloc, &.{ prefix, entry.name });
                    defer alloc.free(child_prefix);
                    try self.walk(alloc, io, child, child_prefix, depth + 1);
                },
                .file, .sym_link => {
                    if (!std.mem.endsWith(u8, entry.name, ".gguf")) continue;
                    const stem = entry.name[0 .. entry.name.len - ".gguf".len];
                    if (!std.mem.eql(u8, entry.name, self.name) and !std.mem.eql(u8, stem, self.name)) continue;
                    self.count += 1;
                    if (self.found == null) self.found = try std.fs.path.join(alloc, &.{ prefix, entry.name });
                },
                else => {},
            }
        }
    }
};

/// Whether a directory entry under `<root>/loras` is one a listing or a
/// name lookup considers: not hidden, not a `.partial` download, not a
/// provenance sidecar.
pub fn isListedLoraEntry(name: []const u8) bool {
    if (name.len == 0 or name[0] == '.') return false;
    return !std.mem.endsWith(u8, name, ".partial") and !std.mem.endsWith(u8, name, sidecar_suffix);
}

/// Named beside `config_file` so the layout is stated once.
pub const loras_dir = "loras";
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

test "adapter paths: given paths, the working directory, then <root>/loras" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root_dir);
    try tmp.dir.createDirPath(io, "loras/owner/repo");
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/owner/repo/style.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/top.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/owner/repo/style.gguf.nuclis.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/owner/repo/half.gguf.partial", .data = "GG" });
    try tmp.dir.writeFile(io, .{ .sub_path = "here.gguf", .data = "GGUF" });

    const Case = struct { ref: []const u8, want: []const u8 };
    const loras = try lorasPath(alloc, root_dir);
    defer alloc.free(loras);
    const style = try std.fs.path.join(alloc, &.{ loras, "owner/repo/style.gguf" });
    defer alloc.free(style);
    const top = try std.fs.path.join(alloc, &.{ loras, "top.gguf" });
    defer alloc.free(top);
    const missing = try std.fs.path.join(alloc, &.{ loras, "nothing" });
    defer alloc.free(missing);
    const partial = try std.fs.path.join(alloc, &.{ loras, "half.gguf.partial" });
    defer alloc.free(partial);
    const cases = [_]Case{
        // Given as paths: returned untouched, no root needed.
        .{ .ref = "/abs/a.gguf", .want = "/abs/a.gguf" },
        .{ .ref = "./rel.gguf", .want = "./rel.gguf" },
        .{ .ref = "../up.gguf", .want = "../up.gguf" },
        // An existing file relative to the working directory.
        .{ .ref = "here.gguf", .want = "here.gguf" },
        // A subpath under <root>/loras, existing or not.
        .{ .ref = "owner/repo/style.gguf", .want = style },
        // A file directly in <root>/loras.
        .{ .ref = "top.gguf", .want = top },
        // A unique file name or stem found below <root>/loras.
        .{ .ref = "style.gguf", .want = style },
        .{ .ref = "style", .want = style },
        .{ .ref = "top", .want = top },
        // No match: the joined path, for the open to report.
        .{ .ref = "nothing", .want = missing },
        // A partial download is never a match.
        .{ .ref = "half.gguf.partial", .want = partial },
    };
    for (cases) |case| {
        const got = try loraPathFrom(alloc, io, tmp.dir, case.ref, root_dir);
        defer alloc.free(got);
        try std.testing.expectEqualStrings(case.want, got);
    }

    try std.testing.expectError(error.EmptyLoraPath, loraPathFrom(alloc, io, tmp.dir, "", root_dir));
    try std.testing.expectError(error.MissingHome, loraPathFrom(alloc, io, tmp.dir, "style", null));
    try std.testing.expectError(error.InvalidLoraPath, loraPathFrom(alloc, io, tmp.dir, "owner/../../x.gguf", root_dir));
    try std.testing.expectError(error.InvalidLoraPath, loraPathFrom(alloc, io, tmp.dir, "..", root_dir));

    // The same stem in two repositories is ambiguous.
    try tmp.dir.createDirPath(io, "loras/other/repo");
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/other/repo/style.gguf", .data = "GGUF" });
    try std.testing.expectError(error.AmbiguousLoraName, loraPathFrom(alloc, io, tmp.dir, "style", root_dir));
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

test "resolve the global skills directory from HOME" {
    const alloc = std.testing.allocator;
    const dir = (try globalSkillsPath(alloc, "/users/example")).?;
    defer alloc.free(dir);
    try std.testing.expectEqualStrings("/users/example/.agents/skills", dir);
    try std.testing.expect((try globalSkillsPath(alloc, null)) == null);
    try std.testing.expectError(error.InvalidHome, globalSkillsPath(alloc, ""));
    try std.testing.expectError(error.InvalidHome, globalSkillsPath(alloc, "relative"));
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
