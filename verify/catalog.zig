//! The index as data, for the manifest runner: `app/catalog.json`, which
//! `make index` writes from `app/catalog.zig`. It turns a manifest model,
//! named by index entry or by path, into the file on disk that a gate reads.
//! Files live under the models root: `$NUCLIS_HOME/models` when that is an
//! absolute path, else `$HOME/.nuclis/models`. A manifest path spelled
//! `~/.nuclis/...` means the same root, so `NUCLIS_HOME` moves it too. Pure
//! `std.json`; it imports nothing of ours. Everything lives in the caller's arena.
const std = @import("std");
const json = std.json;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ;

/// Repository-relative.
pub const path = "app/catalog.json";
/// The index schema this reader knows; any other is refused.
pub const schema_version = 2;
const max_index_bytes = 4 << 20;
/// How the manifests spell the data root.
const home_prefix = "~/.nuclis/";

pub const Error = error{ UnknownSchema, InvalidIndex } || Allocator.Error;

pub const Catalog = struct {
    index: Value,

    /// Parses an index's text; refuses another schema.
    pub fn parse(arena: Allocator, text: []const u8) Error!Catalog {
        const index = json.parseFromSliceLeaky(Value, arena, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidIndex,
        };
        const version = field(index, "schema_version") orelse return error.UnknownSchema;
        if (version != .integer or version.integer != schema_version) return error.UnknownSchema;
        const list = field(index, "artifacts") orelse return error.InvalidIndex;
        if (list != .array) return error.InvalidIndex;
        return .{ .index = index };
    }

    /// `root/app/catalog.json`, or null when the tree has none.
    pub fn load(arena: Allocator, io: std.Io, root: []const u8) !?Catalog {
        const full = try std.fs.path.join(arena, &.{ root, path });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, arena, .limited(max_index_bytes)) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => |e| return e,
        };
        return try parse(arena, bytes);
    }

    /// The artifact named `name`, or null.
    pub fn artifact(c: Catalog, name: []const u8) ?Value {
        const list = field(c.index, "artifacts") orelse return null;
        if (list != .array) return null;
        for (list.array.items) |a| {
            if (std.mem.eql(u8, stringField(a, "name") orelse "", name)) return a;
        }
        return null;
    }

    /// The models-root-relative path of `name`'s file `selector`: `main`,
    /// `mmproj`, `draft` (the default variant, else the first), or
    /// `draft:<variant>`. Null when the entry or the file is unknown.
    pub fn local(c: Catalog, name: []const u8, selector: []const u8) ?[]const u8 {
        const a = c.artifact(name) orelse return null;
        const files = field(a, "files") orelse return null;
        if (files != .array) return null;
        const colon = std.mem.indexOfScalar(u8, selector, ':');
        const role = if (colon) |i| selector[0..i] else selector;
        const wanted: ?[]const u8 = if (colon) |i|
            selector[i + 1 ..]
        else if (std.mem.eql(u8, role, "draft"))
            stringField(field(a, "defaults") orelse .null, "draft")
        else
            null;
        var first: ?[]const u8 = null;
        for (files.array.items) |f| {
            if (!std.mem.eql(u8, stringField(f, "role") orelse "", role)) continue;
            const file = stringField(f, "local") orelse continue;
            if (first == null) first = file;
            if (wanted) |w| {
                const variant = stringField(f, "variant") orelse continue;
                if (std.mem.eql(u8, variant, w)) return file;
            }
        }
        return if (colon != null) null else first;
    }
};

fn field(v: Value, name: []const u8) ?Value {
    return switch (v) {
        .object => |o| o.get(name),
        else => null,
    };
}

fn stringField(v: Value, name: []const u8) ?[]const u8 {
    return switch (field(v, name) orelse return null) {
        .string => |s| s,
        else => null,
    };
}

/// The data root: `$NUCLIS_HOME` when absolute, else `$HOME/.nuclis`; null
/// when neither is set.
pub fn dataRoot(arena: Allocator, env: *const Environ.Map) Allocator.Error!?[]const u8 {
    if (env.get("NUCLIS_HOME")) |home| {
        if (std.fs.path.isAbsolute(home)) return home;
    }
    const user = env.get("HOME") orelse return null;
    return try std.fs.path.join(arena, &.{ user, ".nuclis" });
}

/// `<data root>/models`, or null without a data root.
pub fn modelsRoot(arena: Allocator, env: *const Environ.Map) Allocator.Error!?[]const u8 {
    const root = try dataRoot(arena, env) orelse return null;
    return try std.fs.path.join(arena, &.{ root, "models" });
}

/// A manifest `path` on disk: `~/.nuclis/...` under the data root, any
/// other `~/...` under `HOME`, an absolute path as written, a relative one
/// that exists under the repository `root` there, and any other relative
/// one under the models root.
pub fn resolvePath(arena: Allocator, io: std.Io, root: []const u8, env: *const Environ.Map, raw: []const u8) Allocator.Error![]const u8 {
    if (std.mem.startsWith(u8, raw, home_prefix)) {
        if (try dataRoot(arena, env)) |data| return std.fs.path.join(arena, &.{ data, raw[home_prefix.len..] });
        return raw;
    }
    if (std.mem.startsWith(u8, raw, "~/")) {
        const user = env.get("HOME") orelse return raw;
        return std.fs.path.join(arena, &.{ user, raw[2..] });
    }
    if (std.fs.path.isAbsolute(raw)) return raw;
    const in_tree = try std.fs.path.join(arena, &.{ root, raw });
    if (exists(io, in_tree)) return in_tree;
    const models = try modelsRoot(arena, env) orelse return in_tree;
    return std.fs.path.join(arena, &.{ models, raw });
}

/// What `resolveEntry` refuses.
pub const EntryError = error{ NoCatalog, UnknownEntry, UnknownFile, NoModelsRoot } || Allocator.Error;

/// The file `selector` of index entry `name` under the models root.
pub fn resolveEntry(arena: Allocator, catalog: ?Catalog, env: *const Environ.Map, name: []const u8, selector: []const u8) EntryError![]const u8 {
    const c = catalog orelse return error.NoCatalog;
    if (c.artifact(name) == null) return error.UnknownEntry;
    const file = c.local(name, selector) orelse return error.UnknownFile;
    const models = try modelsRoot(arena, env) orelse return error.NoModelsRoot;
    return std.fs.path.join(arena, &.{ models, file });
}

pub fn exists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

const testing = std.testing;

/// Two of the real index's shapes: an entry with a projector and a draft,
/// and one whose draft has variants and a default.
const sample =
    \\{"schema_version": 2, "artifacts": [
    \\ {"name": "gemma-4-e4b-qat", "role": "extra", "support": "verified", "defaults": {"draft": null}, "files": [
    \\  {"role": "main", "variant": null, "local": "unsloth/gemma-4-E4B-it-qat-GGUF/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf"},
    \\  {"role": "mmproj", "variant": null, "local": "unsloth/gemma-4-E4B-it-qat-GGUF/mmproj-BF16.gguf"},
    \\  {"role": "draft", "variant": null, "local": "unsloth/gemma-4-E4B-it-qat-GGUF/MTP/mtp-gemma-4-E4B-it-Q4_0.gguf"}]},
    \\ {"name": "inkling-2-mini", "role": "default", "support": "verified", "defaults": {"draft": "dspark"}, "files": [
    \\  {"role": "main", "variant": null, "local": "unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"},
    \\  {"role": "draft", "variant": "mtp", "local": "unsloth/Inkling-2-Mini-GGUF/mtp.gguf"},
    \\  {"role": "draft", "variant": "dspark", "local": "unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf"}]}
    \\]}
;

test "an entry's files resolve under NUCLIS_HOME, else HOME/.nuclis" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const c = try Catalog.parse(a, sample);
    var env: Environ.Map = .init(a);
    try env.put("HOME", "/h");
    try testing.expectEqualStrings(
        "/h/.nuclis/models/unsloth/gemma-4-E4B-it-qat-GGUF/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
        try resolveEntry(a, c, &env, "gemma-4-e4b-qat", "main"),
    );
    try env.put("NUCLIS_HOME", "/data/nuclis");
    try testing.expectEqualStrings(
        "/data/nuclis/models/unsloth/gemma-4-E4B-it-qat-GGUF/mmproj-BF16.gguf",
        try resolveEntry(a, c, &env, "gemma-4-e4b-qat", "mmproj"),
    );
    // A relative NUCLIS_HOME is not a data root.
    try env.put("NUCLIS_HOME", "relative/home");
    try testing.expectEqualStrings("/h/.nuclis", (try dataRoot(a, &env)).?);
}

test "draft selectors: the default variant, a named one, and the first" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const c = try Catalog.parse(a, sample);
    try testing.expectEqualStrings("unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf", c.local("inkling-2-mini", "draft").?);
    try testing.expectEqualStrings("unsloth/Inkling-2-Mini-GGUF/mtp.gguf", c.local("inkling-2-mini", "draft:mtp").?);
    try testing.expectEqualStrings("unsloth/gemma-4-E4B-it-qat-GGUF/MTP/mtp-gemma-4-E4B-it-Q4_0.gguf", c.local("gemma-4-e4b-qat", "draft").?);
    try testing.expect(c.local("inkling-2-mini", "draft:eagle") == null);
    try testing.expect(c.local("inkling-2-mini", "mmproj") == null);
    try testing.expect(c.local("absent", "main") == null);
}

test "unknown entries, files, and indexes are typed" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const c = try Catalog.parse(a, sample);
    var env: Environ.Map = .init(a);
    try testing.expectError(error.NoModelsRoot, resolveEntry(a, c, &env, "gemma-4-e4b-qat", "main"));
    try env.put("HOME", "/h");
    try testing.expectError(error.UnknownEntry, resolveEntry(a, c, &env, "absent", "main"));
    try testing.expectError(error.UnknownFile, resolveEntry(a, c, &env, "inkling-2-mini", "mmproj"));
    try testing.expectError(error.NoCatalog, resolveEntry(a, null, &env, "inkling-2-mini", "main"));
    try testing.expectError(error.UnknownSchema, Catalog.parse(a, "{\"schema_version\": 1, \"artifacts\": []}"));
    try testing.expectError(error.UnknownSchema, Catalog.parse(a, "{\"artifacts\": []}"));
    try testing.expectError(error.InvalidIndex, Catalog.parse(a, "{\"schema_version\": 2}"));
    try testing.expectError(error.InvalidIndex, Catalog.parse(a, "{not json"));
}

test "manifest paths: the data root, HOME, absolute, in the tree, and under the models root" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try tmp.dir.createDirPath(testing.io, "tests/fixtures");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "tests/fixtures/m.gguf", .data = "x" });
    const root = try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    var env: Environ.Map = .init(a);
    try env.put("HOME", "/h");
    const projector = "~/.nuclis/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf";
    try testing.expectEqualStrings("/h/.nuclis/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf", try resolvePath(a, testing.io, root, &env, projector));
    try env.put("NUCLIS_HOME", "/data/nuclis");
    try testing.expectEqualStrings("/data/nuclis/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf", try resolvePath(a, testing.io, root, &env, projector));
    try testing.expectEqualStrings("/h/elsewhere/m.gguf", try resolvePath(a, testing.io, root, &env, "~/elsewhere/m.gguf"));
    try testing.expectEqualStrings("/abs/m.gguf", try resolvePath(a, testing.io, root, &env, "/abs/m.gguf"));
    try testing.expectEqualStrings(try a.print("{s}/tests/fixtures/m.gguf", .{root}), try resolvePath(a, testing.io, root, &env, "tests/fixtures/m.gguf"));
    try testing.expectEqualStrings("/data/nuclis/models/unsloth/x/m.gguf", try resolvePath(a, testing.io, root, &env, "unsloth/x/m.gguf"));
}

test "the index loads from the tree, and a tree without one has none" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const root = try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    try testing.expect(try Catalog.load(a, testing.io, root) == null);
    try tmp.dir.createDirPath(testing.io, "app");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = path, .data = sample });
    const c = (try Catalog.load(a, testing.io, root)).?;
    try testing.expect(c.artifact("inkling-2-mini") != null);
}
