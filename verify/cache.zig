//! Remembered passes. A pass is stored under the main checkout's
//! `.zig-cache/gates/` (shared by its worktrees, never the user's data root)
//! by a key over everything the gate's result depends on: its definition and
//! models, the compiler and optimize mode, the build files, the runner and
//! the shared scripts, the shared engine and the gate's family (or the
//! server and the application), its fixture, and its model files' identity.
//! Only passes are stored; a failure or a skip always runs again.
//! `times.json` beside it holds each gate's last seconds.
const std = @import("std");
const json = std.json;
const manifest = @import("manifest.zig");
const select = @import("select.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Gate = manifest.Gate;

pub const Key = [Sha256.digest_length * 2]u8;

/// Passes kept; the oldest go first.
const max_passes = 4096;
const max_store_bytes = 64 << 20;
/// A key input past this is not source.
const max_file_bytes = 1 << 30;
const max_files = 1 << 16;

/// `<main_root>/.zig-cache/gates`.
pub fn directory(arena: Allocator, main_root: []const u8) Allocator.Error![]const u8 {
    return std.fs.path.join(arena, &.{ main_root, ".zig-cache", "gates" });
}

/// A key input file: its digest, or null when it is absent.
pub const FileDigest = struct {
    path: []const u8,
    digest: ?[Sha256.digest_length]u8,
};

/// The gate's definition and its models, as a key input.
pub fn canonicalGate(arena: Allocator, gate: *const Gate) Allocator.Error![]const u8 {
    const Canonical = struct {
        family: []const u8,
        spec: manifest.GateSpec,
        model: ?manifest.ModelRef,
        draft_model: ?manifest.ModelRef,
        mmproj: ?manifest.ModelRef,
    };
    const value: Canonical = .{
        .family = gate.family,
        .spec = gate.spec.*,
        .model = if (gate.model) |m| m.* else null,
        .draft_model = if (gate.draft_model) |m| m.* else null,
        .mmproj = if (gate.mmproj) |m| m.* else null,
    };
    var out: std.Io.Writer.Allocating = .init(arena);
    json.Stringify.value(value, .{}, &out.writer) catch return error.OutOfMemory;
    return out.written();
}

/// Repository-relative files and directories a gate's result depends on;
/// a directory stands for every file beneath it.
pub fn keyRoots(arena: Allocator, gate: *const Gate) Allocator.Error![]const []const u8 {
    var roots: std.ArrayList([]const u8) = .empty;
    try roots.appendSlice(arena, &.{ "build.zig", "build.zig.zon" });
    try roots.appendSlice(arena, &select.shared_engine);
    if (std.mem.eql(u8, gate.family, select.server_family)) {
        try roots.appendSlice(arena, &select.application);
    } else {
        try roots.append(arena, try arena.print("{s}/{s}/", .{ manifest.families_dir, gate.family }));
    }
    if (gate.spec.fixture) |fixture| try roots.append(arena, fixture);
    return roots.items;
}

/// Every key input file under `root`, sorted: the roots `keyRoots` names,
/// plus `verify/*.zig` and `scripts/lib/*.py`.
pub fn keyFiles(arena: Allocator, io: std.Io, root: []const u8, gate: *const Gate) ![]const []const u8 {
    var files: std.ArrayList([]const u8) = .empty;
    try listShallow(arena, io, root, "verify", ".zig", &files);
    try listShallow(arena, io, root, "inference/checks", ".zig", &files);
    try listShallow(arena, io, root, "scripts/lib", ".py", &files);
    for (try keyRoots(arena, gate)) |entry| {
        const trimmed = if (std.mem.endsWith(u8, entry, "/")) entry[0 .. entry.len - 1] else entry;
        const full = try std.fs.path.join(arena, &.{ root, trimmed });
        const stat = std.Io.Dir.cwd().statFile(io, full, .{}) catch |err| switch (err) {
            // Absent now is a state too: it still enters the key, by name.
            error.FileNotFound => {
                try files.append(arena, trimmed);
                continue;
            },
            else => |e| return e,
        };
        if (stat.kind == .directory) {
            try listDeep(arena, io, root, trimmed, &files);
        } else {
            try files.append(arena, trimmed);
        }
        if (files.items.len > max_files) return error.TooManyFiles;
    }
    std.mem.sort([]const u8, files.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return files.items;
}

/// The files of `root/sub` (not its subdirectories) ending in `ext`.
fn listShallow(arena: Allocator, io: std.Io, root: []const u8, sub: []const u8, ext: []const u8, out: *std.ArrayList([]const u8)) !void {
    const full = try std.fs.path.join(arena, &.{ root, sub });
    var dir = std.Io.Dir.cwd().openDir(io, full, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound => return,
        else => |e| return e,
    };
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ext)) continue;
        try out.append(arena, try std.fs.path.join(arena, &.{ sub, entry.name }));
    }
}

/// Every file beneath `root/sub`, as `sub/...`.
fn listDeep(arena: Allocator, io: std.Io, root: []const u8, sub: []const u8, out: *std.ArrayList([]const u8)) !void {
    const full = try std.fs.path.join(arena, &.{ root, sub });
    var dir = try std.Io.Dir.cwd().openDir(io, full, .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(arena);
    defer walker.deinit();
    while (try walker.next(io)) |entry| {
        if (entry.kind == .directory) continue;
        if (out.items.len > max_files) return error.TooManyFiles;
        try out.append(arena, try std.fs.path.join(arena, &.{ sub, entry.path }));
    }
}

/// Each of `paths` (under `root`) with its contents' SHA-256; read through `gpa`.
pub fn digestFiles(arena: Allocator, gpa: Allocator, io: std.Io, root: []const u8, paths: []const []const u8) ![]const FileDigest {
    const out = try arena.alloc(FileDigest, paths.len);
    for (paths, out) |path, *digest| {
        digest.* = .{ .path = path, .digest = null };
        const full = try std.fs.path.join(arena, &.{ root, path });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, gpa, .limited(max_file_bytes)) catch |err| switch (err) {
            error.FileNotFound => continue,
            error.StreamTooLong => return error.KeyInputTooLarge,
            else => |e| return e,
        };
        defer gpa.free(bytes);
        var hash: [Sha256.digest_length]u8 = undefined;
        Sha256.hash(bytes, &hash, .{});
        digest.digest = hash;
    }
    return out;
}

pub const KeyInputs = struct {
    /// `canonicalGate`.
    gate: []const u8,
    /// `zig version`.
    toolchain: []const u8,
    optimize: []const u8,
    /// Sorted by path.
    files: []const FileDigest,
    /// `modelIdentity`.
    model_identity: []const u8,
};

/// The pass key over `inputs`; each part is length-delimited, so no two
/// different inputs share a byte stream.
pub fn hashKey(inputs: KeyInputs) Key {
    var hasher = Sha256.init(.{});
    for ([_][]const u8{ inputs.gate, inputs.toolchain, inputs.optimize, inputs.model_identity }) |part| {
        update(&hasher, part);
    }
    for (inputs.files) |file| {
        update(&hasher, file.path);
        if (file.digest) |digest| {
            hasher.update(&.{1});
            hasher.update(&digest);
        } else {
            hasher.update(&.{0});
        }
    }
    return std.fmt.bytesToHex(hasher.finalResult(), .lower);
}

fn update(hasher: *Sha256, part: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, part.len, .little);
    hasher.update(&len);
    hasher.update(part);
}

/// The key of `gate` as the tree under `root` stands.
pub fn computeKey(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    root: []const u8,
    gate: *const Gate,
    toolchain: []const u8,
    optimize: []const u8,
    model_identity: []const u8,
) !Key {
    const paths = try keyFiles(arena, io, root, gate);
    return hashKey(.{
        .gate = try canonicalGate(arena, gate),
        .toolchain = toolchain,
        .optimize = optimize,
        .files = try digestFiles(arena, gpa, io, root, paths),
        .model_identity = model_identity,
    });
}

/// `~/` expanded against `HOME`; anything else unchanged.
pub fn expandUser(arena: Allocator, path: []const u8, env: *const std.process.Environ.Map) Allocator.Error![]const u8 {
    if (!std.mem.startsWith(u8, path, "~/")) return path;
    const home = env.get("HOME") orelse return path;
    return std.fs.path.join(arena, &.{ home, path[2..] });
}

/// Path, size, and mtime of each model file the gate names; a model named
/// by its index name counts by that name.
pub fn modelIdentity(arena: Allocator, io: std.Io, gate: *const Gate, env: *const std.process.Environ.Map) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for ([_]?*const manifest.ModelRef{ gate.model, gate.draft_model, gate.mmproj }) |maybe| {
        const model = maybe orelse continue;
        if (model.path) |raw| {
            const path = try expandUser(arena, raw, env);
            if (std.Io.Dir.cwd().statFile(io, path, .{})) |stat| {
                try out.appendSlice(arena, try arena.print("{s} {d} {d}\n", .{ path, stat.size, stat.mtime.nanoseconds }));
            } else |_| {
                try out.appendSlice(arena, try arena.print("{s} absent\n", .{path}));
            }
        } else if (model.catalog) |name| {
            try out.appendSlice(arena, try arena.print("catalog:{s}\n", .{name}));
        }
    }
    return out.items;
}

pub const Pass = struct {
    gate: []const u8,
    revision: []const u8,
    seconds: f64,
};

fn readJson(arena: Allocator, io: std.Io, path: []const u8) ?json.Value {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(max_store_bytes)) catch return null;
    return json.parseFromSliceLeaky(json.Value, arena, bytes, .{}) catch null;
}

/// Replaces `path` whole, so a reader never sees half a file.
fn writeAtomic(io: std.Io, path: []const u8, bytes: []const u8) !void {
    var file = try std.Io.Dir.cwd().createFileAtomic(io, path, .{ .make_path = true, .replace = true });
    defer file.deinit(io);
    try file.file.writeStreamingAll(io, bytes);
    try file.replace(io);
}

fn number(value: json.Value) ?f64 {
    return switch (value) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

pub const Passes = struct {
    path: []const u8,
    /// Insertion order is age.
    entries: std.array_hash_map.String(Pass) = .empty,

    /// What `dir/passes.json` holds; a missing or corrupt store reads as empty.
    pub fn load(arena: Allocator, io: std.Io, dir: []const u8) Allocator.Error!Passes {
        var passes: Passes = .{ .path = try std.fs.path.join(arena, &.{ dir, "passes.json" }) };
        const doc = readJson(arena, io, passes.path) orelse return passes;
        if (doc != .object) return passes;
        const stored = doc.object.get("passes") orelse return passes;
        if (stored != .object) return passes;
        for (stored.object.keys(), stored.object.values()) |hex, entry| {
            if (entry != .object) continue;
            const gate = entry.object.get("gate") orelse continue;
            const revision = entry.object.get("revision") orelse continue;
            const seconds = number(entry.object.get("seconds") orelse continue) orelse continue;
            if (gate != .string or revision != .string) continue;
            try passes.entries.put(arena, hex, .{ .gate = gate.string, .revision = revision.string, .seconds = seconds });
        }
        return passes;
    }

    pub fn get(passes: *const Passes, key: []const u8) ?Pass {
        return passes.entries.get(key);
    }

    pub fn put(passes: *Passes, arena: Allocator, key: []const u8, pass: Pass) Allocator.Error!void {
        try passes.entries.put(arena, try arena.dupe(u8, key), pass);
    }

    /// Merges into what is on disk, because another worktree may share the
    /// store, keeps the newest `max_passes`, and writes atomically.
    pub fn save(passes: *const Passes, arena: Allocator, io: std.Io) !void {
        const dir = std.fs.path.dirname(passes.path) orelse ".";
        var merged = try load(arena, io, dir);
        for (passes.entries.keys(), passes.entries.values()) |key, pass| {
            _ = merged.entries.orderedRemove(key);
            try merged.entries.put(arena, key, pass);
        }
        const keys = merged.entries.keys();
        const first = keys.len -| max_passes;
        var out: std.Io.Writer.Allocating = .init(arena);
        var w: json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_1 } };
        try w.beginObject();
        try w.objectField("passes");
        try w.beginObject();
        for (keys[first..], merged.entries.values()[first..]) |key, pass| {
            try w.objectField(key);
            try w.write(pass);
        }
        try w.endObject();
        try w.endObject();
        try out.writer.writeByte('\n');
        try writeAtomic(io, passes.path, out.written());
    }
};

/// A gate's name and its seconds.
pub const Seconds = struct { []const u8, f64 };

pub const TimesFile = struct {
    path: []const u8,
    times: std.array_hash_map.String(f64) = .empty,

    pub fn load(arena: Allocator, io: std.Io, dir: []const u8) Allocator.Error!TimesFile {
        var file: TimesFile = .{ .path = try std.fs.path.join(arena, &.{ dir, "times.json" }) };
        const doc = readJson(arena, io, file.path) orelse return file;
        if (doc != .object) return file;
        for (doc.object.keys(), doc.object.values()) |name, value| {
            try file.times.put(arena, name, number(value) orelse continue);
        }
        return file;
    }

    /// Merges `seconds` over what is on disk and writes, sorted by name.
    pub fn save(file: *const TimesFile, arena: Allocator, io: std.Io, seconds: []const Seconds) !void {
        const dir = std.fs.path.dirname(file.path) orelse ".";
        var merged = try load(arena, io, dir);
        for (seconds) |entry| try merged.times.put(arena, entry[0], @round(entry[1] * 10) / 10);
        const names = try arena.dupe([]const u8, merged.times.keys());
        std.mem.sort([]const u8, names, {}, struct {
            fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lessThan);
        var out: std.Io.Writer.Allocating = .init(arena);
        var w: json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_1 } };
        try w.beginObject();
        for (names) |name| {
            try w.objectField(name);
            try w.write(merged.times.get(name) orelse continue);
        }
        try w.endObject();
        try out.writer.writeByte('\n');
        try writeAtomic(io, file.path, out.written());
    }
};

const testing = std.testing;

test "the store lives under the main checkout's .zig-cache/gates" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectEqualStrings("/src/nuclis/.zig-cache/gates", try directory(a, "/src/nuclis"));
}

const Tree = struct {
    tmp: testing.TmpDir,
    state: std.heap.ArenaAllocator,
    root: []const u8,

    const files = [_]struct { []const u8, []const u8 }{
        .{ "build.zig", "build" },
        .{ "build.zig.zon", "zon" },
        .{ "verify/run.zig", "run" },
        .{ "verify/notes.md", "not zig" },
        .{ "scripts/lib/serve.py", "serve" },
        .{ "inference/src/core/tensor.zig", "tensor" },
        .{ "inference/src/families/tiny/model.zig", "tiny" },
        .{ "inference/src/families/other/model.zig", "other" },
        .{ "fx/trace/logits.f32", "logits" },
        .{ "docs/spec.md", "spec" },
        .{ "server/http.zig", "http" },
    };

    fn init() !Tree {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var state: std.heap.ArenaAllocator = .init(testing.allocator);
        errdefer state.deinit();
        for (files) |file| try write(tmp.dir, file[0], file[1]);
        const root = try state.allocator().print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .state = state, .root = root };
    }

    fn write(dir: std.Io.Dir, path: []const u8, data: []const u8) !void {
        if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(testing.io, parent);
        try dir.writeFile(testing.io, .{ .sub_path = path, .data = data });
    }

    fn deinit(t: *Tree) void {
        t.state.deinit();
        t.tmp.cleanup();
    }

    fn key(t: *Tree, gate: *const Gate) !Key {
        return computeKey(t.state.allocator(), testing.allocator, testing.io, t.root, gate, "0.17.1", "ReleaseSafe", "");
    }
};

const tiny_spec: manifest.GateSpec = .{ .template = .trace, .model = "m", .fixture = "fx/trace" };
const tiny_gate: Gate = .{ .name = "tiny-trace-metal", .family = "tiny", .manifest = "", .spec = &tiny_spec };

test "the key follows the runner, the shared scripts, the engine, the family, and the fixture" {
    var t: Tree = try .init();
    defer t.deinit();
    const base = try t.key(&tiny_gate);
    try testing.expectEqualStrings(&base, &try t.key(&tiny_gate));

    const moving = [_][]const u8{
        "verify/run.zig",
        "verify/new.zig",
        "scripts/lib/serve.py",
        "inference/src/core/tensor.zig",
        "inference/src/families/tiny/model.zig",
        "fx/trace/logits.f32",
        "build.zig.zon",
    };
    var previous = base;
    for (moving) |path| {
        try Tree.write(t.tmp.dir, path, "changed");
        const now = try t.key(&tiny_gate);
        if (std.mem.eql(u8, &previous, &now)) {
            std.debug.print("the key did not move with {s}\n", .{path});
            return error.TestUnexpectedResult;
        }
        previous = now;
    }

    const still = [_][]const u8{ "verify/notes.md", "docs/spec.md", "inference/src/families/other/model.zig", "server/http.zig" };
    for (still) |path| {
        try Tree.write(t.tmp.dir, path, "changed again");
        try testing.expectEqualStrings(&previous, &try t.key(&tiny_gate));
    }
}

test "the key follows the definition, the compiler, and the model's identity" {
    var t: Tree = try .init();
    defer t.deinit();
    const a = t.state.allocator();
    const base = try t.key(&tiny_gate);
    var spec = tiny_spec;
    spec.max_abs = 0.5;
    const edited: Gate = .{ .name = "tiny-trace-metal", .family = "tiny", .manifest = "", .spec = &spec };
    try testing.expect(!std.mem.eql(u8, &base, &try t.key(&edited)));
    const other_compiler = try computeKey(a, testing.allocator, testing.io, t.root, &tiny_gate, "0.18.0", "ReleaseSafe", "");
    try testing.expect(!std.mem.eql(u8, &base, &other_compiler));
    const other_model = try computeKey(a, testing.allocator, testing.io, t.root, &tiny_gate, "0.17.1", "ReleaseSafe", "m.gguf 1 2\n");
    try testing.expect(!std.mem.eql(u8, &base, &other_model));
}

test "a server gate follows the server and the application, not a family" {
    var t: Tree = try .init();
    defer t.deinit();
    const spec: manifest.GateSpec = .{ .template = .exact, .executor = .none, .command = &.{"true"} };
    const gate: Gate = .{ .name = "server-exact", .family = "server", .manifest = "", .spec = &spec };
    const base = try t.key(&gate);
    try Tree.write(t.tmp.dir, "inference/src/families/tiny/model.zig", "changed");
    try testing.expectEqualStrings(&base, &try t.key(&gate));
    try Tree.write(t.tmp.dir, "server/http.zig", "changed");
    const after_server = try t.key(&gate);
    try testing.expect(!std.mem.eql(u8, &base, &after_server));
    try Tree.write(t.tmp.dir, "app/config.zig", "new");
    try testing.expect(!std.mem.eql(u8, &after_server, &try t.key(&gate)));
}

test "passes and times survive a round trip, merged with what is on disk" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try directory(a, try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path}));

    var first = try Passes.load(a, testing.io, dir);
    try testing.expect(first.get("k1") == null);
    try first.put(a, "k1", .{ .gate = "g1", .revision = "abc", .seconds = 1.5 });
    try first.save(a, testing.io);

    var other = try Passes.load(a, testing.io, dir);
    try other.put(a, "k2", .{ .gate = "g2", .revision = "def", .seconds = 2 });
    try other.save(a, testing.io);

    try first.put(a, "k3", .{ .gate = "g3", .revision = "ghi", .seconds = 3 });
    try first.save(a, testing.io);

    const final = try Passes.load(a, testing.io, dir);
    try testing.expectEqualStrings("g1", final.get("k1").?.gate);
    try testing.expectEqualStrings("def", final.get("k2").?.revision);
    try testing.expectEqual(@as(f64, 3), final.get("k3").?.seconds);

    var times = try TimesFile.load(a, testing.io, dir);
    try times.save(a, testing.io, &.{.{ "g1", 1.26 }});
    times = try TimesFile.load(a, testing.io, dir);
    try times.save(a, testing.io, &.{.{ "g2", 7 }});
    times = try TimesFile.load(a, testing.io, dir);
    try testing.expectEqual(@as(f64, 1.3), times.times.get("g1").?);
    try testing.expectEqual(@as(f64, 7), times.times.get("g2").?);
}

test "a corrupt store reads as empty" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "passes.json", .data = "{not json" });
    const passes = try Passes.load(a, testing.io, try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path}));
    try testing.expectEqual(@as(usize, 0), passes.entries.count());
}
