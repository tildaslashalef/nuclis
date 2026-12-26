//! The gate manifests: one `verify.zon` per family, beside its code
//! (`inference/src/families/<name>/verify.zon`) and one for the server
//! (`server/verify.zon`). Each names its models by alias and lists its gates
//! as a template plus the fields that template needs; a gate's name is
//! derived, never written. `check` holds every manifest to the schema and to
//! the tree before anything runs.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Template = enum {
    trace,
    generation,
    speculative,
    media,
    perplexity,
    depth,
    stages,
    exact,
};

pub const Executor = enum { cpu, metal, none };

pub const CachePrecision = enum { f32, f16, q8_0, fp8_e4m3 };

/// `fast` gates run in `verify`; `full` ones (over a minute, depth, whole
/// perplexity) only in `verify-all`.
pub const Tier = enum { fast, full };

pub const ModelRef = struct {
    alias: []const u8,
    /// An index name; exactly one of `catalog` and `path` is set.
    catalog: ?[]const u8 = null,
    path: ?[]const u8 = null,
};

pub const GateSpec = struct {
    template: Template,
    variant: ?[]const u8 = null,
    executor: Executor = .metal,
    tier: Tier = .fast,
    /// The one trace gate a shared-engine change selects for this family.
    representative: bool = false,
    model: ?[]const u8 = null,
    draft_model: ?[]const u8 = null,
    mmproj: ?[]const u8 = null,
    cache: ?CachePrecision = null,
    fixture: ?[]const u8 = null,
    command: []const []const u8 = &.{},
    expected: ?[]const u8 = null,
    max_abs: ?f64 = null,
    rel_rms: ?f64 = null,
    positions: ?u32 = null,
    layers: ?u32 = null,
    embedding: ?u32 = null,
    vocab: ?u32 = null,
    windows: ?u32 = null,
    ctx_size: ?u32 = null,
    depth_tokens: ?u32 = null,
    max_tokens: ?u32 = null,
    draft_length: ?u32 = null,
    max_ppl_delta: ?f64 = null,
};

pub const Manifest = struct {
    family: []const u8,
    models: []const ModelRef = &.{},
    gates: []const GateSpec,
};

pub const max_manifest_bytes = 1 << 20;
pub const max_positions = 32768;
const max_ident_bytes = 64;
pub const families_dir = "inference/src/families";
pub const server_manifest = "server/verify.zon";
pub const file_name = "verify.zon";

pub const ParseError = error{ InvalidZon, OutOfMemory };

/// Parses one manifest's text; strings and slices live in `arena`.
pub fn parse(gpa: Allocator, arena: Allocator, source: [:0]const u8) ParseError!Manifest {
    var diagnostics: std.zon.parse.Diagnostics = undefined;
    return std.zon.parse.fromSlice(Manifest, .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .diagnostics = &diagnostics,
    }) catch |err| return switch (@as(anyerror, err)) {
        error.OutOfMemory => error.OutOfMemory,
        else => error.InvalidZon,
    };
}

/// A manifest as read, with the repository-relative path it came from.
pub const Loaded = struct {
    path: []const u8,
    manifest: Manifest,
};

/// Reads and parses `root/path`, or `path` itself when it is absolute.
pub fn load(gpa: Allocator, arena: Allocator, io: std.Io, root: []const u8, path: []const u8) !Loaded {
    const full = if (std.fs.path.isAbsolute(path)) path else try std.fs.path.join(arena, &.{ root, path });
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, arena, .limited(max_manifest_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.ManifestTooLarge,
        else => |e| return e,
    };
    return .{ .path = path, .manifest = try parse(gpa, arena, try arena.dupeSentinel(u8, bytes, 0)) };
}

/// Every manifest under `root`, repository-relative and sorted: each
/// family's `verify.zon`, then the server's. None at all is not an error.
pub fn discover(arena: Allocator, io: std.Io, root: []const u8) ![]const []const u8 {
    var paths: std.ArrayList([]const u8) = .empty;
    const cwd = std.Io.Dir.cwd();
    const families = try std.fs.path.join(arena, &.{ root, families_dir });
    if (cwd.openDir(io, families, .{ .iterate = true })) |opened| {
        var dir = opened;
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            const path = try std.fs.path.join(arena, &.{ families_dir, entry.name, file_name });
            if (exists(io, try std.fs.path.join(arena, &.{ root, path }))) try paths.append(arena, path);
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => |e| return e,
    }
    std.mem.sort([]const u8, paths.items, {}, lessThan);
    if (exists(io, try std.fs.path.join(arena, &.{ root, server_manifest }))) try paths.append(arena, server_manifest);
    return paths.items;
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn exists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// `<family>-<template>[-<executor>][-<cache>][-<variant>]`; the executor is
/// left out when it is `none`.
pub fn derivedName(arena: Allocator, family: []const u8, gate: GateSpec) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(arena, family);
    try out.append(arena, '-');
    try out.appendSlice(arena, @tagName(gate.template));
    if (gate.executor != .none) {
        try out.append(arena, '-');
        try out.appendSlice(arena, @tagName(gate.executor));
    }
    if (gate.cache) |cache| {
        try out.append(arena, '-');
        try out.appendSlice(arena, @tagName(cache));
    }
    if (gate.variant) |variant| {
        try out.append(arena, '-');
        try out.appendSlice(arena, variant);
    }
    return out.items;
}

/// A gate resolved against its manifest: its name and its models.
pub const Gate = struct {
    name: []const u8,
    family: []const u8,
    manifest: []const u8,
    spec: *const GateSpec,
    model: ?*const ModelRef = null,
    draft_model: ?*const ModelRef = null,
    mmproj: ?*const ModelRef = null,
    /// Every model its manifest declares, for a runner that needs one no
    /// gate field names (the audio twin).
    models: []const ModelRef = &.{},
};

pub const Checked = struct {
    gates: []const Gate,
    /// One line each, `<manifest>: <gate>: <what>`; empty when all hold.
    problems: []const []const u8,
};

/// Resolves every gate of `manifests` and holds them to the schema and the
/// tree under `root`: unique names and families, known model aliases, the
/// fields each template needs, positive bounds, and fixtures that exist.
pub fn check(arena: Allocator, io: std.Io, root: []const u8, manifests: []const Loaded) Allocator.Error!Checked {
    var gates: std.ArrayList(Gate) = .empty;
    var problems: Problems = .{ .arena = arena };
    var names: std.array_hash_map.String([]const u8) = .empty;
    var families: std.array_hash_map.String([]const u8) = .empty;
    for (manifests) |*loaded| {
        const m = &loaded.manifest;
        const where = loaded.path;
        if (!validIdent(m.family)) {
            try problems.add(where, "", "family must be 1-64 of [a-z0-9_.-], starting with a letter or digit", .{});
        } else if (families.get(m.family)) |other| {
            try problems.add(where, "", "family {s} is also declared by {s}", .{ m.family, other });
        } else {
            try families.put(arena, m.family, where);
        }
        if (expectedFamily(where)) |expected| {
            if (!std.mem.eql(u8, expected, m.family)) try problems.add(where, "", "family {s} does not match its directory {s}", .{ m.family, expected });
        }
        try checkModels(&problems, where, m.models);
        var representatives: usize = 0;
        for (m.gates) |*spec| {
            const name = try derivedName(arena, m.family, spec.*);
            if (names.get(name)) |other| {
                try problems.add(where, name, "name is also derived in {s}", .{other});
            } else {
                try names.put(arena, name, where);
            }
            var gate: Gate = .{ .name = name, .family = m.family, .manifest = where, .spec = spec, .models = m.models };
            gate.model = try resolveAlias(&problems, where, name, m.models, "model", spec.model);
            gate.draft_model = try resolveAlias(&problems, where, name, m.models, "draft_model", spec.draft_model);
            gate.mmproj = try resolveAlias(&problems, where, name, m.models, "mmproj", spec.mmproj);
            if (spec.representative) {
                representatives += 1;
                if (spec.tier != .fast) try problems.add(where, name, "a representative gate must be in the fast tier", .{});
            }
            try checkGate(&problems, io, root, where, name, spec);
            try gates.append(arena, gate);
        }
        if (representatives > 1) try problems.add(where, "", "{d} gates are representative; at most one may be", .{representatives});
    }
    return .{ .gates = gates.items, .problems = problems.list.items };
}

const Problems = struct {
    arena: Allocator,
    list: std.ArrayList([]const u8) = .empty,

    fn add(p: *Problems, where: []const u8, gate: []const u8, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
        const what = try p.arena.print(fmt, args);
        const line = if (gate.len > 0)
            try p.arena.print("{s}: {s}: {s}", .{ where, gate, what })
        else
            try p.arena.print("{s}: {s}", .{ where, what });
        try p.list.append(p.arena, line);
    }
};

/// The family a manifest's path implies, or null for a path given by hand.
fn expectedFamily(path: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, path, server_manifest)) return "server";
    const prefix = families_dir ++ "/";
    const suffix = "/" ++ file_name;
    if (!std.mem.startsWith(u8, path, prefix) or !std.mem.endsWith(u8, path, suffix)) return null;
    if (path.len <= prefix.len + suffix.len) return null;
    const middle = path[prefix.len .. path.len - suffix.len];
    if (std.mem.indexOfScalar(u8, middle, '/') != null) return null;
    return middle;
}

/// 1-64 bytes of `[a-z0-9_.-]`, starting with a letter or digit: safe in a
/// gate name, a file name, and a shell word.
pub fn validIdent(text: []const u8) bool {
    if (text.len == 0 or text.len > max_ident_bytes) return false;
    if (text[0] == '-' or text[0] == '_' or text[0] == '.') return false;
    for (text) |c| {
        const ok = (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '_' or c == '-' or c == '.';
        if (!ok) return false;
    }
    return true;
}

fn checkModels(problems: *Problems, where: []const u8, models: []const ModelRef) Allocator.Error!void {
    for (models, 0..) |model, i| {
        if (!validIdent(model.alias)) try problems.add(where, "", "model alias '{s}' must be 1-64 of [a-z0-9_.-]", .{model.alias});
        for (models[0..i]) |earlier| {
            if (std.mem.eql(u8, earlier.alias, model.alias)) try problems.add(where, "", "model alias {s} is declared twice", .{model.alias});
        }
        const catalog = model.catalog != null and model.catalog.?.len > 0;
        const path = model.path != null and model.path.?.len > 0;
        if (catalog == path) try problems.add(where, "", "model {s} needs exactly one of catalog and path", .{model.alias});
    }
}

fn resolveAlias(
    problems: *Problems,
    where: []const u8,
    gate: []const u8,
    models: []const ModelRef,
    field: []const u8,
    alias: ?[]const u8,
) Allocator.Error!?*const ModelRef {
    const name = alias orelse return null;
    for (models) |*model| {
        if (std.mem.eql(u8, model.alias, name)) return model;
    }
    try problems.add(where, gate, "{s} '{s}' is not a model alias of this manifest", .{ field, name });
    return null;
}

fn checkGate(problems: *Problems, io: std.Io, root: []const u8, where: []const u8, name: []const u8, spec: *const GateSpec) Allocator.Error!void {
    if (spec.variant) |variant| {
        if (!validIdent(variant)) try problems.add(where, name, "variant '{s}' must be 1-64 of [a-z0-9_.-]", .{variant});
    }
    if (spec.executor == .none and spec.template != .exact) try problems.add(where, name, "only an exact gate may have executor none", .{});

    const floats = [_]struct { []const u8, ?f64 }{
        .{ "max_abs", spec.max_abs },
        .{ "rel_rms", spec.rel_rms },
        .{ "max_ppl_delta", spec.max_ppl_delta },
    };
    for (floats) |field| {
        const value = field[1] orelse continue;
        if (!std.math.isFinite(value) or !(value > 0)) try problems.add(where, name, "{s} must be a positive finite number", .{field[0]});
    }
    const counts = [_]struct { []const u8, ?u32 }{
        .{ "positions", spec.positions },
        .{ "layers", spec.layers },
        .{ "embedding", spec.embedding },
        .{ "vocab", spec.vocab },
        .{ "windows", spec.windows },
        .{ "ctx_size", spec.ctx_size },
        .{ "depth_tokens", spec.depth_tokens },
        .{ "max_tokens", spec.max_tokens },
        .{ "draft_length", spec.draft_length },
    };
    for (counts) |field| {
        const value = field[1] orelse continue;
        if (value == 0) try problems.add(where, name, "{s} must be positive", .{field[0]});
    }
    if (spec.positions) |positions| {
        if (positions > max_positions) try problems.add(where, name, "positions must be at most {d}", .{max_positions});
    }
    if (spec.vocab) |vocab| {
        if (vocab == 1) try problems.add(where, name, "vocab must be at least 2", .{});
    }
    for (spec.command) |arg| {
        if (arg.len == 0) try problems.add(where, name, "command has an empty argument", .{});
    }

    for (required(spec.template)) |field| {
        if (!present(spec, field)) {
            const template = @tagName(spec.template);
            const article = if (std.mem.indexOfScalar(u8, "aeiou", template[0]) != null) "an" else "a";
            try problems.add(where, name, "{s} {s} gate needs {s}", .{ article, template, field });
        }
    }

    if (spec.fixture) |fixture| {
        if (!relativeInTree(fixture)) {
            try problems.add(where, name, "fixture '{s}' must be a repository-relative path without '..'", .{fixture});
        } else if (!exists(io, try std.fs.path.join(problems.arena, &.{ root, fixture }))) {
            try problems.add(where, name, "fixture {s} does not exist", .{fixture});
        }
    }
}

/// The fields a template cannot run without.
pub fn required(template: Template) []const []const u8 {
    return switch (template) {
        .trace => &.{ "model", "fixture", "positions", "embedding", "layers", "vocab" },
        .generation, .perplexity => &.{"model"},
        .speculative => &.{ "model", "draft_model" },
        .media => &.{ "model", "mmproj" },
        .depth => &.{ "model", "depth_tokens" },
        .stages => &.{ "model", "fixture" },
        .exact => &.{"command"},
    };
}

/// True when `spec` sets the field named `field`: an optional that is not
/// null, or a slice that is not empty.
fn present(spec: *const GateSpec, field: []const u8) bool {
    const info = @typeInfo(GateSpec).@"struct";
    inline for (info.field_names, info.field_types) |name, FieldType| {
        if (std.mem.eql(u8, name, field)) {
            const value = @field(spec.*, name);
            return switch (@typeInfo(FieldType)) {
                .optional => value != null,
                .pointer => value.len > 0,
                else => true,
            };
        }
    }
    return false;
}

/// Relative, non-empty, and never climbing out with `..`.
fn relativeInTree(path: []const u8) bool {
    if (path.len == 0 or std.fs.path.isAbsolute(path)) return false;
    var it = std.mem.tokenizeAny(u8, path, "/\\");
    while (it.next()) |part| {
        if (std.mem.eql(u8, part, "..")) return false;
    }
    return true;
}

const testing = std.testing;

/// One gate of every template, each with exactly what it needs.
const sample =
    \\.{
    \\    .family = "tiny",
    \\    .models = .{
    \\        .{ .alias = "main", .catalog = "tiny-1b" },
    \\        .{ .alias = "draft", .path = "~/.nuclis/models/tiny-draft.gguf" },
    \\        .{ .alias = "vision", .catalog = "tiny-mmproj" },
    \\    },
    \\    .gates = .{
    \\        .{ .template = .trace, .representative = true, .model = "main", .fixture = "fx/trace", .positions = 4, .embedding = 64, .layers = 2, .vocab = 128, .max_abs = 0.002, .rel_rms = 0.0001 },
    \\        .{ .template = .trace, .executor = .cpu, .model = "main", .fixture = "fx/trace", .positions = 4, .embedding = 64, .layers = 2, .vocab = 128 },
    \\        .{ .template = .generation, .cache = .f16, .model = "main", .expected = "Hello", .max_tokens = 8 },
    \\        .{ .template = .speculative, .model = "main", .draft_model = "draft", .draft_length = 4 },
    \\        .{ .template = .media, .variant = "image", .model = "main", .mmproj = "vision" },
    \\        .{ .template = .perplexity, .tier = .full, .model = "main", .windows = 8, .ctx_size = 512, .max_ppl_delta = 0.05 },
    \\        .{ .template = .depth, .tier = .full, .variant = "16k", .model = "main", .depth_tokens = 16384 },
    \\        .{ .template = .stages, .model = "main", .fixture = "fx/stages.nutr" },
    \\        .{ .template = .exact, .executor = .none, .command = .{ "make", "test" } },
    \\    },
    \\}
;

const Scene = struct {
    tmp: testing.TmpDir,
    state: std.heap.ArenaAllocator,
    root: []const u8,

    fn init() !Scene {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var state: std.heap.ArenaAllocator = .init(testing.allocator);
        errdefer state.deinit();
        try tmp.dir.createDirPath(testing.io, "fx/trace");
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "fx/stages.nutr", .data = "x" });
        const root = try state.allocator().print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .state = state, .root = root };
    }

    fn deinit(s: *Scene) void {
        s.state.deinit();
        s.tmp.cleanup();
    }

    fn checkText(s: *Scene, path: []const u8, text: [:0]const u8) !Checked {
        const a = s.state.allocator();
        const m = try parse(testing.allocator, a, text);
        const loaded = try a.dupe(Loaded, &.{.{ .path = path, .manifest = m }});
        return check(a, testing.io, s.root, loaded);
    }
};

fn expectProblem(checked: Checked, needle: []const u8) !void {
    for (checked.problems) |problem| {
        if (std.mem.indexOf(u8, problem, needle) != null) return;
    }
    std.debug.print("no problem mentions '{s}'; got {d}:\n", .{ needle, checked.problems.len });
    for (checked.problems) |problem| std.debug.print("  {s}\n", .{problem});
    return error.TestExpectedProblem;
}

test "a manifest with every template is valid, and names derive from its fields" {
    var s: Scene = try .init();
    defer s.deinit();
    const checked = try s.checkText("inference/src/families/tiny/verify.zon", sample);
    for (checked.problems) |problem| std.debug.print("{s}\n", .{problem});
    try testing.expectEqual(@as(usize, 0), checked.problems.len);
    const expected = [_][]const u8{
        "tiny-trace-metal",
        "tiny-trace-cpu",
        "tiny-generation-metal-f16",
        "tiny-speculative-metal",
        "tiny-media-metal-image",
        "tiny-perplexity-metal",
        "tiny-depth-metal-16k",
        "tiny-stages-metal",
        "tiny-exact",
    };
    try testing.expectEqual(expected.len, checked.gates.len);
    for (expected, checked.gates) |name, gate| try testing.expectEqualStrings(name, gate.name);
    try testing.expectEqualStrings("draft", checked.gates[3].draft_model.?.alias);
    try testing.expectEqual(Tier.full, checked.gates[5].spec.tier);
    try testing.expectEqualStrings("test", checked.gates[8].spec.command[1]);
}

test "derived names put the executor, cache, and variant in order" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectEqualStrings("gemma4-trace-metal-f16-medgemma", try derivedName(a, "gemma4", .{ .template = .trace, .cache = .f16, .variant = "medgemma" }));
    try testing.expectEqualStrings("server-exact-api", try derivedName(a, "server", .{ .template = .exact, .executor = .none, .variant = "api" }));
    try testing.expectEqualStrings("qwen4-generation-cpu-q8_0", try derivedName(a, "qwen4", .{ .template = .generation, .executor = .cpu, .cache = .q8_0 }));
}

test "duplicate names across manifests are refused" {
    var s: Scene = try .init();
    defer s.deinit();
    const a = s.state.allocator();
    const text =
        \\.{ .family = "tiny", .gates = .{ .{ .template = .exact, .executor = .none, .command = .{"true"} } } }
    ;
    const one = try parse(testing.allocator, a, text);
    const loaded = [_]Loaded{
        .{ .path = "a/verify.zon", .manifest = one },
        .{ .path = "b/verify.zon", .manifest = one },
    };
    const checked = try check(a, testing.io, s.root, &loaded);
    try expectProblem(checked, "tiny-exact: name is also derived in a/verify.zon");
    try expectProblem(checked, "family tiny is also declared by a/verify.zon");

    const same_manifest =
        \\.{ .family = "tiny", .gates = .{
        \\    .{ .template = .exact, .executor = .none, .command = .{"true"} },
        \\    .{ .template = .exact, .executor = .none, .command = .{"false"} },
        \\} }
    ;
    const twice = try s.checkText("x.zon", same_manifest);
    try expectProblem(twice, "tiny-exact: name is also derived in x.zon");
}

test "an unknown model alias, a missing field, and a missing fixture are refused" {
    var s: Scene = try .init();
    defer s.deinit();
    const text =
        \\.{
        \\    .family = "tiny",
        \\    .models = .{ .{ .alias = "main", .catalog = "tiny-1b" }, .{ .alias = "both", .catalog = "a", .path = "b" } },
        \\    .gates = .{
        \\        .{ .template = .generation, .model = "nope" },
        \\        .{ .template = .trace, .model = "main", .fixture = "fx/absent", .positions = 1, .embedding = 2, .layers = 1, .vocab = 2 },
        \\        .{ .template = .speculative, .variant = "x", .model = "main" },
        \\        .{ .template = .stages, .variant = "up", .model = "main", .fixture = "../outside" },
        \\        .{ .template = .exact, .executor = .none },
        \\        .{ .template = .media, .executor = .none, .model = "main", .mmproj = "main" },
        \\    },
        \\}
    ;
    const checked = try s.checkText("x.zon", text);
    try expectProblem(checked, "tiny-generation-metal: model 'nope' is not a model alias");
    try expectProblem(checked, "fixture fx/absent does not exist");
    try expectProblem(checked, "a speculative gate needs draft_model");
    try expectProblem(checked, "must be a repository-relative path");
    try expectProblem(checked, "an exact gate needs command");
    try expectProblem(checked, "only an exact gate may have executor none");
    try expectProblem(checked, "model both needs exactly one of catalog and path");
}

test "bounds and counts must be positive" {
    var s: Scene = try .init();
    defer s.deinit();
    const text =
        \\.{
        \\    .family = "tiny",
        \\    .models = .{ .{ .alias = "main", .catalog = "tiny-1b" } },
        \\    .gates = .{
        \\        .{ .template = .trace, .model = "main", .fixture = "fx/trace", .positions = 0, .embedding = 2, .layers = 1, .vocab = 1, .max_abs = -1.0 },
        \\        .{ .template = .perplexity, .model = "main", .max_ppl_delta = 0.0, .windows = 0 },
        \\        .{ .template = .generation, .variant = "big", .model = "main", .positions = 40000 },
        \\        .{ .template = .generation, .variant = "two", .representative = true, .tier = .full, .model = "main" },
        \\    },
        \\}
    ;
    const checked = try s.checkText("x.zon", text);
    try expectProblem(checked, "positions must be positive");
    try expectProblem(checked, "vocab must be at least 2");
    try expectProblem(checked, "max_abs must be a positive finite number");
    try expectProblem(checked, "max_ppl_delta must be a positive finite number");
    try expectProblem(checked, "windows must be positive");
    try expectProblem(checked, "positions must be at most 32768");
    try expectProblem(checked, "a representative gate must be in the fast tier");
}

test "the family must match its directory, and bad ZON is a typed error" {
    var s: Scene = try .init();
    defer s.deinit();
    const checked = try s.checkText("inference/src/families/other/verify.zon", ".{ .family = \"tiny\", .gates = .{} }");
    try expectProblem(checked, "family tiny does not match its directory other");
    const server = try s.checkText("server/verify.zon", ".{ .family = \"Server!\", .gates = .{} }");
    try expectProblem(server, "family must be");

    const a = s.state.allocator();
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .family = \"tiny\", .gates = "));
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .family = \"tiny\", .gates = .{}, .bogus = 1 }"));
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .family = \"tiny\", .gates = .{ .{ .template = .unknown } } }"));
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .gates = .{} }"));
}

test "discovery finds family manifests and the server's, and none is fine" {
    var s: Scene = try .init();
    defer s.deinit();
    const a = s.state.allocator();
    try testing.expectEqual(@as(usize, 0), (try discover(a, testing.io, s.root)).len);
    try s.tmp.dir.createDirPath(testing.io, "inference/src/families/zeta");
    try s.tmp.dir.createDirPath(testing.io, "inference/src/families/alpha");
    try s.tmp.dir.createDirPath(testing.io, "inference/src/families/empty");
    try s.tmp.dir.createDirPath(testing.io, "server");
    try s.tmp.dir.writeFile(testing.io, .{ .sub_path = "inference/src/families/zeta/verify.zon", .data = ".{ .family = \"zeta\", .gates = .{} }" });
    try s.tmp.dir.writeFile(testing.io, .{ .sub_path = "inference/src/families/alpha/verify.zon", .data = ".{ .family = \"alpha\", .gates = .{} }" });
    try s.tmp.dir.writeFile(testing.io, .{ .sub_path = "server/verify.zon", .data = ".{ .family = \"server\", .gates = .{} }" });
    const paths = try discover(a, testing.io, s.root);
    try testing.expectEqual(@as(usize, 3), paths.len);
    try testing.expectEqualStrings("inference/src/families/alpha/verify.zon", paths[0]);
    try testing.expectEqualStrings("inference/src/families/zeta/verify.zon", paths[1]);
    try testing.expectEqualStrings("server/verify.zon", paths[2]);
    const loaded = try load(testing.allocator, a, testing.io, s.root, paths[0]);
    try testing.expectEqualStrings("alpha", loaded.manifest.family);
}
