//! The benchmark workloads, `bench/workloads.zon`, and the index they name
//! models by (`app/catalog.json`). A workload is either a `nuclis bench`
//! measurement (speed and speculative kinds: token-array fixtures or a text
//! prompt, plus context, cache, and run counts) or a command with
//! placeholders (`{nuclis}`, `{model}`, `{model_dir}`, `{entry}`,
//! `{fixture}`). `check` holds the manifest to the index and the tree before
//! anything runs; `plan` turns one workload into the argv lists it runs.
//! Model files live under `$NUCLIS_HOME/models` when that is absolute, else
//! `$HOME/.nuclis/models`. Everything lives in the caller's arena.
const std = @import("std");
const json = std.json;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const Environ = std.process.Environ;

pub const path = "bench/workloads.zon";
pub const catalog_path = "app/catalog.json";
/// The index schema this reader knows; any other is refused.
pub const catalog_schema_version = 2;
/// The freshly built binary every workload measures.
pub const nuclis_binary = "./zig-out/bin/nuclis";

const max_manifest_bytes = 1 << 20;
const max_index_bytes = 4 << 20;
const max_name_bytes = 64;

pub const Kind = enum { speed, speculative, quality, memory, agent, kernels };

pub const Kv = enum { f32, f16, q8_0, fp8_e4m3 };

pub const Workload = struct {
    /// `<group>/<shape>`: 1-64 of `[a-z0-9_.-/]`.
    name: []const u8,
    kind: Kind,
    /// An `app/catalog.json` entry name; null for kernel and agent workloads.
    model: ?[]const u8 = null,
    summary: []const u8 = "",
    /// Repository-relative token arrays; one `nuclis bench` run each.
    prompt_tokens: []const []const u8 = &.{},
    /// A text prompt instead of token arrays.
    prompt: ?[]const u8 = null,
    raw: bool = false,
    ctx: ?u32 = null,
    max_tokens: ?u32 = null,
    kv: ?Kv = null,
    warmup: ?u32 = null,
    repeat: ?u32 = null,
    /// A speculative workload's draft variant; the entry's default otherwise.
    draft: ?[]const u8 = null,
    /// A repository-relative input the command reads (`{fixture}`).
    fixture: ?[]const u8 = null,
    command: []const []const u8 = &.{},
    /// The accepted record under `bench/results/` this workload refreshes.
    result: ?[]const u8 = null,
};

pub const Manifest = struct {
    workloads: []const Workload,
};

pub const ParseError = error{ InvalidZon, OutOfMemory };

/// Parses the manifest's text; strings and slices live in `arena`.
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

/// Reads and parses `root/bench/workloads.zon`.
pub fn load(gpa: Allocator, arena: Allocator, io: std.Io, root: []const u8) !Manifest {
    const full = try std.fs.path.join(arena, &.{ root, path });
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, arena, .limited(max_manifest_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.ManifestTooLarge,
        else => |e| return e,
    };
    return parse(gpa, arena, try arena.dupeSentinel(u8, bytes, 0));
}

pub const CatalogError = error{ UnknownSchema, InvalidIndex } || Allocator.Error;

/// The index as data: `app/catalog.json`, which `make index` writes.
pub const Catalog = struct {
    index: Value,

    /// Parses an index's text; refuses another schema.
    pub fn fromText(arena: Allocator, text: []const u8) CatalogError!Catalog {
        const index = json.parseFromSliceLeaky(Value, arena, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidIndex,
        };
        const version = field(index, "schema_version") orelse return error.UnknownSchema;
        if (version != .integer or version.integer != catalog_schema_version) return error.UnknownSchema;
        const list = field(index, "artifacts") orelse return error.InvalidIndex;
        if (list != .array) return error.InvalidIndex;
        return .{ .index = index };
    }

    /// `root/app/catalog.json`, or null when the tree has none.
    pub fn read(arena: Allocator, io: std.Io, root: []const u8) !?Catalog {
        const full = try std.fs.path.join(arena, &.{ root, catalog_path });
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, full, arena, .limited(max_index_bytes)) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => |e| return e,
        };
        return try Catalog.fromText(arena, bytes);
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

    /// The models-root-relative path of `name`'s first `main` file, or null.
    pub fn mainFile(c: Catalog, name: []const u8) ?[]const u8 {
        const a = c.artifact(name) orelse return null;
        const files = field(a, "files") orelse return null;
        if (files != .array) return null;
        for (files.array.items) |f| {
            if (!std.mem.eql(u8, stringField(f, "role") orelse "", "main")) continue;
            return stringField(f, "local");
        }
        return null;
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

/// `<data root>/models`: `$NUCLIS_HOME/models` when that is absolute, else
/// `$HOME/.nuclis/models`; null when neither is set.
pub fn modelsRoot(arena: Allocator, env: *const Environ.Map) Allocator.Error!?[]const u8 {
    if (env.get("NUCLIS_HOME")) |home| {
        if (std.fs.path.isAbsolute(home)) return try std.fs.path.join(arena, &.{ home, "models" });
    }
    const user = env.get("HOME") orelse return null;
    return try std.fs.path.join(arena, &.{ user, ".nuclis", "models" });
}

pub const EntryError = error{ NoCatalog, UnknownEntry, NoMainFile, NoModelsRoot } || Allocator.Error;

/// The main file of index entry `name` under the models root.
pub fn resolveEntry(arena: Allocator, catalog: ?Catalog, env: *const Environ.Map, name: []const u8) EntryError![]const u8 {
    const c = catalog orelse return error.NoCatalog;
    if (c.artifact(name) == null) return error.UnknownEntry;
    const file = c.mainFile(name) orelse return error.NoMainFile;
    const models = try modelsRoot(arena, env) orelse return error.NoModelsRoot;
    return std.fs.path.join(arena, &.{ models, file });
}

pub fn exists(io: std.Io, p: []const u8) bool {
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

/// Workload-name patterns: `*` matches any run of bytes, `?` any one byte.
pub fn matches(pattern: []const u8, name: []const u8) bool {
    // Iterative with one backtrack point, so a hostile pattern cannot
    // exhaust the stack.
    var p: usize = 0;
    var n: usize = 0;
    var star: ?usize = null;
    var resume_at: usize = 0;
    while (n < name.len) {
        if (p < pattern.len and (pattern[p] == '?' or pattern[p] == name[n])) {
            p += 1;
            n += 1;
        } else if (p < pattern.len and pattern[p] == '*') {
            star = p;
            p += 1;
            resume_at = n;
        } else if (star) |s| {
            p = s + 1;
            resume_at += 1;
            n = resume_at;
        } else {
            return false;
        }
    }
    while (p < pattern.len and pattern[p] == '*') p += 1;
    return p == pattern.len;
}

/// 1-64 bytes of `[a-z0-9_.-/]`, starting and ending with a letter or digit.
pub fn validName(text: []const u8) bool {
    if (text.len == 0 or text.len > max_name_bytes) return false;
    if (!alnum(text[0]) or !alnum(text[text.len - 1])) return false;
    for (text) |c| {
        if (!(alnum(c) or c == '_' or c == '-' or c == '.' or c == '/')) return false;
    }
    return std.mem.indexOf(u8, text, "//") == null;
}

fn alnum(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9');
}

/// Relative, non-empty, and never climbing out with `..`.
fn relativeInTree(p: []const u8) bool {
    if (p.len == 0 or std.fs.path.isAbsolute(p)) return false;
    var it = std.mem.tokenizeAny(u8, p, "/\\");
    while (it.next()) |part| {
        if (std.mem.eql(u8, part, "..")) return false;
    }
    return true;
}

pub const placeholders = [_][]const u8{ "{nuclis}", "{model}", "{model_dir}", "{entry}", "{fixture}" };

/// True for a workload `nuclis bench` measures; false for one that runs its
/// own command.
pub fn isBench(w: *const Workload) bool {
    return (w.kind == .speed or w.kind == .speculative) and w.command.len == 0;
}

const Problems = struct {
    arena: Allocator,
    list: std.ArrayList([]const u8) = .empty,

    fn add(p: *Problems, name: []const u8, comptime fmt: []const u8, args: anytype) Allocator.Error!void {
        const what = try p.arena.print(fmt, args);
        const line = if (name.len > 0)
            try p.arena.print("{s}: {s}: {s}", .{ path, name, what })
        else
            try p.arena.print("{s}: {s}", .{ path, what });
        try p.list.append(p.arena, line);
    }
};

/// Holds every workload to the schema, the index, and the tree under `root`:
/// unique valid names, known models, the fields each kind needs, positive
/// counts, known placeholders, and fixtures that exist. One line per problem;
/// empty when all hold.
pub fn check(arena: Allocator, io: std.Io, root: []const u8, m: Manifest, catalog: ?Catalog) Allocator.Error![]const []const u8 {
    var problems: Problems = .{ .arena = arena };
    if (m.workloads.len == 0) try problems.add("", "no workloads", .{});
    for (m.workloads, 0..) |*w, i| {
        const name = w.name;
        if (!validName(name)) try problems.add(name, "name must be 1-64 of [a-z0-9_.-/], starting and ending with a letter or digit", .{});
        for (m.workloads[0..i]) |earlier| {
            if (std.mem.eql(u8, earlier.name, name)) try problems.add(name, "name is declared twice", .{});
        }
        try checkModel(&problems, w, catalog);
        try checkKind(&problems, w);
        const counts = [_]struct { []const u8, ?u32 }{
            .{ "ctx", w.ctx },
            .{ "max_tokens", w.max_tokens },
            .{ "repeat", w.repeat },
        };
        for (counts) |c| {
            const v = c[1] orelse continue;
            if (v == 0) try problems.add(name, "{s} must be positive", .{c[0]});
        }
        for (w.prompt_tokens) |p| try checkFile(&problems, io, root, name, "prompt_tokens", p);
        if (w.fixture) |f| try checkFile(&problems, io, root, name, "fixture", f);
        if (w.result) |r| {
            if (!relativeInTree(r) or !std.mem.startsWith(u8, r, "bench/results/") or !std.mem.endsWith(u8, r, ".json")) {
                try problems.add(name, "result '{s}' must be a bench/results/*.json path", .{r});
            }
        }
        if (w.prompt) |p| {
            if (p.len == 0) try problems.add(name, "prompt is empty", .{});
        }
        try checkCommand(&problems, w);
    }
    return problems.list.items;
}

fn checkModel(problems: *Problems, w: *const Workload, catalog: ?Catalog) Allocator.Error!void {
    const model = w.model orelse return;
    const c = catalog orelse return problems.add(w.name, "model {s}: {s} is missing", .{ model, catalog_path });
    if (c.artifact(model) == null) {
        try problems.add(w.name, "model '{s}' is not an entry of {s}", .{ model, catalog_path });
    } else if (c.mainFile(model) == null) {
        try problems.add(w.name, "model {s} has no main file in {s}", .{ model, catalog_path });
    }
}

fn checkKind(problems: *Problems, w: *const Workload) Allocator.Error!void {
    const name = w.name;
    const bench_fields = w.prompt_tokens.len > 0 or w.prompt != null or w.ctx != null or w.max_tokens != null or
        w.kv != null or w.warmup != null or w.repeat != null or w.raw or w.draft != null;
    switch (w.kind) {
        .speed, .speculative => {
            if (w.model == null) try problems.add(name, "kind {s} needs model", .{@tagName(w.kind)});
            if (w.command.len > 0) {
                if (w.kind == .speed) try problems.add(name, "a speed workload is measured by nuclis bench; it takes no command", .{});
                if (bench_fields) try problems.add(name, "a command workload takes no bench fields", .{});
                return;
            }
            const sources = @as(u8, @intFromBool(w.prompt_tokens.len > 0)) + @intFromBool(w.prompt != null);
            if (sources != 1) try problems.add(name, "needs exactly one of prompt_tokens and prompt", .{});
            if (w.raw and w.prompt == null) try problems.add(name, "raw applies to a text prompt only", .{});
            if (w.draft != null and w.kind != .speculative) try problems.add(name, "draft applies to a speculative workload only", .{});
            if (w.ctx == null) try problems.add(name, "a bench workload needs ctx", .{});
            if (w.max_tokens == null) try problems.add(name, "a bench workload needs max_tokens", .{});
            if (w.repeat == null) try problems.add(name, "a bench workload needs repeat", .{});
        },
        .quality, .memory, .agent, .kernels => {
            if (w.command.len == 0) try problems.add(name, "kind {s} needs command", .{@tagName(w.kind)});
            if (bench_fields) try problems.add(name, "kind {s} takes no bench fields", .{@tagName(w.kind)});
            if (w.result != null) try problems.add(name, "only a bench workload refreshes a result", .{});
            if (w.kind == .kernels and w.model != null) try problems.add(name, "a kernels workload takes no model", .{});
        },
    }
}

fn checkFile(problems: *Problems, io: std.Io, root: []const u8, name: []const u8, what: []const u8, p: []const u8) Allocator.Error!void {
    if (!relativeInTree(p)) return problems.add(name, "{s} '{s}' must be a repository-relative path without '..'", .{ what, p });
    if (!exists(io, try std.fs.path.join(problems.arena, &.{ root, p }))) try problems.add(name, "{s} {s} does not exist", .{ what, p });
}

fn checkCommand(problems: *Problems, w: *const Workload) Allocator.Error!void {
    for (w.command) |arg| {
        if (arg.len == 0) {
            try problems.add(w.name, "command has an empty argument", .{});
            continue;
        }
        var rest = arg;
        while (std.mem.indexOfScalar(u8, rest, '{')) |open| {
            const close = std.mem.indexOfScalarPos(u8, rest, open, '}') orelse break;
            const token = rest[open .. close + 1];
            rest = rest[close + 1 ..];
            if (!isPlaceholder(token)) {
                try problems.add(w.name, "command names an unknown placeholder {s}", .{token});
            } else if ((std.mem.eql(u8, token, "{model}") or std.mem.eql(u8, token, "{model_dir}") or std.mem.eql(u8, token, "{entry}")) and w.model == null) {
                try problems.add(w.name, "command uses {s} but the workload has no model", .{token});
            } else if (std.mem.eql(u8, token, "{fixture}") and w.fixture == null) {
                try problems.add(w.name, "command uses {{fixture}} but the workload has no fixture", .{});
            }
        }
    }
}

fn isPlaceholder(token: []const u8) bool {
    for (placeholders) |p| {
        if (std.mem.eql(u8, p, token)) return true;
    }
    return false;
}

/// What a workload's placeholders stand for.
pub const Substitutions = struct {
    nuclis: []const u8 = nuclis_binary,
    /// The model's main file on disk.
    model: ?[]const u8 = null,
    /// Its index entry name.
    entry: ?[]const u8 = null,
};

/// The argv lists `w` runs, in order: one `nuclis bench` per token array (or
/// one for its text prompt), or its command with the placeholders replaced.
pub fn plan(arena: Allocator, w: *const Workload, sub: Substitutions) Allocator.Error![]const []const []const u8 {
    var runs: std.ArrayList([]const []const u8) = .empty;
    if (!isBench(w)) {
        const argv = try arena.alloc([]const u8, w.command.len);
        for (w.command, argv) |arg, *out| out.* = try substitute(arena, arg, w, sub);
        try runs.append(arena, argv);
        return runs.items;
    }
    if (w.prompt_tokens.len == 0) {
        try runs.append(arena, try benchArgv(arena, w, sub, null));
    } else {
        for (w.prompt_tokens) |p| try runs.append(arena, try benchArgv(arena, w, sub, p));
    }
    return runs.items;
}

fn benchArgv(arena: Allocator, w: *const Workload, sub: Substitutions, prompt_tokens: ?[]const u8) Allocator.Error![]const []const u8 {
    var argv: std.ArrayList([]const u8) = .empty;
    // A speculative run names the index entry, so the draft resolves through
    // the index; a plain one names the file.
    const model = if (w.kind == .speculative)
        sub.entry orelse w.model orelse ""
    else
        sub.model orelse w.model orelse "";
    try argv.appendSlice(arena, &.{ sub.nuclis, "bench", "--backend", "metal", "--model", model });
    if (prompt_tokens) |p| {
        try argv.appendSlice(arena, &.{ "--prompt-tokens", p });
    } else {
        try argv.appendSlice(arena, &.{ "--prompt", w.prompt orelse "" });
        if (w.raw) try argv.append(arena, "--raw");
    }
    if (w.max_tokens) |n| try argv.appendSlice(arena, &.{ "--max-tokens", try arena.print("{d}", .{n}) });
    if (w.ctx) |n| try argv.appendSlice(arena, &.{ "--ctx-size", try arena.print("{d}", .{n}) });
    try argv.appendSlice(arena, &.{ "--kv", @tagName(w.kv orelse .f16) });
    try argv.appendSlice(arena, &.{ "--warmup", try arena.print("{d}", .{w.warmup orelse 1}) });
    if (w.repeat) |n| try argv.appendSlice(arena, &.{ "--repeat", try arena.print("{d}", .{n}) });
    if (w.kind == .speculative) {
        try argv.appendSlice(arena, &.{ "--speculative", "on" });
        if (w.draft) |d| try argv.appendSlice(arena, &.{ "--draft", d });
    } else {
        try argv.appendSlice(arena, &.{ "--speculative", "off" });
    }
    try argv.append(arena, "--json");
    return argv.items;
}

fn substitute(arena: Allocator, arg: []const u8, w: *const Workload, sub: Substitutions) Allocator.Error![]const u8 {
    const model = sub.model orelse w.model orelse "";
    const values = [placeholders.len][]const u8{
        sub.nuclis,
        model,
        std.fs.path.dirname(model) orelse ".",
        sub.entry orelse w.model orelse "",
        w.fixture orelse "",
    };
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    outer: while (i < arg.len) {
        if (arg[i] == '{') {
            for (placeholders, values) |p, v| {
                if (std.mem.startsWith(u8, arg[i..], p)) {
                    try out.appendSlice(arena, v);
                    i += p.len;
                    continue :outer;
                }
            }
        }
        try out.append(arena, arg[i]);
        i += 1;
    }
    return out.items;
}

const testing = std.testing;

const sample_catalog =
    \\{"schema_version": 2, "artifacts": [
    \\ {"name": "inkling-2-mini", "defaults": {"draft": "dspark"}, "files": [
    \\  {"role": "main", "variant": null, "local": "unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"},
    \\  {"role": "draft", "variant": "dspark", "local": "unsloth/Inkling-2-Mini-GGUF/dspark.gguf"}]},
    \\ {"name": "qwen3-tts-1.7b-customvoice", "defaults": {"draft": null}, "files": [
    \\  {"role": "main", "variant": null, "local": "Qwen/Qwen3-TTS/model.safetensors"}]},
    \\ {"name": "no-main", "defaults": {"draft": null}, "files": [
    \\  {"role": "codec", "variant": null, "local": "x/codec.safetensors"}]}
    \\]}
;

/// One workload of every kind, each with exactly what it needs.
const sample =
    \\.{ .workloads = .{
    \\    .{ .name = "inkling2/prose512", .kind = .speed, .model = "inkling-2-mini", .prompt_tokens = .{ "fx/prompt-512.json", "fx/prompt-4096.json" }, .ctx = 32768, .max_tokens = 128, .kv = .f16, .warmup = 1, .repeat = 3, .result = "bench/results/speed--inkling-2-mini.json" },
    \\    .{ .name = "inkling2/code-draft", .kind = .speculative, .model = "inkling-2-mini", .prompt = "Write a Zig function.", .raw = true, .ctx = 32768, .max_tokens = 128, .repeat = 3, .draft = "dspark" },
    \\    .{ .name = "inkling2/draft-stats", .kind = .speculative, .model = "inkling-2-mini", .command = .{ "zig-out/bin/verify-harness", "generation", "{model}", "--metal", "--draft-stats" } },
    \\    .{ .name = "tts/roundtrip", .kind = .quality, .model = "qwen3-tts-1.7b-customvoice", .fixture = "fx/tts.json", .command = .{ "python3", "wer.py", "--nuclis", "{nuclis}", "--speak", "{fixture}", "--tts-model", "{model_dir}", "--name={entry}" } },
    \\    .{ .name = "tts/long", .kind = .memory, .model = "qwen3-tts-1.7b-customvoice", .command = .{ "python3", "long.py", "{model}" } },
    \\    .{ .name = "agent/eval", .kind = .agent, .command = .{ "python3", "agent-eval.py", "--binary", "{nuclis}" } },
    \\    .{ .name = "kernels/matvec", .kind = .kernels, .command = .{ "zig", "build", "bench-kernels" } },
    \\} }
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
        try tmp.dir.createDirPath(testing.io, "fx");
        for ([_][]const u8{ "fx/prompt-512.json", "fx/prompt-4096.json", "fx/tts.json" }) |p| {
            try tmp.dir.writeFile(testing.io, .{ .sub_path = p, .data = "[1]" });
        }
        const root = try state.allocator().print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .state = state, .root = root };
    }

    fn deinit(s: *Scene) void {
        s.state.deinit();
        s.tmp.cleanup();
    }

    fn checkText(s: *Scene, text: [:0]const u8) ![]const []const u8 {
        const a = s.state.allocator();
        const m = try parse(testing.allocator, a, text);
        const c = try Catalog.fromText(a, sample_catalog);
        return check(a, testing.io, s.root, m, c);
    }
};

fn expectProblem(problems: []const []const u8, needle: []const u8) !void {
    for (problems) |problem| {
        if (std.mem.indexOf(u8, problem, needle) != null) return;
    }
    std.debug.print("no problem mentions '{s}'; got {d}:\n", .{ needle, problems.len });
    for (problems) |problem| std.debug.print("  {s}\n", .{problem});
    return error.TestExpectedProblem;
}

test "a manifest with every kind is valid" {
    var s: Scene = try .init();
    defer s.deinit();
    const problems = try s.checkText(sample);
    for (problems) |problem| std.debug.print("{s}\n", .{problem});
    try testing.expectEqual(@as(usize, 0), problems.len);
}

test "duplicate and malformed names, unknown models, and missing fixtures are refused" {
    var s: Scene = try .init();
    defer s.deinit();
    const text =
        \\.{ .workloads = .{
        \\    .{ .name = "a/x", .kind = .kernels, .command = .{"true"} },
        \\    .{ .name = "a/x", .kind = .kernels, .command = .{"true"} },
        \\    .{ .name = "Bad Name", .kind = .kernels, .command = .{"true"} },
        \\    .{ .name = "a/", .kind = .kernels, .command = .{"true"} },
        \\    .{ .name = "q/speed", .kind = .speed, .model = "absent", .prompt_tokens = .{"fx/absent.json"}, .ctx = 1, .max_tokens = 1, .repeat = 1 },
        \\    .{ .name = "q/up", .kind = .speed, .model = "inkling-2-mini", .prompt_tokens = .{"../outside.json"}, .ctx = 1, .max_tokens = 1, .repeat = 1 },
        \\    .{ .name = "q/codec", .kind = .memory, .model = "no-main", .command = .{"true"} },
        \\} }
    ;
    const problems = try s.checkText(text);
    try expectProblem(problems, "a/x: name is declared twice");
    try expectProblem(problems, "Bad Name: name must be");
    try expectProblem(problems, "a/: name must be");
    try expectProblem(problems, "model 'absent' is not an entry of app/catalog.json");
    try expectProblem(problems, "prompt_tokens fx/absent.json does not exist");
    try expectProblem(problems, "must be a repository-relative path");
    try expectProblem(problems, "model no-main has no main file");
}

test "each kind needs its fields, and counts must be positive" {
    var s: Scene = try .init();
    defer s.deinit();
    const text =
        \\.{ .workloads = .{
        \\    .{ .name = "s/none", .kind = .speed, .model = "inkling-2-mini" },
        \\    .{ .name = "s/both", .kind = .speed, .model = "inkling-2-mini", .prompt = "x", .prompt_tokens = .{"fx/prompt-512.json"}, .ctx = 0, .max_tokens = 0, .repeat = 0 },
        \\    .{ .name = "s/nomodel", .kind = .speculative, .prompt = "x", .ctx = 1, .max_tokens = 1, .repeat = 1 },
        \\    .{ .name = "s/rawtokens", .kind = .speed, .model = "inkling-2-mini", .prompt_tokens = .{"fx/prompt-512.json"}, .raw = true, .draft = "d", .ctx = 1, .max_tokens = 1, .repeat = 1 },
        \\    .{ .name = "s/cmd", .kind = .speed, .model = "inkling-2-mini", .command = .{"true"} },
        \\    .{ .name = "q/nocmd", .kind = .quality, .model = "inkling-2-mini" },
        \\    .{ .name = "q/benchy", .kind = .agent, .ctx = 4, .command = .{"true"}, .result = "bench/results/x.json" },
        \\    .{ .name = "k/model", .kind = .kernels, .model = "inkling-2-mini", .command = .{"true"} },
        \\    .{ .name = "p/bad", .kind = .agent, .command = .{ "x", "{bogus}", "{model}", "{fixture}", "" } },
        \\    .{ .name = "r/where", .kind = .speed, .model = "inkling-2-mini", .prompt = "x", .ctx = 1, .max_tokens = 1, .repeat = 1, .result = "docs/x.md" },
        \\} }
    ;
    const problems = try s.checkText(text);
    try expectProblem(problems, "s/none: needs exactly one of prompt_tokens and prompt");
    try expectProblem(problems, "s/none: a bench workload needs ctx");
    try expectProblem(problems, "s/none: a bench workload needs max_tokens");
    try expectProblem(problems, "s/none: a bench workload needs repeat");
    try expectProblem(problems, "s/both: needs exactly one of prompt_tokens and prompt");
    try expectProblem(problems, "s/both: ctx must be positive");
    try expectProblem(problems, "s/both: max_tokens must be positive");
    try expectProblem(problems, "s/both: repeat must be positive");
    try expectProblem(problems, "s/nomodel: kind speculative needs model");
    try expectProblem(problems, "s/rawtokens: raw applies to a text prompt only");
    try expectProblem(problems, "s/rawtokens: draft applies to a speculative workload only");
    try expectProblem(problems, "s/cmd: a speed workload is measured by nuclis bench");
    try expectProblem(problems, "q/nocmd: kind quality needs command");
    try expectProblem(problems, "q/benchy: kind agent takes no bench fields");
    try expectProblem(problems, "q/benchy: only a bench workload refreshes a result");
    try expectProblem(problems, "k/model: a kernels workload takes no model");
    try expectProblem(problems, "p/bad: command names an unknown placeholder {bogus}");
    try expectProblem(problems, "p/bad: command uses {model} but the workload has no model");
    try expectProblem(problems, "p/bad: command uses {fixture} but the workload has no fixture");
    try expectProblem(problems, "p/bad: command has an empty argument");
    try expectProblem(problems, "r/where: result 'docs/x.md' must be a bench/results/*.json path");
}

test "bad ZON is a typed error, and an empty manifest is a problem" {
    var s: Scene = try .init();
    defer s.deinit();
    const a = s.state.allocator();
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .workloads = "));
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .workloads = .{}, .bogus = 1 }"));
    try testing.expectError(error.InvalidZon, parse(testing.allocator, a, ".{ .workloads = .{ .{ .name = \"x\", .kind = .unknown } } }"));
    try expectProblem(try s.checkText(".{ .workloads = .{} }"), "no workloads");
}

test "a model with no index is a problem, and the index refuses other schemas" {
    var s: Scene = try .init();
    defer s.deinit();
    const a = s.state.allocator();
    const m = try parse(testing.allocator, a, ".{ .workloads = .{ .{ .name = \"m/x\", .kind = .memory, .model = \"inkling-2-mini\", .command = .{\"true\"} } } }");
    try expectProblem(try check(a, testing.io, s.root, m, null), "model inkling-2-mini: app/catalog.json is missing");
    try testing.expectError(error.UnknownSchema, Catalog.fromText(a, "{\"schema_version\": 1, \"artifacts\": []}"));
    try testing.expectError(error.InvalidIndex, Catalog.fromText(a, "{\"schema_version\": 2}"));
    try testing.expectError(error.InvalidIndex, Catalog.fromText(a, "{not json"));
}

test "entries resolve under NUCLIS_HOME, else HOME/.nuclis" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const c = try Catalog.fromText(a, sample_catalog);
    var env: Environ.Map = .init(a);
    try testing.expectError(error.NoModelsRoot, resolveEntry(a, c, &env, "inkling-2-mini"));
    try env.put("HOME", "/h");
    try testing.expectEqualStrings("/h/.nuclis/models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf", try resolveEntry(a, c, &env, "inkling-2-mini"));
    try env.put("NUCLIS_HOME", "/data/nuclis");
    try testing.expectEqualStrings("/data/nuclis/models/Qwen/Qwen3-TTS/model.safetensors", try resolveEntry(a, c, &env, "qwen3-tts-1.7b-customvoice"));
    // A relative NUCLIS_HOME is not a data root.
    try env.put("NUCLIS_HOME", "relative");
    try testing.expectEqualStrings("/h/.nuclis/models", (try modelsRoot(a, &env)).?);
    try testing.expectError(error.UnknownEntry, resolveEntry(a, c, &env, "absent"));
    try testing.expectError(error.NoMainFile, resolveEntry(a, c, &env, "no-main"));
    try testing.expectError(error.NoCatalog, resolveEntry(a, null, &env, "inkling-2-mini"));
}

test "a bench workload plans one run per token array, a command one run" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const m = try parse(testing.allocator, a, sample);
    const sub: Substitutions = .{ .model = "/m/ink.gguf", .entry = "inkling-2-mini" };

    const speed = try plan(a, &m.workloads[0], sub);
    try testing.expectEqual(@as(usize, 2), speed.len);
    const expected_speed = [_][]const u8{ nuclis_binary, "bench", "--backend", "metal", "--model", "/m/ink.gguf", "--prompt-tokens", "fx/prompt-4096.json", "--max-tokens", "128", "--ctx-size", "32768", "--kv", "f16", "--warmup", "1", "--repeat", "3", "--speculative", "off", "--json" };
    try testing.expectEqual(expected_speed.len, speed[1].len);
    for (expected_speed, speed[1]) |want, got| try testing.expectEqualStrings(want, got);

    const draft = try plan(a, &m.workloads[1], sub);
    try testing.expectEqual(@as(usize, 1), draft.len);
    const expected_draft = [_][]const u8{ nuclis_binary, "bench", "--backend", "metal", "--model", "inkling-2-mini", "--prompt", "Write a Zig function.", "--raw", "--max-tokens", "128", "--ctx-size", "32768", "--kv", "f16", "--warmup", "1", "--repeat", "3", "--speculative", "on", "--draft", "dspark", "--json" };
    try testing.expectEqual(expected_draft.len, draft[0].len);
    for (expected_draft, draft[0]) |want, got| try testing.expectEqualStrings(want, got);

    const stats = try plan(a, &m.workloads[2], sub);
    try testing.expectEqualStrings("/m/ink.gguf", stats[0][2]);

    const tts = try plan(a, &m.workloads[3], .{ .model = "/m/Qwen/model.safetensors", .entry = "qwen3-tts-1.7b-customvoice" });
    const expected_tts = [_][]const u8{ "python3", "wer.py", "--nuclis", nuclis_binary, "--speak", "fx/tts.json", "--tts-model", "/m/Qwen", "--name=qwen3-tts-1.7b-customvoice" };
    try testing.expectEqual(expected_tts.len, tts[0].len);
    for (expected_tts, tts[0]) |want, got| try testing.expectEqualStrings(want, got);
}

test "patterns: star, question mark, and whole names" {
    try testing.expect(matches("qwen4/*", "qwen4/prose512"));
    try testing.expect(matches("*/speed", "inkling2/speed"));
    try testing.expect(!matches("*/speed", "inkling2/speed-64k"));
    try testing.expect(matches("kernels/m?tvec", "kernels/matvec"));
    try testing.expect(matches("*", ""));
    try testing.expect(!matches("qwen4", "qwen4/code"));
    try testing.expect(validName("gemma4-e4b/speed-64k"));
    try testing.expect(!validName("/x"));
    try testing.expect(!validName("a//b"));
    try testing.expect(!validName(""));
}
