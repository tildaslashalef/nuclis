//! Runs selected gates. Each gate's models are resolved to files on disk
//! (`catalog.zig`); a gate whose model is absent is skipped and said so.
//! A gate with a `command` runs it; any other is planned from its template:
//! `trace` and `perplexity` run `verify-harness`, then a trace is compared
//! in process (`compare.zig`); `generation`, `speculative`, `media`, and
//! `depth` run `verify-harness generation`. A remembered pass under the same key
//! covers a gate, and each run's seconds are recorded, both under the main
//! checkout's `.zig-cache/gates/`. `--strict` makes a skip fail; a fast gate
//! over a minute is named, because it belongs in `verify-all`.
const std = @import("std");
const manifest = @import("manifest.zig");
const cache = @import("cache.zig");
const catalog = @import("catalog.zig");
const compare = @import("compare.zig");
const trace = @import("trace.zig");
const Allocator = std.mem.Allocator;
const Gate = manifest.Gate;

pub const Options = struct {
    dry_run: bool = false,
    no_cache: bool = false,
    strict: bool = false,
};

/// A `fast` gate past this belongs in the `full` tier.
pub const fast_budget_seconds = 60.0;
/// The binaries the gates run, relative to the repository root.
pub const nuclis_binary = "zig-out/bin/nuclis";
pub const harness_binary = "zig-out/bin/verify-harness";
/// Each trace gate's scratch, `<scratch_root>/<gate>/`, under the root;
/// removed when the gate passes, kept for a look when it fails.
pub const scratch_root = ".zig-cache/verify-tmp";
/// The depth gates' shared prefix cache, under the main checkout.
pub const prefix_cache = ".zig-cache/speed/prefix";
/// Downloaded corpora, under the main checkout; `{data}` in a command.
pub const data_root = ".zig-cache/data";
/// Where WikiText-2's test split may be, under the main checkout or the root.
pub const text_paths = [_][]const u8{
    ".zig-cache/data/eval/wikitext-2-raw/wiki.test.raw",
};
/// The fetchers, run once a session when a selected gate needs their corpus.
pub const eval_fetch = [_][]const u8{ "python3", "scripts/fixtures/eval-corpus.py", "fetch" };
pub const speech_fetch = [_][]const u8{ "python3", "scripts/fixtures/speech-corpus.py", "fetch" };
/// The speech corpus's manifest, the fixture of the gates that read it.
pub const speech_corpus = "fixtures/corpora/speech-corpus.json";
const prompt_tokens_name = "prompt-tokens.json";

/// `planned` is a gate `--dry-run` would have run.
pub const Outcome = enum { passed, cached, skipped, failed, planned };

/// One run's counts, for the summary and the exit status.
pub const Tally = struct {
    passed: usize = 0,
    cached: usize = 0,
    skipped: usize = 0,
    failed: usize = 0,
    planned: usize = 0,

    fn add(t: *Tally, outcome: Outcome) void {
        switch (outcome) {
            .passed => t.passed += 1,
            .cached => t.cached += 1,
            .skipped => t.skipped += 1,
            .failed => t.failed += 1,
            .planned => t.planned += 1,
        }
    }

    /// 1 when a gate failed, or under `strict` when one was skipped.
    pub fn status(t: Tally, strict: bool) u8 {
        return if (t.failed > 0 or (strict and t.skipped > 0)) 1 else 0;
    }
};

/// One of a gate's models, resolved to a file.
pub const Resolved = struct {
    alias: []const u8,
    /// The file, absolute or root-relative; `alias` alone when unresolvable.
    path: []const u8,
    /// The index entry the manifest named it by, if any.
    entry: ?[]const u8 = null,
    present: bool,
    /// Why `path` could not be resolved (an entry the index lacks).
    problem: ?[]const u8 = null,
};

/// A gate's models on disk.
pub const Models = struct {
    model: ?Resolved = null,
    draft_model: ?Resolved = null,
    mmproj: ?Resolved = null,
    /// The audio twin a media audio gate compares its encoder against.
    twin: ?Resolved = null,

    fn list(m: *const Models) [4]?Resolved {
        return .{ m.model, m.draft_model, m.mmproj, m.twin };
    }

    /// The first model not on disk, or null when every one is.
    pub fn missing(m: *const Models) ?Resolved {
        const all = m.list();
        for (all) |maybe| {
            const r = maybe orelse continue;
            if (!r.present) return r;
        }
        return null;
    }
};

/// Resolves one manifest model: an index entry's main file, or a path.
pub fn resolveRef(
    arena: Allocator,
    io: std.Io,
    root: []const u8,
    env: *const std.process.Environ.Map,
    index: ?catalog.Catalog,
    ref: *const manifest.ModelRef,
) Allocator.Error!Resolved {
    if (ref.path) |raw| {
        const path = try catalog.resolvePath(arena, io, root, env, raw);
        return .{ .alias = ref.alias, .path = path, .present = catalog.exists(io, path) };
    }
    const name = ref.catalog orelse return .{ .alias = ref.alias, .path = ref.alias, .present = false, .problem = "names neither an entry nor a path" };
    const path = catalog.resolveEntry(arena, index, env, name, "main") catch |err| {
        const problem = switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.NoCatalog => "there is no app/catalog.json to resolve it",
            error.UnknownEntry => try arena.print("{s} is not an entry of app/catalog.json", .{name}),
            error.UnknownFile => try arena.print("{s} has no main file", .{name}),
            error.NoModelsRoot => "neither NUCLIS_HOME nor HOME is set",
        };
        return .{ .alias = ref.alias, .path = name, .entry = name, .present = false, .problem = problem };
    };
    return .{ .alias = ref.alias, .path = path, .entry = name, .present = catalog.exists(io, path) };
}

/// Every model `gate` reads, resolved. A media audio gate's twin is the one
/// other `*_mmproj` model of its manifest; with none, or several, it runs
/// without one.
pub fn resolveModels(
    arena: Allocator,
    io: std.Io,
    root: []const u8,
    env: *const std.process.Environ.Map,
    index: ?catalog.Catalog,
    gate: *const Gate,
) Allocator.Error!Models {
    var models: Models = .{};
    if (gate.model) |ref| models.model = try resolveRef(arena, io, root, env, index, ref);
    if (gate.draft_model) |ref| models.draft_model = try resolveRef(arena, io, root, env, index, ref);
    if (gate.mmproj) |ref| models.mmproj = try resolveRef(arena, io, root, env, index, ref);
    if (twinOf(gate)) |ref| models.twin = try resolveRef(arena, io, root, env, index, ref);
    return models;
}

fn twinOf(gate: *const Gate) ?*const manifest.ModelRef {
    if (gate.spec.template != .media or !std.mem.startsWith(u8, gate.spec.variant orelse "", "audio")) return null;
    const own = if (gate.mmproj) |m| m.alias else "";
    var found: ?*const manifest.ModelRef = null;
    for (gate.models) |*ref| {
        if (!std.mem.endsWith(u8, ref.alias, "_mmproj") or std.mem.eql(u8, ref.alias, own)) continue;
        if (found != null) return null;
        found = ref;
    }
    return found;
}

/// What a planned gate needs beyond itself.
pub const Env = struct {
    /// The main checkout, whose prefix cache the depth gates share.
    main_root: []const u8 = ".",
    /// WikiText-2's test split, or null when it is not on disk.
    text: ?[]const u8 = null,
};

/// A container's `prompt-tokens.json`, written to `to` before the command.
pub const Extract = struct { container: []const u8, to: []const u8 };

/// The comparison of the command's trace against the fixture.
pub const Check = struct { native: []const u8, reference: []const u8, options: compare.Options };

/// One gate's work: a command, the scratch it writes, and what is compared.
pub const Step = struct {
    argv: []const []const u8,
    /// `<scratch_root>/<gate>`, emptied before the command, when it has one.
    scratch: ?[]const u8 = null,
    /// The trace directory the command writes, inside `scratch`; created
    /// before the command.
    out_dir: ?[]const u8 = null,
    extract: ?Extract = null,
    check: ?Check = null,
};

pub const Plan = union(enum) {
    run: Step,
    /// Why there is nothing to run.
    skip: []const u8,
};

/// The gate's work; pure but for listing a media fixture's clips.
pub fn plan(arena: Allocator, io: std.Io, gate: *const Gate, models: *const Models, env: Env) !Plan {
    const spec = gate.spec;
    if (spec.command.len > 0) return .{ .run = .{ .argv = try expand(arena, gate, models, env) } };
    const model = models.model orelse return switch (spec.template) {
        .exact => .{ .skip = "an exact gate without a command has nothing to run" },
        else => .{ .skip = "no model" },
    };
    const scratch = try std.fs.path.join(arena, &.{ scratch_root, gate.name });
    return switch (spec.template) {
        .exact => .{ .skip = "an exact gate without a command has nothing to run" },
        .stages => .{ .skip = "the stages template has no runner yet" },
        .trace => try traceStep(arena, gate, &model, scratch),
        .perplexity => try perplexityStep(arena, gate, &model, env),
        .generation => try generationStep(arena, gate, &model),
        .speculative => try speculativeStep(arena, gate, &model, models.draft_model, scratch),
        .media => try mediaStep(arena, io, gate, &model, models),
        .depth => try depthStep(arena, gate, &model, models.draft_model, env),
    };
}

/// The cache a gate names, else the configuration's default for its executor.
fn cacheOf(spec: *const manifest.GateSpec) manifest.CachePrecision {
    return spec.cache orelse if (spec.executor == .cpu) .f32 else .f16;
}

fn backendOf(spec: *const manifest.GateSpec) []const u8 {
    return if (spec.executor == .cpu) "cpu" else "metal";
}

fn bounds(spec: *const manifest.GateSpec, options: compare.Options) compare.Options {
    var out = options;
    if (spec.max_abs) |v| out.max_absolute = v;
    if (spec.rel_rms) |v| out.max_relative_rms = v;
    return out;
}

/// `fixture/prompt-tokens.json`, or the container's entry extracted into
/// `scratch` first.
fn promptTokens(arena: Allocator, fixture: []const u8, scratch: []const u8) Allocator.Error!struct { path: []const u8, extract: ?Extract } {
    if (std.mem.endsWith(u8, fixture, trace.extension)) {
        const to = try std.fs.path.join(arena, &.{ scratch, prompt_tokens_name });
        return .{ .path = to, .extract = .{ .container = fixture, .to = to } };
    }
    return .{ .path = try std.fs.path.join(arena, &.{ fixture, prompt_tokens_name }), .extract = null };
}

/// `verify-harness generation MODEL [--metal]`, to which each template adds
/// its flags.
fn checkBase(arena: Allocator, spec: *const manifest.GateSpec, model: *const Resolved) Allocator.Error!std.ArrayList([]const u8) {
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(arena, &.{ harness_binary, "generation", model.path });
    if (spec.executor == .metal) try argv.append(arena, "--metal");
    return argv;
}

fn traceStep(arena: Allocator, gate: *const Gate, model: *const Resolved, scratch: []const u8) !Plan {
    const spec = gate.spec;
    const fixture = spec.fixture orelse return .{ .skip = "a trace gate needs its fixture" };
    const tokens = try promptTokens(arena, fixture, scratch);
    // The long-history fixture is a session restored into the CPU reference
    // at depth, which the generation check runs and compares itself.
    if (std.mem.eql(u8, spec.variant orelse "", "long-history")) {
        if (spec.executor != .metal) return .{ .skip = "the long-history check runs on Metal only" };
        var argv = try checkBase(arena, spec, model);
        try argv.appendSlice(arena, &.{ "--long-history", tokens.path });
        return .{ .run = .{ .argv = argv.items, .scratch = if (tokens.extract != null) scratch else null, .extract = tokens.extract } };
    }
    const out = try std.fs.path.join(arena, &.{ scratch, "trace" });
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(arena, &.{ harness_binary, "trace", "--model", model.path, "--backend", backendOf(spec), "--kv", @tagName(cacheOf(spec)), "--prompt-tokens", tokens.path, "--out-dir", out });
    if (spec.ctx_size) |n| try argv.appendSlice(arena, &.{ "--capacity", try arena.print("{d}", .{n}) });
    return .{ .run = .{
        .argv = argv.items,
        .scratch = scratch,
        .out_dir = out,
        .extract = tokens.extract,
        .check = .{ .native = out, .reference = fixture, .options = bounds(spec, .{
            .mode = .layers,
            .positions = spec.positions orelse 0,
            .embedding = spec.embedding orelse 0,
            .layers = spec.layers orelse 0,
            .vocab = spec.vocab orelse 0,
        }) },
    } };
}

fn perplexityStep(arena: Allocator, gate: *const Gate, model: *const Resolved, env: Env) !Plan {
    const spec = gate.spec;
    const reference = spec.fixture orelse return .{ .skip = "a perplexity gate needs its reference fixture" };
    const text = env.text orelse return .{ .skip = "wikitext-2 is not on disk (python3 scripts/fixtures/eval-corpus.py fetch)" };
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(arena, &.{ harness_binary, "perplexity", "--model", model.path, "--backend", backendOf(spec), "--kv", @tagName(cacheOf(spec)), "--text", text, "--reference", reference });
    if (spec.windows) |n| try argv.appendSlice(arena, &.{ "--windows", try arena.print("{d}", .{n}) });
    if (spec.ctx_size) |n| try argv.appendSlice(arena, &.{ "--ctx-size", try arena.print("{d}", .{n}) });
    if (spec.max_ppl_delta) |d| try argv.appendSlice(arena, &.{ "--max-delta", try arena.print("{d}", .{d}) });
    return .{ .run = .{ .argv = argv.items } };
}

fn generationStep(arena: Allocator, gate: *const Gate, model: *const Resolved) !Plan {
    const spec = gate.spec;
    if (spec.cache != null or spec.expected != null or spec.max_tokens != null) {
        return .{ .skip = "the generation check runs its own protocol; it takes no cache, expected text, or token budget" };
    }
    return .{ .run = .{ .argv = (try checkBase(arena, spec, model)).items } };
}

/// The variant picks the mode: `*draft-stats`, `dspark-trace*` (the
/// drafter's flash trace, `-generic` with the generic kernels), any other
/// `*trace*` (the prediction block's trace), else the speculative check.
fn speculativeStep(arena: Allocator, gate: *const Gate, model: *const Resolved, draft: ?Resolved, scratch: []const u8) !Plan {
    const spec = gate.spec;
    const variant = spec.variant orelse "";
    var argv = try checkBase(arena, spec, model);
    var out: ?[]const u8 = null;
    if (std.mem.endsWith(u8, variant, "draft-stats")) {
        try argv.append(arena, "--draft-stats");
    } else if (std.mem.startsWith(u8, variant, "dspark-trace")) {
        if (std.mem.indexOf(u8, variant, "generic") != null) try argv.append(arena, "--generic-kernels");
        out = try std.fs.path.join(arena, &.{ scratch, "trace" });
        try argv.appendSlice(arena, &.{ "--flash-trace", out.? });
    } else if (std.mem.indexOf(u8, variant, "trace") != null) {
        out = try std.fs.path.join(arena, &.{ scratch, "trace" });
        try argv.appendSlice(arena, &.{ "--draft-trace", out.? });
    } else {
        try argv.append(arena, "--speculative-check");
    }
    // A family whose block is embedded in the main file takes no draft file
    // (Qwen4 refuses one).
    if (draft) |d| if (!std.mem.eql(u8, d.path, model.path)) try argv.appendSlice(arena, &.{ "--draft-model", d.path });
    var step: Step = .{ .argv = argv.items, .scratch = if (out != null) scratch else null, .out_dir = out };
    if (out) |native| if (spec.fixture) |fixture| if (spec.positions) |positions| if (spec.embedding) |embedding| {
        step.check = .{ .native = native, .reference = fixture, .options = bounds(spec, .{ .mode = .draft, .positions = positions, .embedding = embedding }) };
    };
    return .{ .run = step };
}

fn mediaStep(arena: Allocator, io: std.Io, gate: *const Gate, model: *const Resolved, models: *const Models) !Plan {
    const spec = gate.spec;
    const mmproj = models.mmproj orelse return .{ .skip = "a media gate needs its projector" };
    var argv = try checkBase(arena, spec, model);
    if (std.mem.startsWith(u8, spec.variant orelse "", "audio")) {
        try argv.appendSlice(arena, &.{ "--audio-check", mmproj.path });
        if (models.twin) |twin| try argv.appendSlice(arena, &.{ "--audio-twin", twin.path });
        if (spec.fixture) |fixture| {
            for (try wavClips(arena, io, fixture)) |clip| try argv.appendSlice(arena, &.{ "--audio-clip", clip });
        }
    } else {
        try argv.appendSlice(arena, &.{ "--vision-check", mmproj.path });
    }
    return .{ .run = .{ .argv = argv.items } };
}

fn depthStep(arena: Allocator, gate: *const Gate, model: *const Resolved, draft: ?Resolved, env: Env) !Plan {
    const spec = gate.spec;
    if (spec.executor != .metal) return .{ .skip = "verify-depth runs on Metal only" };
    const prompt = spec.fixture orelse return .{ .skip = "a depth gate needs its prompt fixture" };
    var argv = try checkBase(arena, spec, model);
    if (draft) |d| if (!std.mem.eql(u8, d.path, model.path)) try argv.appendSlice(arena, &.{ "--draft-model", d.path });
    try argv.appendSlice(arena, &.{ "--verify-depth", prompt, "--prefix-cache", try std.fs.path.join(arena, &.{ env.main_root, prefix_cache }) });
    if (spec.ctx_size) |n| try argv.appendSlice(arena, &.{ "--capacity", try arena.print("{d}", .{n}) });
    return .{ .run = .{ .argv = argv.items } };
}

/// The `.wav` files of directory `fixture`, sorted; none when it is not one.
fn wavClips(arena: Allocator, io: std.Io, fixture: []const u8) ![]const []const u8 {
    var clips: std.ArrayList([]const u8) = .empty;
    var dir = std.Io.Dir.cwd().openDir(io, fixture, .{ .iterate = true }) catch return clips.items;
    defer dir.close(io);
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".wav")) continue;
        try clips.append(arena, try std.fs.path.join(arena, &.{ fixture, entry.name }));
    }
    std.mem.sort([]const u8, clips.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return clips.items;
}

/// True when some argument of the command contains `needle`.
fn commandMentions(gate: *const Gate, needle: []const u8) bool {
    for (gate.spec.command) |arg| {
        if (std.mem.indexOf(u8, arg, needle) != null) return true;
    }
    return false;
}

/// True when some argument of the command runs the nuclis CLI.
fn runsNuclis(gate: *const Gate) bool {
    return commandMentions(gate, "{nuclis}");
}

/// True when the gate reads WikiText-2.
pub fn needsText(gate: *const Gate) bool {
    return gate.spec.command.len == 0 and gate.spec.template == .perplexity;
}

/// True when the gate reads the speech corpus.
pub fn needsSpeech(gate: *const Gate) bool {
    if (gate.spec.fixture) |f| if (std.mem.eql(u8, f, speech_corpus)) return true;
    return commandMentions(gate, "{data}/speech");
}

/// `{name}` placeholders a command may use, replaced by `expand`. `{model}`
/// is the file, except in a command that runs the nuclis CLI, which takes an
/// index entry by name and finds its companions (the projector) itself;
/// `{entry}` is always the name and `{model_path}` always the file (for a
/// command that starts `nuclis serve` under its own data root). `{harness}`
/// is `verify-harness`; `{data}` the main checkout's corpora.
fn placeholderValue(arena: Allocator, gate: *const Gate, models: *const Models, env: Env, name: []const u8) Allocator.Error!?[]const u8 {
    if (std.mem.eql(u8, name, "nuclis")) return nuclis_binary;
    if (std.mem.eql(u8, name, "harness")) return harness_binary;
    if (std.mem.eql(u8, name, "data")) return try std.fs.path.join(arena, &.{ env.main_root, data_root });
    if (std.mem.eql(u8, name, "fixture")) return gate.spec.fixture;
    if (std.mem.eql(u8, name, "family")) return gate.family;
    if (std.mem.eql(u8, name, "gate")) return gate.name;
    if (std.mem.eql(u8, name, "entry")) return if (models.model) |m| m.entry else null;
    if (std.mem.eql(u8, name, "model_path")) return if (models.model) |m| m.path else null;
    if (std.mem.eql(u8, name, "model")) {
        const m = models.model orelse return null;
        if (runsNuclis(gate)) if (m.entry) |entry| return entry;
        return m.path;
    }
    if (std.mem.eql(u8, name, "draft_model")) return if (models.draft_model) |m| m.path else null;
    if (std.mem.eql(u8, name, "mmproj")) return if (models.mmproj) |m| m.path else null;
    return null;
}

/// The gate's command with every known `{placeholder}` replaced; an unknown
/// one stays as written, so the command fails visibly rather than silently.
pub fn expand(arena: Allocator, gate: *const Gate, models: *const Models, env: Env) Allocator.Error![]const []const u8 {
    const argv = try arena.alloc([]const u8, gate.spec.command.len);
    for (gate.spec.command, argv) |arg, *out| {
        var text: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < arg.len) {
            if (arg[i] == '{') {
                if (std.mem.indexOfScalarPos(u8, arg, i + 1, '}')) |close| {
                    if (try placeholderValue(arena, gate, models, env, arg[i + 1 .. close])) |value| {
                        try text.appendSlice(arena, value);
                        i = close + 1;
                        continue;
                    }
                }
            }
            try text.append(arena, arg[i]);
            i += 1;
        }
        out.* = text.items;
    }
    return argv;
}

/// One line saying what `step` does, for `--dry-run` and the log.
pub fn describe(arena: Allocator, step: *const Step) Allocator.Error![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    if (step.extract) |e| try text.appendSlice(arena, try arena.print("extract {s}:{s} to {s}; ", .{ e.container, prompt_tokens_name, e.to }));
    try text.appendSlice(arena, try std.mem.join(arena, " ", step.argv));
    if (step.check) |c| {
        try text.appendSlice(arena, try arena.print("; then compare {s} against {s} ({s}, max abs {e}, relative RMS {e})", .{ c.native, c.reference, @tagName(c.options.mode), c.options.max_absolute, c.options.max_relative_rms }));
    }
    return text.items;
}

/// Path, size, and mtime of each resolved model file (and the entry it came
/// from), so a replaced file is a new key.
pub fn modelIdentity(arena: Allocator, io: std.Io, models: *const Models) Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    const all = models.list();
    for (all) |maybe| {
        const m = maybe orelse continue;
        if (m.entry) |entry| try out.appendSlice(arena, try arena.print("entry:{s} ", .{entry}));
        if (std.Io.Dir.cwd().statFile(io, m.path, .{})) |stat| {
            try out.appendSlice(arena, try arena.print("{s} {d} {d}\n", .{ m.path, stat.size, stat.mtime.nanoseconds }));
        } else |_| {
            try out.appendSlice(arena, try arena.print("{s} absent\n", .{m.path}));
        }
    }
    return out.items;
}

/// The first of `text_paths` on disk, under the main checkout, then the root.
pub fn findText(arena: Allocator, io: std.Io, main_root: []const u8, root: []const u8) Allocator.Error!?[]const u8 {
    for ([_][]const u8{ main_root, root }) |base| {
        for (text_paths) |rel| {
            const full = try std.fs.path.join(arena, &.{ base, rel });
            if (catalog.exists(io, full)) return full;
        }
    }
    return null;
}

pub const Session = struct {
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    env: *std.process.Environ.Map,
    /// The repository root the gates run in.
    root: []const u8,
    /// The main checkout; the same as `root` outside a worktree.
    main_root: []const u8 = ".",
    /// The store's directory, `cache.directory` of the main checkout.
    store: []const u8,
    toolchain: []const u8,
    optimize: []const u8 = "ReleaseSafe",
    revision: []const u8,
    options: Options,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
    index: ?catalog.Catalog = null,
    text: ?[]const u8 = null,

    /// Runs `gates` in order, then prints the tally; the exit status.
    pub fn runAll(s: *Session, gates: []const *const Gate) !u8 {
        s.index = catalog.Catalog.load(s.arena, s.io, s.root) catch |e| blk: {
            try s.err.print("note: {s} is unreadable ({s}); index-named models will be skipped\n", .{ catalog.path, @errorName(e) });
            break :blk null;
        };
        s.text = try findText(s.arena, s.io, s.main_root, s.root);
        if (!s.options.dry_run) try s.fetchCorpora(gates);
        var passes = try cache.Passes.load(s.arena, s.io, s.store);
        const times = try cache.TimesFile.load(s.arena, s.io, s.store);
        var tally: Tally = .{};
        for (gates) |gate| tally.add(try s.runOne(gate, &passes, &times));
        try s.out.print("verify: {d} passed, {d} cached, {d} skipped, {d} failed", .{ tally.passed, tally.cached, tally.skipped, tally.failed });
        if (s.options.dry_run) try s.out.print(", {d} would run", .{tally.planned});
        try s.out.writeAll("\n");
        if (tally.skipped > 0 and !s.options.strict) try s.out.writeAll("note: skipped gates did not run; --strict fails on them\n");
        try s.out.flush();
        return tally.status(s.options.strict);
    }

    fn runOne(s: *Session, gate: *const Gate, passes: *cache.Passes, times: *const cache.TimesFile) !Outcome {
        const models = try resolveModels(s.arena, s.io, s.root, s.env, s.index, gate);
        const work = try plan(s.arena, s.io, gate, &models, .{ .main_root = s.main_root, .text = s.text });
        const step = switch (work) {
            .skip => |why| {
                try s.out.print("{s}: skipped ({s})\n", .{ gate.name, why });
                return .skipped;
            },
            .run => |value| value,
        };
        const command = try describe(s.arena, &step);
        if (models.missing()) |m| {
            const why = m.problem orelse try s.arena.print("not on disk at {s}", .{m.path});
            if (s.options.dry_run) {
                try s.out.print("{s}: would skip (model {s}: {s}); it runs `{s}`\n", .{ gate.name, m.alias, why, command });
            } else {
                try s.out.print("{s}: skipped (model {s}: {s})\n", .{ gate.name, m.alias, why });
            }
            return .skipped;
        }
        const identity = try modelIdentity(s.arena, s.io, &models);
        const key = try cache.computeKey(s.arena, s.gpa, s.io, s.root, gate, s.toolchain, s.optimize, identity);
        if (!s.options.no_cache) {
            if (passes.get(&key)) |pass| {
                try s.out.print("{s}: cached (passed at {s} in {d:.1} s)\n", .{ gate.name, pass.revision, pass.seconds });
                return .cached;
            }
        }
        if (s.options.dry_run) {
            const last = if (times.times.get(gate.name)) |t| try s.arena.print(", last {d:.1} s", .{t}) else "";
            try s.out.print("{s}: would run `{s}`{s}\n", .{ gate.name, command, last });
            return .planned;
        }
        if (std.mem.startsWith(u8, step.argv[0], "zig-out/bin/") and !catalog.exists(s.io, step.argv[0])) {
            try s.out.print("{s}: FAILED ({s} is not built: {s})\n", .{ gate.name, step.argv[0], buildHint(step.argv[0]) });
            return .failed;
        }
        try s.out.print("{s}: {s}\n", .{ gate.name, command });
        try s.out.flush();
        const started = std.Io.Clock.awake.now(s.io);
        const passed = s.execute(gate, &step) catch |e| {
            try s.err.print("{s}: could not run: {s}\n", .{ gate.name, @errorName(e) });
            try s.err.flush();
            return .failed;
        };
        const seconds = secondsSince(s.io, started);
        try times.save(s.arena, s.io, &.{.{ gate.name, seconds }});
        if (gate.spec.tier == .fast and seconds > fast_budget_seconds) {
            try s.err.print("note: {s} took {d:.1}s (> 60s budget; belongs in verify-all)\n", .{ gate.name, seconds });
        }
        if (!passed) {
            try s.out.print("{s}: FAILED ({d:.1} s)\n", .{ gate.name, seconds });
            if (step.scratch) |dir| try s.out.print("{s}: its scratch is kept in {s}\n", .{ gate.name, dir });
            return .failed;
        }
        if (step.scratch) |dir| std.Io.Dir.cwd().deleteTree(s.io, dir) catch {};
        try s.out.print("{s}: passed ({d:.1} s)\n", .{ gate.name, seconds });
        try passes.put(s.arena, &key, .{ .gate = gate.name, .revision = s.revision, .seconds = seconds });
        try passes.save(s.arena, s.io);
        return .passed;
    }

    /// Fetches WikiText-2 when a selected perplexity gate needs it and it is
    /// absent, and checks the speech corpus (fetching what is missing) when a
    /// selected gate reads it. A failed fetch leaves those gates to skip or fail.
    fn fetchCorpora(s: *Session, gates: []const *const Gate) !void {
        var text = false;
        var speech = false;
        for (gates) |gate| {
            text = text or needsText(gate);
            speech = speech or needsSpeech(gate);
        }
        if (text and s.text == null) {
            try s.out.print("verify: fetching wikitext-2: {s}\n", .{try std.mem.join(s.arena, " ", &eval_fetch)});
            try s.out.flush();
            if (!(s.spawn(&eval_fetch) catch false)) try s.err.writeAll("note: the wikitext-2 fetch failed; perplexity gates will skip\n");
            s.text = try findText(s.arena, s.io, s.main_root, s.root);
        }
        if (speech) {
            try s.out.print("verify: checking the speech corpus: {s}\n", .{try std.mem.join(s.arena, " ", &speech_fetch)});
            try s.out.flush();
            if (!(s.spawn(&speech_fetch) catch false)) try s.err.writeAll("note: the speech corpus fetch failed; its gates may fail\n");
        }
        try s.err.flush();
    }

    /// Prepares the scratch, runs the command, and compares its trace; true
    /// when all of it passes.
    fn execute(s: *Session, gate: *const Gate, step: *const Step) !bool {
        if (step.scratch) |dir| {
            try std.Io.Dir.cwd().deleteTree(s.io, dir);
            try std.Io.Dir.cwd().createDirPath(s.io, dir);
        }
        if (step.out_dir) |dir| try std.Io.Dir.cwd().createDirPath(s.io, dir);
        if (step.extract) |e| try extractPromptTokens(s.gpa, s.io, e);
        if (!try s.spawn(step.argv)) return false;
        const c = step.check orelse return true;
        var where: compare.Diagnostic = .{};
        const report = compare.compare(s.arena, s.gpa, s.io, c.native, c.reference, c.options, &where) catch |e| {
            try s.out.print("{s}: the comparison failed: {s}: {s}\n", .{ gate.name, @errorName(e), where.path });
            return false;
        };
        try s.out.print("{s}: max abs {e} (bound {e}), relative RMS {e} (bound {e})\n", .{ gate.name, report.maxAbsolute(), c.options.max_absolute, report.maxRelativeRms(), c.options.max_relative_rms });
        if (report.native_greedy) |native| {
            if (!std.mem.eql(i64, native, report.reference_greedy orelse &.{})) try s.out.print("{s}: drafts {any} differ from the reference's {any}\n", .{ gate.name, native, report.reference_greedy });
        }
        return report.passed;
    }

    /// True when `argv` exits 0.
    fn spawn(s: *Session, argv: []const []const u8) !bool {
        var child = try std.process.spawn(s.io, .{ .argv = argv, .environ_map = s.env });
        defer child.kill(s.io);
        const term = try child.wait(s.io);
        return switch (term) {
            .exited => |code| code == 0,
            else => false,
        };
    }
};

/// The build command that makes `binary`.
fn buildHint(binary: []const u8) []const u8 {
    if (std.mem.eql(u8, binary, harness_binary)) return "zig build verify-harness";
    return "zig build";
}

/// Writes the container's `prompt-tokens.json` to `e.to`, its digest checked.
fn extractPromptTokens(gpa: Allocator, io: std.Io, e: Extract) !void {
    var container = try trace.open(gpa, io, e.container);
    defer container.deinit();
    try container.verifyAll(null);
    const entry = container.find(prompt_tokens_name) orelse return error.MissingPromptTokens;
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = e.to, .data = container.entryBytes(entry) });
}

fn secondsSince(io: std.Io, started: std.Io.Timestamp) f64 {
    const elapsed = started.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(elapsed)) / std.time.ns_per_s;
}

const testing = std.testing;

fn present(alias: []const u8, path: []const u8) Resolved {
    return .{ .alias = alias, .path = path, .present = true };
}

fn expectArgv(expected: []const []const u8, got: []const []const u8) !void {
    errdefer {
        std.debug.print("expected:", .{});
        for (expected) |arg| std.debug.print(" {s}", .{arg});
        std.debug.print("\n     got:", .{});
        for (got) |arg| std.debug.print(" {s}", .{arg});
        std.debug.print("\n", .{});
    }
    try testing.expectEqual(expected.len, got.len);
    for (expected, got) |want, have| try testing.expectEqualStrings(want, have);
}

fn testGate(spec: *const manifest.GateSpec, name: []const u8) Gate {
    return .{ .name = name, .family = "t", .manifest = "", .spec = spec };
}

fn planned(a: Allocator, spec: *const manifest.GateSpec, name: []const u8, models: *const Models, env: Env) !Step {
    const gate = testGate(spec, name);
    return switch (try plan(a, testing.io, &gate, models, env)) {
        .run => |step| step,
        .skip => |why| {
            std.debug.print("{s} skipped: {s}\n", .{ name, why });
            return error.TestUnexpectedResult;
        },
    };
}

fn skipped(a: Allocator, spec: *const manifest.GateSpec, models: *const Models, env: Env) ![]const u8 {
    const gate = testGate(spec, "t-skip");
    return switch (try plan(a, testing.io, &gate, models, env)) {
        .run => error.TestUnexpectedResult,
        .skip => |why| why,
    };
}

test "placeholders expand to the fixture and the resolved models; unknown ones stay" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const spec: manifest.GateSpec = .{
        .template = .exact,
        .fixture = "fx/a",
        .command = &.{ "check", "--model={model}", "{draft_model}", "{fixture}/x", "{bogus}", "{", "{mmproj}", "{entry}", "{harness}", "{data}/speech/x" },
    };
    const gate = testGate(&spec, "t-exact");
    const models: Models = .{
        .model = .{ .alias = "m", .path = "/h/models/m.gguf", .entry = "tiny-1b", .present = true },
        .draft_model = present("d", "/h/models/d.gguf"),
    };
    try expectArgv(&.{ "check", "--model=/h/models/m.gguf", "/h/models/d.gguf", "fx/a/x", "{bogus}", "{", "{mmproj}", "tiny-1b", harness_binary, "/main/.zig-cache/data/speech/x" }, try expand(a, &gate, &models, .{ .main_root = "/main" }));
    try testing.expect(needsSpeech(&gate));
    try testing.expect(!needsText(&gate));
}

test "exact commands: a check binary takes the file, the nuclis CLI the entry" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const models: Models = .{
        .model = .{ .alias = "gemma4_e4b", .path = "/n/models/unsloth/g/g.gguf", .entry = "gemma-4-e4b-qat", .present = true },
        .mmproj = present("gemma4_e4b_mmproj", "/n/models/unsloth/g/mmproj-BF16.gguf"),
    };
    const vocabulary: manifest.GateSpec = .{ .template = .exact, .executor = .none, .variant = "vocabulary", .command = &.{ "{harness}", "vocabulary", "{model}" } };
    try expectArgv(&.{ harness_binary, "vocabulary", "/n/models/unsloth/g/g.gguf" }, (try planned(a, &vocabulary, "gemma4-exact-vocabulary", &models, .{})).argv);
    const asr: manifest.GateSpec = .{ .template = .media, .variant = "asr", .fixture = speech_corpus, .command = &.{ "python3", "scripts/gate/wer.py", "--nuclis", "{nuclis}", "--chat", "--model", "{model}", "--backend", "metal" } };
    try testing.expect(needsSpeech(&testGate(&asr, "a")));
    const step = try planned(a, &asr, "gemma4-media-metal-asr", &models, .{});
    try expectArgv(&.{ "python3", "scripts/gate/wer.py", "--nuclis", nuclis_binary, "--chat", "--model", "gemma-4-e4b-qat", "--backend", "metal" }, step.argv);
    try testing.expect(step.check == null and step.scratch == null);
    // A path-named model has no entry, so even the CLI gets the file.
    const by_path: Models = .{ .model = present("m", "/p/m.gguf") };
    try expectArgv(&.{ "python3", "scripts/gate/wer.py", "--nuclis", nuclis_binary, "--chat", "--model", "/p/m.gguf", "--backend", "metal" }, (try planned(a, &asr, "x", &by_path, .{})).argv);
    // `{model_path}` is the file even in a command that runs the CLI.
    const route: manifest.GateSpec = .{ .template = .exact, .variant = "file-route", .fixture = speech_corpus, .command = &.{ "python3", "scripts/gate/transcription-check.py", "route", "--nuclis", "{nuclis}", "--model", "{model_path}" } };
    try expectArgv(&.{ "python3", "scripts/gate/transcription-check.py", "route", "--nuclis", nuclis_binary, "--model", "/n/models/unsloth/g/g.gguf" }, (try planned(a, &route, "t-exact-file-route", &models, .{})).argv);
}

test "trace plans run the harness, then compare layers against the fixture" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const models: Models = .{ .model = present("gemma4_e4b", "/m/g.gguf") };
    const trace_f16: manifest.GateSpec = .{ .template = .trace, .cache = .f16, .model = "gemma4_e4b", .fixture = "fixtures/gemma4/e4b-hello-comma.nutr", .positions = 3, .embedding = 2560, .layers = 42, .vocab = 262144, .max_abs = 0.05, .rel_rms = 0.002 };
    const step = try planned(a, &trace_f16, "gemma4-trace-metal-f16", &models, .{});
    try expectArgv(&.{
        harness_binary,    "trace",
        "--model",         "/m/g.gguf",
        "--backend",       "metal",
        "--kv",            "f16",
        "--prompt-tokens", ".zig-cache/verify-tmp/gemma4-trace-metal-f16/prompt-tokens.json",
        "--out-dir",       ".zig-cache/verify-tmp/gemma4-trace-metal-f16/trace",
    }, step.argv);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/gemma4-trace-metal-f16", step.scratch.?);
    try testing.expectEqualStrings("fixtures/gemma4/e4b-hello-comma.nutr", step.extract.?.container);
    const check = step.check.?;
    try testing.expectEqualStrings(".zig-cache/verify-tmp/gemma4-trace-metal-f16/trace", check.native);
    try testing.expectEqualStrings("fixtures/gemma4/e4b-hello-comma.nutr", check.reference);
    try testing.expectEqual(compare.Mode.layers, check.options.mode);
    try testing.expectEqual(@as(u32, 3), check.options.positions);
    try testing.expectEqual(@as(u32, 42), check.options.layers);
    try testing.expectEqual(@as(u32, 262144), check.options.vocab);
    try testing.expectEqual(@as(f64, 0.05), check.options.max_absolute);
    try testing.expectEqual(@as(f64, 0.002), check.options.max_relative_rms);

    // The CPU reference without a named cache keeps F32, and the default bounds.
    const cpu: manifest.GateSpec = .{ .template = .trace, .executor = .cpu, .model = "gemma4_e4b", .fixture = "fx/t", .positions = 3, .embedding = 2560, .layers = 42, .vocab = 262144, .ctx_size = 64 };
    const cpu_step = try planned(a, &cpu, "gemma4-trace-cpu", &models, .{});
    try expectArgv(&.{ harness_binary, "trace", "--model", "/m/g.gguf", "--backend", "cpu", "--kv", "f32", "--prompt-tokens", "fx/t/prompt-tokens.json", "--out-dir", ".zig-cache/verify-tmp/gemma4-trace-cpu/trace", "--capacity", "64" }, cpu_step.argv);
    try testing.expectEqual(@as(f64, 0.002), cpu_step.check.?.options.max_absolute);
    try testing.expectEqual(@as(f64, 1e-4), cpu_step.check.?.options.max_relative_rms);

    // A container fixture: its prompt tokens are extracted into the scratch.
    const nutr: manifest.GateSpec = .{ .template = .trace, .model = "gemma4_e4b", .fixture = "fx/t.nutr", .positions = 1, .embedding = 2, .layers = 1, .vocab = 2 };
    const nutr_step = try planned(a, &nutr, "t-trace-metal", &models, .{});
    try testing.expectEqualStrings("fx/t.nutr", nutr_step.extract.?.container);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/t-trace-metal/prompt-tokens.json", nutr_step.extract.?.to);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/t-trace-metal/prompt-tokens.json", nutr_step.argv[9]);
    try testing.expectEqualStrings("fx/t.nutr", nutr_step.check.?.reference);
    try testing.expect(std.mem.startsWith(u8, try describe(a, &nutr_step), "extract fx/t.nutr:prompt-tokens.json to "));

    // Qwen4's long history is the generation check's own comparison; its
    // prompt tokens come out of the container into the scratch.
    const long: manifest.GateSpec = .{ .template = .trace, .cache = .f32, .variant = "long-history", .model = "qwen4", .fixture = "fixtures/qwen4/long.nutr", .positions = 3, .embedding = 8192, .layers = 40, .vocab = 248320 };
    const long_step = try planned(a, &long, "qwen4-trace-metal-f32-long-history", &models, .{});
    try expectArgv(&.{ harness_binary, "generation", "/m/g.gguf", "--metal", "--long-history", ".zig-cache/verify-tmp/qwen4-trace-metal-f32-long-history/prompt-tokens.json" }, long_step.argv);
    try testing.expect(long_step.check == null);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/qwen4-trace-metal-f32-long-history", long_step.scratch.?);
    try testing.expectEqualStrings("fixtures/qwen4/long.nutr", long_step.extract.?.container);
    // A directory fixture is read in place, with no scratch.
    var long_dir = long;
    long_dir.fixture = "fx/long";
    const long_dir_step = try planned(a, &long_dir, "qwen4-trace-metal-f32-long-history", &models, .{});
    try testing.expectEqualStrings("fx/long/prompt-tokens.json", long_dir_step.argv[long_dir_step.argv.len - 1]);
    try testing.expect(long_dir_step.scratch == null and long_dir_step.extract == null);
}

test "perplexity plans run the harness over the text, or skip without it" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const models: Models = .{ .model = present("inkling2", "/m/i.gguf") };
    const spec: manifest.GateSpec = .{ .template = .perplexity, .model = "inkling2", .fixture = "fixtures/perplexity/inkling2-mini-wikitext2-c512x8.json", .ctx_size = 512, .windows = 2 };
    try testing.expect(needsText(&testGate(&spec, "p")));
    const env: Env = .{ .main_root = "/main", .text = "/main/.zig-cache/data/eval/wikitext-2-raw/wiki.test.raw" };
    try expectArgv(&.{
        harness_binary, "perplexity",
        "--model",      "/m/i.gguf",
        "--backend",    "metal",
        "--kv",         "f16",
        "--text",       "/main/.zig-cache/data/eval/wikitext-2-raw/wiki.test.raw",
        "--reference",  "fixtures/perplexity/inkling2-mini-wikitext2-c512x8.json",
        "--windows",    "2",
        "--ctx-size",   "512",
    }, (try planned(a, &spec, "inkling2-perplexity-metal", &models, env)).argv);
    var bounded = spec;
    bounded.max_ppl_delta = 0.05;
    bounded.executor = .cpu;
    const step = try planned(a, &bounded, "x", &models, env);
    try testing.expectEqualStrings("cpu", step.argv[5]);
    try testing.expectEqualStrings("f32", step.argv[7]);
    try testing.expectEqualStrings("--max-delta", step.argv[step.argv.len - 2]);
    try testing.expectEqualStrings("0.05", step.argv[step.argv.len - 1]);
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &spec, &models, .{}), "eval-corpus.py fetch") != null);
}

test "generation plans run the harness's generation check, on Metal or the CPU" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const models: Models = .{ .model = present("qwen4", "/m/q.gguf") };
    const metal: manifest.GateSpec = .{ .template = .generation, .model = "qwen4" };
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf", "--metal" }, (try planned(a, &metal, "qwen4-generation-metal", &models, .{})).argv);
    const cpu: manifest.GateSpec = .{ .template = .generation, .executor = .cpu, .model = "qwen4" };
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf" }, (try planned(a, &cpu, "qwen4-generation-cpu", &models, .{})).argv);
    // What the generation check cannot express is refused, never dropped.
    const cached: manifest.GateSpec = .{ .template = .generation, .cache = .f16, .model = "qwen4", .expected = "Hello", .max_tokens = 8 };
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &cached, &models, .{}), "no cache") != null);
}

test "speculative plans: each variant's mode, the draft file, and the draft comparison" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const gemma: Models = .{ .model = present("gemma4_e4b", "/m/g.gguf"), .draft_model = present("gemma4_e4b_draft", "/m/MTP/mtp.gguf") };
    const draft_trace: manifest.GateSpec = .{ .template = .speculative, .variant = "draft-trace", .model = "gemma4_e4b", .draft_model = "gemma4_e4b_draft", .fixture = "inference/src/models/fixtures/gemma4-mtp-e4b" };
    const gemma_step = try planned(a, &draft_trace, "gemma4-speculative-metal-draft-trace", &gemma, .{});
    try expectArgv(&.{ harness_binary, "generation", "/m/g.gguf", "--metal", "--draft-trace", ".zig-cache/verify-tmp/gemma4-speculative-metal-draft-trace/trace", "--draft-model", "/m/MTP/mtp.gguf" }, gemma_step.argv);
    // No positions: the check compares its rows against its fixture itself.
    try testing.expect(gemma_step.check == null);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/gemma4-speculative-metal-draft-trace", gemma_step.scratch.?);
    try testing.expectEqualStrings(".zig-cache/verify-tmp/gemma4-speculative-metal-draft-trace/trace", gemma_step.out_dir.?);

    // Qwen4's block is in the main file: no draft file, and the rows compared.
    const qwen: Models = .{ .model = present("qwen4", "/m/q.gguf"), .draft_model = present("qwen4", "/m/q.gguf") };
    const block: manifest.GateSpec = .{ .template = .speculative, .executor = .cpu, .variant = "draft-trace", .model = "qwen4", .draft_model = "qwen4", .fixture = "inference/src/models/fixtures/qwen4-mtp", .positions = 2, .embedding = 2048, .max_abs = 0.002, .rel_rms = 1e-4 };
    const qwen_step = try planned(a, &block, "qwen4-speculative-cpu-draft-trace", &qwen, .{});
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf", "--draft-trace", ".zig-cache/verify-tmp/qwen4-speculative-cpu-draft-trace/trace" }, qwen_step.argv);
    const check = qwen_step.check.?;
    try testing.expectEqual(compare.Mode.draft, check.options.mode);
    try testing.expectEqual(@as(u32, 2), check.options.positions);
    try testing.expectEqual(@as(u32, 2048), check.options.embedding);
    try testing.expectEqualStrings("inference/src/models/fixtures/qwen4-mtp", check.reference);
    const speculative: manifest.GateSpec = .{ .template = .speculative, .model = "qwen4", .draft_model = "qwen4" };
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf", "--metal", "--speculative-check" }, (try planned(a, &speculative, "qwen4-speculative-metal", &qwen, .{})).argv);
    const stats: manifest.GateSpec = .{ .template = .speculative, .tier = .full, .variant = "draft-stats", .model = "qwen4", .draft_model = "qwen4" };
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf", "--metal", "--draft-stats" }, (try planned(a, &stats, "qwen4-speculative-metal-draft-stats", &qwen, .{})).argv);

    // Inkling 2's DSpark drafter: the flash trace, plain and generic, and the loop.
    const inkling: Models = .{ .model = present("inkling2", "/m/i.gguf"), .draft_model = present("inkling2_dspark", "/m/dspark.gguf") };
    const generic: manifest.GateSpec = .{ .template = .speculative, .variant = "dspark-trace-generic", .model = "inkling2", .draft_model = "inkling2_dspark", .fixture = "fixtures/inkling2/dspark.nutr", .positions = 8, .embedding = 2304, .max_abs = 0.002, .rel_rms = 1e-4 };
    const generic_step = try planned(a, &generic, "inkling2-speculative-metal-dspark-trace-generic", &inkling, .{});
    try expectArgv(&.{ harness_binary, "generation", "/m/i.gguf", "--metal", "--generic-kernels", "--flash-trace", ".zig-cache/verify-tmp/inkling2-speculative-metal-dspark-trace-generic/trace", "--draft-model", "/m/dspark.gguf" }, generic_step.argv);
    try testing.expectEqual(@as(u32, 8), generic_step.check.?.options.positions);
    // The container is the draft comparison's reference as it stands.
    try testing.expectEqual(compare.Mode.draft, generic_step.check.?.options.mode);
    try testing.expectEqualStrings("fixtures/inkling2/dspark.nutr", generic_step.check.?.reference);
    try testing.expect(generic_step.extract == null);
    const flash: manifest.GateSpec = .{ .template = .speculative, .variant = "dspark-trace", .model = "inkling2", .draft_model = "inkling2_dspark", .fixture = "fixtures/inkling2/dspark.nutr", .positions = 8, .embedding = 2304, .max_abs = 0.05, .rel_rms = 0.008 };
    const flash_step = try planned(a, &flash, "inkling2-speculative-metal-dspark-trace", &inkling, .{});
    try expectArgv(&.{ harness_binary, "generation", "/m/i.gguf", "--metal", "--flash-trace", ".zig-cache/verify-tmp/inkling2-speculative-metal-dspark-trace/trace", "--draft-model", "/m/dspark.gguf" }, flash_step.argv);
    try testing.expectEqual(@as(f64, 0.05), flash_step.check.?.options.max_absolute);
    const loop: manifest.GateSpec = .{ .template = .speculative, .variant = "dspark", .model = "inkling2", .draft_model = "inkling2_dspark" };
    try expectArgv(&.{ harness_binary, "generation", "/m/i.gguf", "--metal", "--speculative-check", "--draft-model", "/m/dspark.gguf" }, (try planned(a, &loop, "inkling2-speculative-metal-dspark", &inkling, .{})).argv);
}

test "media plans: vision, and audio with its twin and the fixture's clips in order" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    for ([_][]const u8{ "tone-1khz.wav", "speech-2.wav", "speech-1.wav", "inputs.json" }) |name| {
        try tmp.dir.writeFile(testing.io, .{ .sub_path = name, .data = "x" });
    }
    const fixture = try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    const models: Models = .{
        .model = present("gemma4_e4b", "/m/g.gguf"),
        .mmproj = present("gemma4_e4b_mmproj", "/m/mmproj-BF16.gguf"),
        .twin = present("embeddinggemma_mmproj", "/m/eg/mmproj-BF16.gguf"),
    };
    const vision: manifest.GateSpec = .{ .template = .media, .executor = .cpu, .variant = "vision", .model = "gemma4_e4b", .mmproj = "gemma4_e4b_mmproj" };
    try expectArgv(&.{ harness_binary, "generation", "/m/g.gguf", "--vision-check", "/m/mmproj-BF16.gguf" }, (try planned(a, &vision, "gemma4-media-cpu-vision", &models, .{})).argv);
    const audio: manifest.GateSpec = .{ .template = .media, .variant = "audio", .model = "gemma4_e4b", .mmproj = "gemma4_e4b_mmproj", .fixture = fixture };
    const argv = (try planned(a, &audio, "gemma4-media-metal-audio", &models, .{})).argv;
    const clips = [_][]const u8{
        try a.print("{s}/speech-1.wav", .{fixture}),
        try a.print("{s}/speech-2.wav", .{fixture}),
        try a.print("{s}/tone-1khz.wav", .{fixture}),
    };
    try expectArgv(&.{ harness_binary, "generation", "/m/g.gguf", "--metal", "--audio-check", "/m/mmproj-BF16.gguf", "--audio-twin", "/m/eg/mmproj-BF16.gguf", "--audio-clip", clips[0], "--audio-clip", clips[1], "--audio-clip", clips[2] }, argv);
    const bare: Models = .{ .model = present("gemma4_e4b", "/m/g.gguf") };
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &vision, &bare, .{}), "projector") != null);
}

test "depth plans run verify-depth on Metal with the shared prefix cache" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const gemma: Models = .{ .model = present("gemma4_e4b", "/m/g.gguf"), .draft_model = present("gemma4_e4b_draft", "/m/MTP/mtp.gguf") };
    const deep: manifest.GateSpec = .{ .template = .depth, .tier = .full, .variant = "64k", .model = "gemma4_e4b", .draft_model = "gemma4_e4b_draft", .fixture = "fixtures/runs/gemma4-e4b/prompt-65407.json", .depth_tokens = 65407, .ctx_size = 65536 };
    try expectArgv(&.{ harness_binary, "generation", "/m/g.gguf", "--metal", "--draft-model", "/m/MTP/mtp.gguf", "--verify-depth", "fixtures/runs/gemma4-e4b/prompt-65407.json", "--prefix-cache", "/main/.zig-cache/speed/prefix", "--capacity", "65536" }, (try planned(a, &deep, "gemma4-depth-metal-64k", &gemma, .{ .main_root = "/main" })).argv);
    const qwen: Models = .{ .model = present("qwen4", "/m/q.gguf") };
    const shallow: manifest.GateSpec = .{ .template = .depth, .variant = "512", .model = "qwen4", .fixture = "fixtures/runs/qwen4/prompt-512.json", .depth_tokens = 512 };
    try expectArgv(&.{ harness_binary, "generation", "/m/q.gguf", "--metal", "--verify-depth", "fixtures/runs/qwen4/prompt-512.json", "--prefix-cache", "./.zig-cache/speed/prefix" }, (try planned(a, &shallow, "qwen4-depth-metal-512", &qwen, .{})).argv);
    var cpu = shallow;
    cpu.executor = .cpu;
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &cpu, &qwen, .{}), "Metal only") != null);
}

test "stages and command-less exact gates have nothing to run" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const models: Models = .{ .model = present("m", "/m/m.gguf") };
    const stages: manifest.GateSpec = .{ .template = .stages, .model = "m", .fixture = "fx/s.nutr" };
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &stages, &models, .{}), "no runner") != null);
    const exact: manifest.GateSpec = .{ .template = .exact, .executor = .none };
    try testing.expect(std.mem.indexOf(u8, try skipped(a, &exact, &.{}, .{}), "without a command") != null);
    // A stages gate that names a command runs it.
    const commanded: manifest.GateSpec = .{ .template = .stages, .model = "m", .fixture = "fx/s.nutr", .command = &.{ "check", "{model}", "{fixture}" } };
    try expectArgv(&.{ "check", "/m/m.gguf", "fx/s.nutr" }, (try planned(a, &commanded, "t-stages-metal", &models, .{})).argv);
}

test "models resolve through the index and the data root; an absent one is named" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const cwd = try std.process.currentPathAlloc(testing.io, a);
    const home = try std.fs.path.join(a, &.{ cwd, ".zig-cache", "tmp", &tmp.sub_path });
    try tmp.dir.createDirPath(testing.io, "models/o/a");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "models/o/a/a.gguf", .data = "weights" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "models/o/a/mmproj.gguf", .data = "projector" });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "models/o/eg-mmproj.gguf", .data = "twin" });
    const index = try catalog.Catalog.parse(a,
        \\{"schema_version": 2, "artifacts": [
        \\ {"name": "a", "defaults": {"draft": null}, "files": [{"role": "main", "variant": null, "local": "o/a/a.gguf"}]},
        \\ {"name": "b", "defaults": {"draft": null}, "files": [{"role": "main", "variant": null, "local": "o/b/b.gguf"}]}]}
    );
    var env: std.process.Environ.Map = .init(a);
    try env.put("HOME", "/nowhere");
    try env.put("NUCLIS_HOME", home);
    const refs = [_]manifest.ModelRef{
        .{ .alias = "main", .catalog = "a" },
        .{ .alias = "main_mmproj", .path = "~/.nuclis/models/o/a/mmproj.gguf" },
        .{ .alias = "eg_mmproj", .path = "~/.nuclis/models/o/eg-mmproj.gguf" },
        .{ .alias = "absent", .catalog = "b" },
        .{ .alias = "unknown", .catalog = "zzz" },
    };
    const spec: manifest.GateSpec = .{ .template = .media, .variant = "audio", .model = "main", .mmproj = "main_mmproj" };
    const gate: Gate = .{ .name = "t-media-metal-audio", .family = "t", .manifest = "", .spec = &spec, .model = &refs[0], .mmproj = &refs[1], .models = &refs };
    const models = try resolveModels(a, testing.io, ".", &env, index, &gate);
    try testing.expectEqualStrings(try std.fs.path.join(a, &.{ home, "models/o/a/a.gguf" }), models.model.?.path);
    try testing.expectEqualStrings("a", models.model.?.entry.?);
    try testing.expect(models.model.?.present and models.mmproj.?.present);
    try testing.expectEqualStrings("eg_mmproj", models.twin.?.alias);
    try testing.expect(models.missing() == null);
    const identity = try modelIdentity(a, testing.io, &models);
    try testing.expect(std.mem.startsWith(u8, identity, "entry:a "));
    try testing.expect(std.mem.indexOf(u8, identity, " 7 ") != null);

    const absent = try resolveRef(a, testing.io, ".", &env, index, &refs[3]);
    try testing.expect(!absent.present and absent.problem == null);
    const unknown = try resolveRef(a, testing.io, ".", &env, index, &refs[4]);
    try testing.expect(!unknown.present);
    try testing.expect(std.mem.indexOf(u8, unknown.problem.?, "not an entry") != null);
    const no_index = try resolveRef(a, testing.io, ".", &env, null, &refs[0]);
    try testing.expect(std.mem.indexOf(u8, no_index.problem.?, "no app/catalog.json") != null);
    const gone: Models = .{ .model = models.model, .draft_model = absent };
    try testing.expectEqualStrings("absent", gone.missing().?.alias);

    // Two other projectors: no twin is guessed.
    const crowded = [_]manifest.ModelRef{ refs[0], refs[1], refs[2], .{ .alias = "x_mmproj", .path = "/x.gguf" } };
    const ambiguous: Gate = .{ .name = "t", .family = "t", .manifest = "", .spec = &spec, .model = &crowded[0], .mmproj = &crowded[1], .models = &crowded };
    try testing.expect((try resolveModels(a, testing.io, ".", &env, index, &ambiguous)).twin == null);
}

test "the text is found under the main checkout, then the root" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const base = try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    try tmp.dir.createDirPath(testing.io, "main");
    try tmp.dir.createDirPath(testing.io, "wt/.zig-cache/data/eval/wikitext-2-raw");
    const main_root = try std.fs.path.join(a, &.{ base, "main" });
    const root = try std.fs.path.join(a, &.{ base, "wt" });
    try testing.expect(try findText(a, testing.io, main_root, root) == null);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "wt/.zig-cache/data/eval/wikitext-2-raw/wiki.test.raw", .data = "text" });
    try testing.expectEqualStrings(try std.fs.path.join(a, &.{ root, text_paths[0] }), (try findText(a, testing.io, main_root, root)).?);
}

test "a skip fails only under strict, a failure always" {
    try testing.expectEqual(@as(u8, 0), (Tally{ .passed = 2, .cached = 1 }).status(false));
    try testing.expectEqual(@as(u8, 0), (Tally{ .skipped = 1 }).status(false));
    try testing.expectEqual(@as(u8, 1), (Tally{ .skipped = 1 }).status(true));
    try testing.expectEqual(@as(u8, 1), (Tally{ .failed = 1 }).status(false));
}
