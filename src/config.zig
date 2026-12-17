//! Engine configuration: `<root>/nuclis.json`.
//!
//! One typed, sectioned file holds what would otherwise be repeated on every
//! command line: the model, backend, context, output budget, reasoning
//! effort, sampling overrides, the agent's thinking fold, and a `models`
//! registry of named entries that locate a model and carry their own
//! overrides. Five layers combine, in order: the built-in defaults
//! (`Config{}`), the model's sampling profile, the file's global sections,
//! the registry entry the model names, and the command-line `Flags`.
//! `resolve` applies them and records which layer produced each value.
//! `NUCLIS_HOME` only moves the root; there are no per-key environment
//! overrides and no per-project files.
//!
//! Sampling overrides default to `null` — "the official profile of the
//! reasoning mode" (`Profile.samplingDefaults`) — so the file never freezes a
//! model's recommended settings into user state; `config show` prints the
//! effective values and names `profile` as their source.
//!
//! `load` returns a `Loaded` that owns an arena for the file's strings;
//! `Resolved` borrows from it and must not outlive it. Every function is pure
//! over an injected `std.Io.Dir` and path, so tests run in temporary roots.
//! `Config` is the schema, walked at compile time.
const std = @import("std");
const inference = @import("inference");
const catalog = @import("catalog.zig");
const kit = @import("ui.zig");
const tui_theme = @import("tui/theme.zig");
const web = @import("web/client.zig");
const Allocator = std.mem.Allocator;

pub const ThemeName = tui_theme.Name;
pub const Backend = inference.engine.Backend;
pub const KvPrecision = inference.engine.KvPrecision;
pub const Effort = inference.profiles.Effort;
pub const Overrides = inference.sampling.Overrides;
pub const Profile = catalog.Profile;

/// The only schema this build reads and writes. Adding a key with a default
/// does not bump it (a missing key takes the default); renaming or
/// re-typing one does. The `models` registry was added to schema 1:
/// a file without it loads with an empty registry.
pub const schema_version: u32 = 1;
/// Upper bound on the file; a configuration is a few hundred bytes.
pub const max_file_bytes = 64 * 1024;
/// Range rules shared with the command-line flags (`generate`, `bench`, and
/// the chat check their resolved values against the same bounds).
pub const max_context = inference.max_capacity;
/// The longest context the gates measure; a longer one runs, with a notice.
pub const supported_context = inference.supported_context;

/// The once-a-session notice for a window past `supported_context`, or null.
pub fn pastSupported(buf: []u8, ctx_size: usize) ?[]const u8 {
    if (ctx_size <= supported_context) return null;
    return std.fmt.bufPrint(buf, "context {d} is past the supported {d}: unmeasured by the gates", .{ ctx_size, supported_context }) catch null;
}

test "a window past the supported context names both lengths" {
    var buf: [96]u8 = undefined;
    try std.testing.expectEqual(@as(?[]const u8, null), pastSupported(&buf, supported_context));
    try std.testing.expectEqualStrings("context 131072 is past the supported 65536: unmeasured by the gates", pastSupported(&buf, 131072).?);
}
/// The output budget is a stop against runaway decode, not a quality knob:
/// reasoning modes think for thousands of tokens before answering, so the
/// cap is the context's half and the default one completion's worth.
pub const max_output_tokens = 16384;
/// The largest draft block, the engine's host constant: the largest
/// proposal count any shipped drafter declares.
pub const max_draft_length = inference.engine.max_draft_length;
/// The largest image token cap a setting may name.
pub const max_image_tokens = inference.vision.max_image_tokens;

/// `serve.pin`: model names, as a JSON list or one comma-separated string
/// (what `config set serve.pin a,b` writes).
pub const Pins = union(enum) {
    names: []const []const u8,

    pub const none: Pins = .{ .names = &.{} };
    pub const description = "a list of model names, or one string of names separated by commas";
    /// The most names a list holds.
    pub const max = 8;

    pub fn fromJsonAlloc(arena: Allocator, value: std.json.Value) Allocator.Error!?Pins {
        var names: std.ArrayList([]const u8) = .empty;
        switch (value) {
            .array => |a| for (a.items) |item| {
                if (item != .string) return null;
                try names.append(arena, try arena.dupe(u8, item.string));
            },
            .string => |text| {
                var it = std.mem.splitScalar(u8, text, ',');
                while (it.next()) |part| try names.append(arena, try arena.dupe(u8, std.mem.trim(u8, part, " ")));
            },
            else => return null,
        }
        if (names.items.len > max) return null;
        for (names.items) |n| if (n.len == 0 or n.len > max_entry_name_bytes) return null;
        return .{ .names = names.items };
    }
    pub fn format(self: Pins, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        for (self.names, 0..) |n, i| w.print("{s}{s}", .{ if (i > 0) "," else "", n }) catch return "…";
        return if (self.names.len == 0) "none" else w.buffered();
    }
    pub fn jsonStringify(self: Pins, jws: anytype) !void {
        try jws.write(self.names);
    }
};

/// `generation.image_max_tokens`: the most tokens one image becomes,
/// `auto` (the projector's own maximum) or a count the projector clamps
/// to its family's range when it loads. JSON `"auto"` or an integer.
pub const ImageMaxTokens = union(enum) {
    auto,
    tokens: usize,

    pub const description = "\"auto\" or a positive integer";
    pub fn fromJson(value: std.json.Value) ?ImageMaxTokens {
        return switch (value) {
            .string => |s| if (std.mem.eql(u8, s, "auto")) .auto else null,
            .integer => |n| if (std.math.cast(usize, n)) |c| .{ .tokens = c } else null,
            else => null,
        };
    }
    /// The flag's text: `auto` or a decimal count.
    pub fn parse(text: []const u8) ?ImageMaxTokens {
        if (std.mem.eql(u8, text, "auto")) return .auto;
        return .{ .tokens = std.fmt.parseInt(usize, text, 10) catch return null };
    }
    /// The engine's form: null for `auto`.
    pub fn count(self: ImageMaxTokens) ?usize {
        return switch (self) {
            .auto => null,
            .tokens => |n| n,
        };
    }
    pub fn format(self: ImageMaxTokens, buf: []u8) []const u8 {
        return switch (self) {
            .auto => "auto",
            .tokens => |n| std.fmt.bufPrint(buf, "{d}", .{n}) catch "?",
        };
    }
    pub fn jsonStringify(self: ImageMaxTokens, jws: anytype) !void {
        switch (self) {
            .auto => try jws.write("auto"),
            .tokens => |n| try jws.write(n),
        }
    }
};
/// `bench` never takes its output budget from the file: the measurement
/// workload is a command-line matter so runs stay comparable.
pub const bench_max_tokens = 32;
/// Registry entry names are short handles (`gemma`, `qwen-q3`); the bound
/// also sizes the dotted-path buffers of the diagnostics.
pub const max_entry_name_bytes = 64;
const max_path_bytes = 160;

/// The file's shape and the built-in defaults. Section structs nest; every
/// non-struct field is a key, except `models`, a map handled by itself.
pub const Config = struct {
    schema_version: u32 = schema_version,
    engine: Engine = .{},
    generation: Generation = .{},
    agent: Agent = .{},
    decide: Decide = .{},
    embed: Embed = .{},
    speech: Speech = .{},
    transcribe: Transcribe = .{},
    serve: Serve = .{},
    web: Web = .{},
    cache: Cache = .{},
    models: Models = .{},

    pub const Engine = struct {
        /// A registry entry name, a catalogue name (`src/catalog.zig`), or a
        /// path relative to `<root>/models` unless absolute, in that order
        /// (`paths.modelPath`). Defaults to the catalogue's chat default.
        model: []const u8 = catalog.defaultFor(.generation).name,
        backend: Backend = if (inference.metal.enabled) .metal else .cpu,
        /// 64K, the supported ceiling: the agent's long tasks were tuned in
        /// this window, and Qwen3.8's session is about 4.5 GB in it
        /// (docs/benchmarks/record/benchmarks.md, 2026-11-20).
        ctx_size: usize = 65536,
        /// Attention cache precision on the GPU; the CPU reference keeps
        /// F32 unless `--kv` asks a runtime that can round to (Inkling 2).
        kv_precision: KvPrecision = .f16,
    };
    pub const Generation = struct {
        /// One completion's output, an agent step's included: room for a
        /// full reasoning budget and a long file body after it.
        max_tokens: usize = 8192,
        think: Effort = .off,
        /// Speculative decoding: propose drafts with the model's draft source
        /// and verify them in batches (docs/spec.md § Speculative decoding).
        speculative: bool = false,
        /// Drafts proposed per step, 1..`max_draft_length`.
        draft_length: usize = 4,
        /// The context depth drafting stops at: a run whose prompt reaches
        /// it decodes plainly. `null` takes the draft file's measured
        /// verdict, 0 never stops, N stops at N.
        draft_max_depth: ?usize = null,
        /// The most tokens one image becomes (`ImageMaxTokens`).
        image_max_tokens: ImageMaxTokens = .auto,
        /// Per-option overrides of the reasoning mode's profile; `null`
        /// keeps the profile's value.
        sampling: Overrides = .{},
    };
    pub const Agent = struct {
        think: Effort = .low,
        /// Start with thinking folded (Tab unfolds).
        fold_thinking: bool = true,
        /// Named palette of the terminal surface (`tui/theme.zig`). A theme
        /// changes colour, never layout, so it is a display key with no
        /// per-model meaning (registry entries do not carry one).
        theme: ThemeName = tui_theme.default_name,
        /// The project instructions file the agent's prompt carries: `auto`
        /// (AGENTS.md, then CLAUDE.md, whichever the workspace has), `off`,
        /// or a workspace-relative path (`agent/system_prompt.zig`).
        instructions: []const u8 = "auto",
        /// The most reasoning tokens one agent step spends at `low` effort
        /// before the engine closes the reasoning itself; 0 for no cap. The
        /// other efforts are uncapped.
        thinking_budget: usize = default_thinking_budget,
        /// Model steps one turn may take before it stops (and, interactive,
        /// offers to continue), 1..`max_steps`, for every model and `--print`
        /// alike.
        max_steps: usize = default_max_steps,
        /// Offer `web_search` and `web_fetch`, and `web_context` when the
        /// service answers it, served by `web.url`. Off by default: the
        /// tools and their guidelines are absent until set.
        web: bool = false,
    };
    pub const Decide = struct {
        /// The decision checkpoint `nuclis decide` opens: a registry entry
        /// of kind `decision`, a decision catalogue name, or a directory
        /// (relative to `<root>/models` unless absolute). Defaults to the
        /// catalogue's decision default.
        model: []const u8 = catalog.defaultFor(.decision).name,
    };
    pub const Embed = struct {
        /// The embedding model `nuclis embed` opens: a registry entry of
        /// kind `embedding`, an embedding catalogue name, or a GGUF path
        /// (relative to `<root>/models` unless absolute). Defaults to the
        /// catalogue's embedding default.
        model: []const u8 = catalog.defaultFor(.embedding).name,
    };
    pub const Speech = struct {
        /// The speech model `nuclis speak` and `POST /v1/audio/speech`
        /// open: a registry entry of kind `speech`, a speech catalogue
        /// name, or (for `speak`) a checkpoint directory. Defaults to the
        /// catalogue's speech default.
        model: []const u8 = catalog.defaultFor(.speech).name,
        /// The speaker a request that names none gets.
        voice: []const u8 = "sohee",
    };
    pub const Transcribe = struct {
        /// The transcription model `nuclis transcribe` and the server open:
        /// a registry entry of kind `transcription`, a transcription
        /// catalogue name, or (for `transcribe`) a GGUF's path.
        /// Defaults to the catalogue's transcription default.
        model: []const u8 = catalog.defaultFor(.transcription).name,
    };
    pub const Serve = struct {
        /// The address `nuclis serve` listens on: an IP literal or
        /// `localhost`. Beyond loopback the API is reachable from the
        /// network, with no authentication.
        host: []const u8 = "127.0.0.1",
        port: u16 = 9000,
        /// A line per request on stdout; `--quiet` turns it off for a run.
        log: bool = true,
        /// The request log's JSON lines under `<root>/logs/`
        /// (docs/guide/api.md § The request log).
        request_log: bool = true,
        /// Seconds a request on any route may wait for the GPU before `529
        /// timeout`; a clef-flash decision alone can hold it for minutes.
        timeout: u32 = 300,
        /// The memory every open model may hold together, decision and
        /// language alike; null is physical memory less a third, at most 16 GiB.
        memory_bytes: ?u64 = null,
        /// Run the hosted `web_search`, `web_fetch`, and `web_context` tool
        /// types a request asks for, against `web.url`; off refuses them.
        web: bool = false,
        /// Models opened at start that the memory budget never closes.
        pin: Pins = .none,
        /// The request body `POST /v1/audio/transcriptions` takes: an
        /// upload held whole while it is transcribed; past it, `413`.
        transcription_bytes: u64 = 256 << 20,
    };
    /// The search service behind the web tools (docs/app/agent.md § 11).
    pub const Web = struct {
        /// The service's base URL, `https` only; null when there is none.
        url: ?[]const u8 = null,
    };
    /// The agent's token cache (`completer/cache.zig`): model states kept at
    /// turn boundaries so a prefix is restored instead of prefilled again.
    pub const Cache = struct {
        /// Bytes of states kept in the process; 0 keeps none.
        memory_bytes: u64 = 4 << 30,
        /// Bytes of states kept under `<root>/cache/prefix/`; 0 disables
        /// the directory.
        disk_bytes: u64 = 8 << 30,
    };
};

/// `agent.thinking_budget`'s default, measured on Qwen3.8 and Gemma 4: 1,024
/// cut Gemma's longer steps and failed tasks on it, 4,096 cut no more and
/// cost compaction (docs/benchmarks/record/agent.md § The thinking budget).
pub const default_thinking_budget: usize = 2048;

/// `agent.max_steps`' default, and the host ceiling any setting, flag, or
/// `/steps` is held to.
pub const default_max_steps: usize = 32;
pub const max_steps: usize = 128;

/// One registry entry: where a model lives and what it overrides for that
/// model only. `path` (relative to `<root>/models` unless absolute) or
/// `repo` + `file` (the layout `model pull` writes, `<root>/models/<repo>/<file>`)
/// locate it; `revision` pins the commit `model pull <name>` fetches;
/// `mmproj` and `draft` name companion files relative to the main file's
/// directory, for the consumers and for `model pull <name> --with`; `mtp`
/// is read as `draft` for one minor release (`Models.old_mtp` names the
/// entries that still say it).
/// Every other key is `null` by default, meaning "the file's global value".
pub const ModelEntry = struct {
    /// Null is `generation`; `decision` entries are Laya checkpoints, which
    /// only `nuclis decide` opens (their `file` is the weights, their
    /// directory the checkpoint); `embedding` entries only `nuclis embed`.
    kind: ?catalog.ModelKind = null,
    path: ?[]const u8 = null,
    repo: ?[]const u8 = null,
    file: ?[]const u8 = null,
    revision: ?[]const u8 = null,
    mmproj: ?[]const u8 = null,
    draft: ?[]const u8 = null,
    /// Forces the prompt profile on a file whose template is not pinned (a
    /// finetune converted with another template revision); null selects by
    /// the file's template digest.
    profile: ?Profile = null,
    ctx_size: ?usize = null,
    generation: Generation = .{},
    agent: Agent = .{},

    pub const Generation = struct {
        max_tokens: ?usize = null,
        think: ?Effort = null,
        speculative: ?bool = null,
        /// The index artifact's draft variant (`mtp`, `dflash2`) to run
        /// with instead of its default; `draft` names a file instead.
        draft: ?[]const u8 = null,
        draft_length: ?usize = null,
        /// See `Config.Generation.draft_max_depth`; null inherits it.
        draft_max_depth: ?usize = null,
        image_max_tokens: ?ImageMaxTokens = null,
        sampling: Overrides = .{},
    };
    pub const Agent = struct {
        think: ?Effort = null,
        fold_thinking: ?bool = null,
        thinking_budget: ?usize = null,
    };
};

pub const NamedModel = struct { name: []const u8, entry: ModelEntry };

/// The registry: an object keyed by entry name in the file, a slice here
/// (a handful of entries; the file's order is kept for `show`). Names never
/// contain `/` or end in `.gguf`, so a path is never taken for one.
pub const Models = struct {
    entries: []const NamedModel = &.{},
    /// Entries read with the old `mtp` key, for the notice that names them.
    old_mtp: []const []const u8 = &.{},

    pub fn find(self: Models, name: []const u8) ?*const ModelEntry {
        for (self.entries) |*named| if (std.mem.eql(u8, named.name, name)) return &named.entry;
        return null;
    }

    /// `std.json.Stringify` calls this instead of walking the struct, so
    /// the file shows a map, not a list of `{name, entry}` pairs.
    pub fn jsonStringify(self: Models, jws: *std.json.Stringify) !void {
        try jws.beginObject();
        for (self.entries) |named| {
            try jws.objectField(named.name);
            try jws.write(named.entry);
        }
        try jws.endObject();
    }
};

/// Which layer produced a value, lowest first.
pub const Source = enum { default, profile, file, model, flag };

fn isSection(comptime T: type) bool {
    return @typeInfo(T) == .@"struct" and T != Models;
}

/// Number of keys under `T` (a key is any field that is not a section;
/// the registry has none: its keys are not part of the schema).
fn leafCount(comptime T: type) usize {
    if (T == Models) return 0;
    if (!isSection(T)) return 1;
    var n: usize = 0;
    for (@typeInfo(T).@"struct".field_types) |Field| n += leafCount(Field);
    return n;
}

/// Position of the key named by a dotted `path` in a pre-order walk of `T`.
/// Always called as `comptime leafIndex(...)`; an unknown path does not
/// compile.
fn leafIndex(comptime T: type, comptime path: []const u8) usize {
    // The walk over every field's name comparison grows with the key count;
    // the default 1,000-branch quota ran out at the fourteenth key.
    @setEvalBranchQuota(4000);
    const dot = std.mem.indexOfScalar(u8, path, '.');
    const head = if (dot) |d| path[0..d] else path;
    var offset: usize = 0;
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        if (comptime std.mem.eql(u8, field_name, head)) {
            if (Field == Models) @compileError("the registry has no key slots: " ++ path);
            if (dot) |d| return offset + leafIndex(Field, path[d + 1 ..]);
            if (isSection(Field)) @compileError("config path names a section, not a key: " ++ path);
            return offset;
        }
        offset += comptime leafCount(Field);
    }
    @compileError("no such config key: " ++ path);
}

pub const leaf_count = leafCount(Config);
/// One `Source` per key, in the walk order of `Config`.
pub const Origin = [leaf_count]Source;

/// What a speech, transcription, embedding, or decision command says when
/// Metal is asked of a build without it.
pub const no_metal_message = "this build has no Metal backend; run with --backend cpu";

/// Carries the human-readable reason for a typed error (the key path, the
/// expected type or range) since Zig errors carry no payload.
pub const Diagnostic = struct {
    buffer: [256]u8 = undefined,
    len: usize = 0,
    /// A second line after the message: where to read on (a parse error's
    /// `Run 'nuclis <command> --help' for usage.`). Its presence marks a
    /// usage error, which exits 2.
    hint_buffer: [96]u8 = undefined,
    hint_len: usize = 0,
    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buffer[0..self.len];
    }
    pub fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        self.len = if (std.fmt.bufPrint(&self.buffer, fmt, args)) |s| s.len else |_| self.buffer.len;
    }
    pub fn hint(self: *const Diagnostic) []const u8 {
        return self.hint_buffer[0..self.hint_len];
    }
    pub fn setHint(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        self.hint_len = if (std.fmt.bufPrint(&self.hint_buffer, fmt, args)) |s| s.len else |_| 0;
    }
};

pub const Loaded = struct {
    arena: std.heap.ArenaAllocator,
    config: Config = .{},
    origin: Origin = @splat(.default),
    /// Where the file was looked for, as given to `load`; empty when there
    /// was no user root.
    path: []const u8 = "",
    /// Whether a file was read (false: defaults only).
    found: bool = false,

    pub fn deinit(self: *Loaded) void {
        self.arena.deinit();
    }
    pub fn source(self: *const Loaded, comptime path: []const u8) Source {
        return self.origin[comptime leafIndex(Config, path)];
    }
};

/// Reads `path` relative to `dir` (`Dir.cwd()` with an absolute path in
/// production). A missing file yields the defaults with `found == false`
/// and never writes; every other failure is an error, and the validation
/// errors describe the offending key in `diag`. `path == null` means there
/// is no user root: defaults only.
pub fn load(alloc: Allocator, io: std.Io, dir: std.Io.Dir, path: ?[]const u8, diag: *Diagnostic) !Loaded {
    const file_path = path orelse return .{ .arena = .init(alloc) };
    const text = dir.readFileAlloc(io, file_path, alloc, .limited(max_file_bytes + 1)) catch |err| switch (err) {
        error.FileNotFound => {
            var loaded: Loaded = .{ .arena = .init(alloc) };
            errdefer loaded.deinit();
            loaded.path = try loaded.arena.allocator().dupe(u8, file_path);
            return loaded;
        },
        error.StreamTooLong => {
            diag.set("{s}: larger than {d} bytes", .{ file_path, max_file_bytes });
            return error.ConfigTooLarge;
        },
        else => return err,
    };
    defer alloc.free(text);
    return fromText(alloc, text, file_path, diag);
}

/// Parses and validates one document. Split from `load` so the error paths
/// are tested on literal text.
pub fn fromText(alloc: Allocator, text: []const u8, path: []const u8, diag: *Diagnostic) !Loaded {
    var loaded: Loaded = .{ .arena = .init(alloc), .found = true };
    errdefer loaded.deinit();
    const arena = loaded.arena.allocator();
    loaded.path = try arena.dupe(u8, path);
    // The dynamic tree is walked once and dropped; strings the config keeps
    // are copied into the arena on the way.
    const parsed = std.json.parseFromSlice(std.json.Value, alloc, text, .{}) catch |err| {
        diag.set("{s}: not valid JSON ({s})", .{ path, @errorName(err) });
        return error.InvalidConfigJson;
    };
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |object| object,
        else => {
            diag.set("{s}: the document must be a JSON object", .{path});
            return error.InvalidConfigValue;
        },
    };
    // The version is checked before the keys: a file from a newer schema
    // should say so, not fail on the first key this build does not know.
    const version = root.get("schema_version") orelse {
        diag.set("{s}: schema_version is required (this build writes {d})", .{ path, schema_version });
        return error.UnsupportedConfigVersion;
    };
    switch (version) {
        .integer => |n| if (n != schema_version) {
            diag.set("{s}: schema_version {d} is not supported by this build (it reads {d}); move the file aside, run `nuclis config init`, and copy your settings back", .{ path, n, schema_version });
            return error.UnsupportedConfigVersion;
        },
        else => {
            diag.set("{s}: schema_version must be the integer {d}", .{ path, schema_version });
            return error.UnsupportedConfigVersion;
        },
    }
    try applySection(Config, &loaded.config, root, "", &loaded.origin, 0, arena, diag);
    try validate(&loaded.config, diag);
    return loaded;
}

fn hasField(comptime T: type, name: []const u8) bool {
    inline for (@typeInfo(T).@"struct".field_names) |field_name| if (std.mem.eql(u8, field_name, name)) return true;
    return false;
}

/// Copies the keys present in `object` onto `target`, recursing into
/// sections. Unknown keys are rejected first so a typo is reported even
/// when the rest of the section is valid. `prefix` is the dotted path of
/// `object` with its trailing dot ("" at the root, "models.<name>." inside
/// a registry entry, hence a run-time string); `origin` records the file
/// layer for the keys of `Config` from slot `base` on, and `base == null`
/// (registry entries, which have no origin slots) prunes that write at
/// compile time.
fn applySection(comptime T: type, target: *T, object: std.json.ObjectMap, prefix: []const u8, origin: ?*Origin, comptime base: ?usize, arena: Allocator, diag: *Diagnostic) !void {
    var it = object.iterator();
    while (it.next()) |entry| {
        if (!hasField(T, entry.key_ptr.*)) {
            diag.set("unknown key {s}{s}", .{ prefix, entry.key_ptr.* });
            return error.UnknownConfigKey;
        }
    }
    // One buffer per nesting level: the unrolled loop below uses it for one
    // field at a time, and a recursive call brings its own frame.
    var path_buffer: [max_path_bytes]u8 = undefined;
    var prefix_buffer: [max_path_bytes]u8 = undefined;
    comptime var offset: usize = 0;
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        if (object.get(field_name)) |value| {
            const path = std.fmt.bufPrint(&path_buffer, "{s}{s}", .{ prefix, field_name }) catch unreachable;
            if (Field == Models) {
                @field(target, field_name) = switch (value) {
                    .object => |map| try parseModels(map, arena, diag),
                    else => {
                        diag.set("{s} must be an object", .{path});
                        return error.InvalidConfigValue;
                    },
                };
            } else if (comptime isSection(Field)) {
                switch (value) {
                    .object => |section| {
                        const section_prefix = std.fmt.bufPrint(&prefix_buffer, "{s}.", .{path}) catch unreachable;
                        try applySection(Field, &@field(target, field_name), section, section_prefix, origin, if (base) |b| b + offset else null, arena, diag);
                    },
                    else => {
                        diag.set("{s} must be an object", .{path});
                        return error.InvalidConfigValue;
                    },
                }
            } else {
                @field(target, field_name) = try parseLeaf(Field, value, path, arena, diag);
                if (base) |b| origin.?[b + offset] = .file;
            }
        }
        offset += comptime leafCount(Field);
    }
}

fn printable(text: []const u8) bool {
    for (text) |byte| if (byte < 0x21 or byte == 0x7f) return false;
    return true;
}

/// The registry object: every key is an entry name, every value an entry
/// parsed like a section under `models.<name>.`.
fn parseModels(map: std.json.ObjectMap, arena: Allocator, diag: *Diagnostic) !Models {
    const entries = try arena.alloc(NamedModel, map.count());
    var old_mtp: std.ArrayList([]const u8) = try .initCapacity(arena, map.count());
    var it = map.iterator();
    var index: usize = 0;
    while (it.next()) |kv| : (index += 1) {
        const name = kv.key_ptr.*;
        if (name.len == 0 or name.len > max_entry_name_bytes or !printable(name) or std.mem.indexOfScalar(u8, name, '/') != null or std.mem.endsWith(u8, name, ".gguf")) {
            diag.set("models: entry name \"{s}\" must be 1..{d} printable characters, contain no `/`, and not end in .gguf", .{ name, max_entry_name_bytes });
            return error.InvalidConfigValue;
        }
        var prefix_buffer: [max_path_bytes]u8 = undefined;
        const prefix = std.fmt.bufPrint(&prefix_buffer, "models.{s}.", .{name}) catch unreachable;
        const object = switch (kv.value_ptr.*) {
            .object => |object| object,
            else => {
                diag.set("models.{s} must be an object", .{name});
                return error.InvalidConfigValue;
            },
        };
        var entry_object = object;
        if (object.get("mtp") != null) {
            if (object.get("draft") != null) {
                diag.set("models.{s}: mtp is the old name of draft; give only draft", .{name});
                return error.InvalidConfigValue;
            }
            // A copy with the key renamed; the parsed tree stays as read.
            entry_object = .empty;
            var keys = object.iterator();
            while (keys.next()) |kv2| try entry_object.put(arena, if (std.mem.eql(u8, kv2.key_ptr.*, "mtp")) "draft" else kv2.key_ptr.*, kv2.value_ptr.*);
            old_mtp.appendAssumeCapacity(try arena.dupe(u8, name));
        }
        var entry: ModelEntry = .{};
        try applySection(ModelEntry, &entry, entry_object, prefix, null, null, arena, diag);
        entries[index] = .{ .name = try arena.dupe(u8, name), .entry = entry };
    }
    return .{ .entries = entries, .old_mtp = old_mtp.items };
}

/// What a key of type `T` accepts, for error messages.
fn describe(comptime T: type) []const u8 {
    return switch (@typeInfo(T)) {
        .bool => "true or false",
        // A narrow key (a port) names its range; a count is just non-negative.
        .int => |i| if (i.bits < 32) std.fmt.comptimePrint("an integer 0..{d}", .{std.math.maxInt(T)}) else "a non-negative integer",
        .float => "a number",
        .pointer => "a string",
        .optional => |o| "null or " ++ describe(o.child),
        .@"union" => T.description,
        .@"enum" => |e| blk: {
            comptime var names: []const u8 = "one of ";
            inline for (e.field_names, 0..) |field_name, i| names = names ++ (if (i > 0) "|" else "") ++ field_name;
            break :blk names;
        },
        else => @compileError("unsupported config key type " ++ @typeName(T)),
    };
}

fn parseLeaf(comptime T: type, value: std.json.Value, path: []const u8, arena: Allocator, diag: *Diagnostic) !T {
    return parseValue(T, T, value, path, arena, diag);
}

/// `Described` is the key's whole type for the mismatch message ("null or
/// a number" for an optional key), `T` the part being parsed.
fn parseValue(comptime T: type, comptime Described: type, value: std.json.Value, path: []const u8, arena: Allocator, diag: *Diagnostic) !T {
    switch (@typeInfo(T)) {
        .optional => |o| return if (value == .null) null else try parseValue(o.child, Described, value, path, arena, diag),
        .bool => if (value == .bool) return value.bool,
        .int => if (value == .integer) {
            if (std.math.cast(T, value.integer)) |n| return n;
        },
        .float => switch (value) {
            .integer => |n| return @floatFromInt(n),
            .float => |f| return @floatCast(f),
            else => {},
        },
        .@"enum" => if (value == .string) {
            if (std.meta.stringToEnum(T, value.string)) |tag| return tag;
        },
        .pointer => if (value == .string) {
            if (value.string.len > 0) return try arena.dupe(u8, value.string);
            diag.set("{s} must not be empty", .{path});
            return error.InvalidConfigValue;
        },
        .@"union" => if (@hasDecl(T, "fromJsonAlloc")) {
            if (try T.fromJsonAlloc(arena, value)) |v| return v;
        } else if (T.fromJson(value)) |v| return v,
        else => @compileError("unsupported config key type " ++ @typeName(T)),
    }
    diag.set("{s} must be {s}", .{ path, comptime describe(Described) });
    return error.InvalidConfigValue;
}

/// A reasoning budget may be 0 (no cap), unlike the other counts.
fn validateBudget(value: usize, path: []const u8, diag: *Diagnostic) !void {
    if (value > max_output_tokens) {
        diag.set("{s} must be 0..{d} (found {d})", .{ path, max_output_tokens, value });
        return error.InvalidConfigValue;
    }
}

/// `serve.transcription_bytes`' bound: an upload is held in memory.
const max_transcription_bytes: usize = 4 << 30;

/// A depth cap is 0 (never) or a position the build's ceiling holds.
fn validateDepth(value: usize, path: []const u8, diag: *Diagnostic) !void {
    if (value > max_context) {
        diag.set("{s} must be 0..{d} (found {d})", .{ path, max_context, value });
        return error.InvalidConfigValue;
    }
}

fn validateRange(value: usize, path: []const u8, max: usize, diag: *Diagnostic) !void {
    if (value == 0 or value > max) {
        diag.set("{s} must be 1..{d} (found {d})", .{ path, max, value });
        return error.InvalidConfigValue;
    }
}

/// Each sampling option is checked alone through `Sampler.init` so the
/// message names the key and the rule stays in the sampler.
fn validateSampling(overrides: Overrides, path: []const u8, diag: *Diagnostic) !void {
    inline for (@typeInfo(Overrides).@"struct".field_names) |field_name| {
        if (@field(overrides, field_name)) |value| {
            var one: Overrides = .{};
            @field(one, field_name) = value;
            _ = inference.sampling.Sampler.init(0, (inference.sampling.Options{}).override(one)) catch {
                diag.set("{s}.{s} is out of range (found {d})", .{ path, field_name, value });
                return error.InvalidConfigValue;
            };
        }
    }
}

/// Range rules, the same the commands apply to flags, for the global
/// sections and every registry entry; an entry must locate its model one
/// way (`path`, or `repo` and `file`).
fn validate(cfg: *const Config, diag: *Diagnostic) !void {
    try validateRange(cfg.engine.ctx_size, "engine.ctx_size", max_context, diag);
    try validateRange(cfg.generation.max_tokens, "generation.max_tokens", max_output_tokens, diag);
    try validateRange(cfg.generation.draft_length, "generation.draft_length", max_draft_length, diag);
    if (cfg.generation.draft_max_depth) |n| try validateDepth(n, "generation.draft_max_depth", diag);
    if (cfg.generation.image_max_tokens.count()) |n| try validateRange(n, "generation.image_max_tokens", max_image_tokens, diag);
    try validateBudget(cfg.agent.thinking_budget, "agent.thinking_budget", diag);
    if (cfg.agent.max_steps == 0 or cfg.agent.max_steps > max_steps) {
        diag.set("agent.max_steps must be 1..{d} (found {d})", .{ max_steps, cfg.agent.max_steps });
        return error.InvalidConfigValue;
    }
    try validateSampling(cfg.generation.sampling, "generation.sampling", diag);
    try validateWeb(cfg, diag);
    try validateRange(cfg.serve.transcription_bytes, "serve.transcription_bytes", max_transcription_bytes, diag);
    for (cfg.models.entries) |named| {
        const e = named.entry;
        var buffer: [max_path_bytes]u8 = undefined;
        const prefix = std.fmt.bufPrint(&buffer, "models.{s}", .{named.name}) catch unreachable;
        if (e.path != null and (e.repo != null or e.file != null or e.revision != null)) {
            diag.set("{s}: path excludes repo, file, and revision", .{prefix});
            return error.InvalidConfigValue;
        }
        // An entry named as a catalogue entry shadows it (`paths.modelPath`
        // tries the registry first), so it may only restate the catalogue's
        // location; another file wants another name.
        if (catalog.find(named.name)) |c| {
            const same = e.path == null and e.repo != null and e.file != null and std.mem.eql(u8, e.repo.?, c.repo) and std.mem.eql(u8, e.file.?, c.main().path);
            if (!same) {
                diag.set("{s}: {s} is a catalogue name pinned to {s}/{s}; an entry under it may not locate another file (choose another name)", .{ prefix, named.name, c.repo, c.main().path });
                return error.InvalidConfigValue;
            }
        }
        if (e.path == null and (e.repo == null or e.file == null)) {
            diag.set("{s}: needs path, or repo and file", .{prefix});
            return error.InvalidConfigValue;
        }
        if (e.repo) |repo| if (std.mem.count(u8, repo, "/") != 1 or repo[0] == '/' or repo[repo.len - 1] == '/') {
            diag.set("{s}.repo must be owner/repo (found {s})", .{ prefix, repo });
            return error.InvalidConfigValue;
        };
        var key_buffer: [max_path_bytes]u8 = undefined;
        if (e.ctx_size) |n| try validateRange(n, std.fmt.bufPrint(&key_buffer, "{s}.ctx_size", .{prefix}) catch unreachable, max_context, diag);
        if (e.generation.max_tokens) |n| try validateRange(n, std.fmt.bufPrint(&key_buffer, "{s}.generation.max_tokens", .{prefix}) catch unreachable, max_output_tokens, diag);
        if (e.generation.draft_length) |n| try validateRange(n, std.fmt.bufPrint(&key_buffer, "{s}.generation.draft_length", .{prefix}) catch unreachable, max_draft_length, diag);
        if (e.generation.draft_max_depth) |n| try validateDepth(n, std.fmt.bufPrint(&key_buffer, "{s}.generation.draft_max_depth", .{prefix}) catch unreachable, diag);
        if (e.agent.thinking_budget) |n| try validateBudget(n, std.fmt.bufPrint(&key_buffer, "{s}.agent.thinking_budget", .{prefix}) catch unreachable, diag);
        if (e.generation.image_max_tokens) |v| if (v.count()) |n| try validateRange(n, std.fmt.bufPrint(&key_buffer, "{s}.generation.image_max_tokens", .{prefix}) catch unreachable, max_image_tokens, diag);
        try validateSampling(e.generation.sampling, std.fmt.bufPrint(&key_buffer, "{s}.generation.sampling", .{prefix}) catch unreachable, diag);
    }
}

/// `web.url` follows `web.validBase` (https, or http on loopback for a local
/// stand-in); a surface switched on needs it.
fn validateWeb(cfg: *const Config, diag: *Diagnostic) !void {
    if (cfg.web.url) |url| if (!web.validBase(url)) {
        diag.set("web.url must be an https URL (http only on loopback) with a host and no credentials, query, or fragment (found {s})", .{url});
        return error.InvalidConfigValue;
    };
    if (cfg.web.url == null) {
        if (cfg.agent.web) {
            diag.set("agent.web is on but web.url names no search service", .{});
            return error.InvalidConfigValue;
        }
        if (cfg.serve.web) {
            diag.set("serve.web is on but web.url names no search service", .{});
            return error.InvalidConfigValue;
        }
    }
}

/// The command-line layer: only what the user stated. `--model` is passed
/// to `resolve` beside these because it selects the registry entry as well
/// as naming the file (`paths.modelPath` turns the value into a path).
pub const Flags = struct {
    backend: ?Backend = null,
    ctx_size: ?usize = null,
    kv: ?KvPrecision = null,
    max_tokens: ?usize = null,
    think: ?Effort = null,
    speculative: ?bool = null,
    /// `--draft <variant>`: see `ModelEntry.Generation.draft`.
    draft: ?[]const u8 = null,
    draft_length: ?usize = null,
    /// `--draft-max-depth`: 0 never stops drafting by depth.
    draft_max_depth: ?usize = null,
    image_max_tokens: ?ImageMaxTokens = null,
    /// `--thinking-budget`, the agent's only.
    thinking_budget: ?usize = null,
    /// `--max-steps`, the agent's only.
    max_steps: ?usize = null,
    /// `--prompt-profile`: see `ModelEntry.profile`.
    prompt_profile: ?Profile = null,
    sampling: Overrides = .{},
};

pub const Command = enum { generate, bench, agent };

/// What a command runs with after precedence. Borrows `config_file`,
/// `model`, and `entry` from the `Loaded` it came from.
pub const Resolved = struct {
    /// `--model` or `engine.model`: a registry name, a catalogue name, or a
    /// path (`paths.modelPath` decides which).
    model: []const u8,
    /// The registry entry `model` names, if any.
    entry: ?*const ModelEntry,
    /// The sampling profile the model runs with (see `pinnedProfile`), or the
    /// forced one.
    profile: Profile,
    /// A profile the flag or the registry entry forces on the file at open,
    /// whatever its template digest; null selects by digest.
    forced_profile: ?Profile,
    backend: Backend,
    ctx_size: usize,
    kv_precision: KvPrecision,
    max_tokens: usize,
    think: Effort,
    /// Speculative decoding on this run, and the drafts proposed per step.
    speculative: bool,
    draft_length: usize,
    /// The session position drafting stops at, null for none
    /// (`generation.draft_max_depth` resolved).
    draft_max_depth: ?usize = null,
    /// Where the drafter's chain stops: the draft file's verdict, else the
    /// engine's default. Not a setting.
    draft_stop: inference.draft.Stop = inference.engine.draft_stop,
    /// The draft variant asked for (`--draft`, else the entry's
    /// `generation.draft`), and the index file it chose: the variant's, else
    /// the artifact's default when the entry names no draft file.
    draft: ?[]const u8 = null,
    draft_choice: ?*const catalog.File = null,
    /// The image token cap the projector loads with.
    image_max_tokens: ImageMaxTokens,
    /// Overrides over the reasoning mode's profile (`generate`, the agent);
    /// for `bench`, the flags alone over neutral greedy options.
    sampling: Overrides,
    fold_thinking: bool,
    /// The agent's palette; the other commands ignore it.
    theme: ThemeName,
    /// `agent.instructions`: the instructions file setting, a workspace
    /// matter with no per-model override.
    instructions: []const u8,
    /// `agent.thinking_budget`; `thinkingBudget` applies it to an effort.
    thinking_budget: usize,
    /// `agent.max_steps` or `--max-steps`: a turn's step budget.
    max_steps: usize,
    /// The agent's token cache budgets.
    cache: Config.Cache,
    /// The search service the agent's web tools use; null unless
    /// `agent.web` is on (which `validateWeb` ties to `web.url`).
    web_url: ?[]const u8,
    /// The file the values came from; null when only defaults and flags applied.
    config_file: ?[]const u8,
    origin: Origin,
    command: Command,

    pub fn source(self: *const Resolved, comptime path: []const u8) Source {
        return self.origin[comptime leafIndex(Config, path)];
    }

    /// The drafter to attach, relative to the model file's directory (or
    /// absolute): the asked variant's index file, else the entry's `draft`,
    /// else the artifact's default. `NoSuchDraft` (said in `diag`) when the
    /// variant names nothing.
    pub fn draftFile(self: *const Resolved) error{NoSuchDraft}!?[]const u8 {
        if (self.draft != null) {
            const c = self.draft_choice orelse return error.NoSuchDraft;
            return c.path;
        }
        if (self.entry) |e| if (e.draft) |f| return f;
        return if (self.draft_choice) |c| c.path else null;
    }

    /// The reasoning mode's profile with the overrides applied: the
    /// options a sampler runs with (`bench` uses neutral options instead).
    pub fn samplingOptions(self: *const Resolved) inference.sampling.Options {
        return self.profile.samplingDefaults(self.think).override(self.sampling);
    }
};

/// Output tokens a step keeps for its answer and calls beside its reasoning:
/// `thinkingBudget` leaves them out of the cap, and the agent's fit check
/// reserves them on top of it (`completer.Reserve.step`). Non-reasoning output
/// above 2,048 tokens per step is rare (docs/app/agent-surface.md § The loop).
pub const answer_reserve: usize = 2048;

/// The reasoning cap one step runs with at `effort`: `budget` at `low`, two,
/// three, and four times it at `medium`, `high`, and `xhigh`, and never more
/// than `max_tokens` less `answer_reserve` (half of a `max_tokens` below twice
/// it), so the answer and its calls keep the rest; none at `off` or when the
/// budget is 0.
pub fn thinkingBudget(budget: usize, effort: Effort, max_tokens: usize) ?usize {
    if (budget == 0) return null;
    const scale: usize = switch (effort) {
        .off => return null,
        .low => 1,
        .medium => 2,
        .high => 3,
        .xhigh => 4,
    };
    const ceiling = @max(max_tokens -| answer_reserve, max_tokens / 2);
    return @max(@min(budget * scale, ceiling), 1);
}

/// The sampling profile belongs to the checkpoint. The catalogue records it
/// per entry so `config show` can name it without opening the file: the
/// profile a catalogue entry pins onto its file, or null for a registry
/// entry or a bare path. The pin is
/// forced at open, so a catalogue file whose own template is not pinned
/// (Bonsai renders the Qwen3.8 protocol) still renders; a file whose digest
/// is pinned detects the same profile anyway, so nothing is reported forced.
fn pinnedProfile(model: []const u8) ?Profile {
    return if (catalog.find(model)) |entry| entry.defaults.profile else null;
}

/// The index artifact `name` is, or the one whose main file the registry
/// entry locates.
pub fn artifactOf(name: []const u8, entry: ?*const ModelEntry) ?*const catalog.Artifact {
    if (entry) |e| {
        const repo = e.repo orelse return null;
        const m = catalog.findFile(repo, e.file orelse return null) orelse return null;
        return if (m.file.role == .main) m.artifact else null;
    }
    return catalog.find(name);
}

/// The index draft file a registry entry's `draft` path names, if any.
fn draftFileOf(e: ModelEntry) ?*const catalog.File {
    const m = catalog.findFile(e.repo orelse return null, e.draft orelse return null) orelse return null;
    return if (m.file.role == .draft) m.file else null;
}

/// Applies defaults < profile < file < entry < flags for one command. The
/// entry is the registry's for `model` (`--model`, else `engine.model`).
/// `bench` reads only the `engine` section and the entry's `ctx_size`: its
/// budget and sampling are command-line only.
pub fn resolve(loaded: *const Loaded, model: ?[]const u8, flags: Flags, command: Command) Resolved {
    const cfg = loaded.config;
    const name = model orelse cfg.engine.model;
    const entry = cfg.models.find(name);
    const e: ModelEntry = if (entry) |p| p.* else .{};
    const bench = command == .bench;
    // The index artifact the name or the entry's file is, and its drafter.
    const artifact = artifactOf(name, entry);
    const variant = flags.draft orelse e.generation.draft;
    const choice: ?*const catalog.File = if (artifact) |a| if (variant) |v| a.draft(v) else if (e.draft == null) a.draft(null) else null else null;
    // The same, or the main file that holds its own prediction block.
    const source: ?*const catalog.File = choice orelse if (artifact) |a| if (variant == null and e.draft == null) a.drafter(null) else null else null;
    // An entry's verdict is the default variant's, copied when it was
    // written; a variant asked for on the command line brings its own.
    const asked: ?catalog.Verdict = if (flags.draft != null) if (choice) |c| c.verdict else null else null;
    // The depth cap is never copied into an entry: the draft file in use
    // brings its verdict's, found by the entry's draft path when no variant
    // chose it.
    const draft_file: ?*const catalog.File = source orelse draftFileOf(e);
    const depth_set = flags.draft_max_depth orelse e.generation.draft_max_depth orelse cfg.generation.draft_max_depth;
    var r: Resolved = .{
        .model = name,
        .entry = entry,
        .profile = flags.prompt_profile orelse e.profile orelse pinnedProfile(name) orelse catalog.defaultFor(.generation).defaults.profile.?,
        .forced_profile = flags.prompt_profile orelse e.profile orelse pinnedProfile(name),
        .backend = flags.backend orelse cfg.engine.backend,
        .ctx_size = flags.ctx_size orelse e.ctx_size orelse cfg.engine.ctx_size,
        // The configured precision is the GPU cache's; the CPU reference
        // rounds its rows only when the command line asks.
        .kv_precision = flags.kv orelse if ((flags.backend orelse cfg.engine.backend) == .cpu) .f32 else cfg.engine.kv_precision,
        .max_tokens = flags.max_tokens orelse if (bench) bench_max_tokens else e.generation.max_tokens orelse cfg.generation.max_tokens,
        .think = flags.think orelse switch (command) {
            .generate => e.generation.think orelse cfg.generation.think,
            .agent => e.agent.think orelse cfg.agent.think,
            .bench => .off,
        },
        .speculative = flags.speculative orelse if (asked) |v| v.speculative else e.generation.speculative orelse if (source) |c| c.verdict.?.speculative else cfg.generation.speculative,
        .draft_length = flags.draft_length orelse if (asked) |v| v.draft_length else e.generation.draft_length orelse if (source) |c| c.verdict.?.draft_length else cfg.generation.draft_length,
        .draft_max_depth = if (depth_set) |n| (if (n == 0) null else n) else if (draft_file) |f| (if (f.verdict) |v| v.max_depth else null) else null,
        .draft_stop = if (draft_file) |f| (if (f.verdict) |v| v.stop orelse inference.engine.draft_stop else inference.engine.draft_stop) else inference.engine.draft_stop,
        .draft = variant,
        .draft_choice = choice,
        .image_max_tokens = flags.image_max_tokens orelse e.generation.image_max_tokens orelse cfg.generation.image_max_tokens,
        .sampling = if (bench) flags.sampling else cfg.generation.sampling.merge(e.generation.sampling).merge(flags.sampling),
        .fold_thinking = e.agent.fold_thinking orelse cfg.agent.fold_thinking,
        .theme = cfg.agent.theme,
        .instructions = cfg.agent.instructions,
        .thinking_budget = flags.thinking_budget orelse e.agent.thinking_budget orelse cfg.agent.thinking_budget,
        .max_steps = flags.max_steps orelse cfg.agent.max_steps,
        .cache = cfg.cache,
        .web_url = if (cfg.agent.web) cfg.web.url else null,
        .config_file = if (loaded.found) loaded.path else null,
        .origin = loaded.origin,
        .command = command,
    };
    const o = &r.origin;
    if (model != null) o[comptime leafIndex(Config, "engine.model")] = .flag;
    if (flags.backend != null) o[comptime leafIndex(Config, "engine.backend")] = .flag;
    if (flags.ctx_size != null) o[comptime leafIndex(Config, "engine.ctx_size")] = .flag else if (e.ctx_size != null) o[comptime leafIndex(Config, "engine.ctx_size")] = .model;
    // The CPU's F32 is its own default: the configured precision is the GPU's.
    if (flags.kv != null) o[comptime leafIndex(Config, "engine.kv_precision")] = .flag else if (r.backend == .cpu) o[comptime leafIndex(Config, "engine.kv_precision")] = .default;
    const budget = comptime leafIndex(Config, "generation.max_tokens");
    if (flags.max_tokens != null) o[budget] = .flag else if (bench) o[budget] = .default else if (e.generation.max_tokens != null) o[budget] = .model;
    // The entry's efforts are not command-specific, the flag is.
    if (e.generation.think != null) o[comptime leafIndex(Config, "generation.think")] = .model;
    if (e.agent.think != null) o[comptime leafIndex(Config, "agent.think")] = .model;
    if (flags.think != null) o[if (command == .agent) comptime leafIndex(Config, "agent.think") else comptime leafIndex(Config, "generation.think")] = .flag;
    if (e.agent.fold_thinking != null) o[comptime leafIndex(Config, "agent.fold_thinking")] = .model;
    const cap = comptime leafIndex(Config, "agent.thinking_budget");
    if (flags.thinking_budget != null) o[cap] = .flag else if (e.agent.thinking_budget != null) o[cap] = .model;
    if (flags.max_steps != null) o[comptime leafIndex(Config, "agent.max_steps")] = .flag;
    if (choice != null) {
        o[comptime leafIndex(Config, "generation.speculative")] = .model;
        o[comptime leafIndex(Config, "generation.draft_length")] = .model;
    }
    if (e.generation.speculative != null) o[comptime leafIndex(Config, "generation.speculative")] = .model;
    if (flags.speculative != null) o[comptime leafIndex(Config, "generation.speculative")] = .flag;
    if (e.generation.draft_length != null) o[comptime leafIndex(Config, "generation.draft_length")] = .model;
    if (flags.draft_length != null) o[comptime leafIndex(Config, "generation.draft_length")] = .flag;
    const depth = comptime leafIndex(Config, "generation.draft_max_depth");
    if (flags.draft_max_depth != null) o[depth] = .flag else if (e.generation.draft_max_depth != null) o[depth] = .model else if (cfg.generation.draft_max_depth == null and draft_file != null) o[depth] = .model;
    if (e.generation.image_max_tokens != null) o[comptime leafIndex(Config, "generation.image_max_tokens")] = .model;
    if (flags.image_max_tokens != null) o[comptime leafIndex(Config, "generation.image_max_tokens")] = .flag;
    inline for (@typeInfo(Overrides).@"struct".field_names) |field_name| {
        const index = comptime leafIndex(Config, "generation.sampling." ++ field_name);
        if (@field(flags.sampling, field_name) != null) o[index] = .flag else if (bench) o[index] = .default else if (@field(e.generation.sampling, field_name) != null) o[index] = .model else if (@field(cfg.generation.sampling, field_name) == null) o[index] = .profile;
    }
    return r;
}

pub const InitResult = enum { created, exists };

/// What `config init` writes: the defaults with `engine.model` set, and
/// one registry entry per installed model that needs one (`entries`, from
/// `discover.plan`); an index name resolves without an entry, so the
/// entries only show the pinned files and measured defaults beside the
/// global sections.
pub fn initial(entries: []const NamedModel, model: []const u8) Config {
    var cfg: Config = .{ .models = .{ .entries = entries } };
    cfg.engine.model = model;
    return cfg;
}

/// An index artifact as a registry entry: repository, main file, pinned
/// commit, companion file names, and its measured defaults (the default
/// draft's verdict, the agent's think settings); every other override left
/// to the global sections.
pub fn registryEntry(a: *const catalog.Artifact) ModelEntry {
    const main = a.main();
    const verdict = a.verdict();
    return .{
        .repo = a.repo,
        .file = main.path,
        .revision = a.revision,
        .mmproj = if (a.companion(.mmproj)) |c| c.path else null,
        .draft = if (a.draft(null)) |c| c.path else null,
        .generation = if (a.kind == .generation) .{ .speculative = verdict.speculative, .draft_length = verdict.draft_length } else .{},
        .agent = .{ .think = a.defaults.think, .thinking_budget = a.defaults.thinking_budget },
    };
}

/// Writes `cfg` to `path` (creating its directories) unless a file is
/// already there, which is left untouched.
pub fn init(io: std.Io, dir: std.Io.Dir, path: []const u8, cfg: Config) !InitResult {
    if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(io, parent);
    const file = dir.createFile(io, path, .{ .exclusive = true }) catch |err| switch (err) {
        error.PathAlreadyExists => return .exists,
        else => return err,
    };
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    try writeConfig(&writer.interface, cfg);
    try writer.interface.flush();
    return .created;
}

/// `cfg` as the file's text: every key spelled out, so the file shows the
/// shape of what can be set.
pub fn writeConfig(out: *std.Io.Writer, cfg: Config) !void {
    try std.json.Stringify.value(cfg, .{ .whitespace = .indent_2 }, out);
    try out.writeByte('\n');
}

/// The text an edit starts from when there is no file yet.
pub fn writeInitial(out: *std.Io.Writer) !void {
    try writeConfig(out, initial(&.{}, (Config.Engine{}).model));
}

// ----- editing the file: `config set`, `model pull --register` -----

/// Whether the dotted `path` names a key of `T` (a leaf, never a section or
/// the registry), resolved at run time against the compile-time schema.
fn isKey(comptime T: type, path: []const u8) bool {
    const dot = std.mem.indexOfScalar(u8, path, '.');
    const head = if (dot) |d| path[0..d] else path;
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        if (std.mem.eql(u8, field_name, head)) {
            if (Field == Models) return false;
            if (comptime isSection(Field)) return if (dot) |d| isKey(Field, path[d + 1 ..]) else false;
            return dot == null;
        }
    }
    return false;
}

/// A settable key and the values its type spells out (enum names, `true`
/// and `false`, `null` for an override); empty for numbers and text.
pub const KeyInfo = struct { path: []const u8, choices: []const []const u8 };

/// The global keys `config set` accepts, in schema order.
pub const global_keys = keyInfos(Config, "");
/// The keys of one registry entry, relative to `models.<name>.`.
pub const entry_keys = keyInfos(ModelEntry, "");

fn keyInfos(comptime T: type, comptime prefix: []const u8) []const KeyInfo {
    const list = comptime blk: {
        @setEvalBranchQuota(20_000);
        var list: []const KeyInfo = &.{};
        for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
            if (Field == Models or std.mem.eql(u8, field_name, "schema_version")) continue;
            const path = prefix ++ field_name;
            list = list ++ if (isSection(Field)) keyInfos(Field, path ++ ".") else &[_]KeyInfo{.{ .path = path, .choices = choicesOf(Field) }};
        }
        break :blk list;
    };
    return list;
}

fn choicesOf(comptime T: type) []const []const u8 {
    const list = comptime switch (@typeInfo(T)) {
        .@"enum" => |e| blk: {
            var names: []const []const u8 = &.{};
            for (e.field_names) |field_name| names = names ++ &[_][]const u8{field_name};
            break :blk names;
        },
        .bool => &[_][]const u8{ "true", "false" },
        .optional => |o| choicesOf(o.child) ++ &[_][]const u8{"null"},
        else => if (T == ImageMaxTokens) &[_][]const u8{"auto"} else &[_][]const u8{},
    };
    return list;
}

test "the key listing is the schema's leaves, the file's format and the registry left out" {
    for (global_keys) |key| try std.testing.expect(isKey(Config, key.path));
    for (entry_keys) |key| try std.testing.expect(isKey(ModelEntry, key.path));
    try std.testing.expectEqual(comptime leafCount(Config) - 1, global_keys.len);
    const find = struct {
        fn at(keys: []const KeyInfo, path: []const u8) ?KeyInfo {
            for (keys) |key| if (std.mem.eql(u8, key.path, path)) return key;
            return null;
        }
    }.at;
    try std.testing.expect(find(global_keys, "schema_version") == null);
    try std.testing.expectEqualStrings("metal", find(global_keys, "engine.backend").?.choices[1]);
    try std.testing.expectEqual(@as(usize, 2), find(global_keys, "agent.fold_thinking").?.choices.len);
    try std.testing.expectEqual(@as(usize, 0), find(global_keys, "engine.ctx_size").?.choices.len);
    try std.testing.expectEqualStrings("null", find(entry_keys, "profile").?.choices[find(entry_keys, "profile").?.choices.len - 1]);
}

/// The file's JSON tree, edited in place and written back as it was found
/// (stated keys only, the file's own order) so an edit changes one thing.
/// A missing file starts from what `init` writes. Everything lives in the
/// arena; `text` is the result after `finish` validated it.
const Document = struct {
    arena: std.heap.ArenaAllocator,
    root: std.json.Value,

    fn open(gpa: Allocator, current: ?[]const u8, path: []const u8, diag: *Diagnostic) !Document {
        var doc: Document = .{ .arena = .init(gpa), .root = .null };
        errdefer doc.arena.deinit();
        const arena = doc.arena.allocator();
        const text = current orelse blk: {
            var w: std.Io.Writer.Allocating = .init(arena);
            try writeInitial(&w.writer);
            break :blk w.written();
        };
        doc.root = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{}) catch |err| {
            diag.set("{s}: not valid JSON ({s})", .{ path, @errorName(err) });
            return error.InvalidConfigJson;
        };
        if (doc.root != .object) {
            diag.set("{s}: the document must be a JSON object", .{path});
            return error.InvalidConfigValue;
        }
        return doc;
    }

    fn deinit(self: *Document) void {
        self.arena.deinit();
    }

    /// The object at `keys`, creating the missing levels (the caller has
    /// checked they are schema sections). A level that is not an object
    /// is reported by name.
    fn objectAt(self: *Document, keys: []const []const u8, diag: *Diagnostic) !*std.json.ObjectMap {
        const arena = self.arena.allocator();
        var object = &self.root.object;
        for (keys, 0..) |key, i| {
            if (object.getPtr(key)) |child| {
                if (child.* != .object) {
                    diag.set("{s} must be an object", .{try joinKeys(arena, keys[0 .. i + 1])});
                    return error.InvalidConfigValue;
                }
                object = &child.object;
            } else {
                try object.put(arena, try arena.dupe(u8, key), .{ .object = .empty });
                object = &object.getPtr(key).?.object;
            }
        }
        return object;
    }

    /// The value text as JSON when it parses as JSON (`0.7`, `null`,
    /// `true`, `"quoted"`), else as a string: what a shell argument means.
    fn literal(self: *Document, text: []const u8) !std.json.Value {
        const arena = self.arena.allocator();
        return std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{}) catch .{ .string = try arena.dupe(u8, text) };
    }

    /// Serializes and validates through the same loader every command
    /// runs, so the text returned is one `load` accepts. Owned by `gpa`.
    /// The registry is written in name order, whichever edit added to it.
    fn finish(self: *Document, gpa: Allocator, path: []const u8, diag: *Diagnostic) ![]u8 {
        if (self.root.object.getPtr("models")) |models| if (models.* == .object) {
            const Order = struct {
                keys: []const []const u8,
                pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, ctx.keys[a], ctx.keys[b]);
                }
            };
            models.object.sort(Order{ .keys = models.object.keys() });
        };
        const text = try std.json.Stringify.valueAlloc(gpa, self.root, .{ .whitespace = .indent_2 });
        errdefer gpa.free(text);
        var loaded = try fromText(gpa, text, path, diag);
        loaded.deinit();
        const with_newline = try gpa.realloc(text, text.len + 1);
        with_newline[text.len] = '\n';
        return with_newline;
    }
};

fn joinKeys(arena: Allocator, keys: []const []const u8) ![]u8 {
    return std.mem.join(arena, ".", keys);
}

/// The result of an edit: the new document and, for the report, the
/// previous value of the key (`null` when the file did not state it).
pub const Edit = struct {
    text: []u8,
    previous: ?[]u8,

    pub fn deinit(self: *Edit, gpa: Allocator) void {
        gpa.free(self.text);
        if (self.previous) |p| gpa.free(p);
    }
};

/// `config set <key> <value>` over the file's current text (`null`: no
/// file yet). The key is a global key (`engine.model`) or a registry key
/// (`models.<name>.profile`) of an entry that exists; `schema_version`
/// and `models` itself are not settings. A value the schema refuses
/// leaves nothing changed: the caller writes `Edit.text` only on success.
pub fn set(gpa: Allocator, current: ?[]const u8, path: []const u8, key: []const u8, value: []const u8, diag: *Diagnostic) !Edit {
    var doc = try Document.open(gpa, current, path, diag);
    defer doc.deinit();
    const arena = doc.arena.allocator();
    var parts: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, key, '.');
    while (it.next()) |part| try parts.append(arena, part);
    const keys = parts.items;
    if (std.mem.eql(u8, key, "schema_version")) {
        diag.set("schema_version is the file's format, not a setting", .{});
        return error.UnknownConfigKey;
    }
    const entry_key = keys.len >= 1 and std.mem.eql(u8, keys[0], "models");
    if (entry_key) {
        if (keys.len < 3) {
            diag.set("{s}: a registry key is models.<name>.<key> (`nuclis model pull --register <name>` creates an entry)", .{key});
            return error.UnknownConfigKey;
        }
        const rest = key[keys[0].len + keys[1].len + 2 ..];
        if (!isKey(ModelEntry, rest)) {
            diag.set("unknown key {s}", .{key});
            return error.UnknownConfigKey;
        }
        const models = try doc.objectAt(&.{"models"}, diag);
        if (models.get(keys[1]) == null) {
            diag.set("no registry entry named {s} (`nuclis model pull <owner/repo> --file <name> --register {s}` creates one)", .{ keys[1], keys[1] });
            return error.NoSuchEntry;
        }
    } else if (!isKey(Config, key)) {
        diag.set("unknown key {s}", .{key});
        return error.UnknownConfigKey;
    }
    const parent = try doc.objectAt(keys[0 .. keys.len - 1], diag);
    const leaf = keys[keys.len - 1];
    const previous: ?[]u8 = if (parent.get(leaf)) |old| try std.json.Stringify.valueAlloc(gpa, old, .{}) else null;
    errdefer if (previous) |p| gpa.free(p);
    try parent.put(arena, try arena.dupe(u8, leaf), try doc.literal(value));
    return .{ .text = try doc.finish(gpa, path, diag), .previous = previous };
}

/// What `model pull --register` records: the pulled repository at its
/// resolved commit, the main file or a companion, and an optional forced
/// profile.
pub const Registration = struct {
    repo: []const u8,
    revision: []const u8,
    /// The main file's Hub name, or null when only companions were pulled.
    file: ?[]const u8,
    /// Companion Hub names, filling the entry's keys of the same name.
    mmproj: ?[]const u8 = null,
    draft: ?[]const u8 = null,
    profile: ?Profile = null,
    kind: ?catalog.ModelKind = null,
};

/// Writes `name` into the registry of the file's current text (`null`: no
/// file yet): a new entry, or the same repository's entry gaining a
/// companion or a profile. A name that locates other content (another
/// repository, another main file, or a `path`) is refused.
pub fn register(gpa: Allocator, current: ?[]const u8, path: []const u8, name: []const u8, reg: Registration, diag: *Diagnostic) ![]u8 {
    try registrable(name, reg.repo, reg.file, diag);
    var doc = try Document.open(gpa, current, path, diag);
    defer doc.deinit();
    const arena = doc.arena.allocator();
    const entry = try doc.objectAt(&.{ "models", name }, diag);
    if (entry.get("path")) |p| if (p != .null) {
        diag.set("{s} names a local path; choose another name", .{name});
        return error.RegistryConflict;
    };
    if (entry.get("repo")) |r| if (r != .string or !std.mem.eql(u8, r.string, reg.repo)) {
        diag.set("{s} already names another repository; choose another name", .{name});
        return error.RegistryConflict;
    };
    if (reg.file) |file| if (entry.get("file")) |f| if (f != .string or !std.mem.eql(u8, f.string, file)) {
        diag.set("{s} already names another file of {s}; choose another name", .{ name, reg.repo });
        return error.RegistryConflict;
    };
    try entry.put(arena, "repo", .{ .string = try arena.dupe(u8, reg.repo) });
    if (reg.file) |file| try entry.put(arena, "file", .{ .string = try arena.dupe(u8, file) });
    try entry.put(arena, "revision", .{ .string = try arena.dupe(u8, reg.revision) });
    if (reg.mmproj) |file| try entry.put(arena, "mmproj", .{ .string = try arena.dupe(u8, file) });
    if (reg.draft) |file| {
        _ = entry.orderedRemove("mtp");
        try entry.put(arena, "draft", .{ .string = try arena.dupe(u8, file) });
    }
    if (reg.profile) |profile| try entry.put(arena, "profile", .{ .string = @tagName(profile) });
    if (reg.kind) |kind| try entry.put(arena, "kind", .{ .string = @tagName(kind) });
    return doc.finish(gpa, path, diag);
}

/// One key of a registry entry set to a value (JSON text), as `config sync`
/// refreshes what the index now says.
pub const EntryEdit = struct { name: []const u8, key: []const u8, value: []const u8 };

/// What `config sync` writes besides new entries: entries removed
/// (`--prune`), keys of existing entries refreshed, and the schema's keys
/// the file lacks added at their defaults.
pub const SyncEdits = struct {
    prune: []const []const u8 = &.{},
    edits: []const EntryEdit = &.{},
    fill: bool = false,
};

/// Writes `entries` into the registry of the file's current text (`null`:
/// no file yet), each under a name nothing uses, then applies `sync`. Only
/// the keys an entry states are written. The result is validated before
/// it is returned, as every edit is.
pub fn registerEntries(gpa: Allocator, current: ?[]const u8, path: []const u8, entries: []const NamedModel, sync: SyncEdits, diag: *Diagnostic) ![]u8 {
    var doc = try Document.open(gpa, current, path, diag);
    defer doc.deinit();
    const arena = doc.arena.allocator();
    const models = try doc.objectAt(&.{"models"}, diag);
    for (sync.prune) |name| _ = models.orderedRemove(name);
    for (sync.edits) |edit| {
        var keys: std.ArrayList([]const u8) = .empty;
        try keys.appendSlice(arena, &.{ "models", edit.name });
        var it = std.mem.splitScalar(u8, edit.key, '.');
        while (it.next()) |k| try keys.append(arena, k);
        const leaf = keys.pop().?;
        const object = try doc.objectAt(keys.items, diag);
        try object.put(arena, try arena.dupe(u8, leaf), try std.json.parseFromSliceLeaky(std.json.Value, arena, edit.value, .{}));
    }
    if (sync.fill) {
        var added: std.ArrayList([]const u8) = .empty;
        try fillMissing(arena, &doc.root.object, try defaultsValue(arena), "", &added);
    }
    for (entries) |named| {
        if (models.get(named.name) != null) {
            diag.set("{s} is already a registry name", .{named.name});
            return error.RegistryConflict;
        }
        const text = try std.json.Stringify.valueAlloc(arena, named.entry, .{ .emit_null_optional_fields = false });
        var value = try std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{});
        dropEmpty(&value);
        try models.put(arena, try arena.dupe(u8, named.name), value);
    }
    return doc.finish(gpa, path, diag);
}

/// The keys of the schema `current` lacks, by dotted path, outside the
/// registry: what `config sync` adds at their defaults.
pub fn missingKeys(arena: Allocator, current: []const u8) ![]const []const u8 {
    var root = std.json.parseFromSliceLeaky(std.json.Value, arena, current, .{}) catch return &.{};
    if (root != .object) return &.{};
    var added: std.ArrayList([]const u8) = .empty;
    try fillMissing(arena, &root.object, try defaultsValue(arena), "", &added);
    return added.items;
}

/// A fresh file's document: every key at its default.
fn defaultsValue(arena: Allocator) !std.json.ObjectMap {
    var w: std.Io.Writer.Allocating = .init(arena);
    try writeInitial(&w.writer);
    return (try std.json.parseFromSliceLeaky(std.json.Value, arena, w.written(), .{})).object;
}

/// Adds to `into` each key of `defaults` it lacks, descending into the
/// sections both hold as objects; the registry is the user's and skipped.
fn fillMissing(arena: Allocator, into: *std.json.ObjectMap, defaults: std.json.ObjectMap, prefix: []const u8, added: *std.ArrayList([]const u8)) !void {
    var it = defaults.iterator();
    while (it.next()) |kv| {
        const key = kv.key_ptr.*;
        if (prefix.len == 0 and std.mem.eql(u8, key, "models")) continue;
        const dotted = if (prefix.len == 0) key else try std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, key });
        if (into.getPtr(key)) |have| {
            if (have.* == .object and kv.value_ptr.* == .object) try fillMissing(arena, &have.object, kv.value_ptr.object, dotted, added);
        } else {
            try into.put(arena, key, kv.value_ptr.*);
            try added.append(arena, dotted);
        }
    }
}

/// Removes the empty objects a struct with every key unset serializes to.
fn dropEmpty(value: *std.json.Value) void {
    if (value.* != .object) return;
    var i: usize = 0;
    while (i < value.object.count()) {
        const child = &value.object.values()[i];
        dropEmpty(child);
        if (child.* == .object and child.object.count() == 0) value.object.orderedRemoveAt(i) else i += 1;
    }
}

/// Whether `name` may register `repo`/`file`: a catalogue name resolves
/// through the registry first, so an entry under it may only say what the
/// catalogue says. Checked before a transfer as well, so a wrong name
/// costs no download.
pub fn registrable(name: []const u8, repo: []const u8, file: ?[]const u8, diag: *Diagnostic) !void {
    if (catalog.find(name)) |c| if (!std.mem.eql(u8, c.repo, repo) or (file != null and !std.mem.eql(u8, c.main().path, file.?))) {
        diag.set("{s} is a catalogue name pinned to {s}/{s}; choose another name", .{ name, c.repo, c.main().path });
        return error.RegistryConflict;
    };
}

/// Writes an edited document over the file, creating its directories.
pub fn write(io: std.Io, dir: std.Io.Dir, path: []const u8, text: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = path, .data = text });
}

/// The file's text for an edit, or null when there is none yet.
pub fn readText(gpa: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, diag: *Diagnostic) !?[]u8 {
    return dir.readFileAlloc(io, path, gpa, .limited(max_file_bytes + 1)) catch |err| switch (err) {
        error.FileNotFound => null,
        error.StreamTooLong => {
            diag.set("{s}: larger than {d} bytes", .{ path, max_file_bytes });
            return error.ConfigTooLarge;
        },
        else => return err,
    };
}

/// Visits every key of `T` in walk order with its dotted path and value,
/// skipping the registry. `visitor` is a pointer to a struct with
/// `fn leaf(self, comptime path, value) !void`; the path is comptime so a
/// visitor can index `Origin` through `leafIndex`.
fn walk(comptime T: type, value: T, comptime prefix: []const u8, visitor: anytype) !void {
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        const path = prefix ++ field_name;
        if (Field == Models) {
            // No key slots; printed separately by name.
        } else if (comptime isSection(Field)) {
            try walk(Field, @field(value, field_name), path ++ ".", visitor);
        } else {
            try visitor.leaf(path, @field(value, field_name));
        }
    }
}

fn formatLeaf(buf: []u8, value: anytype) []const u8 {
    const T = @TypeOf(value);
    return switch (@typeInfo(T)) {
        .optional => if (value) |v| formatLeaf(buf, v) else "null",
        .bool => if (value) "true" else "false",
        .int, .float => std.fmt.bufPrint(buf, "{d}", .{value}) catch "?",
        .@"enum" => @tagName(value),
        .pointer => value,
        .@"union" => value.format(buf),
        else => @compileError("unsupported config key type " ++ @typeName(T)),
    };
}

/// The effective view `config show` prints: what `generate` (and, for the
/// `agent` keys, the agent) would run with from the file alone, no flags.
/// Its sections mirror `Config`'s so every leaf has an `Origin` slot.
pub const Effective = struct {
    /// How `engine.model` resolves: a registry entry, a catalogue name, or
    /// a path.
    model_kind: enum { registry, catalogue, path },
    profile: Profile,
    engine: struct { model: []const u8, backend: Backend, ctx_size: usize, kv_precision: KvPrecision },
    /// `draft_max_depth` is the resolved cap, 0 when drafting has none.
    generation: struct { max_tokens: usize, think: Effort, speculative: bool, draft_length: usize, draft_max_depth: usize, image_max_tokens: ImageMaxTokens, sampling: inference.sampling.Options },
    agent: struct { think: Effort, fold_thinking: bool, theme: ThemeName, instructions: []const u8, thinking_budget: usize, max_steps: usize, web: bool },
    decide: Config.Decide,
    embed: Config.Embed,
    speech: Config.Speech,
    transcribe: Config.Transcribe,
    serve: Config.Serve,
    web: Config.Web,
    cache: Config.Cache,
    origin: Origin,

    pub fn from(loaded: *const Loaded) Effective {
        const gen = resolve(loaded, null, .{}, .generate);
        const agent = resolve(loaded, null, .{}, .agent);
        var origin = gen.origin;
        const agent_think = comptime leafIndex(Config, "agent.think");
        origin[agent_think] = agent.origin[agent_think];
        return .{
            .model_kind = if (gen.entry != null) .registry else if (catalog.find(gen.model) != null) .catalogue else .path,
            .profile = gen.profile,
            .engine = .{ .model = gen.model, .backend = gen.backend, .ctx_size = gen.ctx_size, .kv_precision = gen.kv_precision },
            .generation = .{ .max_tokens = gen.max_tokens, .think = gen.think, .speculative = gen.speculative, .draft_length = gen.draft_length, .draft_max_depth = gen.draft_max_depth orelse 0, .image_max_tokens = gen.image_max_tokens, .sampling = gen.samplingOptions() },
            .agent = .{ .think = agent.think, .fold_thinking = agent.fold_thinking, .theme = agent.theme, .instructions = agent.instructions, .thinking_budget = agent.thinking_budget, .max_steps = agent.max_steps, .web = loaded.config.agent.web },
            .decide = loaded.config.decide,
            .embed = loaded.config.embed,
            .speech = loaded.config.speech,
            .transcribe = loaded.config.transcribe,
            .serve = loaded.config.serve,
            .web = loaded.config.web,
            .cache = loaded.config.cache,
            .origin = origin,
        };
    }
};

/// The color of a value is the layer it came from.
/// Prints the effective value of every key with its source, then each
/// registry entry's stated keys. The JSON form carries the file as loaded
/// (`config`, with the registry as a map), the effective view, and a flat
/// `sources` map keyed by dotted path.
pub fn show(arena: std.mem.Allocator, loaded: *const Loaded, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
    const view = Effective.from(loaded);
    if (json) {
        var s: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
        try s.beginObject();
        try s.objectField("path");
        try s.write(if (loaded.path.len == 0) null else loaded.path);
        try s.objectField("found");
        try s.write(loaded.found);
        try s.objectField("config");
        try s.write(loaded.config);
        try s.objectField("effective");
        try s.beginObject();
        try s.objectField("model_kind");
        try s.write(view.model_kind);
        try s.objectField("profile");
        try s.write(view.profile);
        try s.objectField("engine");
        try s.write(view.engine);
        try s.objectField("generation");
        try s.write(view.generation);
        try s.objectField("agent");
        try s.write(view.agent);
        try s.objectField("decide");
        try s.write(view.decide);
        try s.objectField("embed");
        try s.write(view.embed);
        try s.objectField("speech");
        try s.write(view.speech);
        try s.objectField("transcribe");
        try s.write(view.transcribe);
        try s.objectField("serve");
        try s.write(view.serve);
        try s.objectField("web");
        try s.write(view.web);
        try s.objectField("cache");
        try s.write(view.cache);
        try s.endObject();
        try s.objectField("sources");
        try s.beginObject();
        var visitor: struct {
            s: *std.json.Stringify,
            origin: *const Origin,
            fn leaf(self: *@This(), comptime path: []const u8, _: anytype) !void {
                try self.s.objectField(path);
                try self.s.write(self.origin[comptime leafIndex(Config, path)]);
            }
        } = .{ .s = &s, .origin = &view.origin };
        try walk(Config, loaded.config, "", &visitor);
        try s.endObject();
        try s.endObject();
        try out.writeByte('\n');
        return;
    }
    var notice_buf: [96]u8 = undefined;
    const context = try std.fmt.allocPrint(arena, "{s} ({s}, profile {s})", .{
        try kit.text.clean(arena, view.engine.model),
        switch (view.model_kind) {
            .registry => "registry entry",
            .catalogue => "catalogue name",
            .path => "path",
        },
        @tagName(view.profile),
    });
    if (loaded.path.len == 0)
        try kit.blocks.header(out, ui, "built-in defaults", "HOME and NUCLIS_HOME unset")
    else
        try kit.blocks.header(out, ui, try kit.text.clean(arena, loaded.path), if (loaded.found) context else try std.fmt.allocPrint(arena, "not found; built-in defaults · {s}", .{context}));
    if (pastSupported(&notice_buf, view.engine.ctx_size)) |notice| {
        try kit.blocks.result(out, ui, .warning, notice, "");
        try out.writeByte('\n');
    }
    var rows: ShowRows = .{ .arena = arena, .origin = &view.origin };
    try walk(@TypeOf(view.engine), view.engine, "engine.", &rows);
    try walk(@TypeOf(view.generation), view.generation, "generation.", &rows);
    try walk(@TypeOf(view.agent), view.agent, "agent.", &rows);
    try walk(@TypeOf(view.decide), view.decide, "decide.", &rows);
    try walk(@TypeOf(view.embed), view.embed, "embed.", &rows);
    try walk(@TypeOf(view.speech), view.speech, "speech.", &rows);
    try walk(@TypeOf(view.transcribe), view.transcribe, "transcribe.", &rows);
    try walk(@TypeOf(view.serve), view.serve, "serve.", &rows);
    try walk(@TypeOf(view.web), view.web, "web.", &rows);
    try walk(@TypeOf(view.cache), view.cache, "cache.", &rows);
    for (loaded.config.models.entries) |named| {
        var entry_rows: struct {
            rows: *ShowRows,
            section: []const u8,
            fn leaf(self: *@This(), comptime path: []const u8, value: anytype) !void {
                // Only what the entry states; a null inherits the global value.
                if (@typeInfo(@TypeOf(value)) == .optional and value == null) return;
                var buf: [64]u8 = undefined;
                try self.rows.add(self.section, path, formatLeaf(&buf, value), .file);
            }
        } = .{ .rows = &rows, .section = try std.fmt.allocPrint(arena, "models.{s}", .{try kit.text.clean(arena, named.name)}) };
        try walk(ModelEntry, named.entry, "", &entry_rows);
    }
    try rows.render(out, ui);
    try out.writeByte('\n');
    try kit.blocks.hint(out, ui, "values are effective (a sampling key left null takes the profile's); ", "nuclis config show --json", " has the file as written");
}

/// `config show`'s rows, grouped by section in the order added, and their
/// aligned rendering: one key column and one value column across all of
/// them, the source muted.
const ShowRows = struct {
    arena: std.mem.Allocator,
    origin: *const Origin,
    items: std.ArrayList(Row) = .empty,

    const Row = struct { section: []const u8, key: []const u8, value: []const u8, source: Source };
    const max_value_cells = 44;

    fn leaf(self: *ShowRows, comptime path: []const u8, value: anytype) !void {
        const dot = comptime std.mem.indexOfScalar(u8, path, '.').?;
        var buf: [64]u8 = undefined;
        try self.add(path[0..dot], path[dot + 1 ..], formatLeaf(&buf, value), self.origin[comptime leafIndex(Config, path)]);
    }

    fn add(self: *ShowRows, section: []const u8, key: []const u8, value: []const u8, source: Source) !void {
        try self.items.append(self.arena, .{ .section = section, .key = key, .value = try kit.text.clean(self.arena, try self.arena.dupe(u8, value)), .source = source });
    }

    fn render(self: ShowRows, out: *std.Io.Writer, ui: kit.Ui) !void {
        var key_w: usize = 0;
        var value_w: usize = 0;
        for (self.items.items) |r| {
            key_w = @max(key_w, kit.text.width(r.key));
            value_w = @max(value_w, @min(kit.text.width(r.value), max_value_cells));
        }
        var section: []const u8 = "";
        for (self.items.items, 0..) |r, i| {
            if (i == 0 or !std.mem.eql(u8, r.section, section)) {
                if (i > 0) try out.writeByte('\n');
                section = r.section;
                try out.print("{s}{s}{s}\n", .{ ui.on(.title), section, ui.off(.title) });
            }
            const role: kit.style.Role = if (r.source == .default) .muted else .text;
            try out.writeAll("  ");
            try out.writeAll(ui.on(.muted));
            try kit.text.writeFit(out, r.key, key_w, .left, "", true);
            try out.print("{s}  {s}", .{ ui.off(.muted), ui.on(role) });
            const cells = kit.text.width(r.value);
            try out.writeAll(r.value);
            try out.writeAll(ui.off(role));
            try out.splatByteAll(' ', (value_w -| cells) + 2);
            try out.print("{s}{s}{s}\n", .{ ui.on(.muted), @tagName(r.source), ui.off(.muted) });
        }
    }
};

test "defaults round-trip through init and load, and a missing file never writes" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var diag: Diagnostic = .{};
    var missing = try load(alloc, io, tmp.dir, "sub/nuclis.json", &diag);
    defer missing.deinit();
    try std.testing.expect(!missing.found);
    try std.testing.expectEqualStrings("sub/nuclis.json", missing.path);
    try std.testing.expectEqualDeep(Config{}, missing.config);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "sub", .{}));
    const entries = [_]NamedModel{.{ .name = "qwen3.8-27b", .entry = registryEntry(catalog.find("qwen3.8-27b").?) }};
    const written = initial(&entries, "qwen3.8-27b");
    try std.testing.expectEqual(.created, try init(io, tmp.dir, "sub/nuclis.json", written));
    try std.testing.expectEqual(.exists, try init(io, tmp.dir, "sub/nuclis.json", initial(&.{}, "x")));
    var loaded = try load(alloc, io, tmp.dir, "sub/nuclis.json", &diag);
    defer loaded.deinit();
    try std.testing.expect(loaded.found);
    // The written file is the defaults, the installed model as an entry, and the model it names.
    try std.testing.expectEqualDeep(written, loaded.config);
    try std.testing.expectEqualStrings("unsloth/Qwen3.8-27B-GGUF", loaded.config.models.find("qwen3.8-27b").?.repo.?);
    try std.testing.expectEqualStrings("mmproj-BF16.gguf", loaded.config.models.find("qwen3.8-27b").?.mmproj.?);
    try std.testing.expect(loaded.config.models.find("qwen3.8-27b").?.ctx_size == null);
    // Every key was present in the written file, so every source is `file`.
    for (loaded.origin) |source| try std.testing.expectEqual(.file, source);
    var no_root = try load(alloc, io, tmp.dir, null, &diag);
    defer no_root.deinit();
    try std.testing.expect(!no_root.found);
    try std.testing.expectEqual(@as(usize, 0), no_root.path.len);
}

test "file values override defaults per key and the source is recorded" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1,
        \\  "engine": { "model": "/abs/other.gguf", "ctx_size": 4096 },
        \\  "generation": { "sampling": { "temperature": 0, "top_k": 40 } },
        \\  "agent": { "fold_thinking": false, "theme": "gruvbox-dark" } }
    , "t.json", &diag);
    defer loaded.deinit();
    try std.testing.expectEqualStrings("/abs/other.gguf", loaded.config.engine.model);
    try std.testing.expectEqual(@as(usize, 4096), loaded.config.engine.ctx_size);
    try std.testing.expectEqual((Config.Engine{}).backend, loaded.config.engine.backend);
    try std.testing.expectEqual(@as(f32, 0), loaded.config.generation.sampling.temperature.?);
    try std.testing.expectEqual(@as(usize, 40), loaded.config.generation.sampling.top_k.?);
    try std.testing.expect(loaded.config.generation.sampling.top_p == null);
    try std.testing.expectEqual(@as(usize, 8192), loaded.config.generation.max_tokens);
    try std.testing.expect(!loaded.config.agent.fold_thinking);
    try std.testing.expectEqual(@as(usize, 0), loaded.config.models.entries.len);
    try std.testing.expectEqual(.file, loaded.source("engine.model"));
    try std.testing.expectEqual(.default, loaded.source("engine.backend"));
    try std.testing.expectEqual(.file, loaded.source("generation.sampling.top_k"));
    try std.testing.expectEqual(.default, loaded.source("generation.sampling.top_p"));
    try std.testing.expectEqual(.default, loaded.source("agent.think"));
    try std.testing.expectEqual(.file, loaded.source("agent.fold_thinking"));
    // The palette is a global display key: stated in the file, it is the
    // agent's, and no registry entry can override it.
    try std.testing.expectEqual(ThemeName.@"gruvbox-dark", loaded.config.agent.theme);
    try std.testing.expectEqual(.file, loaded.source("agent.theme"));
    try std.testing.expect(!@hasField(ModelEntry.Agent, "theme"));
    try std.testing.expectEqualStrings("127.0.0.1", loaded.config.serve.host);
    try std.testing.expectEqual(@as(u16, 9000), loaded.config.serve.port);

    var served = try fromText(alloc,
        \\{ "schema_version": 1, "serve": { "host": "0.0.0.0", "port": 9000 } }
    , "t.json", &diag);
    defer served.deinit();
    try std.testing.expectEqualStrings("0.0.0.0", served.config.serve.host);
    try std.testing.expectEqual(@as(u16, 9000), served.config.serve.port);
    try std.testing.expectEqual(.file, served.source("serve.port"));
    try std.testing.expect(served.config.serve.memory_bytes == null);
    var budgeted = try fromText(alloc,
        \\{ "schema_version": 1, "serve": { "memory_bytes": 21474836480 } }
    , "budget.json", &diag);
    defer budgeted.deinit();
    try std.testing.expectEqual(@as(?u64, 20 << 30), budgeted.config.serve.memory_bytes);
    try std.testing.expectEqual(@as(u64, 256 << 20), budgeted.config.serve.transcription_bytes);
    var uploads = try fromText(alloc,
        \\{ "schema_version": 1, "serve": { "transcription_bytes": 1073741824 } }
    , "uploads.json", &diag);
    defer uploads.deinit();
    try std.testing.expectEqual(@as(u64, 1 << 30), uploads.config.serve.transcription_bytes);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, "{ \"schema_version\": 1, \"serve\": { \"transcription_bytes\": 0 } }", "zero.json", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "serve.transcription_bytes must be 1..") != null);
}

test "each per-kind model key defaults to the catalogue's default of that kind" {
    const c: Config = .{};
    try std.testing.expectEqualStrings(catalog.defaultFor(.generation).name, c.engine.model);
    try std.testing.expectEqualStrings(catalog.defaultFor(.decision).name, c.decide.model);
    try std.testing.expectEqualStrings(catalog.defaultFor(.embedding).name, c.embed.model);
    try std.testing.expectEqualStrings(catalog.defaultFor(.speech).name, c.speech.model);
    try std.testing.expectEqualStrings(catalog.defaultFor(.transcription).name, c.transcribe.model);
    // The default speaker is one of the speech default's.
    for (catalog.defaultFor(.speech).traits.speakers) |s| {
        if (std.mem.eql(u8, s, c.speech.voice)) break;
    } else return error.TestUnexpectedResult;
}

test "the voice keys: speech and transcription models, the default speaker, pins as a list or a string" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var defaults = try fromText(alloc, "{ \"schema_version\": 1 }", "d.json", &diag);
    defer defaults.deinit();
    try std.testing.expectEqualStrings("qwen3-tts-1.7b-customvoice", defaults.config.speech.model);
    try std.testing.expectEqualStrings("sohee", defaults.config.speech.voice);
    try std.testing.expectEqualStrings("nemotron-asr-0.6b", defaults.config.transcribe.model);
    try std.testing.expectEqual(@as(usize, 0), defaults.config.serve.pin.names.len);
    var listed = try fromText(alloc,
        \\{ "schema_version": 1, "speech": { "model": "qwen3-tts-0.6b-customvoice", "voice": "vivian" },
        \\  "serve": { "pin": ["gemma-4-e4b-qat", "qwen3-tts-0.6b-customvoice"] } }
    , "l.json", &diag);
    defer listed.deinit();
    try std.testing.expectEqualStrings("vivian", listed.config.speech.voice);
    try std.testing.expectEqual(.file, listed.source("speech.voice"));
    try std.testing.expectEqualStrings("qwen3-tts-0.6b-customvoice", listed.config.serve.pin.names[1]);
    var buffer: [64]u8 = undefined;
    try std.testing.expectEqualStrings("gemma-4-e4b-qat,qwen3-tts-0.6b-customvoice", listed.config.serve.pin.format(&buffer));
    var joined = try fromText(alloc, "{ \"schema_version\": 1, \"serve\": { \"pin\": \"a, b\" } }", "j.json", &diag);
    defer joined.deinit();
    try std.testing.expectEqualStrings("b", joined.config.serve.pin.names[1]);
    const refused = [_][]const u8{
        "{ \"schema_version\": 1, \"serve\": { \"pin\": 3 } }",
        "{ \"schema_version\": 1, \"serve\": { \"pin\": [\"a\", 1] } }",
        "{ \"schema_version\": 1, \"serve\": { \"pin\": \"a,,b\" } }",
    };
    for (refused) |text| {
        try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, text, "r.json", &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "serve.pin must be a list of model names") != null);
    }
    // `config set serve.pin a,b` writes the string form, which loads back.
    var edit = try set(alloc, null, "c.json", "serve.pin", "e4b,qwen3-tts-1.7b-customvoice", &diag);
    defer edit.deinit(alloc);
    var reloaded = try fromText(alloc, edit.text, "c.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqualStrings("qwen3-tts-1.7b-customvoice", reloaded.config.serve.pin.names[1]);
}

test "registry entries parse by name with their overrides and companions" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1,
        \\  "models": {
        \\    "gemma": { "repo": "unsloth/gemma-4-12b-it-GGUF", "file": "gemma-4-12b-it-UD-Q4_K_XL.gguf",
        \\               "revision": "fc034cfff751157913579611efad8462ac1be606", "mmproj": "mmproj-F16.gguf",
        \\               "ctx_size": 4096, "generation": { "think": "off", "sampling": { "top_k": 64 } },
        \\               "agent": { "fold_thinking": false } },
        \\    "local": { "path": "/scratch/x.gguf", "profile": "gemma4" } } }
    , "t.json", &diag);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 2), loaded.config.models.entries.len);
    const gemma = loaded.config.models.find("gemma").?;
    try std.testing.expectEqualStrings("unsloth/gemma-4-12b-it-GGUF", gemma.repo.?);
    try std.testing.expectEqualStrings("gemma-4-12b-it-UD-Q4_K_XL.gguf", gemma.file.?);
    try std.testing.expectEqualStrings("fc034cfff751157913579611efad8462ac1be606", gemma.revision.?);
    try std.testing.expectEqualStrings("mmproj-F16.gguf", gemma.mmproj.?);
    try std.testing.expect(gemma.draft == null and gemma.path == null);
    try std.testing.expectEqual(@as(usize, 4096), gemma.ctx_size.?);
    try std.testing.expectEqual(.off, gemma.generation.think.?);
    try std.testing.expectEqual(@as(usize, 64), gemma.generation.sampling.top_k.?);
    try std.testing.expect(gemma.generation.sampling.temperature == null and gemma.generation.max_tokens == null);
    try std.testing.expect(!gemma.agent.fold_thinking.? and gemma.agent.think == null);
    try std.testing.expectEqualStrings("/scratch/x.gguf", loaded.config.models.find("local").?.path.?);
    try std.testing.expectEqual(.gemma4, loaded.config.models.find("local").?.profile.?);
    try std.testing.expect(gemma.profile == null);
    // The entry's profile is forced at open and names the sampling defaults;
    // the flag wins over it.
    const local = resolve(&loaded, "local", .{}, .generate);
    try std.testing.expectEqual(.gemma4, local.forced_profile.?);
    try std.testing.expectEqual(.gemma4, local.profile);
    const flagged = resolve(&loaded, "local", .{ .prompt_profile = .qwen38 }, .agent);
    try std.testing.expectEqual(.qwen38, flagged.forced_profile.?);
    try std.testing.expectEqual(.qwen38, flagged.profile);
    try std.testing.expect(resolve(&loaded, "gemma", .{}, .generate).forced_profile == null);
    try std.testing.expect(loaded.config.models.find("qwen3.8-27b") == null);
    // The registry has no origin slots; the global keys are untouched
    // (the version is a key of the file like any other).
    try std.testing.expectEqual(.file, loaded.source("schema_version"));
    for (loaded.origin[1..]) |source| try std.testing.expectEqual(.default, source);
}

test "unknown keys, wrong types, bad ranges, and wrong versions name the key" {
    const alloc = std.testing.allocator;
    // One past the build's ceiling, so a `-Dmax-context` build tests its own.
    const past_ceiling = std.fmt.comptimePrint("{d}", .{max_context + 1});
    const ceiling = std.fmt.comptimePrint("{d}", .{max_context});
    const cases = [_]struct { text: []const u8, err: anyerror, needle: []const u8 }{
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"modle\": \"x\" } }", .err = error.UnknownConfigKey, .needle = "unknown key engine.modle" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"sampling\": { \"top_q\": 1 } } }", .err = error.UnknownConfigKey, .needle = "generation.sampling.top_q" },
        .{ .text = "{ \"schema_version\": 1, \"tui\": {} }", .err = error.UnknownConfigKey, .needle = "unknown key tui" },
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"backend\": \"cuda\" } }", .err = error.InvalidConfigValue, .needle = "engine.backend must be one of cpu|metal" },
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"kv_precision\": \"f64\" } }", .err = error.InvalidConfigValue, .needle = "engine.kv_precision must be one of f32|f16|q8_0" },
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"ctx_size\": -1 } }", .err = error.InvalidConfigValue, .needle = "engine.ctx_size must be a non-negative integer" },
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"ctx_size\": " ++ past_ceiling ++ " } }", .err = error.InvalidConfigValue, .needle = "engine.ctx_size must be 1.." ++ ceiling },
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"model\": \"\" } }", .err = error.InvalidConfigValue, .needle = "engine.model must not be empty" },
        .{ .text = "{ \"schema_version\": 1, \"engine\": \"metal\" }", .err = error.InvalidConfigValue, .needle = "engine must be an object" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"max_tokens\": 0 } }", .err = error.InvalidConfigValue, .needle = "generation.max_tokens must be 1..16384" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"think\": \"loud\" } }", .err = error.InvalidConfigValue, .needle = "generation.think must be one of off|low|medium|high|xhigh" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"sampling\": { \"top_p\": 0 } } }", .err = error.InvalidConfigValue, .needle = "generation.sampling.top_p is out of range" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"sampling\": { \"temperature\": \"hot\" } } }", .err = error.InvalidConfigValue, .needle = "generation.sampling.temperature must be null or a number" },
        .{ .text = "{ \"schema_version\": 1, \"agent\": { \"fold_thinking\": 1 } }", .err = error.InvalidConfigValue, .needle = "agent.fold_thinking must be true or false" },
        .{ .text = "{ \"schema_version\": 1, \"agent\": { \"thinking_budget\": 99999 } }", .err = error.InvalidConfigValue, .needle = "agent.thinking_budget must be 0..16384" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"image_max_tokens\": 0 } }", .err = error.InvalidConfigValue, .needle = "generation.image_max_tokens must be 1..4096 (found 0)" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"image_max_tokens\": \"most\" } }", .err = error.InvalidConfigValue, .needle = "generation.image_max_tokens must be \"auto\" or a positive integer" },
        .{ .text = "{ \"schema_version\": 1, \"generation\": { \"image_max_tokens\": 5000 } }", .err = error.InvalidConfigValue, .needle = "generation.image_max_tokens must be 1..4096" },
        .{ .text = "{ \"schema_version\": 1, \"agent\": { \"theme\": \"solarized\" } }", .err = error.InvalidConfigValue, .needle = "agent.theme must be one of gruvbox-dark" },
        .{ .text = "{ \"schema_version\": 1, \"serve\": { \"port\": 70000 } }", .err = error.InvalidConfigValue, .needle = "serve.port must be an integer 0..65535" },
        .{ .text = "{ \"schema_version\": 1, \"serve\": { \"host\": \"\" } }", .err = error.InvalidConfigValue, .needle = "serve.host must not be empty" },
        .{ .text = "{ \"schema_version\": 1, \"web\": { \"url\": \"http://search.example\" } }", .err = error.InvalidConfigValue, .needle = "web.url must be an https URL" },
        .{ .text = "{ \"schema_version\": 1, \"web\": { \"url\": \"https://search.example/?key=1\" } }", .err = error.InvalidConfigValue, .needle = "web.url must be an https URL" },
        .{ .text = "{ \"schema_version\": 1, \"web\": { \"url\": \"https://me:pw@search.example\" } }", .err = error.InvalidConfigValue, .needle = "web.url must be an https URL" },
        .{ .text = "{ \"schema_version\": 1, \"web\": { \"url\": \"\" } }", .err = error.InvalidConfigValue, .needle = "web.url must not be empty" },
        .{ .text = "{ \"schema_version\": 1, \"agent\": { \"web\": true } }", .err = error.InvalidConfigValue, .needle = "agent.web is on but web.url names no search service" },
        .{ .text = "{ \"schema_version\": 1, \"serve\": { \"web\": true } }", .err = error.InvalidConfigValue, .needle = "serve.web is on but web.url names no search service" },
        // The registry: names, shape, unknown companion keys, ranges.
        .{ .text = "{ \"schema_version\": 1, \"models\": [] }", .err = error.InvalidConfigValue, .needle = "models must be an object" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": \"x.gguf\" } }", .err = error.InvalidConfigValue, .needle = "models.g must be an object" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"a/b\": { \"path\": \"x\" } } }", .err = error.InvalidConfigValue, .needle = "entry name \"a/b\"" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"x.gguf\": { \"path\": \"x\" } } }", .err = error.InvalidConfigValue, .needle = "entry name \"x.gguf\"" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"\": { \"path\": \"x\" } } }", .err = error.InvalidConfigValue, .needle = "entry name \"\"" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"imatrix\": \"i.gguf\" } } }", .err = error.UnknownConfigKey, .needle = "unknown key models.g.imatrix" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"generation\": { \"sampling\": { \"top_q\": 1 } } } } }", .err = error.UnknownConfigKey, .needle = "unknown key models.g.generation.sampling.top_q" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"ctx_size\": \"big\" } } }", .err = error.InvalidConfigValue, .needle = "models.g.ctx_size must be null or a non-negative integer" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"ctx_size\": 0 } } }", .err = error.InvalidConfigValue, .needle = "models.g.ctx_size must be 1.." ++ ceiling },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"generation\": { \"max_tokens\": 20000 } } } }", .err = error.InvalidConfigValue, .needle = "models.g.generation.max_tokens must be 1..16384" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"generation\": { \"sampling\": { \"top_p\": 2 } } } } }", .err = error.InvalidConfigValue, .needle = "models.g.generation.sampling.top_p is out of range" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"agent\": { \"think\": \"loud\" } } } }", .err = error.InvalidConfigValue, .needle = "models.g.agent.think must be null or one of off|low|medium|high|xhigh" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": {} } }", .err = error.InvalidConfigValue, .needle = "models.g: needs path, or repo and file" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"repo\": \"a/b\" } } }", .err = error.InvalidConfigValue, .needle = "models.g: needs path, or repo and file" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"x\", \"repo\": \"a/b\" } } }", .err = error.InvalidConfigValue, .needle = "models.g: path excludes repo, file, and revision" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"repo\": \"nope\", \"file\": \"x.gguf\" } } }", .err = error.InvalidConfigValue, .needle = "models.g.repo must be owner/repo" },
        .{ .text = "{ \"schema_version\": 1, \"models\": { \"g\": { \"path\": \"\" } } }", .err = error.InvalidConfigValue, .needle = "models.g.path must not be empty" },
        .{ .text = "{ \"engine\": {} }", .err = error.UnsupportedConfigVersion, .needle = "schema_version is required" },
        .{ .text = "{ \"schema_version\": 2 }", .err = error.UnsupportedConfigVersion, .needle = "schema_version 2 is not supported" },
        .{ .text = "{ \"schema_version\": \"1\" }", .err = error.UnsupportedConfigVersion, .needle = "must be the integer 1" },
        .{ .text = "[1]", .err = error.InvalidConfigValue, .needle = "must be a JSON object" },
        .{ .text = "{ nope", .err = error.InvalidConfigJson, .needle = "not valid JSON" },
    };
    for (cases) |case| {
        var diag: Diagnostic = .{};
        try std.testing.expectError(case.err, fromText(alloc, case.text, "t.json", &diag));
        if (std.mem.indexOf(u8, diag.message(), case.needle) == null) {
            std.debug.print("expected \"{s}\" in \"{s}\"\n", .{ case.needle, diag.message() });
            return error.TestUnexpectedResult;
        }
    }
    var diag: Diagnostic = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const big = try alloc.alloc(u8, max_file_bytes + 1);
    defer alloc.free(big);
    @memset(big, ' ');
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "big.json", .data = big });
    try std.testing.expectError(error.ConfigTooLarge, load(alloc, std.testing.io, tmp.dir, "big.json", &diag));
}

test "the web tools are off by default and on only with web.url and the surface's switch" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var none = try fromText(alloc, "{ \"schema_version\": 1 }", "t.json", &diag);
    defer none.deinit();
    try std.testing.expect(resolve(&none, null, .{}, .agent).web_url == null);
    try std.testing.expect(!none.config.serve.web);
    var url_only = try fromText(alloc, "{ \"schema_version\": 1, \"web\": { \"url\": \"https://search.example\" } }", "t.json", &diag);
    defer url_only.deinit();
    try std.testing.expect(resolve(&url_only, null, .{}, .agent).web_url == null);
    var on = try fromText(alloc, "{ \"schema_version\": 1, \"web\": { \"url\": \"https://search.example/\" }, \"agent\": { \"web\": true }, \"serve\": { \"web\": true } }", "t.json", &diag);
    defer on.deinit();
    try std.testing.expectEqualStrings("https://search.example/", resolve(&on, null, .{}, .agent).web_url.?);
    try std.testing.expect(on.config.serve.web);
}

test "the reasoning budget applies at low only, and 0 turns it off" {
    try std.testing.expectEqual(@as(?usize, 1024), thinkingBudget(1024, .low, 8192));
    try std.testing.expectEqual(@as(?usize, 2048), thinkingBudget(1024, .medium, 8192));
    try std.testing.expectEqual(@as(?usize, 3072), thinkingBudget(1024, .high, 8192));
    try std.testing.expectEqual(@as(?usize, 4096), thinkingBudget(1024, .xhigh, 8192));
    // The answer keeps `answer_reserve` of the output, whatever the effort
    // asks, or half of an output below twice that.
    try std.testing.expectEqual(@as(?usize, 4096), thinkingBudget(2048, .medium, 8192));
    try std.testing.expectEqual(@as(?usize, 6144), thinkingBudget(2048, .high, 8192));
    try std.testing.expectEqual(@as(?usize, 6144), thinkingBudget(2048, .xhigh, 8192));
    try std.testing.expectEqual(@as(?usize, 8192), thinkingBudget(2048, .xhigh, 10240));
    try std.testing.expectEqual(@as(?usize, 2048), thinkingBudget(1024, .xhigh, 4096));
    try std.testing.expectEqual(@as(?usize, 1024), thinkingBudget(2048, .low, 2048));
    try std.testing.expectEqual(@as(?usize, 1), thinkingBudget(1024, .low, 1));
    try std.testing.expectEqual(@as(?usize, null), thinkingBudget(0, .low, 8192));
    try std.testing.expectEqual(@as(?usize, null), thinkingBudget(1024, .off, 8192));
}

test "resolve applies defaults < file < flags per command and records the source" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "backend": "cpu", "ctx_size": 4096 },
        \\  "generation": { "max_tokens": 64, "think": "medium", "sampling": { "temperature": 0.5, "top_k": 40 } },
        \\  "agent": { "think": "xhigh", "fold_thinking": false } }
    , "t.json", &diag);
    defer loaded.deinit();
    const gen = resolve(&loaded, null, .{ .ctx_size = 1024, .sampling = .{ .top_k = 10 } }, .generate);
    try std.testing.expectEqualStrings("inkling-2-mini", gen.model);
    try std.testing.expect(gen.entry == null);
    try std.testing.expectEqual(.default, gen.source("engine.model"));
    try std.testing.expectEqual(.cpu, gen.backend);
    try std.testing.expectEqual(.file, gen.source("engine.backend"));
    // The configured F16 is the GPU's; on the CPU only the flag rounds.
    try std.testing.expectEqual(.f32, gen.kv_precision);
    try std.testing.expectEqual(.default, gen.source("engine.kv_precision"));
    try std.testing.expectEqual(.q8_0, resolve(&loaded, null, .{ .kv = .q8_0 }, .generate).kv_precision);
    try std.testing.expectEqual(.f16, resolve(&loaded, null, .{ .backend = .metal }, .generate).kv_precision);
    try std.testing.expectEqual(@as(usize, 1024), gen.ctx_size);
    try std.testing.expectEqual(.flag, gen.source("engine.ctx_size"));
    try std.testing.expectEqual(@as(usize, 64), gen.max_tokens);
    try std.testing.expectEqual(.medium, gen.think);
    try std.testing.expectEqual(Overrides{ .temperature = 0.5, .top_k = 10 }, gen.sampling);
    try std.testing.expectEqual(.file, gen.source("generation.sampling.temperature"));
    try std.testing.expectEqual(.flag, gen.source("generation.sampling.top_k"));
    // An unset override takes the profile's value, and says so.
    try std.testing.expectEqual(.profile, gen.source("generation.sampling.min_p"));
    try std.testing.expectEqual(.profile, gen.source("generation.sampling.top_p"));
    try std.testing.expectEqual(inference.sampling.Options{ .temperature = 0.5, .top_k = 10, .top_p = 1 }, gen.samplingOptions());
    try std.testing.expectEqualStrings("t.json", gen.config_file.?);
    const agent = resolve(&loaded, "/abs/m.gguf", .{ .think = .low }, .agent);
    try std.testing.expectEqualStrings("/abs/m.gguf", agent.model);
    try std.testing.expectEqual(.flag, agent.source("engine.model"));
    try std.testing.expectEqual(.low, agent.think);
    try std.testing.expectEqual(.flag, agent.source("agent.think"));
    try std.testing.expectEqual(.file, agent.source("generation.think"));
    try std.testing.expect(!agent.fold_thinking);
    try std.testing.expectEqual(@as(usize, 64), agent.max_tokens);
    // bench: engine from the file; budget and sampling from flags only.
    const bench = resolve(&loaded, null, .{}, .bench);
    try std.testing.expectEqual(.cpu, bench.backend);
    try std.testing.expectEqual(@as(usize, 4096), bench.ctx_size);
    try std.testing.expectEqual(@as(usize, bench_max_tokens), bench.max_tokens);
    try std.testing.expectEqual(.default, bench.source("generation.max_tokens"));
    try std.testing.expectEqual(Overrides{}, bench.sampling);
    try std.testing.expectEqual(.default, bench.source("generation.sampling.temperature"));
    try std.testing.expectEqual(.default, bench.source("generation.sampling.min_p"));
    try std.testing.expectEqual(.off, bench.think);
    const flagged = resolve(&loaded, null, .{ .backend = .metal, .max_tokens = 8, .sampling = .{ .min_p = 0.1 } }, .bench);
    try std.testing.expectEqual(.metal, flagged.backend);
    try std.testing.expectEqual(@as(usize, 8), flagged.max_tokens);
    try std.testing.expectEqual(.flag, flagged.source("generation.max_tokens"));
    try std.testing.expectEqual(Overrides{ .min_p = 0.1 }, flagged.sampling);
    // No file: defaults unless flagged, no file to record, and the
    // profile as the source of every sampling option.
    var none: Loaded = .{ .arena = .init(alloc) };
    defer none.deinit();
    const plain = resolve(&none, null, .{}, .generate);
    try std.testing.expectEqual((Config.Engine{}).backend, plain.backend);
    try std.testing.expectEqual(@as(usize, 65536), plain.ctx_size);
    try std.testing.expectEqual(@as(usize, 8192), plain.max_tokens);
    try std.testing.expectEqual(.off, plain.think);
    try std.testing.expectEqual(.inkling2, plain.profile);
    try std.testing.expectEqual(inference.profiles.Profile.inkling2.samplingDefaults(plain.think), plain.samplingOptions());
    // A model nothing names a profile for samples as the default model does.
    const unknown = resolve(&none, "/abs/m.gguf", .{}, .generate);
    try std.testing.expectEqual(.inkling2, unknown.profile);
    try std.testing.expect(unknown.forced_profile == null);
    try std.testing.expectEqual(.low, resolve(&none, null, .{}, .agent).think);
    try std.testing.expect(plain.config_file == null);
    try std.testing.expectEqual(.profile, plain.source("generation.sampling.temperature"));
    try std.testing.expectEqual(.default, plain.source("engine.ctx_size"));
}

test "a registry entry layers between the file's globals and the flags, for its model only" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "model": "gemma", "ctx_size": 8192 },
        \\  "generation": { "max_tokens": 64, "sampling": { "temperature": 0.5, "top_k": 40 } },
        \\  "agent": { "think": "xhigh" },
        \\  "models": { "gemma": { "repo": "unsloth/gemma-4-12b-it-GGUF", "file": "g.gguf", "ctx_size": 4096,
        \\                         "generation": { "max_tokens": 32, "think": "low", "sampling": { "top_k": 64, "min_p": 0.05 } },
        \\                         "agent": { "think": "off", "fold_thinking": false } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const gen = resolve(&loaded, null, .{ .sampling = .{ .min_p = 0.1 } }, .generate);
    try std.testing.expectEqualStrings("gemma", gen.model);
    try std.testing.expectEqualStrings("g.gguf", gen.entry.?.file.?);
    try std.testing.expectEqual(@as(usize, 4096), gen.ctx_size);
    try std.testing.expectEqual(.model, gen.source("engine.ctx_size"));
    try std.testing.expectEqual(@as(usize, 32), gen.max_tokens);
    try std.testing.expectEqual(.model, gen.source("generation.max_tokens"));
    try std.testing.expectEqual(.low, gen.think);
    try std.testing.expectEqual(.model, gen.source("generation.think"));
    try std.testing.expectEqual(Overrides{ .temperature = 0.5, .top_k = 64, .min_p = 0.1 }, gen.sampling);
    try std.testing.expectEqual(.file, gen.source("generation.sampling.temperature"));
    try std.testing.expectEqual(.model, gen.source("generation.sampling.top_k"));
    try std.testing.expectEqual(.flag, gen.source("generation.sampling.min_p"));
    try std.testing.expectEqual(.profile, gen.source("generation.sampling.top_p"));
    try std.testing.expect(!gen.fold_thinking);
    try std.testing.expectEqual(.model, gen.source("agent.fold_thinking"));
    const agent = resolve(&loaded, null, .{}, .agent);
    try std.testing.expectEqual(.off, agent.think);
    try std.testing.expectEqual(.model, agent.source("agent.think"));
    // Another model: the entry does not apply, the globals do.
    const other = resolve(&loaded, "qwen3.8-27b", .{}, .generate);
    try std.testing.expect(other.entry == null);
    try std.testing.expectEqual(@as(usize, 8192), other.ctx_size);
    try std.testing.expectEqual(.file, other.source("engine.ctx_size"));
    try std.testing.expectEqual(@as(usize, 64), other.max_tokens);
    try std.testing.expectEqual(.off, other.think);
    try std.testing.expectEqual(Overrides{ .temperature = 0.5, .top_k = 40 }, other.sampling);
    try std.testing.expect(other.fold_thinking);
    try std.testing.expectEqual(.xhigh, resolve(&loaded, "qwen3.8-27b", .{}, .agent).think);
    // bench takes the entry's context, nothing else from it.
    const bench = resolve(&loaded, null, .{}, .bench);
    try std.testing.expectEqual(@as(usize, 4096), bench.ctx_size);
    try std.testing.expectEqual(@as(usize, bench_max_tokens), bench.max_tokens);
    try std.testing.expectEqual(Overrides{}, bench.sampling);
    try std.testing.expectEqual(.off, bench.think);
}

/// Finds the `show` row for `key` and checks its value and source columns.
/// The row of `config show` for the full key `key` (`engine.ctx_size`,
/// `models.mine.path`): its section's title line, then `  <rest>  <value>
/// <source>`.
fn expectRow(text: []const u8, key: []const u8, value: []const u8, source: []const u8) !void {
    var lines = std.mem.splitScalar(u8, text, '\n');
    var section: []const u8 = "";
    while (lines.next()) |line| {
        if (line.len > 0 and line[0] != ' ') section = line;
        if (!std.mem.startsWith(u8, line, "  ")) continue;
        const rest = line[2..];
        const name_end = std.mem.indexOfScalar(u8, rest, ' ') orelse continue;
        if (section.len + 1 + name_end != key.len or !std.mem.startsWith(u8, key, section) or key[section.len] != '.' or !std.mem.eql(u8, key[section.len + 1 ..], rest[0..name_end])) continue;
        var columns = std.mem.tokenizeScalar(u8, rest[name_end..], ' ');
        try std.testing.expectEqualStrings(value, columns.next() orelse "");
        try std.testing.expectEqualStrings(source, columns.next() orelse "");
        try std.testing.expect(columns.next() == null);
        return;
    }
    std.debug.print("no row for {s} in:\n{s}", .{ key, text });
    return error.TestUnexpectedResult;
}

test "the image token cap: auto by default, an entry's count over it, the flag over both" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "model": "muse" },
        \\  "models": { "muse": { "repo": "unsloth/Muse-Glimmer-30B-GGUF", "file": "m.gguf",
        \\                        "generation": { "image_max_tokens": 1024 } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const gen = resolve(&loaded, null, .{}, .generate);
    try std.testing.expectEqual(ImageMaxTokens{ .tokens = 1024 }, gen.image_max_tokens);
    try std.testing.expectEqual(@as(?usize, 1024), gen.image_max_tokens.count());
    try std.testing.expectEqual(.model, gen.source("generation.image_max_tokens"));
    const flagged = resolve(&loaded, null, .{ .image_max_tokens = .auto }, .agent);
    try std.testing.expectEqual(ImageMaxTokens.auto, flagged.image_max_tokens);
    try std.testing.expectEqual(@as(?usize, null), flagged.image_max_tokens.count());
    try std.testing.expectEqual(.flag, flagged.source("generation.image_max_tokens"));
    const other = resolve(&loaded, "qwen3.8-27b", .{}, .generate);
    try std.testing.expectEqual(ImageMaxTokens.auto, other.image_max_tokens);
    try std.testing.expectEqual(.default, other.source("generation.image_max_tokens"));
    // A global count in the file, and `config set` of the word and a count.
    var counted = try fromText(alloc, "{ \"schema_version\": 1, \"generation\": { \"image_max_tokens\": 512 } }", "t.json", &diag);
    defer counted.deinit();
    try std.testing.expectEqual(ImageMaxTokens{ .tokens = 512 }, resolve(&counted, null, .{}, .generate).image_max_tokens);
    var edit = try set(alloc, null, "t.json", "generation.image_max_tokens", "auto", &diag);
    defer edit.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, edit.text, "\"image_max_tokens\": \"auto\"") != null);
    try std.testing.expectEqualStrings("\"auto\"", edit.previous.?);
    const with_entry = try registerEntries(alloc, edit.text, "t.json", &.{.{ .name = "glimmer", .entry = .{ .path = "/g.gguf" } }}, .{}, &diag);
    defer alloc.free(with_entry);
    var edit2 = try set(alloc, with_entry, "t.json", "models.glimmer.generation.image_max_tokens", "768", &diag);
    defer edit2.deinit(alloc);
    var reloaded = try fromText(alloc, edit2.text, "t.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqual(ImageMaxTokens{ .tokens = 768 }, resolve(&reloaded, "glimmer", .{}, .generate).image_max_tokens);
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, edit.text, "t.json", "generation.image_max_tokens", "0", &diag));
}

test "set edits one key of the file's own text, validates it, and reports the previous value" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    // No file yet: the edit starts from what `init` writes.
    var first = try set(alloc, null, "t.json", "engine.model", "gemma-4-12b", &diag);
    defer first.deinit(alloc);
    try std.testing.expect(first.previous != null);
    try std.testing.expectEqualStrings("\"inkling-2-mini\"", first.previous.?);
    try std.testing.expect(std.mem.indexOf(u8, first.text, "\"model\": \"gemma-4-12b\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, first.text, "\"models\": {}") != null);
    // A value is JSON when it parses as JSON, a string otherwise; a stated
    // key is replaced in place and an unstated section is created.
    const text =
        \\{ "schema_version": 1, "engine": { "ctx_size": 4096 },
        \\  "models": { "local": { "path": "/scratch/x.gguf" } } }
    ;
    var num = try set(alloc, text, "t.json", "generation.sampling.temperature", "0.7", &diag);
    defer num.deinit(alloc);
    try std.testing.expect(num.previous == null);
    try std.testing.expect(std.mem.indexOf(u8, num.text, "\"temperature\": 0.7") != null);
    try std.testing.expect(std.mem.indexOf(u8, num.text, "\"ctx_size\": 4096") != null);
    var cleared = try set(alloc, num.text, "t.json", "generation.sampling.temperature", "null", &diag);
    defer cleared.deinit(alloc);
    try std.testing.expectEqualStrings("0.7", cleared.previous.?);
    try std.testing.expect(std.mem.indexOf(u8, cleared.text, "\"temperature\": null") != null);
    var entry = try set(alloc, text, "t.json", "models.local.profile", "gemma4", &diag);
    defer entry.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, entry.text, "\"profile\": \"gemma4\"") != null);
    var think = try set(alloc, text, "t.json", "models.local.agent.think", "medium", &diag);
    defer think.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, think.text, "\"think\": \"medium\"") != null);
    // Refusals name the key; a rejected value produces no text at all.
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "engine.speed", "1", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "engine", "1", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "schema_version", "2", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models", "{}", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models.local.speed", "1", &diag));
    try std.testing.expectError(error.NoSuchEntry, set(alloc, text, "t.json", "models.other.profile", "gemma4", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--register other") != null);
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, text, "t.json", "engine.ctx_size", std.fmt.comptimePrint("{d}", .{max_context + 1}), &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "engine.ctx_size") != null);
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, text, "t.json", "engine.model", "null", &diag));
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, text, "t.json", "agent.theme", "neon", &diag));
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, text, "t.json", "engine.model", "123", &diag));
}

test "register writes a new entry, fills a companion or a profile, and refuses another content" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const text =
        \\{ "schema_version": 1, "models": { "local": { "path": "/scratch/x.gguf" },
        \\  "q": { "repo": "a/b", "file": "q.gguf", "revision": "0000000000000000000000000000000000000000" } } }
    ;
    const fresh = try register(alloc, text, "t.json", "hauhau", .{ .repo = "HauhauCS/Gemma4", .revision = "ae8045ac2bd216293ca49a3065da2c942dde4b68", .file = "g.gguf", .profile = .gemma4 }, &diag);
    defer alloc.free(fresh);
    var loaded = try fromText(alloc, fresh, "t.json", &diag);
    defer loaded.deinit();
    const entry = loaded.config.models.find("hauhau").?;
    try std.testing.expectEqualStrings("HauhauCS/Gemma4", entry.repo.?);
    try std.testing.expectEqualStrings("g.gguf", entry.file.?);
    try std.testing.expectEqualStrings("ae8045ac2bd216293ca49a3065da2c942dde4b68", entry.revision.?);
    try std.testing.expectEqual(.gemma4, entry.profile.?);
    try std.testing.expect(entry.mmproj == null and entry.ctx_size == null);
    try std.testing.expect(loaded.config.models.find("local") != null and loaded.config.models.find("q") != null);
    // A companion of the same repository fills the entry; the file stays.
    const with_mmproj = try register(alloc, fresh, "t.json", "hauhau", .{ .repo = "HauhauCS/Gemma4", .revision = "ae8045ac2bd216293ca49a3065da2c942dde4b68", .file = null, .mmproj = "mmproj.gguf" }, &diag);
    defer alloc.free(with_mmproj);
    var again = try fromText(alloc, with_mmproj, "t.json", &diag);
    defer again.deinit();
    try std.testing.expectEqualStrings("mmproj.gguf", again.config.models.find("hauhau").?.mmproj.?);
    try std.testing.expectEqualStrings("g.gguf", again.config.models.find("hauhau").?.file.?);
    // No file at all starts from the initial document.
    const first = try register(alloc, null, "t.json", "x", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "f.gguf" }, &diag);
    defer alloc.free(first);
    try std.testing.expect(std.mem.indexOf(u8, first, "\"x\": {") != null);
    // Other content under the name is a conflict, never an overwrite.
    try std.testing.expectError(error.RegistryConflict, register(alloc, text, "t.json", "local", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "f.gguf" }, &diag));
    try std.testing.expectError(error.RegistryConflict, register(alloc, text, "t.json", "q", .{ .repo = "c/d", .revision = "0000000000000000000000000000000000000000", .file = "q.gguf" }, &diag));
    try std.testing.expectError(error.RegistryConflict, register(alloc, text, "t.json", "q", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "other.gguf" }, &diag));
    // The result always passes the loader: a name the schema refuses fails here.
    try std.testing.expectError(error.InvalidConfigValue, register(alloc, text, "t.json", "bad/name", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "f.gguf" }, &diag));
    // A catalogue name may only be registered with the catalogue's own file.
    const qwen = catalog.find("qwen3.8-27b").?;
    try std.testing.expectError(error.RegistryConflict, register(alloc, text, "t.json", "qwen3.8-27b", .{ .repo = "a/b", .revision = qwen.revision, .file = "f.gguf" }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "catalogue name") != null);
    const own = try register(alloc, text, "t.json", "qwen3.8-27b", .{ .repo = qwen.repo, .revision = qwen.revision, .file = qwen.main().path, .draft = "MTP/mtp-Qwen3.8-27B-Q4_0.gguf" }, &diag);
    defer alloc.free(own);
    try std.testing.expect(std.mem.indexOf(u8, own, "\"qwen3.8-27b\": {") != null);
    try std.testing.expect(std.mem.indexOf(u8, own, "\"draft\": \"MTP/mtp-Qwen3.8-27B-Q4_0.gguf\"") != null);
}

test "an entry named as a catalogue entry may not locate another file" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "models": { "qwen3.8-27b": { "repo": "a/b", "file": "f.gguf" } } }
    , "t.json", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "models.qwen3.8-27b: qwen3.8-27b is a catalogue name") != null);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "models": { "qwen3.8-27b": { "path": "/x.gguf" } } }
    , "t.json", &diag));
    // The catalogue's own location, as `init` writes it, is fine.
    var ok = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "qwen3.8-27b": { "repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-Q4_K_M.gguf", "ctx_size": 4096 } } }
    , "t.json", &diag);
    ok.deinit();
}

test "show prints the effective value of every key with its source in both forms" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "ctx_size": 4096, "model": "qwen3.8-27b" }, "generation": { "sampling": { "top_k": 40 } },
        \\  "models": { "mine": { "path": "custom/m.gguf", "ctx_size": 2048, "generation": { "sampling": { "top_p": 0.5 } } } } }
    , "/r/nuclis.json", &diag);
    defer loaded.deinit();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try show(arena, &loaded, &out.writer, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ /r/nuclis.json · qwen3.8-27b (catalogue name, profile qwen38)\n\nengine\n  model "));
    try std.testing.expect(std.mem.endsWith(u8, out.written(), "\n\n→ values are effective (a sampling key left null takes the profile's); nuclis config show --json has the file as written\n"));
    try expectRow(out.written(), "engine.model", "qwen3.8-27b", "file");
    try expectRow(out.written(), "engine.ctx_size", "4096", "file");
    // The profile's instruct values fill the unset sampling keys.
    try expectRow(out.written(), "generation.sampling.temperature", "0.7", "profile");
    try expectRow(out.written(), "generation.sampling.top_k", "40", "file");
    try expectRow(out.written(), "generation.sampling.presence_penalty", "1.5", "profile");
    try expectRow(out.written(), "agent.think", "low", "default");
    try expectRow(out.written(), "agent.fold_thinking", "true", "default");
    // The entry's stated keys, and only those.
    try expectRow(out.written(), "models.mine.path", "custom/m.gguf", "file");
    try expectRow(out.written(), "models.mine.ctx_size", "2048", "file");
    try expectRow(out.written(), "models.mine.generation.sampling.top_p", "0.5", "file");
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "models.mine.repo") == null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "models.mine.generation.sampling.top_k") == null);
    out.clearRetainingCapacity();
    try show(arena, &loaded, &out.writer, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    const object = parsed.value.object;
    try std.testing.expectEqualStrings("/r/nuclis.json", object.get("path").?.string);
    try std.testing.expect(object.get("found").?.bool);
    try std.testing.expectEqual(@as(i64, 4096), object.get("config").?.object.get("engine").?.object.get("ctx_size").?.integer);
    try std.testing.expect(object.get("config").?.object.get("generation").?.object.get("sampling").?.object.get("top_p").? == .null);
    try std.testing.expectEqualStrings("custom/m.gguf", object.get("config").?.object.get("models").?.object.get("mine").?.object.get("path").?.string);
    const effective = object.get("effective").?.object;
    try std.testing.expectEqualStrings("catalogue", effective.get("model_kind").?.string);
    try std.testing.expectEqualStrings("qwen38", effective.get("profile").?.string);
    try std.testing.expectEqual(@as(i64, 40), effective.get("generation").?.object.get("sampling").?.object.get("top_k").?.integer);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), effective.get("generation").?.object.get("sampling").?.object.get("top_p").?.float, 1e-6);
    try std.testing.expectEqualStrings("file", object.get("sources").?.object.get("engine.ctx_size").?.string);
    try std.testing.expectEqualStrings("default", object.get("sources").?.object.get("generation.think").?.string);
    try std.testing.expectEqualStrings("profile", object.get("sources").?.object.get("generation.sampling.top_p").?.string);
    try std.testing.expectEqual(@as(usize, leaf_count), object.get("sources").?.object.count());
    // The `config` object of `show --json` is itself a loadable file.
    var written: std.Io.Writer.Allocating = .init(alloc);
    defer written.deinit();
    try std.json.Stringify.value(object.get("config").?, .{}, &written.writer);
    var again = try fromText(alloc, written.written(), "again.json", &diag);
    defer again.deinit();
    try std.testing.expectEqual(loaded.config.engine.ctx_size, again.config.engine.ctx_size);
    try std.testing.expectEqualStrings(loaded.config.engine.model, again.config.engine.model);
    try std.testing.expectEqual(@as(usize, 2048), again.config.models.find("mine").?.ctx_size.?);
    // With the entry active, the view says so and its keys read `model`.
    out.clearRetainingCapacity();
    var active = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "model": "mine" }, "models": { "mine": { "path": "custom/m.gguf", "ctx_size": 2048 } } }
    , "/r/nuclis.json", &diag);
    defer active.deinit();
    try show(arena, &active, &out.writer, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ /r/nuclis.json · mine (registry entry, profile inkling2)\n"));
    try expectRow(out.written(), "engine.model", "mine", "file");
    try expectRow(out.written(), "engine.ctx_size", "2048", "model");
    // Styled: a default reads muted, the padding outside the span.
    out.clearRetainingCapacity();
    try show(arena, &active, &out.writer, false, .{ .paint = .{ .theme = .{ .kind = .truecolor }, .enabled = true } });
    const at = std.mem.indexOf(u8, out.written(), "ctx_size").?;
    const line = out.written()[at .. at + std.mem.indexOfScalar(u8, out.written()[at..], '\n').?];
    try std.testing.expect(std.mem.indexOf(u8, line, "\x1b[0m  2048 ") != null);
    try std.testing.expect(std.mem.indexOf(u8, line, "2048\x1b") == null);
}

test "the written initial file parses back exactly and shows the entry shape" {
    const alloc = std.testing.allocator;
    const entries = [_]NamedModel{
        .{ .name = "gemma-4-26b-a4b", .entry = registryEntry(catalog.find("gemma-4-26b-a4b").?) },
        .{ .name = "qwen3.8-27b", .entry = registryEntry(catalog.find("qwen3.8-27b").?) },
    };
    const written = initial(&entries, "qwen3.8-27b");
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try writeConfig(&out.writer, written);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"schema_version\": 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"temperature\": null") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"qwen3.8-27b\": {") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"revision\": \"ce331efc48d5722b4b8041f72793e530eae18d9b\"") != null);
    // The default draft variant's file, under the key that replaced `mtp`.
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"draft\": \"MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf\"") != null);
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc, out.written(), "d.json", &diag);
    defer loaded.deinit();
    try std.testing.expectEqualDeep(written, loaded.config);
    // The entry resolves like the catalogue name it mirrors: same globals, same profile.
    const gen = resolve(&loaded, null, .{}, .generate);
    try std.testing.expect(gen.entry != null);
    try std.testing.expectEqual(.qwen38, gen.profile);
    try std.testing.expectEqual(@as(usize, 65536), gen.ctx_size);
    // The entry carries the measured speculative verdict: Qwen's
    // embedded head pays at draft 7, the mixture-of-experts Gemma's at 4.
    try std.testing.expectEqual(true, gen.entry.?.generation.speculative.?);
    try std.testing.expectEqual(@as(usize, 7), gen.entry.?.generation.draft_length.?);
    try std.testing.expect(gen.speculative);
    try std.testing.expectEqualStrings("MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf", (try gen.draftFile()).?);
    const moe = resolve(&loaded, "gemma-4-26b-a4b", .{}, .generate);
    try std.testing.expectEqual(true, moe.entry.?.generation.speculative.?);
    try std.testing.expectEqual(@as(usize, 4), moe.entry.?.generation.draft_length.?);
    try std.testing.expect(moe.speculative);
    // A flag still wins over the entry's verdict.
    try std.testing.expect(!resolve(&loaded, null, .{ .speculative = false }, .generate).speculative);
}

test "a draft variant selects its file and its measured verdict" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "q": { "repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-Q4_K_M.gguf", "generation": { "draft": "dflash2" } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const by_entry = resolve(&loaded, "q", .{}, .generate);
    try std.testing.expectEqualStrings("MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf", (try by_entry.draftFile()).?);
    try std.testing.expect(by_entry.speculative and by_entry.draft_length == 7);
    const by_flag = resolve(&loaded, "qwen3.8-27b", .{ .draft = "dflash2" }, .generate);
    try std.testing.expectEqualStrings("MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf", (try by_flag.draftFile()).?);
    try std.testing.expectEqualStrings("MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf", (try resolve(&loaded, "qwen3.8-27b", .{}, .generate).draftFile()).?);
    try std.testing.expectError(error.NoSuchDraft, resolve(&loaded, "qwen3.8-27b", .{ .draft = "eagle" }, .generate).draftFile());
    try std.testing.expectError(error.NoSuchDraft, resolve(&loaded, "/x.gguf", .{ .draft = "mtp" }, .generate).draftFile());
}

test "a prediction block in the main file brings its verdict, with no draft file" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "off": { "repo": "unsloth/Qwen4-35B-A3B-GGUF", "file": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "generation": { "speculative": false } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const verdict = catalog.find("qwen4-35b-a3b").?.verdict();
    const r = resolve(&loaded, "qwen4-35b-a3b", .{}, .generate);
    try std.testing.expect(r.speculative and r.draft_choice == null and (try r.draftFile()) == null);
    try std.testing.expectEqual(verdict.draft_length, r.draft_length);
    try std.testing.expectEqual(verdict.stop.?, r.draft_stop);
    try std.testing.expect(!resolve(&loaded, "qwen4-35b-a3b", .{ .speculative = false }, .generate).speculative);
    const entry = resolve(&loaded, "off", .{}, .generate);
    try std.testing.expect(!entry.speculative);
    try std.testing.expectEqual(verdict.stop.?, entry.draft_stop);
}

test "a draft variant on the command line brings its verdict over the entry's copy" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "qwen3.8-27b": { "repo": "unsloth/Qwen3.8-27B-GGUF", "file": "Qwen3.8-27B-UD-Q4_K_M.gguf", "draft": "MTP/mtp-Qwen3.8-27B-Q4_0.gguf", "generation": { "speculative": false, "draft_length": 3 } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const kept = resolve(&loaded, "qwen3.8-27b", .{}, .generate);
    try std.testing.expect(!kept.speculative and kept.draft_length == 3);
    const asked = resolve(&loaded, "qwen3.8-27b", .{ .draft = "dflash2" }, .generate);
    try std.testing.expect(asked.speculative and asked.draft_length == 7);
    try std.testing.expectEqualStrings("MTP/Qwen3.8-27B-DFlash2-Q8_0.gguf", (try asked.draftFile()).?);
    const flagged = resolve(&loaded, "qwen3.8-27b", .{ .draft = "dflash2", .draft_length = 2 }, .generate);
    try std.testing.expectEqual(@as(usize, 2), flagged.draft_length);
}

test "the depth cap: the draft file's verdict, overridden off or to a value at every level" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    // The entry names its draft file by path, so no variant chooses it.
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "g": { "repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "file": "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "draft": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf" },
        \\  "off": { "repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF", "file": "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "draft": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf", "generation": { "draft_max_depth": 0 } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const verdict = resolve(&loaded, "g", .{}, .generate);
    try std.testing.expectEqual(@as(?usize, 32768), verdict.draft_max_depth);
    try std.testing.expectEqual(Source.model, verdict.origin[comptime leafIndex(Config, "generation.draft_max_depth")]);
    try std.testing.expectEqual(@as(?usize, 32768), resolve(&loaded, "gemma-4-26b-a4b", .{}, .generate).draft_max_depth);
    try std.testing.expectEqual(@as(?usize, null), resolve(&loaded, "off", .{}, .generate).draft_max_depth);
    try std.testing.expectEqual(@as(?usize, 49152), resolve(&loaded, "off", .{ .draft_max_depth = 49152 }, .generate).draft_max_depth);
    const flag_off = resolve(&loaded, "g", .{ .draft_max_depth = 0 }, .generate);
    try std.testing.expectEqual(@as(?usize, null), flag_off.draft_max_depth);
    try std.testing.expectEqual(Source.flag, flag_off.origin[comptime leafIndex(Config, "generation.draft_max_depth")]);
    // A drafter with no measured cap, and a global setting under the entry's.
    try std.testing.expectEqual(@as(?usize, null), resolve(&loaded, "qwen3.8-27b", .{}, .generate).draft_max_depth);
    var global = try fromText(alloc,
        \\{ "schema_version": 1, "generation": { "draft_max_depth": 0 } }
    , "t.json", &diag);
    defer global.deinit();
    try std.testing.expectEqual(@as(?usize, null), resolve(&global, "gemma-4-26b-a4b", .{}, .generate).draft_max_depth);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "generation": { "draft_max_depth": 99999999 } }
    , "t.json", &diag));
}

test "the old mtp key reads as draft and is named for the notice" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "old": { "path": "o/r/m.gguf", "mtp": "MTP/d.gguf" } } }
    , "t.json", &diag);
    defer loaded.deinit();
    try std.testing.expectEqualStrings("MTP/d.gguf", loaded.config.models.find("old").?.draft.?);
    try std.testing.expectEqual(@as(usize, 1), loaded.config.models.old_mtp.len);
    try std.testing.expectEqualStrings("old", loaded.config.models.old_mtp[0]);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "models": { "old": { "path": "o/r/m.gguf", "mtp": "a.gguf", "draft": "b.gguf" } } }
    , "t.json", &diag));
}

test "registered entries are written under free names with only their stated keys, and pruned" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const text = try registerEntries(alloc, null, "/r/nuclis.json", &.{
        .{ .name = "fine", .entry = .{ .repo = "o/r", .file = "f.gguf", .revision = "abc", .mmproj = "mmproj.gguf", .profile = .gemma4, .generation = .{ .speculative = false, .draft_length = 4 } } },
        .{ .name = "loose", .entry = .{ .path = "o/x/l.gguf" } },
    }, .{}, &diag);
    defer alloc.free(text);
    // Only what an entry states: no null keys, no empty sections.
    try std.testing.expect(std.mem.indexOf(u8, text, "\"loose\": {\n      \"path\": \"o/x/l.gguf\"\n    }") != null);
    var loaded = try fromText(alloc, text, "/r/nuclis.json", &diag);
    defer loaded.deinit();
    const fine = loaded.config.models.find("fine").?;
    try std.testing.expectEqualStrings("o/r", fine.repo.?);
    try std.testing.expectEqualStrings("mmproj.gguf", fine.mmproj.?);
    try std.testing.expectEqual(Profile.gemma4, fine.profile.?);
    try std.testing.expectEqual(false, fine.generation.speculative.?);
    try std.testing.expect(fine.draft == null);
    const loose = loaded.config.models.find("loose").?;
    try std.testing.expectEqualStrings("o/x/l.gguf", loose.path.?);
    try std.testing.expect(loose.profile == null and loose.generation.speculative == null);
    // An existing entry is refused; the loader refuses an index name locating another file.
    try std.testing.expectError(error.RegistryConflict, registerEntries(alloc, text, "/r/nuclis.json", &.{.{ .name = "fine", .entry = .{ .path = "p.gguf" } }}, .{}, &diag));
    try std.testing.expectError(error.InvalidConfigValue, registerEntries(alloc, text, "/r/nuclis.json", &.{.{ .name = "qwen3.8-27b", .entry = .{ .path = "p.gguf" } }}, .{}, &diag));
    // Pruning removes the named entries and keeps the rest.
    const pruned = try registerEntries(alloc, text, "/r/nuclis.json", &.{}, .{ .prune = &.{ "loose", "absent" } }, &diag);
    defer alloc.free(pruned);
    var after = try fromText(alloc, pruned, "/r/nuclis.json", &diag);
    defer after.deinit();
    try std.testing.expect(after.config.models.find("loose") == null and after.config.models.find("fine") != null);
}

test "the registry is written in name order: every edit" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const text =
        \\{ "schema_version": 1, "models": { "zeta": { "path": "/z.gguf" }, "beta": { "path": "/b.gguf" } } }
    ;
    const registered = try register(alloc, text, "t.json", "alpha", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "a.gguf" }, &diag);
    defer alloc.free(registered);
    const synced = try registerEntries(alloc, registered, "t.json", &.{ .{ .name = "omega", .entry = .{ .path = "/o.gguf" } }, .{ .name = "gamma", .entry = .{ .path = "/g.gguf" } } }, .{}, &diag);
    defer alloc.free(synced);
    var loaded = try fromText(alloc, synced, "t.json", &diag);
    defer loaded.deinit();
    const want = [_][]const u8{ "alpha", "beta", "gamma", "omega", "zeta" };
    try std.testing.expectEqual(want.len, loaded.config.models.entries.len);
    for (want, loaded.config.models.entries) |name, named| try std.testing.expectEqualStrings(name, named.name);
}

test "sync's edits: entry keys set, the schema's missing keys added at their defaults" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const current = "{\"schema_version\": 1, \"generation\": {\"draft_length\": 5}, \"models\": {\"m\": {\"path\": \"o/r/m.gguf\", \"generation\": {\"speculative\": false}}}}";
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const missing = try missingKeys(arena_state.allocator(), current);
    var has_depth = false;
    for (missing) |k| {
        try std.testing.expect(!std.mem.startsWith(u8, k, "models"));
        try std.testing.expect(!std.mem.eql(u8, k, "generation.draft_length"));
        if (std.mem.eql(u8, k, "generation.draft_max_depth")) has_depth = true;
    }
    try std.testing.expect(has_depth);
    const text = try registerEntries(alloc, current, "t.json", &.{}, .{ .edits = &.{.{ .name = "m", .key = "generation.speculative", .value = "true" }}, .fill = true }, &diag);
    defer alloc.free(text);
    var loaded = try fromText(alloc, text, "t.json", &diag);
    defer loaded.deinit();
    try std.testing.expect(loaded.config.models.find("m").?.generation.speculative.?);
    try std.testing.expectEqual(@as(usize, 5), loaded.config.generation.draft_length);
    // Nothing is left to add.
    try std.testing.expectEqual(@as(usize, 0), (try missingKeys(arena_state.allocator(), text)).len);
}
