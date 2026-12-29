//! Engine configuration: `<root>/nuclis.json`.
//!
//! The file is sparse: it holds only what the user changed, and a missing
//! file and `{}` mean the same thing. `models.<name>` carries one model's
//! overrides: on a catalogue name they need nothing else, and any other name
//! also locates its file (`path`, or `repo` and `file`). Six layers combine,
//! lowest first (`Source`): the built-in defaults (`Config{}`), the model's
//! sampling profile, the catalogue's measured defaults for the model, the
//! file's global sections, the model's entry, and the command-line `Flags`.
//! `resolve` applies them and records which layer produced each value.
//! `NUCLIS_HOME` only moves the root; there are no per-key environment
//! overrides and no per-project files.
//!
//! `load` returns a `Loaded` that owns an arena for the file's strings and
//! records which keys the file states; `Resolved` borrows from it and must
//! not outlive it. Edits (`set`, `register`) rewrite the whole file in schema
//! order with `writeSparse`, stated keys only. Every function is pure over an
//! injected `std.Io.Dir` and path, so tests run in temporary roots.
const std = @import("std");
const inference = @import("inference");
const catalog = @import("catalog.zig");
const themes = @import("theme.zig");
const web = @import("web/client.zig");
const Allocator = std.mem.Allocator;

pub const ThemeName = themes.Name;
pub const Backend = inference.engine.Backend;
pub const KvPrecision = inference.engine.KvPrecision;
pub const KvPaging = inference.engine.KvPaging;
pub const Effort = inference.profiles.Effort;
pub const Overrides = inference.sampling.Overrides;
pub const Profile = catalog.Profile;

/// `agent.sandbox`: OS-enforced Safe Auto write/delete sandbox for `bash`
/// (`auto` default, `off` explicit opt-out for disposable VMs).
pub const Sandbox = enum { auto, off };

/// The only schema this build reads and writes; a file that omits it is
/// this one. Adding a key with a default does not bump it (a missing key
/// takes the default); renaming or re-typing one does.
pub const schema_version: u32 = 1;
/// Upper bound on the file; a configuration is a few hundred bytes.
pub const max_file_bytes = 64 * 1024;
/// Range rules shared with the command-line flags (`generate`, `bench`, and
/// the chat check their resolved values against the same bounds).
pub const max_context = inference.max_capacity;
/// The longest context the gates measure; a longer one runs, with a notice.
pub const supported_context = inference.supported_context;

/// Parses a token count: plain base-10 digits or a binary `k`/`m` suffix
/// (case-insensitive: `32k` = 32,768, `256k` = 262,144, `1m` = 1,048,576).
pub fn parseTokenCount(text: []const u8) ?usize {
    if (text.len == 0) return null;
    const last = text[text.len - 1];
    const mult: usize, const digits: []const u8 = switch (last) {
        'k', 'K' => .{ 1024, text[0 .. text.len - 1] },
        'm', 'M' => .{ 1024 * 1024, text[0 .. text.len - 1] },
        else => .{ 1, text },
    };
    if (digits.len == 0) return null;
    for (digits) |d| if (!std.ascii.isDigit(d)) return null;
    const base = std.fmt.parseInt(usize, digits, 10) catch return null;
    return std.math.mul(usize, base, mult) catch null;
}

/// Parses a byte size: plain base-10 bytes or a binary `k`/`m`/`g` suffix
/// (`k`/`kb`/`kib`, `m`/`mb`/`mib`, `g`/`gb`/`gib`, case-insensitive).
pub fn parseByteSize(text: []const u8) ?u64 {
    if (text.len == 0) return null;
    var cut: usize = 0;
    while (cut < text.len and std.ascii.isDigit(text[cut])) : (cut += 1) {}
    if (cut == 0) return null;
    const digits = text[0..cut];
    const suffix = text[cut..];
    const shift: u6 = if (suffix.len == 0)
        0
    else if (std.ascii.eqlIgnoreCase(suffix, "k") or std.ascii.eqlIgnoreCase(suffix, "kb") or std.ascii.eqlIgnoreCase(suffix, "kib"))
        10
    else if (std.ascii.eqlIgnoreCase(suffix, "m") or std.ascii.eqlIgnoreCase(suffix, "mb") or std.ascii.eqlIgnoreCase(suffix, "mib"))
        20
    else if (std.ascii.eqlIgnoreCase(suffix, "g") or std.ascii.eqlIgnoreCase(suffix, "gb") or std.ascii.eqlIgnoreCase(suffix, "gib"))
        30
    else
        return null;
    const base = std.fmt.parseInt(u64, digits, 10) catch return null;
    return std.math.mul(u64, base, @as(u64, 1) << shift) catch null;
}

fn leafFieldPath(key: []const u8) []const u8 {
    if (std.mem.startsWith(u8, key, "models.")) {
        const rest = key["models.".len..];
        const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return key;
        return rest[dot + 1 ..];
    }
    return key;
}

fn parseConfigShorthand(key: []const u8, value: []const u8) ?i64 {
    const leaf = leafFieldPath(key);
    if (std.mem.eql(u8, leaf, "engine.ctx_size") or
        std.mem.eql(u8, leaf, "ctx_size") or
        std.mem.eql(u8, leaf, "generation.max_tokens") or
        std.mem.eql(u8, leaf, "generation.draft_max_depth") or
        std.mem.eql(u8, leaf, "agent.thinking_budget"))
    {
        const n = parseTokenCount(value) orelse return null;
        return std.math.cast(i64, n);
    }
    if (std.mem.eql(u8, leaf, "cache.memory_bytes") or
        std.mem.eql(u8, leaf, "cache.disk_bytes") or
        std.mem.eql(u8, leaf, "serve.memory_bytes") or
        std.mem.eql(u8, leaf, "serve.transcription_bytes"))
    {
        const n = parseByteSize(value) orelse return null;
        return std.math.cast(i64, n);
    }
    return null;
}

test "token count and byte size shorthands parse cleanly and reject garbage" {
    try std.testing.expectEqual(@as(?usize, 32768), parseTokenCount("32k"));
    try std.testing.expectEqual(@as(?usize, 65536), parseTokenCount("64K"));
    try std.testing.expectEqual(@as(?usize, 131072), parseTokenCount("128k"));
    try std.testing.expectEqual(@as(?usize, 262144), parseTokenCount("256k"));
    try std.testing.expectEqual(@as(?usize, 524288), parseTokenCount("512k"));
    try std.testing.expectEqual(@as(?usize, 1048576), parseTokenCount("1m"));
    try std.testing.expectEqual(@as(?usize, 4096), parseTokenCount("4096"));
    try std.testing.expectEqual(@as(?usize, null), parseTokenCount(""));
    try std.testing.expectEqual(@as(?usize, null), parseTokenCount("k"));
    try std.testing.expectEqual(@as(?usize, null), parseTokenCount("-32k"));
    try std.testing.expectEqual(@as(?usize, null), parseTokenCount("32kb"));

    try std.testing.expectEqual(@as(?u64, 0), parseByteSize("0"));
    try std.testing.expectEqual(@as(?u64, 256 << 20), parseByteSize("256m"));
    try std.testing.expectEqual(@as(?u64, 256 << 20), parseByteSize("256MiB"));
    try std.testing.expectEqual(@as(?u64, 4 << 30), parseByteSize("4g"));
    try std.testing.expectEqual(@as(?u64, 8 << 30), parseByteSize("8GB"));
    try std.testing.expectEqual(@as(?u64, null), parseByteSize(""));
    try std.testing.expectEqual(@as(?u64, null), parseByteSize("4t"));
    try std.testing.expectEqual(@as(?u64, null), parseByteSize("g"));
}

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
pub const max_image_tokens = inference.media.max_image_tokens;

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

/// `agent.skills_ignore`: skill names excluded from discovery, as a JSON list
/// or one comma-separated string (what `config set agent.skills_ignore a,b`
/// writes).
pub const SkillNames = union(enum) {
    names: []const []const u8,

    pub const none: SkillNames = .{ .names = &.{} };
    pub const description = "a list of skill names, or one string of names separated by commas";
    /// The most names an ignore list holds.
    pub const max = 64;

    pub fn fromJsonAlloc(arena: Allocator, value: std.json.Value) Allocator.Error!?SkillNames {
        var names: std.ArrayList([]const u8) = .empty;
        switch (value) {
            .array => |a| for (a.items) |item| {
                if (item != .string) return null;
                try names.append(arena, try arena.dupe(u8, item.string));
            },
            .string => |text| {
                const trimmed = std.mem.trim(u8, text, " \t");
                if (trimmed.len > 0) {
                    var it = std.mem.splitScalar(u8, trimmed, ',');
                    while (it.next()) |part| try names.append(arena, try arena.dupe(u8, std.mem.trim(u8, part, " \t")));
                }
            },
            else => return null,
        }
        if (names.items.len > max) return null;
        for (names.items) |n| if (n.len == 0 or n.len > max_entry_name_bytes) return null;
        return .{ .names = names.items };
    }
    pub fn format(self: SkillNames, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        for (self.names, 0..) |n, i| w.print("{s}{s}", .{ if (i > 0) "," else "", n }) catch return "…";
        return if (self.names.len == 0) "none" else w.buffered();
    }
    pub fn jsonStringify(self: SkillNames, jws: anytype) !void {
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
/// One LoRA adapter a model entry opens with: a path, a name under
/// `<root>/loras`, or a Hub URL (`paths.loraPath`, `cli/lora.zig`), and
/// the factor on its delta.
pub const LoraEntry = struct { path: []const u8, scale: f32 = 1.0 };

/// The text of one `--lora` value split at its scale: the last `:` after
/// the last `/` (so a URL's scheme never splits) and a finite number after
/// it. Null when the text has such a `:` but no reference before it or no
/// finite number after it; no such `:` is the whole text at scale 1.
pub fn splitLoraScale(text: []const u8) ?LoraEntry {
    if (text.len == 0) return null;
    const slash = if (std.mem.lastIndexOfScalar(u8, text, '/')) |s| s + 1 else 0;
    const colon = std.mem.lastIndexOfScalar(u8, text[slash..], ':') orelse return .{ .path = text };
    const at = slash + colon;
    const ref = text[0..at];
    const number = text[at + 1 ..];
    if (ref.len == 0 or number.len == 0) return null;
    const scale = std.fmt.parseFloat(f32, number) catch return null;
    if (!std.math.isFinite(scale)) return null;
    return .{ .path = ref, .scale = scale };
}

/// `models.<name>.loras`: the adapters the model opens with, in order, as a
/// JSON list of `{ "path": …, "scale": … }` (scale 1 when left out) or one
/// string of `path[:scale]` separated by commas (what `config set` writes).
pub const Loras = union(enum) {
    entries: []const LoraEntry,

    pub const description = "a list of at most 8 {\"path\": \"…\", \"scale\": n} objects (non-empty path, finite scale), or one string of path[:scale] separated by commas";
    pub const max = inference.lora.max_adapters;

    pub fn fromJsonAlloc(arena: Allocator, value: std.json.Value) Allocator.Error!?Loras {
        var list: std.ArrayList(LoraEntry) = .empty;
        switch (value) {
            .array => |a| for (a.items) |item| {
                const object = switch (item) {
                    .object => |o| o,
                    else => return null,
                };
                var it = object.iterator();
                while (it.next()) |kv| if (!std.mem.eql(u8, kv.key_ptr.*, "path") and !std.mem.eql(u8, kv.key_ptr.*, "scale")) return null;
                const path = switch (object.get("path") orelse return null) {
                    .string => |s| s,
                    else => return null,
                };
                const wide: f64 = if (object.get("scale")) |s| switch (s) {
                    .float => |f| f,
                    .integer => |n| @floatFromInt(n),
                    else => return null,
                } else 1.0;
                if (path.len == 0 or !std.math.isFinite(wide) or @abs(wide) > std.math.floatMax(f32)) return null;
                const scale: f32 = @floatCast(wide);
                try list.append(arena, .{ .path = try arena.dupe(u8, path), .scale = scale });
            },
            .string => |text| {
                var it = std.mem.splitScalar(u8, text, ',');
                while (it.next()) |part| {
                    const one = splitLoraScale(std.mem.trim(u8, part, " ")) orelse return null;
                    try list.append(arena, .{ .path = try arena.dupe(u8, one.path), .scale = one.scale });
                }
            },
            else => return null,
        }
        if (list.items.len > max) return null;
        return .{ .entries = list.items };
    }
    pub fn isEmpty(self: Loras) bool {
        return self.entries.len == 0;
    }
    pub fn format(self: Loras, buf: []u8) []const u8 {
        var w: std.Io.Writer = .fixed(buf);
        for (self.entries, 0..) |e, i| w.print("{s}{s}:{d}", .{ if (i > 0) "," else "", e.path, e.scale }) catch return "…";
        return if (self.entries.len == 0) "none" else w.buffered();
    }
    /// A float at its own precision (`1.8`, not the `f64` widening).
    pub fn jsonStringify(self: Loras, jws: anytype) !void {
        try jws.beginArray();
        for (self.entries) |e| {
            try jws.beginObject();
            try jws.objectField("path");
            try jws.write(e.path);
            try jws.objectField("scale");
            try jws.beginWriteRaw();
            try jws.writer.print("{d}", .{e.scale});
            jws.endWriteRaw();
            try jws.endObject();
        }
        try jws.endArray();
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
        /// A registry entry name, a catalogue name (`catalog.zig`), or a
        /// path relative to `<root>/models` unless absolute, in that order
        /// (`paths.modelPath`). Defaults to the catalogue's chat default.
        model: []const u8 = catalog.defaultFor(.generation).name,
        backend: Backend = if (inference.metal.enabled) .metal else .cpu,
        /// 64K, the supported ceiling: the agent's long tasks were tuned in
        /// this window (docs/benchmarks/record/benchmarks.md, 2026-11-20).
        ctx_size: usize = 65536,
        /// Attention cache precision on the GPU; the CPU reference keeps
        /// F32 unless `--kv` asks a runtime that can round to (Inkling 2).
        kv_precision: KvPrecision = .f16,
        /// Opt-in paged KV cache for Qwen4 (`off` by default: zero overhead
        /// and exact existing contiguous KV path).
        kv_paging: KvPaging = .{},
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
        theme: ThemeName = themes.default_name,
        /// The project instructions file the agent's prompt carries: `auto`
        /// (AGENTS.md, then CLAUDE.md, whichever the workspace has), `off`,
        /// or a workspace-relative path (`agent/system_prompt.zig`).
        instructions: []const u8 = "auto",
        /// Where the agent discovers skills: `auto` (`.agents/skills` in the
        /// workspace then `~/.agents/skills`), `global`, `project`, `off`, or
        /// a directory path (`agent/skills.zig`).
        skills: []const u8 = "auto",
        /// Skill names excluded from discovery, for shared global skill
        /// directories that also hold skills for other agents.
        skills_ignore: SkillNames = .none,
        /// The most reasoning tokens one agent step spends at `low` effort
        /// before the engine closes the reasoning itself; 0 for no cap. The
        /// other efforts are uncapped.
        thinking_budget: usize = default_thinking_budget,
        /// Model steps one turn may take before it stops (and, interactive,
        /// offers to continue), 1..`max_steps`, for every model and `--print`
        /// alike.
        max_steps: usize = default_max_steps,
        /// Wall-clock deadline in seconds for one `bash` command,
        /// 1..`max_bash_timeout`. Models may pass a shorter `timeout`, never a
        /// longer one.
        bash_timeout: usize = default_bash_timeout,
        /// OS-enforced Safe Auto `bash` sandbox (`auto` default, `off` opt-out).
        sandbox: Sandbox = .auto,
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
        /// timeout`; one long generation can hold it for minutes.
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

/// `agent.thinking_budget`'s default, measured on Gemma 4: 1,024
/// cut its longer steps and failed tasks on it, 4,096 cut no more and
/// cost compaction (docs/benchmarks/record/agent.md § The thinking budget).
pub const default_thinking_budget: usize = 2048;

/// `agent.max_steps`' default, and the host ceiling any setting, flag, or
/// `/steps` is held to.
pub const default_max_steps: usize = 64;
pub const max_steps: usize = 128;

/// `agent.bash_timeout`'s default and host ceiling (seconds).
pub const default_bash_timeout: usize = 300;
pub const max_bash_timeout: usize = 900;

/// One registry entry: what it overrides for one model and, outside the
/// catalogue, where the model lives. `path` (relative to `<root>/models`
/// unless absolute) or `repo` + `file` (the layout `model pull` writes,
/// `<root>/models/<repo>/<file>`) locate it; `revision` pins the commit
/// `model pull <name>` fetches; `mmproj` and `draft` name companion files
/// relative to `companionDir` (or absolute). An entry under a catalogue name
/// may locate nothing: it is overrides on the catalogue's model. Every other
/// key is `null` by default, meaning "the layers below decide".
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
    /// Per-model paged KV overrides; `null` fields inherit `engine.kv_paging.*`.
    kv_paging: KvPagingOverrides = .{},
    /// The LoRA adapters the model opens with (`Loras`); a `--lora` flag
    /// replaces the whole list.
    loras: ?Loras = null,
    generation: Generation = .{},
    agent: Agent = .{},

    pub const KvPagingOverrides = struct {
        mode: ?KvPaging.Mode = null,
        cache_mb: ?usize = null,
        read_target: ?usize = null,
        index_overlay: ?[]const u8 = null,
        layer_grouped_prefill: ?bool = null,
    };

    pub const Generation = struct {
        max_tokens: ?usize = null,
        think: ?Effort = null,
        speculative: ?bool = null,
        /// The index artifact's draft variant (`dspark`) to run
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

    /// The directory `mmproj` and `draft` are relative to, given the path of
    /// the entry's main file: the repository's for `repo` + `file` (Hub names,
    /// as `model pull` stores and records them), else the file's own.
    pub fn companionDir(self: *const ModelEntry, main_path: []const u8) ?[]const u8 {
        return directoryAbove(main_path, if (self.path == null) self.file else null);
    }

    /// Whether the entry names its own file; false for overrides on a
    /// catalogue model.
    pub fn locates(self: *const ModelEntry) bool {
        return self.path != null or (self.repo != null and self.file != null);
    }
};

/// `main_path` without its trailing `file` (which may hold directories), or
/// the file's own directory when `file` is null or not its end.
fn directoryAbove(main_path: []const u8, file: ?[]const u8) ?[]const u8 {
    if (file) |f| if (main_path.len > f.len + 1 and std.mem.endsWith(u8, main_path, f) and main_path[main_path.len - f.len - 1] == '/')
        return main_path[0 .. main_path.len - f.len - 1];
    return std.fs.path.dirname(main_path);
}

pub const NamedModel = struct { name: []const u8, entry: ModelEntry };

/// The registry: an object keyed by entry name in the file, a slice here
/// (a handful of entries; the file's order is kept for `show`). Names never
/// contain `/` or end in `.gguf`, so a path is never taken for one.
pub const Models = struct {
    entries: []const NamedModel = &.{},

    /// The entry under `name`, locating a file or not.
    pub fn find(self: Models, name: []const u8) ?*const ModelEntry {
        for (self.entries) |*named| if (std.mem.eql(u8, named.name, name)) return &named.entry;
        return null;
    }

    /// The entry under `name` that locates its own file; null for none and
    /// for overrides on a catalogue model, whose file is the catalogue's.
    pub fn locator(self: Models, name: []const u8) ?*const ModelEntry {
        const entry = self.find(name) orelse return null;
        return if (entry.locates()) entry else null;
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

/// Which layer produced a value, lowest first: the built-in default, the
/// model's sampling profile, the catalogue's measured defaults for the
/// model, the file's global sections, the model's `models.<name>` entry, a
/// command-line flag. A key the file states loads as `file`.
pub const Source = enum { default, profile, catalogue, file, model, flag };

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
pub fn leafIndex(comptime T: type, comptime path: []const u8) usize {
    // The walk over every field's name comparison grows with the key count;
    // the default 1,000-branch quota ran out at the fourteenth key.
    @setEvalBranchQuota(8000);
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
    if (root.get("schema_version")) |version| switch (version) {
        .integer => |n| if (n != schema_version) {
            diag.set("{s}: schema_version {d} is not supported by this build (it reads {d}); a newer nuclis wrote it", .{ path, n, schema_version });
            return error.UnsupportedConfigVersion;
        },
        else => {
            diag.set("{s}: schema_version must be the integer {d}", .{ path, schema_version });
            return error.UnsupportedConfigVersion;
        },
    };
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
        var entry: ModelEntry = .{};
        try applySection(ModelEntry, &entry, object, prefix, null, null, arena, diag);
        entries[index] = .{ .name = try arena.dupe(u8, name), .entry = entry };
    }
    return .{ .entries = entries };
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

fn validateBounds(value: usize, path: []const u8, min: usize, max: usize, diag: *Diagnostic) !void {
    if (value < min or value > max) {
        diag.set("{s} must be {d}..{d} (found {d})", .{ path, min, max, value });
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
/// sections and every registry entry. An entry outside the catalogue must
/// locate its model one way (`path`, or `repo` and `file`); one under a
/// catalogue name may only restate the catalogue's location.
fn validate(cfg: *const Config, diag: *Diagnostic) !void {
    try validateRange(cfg.engine.ctx_size, "engine.ctx_size", max_context, diag);
    try validateBounds(cfg.engine.kv_paging.cache_mb, "engine.kv_paging.cache_mb", KvPaging.min_cache_mb, KvPaging.max_cache_mb, diag);
    try validateBounds(cfg.engine.kv_paging.read_target, "engine.kv_paging.read_target", KvPaging.min_read_target, KvPaging.max_read_target, diag);
    try validateRange(cfg.generation.max_tokens, "generation.max_tokens", max_output_tokens, diag);
    try validateRange(cfg.generation.draft_length, "generation.draft_length", max_draft_length, diag);
    if (cfg.generation.draft_max_depth) |n| try validateDepth(n, "generation.draft_max_depth", diag);
    if (cfg.generation.image_max_tokens.count()) |n| try validateRange(n, "generation.image_max_tokens", max_image_tokens, diag);
    try validateBudget(cfg.agent.thinking_budget, "agent.thinking_budget", diag);
    if (cfg.agent.max_steps == 0 or cfg.agent.max_steps > max_steps) {
        diag.set("agent.max_steps must be 1..{d} (found {d})", .{ max_steps, cfg.agent.max_steps });
        return error.InvalidConfigValue;
    }
    if (cfg.agent.bash_timeout == 0 or cfg.agent.bash_timeout > max_bash_timeout) {
        diag.set("agent.bash_timeout must be 1..{d} (found {d})", .{ max_bash_timeout, cfg.agent.bash_timeout });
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
        // An entry under a catalogue name is that model's overrides
        // (`paths.modelPath` tries the registry first), so a location it
        // states may only be the catalogue's; another file wants another name.
        if (catalog.find(named.name)) |c| {
            const repo_differs = if (e.repo) |repo| !std.mem.eql(u8, repo, c.repo) else false;
            const file_differs = if (e.file) |file| !std.mem.eql(u8, file, c.main().path) else false;
            if (e.path != null or repo_differs or file_differs) {
                diag.set("{s}: {s} is a catalogue name pinned to {s}/{s}; an entry under it may not locate another file (choose another name)", .{ prefix, named.name, c.repo, c.main().path });
                return error.InvalidConfigValue;
            }
            if (e.kind) |kind| if (kind != c.kind) {
                diag.set("{s}.kind: {s} is a {s} model of the catalogue", .{ prefix, named.name, @tagName(c.kind) });
                return error.InvalidConfigValue;
            };
            // Overrides alone run with the catalogue's own files: the
            // consumers find companions through an entry that locates.
            if (!e.locates() and (e.revision != null or e.mmproj != null or e.draft != null)) {
                diag.set("{s}: revision, mmproj, and draft need repo and file; without them the catalogue's own files apply", .{prefix});
                return error.InvalidConfigValue;
            }
        } else if (!e.locates()) {
            diag.set("{s}: needs path, or repo and file", .{prefix});
            return error.InvalidConfigValue;
        }
        if (e.repo) |repo| if (std.mem.count(u8, repo, "/") != 1 or repo[0] == '/' or repo[repo.len - 1] == '/') {
            diag.set("{s}.repo must be owner/repo (found {s})", .{ prefix, repo });
            return error.InvalidConfigValue;
        };
        var key_buffer: [max_path_bytes]u8 = undefined;
        if (e.ctx_size) |n| try validateRange(n, std.fmt.bufPrint(&key_buffer, "{s}.ctx_size", .{prefix}) catch unreachable, max_context, diag);
        if (e.kv_paging.cache_mb) |n| try validateBounds(n, std.fmt.bufPrint(&key_buffer, "{s}.kv_paging.cache_mb", .{prefix}) catch unreachable, KvPaging.min_cache_mb, KvPaging.max_cache_mb, diag);
        if (e.kv_paging.read_target) |n| try validateBounds(n, std.fmt.bufPrint(&key_buffer, "{s}.kv_paging.read_target", .{prefix}) catch unreachable, KvPaging.min_read_target, KvPaging.max_read_target, diag);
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
    kv_paging: ?KvPaging.Mode = null,
    kv_cache_mb: ?usize = null,
    kv_read_target: ?usize = null,
    kv_index_overlay: ?[]const u8 = null,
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
    /// The registry entry `model` names when it locates its own file (its
    /// companions, repository, and revision are then the entry's). Overrides
    /// on a catalogue model are applied above but leave this null: that
    /// model's files are the catalogue's.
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
    kv_paging: KvPaging = .{},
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
    /// The model entry's adapters (`models.<name>.loras`), unresolved; a
    /// `--lora` flag replaces them (`cli/lora.zig`).
    loras: []const LoraEntry = &.{},
    /// Overrides over the reasoning mode's profile (`generate`, the agent);
    /// for `bench`, the flags alone over neutral greedy options.
    sampling: Overrides,
    fold_thinking: bool,
    /// The agent's palette; the other commands ignore it.
    theme: ThemeName,
    /// `agent.instructions`: the instructions file setting, a workspace
    /// matter with no per-model override.
    instructions: []const u8,
    /// `agent.skills`: where skills are discovered (`auto`, `global`,
    /// `project`, `off`, or a directory path).
    skills: []const u8,
    /// `agent.skills_ignore`: skill names excluded from discovery.
    skills_ignore: []const []const u8,
    /// `agent.thinking_budget`; `thinkingBudget` applies it to an effort.
    thinking_budget: usize,
    /// `agent.max_steps` or `--max-steps`: a turn's step budget.
    max_steps: usize,
    /// `agent.bash_timeout`: host ceiling in seconds for one `bash` command.
    bash_timeout: usize,
    /// `agent.sandbox`: Safe Auto bash sandbox (`auto` or `off`).
    sandbox: Sandbox,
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

    /// The drafter to attach, as `draftPath` resolves it: the asked variant's index file, else the entry's `draft`,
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

    /// `draftFile` as a path, given the model file's. Null when there is no
    /// draft file; caller owns the result.
    pub fn draftPath(self: *const Resolved, alloc: Allocator, model_path: []const u8) !?[]u8 {
        return try self.companionPath(alloc, model_path, try self.draftFile() orelse return null);
    }

    /// The projector for image and audio input, as a path: the registry
    /// entry's `mmproj`, else the index artifact's. Null when neither names
    /// one; the file itself may not be pulled. Caller owns the result.
    pub fn projectorPath(self: *const Resolved, alloc: Allocator, model_path: []const u8) !?[]u8 {
        const file = if (self.entry) |e| e.mmproj else if (self.indexed(model_path)) |a| if (a.companion(.mmproj)) |c| c.path else null else null;
        return try self.companionPath(alloc, model_path, file orelse return null);
    }

    fn companionPath(self: *const Resolved, alloc: Allocator, model_path: []const u8, file: []const u8) ![]u8 {
        if (std.fs.path.isAbsolute(file)) return alloc.dupe(u8, file);
        const dir = if (self.entry) |e| e.companionDir(model_path) else directoryAbove(model_path, if (self.indexed(model_path)) |a| a.main().path else null);
        return std.fs.path.join(alloc, &.{ dir orelse return error.MissingModelDirectory, file });
    }

    /// The index artifact a model without an entry is, by name or by path.
    fn indexed(self: *const Resolved, model_path: []const u8) ?*const catalog.Artifact {
        return catalog.find(self.model) orelse catalog.ofPath(model_path);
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
/// entry or a bare path. The pin is forced at open, so a catalogue file
/// whose own template is not pinned still renders; a file whose digest is
/// pinned detects the same profile anyway, so nothing is reported forced.
fn pinnedProfile(model: []const u8) ?Profile {
    return if (catalog.find(model)) |entry| entry.defaults.profile else null;
}

/// The index artifact `name` is, or the one whose main file the registry
/// entry locates; an entry that locates nothing is overrides on `name`.
pub fn artifactOf(name: []const u8, entry: ?*const ModelEntry) ?*const catalog.Artifact {
    if (entry) |e| if (e.locates()) {
        const repo = e.repo orelse return null;
        const m = catalog.findFile(repo, e.file orelse return null) orelse return null;
        return if (m.file.role == .main) m.artifact else null;
    };
    return catalog.find(name);
}

/// The index draft file a registry entry's `draft` path names, if any.
fn draftFileOf(e: ModelEntry, artifact: ?*const catalog.Artifact) ?*const catalog.File {
    const repo = e.repo orelse if (artifact) |a| a.repo else return null;
    const m = catalog.findFile(repo, e.draft orelse return null) orelse return null;
    return if (m.file.role == .draft) m.file else null;
}

/// One resolved value and the layer that produced it.
fn Layered(comptime T: type) type {
    return struct { value: T, source: Source };
}

/// The highest layer that states a value, else the built-in `default`.
fn layer(comptime T: type, flag: ?T, model: ?T, file: ?T, catalogue: ?T, default: T) Layered(T) {
    if (flag) |v| return .{ .value = v, .source = .flag };
    if (model) |v| return .{ .value = v, .source = .model };
    if (file) |v| return .{ .value = v, .source = .file };
    if (catalogue) |v| return .{ .value = v, .source = .catalogue };
    return .{ .value = default, .source = .default };
}

/// The global value at `path` when the file states it, else null.
fn stated(loaded: *const Loaded, comptime path: []const u8, value: anytype) ?@TypeOf(value) {
    return if (loaded.source(path) == .file) value else null;
}

/// Applies defaults < profile < catalogue < file < entry < flags for one
/// command. The entry is the registry's for `model` (`--model`, else
/// `engine.model`); the catalogue layer is the artifact's measured defaults
/// (its drafter's verdict, the agent's effort and reasoning cap). `bench`
/// reads only the `engine` section and the entry's `ctx_size` and
/// `kv_paging.*`: its budget and sampling are command-line only.
pub fn resolve(loaded: *const Loaded, model: ?[]const u8, flags: Flags, command: Command) Resolved {
    const cfg = loaded.config;
    const name = model orelse cfg.engine.model;
    const entry = cfg.models.find(name);
    const e: ModelEntry = if (entry) |p| p.* else .{};
    const bench = command == .bench;
    // The index artifact the name or the entry's file is, and its drafter.
    const artifact = artifactOf(name, entry);
    const defaults: catalog.Defaults = if (artifact) |a| a.defaults else .{};
    const variant = flags.draft orelse e.generation.draft;
    const choice: ?*const catalog.File = if (artifact) |a| if (variant) |v| a.draft(v) else if (e.draft == null) a.draft(null) else null else null;
    // The same, or the main file that holds its own prediction block.
    const source: ?*const catalog.File = choice orelse if (artifact) |a| if (variant == null and e.draft == null) a.drafter(null) else null else null;
    const verdict: ?catalog.Verdict = if (source) |c| c.verdict else null;
    // A variant asked for on the command line brings its own verdict, as a flag.
    const asked: ?catalog.Verdict = if (flags.draft != null) if (choice) |c| c.verdict else null else null;
    // The draft file in use brings its depth cap, found by the entry's
    // draft path when no variant chose it.
    const draft_file: ?*const catalog.File = source orelse draftFileOf(e, artifact);
    const speculative = layer(bool, flags.speculative orelse if (asked) |v| v.speculative else null, e.generation.speculative, stated(loaded, "generation.speculative", cfg.generation.speculative), if (verdict) |v| v.speculative else null, cfg.generation.speculative);
    const draft_length = layer(usize, flags.draft_length orelse if (asked) |v| v.draft_length else null, e.generation.draft_length, stated(loaded, "generation.draft_length", cfg.generation.draft_length), if (verdict) |v| v.draft_length else null, cfg.generation.draft_length);
    // 0 never stops drafting by depth, at every layer.
    const depth = layer(usize, flags.draft_max_depth, e.generation.draft_max_depth, if (loaded.source("generation.draft_max_depth") == .file) cfg.generation.draft_max_depth else null, if (draft_file) |f| if (f.verdict) |v| v.max_depth else null else null, 0);
    const agent_think = layer(Effort, if (command == .agent) flags.think else null, e.agent.think, stated(loaded, "agent.think", cfg.agent.think), defaults.think, cfg.agent.think);
    const thinking_budget = layer(usize, flags.thinking_budget, e.agent.thinking_budget, stated(loaded, "agent.thinking_budget", cfg.agent.thinking_budget), defaults.thinking_budget, cfg.agent.thinking_budget);
    var r: Resolved = .{
        .model = name,
        .entry = if (entry) |p| if (p.locates()) p else null else null,
        .profile = flags.prompt_profile orelse e.profile orelse pinnedProfile(name) orelse catalog.defaultFor(.generation).defaults.profile.?,
        .forced_profile = flags.prompt_profile orelse e.profile orelse pinnedProfile(name),
        .backend = flags.backend orelse cfg.engine.backend,
        .ctx_size = flags.ctx_size orelse e.ctx_size orelse cfg.engine.ctx_size,
        // The configured precision is the GPU cache's; the CPU reference
        // rounds its rows only when the command line asks.
        .kv_precision = flags.kv orelse if ((flags.backend orelse cfg.engine.backend) == .cpu) .f32 else cfg.engine.kv_precision,
        .kv_paging = .{
            .mode = flags.kv_paging orelse e.kv_paging.mode orelse cfg.engine.kv_paging.mode,
            .cache_mb = flags.kv_cache_mb orelse e.kv_paging.cache_mb orelse cfg.engine.kv_paging.cache_mb,
            .read_target = flags.kv_read_target orelse e.kv_paging.read_target orelse cfg.engine.kv_paging.read_target,
            .index_overlay = flags.kv_index_overlay orelse e.kv_paging.index_overlay orelse cfg.engine.kv_paging.index_overlay,
            .layer_grouped_prefill = e.kv_paging.layer_grouped_prefill orelse cfg.engine.kv_paging.layer_grouped_prefill,
        },
        .max_tokens = flags.max_tokens orelse if (bench) bench_max_tokens else e.generation.max_tokens orelse cfg.generation.max_tokens,
        .think = switch (command) {
            .generate => flags.think orelse e.generation.think orelse cfg.generation.think,
            .agent => agent_think.value,
            .bench => flags.think orelse .off,
        },
        .speculative = speculative.value,
        .draft_length = draft_length.value,
        .draft_max_depth = if (depth.value == 0) null else depth.value,
        .draft_stop = if (draft_file) |f| (if (f.verdict) |v| v.stop orelse inference.engine.draft_stop else inference.engine.draft_stop) else inference.engine.draft_stop,
        .draft = variant,
        .draft_choice = choice,
        .image_max_tokens = flags.image_max_tokens orelse e.generation.image_max_tokens orelse cfg.generation.image_max_tokens,
        .loras = if (e.loras) |l| l.entries else &.{},
        .sampling = if (bench) flags.sampling else cfg.generation.sampling.merge(e.generation.sampling).merge(flags.sampling),
        .fold_thinking = e.agent.fold_thinking orelse cfg.agent.fold_thinking,
        .theme = cfg.agent.theme,
        .instructions = cfg.agent.instructions,
        .skills = cfg.agent.skills,
        .skills_ignore = cfg.agent.skills_ignore.names,
        .thinking_budget = thinking_budget.value,
        .max_steps = flags.max_steps orelse cfg.agent.max_steps,
        .bash_timeout = cfg.agent.bash_timeout,
        .sandbox = cfg.agent.sandbox,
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
    if (flags.kv_paging != null) o[comptime leafIndex(Config, "engine.kv_paging.mode")] = .flag else if (e.kv_paging.mode != null) o[comptime leafIndex(Config, "engine.kv_paging.mode")] = .model;
    if (flags.kv_cache_mb != null) o[comptime leafIndex(Config, "engine.kv_paging.cache_mb")] = .flag else if (e.kv_paging.cache_mb != null) o[comptime leafIndex(Config, "engine.kv_paging.cache_mb")] = .model;
    if (flags.kv_read_target != null) o[comptime leafIndex(Config, "engine.kv_paging.read_target")] = .flag else if (e.kv_paging.read_target != null) o[comptime leafIndex(Config, "engine.kv_paging.read_target")] = .model;
    if (flags.kv_index_overlay != null) o[comptime leafIndex(Config, "engine.kv_paging.index_overlay")] = .flag else if (e.kv_paging.index_overlay != null) o[comptime leafIndex(Config, "engine.kv_paging.index_overlay")] = .model;
    if (e.kv_paging.layer_grouped_prefill != null) o[comptime leafIndex(Config, "engine.kv_paging.layer_grouped_prefill")] = .model;
    const budget = comptime leafIndex(Config, "generation.max_tokens");
    if (flags.max_tokens != null) o[budget] = .flag else if (bench) o[budget] = .default else if (e.generation.max_tokens != null) o[budget] = .model;
    // The entry's efforts are not command-specific, the flag is.
    if (e.generation.think != null) o[comptime leafIndex(Config, "generation.think")] = .model;
    if (flags.think != null and command != .agent) o[comptime leafIndex(Config, "generation.think")] = .flag;
    o[comptime leafIndex(Config, "agent.think")] = agent_think.source;
    if (e.agent.fold_thinking != null) o[comptime leafIndex(Config, "agent.fold_thinking")] = .model;
    o[comptime leafIndex(Config, "agent.thinking_budget")] = thinking_budget.source;
    if (flags.max_steps != null) o[comptime leafIndex(Config, "agent.max_steps")] = .flag;
    o[comptime leafIndex(Config, "generation.speculative")] = speculative.source;
    o[comptime leafIndex(Config, "generation.draft_length")] = draft_length.source;
    o[comptime leafIndex(Config, "generation.draft_max_depth")] = depth.source;
    if (e.generation.image_max_tokens != null) o[comptime leafIndex(Config, "generation.image_max_tokens")] = .model;
    if (flags.image_max_tokens != null) o[comptime leafIndex(Config, "generation.image_max_tokens")] = .flag;
    inline for (@typeInfo(Overrides).@"struct".field_names) |field_name| {
        const index = comptime leafIndex(Config, "generation.sampling." ++ field_name);
        if (@field(flags.sampling, field_name) != null) o[index] = .flag else if (bench) o[index] = .default else if (@field(e.generation.sampling, field_name) != null) o[index] = .model else if (@field(cfg.generation.sampling, field_name) == null) o[index] = .profile;
    }
    return r;
}

// ----- writing the file: `config set`, `model pull --register` -----

/// `cfg` as the file's text: `schema_version` first, then in schema order
/// only the global keys `origin` marks `file` (a section only when it holds
/// one), then the registry in name order, each entry with only its non-null
/// keys. Ends in a newline.
pub fn writeSparse(out: *std.Io.Writer, cfg: Config, origin: *const Origin) !void {
    var s: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try s.objectField("schema_version");
    try s.write(schema_version);
    try writeStated(Config, cfg, origin, 0, &s);
    if (cfg.models.entries.len > 0) {
        try s.objectField("models");
        try s.beginObject();
        // Names are unique: each round writes the least one after the last.
        var last: ?[]const u8 = null;
        for (cfg.models.entries) |_| {
            var next: ?*const NamedModel = null;
            for (cfg.models.entries) |*named| {
                if (last) |l| if (!std.mem.lessThan(u8, l, named.name)) continue;
                if (next == null or std.mem.lessThan(u8, named.name, next.?.name)) next = named; // checked: `next == null` is tested first
            }
            const named = next orelse break;
            try s.objectField(named.name);
            try s.beginObject();
            try writeSet(ModelEntry, named.entry, &s);
            try s.endObject();
            last = named.name;
        }
        try s.endObject();
    }
    try s.endObject();
    try out.writeByte('\n');
}

/// Whether `origin` marks a key of `T` (whose first slot is `base`) `file`.
fn anyStated(comptime T: type, origin: *const Origin, comptime base: usize) bool {
    for (origin[base .. base + comptime leafCount(T)]) |source| if (source == .file) return true;
    return false;
}

/// The keys of `T` that `origin` marks `file`, sections nested; the version
/// and the registry are `writeSparse`'s own.
fn writeStated(comptime T: type, value: T, origin: *const Origin, comptime base: usize, s: *std.json.Stringify) !void {
    comptime var offset: usize = 0;
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        const at = base + offset;
        if (comptime Field == Models or (T == Config and std.mem.eql(u8, field_name, "schema_version"))) {
            // Written by `writeSparse`.
        } else if (comptime isSection(Field)) {
            if (anyStated(Field, origin, at)) {
                try s.objectField(field_name);
                try s.beginObject();
                try writeStated(Field, @field(value, field_name), origin, at, s);
                try s.endObject();
            }
        } else if (origin[at] == .file) {
            try s.objectField(field_name);
            try writeLeaf(s, @field(value, field_name));
        }
        offset += comptime leafCount(Field);
    }
}

/// Whether every key of a registry entry's section is null.
fn unset(comptime T: type, value: T) bool {
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        if (comptime isSection(Field)) {
            if (!unset(Field, @field(value, field_name))) return false;
        } else if (@field(value, field_name)) |v| {
            if (!emptyList(v)) return false;
        }
    }
    return true;
}

/// The non-null keys of a registry entry, a section only when it holds one.
fn writeSet(comptime T: type, value: T, s: *std.json.Stringify) !void {
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        const v = @field(value, field_name);
        if (comptime isSection(Field)) {
            if (!unset(Field, v)) {
                try s.objectField(field_name);
                try s.beginObject();
                try writeSet(Field, v, s);
                try s.endObject();
            }
        } else if (v) |set_value| {
            if (!emptyList(set_value)) {
                try s.objectField(field_name);
                try writeLeaf(s, set_value);
            }
        }
    }
}

/// Whether a registry value is a list with nothing in it (`loras: []`),
/// which the sparse file leaves out.
fn emptyList(value: anytype) bool {
    const T = @TypeOf(value);
    if (comptime @typeInfo(T) != .@"union" or !@hasDecl(T, "isEmpty")) return false;
    return value.isEmpty();
}

/// One key's value. A float is written at its own precision (`0.7`, not the
/// `f64` widening of the `f32`), as the number text the loader reads back.
fn writeLeaf(s: *std.json.Stringify, value: anytype) !void {
    switch (@typeInfo(@TypeOf(value))) {
        .optional => if (value) |v| try writeLeaf(s, v) else try s.write(@as(?u8, null)),
        .float => {
            try s.beginWriteRaw();
            try s.writer.print("{d}", .{value});
            s.endWriteRaw();
        },
        else => try s.write(value),
    }
}

/// `cfg` written sparse and read back through the loader every command
/// runs, so the text returned is one `load` accepts. Owned by `gpa`.
fn serialize(gpa: Allocator, cfg: Config, origin: *const Origin, path: []const u8, diag: *Diagnostic) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    try writeSparse(&out.writer, cfg, origin);
    var check = try fromText(gpa, out.written(), path, diag);
    check.deinit();
    return out.toOwnedSlice();
}

/// The file's current text loaded for an edit; no text is an empty file.
fn openText(gpa: Allocator, text: ?[]const u8, path: []const u8, diag: *Diagnostic) !Loaded {
    return if (text) |t| fromText(gpa, t, path, diag) else .{ .arena = .init(gpa) };
}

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
        @setEvalBranchQuota(40_000);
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
/// file yet). The key is a global key (`engine.model`) or one model's
/// (`models.<name>.ctx_size`): an existing entry's, or a catalogue name's,
/// whose entry it creates. The value is JSON when it parses as JSON (`0.7`,
/// `true`, `"quoted"`), else a string. `null` on an optional key clears it,
/// so the file no longer states it, and an entry left with nothing set is
/// removed. `schema_version` and `models` itself are not settings. A value
/// the schema refuses leaves nothing changed: the caller writes `Edit.text`
/// only on success.
pub fn set(gpa: Allocator, current: ?[]const u8, path: []const u8, key: []const u8, value: []const u8, diag: *Diagnostic) !Edit {
    if (std.mem.eql(u8, key, "schema_version")) {
        diag.set("schema_version is the file's format, not a setting", .{});
        return error.UnknownConfigKey;
    }
    var loaded = try openText(gpa, current, path, diag);
    defer loaded.deinit();
    const arena = loaded.arena.allocator();
    const literal: std.json.Value = if (parseConfigShorthand(key, value)) |n|
        .{ .integer = n }
    else
        std.json.parseFromSliceLeaky(std.json.Value, arena, value, .{}) catch .{ .string = try arena.dupe(u8, value) };
    var previous: ?[]u8 = null;
    errdefer if (previous) |p| gpa.free(p);
    if (std.mem.startsWith(u8, key, "models.")) {
        const after = key["models.".len..];
        const dot = std.mem.indexOfScalar(u8, after, '.') orelse {
            diag.set("{s}: a model's key is models.<name>.<key>", .{key});
            return error.UnknownConfigKey;
        };
        const name = after[0..dot];
        const rest = after[dot + 1 ..];
        if (name.len == 0 or !isKey(ModelEntry, rest)) {
            diag.set("unknown key {s}", .{key});
            return error.UnknownConfigKey;
        }
        const entries = loaded.config.models.entries;
        var list: std.ArrayList(NamedModel) = try .initCapacity(arena, entries.len + 1);
        list.appendSliceAssumeCapacity(entries);
        const index = for (list.items, 0..) |named, i| {
            if (std.mem.eql(u8, named.name, name)) break i;
        } else blk: {
            if (catalog.find(name) == null) {
                diag.set("no entry named {s}: a catalogue name takes overrides as it is; another model needs `nuclis model pull <owner/repo> --file <name> --register {s}`", .{ name, name });
                return error.NoSuchEntry;
            }
            list.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .entry = .{} });
            break :blk list.items.len - 1;
        };
        const entry = &list.items[index].entry;
        previous = try previousValue(ModelEntry, gpa, entry.*, rest, null);
        try setKey(ModelEntry, entry, rest, literal, key, null, null, arena, diag);
        if (unset(ModelEntry, entry.*)) _ = list.orderedRemove(index);
        loaded.config.models = .{ .entries = list.items };
    } else {
        if (!isKey(Config, key)) {
            diag.set("unknown key {s}", .{key});
            return error.UnknownConfigKey;
        }
        previous = try previousValue(Config, gpa, loaded.config, key, &loaded.origin);
        try setKey(Config, &loaded.config, key, literal, key, &loaded.origin, 0, arena, diag);
    }
    return .{ .text = try serialize(gpa, loaded.config, &loaded.origin, path, diag), .previous = previous };
}

/// Sets the key at dotted `rest` of `T` from a JSON value, read as the
/// loader reads it; `full` names the key in a refusal. `origin` and `base`
/// are `applySection`'s: the key becomes `file`, or `default` when a null
/// clears it (a registry entry has no slots: `base == null`).
fn setKey(comptime T: type, target: *T, rest: []const u8, value: std.json.Value, full: []const u8, origin: ?*Origin, comptime base: ?usize, arena: Allocator, diag: *Diagnostic) !void {
    const dot = std.mem.indexOfScalar(u8, rest, '.');
    const head = if (dot) |d| rest[0..d] else rest;
    comptime var offset: usize = 0;
    inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |field_name, Field| {
        if (comptime Field == Models) {
            // Not a key: `set` edits entries one key at a time.
        } else if (std.mem.eql(u8, field_name, head)) {
            if (comptime isSection(Field)) {
                if (dot) |d| return setKey(Field, &@field(target, field_name), rest[d + 1 ..], value, full, origin, if (base) |b| b + offset else null, arena, diag);
            } else if (dot == null) {
                @field(target, field_name) = try parseLeaf(Field, value, full, arena, diag);
                if (base) |b| origin.?[b + offset] = if (value == .null) .default else .file;
                return;
            }
        }
        offset += comptime leafCount(Field);
    }
    diag.set("unknown key {s}", .{full});
    return error.UnknownConfigKey;
}

/// The JSON text of the key at dotted `key` of `value` when it is stated:
/// marked `file` in `origin` (a global key) or non-null (an entry's, no
/// `origin`). Owned by `gpa`.
fn previousValue(comptime T: type, gpa: Allocator, value: T, key: []const u8, origin: ?*const Origin) !?[]u8 {
    var finder: struct {
        gpa: Allocator,
        key: []const u8,
        origin: ?*const Origin,
        found: ?[]u8 = null,

        pub fn leaf(self: *@This(), comptime path: []const u8, v: anytype) !void {
            if (!std.mem.eql(u8, path, self.key)) return;
            if (self.origin) |o| {
                if (o[comptime leafIndex(T, path)] != .file) return;
            } else if (comptime @typeInfo(@TypeOf(v)) == .optional) {
                if (v == null) return;
            }
            var out: std.Io.Writer.Allocating = .init(self.gpa);
            errdefer out.deinit();
            var s: std.json.Stringify = .{ .writer = &out.writer };
            try writeLeaf(&s, v);
            self.found = try out.toOwnedSlice();
        }
    } = .{ .gpa = gpa, .key = key, .origin = origin };
    try walk(T, value, "", &finder);
    return finder.found;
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
    var loaded = try openText(gpa, current, path, diag);
    defer loaded.deinit();
    const arena = loaded.arena.allocator();
    const entries = loaded.config.models.entries;
    var list: std.ArrayList(NamedModel) = try .initCapacity(arena, entries.len + 1);
    list.appendSliceAssumeCapacity(entries);
    const index = for (list.items, 0..) |named, i| {
        if (std.mem.eql(u8, named.name, name)) break i;
    } else blk: {
        list.appendAssumeCapacity(.{ .name = try arena.dupe(u8, name), .entry = .{} });
        break :blk list.items.len - 1;
    };
    const entry = &list.items[index].entry;
    if (entry.path != null) {
        diag.set("{s} names a local path; choose another name", .{name});
        return error.RegistryConflict;
    }
    if (entry.repo) |repo| if (!std.mem.eql(u8, repo, reg.repo)) {
        diag.set("{s} already names another repository; choose another name", .{name});
        return error.RegistryConflict;
    };
    if (reg.file) |file| if (entry.file) |f| if (!std.mem.eql(u8, f, file)) {
        diag.set("{s} already names another file of {s}; choose another name", .{ name, reg.repo });
        return error.RegistryConflict;
    };
    entry.repo = try arena.dupe(u8, reg.repo);
    if (reg.file) |file| entry.file = try arena.dupe(u8, file);
    entry.revision = try arena.dupe(u8, reg.revision);
    if (reg.mmproj) |file| entry.mmproj = try arena.dupe(u8, file);
    if (reg.draft) |file| entry.draft = try arena.dupe(u8, file);
    if (reg.profile) |profile| entry.profile = profile;
    if (reg.kind) |kind| entry.kind = kind;
    loaded.config.models = .{ .entries = list.items };
    return serialize(gpa, loaded.config, &loaded.origin, path, diag);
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
pub fn walk(comptime T: type, value: T, comptime prefix: []const u8, visitor: anytype) !void {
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

pub fn formatLeaf(buf: []u8, value: anytype) []const u8 {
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
    engine: struct { model: []const u8, backend: Backend, ctx_size: usize, kv_precision: KvPrecision, kv_paging: KvPaging },
    /// `draft_max_depth` is the resolved cap, 0 when drafting has none.
    generation: struct { max_tokens: usize, think: Effort, speculative: bool, draft_length: usize, draft_max_depth: usize, image_max_tokens: ImageMaxTokens, sampling: inference.sampling.Options },
    agent: struct { think: Effort, fold_thinking: bool, theme: ThemeName, instructions: []const u8, skills: []const u8, skills_ignore: SkillNames, thinking_budget: usize, max_steps: usize, bash_timeout: usize, sandbox: Sandbox, web: bool },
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
            .engine = .{ .model = gen.model, .backend = gen.backend, .ctx_size = gen.ctx_size, .kv_precision = gen.kv_precision, .kv_paging = gen.kv_paging },
            .generation = .{ .max_tokens = gen.max_tokens, .think = gen.think, .speculative = gen.speculative, .draft_length = gen.draft_length, .draft_max_depth = gen.draft_max_depth orelse 0, .image_max_tokens = gen.image_max_tokens, .sampling = gen.samplingOptions() },
            .agent = .{ .think = agent.think, .fold_thinking = agent.fold_thinking, .theme = agent.theme, .instructions = agent.instructions, .skills = agent.skills, .skills_ignore = loaded.config.agent.skills_ignore, .thinking_budget = agent.thinking_budget, .max_steps = agent.max_steps, .bash_timeout = agent.bash_timeout, .sandbox = agent.sandbox, .web = loaded.config.agent.web },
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

test "a missing file, {}, and a bare version are the defaults, and loading never writes" {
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
    for ([_][]const u8{ "{}", "{ \"schema_version\": 1 }" }) |text| {
        var empty = try fromText(alloc, text, "e.json", &diag);
        defer empty.deinit();
        try std.testing.expect(empty.found);
        try std.testing.expectEqualDeep(missing.config, empty.config);
        // The same effective values, from the same layers (the version aside).
        const want = Effective.from(&missing);
        var got = Effective.from(&empty);
        got.origin[0] = want.origin[0];
        try std.testing.expectEqualDeep(want, got);
        for (empty.origin[1..]) |source| try std.testing.expectEqual(.default, source);
    }
    var no_root = try load(alloc, io, tmp.dir, null, &diag);
    defer no_root.deinit();
    try std.testing.expect(!no_root.found);
    try std.testing.expectEqual(@as(usize, 0), no_root.path.len);
}

test "writeSparse writes the version, the stated keys in schema order, and the registry by name" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var none: Loaded = .{ .arena = .init(alloc) };
    defer none.deinit();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try writeSparse(&out.writer, none.config, &none.origin);
    try std.testing.expectEqualStrings("{\n  \"schema_version\": 1\n}\n", out.written());
    // A stated key equal to its default stays: the user said it.
    var loaded = try fromText(alloc,
        \\{ "agent": { "theme": "gruvbox-dark" }, "engine": { "ctx_size": 65536 },
        \\  "generation": { "sampling": { "temperature": 0.7 } },
        \\  "models": { "zeta": { "path": "/z.gguf" }, "inkling-2-mini": { "ctx_size": 16384, "generation": { "sampling": {} } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    out.clearRetainingCapacity();
    try writeSparse(&out.writer, loaded.config, &loaded.origin);
    try std.testing.expectEqualStrings(
        \\{
        \\  "schema_version": 1,
        \\  "engine": {
        \\    "ctx_size": 65536
        \\  },
        \\  "generation": {
        \\    "sampling": {
        \\      "temperature": 0.7
        \\    }
        \\  },
        \\  "agent": {
        \\    "theme": "gruvbox-dark"
        \\  },
        \\  "models": {
        \\    "inkling-2-mini": {
        \\      "ctx_size": 16384
        \\    },
        \\    "zeta": {
        \\      "path": "/z.gguf"
        \\    }
        \\  }
        \\}
        \\
    , out.written());
    var again = try fromText(alloc, out.written(), "t.json", &diag);
    defer again.deinit();
    // The same keys stated, the version (now written) aside.
    try std.testing.expectEqualSlices(Source, loaded.origin[1..], again.origin[1..]);
    try std.testing.expectEqual(loaded.config.generation.sampling.temperature, again.config.generation.sampling.temperature);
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
        \\{ "schema_version": 1, "speech": { "model": "my-voice", "voice": "vivian" },
        \\  "serve": { "pin": ["gemma-4-e4b-qat", "my-voice"] } }
    , "l.json", &diag);
    defer listed.deinit();
    try std.testing.expectEqualStrings("vivian", listed.config.speech.voice);
    try std.testing.expectEqual(.file, listed.source("speech.voice"));
    try std.testing.expectEqualStrings("my-voice", listed.config.speech.model);
    try std.testing.expectEqualStrings("my-voice", listed.config.serve.pin.names[1]);
    var buffer: [64]u8 = undefined;
    try std.testing.expectEqualStrings("gemma-4-e4b-qat,my-voice", listed.config.serve.pin.format(&buffer));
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

test "agent.skills and agent.skills_ignore accept defaults, lists, and comma-separated names" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var defaults = try fromText(alloc, "{}", "c.json", &diag);
    defer defaults.deinit();
    try std.testing.expectEqualStrings("auto", defaults.config.agent.skills);
    try std.testing.expectEqual(@as(usize, 0), defaults.config.agent.skills_ignore.names.len);

    var listed = try fromText(alloc, "{ \"agent\": { \"skills\": \"global\", \"skills_ignore\": [\"yoda\", \"airlock\"] } }", "c.json", &diag);
    defer listed.deinit();
    try std.testing.expectEqualStrings("global", listed.config.agent.skills);
    try std.testing.expectEqual(@as(usize, 2), listed.config.agent.skills_ignore.names.len);
    try std.testing.expectEqualStrings("airlock", listed.config.agent.skills_ignore.names[1]);
    var buffer: [64]u8 = undefined;
    try std.testing.expectEqualStrings("yoda,airlock", listed.config.agent.skills_ignore.format(&buffer));

    var edit = try set(alloc, null, "c.json", "agent.skills_ignore", "yoda, airlock", &diag);
    defer edit.deinit(alloc);
    var reloaded = try fromText(alloc, edit.text, "c.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqual(@as(usize, 2), reloaded.config.agent.skills_ignore.names.len);
    try std.testing.expectEqualStrings("airlock", reloaded.config.agent.skills_ignore.names[1]);

    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, "{ \"agent\": { \"skills_ignore\": [1] } }", "c.json", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "agent.skills_ignore must be a list of skill names") != null);
}

test "a model entry's adapters parse, default to scale 1, resolve, and round-trip sparse" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "engine": { "model": "styled" },
        \\  "models": { "styled": { "path": "/m.gguf", "loras": [ { "path": "style.gguf", "scale": 1.8 }, { "path": "owner/repo/b.gguf" } ] },
        \\              "plain": { "path": "/p.gguf", "loras": [] } } }
    , "l.json", &diag);
    defer loaded.deinit();
    const entries = loaded.config.models.find("styled").?.loras.?.entries;
    try std.testing.expectEqual(@as(usize, 2), entries.len);
    try std.testing.expectEqualStrings("style.gguf", entries[0].path);
    try std.testing.expectEqual(@as(f32, 1.8), entries[0].scale);
    try std.testing.expectEqual(@as(f32, 1.0), entries[1].scale);

    const r = resolve(&loaded, null, .{}, .generate);
    try std.testing.expectEqual(@as(usize, 2), r.loras.len);
    try std.testing.expectEqualStrings("owner/repo/b.gguf", r.loras[1].path);
    try std.testing.expectEqual(@as(usize, 0), resolve(&loaded, "plain", .{}, .generate).loras.len);
    try std.testing.expectEqual(@as(usize, 0), resolve(&loaded, "/elsewhere.gguf", .{}, .generate).loras.len);

    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try writeSparse(&out.writer, loaded.config, &loaded.origin);
    // An empty list is left out; the scale is written at its own precision.
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"scale\": 1.8") != null);
    try std.testing.expect(std.mem.count(u8, out.written(), "\"loras\"") == 1);
    var again = try fromText(alloc, out.written(), "l.json", &diag);
    defer again.deinit();
    const back = again.config.models.find("styled").?.loras.?.entries;
    try std.testing.expectEqual(@as(usize, 2), back.len);
    try std.testing.expectEqualStrings("owner/repo/b.gguf", back[1].path);
    try std.testing.expectEqual(@as(f32, 1.8), back[0].scale);
    try std.testing.expectEqual(@as(f32, 1.0), back[1].scale);
    try std.testing.expect(again.config.models.find("plain").?.loras == null);

    // `config set` takes the string form, and its scale.
    var edit = try set(alloc, null, "c.json", "models.inkling-2-mini.loras", "a.gguf:0.5,b", &diag);
    defer edit.deinit(alloc);
    var reloaded = try fromText(alloc, edit.text, "c.json", &diag);
    defer reloaded.deinit();
    const set_entries = reloaded.config.models.find("inkling-2-mini").?.loras.?.entries;
    try std.testing.expectEqual(@as(usize, 2), set_entries.len);
    try std.testing.expectEqual(@as(f32, 0.5), set_entries[0].scale);
    try std.testing.expectEqualStrings("b", set_entries[1].path);
    // `config keys` lists it among an entry's keys.
    const listed = for (entry_keys) |k| {
        if (std.mem.eql(u8, k.path, "loras")) break true;
    } else false;
    try std.testing.expect(listed);

    const refused = [_][]const u8{
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ { \"path\": \"\" } ] } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ { \"path\": \"a\", \"scale\": \"big\" } ] } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ { \"path\": \"a\", \"scale\": 1e300 } ] } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ { \"path\": \"a\", \"weight\": 1 } ] } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ \"a\" ] } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": 3 } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": \"a:inf\" } } }",
        "{ \"models\": { \"g\": { \"path\": \"/x\", \"loras\": [ {\"path\":\"1\"},{\"path\":\"2\"},{\"path\":\"3\"},{\"path\":\"4\"},{\"path\":\"5\"},{\"path\":\"6\"},{\"path\":\"7\"},{\"path\":\"8\"},{\"path\":\"9\"} ] } } }",
    };
    for (refused) |text| {
        try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, text, "r.json", &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "models.g.loras must be") != null);
    }
}

test "a --lora value splits at the last colon after the last slash" {
    const Case = struct { text: []const u8, path: []const u8, scale: f32 };
    const cases = [_]Case{
        .{ .text = "style.gguf", .path = "style.gguf", .scale = 1 },
        .{ .text = "style.gguf:1.8", .path = "style.gguf", .scale = 1.8 },
        .{ .text = "./a/b.gguf:-0.5", .path = "./a/b.gguf", .scale = -0.5 },
        .{ .text = "https://hf.co/o/r/blob/main/a.gguf", .path = "https://hf.co/o/r/blob/main/a.gguf", .scale = 1 },
        .{ .text = "https://hf.co/o/r/blob/main/a.gguf:2", .path = "https://hf.co/o/r/blob/main/a.gguf", .scale = 2 },
        .{ .text = "dir:x/a.gguf", .path = "dir:x/a.gguf", .scale = 1 },
    };
    for (cases) |case| {
        const got = splitLoraScale(case.text).?;
        try std.testing.expectEqualStrings(case.path, got.path);
        try std.testing.expectEqual(case.scale, got.scale);
    }
    for ([_][]const u8{ "", ":1", "a.gguf:", "a.gguf:big", "a.gguf:nan", "a.gguf:inf" }) |text| try std.testing.expect(splitLoraScale(text) == null);
}

test "registry entries parse by name with their overrides and companions" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1,
        \\  "models": {
        \\    "gemma": { "repo": "unsloth/gemma-4-E4B-it-GGUF", "file": "gemma-4-E4B-it-UD-Q4_K_XL.gguf",
        \\               "revision": "fc034cfff751157913579611efad8462ac1be606", "mmproj": "mmproj-F16.gguf",
        \\               "ctx_size": 4096, "generation": { "think": "off", "sampling": { "top_k": 64 } },
        \\               "agent": { "fold_thinking": false } },
        \\    "local": { "path": "/scratch/x.gguf", "profile": "gemma4" } } }
    , "t.json", &diag);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 2), loaded.config.models.entries.len);
    const gemma = loaded.config.models.find("gemma").?;
    try std.testing.expectEqualStrings("unsloth/gemma-4-E4B-it-GGUF", gemma.repo.?);
    try std.testing.expectEqualStrings("gemma-4-E4B-it-UD-Q4_K_XL.gguf", gemma.file.?);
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
    const flagged = resolve(&loaded, "local", .{ .prompt_profile = .qwen4 }, .agent);
    try std.testing.expectEqual(.qwen4, flagged.forced_profile.?);
    try std.testing.expectEqual(.qwen4, flagged.profile);
    try std.testing.expect(resolve(&loaded, "gemma", .{}, .generate).forced_profile == null);
    try std.testing.expect(loaded.config.models.find("qwen4-35b-a3b") == null);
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
        .{ .text = "{ \"schema_version\": 1, \"engine\": { \"kv_precision\": \"f64\" } }", .err = error.InvalidConfigValue, .needle = "engine.kv_precision must be one of f32|f16|q8_0|fp8_e4m3" },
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
        // 0.x spellings are unknown keys like any other.
        .{ .text = "{ \"models\": { \"g\": { \"path\": \"x\", \"mtp\": \"d.gguf\" } } }", .err = error.UnknownConfigKey, .needle = "unknown key models.g.mtp" },
        // A catalogue name takes overrides; it may not move or retype the model.
        .{ .text = "{ \"models\": { \"inkling-2-mini\": { \"repo\": \"a/b\" } } }", .err = error.InvalidConfigValue, .needle = "models.inkling-2-mini: inkling-2-mini is a catalogue name" },
        .{ .text = "{ \"models\": { \"inkling-2-mini\": { \"file\": \"f.gguf\" } } }", .err = error.InvalidConfigValue, .needle = "may not locate another file" },
        .{ .text = "{ \"models\": { \"inkling-2-mini\": { \"kind\": \"embedding\" } } }", .err = error.InvalidConfigValue, .needle = "models.inkling-2-mini.kind: inkling-2-mini is a generation model" },
        .{ .text = "{ \"models\": { \"inkling-2-mini\": { \"mmproj\": \"m.gguf\" } } }", .err = error.InvalidConfigValue, .needle = "revision, mmproj, and draft need repo and file" },
        .{ .text = "{ \"models\": { \"inkling-2-mini\": { \"ctx_size\": 0 } } }", .err = error.InvalidConfigValue, .needle = "models.inkling-2-mini.ctx_size must be 1.." },
        .{ .text = "{ \"schema_version\": 2 }", .err = error.UnsupportedConfigVersion, .needle = "schema_version 2 is not supported by this build (it reads 1); a newer nuclis wrote it" },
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
        // No refusal sends the user to a retired command.
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "config init") == null);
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
    try std.testing.expectEqualStrings("qwen4-35b-a3b", gen.model);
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
    try std.testing.expectEqual(inference.sampling.Options{ .temperature = 0.5, .top_k = 10, .top_p = 0.95 }, gen.samplingOptions());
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
    try std.testing.expectEqual(.qwen4, plain.profile);
    try std.testing.expectEqual(inference.profiles.Profile.qwen4.samplingDefaults(plain.think), plain.samplingOptions());
    // A model nothing names a profile for samples as the default model does.
    const unknown = resolve(&none, "/abs/m.gguf", .{}, .generate);
    try std.testing.expectEqual(.qwen4, unknown.profile);
    try std.testing.expect(unknown.forced_profile == null);
    // The default model names no agent effort, so the built-in one applies;
    // a model that measured one has the catalogue's.
    const agent_plain = resolve(&none, null, .{}, .agent);
    try std.testing.expectEqual((Config.Agent{}).think, agent_plain.think);
    try std.testing.expectEqual(.default, agent_plain.source("agent.think"));
    const agent_inkling = resolve(&none, "inkling-2-mini", .{}, .agent);
    try std.testing.expectEqual(catalog.find("inkling-2-mini").?.defaults.think.?, agent_inkling.think);
    try std.testing.expectEqual(.catalogue, agent_inkling.source("agent.think"));
    try std.testing.expectEqual(.low, resolve(&none, "/abs/m.gguf", .{}, .agent).think);
    try std.testing.expectEqual(.default, resolve(&none, "/abs/m.gguf", .{}, .agent).source("agent.think"));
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
        \\  "models": { "gemma": { "repo": "unsloth/gemma-4-E4B-it-GGUF", "file": "g.gguf", "ctx_size": 4096,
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
    const other = resolve(&loaded, "qwen4-35b-a3b", .{}, .generate);
    try std.testing.expect(other.entry == null);
    try std.testing.expectEqual(@as(usize, 8192), other.ctx_size);
    try std.testing.expectEqual(.file, other.source("engine.ctx_size"));
    try std.testing.expectEqual(@as(usize, 64), other.max_tokens);
    try std.testing.expectEqual(.off, other.think);
    try std.testing.expectEqual(Overrides{ .temperature = 0.5, .top_k = 40 }, other.sampling);
    try std.testing.expect(other.fold_thinking);
    try std.testing.expectEqual(.xhigh, resolve(&loaded, "qwen4-35b-a3b", .{}, .agent).think);
    // bench takes the entry's context, nothing else from it.
    const bench = resolve(&loaded, null, .{}, .bench);
    try std.testing.expectEqual(@as(usize, 4096), bench.ctx_size);
    try std.testing.expectEqual(@as(usize, bench_max_tokens), bench.max_tokens);
    try std.testing.expectEqual(Overrides{}, bench.sampling);
    try std.testing.expectEqual(.off, bench.think);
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
    const other = resolve(&loaded, "qwen4-35b-a3b", .{}, .generate);
    try std.testing.expectEqual(ImageMaxTokens.auto, other.image_max_tokens);
    try std.testing.expectEqual(.default, other.source("generation.image_max_tokens"));
    // A global count in the file, and `config set` of the word and a count.
    var counted = try fromText(alloc, "{ \"schema_version\": 1, \"generation\": { \"image_max_tokens\": 512 } }", "t.json", &diag);
    defer counted.deinit();
    try std.testing.expectEqual(ImageMaxTokens{ .tokens = 512 }, resolve(&counted, null, .{}, .generate).image_max_tokens);
    var edit = try set(alloc, null, "t.json", "generation.image_max_tokens", "auto", &diag);
    defer edit.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, edit.text, "\"image_max_tokens\": \"auto\"") != null);
    try std.testing.expect(edit.previous == null);
    const with_entry =
        \\{ "generation": { "image_max_tokens": "auto" }, "models": { "glimmer": { "path": "/g.gguf" } } }
    ;
    var edit2 = try set(alloc, with_entry, "t.json", "models.glimmer.generation.image_max_tokens", "768", &diag);
    defer edit2.deinit(alloc);
    var reloaded = try fromText(alloc, edit2.text, "t.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqual(ImageMaxTokens{ .tokens = 768 }, resolve(&reloaded, "glimmer", .{}, .generate).image_max_tokens);
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, edit.text, "t.json", "generation.image_max_tokens", "0", &diag));
}

test "set writes only what was set, validates it, and reports the previous value" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    // No file yet: the result holds the version and the one key.
    var first = try set(alloc, null, "t.json", "engine.model", "gemma-4-e4b-qat", &diag);
    defer first.deinit(alloc);
    try std.testing.expect(first.previous == null);
    try std.testing.expectEqualStrings("{\n  \"schema_version\": 1,\n  \"engine\": {\n    \"model\": \"gemma-4-e4b-qat\"\n  }\n}\n", first.text);
    // A value is JSON when it parses as JSON, a string otherwise; the keys
    // the file stated stay, whatever their value.
    const text =
        \\{ "engine": { "ctx_size": 65536 },
        \\  "models": { "local": { "path": "/scratch/x.gguf" } } }
    ;
    var num = try set(alloc, text, "t.json", "generation.sampling.temperature", "0.7", &diag);
    defer num.deinit(alloc);
    try std.testing.expect(num.previous == null);
    try std.testing.expect(std.mem.indexOf(u8, num.text, "\"temperature\": 0.7\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, num.text, "\"ctx_size\": 65536") != null);
    try std.testing.expect(std.mem.indexOf(u8, num.text, "\"local\": {\n      \"path\": \"/scratch/x.gguf\"\n    }") != null);
    var top_k = try set(alloc, num.text, "t.json", "generation.sampling.top_k", "40", &diag);
    defer top_k.deinit(alloc);
    var reloaded = try fromText(alloc, top_k.text, "t.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqual(@as(?usize, 40), reloaded.config.generation.sampling.top_k);
    try std.testing.expectEqual(.file, reloaded.source("generation.sampling.top_k"));
    // null clears an override: the key, and its emptied sections, leave the file.
    var cleared = try set(alloc, num.text, "t.json", "generation.sampling.temperature", "null", &diag);
    defer cleared.deinit(alloc);
    try std.testing.expectEqualStrings("0.7", cleared.previous.?);
    try std.testing.expect(std.mem.indexOf(u8, cleared.text, "temperature") == null);
    try std.testing.expect(std.mem.indexOf(u8, cleared.text, "generation") == null);
    var depth = try set(alloc, null, "t.json", "generation.draft_max_depth", "null", &diag);
    defer depth.deinit(alloc);
    try std.testing.expectEqualStrings("{\n  \"schema_version\": 1\n}\n", depth.text);
    var entry = try set(alloc, text, "t.json", "models.local.profile", "gemma4", &diag);
    defer entry.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, entry.text, "\"profile\": \"gemma4\"") != null);
    var think = try set(alloc, text, "t.json", "models.local.agent.think", "medium", &diag);
    defer think.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, think.text, "\"think\": \"medium\"") != null);
    try std.testing.expect(think.previous == null);
    // Shorthand values (`32k`..`512k`, `4g`, `256m`) write canonical JSON integers.
    var ctx_short = try set(alloc, null, "t.json", "engine.ctx_size", "256k", &diag);
    defer ctx_short.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, ctx_short.text, "\"ctx_size\": 262144") != null);
    var entry_short = try set(alloc, ctx_short.text, "t.json", "models.inkling-2-mini.ctx_size", "512k", &diag);
    defer entry_short.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, entry_short.text, "\"ctx_size\": 524288") != null);
    var cache_short = try set(alloc, entry_short.text, "t.json", "cache.memory_bytes", "4g", &diag);
    defer cache_short.deinit(alloc);
    try std.testing.expect(std.mem.indexOf(u8, cache_short.text, "\"memory_bytes\": 4294967296") != null);
    var cleared_model_ctx = try set(alloc, cache_short.text, "t.json", "models.inkling-2-mini.ctx_size", "null", &diag);
    defer cleared_model_ctx.deinit(alloc);
    try std.testing.expectEqualStrings("524288", cleared_model_ctx.previous.?);

    // A catalogue name's overrides need no entry first; clearing the last
    // one removes the entry.
    var catalogue = try set(alloc, null, "t.json", "models.qwen4-35b-a3b.ctx_size", "16384", &diag);
    defer catalogue.deinit(alloc);
    try std.testing.expectEqualStrings("{\n  \"schema_version\": 1,\n  \"models\": {\n    \"qwen4-35b-a3b\": {\n      \"ctx_size\": 16384\n    }\n  }\n}\n", catalogue.text);
    var overridden = try fromText(alloc, catalogue.text, "t.json", &diag);
    defer overridden.deinit();
    try std.testing.expectEqual(@as(usize, 16384), resolve(&overridden, null, .{}, .generate).ctx_size);
    var removed = try set(alloc, catalogue.text, "t.json", "models.qwen4-35b-a3b.ctx_size", "null", &diag);
    defer removed.deinit(alloc);
    try std.testing.expectEqualStrings("16384", removed.previous.?);
    try std.testing.expectEqualStrings("{\n  \"schema_version\": 1\n}\n", removed.text);
    // Refusals name the key; a rejected value produces no text at all.
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "engine.speed", "1", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "engine", "1", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "schema_version", "2", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models", "{}", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models.local", "{}", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models.local.speed", "1", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models.local.mtp", "d.gguf", &diag));
    try std.testing.expectError(error.UnknownConfigKey, set(alloc, text, "t.json", "models.local.generation", "1", &diag));
    try std.testing.expectError(error.NoSuchEntry, set(alloc, text, "t.json", "models.other.profile", "gemma4", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--register other") != null);
    try std.testing.expectError(error.InvalidConfigValue, set(alloc, null, "t.json", "models.inkling-2-mini.mmproj", "m.gguf", &diag));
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
    const inkling = catalog.find("inkling-2-mini").?;
    try std.testing.expectError(error.RegistryConflict, register(alloc, text, "t.json", "inkling-2-mini", .{ .repo = "a/b", .revision = inkling.revision, .file = "f.gguf" }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "catalogue name") != null);
    const own = try register(alloc, text, "t.json", "inkling-2-mini", .{ .repo = inkling.repo, .revision = inkling.revision, .file = inkling.main().path, .draft = "dspark-Inkling-2-Mini-Q8_0.gguf" }, &diag);
    defer alloc.free(own);
    try std.testing.expect(std.mem.indexOf(u8, own, "\"inkling-2-mini\": {") != null);
    try std.testing.expect(std.mem.indexOf(u8, own, "\"draft\": \"dspark-Inkling-2-Mini-Q8_0.gguf\"") != null);
}

test "an entry named as a catalogue entry may not locate another file" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "models": { "inkling-2-mini": { "repo": "a/b", "file": "f.gguf" } } }
    , "t.json", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "models.inkling-2-mini: inkling-2-mini is a catalogue name") != null);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "models": { "inkling-2-mini": { "path": "/x.gguf" } } }
    , "t.json", &diag));
    // The catalogue's own location restated is fine, and so are overrides alone.
    var ok = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "inkling-2-mini": { "repo": "unsloth/Inkling-2-Mini-GGUF", "file": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "ctx_size": 4096 } } }
    , "t.json", &diag);
    ok.deinit();
    var sparse = try fromText(alloc,
        \\{ "models": { "inkling-2-mini": { "ctx_size": 16384, "generation": { "draft": "dspark" } } } }
    , "t.json", &diag);
    defer sparse.deinit();
    try std.testing.expect(sparse.config.models.find("inkling-2-mini") != null);
    try std.testing.expect(sparse.config.models.locator("inkling-2-mini") == null);
    // The overrides apply; the model's files stay the catalogue's.
    const r = resolve(&sparse, "inkling-2-mini", .{}, .generate);
    try std.testing.expect(r.entry == null);
    try std.testing.expectEqual(@as(usize, 16384), r.ctx_size);
    try std.testing.expectEqual(.model, r.source("engine.ctx_size"));
    try std.testing.expectEqual(.inkling2, r.forced_profile.?);
    try std.testing.expectEqualStrings("dspark-Inkling-2-Mini-Q8_0.gguf", (try r.draftFile()).?);
    try std.testing.expectEqual(.catalogue, Effective.from(&sparse).model_kind);
}

test "precedence: the catalogue's measured defaults sit between the profile and the file" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const default = catalog.defaultFor(.generation);
    const verdict = default.verdict();
    // No file: the default model's verdict, named as the catalogue's; it
    // measured no agent effort, so the built-in ones stand.
    var none: Loaded = .{ .arena = .init(alloc) };
    defer none.deinit();
    const view = Effective.from(&none);
    try std.testing.expectEqual(verdict.speculative, view.generation.speculative);
    try std.testing.expectEqual(verdict.draft_length, view.generation.draft_length);
    try std.testing.expect(default.defaults.think == null and default.defaults.thinking_budget == null);
    inline for (.{ "generation.speculative", "generation.draft_length" }) |key| {
        try std.testing.expectEqual(Source.catalogue, view.origin[comptime leafIndex(Config, key)]);
    }
    inline for (.{ "agent.think", "agent.thinking_budget" }) |key| {
        try std.testing.expectEqual(Source.default, view.origin[comptime leafIndex(Config, key)]);
    }
    try std.testing.expectEqual(Source.profile, view.origin[comptime leafIndex(Config, "generation.sampling.temperature")]);
    try std.testing.expectEqual(Source.default, view.origin[comptime leafIndex(Config, "engine.ctx_size")]);
    for (view.origin) |source| try std.testing.expect(source == .default or source == .profile or source == .catalogue);
    // The file's global sections now override the catalogue.
    var global = try fromText(alloc,
        \\{ "generation": { "speculative": false, "draft_length": 2 }, "agent": { "think": "off", "thinking_budget": 0 } }
    , "t.json", &diag);
    defer global.deinit();
    const gen = resolve(&global, null, .{}, .generate);
    try std.testing.expect(!gen.speculative and gen.draft_length == 2);
    try std.testing.expectEqual(.file, gen.source("generation.speculative"));
    try std.testing.expectEqual(.file, gen.source("generation.draft_length"));
    const agent = resolve(&global, null, .{}, .agent);
    try std.testing.expectEqual(.off, agent.think);
    try std.testing.expectEqual(.file, agent.source("agent.think"));
    try std.testing.expectEqual(@as(usize, 0), agent.thinking_budget);
    try std.testing.expectEqual(.file, agent.source("agent.thinking_budget"));
    // The model's entry overrides the file, and a flag the entry.
    var entry = try fromText(alloc,
        \\{ "generation": { "speculative": false }, "agent": { "think": "off" },
        \\  "models": { "qwen4-35b-a3b": { "generation": { "speculative": true }, "agent": { "think": "high" } } } }
    , "t.json", &diag);
    defer entry.deinit();
    const by_entry = resolve(&entry, null, .{}, .agent);
    try std.testing.expect(by_entry.speculative);
    try std.testing.expectEqual(.model, by_entry.source("generation.speculative"));
    try std.testing.expectEqual(.high, by_entry.think);
    try std.testing.expectEqual(.model, by_entry.source("agent.think"));
    try std.testing.expectEqual(verdict.draft_length, by_entry.draft_length);
    try std.testing.expectEqual(.catalogue, by_entry.source("generation.draft_length"));
    const by_flag = resolve(&entry, null, .{ .speculative = false, .think = .low }, .agent);
    try std.testing.expect(!by_flag.speculative and by_flag.think == .low);
    try std.testing.expectEqual(.flag, by_flag.source("generation.speculative"));
    try std.testing.expectEqual(.flag, by_flag.source("agent.think"));
    // A model the catalogue has nothing for takes the file, then the defaults.
    const other = resolve(&global, "/abs/m.gguf", .{}, .generate);
    try std.testing.expect(!other.speculative);
    try std.testing.expectEqual(.file, other.source("generation.speculative"));
    const bare = resolve(&none, "/abs/m.gguf", .{}, .agent);
    try std.testing.expectEqual(.default, bare.source("generation.speculative"));
    try std.testing.expectEqual(.default, bare.source("agent.think"));
}

test "an entry restating a catalogue file resolves as the catalogue model does" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "engine": { "model": "gemma-4-e4b-qat" },
        \\  "models": { "gemma-4-e4b-qat": { "repo": "unsloth/gemma-4-E4B-it-qat-GGUF", "file": "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", "draft": "MTP/mtp-gemma-4-E4B-it-Q4_0.gguf" } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const gen = resolve(&loaded, null, .{}, .generate);
    try std.testing.expect(gen.entry != null);
    try std.testing.expectEqual(.gemma4_e, gen.profile);
    try std.testing.expectEqual(@as(usize, 65536), gen.ctx_size);
    // The E4B's drafter pays at draft 6: its verdict comes from the
    // catalogue, through the draft file the entry names.
    try std.testing.expect(!gen.speculative);
    try std.testing.expectEqual(.default, gen.source("generation.speculative"));
    try std.testing.expectEqual(@as(?usize, 32768), gen.draft_max_depth);
    try std.testing.expectEqual(.catalogue, gen.source("generation.draft_max_depth"));
    try std.testing.expectEqualStrings("MTP/mtp-gemma-4-E4B-it-Q4_0.gguf", (try gen.draftFile()).?);
    // Without its own draft path the default drafter's verdict applies.
    var plain = try fromText(alloc,
        \\{ "models": { "gemma-4-e4b-qat": { "repo": "unsloth/gemma-4-E4B-it-qat-GGUF", "file": "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf" } } }
    , "t.json", &diag);
    defer plain.deinit();
    const twin = resolve(&plain, "gemma-4-e4b-qat", .{}, .generate);
    try std.testing.expect(twin.speculative and twin.draft_length == 6);
    try std.testing.expectEqual(.catalogue, twin.source("generation.speculative"));
    // A flag still wins over the catalogue's verdict.
    try std.testing.expect(!resolve(&plain, "gemma-4-e4b-qat", .{ .speculative = false }, .generate).speculative);
}

test "the projector is the catalogue's in its repository, or the entry's beside its file" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": {
        \\  "inkling-2-mini": { "ctx_size": 4096 },
        \\  "pulled": { "repo": "acme/M-GGUF", "file": "Q4/m.gguf", "mmproj": "mm.gguf", "draft": "MTP/d.gguf" },
        \\  "beside": { "path": "acme/q/m.gguf", "mmproj": "mm.gguf" },
        \\  "away": { "path": "acme/q/m.gguf", "mmproj": "/data/mm.gguf" },
        \\  "blind": { "path": "acme/q/m.gguf" } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const qwen = "/r/models/unsloth/Qwen4-35B-A3B-GGUF/" ++ comptime catalog.find("qwen4-35b-a3b").?.main().path;
    const inkling = "/r/models/unsloth/Inkling-2-Mini-GGUF/" ++ comptime catalog.find("inkling-2-mini").?.main().path;
    const Case = struct { model: ?[]const u8, path: []const u8, want: ?[]const u8 };
    for ([_]Case{
        // The main file sits in a directory of its own, the projector above it.
        .{ .model = null, .path = qwen, .want = "/r/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf" },
        .{ .model = qwen, .path = qwen, .want = "/r/models/unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf" },
        // An entry of overrides keeps the catalogue's files.
        .{ .model = "inkling-2-mini", .path = inkling, .want = "/r/models/unsloth/Inkling-2-Mini-GGUF/mmproj-F16.gguf" },
        // Hub names are the repository's, as pull stores them.
        .{ .model = "pulled", .path = "/r/models/acme/M-GGUF/Q4/m.gguf", .want = "/r/models/acme/M-GGUF/mm.gguf" },
        .{ .model = "beside", .path = "/r/models/acme/q/m.gguf", .want = "/r/models/acme/q/mm.gguf" },
        .{ .model = "away", .path = "/r/models/acme/q/m.gguf", .want = "/data/mm.gguf" },
        .{ .model = "blind", .path = "/r/models/acme/q/m.gguf", .want = null },
        .{ .model = "/elsewhere/x.gguf", .path = "/elsewhere/x.gguf", .want = null },
    }) |case| {
        const got = try resolve(&loaded, case.model, .{}, .agent).projectorPath(alloc, case.path);
        defer if (got) |path| alloc.free(path);
        if (case.want) |want| try std.testing.expectEqualStrings(want, got.?) else try std.testing.expect(got == null);
    }
    const draft = (try resolve(&loaded, "pulled", .{}, .agent).draftPath(alloc, "/r/models/acme/M-GGUF/Q4/m.gguf")).?;
    defer alloc.free(draft);
    try std.testing.expectEqualStrings("/r/models/acme/M-GGUF/MTP/d.gguf", draft);
    const pinned = (try resolve(&loaded, "gemma-4-e4b-qat", .{}, .agent).draftPath(alloc, "/r/models/unsloth/gemma-4-E4B-it-qat-GGUF/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf")).?;
    defer alloc.free(pinned);
    try std.testing.expectEqualStrings("/r/models/unsloth/gemma-4-E4B-it-qat-GGUF/MTP/mtp-gemma-4-E4B-it-Q4_0.gguf", pinned);
}

test "a draft variant selects its file and its measured verdict" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "i": { "repo": "unsloth/Inkling-2-Mini-GGUF", "file": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "generation": { "draft": "dspark" } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const by_entry = resolve(&loaded, "i", .{}, .generate);
    try std.testing.expectEqualStrings("dspark-Inkling-2-Mini-Q8_0.gguf", (try by_entry.draftFile()).?);
    try std.testing.expect(by_entry.speculative and by_entry.draft_length == 3);
    const by_flag = resolve(&loaded, "inkling-2-mini", .{ .draft = "dspark" }, .generate);
    try std.testing.expectEqualStrings("dspark-Inkling-2-Mini-Q8_0.gguf", (try by_flag.draftFile()).?);
    try std.testing.expectEqualStrings("dspark-Inkling-2-Mini-Q8_0.gguf", (try resolve(&loaded, "inkling-2-mini", .{}, .generate).draftFile()).?);
    try std.testing.expectError(error.NoSuchDraft, resolve(&loaded, "inkling-2-mini", .{ .draft = "eagle" }, .generate).draftFile());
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
        \\{ "schema_version": 1, "models": { "inkling-2-mini": { "repo": "unsloth/Inkling-2-Mini-GGUF", "file": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "draft": "mine.gguf", "generation": { "speculative": false, "draft_length": 5 } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const kept = resolve(&loaded, "inkling-2-mini", .{}, .generate);
    try std.testing.expect(!kept.speculative and kept.draft_length == 5);
    try std.testing.expectEqualStrings("mine.gguf", (try kept.draftFile()).?);
    const asked = resolve(&loaded, "inkling-2-mini", .{ .draft = "dspark" }, .generate);
    try std.testing.expect(asked.speculative and asked.draft_length == 3);
    try std.testing.expectEqualStrings("dspark-Inkling-2-Mini-Q8_0.gguf", (try asked.draftFile()).?);
    const flagged = resolve(&loaded, "inkling-2-mini", .{ .draft = "dspark", .draft_length = 2 }, .generate);
    try std.testing.expectEqual(@as(usize, 2), flagged.draft_length);
}

test "the depth cap: the draft file's verdict, overridden off or to a value at every level" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    // The entry names its draft file by path, so no variant chooses it.
    var loaded = try fromText(alloc,
        \\{ "schema_version": 1, "models": { "g": { "repo": "unsloth/gemma-4-E4B-it-qat-GGUF", "file": "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", "draft": "MTP/mtp-gemma-4-E4B-it-Q4_0.gguf" },
        \\  "off": { "repo": "unsloth/gemma-4-E4B-it-qat-GGUF", "file": "gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf", "draft": "MTP/mtp-gemma-4-E4B-it-Q4_0.gguf", "generation": { "draft_max_depth": 0 } } } }
    , "t.json", &diag);
    defer loaded.deinit();
    const verdict = resolve(&loaded, "g", .{}, .generate);
    try std.testing.expectEqual(@as(?usize, 32768), verdict.draft_max_depth);
    try std.testing.expectEqual(Source.catalogue, verdict.origin[comptime leafIndex(Config, "generation.draft_max_depth")]);
    try std.testing.expectEqual(@as(?usize, 32768), resolve(&loaded, "gemma-4-e4b-qat", .{}, .generate).draft_max_depth);
    try std.testing.expectEqual(@as(?usize, null), resolve(&loaded, "off", .{}, .generate).draft_max_depth);
    try std.testing.expectEqual(@as(?usize, 49152), resolve(&loaded, "off", .{ .draft_max_depth = 49152 }, .generate).draft_max_depth);
    const flag_off = resolve(&loaded, "g", .{ .draft_max_depth = 0 }, .generate);
    try std.testing.expectEqual(@as(?usize, null), flag_off.draft_max_depth);
    try std.testing.expectEqual(Source.flag, flag_off.origin[comptime leafIndex(Config, "generation.draft_max_depth")]);
    // A drafter with no measured cap, and a global setting under the entry's.
    try std.testing.expectEqual(@as(?usize, null), resolve(&loaded, "qwen4-35b-a3b", .{}, .generate).draft_max_depth);
    var global = try fromText(alloc,
        \\{ "schema_version": 1, "generation": { "draft_max_depth": 0 } }
    , "t.json", &diag);
    defer global.deinit();
    const global_off = resolve(&global, "gemma-4-e4b-qat", .{}, .generate);
    try std.testing.expectEqual(@as(?usize, null), global_off.draft_max_depth);
    try std.testing.expectEqual(Source.file, global_off.origin[comptime leafIndex(Config, "generation.draft_max_depth")]);
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc,
        \\{ "schema_version": 1, "generation": { "draft_max_depth": 99999999 } }
    , "t.json", &diag));
}

test "register keeps the file sparse and turns a catalogue model's overrides into its twin" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const text =
        \\{ "agent": { "theme": "gruvbox-dark" }, "models": { "inkling-2-mini": { "ctx_size": 16384 } } }
    ;
    const inkling = catalog.find("inkling-2-mini").?;
    const twin = try register(alloc, text, "t.json", "inkling-2-mini", .{ .repo = inkling.repo, .revision = inkling.revision, .file = inkling.main().path }, &diag);
    defer alloc.free(twin);
    var loaded = try fromText(alloc, twin, "t.json", &diag);
    defer loaded.deinit();
    const entry = loaded.config.models.locator("inkling-2-mini").?;
    try std.testing.expectEqual(@as(?usize, 16384), entry.ctx_size);
    try std.testing.expectEqualStrings(inkling.revision, entry.revision.?);
    // Only what the file said and what was registered: no defaults, no nulls.
    try std.testing.expectEqual(.file, loaded.source("agent.theme"));
    for (loaded.origin, 0..) |source, i| if (i != 0 and i != comptime leafIndex(Config, "agent.theme")) try std.testing.expectEqual(.default, source);
    try std.testing.expect(std.mem.indexOf(u8, twin, "null") == null);
    try std.testing.expect(std.mem.indexOf(u8, twin, "\"engine\"") == null);
}

test "the registry is written in name order: every edit" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    const text =
        \\{ "schema_version": 1, "models": { "zeta": { "path": "/z.gguf" }, "beta": { "path": "/b.gguf" } } }
    ;
    const registered = try register(alloc, text, "t.json", "alpha", .{ .repo = "a/b", .revision = "0000000000000000000000000000000000000000", .file = "a.gguf" }, &diag);
    defer alloc.free(registered);
    var edited = try set(alloc, registered, "t.json", "models.qwen4-35b-a3b.ctx_size", "4096", &diag);
    defer edited.deinit(alloc);
    var loaded = try fromText(alloc, edited.text, "t.json", &diag);
    defer loaded.deinit();
    const want = [_][]const u8{ "alpha", "beta", "qwen4-35b-a3b", "zeta" };
    try std.testing.expectEqual(want.len, loaded.config.models.entries.len);
    for (want, loaded.config.models.entries) |name, named| try std.testing.expectEqualStrings(name, named.name);
}

test "kv_paging defaults to off, validates bounds, resolves across layers, and round-trips sparse" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var empty: Loaded = .{ .arena = .init(alloc) };
    defer empty.deinit();
    const base = resolve(&empty, null, .{}, .generate);
    try std.testing.expectEqual(KvPaging.Mode.off, base.kv_paging.mode);
    try std.testing.expect(!base.kv_paging.isEnabled());
    try std.testing.expectEqual(KvPaging.default_cache_mb, base.kv_paging.cache_mb);
    try std.testing.expectEqual(KvPaging.default_read_target, base.kv_paging.read_target);
    try std.testing.expect(base.kv_paging.index_overlay == null);
    try std.testing.expect(base.kv_paging.layer_grouped_prefill);
    try std.testing.expectEqual(.default, base.source("engine.kv_paging.mode"));

    var loaded = try fromText(alloc,
        \\{ "schema_version": 1,
        \\  "engine": { "kv_paging": { "mode": "memory", "cache_mb": 512, "read_target": 16, "layer_grouped_prefill": false } },
        \\  "models": { "qwen4-35b-a3b": { "kv_paging": { "mode": "ssd", "cache_mb": 2048, "index_overlay": "/tmp/qwen4-index.safetensors" } } } }
    , "kv.json", &diag);
    defer loaded.deinit();

    // Global file layer applies to other models.
    const other = resolve(&loaded, "gemma-4-e4b-qat", .{}, .generate);
    try std.testing.expectEqual(KvPaging.Mode.memory, other.kv_paging.mode);
    try std.testing.expectEqual(@as(usize, 512), other.kv_paging.cache_mb);
    try std.testing.expectEqual(@as(usize, 16), other.kv_paging.read_target);
    try std.testing.expect(other.kv_paging.index_overlay == null);
    try std.testing.expect(!other.kv_paging.layer_grouped_prefill);
    try std.testing.expectEqual(.file, other.source("engine.kv_paging.mode"));
    try std.testing.expectEqual(.file, other.source("engine.kv_paging.cache_mb"));
    try std.testing.expectEqual(.file, other.source("engine.kv_paging.read_target"));
    try std.testing.expectEqual(.default, other.source("engine.kv_paging.index_overlay"));
    try std.testing.expectEqual(.file, other.source("engine.kv_paging.layer_grouped_prefill"));

    // Model override layer wins over file for qwen4-35b-a3b.
    const model_r = resolve(&loaded, "qwen4-35b-a3b", .{}, .generate);
    try std.testing.expectEqual(KvPaging.Mode.ssd, model_r.kv_paging.mode);
    try std.testing.expectEqual(@as(usize, 2048), model_r.kv_paging.cache_mb);
    try std.testing.expectEqual(@as(usize, 16), model_r.kv_paging.read_target);
    try std.testing.expectEqualStrings("/tmp/qwen4-index.safetensors", model_r.kv_paging.index_overlay.?);
    try std.testing.expectEqual(.model, model_r.source("engine.kv_paging.mode"));
    try std.testing.expectEqual(.model, model_r.source("engine.kv_paging.cache_mb"));
    try std.testing.expectEqual(.file, model_r.source("engine.kv_paging.read_target"));
    try std.testing.expectEqual(.model, model_r.source("engine.kv_paging.index_overlay"));

    // CLI flag layer wins over model and file.
    const flag_r = resolve(&loaded, "qwen4-35b-a3b", .{
        .kv_paging = .off,
        .kv_cache_mb = 256,
        .kv_read_target = 32,
        .kv_index_overlay = "/opt/overlay.safetensors",
    }, .bench);
    try std.testing.expectEqual(KvPaging.Mode.off, flag_r.kv_paging.mode);
    try std.testing.expectEqual(@as(usize, 256), flag_r.kv_paging.cache_mb);
    try std.testing.expectEqual(@as(usize, 32), flag_r.kv_paging.read_target);
    try std.testing.expectEqualStrings("/opt/overlay.safetensors", flag_r.kv_paging.index_overlay.?);
    try std.testing.expectEqual(.flag, flag_r.source("engine.kv_paging.mode"));
    try std.testing.expectEqual(.flag, flag_r.source("engine.kv_paging.cache_mb"));
    try std.testing.expectEqual(.flag, flag_r.source("engine.kv_paging.read_target"));
    try std.testing.expectEqual(.flag, flag_r.source("engine.kv_paging.index_overlay"));

    // Sparse round-trip preserves stated keys only and omits unstated keys.
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try writeSparse(&out.writer, loaded.config, &loaded.origin);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\"kv_paging\"") != null);
    var again = try fromText(alloc, out.written(), "kv.json", &diag);
    defer again.deinit();
    try std.testing.expectEqualSlices(Source, loaded.origin[1..], again.origin[1..]);
    try std.testing.expectEqual(loaded.config.engine.kv_paging.mode, again.config.engine.kv_paging.mode);
    try std.testing.expectEqual(loaded.config.engine.kv_paging.cache_mb, again.config.engine.kv_paging.cache_mb);
    try std.testing.expectEqualStrings("/tmp/qwen4-index.safetensors", again.config.models.find("qwen4-35b-a3b").?.kv_paging.index_overlay.?);

    // `config set` works on both global and model-scoped kv_paging keys.
    var edit = try set(alloc, null, "c.json", "engine.kv_paging.mode", "memory", &diag);
    defer edit.deinit(alloc);
    var reloaded = try fromText(alloc, edit.text, "c.json", &diag);
    defer reloaded.deinit();
    try std.testing.expectEqual(KvPaging.Mode.memory, reloaded.config.engine.kv_paging.mode);
    var edit_model = try set(alloc, edit.text, "c.json", "models.qwen4-35b-a3b.kv_paging.cache_mb", "512", &diag);
    defer edit_model.deinit(alloc);
    var reloaded_model = try fromText(alloc, edit_model.text, "c.json", &diag);
    defer reloaded_model.deinit();
    try std.testing.expectEqual(@as(?usize, 512), reloaded_model.config.models.find("qwen4-35b-a3b").?.kv_paging.cache_mb);

    // Invalid values are refused with the dotted key name.
    const refused = [_]struct { text: []const u8, err: anyerror, needle: []const u8 }{
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"mode\": \"nvme\" } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.mode must be one of off|memory|ssd" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"cache_mb\": 32 } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.cache_mb must be 64..16384" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"cache_mb\": 32768 } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.cache_mb must be 64..16384" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"read_target\": 0 } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.read_target must be 1..512" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"read_target\": 513 } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.read_target must be 1..512" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"index_overlay\": \"\" } } }", .err = error.InvalidConfigValue, .needle = "engine.kv_paging.index_overlay must not be empty" },
        .{ .text = "{ \"engine\": { \"kv_paging\": { \"unknown\": 1 } } }", .err = error.UnknownConfigKey, .needle = "unknown key engine.kv_paging.unknown" },
        .{ .text = "{ \"models\": { \"qwen4-35b-a3b\": { \"kv_paging\": { \"cache_mb\": 16 } } } }", .err = error.InvalidConfigValue, .needle = "models.qwen4-35b-a3b.kv_paging.cache_mb must be 64..16384" },
        .{ .text = "{ \"models\": { \"qwen4-35b-a3b\": { \"kv_paging\": { \"read_target\": 0 } } } }", .err = error.InvalidConfigValue, .needle = "models.qwen4-35b-a3b.kv_paging.read_target must be 1..512" },
    };
    for (refused) |case| {
        var d: Diagnostic = .{};
        try std.testing.expectError(case.err, fromText(alloc, case.text, "bad.json", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), case.needle) != null);
    }
}

test "agent.bash_timeout parses, defaults to 300, and enforces 1..max_bash_timeout" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var empty = try fromText(alloc, "{}", "empty.json", &diag);
    defer empty.deinit();
    try std.testing.expectEqual(default_bash_timeout, empty.config.agent.bash_timeout);
    try std.testing.expectEqual(default_bash_timeout, resolve(&empty, null, .{}, .agent).bash_timeout);

    var custom = try fromText(alloc, "{\"agent\": {\"bash_timeout\": 600}}", "custom.json", &diag);
    defer custom.deinit();
    try std.testing.expectEqual(@as(usize, 600), custom.config.agent.bash_timeout);
    try std.testing.expectEqual(@as(usize, 600), resolve(&custom, null, .{}, .agent).bash_timeout);

    var max_ok = try fromText(alloc, "{\"agent\": {\"bash_timeout\": 900}}", "max.json", &diag);
    defer max_ok.deinit();
    try std.testing.expectEqual(max_bash_timeout, max_ok.config.agent.bash_timeout);

    for ([_][]const u8{ "{\"agent\": {\"bash_timeout\": 0}}", "{\"agent\": {\"bash_timeout\": 901}}" }) |bad| {
        var d: Diagnostic = .{};
        try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, bad, "bad.json", &d));
        try std.testing.expect(std.mem.indexOf(u8, d.message(), "agent.bash_timeout must be 1..900") != null);
    }
}

test "agent.sandbox defaults to auto, accepts off, and refuses unknown values" {
    const alloc = std.testing.allocator;
    var diag: Diagnostic = .{};
    var empty = try fromText(alloc, "{}", "empty.json", &diag);
    defer empty.deinit();
    try std.testing.expectEqual(Sandbox.auto, empty.config.agent.sandbox);
    try std.testing.expectEqual(Sandbox.auto, resolve(&empty, null, .{}, .agent).sandbox);

    var off = try fromText(alloc, "{\"agent\": {\"sandbox\": \"off\"}}", "off.json", &diag);
    defer off.deinit();
    try std.testing.expectEqual(Sandbox.off, off.config.agent.sandbox);
    try std.testing.expectEqual(Sandbox.off, resolve(&off, null, .{}, .agent).sandbox);

    var bad_diag: Diagnostic = .{};
    try std.testing.expectError(error.InvalidConfigValue, fromText(alloc, "{\"agent\": {\"sandbox\": \"strict\"}}", "bad.json", &bad_diag));
}
