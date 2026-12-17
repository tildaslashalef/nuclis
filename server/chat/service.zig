//! The chat service: `POST /v1/chat/completions` and the language models for
//! `GET /v1/models`. A handler reads and validates the request on its
//! connection's task (`wire.zig`), then submits one GPU item that opens the
//! model if needed and completes the conversation (`model.zig`). A whole
//! response waits for it; a streamed one drains its chunks from a `Pipe`.
//! Either way the connection watches its client, and a client that leaves
//! cancels the run. docs/guide/api-chat.md § Chat Completions.
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const catalog = @import("app").catalog;
const model_registry = @import("app").registry;
const values = @import("term").ui.values;
const paths = @import("app").paths;
const engine = @import("app").engine;
const http = @import("../http.zig");
const request_log = @import("../request_log.zig");
const errors = @import("../errors.zig");
const gpu = @import("../gpu.zig");
const models = @import("../models.zig");
const router_mod = @import("../router.zig");
const completer_mod = @import("app").completer;
const Pipe = @import("../pipe.zig").Pipe;
const wire = @import("wire.zig");
const language_mod = @import("model.zig");
const slot_mod = @import("../slot.zig");
const web = @import("app").web;
const stash_mod = @import("stash.zig");

const ApiError = errors.ApiError;
const Profile = inference.profiles;

/// The route's body limit: eight base64 images and eight clips fit.
pub const max_body = 32 << 20;
/// Completions one request may run to answer its hosted web calls; the last
/// runs without the web tools, so it answers from what it has.
pub const max_web_rounds = 6;

pub const Service = struct {
    executor: *gpu.Executor,
    language: language_mod.Language,
    /// The wait for the GPU before a request starts; `serve.timeout`.
    timeout_ns: u64,
    /// The search service behind the hosted web tools; null unless
    /// `serve.web` or `--web-url`, and then requests may ask for them. Borrowed.
    web: ?*web.Service = null,
    /// The hosted exchanges kept for the clients' next requests; worker-only.
    stash: stash_mod.Stash,

    /// `loaded` and `root` are borrowed for the service's lifetime.
    pub fn init(gpa: std.mem.Allocator, executor: *gpu.Executor, loaded: *const config.Loaded, root: ?[]const u8, timeout_ns: u64) Service {
        return .{ .executor = executor, .language = .{ .gpa = gpa, .loaded = loaded, .root = root }, .timeout_ns = timeout_ns, .stash = .{ .gpa = gpa } };
    }

    /// After the executor's worker stopped.
    pub fn deinit(self: *Service, io: std.Io) void {
        self.language.close(io);
        self.stash.deinit();
    }

    pub fn register(self: *Service, gpa: std.mem.Allocator, router: *router_mod.Router, listing: *models.Models) !void {
        try router.addLimited(gpa, .POST, router_mod.prefix ++ "/chat/completions", .{ .context = self, .handle = handle }, max_body);
        try listing.add(gpa, .{ .context = self, .list = list });
    }

    /// Opens `name` on the worker before the first request.
    pub fn preload(self: *Service, io: std.Io, name: []const u8) !void {
        var opening: slot_mod.Opening(language_mod.Language.ensure) = .{ .target = &self.language, .args = .{name} };
        try self.executor.submit(io, &opening.item);
        // The queue is empty at start: the item starts at once.
        try self.executor.wait(io, &opening.item, std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromSeconds(3600), .clock = .awake }));
        if (opening.failed) |err| return err;
    }

    fn handle(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, request: http.Request) http.Response {
        const self: *Service = @ptrCast(@alignCast(context));
        const deadline = std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromNanoseconds(self.timeout_ns), .clock = .awake });
        var problem: wire.Problem = .{};
        const parsed = wire.parseWith(arena, request.body, &problem, .{ .web = self.web != null }) catch |err| return switch (err) {
            error.Refused => refuse(arena, .bad_request, problem.code, problem.message, problem.param),
            error.OutOfMemory => refuse(arena, .internal_server_error, "internal", "out of memory", null),
        };
        const job = arena.create(Job) catch return refuse(arena, .internal_server_error, "internal", "out of memory", null);
        job.* = .{
            .service = self,
            .arena = arena,
            .request = parsed,
            .peer = request.peer,
            .deadline = deadline,
            .id = wire.newId(arena, io, "chatcmpl-") catch return refuse(arena, .internal_server_error, "internal", "out of memory", null),
            .created = std.Io.Timestamp.now(io, .real).toSeconds(),
            .collected = .{ .arena = arena },
            .fields = request.fields,
        };
        if (parsed.model) |m| request.fields.text("model", m);
        if (parsed.stream) job.pipe = Pipe.init(self.language.gpa, pipe_capacity) catch
            return refuse(arena, .internal_server_error, "internal", "out of memory", null);
        self.executor.submit(io, &job.item) catch |err| {
            if (job.pipe) |*pipe| pipe.deinit(self.language.gpa);
            return switch (err) {
                error.Busy => refuse(arena, http.overloaded, "busy", "overloaded: too many requests wait for the GPU; retry shortly", null),
                error.Stopped => refuse(arena, .service_unavailable, "shutting_down", "the server is stopping", null),
            };
        };
        if (parsed.stream) return .{
            .body = "",
            .content_type = "text/event-stream",
            .stream = .{ .context = job, .write = Job.writeStream, .note = Job.streamNote },
        };
        switch (job.waitWhole(io)) {
            .done => {},
            .timed_out => return refuse(arena, http.overloaded, "timeout", timeoutMessage(arena, self.timeout_ns), null),
            .gone => return refuse(arena, .bad_request, "cancelled", "the client closed the connection", null),
        }
        job.logTo(request.fields);
        switch (job.outcome) {
            .pending => unreachable, // checked: `waitWhole` returned `.done`: the run set the outcome
            .failed => |e| return .fromError(arena, e),
            .done => {},
        }
        return respond(arena, io, job) catch refuse(arena, .internal_server_error, "internal", "out of memory", null);
    }

    fn list(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, out: *std.ArrayList(models.Entry)) anyerror!void {
        const self: *Service = @ptrCast(@alignCast(context));
        const root = self.language.root orelse return;
        const loaded = self.language.loaded;
        const listing = try model_registry.list(arena, io, root, loaded.config.models, loaded.config.engine.model);
        for (try runnableModels(arena, listing, loaded.config.models)) |runnable| {
            const about = describe(arena, io, root, loaded.config.models, runnable.name);
            const details = try self.languageDetails(arena, io, runnable.name, about, true);
            try details.put(arena, "detail", .{ .string = runnable.detail });
            try out.append(arena, .{ .id = runnable.name, .owned_by = "nuclis", .details = .{ .object = details.* } });
        }
        // The catalogue's language models not on disk, so a client can offer the pull.
        for (&catalog.artifacts) |*entry| {
            if (entry.kind != .generation or !entry.listed(false) or listing.find(entry.name) != null or loaded.config.models.locator(entry.name) != null) continue;
            const about: About = .{ .name = entry.title, .architecture = entry.architecture, .quantization = entry.quantization, .size_bytes = entry.mainSize() };
            const details = try self.languageDetails(arena, io, entry.name, about, false);
            try out.append(arena, .{ .id = entry.name, .owned_by = "nuclis", .details = .{ .object = details.* } });
        }
    }

    /// A language model's `nuclis` object, without `detail`.
    fn languageDetails(self: *Service, arena: std.mem.Allocator, io: std.Io, name: []const u8, about: About, present: bool) !*std.json.ObjectMap {
        const loaded = self.language.loaded;
        const settings = config.resolve(loaded, name, .{}, .agent);
        const profile = settings.forced_profile orelse settings.profile;
        const pinned_entry = catalog.find(name);
        const registered = settings.entry != null;
        var efforts: std.json.Array = .init(arena);
        for (profile.efforts()) |e| try efforts.append(.{ .string = @tagName(e) });
        const mmproj = if (settings.entry) |entry| entry.mmproj else if (pinned_entry) |entry| if (entry.companion(.mmproj)) |c| c.path else null else null;
        const projector = mmproj != null;
        // A registry entry naming a catalogue file pulls what the catalogue pins.
        const catalogue_file = if (settings.entry) |e| if (e.repo != null and e.file != null) catalog.findFile(e.repo.?, e.file.?) else null else null; // checked: both checked non-null in the same line
        const download: ?u64 = if (pinned_entry != null and !registered) pinned_entry.?.mainSize() else if (catalogue_file) |m| if (m.file.role == .main) m.artifact.mainSize() else null else null; // checked: checked non-null in the same line
        const details = try arena.create(std.json.ObjectMap);
        details.* = .empty;
        try details.put(arena, "kind", .{ .string = "language" });
        try details.put(arena, "name", .{ .string = about.name });
        try details.put(arena, "architecture", if (about.architecture) |a| .{ .string = a } else .null);
        try details.put(arena, "profile", .{ .string = @tagName(profile) });
        try details.put(arena, "quantization", if (about.quantization) |q| .{ .string = q } else .null);
        try details.put(arena, "size_bytes", .{ .integer = @intCast(about.size_bytes) }); // checked: a file's size, below 2^63
        try details.put(arena, "present", .{ .bool = present });
        try details.put(arena, "loaded", .{ .bool = present and self.language.isOpen(io, name) });
        // Memory budget counts resident bytes (shard 1 pre-open, never off-GPU shards).
        const resident_bytes: u64 = if (present) blk: {
            const path = paths.modelPath(arena, name, "", self.language.root, loaded.config.models) catch break :blk if (pinned_entry) |e| e.main().size else about.size_bytes;
            break :blk language_mod.fileSize(io, path);
        } else if (pinned_entry) |e| e.main().size else about.size_bytes;
        try models.putMemory(arena, io, details, self.language.budget, name, language_mod.basis(settings, resident_bytes), language_mod.openingBytes(settings, resident_bytes));
        try details.put(arena, "default", .{ .bool = std.mem.eql(u8, name, loaded.config.engine.model) });
        try details.put(arena, "source", .{ .string = if (registered) "registry" else "catalogue" });
        // What `nuclis model pull <name>` fetches: the model alone.
        try details.put(arena, "download_bytes", if (download) |b| .{ .integer = @intCast(b) } else .null); // checked: a catalogue size, compiled in
        try details.put(arena, "context_length", .{ .integer = @intCast(settings.ctx_size) }); // checked: a catalogue size, compiled in
        try details.put(arena, "images", .{ .bool = projector });
        try details.put(arena, "audio", .{ .bool = present and profile.audioPlaceholder() != null and hearsAudio(arena, io, self.language.root.?, loaded.config.models, name, mmproj) }); // checked: a `u32`
        try details.put(arena, "efforts", .{ .array = efforts });
        var features: std.json.ObjectMap = .empty;
        // Every prompt profile renders native tool calls.
        try features.put(arena, "tools", .{ .bool = true });
        var hosted: std.json.Array = .init(arena);
        if (self.web) |web_service| {
            try hosted.append(.{ .string = "web_search" });
            try hosted.append(.{ .string = "web_fetch" });
            if (web_service.context_offered) try hosted.append(.{ .string = "web_context" });
        }
        try features.put(arena, "hosted_tools", .{ .array = hosted });
        try features.put(arena, "reasoning", .{ .bool = efforts.items.len > 1 });
        try features.put(arena, "streaming", .{ .bool = true });
        // A JSON `response_format` needs constrained decoding, which nuclis has not.
        try features.put(arena, "structured_output", .{ .bool = false });
        try details.put(arena, "features", .{ .object = features });
        var limits: std.json.ObjectMap = .empty;
        try limits.put(arena, "max_output_tokens", .{ .integer = wire.max_output_tokens });
        try limits.put(arena, "max_tools", .{ .integer = @intCast((inference.profiles.Limits{}).tools) }); // checked: a constant
        try limits.put(arena, "max_images", .{ .integer = wire.max_images });
        try limits.put(arena, "max_image_bytes", .{ .integer = wire.max_image_bytes });
        try limits.put(arena, "max_audio_clips", .{ .integer = wire.max_clips });
        try limits.put(arena, "max_audio_bytes", .{ .integer = wire.max_audio_bytes });
        try limits.put(arena, "max_audio_seconds", .{ .integer = inference.engine.max_audio_seconds });
        try details.put(arena, "limits", .{ .object = limits });
        try details.put(arena, "options", .{ .object = try requestOptions(arena, profile, settings, self.web != null) });
        const repo = if (settings.entry) |e| e.repo else if (pinned_entry) |e| e.repo else null;
        const revision = if (settings.entry) |e| e.revision else if (pinned_entry) |e| e.revision else null;
        try details.put(arena, "repo", if (repo) |r| .{ .string = r } else .null);
        try details.put(arena, "revision", if (revision) |r| .{ .string = r } else .null);
        return details;
    }
};

/// The request fields a language model takes, each with the default a
/// request without it gets: the effort from `agent.think` (the profile's
/// nearest), the sampling the profile sets for that effort after
/// `generation.sampling` and the registry's overrides, as `Language.run`
/// resolves them; `by_effort` where another effort changes a default.
fn requestOptions(arena: std.mem.Allocator, profile: inference.profiles.Profile, settings: config.Resolved, web_tools: bool) !std.json.ObjectMap {
    const Option = models.Option;
    const effort = profile.nearestEffort(settings.think);
    const chosen = profile.samplingOptions(effort, settings.sampling);
    var o: std.json.ObjectMap = .empty;
    var efforts: std.ArrayList([]const u8) = .empty;
    for (profile.efforts()) |e| {
        // `low` with its reasoning cut short (`wire.minimal_share`).
        if (e == .low) try efforts.append(arena, "minimal");
        try efforts.append(arena, @tagName(e));
    }
    try o.put(arena, "reasoning_effort", try (Option{ .type = .@"enum", .values = try models.strings(arena, efforts.items), .default = .{ .string = @tagName(effort) } }).value(arena));
    const Field = struct { name: []const u8, min: f32, max: ?f32 };
    const fields = [_]Field{
        .{ .name = "temperature", .min = 0, .max = 2 },
        .{ .name = "top_p", .min = 0, .max = 1 },
        .{ .name = "top_k", .min = 0, .max = null },
        .{ .name = "min_p", .min = 0, .max = 1 },
        .{ .name = "presence_penalty", .min = -2, .max = 2 },
        .{ .name = "repetition_penalty", .min = 0, .max = 10 },
    };
    inline for (fields) |f| {
        const is_int = comptime std.mem.eql(u8, f.name, "top_k");
        const of = struct {
            fn value(a: std.mem.Allocator, s: inference.sampling.Options) !std.json.Value {
                return if (is_int) .{ .integer = @intCast(@field(s, f.name)) } else models.number(a, @field(s, f.name)); // checked: a `u32` option
            }
        }.value;
        var by_effort: std.json.ObjectMap = .empty;
        for (profile.efforts()) |e| {
            if (e == effort) continue;
            const other = profile.samplingOptions(e, settings.sampling);
            if (@field(other, f.name) != @field(chosen, f.name)) try by_effort.put(arena, @tagName(e), try of(arena, other));
        }
        try o.put(arena, f.name, try (Option{
            .type = if (is_int) .integer else .number,
            .min = if (is_int) .{ .integer = 0 } else try models.number(arena, f.min),
            .max = if (f.max) |m| try models.number(arena, m) else null,
            .default = try of(arena, chosen),
            .by_effort = by_effort,
        }).value(arena));
    }
    try o.put(arena, "max_tokens", try (Option{ .type = .integer, .min = .{ .integer = 1 }, .max = .{ .integer = wire.max_output_tokens }, .default = .{ .integer = @intCast(@min(settings.max_tokens, wire.max_output_tokens)) } }).value(arena)); // checked: bounded by `wire.max_output_tokens`
    try o.put(arena, "seed", try (Option{ .type = .integer, .min = .{ .integer = 0 } }).value(arena));
    try o.put(arena, "tool_choice", try (Option{ .type = .@"enum", .values = try models.strings(arena, &.{ "auto", "none" }), .default = .{ .string = "auto" } }).value(arena));
    var tool_types: std.ArrayList([]const u8) = .empty;
    try tool_types.append(arena, "function");
    if (web_tools) try tool_types.appendSlice(arena, &.{ "web_search", "web_fetch" });
    try o.put(arena, "tools", try (Option{ .type = .enum_list, .values = try models.strings(arena, tool_types.items), .max_items = (inference.profiles.Limits{}).tools, .default = .{ .array = .init(arena) } }).value(arena));
    try o.put(arena, "stream", try (Option{ .type = .boolean, .default = .{ .bool = false } }).value(arena));
    return o;
}

/// Whether the model's projector on disk carries an audio encoder, as the
/// first clip's `loadAudio` checks (Gemma 4 E4B's does, Qwen4's does not).
fn hearsAudio(arena: std.mem.Allocator, io: std.Io, root: []const u8, registry: config.Models, name: []const u8, mmproj: ?[]const u8) bool {
    const model_path = paths.modelPath(arena, name, "", root, registry) catch return false;
    const path = (engine.visionPath(arena, model_path, mmproj) catch return false) orelse return false;
    var doc = inference.gguf.open(arena, io, path, .{}) catch return false;
    defer doc.deinit();
    return inference.chat.hasAudioEncoder(&doc);
}

/// Bytes a streamed response may hold between the worker and the socket.
const pipe_capacity = 256 * 1024;
/// How often a waiting request looks at its client, and how long a stream
/// may stay silent before a keepalive comment.
const poll_ms = 1000;
const keepalive_ms = 10_000;

/// What a client shows for a language model.
const About = struct {
    name: []const u8,
    architecture: ?[]const u8 = null,
    quantization: ?[]const u8 = null,
    size_bytes: u64 = 0,
};

fn shardSetDiskSize(arena: std.mem.Allocator, io: std.Io, path: []const u8) u64 {
    var total = language_mod.fileSize(io, path);
    const sn = inference.gguf.parseShardName(path) orelse return total;
    if (sn.index != 1 or sn.total <= 1 or sn.total > (inference.gguf.Limits{}).shard_count) return total;
    for (2..@as(usize, sn.total) + 1) |k| {
        const sibling = inference.gguf.shardPath(arena, sn, @intCast(k)) catch break; // checked: `k <= sn.total <= Limits.shard_count`
        total += language_mod.fileSize(io, sibling);
    }
    return total;
}

/// A language model the server can open: a registry entry or an index name,
/// as a request's `model` names it.
const Runnable = struct {
    name: []const u8,
    /// Architecture, quantization, and size for an index file or a file
    /// whose GGUF header names its architecture; the file's name otherwise.
    detail: []const u8,
};

/// The chat models whose files are present, as `listing` found them:
/// registry entries in the file's order, then index names no entry
/// shadows. Other kinds, absent files, and index files whose digest
/// disagrees with the index are left out.
fn runnableModels(arena: std.mem.Allocator, listing: model_registry.Listing, registry: config.Models) ![]const Runnable {
    var out: std.ArrayList(Runnable) = .empty;
    entries: for (registry.entries) |named| {
        if ((named.entry.kind orelse .generation) != .generation) continue;
        for (listing.missing) |m| if (std.mem.eql(u8, m.name, named.name)) continue :entries;
        const e = named.entry;
        const location = e.path orelse joined: {
            if (e.repo) |repo| if (e.file) |file| break :joined try std.fs.path.join(arena, &.{ repo, file });
            continue;
        };
        const detail = for (listing.installed) |row| {
            if ((row.artifact != null or row.architecture != null) and row.kind == .generation and std.mem.eql(u8, row.files[0].path, location)) break try installedDetail(arena, row);
        } else std.fs.path.basename(location);
        try out.append(arena, .{ .name = named.name, .detail = detail });
    }
    for (listing.installed) |row| {
        const name = row.artifact orelse continue;
        // An entry of overrides locates nothing and leaves the index row in place.
        if (row.kind != .generation or registry.locator(name) != null) continue;
        if (row.files[0].role != .main or row.files[0].status == .mismatch) continue;
        try out.append(arena, .{ .name = name, .detail = try installedDetail(arena, row) });
    }
    return out.items;
}

fn installedDetail(arena: std.mem.Allocator, row: model_registry.Installed) ![]const u8 {
    return arena.print("{s} · {s} · {f}", .{ row.architecture orelse "?", row.quantization, values.size(row.size) });
}

/// A language model's name, architecture, quantization, and size: the
/// catalogue's when it pins the file, else its GGUF header's (the
/// quantization being the encoding that holds the most tensor bytes, the
/// name `general.name` or the file's).
fn describe(arena: std.mem.Allocator, io: std.Io, root: []const u8, registry: config.Models, name: []const u8) About {
    const path = paths.modelPath(arena, name, "", root, registry) catch return .{ .name = name };
    const size = shardSetDiskSize(arena, io, path);
    if (pinned(arena, root, path) orelse catalog.find(name)) |entry| return .{
        .name = entry.title,
        .architecture = entry.architecture,
        .quantization = entry.quantization,
        .size_bytes = size,
    };
    const stem = std.fs.path.stem(path);
    var set = inference.gguf.Set.open(arena, io, path, .{}) catch {
        var single = inference.gguf.open(arena, io, path, .{}) catch return .{ .name = stem, .size_bytes = size };
        defer single.deinit();
        return describeDocument(arena, single, stem, size);
    };
    defer set.deinit();
    return describeDocument(arena, set.document, stem, size);
}

fn describeDocument(arena: std.mem.Allocator, doc: inference.gguf.Document, stem: []const u8, size: u64) About {
    var best_id: ?u32 = null;
    var best_bytes: u64 = 0;
    var totals: std.AutoHashMapUnmanaged(u32, u64) = .empty;
    for (doc.tensors) |t| {
        const sum = totals.getOrPutValue(arena, t.encoding_id, 0) catch break;
        sum.value_ptr.* += t.bytes;
        if (sum.value_ptr.* > best_bytes) {
            best_bytes = sum.value_ptr.*;
            best_id = t.encoding_id;
        }
    }
    // A converter's leftover ("Hf") is no name: shorter than 4 is the file's.
    const general = doc.string("general.name");
    return .{
        .name = if (general) |g| if (g.len >= 4) (arena.dupe(u8, g) catch stem) else stem else stem,
        .architecture = if (doc.string("general.architecture")) |a| (arena.dupe(u8, a) catch null) else null,
        .quantization = if (best_id) |id| if (inference.encoding.layout(id)) |l| l.name else null else null,
        .size_bytes = size,
    };
}

/// The catalogue entry whose main file sits at `path`, read as
/// `<root>/models/<owner>/<repo>/<file>`.
fn pinned(arena: std.mem.Allocator, root: []const u8, path: []const u8) ?*const catalog.Artifact {
    const dir = std.fs.path.join(arena, &.{ root, "models" }) catch return null;
    if (!std.mem.startsWith(u8, path, dir) or path.len <= dir.len + 1) return null;
    const relative = path[dir.len + 1 ..];
    const owner_end = std.mem.indexOfScalar(u8, relative, '/') orelse return null;
    const repo_end = owner_end + 1 + (std.mem.indexOfScalar(u8, relative[owner_end + 1 ..], '/') orelse return null);
    const match = catalog.findFile(relative[0..repo_end], relative[repo_end + 1 ..]) orelse return null;
    return if (match.file.role == .main) match.artifact else null;
}

/// One request on the worker: open the model if needed, complete, and
/// deliver the events whole (`collected`) or as server-sent events
/// (`pipe`). It lives in the connection's arena, which the worker uses
/// while the connection task only waits or drains the pipe.
const Job = struct {
    item: gpu.Item = .{ .run = run },
    service: *Service,
    arena: std.mem.Allocator,
    request: wire.Request,
    peer: ?http.Peer,
    /// The latest start: a request still queued then is answered `timeout`.
    deadline: std.Io.Clock.Timestamp,
    id: []const u8,
    created: i64,
    collected: wire.Collector,
    pipe: ?Pipe = null,
    /// Set by the connection when its client is gone; the engine stops at
    /// the next layer boundary.
    cancel: std.atomic.Value(bool) = .init(false),
    started: std.atomic.Value(bool) = .init(false),
    /// The engine's progress, for keepalive comments: 0 none yet, 1
    /// prefill, 2 decode.
    phase: std.atomic.Value(u8) = .init(0),
    position: std.atomic.Value(usize) = .init(0),
    target: std.atomic.Value(usize) = .init(0),
    outcome: union(enum) { pending, done: language_mod.Language.Ran, failed: ApiError } = .pending,
    /// The model that ran, in `arena`.
    name: []const u8 = "",
    /// The streamed response's log line, written by the worker.
    note: []const u8 = "",
    /// For the request log, written by the worker with the note.
    effort: []const u8 = "",
    finish_reason: []const u8 = "",
    /// The response's finish, once the worker is done.
    finish: wire.FinishReason = .stop,
    web_rounds: usize = 0,
    /// The request's log fields, filled once the worker is done.
    fields: request_log.Fields = .{},
    /// Worker-only, while it runs: the chunk encoder and its scratch.
    io: std.Io = undefined,
    chunks: wire.ChunkWriter = undefined,
    scratch: std.heap.ArenaAllocator = undefined,
    /// Worker-only: this round's hosted calls (held back from the client),
    /// its text for the assistant message that carries them, every call in
    /// order, and the client's calls; the usage over every round; the
    /// hosted calls run; the text every round sent the client.
    hosted: std.ArrayList(Profile.ToolCall) = .empty,
    round_answer: std.ArrayList(u8) = .empty,
    round_reasoning: std.ArrayList(u8) = .empty,
    round_calls: std.ArrayList(RoundCall) = .empty,
    /// The round dropped a call that was cut off or did not parse.
    round_cut: bool = false,
    /// An empty round after hosted calls already ran once more.
    retried: bool = false,
    /// A round whose only call did not parse already ran once more.
    cut_retried: bool = false,
    /// Over every round, for the request log: calls dropped unrun and the
    /// last one's reason, and calls the profile read past a slip.
    cuts: usize = 0,
    cut_reason: []const u8 = "",
    repaired: usize = 0,
    client_calls: usize = 0,
    usage: wire.Usage = .{ .prompt = 0, .cached = 0, .completion = 0, .reasoning = 0 },
    web_calls: usize = 0,
    answers: std.ArrayList(u8) = .empty,
    /// Worker-only, with a stash: the conversation as the client sent it
    /// and its digest, the exchanges put back into it, where this request's
    /// own hosted rounds start, and the results of hosted calls that ran
    /// beside the client's in the last round.
    client_messages: []Profile.Message = &.{},
    client_counts: []const usize = &.{},
    chain: stash_mod.Chain = .{},
    spliced: usize = 0,
    exchange_start: usize = 0,
    last_results: ?[]const []const u8 = null,

    const RoundCall = struct { hosted: bool, name: []const u8, arguments: []const u8 };

    fn run(item: *gpu.Item, io: std.Io) gpu.Item.After {
        const self: *Job = @alignCast(@fieldParentPtr("item", item));
        self.started.store(true, .release);
        self.io = io;
        self.scratch = .init(self.service.language.gpa);
        defer self.scratch.deinit();
        defer if (self.pipe) |*pipe| pipe.close(io);
        const language = &self.service.language;
        if (self.cancel.load(.acquire)) {
            self.outcome = .{ .failed = .init(.bad_request, "cancelled", "the client closed the connection") };
            return .done;
        }
        language.ensure(io, self.request.model) catch |err| {
            self.fail(openFailure(self.arena, language, self.request.model orelse language.loaded.config.engine.model, err));
            return .done;
        };
        // Held across every hosted round: a drain between rounds may not close it.
        language.hold(io, true);
        defer language.hold(io, false);
        self.name = self.arena.dupe(u8, language.name.?) catch ""; // checked: `ensure` above succeeded, which names the loaded model
        var sink: completer_mod.Sink = .{ .context = self, .call = route };
        if (self.pipe != null) {
            self.chunks = .{ .id = self.id, .created = self.created, .model = self.name, .include_usage = self.request.include_usage };
            self.emit(ChunkStart{});
        }
        const observer: inference.observer.Observer = .{ .context = self, .check = check, .progress = progress };
        if (self.service.web != null) self.restore() catch {
            self.fail(.init(.internal_server_error, "internal", "out of memory"));
            return .done;
        };
        // The metered searches are allowed per request.
        if (self.service.web) |service| service.beginTurn();
        var round: usize = 1;
        const ran = while (true) : (round += 1) {
            self.hosted.clearRetainingCapacity();
            self.round_answer.clearRetainingCapacity();
            self.round_reasoning.clearRetainingCapacity();
            self.round_calls.clearRetainingCapacity();
            self.round_cut = false;
            self.client_calls = 0;
            const ran = self.complete(&sink, observer, round) catch |err| {
                self.fail(runFailure(self.arena, language, err));
                return .done;
            };
            const r = usageOf(ran);
            self.usage = .{ .prompt = self.usage.prompt + r.prompt, .cached = self.usage.cached + r.cached, .completion = self.usage.completion + r.completion, .reasoning = self.usage.reasoning + r.reasoning };
            if (self.unanswered(ran) and !self.retried) {
                // Same prompt: the session keeps what it can of the round.
                self.retried = true;
                if (self.request.seed) |seed| self.request.seed = seed +% 1;
                round -= 1;
                continue;
            }
            if (self.retriesCut(ran)) {
                // The cut call is gone with the round; the next seed writes
                // it again. Nothing of the round reached the client as answer.
                self.cut_retried = true;
                if (self.request.seed) |seed| self.request.seed = seed +% 1;
                round -= 1;
                continue;
            }
            if (ran.reply.outcome.stop != .eos or self.hosted.items.len == 0 or round == max_web_rounds) break ran;
            const results = self.runHosted() catch {
                self.fail(.init(.internal_server_error, "internal", "out of memory"));
                return .done;
            };
            // The client's own calls end the request; the hosted results
            // reach the model again through the stash.
            if (self.client_calls > 0) {
                self.last_results = results;
                break ran;
            }
            self.continueWith(results, round + 1 == max_web_rounds) catch {
                self.fail(.init(.internal_server_error, "internal", "out of memory"));
                return .done;
            };
        };
        const outcome = ran.reply.outcome;
        // Known before any failure, so the request log carries them on one.
        const effort_name = if (ran.minimal and ran.effort == .low) "minimal" else @tagName(ran.effort);
        self.effort = effort_name;
        self.web_rounds = round;
        if (outcome.stop == .failure) {
            self.fail(.init(.internal_server_error, "model_failed", "the completion failed on the GPU"));
            return .done;
        }
        // A call the model meant and wrote wrongly is neither an action nor
        // an answer; a call cut by the token budget stays a `length` finish.
        if (self.round_cut and self.round_calls.items.len == 0 and outcome.stop == .eos) {
            self.fail(.init(.internal_server_error, "malformed_tool_call", "the model wrote a tool call that does not parse; nothing ran"));
            return .done;
        }
        self.outcome = .{ .done = ran };
        // Only a cache: a request whose exchange cannot be kept still answers.
        if (self.web_calls > 0 and outcome.stop != .cancelled) self.record() catch {};
        const finish: wire.FinishReason = if (self.unanswered(ran)) .no_answer else wire.finishReason(outcome.stop, self.client_calls);
        self.finish = finish;
        const usage = self.usage;
        if (self.pipe != null and outcome.stop != .cancelled) self.emit(ChunkFinish{ .finish = finish, .usage = usage });
        self.finish_reason = if (outcome.stop == .cancelled) "cancelled" else @tagName(finish);
        self.note = self.arena.print("{s} {s}: {d} prompt ({d} reused), {d} generated, {s}{s}{s}{s}{s}{s}", .{
            self.name,
            effort_name,
            usage.prompt,
            usage.cached,
            usage.completion,
            if (outcome.stop == .cancelled) "cancelled" else @tagName(finish),
            if (self.pipe != null) ", streamed" else "",
            if (self.web_calls > 0) self.arena.print(", {d} web call{s} in {d} round{s}", .{ self.web_calls, if (self.web_calls == 1) "" else "s", round, if (round == 1) "" else "s" }) catch "" else "",
            if (self.spliced > 0) self.arena.print(", {d} web exchange{s} put back", .{ self.spliced, if (self.spliced == 1) "" else "s" }) catch "" else "",
            if (self.retried) ", empty answer retried" else "",
            if (self.cut_retried) ", malformed call retried" else "",
        }) catch "";
        return .done;
    }

    /// Whether this round ended the model's turn with nothing after the
    /// hosted calls it asked for.
    /// A round that ended with a call it could not parse and nothing else
    /// to act on is run once more, as `malformed_tool_call` advises a
    /// client to; only while no answer text has reached the client, which
    /// would otherwise hear it twice.
    fn retriesCut(self: *const Job, ran: language_mod.Language.Ran) bool {
        return cutRetryable(.{
            .stop = ran.reply.outcome.stop,
            .cut = self.round_cut,
            .calls = self.round_calls.items.len,
            .answer = self.round_answer.items,
            .retried = self.cut_retried,
        });
    }

    fn unanswered(self: *const Job, ran: language_mod.Language.Ran) bool {
        return emptyAfterHosted(.{
            .stop = ran.reply.outcome.stop,
            .web_calls = self.web_calls,
            .hosted = self.hosted.items.len,
            .client_calls = self.client_calls,
            .cut = self.round_cut,
            .answer = self.round_answer.items,
        });
    }

    /// The conversation with the stashed exchanges its assistant messages
    /// match put back (stash.zig); the client's own is kept for `complete`.
    fn restore(self: *Job) std.mem.Allocator.Error!void {
        self.client_messages = self.request.messages;
        self.client_counts = self.request.media_counts;
        const restored = try stash_mod.restore(&self.service.stash, self.arena, &self.request, nowSeconds(self.io));
        self.chain = restored.chain;
        self.spliced = restored.spliced;
        self.exchange_start = self.request.messages.len;
    }

    /// One completion. A first round that does not fit with the exchanges
    /// put back runs again on the client's conversation alone: a splice
    /// never fails a request that would succeed without it.
    fn complete(self: *Job, sink: *completer_mod.Sink, observer: inference.observer.Observer, round: usize) !language_mod.Language.Ran {
        const language = &self.service.language;
        return language.run(self.io, self.arena, self.request, sink, observer) catch |err| {
            const e: anyerror = err;
            const overflowed = e == error.ContextFull or e == error.LimitExceeded or e == error.InvalidConversation;
            if (round > 1 or self.spliced == 0 or !overflowed) return err;
            self.request.messages = self.client_messages;
            self.request.media_counts = self.client_counts;
            self.spliced = 0;
            self.exchange_start = self.client_messages.len;
            return language.run(self.io, self.arena, self.request, sink, observer);
        };
    }

    /// Stashes what the model saw beyond the client's conversation, keyed by
    /// that conversation and the message the client received.
    fn record(self: *Job) std.mem.Allocator.Error!void {
        const kept = try keptExchange(self.arena, self.request.messages, self.exchange_start, .{
            .calls = self.round_calls.items,
            .answer = self.round_answer.items,
            .reasoning = self.round_reasoning.items,
            .results = self.last_results,
        });
        const reply: Profile.Message = .{ .role = .assistant, .content = try wire.validUtf8(self.arena, self.answers.items), .tool_calls = kept.client };
        try stash_mod.record(&self.service.stash, self.arena, self.chain, reply, kept.exchange, nowSeconds(self.io));
    }

    /// Runs this round's hosted calls on the worker, reporting each as it
    /// finishes. The wait lets queued short GPU items run and stops for a
    /// client that left. Returns the text each call's tool message carries.
    fn runHosted(self: *Job) std.mem.Allocator.Error![]const []const u8 {
        const service = self.service.web.?; // checked: hosted calls run only when the request enabled them, which needs the service
        const texts = try self.arena.alloc([]const u8, self.hosted.items.len);
        const beat: web.Beat = .{ .context = self, .call = webBeat };
        for (self.hosted.items, texts) |call, *text| {
            // Streamed, the client hears of the call before its wait.
            if (self.pipe != null) self.emit(wire.Collector.WebCall{ .name = call.name, .arguments = call.arguments, .status = .started });
            const rendered: web.tools.Rendered = if (self.request.web.runs(call.name))
                (try web.tools.run(service, self.arena, call.name, call.arguments, self.request.web.context, web.tools.max_page_chars, beat)).? // checked: `runs` admits only the hosted tools' names, which `run` always answers
            else
                .{ .text = try self.arena.print("{s} is not a tool in this request; use the tools listed", .{call.name}), .is_error = true };
            text.* = rendered.text;
            const report: wire.Collector.WebCall = .{
                .name = call.name,
                .arguments = call.arguments,
                .summary = if (rendered.is_error) rendered.text else rendered.summary orelse "",
                .is_error = rendered.is_error,
                .text = if (self.request.web_text) rendered.text else null,
            };
            if (self.pipe != null) self.emit(report) else try self.collected.web_calls.append(self.arena, report);
            self.web_calls += 1;
        }
        return texts;
    }

    /// The conversation for the next round (`extendForHosted`).
    fn continueWith(self: *Job, texts: []const []const u8, last: bool) std.mem.Allocator.Error!void {
        try extendForHosted(self.arena, &self.request, self.hosted.items, self.round_answer.items, self.round_reasoning.items, texts, last);
    }

    /// The beat of a hosted call's wait, on the worker: short GPU items
    /// queued meanwhile run now; a client that left cancels the call.
    fn webBeat(context: *anyopaque) bool {
        const self: *Job = @ptrCast(@alignCast(context));
        self.service.executor.runShort(self.io);
        return self.cancel.load(.acquire);
    }

    /// Every event of a round: a hosted call is held back to run here, any
    /// other goes to the client, whole or streamed.
    fn route(context: *anyopaque, event: inference.events.Event) anyerror!void {
        const self: *Job = @ptrCast(@alignCast(context));
        switch (event) {
            .tool_call => |call| {
                if (call.repaired) self.repaired += 1;
                const hosted = wire.holds(self.request, call.name);
                const name = try self.arena.dupe(u8, call.name);
                const arguments = try self.arena.dupe(u8, call.arguments);
                try self.round_calls.append(self.arena, .{ .hosted = hosted, .name = name, .arguments = arguments });
                if (hosted) {
                    try self.hosted.append(self.arena, .{ .id = 0, .name = name, .arguments = arguments });
                    return;
                }
                self.client_calls += 1;
            },
            .answer => |text| {
                try self.round_answer.appendSlice(self.arena, text);
                try self.answers.appendSlice(self.arena, text);
            },
            .thinking => |text| try self.round_reasoning.appendSlice(self.arena, text),
            .tool_cut => |cut| {
                self.round_cut = true;
                self.cuts += 1;
                self.cut_reason = @tagName(cut.reason);
            },
            else => {},
        }
        if (self.pipe != null) self.emit(event) else try self.collected.send(event);
    }

    /// A failure: the response's error, or in a stream an error line.
    fn fail(self: *Job, err: ApiError) void {
        self.outcome = .{ .failed = err };
        self.note = http.noteOf(self.arena, err);
        if (self.pipe != null) self.emit(err);
    }

    const ChunkStart = struct {};
    const ChunkFinish = struct { finish: wire.FinishReason, usage: wire.Usage };

    /// Encodes one piece of the stream and hands it to the connection. A
    /// consumer that has gone cancels the completion instead of failing
    /// it: the engine stops at its next layer boundary.
    fn emit(self: *Job, piece: anytype) void {
        if (self.cancel.load(.acquire)) return;
        defer _ = self.scratch.reset(.retain_capacity);
        const scratch = self.scratch.allocator();
        var out: std.Io.Writer.Allocating = .init(scratch);
        const encoded = switch (@TypeOf(piece)) {
            ChunkStart => self.chunks.start(&out.writer),
            ChunkFinish => self.chunks.finish(&out.writer, piece.finish, piece.usage),
            ApiError => wire.writeStreamError(&out.writer, piece),
            wire.Collector.WebCall => self.chunks.webCall(&out.writer, scratch, piece),
            inference.events.Event => self.chunks.event(&out.writer, scratch, piece, if (piece == .tool_call) wire.newId(scratch, self.io, "call_") catch "call_0" else ""),
            else => @compileError("not a stream piece"),
        };
        encoded catch return;
        if (out.written().len == 0) return;
        self.pipe.?.write(self.io, out.written()) catch self.cancel.store(true, .release); // checked: every `emit` call checks `pipe` first
    }

    fn check(context: *anyopaque) anyerror!void {
        const self: *Job = @ptrCast(@alignCast(context));
        if (self.cancel.load(.acquire)) return error.Cancelled;
    }

    fn progress(context: *anyopaque, p: inference.observer.Progress) anyerror!void {
        const self: *Job = @ptrCast(@alignCast(context));
        self.position.store(p.position, .release);
        self.target.store(p.target, .release);
        self.phase.store(@as(u8, @backingInt(p.phase)) + 1, .release);
        // A step boundary: decisions queued meanwhile run now rather than
        // after the whole generation. Each model has its own Metal queue
        // and buffers, so they touch nothing this generation holds.
        self.service.executor.runShort(self.io);
    }

    /// The connection's side of a whole response: wait, looking at the
    /// client every second. A client that has gone cancels the run (or
    /// withdraws it, not yet started); a request still queued at its
    /// deadline is withdrawn.
    fn waitWhole(self: *Job, io: std.Io) enum { done, timed_out, gone } {
        const executor = self.service.executor;
        while (!executor.poll(io, &self.item, fromNow(io, poll_ms))) {
            if (self.peer) |peer| if (peer.gone()) {
                self.cancel.store(true, .release);
                if (executor.withdraw(io, &self.item)) return .gone;
            };
            if (!self.started.load(.acquire) and pastDeadline(io, self.deadline) and executor.withdraw(io, &self.item)) return .timed_out;
        }
        return .done;
    }

    /// The connection's side of a stream: drain the pipe into the body,
    /// send a comment when it has been silent for `keepalive_ms`, and stop
    /// the run when the client goes. Returns once the worker has let go of
    /// the job.
    fn writeStream(context: *anyopaque, io: std.Io, body: *http.Body) bool {
        const self: *Job = @ptrCast(@alignCast(context));
        defer self.release(io);
        var buffer: [16 * 1024]u8 = undefined;
        var quiet_since = std.Io.Clock.awake.now(io);
        while (true) {
            if (self.peer) |peer| if (peer.gone()) return self.abandon(io);
            const taken = self.pipe.?.take(io, &buffer, fromNow(io, poll_ms)) catch return self.abandon(io); // checked: `writeStream` is installed only for a streamed job, which has a pipe
            switch (taken) {
                .closed => return true,
                .data => |bytes| {
                    body.send(bytes) catch return self.abandon(io);
                    quiet_since = std.Io.Clock.awake.now(io);
                },
                .timeout => {
                    if (!self.started.load(.acquire) and pastDeadline(io, self.deadline) and self.service.executor.withdraw(io, &self.item)) {
                        // Never started: the error line is the connection's to write.
                        var line: [512]u8 = undefined;
                        var out: std.Io.Writer = .fixed(&line);
                        const err: ApiError = .init(http.overloaded, "timeout", timeoutMessage(self.arena, self.service.timeout_ns));
                        self.note = http.noteOf(self.arena, err);
                        wire.writeStreamError(&out, err) catch {};
                        body.send(out.buffered()) catch {};
                        return true;
                    }
                    if (quiet_since.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds() >= keepalive_ms) {
                        body.send(self.keepalive(&buffer)) catch return self.abandon(io);
                        quiet_since = std.Io.Clock.awake.now(io);
                    }
                },
            }
        }
    }

    /// An SSE comment saying where the request stands; parsers ignore it.
    fn keepalive(self: *Job, buffer: []u8) []const u8 {
        if (!self.started.load(.acquire)) return ": queued\n\n";
        return switch (self.phase.load(.acquire)) {
            1 => std.fmt.bufPrint(buffer, ": prefill {d}/{d}\n\n", .{ self.position.load(.acquire), self.target.load(.acquire) }) catch ": prefill\n\n",
            2 => std.fmt.bufPrint(buffer, ": generating {d}\n\n", .{self.position.load(.acquire)}) catch ": generating\n\n",
            else => ": starting\n\n",
        };
    }

    fn abandon(self: *Job, io: std.Io) bool {
        self.cancel.store(true, .release);
        self.pipe.?.abandon(io); // checked: called only from `writeStream`
        if (self.note.len == 0) self.note = "cancelled: the client closed the connection";
        return false;
    }

    /// Waits until the worker can no longer touch the job (or takes it back
    /// unstarted), then frees the pipe.
    fn release(self: *Job, io: std.Io) void {
        const executor = self.service.executor;
        if (!executor.withdraw(io, &self.item)) {
            while (!executor.poll(io, &self.item, fromNow(io, poll_ms))) {}
        }
        self.pipe.?.deinit(self.service.language.gpa); // checked: called only from `writeStream`
    }

    fn streamNote(context: *anyopaque) []const u8 {
        const self: *Job = @ptrCast(@alignCast(context));
        self.logTo(self.fields);
        return self.note;
    }

    /// The request log's fields; only once the worker can no longer touch
    /// the job.
    fn logTo(self: *const Job, fields: request_log.Fields) void {
        if (self.name.len > 0) fields.text("model", self.name);
        if (self.effort.len > 0) fields.text("effort", self.effort);
        fields.flag("stream", self.pipe != null);
        const failed = switch (self.outcome) {
            .failed => |err| err,
            else => null,
        };
        if (failed) |err| fields.fail(err);
        if (self.cuts > 0) {
            fields.int("tool_cuts", self.cuts);
            fields.text("tool_cut_reason", self.cut_reason);
        }
        if (self.cut_retried) fields.flag("cut_retried", true);
        if (self.repaired > 0) fields.int("tool_calls_repaired", self.repaired);
        if (self.finish_reason.len == 0 and (failed == null or self.effort.len == 0)) return;
        fields.int("prompt_tokens", self.usage.prompt);
        fields.int("cached_tokens", self.usage.cached);
        fields.int("completion_tokens", self.usage.completion);
        if (self.finish_reason.len > 0) fields.text("finish_reason", self.finish_reason);
        if (self.web_calls > 0) {
            fields.int("web_calls", self.web_calls);
            fields.int("web_rounds", self.web_rounds);
        }
        if (self.spliced > 0) fields.int("web_restored", self.spliced);
    }
};

const Round = struct {
    stop: inference.engine.StopReason,
    web_calls: usize,
    hosted: usize,
    client_calls: usize,
    cut: bool,
    answer: []const u8,
};

/// A round that left the client with no answer after hosted calls ran: the
/// model stopped of its own accord, with no text and no call to act on.
const CutRound = struct { stop: inference.engine.StopReason, cut: bool, calls: usize, answer: []const u8, retried: bool };

fn cutRetryable(round: CutRound) bool {
    return round.cut and round.calls == 0 and round.stop == .eos and !round.retried and
        std.mem.trim(u8, round.answer, " \t\r\n").len == 0;
}

fn emptyAfterHosted(round: Round) bool {
    return round.stop == .eos and round.web_calls > 0 and round.hosted == 0 and round.client_calls == 0 and !round.cut and
        std.mem.trim(u8, round.answer, " \t\r\n").len == 0;
}

/// A request's last round, as `keptExchange` reads it.
const LastRound = struct {
    calls: []const Job.RoundCall,
    answer: []const u8,
    reasoning: []const u8,
    /// The hosted calls' results when they ran beside the client's calls;
    /// null when the round's hosted calls never ran.
    results: ?[]const []const u8,
};

/// What a request's completions saw beyond the client's conversation: the
/// hosted rounds `extendForHosted` appended to `messages` from `start` on,
/// then the last round's assistant message (the client's calls with id 0)
/// and the results of the hosted calls in it that ran. `client` is the
/// client's calls as the response sent them.
fn keptExchange(arena: std.mem.Allocator, messages: []const Profile.Message, start: usize, last: LastRound) std.mem.Allocator.Error!struct { exchange: []const Profile.Message, client: []const Profile.ToolCall } {
    var exchange: std.ArrayList(Profile.Message) = .empty;
    try exchange.appendSlice(arena, messages[start..]);
    var next_id = nextId(messages);
    var calls: std.ArrayList(Profile.ToolCall) = .empty;
    var client: std.ArrayList(Profile.ToolCall) = .empty;
    for (last.calls) |call| {
        if (call.hosted and last.results == null) continue;
        try calls.append(arena, .{ .id = if (call.hosted) next_id else 0, .name = call.name, .arguments = call.arguments });
        if (call.hosted) next_id += 1 else try client.append(arena, .{ .id = 0, .name = try wire.validUtf8(arena, call.name), .arguments = try wire.validUtf8(arena, call.arguments) });
    }
    try exchange.append(arena, .{ .role = .assistant, .content = last.answer, .reasoning_content = last.reasoning, .tool_calls = calls.items });
    if (last.results) |texts| {
        var k: usize = 0;
        for (calls.items) |call| if (call.id != 0) {
            try exchange.append(arena, .{ .role = .tool, .content = texts[k], .tool_call_id = call.id });
            k += 1;
        };
    }
    return .{ .exchange = exchange.items, .client = client.items };
}

/// The first call id past every one `messages` uses.
fn nextId(messages: []const Profile.Message) u32 {
    var next_id: u32 = 1;
    for (messages) |message| {
        for (message.tool_calls) |call| next_id = @max(next_id, call.id + 1);
        if (message.tool_call_id) |id| next_id = @max(next_id, id + 1);
    }
    return next_id;
}

fn nowSeconds(io: std.Io) i64 {
    return std.Io.Clock.awake.now(io).toSeconds();
}

/// Extends `request` for the round after hosted calls: the round's
/// assistant message carrying `hosted` (numbered past every id the
/// conversation uses), then one tool message per result in `texts`. A
/// `last` round runs without the hosted definitions.
fn extendForHosted(arena: std.mem.Allocator, request: *wire.Request, hosted: []const Profile.ToolCall, answer: []const u8, reasoning: []const u8, texts: []const []const u8, last: bool) std.mem.Allocator.Error!void {
    const old = request.messages;
    const next_id = nextId(old);
    const calls = try arena.alloc(Profile.ToolCall, hosted.len);
    for (hosted, calls, 0..) |call, *numbered, i| numbered.* = .{ .id = next_id + @as(u32, @intCast(i)), .name = call.name, .arguments = call.arguments }; // checked: at most the hosted calls of one turn
    const messages = try arena.alloc(Profile.Message, old.len + 1 + calls.len);
    @memcpy(messages[0..old.len], old);
    messages[old.len] = .{ .role = .assistant, .content = try arena.dupe(u8, answer), .reasoning_content = try arena.dupe(u8, reasoning), .tool_calls = calls };
    for (calls, texts, messages[old.len + 1 ..]) |call, text, *message| message.* = .{ .role = .tool, .content = text, .tool_call_id = call.id };
    const counts = try arena.alloc(usize, messages.len);
    @memcpy(counts[0..old.len], request.media_counts);
    @memset(counts[old.len..], 0);
    request.messages = messages;
    request.media_counts = counts;
    if (last) {
        var kept: std.ArrayList(Profile.ToolDefinition) = .empty;
        for (request.tools) |tool| if (!request.web.runs(tool.name)) try kept.append(arena, tool);
        request.tools = kept.items;
    }
}

fn fromNow(io: std.Io, ms: i64) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromMilliseconds(ms), .clock = .awake });
}

fn pastDeadline(io: std.Io, deadline: std.Io.Clock.Timestamp) bool {
    return std.Io.Clock.Timestamp.now(io, deadline.clock).compare(.gte, deadline);
}

fn timeoutMessage(arena: std.mem.Allocator, timeout_ns: u64) []const u8 {
    return arena.print("overloaded: waited {d} s for the GPU without starting (timeout)", .{timeout_ns / std.time.ns_per_s}) catch "timeout";
}

fn usageOf(ran: language_mod.Language.Ran) wire.Usage {
    const reply = ran.reply;
    return .{
        .prompt = reply.prompt_tokens,
        .cached = reply.reused_tokens,
        .completion = reply.outcome.timing.generated_tokens,
        .reasoning = reply.outcome.reasoning_tokens,
    };
}

fn respond(arena: std.mem.Allocator, io: std.Io, job: *const Job) !http.Response {
    const call_ids = try arena.alloc([]const u8, job.collected.calls.items.len);
    for (call_ids) |*id| id.* = try wire.newId(arena, io, "call_");
    var out: std.Io.Writer.Allocating = .init(arena);
    try wire.writeResponse(&out.writer, arena, &job.collected, .{
        .id = job.id,
        .created = job.created,
        .model = job.name,
        .finish = job.finish,
        .usage = job.usage,
        .call_ids = call_ids,
    });
    return .{ .body = out.written(), .note = job.note };
}

fn gib(bytes: u64) f64 {
    return @as(f64, @floatFromInt(bytes)) / (1 << 30);
}

fn refuse(arena: std.mem.Allocator, status: std.http.Status, code: []const u8, message: []const u8, param: ?[]const u8) http.Response {
    var err: ApiError = .init(status, code, message);
    err.param = param;
    return .fromError(arena, err);
}

fn apiError(arena: std.mem.Allocator, status: std.http.Status, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) ApiError {
    var err: ApiError = .init(status, code, arena.print(format, args) catch code);
    err.param = param;
    return err;
}

/// The kind of a model that is not a language model, from the registry or the catalogue.
fn kindOf(language: *const language_mod.Language, name: []const u8) catalog.ModelKind {
    if (language.loaded.config.models.locator(name)) |entry| return entry.kind orelse .generation;
    if (catalog.find(name)) |entry| return entry.kind;
    return .decision;
}

fn openFailure(arena: std.mem.Allocator, language: *const language_mod.Language, name: []const u8, err: anyerror) ApiError {
    return switch (err) {
        error.ModelNotFound => apiError(arena, .not_found, "model_not_found", "model", "{s} is not a pulled language model (`nuclis model ls` lists them, `GET /v1/models` the runnable ones)", .{name}),
        error.NotALanguageModel => switch (kindOf(language, name)) {
            .embedding => apiError(arena, .bad_request, "not_a_language_model", "model", "{s} is an embedding model; it answers no chat", .{name}),
            .speech => apiError(arena, .bad_request, "not_a_language_model", "model", "{s} is a speech model; POST /v1/audio/speech runs it", .{name}),
            .transcription => apiError(arena, .bad_request, "not_a_language_model", "model", "{s} is a transcription model; POST /v1/audio/transcriptions runs it", .{name}),
            .decision, .generation => apiError(arena, .bad_request, "not_a_language_model", "model", "{s} is a decision model; POST /v1/decisions runs it", .{name}),
        },
        error.ModelTooLarge => apiError(arena, .bad_request, "model_too_large", "model", "{s} needs about {d:.1} GiB (its weights and cache.memory_bytes) and the server's budget is {d:.1} GiB (serve.memory_bytes, --memory)", .{ name, gib(language.needed), gib(if (language.budget) |b| b.limit else 0) }),
        error.Pinned => apiError(arena, http.overloaded, "busy", "model", "overloaded: {s} needs memory a running request holds; retry shortly", .{name}),
        else => apiError(arena, .internal_server_error, "model_failed", "model", "{s} did not open: {s}", .{ name, @errorName(err) }),
    };
}

fn runFailure(arena: std.mem.Allocator, language: *language_mod.Language, err: anyerror) ApiError {
    return switch (err) {
        error.ContextFull => if (language.completer.overflow) |o|
            apiError(arena, .bad_request, "context_length_exceeded", "messages", "the conversation needs {d} tokens and the window holds {d}", .{ o.needed, o.capacity })
        else
            apiError(arena, .bad_request, "context_length_exceeded", "messages", "the conversation does not fit the window", .{}),
        error.ImagesUnsupported => apiError(arena, .bad_request, "images_unsupported", "messages", "this model has no image projector pulled; `nuclis model pull <name> --with mmproj` fetches it", .{}),
        error.ModelTooLarge => apiError(arena, .bad_request, "model_too_large", "messages", "this model and its image projector need more memory than the server's budget allows (serve.memory_bytes, --memory)", .{}),
        error.Pinned => apiError(arena, http.overloaded, "busy", "messages", "overloaded: the image projector needs memory a running request holds; retry shortly", .{}),
        error.InvalidSamplingOptions => apiError(arena, .bad_request, "invalid_request", null, "the sampling options are out of range for this model", .{}),
        error.InvalidConversation, error.UnsupportedContent, error.LimitExceeded, error.InvalidUtf8 => apiError(arena, .bad_request, "invalid_request", "messages", "the model's template cannot render this conversation ({s})", .{@errorName(err)}),
        error.MalformedImage, error.UnsupportedImageFormat, error.ImageTooLarge => apiError(arena, .bad_request, "invalid_request", "messages", "an image could not be decoded ({s})", .{@errorName(err)}),
        error.AudioUnsupported => apiError(arena, .bad_request, "audio_unsupported", "messages", "this model hears no audio: only Gemma 4 E4B with its projector pulled (`nuclis model pull <name> --with mmproj`) does", .{}),
        error.AudioTooLong => apiError(arena, .bad_request, "input_too_long", clipParam(arena, language), "a clip is at most {d} s (Google's processor's bound); send a longer recording in pieces", .{inference.engine.max_audio_seconds}),
        error.AudioTooShort => apiError(arena, .bad_request, "invalid_audio", clipParam(arena, language), "a clip is shorter than 10 ms", .{}),
        error.UnsupportedAudioFormat, error.AudioTooLarge => apiError(arena, .bad_request, "invalid_audio", clipParam(arena, language), "not audio nuclis can read ({s})", .{inference.media.audio.readable}),
        error.OutOfMemory => apiError(arena, .internal_server_error, "internal", null, "out of memory", .{}),
        else => apiError(arena, .internal_server_error, "model_failed", null, "the completion failed: {s}", .{@errorName(err)}),
    };
}

/// `messages[i]` for the message whose clip failed, else `messages`.
fn clipParam(arena: std.mem.Allocator, language: *const language_mod.Language) []const u8 {
    const i = language.failed_clip orelse return "messages";
    return arena.print("messages[{d}]", .{i}) catch "messages";
}

test {
    _ = wire;
    _ = stash_mod;
}

test "a file the catalogue pins is found by its place in the models directory" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const qwen = catalog.find("qwen4-35b-a3b").?;
    const main = try std.fs.path.join(arena, &.{ "/r/models", qwen.repo, qwen.main().path });
    try std.testing.expectEqual(qwen, pinned(arena, "/r", main).?);
    const companion = try std.fs.path.join(arena, &.{ "/r/models", qwen.repo, qwen.companion(.mmproj).?.path });
    try std.testing.expect(pinned(arena, "/r", companion) == null);
    try std.testing.expect(pinned(arena, "/r", "/elsewhere/x.gguf") == null);
    try std.testing.expect(pinned(arena, "/r", "/r/models/owner/repo/unknown.gguf") == null);
}

test "an entry of overrides on an index name keeps the index row runnable" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const files = [_]model_registry.InstalledFile{.{ .role = .main, .path = "o/r/m.gguf", .size = 1, .status = .present }};
    const installed = [_]model_registry.Installed{.{ .name = "inkling-2-mini", .kind = .generation, .artifact = "inkling-2-mini", .quantization = "Q4_K", .runnable = true, .size = 1, .files = &files }};
    const listing: model_registry.Listing = .{ .models_dir = "/r/models", .total_bytes = 1, .installed = &installed, .without_sidecar = &.{}, .available = 0, .outside_layout = 0 };
    const sparse: config.Models = .{ .entries = &.{.{ .name = "inkling-2-mini", .entry = .{ .ctx_size = 4096 } }} };
    const runnable = try runnableModels(arena, listing, sparse);
    try std.testing.expectEqual(@as(usize, 1), runnable.len);
    try std.testing.expectEqualStrings("inkling-2-mini", runnable[0].name);
}

test "a failed request's log line names its error, effort, and tokens" {
    // Only the fields `logTo` reads are set.
    var job: Job = .{ .service = undefined, .arena = undefined, .request = undefined, .peer = null, .deadline = undefined, .id = "", .created = 0, .collected = undefined };
    job.name = "gemma-4-e4b-qat";
    job.effort = "low";
    job.usage = .{ .prompt = 2126, .cached = 1091, .completion = 260, .reasoning = 0 };
    job.outcome = .{ .failed = .init(.internal_server_error, "malformed_tool_call", "the model wrote a tool call that does not parse; nothing ran") };
    job.cuts = 2;
    job.cut_reason = "malformed";
    job.cut_retried = true;
    var record: request_log.Record = .init(std.testing.io);
    job.logTo(.{ .record = &record });
    const fields = record.fields[0..record.count];
    var seen: usize = 0;
    for (fields) |field| {
        if (std.mem.eql(u8, field.name, "error")) {
            try std.testing.expectEqualStrings("malformed_tool_call", field.value.text);
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "effort")) {
            try std.testing.expectEqualStrings("low", field.value.text);
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "completion_tokens")) {
            try std.testing.expectEqual(@as(i64, 260), field.value.int);
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "tool_cuts")) {
            try std.testing.expectEqual(@as(i64, 2), field.value.int);
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "tool_cut_reason")) {
            try std.testing.expectEqualStrings("malformed", field.value.text);
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "cut_retried")) {
            seen += 1;
        } else if (std.mem.eql(u8, field.name, "finish_reason")) return error.TestUnexpectedResult;
    }
    try std.testing.expectEqual(@as(usize, 6), seen);
}

test "a round whose only call did not parse runs once more, while no answer has reached the client" {
    const cut: CutRound = .{ .stop = .eos, .cut = true, .calls = 0, .answer = " \n", .retried = false };
    try std.testing.expect(cutRetryable(cut));
    var other = cut;
    other.retried = true;
    try std.testing.expect(!cutRetryable(other));
    other = cut;
    other.answer = "Let me check.";
    try std.testing.expect(!cutRetryable(other));
    other = cut;
    other.calls = 1;
    try std.testing.expect(!cutRetryable(other));
    other = cut;
    other.cut = false;
    try std.testing.expect(!cutRetryable(other));
    other = cut;
    other.stop = .token_budget;
    try std.testing.expect(!cutRetryable(other));
}

test "an empty round counts only after hosted calls, with nothing else to act on" {
    const empty: Round = .{ .stop = .eos, .web_calls = 1, .hosted = 0, .client_calls = 0, .cut = false, .answer = " \n" };
    try std.testing.expect(emptyAfterHosted(empty));
    var other = empty;
    other.web_calls = 0;
    try std.testing.expect(!emptyAfterHosted(other));
    other = empty;
    other.answer = "It rained.";
    try std.testing.expect(!emptyAfterHosted(other));
    other = empty;
    other.hosted = 1;
    try std.testing.expect(!emptyAfterHosted(other));
    other = empty;
    other.client_calls = 1;
    try std.testing.expect(!emptyAfterHosted(other));
    other = empty;
    other.cut = true;
    try std.testing.expect(!emptyAfterHosted(other));
    other = empty;
    other.stop = .token_budget;
    try std.testing.expect(!emptyAfterHosted(other));
}

test "a hosted round extends the conversation with its calls and results, numbered past the client's" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var problem: wire.Problem = .{};
    var request = try wire.parseWith(arena,
        \\{"messages": [
        \\  {"role": "user", "content": "look"},
        \\  {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        \\  {"role": "tool", "tool_call_id": "c1", "content": "data"}],
        \\ "tools": [{"type": "web_search"}, {"type": "function", "function": {"name": "read"}}]}
    , &problem, .{ .web = true });
    const hosted = [_]Profile.ToolCall{.{ .id = 0, .name = "web_search", .arguments = "{\"query\":\"zig\"}" }};
    try extendForHosted(arena, &request, &hosted, "Searching.", "why", &.{"1. Zig — https://ziglang.org/"}, false);
    try std.testing.expectEqual(@as(usize, 5), request.messages.len);
    try std.testing.expectEqual(@as(usize, 5), request.media_counts.len);
    const assistant = request.messages[3];
    try std.testing.expectEqual(Profile.Role.assistant, assistant.role);
    try std.testing.expectEqualStrings("Searching.", assistant.content);
    try std.testing.expectEqualStrings("why", assistant.reasoning_content);
    try std.testing.expectEqual(@as(u32, 2), assistant.tool_calls[0].id);
    try std.testing.expectEqual(@as(?u32, 2), request.messages[4].tool_call_id);
    try std.testing.expectEqualStrings("1. Zig — https://ziglang.org/", request.messages[4].content);
    try std.testing.expectEqual(@as(usize, 2), request.tools.len);

    try extendForHosted(arena, &request, &hosted, "", "", &.{"again"}, true);
    try std.testing.expectEqual(@as(u32, 3), request.messages[5].tool_calls[0].id);
    try std.testing.expectEqual(@as(usize, 1), request.tools.len);
    try std.testing.expectEqualStrings("read", request.tools[0].name);
}

test "a request's hosted rounds reach the client's next requests through the stash, turn after turn" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var stash: stash_mod.Stash = .{ .gpa = std.testing.allocator };
    defer stash.deinit();
    var problem: wire.Problem = .{};
    const tools =
        \\ "tools": [{"type": "web_search"}, {"type": "function", "function": {"name": "save_note"}}]}
    ;

    // Turn 1: a search round, then an answer.
    var first = try wire.parseWith(arena, "{\"messages\": [{\"role\": \"user\", \"content\": \"What is Zig?\"}]," ++ tools, &problem, .{ .web = true });
    const one = try stash_mod.restore(&stash, arena, &first, 0);
    const start = first.messages.len;
    const search = [_]Profile.ToolCall{.{ .id = 0, .name = "web_search", .arguments = "{\"query\":\"zig\"}" }};
    try extendForHosted(arena, &first, &search, "Searching. ", "", &.{"1. Zig — https://ziglang.org/"}, false);
    const answered = try keptExchange(arena, first.messages, start, .{ .calls = &.{}, .answer = "A language.", .reasoning = "", .results = null });
    try std.testing.expectEqual(@as(usize, 3), answered.exchange.len);
    try stash_mod.record(&stash, arena, one.chain, .{ .role = .assistant, .content = "Searching. A language." }, answered.exchange, 0);

    // Turn 2 resends the answer: the search comes back. This round fetches
    // and calls the client's save_note; a search queued last never ran.
    var second = try wire.parseWith(arena,
        \\{"messages": [{"role": "user", "content": "What is Zig?"},
        \\  {"role": "assistant", "content": "Searching. A language."},
        \\  {"role": "user", "content": "Save its homepage."}],
    ++ tools, &problem, .{ .web = true });
    const two = try stash_mod.restore(&stash, arena, &second, 1);
    try std.testing.expectEqual(@as(usize, 1), two.spliced);
    try std.testing.expectEqual(@as(usize, 5), second.messages.len);
    const calls = [_]Job.RoundCall{
        .{ .hosted = true, .name = "web_fetch", .arguments = "{\"url\":\"https://ziglang.org/\"}" },
        .{ .hosted = false, .name = "save_note", .arguments = "{\"url\":\"https://ziglang.org/\"}" },
    };
    const mixed = try keptExchange(arena, second.messages, second.messages.len, .{ .calls = &calls, .answer = "", .reasoning = "", .results = &.{"# Zig"} });
    try std.testing.expectEqual(@as(usize, 2), mixed.exchange.len);
    try std.testing.expectEqual(@as(usize, 1), mixed.client.len);
    try stash_mod.record(&stash, arena, two.chain, .{ .role = .assistant, .content = "", .tool_calls = mixed.client }, mixed.exchange, 1);

    // Turn 3 resends both turns: both exchanges come back, ids apart.
    var third = try wire.parseWith(arena,
        \\{"messages": [{"role": "user", "content": "What is Zig?"},
        \\  {"role": "assistant", "content": "Searching. A language."},
        \\  {"role": "user", "content": "Save its homepage."},
        \\  {"role": "assistant", "content": null, "tool_calls": [{"id": "call_n", "type": "function", "function": {"name": "save_note", "arguments": "{\"url\":\"https://ziglang.org/\"}"}}]},
        \\  {"role": "tool", "tool_call_id": "call_n", "content": "saved"}],
    ++ tools, &problem, .{ .web = true });
    const three = try stash_mod.restore(&stash, arena, &third, 2);
    try std.testing.expectEqual(@as(usize, 2), three.spliced);
    const m = third.messages;
    try std.testing.expectEqual(@as(usize, 8), m.len);
    try std.testing.expectEqualStrings("web_search", m[1].tool_calls[0].name);
    try std.testing.expectEqualStrings("A language.", m[3].content);
    try std.testing.expectEqualStrings("web_fetch", m[5].tool_calls[0].name);
    try std.testing.expectEqualStrings("# Zig", m[6].content);
    try std.testing.expectEqualStrings("saved", m[7].content);
    try std.testing.expectEqual(m[5].tool_calls[1].id, m[7].tool_call_id.?);
    try Profile.validate(arena, m, third.tools, .{});

    // A last round whose hosted calls never ran keeps only the client's.
    const unran = try keptExchange(arena, second.messages, second.messages.len, .{ .calls = &calls, .answer = "", .reasoning = "", .results = null });
    try std.testing.expectEqual(@as(usize, 1), unran.exchange.len);
    try std.testing.expectEqual(@as(usize, 1), unran.exchange[0].tool_calls.len);
    try std.testing.expectEqual(@as(u32, 0), unran.exchange[0].tool_calls[0].id);
}
