//! The language model `nuclis serve` keeps open: one at a time, beside the
//! decision pool, opened, run, and closed only on the GPU worker. It holds
//! the engine and its buffers (`completer.Open`), the `Completer` that
//! continues or restores a conversation, and the sampler, set up as the
//! agent sets them up for the same name, so a served conversation runs as
//! `nuclis agent` would run it. A request naming another model swaps it. The
//! model counts against the server's memory budget (`memory.zig`), pinned
//! while it runs; between requests the budget may close it for another.
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const catalog = @import("app").catalog;
const paths = @import("app").paths;
const completer_mod = @import("app").completer;
const wire = @import("wire.zig");
const memory = @import("../memory.zig");

const Allocator = std.mem.Allocator;
const Profile = inference.profiles;

pub const Language = struct {
    gpa: Allocator,
    /// Borrowed for the server's lifetime: the registry and the settings a
    /// name resolves to.
    loaded: *const config.Loaded,
    root: ?[]const u8,
    /// Set while a model is open; `completer` and `sampler` are valid then.
    open: ?completer_mod.Open = null,
    completer: completer_mod.Completer = undefined,
    sampler: inference.sampling.Sampler = undefined,
    /// The name the open model was asked for (owned), its settings, and the
    /// output budget a request that states none gets.
    name: ?[]u8 = null,
    settings: config.Resolved = undefined,
    default_tokens: usize = 0,
    /// Guards `name` for readers on connection tasks (`isOpen`).
    mutex: std.Io.Mutex = .init,
    /// The server's; null in tests that need no limit.
    budget: ?*memory.Budget = null,
    /// What the open model holds against the budget.
    footprint: u64 = 0,
    /// What the last model asked for needed before it opened, for the
    /// message when it does not fit.
    needed: u64 = 0,
    /// Holders of the open model (`hold`): a request across its hosted rounds,
    /// and each run.
    holds: u32 = 0,
    /// The companion file (images and audio share it) is in `footprint`.
    companion_counted: bool = false,
    /// The message whose clip the last request failed to encode, for the
    /// message the client reads.
    failed_clip: ?usize = null,

    /// What a request asked for that cannot be served, beside engine errors.
    pub const Error = error{ ModelNotFound, NotALanguageModel, ImagesUnsupported, AudioUnsupported, ContextFull, InvalidSamplingOptions, Pinned };

    /// The model a request names (none: the open one, else `engine.model`),
    /// opened on this worker and the one before it closed when it is
    /// another. Only registry and catalogue names: the server opens no path
    /// a client names.
    pub fn ensure(self: *Language, io: std.Io, requested: ?[]const u8) !void {
        const name = requested orelse self.name orelse self.loaded.config.engine.model;
        if (self.name) |current| if (std.mem.eql(u8, current, name)) return;
        const registry = self.loaded.config.models;
        if (registry.find(name)) |entry| {
            if ((entry.kind orelse .generation) != .generation) return error.NotALanguageModel;
        } else if (catalog.find(name)) |a| {
            if (a.kind != .generation) return error.NotALanguageModel;
        } else return error.ModelNotFound;
        const path = try paths.modelPath(self.gpa, name, "", self.root, registry);
        defer self.gpa.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch return error.ModelNotFound;
        if (self.holds > 0) return error.Pinned;
        var line: [512]u8 = undefined;
        if (catalog.ofPath(path)) |a| if (catalog.notice(&line, a)) |text| std.log.warn("{s}", .{text});
        var settings = config.resolve(self.loaded, name, .{}, .agent);
        const default_tokens = settings.max_tokens;
        // Sized for the largest request; each request slices its own budget.
        settings.max_tokens = wire.max_output_tokens;
        // Before opening: the weights and the states the cache may keep;
        // once open, the attention cache and the draft file are known.
        const file_bytes = fileSize(io, path);
        var bytes = openingBytes(settings, file_bytes);
        self.needed = bytes;
        // Adapters resolve on disk only (serve downloads nothing), and before
        // the open model closes, so a missing one keeps it.
        const specs = try self.gpa.alloc(inference.lora.Spec, settings.loras.len);
        var resolved: usize = 0;
        defer {
            for (specs[0..resolved]) |s| self.gpa.free(s.path);
            self.gpa.free(specs);
        }
        for (settings.loras, specs) |entry, *spec| {
            spec.* = .{ .path = try paths.loraPath(self.gpa, io, entry.path, self.root), .scale = entry.scale };
            resolved += 1;
            std.Io.Dir.cwd().access(io, spec.path, .{}) catch return error.LoraNotFound;
        }
        // Asked before the open model closes, so a refusal keeps it.
        if (self.budget) |b| try b.canFit(io, bytes, self.name);
        self.close(io);
        if (self.budget) |b| try b.reserve(io, bytes, null);
        const kv_cache_dir: ?[]u8 = if (self.root) |r| try paths.kvCachePath(self.gpa, r) else null;
        defer if (kv_cache_dir) |d| self.gpa.free(d);
        self.open = try completer_mod.Open.initWithOptions(self.gpa, io, path, settings, specs, kv_cache_dir);
        const open = &self.open.?; // checked: assigned on the line above
        const profile = open.profile();
        const effort = profile.nearestEffort(settings.think);
        // Assigned before anything else can fail, so `close` finds it whole.
        self.completer = .{
            .alloc = self.gpa,
            .eng = &open.eng,
            .effort = effort,
            .sampler = &self.sampler,
            .history = &open.history,
            .buffers = .{ .logits = open.logits, .candidates = open.candidates, .generated = open.generated, .effort = effort },
            .thinking_budget = settings.thinking_budget,
            .speculative = .{ .enabled = settings.speculative, .draft_length = settings.draft_length, .stop = settings.draft_stop, .max_position = settings.draft_max_depth },
            .cache = .{ .alloc = self.gpa, .budget = settings.cache.memory_bytes },
            .reserve = .clamp,
        };
        errdefer self.close(io);
        self.sampler = try inference.sampling.Sampler.init(0, profile.samplingOptions(effort, settings.sampling));
        bytes = open.eng.bytes() + settings.cache.memory_bytes;
        self.settings = settings;
        self.default_tokens = default_tokens;
        const owned = try self.gpa.dupe(u8, name);
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.name = owned;
        }
        self.needed = bytes;
        if (self.budget) |b| {
            try b.add(io, .language, name, name, 0, .{ .context = self, .close = closeKey });
            try b.resize(io, name, bytes);
            b.measure(io, name, basis(settings, file_bytes), bytes);
        }
        self.footprint = bytes;
    }

    /// One more holder of the open model (true), or one fewer (false): the
    /// budget never closes it, and no other model replaces it, while any
    /// holds it. Each `true` is paired with a `false`; GPU worker only.
    pub fn hold(self: *Language, io: std.Io, held: bool) void {
        const name = self.name orelse return;
        if (held) self.holds += 1 else self.holds -= 1;
        if (self.holds == @intFromBool(held)) if (self.budget) |b| b.pin(io, name, held);
    }

    /// The budget's closer.
    fn closeKey(context: *anyopaque, io: std.Io, key: []const u8) void {
        const self: *Language = @ptrCast(@alignCast(context));
        _ = key;
        self.close(io);
    }

    /// Closes the open model, if any; on the worker, or after it stopped.
    pub fn close(self: *Language, io: std.Io) void {
        std.debug.assert(self.holds == 0); // checked: a held model is pinned, which the budget never closes, and `ensure` refuses to replace it
        if (self.budget) |b| if (self.name) |n| b.remove(io, n);
        self.footprint = 0;
        self.companion_counted = false;
        if (self.open) |*open| {
            self.completer.deinit();
            open.deinit(self.gpa);
            self.open = null;
        }
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.name) |n| self.gpa.free(n);
        self.name = null;
    }

    /// The open model's name, copied into `arena`; any task.
    pub fn openName(self: *Language, io: std.Io, arena: Allocator) Allocator.Error!?[]const u8 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return if (self.name) |n| try arena.dupe(u8, n) else null;
    }

    /// Whether `name` is the open model; any task.
    pub fn isOpen(self: *Language, io: std.Io, name: []const u8) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return if (self.name) |n| std.mem.eql(u8, n, name) else false;
    }

    pub const Ran = struct {
        reply: completer_mod.Reply,
        effort: Profile.Effort,
        /// The request asked for `minimal` (`wire.Request.minimal`).
        minimal: bool,
    };

    /// Completes `request` on the open model, its events into `sink`;
    /// `observer` sees every layer boundary and step (cancellation,
    /// progress). Everything the request needs lives in `arena`.
    pub fn run(self: *Language, io: std.Io, arena: Allocator, request: wire.Request, sink: *completer_mod.Sink, observer: ?inference.observer.Observer) !Ran {
        const open = &self.open.?; // checked: the job calls `run` only after `ensure` succeeded and while it holds the model
        // In use: a decision run between its steps may not close it.
        if (self.budget) |b| b.touch(io, self.name.?); // checked: `ensure` names the model it opens
        self.hold(io, true);
        defer self.hold(io, false);
        const profile = open.profile();
        const effort = profile.nearestEffort(request.effort orelse self.settings.think);
        self.completer.effort = effort;
        self.sampler.setOptions(profile.samplingOptions(effort, self.settings.sampling.merge(request.sampling))) catch
            return error.InvalidSamplingOptions;
        if (request.seed) |seed| self.sampler.rng = .init(seed);
        const limit = @min(request.max_tokens orelse self.default_tokens, open.generated.len);
        self.completer.buffers.generated = open.generated[0..limit];
        self.completer.buffers.effort = effort;
        // A budget of 0 is no cap, which `minimal` still needs.
        const budget = self.settings.thinking_budget;
        self.completer.thinking_budget = if (!request.minimal) budget else @max((if (budget == 0) config.default_thinking_budget else budget) / wire.minimal_share, 1);

        const m = self.completer.model();
        const media = try arena.alloc(completer_mod.Media, request.media.len);
        self.failed_clip = null;
        var next: usize = 0;
        for (request.messages, request.media_counts, 0..) |*message, count, i| {
            if (count == 0) continue;
            var images: std.ArrayList(Profile.ImageRef) = .empty;
            var clips: std.ArrayList(Profile.AudioRef) = .empty;
            for (request.media[next..][0..count], media[next..][0..count]) |part, *item| {
                item.* = .{ .path = try arena.dupe(u8, "request"), .bytes = part.bytes.len, .digest = completer_mod.digestOf(part.bytes), .prepared = undefined };
                switch (part.kind) {
                    .image => {
                        try self.loadVision(io);
                        item.prepared = try m.encode_image(m.context, arena, part.bytes);
                        try images.append(arena, item.ref());
                    },
                    .audio => {
                        try self.loadAudio(io);
                        item.kind = .audio;
                        item.prepared = m.encode_audio(m.context, arena, part.bytes) catch |err| {
                            self.failed_clip = i;
                            return err;
                        };
                        try clips.append(arena, item.audioRef());
                    },
                }
            }
            message.images = images.items;
            message.audio = clips.items;
            next += count;
        }

        var counting: Counting = .{ .inner = sink };
        var counted: completer_mod.Sink = .{ .context = &counting, .call = Counting.call };
        self.completer.observer = observer;
        defer self.completer.observer = null;
        const reply = try m.run(m.context, request.messages, request.tools, media, &counted);
        // A turn that ends in an answer is a boundary the next request's
        // render starts with; a turn of calls continues the live session.
        if (reply.outcome.stop == .eos and counting.calls == 0) _ = m.checkpoint(m.context);
        return .{ .reply = reply, .effort = effort, .minimal = request.minimal };
    }

    fn loadVision(self: *Language, io: std.Io) !void {
        const open = &self.open.?; // checked: called from `run`, which has the open model
        if (open.eng.vision != null) return;
        const path = try self.companion(io, error.ImagesUnsupported);
        defer self.gpa.free(path);
        try open.eng.loadVision(path, self.settings.image_max_tokens.count());
    }

    /// The companion's audio encoder, loaded on the first clip.
    fn loadAudio(self: *Language, io: std.Io) !void {
        const open = &self.open.?; // checked: called from `run`, which has the open model
        if (open.eng.audio != null) return;
        if (open.eng.audioPadId() == null) return error.AudioUnsupported;
        const path = try self.companion(io, error.AudioUnsupported);
        defer self.gpa.free(path);
        open.eng.loadAudio(path) catch |err| return switch (err) {
            error.UnsupportedProjector, error.VisionSourceMismatch => error.AudioUnsupported,
            else => err,
        };
    }

    /// The open model's companion file (owned), counted against the budget
    /// the first time either encoder needs it; `missing` when it has none.
    fn companion(self: *Language, io: std.Io, missing: Error) ![]u8 {
        const open = &self.open.?; // checked: called from the loaders, under `run`
        const name = self.name.?; // checked: `ensure` names the model it opens
        const path = (try self.settings.projectorPath(self.gpa, open.model_path)) orelse return missing;
        errdefer self.gpa.free(path);
        std.Io.Dir.cwd().access(io, path, .{}) catch return missing;
        if (!self.companion_counted) {
            const grown = self.footprint + fileSize(io, path);
            if (self.budget) |b| try b.resize(io, name, grown);
            self.footprint = grown;
            self.companion_counted = true;
        }
        return path;
    }
};

/// What a language model's count depends on beside its code: its file and
/// the settings that size its caches (`memory.Measured.basis`).
pub fn basis(settings: config.Resolved, file_bytes: u64) u64 {
    if (settings.kv_paging.isEnabled()) {
        return memory.basis(&.{ file_bytes, settings.cache.memory_bytes, settings.ctx_size, @backingInt(settings.kv_precision), @intFromBool(settings.speculative), @backingInt(settings.kv_paging.mode), settings.kv_paging.cache_mb });
    }
    return memory.basis(&.{ file_bytes, settings.cache.memory_bytes, settings.ctx_size, @backingInt(settings.kv_precision), @intFromBool(settings.speculative) });
}

/// What a language model counts before it opens: its file and the states the cache may keep.
pub fn openingBytes(settings: config.Resolved, file_bytes: u64) u64 {
    return file_bytes + settings.cache.memory_bytes;
}

pub fn fileSize(io: std.Io, path: []const u8) u64 {
    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch return 0;
    return stat.size;
}

const Counting = struct {
    inner: *completer_mod.Sink,
    calls: usize = 0,

    fn call(context: *anyopaque, event: inference.events.Event) anyerror!void {
        const self: *Counting = @ptrCast(@alignCast(context));
        if (event == .tool_call) self.calls += 1;
        try self.inner.send(event);
    }
};
