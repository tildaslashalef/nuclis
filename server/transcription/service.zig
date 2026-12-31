//! The transcription models `nuclis serve` keeps: up to `capacity` (2) open
//! at a time (`model.zig` `Pool`, so Nemotron ASR and Cohere Transcribe stay
//! open side by side), counted in the memory budget, listed by `GET
//! /v1/models`, opened at start by `--model` or `--pin`. A route that
//! transcribes acquires its model on the GPU worker. docs/guide/api.md § Memory.
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const audio_catalog = @import("app").audio.catalog;
const gpu = @import("../gpu.zig");
const models = @import("../models.zig");
const router_mod = @import("../router.zig");
const slot_mod = @import("../slot.zig");
const speech = @import("../speech/service.zig");
const live_route = @import("stream.zig");
const file = @import("file.zig");
const chunked = @import("chunked.zig");
const model_mod = @import("model.zig");

pub const capacity = model_mod.capacity;
pub const Pool = model_mod.Pool;

pub const Service = struct {
    executor: *gpu.Executor,
    pool: Pool,
    root: ?[]const u8,
    registry: config.Models,
    /// `transcribe.model`: what a request that names none gets.
    default_model: []const u8,
    live: live_route.Live = .{},
    /// `POST /v1/audio/transcriptions`: whole recordings.
    files: file.Files = .{},

    /// `root` and `registry` are borrowed for the service's lifetime.
    pub fn init(gpa: std.mem.Allocator, executor: *gpu.Executor, metal: bool, root: ?[]const u8, registry: config.Models, default_model: []const u8) Service {
        return .{ .executor = executor, .pool = .init(gpa, model_mod.open, model_mod.close, .{ .metal = metal }), .root = root, .registry = registry, .default_model = default_model };
    }

    /// After the executor's worker stopped.
    pub fn deinit(self: *Service, io: std.Io) void {
        self.pool.deinit(io);
    }

    pub fn register(self: *Service, gpa: std.mem.Allocator, router: *router_mod.Router, listing: *models.Models) !void {
        try live_route.register(self, gpa, router);
        try self.files.register(gpa, router, self);
        try listing.add(gpa, .{ .context = self, .list = list });
    }

    /// Opens `name` now (a `--model` or `--pin` of `nuclis serve`) through the GPU.
    pub fn preload(self: *Service, arena: std.mem.Allocator, io: std.Io, name: []const u8, diag: *config.Diagnostic) !void {
        const located = try audio_catalog.locate(arena, io, self.root, self.registry, name, .transcription, false, diag);
        var opening: slot_mod.Opening(Pool.acquire) = .{ .target = &self.pool, .args = .{ located.directory, name, located.bytes } };
        try self.executor.submit(io, &opening.item);
        opening.item.done.waitUncancelable(io);
        if (opening.failed) |err| {
            diag.set("the transcription model {s} did not open: {s}", .{ name, @errorName(err) });
            return err;
        }
    }

    /// The engine `name` runs on, on disk or not; null when it names no
    /// transcription model or nothing says which.
    pub fn recognizer(self: *const Service, arena: std.mem.Allocator, io: std.Io, name: []const u8) ?audio_catalog.Recognizer {
        var diag: config.Diagnostic = .{};
        const located = audio_catalog.resolve(arena, self.root, self.registry, name, .transcription, false, &diag) catch return null;
        return audio_catalog.recognizerOf(arena, io, located) catch null;
    }

    fn list(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, out: *std.ArrayList(models.Entry)) anyerror!void {
        const self: *Service = @ptrCast(@alignCast(context));
        const first = out.items.len;
        try speech.listAudio(arena, io, self.root, self.registry, .transcription, self.default_model, null, &self.pool, out);
        for (out.items[first..]) |*e| {
            const details = &e.details.object;
            var diag: config.Diagnostic = .{};
            const resolved = audio_catalog.resolve(arena, self.root, self.registry, e.id, .transcription, false, &diag) catch continue;
            // Null: a registered GGUF that is not there, or no transcription model's.
            const engine = try audio_catalog.recognizerOf(arena, io, resolved);
            if (details.getPtr("limits")) |l| {
                if (engine != .nemotron_asr) l.* = .{ .object = .empty };
                try l.object.put(arena, "max_file_bytes", .{ .integer = @intCast(self.files.max_bytes) }); // checked: a host limit
                if (engine == .cohere_transcribe) try l.object.put(arena, "max_audio_seconds", .{ .integer = chunked.max_hours * std.time.s_per_hour });
            }
            const languages = (try audio_catalog.transcriptionLanguages(arena, io, resolved.directory)) orelse &.{};
            try details.put(arena, "streaming", if (engine) |known| .{ .bool = known.streams() } else .null);
            try details.put(arena, "backend", .{ .string = if (self.pool.options.metal) "metal" else "cpu" });
            try details.put(arena, "languages", .{ .array = try models.strings(arena, languages) });
            try details.put(arena, "options", .{ .object = if (engine) |known| try requestOptions(arena, known, languages) else .empty });
        }
    }
};

test {
    _ = live_route;
    _ = chunked;
}

test "the list: what each model takes, and whether it streams" {
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var executor: gpu.Executor = .init(1);
    var service: Service = .init(std.testing.allocator, &executor, false, "/nowhere", .{}, "nemotron-asr-0.6b");
    defer service.deinit(io);
    var entries: std.ArrayList(models.Entry) = .empty;
    try Service.list(&service, arena, io, &entries);
    var seen: usize = 0;
    for (entries.items) |e| {
        const whole = std.mem.eql(u8, e.id, "cohere-transcribe-2.0-nano");
        if (!whole and !std.mem.eql(u8, e.id, "nemotron-asr-0.6b")) continue;
        seen += 1;
        const details = e.details.object;
        const options = details.get("options").?.object;
        try std.testing.expectEqual(!whole, details.get("streaming").?.bool);
        try std.testing.expectEqualStrings("cpu", details.get("backend").?.string);
        try std.testing.expectEqual(!whole, options.contains("lookahead"));
        try std.testing.expectEqual(!whole, options.contains("beam"));
        try std.testing.expectEqual(!whole, options.contains("phrases"));
        try std.testing.expectEqual(whole, options.contains("transcript_style"));
        try std.testing.expectEqual(!whole, details.get("limits").?.object.contains("max_phrases"));
        try std.testing.expectEqual(@as(usize, 5), options.get("response_format").?.object.get("values").?.array.items.len);
        try std.testing.expect(options.contains("timestamp_granularities"));
    }
    try std.testing.expectEqual(@as(usize, 2), seen);

    // A registered GGUF that is not there: nothing says what it takes.
    const registered = [_]config.NamedModel{.{ .name = "mine", .entry = .{ .kind = .transcription, .repo = "me/ears", .file = "ears.gguf" } }};
    service.registry = .{ .entries = &registered };
    entries = .empty;
    try Service.list(&service, arena, io, &entries);
    const mine = entries.items[entries.items.len - 1];
    try std.testing.expectEqualStrings("mine", mine.id);
    const details = mine.details.object;
    try std.testing.expect(!details.get("present").?.bool and details.get("streaming").? == .null);
    try std.testing.expectEqual(@as(usize, 0), details.get("options").?.object.count());
    try std.testing.expect(!details.get("limits").?.object.contains("max_phrases"));
}

/// The request fields a transcription model takes (the file route's; the
/// live route takes `language` and `lookahead` as query parameters).
fn requestOptions(arena: std.mem.Allocator, engine: audio_catalog.Recognizer, languages: []const []const u8) !std.json.ObjectMap {
    const Option = models.Option;
    const defaults: file.Request = .{ .file = "" };
    var o: std.json.ObjectMap = .empty;
    var language_values = try models.strings(arena, &.{"auto"});
    for (languages) |l| if (!std.mem.eql(u8, l, "auto")) try language_values.append(.{ .string = l });
    try o.put(arena, "language", try (Option{ .type = .@"enum", .values = language_values, .default = .{ .string = "auto" } }).value(arena));
    try o.put(arena, "response_format", try (Option{ .type = .@"enum", .values = try models.strings(arena, std.meta.fieldNames(file.Format)), .default = .{ .string = @tagName(defaults.format) } }).value(arena));
    try o.put(arena, "stream", try (Option{ .type = .boolean, .default = .{ .bool = defaults.stream } }).value(arena));
    try o.put(arena, "timestamp_granularities", try (Option{ .type = .enum_list, .values = try models.strings(arena, &.{ "segment", "word" }), .default = .{ .array = try models.strings(arena, &.{"segment"}) } }).value(arena));
    if (engine == .cohere_transcribe) {
        try o.put(arena, "transcript_style", try (Option{ .type = .@"enum", .values = try models.strings(arena, std.meta.fieldNames(file.Style)), .default = .{ .string = @tagName(file.Style.verbatim) } }).value(arena));
        return o;
    }
    try o.put(arena, "lookahead", try (Option{ .type = .@"enum", .values = try models.integers(arena, inference.transcription.stream.lookaheads), .default = .{ .integer = @intCast(defaults.lookahead) } }).value(arena)); // checked: a constant
    try o.put(arena, "beam", try (Option{ .type = .integer, .min = .{ .integer = 1 }, .max = .{ .integer = @intCast(inference.transcription.stream.max_beam) }, .default = .{ .integer = @intCast(defaults.beam) } }).value(arena)); // checked: a constant
    try o.put(arena, "phrases", try (Option{ .type = .string_list, .max_items = inference.transcription.stream.boost.max_phrases, .max_bytes = inference.transcription.stream.boost.max_phrase_bytes, .default = .{ .array = .init(arena) } }).value(arena));
    return o;
}
