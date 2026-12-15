//! The transcription models `nuclis serve` keeps: one open at a time
//! (`slot.zig`), counted in the memory budget, listed by `GET /v1/models`,
//! opened at start by `--model` or `--pin`. A route that transcribes
//! acquires it on the GPU worker. docs/guide/api.md § Memory.
const std = @import("std");
const inference = @import("inference");
const config = @import("../../config.zig");
const audio_catalog = @import("../../audio/catalog.zig");
const gpu = @import("../gpu.zig");
const models = @import("../models.zig");
const router_mod = @import("../router.zig");
const slot_mod = @import("../slot.zig");
const speech = @import("../speech/service.zig");
const live_route = @import("stream.zig");
const file = @import("file.zig");
const chunked = @import("chunked.zig");
const model_mod = @import("model.zig");

pub const Slot = model_mod.Slot;

pub const Service = struct {
    executor: *gpu.Executor,
    slot: Slot,
    root: ?[]const u8,
    registry: config.Models,
    /// `transcribe.model`: what a request that names none gets.
    default_model: []const u8,
    live: live_route.Live = .{},
    /// `POST /v1/audio/transcriptions`: whole recordings.
    files: file.Files = .{},

    /// `root` and `registry` are borrowed for the service's lifetime.
    pub fn init(gpa: std.mem.Allocator, executor: *gpu.Executor, metal: bool, root: ?[]const u8, registry: config.Models, default_model: []const u8) Service {
        return .{ .executor = executor, .slot = .init(gpa, model_mod.open, model_mod.close, .{ .metal = metal }), .root = root, .registry = registry, .default_model = default_model };
    }

    /// After the executor's worker stopped.
    pub fn deinit(self: *Service, io: std.Io) void {
        self.slot.deinit(io);
    }

    pub fn register(self: *Service, gpa: std.mem.Allocator, router: *router_mod.Router, listing: *models.Models) !void {
        try live_route.register(self, gpa, router);
        try self.files.register(gpa, router, self);
        try listing.add(gpa, .{ .context = self, .list = list });
    }

    /// Opens `name` now (a `--model` or `--pin` of `nuclis serve`) through the GPU.
    pub fn preload(self: *Service, arena: std.mem.Allocator, io: std.Io, name: []const u8, diag: *config.Diagnostic) !void {
        const located = try audio_catalog.locate(arena, io, self.root, self.registry, name, .transcription, false, diag);
        var opening: slot_mod.Opening(Slot.acquire) = .{ .target = &self.slot, .args = .{ located.directory, name, located.bytes } };
        try self.executor.submit(io, &opening.item);
        opening.item.done.waitUncancelable(io);
        if (opening.failed) |err| {
            diag.set("the transcription model {s} did not open: {s}", .{ name, @errorName(err) });
            return err;
        }
    }

    /// The engine `name` runs on; null when it names no transcription model.
    /// Reads no file.
    pub fn recognizer(self: *const Service, arena: std.mem.Allocator, name: []const u8) ?audio_catalog.Recognizer {
        var diag: config.Diagnostic = .{};
        const located = audio_catalog.resolve(arena, self.root, self.registry, name, .transcription, false, &diag) catch return null;
        return audio_catalog.recognizer(located.directory);
    }

    fn list(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, out: *std.ArrayList(models.Entry)) anyerror!void {
        const self: *Service = @ptrCast(@alignCast(context));
        const first = out.items.len;
        try speech.listAudio(arena, io, self.root, self.registry, .transcription, self.default_model, null, &self.slot, out);
        for (out.items[first..]) |*e| {
            const details = &e.details.object;
            var diag: config.Diagnostic = .{};
            const resolved = audio_catalog.resolve(arena, self.root, self.registry, e.id, .transcription, false, &diag) catch continue;
            const engine = audio_catalog.recognizer(resolved.directory);
            if (details.getPtr("limits")) |l| {
                if (engine == .cohere_transcribe) l.* = .{ .object = .empty };
                try l.object.put(arena, "max_file_bytes", .{ .integer = @intCast(self.files.max_bytes) }); // checked: a host limit
                if (engine == .cohere_transcribe) try l.object.put(arena, "max_audio_seconds", .{ .integer = chunked.max_hours * std.time.s_per_hour });
            }
            const languages = (try audio_catalog.transcriptionLanguages(arena, io, resolved.directory)) orelse &.{};
            try details.put(arena, "streaming", .{ .bool = engine.streams() });
            try details.put(arena, "backend", .{ .string = if (self.slot.options.metal) "metal" else "cpu" });
            try details.put(arena, "languages", .{ .array = try models.strings(arena, languages) });
            try details.put(arena, "options", .{ .object = try requestOptions(arena, engine, languages) });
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
        try std.testing.expectEqual(!whole, options.contains("phrases"));
        try std.testing.expectEqual(whole, options.contains("transcript_style"));
        try std.testing.expectEqual(!whole, details.get("limits").?.object.contains("max_phrases"));
        try std.testing.expectEqual(@as(usize, 5), options.get("response_format").?.object.get("values").?.array.items.len);
        try std.testing.expect(options.contains("timestamp_granularities"));
    }
    try std.testing.expectEqual(@as(usize, 2), seen);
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
    try o.put(arena, "lookahead", try (Option{ .type = .@"enum", .values = try models.integers(arena, inference.audio.nemotron_encoder.lookaheads), .default = .{ .integer = @intCast(defaults.lookahead) } }).value(arena)); // checked: a constant
    try o.put(arena, "phrases", try (Option{ .type = .string_list, .max_items = inference.audio.boost.max_phrases, .max_bytes = inference.audio.boost.max_phrase_bytes, .default = .{ .array = .init(arena) } }).value(arena));
    return o;
}
