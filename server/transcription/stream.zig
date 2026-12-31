//! `GET /v1/audio/transcriptions/stream`: live transcription over a
//! WebSocket. The client streams 16 kHz mono s16le PCM in binary messages
//! and sends `finish` (with optional `pad_ms`), `reset`, `language`,
//! `phrases`, `lookahead`, `beam`, and `silence_gate` as JSON text; the
//! server answers `ready`, `partial` (with `settled` text and `language`
//! when the hypothesis changes), `final` (after `finish`, with word times)
//! and `error`.
//! A connection is one `Session`:
//! a reader task takes frames off the socket, the connection's task writes
//! what is queued for the client, and one short GPU item per session owns
//! its `Transcriber` (created, pushed one encoder chunk per run, and freed
//! on the worker), so chunks run between a chat generation's steps. The
//! model is the service's pool's, shared and held while any session uses
//! it. docs/guide/api.md § Live transcription.
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const catalog = @import("app").catalog;
const audio_catalog = @import("app").audio.catalog;
const transcript = @import("app").audio.transcript;
const http = @import("../http.zig");
const request_log = @import("../request_log.zig");
const websocket = @import("../websocket.zig");
const errors = @import("../errors.zig");
const gpu = @import("../gpu.zig");
const router_mod = @import("../router.zig");
const Service = @import("service.zig").Service;
const file = @import("file.zig");

const asr = inference.transcription.stream;
const boost = asr.boost;
const mel = inference.media.mel;
const lookaheads = asr.lookaheads;
const Code = websocket.Code;

pub const path = router_mod.prefix ++ "/audio/transcriptions/stream";
pub const sample_rate = 16000;
/// Host limits (docs/guide/api-transcription.md § Live transcription).
pub const max_message = 1 << 20;
pub const max_sessions = 16;
pub const max_backlog_samples = 10 * sample_rate;
pub const idle_ms = 60_000;
/// Bytes of events waiting for a client that does not read.
const max_outgoing = 1 << 20;
/// How long a client's close waits for the work it asked for before it.
const drain_ms = 5_000;
const tick_ms = 250;
const retry_ms = 20;
/// The longest language a client may name: a locale (`es-419`, `auto`)
/// or a list of them (`ar,en-US,auto`).
const max_locale = 64;
/// The longest text message: a command, never a transcript.
const max_command = 8192;
/// Maximum synthetic silence tail appended on `finish` (`pad_ms`).
pub const max_pad_ms: u32 = 1000;
/// Idle silence gate: RMS threshold (~-45 dBFS), 20 ms detection frame,
/// and 400 ms rolling pre-roll kept so word onsets are never clipped.
pub const gate_threshold: f32 = 0.005623;
pub const gate_frame_samples: usize = 320;
pub const gate_preroll_samples: usize = 6400;

/// What the service keeps for this route.
pub const Live = struct {
    /// Sessions running now, at most `max_sessions`.
    sessions: std.atomic.Value(u32) = .init(0),
};

pub fn register(service: *Service, gpa: std.mem.Allocator, router: *router_mod.Router) !void {
    try router.add(gpa, .GET, path, .{ .context = service, .handle = handle });
}

/// Samples after which encoder row `last_row` is complete: it reads mel
/// frame `8 · last_row` (nemotron-asr.md § Architecture and numerical contract).
pub fn rowEnd(last_row: u64) u64 {
    return mel.Spec.nemotron.frameEnd(@intCast(8 * last_row)); // checked: rows of one utterance; `usize` is 64 bits on every target
}

/// The samples after which chunk `chunk` of an utterance is complete at a
/// fixed `lookahead`.
pub fn chunkEnd(lookahead: usize, chunk: u64) u64 {
    return rowEnd((chunk + 1) * (lookahead + 1) - 1);
}

// ----- the handshake -----

pub const Query = struct {
    model: ?[]const u8 = null,
    /// A `prompt_dictionary` key; null is the model's default (`auto`).
    language: ?[]const u8 = null,
    lookahead: usize = 3,
    /// RNN-T beam width (`1` is greedy; `2..=asr.max_beam` enables beam search).
    beam: usize = 1,
    /// Include per-language `alternatives` on each `final` event.
    alternatives: bool = false,
    /// Hold silent audio in a 400 ms pre-roll ring until speech crosses
    /// `gate_threshold`, avoiding idle GPU wakeups.
    silence_gate: bool = false,
};

/// The query's fields, or the reason it is refused (`param` names the field).
fn parseQuery(request: http.Request, problem: *Problem) error{Refused}!Query {
    var q: Query = .{};
    if (request.param("model")) |m| {
        if (m.len == 0 or m.len > 256 or !plain(m)) return problem.refuse("model", "\"model\" is a registry or catalogue name (letters, digits, . _ -)");
        q.model = m;
    }
    if (request.param("language")) |l| {
        if (!localeList(l)) return problem.refuse("language", language_message);
        if (!std.mem.eql(u8, l, "auto")) q.language = l;
    }
    if (request.param("lookahead")) |r| {
        const n = std.fmt.parseInt(usize, r, 10) catch std.math.maxInt(usize);
        if (std.mem.indexOfScalar(usize, &lookaheads, n) == null) return problem.refuse("lookahead", "\"lookahead\" takes 0, 3, 6, or 13 (rows of 80 ms)");
        q.lookahead = n;
    }
    if (request.param("beam")) |b| {
        const n = std.fmt.parseInt(usize, b, 10) catch 0;
        if (n < 1 or n > asr.max_beam) return problem.refuse("beam", beam_message);
        q.beam = n;
    }
    if (request.param("alternatives")) |a| {
        q.alternatives = parseBool(a) orelse return problem.refuse("alternatives", "\"alternatives\" takes true or false");
    }
    if (request.param("silence_gate")) |g| {
        q.silence_gate = parseBool(g) orelse return problem.refuse("silence_gate", "\"silence_gate\" takes true or false");
    }
    return q;
}

fn parseBool(value: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(value, "true") or std.mem.eql(u8, value, "1")) return true;
    if (std.ascii.eqlIgnoreCase(value, "false") or std.mem.eql(u8, value, "0")) return false;
    return null;
}

const language_message = "\"language\" is a locale (en-US, de-DE, fr), auto, or a list of up to four (ar,en,auto)";

fn localeList(s: []const u8) bool {
    if (s.len == 0 or s.len > max_locale) return false;
    var names = std.mem.splitScalar(u8, s, ',');
    while (names.next()) |name| if (name.len == 0 or !plain(name)) return false;
    return true;
}

fn plain(s: []const u8) bool {
    for (s) |c| if (!std.ascii.isAlphanumeric(c) and c != '-' and c != '_' and c != '.') return false;
    return true;
}

const Problem = struct {
    param: ?[]const u8 = null,
    message: []const u8 = "",

    fn refuse(self: *Problem, param: ?[]const u8, message: []const u8) error{Refused} {
        self.param = param;
        self.message = message;
        return error.Refused;
    }
};

fn handle(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, request: http.Request) http.Response {
    const service: *Service = @ptrCast(@alignCast(context));
    const h = request.websocket orelse {
        var r = refuse(arena, .upgrade_required, "upgrade_required", null, "{s} is a WebSocket (RFC 6455): a GET with upgrade: websocket", .{path});
        r.extra_header = .{ .name = "upgrade", .value = "websocket" };
        return r;
    };
    if (websocket.refusal(h, request.method)) |refused| {
        var r: http.Response = .fromError(arena, refused);
        if (refused.status == .upgrade_required) r.extra_header = .{ .name = "sec-websocket-version", .value = "13" };
        return r;
    }
    var problem: Problem = .{};
    const query = parseQuery(request, &problem) catch return refuse(arena, .bad_request, "invalid_request", problem.param, "{s}", .{problem.message});
    const name = query.model orelse openStreaming(service, arena, io) orelse service.default_model;
    if (service.recognizer(arena, io, name)) |r| if (!r.streams())
        return refuse(arena, .bad_request, "unsupported_feature", "model", "{s} transcribes whole recordings, not a stream: send the recording to POST {s}, or name a model that streams", .{ name, file.path });
    var diag: config.Diagnostic = .{};
    const located = audio_catalog.locate(arena, io, service.root, service.registry, name, .transcription, false, &diag) catch |err| return switch (err) {
        error.WrongKind => refuse(arena, .bad_request, "not_a_transcription_model", "model", "{s} is a {s} model; this route transcribes with a transcription model ({s})", .{ name, catalog.kindName(catalog.kindOf(service.registry, name)), service.default_model }),
        error.ModelNotFound, error.ModelFileNotFound => refuse(arena, .not_found, "model_not_found", "model", "{s}", .{diag.message()}),
        error.OutOfMemory => .fromError(arena, .init(.internal_server_error, "internal", "out of memory")),
        else => refuse(arena, .internal_server_error, "model_failed", "model", "{s}: {s}", .{ name, if (diag.len > 0) diag.message() else @errorName(err) }),
    };
    request.fields.text("model", name);
    request.fields.int("lookahead", query.lookahead);
    if (service.live.sessions.load(.monotonic) >= max_sessions)
        return refuse(arena, http.overloaded, "busy", null, "overloaded: {d} live transcriptions run already; retry shortly", .{max_sessions});
    const session = arena.create(Session) catch return .fromError(arena, .init(.internal_server_error, "internal", "out of memory"));
    session.* = .{
        .service = service,
        .gpa = service.pool.gpa,
        .directory = located.directory,
        .name = name,
        .bytes = located.bytes,
        .lookahead = query.lookahead,
        .beam = query.beam,
        .language = query.language,
        .alternatives = query.alternatives,
        .gate = .{ .enabled = query.silence_gate },
        .note_buffer = arena.alloc(u8, 256) catch return .fromError(arena, .init(.internal_server_error, "internal", "out of memory")),
        .fields = request.fields,
    };
    return .{ .status = .switching_protocols, .body = "", .upgrade = .{ .context = session, .run = Session.run, .note = Session.writtenNote } };
}

/// An open model's name, when one streams (most recently used first).
fn openStreaming(service: *Service, arena: std.mem.Allocator, io: std.Io) ?[]const u8 {
    const names = service.pool.openNames(io, arena) catch return null;
    for (names) |name| {
        const recognizer = service.recognizer(arena, io, name) orelse continue;
        if (recognizer.streams()) return name;
    }
    return null;
}

fn refuse(arena: std.mem.Allocator, status: std.http.Status, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) http.Response {
    var err: errors.ApiError = .init(status, code, arena.print(format, args) catch code);
    err.param = param;
    return .fromError(arena, err);
}

// ----- the client's messages -----

pub const Command = struct {
    kind: Kind,
    /// Samples received when it arrived: it applies after them.
    at: u64 = 0,
    locale: [max_locale]u8 = undefined,
    locale_len: usize = 0,
    /// `phrases`: owned, each phrase and the list (`deinit`).
    phrases: ?[][]u8 = null,
    /// `finish`: optional synthetic silence tail in milliseconds (0..max_pad_ms).
    pad_ms: u32 = 0,
    /// `lookahead`: new lookahead in 80 ms rows (0, 3, 6, or 13).
    lookahead: usize = 3,
    /// `beam`: RNN-T beam width (1..asr.max_beam).
    beam: usize = 1,
    /// `silence_gate`: whether idle silence gating is enabled.
    enabled: bool = false,

    pub const Kind = enum { finish, reset, language, phrases, lookahead, beam, silence_gate };

    pub fn deinit(self: *Command, gpa: std.mem.Allocator) void {
        const list = self.phrases orelse return;
        for (list) |p| gpa.free(p);
        gpa.free(list);
        self.phrases = null;
    }

    fn localeName(self: *const Command) []const u8 {
        return self.locale[0..self.locale_len];
    }
};

/// A text message as a command, or the error event's message.
fn parseCommand(gpa: std.mem.Allocator, text: []const u8, problem: *Problem) error{ Refused, OutOfMemory }!Command {
    if (text.len > max_command) return problem.refuse(null, "a text message is a command of at most 8 KiB; audio goes in binary messages");
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return problem.refuse(null, "a text message is a JSON object with a \"type\""),
    };
    defer parsed.deinit();
    if (parsed.value != .object) return problem.refuse(null, "a text message is a JSON object with a \"type\"");
    const o = parsed.value.object;
    const kind_text = switch (o.get("type") orelse .null) {
        .string => |s| s,
        else => return problem.refuse("type", type_message),
    };
    const kind = std.meta.stringToEnum(Command.Kind, kind_text) orelse return problem.refuse("type", type_message);
    var command: Command = .{ .kind = kind };
    if (kind == .finish) {
        if (o.get("pad_ms")) |pad| switch (pad) {
            .integer => |n| {
                if (n < 0 or n > max_pad_ms) return problem.refuse("pad_ms", pad_message);
                command.pad_ms = @intCast(n); // checked: bounded to 0..max_pad_ms above
            },
            .null => {},
            else => return problem.refuse("pad_ms", pad_message),
        };
    }
    if (kind == .language) {
        const locale = switch (o.get("language") orelse .null) {
            .string => |s| s,
            else => return problem.refuse("language", language_message),
        };
        if (!localeList(locale)) return problem.refuse("language", language_message);
        @memcpy(command.locale[0..locale.len], locale);
        command.locale_len = locale.len;
    }
    if (kind == .phrases) command.phrases = try parsePhrases(gpa, o.get("phrases") orelse .null, problem);
    if (kind == .lookahead) {
        const n: usize = switch (o.get("lookahead") orelse .null) {
            .integer => |v| if (v >= 0 and v <= 64) @intCast(v) else std.math.maxInt(usize), // checked: bounded to 0..64
            else => return problem.refuse("lookahead", lookahead_message),
        };
        if (std.mem.indexOfScalar(usize, &lookaheads, n) == null) return problem.refuse("lookahead", lookahead_message);
        command.lookahead = n;
    }
    if (kind == .beam) {
        const n: usize = switch (o.get("beam") orelse .null) {
            .integer => |v| if (v >= 1 and v <= asr.max_beam) @intCast(v) else 0, // checked: bounded to 1..asr.max_beam
            else => return problem.refuse("beam", beam_message),
        };
        if (n < 1 or n > asr.max_beam) return problem.refuse("beam", beam_message);
        command.beam = n;
    }
    if (kind == .silence_gate) {
        command.enabled = switch (o.get("enabled") orelse .null) {
            .bool => |b| b,
            else => return problem.refuse("enabled", "\"enabled\" is true or false"),
        };
    }
    return command;
}

const type_message = "\"type\" is finish, reset, language, phrases, lookahead, beam, or silence_gate";
const pad_message = std.fmt.comptimePrint("\"pad_ms\" is a whole number of milliseconds from 0 to {d}", .{max_pad_ms});
const lookahead_message = "\"lookahead\" takes 0, 3, 6, or 13 (rows of 80 ms)";
const beam_message = std.fmt.comptimePrint("\"beam\" takes a whole number from 1 to {d}", .{asr.max_beam});
const phrases_message = std.fmt.comptimePrint("\"phrases\" is an array of at most {d} words or names, each at most {d} bytes", .{ boost.max_phrases, boost.max_phrase_bytes });

/// The `phrases` of a command, copied; `[]` clears them.
fn parsePhrases(gpa: std.mem.Allocator, value: std.json.Value, problem: *Problem) error{ Refused, OutOfMemory }![][]u8 {
    const items = switch (value) {
        .array => |a| a.items,
        else => return problem.refuse("phrases", phrases_message),
    };
    if (items.len > boost.max_phrases) return problem.refuse("phrases", phrases_message);
    const list = try gpa.alloc([]u8, items.len);
    var copied: usize = 0;
    errdefer {
        for (list[0..copied]) |p| gpa.free(p);
        gpa.free(list);
    }
    for (items) |item| {
        const text = switch (item) {
            .string => |t| t,
            else => return problem.refuse("phrases", phrases_message),
        };
        if (!boost.valid(text)) return problem.refuse("phrases", phrases_message);
        list[copied] = try gpa.dupe(u8, text);
        copied += 1;
    }
    return list;
}

/// Appends little-endian 16-bit samples as floats; a byte left over joins
/// the next message's first.
pub fn appendPcm(gpa: std.mem.Allocator, out: *std.ArrayList(f32), odd: *?u8, bytes: []const u8) !void {
    var rest = bytes;
    if (rest.len == 0) return;
    try out.ensureUnusedCapacity(gpa, (rest.len + 1) / 2);
    if (odd.*) |low| {
        out.appendAssumeCapacity(sample(.{ low, rest[0] }));
        odd.* = null;
        rest = rest[1..];
    }
    var i: usize = 0;
    while (i + 2 <= rest.len) : (i += 2) out.appendAssumeCapacity(sample(rest[i..][0..2].*));
    if (i < rest.len) odd.* = rest[i];
}

fn sample(b: [2]u8) f32 {
    // As `audio.decode` reads a 16-bit WAV, so a stream and a file agree.
    return @as(f32, @floatFromInt(std.mem.readInt(i16, &b, .little))) / 32768.0;
}

/// Opt-in idle silence gate: holds quiet audio in a bounded 400 ms pre-roll
/// buffer until a 20 ms frame exceeds `gate_threshold`, avoiding idle GPU
/// wakeups while preserving word onsets and fresh encoder caches.
pub const SilenceGate = struct {
    enabled: bool = false,
    open: bool = false,
    preroll: std.ArrayList(f32) = .empty,
    frame: [gate_frame_samples]f32 = undefined,
    frame_len: usize = 0,

    pub fn deinit(self: *SilenceGate, gpa: std.mem.Allocator) void {
        self.preroll.deinit(gpa);
        self.* = undefined;
    }

    pub fn reset(self: *SilenceGate) void {
        self.open = false;
        self.preroll.clearRetainingCapacity();
        self.frame_len = 0;
    }

    pub fn setEnabled(self: *SilenceGate, enabled: bool) void {
        if (self.enabled == enabled) return;
        self.enabled = enabled;
        if (!enabled) {
            self.open = false;
            self.preroll.clearRetainingCapacity();
            self.frame_len = 0;
        }
    }

    /// Feeds decoded PCM samples into `out`. While enabled and closed, quiet
    /// frames stay in `preroll` and nothing is appended to `out`; once a frame
    /// crosses `gate_threshold`, `preroll` plus the frame and remaining
    /// samples flush to `out` and the gate stays open until `reset`.
    pub fn feed(self: *SilenceGate, gpa: std.mem.Allocator, samples: []const f32, out: *std.ArrayList(f32)) !bool {
        if (!self.enabled or self.open) {
            try out.appendSlice(gpa, samples);
            return true;
        }
        var at: usize = 0;
        while (at < samples.len) {
            const need = gate_frame_samples - self.frame_len;
            const take = @min(need, samples.len - at);
            @memcpy(self.frame[self.frame_len..][0..take], samples[at..][0..take]);
            self.frame_len += take;
            at += take;
            if (self.frame_len < gate_frame_samples) break;
            var energy: f64 = 0;
            for (self.frame) |s| energy += @as(f64, s) * s;
            const rms: f32 = @floatCast(@sqrt(energy / gate_frame_samples));
            if (rms >= gate_threshold) {
                self.open = true;
                try out.ensureUnusedCapacity(gpa, self.preroll.items.len + gate_frame_samples + (samples.len - at));
                out.appendSliceAssumeCapacity(self.preroll.items);
                out.appendSliceAssumeCapacity(&self.frame);
                out.appendSliceAssumeCapacity(samples[at..]);
                self.preroll.clearRetainingCapacity();
                self.frame_len = 0;
                return true;
            }
            try self.preroll.appendSlice(gpa, &self.frame);
            if (self.preroll.items.len > gate_preroll_samples) {
                const drop_n = self.preroll.items.len - gate_preroll_samples;
                std.mem.copyForwards(f32, self.preroll.items, self.preroll.items[drop_n..]);
                self.preroll.shrinkRetainingCapacity(gate_preroll_samples);
            }
            self.frame_len = 0;
        }
        return false;
    }
};

// ----- the server's events -----

/// A word with its times: the grouping the file route and `nuclis
/// transcribe --segments` use (`audio/transcript.zig`).
pub const Word = transcript.Word;

fn writeSeconds(s: *std.json.Stringify, seconds: f64) !void {
    try s.print("{d:.3}", .{seconds});
}

pub fn writeReady(out: *std.Io.Writer, model: []const u8, lookahead: usize, language: []const u8) !void {
    var s: std.json.Stringify = .{ .writer = out };
    try s.beginObject();
    try s.objectField("type");
    try s.write("ready");
    try s.objectField("model");
    try s.write(model);
    try s.objectField("lookahead");
    try s.write(lookahead);
    try s.objectField("language");
    try s.write(language);
    try s.objectField("sample_rate");
    try s.write(sample_rate);
    try s.endObject();
}

pub fn writePartial(out: *std.Io.Writer, text: []const u8, settled: []const u8, language: ?[]const u8, audio_seconds: f64) !void {
    var s: std.json.Stringify = .{ .writer = out };
    try s.beginObject();
    try s.objectField("type");
    try s.write("partial");
    try s.objectField("text");
    try s.write(text);
    try s.objectField("settled");
    try s.write(settled);
    try s.objectField("language");
    try s.write(language);
    try s.objectField("audio_seconds");
    try writeSeconds(&s, audio_seconds);
    try s.endObject();
}

pub fn writeFinal(out: *std.Io.Writer, text: []const u8, language: ?[]const u8, words: []const Word, audio_seconds: f64, alts: ?[]const asr.Alternative) !void {
    var s: std.json.Stringify = .{ .writer = out };
    try s.beginObject();
    try s.objectField("type");
    try s.write("final");
    try s.objectField("text");
    try s.write(text);
    try s.objectField("language");
    try s.write(language);
    try s.objectField("words");
    try s.beginArray();
    for (words) |w| {
        try s.beginObject();
        try s.objectField("word");
        try s.write(w.word);
        try s.objectField("start");
        try writeSeconds(&s, transcript.seconds(w.start_ms));
        try s.objectField("end");
        try writeSeconds(&s, transcript.seconds(w.end_ms));
        try s.endObject();
    }
    try s.endArray();
    try s.objectField("audio_seconds");
    try writeSeconds(&s, audio_seconds);
    if (alts) |a| {
        try s.objectField("alternatives");
        try transcript.writeAlternatives(&s, a);
    }
    try s.endObject();
}

pub fn writeError(out: *std.Io.Writer, code: []const u8, message: []const u8) !void {
    var s: std.json.Stringify = .{ .writer = out };
    try s.beginObject();
    try s.objectField("type");
    try s.write("error");
    try s.objectField("code");
    try s.write(code);
    try s.objectField("message");
    try s.write(message);
    try s.endObject();
}

// ----- one connection -----

const End = union(enum) {
    /// The client sent a close frame, with this code or none.
    client: ?u16,
    /// The connection is gone: nothing more can be sent.
    gone,
    /// The server closes with this code and reason.
    server: struct { code: u16, reason: []const u8 },
};

/// One connection. Lives in the connection's arena; everything it
/// allocates is from `gpa`, since the reader task and the worker allocate
/// too.
const Session = struct {
    service: *Service,
    gpa: std.mem.Allocator,
    directory: []const u8,
    name: []const u8,
    bytes: u64,
    lookahead: usize,
    beam: usize = 1,
    language: ?[]const u8,
    alternatives: bool = false,
    note_buffer: []u8,
    note: []const u8 = "",

    /// Guards everything up to the worker's fields.
    mutex: std.Io.Mutex = .init,
    changed: std.Io.Condition = .init,
    /// The connection's task has something to do; cleared when it looks.
    wake: bool = false,
    /// Samples received and not pushed: `pending[0]` is sample `consumed`.
    pending: std.ArrayList(f32) = .empty,
    /// Opt-in idle silence gate (holds pre-roll until speech starts).
    gate: SilenceGate = .{},
    /// Scratch buffer for decoding incoming binary PCM before the gate.
    decoded: std.ArrayList(f32) = .empty,
    odd: ?u8 = null,
    received: u64 = 0,
    /// The request's log fields, filled when the session ends.
    fields: request_log.Fields = .{},
    consumed: u64 = 0,
    /// The utterance in progress began at this sample; encoder rows scheduled.
    utterance_start: u64 = 0,
    rows_scheduled: u64 = 0,
    commands: std.ArrayList(Command) = .empty,
    /// Server frames for the connection's task to send.
    outgoing: std.ArrayList(u8) = .empty,
    /// The item is queued or running.
    scheduled: bool = false,
    /// A submit found the queue full: the connection's task tries again.
    retry: bool = false,
    /// The session is ending: the worker frees the transcriber.
    closing: bool = false,
    has_transcriber: bool = false,
    /// The model failed: no audio is taken any more.
    broken: bool = false,
    ended: ?End = null,
    reader_done: bool = false,
    last_heard: std.Io.Timestamp = undefined,
    finals: u32 = 0,

    // Worker-only.
    transcriber: ?asr.Transcriber = null,
    /// The phrases the transcriber leans toward, which it borrows.
    phrases: ?boost.Boost = null,
    scratch: std.ArrayList(f32) = .empty,
    /// The text, settled prefix, and language of the last partial sent.
    shown: std.ArrayList(u8) = .empty,
    shown_settled: std.ArrayList(u8) = .empty,
    shown_language: [16]u8 = undefined,
    shown_language_len: usize = 0,
    has_shown_language: bool = false,
    item: gpu.Item = .{ .run = step, .short = true },

    /// The connection's task, after the `101`.
    fn run(context: *anyopaque, io: std.Io, in: *std.Io.Reader, out: *std.Io.Writer) void {
        const self: *Session = @ptrCast(@alignCast(context));
        const live = &self.service.live;
        // Counted here, not at the handshake: `run` is skipped when the 101 fails.
        if (live.sessions.fetchAdd(1, .monotonic) >= max_sessions) {
            _ = live.sessions.fetchSub(1, .monotonic);
            self.writeNote(.{ .server = .{ .code = Code.try_again, .reason = "too many live sessions" } });
            sendClose(out, Code.try_again, "too many live sessions");
            return;
        }
        defer _ = live.sessions.fetchSub(1, .monotonic);
        defer self.free();
        self.last_heard = std.Io.Clock.awake.now(io);
        self.mutex.lockUncancelable(io);
        self.kick(io);
        self.mutex.unlock(io);
        var reader = io.concurrent(readLoop, .{ self, io, in }) catch {
            self.release(io);
            self.writeNote(.{ .server = .{ .code = Code.try_again, .reason = "no task for the reader" } });
            sendClose(out, Code.try_again, "the server is overloaded");
            return;
        };
        const end = self.serve(io, out);
        switch (end) {
            .gone => {},
            .client => |code| sendClose(out, code, ""),
            .server => |s| {
                sendClose(out, s.code, s.reason);
                // The client's close answers ours; a second at most.
                const until = fromNow(io, 1000);
                self.mutex.lockUncancelable(io);
                while (!self.reader_done) self.changed.waitTimeout(io, &self.mutex, .{ .deadline = until }) catch break;
                self.mutex.unlock(io);
            },
        }
        _ = reader.cancel(io);
        self.release(io);
        self.writeNote(end);
    }

    /// Sends what the reader and the worker queue until the session ends.
    fn serve(self: *Session, io: std.Io, out: *std.Io.Writer) End {
        var sending: std.ArrayList(u8) = .empty;
        defer sending.deinit(self.gpa);
        var drain_until: ?std.Io.Clock.Timestamp = null;
        while (true) {
            self.mutex.lockUncancelable(io);
            if (self.retry) self.kick(io);
            std.mem.swap(std.ArrayList(u8), &sending, &self.outgoing);
            const ended = self.ended;
            const working = self.scheduled or self.commands.items.len > 0;
            const heard = self.last_heard;
            self.wake = false;
            self.mutex.unlock(io);
            if (sending.items.len > 0) {
                out.writeAll(sending.items) catch return .gone;
                out.flush() catch return .gone;
                sending.clearRetainingCapacity();
            }
            if (ended) |e| switch (e) {
                // What the client asked before its close is answered first.
                .client => {
                    const until = drain_until orelse fromNow(io, drain_ms);
                    drain_until = until;
                    if (!working or past(io, until)) return e;
                },
                else => return e,
            };
            if (heard.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds() >= idle_ms)
                return .{ .server = .{ .code = Code.policy, .reason = "idle: nothing received for 60 s" } };
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            const tick: i64 = if (self.retry) retry_ms else tick_ms;
            while (!self.wake) self.changed.waitTimeout(io, &self.mutex, .{ .duration = .{ .raw = .fromMilliseconds(tick), .clock = .awake } }) catch |err| switch (err) {
                error.Timeout => break,
                error.Canceled => return .{ .server = .{ .code = Code.going_away, .reason = "the server is stopping" } },
            };
        }
    }

    /// The reader task: frames off the socket until a close, an error, or
    /// cancellation.
    fn readLoop(self: *Session, io: std.Io, in: *std.Io.Reader) void {
        var reader: websocket.Reader = .{ .in = in, .max_message = max_message };
        defer reader.deinit(self.gpa);
        defer {
            self.mutex.lockUncancelable(io);
            self.reader_done = true;
            self.signal(io);
            self.mutex.unlock(io);
        }
        while (true) {
            const message = reader.next(self.gpa) catch |err| {
                const code = websocket.closeCode(err) orelse return self.endWith(io, .gone);
                return self.endWith(io, .{ .server = .{ .code = code, .reason = switch (err) {
                    error.TooBig => "a message over 1 MiB",
                    error.InvalidData => "text that is not UTF-8, or a bad close code",
                    error.OutOfMemory => "out of memory",
                    else => "a frame RFC 6455 forbids",
                } } });
            };
            self.mutex.lockUncancelable(io);
            self.last_heard = std.Io.Clock.awake.now(io);
            self.mutex.unlock(io);
            switch (message) {
                .binary => |bytes| if (!self.appendAudio(io, bytes)) return,
                .text => |text| self.command(io, text),
                .ping => |payload| self.queueFrame(io, .pong, payload),
                .pong => {},
                .close => |c| return self.endWith(io, .{ .client = c.code }),
            }
        }
    }

    /// Records why the session ends, unless it already does.
    fn endWith(self: *Session, io: std.Io, e: End) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.ended == null) self.ended = e;
        self.signal(io);
    }

    /// Mutex held: wakes the connection's task.
    fn signal(self: *Session, io: std.Io) void {
        self.wake = true;
        self.changed.broadcast(io);
    }

    /// False once the session ends: past the backlog, or out of memory.
    fn appendAudio(self: *Session, io: std.Io, bytes: []const u8) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.broken) return true;
        const incoming = (bytes.len + 1) / 2;
        const extra = if (self.gate.enabled and !self.gate.open) self.gate.preroll.items.len + self.gate.frame_len else 0;
        if (self.pending.items.len + incoming + extra > max_backlog_samples) {
            self.queueErrorLocked(io, "audio_backlog", "more than 10 s of audio waits for the GPU; the stream is closed");
            if (self.ended == null) self.ended = .{ .server = .{ .code = Code.policy, .reason = "audio backlog over 10 s" } };
            self.signal(io);
            return false;
        }
        const before = self.pending.items.len;
        if (self.gate.enabled and !self.gate.open) {
            self.decoded.clearRetainingCapacity();
            appendPcm(self.gpa, &self.decoded, &self.odd, bytes) catch {
                if (self.ended == null) self.ended = .{ .server = .{ .code = Code.internal, .reason = "out of memory" } };
                self.signal(io);
                return false;
            };
            const opened = self.gate.feed(self.gpa, self.decoded.items, &self.pending) catch {
                if (self.ended == null) self.ended = .{ .server = .{ .code = Code.internal, .reason = "out of memory" } };
                self.signal(io);
                return false;
            };
            if (!opened) return true;
        } else {
            appendPcm(self.gpa, &self.pending, &self.odd, bytes) catch {
                if (self.ended == null) self.ended = .{ .server = .{ .code = Code.internal, .reason = "out of memory" } };
                self.signal(io);
                return false;
            };
        }
        self.received += self.pending.items.len - before;
        self.kick(io);
        return true;
    }

    fn command(self: *Session, io: std.Io, text: []const u8) void {
        var problem: Problem = .{};
        var c = parseCommand(self.gpa, text, &problem) catch |err| return switch (err) {
            error.Refused => self.queueError(io, "invalid_message", problem.message),
            error.OutOfMemory => self.queueError(io, "internal", "out of memory"),
        };
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        c.at = self.received;
        self.commands.append(self.gpa, c) catch return self.queueErrorLocked(io, "internal", "out of memory");
        self.kick(io);
    }

    /// Mutex held: submits the item when there is work and it is not queued.
    fn kick(self: *Session, io: std.Io) void {
        if (self.scheduled or !self.workReady()) return;
        self.service.executor.submit(io, &self.item) catch |err| switch (err) {
            error.Busy => {
                self.retry = true;
                return;
            },
            error.Stopped => return,
        };
        self.scheduled = true;
        self.retry = false;
    }

    /// Mutex held.
    fn workReady(self: *const Session) bool {
        if (self.closing) return self.has_transcriber;
        if (self.broken) return false;
        if (!self.has_transcriber) return true;
        if (self.commands.items.len > 0) return true;
        return self.nextBoundary() <= self.received;
    }

    fn nextBoundary(self: *const Session) u64 {
        return self.utterance_start + rowEnd(self.rows_scheduled + self.lookahead);
    }

    fn queueFrame(self: *Session, io: std.Io, opcode: websocket.Opcode, payload: []const u8) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.queueFrameLocked(io, opcode, payload);
    }

    /// Mutex held: a frame for the client; a client that reads nothing for
    /// a megabyte of events is closed.
    fn queueFrameLocked(self: *Session, io: std.Io, opcode: websocket.Opcode, payload: []const u8) void {
        defer self.signal(io);
        if (self.outgoing.items.len + payload.len > max_outgoing) {
            if (self.ended == null) self.ended = .{ .server = .{ .code = Code.policy, .reason = "the client reads no events" } };
            return;
        }
        var w: std.Io.Writer.Allocating = .fromArrayList(self.gpa, &self.outgoing);
        defer self.outgoing = w.toArrayList();
        websocket.writeFrame(&w.writer, opcode, payload) catch if (self.ended == null) {
            self.ended = .{ .server = .{ .code = Code.internal, .reason = "out of memory" } };
        };
    }

    fn queueError(self: *Session, io: std.Io, code: []const u8, message: []const u8) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.queueErrorLocked(io, code, message);
    }

    fn queueErrorLocked(self: *Session, io: std.Io, code: []const u8, message: []const u8) void {
        var buffer: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buffer);
        writeError(&w, code, message) catch return;
        self.queueFrameLocked(io, .text, w.buffered());
    }

    /// An event built in `w` (which it frees) for the client.
    fn queueEvent(self: *Session, io: std.Io, w: *std.Io.Writer.Allocating) void {
        defer w.deinit();
        self.queueFrame(io, .text, w.written());
    }

    // ----- the worker's side -----

    const Action = union(enum) { none, chunk: u64, command: Command };

    /// The item: opens the transcriber, then one chunk or one command a run.
    fn step(item: *gpu.Item, io: std.Io) gpu.Item.After {
        const self: *Session = @alignCast(@fieldParentPtr("item", item));
        self.mutex.lockUncancelable(io);
        const closing = self.closing;
        const broken = self.broken;
        self.mutex.unlock(io);
        if (closing) {
            self.teardown(io);
            return .done;
        }
        if (broken) return self.idle(io);
        if (self.transcriber == null) {
            // Opening may close the language model a generation runs on:
            // it waits for the generation, not between its steps.
            // A pool whose slots other models all hold opens nothing: that is refused now.
            if (item.short and self.service.pool.canAcquire(self.directory) and !self.service.pool.isOpen(io, self.directory)) {
                item.short = false;
                return .again;
            }
            item.short = true;
            self.open(io) catch |err| self.fail(io, err);
            return self.idle(io);
        }

        var action: Action = .none;
        self.mutex.lockUncancelable(io);
        const head: ?Command = if (self.commands.items.len > 0) self.commands.items[0] else null;
        const limit = if (head) |c| c.at else self.received;
        const boundary = self.nextBoundary();
        if (head != null and head.?.kind == .reset) { // checked: checked non-null in the same line
            // Nothing before a reset is worth pushing.
            action = .{ .command = self.commands.orderedRemove(0) };
        } else if (boundary <= limit) {
            action = .{ .chunk = boundary };
        } else if (head != null) {
            action = .{ .command = self.commands.orderedRemove(0) };
        }
        // The samples the action pushes, copied: the reader appends meanwhile.
        const take: u64 = switch (action) {
            .none => 0,
            .chunk => |b| b - self.consumed,
            .command => |c| if (c.kind == .finish) c.at - self.consumed else 0,
        };
        self.scratch.clearRetainingCapacity();
        const copied = if (self.scratch.appendSlice(self.gpa, self.pending.items[0..@intCast(take)])) |_| true else |_| false; // checked: a command is recorded at `received` and chunks stop at the first, so `take` is within `pending`
        self.mutex.unlock(io);
        if (!copied) {
            self.fail(io, error.OutOfMemory);
            return self.idle(io);
        }
        switch (action) {
            .none => {},
            .chunk => |b| self.pushChunk(io, b),
            .command => |*c| {
                defer c.deinit(self.gpa);
                switch (c.kind) {
                    .finish => self.finishUtterance(io, c.at, c.pad_ms),
                    .reset => self.resetUtterance(io, c.at),
                    .language => self.setLanguage(io, c.localeName()),
                    .phrases => self.setPhrases(io, c.phrases.?), // checked: a phrases command always carries its list
                    .lookahead => self.setLookahead(io, c.lookahead),
                    .beam => self.setBeam(io, c.beam),
                    .silence_gate => self.setSilenceGate(io, c.enabled),
                }
            },
        }
        return self.idle(io);
    }

    /// `.again` while there is work, else unscheduled.
    fn idle(self: *Session, io: std.Io) gpu.Item.After {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.workReady()) return .again;
        self.scheduled = false;
        return .done;
    }

    fn open(self: *Session, io: std.Io) !void {
        const pool = &self.service.pool;
        // Every transcription slot held by other models cannot be replaced under them.
        if (!pool.canAcquire(self.directory)) return error.ModelBusy;
        const acquired = try pool.acquire(io, self.directory, self.name, self.bytes);
        // The handshake refuses every other engine.
        const model = switch (acquired.model.engine) {
            .nemotron_asr => |m| m,
            .cohere_transcribe => return error.ModelDoesNotStream,
        };
        var prompts: [asr.max_languages]usize = .{model.default_prompt} ++ @as([asr.max_languages - 1]usize, @splat(0));
        const languages = if (self.language) |l| try model.languages(l, &prompts) else 1;
        self.transcriber = try asr.Transcriber.init(self.gpa, model, self.lookahead, prompts[0], if (model.metal != null) .metal else .cpu);
        if (languages > 1) self.transcriber.?.setLanguages(prompts[0..languages]) catch |err| { // checked: assigned on the line above
            self.transcriber.?.deinit(); // checked: assigned above
            self.transcriber = null;
            return err;
        };
        if (self.beam > 1) self.transcriber.?.setBeam(self.beam) catch |err| { // checked: assigned above
            self.transcriber.?.deinit(); // checked: assigned above
            self.transcriber = null;
            return err;
        };
        pool.hold(io, self.directory, true);
        self.mutex.lockUncancelable(io);
        self.has_transcriber = true;
        self.mutex.unlock(io);
        var w: std.Io.Writer.Allocating = .init(self.gpa);
        writeReady(&w.writer, self.name, self.lookahead, self.language orelse "auto") catch return w.deinit();
        self.queueEvent(io, &w);
    }

    /// A failure the session does not survive: an error event, then close.
    fn fail(self: *Session, io: std.Io, err: anyerror) void {
        var buffer: [256]u8 = undefined;
        const Failure = struct { code: []const u8, close: u16, message: []const u8 };
        const f: Failure = switch (err) {
            error.UnknownLanguage, error.TooManyLanguages, error.DuplicateLanguage, error.FallbackNotLast => .{ .code = "invalid_language", .close = Code.policy, .message = std.fmt.bufPrint(&buffer, "{s} is not a language of {s}: {s}", .{ self.language orelse "the language", self.name, languageProblem(err) }) catch "unknown locale" },
            error.ModelTooLarge => .{ .code = "model_too_large", .close = Code.internal, .message = std.fmt.bufPrint(&buffer, "{s} needs more than the server's memory budget leaves beside the pinned models", .{self.name}) catch "model too large" },
            error.Pinned, error.ModelBusy => .{ .code = "busy", .close = Code.try_again, .message = std.fmt.bufPrint(&buffer, "overloaded: the memory or the transcription slot {s} needs is in use; retry shortly", .{self.name}) catch "busy" },
            else => .{ .code = "model_failed", .close = Code.internal, .message = std.fmt.bufPrint(&buffer, "{s} did not open: {s}", .{ self.name, @errorName(err) }) catch "model failed" },
        };
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.broken = true;
        self.queueErrorLocked(io, f.code, f.message);
        if (self.ended == null) self.ended = .{ .server = .{ .code = f.close, .reason = f.code } };
        self.signal(io);
    }

    /// Pushes one chunk (`scratch`), which completes at sample `boundary`.
    fn pushChunk(self: *Session, io: std.Io, boundary: u64) void {
        const t = &self.transcriber.?; // checked: `step` returns before any push while the transcriber is null
        const emitted = t.push(self.scratch.items) catch |err| return self.pushFailed(io, err);
        self.mutex.lockUncancelable(io);
        self.drop(boundary);
        self.rows_scheduled += self.lookahead + 1;
        const start = self.utterance_start;
        self.mutex.unlock(io);
        if (emitted == 0) return;
        var text: std.Io.Writer.Allocating = .init(self.gpa);
        defer text.deinit();
        t.writeText(&text.writer) catch return;
        var settled_buf: std.Io.Writer.Allocating = .init(self.gpa);
        defer settled_buf.deinit();
        t.writeSettledText(&settled_buf.writer) catch return;
        // The model ends a tagged sentence with a space, then the tag.
        const trimmed = std.mem.trim(u8, text.written(), " ");
        const settled = std.mem.trim(u8, settled_buf.written(), " ");
        const lang = t.language();
        const same_lang = if (lang) |l|
            self.has_shown_language and std.mem.eql(u8, self.shown_language[0..self.shown_language_len], l)
        else
            !self.has_shown_language;
        if (std.mem.eql(u8, trimmed, self.shown.items) and std.mem.eql(u8, settled, self.shown_settled.items) and same_lang) return;
        self.shown.clearRetainingCapacity();
        self.shown.appendSlice(self.gpa, trimmed) catch return;
        self.shown_settled.clearRetainingCapacity();
        self.shown_settled.appendSlice(self.gpa, settled) catch return;
        if (lang) |l| {
            const n = @min(l.len, self.shown_language.len);
            @memcpy(self.shown_language[0..n], l[0..n]);
            self.shown_language_len = n;
            self.has_shown_language = true;
        } else {
            self.shown_language_len = 0;
            self.has_shown_language = false;
        }
        var w: std.Io.Writer.Allocating = .init(self.gpa);
        writePartial(&w.writer, trimmed, settled, lang, @as(f64, @floatFromInt(boundary - start)) / sample_rate) catch return w.deinit();
        self.queueEvent(io, &w);
    }

    fn clearShown(self: *Session) void {
        self.shown.clearRetainingCapacity();
        self.shown_settled.clearRetainingCapacity();
        self.shown_language_len = 0;
        self.has_shown_language = false;
    }

    /// Mutex held: the samples up to `to` were pushed or dropped.
    fn drop(self: *Session, to: u64) void {
        const n: usize = @intCast(to - self.consumed); // checked: `to` is past `consumed`, within `pending`
        std.mem.copyForwards(f32, self.pending.items, self.pending.items[n..]);
        self.pending.shrinkRetainingCapacity(self.pending.items.len - n);
        self.consumed = to;
    }

    /// Mutex held: a new utterance begins at `at`.
    fn restart(self: *Session, at: u64) void {
        self.drop(at);
        self.utterance_start = at;
        self.rows_scheduled = 0;
        self.gate.reset();
    }

    /// A push that failed leaves the stream unusable until reset: the
    /// utterance is dropped and the next audio starts a new one.
    fn pushFailed(self: *Session, io: std.Io, err: anyerror) void {
        var buffer: [128]u8 = undefined;
        self.queueError(io, "model_failed", std.fmt.bufPrint(&buffer, "the transcription failed ({s}); the utterance is dropped", .{@errorName(err)}) catch "the transcription failed");
        self.transcriber.?.reset() catch |e| return self.fail(io, e); // checked: `step` returns before any push while the transcriber is null
        self.clearShown();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.restart(self.consumed + self.scratch.items.len);
    }

    /// Ends the utterance at sample `at` (`scratch` holds what is left of
    /// it), optionally appending `pad_ms` ms of trailing silence before
    /// finishing, sends its final, and starts the next.
    fn finishUtterance(self: *Session, io: std.Io, at: u64, pad_ms: u32) void {
        const t = &self.transcriber.?; // checked: `step` returns before any command while the transcriber is null
        self.mutex.lockUncancelable(io);
        const start = self.utterance_start;
        self.mutex.unlock(io);
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var text: []const u8 = "";
        var language: ?[]const u8 = null;
        var words: []const Word = &.{};
        var alts: ?[]const asr.Alternative = null;
        if (at > start) {
            if (self.scratch.items.len > 0) _ = t.push(self.scratch.items) catch |err| return self.pushFailed(io, err);
            if (pad_ms > 0) {
                const zeros: [1600]f32 = @splat(0);
                var left: usize = @as(usize, pad_ms) * (sample_rate / 1000);
                while (left > 0) {
                    const n = @min(left, zeros.len);
                    _ = t.push(zeros[0..n]) catch |err| return self.pushFailed(io, err);
                    left -= n;
                }
            }
            _ = t.finish() catch |err| return self.pushFailed(io, err);
            var segmenter: transcript.Segmenter = .init(arena, null);
            _ = segmenter.update(t.model, t.tokens.items, t.rowsDecoded(), true) catch {};
            var written: std.Io.Writer.Allocating = .init(arena);
            segmenter.writeText(&written.writer) catch {};
            text = written.written();
            language = t.language();
            words = segmenter.words.items;
        }
        if (self.alternatives) alts = t.alternatives(arena) catch &.{};
        var w: std.Io.Writer.Allocating = .init(self.gpa);
        writeFinal(&w.writer, text, language, words, @as(f64, @floatFromInt(at - start)) / sample_rate, alts) catch {};
        self.queueEvent(io, &w);
        if (at > start) t.reset() catch |err| return self.fail(io, err);
        self.clearShown();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.restart(at);
        self.finals += 1;
    }

    fn resetUtterance(self: *Session, io: std.Io, at: u64) void {
        self.transcriber.?.reset() catch |err| return self.fail(io, err); // checked: `step` returns before any command while the transcriber is null
        self.clearShown();
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.restart(at);
    }

    fn setLookahead(self: *Session, io: std.Io, lookahead: usize) void {
        const t = &self.transcriber.?; // checked: `step` returns before any command while the transcriber is null
        t.setLookahead(lookahead) catch |err| return self.fail(io, err);
        self.mutex.lockUncancelable(io);
        self.lookahead = lookahead;
        self.mutex.unlock(io);
    }

    fn setBeam(self: *Session, io: std.Io, width: usize) void {
        const t = &self.transcriber.?; // checked: `step` returns before any command while the transcriber is null
        t.setBeam(width) catch |err| return self.fail(io, err);
        self.mutex.lockUncancelable(io);
        self.beam = width;
        self.mutex.unlock(io);
    }

    fn setSilenceGate(self: *Session, io: std.Io, enabled: bool) void {
        self.mutex.lockUncancelable(io);
        self.gate.setEnabled(enabled);
        self.mutex.unlock(io);
    }

    fn setLanguage(self: *Session, io: std.Io, locale: []const u8) void {
        const t = &self.transcriber.?; // checked: `step` returns before any command while the transcriber is null
        var prompts: [asr.max_languages]usize = undefined;
        const n = t.model.languages(locale, &prompts) catch |err| {
            var buffer: [192]u8 = undefined;
            return self.queueError(io, "invalid_language", std.fmt.bufPrint(&buffer, "{s} is not a language of {s}: {s}; the language stays", .{ locale, self.name, languageProblem(err) }) catch "unknown locale");
        };
        t.setLanguages(prompts[0..n]) catch |err| return self.fail(io, err);
    }

    /// From the next chunk on; the utterance and its state stay.
    fn setPhrases(self: *Session, io: std.Io, list: []const []const u8) void {
        const t = &self.transcriber.?; // checked: `step` returns before any command while the transcriber is null
        const next: ?boost.Boost = if (list.len == 0) null else t.model.boost(self.gpa, list, boost.default_bonus, boost.default_follow) catch |err| switch (err) {
            error.InvalidPhrase => return self.queueError(io, "invalid_message", phrases_message),
            error.OutOfMemory => return self.fail(io, err),
        };
        t.setBoost(null);
        if (self.phrases) |*old| old.deinit();
        self.phrases = next;
        if (self.phrases) |*p| t.setBoost(p);
    }

    /// Worker (or, once the worker stopped, the connection's task): frees
    /// the transcriber and lets go of the model.
    fn teardown(self: *Session, io: std.Io) void {
        if (self.transcriber) |*t| {
            t.deinit();
            self.transcriber = null;
            self.service.pool.hold(io, self.directory, false);
        }
        if (self.phrases) |*p| p.deinit();
        self.phrases = null;
        self.scratch.deinit(self.gpa);
        self.shown.deinit(self.gpa);
        self.shown_settled.deinit(self.gpa);
        self.scratch = .empty;
        self.shown = .empty;
        self.shown_settled = .empty;
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.has_transcriber = false;
        self.scheduled = false;
    }

    /// The connection's task, last: the worker frees the transcriber, and
    /// the item is no longer the executor's once this returns.
    fn release(self: *Session, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        self.closing = true;
        const wait = self.scheduled or self.has_transcriber;
        while (!self.scheduled and self.has_transcriber) {
            self.service.executor.submit(io, &self.item) catch |err| switch (err) {
                error.Busy => {
                    self.mutex.unlock(io);
                    io.sleep(.fromMilliseconds(retry_ms), .awake) catch {};
                    self.mutex.lockUncancelable(io);
                    continue;
                },
                // The worker is gone: nothing else can touch the transcriber.
                error.Stopped => {
                    self.mutex.unlock(io);
                    self.teardown(io);
                    return;
                },
            };
            self.scheduled = true;
        }
        self.mutex.unlock(io);
        // `done` is set when the item finishes, after its last touch of us.
        if (wait) self.item.done.waitUncancelable(io);
    }

    fn free(self: *Session) void {
        self.pending.deinit(self.gpa);
        self.gate.deinit(self.gpa);
        self.decoded.deinit(self.gpa);
        for (self.commands.items) |*c| c.deinit(self.gpa);
        self.commands.deinit(self.gpa);
        self.outgoing.deinit(self.gpa);
    }

    fn writeNote(self: *Session, e: End) void {
        const seconds = @as(f64, @floatFromInt(self.received)) / sample_rate;
        self.fields.float("audio_s", seconds, 2);
        self.fields.int("finals", self.finals);
        switch (e) {
            .gone => self.fields.text("closed_by", "gone"),
            .client => |code| {
                self.fields.text("closed_by", "client");
                if (code) |c| self.fields.int("close_code", c);
            },
            .server => |s| {
                self.fields.text("closed_by", "server");
                self.fields.int("close_code", s.code);
                self.fields.text("close_reason", s.reason);
            },
        }
        var how_buffer: [96]u8 = undefined;
        const how = switch (e) {
            .gone => "the client left",
            .client => |code| std.fmt.bufPrint(&how_buffer, "closed by the client ({?d})", .{code}) catch "closed by the client",
            .server => |s| std.fmt.bufPrint(&how_buffer, "closed {d}: {s}", .{ s.code, s.reason }) catch "closed",
        };
        self.note = std.fmt.bufPrint(self.note_buffer, "{s} · lookahead {d} · {d:.2} s of audio · {d} final{s} · {s}", .{ self.name, self.lookahead, seconds, self.finals, if (self.finals == 1) "" else "s", how }) catch self.name;
    }

    fn writtenNote(context: *anyopaque) []const u8 {
        const self: *Session = @ptrCast(@alignCast(context));
        return self.note;
    }
};

fn languageProblem(err: anyerror) []const u8 {
    return switch (err) {
        error.TooManyLanguages => "at most four languages",
        error.DuplicateLanguage => "a language named twice",
        error.FallbackNotLast => "auto only last, as the fallback",
        else => "a locale (en-US, de-DE, fr), auto, or a list of them (ar,en,auto)",
    };
}

fn sendClose(out: *std.Io.Writer, code: ?u16, reason: []const u8) void {
    websocket.writeClose(out, code, reason) catch return;
    out.flush() catch {};
}

fn fromNow(io: std.Io, ms: i64) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromMilliseconds(ms), .clock = .awake });
}

fn past(io: std.Io, deadline: std.Io.Clock.Timestamp) bool {
    return std.Io.Clock.Timestamp.now(io, deadline.clock).compare(.gte, deadline);
}

// ----- tests: everything but the model -----

test "chunk boundaries: the processor's sample counts at every lookahead" {
    // nemotron-asr.md § Cache-aware streaming: first chunk, then new audio per chunk.
    const first = [_]u64{ 200, 4040, 7880, 16840 };
    const later = [_]u64{ 1280, 5120, 8960, 17920 };
    for (lookaheads, first, later) |r, f, l| {
        try std.testing.expectEqual(f, chunkEnd(r, 0));
        try std.testing.expectEqual(f + l, chunkEnd(r, 1));
        try std.testing.expectEqual(f + 9 * l, chunkEnd(r, 9));
    }
}

test "the query: lookahead, beam, language, model, alternatives, silence_gate, each refused by name" {
    var problem: Problem = .{};
    const q = try parseQuery(.{ .method = .GET, .path = path, .query = "model=nemotron-asr-0.6b&language=de-DE&lookahead=13&beam=4&alternatives=true&silence_gate=true", .body = "" }, &problem);
    try std.testing.expectEqualStrings("nemotron-asr-0.6b", q.model.?);
    try std.testing.expectEqualStrings("de-DE", q.language.?);
    try std.testing.expectEqual(@as(usize, 13), q.lookahead);
    try std.testing.expectEqual(@as(usize, 4), q.beam);
    try std.testing.expect(q.alternatives and q.silence_gate);
    const listed = try parseQuery(.{ .method = .GET, .path = path, .query = "language=ar,en-US,auto", .body = "" }, &problem);
    try std.testing.expectEqualStrings("ar,en-US,auto", listed.language.?);
    const defaults = try parseQuery(.{ .method = .GET, .path = path, .query = "language=auto", .body = "" }, &problem);
    try std.testing.expect(defaults.language == null and defaults.model == null and !defaults.alternatives and !defaults.silence_gate);
    try std.testing.expectEqual(@as(usize, 3), defaults.lookahead);
    try std.testing.expectEqual(@as(usize, 1), defaults.beam);
    for ([_][2][]const u8{ .{ "lookahead=1", "lookahead" }, .{ "lookahead=x", "lookahead" }, .{ "beam=0", "beam" }, .{ "beam=9", "beam" }, .{ "beam=x", "beam" }, .{ "language=", "language" }, .{ "language=de%2DDE", "language" }, .{ "language=ar,,en", "language" }, .{ "language=ar,", "language" }, .{ "model=../x", "model" }, .{ "alternatives=yes", "alternatives" }, .{ "silence_gate=on", "silence_gate" } }) |case| {
        try std.testing.expectError(error.Refused, parseQuery(.{ .method = .GET, .path = path, .query = case[0], .body = "" }, &problem));
        try std.testing.expectEqualStrings(case[1], problem.param.?);
    }
}

test "commands: finish, reset, language, phrases, lookahead, beam, silence_gate; anything else is refused" {
    const gpa = std.testing.allocator;
    var problem: Problem = .{};
    const plain_finish = try parseCommand(gpa, "{\"type\":\"finish\"}", &problem);
    try std.testing.expectEqual(Command.Kind.finish, plain_finish.kind);
    try std.testing.expectEqual(@as(u32, 0), plain_finish.pad_ms);
    const padded_finish = try parseCommand(gpa, "{\"type\":\"finish\",\"pad_ms\":320}", &problem);
    try std.testing.expectEqual(@as(u32, 320), padded_finish.pad_ms);
    try std.testing.expectEqual(Command.Kind.reset, (try parseCommand(gpa, "{\"type\": \"reset\", \"extra\": 1}", &problem)).kind);
    const language = try parseCommand(gpa, "{\"type\":\"language\",\"language\":\"fr-FR\"}", &problem);
    try std.testing.expectEqualStrings("fr-FR", language.localeName());
    var phrases = try parseCommand(gpa, "{\"type\":\"phrases\",\"phrases\":[\"Siobhan\",\"Dun Laoghaire\"]}", &problem);
    defer phrases.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), phrases.phrases.?.len);
    try std.testing.expectEqualStrings("Dun Laoghaire", phrases.phrases.?[1]);
    var cleared = try parseCommand(gpa, "{\"type\":\"phrases\",\"phrases\":[]}", &problem);
    defer cleared.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), cleared.phrases.?.len);
    const la = try parseCommand(gpa, "{\"type\":\"lookahead\",\"lookahead\":0}", &problem);
    try std.testing.expectEqual(Command.Kind.lookahead, la.kind);
    try std.testing.expectEqual(@as(usize, 0), la.lookahead);
    const bm = try parseCommand(gpa, "{\"type\":\"beam\",\"beam\":4}", &problem);
    try std.testing.expectEqual(Command.Kind.beam, bm.kind);
    try std.testing.expectEqual(@as(usize, 4), bm.beam);
    const sg = try parseCommand(gpa, "{\"type\":\"silence_gate\",\"enabled\":true}", &problem);
    try std.testing.expectEqual(Command.Kind.silence_gate, sg.kind);
    try std.testing.expect(sg.enabled);
    for ([_][]const u8{
        "finish",
        "[]",
        "{\"type\":\"session.update\"}",
        "{\"type\":3}",
        "{\"type\":\"finish\",\"pad_ms\":-1}",
        "{\"type\":\"finish\",\"pad_ms\":1001}",
        "{\"type\":\"finish\",\"pad_ms\":\"320\"}",
        "{\"type\":\"language\"}",
        "{\"type\":\"language\",\"language\":\"a b\"}",
        "{}",
        "{\"type\":\"phrases\"}",
        "{\"type\":\"phrases\",\"phrases\":[\"ok\",3]}",
        "{\"type\":\"phrases\",\"phrases\":[\" \"]}",
        "{\"type\":\"phrases\",\"phrases\":[\"xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\"]}",
        "{\"type\":\"lookahead\"}",
        "{\"type\":\"lookahead\",\"lookahead\":1}",
        "{\"type\":\"beam\"}",
        "{\"type\":\"beam\",\"beam\":0}",
        "{\"type\":\"beam\",\"beam\":9}",
        "{\"type\":\"lookahead\",\"lookahead\":\"3\"}",
        "{\"type\":\"silence_gate\"}",
        "{\"type\":\"silence_gate\",\"enabled\":\"true\"}",
    }) |text| {
        errdefer std.debug.print("text: {s}\n", .{text});
        try std.testing.expectError(error.Refused, parseCommand(gpa, text, &problem));
        try std.testing.expect(problem.message.len > 0);
    }
}

test "silence gate: holds quiet frames in 400 ms pre-roll, opens on speech, resets cleanly" {
    const gpa = std.testing.allocator;
    var gate: SilenceGate = .{ .enabled = true };
    defer gate.deinit(gpa);
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);

    // 1 s of quiet audio: stays closed, outputs nothing, pre-roll capped at 400 ms.
    const quiet: [gate_frame_samples]f32 = @splat(0.001);
    for (0..50) |_| try std.testing.expect(!(try gate.feed(gpa, &quiet, &out)));
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
    try std.testing.expectEqual(gate_preroll_samples, gate.preroll.items.len);

    // Speech arrives: flushes 400 ms pre-roll + speech frame + trailing samples.
    var speech: [gate_frame_samples + 100]f32 = @splat(0.05);
    speech[gate_frame_samples] = 0.25;
    try std.testing.expect(try gate.feed(gpa, &speech, &out));
    try std.testing.expect(gate.open);
    try std.testing.expectEqual(gate_preroll_samples + speech.len, out.items.len);
    try std.testing.expectEqual(@as(f32, 0.001), out.items[0]);
    try std.testing.expectEqual(@as(f32, 0.25), out.items[gate_preroll_samples + gate_frame_samples]);

    // Once open, quiet audio passes through until reset.
    try std.testing.expect(try gate.feed(gpa, &quiet, &out));
    try std.testing.expectEqual(gate_preroll_samples + speech.len + quiet.len, out.items.len);

    // Reset closes the gate again.
    gate.reset();
    out.clearRetainingCapacity();
    try std.testing.expect(!(try gate.feed(gpa, &quiet, &out)));
    try std.testing.expectEqual(@as(usize, 0), out.items.len);
}

test "PCM: little-endian 16-bit as audio.decode reads it, a sample split across messages" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);
    var odd: ?u8 = null;
    try appendPcm(gpa, &out, &odd, "\x00\x40\x00");
    try std.testing.expectEqual(@as(?u8, 0), odd);
    try appendPcm(gpa, &out, &odd, "\x80\xff\x7f");
    try appendPcm(gpa, &out, &odd, "");
    try std.testing.expectEqual(@as(?u8, null), odd);
    try std.testing.expectEqualSlices(f32, &.{ 0.5, -1, 32767.0 / 32768.0 }, out.items);
}

test "events as the client reads them" {
    var buffer: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    try writePartial(&w, "hello \"you\"", "hello", "en-US", 1.28);
    try std.testing.expectEqualStrings("{\"type\":\"partial\",\"text\":\"hello \\\"you\\\"\",\"settled\":\"hello\",\"language\":\"en-US\",\"audio_seconds\":1.280}", w.buffered());
    w.end = 0;
    try writeFinal(&w, "Hi.", "en-US", &.{.{ .word = "Hi.", .start_ms = 240, .end_ms = 400 }}, 0.75, null);
    try std.testing.expectEqualStrings("{\"type\":\"final\",\"text\":\"Hi.\",\"language\":\"en-US\",\"words\":[{\"word\":\"Hi.\",\"start\":0.240,\"end\":0.400}],\"audio_seconds\":0.750}", w.buffered());
    w.end = 0;
    try writeFinal(&w, "Hi.", "en-US", &.{}, 0.75, &.{
        .{ .language = "en-US", .text = "Hi.", .tokens = 2, .text_rows = 2 },
        .{ .language = "auto", .text = "Hi.", .tokens = 2, .text_rows = 2, .tag = "en-US" },
    });
    try std.testing.expectEqualStrings("{\"type\":\"final\",\"text\":\"Hi.\",\"language\":\"en-US\",\"words\":[],\"audio_seconds\":0.750,\"alternatives\":[{\"language\":\"en-US\",\"text\":\"Hi.\",\"tokens\":2,\"text_rows\":2},{\"language\":\"auto\",\"text\":\"Hi.\",\"tokens\":2,\"text_rows\":2,\"tag\":\"en-US\"}]}", w.buffered());
    w.end = 0;
    try writeFinal(&w, "", null, &.{}, 0, null);
    try std.testing.expectEqualStrings("{\"type\":\"final\",\"text\":\"\",\"language\":null,\"words\":[],\"audio_seconds\":0.000}", w.buffered());
    w.end = 0;
    try writeError(&w, "audio_backlog", "x");
    try std.testing.expectEqualStrings("{\"type\":\"error\",\"code\":\"audio_backlog\",\"message\":\"x\"}", w.buffered());
    w.end = 0;
    try writeReady(&w, "nemotron-asr-0.6b", 3, "auto");
    try std.testing.expectEqualStrings("{\"type\":\"ready\",\"model\":\"nemotron-asr-0.6b\",\"lookahead\":3,\"language\":\"auto\",\"sample_rate\":16000}", w.buffered());
}

// ----- a session over a socket pair, with a model that fails to open -----

const nemotron_file = "models/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf";

const Fixture = struct {
    tmp: std.testing.TmpDir,
    root: [:0]u8,
    executor: gpu.Executor,
    service: Service,

    /// A root whose transcription model has a file without weights.
    fn init(self: *Fixture) !void {
        const gpa = std.testing.allocator;
        const io = std.testing.io;
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try self.tmp.dir.createDirPath(io, comptime std.fs.path.dirnamePosix(nemotron_file).?);
        try inference.transcription.stream.writeInventory(gpa, io, self.tmp.dir, nemotron_file, &.{"auto"});
        self.root = try self.tmp.dir.realPathFileAlloc(io, ".", gpa);
        self.executor = .init(4);
        self.service = .init(gpa, &self.executor, false, self.root, .{}, "nemotron-asr-0.6b");
    }

    fn deinit(self: *Fixture) void {
        self.service.deinit(std.testing.io);
        std.testing.allocator.free(self.root);
        self.tmp.cleanup();
    }
};

fn expectRefusal(r: http.Response, status: std.http.Status, code: []const u8) !void {
    errdefer std.debug.print("got {d}: {s}\n", .{ @backingInt(r.status), r.body });
    try std.testing.expect(r.upgrade == null);
    try std.testing.expectEqual(status, r.status);
    try std.testing.expect(std.mem.indexOf(u8, r.body, code) != null);
}

test "live: refusals before the upgrade are HTTP errors" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    const ws: websocket.Handshake = .{ .connection_upgrade = true, .key = "dGhlIHNhbXBsZSBub25jZQ==", .version = "13" };
    const plain_get = handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "", .body = "" });
    try expectRefusal(plain_get, .upgrade_required, "upgrade_required");
    try std.testing.expectEqualStrings("upgrade", plain_get.extra_header.?.name);
    var old = ws;
    old.version = "8";
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = old }), .upgrade_required, "unsupported_version");
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "lookahead=2", .body = "", .websocket = ws }), .bad_request, "invalid_request");
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "model=laya", .body = "", .websocket = ws }), .bad_request, "not_a_transcription_model");
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "model=whisper", .body = "", .websocket = ws }), .not_found, "model_not_found");
    const accepted = handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = ws });
    try std.testing.expect(accepted.upgrade != null);
    // A whole-recording model, named or the default, pulled or not.
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "model=cohere-transcribe-2.0-nano", .body = "", .websocket = ws }), .bad_request, "unsupported_feature");
    f.service.default_model = "cohere-transcribe-2.0-nano";
    try expectRefusal(handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = ws }), .bad_request, "unsupported_feature");
}

/// Reads one server frame from `fd`: its opcode and payload in `buffer`.
fn readFrame(fd: std.c.fd_t, buffer: []u8) !struct { opcode: u8, payload: []u8 } {
    var head: [4]u8 = undefined;
    try readExact(fd, head[0..2]);
    var len: usize = head[1] & 0x7f;
    if (len == 126) {
        try readExact(fd, head[2..4]);
        len = std.mem.readInt(u16, head[2..4], .big);
    }
    try readExact(fd, buffer[0..len]);
    return .{ .opcode = head[0] & 0x0f, .payload = buffer[0..len] };
}

fn readExact(fd: std.c.fd_t, out: []u8) !void {
    var at: usize = 0;
    while (at < out.len) {
        const n = std.c.read(fd, out[at..].ptr, out.len - at);
        if (n <= 0) return error.EndOfStream;
        at += @intCast(n);
    }
}

fn sendMasked(fd: std.c.fd_t, opcode: u8, payload: []const u8) void {
    var frame: [256]u8 = undefined;
    frame[0] = 0x80 | opcode;
    frame[1] = 0x80 | @as(u8, @intCast(payload.len));
    const key = [4]u8{ 9, 8, 7, 6 };
    @memcpy(frame[2..6], &key);
    for (payload, 0..) |b, i| frame[6 + i] = b ^ key[i % 4];
    _ = std.c.write(fd, &frame, 6 + payload.len);
}

test "live: a session answers pings and bad messages, reports a model that fails to open, and closes" {
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const ws: websocket.Handshake = .{ .connection_upgrade = true, .key = "dGhlIHNhbXBsZSBub25jZQ==", .version = "13" };
    const response = handle(&f.service, arena, io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = ws });
    const upgrade = response.upgrade.?;

    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[1]);
    const stream: std.Io.net.Stream = .{ .socket = .{ .handle = fds[0], .address = undefined } };
    var read_buffer: [1024]u8 = undefined;
    var write_buffer: [1024]u8 = undefined;
    var reader = stream.reader(io, &read_buffer);
    var writer = stream.writer(io, &write_buffer);
    const Server = struct {
        fn serve(u: http.Upgrade, server_io: std.Io, in: *std.Io.Reader, out: *std.Io.Writer, fd: std.c.fd_t) void {
            u.run(u.context, server_io, in, out);
            _ = std.c.close(fd);
        }
    };
    // No worker yet: the item that opens the model waits in the queue.
    var session = try io.concurrent(Server.serve, .{ upgrade, io, &reader.interface, &writer.interface, fds[0] });
    var buffer: [1024]u8 = undefined;
    sendMasked(fds[1], 0x9, "hi");
    const pong = try readFrame(fds[1], &buffer);
    try std.testing.expectEqual(@as(u8, 0xa), pong.opcode);
    try std.testing.expectEqualStrings("hi", pong.payload);
    sendMasked(fds[1], 0x1, "{\"type\":\"pause\"}");
    const bad = try readFrame(fds[1], &buffer);
    try std.testing.expect(std.mem.indexOf(u8, bad.payload, "\"code\":\"invalid_message\"") != null);
    sendMasked(fds[1], 0x2, "\x00\x01\x02");

    var worker = try io.concurrent(gpu.Executor.run, .{ &f.executor, io });
    defer {
        f.executor.stop(io);
        worker.await(io);
    }
    const failed = try readFrame(fds[1], &buffer);
    try std.testing.expect(std.mem.indexOf(u8, failed.payload, "\"code\":\"model_failed\"") != null);
    const close = try readFrame(fds[1], &buffer);
    try std.testing.expectEqual(@as(u8, 0x8), close.opcode);
    try std.testing.expectEqual(@as(u16, 1011), std.mem.readInt(u16, close.payload[0..2], .big));
    sendMasked(fds[1], 0x8, "\x03\xf3");
    session.await(io);
    try std.testing.expectEqual(@as(u32, 0), f.service.live.sessions.load(.monotonic));
    try std.testing.expect(std.mem.indexOf(u8, Session.writtenNote(upgrade.context), "closed 1011: model_failed") != null);
}

test "live: a pool whose slots other models all hold is refused at once, not after the generation" {
    const Fake = struct {
        var nemotron_model: asr.Model = undefined;
        fn open(gpa: std.mem.Allocator, _: std.Io, _: []const u8, _: @import("model.zig").Pool.Options) anyerror!*@import("model.zig").Model {
            nemotron_model.metal = null;
            const m = try gpa.create(@import("model.zig").Model);
            m.* = .{ .gpa = gpa, .engine = .{ .nemotron_asr = &nemotron_model } };
            return m;
        }
        fn close(m: *@import("model.zig").Model, _: std.Io) void {
            std.testing.allocator.destroy(m);
        }
    };
    var f: Fixture = undefined;
    try f.init();
    defer f.deinit();
    f.service.pool.open_fn = Fake.open;
    f.service.pool.close_fn = Fake.close;
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const ws: websocket.Handshake = .{ .connection_upgrade = true, .key = "dGhlIHNhbXBsZSBub25jZQ==", .version = "13" };

    // With one other model held, a second slot is still free: opening yields for a generation rather than refusing.
    _ = try f.service.pool.acquire(io, "/other/one", "one", 1);
    f.service.pool.hold(io, "/other/one", true);
    defer f.service.pool.hold(io, "/other/one", false);
    const r1 = handle(&f.service, arena_state.allocator(), io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = ws });
    const s1: *Session = @ptrCast(@alignCast(r1.upgrade.?.context));
    defer s1.free();
    try std.testing.expectEqual(gpu.Item.After.again, Session.step(&s1.item, io));
    try std.testing.expect(!s1.item.short and !s1.broken);

    // With both slots held by other models, a third is refused at once.
    _ = try f.service.pool.acquire(io, "/other/two", "two", 1);
    f.service.pool.hold(io, "/other/two", true);
    defer f.service.pool.hold(io, "/other/two", false);
    const r2 = handle(&f.service, arena_state.allocator(), io, .{ .method = .GET, .path = path, .query = "", .body = "", .websocket = ws });
    const s2: *Session = @ptrCast(@alignCast(r2.upgrade.?.context));
    defer s2.free();
    _ = Session.step(&s2.item, io);
    try std.testing.expect(s2.item.short and s2.broken);
    try std.testing.expectEqual(Code.try_again, s2.ended.?.server.code);
    try std.testing.expectEqualStrings("busy", s2.ended.?.server.reason);
}
