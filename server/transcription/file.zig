//! `POST /v1/audio/transcriptions`: OpenAI's transcription call for a whole
//! recording, an hour or more. The handler reads the multipart upload
//! (`multipart.zig`) and opens a piece-by-piece decoder on its connection's
//! task, then queues a job; one GPU item runs the jobs in arrival order, a
//! piece per run: 2.56 s by Nemotron (`audio/transcript.zig`), between a
//! chat's steps, or a chunk of at most 35 s by Cohere Transcribe
//! (`chunked.zig`). Memory is the upload, the transcriber's state, and the
//! text, never the decoded recording. The answer is the whole transcript in
//! the asked format, or with `stream=true` server-sent events as text
//! becomes final. A client that leaves cancels between pieces. docs/guide/api-transcription.md § Transcription (files).
const std = @import("std");
const inference = @import("inference");
const config = @import("app").config;
const catalog = @import("app").catalog;
const audio_catalog = @import("app").audio.catalog;
const transcript = @import("app").audio.transcript;
const http = @import("../http.zig");
const request_log = @import("../request_log.zig");
const errors = @import("../errors.zig");
const gpu = @import("../gpu.zig");
const multipart = @import("../multipart.zig");
const router_mod = @import("../router.zig");
const Pipe = @import("../pipe.zig").Pipe;
const service_mod = @import("service.zig");
const chunked = @import("chunked.zig");
const model_mod = @import("model.zig");

const audio = inference.media.audio;
const asr = inference.transcription.stream;
const cohere = inference.transcription.file;
const Recognizer = audio_catalog.Recognizer;
const lookaheads = asr.lookaheads;
const boost = asr.boost;
const ApiError = errors.ApiError;

pub const path = router_mod.prefix ++ "/audio/transcriptions";
/// Files waiting for the transcriber at once; one more is `busy`. Each
/// holds its upload in memory while it waits.
pub const max_waiting = 16;
/// Bytes an event stream may hold between the worker and the socket; the
/// job parks rather than block the worker.
const pipe_capacity = 64 * 1024;
/// A form field's value, every one but the file and `phrases`.
const max_field_bytes = 1024;
const max_phrases_bytes = 8192;
const phrases_message = std.fmt.comptimePrint("phrases is a JSON array of at most {d} words or names, each at most {d} bytes", .{ boost.max_phrases, boost.max_phrase_bytes });
const too_long_message = std.fmt.comptimePrint("the recording is longer than {d} hours, the most Cohere Transcribe takes here", .{chunked.max_hours});
const poll_ms = 1000;
const keepalive_ms = 10_000;
const progress_ms = 1000;
/// While a generation or other requests wait for it, a file takes at most one
/// part in this many of the GPU's time: it has no deadline, and they have.
const beside_share = 4;

pub const Format = enum { json, text, verbose_json, srt, vtt };
pub const Style = cohere.Style;

/// A validated request; its strings are slices of the body.
pub const Request = struct {
    file: []const u8,
    model: ?[]const u8 = null,
    /// A `prompt_dictionary` key, or a comma-separated list of up to
    /// `asr.max_languages` (`ar,en,auto`), or a Cohere Transcribe code; null
    /// is `auto`.
    language: ?[]const u8 = null,
    format: Format = .json,
    /// `timestamp_granularities` was given.
    granularities: bool = false,
    segments: bool = true,
    words: bool = false,
    stream: bool = false,
    lookahead: usize = 3,
    lookahead_named: bool = false,
    /// Nemotron ASR's RNN-T beam width (1..asr.max_beam; 1 is greedy).
    beam: usize = 1,
    beam_named: bool = false,
    /// Cohere Transcribe's: null is verbatim.
    transcript_style: ?Style = null,
    /// Include per-language `alternatives` in JSON responses and `done` events.
    alternatives: bool = false,
    /// Words to lean toward (`phrases`, a JSON array), in the arena.
    phrases: []const []const u8 = &.{},

    /// Whether the answer shows times. Nemotron ASR's come with its text;
    /// Cohere Transcribe's cost a pass of their own, so a stream, whose
    /// events no format changes, has them only when
    /// `timestamp_granularities` asks.
    fn timed(self: Request) bool {
        if (self.stream or self.granularities) return self.granularities;
        return switch (self.format) {
            .json, .text => false,
            .verbose_json, .srt, .vtt => true,
        };
    }
};

/// Why a request was refused before it was queued.
pub const Problem = struct {
    code: []const u8 = "invalid_request",
    param: ?[]const u8 = null,
    message: []const u8 = "",
};

/// Reads the form: `file`, `model`, `language`, `response_format`,
/// `timestamp_granularities[]`, `stream`, and nuclis's `lookahead`,
/// `alternatives`, `phrases`, and `transcript_style`, whichever model they
/// are for (`admit`). Other fields OpenAI defines are ignored, but for those
/// that would change the text (`prompt`, `include[]`), which are refused.
pub fn parse(arena: std.mem.Allocator, body: []const u8, content_type: ?[]const u8, problem: *Problem) error{ Refused, OutOfMemory }!Request {
    const form = multipart.parse(arena, body, content_type orelse "", .{}) catch |err| return refuse(problem, null, switch (err) {
        error.NotMultipart => "the body must be multipart/form-data, with the audio as the part named file",
        error.InvalidBoundary => "the multipart content type names no usable boundary",
        error.TooManyParts => "more than 32 form fields",
        error.HeaderTooLarge => "a form part's headers exceed 1 KiB",
        error.MissingName => "a form part has no content-disposition name",
        error.TooManyFiles => "more than one file part: send one recording per request",
        error.Malformed => "the multipart body is malformed or truncated",
        error.OutOfMemory => return error.OutOfMemory,
    });
    var request: Request = .{ .file = "" };
    const file = form.file() orelse return refuse(problem, "file", "no file part: send the recording as the part named file");
    if (!std.mem.eql(u8, file.name, "file")) return refuse(problem, "file", "the file part must be named file");
    request.file = file.data;
    request.segments = false;
    for (form.parts) |part| {
        if (part.filename != null) continue;
        const name = part.name;
        const value = std.mem.trim(u8, part.data, " \t\r\n");
        const max_bytes: usize = if (std.mem.eql(u8, name, "phrases")) max_phrases_bytes else max_field_bytes;
        if (value.len > max_bytes) return refusef(arena, problem, "invalid_request", name, "{s} is longer than {d} bytes", .{ name, max_bytes });
        if (std.mem.eql(u8, name, "file")) {
            return refuse(problem, "file", "file must be a file part (with a filename), not a field");
        } else if (std.mem.eql(u8, name, "model")) {
            if (value.len > 0) request.model = value;
        } else if (std.mem.eql(u8, name, "language")) {
            if (value.len > 0 and !std.mem.eql(u8, value, "auto")) request.language = value;
        } else if (std.mem.eql(u8, name, "response_format")) {
            request.format = std.meta.stringToEnum(Format, value) orelse
                return refusef(arena, problem, "unsupported_feature", name, "response_format takes json, text, verbose_json, srt, or vtt, not {s}", .{value});
        } else if (std.mem.eql(u8, name, "timestamp_granularities[]") or std.mem.eql(u8, name, "timestamp_granularities")) {
            request.granularities = true;
            if (std.mem.eql(u8, value, "word")) {
                request.words = true;
            } else if (std.mem.eql(u8, value, "segment")) {
                request.segments = true;
            } else return refusef(arena, problem, "invalid_request", "timestamp_granularities", "timestamp_granularities takes word or segment, not {s}", .{value});
        } else if (std.mem.eql(u8, name, "stream")) {
            request.stream = parseBool(value) orelse return refusef(arena, problem, "invalid_request", name, "stream takes true or false, not {s}", .{value});
        } else if (std.mem.eql(u8, name, "lookahead")) {
            const n = std.fmt.parseInt(usize, value, 10) catch std.math.maxInt(usize);
            if (std.mem.indexOfScalar(usize, &lookaheads, n) == null)
                return refusef(arena, problem, "invalid_request", name, "lookahead takes 0, 3, 6, or 13 (rows of 80 ms), not {s}", .{value});
            request.lookahead = n;
            request.lookahead_named = true;
        } else if (std.mem.eql(u8, name, "beam")) {
            const n = std.fmt.parseInt(usize, value, 10) catch 0;
            if (n < 1 or n > asr.max_beam)
                return refusef(arena, problem, "invalid_request", name, "beam takes a whole number from 1 to {d}, not {s}", .{ asr.max_beam, value });
            request.beam = n;
            request.beam_named = true;
        } else if (std.mem.eql(u8, name, "transcript_style")) {
            request.transcript_style = std.meta.stringToEnum(Style, value) orelse
                return refusef(arena, problem, "invalid_request", name, "transcript_style takes verbatim or clean, not {s}", .{value});
        } else if (std.mem.eql(u8, name, "alternatives")) {
            request.alternatives = parseBool(value) orelse return refusef(arena, problem, "invalid_request", name, "alternatives takes true or false, not {s}", .{value});
        } else if (std.mem.eql(u8, name, "phrases")) {
            request.phrases = parsePhrases(arena, value) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Invalid => return refuse(problem, name, phrases_message),
            };
        } else if (std.mem.eql(u8, name, "prompt")) {
            if (value.len > 0) return refusef(arena, problem, "unsupported_feature", name, "the model takes no prompt text; language is its only hint", .{});
        } else if (std.mem.eql(u8, name, "include[]") or std.mem.eql(u8, name, "include")) {
            return refusef(arena, problem, "unsupported_feature", "include", "include ({s}) is not given: the decoder is greedy and keeps no log probabilities", .{value});
        }
    }
    // OpenAI's default: segments in verbose_json unless only words were asked for.
    if (!request.granularities) request.segments = true;
    if (request.granularities and request.format != .verbose_json and !request.stream)
        return refuse(problem, "timestamp_granularities", "timestamp_granularities needs response_format verbose_json (or stream)");
    if (request.stream and (request.format == .srt or request.format == .vtt))
        return refusef(arena, problem, "unsupported_feature", "stream", "stream gives events, not {s}: ask for {s} without stream", .{ @tagName(request.format), @tagName(request.format) });
    return request;
}

/// Refuses what `engine` does not take.
fn admit(arena: std.mem.Allocator, engine: Recognizer, request: Request, problem: *Problem) error{ Refused, OutOfMemory }!void {
    switch (engine) {
        .nemotron_asr => if (request.transcript_style != null)
            return refusef(arena, problem, "unsupported_feature", "transcript_style", "transcript_style is Cohere Transcribe's; Nemotron ASR has one style", .{}),
        .cohere_transcribe => {
            const field: ?[]const u8 = if (request.lookahead_named) "lookahead" else if (request.beam_named) "beam" else if (request.phrases.len > 0) "phrases" else if (request.alternatives) "alternatives" else null;
            if (field) |f| return refusef(arena, problem, "unsupported_feature", f, "{s} is Nemotron ASR's; Cohere Transcribe does not take it", .{f});
            if (request.language) |l| if (!languageCode(l))
                return refuse(problem, "language", "language takes one language code (ar, en, ja, …) or auto for Cohere Transcribe, not a locale or a list");
        },
    }
}

/// `admit`, and a language the model at `directory`, `engine`'s, does not
/// know: from its files, so that no model opens for it. Files that do not
/// say leave it to the open model.
fn admitTo(arena: std.mem.Allocator, io: std.Io, name: []const u8, directory: []const u8, engine: Recognizer, request: Request, problem: *Problem) error{ Refused, OutOfMemory }!void {
    try admit(arena, engine, request, problem);
    const list = request.language orelse return;
    const codes = try audio_catalog.transcriptionLanguages(arena, io, directory) orelse return;
    var asked = std.mem.splitScalar(u8, list, ',');
    while (asked.next()) |raw| {
        const code = std.mem.trim(u8, raw, " ");
        for (codes) |c| {
            if (std.mem.eql(u8, c, code)) break;
        } else {
            if (engine == .nemotron_asr) return refusef(arena, problem, "invalid_request", "language", unknown_locale, .{ list, name });
            return refusef(arena, problem, "invalid_request", "language", unknown_code, .{ code, name, try std.mem.join(arena, ", ", codes) });
        }
    }
}

const unknown_locale = "{s} is not a language of {s}: a locale (en-US, de-DE, fr-FR, es-US, …), a two-letter code (en, de, fr, …), or auto, or a list of them (ar,en,auto)";
const unknown_code = "{s} is not a language of {s}: one of {s}, or auto";

/// Shaped like a language code; which codes there are, the model says.
fn languageCode(s: []const u8) bool {
    if (s.len == 0 or s.len > 8) return false;
    for (s) |c| if (!std.ascii.isAlphabetic(c)) return false;
    return true;
}

fn parsePhrases(arena: std.mem.Allocator, value: []const u8) error{ Invalid, OutOfMemory }![]const []const u8 {
    const list = std.json.parseFromSliceLeaky([]const []const u8, arena, value, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.Invalid,
    };
    if (list.len > boost.max_phrases) return error.Invalid;
    for (list) |p| if (!boost.valid(p)) return error.Invalid;
    return list;
}

fn parseBool(value: []const u8) ?bool {
    if (std.ascii.eqlIgnoreCase(value, "true") or std.mem.eql(u8, value, "1")) return true;
    if (std.ascii.eqlIgnoreCase(value, "false") or std.mem.eql(u8, value, "0")) return false;
    return null;
}

fn refuse(problem: *Problem, param: ?[]const u8, message: []const u8) error{Refused} {
    problem.* = .{ .param = param, .message = message };
    return error.Refused;
}

fn refusef(arena: std.mem.Allocator, problem: *Problem, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) error{ Refused, OutOfMemory } {
    problem.* = .{ .code = code, .param = param, .message = try arena.print(format, args) };
    return error.Refused;
}

/// The route's queue and its one item; embedded in the transcription
/// service, which must not move once a request was queued.
pub const Files = struct {
    service: *service_mod.Service = undefined,
    /// `serve.transcription_bytes`: the route's body limit.
    max_bytes: usize = transcript.max_file_bytes,
    /// `serve.timeout`: how long a file may wait before it starts.
    timeout_ns: u64 = 300 * std.time.ns_per_s,
    /// Cohere Transcribe's longest recording, by its header and as read.
    max_samples: u64 = chunked.max_samples,

    /// Guards the list, `scheduled`, `parked`, `requests`, and each job's `state`.
    mutex: std.Io.Mutex = .init,
    head: ?*Job = null,
    tail: ?*Job = null,
    waiting: usize = 0,
    scheduled: bool = false,
    /// The job running waits for its client to take its events.
    parked: bool = false,
    requests: u64 = 0,
    /// Worker-only: the job running.
    active: ?*Job = null,
    /// Worker-only: when the last piece ended and how long it took.
    last_end: ?std.Io.Timestamp = null,
    last_ns: u64 = 0,
    item: gpu.Item = .{ .run = step, .short = true },

    pub fn register(self: *Files, gpa: std.mem.Allocator, router: *router_mod.Router, service: *service_mod.Service) !void {
        self.service = service;
        try router.addLimited(gpa, .POST, path, .{ .context = self, .handle = handle }, self.max_bytes);
    }

    fn handle(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, request: http.Request) http.Response {
        const self: *Files = @ptrCast(@alignCast(context));
        return self.answer(arena, io, request.body, request.content_type, request.peer, request.fields);
    }

    /// Validates, queues, and answers: the whole transcript once it is
    /// done, or the event stream once the job started. Every failure is a
    /// response.
    pub fn answer(self: *Files, arena: std.mem.Allocator, io: std.Io, body: []const u8, content_type: ?[]const u8, peer: ?http.Peer, fields: request_log.Fields) http.Response {
        const deadline = std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromNanoseconds(self.timeout_ns), .clock = .awake });
        // The server's stop is signalled once, to the next wait that can
        // see it: it must be `wait`'s, not a file read's here.
        const protection = io.swapCancelProtection(.blocked);
        const queued = self.enqueue(arena, io, body, content_type, peer, fields);
        _ = io.swapCancelProtection(protection);
        const job = switch (queued) {
            .refused => |r| return r,
            .job => |j| j,
        };
        const parsed = job.request;
        const event = if (parsed.stream) &job.ready else &job.done;
        switch (job.wait(io, event, deadline)) {
            .ready => {},
            .timed_out => {
                job.release(io);
                return refusal(arena, http.overloaded, "timeout", null, "overloaded: waited {d} s for the GPU without starting (timeout)", .{self.timeout_ns / std.time.ns_per_s});
            },
            .gone => {
                job.release(io);
                return refusal(arena, .bad_request, "cancelled", null, "the client closed the connection", .{});
            },
            .stopping => {
                job.release(io);
                var r = refusal(arena, .service_unavailable, "shutting_down", null, "the server is stopping", .{});
                r.close = true;
                return r;
            },
        }
        if (job.failure) |failure| {
            job.release(io);
            return .fromError(arena, failure);
        }
        if (parsed.stream) return .{
            .body = "",
            .content_type = "text/event-stream",
            .stream = .{ .context = job, .write = Job.writeStream, .note = Job.streamNote },
        };
        defer job.release(io);
        job.logTo(fields);
        const out = job.writeResponse(arena) catch return internal(arena);
        return .{ .body = out, .content_type = contentType(parsed.format), .note = job.note };
    }

    /// An open model's name when one takes `request`, which names none:
    /// what another client opened must not refuse it. Most recently used first.
    fn openFor(self: *Files, arena: std.mem.Allocator, io: std.Io, request: Request) ?[]const u8 {
        const service = self.service;
        const names = service.pool.openNames(io, arena) catch return null;
        for (names) |name| {
            var diag: config.Diagnostic = .{};
            const located = audio_catalog.locate(arena, io, service.root, service.registry, name, .transcription, false, &diag) catch continue;
            var problem: Problem = .{};
            const engine = located.engine.?; // checked: `locate` sets it for a transcription model
            admitTo(arena, io, name, located.directory, engine, request, &problem) catch continue;
            return name;
        }
        return null;
    }

    const Queued = union(enum) { refused: http.Response, job: *Job };

    /// Everything before the wait: the job in the queue, or why not.
    fn enqueue(self: *Files, arena: std.mem.Allocator, io: std.Io, body: []const u8, content_type: ?[]const u8, peer: ?http.Peer, fields: request_log.Fields) Queued {
        const service = self.service;
        const gpa = service.pool.gpa;
        var problem: Problem = .{};
        const parsed = parse(arena, body, content_type, &problem) catch |err| return switch (err) {
            error.Refused => .{ .refused = refusal(arena, .bad_request, problem.code, problem.param, "{s}", .{problem.message}) },
            error.OutOfMemory => .{ .refused = internal(arena) },
        };
        const name = parsed.model orelse self.openFor(arena, io, parsed) orelse service.default_model;
        var diag: config.Diagnostic = .{};
        const located = audio_catalog.locate(arena, io, service.root, service.registry, name, .transcription, false, &diag) catch |err| return switch (err) {
            error.WrongKind => .{ .refused = refusal(arena, .bad_request, "not_a_transcription_model", "model", "{s} is a {s} model; this route transcribes with a transcription model ({s})", .{ name, catalog.kindName(catalog.kindOf(service.registry, name)), service.default_model }) },
            error.ModelNotFound, error.ModelFileNotFound => .{ .refused = refusal(arena, .not_found, "model_not_found", "model", "{s}", .{diag.message()}) },
            error.OutOfMemory => .{ .refused = internal(arena) },
            else => .{ .refused = refusal(arena, .internal_server_error, "model_failed", "model", "{s}: {s}", .{ name, if (diag.len > 0) diag.message() else @errorName(err) }) },
        };
        fields.text("model", name);
        fields.flag("stream", parsed.stream);
        const engine = located.engine.?; // checked: `locate` sets it for a transcription model
        admitTo(arena, io, name, located.directory, engine, parsed, &problem) catch |err| return switch (err) {
            error.Refused => .{ .refused = refusal(arena, .bad_request, problem.code, problem.param, "{s}", .{problem.message}) },
            error.OutOfMemory => .{ .refused = internal(arena) },
        };
        const reader = audio.Reader.open(parsed.file) catch |err| return switch (err) {
            error.OutOfMemory => .{ .refused = internal(arena) },
            else => .{ .refused = refusal(arena, .bad_request, "invalid_audio", "file", "the file is not audio nuclis can read ({s}; or a 16 kHz mono WAV)", .{audio.readable}) },
        };
        if (engine == .cohere_transcribe and reader.total > self.max_samples) {
            var r = reader;
            r.close();
            return .{ .refused = refusal(arena, .bad_request, "audio_too_long", "file", too_long_message, .{}) };
        }
        var pipe: ?Pipe = if (parsed.stream) Pipe.init(gpa, pipe_capacity) catch null else null;
        if (parsed.stream and pipe == null) {
            var r = reader;
            r.close();
            return .{ .refused = internal(arena) };
        }
        const job = arena.create(Job) catch {
            var r = reader;
            r.close();
            if (pipe) |*p| p.deinit(gpa);
            return .{ .refused = internal(arena) };
        };
        job.* = .{
            .files = self,
            .request = parsed,
            .directory = located.directory,
            .name = name,
            .bytes = located.bytes,
            .engine = engine,
            .reader = reader,
            .texts = .{ .gpa = gpa },
            .segmenter = .init(gpa, if (parsed.language) |l| (if (std.mem.indexOfScalar(u8, l, ',') == null) l else null) else null),
            .pipe = pipe,
            .note_buffer = &.{},
            .message_buffer = &.{},
            .peer = peer,
            .fields = fields,
        };
        job.note_buffer = arena.alloc(u8, 512) catch {
            job.free(gpa);
            return .{ .refused = internal(arena) };
        };
        job.message_buffer = arena.alloc(u8, 1024) catch {
            job.free(gpa);
            return .{ .refused = internal(arena) };
        };
        self.submit(io, job) catch |err| {
            job.free(gpa);
            return switch (err) {
                error.Busy => .{ .refused = refusal(arena, http.overloaded, "busy", null, "overloaded: {d} transcription requests wait already; retry shortly", .{max_waiting}) },
                error.Stopped => .{ .refused = refusal(arena, .service_unavailable, "shutting_down", null, "the server is stopping", .{}) },
            };
        };
        return .{ .job = job };
    }

    fn submit(self: *Files, io: std.Io, job: *Job) error{ Busy, Stopped }!void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.waiting >= max_waiting) return error.Busy;
        if (!self.scheduled and !self.parked) {
            try self.service.executor.submit(io, &self.item);
            self.scheduled = true;
        }
        if (self.tail) |t| t.next = job else self.head = job;
        self.tail = job;
        self.waiting += 1;
        job.state = .queued;
    }

    /// Takes `job` out of the queue if it has not started: true when the
    /// worker will never touch it.
    fn withdraw(self: *Files, io: std.Io, job: *Job) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (job.state != .queued) return false;
        var previous: ?*Job = null;
        var cursor = self.head;
        while (cursor) |c| : ({
            previous = c;
            cursor = c.next;
        }) if (c == job) {
            if (previous) |p| p.next = c.next else self.head = c.next;
            if (self.tail == c) self.tail = previous;
            break;
        };
        self.waiting -= 1;
        job.state = .finished;
        job.done.set(io);
        return true;
    }

    /// The parked job's client took bytes (or left): schedule it again.
    fn unpark(self: *Files, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (!self.parked) return;
        self.service.executor.submit(io, &self.item) catch return;
        self.parked = false;
        self.scheduled = true;
    }

    /// The item: one piece of the job running, taking the next when it ends.
    fn step(item: *gpu.Item, io: std.Io) gpu.Item.After {
        const self: *Files = @alignCast(@fieldParentPtr("item", item));
        const job = self.active orelse blk: {
            self.mutex.lockUncancelable(io);
            const next = self.head orelse {
                item.short = true;
                self.scheduled = false;
                self.mutex.unlock(io);
                return .done;
            };
            // Opening the model may close the language model a generation
            // is running: it waits for the generation, not between its
            // steps. The job stays queued, where its deadline or its
            // client's leaving can still take it back.
            if (item.short and !(next.short() and self.service.pool.isOpen(io, next.directory))) {
                item.short = false;
                self.mutex.unlock(io);
                return .again;
            }
            self.head = next.next;
            if (self.head == null) self.tail = null;
            self.waiting -= 1;
            next.state = .active;
            self.mutex.unlock(io);
            self.active = next;
            break :blk next;
        };
        if (job.cancel.load(.acquire)) {
            self.finish(io, job);
            return self.afterJob(io);
        }
        if (!job.holding and !job.over) {
            item.short = job.short();
            self.start(io, job) catch |err| {
                job.failure = job.startFailure(err);
                job.ready.set(io);
                self.finish(io, job);
                return self.afterJob(io);
            };
            job.ready.set(io);
        }
        // Parked rather than blocked: the worker never waits on a client.
        if (!job.flush(io)) {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            self.parked = true;
            self.scheduled = false;
            return .done;
        }
        if (job.over) {
            self.finish(io, job);
            return self.afterJob(io);
        }
        const most = self.turn(io, job) orelse return .again;
        const started = std.Io.Clock.awake.now(io);
        job.advance(io, most);
        const ended = std.Io.Clock.awake.now(io);
        self.last_ns = nanos(started, ended);
        self.last_end = ended;
        return .again;
    }

    /// How many chunks `job` may take now, or null when it gives its turn
    /// back. Alone, all it has. While a generation waits between two steps,
    /// or another item is queued (speech queues itself after each of its
    /// chunks), one, within `beside_share`, and none while the file decodes.
    /// Other files never count: they wait in this item's own list.
    fn turn(self: *Files, io: std.Io, job: *Job) ?usize {
        const executor = self.service.executor;
        if (!executor.betweenSteps() and executor.stats(io).queued == 0) return cohere.max_group;
        if (self.last_end) |end| {
            const since: u64 = @intCast(@max(0, end.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())); // checked: non-negative, and a pause lasts less than 584 years
            if (since < (beside_share - 1) * self.last_ns) return null;
        }
        if (job.chunks) |*c| if (c.waits()) return null;
        return 1;
    }

    /// After a job ended: `.again` while another waits.
    fn afterJob(self: *Files, io: std.Io) gpu.Item.After {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.head != null) return .again;
        self.scheduled = false;
        return .done;
    }

    /// Opens the model if needed, holds it, and sets the job's transcriber.
    fn start(self: *Files, io: std.Io, job: *Job) !void {
        const pool = &self.service.pool;
        const gpa = pool.gpa;
        job.started = std.Io.Clock.awake.now(io);
        job.last_progress = job.started;
        const acquired = try pool.acquire(io, job.directory, job.name, job.bytes);
        job.load_ns = acquired.load_ns;
        pool.hold(io, job.directory, true);
        job.holding = true;
        errdefer {
            pool.hold(io, job.directory, false);
            job.holding = false;
        }
        switch (acquired.model.engine) {
            .nemotron_asr => |model| try startNemotron(gpa, job, model),
            .cohere_transcribe => |model| try startCohere(gpa, io, job, model),
        }
    }

    fn startNemotron(gpa: std.mem.Allocator, job: *Job, model: *asr.Model) !void {
        var prompts: [asr.max_languages]usize = .{model.default_prompt} ++ @as([asr.max_languages - 1]usize, @splat(0));
        const languages = if (job.request.language) |l| try model.languages(l, &prompts) else 1;
        job.transcriber = try asr.Transcriber.init(gpa, model, job.request.lookahead, prompts[0], if (model.metal != null) .metal else .cpu);
        errdefer {
            job.transcriber.?.deinit(); // checked: this errdefer follows its assignment
            job.transcriber = null;
        }
        if (languages > 1) try job.transcriber.?.setLanguages(prompts[0..languages]); // checked: assigned above
        if (job.request.beam > 1) try job.transcriber.?.setBeam(job.request.beam); // checked: assigned above
        if (job.request.phrases.len > 0) {
            job.phrases = try model.boost(gpa, job.request.phrases, boost.default_bonus, boost.default_follow);
            job.transcriber.?.setBoost(&job.phrases.?); // checked: both assigned above
        }
        errdefer if (job.phrases) |*p| {
            p.deinit();
            job.phrases = null;
        };
        job.run = try transcript.Run.init(gpa, &job.reader, &job.transcriber.?, &job.segmenter); // checked: assigned above
    }

    fn startCohere(gpa: std.mem.Allocator, io: std.Io, job: *Job, model: *const cohere.Model) !void {
        var prompt: cohere.Prompt = .{ .style = job.request.transcript_style orelse .verbatim };
        if (job.request.language) |l| prompt.language = model.names.language(l) orelse {
            job.failure = job.unknownCode(l, &model.names.languages);
            return error.UnknownLanguage;
        };
        job.chunks = @as(chunked.Run, undefined);
        errdefer job.chunks = null;
        try job.chunks.?.start(gpa, io, model, &job.reader, &job.texts, &job.segmenter, prompt, job.request.timed(), job.files.max_samples); // checked: assigned above
    }

    /// The job is over: its transcriber freed, the model no longer held,
    /// the stream closed, its waiter woken.
    fn finish(self: *Files, io: std.Io, job: *Job) void {
        const gpa = self.service.pool.gpa;
        job.writeNote();
        if (job.run) |*r| r.deinit(gpa);
        job.run = null;
        if (job.chunks) |*c| c.deinit();
        job.chunks = null;
        self.item.short = true;
        if (job.transcriber) |*t| t.deinit();
        job.transcriber = null;
        if (job.phrases) |*p| p.deinit();
        job.phrases = null;
        if (job.holding) self.service.pool.hold(io, job.directory, false);
        job.holding = false;
        job.pending.deinit(gpa);
        job.pending = .empty;
        if (job.pipe) |*p| p.close(io);
        self.active = null;
        {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);
            job.state = .finished;
            self.requests += 1;
        }
        job.done.set(io);
    }
};

/// One request: queued on the connection's task, transcribed on the
/// worker. It lives in the connection's arena; the worker allocates only
/// from the service's allocator, and the connection reads the segments
/// once the worker let go of the job.
const Job = struct {
    files: *Files,
    next: ?*Job = null,
    request: Request,
    directory: []const u8,
    name: []const u8,
    bytes: u64,
    engine: Recognizer,
    /// Opened on the connection's task, read by the worker, closed by `free`.
    reader: audio.Reader,
    /// Nemotron's transcript; Cohere Transcribe's segments, at the end and
    /// only when the request shows times.
    segmenter: transcript.Segmenter,
    /// Cohere Transcribe's.
    texts: chunked.Texts,
    /// With `stream`.
    pipe: ?Pipe,
    peer: ?http.Peer,
    /// Set by the connection when its client is gone; the worker stops
    /// before the next piece.
    cancel: std.atomic.Value(bool) = .init(false),
    /// Guarded by the files' mutex.
    state: enum { idle, queued, active, finished } = .idle,
    /// Set once the job started on the worker, or failed before.
    ready: std.Io.Event = .unset,
    /// Set once the worker can no longer touch the job.
    done: std.Io.Event = .unset,
    failure: ?ApiError = null,
    note: []const u8 = "",
    note_buffer: []u8,
    message_buffer: []u8,

    // Worker-only, while it runs.
    transcriber: ?asr.Transcriber = null,
    /// The phrases the transcriber borrows.
    phrases: ?boost.Boost = null,
    run: ?transcript.Run = null,
    /// Cohere Transcribe's, in place of `run` and `transcriber`; never
    /// moved, since its reading task points into it.
    chunks: ?chunked.Run = null,
    /// The slot's model is held: the job started and has not finished.
    holding: bool = false,
    /// No piece is left: the job ends once `pending` reached the pipe.
    over: bool = false,
    /// Event bytes the pipe has no room for yet.
    pending: std.ArrayList(u8) = .empty,
    /// Segments already sent as events.
    emitted: usize = 0,
    started: std.Io.Timestamp = undefined,
    last_progress: std.Io.Timestamp = undefined,
    load_ns: u64 = 0,
    first_segment_ns: ?u64 = null,
    elapsed_ns: u64 = 0,
    /// Counted with the note, before the segmenter is freed.
    segment_count: usize = 0,
    chunk_count: usize = 0,
    largest_group: usize = 0,
    truncated: usize = 0,
    /// The request's log fields, filled once the worker is done.
    fields: request_log.Fields = .{},
    /// The samples transcribed, kept from the run when `finish` frees it.
    fed: u64 = 0,
    /// Captured from `transcriber` at completion when `request.alternatives` is set.
    alternatives_arena: ?std.heap.ArenaAllocator = null,
    alternatives: ?[]const asr.Alternative = null,

    /// One piece, or at most `most` chunks: decoded, transcribed, segmented,
    /// and, for a stream, the events of what it finalized queued.
    fn advance(self: *Job, io: std.Io, most: usize) void {
        // Segments, or chunks' texts, that became final.
        const finalized = (if (self.chunks) |*c| c.step(most) else self.run.?.step()) catch |err| { // checked: `start` set one of the two before the first step; `finish` clears it only as the job leaves
            const read = @as(f64, @floatFromInt(if (self.chunks) |*c| c.read(err) else self.run.?.fed)) / audio.sample_rate; // checked: as above
            self.failure = switch (err) {
                error.UnsupportedAudioFormat => self.apiError(.bad_request, "invalid_audio", "file", "the audio stops decoding after {d:.1} s", .{read}),
                error.SamplesOutOfRange => self.apiError(.bad_request, "invalid_audio", "file", "the file's samples are far outside -1 to 1, before {d:.1} s", .{read}),
                error.AudioTooLong => self.apiError(.bad_request, "audio_too_long", "file", too_long_message, .{}),
                else => self.apiError(.internal_server_error, "model_failed", null, "the transcription failed after {d:.1} s of audio: {s}", .{ read, @errorName(err) }),
            };
            if (self.pipe != null) self.queueError();
            self.over = true;
            return;
        };
        const now = std.Io.Clock.awake.now(io);
        if (finalized > 0 and self.first_segment_ns == null) self.first_segment_ns = nanos(self.started, now);
        self.over = if (self.chunks) |*c| c.finished else self.run.?.finished; // checked: as above
        if (self.over) {
            self.elapsed_ns = nanos(self.started, now);
            if (self.request.alternatives) if (self.transcriber) |*t| {
                var a: std.heap.ArenaAllocator = .init(self.files.service.pool.gpa);
                if (t.alternatives(a.allocator())) |alts| {
                    self.alternatives_arena = a;
                    self.alternatives = alts;
                } else |_| a.deinit();
            };
        }
        if (self.pipe == null) return;
        self.queueEvents(now, finalized) catch {
            self.cancel.store(true, .release);
        };
    }

    /// Whether its pieces may run between a generation's steps: a chunk of
    /// Cohere Transcribe takes 0.2 s on Metal and seconds on the CPU.
    fn short(self: *const Job) bool {
        return self.engine == .nemotron_asr or self.files.service.pool.options.metal;
    }

    fn writeDelta(w: *std.Io.Writer, lead: []const u8, text: []const u8) !void {
        try w.writeAll("data: ");
        var json: std.json.Stringify = .{ .writer = w };
        try json.beginObject();
        try json.objectField("type");
        try json.write("transcript.text.delta");
        try json.objectField("delta");
        try json.beginWriteRaw();
        try w.print("\"{s}", .{lead});
        try std.json.Stringify.encodeJsonStringChars(text, .{}, w);
        try w.writeByte('"');
        json.endWriteRaw();
        try json.endObject();
        try w.writeAll("\n\n");
    }

    /// The transcript so far.
    fn writeText(self: *const Job, w: *std.Io.Writer) !void {
        switch (self.engine) {
            .nemotron_asr => try self.segmenter.writeText(w),
            .cohere_transcribe => try w.writeAll(self.texts.text()),
        }
    }

    fn queueEvents(self: *Job, now: std.Io.Timestamp, finalized: usize) !void {
        const gpa = self.files.service.pool.gpa;
        var out: std.Io.Writer.Allocating = .fromArrayList(gpa, &self.pending);
        defer self.pending = out.toArrayList();
        const w = &out.writer;
        const segments = self.segmenter.segments.items;
        if (self.engine == .cohere_transcribe) for (0..finalized) |i| try writeDelta(w, "", self.texts.delta(i));
        for (segments[self.emitted..]) |s| {
            if (self.engine == .nemotron_asr) try writeDelta(w, if (s.id > 0) " " else "", s.text);
            try w.writeAll("data: ");
            var json: std.json.Stringify = .{ .writer = w };
            try json.beginObject();
            try json.objectField("type");
            try json.write("transcript.text.segment");
            try transcript.writeSegmentFields(&json, &self.segmenter, s, self.request.words);
            try json.endObject();
            try w.writeAll("\n\n");
        }
        self.emitted = segments.len;
        const done = @as(f64, @floatFromInt(if (self.chunks) |*c| c.fed else self.run.?.fed)) / audio.sample_rate; // checked: called from `advance`, after `start` set one of the two
        if (self.over) {
            try w.writeAll("data: ");
            var json: std.json.Stringify = .{ .writer = w };
            try json.beginObject();
            try json.objectField("type");
            try json.write("transcript.text.done");
            try json.objectField("text");
            try json.beginWriteRaw();
            try w.writeByte('"');
            switch (self.engine) {
                .cohere_transcribe => try std.json.Stringify.encodeJsonStringChars(self.texts.text(), .{}, w),
                .nemotron_asr => for (segments, 0..) |s, i| {
                    if (i > 0) try w.writeByte(' ');
                    try std.json.Stringify.encodeJsonStringChars(s.text, .{}, w);
                },
            }
            try w.writeByte('"');
            json.endWriteRaw();
            try json.objectField("usage");
            try writeUsage(&json, done);
            if (self.alternatives) |alts| {
                try json.objectField("alternatives");
                try transcript.writeAlternatives(&json, alts);
            }
            try json.endObject();
            try w.writeAll("\n\n");
        } else if (nanos(self.last_progress, now) >= progress_ms * std.time.ns_per_ms) {
            self.last_progress = now;
            try w.print(": progress {d:.2} of {d:.2} s\n\n", .{ done, @as(f64, @floatFromInt(self.reader.total)) / audio.sample_rate });
        }
    }

    fn queueError(self: *Job) void {
        const gpa = self.files.service.pool.gpa;
        var out: std.Io.Writer.Allocating = .fromArrayList(gpa, &self.pending);
        defer self.pending = out.toArrayList();
        out.writer.writeAll("data: ") catch return;
        errors.write(&out.writer, self.failure.?) catch return; // checked: its one caller sets `failure` first
        out.writer.writeAll("\n") catch return;
    }

    /// Moves what fits of `pending` into the pipe; true once nothing waits.
    fn flush(self: *Job, io: std.Io) bool {
        const pipe = if (self.pipe) |*p| p else return true;
        if (self.pending.items.len == 0) return true;
        const n = @min(pipe.space(io), self.pending.items.len);
        // Within the free space, a write never waits.
        pipe.write(io, self.pending.items[0..n]) catch {
            self.cancel.store(true, .release);
            self.pending.clearRetainingCapacity();
            return true;
        };
        const rest = self.pending.items.len - n;
        std.mem.copyForwards(u8, self.pending.items[0..rest], self.pending.items[n..]);
        self.pending.shrinkRetainingCapacity(rest);
        return rest == 0;
    }

    /// The whole response once the worker let go: the transcript as asked.
    fn writeResponse(self: *Job, arena: std.mem.Allocator) ![]const u8 {
        var out: std.Io.Writer.Allocating = .init(arena);
        const w = &out.writer;
        const segments = self.segmenter.segments.items;
        const seconds = @as(f64, @floatFromInt(self.audioSamples())) / audio.sample_rate;
        switch (self.request.format) {
            .text => {
                try self.writeText(w);
                try w.writeByte('\n');
            },
            .srt => try transcript.writeSrt(w, segments),
            .vtt => try transcript.writeVtt(w, segments),
            .json, .verbose_json => {
                const verbose = self.request.format == .verbose_json;
                var json: std.json.Stringify = .{ .writer = w, .options = .{ .whitespace = .indent_2 } };
                try json.beginObject();
                if (verbose) {
                    try json.objectField("task");
                    try json.write("transcribe");
                    try json.objectField("language");
                    try json.write(self.language());
                    try json.objectField("duration");
                    try json.write(seconds);
                }
                try json.objectField("text");
                var text: std.Io.Writer.Allocating = .init(arena);
                try self.writeText(&text.writer);
                try json.write(text.written());
                if (verbose and self.request.segments) {
                    try json.objectField("segments");
                    try json.beginArray();
                    for (segments) |s| {
                        try json.beginObject();
                        try transcript.writeSegmentFields(&json, &self.segmenter, s, false);
                        try json.endObject();
                    }
                    try json.endArray();
                }
                if (verbose and self.request.words) {
                    try json.objectField("words");
                    try transcript.writeWords(&json, self.segmenter.words.items);
                }
                try json.objectField("usage");
                try writeUsage(&json, seconds);
                if (self.alternatives) |alts| {
                    try json.objectField("alternatives");
                    try transcript.writeAlternatives(&json, alts);
                }
                try json.endObject();
                try w.writeByte('\n');
            },
        }
        return out.written();
    }

    /// The samples transcribed: the run's count, kept past its end.
    fn audioSamples(self: *const Job) u64 {
        return self.fed;
    }

    /// The last tag's locale, or the prompt's; with several languages
    /// and no tag, the one chosen last (`transcript.Run.step`).
    fn language(self: *const Job) ?[]const u8 {
        return self.segmenter.language;
    }

    /// `code` came through `languageCode`: short, and ASCII letters.
    fn unknownCode(self: *Job, code: []const u8, codes: []const []const u8) ApiError {
        var buffer: [256]u8 = undefined;
        var list: std.Io.Writer = .fixed(&buffer);
        for (codes, 0..) |c, i| list.print("{s}{s}", .{ if (i > 0) ", " else "", c }) catch break;
        return self.apiError(.bad_request, "invalid_request", "language", unknown_code, .{ code, self.name, list.buffered() });
    }

    fn startFailure(self: *Job, err: anyerror) ApiError {
        if (self.failure) |f| return f;
        return switch (err) {
            error.UnknownLanguage => self.apiError(.bad_request, "invalid_request", "language", unknown_locale, .{ self.request.language.?, self.name }), // checked: the language errors come only from parsing `request.language`
            error.TooManyLanguages => self.apiError(.bad_request, "invalid_request", "language", "{s} names more than {d} languages", .{ self.request.language.?, asr.max_languages }), // checked: the language errors come only from parsing `request.language`
            error.DuplicateLanguage => self.apiError(.bad_request, "invalid_request", "language", "{s} names a language twice", .{self.request.language.?}), // checked: the language errors come only from parsing `request.language`
            error.FallbackNotLast => self.apiError(.bad_request, "invalid_request", "language", "{s}: auto may only come last, as the fallback", .{self.request.language.?}), // checked: the language errors come only from parsing `request.language`
            error.ModelTooLarge => self.apiError(.bad_request, "model_too_large", "model", "{s} needs {d:.1} GiB, more than the server's budget leaves beside the pinned models (serve.memory_bytes, --memory, --pin)", .{ self.name, @as(f64, @floatFromInt(self.bytes)) / (1 << 30) }), // checked: the language errors come only from parsing `request.language`
            error.Pinned => self.apiError(http.overloaded, "busy", "model", "overloaded: {s} needs the transcriber another request holds; retry shortly", .{self.name}),
            else => self.apiError(.internal_server_error, "model_failed", "model", "{s} did not transcribe: {s}", .{ self.name, @errorName(err) }),
        };
    }

    fn apiError(self: *Job, status: std.http.Status, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) ApiError {
        var err: ApiError = .init(status, code, std.fmt.bufPrint(self.message_buffer, format, args) catch code);
        err.param = param;
        return err;
    }

    fn writeNote(self: *Job) void {
        if (self.run) |r| self.fed = r.fed;
        if (self.chunks) |*c| {
            self.fed = c.fed;
            self.chunk_count = c.chunks;
            self.largest_group = c.largest_group;
            self.truncated = c.truncated;
        }
        self.segment_count = self.segmenter.segments.items.len;
        const seconds = @as(f64, @floatFromInt(self.fed)) / audio.sample_rate;
        const ms = @as(f64, @floatFromInt(self.elapsed_ns)) / std.time.ns_per_ms;
        self.note = if (self.failure) |f|
            std.fmt.bufPrint(self.note_buffer, "{s}: {s}", .{ f.code, f.message }) catch f.code
        else if (self.cancel.load(.acquire))
            std.fmt.bufPrint(self.note_buffer, "{s} · cancelled after {d:.1} s of audio", .{ self.name, seconds }) catch "cancelled"
        else
            std.fmt.bufPrint(self.note_buffer, "{s} · {d:.1} s of audio in {d:.2} s ({d:.1}× real time) · {d} {s} {d:.0} ms{s}", .{
                self.name,
                seconds,
                ms / 1000,
                if (ms > 0) seconds * 1000 / ms else 0,
                if (self.engine == .nemotron_asr) self.segment_count else self.chunk_count,
                if (self.engine == .nemotron_asr) "segments · first segment" else "chunks · first text",
                if (self.first_segment_ns) |ns| @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms else 0,
                if (self.load_ns > 0) " · opened the model" else "",
            }) catch self.name;
    }

    const Waited = enum { ready, timed_out, gone, stopping };

    /// Waits for `event` (the start, or the end), looking at the client
    /// every second; a job still queued at `deadline` is withdrawn. A
    /// cancellation (the server stops) is signalled once: it ends the job.
    fn wait(self: *Job, io: std.Io, event: *std.Io.Event, deadline: std.Io.Clock.Timestamp) Waited {
        const files = self.files;
        while (true) {
            event.waitTimeout(io, .{ .deadline = fromNow(io, poll_ms) }) catch |err| switch (err) {
                error.Timeout => {},
                error.Canceled => {
                    self.stop(io);
                    return .stopping;
                },
            };
            if (event.isSet()) return .ready;
            if (self.peer) |peer| if (peer.gone()) {
                self.stop(io);
                return .gone;
            };
            if (pastDeadline(io, deadline) and files.withdraw(io, self)) return .timed_out;
        }
    }

    /// The worker ends the job before its next piece, parked or not.
    fn stop(self: *Job, io: std.Io) void {
        self.cancel.store(true, .release);
        self.files.unpark(io);
    }

    /// The connection's side of the stream: drain the pipe into the body,
    /// wake a parked job once its client took bytes, keep the stream alive,
    /// and stop the job when the client goes.
    fn writeStream(context: *anyopaque, io: std.Io, body: *http.Body) bool {
        const self: *Job = @ptrCast(@alignCast(context));
        defer self.release(io);
        const pipe = &self.pipe.?; // checked: `writeStream` is installed only for a streamed job, which has a pipe
        var buffer: [16 * 1024]u8 = undefined;
        var quiet_since = std.Io.Clock.awake.now(io);
        while (true) {
            if (self.peer) |peer| if (peer.gone()) return self.abandon(io);
            const taken = pipe.take(io, &buffer, fromNow(io, poll_ms)) catch return self.abandon(io);
            switch (taken) {
                .closed => return true,
                .data => |bytes| {
                    body.send(bytes) catch return self.abandon(io);
                    quiet_since = std.Io.Clock.awake.now(io);
                    self.files.unpark(io);
                },
                .timeout => if (quiet_since.durationTo(std.Io.Clock.awake.now(io)).toMilliseconds() >= keepalive_ms) {
                    body.send(": transcribing\n\n") catch return self.abandon(io);
                    quiet_since = std.Io.Clock.awake.now(io);
                },
            }
        }
    }

    fn abandon(self: *Job, io: std.Io) bool {
        self.cancel.store(true, .release);
        self.pipe.?.abandon(io); // checked: called only from `writeStream`
        self.files.unpark(io);
        return false;
    }

    /// Waits until the worker can no longer touch the job (or takes it back
    /// unstarted), then frees what it holds.
    fn release(self: *Job, io: std.Io) void {
        if (!self.files.withdraw(io, self)) {
            while (true) {
                self.done.waitTimeout(io, .{ .deadline = fromNow(io, poll_ms) }) catch |err| switch (err) {
                    error.Timeout => {},
                    error.Canceled => self.cancel.store(true, .release),
                };
                if (self.done.isSet()) break;
                // A parked job finishes only once scheduled again.
                if (self.cancel.load(.acquire)) self.files.unpark(io);
            }
        }
        self.free(self.files.service.pool.gpa);
    }

    fn free(self: *Job, gpa: std.mem.Allocator) void {
        self.reader.close();
        self.segmenter.deinit();
        self.texts.deinit();
        if (self.alternatives_arena) |*a| a.deinit();
        self.alternatives_arena = null;
        self.alternatives = null;
        if (self.pipe) |*p| p.deinit(gpa);
    }

    fn streamNote(context: *anyopaque) []const u8 {
        const self: *Job = @ptrCast(@alignCast(context));
        self.logTo(self.fields);
        return if (self.cancel.load(.acquire) and self.note.len == 0) "cancelled: the client closed the connection" else self.note;
    }

    /// The request log's fields; only once the worker is done.
    fn logTo(self: *const Job, fields: request_log.Fields) void {
        if (self.failure) |f| fields.fail(f);
        const seconds = @as(f64, @floatFromInt(self.fed)) / audio.sample_rate;
        fields.float("audio_s", seconds, 2);
        if (self.elapsed_ns > 0) fields.float("real_time", seconds * std.time.ns_per_s / @as(f64, @floatFromInt(self.elapsed_ns)), 1);
        switch (self.engine) {
            .nemotron_asr => fields.int("segments", self.segment_count),
            .cohere_transcribe => {
                fields.int("chunks", self.chunk_count);
                fields.int("largest_group", self.largest_group);
                if (self.truncated > 0) fields.int("truncated_chunks", self.truncated);
            },
        }
        if (self.first_segment_ns) |ns| fields.ms("first_segment_ms", ns);
        if (self.load_ns > 0) fields.ms("open_ms", self.load_ns);
        if (self.failure == null) fields.text("finish_reason", if (self.cancel.load(.acquire)) "cancelled" else "done");
    }
};

fn writeUsage(json: *std.json.Stringify, seconds: f64) !void {
    try json.beginObject();
    try json.objectField("type");
    try json.write("duration");
    try json.objectField("seconds");
    try json.write(seconds);
    try json.endObject();
}

pub fn contentType(format: Format) []const u8 {
    return switch (format) {
        .json, .verbose_json => "application/json",
        .text, .srt => "text/plain; charset=utf-8",
        .vtt => "text/vtt; charset=utf-8",
    };
}

fn nanos(from: std.Io.Timestamp, to: std.Io.Timestamp) u64 {
    return @intCast(@max(0, from.durationTo(to).toNanoseconds())); // checked: clamped non-negative; spans of one request, below 584 years
}

fn fromNow(io: std.Io, ms: i64) std.Io.Clock.Timestamp {
    return std.Io.Clock.Timestamp.fromNow(io, .{ .raw = .fromMilliseconds(ms), .clock = .awake });
}

fn pastDeadline(io: std.Io, deadline: std.Io.Clock.Timestamp) bool {
    return std.Io.Clock.Timestamp.now(io, deadline.clock).compare(.gte, deadline);
}

fn refusal(arena: std.mem.Allocator, status: std.http.Status, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) http.Response {
    var err: ApiError = .init(status, code, arena.print(format, args) catch code);
    err.param = param;
    return .fromError(arena, err);
}

fn internal(arena: std.mem.Allocator) http.Response {
    return .fromError(arena, .init(.internal_server_error, "internal", "out of memory"));
}

// ----- tests: the form, and everything before the GPU -----

/// A form of `fields` and, when given, a file part named `file`.
fn testForm(arena: std.mem.Allocator, fields: []const [2][]const u8, file_bytes: ?[]const u8) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    for (fields) |f| try out.writer.print("--B\r\nContent-Disposition: form-data; name=\"{s}\"\r\n\r\n{s}\r\n", .{ f[0], f[1] });
    if (file_bytes) |bytes| try out.writer.print("--B\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n{s}\r\n", .{bytes});
    try out.writer.writeAll("--B--\r\n");
    return out.written();
}

const test_type = "multipart/form-data; boundary=B";

/// A 16 kHz mono 16-bit WAV of `n` silent samples.
fn testWav(arena: std.mem.Allocator, n: u32) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    const w = &out.writer;
    try w.writeAll("RIFF");
    try w.writeInt(u32, 36 + 2 * n, .little);
    try w.writeAll("WAVEfmt ");
    try w.writeInt(u32, 16, .little);
    try w.writeInt(u16, 1, .little);
    try w.writeInt(u16, 1, .little);
    try w.writeInt(u32, 16000, .little);
    try w.writeInt(u32, 32000, .little);
    try w.writeInt(u16, 2, .little);
    try w.writeInt(u16, 16, .little);
    try w.writeAll("data");
    try w.writeInt(u32, 2 * n, .little);
    try w.splatByteAll(0, 2 * n);
    return out.written();
}

test "the form: fields, defaults, granularities, and what is refused" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var problem: Problem = .{};
    const plain = try parse(arena, try testForm(arena, &.{.{ "model", "nemotron-asr-0.6b" }}, "RIFF"), test_type, &problem);
    try std.testing.expectEqualStrings("RIFF", plain.file);
    try std.testing.expectEqualStrings("nemotron-asr-0.6b", plain.model.?);
    try std.testing.expect(plain.language == null and plain.format == .json and plain.segments and !plain.words and !plain.stream and !plain.alternatives);
    try std.testing.expectEqual(@as(usize, 3), plain.lookahead);
    const full = try parse(arena, try testForm(arena, &.{
        .{ "language", "de-DE" },
        .{ "response_format", "verbose_json" },
        .{ "timestamp_granularities[]", "word" },
        .{ "stream", "true" },
        .{ "lookahead", "13" },
        .{ "alternatives", "true" },
        .{ "temperature", "0" },
        .{ "prompt", "" },
        .{ "phrases", "[\"Siobhan\", \"Dun Laoghaire\"]" },
    }, "x"), test_type, &problem);
    try std.testing.expectEqual(@as(usize, 2), full.phrases.len);
    try std.testing.expectEqualStrings("Dun Laoghaire", full.phrases[1]);
    try std.testing.expectEqualStrings("de-DE", full.language.?);
    try std.testing.expect(full.format == .verbose_json and full.words and !full.segments and full.stream and full.alternatives);
    try std.testing.expectEqual(@as(usize, 13), full.lookahead);
    try std.testing.expect((try parse(arena, try testForm(arena, &.{.{ "language", "auto" }}, "x"), test_type, &problem)).language == null);

    const cases = [_]struct { fields: []const [2][]const u8, file: ?[]const u8 = "x", code: []const u8 = "invalid_request", param: ?[]const u8 }{
        .{ .fields = &.{}, .file = null, .param = "file" },
        .{ .fields = &.{.{ "file", "not a file part" }}, .file = null, .param = "file" },
        .{ .fields = &.{.{ "response_format", "mp3" }}, .code = "unsupported_feature", .param = "response_format" },
        .{ .fields = &.{.{ "timestamp_granularities[]", "token" }}, .param = "timestamp_granularities" },
        .{ .fields = &.{.{ "timestamp_granularities[]", "word" }}, .param = "timestamp_granularities" },
        .{ .fields = &.{.{ "stream", "maybe" }}, .param = "stream" },
        .{ .fields = &.{ .{ "stream", "true" }, .{ "response_format", "srt" } }, .code = "unsupported_feature", .param = "stream" },
        .{ .fields = &.{.{ "lookahead", "4" }}, .param = "lookahead" },
        .{ .fields = &.{.{ "alternatives", "maybe" }}, .param = "alternatives" },
        .{ .fields = &.{.{ "phrases", "Siobhan" }}, .param = "phrases" },
        .{ .fields = &.{.{ "phrases", "[\"\"]" }}, .param = "phrases" },
        .{ .fields = &.{.{ "phrases", "[1]" }}, .param = "phrases" },
        .{ .fields = &.{.{ "prompt", "Names: Goethe." }}, .code = "unsupported_feature", .param = "prompt" },
        .{ .fields = &.{.{ "include[]", "logprobs" }}, .code = "unsupported_feature", .param = "include" },
        .{ .fields = &.{.{ "model", "m" ++ @import("term").text.repeat("mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm", 32) }}, .param = "model" },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {any}\n", .{case.fields});
        problem = .{};
        try std.testing.expectError(error.Refused, parse(arena, try testForm(arena, case.fields, case.file), test_type, &problem));
        try std.testing.expectEqualStrings(case.code, problem.code);
        try std.testing.expectEqualStrings(case.param.?, problem.param.?);
    }
    try std.testing.expectError(error.Refused, parse(arena, "{\"file\": 1}", "application/json", &problem));
    try std.testing.expectError(error.Refused, parse(arena, "--B\r\n", test_type, &problem));
    try std.testing.expectError(error.Refused, parse(arena, "--B--", null, &problem));
}

test "the form against the model: each takes its own fields, refused by name" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var problem: Problem = .{};
    const cases = [_]struct { engine: Recognizer = .cohere_transcribe, fields: []const [2][]const u8, code: []const u8 = "unsupported_feature", param: ?[]const u8 = null }{
        .{ .fields = &.{} },
        .{ .fields = &.{ .{ "language", "ar" }, .{ "transcript_style", "clean" }, .{ "response_format", "text" } } },
        .{ .fields = &.{ .{ "language", "auto" }, .{ "stream", "true" }, .{ "alternatives", "false" }, .{ "phrases", "[]" } } },
        .{ .fields = &.{.{ "lookahead", "3" }}, .param = "lookahead" },
        .{ .fields = &.{.{ "phrases", "[\"Siobhan\"]" }}, .param = "phrases" },
        .{ .fields = &.{.{ "alternatives", "true" }}, .param = "alternatives" },
        .{ .fields = &.{.{ "language", "ar,en" }}, .code = "invalid_request", .param = "language" },
        .{ .fields = &.{.{ "language", "de-DE" }}, .code = "invalid_request", .param = "language" },
        .{ .fields = &.{.{ "language", "abcdefghi" }}, .code = "invalid_request", .param = "language" },
        .{ .fields = &.{.{ "language", "\xff\xfe" }}, .code = "invalid_request", .param = "language" },
        .{ .fields = &.{ .{ "response_format", "verbose_json" }, .{ "timestamp_granularities[]", "word" } } },
        .{ .fields = &.{.{ "response_format", "srt" }} },
        .{ .fields = &.{.{ "response_format", "vtt" }} },
        .{ .fields = &.{ .{ "timestamp_granularities[]", "word" }, .{ "stream", "true" } } },
        .{ .engine = .nemotron_asr, .fields = &.{ .{ "language", "ar,en,auto" }, .{ "lookahead", "3" }, .{ "response_format", "vtt" } } },
        .{ .engine = .nemotron_asr, .fields = &.{.{ "transcript_style", "verbatim" }}, .param = "transcript_style" },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {any}\n", .{case.fields});
        problem = .{};
        const request = try parse(arena, try testForm(arena, case.fields, "x"), test_type, &problem);
        const param = case.param orelse {
            try admit(arena, case.engine, request, &problem);
            continue;
        };
        try std.testing.expectError(error.Refused, admit(arena, case.engine, request, &problem));
        try std.testing.expectEqualStrings(case.code, problem.code);
        try std.testing.expectEqualStrings(param, problem.param.?);
    }
    try std.testing.expectError(error.Refused, parse(arena, try testForm(arena, &.{.{ "transcript_style", "tidy" }}, "x"), test_type, &problem));
    try std.testing.expectEqualStrings("transcript_style", problem.param.?);
}

const nemotron_file = "models/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf";
const cohere_file = "models/handy-computer/cohere-transcribe-2.0-nano-gguf/cohere-transcribe-2.0-nano-Q8_0.gguf";

const Fixture = struct {
    tmp: std.testing.TmpDir,
    root: [:0]u8,
    executor: gpu.Executor,
    service: service_mod.Service,

    /// A root whose transcription models have files without weights.
    fn init(self: *Fixture, max_queued: usize) !void {
        const gpa = std.testing.allocator;
        const io = std.testing.io;
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        try self.tmp.dir.createDirPath(io, comptime std.fs.path.dirnamePosix(nemotron_file).?);
        try asr.writeInventory(gpa, io, self.tmp.dir, nemotron_file, &.{ "en-US", "de", "auto" });
        const header = try audio_catalog.testHeader(gpa, cohere.architecture, &.{});
        defer gpa.free(header);
        try self.tmp.dir.createDirPath(io, comptime std.fs.path.dirnamePosix(cohere_file).?);
        try self.tmp.dir.writeFile(io, .{ .sub_path = cohere_file, .data = header });
        self.root = try self.tmp.dir.realPathFileAlloc(io, ".", gpa);
        self.executor = .init(max_queued);
        self.service = .init(gpa, &self.executor, false, self.root, .{}, "nemotron-asr-0.6b");
        self.service.files.service = &self.service;
        self.service.files.timeout_ns = 20 * std.time.ns_per_ms;
    }

    fn deinit(self: *Fixture) void {
        self.service.deinit(std.testing.io);
        std.testing.allocator.free(self.root);
        self.tmp.cleanup();
    }
};

fn expectError(r: http.Response, status: std.http.Status, code: []const u8, param: ?[]const u8) !void {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    errdefer std.debug.print("got {d}: {s}\n", .{ @backingInt(r.status), r.body });
    try std.testing.expect(r.stream == null);
    try std.testing.expectEqual(status, r.status);
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena_state.allocator(), r.body, .{});
    const err = parsed.object.get("error").?.object;
    try std.testing.expectEqualStrings(code, err.get("code").?.string);
    if (param) |p| try std.testing.expectEqualStrings(p, err.get("param").?.string);
}

test "files: refusals before the GPU, a full queue, a file that never starts" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    const wav = try testWav(arena, 1600);
    {
        var f: Fixture = undefined;
        try f.init(4);
        defer f.deinit();
        const files = &f.service.files;
        try expectError(files.answer(arena, io, try testForm(arena, &.{.{ "model", "qwen3-tts-1.7b-customvoice" }}, wav), test_type, null, .{}), .bad_request, "not_a_transcription_model", "model");
        try expectError(files.answer(arena, io, try testForm(arena, &.{.{ "model", "laya" }}, wav), test_type, null, .{}), .bad_request, "not_a_transcription_model", "model");
        try expectError(files.answer(arena, io, try testForm(arena, &.{.{ "model", "whisper-1" }}, wav), test_type, null, .{}), .not_found, "model_not_found", "model");
        try expectError(files.answer(arena, io, try testForm(arena, &.{}, "not audio at all, not even close"), test_type, null, .{}), .bad_request, "invalid_audio", "file");
        try expectError(files.answer(arena, io, try testForm(arena, &.{}, null), test_type, null, .{}), .bad_request, "invalid_request", "file");
        // What the named model does not take, before the file is decoded.
        try expectError(files.answer(arena, io, try testForm(arena, &.{ .{ "model", "cohere-transcribe-2.0-nano" }, .{ "lookahead", "3" } }, "not audio"), test_type, null, .{}), .bad_request, "unsupported_feature", "lookahead");
        try expectError(files.answer(arena, io, try testForm(arena, &.{.{ "transcript_style", "clean" }}, "not audio"), test_type, null, .{}), .bad_request, "unsupported_feature", "transcript_style");
        // No worker runs: the file waits until its deadline, then leaves.
        try expectError(files.answer(arena, io, try testForm(arena, &.{}, wav), test_type, null, .{}), http.overloaded, "timeout", null);
        try std.testing.expect(files.head == null and files.waiting == 0);
    }
    {
        var f: Fixture = undefined;
        try f.init(0);
        defer f.deinit();
        try expectError(f.service.files.answer(arena, io, try testForm(arena, &.{}, wav), test_type, null, .{}), http.overloaded, "busy", null);
    }
}

test "files: a model that fails to open fails its request, and the next one too" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    f.service.files.timeout_ns = 60 * std.time.ns_per_s;
    var budget: @import("../memory.zig").Budget = .init(std.testing.allocator, 1 << 30);
    defer budget.deinit();
    f.service.pool.budget = &budget;
    var worker = try io.concurrent(gpu.Executor.run, .{ &f.executor, io });
    var joined = false;
    defer if (!joined) {
        f.executor.stop(io);
        worker.await(io);
    };
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const wav = try testWav(arena, 1600);
    try expectError(f.service.files.answer(arena, io, try testForm(arena, &.{}, wav), test_type, null, .{}), .internal_server_error, "model_failed", "model");
    try expectError(f.service.files.answer(arena, io, try testForm(arena, &.{.{ "stream", "true" }}, wav), test_type, null, .{}), .internal_server_error, "model_failed", "model");
    try expectError(f.service.files.answer(arena, io, try testForm(arena, &.{.{ "model", "cohere-transcribe-2.0-nano" }}, wav), test_type, null, .{}), .internal_server_error, "model_failed", "model");
    // A request wakes before its item's step returns and clears `scheduled`:
    // the worker is joined before the files' state is read.
    f.executor.stop(io);
    worker.await(io);
    joined = true;
    try std.testing.expectEqual(@as(u64, 3), f.service.files.requests);
    try std.testing.expect(f.service.files.item.short);
    try std.testing.expect(!f.service.files.scheduled and f.service.files.waiting == 0);
    try std.testing.expectEqual(@as(u64, 0), budget.resident(io));
    try std.testing.expectEqual(@as(u32, 0), f.service.pool.totalHeld());
}

/// `Files.answer` on its own task, its arena apart.
fn answerTask(files: *Files, arena: std.mem.Allocator, io: std.Io, body: []const u8) http.Response {
    return files.answer(arena, io, body, test_type, null, .{});
}

fn untilQueued(files: *Files, io: std.Io) !void {
    for (0..2000) |_| {
        {
            files.mutex.lockUncancelable(io);
            defer files.mutex.unlock(io);
            if (files.head != null) return;
        }
        try io.sleep(.fromMilliseconds(1), .awake);
    }
    return error.NeverQueued;
}

test "files: the server's stop ends a wait at once" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    const files = &f.service.files;
    files.timeout_ns = 5 * std.time.ns_per_s;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const form = try testForm(arena, &.{}, try testWav(arena, 1600));
    var waiting = try io.concurrent(answerTask, .{ files, arena, io, form });
    untilQueued(files, io) catch |err| {
        _ = waiting.cancel(io);
        return err;
    };
    const r = waiting.cancel(io);
    try std.testing.expect(r.close);
    try expectError(r, .service_unavailable, "shutting_down", null);
    try std.testing.expect(files.head == null and files.waiting == 0);
}

test "files: a file that waits for a generation is still queued, and times out" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    const files = &f.service.files;
    files.timeout_ns = 300 * std.time.ns_per_ms;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const form = try testForm(arena, &.{.{ "model", "cohere-transcribe-2.0-nano" }}, try testWav(arena, 1600));
    var waiting = try io.concurrent(answerTask, .{ files, arena, io, form });
    untilQueued(files, io) catch |err| {
        _ = waiting.cancel(io);
        return err;
    };
    // The worker's call between two steps of a generation.
    const after = Files.step(&files.item, io);
    const long = !files.item.short;
    // A job taken already would never end here: no worker runs it.
    const taken = files.active;
    if (taken) |job| files.finish(io, job);
    const r = waiting.await(io);
    try std.testing.expectEqual(gpu.Item.After.again, after);
    try std.testing.expect(long and taken == null);
    try expectError(r, http.overloaded, "timeout", null);
    try std.testing.expectEqual(gpu.Item.After.done, Files.step(&files.item, io));
    try std.testing.expect(files.item.short and !files.scheduled);
}

/// A GGUF header with the names Cohere Transcribe's prompt reads, no tensors.
fn testNames(arena: std.mem.Allocator) ![]const u8 {
    return audio_catalog.testHeader(arena, cohere.architecture, &.{
        .{ "stt.cohere_v2.prompt.languages", &.{ "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh" } },
        .{ "stt.cohere_v2.prompt.transcript_styles", &.{ "verbatim", "clean" } },
        .{ "stt.cohere_v2.no_space_languages", &.{ "ja", "zh" } },
    });
}

test "files: a GGUF nuclis does not run is refused before the queue, its key named" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try f.tmp.dir.writeFile(io, .{ .sub_path = "models/other.gguf", .data = try audio_catalog.testHeader(arena, "parakeet", &.{}) });
    try f.tmp.dir.createDirPath(io, "models/me/ears");
    const entries = [_]config.NamedModel{
        .{ .name = "ears", .entry = .{ .kind = .transcription, .repo = "me/ears", .file = "model.safetensors" } },
        .{ .name = "other", .entry = .{ .kind = .transcription, .path = "other.gguf" } },
    };
    f.service.registry = .{ .entries = &entries };
    const r = f.service.files.answer(arena, io, try testForm(arena, &.{.{ "model", "other" }}, try testWav(arena, 1600)), test_type, null, .{});
    try expectError(r, .internal_server_error, "model_failed", "model");
    try std.testing.expect(std.mem.indexOf(u8, r.body, "MissingMetadata at stt.") != null);
    // A checkpoint directory is none either; the answer names the pull.
    const ears = f.service.files.answer(arena, io, try testForm(arena, &.{.{ "model", "ears" }}, try testWav(arena, 1600)), test_type, null, .{});
    try expectError(ears, .internal_server_error, "model_failed", "model");
    try std.testing.expect(std.mem.indexOf(u8, ears.body, "nuclis model pull nemotron-asr-0.6b") != null);
}

test "files: an unknown language is refused before the queue" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    // No room in the queue: what reached it would be `busy`.
    try f.init(0);
    defer f.deinit();
    const files = &f.service.files;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try f.tmp.dir.writeFile(io, .{ .sub_path = cohere_file, .data = try testNames(arena) });
    const wav = try testWav(arena, 1600);
    const cases = [_]struct { model: []const u8, language: []const u8, known: bool }{
        .{ .model = "cohere-transcribe-2.0-nano", .language = "ru", .known = false },
        .{ .model = "cohere-transcribe-2.0-nano", .language = "ja", .known = true },
        .{ .model = "nemotron-asr-0.6b", .language = "xx", .known = false },
        .{ .model = "nemotron-asr-0.6b", .language = "de,xx,auto", .known = false },
        .{ .model = "nemotron-asr-0.6b", .language = "de, en-US,auto", .known = true },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {s} {s}\n", .{ case.model, case.language });
        const r = files.answer(arena, io, try testForm(arena, &.{ .{ "model", case.model }, .{ "language", case.language } }, wav), test_type, null, .{});
        if (case.known) try expectError(r, http.overloaded, "busy", null) else try expectError(r, .bad_request, "invalid_request", "language");
    }
}

test "files: without a model, the open one only when it takes the request" {
    const Fake = struct {
        var cohere_model: cohere.Model = undefined;
        fn open(gpa: std.mem.Allocator, _: std.Io, _: []const u8, _: service_mod.Pool.Options) anyerror!*model_mod.Model {
            const model = try gpa.create(model_mod.Model);
            cohere_model.metal = null;
            model.* = .{ .gpa = gpa, .engine = .{ .cohere_transcribe = &cohere_model } };
            return model;
        }
        fn close(model: *model_mod.Model, _: std.Io) void {
            std.testing.allocator.destroy(model);
        }
    };
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    const files = &f.service.files;
    f.service.pool.open_fn = Fake.open;
    f.service.pool.close_fn = Fake.close;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const name = "cohere-transcribe-2.0-nano";
    const gguf = "models/handy-computer/cohere-transcribe-2.0-nano-gguf/cohere-transcribe-2.0-nano-Q8_0.gguf";
    try f.tmp.dir.writeFile(io, .{ .sub_path = gguf, .data = try testNames(arena) });
    _ = try f.service.pool.acquire(io, try std.fs.path.join(arena, &.{ f.root, gguf }), name, 1);
    var problem: Problem = .{};
    const cases = [_]struct { fields: []const [2][]const u8, open: bool }{
        .{ .fields = &.{}, .open = true },
        .{ .fields = &.{ .{ "language", "ja" }, .{ "transcript_style", "clean" } }, .open = true },
        .{ .fields = &.{.{ "lookahead", "3" }}, .open = false },
        .{ .fields = &.{.{ "response_format", "srt" }}, .open = true },
        .{ .fields = &.{.{ "language", "en-US" }}, .open = false },
        .{ .fields = &.{.{ "language", "ru" }}, .open = false },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {any}\n", .{case.fields});
        const chosen = files.openFor(arena, io, try parse(arena, try testForm(arena, case.fields, "x"), test_type, &problem));
        if (case.open) try std.testing.expectEqualStrings(name, chosen.?) else try std.testing.expectEqual(@as(?[]const u8, null), chosen);
    }
    // The answer goes to the configured model, which takes it: it queues.
    const wav = try testWav(arena, 1600);
    try expectError(files.answer(arena, io, try testForm(arena, &.{.{ "lookahead", "3" }}, wav), test_type, null, .{}), http.overloaded, "timeout", null);
}

test "files: a recording past the limit is refused by its header" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(4);
    defer f.deinit();
    const files = &f.service.files;
    files.max_samples = 1600;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cohere_field = [2][]const u8{ "model", "cohere-transcribe-2.0-nano" };
    try expectError(files.answer(arena, io, try testForm(arena, &.{cohere_field}, try testWav(arena, 1601)), test_type, null, .{}), .bad_request, "audio_too_long", "file");
    try expectError(files.answer(arena, io, try testForm(arena, &.{cohere_field}, try testWav(arena, 1600)), test_type, null, .{}), http.overloaded, "timeout", null);
    // Nemotron ASR has no such limit.
    try expectError(files.answer(arena, io, try testForm(arena, &.{}, try testWav(arena, 1601)), test_type, null, .{}), http.overloaded, "timeout", null);
}

test "files: whether a request needs times" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var problem: Problem = .{};
    const cases = [_]struct { fields: []const [2][]const u8, timed: bool }{
        .{ .fields = &.{}, .timed = false },
        .{ .fields = &.{.{ "stream", "true" }}, .timed = false },
        .{ .fields = &.{ .{ "stream", "true" }, .{ "timestamp_granularities[]", "segment" } }, .timed = true },
        .{ .fields = &.{.{ "response_format", "text" }}, .timed = false },
        .{ .fields = &.{.{ "response_format", "verbose_json" }}, .timed = true },
        .{ .fields = &.{ .{ "stream", "true" }, .{ "response_format", "verbose_json" } }, .timed = false },
        .{ .fields = &.{ .{ "stream", "true" }, .{ "response_format", "verbose_json" }, .{ "timestamp_granularities[]", "word" } }, .timed = true },
        .{ .fields = &.{.{ "response_format", "srt" }}, .timed = true },
        .{ .fields = &.{.{ "response_format", "vtt" }}, .timed = true },
    };
    for (cases) |case| try std.testing.expectEqual(case.timed, (try parse(arena, try testForm(arena, case.fields, "x"), test_type, &problem)).timed());
}

/// A Cohere Transcribe job past its last chunk, two of them, the second
/// without word times; its `chunks` holds only what the events read.
fn testCohereJob(files: *Files, arena: std.mem.Allocator, request: Request) !*Job {
    const gpa = std.testing.allocator;
    const job = try arena.create(Job);
    job.* = .{
        .files = files,
        .request = request,
        .directory = "",
        .name = "cohere-transcribe-2.0-nano",
        .bytes = 0,
        .engine = .cohere_transcribe,
        .reader = undefined,
        .texts = .{ .gpa = gpa },
        .segmenter = .init(gpa, "en"),
        .pipe = null,
        .peer = null,
        .note_buffer = &.{},
        .message_buffer = &.{},
        .fed = 48_000,
        .over = true,
        .last_progress = std.Io.Clock.awake.now(std.testing.io),
    };
    errdefer job.segmenter.deinit();
    const words = [_]inference.transcription.alignment.Word{
        .{ .text = "One", .space = false, .labels = &.{1}, .time = .{ .start = 10, .end = 42 } },
        .{ .text = "two.", .space = true, .labels = &.{2}, .time = .{ .start = 50, .end = 80 } },
    };
    try job.segmenter.takeChunks(&.{
        .{ .span = .{ .start = 0, .end = 16_000 }, .tokens = &.{}, .text = "One two.", .truncated = false, .aligned = .{ .words = &words, .source = .boundary } },
        .{ .span = .{ .start = 16_000, .end = 48_000 }, .tokens = &.{}, .text = "Three.", .truncated = false, .aligned = null },
    }, true);
    errdefer job.texts.deinit();
    try job.texts.spaced.appendSlice(gpa, "One two. Three.");
    job.texts.added[0] = .{ .start = 0, .end = 8 };
    job.texts.added[1] = .{ .start = 8, .end = 15 };
    job.texts.added_count = 2;
    job.chunks = @as(chunked.Run, undefined);
    job.chunks.?.fed = 48_000; // checked: assigned above
    return job;
}

test "files: Cohere Transcribe's answers with times, a chunk without any keeping its text" {
    var f: Fixture = undefined;
    try f.init(1);
    defer f.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const cases = [_]struct { request: Request, want: []const u8 }{
        .{ .request = .{ .file = "", .format = .srt }, .want = "1\n00:00:00,100 --> 00:00:00,800\nOne two.\n\n2\n00:00:01,000 --> 00:00:03,000\nThree.\n\n" },
        .{ .request = .{ .file = "", .format = .text }, .want = "One two. Three.\n" },
    };
    for (cases) |case| {
        const job = try testCohereJob(&f.service.files, arena, case.request);
        defer job.segmenter.deinit();
        defer job.texts.deinit();
        try std.testing.expectEqualStrings(case.want, try job.writeResponse(arena));
    }
    const job = try testCohereJob(&f.service.files, arena, .{ .file = "", .format = .verbose_json, .granularities = true, .segments = true, .words = true });
    defer job.segmenter.deinit();
    defer job.texts.deinit();
    const root = (try std.json.parseFromSliceLeaky(std.json.Value, arena, try job.writeResponse(arena), .{})).object;
    try std.testing.expectEqualStrings("One two. Three.", root.get("text").?.string);
    try std.testing.expectEqualStrings("en", root.get("language").?.string);
    try std.testing.expectEqual(@as(usize, 2), root.get("segments").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 2), root.get("words").?.array.items.len);
}

test "files: a group's deltas are one a chunk, its segments come once, then done" {
    var f: Fixture = undefined;
    try f.init(1);
    defer f.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const job = try testCohereJob(&f.service.files, arena_state.allocator(), .{ .file = "", .stream = true, .granularities = true, .words = true });
    defer job.segmenter.deinit();
    defer job.texts.deinit();
    defer job.pending.deinit(std.testing.allocator);
    try job.queueEvents(std.Io.Clock.awake.now(std.testing.io), 2);
    const want = [_][]const u8{
        "{\"type\":\"transcript.text.delta\",\"delta\":\"One two.\"}",
        "{\"type\":\"transcript.text.delta\",\"delta\":\" Three.\"}",
        "{\"type\":\"transcript.text.segment\",\"id\":0,",
        "{\"type\":\"transcript.text.segment\",\"id\":1,",
        "{\"type\":\"transcript.text.done\",\"text\":\"One two. Three.\"",
    };
    var events = std.mem.tokenizeSequence(u8, job.pending.items, "\n\n");
    for (want) |start| {
        const event = events.next().?;
        try std.testing.expect(std.mem.startsWith(u8, event, "data: "));
        try std.testing.expectStringStartsWith(event["data: ".len..], start);
    }
    try std.testing.expectEqual(null, events.next());
}

/// Has `job`'s reading task run with `count` chunks ready.
fn testDecoded(job: *Job, count: usize) void {
    const front = &job.chunks.?.recording.front; // checked: `testCohereJob` sets it
    front.io = std.testing.io;
    front.mutex = .init;
    front.queued = count;
    front.closed = false;
    front.task = .{ .any_future = null, .result = {} };
}

test "files: beside a generation, a file still decoding gives its turn back" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(1);
    defer f.deinit();
    const files = &f.service.files;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const job = try testCohereJob(files, arena_state.allocator(), .{ .file = "" });
    defer job.segmenter.deinit();
    defer job.texts.deinit();
    job.over = false;
    job.holding = true;
    // Nothing else of its run is set: a step that went on would fail.
    testDecoded(job, 0);
    files.active = job;
    defer files.active = null;
    f.executor.between = true;
    try std.testing.expectEqual(gpu.Item.After.again, Files.step(&files.item, io));
    try std.testing.expectEqual(@as(?std.Io.Timestamp, null), files.last_end);
}

/// An item that queues itself again after each run, as speech does.
const Requeueing = struct {
    item: gpu.Item = .{ .run = run },
    runs: usize,

    fn run(item: *gpu.Item, _: std.Io) gpu.Item.After {
        const self: *Requeueing = @fieldParentPtr("item", item);
        self.runs -= 1;
        return if (self.runs > 0) .again else .done;
    }
};

/// The files' item but for the work: records each turn `job` gets.
const Turns = struct {
    item: gpu.Item = .{ .run = run },
    files: *Files,
    job: *Job,
    /// Chunks of the turns taken, 0 for one given back.
    taken: std.ArrayList(usize) = .empty,

    fn run(item: *gpu.Item, io: std.Io) gpu.Item.After {
        const self: *Turns = @fieldParentPtr("item", item);
        const most = self.files.turn(io, self.job) orelse 0;
        self.taken.appendBounded(most) catch return .done;
        if (most == cohere.max_group) return .done;
        // The first turn found no chunk; what the second took lasted an hour.
        testDecoded(self.job, cohere.max_group);
        if (most > 0) {
            self.files.last_end = std.Io.Clock.awake.now(io);
            self.files.last_ns = std.time.ns_per_hour;
        }
        return .again;
    }
};

test "files: beside an item that queues itself again, one chunk and then a pause; other files do not count" {
    const io = std.testing.io;
    var f: Fixture = undefined;
    try f.init(2);
    defer f.deinit();
    const files = &f.service.files;
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const job = try testCohereJob(files, arena_state.allocator(), .{ .file = "" });
    defer job.segmenter.deinit();
    defer job.texts.deinit();
    testDecoded(job, 0);
    // Another file waiting changes nothing.
    files.head = job;
    defer files.head = null;
    var buffer: [16]usize = undefined;
    var turns: Turns = .{ .files = files, .job = job, .taken = .initBuffer(&buffer) };
    var speech: Requeueing = .{ .runs = 5 };
    try f.executor.submit(io, &turns.item);
    try f.executor.submit(io, &speech.item);
    f.executor.stop(io);
    f.executor.run(io);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1, 0, 0, 0, cohere.max_group }, turns.taken.items);
}
