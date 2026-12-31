//! `nuclis transcribe`: speech to text with Nemotron 3.5 ASR
//! (`inference.transcription.stream`), or with Cohere Transcribe when the
//! model's file is its GGUF (`runCohere`: the file read as it goes and cut into
//! chunks, on Metal up to eight transcribed together). For Nemotron the file
//! is decoded in pieces and fed to one stream as the server's file route
//! feeds it (`audio/transcript.zig`, so both give the same text), or in 80 ms
//! pieces (`--stream`, printing each partial transcript as it changes).
//! `--format` writes the transcript, the JSON report (tokens with their
//! times, the timings), or subtitles from the segments; `--segments` adds the
//! segments to the first two. On Metal by default when built with it, else the
//! CPU reference.
//! docs/models/nemotron-asr.md.
const std = @import("std");
const inference = @import("inference");
const kit = @import("term").ui;
const config = @import("app").config;
const timing = @import("app").timing;
const transcript = @import("app").audio.transcript;
const audio_catalog = @import("app").audio.catalog;

const audio = inference.media.audio;
const asr = inference.transcription.stream;
const lookaheads = asr.lookaheads;
const boost = asr.boost;
const cohere = inference.transcription.file;

/// One `--stream` piece: 80 ms, one encoder row.
const piece_samples = 1280;

pub const Backend = inference.Backend;
/// Metal where the build has it.
pub const default_backend: Backend = if (inference.metal.enabled) .metal else .cpu;

pub const Format = enum { text, json, srt, vtt };

pub const Options = struct {
    file: ?[]const u8 = null,
    stream: bool = false,
    format: Format = .text,
    /// The segments, with their words in JSON.
    segments: bool = false,
    /// Each listed language's reading in JSON.
    alternatives: bool = false,
    /// Cohere Transcribe's clean transcript: no fillers or repetitions.
    clean: bool = false,
    lookahead: usize = 3,
    lookahead_named: bool = false,
    /// RNN-T beam width (1..asr.max_beam; 1 is greedy).
    beam: usize = 1,
    beam_named: bool = false,
    /// A `prompt_dictionary` key; null is the model's default (`auto`).
    language: ?[]const u8 = null,
    backend: Backend = default_backend,
    model: ?[]const u8 = null,
    /// `--phrase`, in order: words to lean toward.
    phrase_buf: [boost.max_phrases][]const u8 = undefined,
    phrase_count: usize = 0,

    pub fn phrases(self: *const Options) []const []const u8 {
        return self.phrase_buf[0..self.phrase_count];
    }
};

/// Parses the words after `transcribe`.
pub fn parseArgs(args: []const []const u8, diag: *config.Diagnostic) !Options {
    var o: Options = .{};
    var lookahead_set = false;
    var beam_set = false;
    var backend_set = false;
    var format_set = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const word = args[i];
        if (!std.mem.startsWith(u8, word, "--")) {
            if (o.file != null) {
                diag.set("transcribe takes one file; {s} is a second", .{word});
                return error.UnknownOption;
            }
            o.file = word;
            continue;
        }
        if (std.mem.eql(u8, word, "--stream") or std.mem.eql(u8, word, "--segments") or std.mem.eql(u8, word, "--alternatives") or std.mem.eql(u8, word, "--clean")) {
            const flag = if (std.mem.eql(u8, word, "--stream")) &o.stream else if (std.mem.eql(u8, word, "--segments")) &o.segments else if (std.mem.eql(u8, word, "--clean")) &o.clean else &o.alternatives;
            if (flag.*) return error.DuplicateOption;
            flag.* = true;
            continue;
        }
        if (std.mem.eql(u8, word, "--json")) {
            if (format_set) return error.DuplicateOption;
            format_set = true;
            o.format = .json;
            continue;
        }
        const takes_value = for ([_][]const u8{ "--lookahead", "--beam", "--language", "--backend", "--model", "--format", "--phrase" }) |known| {
            if (std.mem.eql(u8, word, known)) break true;
        } else false;
        if (!takes_value) {
            diag.set("{s} is not an option of transcribe (`nuclis transcribe --help`)", .{word});
            return error.UnknownOption;
        }
        i += 1;
        if (i == args.len) {
            diag.set("{s} needs a value", .{word});
            return error.MissingOptionValue;
        }
        const value = args[i];
        if (std.mem.eql(u8, word, "--lookahead")) {
            if (lookahead_set) return error.DuplicateOption;
            lookahead_set = true;
            o.lookahead_named = true;
            const n = std.fmt.parseInt(usize, value, 10) catch std.math.maxInt(usize);
            if (std.mem.indexOfScalar(usize, &lookaheads, n) == null) {
                diag.set("--lookahead takes 0, 3, 6, or 13 (rows of 80 ms), not {s}", .{value});
                return error.InvalidOptionValue;
            }
            o.lookahead = n;
        } else if (std.mem.eql(u8, word, "--beam")) {
            if (beam_set) return error.DuplicateOption;
            beam_set = true;
            o.beam_named = true;
            const n = std.fmt.parseInt(usize, value, 10) catch 0;
            if (n < 1 or n > asr.max_beam) {
                diag.set("--beam takes a whole number from 1 to {d}, not {s}", .{ asr.max_beam, value });
                return error.InvalidOptionValue;
            }
            o.beam = n;
        } else if (std.mem.eql(u8, word, "--language")) {
            if (o.language != null) return error.DuplicateOption;
            o.language = value;
        } else if (std.mem.eql(u8, word, "--backend")) {
            if (backend_set) return error.DuplicateOption;
            backend_set = true;
            o.backend = std.meta.stringToEnum(Backend, value) orelse {
                diag.set("--backend takes cpu or metal, not {s}", .{value});
                return error.InvalidOptionValue;
            };
        } else if (std.mem.eql(u8, word, "--model")) {
            if (o.model != null) return error.DuplicateOption;
            o.model = value;
        } else if (std.mem.eql(u8, word, "--phrase")) {
            if (o.phrase_count == boost.max_phrases) {
                diag.set("--phrase is given at most {d} times", .{boost.max_phrases});
                return error.InvalidOptionValue;
            }
            o.phrase_buf[o.phrase_count] = value;
            o.phrase_count += 1;
        } else if (std.mem.eql(u8, word, "--format")) {
            if (format_set) return error.DuplicateOption;
            format_set = true;
            o.format = std.meta.stringToEnum(Format, value) orelse {
                diag.set("--format takes text, json, srt, or vtt, not {s}", .{value});
                return error.InvalidOptionValue;
            };
        }
    }
    if (o.file == null) {
        diag.set("give the audio file to transcribe", .{});
        return error.MissingInput;
    }
    return o;
}

/// What `--format json` writes; the text report shows the same values.
const Report = struct {
    /// The segments' texts joined by spaces (special tokens skipped).
    text: []const u8,
    /// The locale of the language tag the model emitted, if any.
    language: ?[]const u8,
    /// The prompt it ran under (`auto` unless `--language` named one).
    prompt: []const u8,
    lookahead: usize,
    stream: bool,
    backend: []const u8,
    model: []const u8,
    audio_seconds: f64,
    /// The greedy path's log probability, blanks included.
    score: f64,
    tokens: []const TokenReport,
    /// With `--segments`, else null.
    segments: ?Segments = null,
    /// With `--alternatives`, else null.
    alternatives: ?Alternatives = null,
    timings: Timings,
};

/// Each listed language's reading, as JSON.
const Alternatives = struct {
    items: []const asr.Alternative,

    pub fn jsonStringify(self: Alternatives, w: *std.json.Stringify) std.Io.Writer.Error!void {
        try transcript.writeAlternatives(w, self.items);
    }
};

/// The segments with their words, as JSON.
const Segments = struct {
    segmenter: *const transcript.Segmenter,

    pub fn jsonStringify(self: Segments, w: *std.json.Stringify) std.Io.Writer.Error!void {
        try w.beginArray();
        for (self.segmenter.segments.items) |s| {
            try w.beginObject();
            try transcript.writeSegmentFields(w, self.segmenter, s, true);
            try w.endObject();
        }
        try w.endArray();
    }
};

const TokenReport = struct {
    id: u32,
    /// The piece with U+2581 as a space; a language tag as written.
    piece: []const u8,
    special: bool,
    start: f64,
    end: f64,
};

const Timings = struct {
    load_ms: f64,
    /// Reading the file and its header: the samples are decoded piece by
    /// piece within `transcribe_ms`.
    decode_audio_ms: f64,
    transcribe_ms: f64,
    /// Transcription time over the audio's duration.
    real_time_factor: f64,
};

/// Transcribes `o.file` with the GGUF at `model_path`, of `engine`'s.
pub fn run(gpa: std.mem.Allocator, io: std.Io, model_path: []const u8, engine: audio_catalog.Recognizer, o: Options, out: *std.Io.Writer, ui: kit.Ui, step: *kit.Step, diag: *config.Diagnostic) !void {
    if (o.backend == .metal and !inference.metal.enabled) {
        diag.set(config.no_metal_message, .{});
        return error.MetalNotEnabled;
    }
    if (engine == .cohere_transcribe) return runCohere(gpa, io, model_path, o, out, ui, step, diag);
    if (o.clean) {
        diag.set("--clean is Cohere Transcribe's transcript mode; Nemotron ASR writes one", .{});
        return error.InvalidOptionValue;
    }
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const path = o.file.?;

    var started = std.Io.Clock.awake.now(io);
    var refusal: asr.Refusal = .{};
    const model = asr.Model.openDiagnosed(gpa, io, model_path, &refusal) catch |err| {
        if (refusal.name()) |name| {
            diag.set("not the Nemotron ASR nuclis runs: {s} at {s} in {s}", .{ @errorName(err), name, model_path });
        } else diag.set("{s}: not a Nemotron 3.5 ASR GGUF nuclis can open ({s})", .{ model_path, @errorName(err) });
        return err;
    };
    defer model.close();
    if (o.backend == .metal) model.openMetal() catch |err| {
        diag.set("{s}: the Metal plan failed ({s}); run with --backend cpu", .{ model_path, @errorName(err) });
        return err;
    };
    const load_ns = timing.lap(io, &started);

    const prompt_name = o.language orelse "auto";
    var prompts: [asr.max_languages]usize = undefined;
    const languages = model.languages(prompt_name, &prompts) catch |err| {
        switch (err) {
            error.UnknownLanguage => diag.set("--language takes locales the model knows (en-US, de-DE, fr, auto, ...), not {s}", .{prompt_name}),
            error.TooManyLanguages => diag.set("--language takes at most {d} locales", .{asr.max_languages}),
            error.DuplicateLanguage => diag.set("--language names a language twice: {s}", .{prompt_name}),
            error.FallbackNotLast => diag.set("--language takes auto only last, as the fallback: {s}", .{prompt_name}),
        }
        return error.InvalidOptionValue;
    };

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(transcript.max_file_bytes)) catch |err| {
        switch (err) {
            error.StreamTooLong => diag.set("{s}: larger than {d} MB", .{ path, transcript.max_file_bytes >> 20 }),
            else => diag.set("{s}: {s}", .{ path, @errorName(err) }),
        }
        return err;
    };
    var reader = audio.Reader.open(bytes) catch |err| {
        if (err == error.UnsupportedAudioFormat) diag.set("{s}: not audio nuclis can read ({s}; or a 16 kHz mono WAV)", .{ path, audio.readable });
        return err;
    };
    defer reader.close();
    const decode_ns = timing.lap(io, &started);

    var transcriber = try asr.Transcriber.init(gpa, model, o.lookahead, prompts[0], switch (o.backend) {
        .cpu => .cpu,
        .metal => .metal,
    });
    defer transcriber.deinit();
    if (languages > 1) try transcriber.setLanguages(prompts[0..languages]);
    if (o.beam > 1) try transcriber.setBeam(o.beam);
    var phrases: ?boost.Boost = if (o.phrase_count == 0) null else model.boost(gpa, o.phrases(), boost.default_bonus, boost.default_follow) catch |err| switch (err) {
        error.InvalidPhrase => {
            diag.set("--phrase takes words: at most {d} bytes, no control characters", .{boost.max_phrase_bytes});
            return error.InvalidOptionValue;
        },
        else => return err,
    };
    defer if (phrases) |*p| p.deinit();
    if (phrases) |*p| transcriber.setBoost(p);
    var segmenter: transcript.Segmenter = .init(gpa, if (languages == 1 and prompts[0] != model.default_prompt) prompt_name else null);
    defer segmenter.deinit();
    var samples: u64 = 0;
    if (o.stream) {
        var shown: std.Io.Writer.Allocating = .init(arena);
        var piece: [piece_samples]f32 = undefined;
        while (true) {
            const n = reader.read(&piece) catch |err| return midway(diag, path, samples, err);
            if (n == 0) break;
            samples += n;
            const emitted = try transcriber.push(piece[0..n]);
            if (emitted > 0 and o.format == .text) try showPartial(arena, &transcriber, &shown, out, ui);
        }
        _ = try transcriber.finish();
        _ = try segmenter.update(model, transcriber.tokens.items, transcriber.rowsDecoded(), true);
        if (o.format == .text and ui.width != null) try out.writeAll("\r\x1b[2K");
    } else {
        var feeding: transcript.Run = try .init(gpa, &reader, &transcriber, &segmenter);
        defer feeding.deinit(gpa);
        var shown_seconds: u64 = 0;
        while (!feeding.finished) {
            _ = feeding.step() catch |err| {
                step.clear();
                return midway(diag, path, feeding.fed, err);
            };
            const fed_seconds = feeding.fed / audio.sample_rate;
            if (step.live() and fed_seconds != shown_seconds) {
                shown_seconds = fed_seconds;
                step.update("transcribing  {d} s of audio", .{fed_seconds});
            }
        }
        step.clear();
        samples = feeding.fed;
    }
    const transcribe_ns = timing.lap(io, &started);

    var text: std.Io.Writer.Allocating = .init(arena);
    try segmenter.writeText(&text.writer);
    const seconds = @as(f64, @floatFromInt(samples)) / audio.sample_rate;
    switch (o.format) {
        .srt => return transcript.writeSrt(out, segmenter.segments.items),
        .vtt => return transcript.writeVtt(out, segmenter.segments.items),
        .text, .json => {},
    }
    const tokens = try arena.alloc(TokenReport, transcriber.tokens.items.len);
    for (transcriber.tokens.items, tokens) |t, *r| {
        var piece: std.Io.Writer.Allocating = .init(arena);
        try model.table.writePiece(model.table.piece(t.id) orelse "", &piece.writer);
        const start = @as(f64, @floatFromInt(t.row)) * asr.seconds_per_row;
        r.* = .{ .id = t.id, .piece = piece.written(), .special = model.table.isSpecial(t.id), .start = start, .end = start + asr.seconds_per_row };
    }
    const report: Report = .{
        .text = text.written(),
        .language = transcriber.language(),
        .prompt = prompt_name,
        .lookahead = o.lookahead,
        .stream = o.stream,
        .backend = @tagName(o.backend),
        .model = model_path,
        .audio_seconds = seconds,
        .score = transcriber.score(),
        .tokens = tokens,
        .segments = if (o.segments) .{ .segmenter = &segmenter } else null,
        .alternatives = if (o.alternatives) .{ .items = try transcriber.alternatives(arena) } else null,
        .timings = .{
            .load_ms = timing.ms(load_ns),
            .decode_audio_ms = timing.ms(decode_ns),
            .transcribe_ms = timing.ms(transcribe_ns),
            .real_time_factor = if (seconds > 0) timing.ms(transcribe_ns) / 1000 / seconds else 0,
        },
    };
    if (o.format == .json) {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    const v = kit.values;
    try kit.blocks.header(out, ui, std.fs.path.basename(model_path), try std.fmt.allocPrint(arena, "{s} · lookahead {d} ({d} ms)", .{ report.backend, report.lookahead, (report.lookahead + 1) * 80 }));
    if (o.segments) {
        try writeSegments(out, ui, segmenter.segments.items);
    } else try out.print("{s}\n", .{report.text});
    try out.writeByte('\n');
    try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
        .{ .key = "Language", .value = report.language orelse "no language tag" },
        .{ .key = "Prompt", .value = report.prompt },
        .{ .key = "Audio", .value = try std.fmt.allocPrint(arena, "{f} in {f} · {d:.2}x real time", .{ v.duration(seconds), v.duration(report.timings.transcribe_ms / 1000), report.timings.real_time_factor }), .role = .emphasis },
        .{ .key = "Load", .value = try std.fmt.allocPrint(arena, "{f}", .{v.duration(report.timings.load_ms / 1000)}) },
    } }});
}

/// What `--format json` writes for Cohere Transcribe; the text report
/// shows the same values.
const CohereReport = struct {
    /// The chunks' texts joined.
    text: []const u8,
    /// The prompt's language; null when the model detected it, which it
    /// does not name.
    language: ?[]const u8,
    prompt: []const u8,
    mode: []const u8,
    backend: []const u8,
    model: []const u8,
    audio_seconds: f64,
    chunks: []const ChunkReport,
    /// With `--segments`, else null.
    segments: ?Segments = null,
    /// With `--segments`: the words no time was found for, whose text is in
    /// a segment without words; else null.
    unaligned_words: ?[]const UnalignedWord = null,
    timings: Timings,
};

const UnalignedWord = struct {
    word: []const u8,
    /// The chunk it was heard in, an index of `chunks`.
    chunk: usize,
};

const ChunkReport = struct {
    start: f64,
    end: f64,
    text: []const u8,
    tokens: []const u32,
    /// It stopped at the token limit, not at its end.
    truncated: bool,
    /// Where its word times come from: `boundary` (10 ms), `ctc` (80 ms),
    /// or `none` (more text than rows); null without `--segments` and for a
    /// chunk with no word to time, as silence.
    word_times: ?[]const u8 = null,
};

/// The live line of a recording's groups.
const CohereProgress = struct {
    step: *kit.Step,
    /// The file's length in seconds, as its container tells it.
    total: f64,

    fn show(self: *CohereProgress, seconds: f64) void {
        if (self.step.live()) self.step.update("transcribing  {d:.0} of {d:.0} s of audio", .{ @min(seconds, self.total), self.total });
    }
    fn done(context: *anyopaque, samples: usize) error{Canceled}!void {
        const self: *CohereProgress = @ptrCast(@alignCast(context));
        self.show(@as(f64, @floatFromInt(samples)) / audio.sample_rate);
    }
};

/// Cohere Transcribe on the GGUF at `model_path`: the recording split into
/// chunks of at most 35 s as it decodes, each decoded greedily, on Metal
/// several together, its words timed when the output shows times.
fn runCohere(gpa: std.mem.Allocator, io: std.Io, model_path: []const u8, o: Options, out: *std.Io.Writer, ui: kit.Ui, step: *kit.Step, diag: *config.Diagnostic) !void {
    const nemotron_only: ?[]const u8 = if (o.stream) "--stream" else if (o.lookahead_named) "--lookahead" else if (o.beam_named) "--beam" else if (o.phrase_count > 0) "--phrase" else if (o.alternatives) "--alternatives" else null;
    if (nemotron_only) |flag| {
        diag.set("{s} is Nemotron ASR's; Cohere Transcribe transcribes whole recordings", .{flag});
        return error.InvalidOptionValue;
    }
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const path = o.file.?;

    var started = std.Io.Clock.awake.now(io);
    const model = cohere.Model.open(gpa, io, model_path) catch |err| {
        switch (err) {
            error.FileNotFound => diag.set("{s}: no such file", .{model_path}),
            error.NotCohereTranscribe, error.UnsupportedArchitecture => diag.set("{s}: not a GGUF nuclis transcribes with (Cohere Transcribe's cohere_v2)", .{model_path}),
            else => diag.set("{s}: not a Cohere Transcribe file nuclis can open ({s})", .{ model_path, @errorName(err) }),
        }
        return err;
    };
    defer model.close(io);
    if (o.backend == .metal) model.openMetal() catch |err| {
        diag.set("{s}: the Metal plan failed ({s}); run with --backend cpu", .{ model_path, @errorName(err) });
        return err;
    };
    const load_ns = timing.lap(io, &started);

    const prompt_name = o.language orelse "auto";
    var prompt: cohere.Prompt = .{ .style = if (o.clean) .clean else .verbatim };
    if (!std.mem.eql(u8, prompt_name, "auto")) {
        prompt.language = model.names.language(prompt_name) orelse {
            const codes = try std.mem.join(arena, ", ", &model.names.languages);
            diag.set("--language takes one of {s}, or auto, not {s}", .{ codes, prompt_name });
            return error.InvalidOptionValue;
        };
    }

    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(transcript.max_file_bytes)) catch |err| {
        switch (err) {
            error.StreamTooLong => diag.set("{s}: larger than {d} MB", .{ path, transcript.max_file_bytes >> 20 }),
            else => diag.set("{s}: {s}", .{ path, @errorName(err) }),
        }
        return err;
    };
    var reader = audio.Reader.open(bytes) catch |err| {
        if (err == error.UnsupportedAudioFormat) diag.set("{s}: not audio nuclis can read ({s}; or a 16 kHz mono WAV)", .{ path, audio.readable });
        return err;
    };
    defer reader.close();
    var source: cohere.ReaderSource = try .init(gpa, &reader);
    defer source.deinit();
    const decode_ns = timing.lap(io, &started);

    var transcriber: cohere.Transcriber = try .init(gpa, io, model, switch (o.backend) {
        .cpu => .cpu,
        .metal => .metal,
    });
    defer transcriber.deinit();
    var timing_state: ?cohere.Timing = if (o.segments or o.format == .srt or o.format == .vtt) try model.timing(gpa, io) else null;
    defer if (timing_state) |*t| t.deinit();
    if (timing_state) |*t| transcriber.timing = t;
    var progress: CohereProgress = .{ .step = step, .total = @as(f64, @floatFromInt(reader.total)) / audio.sample_rate };
    progress.show(0);
    const result = transcriber.transcribeFrom(arena, source.source(), prompt, .{ .context = &progress, .done = CohereProgress.done }) catch |err| {
        step.clear();
        return if (err == error.SourceFailed) midway(diag, path, source.samples, source.failure.?) else err;
    };
    step.clear();
    const transcribe_ns = timing.lap(io, &started);
    const seconds = @as(f64, @floatFromInt(source.samples)) / audio.sample_rate;

    var segmenter: transcript.Segmenter = .init(gpa, if (prompt.language != null) prompt_name else null);
    defer segmenter.deinit();
    if (timing_state != null) try segmenter.takeChunks(result.chunks, model.spaced(prompt, result.text));
    var unaligned: std.ArrayList(UnalignedWord) = .empty;
    const chunks = try arena.alloc(ChunkReport, result.chunks.len);
    for (result.chunks, chunks, 0..) |c, *r, i| {
        r.* = .{ .start = @as(f64, @floatFromInt(c.span.start)) / audio.sample_rate, .end = @as(f64, @floatFromInt(c.span.end)) / audio.sample_rate, .text = c.text, .tokens = c.tokens, .truncated = c.truncated };
        if (c.aligned) |a| {
            if (a.source) |s| r.word_times = @tagName(s);
            for (a.words) |w| if (w.unaligned()) try unaligned.append(arena, .{ .word = w.text, .chunk = i });
        }
        if (c.truncated) std.log.warn("the chunk at {d:.1} s stopped at {d} tokens, before its end", .{ r.start, cohere.max_generated });
    }
    if (unaligned.items.len > 0) std.log.warn("{d} words have no time of their own: their chunk is too short for its text", .{unaligned.items.len});
    switch (o.format) {
        .srt => return transcript.writeSrt(out, segmenter.segments.items),
        .vtt => return transcript.writeVtt(out, segmenter.segments.items),
        .text, .json => {},
    }
    const report: CohereReport = .{
        .text = result.text,
        .language = if (prompt.language != null) prompt_name else null,
        .prompt = prompt_name,
        .mode = @tagName(prompt.style),
        .backend = @tagName(o.backend),
        .model = model_path,
        .audio_seconds = seconds,
        .chunks = chunks,
        .segments = if (o.segments) .{ .segmenter = &segmenter } else null,
        .unaligned_words = if (o.segments) unaligned.items else null,
        .timings = .{
            .load_ms = timing.ms(load_ns),
            .decode_audio_ms = timing.ms(decode_ns),
            .transcribe_ms = timing.ms(transcribe_ns),
            .real_time_factor = if (seconds > 0) timing.ms(transcribe_ns) / 1000 / seconds else 0,
        },
    };
    if (o.format == .json) {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    const v = kit.values;
    try kit.blocks.header(out, ui, std.fs.path.basename(model_path), try std.fmt.allocPrint(arena, "{s} · {s}", .{ report.backend, report.mode }));
    if (o.segments) {
        try writeSegments(out, ui, segmenter.segments.items);
        try out.writeByte('\n');
    } else try out.print("{s}\n\n", .{report.text});
    try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
        .{ .key = "Language", .value = report.language orelse "detected (the model does not name it)" },
        .{ .key = "Audio", .value = try std.fmt.allocPrint(arena, "{f} in {f} · {d:.2}x real time", .{ v.duration(seconds), v.duration(report.timings.transcribe_ms / 1000), report.timings.real_time_factor }), .role = .emphasis },
        .{ .key = "Chunks", .value = try std.fmt.allocPrint(arena, "{d} (35 s at most each)", .{chunks.len}) },
        .{ .key = "Load", .value = try std.fmt.allocPrint(arena, "{f}", .{v.duration(report.timings.load_ms / 1000)}) },
    } }});
}

/// One line a segment: its times, its language when known, its text.
fn writeSegments(out: *std.Io.Writer, ui: kit.Ui, segments: []const transcript.Segment) !void {
    for (segments) |seg| {
        try out.writeAll(ui.on(.muted));
        try transcript.writeTime(out, seg.start_ms, '.');
        try out.print(" {s} ", .{ui.glyphs.arrow});
        try transcript.writeTime(out, seg.end_ms, '.');
        try out.print("{s}{s}{s}  {s}\n", .{ if (seg.language != null) "  " else "", seg.language orelse "", ui.off(.muted), seg.text });
    }
}

/// The file stopped decoding after `samples`.
fn midway(diag: *config.Diagnostic, path: []const u8, samples: u64, err: anyerror) anyerror {
    if (err == error.UnsupportedAudioFormat) diag.set("{s}: the audio stops decoding after {d:.1} s", .{ path, @as(f64, @floatFromInt(samples)) / audio.sample_rate });
    return err;
}

/// Prints the transcript so far when it changed: in place on a terminal,
/// one line per change otherwise.
fn showPartial(arena: std.mem.Allocator, transcriber: *const asr.Transcriber, shown: *std.Io.Writer.Allocating, out: *std.Io.Writer, ui: kit.Ui) !void {
    var now: std.Io.Writer.Allocating = .init(arena);
    try transcriber.writeText(&now.writer);
    if (std.mem.eql(u8, now.written(), shown.written())) return;
    shown.clearRetainingCapacity();
    try shown.writer.writeAll(now.written());
    if (ui.width != null) {
        try out.print("\r\x1b[2K{s}{s}{s}", .{ ui.on(.muted), now.written(), ui.off(.muted) });
    } else try out.print("{s}\n", .{now.written()});
    try out.flush();
}

test "transcribe's options: one file, the lookaheads the model has, cpu or metal, a format" {
    var diag: config.Diagnostic = .{};
    const o = try parseArgs(&.{ "clip.wav", "--stream", "--lookahead", "13", "--language", "de-DE", "--json", "--model", "dir", "--segments", "--alternatives" }, &diag);
    try std.testing.expectEqualStrings("clip.wav", o.file.?);
    try std.testing.expect(o.stream and o.segments and o.alternatives);
    try std.testing.expectEqual(Format.json, o.format);
    try std.testing.expectEqual(@as(usize, 13), o.lookahead);
    try std.testing.expectEqualStrings("de-DE", o.language.?);
    try std.testing.expectEqualStrings("dir", o.model.?);
    const defaults = try parseArgs(&.{"clip.wav"}, &diag);
    try std.testing.expectEqual(@as(usize, 3), defaults.lookahead);
    try std.testing.expectEqual(default_backend, defaults.backend);
    try std.testing.expectEqual(Format.text, defaults.format);
    try std.testing.expect(!defaults.segments);
    try std.testing.expectEqual(Format.srt, (try parseArgs(&.{ "clip.wav", "--format", "srt" }, &diag)).format);
    try std.testing.expectEqual(Backend.cpu, (try parseArgs(&.{ "clip.wav", "--backend", "cpu" }, &diag)).backend);
    try std.testing.expectError(error.MissingInput, parseArgs(&.{"--stream"}, &diag));
    try std.testing.expectError(error.InvalidOptionValue, parseArgs(&.{ "a.wav", "--lookahead", "1" }, &diag));
    try std.testing.expectError(error.InvalidOptionValue, parseArgs(&.{ "a.wav", "--backend", "gpu" }, &diag));
    try std.testing.expectError(error.InvalidOptionValue, parseArgs(&.{ "a.wav", "--format", "docx" }, &diag));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "a.wav", "b.wav" }, &diag));
    try std.testing.expectError(error.UnknownOption, parseArgs(&.{ "a.wav", "--max-tokens", "4" }, &diag));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "a.wav", "--json", "--json" }, &diag));
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "a.wav", "--json", "--format", "vtt" }, &diag));
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "a.wav", "--language" }, &diag));
    const named = try parseArgs(&.{ "a.wav", "--clean", "--lookahead", "3", "--backend", "cpu" }, &diag);
    try std.testing.expect(named.clean and named.lookahead_named);
    try std.testing.expect(!defaults.clean and !defaults.lookahead_named);
    try std.testing.expectError(error.DuplicateOption, parseArgs(&.{ "a.wav", "--clean", "--clean" }, &diag));
}

test "Cohere Transcribe refuses Nemotron's options before opening the file" {
    var diag: config.Diagnostic = .{};
    var buffer: [64]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    var step: kit.Step = .{ .io = std.testing.io, .ui = .plain, .offset_s = 0 };
    const cases = [_]struct { Options, []const u8 }{
        .{ .{ .file = "a.wav", .stream = true }, "--stream is Nemotron" },
        .{ .{ .file = "a.wav", .lookahead = 3, .lookahead_named = true }, "--lookahead is Nemotron" },
        .{ .{ .file = "a.wav", .alternatives = true }, "--alternatives is Nemotron" },
    };
    for (cases) |case| {
        try std.testing.expectError(error.InvalidOptionValue, run(std.testing.allocator, std.testing.io, "nowhere/model.gguf", .cohere_transcribe, case[0], &out, .plain, &step, &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), case[1]) != null);
    }
    try std.testing.expectError(error.InvalidOptionValue, run(std.testing.allocator, std.testing.io, "nowhere/dir", .nemotron_asr, .{ .file = "a.wav", .clean = true, .backend = .cpu }, &out, .plain, &step, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--clean is Cohere") != null);
}

test "--backend metal without Metal is refused before anything is opened" {
    if (inference.metal.enabled) return error.SkipZigTest;
    var diag: config.Diagnostic = .{};
    var buffer: [64]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    var step: kit.Step = .{ .io = std.testing.io, .ui = .plain, .offset_s = 0 };
    try std.testing.expectError(error.MetalNotEnabled, run(std.testing.allocator, std.testing.io, "nowhere", .nemotron_asr, .{ .file = "a.wav", .backend = .metal }, &out, .plain, &step, &diag));
}
