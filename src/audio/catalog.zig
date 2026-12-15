//! Speech and transcription models by name: a registry entry of the kind,
//! an audio catalogue name (`qwen3-tts-1.7b-customvoice`, `drama-3`,
//! `nemotron-asr-0.6b`, `cohere-transcribe-2.0-nano`), or, for the commands
//! only, a checkpoint directory or a GGUF (Drama 3's and both transcription
//! models' whole model is one file). Shared by `nuclis speak`,
//! `nuclis transcribe`, and `nuclis serve`, which opens no path a client
//! names. docs/models/catalogue.md § The catalogue.
const std = @import("std");
const config = @import("../config.zig");
const catalog = @import("../catalog.zig");
const inference = @import("inference");

pub const Kind = enum {
    speech,
    transcription,

    fn model(self: Kind) catalog.ModelKind {
        return switch (self) {
            .speech => .speech,
            .transcription => .transcription,
        };
    }
};

pub const Located = struct {
    /// The checkpoint directory, or a one-file model's GGUF (`isFile`).
    directory: []const u8,
    /// The catalogue's entry when the name is one.
    entry: ?*const catalog.Artifact = null,
    /// What the weights (and a speech model's codec) hold on disk, from the
    /// catalogue when it pins them.
    bytes: u64 = 0,
    /// A transcription model's engine: set by `locate`, null from `resolve`.
    engine: ?Recognizer = null,
};

pub const Error = error{ WrongKind, ModelNotFound, MissingHome, PathEscapesModels, InvalidRegistryEntry } || RecognizerError;

/// The directory `name` names for a model of `kind`, without touching the
/// disk. A model of another kind is `WrongKind`; with `paths` false (the
/// server), a name the registry and the catalogue do not know is
/// `ModelNotFound` instead of a directory.
pub fn resolve(arena: std.mem.Allocator, root: ?[]const u8, registry: config.Models, name: []const u8, kind: Kind, paths: bool, diag: *config.Diagnostic) Error!Located {
    if (registry.find(name)) |entry| {
        const entry_kind = entry.kind orelse .generation;
        if (entry_kind != kind.model()) {
            diag.set("{s} is a registry entry of a {s} model; `{s}` opens a {s} model (an entry with \"kind\": \"{s}\")", .{ name, catalog.kindName(entry_kind), catalog.command(kind.model()), @tagName(kind), @tagName(kind) });
            return error.WrongKind;
        }
        const located = if (entry.path) |p| p else if (entry.repo != null and entry.file != null) try std.fs.path.join(arena, &.{ entry.repo.?, entry.file.? }) else {
            diag.set("models.{s} locates nothing: give it path, or repo and file", .{name});
            return error.InvalidRegistryEntry;
        };
        const full = try catalog.underModels(arena, root, located, diag);
        // A path to the weights names their directory.
        return .{ .directory = if (std.mem.endsWith(u8, full, ".safetensors")) std.fs.path.dirname(full) orelse full else full };
    }
    if (catalog.find(name)) |entry| {
        if (entry.kind != kind.model()) {
            diag.set("{s} is a {s} model of the catalogue; `{s}` opens a {s} model ({s})", .{ name, catalog.kindName(entry.kind), catalog.command(kind.model()), @tagName(kind), defaultName(kind) });
            return error.WrongKind;
        }
        return .{ .directory = try catalog.checkpointDirectory(arena, try catalog.underModels(arena, root, "", diag), entry), .entry = entry, .bytes = entry.totalSize() };
    }
    if (catalog.renamedAudio(name)) |now| {
        diag.set("{s} is now {s}: a speech model's name says CustomVoice or Base", .{ name, now });
        return error.ModelNotFound;
    }
    if (!paths) {
        diag.set("{s} is not a {s} model of the registry or the catalogue (`GET /v1/models` lists them)", .{ name, @tagName(kind) });
        return error.ModelNotFound;
    }
    return .{ .directory = try catalog.underModels(arena, root, name, diag) };
}

/// Whether a located model is one GGUF rather than a directory.
pub fn isFile(directory: []const u8) bool {
    return std.mem.endsWith(u8, directory, ".gguf");
}

/// The engine a located transcription model runs on. Opening checks that
/// the files are that engine's.
pub const Recognizer = enum {
    nemotron_asr,
    cohere_transcribe,

    /// Whether it transcribes audio as it arrives, not only whole recordings.
    pub fn streams(self: Recognizer) bool {
        return self == .nemotron_asr;
    }
};

pub const RecognizerError = error{ ModelFileNotFound, InvalidModelFile, Canceled } || DocumentError;
pub const DocumentError = error{ NotATranscriptionModel, UnsupportedModelFile, OutOfMemory };

/// The engine of the transcription model at `path`. A directory is a
/// Nemotron ASR checkpoint; a GGUF says it in `general.architecture`, read
/// from its header alone, within `inference.gguf.Limits`, and judged by
/// `ofDocument`.
pub fn recognizer(gpa: std.mem.Allocator, io: std.Io, path: []const u8, diag: *config.Diagnostic) RecognizerError!Recognizer {
    if (!isFile(path)) return .nemotron_asr;
    var doc = inference.gguf.open(gpa, io, path, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Canceled => return error.Canceled,
        error.FileNotFound => {
            diag.set("{s}: no such file", .{path});
            return error.ModelFileNotFound;
        },
        else => {
            diag.set("{s}: not a GGUF nuclis reads ({s})", .{ path, @errorName(err) });
            return error.InvalidModelFile;
        },
    };
    defer doc.deinit();
    return ofDocument(gpa, &doc, path, diag);
}

/// The engine of a parsed GGUF header. Another architecture is
/// `NotATranscriptionModel`, named in `diag`; a `parakeet` file that is not
/// the network nuclis runs is `UnsupportedModelFile`, with the metadata key
/// that says so. `path` is for the message.
pub fn ofDocument(gpa: std.mem.Allocator, doc: *const inference.gguf.Document, path: []const u8, diag: *config.Diagnostic) DocumentError!Recognizer {
    const architecture = doc.string("general.architecture") orelse {
        diag.set("{s}: the file declares no general.architecture", .{path});
        return error.NotATranscriptionModel;
    };
    const engine = ofArchitecture(architecture) orelse {
        diag.set("{s}: architecture {s} is not a transcription model's (Nemotron ASR's {s}, Cohere Transcribe's {s})", .{ path, if (printable(architecture)) architecture else "(unprintable)", inference.audio.parakeet.architecture, inference.audio.cohere.architecture });
        return error.NotATranscriptionModel;
    };
    if (engine == .nemotron_asr) {
        var refusal: inference.audio.parakeet.Refusal = .{};
        _ = inference.audio.parakeet.bindDiagnosed(gpa, doc, &refusal) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                // The key comes first: a long path may be cut.
                diag.set("not the Nemotron ASR nuclis runs: {s} at {s} in {s}", .{ @errorName(err), refusal.name() orelse "its tensors", path });
                return error.UnsupportedModelFile;
            },
        };
    }
    return engine;
}

/// The engine of a model that may not be on disk: its file's when that can
/// be read, for a catalogue entry not pulled the entry's, else null.
pub fn recognizerOf(gpa: std.mem.Allocator, io: std.Io, located: Located) error{ Canceled, OutOfMemory }!?Recognizer {
    if (located.engine) |engine| return engine;
    var diag: config.Diagnostic = .{};
    return recognizer(gpa, io, located.directory, &diag) catch |err| switch (err) {
        error.OutOfMemory, error.Canceled => |e| return e,
        error.ModelFileNotFound => if (located.entry) |entry| ofArchitecture(entry.architecture) else null,
        error.InvalidModelFile, error.NotATranscriptionModel, error.UnsupportedModelFile => null,
    };
}

/// The engine of a GGUF's `general.architecture`; null for any other model's.
pub fn ofArchitecture(architecture: []const u8) ?Recognizer {
    if (std.mem.eql(u8, architecture, inference.audio.parakeet.architecture)) return .nemotron_asr;
    if (std.mem.eql(u8, architecture, inference.audio.cohere.architecture)) return .cohere_transcribe;
    return null;
}

/// Whether a file's own string can go into a message: short, and nothing a
/// terminal would interpret.
fn printable(text: []const u8) bool {
    if (text.len == 0 or text.len > 64) return false;
    for (text) |c| if (c <= ' ' or c > '~') return false;
    return true;
}

/// Whether a parsed GGUF header declares Cohere Transcribe
/// (`general.architecture = "cohere_v2"`).
pub fn isCohereTranscribe(doc: *const inference.gguf.Document) bool {
    return ofArchitecture(doc.string("general.architecture") orelse return false) == .cohere_transcribe;
}

/// The `model_type` of a Nemotron ASR checkpoint's `config.json`.
pub const nemotron_model_type = "nemotron3_5_asr";

/// Whether `directory` holds NVIDIA's Nemotron ASR checkpoint, by its
/// `config.json` alone. False when that is missing or unread.
pub fn isNemotronCheckpoint(gpa: std.mem.Allocator, io: std.Io, directory: []const u8) error{OutOfMemory}!bool {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const text = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ directory, "config.json" }), arena, .limited(1024 * 1024)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    const Json = struct { model_type: []const u8 = "" };
    const parsed = std.json.parseFromSliceLeaky(Json, arena, text, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    return std.mem.eql(u8, parsed.model_type, nemotron_model_type);
}

/// Whether a parsed GGUF header declares an OmniVoice / VoiceTut-TTS model
/// (`general.architecture = "audiocpp"` with `audiocpp.model_spec.family =
/// "omnivoice"`, or `general.architecture = "omnivoice"`).
pub fn isOmniVoice(doc: *const inference.gguf.Document) bool {
    const arch = doc.string("general.architecture") orelse return false;
    if (std.mem.eql(u8, arch, inference.models.omnivoice.family_name)) return true;
    if (!std.mem.eql(u8, arch, inference.models.omnivoice.container_architecture)) return false;
    const family = doc.string("audiocpp.model_spec.family") orelse return false;
    return std.mem.eql(u8, family, inference.models.omnivoice.family_name);
}

/// `resolve`, then the weights' presence: `ModelFileNotFound` names the
/// pull that fetches them. `bytes` is the files' size on disk. A
/// transcription model's `engine` is read here too, so a GGUF of another
/// architecture is refused before anything opens it.
pub fn locate(arena: std.mem.Allocator, io: std.Io, root: ?[]const u8, registry: config.Models, name: []const u8, kind: Kind, paths: bool, diag: *config.Diagnostic) Error!Located {
    var located = try resolve(arena, root, registry, name, kind, paths, diag);
    var bytes: u64 = 0;
    const single: []const []const u8 = &.{""};
    for (if (isFile(located.directory)) single else files(kind)) |file| {
        const path = if (file.len == 0) located.directory else try std.fs.path.join(arena, &.{ located.directory, file });
        const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch {
            if (located.entry) |e|
                diag.set("{s}: not pulled yet (`nuclis model pull {s}` fetches it, {d} MB)", .{ name, e.name, e.totalSize() / 1_000_000 })
            else
                diag.set("{s}: no {s} (a {s} GGUF or checkpoint directory, a registry entry of kind {s}, or a catalogue name such as {s})", .{ located.directory, if (file.len == 0) "such file" else file, @tagName(kind), @tagName(kind), defaultName(kind) });
            return error.ModelFileNotFound;
        };
        bytes += stat.size;
    }
    located.bytes = bytes;
    if (kind == .transcription) located.engine = try recognizer(arena, io, located.directory, diag);
    return located;
}

/// The files a checkpoint of `kind` cannot open without, beside its
/// configuration and tokenizer.
fn files(kind: Kind) []const []const u8 {
    return switch (kind) {
        .speech => &.{ "model.safetensors", "speech_tokenizer/model.safetensors" },
        .transcription => &.{"model.safetensors"},
    };
}

fn defaultName(kind: Kind) []const u8 {
    return switch (kind) {
        .speech => "qwen3-tts-1.7b-customvoice",
        .transcription => "nemotron-asr-0.6b",
    };
}

/// What a speech checkpoint on disk says about itself. Strings live in
/// `arena`.
pub const Mode = catalog.SpeechMode;

/// `directory`'s mode, from its `config.json` alone (a GGUF is Drama 3,
/// which clones); null when it is not a speech checkpoint nuclis opens.
pub fn speechMode(arena: std.mem.Allocator, io: std.Io, directory: []const u8) !?Mode {
    if (isFile(directory)) return .clone;
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(arena, &.{ directory, "config.json" }), arena, .limited(1024 * 1024)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    var parsed = inference.models.qwen3_tts.parseConfig(arena, bytes, null) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();
    return modeOf(&parsed);
}

fn modeOf(parsed: *const inference.models.qwen3_tts.Config) Mode {
    return if (parsed.clones()) .clone else if (parsed.designs()) .design else .speakers;
}

pub const Described = struct {
    mode: Mode,
    speakers: []const []const u8,
    /// Each speaker's dialect (`sichuan_dialect`), or null; by `speakers`' index.
    dialects: []const ?[]const u8,
    /// The `language` values besides `auto`: the codec's language ids.
    languages: []const []const u8,
    instructions: bool,
    /// The weights' dtype (`BF16`), or `mixed` / GGUF quantization (`Q8_0`).
    quantization: []const u8,
    /// Engine architecture name (`qwen3_tts`, `drama3`, `omnivoice`).
    architecture: []const u8 = "qwen3_tts",
    /// Output sample rate in Hz.
    sample_rate: u32 = 24000,
};

/// Reads `directory`'s `config.json` (and `generation_config.json`) with the
/// parse `nuclis speak` runs and the weights' safetensors header, or for a
/// speech GGUF reads its GGUF header. Null when missing or not a speech
/// checkpoint nuclis opens.
pub fn describeSpeech(arena: std.mem.Allocator, io: std.Io, directory: []const u8) !?Described {
    if (isFile(directory)) {
        var doc = inference.gguf.open(arena, io, directory, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer doc.deinit();
        if (isOmniVoice(&doc)) {
            return .{
                .mode = .clone,
                .speakers = &.{},
                .dialects = &.{},
                .languages = try arena.dupe([]const u8, &.{inference.models.omnivoice_text.default_language}),
                .instructions = true,
                .quantization = "Q8_0",
                .architecture = inference.models.omnivoice.family_name,
                .sample_rate = inference.models.omnivoice_speech.sample_rate,
            };
        }
        if (doc.string("general.architecture")) |arch| if (std.mem.eql(u8, arch, "drama3")) {
            return .{
                .mode = .clone,
                .speakers = &.{},
                .dialects = &.{},
                .languages = &.{},
                .instructions = false,
                .quantization = "Q4_K",
                .architecture = "drama3",
                .sample_rate = inference.models.drama3_speech.sample_rate,
            };
        };
        return null;
    }
    const max_config_bytes = 1024 * 1024;
    const cwd = std.Io.Dir.cwd();
    const config_json = cwd.readFileAlloc(io, try std.fs.path.join(arena, &.{ directory, "config.json" }), arena, .limited(max_config_bytes)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const generation_json = cwd.readFileAlloc(io, try std.fs.path.join(arena, &.{ directory, "generation_config.json" }), arena, .limited(max_config_bytes)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => null,
    };
    var parsed = inference.models.qwen3_tts.parseConfig(arena, config_json, generation_json) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer parsed.deinit();
    const speakers = try arena.alloc([]const u8, parsed.speakers.len);
    const dialects = try arena.alloc(?[]const u8, parsed.speakers.len);
    for (speakers, dialects, parsed.speakers) |*name, *dialect, s| {
        name.* = try arena.dupe(u8, s.name);
        dialect.* = if (s.dialect) |d| try arena.dupe(u8, d) else null;
    }
    const languages = try arena.alloc([]const u8, parsed.languages.len);
    for (languages, parsed.languages) |*name, l| name.* = try arena.dupe(u8, l.name);
    var weights = inference.safetensors.open(arena, io, try std.fs.path.join(arena, &.{ directory, "model.safetensors" }), .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer weights.deinit();
    var dtype: ?inference.safetensors.Dtype = null;
    for (weights.tensors) |t| {
        if (dtype != null and dtype.? != t.dtype) break;
        dtype = t.dtype;
    } else if (dtype) |d| return .{ .mode = modeOf(&parsed), .speakers = speakers, .dialects = dialects, .languages = languages, .instructions = parsed.takesInstruction(), .quantization = try std.ascii.allocUpperString(arena, @tagName(d)) };
    return .{ .mode = modeOf(&parsed), .speakers = speakers, .dialects = dialects, .languages = languages, .instructions = parsed.takesInstruction(), .quantization = "mixed" };
}

/// The `language` values a transcription model takes, from its files:
/// Nemotron ASR's prompt names, sorted (`auto`, `de-DE`, `fr`, …), out of
/// its GGUF or a checkpoint's `processor_config.json`, or Cohere
/// Transcribe's codes (`ar`, `de`, …). Null when the file is missing or
/// unread.
pub fn transcriptionLanguages(arena: std.mem.Allocator, io: std.Io, directory: []const u8) !?[]const []const u8 {
    if (isFile(directory)) return fileLanguages(arena, io, directory) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const path = try std.fs.path.join(arena, &.{ directory, "processor_config.json" });
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(1024 * 1024)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const Json = struct { prompt_dictionary: std.json.ArrayHashMap(u32) };
    const parsed = std.json.parseFromSliceLeaky(Json, arena, text, .{ .ignore_unknown_fields = true }) catch return null;
    const sorted = try arena.dupe([]const u8, parsed.prompt_dictionary.map.keys());
    sortNames(sorted);
    return sorted;
}

fn sortNames(names: [][]const u8) void {
    std.mem.sort([]const u8, names, {}, struct {
        fn less(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.less);
}

/// Nemotron ASR's prompt names in its GGUF, and how many are read at most.
const locales_key = "stt.parakeet.prompt.dictionary.locales";
const max_locales = 4096;

fn fileLanguages(arena: std.mem.Allocator, io: std.Io, path: []const u8) !?[]const []const u8 {
    var mapped = try inference.weights.Mapped.open(arena, io, path);
    defer mapped.deinit(io);
    const doc = &mapped.document;
    const directory = mapped.mapping.memory[0..@intCast(doc.directory_bytes)]; // checked: the parser read the directory from this file
    switch (ofArchitecture(doc.string("general.architecture") orelse return null) orelse return null) {
        .cohere_transcribe => {
            const names = try inference.audio.cohere.Names.read(doc, directory, .{});
            const codes = try arena.alloc([]const u8, names.languages.len);
            for (codes, names.languages) |*code, name| code.* = try arena.dupe(u8, name);
            return codes;
        },
        .nemotron_asr => {
            const array = switch (doc.get(locales_key) orelse return null) {
                .array => |a| a,
                else => return null,
            };
            if (array.count == 0 or array.count > max_locales) return null;
            var reader = try inference.gguf.ArrayReader.init(array, directory, .{});
            const names = try arena.alloc([]const u8, @intCast(array.count)); // checked: at most `max_locales`
            for (names) |*name| {
                const text = (try reader.nextString()) orelse return null;
                if (!printable(text)) return null;
                name.* = try arena.dupe(u8, text);
            }
            sortNames(names);
            return names;
        },
    }
}

/// One string array of `testHeader`.
pub const TestArray = struct { []const u8, []const []const u8 };

/// For tests: a GGUF of `architecture` (null declares none) with these
/// string arrays and no tensors; the caller's.
pub fn testHeader(gpa: std.mem.Allocator, architecture: ?[]const u8, arrays: []const TestArray) ![]const u8 {
    var out: std.Io.Writer.Allocating = .init(gpa);
    errdefer out.deinit();
    const w = &out.writer;
    const string = struct {
        fn write(to: *std.Io.Writer, text: []const u8) !void {
            try to.writeInt(u64, text.len, .little);
            try to.writeAll(text);
        }
    }.write;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, arrays.len + @intFromBool(architecture != null), .little);
    if (architecture) |name| {
        try string(w, "general.architecture");
        try w.writeInt(u32, @backingInt(inference.gguf.Type.string), .little);
        try string(w, name);
    }
    for (arrays) |a| {
        try string(w, a[0]);
        try w.writeInt(u32, @backingInt(inference.gguf.Type.array), .little);
        try w.writeInt(u32, @backingInt(inference.gguf.Type.string), .little);
        try w.writeInt(u64, a[1].len, .little);
        for (a[1]) |v| try string(w, v);
    }
    try w.splatByteAll(0, 64);
    return out.toOwnedSlice();
}

test "names resolve by kind; another kind's name is refused by name; the server takes no path" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const voice = try resolve(arena, "/r", .{}, "qwen3-tts-1.7b-customvoice", .speech, false, &diag);
    try std.testing.expectEqualStrings("/r/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice", voice.directory);
    try std.testing.expect(voice.entry.?.traits.instructions);
    const ears = try resolve(arena, "/r", .{}, "nemotron-asr-0.6b", .transcription, false, &diag);
    const gguf_path = "/r/models/handy-computer/cohere-transcribe-2.0-nano-gguf/cohere-transcribe-2.0-nano-Q8_0.gguf";
    try std.testing.expectEqualStrings(gguf_path, (try resolve(arena, "/r", .{}, "cohere-transcribe-2.0-nano", .transcription, true, &diag)).directory);
    const whole = try resolve(arena, "/r", .{}, "cohere-transcribe-2.0-nano", .transcription, false, &diag);
    try std.testing.expectEqualStrings(gguf_path, whole.directory);
    // Not on disk: the catalogue says which engine each would run on.
    const io = std.testing.io;
    try std.testing.expectEqual(Recognizer.cohere_transcribe, (try recognizerOf(arena, io, whole)).?);
    try std.testing.expectEqual(Recognizer.nemotron_asr, (try recognizerOf(arena, io, ears)).?);
    try std.testing.expect(Recognizer.nemotron_asr.streams() and !Recognizer.cohere_transcribe.streams());
    try std.testing.expectEqual(null, try recognizerOf(arena, io, .{ .directory = "/r/nowhere.gguf" }));
    for (&catalog.artifacts) |*a| if (a.kind == .transcription) try std.testing.expect(ofArchitecture(a.architecture) != null);
    try std.testing.expectEqual(null, try transcriptionLanguages(arena, std.testing.io, "/r/nowhere.gguf"));
    try std.testing.expectEqualStrings("/r/models/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf/nemotron-3.5-asr-streaming-0.6b-Q8_0.gguf", ears.directory);
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", .{}, "nemotron-asr-0.6b", .speech, true, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "transcription model") != null);
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", .{}, "qwen3.8-27b", .speech, true, &diag));
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", .{}, "laya", .transcription, true, &diag));
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", .{}, "embeddinggemma-2", .speech, true, &diag));
    try std.testing.expectError(error.ModelNotFound, resolve(arena, "/r", .{}, "/etc/voice", .speech, false, &diag));
    try std.testing.expectEqualStrings("/etc/voice", (try resolve(arena, "/r", .{}, "/etc/voice", .speech, true, &diag)).directory);
    try std.testing.expectEqualStrings("/r/models/Qwen/x", (try resolve(arena, "/r", .{}, "Qwen/x", .speech, true, &diag)).directory);
    const entries = [_]config.NamedModel{
        .{ .name = "mine", .entry = .{ .kind = .speech, .repo = "me/voice", .file = "model.safetensors" } },
        .{ .name = "chat", .entry = .{ .path = "chat.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    try std.testing.expectEqualStrings("/r/models/me/voice", (try resolve(arena, "/r", registry, "mine", .speech, false, &diag)).directory);
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", registry, "mine", .transcription, false, &diag));
    try std.testing.expectError(error.WrongKind, resolve(arena, "/r", registry, "chat", .speech, false, &diag));
}

test "a model not pulled names the pull that fetches it" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", arena);
    try std.testing.expectError(error.ModelFileNotFound, locate(arena, std.testing.io, root, .{}, "qwen3-tts-0.6b-customvoice", .speech, false, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "nuclis model pull qwen3-tts-0.6b-customvoice") != null);
    // An old name is refused with the one it became, for a path-taking command too.
    try std.testing.expectError(error.ModelNotFound, resolve(arena, root, .{}, "qwen3-tts-1.7b", .speech, true, &diag));
    try std.testing.expectEqualStrings("qwen3-tts-1.7b is now qwen3-tts-1.7b-customvoice: a speech model's name says CustomVoice or Base", diag.message());
    // NVIDIA's checkpoint alone does not stand for the catalogue's file, but
    // opens by path and by registry entry.
    const io = std.testing.io;
    const checkpoint = "nvidia/nemotron-3.5-asr-streaming-0.6b";
    try tmp.dir.createDirPath(io, "models/" ++ checkpoint);
    try tmp.dir.writeFile(io, .{ .sub_path = "models/" ++ checkpoint ++ "/model.safetensors", .data = "abcd" });
    try std.testing.expectError(error.ModelFileNotFound, locate(arena, io, root, .{}, "nemotron-asr-0.6b", .transcription, true, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "nuclis model pull nemotron-asr-0.6b") != null);
    const entries = [_]config.NamedModel{.{ .name = "old", .entry = .{ .kind = .transcription, .repo = checkpoint, .file = "model.safetensors" } }};
    for ([_]Located{
        try locate(arena, io, root, .{}, checkpoint, .transcription, true, &diag),
        try locate(arena, io, root, .{ .entries = &entries }, "old", .transcription, false, &diag),
    }) |old| {
        try std.testing.expectEqual(@as(u64, 4), old.bytes);
        try std.testing.expectEqual(Recognizer.nemotron_asr, old.engine.?);
    }
    const entry = catalog.find("nemotron-asr-0.6b").?;
    try tmp.dir.createDirPath(io, try std.fs.path.join(arena, &.{ "models", entry.repo }));
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(arena, &.{ "models", entry.repo, entry.main().path }), .data = try testHeader(arena, inference.audio.parakeet.architecture, &.{}) });
    try std.testing.expectError(error.UnsupportedModelFile, locate(arena, io, root, .{}, entry.name, .transcription, false, &diag));
    const cohere = catalog.find("cohere-transcribe-2.0-nano").?;
    const data = try testHeader(arena, inference.audio.cohere.architecture, &.{});
    try tmp.dir.createDirPath(io, try std.fs.path.join(arena, &.{ "models", cohere.repo }));
    try tmp.dir.writeFile(io, .{ .sub_path = try std.fs.path.join(arena, &.{ "models", cohere.repo, cohere.main().path }), .data = data });
    const pulled = try locate(arena, io, root, .{}, cohere.name, .transcription, false, &diag);
    try std.testing.expectEqual(data.len, pulled.bytes);
    try std.testing.expectEqual(Recognizer.cohere_transcribe, pulled.engine.?);
}

test "a GGUF's header names its engine; another architecture is refused by name" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const path = try std.fs.path.join(arena, &.{ root, "m.gguf" });
    const gpa = std.testing.allocator;
    var diag: config.Diagnostic = .{};
    try std.testing.expectError(error.ModelFileNotFound, recognizer(gpa, io, path, &diag));
    const cases = [_]struct { data: []const u8, want: RecognizerError!Recognizer, says: []const u8 = "" }{
        .{ .data = try testHeader(arena, "parakeet", &.{}), .want = error.UnsupportedModelFile, .says = "MissingMetadata at stt." },
        .{ .data = try testHeader(arena, "cohere_v2", &.{}), .want = .cohere_transcribe },
        .{ .data = try testHeader(arena, "qwen35", &.{}), .want = error.NotATranscriptionModel, .says = "architecture qwen35 is not" },
        .{ .data = try testHeader(arena, "\x1b[2Jx", &.{}), .want = error.NotATranscriptionModel, .says = "(unprintable)" },
        .{ .data = try testHeader(arena, null, &.{}), .want = error.NotATranscriptionModel, .says = "no general.architecture" },
        .{ .data = "not a GGUF", .want = error.InvalidModelFile, .says = "not a GGUF nuclis reads" },
        .{ .data = (try testHeader(arena, "parakeet", &.{}))[0..40], .want = error.InvalidModelFile, .says = "not a GGUF nuclis reads" },
    };
    for (cases) |case| {
        try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = case.data });
        if (case.want) |engine| {
            try std.testing.expectEqual(engine, try recognizer(gpa, io, path, &diag));
            try std.testing.expectEqual(engine, (try locate(arena, io, root, .{}, path, .transcription, true, &diag)).engine.?);
        } else |err| {
            try std.testing.expectError(err, recognizer(gpa, io, path, &diag));
            try std.testing.expect(std.mem.indexOf(u8, diag.message(), case.says) != null);
            try std.testing.expectError(err, locate(arena, io, root, .{}, path, .transcription, true, &diag));
            try std.testing.expectEqual(null, try recognizerOf(gpa, io, .{ .directory = path }));
        }
    }
}

test "a parakeet header is Nemotron ASR's only when its binding takes it; the key it refuses is named" {
    const gpa = std.testing.allocator;
    var doc = try inference.audio.parakeet.inventoryDocument(gpa);
    defer doc.deinit();
    var diag: config.Diagnostic = .{};
    try std.testing.expectEqual(Recognizer.nemotron_asr, try ofDocument(gpa, &doc, "m.gguf", &diag));
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, "stt.parakeet.head_kind")) {
        entry.value = .{ .string = "tdt" };
    };
    try std.testing.expectError(error.UnsupportedModelFile, ofDocument(gpa, &doc, "m.gguf", &diag));
    try std.testing.expectEqualStrings("not the Nemotron ASR nuclis runs: UnsupportedConfiguration at stt.parakeet.head_kind in m.gguf", diag.message());
}

test "a checkpoint directory is Nemotron ASR's by its model_type" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(dir);
    try std.testing.expect(!try isNemotronCheckpoint(gpa, io, dir));
    for ([_]struct { []const u8, bool }{
        .{ "{\"model_type\":\"nemotron3_5_asr\",\"vocab_size\":13088}", true },
        .{ "{\"model_type\":\"qwen3_tts\"}", false },
        .{ "{\"model_type\":", false },
        .{ "[]", false },
    }) |case| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = case[0] });
        try std.testing.expectEqual(case[1], try isNemotronCheckpoint(gpa, io, dir));
    }
}

test "a pulled speech checkpoint describes its speakers, instructions, and dtype" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", arena);
    try std.testing.expectEqual(@as(?Described, null), try describeSpeech(arena, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try inference.models.qwen3_tts.testConfigJson(arena, "1b7", 16, "custom_voice") });
    const header = "{\"a\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]},\"b\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[4,6]}}";
    var bytes: [8 + header.len + 6]u8 = @splat(0);
    std.mem.writeInt(u64, bytes[0..8], header.len, .little);
    @memcpy(bytes[8..][0..header.len], header);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &bytes });
    const d = (try describeSpeech(arena, io, dir)).?;
    try std.testing.expectEqual(@as(usize, 2), d.speakers.len);
    try std.testing.expectEqualStrings("sichuan_dialect", d.dialects[1].?);
    try std.testing.expectEqual(@as(?[]const u8, null), d.dialects[0]);
    try std.testing.expectEqual(@as(usize, 3), d.languages.len);
    try std.testing.expect(d.instructions);
    try std.testing.expectEqualStrings("BF16", d.quantization);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"bert\"}" });
    try std.testing.expectEqual(@as(?Described, null), try describeSpeech(arena, io, dir));
}

test "a transcription checkpoint's languages are its prompt dictionary's keys, sorted" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", arena);
    try std.testing.expectEqual(@as(?[]const []const u8, null), try transcriptionLanguages(arena, io, dir));
    try tmp.dir.writeFile(io, .{ .sub_path = "processor_config.json", .data = "{\"prompt_dictionary\":{\"fr\":3,\"auto\":0,\"de-DE\":1},\"other\":1}" });
    const languages = (try transcriptionLanguages(arena, io, dir)).?;
    try std.testing.expectEqual(@as(usize, 3), languages.len);
    try std.testing.expectEqualStrings("auto", languages[0]);
    try std.testing.expectEqualStrings("de-DE", languages[1]);
    // The GGUF's, the same way; a name that is no name leaves them unread.
    const path = try std.fs.path.join(arena, &.{ dir, "m.gguf" });
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = try testHeader(arena, "parakeet", &.{.{ locales_key, &.{ "fr", "auto", "de-DE" } }}) });
    for (languages, (try transcriptionLanguages(arena, io, path)).?) |want, got| try std.testing.expectEqualStrings(want, got);
    for ([_][]const []const u8{ &.{ "fr", "" }, &.{"a\nb"}, &.{} }) |names| {
        try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = try testHeader(arena, "parakeet", &.{.{ locales_key, names }}) });
        try std.testing.expectEqual(null, try transcriptionLanguages(arena, io, path));
    }
}
