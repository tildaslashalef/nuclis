//! The speech kind: text in, codes out, and the codec turning them into
//! 24 kHz samples. Qwen3-TTS is its family: a `Voice` opens a checkpoint
//! directory on the CPU reference or on Metal, and a `Synthesizer` speaks a
//! text through it a chunk of frames at a time. What callers outside the
//! engine use of the family is re-exported here; its files are
//! `families/qwen3_tts/`. Contract: docs/models/qwen3-tts.md.
const qwen3_tts = @import("../families/qwen3_tts/root.zig");
const model = qwen3_tts.model;
const cpu = qwen3_tts.cpu;

/// Fails the build unless `Family` has the surface a speech family
/// provides: a `model` that reads the checkpoint's configuration, a `cpu`
/// with its `Synthesizer` and `Voice`, and a `codec` whose `Frame` holds one
/// step's codes.
pub fn checkFamily(comptime Family: type) void {
    inline for (.{ "model", "cpu", "codec" }) |name| {
        if (!@hasDecl(Family, name)) @compileError("speech family lacks `" ++ name ++ "`");
    }
    inline for (.{ "Config", "parseConfig", "Diagnostic" }) |name| {
        if (!@hasDecl(Family.model, name)) @compileError("speech family's model lacks `" ++ name ++ "`");
    }
    inline for (.{ "Synthesizer", "Voice", "Backend" }) |name| {
        if (!@hasDecl(Family.cpu, name)) @compileError("speech family's cpu lacks `" ++ name ++ "`");
    }
    if (!@hasDecl(Family.codec, "Frame")) @compileError("speech family's codec lacks `Frame`");
}

comptime {
    checkFamily(qwen3_tts);
}

/// Where a `Voice` runs.
pub const Backend = cpu.Backend;
/// A checkpoint directory opened on a backend: the talker, the code
/// predictor, the codec decoder, and a Base's encoders.
pub const Voice = cpu.Voice;
/// One text spoken through a `Voice`, frames out a chunk at a time.
pub const Synthesizer = cpu.Synthesizer;
/// A Base checkpoint's two encoders without its talker: what a saved voice
/// is made from.
pub const Encoding = cpu.Encoding;
/// Frames a `Synthesizer.read` decodes: by default, the first, and at most.
pub const default_chunk = cpu.default_chunk;
pub const default_first_chunk = cpu.default_first_chunk;
pub const max_chunk = cpu.max_chunk;

/// The checkpoint's `config.json` (and `generation_config.json`), checked.
pub const Config = model.Config;
pub const parseConfig = model.parseConfig;
/// The tensor or key a refused binding names.
pub const Diagnostic = model.Diagnostic;
pub const Speaker = model.Speaker;
pub const Language = model.Language;
/// A cloned voice: a Base's speaker embedding and reference codes.
pub const Clone = model.Clone;
/// Codes in each codebook; every code is below it.
pub const codebook_size = model.codebook_size;
/// One step's codes, one per codebook.
pub const Frame = qwen3_tts.codec.Frame;

/// Test support: a `config.json` of the given size and model type.
pub const testConfigJson = model.testConfigJson;
