//! The transcription kind: speech in, text out, in two shapes. `stream` is
//! a recognizer fed as audio arrives (Nemotron 3.5 ASR: a cache-aware
//! encoder and an RNN-T, tokens out as each chunk of rows completes);
//! `file` is one that reads a recording whole and cuts it into chunks
//! (Cohere Transcribe 2.0 Nano: an encoder and a decoder, word times from
//! its heads). What callers outside the engine use of each family is
//! re-exported here; their files are `families/nemotron_asr/` and
//! `families/cohere_transcribe/`. Contracts: docs/models/nemotron-asr.md,
//! docs/models/cohere-transcribe.md.
const nemotron_asr = @import("../families/nemotron_asr/root.zig");
const cohere_transcribe = @import("../families/cohere_transcribe/root.zig");

/// Fails the build unless `Family` has the surface a streaming family
/// provides: a `bind` that checks its file, a `model` with a shared `Model`
/// and a per-utterance `Transcriber`, the `encoder`'s lookaheads, the
/// `rnnt`'s tokens, and `boost`'s phrases.
pub fn checkStreamFamily(comptime Family: type) void {
    inline for (.{ "bind", "encoder", "rnnt", "boost", "model" }) |name| {
        if (!@hasDecl(Family, name)) @compileError("streaming transcription family lacks `" ++ name ++ "`");
    }
    inline for (.{ "architecture", "bindDiagnosed", "Refusal" }) |name| {
        if (!@hasDecl(Family.bind, name)) @compileError("streaming transcription family's bind lacks `" ++ name ++ "`");
    }
    inline for (.{ "Model", "Transcriber", "Alternative", "max_languages", "max_beam" }) |name| {
        if (!@hasDecl(Family.model, name)) @compileError("streaming transcription family's model lacks `" ++ name ++ "`");
    }
    if (!@hasDecl(Family.encoder, "lookaheads")) @compileError("streaming transcription family's encoder lacks `lookaheads`");
    inline for (.{ "Token", "seconds_per_row" }) |name| {
        if (!@hasDecl(Family.rnnt, name)) @compileError("streaming transcription family's rnnt lacks `" ++ name ++ "`");
    }
    if (!@hasDecl(Family.boost, "Boost")) @compileError("streaming transcription family's boost lacks `Boost`");
}

/// Fails the build unless `Family` has the surface a whole-file family
/// provides: a `bind` that checks its file, a `model` with a shared `Model`,
/// a `Transcriber` and the chunked `Recording`, the `heads`' `Timing`, and
/// the `alignment`'s words.
pub fn checkFileFamily(comptime Family: type) void {
    inline for (.{ "bind", "heads", "alignment", "model" }) |name| {
        if (!@hasDecl(Family, name)) @compileError("file transcription family lacks `" ++ name ++ "`");
    }
    inline for (.{ "architecture", "bind", "Names" }) |name| {
        if (!@hasDecl(Family.bind, name)) @compileError("file transcription family's bind lacks `" ++ name ++ "`");
    }
    inline for (.{ "Model", "Transcriber", "Prompt", "Style", "Recording", "Source", "max_group" }) |name| {
        if (!@hasDecl(Family.model, name)) @compileError("file transcription family's model lacks `" ++ name ++ "`");
    }
    if (!@hasDecl(Family.heads, "Timing")) @compileError("file transcription family's heads lack `Timing`");
    inline for (.{ "Word", "Source", "Aligned" }) |name| {
        if (!@hasDecl(Family.alignment, name)) @compileError("file transcription family's alignment lacks `" ++ name ++ "`");
    }
}

comptime {
    checkStreamFamily(nemotron_asr);
    checkFileFamily(cohere_transcribe);
}

/// The streaming recognizer, Nemotron 3.5 ASR.
pub const stream = struct {
    /// `general.architecture` of its GGUF.
    pub const architecture = nemotron_asr.bind.architecture;
    /// The model opened from its file: shared and immutable once open.
    pub const Model = nemotron_asr.model.Model;
    /// One utterance stream: samples in, tokens out.
    pub const Transcriber = nemotron_asr.model.Transcriber;
    /// One listed language's reading of an utterance.
    pub const Alternative = nemotron_asr.model.Alternative;
    /// Languages one transcriber listens for at once.
    pub const max_languages = nemotron_asr.model.max_languages;
    /// Largest RNN-T beam width (`1` is greedy).
    pub const max_beam = nemotron_asr.model.max_beam;
    /// What a refused file failed, for the diagnostic.
    pub const Refusal = nemotron_asr.bind.Refusal;
    /// Checks a document's metadata and binds its tensors, saying why not.
    pub const bindDiagnosed = nemotron_asr.bind.bindDiagnosed;
    /// The lookaheads the model was trained with, in 80 ms rows.
    pub const lookaheads = nemotron_asr.encoder.lookaheads;
    /// An emitted token and the encoder row it came from.
    pub const Token = nemotron_asr.rnnt.Token;
    /// Seconds of audio per encoder row.
    pub const seconds_per_row = nemotron_asr.rnnt.seconds_per_row;
    /// Phrases greedy decoding leans toward, and their limits.
    pub const boost = struct {
        pub const Boost = nemotron_asr.boost.Boost;
        pub const max_phrases = nemotron_asr.boost.max_phrases;
        pub const max_phrase_bytes = nemotron_asr.boost.max_phrase_bytes;
        pub const default_bonus = nemotron_asr.boost.default_bonus;
        pub const default_follow = nemotron_asr.boost.default_follow;
        pub const valid = nemotron_asr.boost.valid;
    };
    /// Test support: the Q8_0 file's directory without weights, and a file
    /// `bind` takes with that directory and the given locales as prompts.
    pub const inventoryDocument = nemotron_asr.bind.inventoryDocument;
    pub const writeInventory = nemotron_asr.bind.writeInventory;
};

/// The whole-file recognizer, Cohere Transcribe 2.0 Nano.
pub const file = struct {
    /// `general.architecture` of its GGUF.
    pub const architecture = cohere_transcribe.bind.architecture;
    /// Checks a document's metadata and binds its tensors.
    pub const bind = cohere_transcribe.bind.bind;
    /// The file's language and style names.
    pub const Names = cohere_transcribe.bind.Names;
    pub const sample_rate = cohere_transcribe.model.sample_rate;
    /// The model opened from its file; it outlives every `Transcriber`.
    pub const Model = cohere_transcribe.model.Model;
    pub const Transcriber = cohere_transcribe.model.Transcriber;
    pub const Prompt = cohere_transcribe.model.Prompt;
    pub const Style = cohere_transcribe.model.Style;
    /// A recording cut into chunks, and where its samples come from.
    pub const Recording = cohere_transcribe.model.Recording;
    pub const Chunk = cohere_transcribe.model.Chunk;
    pub const Decoded = cohere_transcribe.model.Decoded;
    pub const Source = cohere_transcribe.model.Source;
    pub const ReaderSource = cohere_transcribe.model.ReaderSource;
    /// The most chunks decoded together on Metal.
    pub const max_group = cohere_transcribe.model.max_group;
    /// Tokens a chunk may generate past its prompt.
    pub const max_generated = cohere_transcribe.model.max_generated;
    /// What a transcriber keeps to time a chunk's words.
    pub const Timing = cohere_transcribe.heads.Timing;
    /// Test support: the Q8_0 file's directory, without weights.
    pub const inventoryDocument = cohere_transcribe.bind.inventoryDocument;
};

/// The whole-file recognizer's word times: a chunk's words with their
/// times, and where the times came from.
pub const alignment = struct {
    pub const Word = cohere_transcribe.alignment.Word;
    pub const Source = cohere_transcribe.alignment.Source;
    pub const Aligned = cohere_transcribe.alignment.Aligned;
};
