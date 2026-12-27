//! Reusable inference modules. Container inspection is the first implemented layer.
//! No CLI, user-directory policy, or architecture-specific behavior belongs here.
/// Encodings, quantization, containers, and the shared runtime state.
pub const core = @import("core/root.zig");
/// Tokenizers, prompt profiles, and sampling.
pub const text = @import("text/root.zig");
/// Image and audio decoding shared by the encoders.
pub const media = @import("media/root.zig");
pub const gguf = core.gguf;
pub const safetensors = core.safetensors;
pub const encoding = core.encoding;
pub const quant = core.quant;
pub const quant_encode = core.quant_encode;
pub const metal = @import("gpu/metal/root.zig");
pub const cpu = @import("cpu/root.zig");
pub const profiles = text.profiles;
pub const vocabulary = text.vocabulary;
pub const bpe = text.bpe;
pub const text_stream = text.text_stream;
pub const tokenizer = text.tokenizer;
pub const hf_tokenizer = text.hf_tokenizer;
pub const models = @import("models/root.zig");
/// Pieces several families share: the chat readout and the vision blocks.
pub const blocks = @import("blocks/root.zig");
/// Each kind's family contract and registry (`kinds.chat`).
pub const kinds = @import("kinds/root.zig");
/// Every family's folder, and the tables the kinds' registries use.
pub const families = @import("families.zig");
pub const weights = core.weights;
/// LoRA adapters over a mapped base model.
pub const lora = core.lora;
pub const sampling = text.sampling;
pub const speculative = text.speculative;
pub const session = core.session;
pub const kv_paging = core.kv_paging;
/// The most tokens a session holds: every context size is checked against it.
pub const max_capacity = session.max_capacity;
pub const supported_context = session.supported_context;
pub const prefix_cache = core.prefix_cache;
pub const draft = core.draft;
pub const observer = core.observer;
pub const events = @import("events.zig");
pub const alloc_check = @import("alloc_check.zig");
/// Test support: fuzz-test inputs and corpora (`fuzz.zig`).
pub const fuzz = @import("fuzz.zig");
pub const engine = @import("engine/root.zig");
/// Where a forward runs, for every kind that offers the choice.
pub const Backend = core.Backend;
/// The chat families' registry, as the application reaches it: the
/// adapter a file's `general.architecture` selects and its binding summary.
pub const chat = struct {
    pub const registry = models.registry;
    pub const Adapter = models.Adapter;
    pub const BindError = models.BindError;
    pub const LayerKind = models.LayerKind;
    pub const Summary = models.Summary;
    pub const known = models.known;
    pub const adapterFor = models.adapterFor;
    pub const select = models.select;
    /// Gemma 4 E4B's decoder blocks, which the catalogue states.
    pub const gemma4_e4b_layer_count = families.gemma4.model.config_e4b.layer_count;
    /// Whether a projector file carries the Gemma 4 audio encoder the chat
    /// path runs.
    pub const hasAudioEncoder = families.gemma4.audio.present;
    /// Test support: each family's pinned file directory, without weights.
    pub const test_inventory = struct {
        pub const gemma4_e4b = families.gemma4.model.inventoryDocumentE4b;
        pub const inkling2 = families.inkling2.model.inventoryDocument;
        pub const qwen4 = families.qwen4.model.inventoryDocument;
    };
};
/// The decision path: a Laya checkpoint answering typed questions.
pub const decide = kinds.decision;
pub const embed = kinds.embedding;
/// Text to speech: Qwen3-TTS's voices and synthesizer.
pub const speech = kinds.speech;
/// Speech to text: a streaming recognizer and a whole-file one.
pub const transcription = kinds.transcription;
pub const vision = @import("vision/root.zig");
pub const audio = @import("audio/root.zig");

test {
    _ = fuzz;
    _ = audio;
    _ = core;
    _ = text;
    _ = media;
    _ = gguf;
    _ = safetensors;
    _ = encoding;
    _ = quant;
    _ = quant_encode;
    _ = cpu;
    _ = profiles;
    _ = vocabulary;
    _ = bpe;
    _ = tokenizer;
    _ = hf_tokenizer;
    _ = text_stream;
    _ = models;
    _ = blocks;
    _ = kinds;
    _ = families;
    _ = weights;
    _ = lora;
    _ = session;
    _ = prefix_cache;
    _ = sampling;
    _ = speculative;
    _ = engine;
    _ = decide;
    _ = embed;
    _ = speech;
    _ = transcription;
    _ = events;
    _ = alloc_check;
    _ = vision;
}
