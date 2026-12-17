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
pub const sampling = text.sampling;
pub const speculative = text.speculative;
pub const session = core.session;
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
/// The decision path: a Laya checkpoint answering typed questions.
pub const decide = kinds.decision;
pub const embed = kinds.embedding;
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
    _ = session;
    _ = prefix_cache;
    _ = sampling;
    _ = speculative;
    _ = engine;
    _ = decide;
    _ = embed;
    _ = events;
    _ = alloc_check;
    _ = vision;
}
