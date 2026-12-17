//! Text in and out of token ids: vocabularies, BPE and the splitters,
//! Hugging Face tokenizer files, the prompt profiles that render and decode
//! a conversation, and sampling. Profiles are keyed by template, never by
//! numerical architecture.
pub const vocabulary = @import("tokenizer/vocabulary.zig");
pub const bpe = @import("tokenizer/bpe.zig");
pub const text_stream = @import("tokenizer/stream.zig");
pub const tokenizer = @import("tokenizer/encode.zig");
pub const hf_tokenizer = @import("tokenizer/hf_json.zig");
pub const profiles = @import("profiles/root.zig");
pub const sampling = @import("sampling/root.zig");
pub const speculative = @import("sampling/speculative.zig");

test {
    _ = vocabulary;
    _ = bpe;
    _ = text_stream;
    _ = tokenizer;
    _ = hf_tokenizer;
    _ = profiles;
    _ = sampling;
    _ = speculative;
    // Reached only through the modules that import them; their tests here.
    _ = @import("tokenizer/pieces.zig");
    _ = @import("tokenizer/table.zig");
    _ = @import("tokenizer/vocab_merges.zig");
}
