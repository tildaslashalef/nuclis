//! Nemotron 3.5 ASR, the streaming transcription family: its GGUF's checked
//! metadata and binding (`bind`), the cache-aware encoder (`encoder`), the
//! RNN-T transducer (`rnnt`) with beam search (`beam`) and phrase boosting
//! (`boost`), the encoder and joint on Metal (`gpu`), and the model opened
//! from its file (`model`).
//! `kinds/transcription.zig` is the contract it implements.
//! docs/models/nemotron-asr.md.
pub const bind = @import("bind.zig");
pub const encoder = @import("encoder.zig");
pub const rnnt = @import("rnnt.zig");
pub const boost = @import("boost.zig");
pub const beam = @import("beam.zig");
pub const gpu = @import("gpu.zig");
pub const model = @import("model.zig");

test {
    _ = bind;
    _ = encoder;
    _ = rnnt;
    _ = boost;
    _ = beam;
    _ = gpu;
    _ = model;
}
