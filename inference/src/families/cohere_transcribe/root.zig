//! Cohere Transcribe 2.0 Nano, the whole-file transcription family: its
//! GGUF's checked metadata and binding (`bind`), the encoder and decoder's
//! CPU reference (`encoder`, `decoder`) and both on Metal (`gpu`), the
//! timestamp heads (`heads`, the boundary head on Metal `heads_gpu`), the
//! forced alignment (`alignment`, file `align.zig`: `align` is a keyword),
//! and the model opened from its file (`model`). `kinds/transcription.zig`
//! is the contract it implements. docs/models/cohere-transcribe.md.
pub const bind = @import("bind.zig");
pub const encoder = @import("encoder.zig");
pub const decoder = @import("decoder.zig");
pub const gpu = @import("gpu.zig");
pub const heads = @import("heads.zig");
pub const heads_gpu = @import("heads_gpu.zig");
pub const alignment = @import("align.zig");
pub const model = @import("model.zig");

test {
    _ = bind;
    _ = encoder;
    _ = decoder;
    _ = gpu;
    _ = heads;
    _ = heads_gpu;
    _ = alignment;
    _ = model;
}
