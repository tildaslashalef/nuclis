//! Qwen3-TTS, the speech family: the checkpoint's configuration, binding,
//! tokenizer and prompt (`model`), the talker and code predictor's CPU
//! reference with the `Synthesizer` and `Voice` that drive them (`cpu`) and
//! their Metal plan (`gpu`), the codec decoder (`codec`, on Metal
//! `codec_gpu`), and a Base's speaker and codec encoders (`ecapa`,
//! `codec_encoder`). It decodes into codes, not text; `kinds/speech.zig` is
//! the contract it implements. docs/models/qwen3-tts.md.
pub const model = @import("model.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const codec = @import("codec.zig");
pub const codec_gpu = @import("codec_gpu.zig");
pub const codec_encoder = @import("codec_encoder.zig");
pub const ecapa = @import("ecapa.zig");

test {
    _ = model;
    _ = cpu;
    _ = gpu;
    _ = codec;
    _ = codec_gpu;
    _ = codec_encoder;
    _ = ecapa;
}
