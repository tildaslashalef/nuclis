//! Audio through the companion encoders: a clip becomes 16 kHz samples,
//! log-mel frames, and feature rows at the language model's width, which
//! replace an audio span's embedding rows. docs/engine/audio.md. Speech
//! out: Qwen3-TTS's codec decoder turns codes into 24 kHz samples
//! (docs/models/qwen3-tts.md).
pub const audio = @import("audio.zig");
pub const mel = @import("mel.zig");
pub const gemma4a = @import("gemma4a.zig");
/// Qwen3-TTS's codec decoder: speech out, codes to samples.
pub const qwen3_codec = @import("qwen3_codec.zig");
/// Qwen3-TTS Base's speaker encoder (mel and ECAPA-TDNN), on the CPU.
pub const ecapa = @import("ecapa.zig");
/// Qwen3-TTS's codec encoder: reference clips to codes, on the CPU.
pub const qwen3_codec_encoder = @import("qwen3_codec_encoder.zig");
pub const fish_codec = @import("fish_codec.zig");
pub const fish_codec_encoder = @import("fish_codec_encoder.zig");
/// Higgs Audio V2 codec decoder & encoder (OmniVoice / VoiceTut-TTS).
pub const higgs_codec = @import("higgs_codec.zig");
pub const higgs_codec_encoder = @import("higgs_codec_encoder.zig");
pub const higgs_codec_metal = @import("higgs_codec_metal.zig");
/// Drama 3's codec decoder on Metal, with fish_codec's streaming contract.
pub const fish_codec_metal = @import("fish_codec_metal.zig");
/// The codec decoder on Metal, with the same streaming contract.
pub const qwen3_codec_metal = @import("qwen3_codec_metal.zig");
/// The codecs' windowed attention and its cache, on the CPU.
pub const codec_attention = @import("codec_attention.zig");
/// Nemotron 3.5 ASR's cache-aware encoder: speech in, mel rows to encoder rows.
pub const nemotron_encoder = @import("nemotron_encoder.zig");
/// Nemotron 3.5 ASR's RNN-T transducer: encoder rows to tokens.
pub const nemotron_rnnt = @import("nemotron_rnnt.zig");
/// Phrases a transducer's greedy decoding leans toward.
pub const boost = @import("boost.zig");
/// Nemotron 3.5 ASR opened from its directory: samples to text.
pub const nemotron_asr = @import("nemotron_asr.zig");
/// Nemotron 3.5 ASR's GGUF: the checked metadata and the binding.
pub const parakeet = @import("parakeet.zig");
/// Nemotron 3.5 ASR's encoder and joint on Metal.
pub const nemotron_metal = @import("nemotron_metal.zig");
/// Cohere Transcribe 2.0 Nano's GGUF: the checked metadata and the binding.
pub const cohere = @import("cohere.zig");
pub const cohere_encoder = @import("cohere_encoder.zig");
pub const cohere_decoder = @import("cohere_decoder.zig");
pub const cohere_transcribe = @import("cohere_transcribe.zig");
/// Cohere Transcribe's encoder and decoder on Metal.
pub const cohere_metal = @import("cohere_metal.zig");
/// Cohere Transcribe's timestamp heads on the CPU, and a chunk's word times.
pub const cohere_heads = @import("cohere_heads.zig");
/// Forced alignment of its text: CTC labels, the best path, word boundaries.
pub const cohere_align = @import("cohere_align.zig");
/// The boundary head on Metal, in the encoder's command buffer.
pub const cohere_heads_metal = @import("cohere_heads_metal.zig");

test {
    _ = audio;
    _ = mel;
    _ = gemma4a;
    _ = qwen3_codec;
    _ = ecapa;
    _ = qwen3_codec_encoder;
    _ = fish_codec;
    _ = fish_codec_encoder;
    _ = higgs_codec;
    _ = higgs_codec_encoder;
    _ = higgs_codec_metal;
    _ = fish_codec_metal;
    _ = qwen3_codec_metal;
    _ = codec_attention;
    _ = @import("codec_metal.zig");
    _ = @import("fft.zig");
    _ = nemotron_encoder;
    _ = nemotron_rnnt;
    _ = boost;
    _ = nemotron_asr;
    _ = parakeet;
    _ = cohere;
    _ = cohere_encoder;
    _ = cohere_decoder;
    _ = cohere_transcribe;
    _ = cohere_metal;
    _ = cohere_heads;
    _ = cohere_align;
    _ = cohere_heads_metal;
    _ = @import("../tokenizer/fold.zig");
}
