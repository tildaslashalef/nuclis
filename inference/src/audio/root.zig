//! Audio through the companion encoders: a clip becomes 16 kHz samples,
//! log-mel frames, and feature rows at the language model's width, which
//! replace an audio span's embedding rows. docs/engine/audio.md. Speech
//! out: Qwen3-TTS's codec decoder turns codes into 24 kHz samples
//! (docs/models/qwen3-tts.md). The speech and transcription families live
//! under `families/`; the names below alias them for the check tools.
const families = @import("../families.zig");
pub const audio = @import("../media/audio.zig");
pub const mel = @import("../media/mel.zig");
pub const gemma4a = @import("../families/gemma4/audio.zig");
/// Qwen3-TTS's codec decoder: speech out, codes to samples.
pub const qwen3_codec = families.qwen3_tts.codec;
/// Qwen3-TTS Base's speaker encoder (mel and ECAPA-TDNN), on the CPU.
pub const ecapa = families.qwen3_tts.ecapa;
/// Qwen3-TTS's codec encoder: reference clips to codes, on the CPU.
pub const qwen3_codec_encoder = families.qwen3_tts.codec_encoder;
/// The codec decoder on Metal, with the same streaming contract.
pub const qwen3_codec_metal = families.qwen3_tts.codec_gpu;
/// The codecs' windowed attention and its cache, on the CPU.
pub const codec_attention = @import("../blocks/codec/attention.zig");
/// Nemotron 3.5 ASR's cache-aware encoder: speech in, mel rows to encoder rows.
pub const nemotron_encoder = families.nemotron_asr.encoder;
/// Nemotron 3.5 ASR's RNN-T transducer: encoder rows to tokens.
pub const nemotron_rnnt = families.nemotron_asr.rnnt;
/// Phrases a transducer's greedy decoding leans toward.
pub const boost = families.nemotron_asr.boost;
/// Nemotron 3.5 ASR opened from its directory: samples to text.
pub const nemotron_asr = families.nemotron_asr.model;
/// Nemotron 3.5 ASR's GGUF: the checked metadata and the binding.
pub const parakeet = families.nemotron_asr.bind;
/// Nemotron 3.5 ASR's encoder and joint on Metal.
pub const nemotron_metal = families.nemotron_asr.gpu;
/// Cohere Transcribe 2.0 Nano's GGUF: the checked metadata and the binding.
pub const cohere = families.cohere_transcribe.bind;
pub const cohere_encoder = families.cohere_transcribe.encoder;
pub const cohere_decoder = families.cohere_transcribe.decoder;
pub const cohere_transcribe = families.cohere_transcribe.model;
/// Cohere Transcribe's encoder and decoder on Metal.
pub const cohere_metal = families.cohere_transcribe.gpu;
/// Cohere Transcribe's timestamp heads on the CPU, and a chunk's word times.
pub const cohere_heads = families.cohere_transcribe.heads;
/// Forced alignment of its text: CTC labels, the best path, word boundaries.
pub const cohere_align = families.cohere_transcribe.alignment;
/// The boundary head on Metal, in the encoder's command buffer.
pub const cohere_heads_metal = families.cohere_transcribe.heads_gpu;

test {
    _ = audio;
    _ = mel;
    _ = gemma4a;
    _ = @import("../media/fft.zig");
    _ = @import("../text/tokenizer/fold.zig");
}
