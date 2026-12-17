<!-- kind: reference -->
# Audio: clips in, speech out

How nuclis handles audio in four places:

- `media/` decodes a clip to mono samples and computes log-mel frames.
- Gemma 4's conformer (`gemma4a`) turns frames into feature rows that
  replace an audio span's embedding rows. Gemma 4 E4B uses it in chat
  ([gemma4.md](../models/gemma4.md)) and EmbeddingGemma 2 in embeddings
  ([embeddinggemma.md](../models/embeddinggemma.md)).
- The two transcription families, Nemotron 3.5 ASR and Cohere Transcribe
  2.0 Nano, run their own encoders over the same front end.
- The speech kind, Qwen3-TTS, turns codes into 24 kHz samples through
  its codec.

This page holds what they share and the `gemma4a` encoder. Each speech
family's own graph is on its model page:
[nemotron-asr.md](../models/nemotron-asr.md),
[cohere-transcribe.md](../models/cohere-transcribe.md),
[qwen3-tts.md](../models/qwen3-tts.md).

## Code map

| File | Holds |
| --- | --- |
| `inference/src/audio/root.zig` | the package's surface: aliases of the media modules and of each speech family's parts, for the checks |
| `inference/src/media/audio.zig` | `decode`, `decodeAt`, `decodeWav`, `Reader`, `Pcm`, `max_bytes` (64 MiB) |
| `inference/src/media/audio_bridge.m` | AudioToolbox behind `nu_audio_decode` and `nu_audio_open`/`read`/`close` |
| `inference/src/media/mel.zig` | `Spec` (`gemma`, `nemotron`, `cohere`), `Bank`, `Span`, `normalize` |
| `inference/src/media/fft.zig` | `Fft(n)`, the radix-2 F64 transform (512 points for `mel`, 1,024 for ECAPA) |
| `inference/src/families/gemma4/audio.zig` | `gemma4a`: `present`, `bind`, `tokensFor`, `subsample`, `relativeKeys`, `Runtime` |
| `inference/src/families/gemma4/audio_gpu.zig` | `gemma4a.Plan`, the encoder on Metal |
| `inference/src/engine/media.zig`, `open.zig` | `Audio`, `PreparedAudio`, `max_audio_seconds`; `Engine.loadAudio`, `encodeAudio`, `audioPadId`, `mediaSpans` |
| `inference/src/kinds/embedding.zig` | `Embedder.encodeAudio`, which can cut a long clip |
| `inference/src/kinds/transcription.zig` | `stream` (Nemotron 3.5 ASR), `file` (Cohere Transcribe), `alignment`, with compile-time surface checks |
| `inference/src/kinds/speech.zig` | `Voice`, `Synthesizer`, `Frame`, `checkFamily` (Qwen3-TTS) |
| `inference/src/blocks/audio_gguf.zig` | `Fact`, `check`, `Taker`, `Refusal`: what the two speech GGUF bindings share |
| `inference/src/blocks/codec/attention.zig` | the codecs' causal sliding-window attention and its `Cache`, on the CPU |
| `inference/src/blocks/codec/gpu.zig` | `Device`: padded F32 matrices, convolutions through carried history, on Metal |
| `inference/src/families/{nemotron_asr,cohere_transcribe,qwen3_tts}/` | each speech family's binding, CPU reference and Metal plan |
| `inference/src/gpu/metal/kernels/{audio,asr,cohere,cohere_heads,tts}.metal` | their kernels; `ops/` of the same names records them |

## Contracts and invariants

### Decoding

`audio.decodeAt(alloc, bytes, max_samples, rate)` returns mono f32 in
[−1, 1] at `rate` (8–192 kHz). The encoders use 16 kHz (`decode`);
Qwen3-TTS's reference clips use 24 kHz. `Pcm.total` is the clip's whole
length at that rate, so a caller can tell that a clip was cut at
`max_samples`. Encoded input over `max_bytes` is `AudioTooLarge`.

- A mono 16-bit PCM or 32-bit float WAV at the asked rate (plain or
  `WAVE_FORMAT_EXTENSIBLE`) is parsed in Zig on any platform, each 16-bit
  sample divided by 32,768. A float holding a NaN or an infinity is
  refused.
- Anything else goes to `audio_bridge.m` on macOS: WAV, AIFF, CAF, MP3,
  M4A/AAC, FLAC and ALAC through `AudioFileOpenWithCallbacks` and
  `ExtAudioFileWrapAudioFileID`. The client format is float at `rate` in
  the file's own channel count, with the converter at `Mastering`
  quality. Channels are then averaged, as librosa's `mono=True` does.
  Bridge samples are held to the same finiteness check.
- `Reader` decodes a long recording 4,096 frames at a time. The bytes
  must outlive it. Cohere Transcribe's `ReaderSource` reads through it.

### The front end

All three extractors share `mel.zig`: 16 kHz, a 160-sample hop, a
512-point FFT (257 bins), 128 filters over 0–8,000 Hz, and a log. A
`Spec` holds what differs:

| | `Spec.gemma` | `Spec.nemotron` (= `Spec.cohere`) |
| --- | --- | --- |
| window | 320, periodic Hann, at FFT offset 0 | 400, symmetric Hann, centred in the 512 |
| lead | 160 zeros | 256 (a centred STFT) |
| frames | `ends_inside`: `⌈(L − 160)/160⌉` | `centered`: `⌊L/160⌋` |
| spectrum | magnitude | power |
| filters | HTK, unnormalized | Slaney, unit area |
| log guard | `log(mel + 1e-3)` | `log(mel + 2⁻²⁴)` |
| pre-emphasis | none | 0.97 |

Cohere Transcribe follows `Spec.cohere` with `mel.normalize`, a per-bin
mean and variance over the clip. A clip too short for that is
`ClipTooShort`. Sums run in F64 and are cast to F32; the window is stored
in F32 as the extractors store theirs. Each filter sums only its nonzero
bins (`Bank.bands`), which gives the full sum bit for bit. Pre-emphasis
reads zero past the clip's end, as both extractors mask it. A frame reads
only its own samples (`frameStart`, `frameEnd`), so `Bank.frames` over a
`Span` serves a stream with the same values as `features` over the whole
clip.

### Gemma 4's audio encoder

`gemma4a.present` checks `clip.audio.projector_type = gemma4a`. `bind`
takes only the `a.*` and `mm.a.*` tensors and checks 1,024 wide, FFN
4,096, 12 blocks, 8 heads and 128 mel bins. Any leftover audio tensor is
`UnexpectedTensor`. The header's norm ε may say 1e-6 or 1e-5 (the E4B
file's converter default); 1e-6 is used either way. Rows are
`tokensFor(frames) = ⌈⌈frames/2⌉/2⌉`, one per 40 ms. A clip is at most
`max_seconds` = 30 s: 2,999 frames, 750 rows.

1. **Subsampling** (`subsample`): the frames as a one-channel image, two
   3×3 stride-2 convolutions (1 → 128 → 32 channels, no bias), each
   followed by a channel LayerNorm and a ReLU. Each row is laid out
   frequency-major (32 × 32 = 1,024), then `a.input_projection`.
2. **Twelve conformer blocks**, RMS norms with ε 1e-6:
   - a half-step FFN, `x += ½ · post(W_down · silu(W_up · pre(x)))`;
   - attention. `q` is scaled by `128^−½ / ln 2 · per_dim_scale`, which the
     file already stores after softplus, and `k` by `ln(1 + e) / ln 2`.
     Query i sees keys `i − 11 … i`. Each score is `q·k_j + q·relk[12 −
     (i − j)]`, capped at `50 · tanh(s / 50)`. The relative keys
     (`relativeKeys`) are `attn_k_rel` times 13 sinusoid rows;
   - a light convolution, `x += W_pw2 · silu(post(dwconv(glu(W_pw1 ·
     pre(x)))))`, with a causal 5-tap depthwise kernel;
   - a second half-step FFN, then the out norm (`ln2`).
3. **Output**: `a.pre_encode.out` (1,024 → 1,536, with bias), an RMS norm
   without a weight, and `mm.a.input_projection` to the text width.

Every attention, FFN and pointwise matrix is a clipped linear,
`clamp(W · clamp(x, in), out)`, using the file's F32 scalars (`Clamp`,
shared with the vision encoder). Two facts were settled by value, not by
name. The file's `conv_norm` holds the norm *before* the convolution and
its `norm_conv` the one after; `bind` swaps them back. And the mask keeps
distances `0 ≤ d < 12`, although each block gets 13 relative rows.

**On Metal** (`audio_gpu.zig`), the subsampling convolutions run on the
host (about 0.2 GFLOP for 30 s); everything after runs on the device.
The mapped BF16 and F32 matrices go through the generic F32 matmul tile.
Two kernels belong to this encoder: `nu_audio_attention` (one SIMD group
per row and head; scales q and k as it reads them) and `nu_glu_conv`
(the GLU fused into the depthwise convolution). The half step is folded
into a host copy of the post-norm weights (`ffn_post_half`, through
`rmsNormAdd`). A clamped input that another matrix also reads is clamped
into a copy. The relative keys are computed once at init. Buffers hold
`max_rows` = 750.

### Clips in a prompt

`Engine.loadAudio(path)` binds a companion's `gemma4a` encoder. It
returns `AudioUnsupported` when the profile renders no audio placeholder
or the file has no encoder, and `VisionSourceMismatch` when the
projection width is not the model's. `encodeAudio` decodes at 16 kHz,
refuses a clip over 30 s (`AudioTooLong`, never cut) or under one frame
(`AudioTooShort`), and returns `PreparedAudio`. Gemma 4's profile renders
`<|audio>`, one `<|audio|>` per row, and `<audio|>`. `mediaSpans` pairs
those runs with the clips in token order, beside the images
([vision.md](vision.md)). An audio span is a vision `Span` of `rows × 1`.
`Embedder.encodeAudio` can instead keep a long clip's first 30 s and
report how many rows were cut.

### Speech in: the transcription kind

`kinds/transcription.zig` fixes two shapes at compile time
(`checkStreamFamily`, `checkFileFamily`):

- **`stream`**: Nemotron 3.5 ASR (`general.architecture = parakeet`).
  Three causal stride-2 convolutions give 8× fewer rows (one per 80 ms).
  They feed 24 cache-aware conformer blocks at the trained `lookaheads`
  (0, 3, 6, 13 rows), a language prompt block, and an RNN-T decoded
  greedily as each chunk of rows completes, with optional phrase
  `boost`. On Metal, the encoder, projector and joint run on the device
  and the LSTM on the CPU. A `Transcriber` listens for up to
  `max_languages` (4) at once.
- **`file`**: Cohere Transcribe (`cohere_v2`). A recording over 35 s is
  split at the quietest 100 ms of each chunk's last 5 s. Each chunk goes
  through 24 Conformer blocks and a decoder with cross-attention, greedy
  to `<|endoftext|>` or `max_generated`. On Metal, `encode` runs a chunk
  in one command buffer and `generate` decodes up to `max_group` (8)
  chunks in step. `alignment` and the `heads` give word times.

`blocks/audio_gguf.zig` binds both GGUFs (transcribe.cpp's layout). Each
`Fact` is checked against the one configuration nuclis runs; each tensor
is taken by name, shape and encoding (F32, F16 or Q8_0 matrices); a
refusal names the key or tensor (`Refusal`).

### Speech out: the codec

`kinds/speech.zig` re-exports Qwen3-TTS: a `Voice` (talker, code
predictor, codec decoder, and for a Base checkpoint its encoders) and a
`Synthesizer`, which speaks a text a chunk of frames at a time. The codec
decoder (`qwen3_tts/codec.zig`) turns frames of 16 codes into 1,920
samples each at 24 kHz. Its `Stream` carries every convolution's left
context and the window attention's keys and values
(`blocks/codec/attention.zig`, whose `Cache` keeps the last `window − 1`
rows), so pieces of any size give one `decode`'s samples bit for bit. A
stream holds at most `max_positions` = 16,384 frames, and after any
error it is reset before it is pushed again. The Metal decoder
(`codec_gpu.zig`, over `blocks/codec/gpu.zig`'s `Device`) keeps the same
contract: every kernel sums in an order fixed by the output's own index.
The Base's speaker encoder (`ecapa.zig`, a 24 kHz mel through `Fft(1024)`)
and codec encoder (`codec_encoder.zig`) run once per saved voice, on the
CPU only.

## How it is verified

- **Unit tests** (`zig build test`, part of `make check`):
  - `audio.zig`: the WAV parser and its refusals, fuzzed (`make fuzz` for
    long runs); the bridge's resampling, cut and finiteness check; a
    `Reader` giving `decode`'s samples in pieces of any size.
  - `mel.zig`: both frame counts, the FFT against a direct transform,
    the Slaney bank, the banded sum against the full one, `normalize`,
    and pre-emphasis past the clip's end.
  - `gemma4a`: the row count, the relative rows, the 11-back mask, and
    the causal light convolution.
  - The codec `Cache` fed a row at a time against one push.
  - The two speech bindings against their weight-free inventories
  (`inference/src/families/nemotron_asr/fixtures/nemotron-asr-q8_0.json`,
  `cohere_transcribe/fixtures/cohere-transcribe-q8_0.json`).
- **Kernels** (`zig build test-metal`, part of `make check-gpu`):
  `inference/checks/metal/audio.zig` (`gemma4a`), `asr.zig`, `cohere.zig`
  and `tts.zig`, each against the CPU function it replaces.
- **Gates** (`make verify`, `nuclis-verify`):
  - `embeddinggemma-exact-metal-audio` and `-cpu-audio`: each clip's mel
    frames against Google's extractor within 1e-4, the encoder rows
    against a pinned oracle, and each clip through the whole pipeline
    against Google's float32 vector, from `fixtures/embeddinggemma/`.
  - `gemma4-media-metal-audio`: the E4B's CPU rows before its projection
    equal EmbeddingGemma 2's bit for bit; Metal against CPU within 2e-3
    max abs and 4e-5 relative RMS; then a clip in a chat prompt, decode
    against one prefill within 2e-2.
  - `gemma4-media-metal-asr`: word error rate at most 5 % over six
    speech-corpus clips (`scripts/gate/wer.py`).
  - `nemotron_asr-exact-*-trace`, `cohere_transcribe-exact-*-{encoder,trace,times}`
    and `qwen3_tts-exact-*-codec`: every stage against the authors'
    pinned traces under `fixtures/nemotron_asr/`,
    `fixtures/cohere_transcribe/` and `fixtures/qwen3_tts/`. The codec
    gates also check that pieces of 5 frames give `decode`'s samples.
  - `qwen3_tts-exact-metal-roundtrip`: speech generated by Qwen3-TTS and
    transcribed by Nemotron within a word error rate of 6 %.

## Key decisions

- **One front end, parameterized.** `Spec` carries every difference
  between extractors. Adding Nemotron's left Gemma's features unchanged.
- **WAV in Zig, everything else through AudioToolbox.** The common
  formats decode exactly on any platform; the rest are bounded by two
  resamplers' agreement.
- **A long clip is refused, not cut**, except where the caller asks for
  the cut and is told its length.
- **Streams equal whole passes bit for bit.** Mel frames, codec pieces
  and the ASR encoder's chunks sum in an order independent of how the
  input arrives.
- **The speaker and codec encoders are CPU-only.** They run once per
  saved voice, so a Metal plan would not pay for itself.
