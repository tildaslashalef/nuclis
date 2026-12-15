<!-- kind: reference -->
# Audio through the companion encoders

How nuclis turns a clip into embedding rows: the decoder, the log-mel front
end, and Gemma 4's audio encoder (`gemma4a`) on the CPU and on Metal. Two
families use that encoder: EmbeddingGemma 2
([embeddinggemma.md § Audio](../models/embeddinggemma.md#audio))
and Gemma 4 E4B, whose companion carries the same encoder (751 of its 752
tensors byte-identical, the projection to 2560 its own) and hears clips in
a chat through it
([gemma4.md § Audio input on the E4B](../models/gemma4.md#audio-input-on-the-e4b)).
The front end also serves Nemotron 3.5 ASR's own encoder, described with
its family in [nemotron-asr.md](../models/nemotron-asr.md).
Everything here was written from Google's code at the pinned revisions
(transformers 5.19.0: `feature_extraction_gemma4.py`, `modeling_gemma4.py`
`Gemma4Audio*`, `processing_embedding_gemma2.py`). llama.cpp's
`tools/mtmd/models/gemma4a.cpp` and `clip.cpp` (build `b11514`) were read
as a cross-check, never copied.

**Contents.**

- [The package](#the-package)
- [Decoding](#decoding)
- [The front end](#the-front-end)
- [The encoder](#the-encoder)
- [What the file does not say](#what-the-file-does-not-say)
- [Metal](#metal)
- [Against the oracles (2026-10-09)](#against-the-oracles)

## The package

`inference/src/audio/`:

- `audio.zig`: `decode` to 16 kHz mono f32 (`Pcm`, with the clip's whole
  length when it was cut). A RIFF/WAVE parser reads mono 16 kHz WAV of
  16-bit PCM or 32-bit IEEE float (plain or `WAVE_FORMAT_EXTENSIBLE`;
  FLEURS's clips are float) on any platform, and refuses a float file
  holding a NaN or an infinity. Everything else goes through `audio_bridge.m`, built
  with the Metal bridge, whose samples are held to the same check; a clip
  cut at the caller's bound reports a length past it, whatever the
  format's length estimate said. Encoded bytes are bounded at 64 MiB.
- `mel.zig`: `Spec` (what one extractor's front end is: Gemma's and
  Nemotron's), `Bank` (the window, the filter bank, the FFT twiddles),
  `features`, and `frames`, which computes frames from a span of a clip
  for a stream. Pure, no I/O.
- `fft.zig`: `Fft(n)`, the radix-2 F64 transform `mel.zig` (512
  points) and `ecapa.zig` (1024) both run.
- `gemma4a.zig`: `bind` (the companion file's `a.*` and `mm.a.*`
  tensors; the header's norm epsilon may say 1e-6 or E4B's 1e-5, and 1e-6,
  Google's, is used) and `Runtime`, the CPU reference. It also holds the pieces the
  Metal plan shares: `subsample`, `relativeKeys`, `queryScale`.
- `gemma4a_metal.zig`: `Plan`, the same schedule on the device.
- `qwen3_codec.zig`: Qwen3-TTS's codec decoder, codes to 24 kHz PCM:
  `bind`, `Runtime.decode`, and `Stream`, which carries every
  convolution's left context and 71 rows of K/V per layer, so pieces of any
  size give `decode`'s samples bit for bit ([qwen3-tts.md](../models/qwen3-tts.md)).
  A stream holds at most `max_positions` (16,384) frames on either
  executor, the Metal rope table's rows, and Fish's codec the same; after
  any error a stream is reset before it is pushed again.
- `qwen3_codec_metal.zig`: `Decoder`, the codec's stream on the device,
  checked against `qwen3_codec.zig` on the same codes (gate
  `qwen3-tts-codec-metal`); the voice's talker and predictor are
  `models/qwen3_tts*.zig` ([qwen3-tts.md](../models/qwen3-tts.md)).
- `codec_attention.zig` and `codec_metal.zig`: what both codecs share,
  the CPU windowed attention and its per-layer `Cache` (the encoder's
  full causal attention too), and on Metal the padded F32 matrices and the
  recording of a convolution through its history (`Device`).
- `ecapa.zig`: Qwen3-TTS Base's speaker encoder, CPU only: `Front`, the
  24 kHz mel `extract_speaker_embedding` computes, and `Encoder`, the
  ECAPA-TDNN to one embedding at the talker's width (ungated: the Base
  checkpoints are archived;
  [qwen3-tts.md § The speaker encoder](../benchmarks/record/qwen3-tts.md#the-speaker-encoder-2026-10-29)).
- `qwen3_codec_encoder.zig`: Qwen3-TTS's codec encoder, CPU only, 24 kHz
  samples to frames of 16 codes (the Base's reference codes): `bind` (its
  quantizer is the decoder binding's, the file's copies checked equal) and
  `Encoder` (ungated, with the Base;
  [qwen3-tts.md § The codec encoder](../benchmarks/record/qwen3-tts.md#the-codec-encoder-2026-10-29)).
- `nemotron_encoder.zig`: Nemotron 3.5 ASR's cache-aware encoder and its
  prompt block, the CPU reference: `bind` (the safetensors checkpoint),
  `Weights` (each matrix in the file's own encoding), `Encoder`, `Stream`, its `FrontEnd`, and the pure functions the Metal
  kernels are checked against (`conv2d`, `attention`, `glu`, `depthwise`)
  ([nemotron-asr.md § The encoder](../benchmarks/record/nemotron-asr.md#the-encoder-2026-10-27)).
- `nemotron_rnnt.zig`: its RNN-T transducer: `bind`, and `Decoder`,
  which turns encoder rows into tokens by greedy decoding, a row in full
  as it arrives ([nemotron-asr.md § RNN-T decoding](../benchmarks/record/nemotron-asr.md#rnn-t-decoding-2026-10-27)).
- `parakeet.zig`: the family's GGUF (`general.architecture =
  "parakeet"`): `facts`, every speech key of the file, checked; `bind`,
  its 653 tensors; `encoderWeights` and `transducerWeights`, the same
  structures the checkpoint's `bind`s fill; `readPrompts` and
  `readTable`. `bindDiagnosed` names the key or tensor it refuses
  (`Refusal`).
- `gguf_binding.zig`: what `parakeet.zig` and `cohere.zig` share:
  metadata facts and their check, and `Taker`, which hands out each tensor
  by name, shape and encoding and counts them.
- `nemotron_metal.zig`: `Plan` (the device weights and shared scratch)
  and `Stream`, the encoder's chunk step, the projector and the joint on
  the device, the LSTM on the CPU
  ([nemotron-asr.md § On Metal](../benchmarks/record/nemotron-asr.md#on-metal-2026-10-27)).
- `cohere.zig`: Cohere Transcribe 2.0 Nano's GGUF: `facts`, the metadata
  the forward pass depends on, checked; `bind`, its 915 tensors; `Names`,
  the language and style names read from the directory image
  ([cohere-transcribe.md](../models/cohere-transcribe.md)).
- `cohere_encoder.zig`: Cohere Transcribe's encoder, the CPU reference
  (`Encoder`: subsampling, 24 Conformer blocks, the final norm and the
  projector; an `Observer` sees each stage).
- `cohere_decoder.zig`: its decoder on the CPU (`Decoder`: `start`
  computes each layer's cross-attention keys and values from the encoder's
  rows once, `feed` runs one token at the next position and gives its
  logits; at most 512 positions).
- `cohere_metal.zig`: `Plan`, both on Metal: `encode` runs a chunk's
  encoder, projector and cross-attention keys and values in one command
  buffer, `generate` decodes up to 8 encoded chunks in step, several steps a
  command buffer, each reading the ids the step before chose on the device
  ([cohere-transcribe.md § Batched decoding](../benchmarks/record/cohere-transcribe.md#batched-decoding-2026-12-15)).
- `cohere_transcribe.zig`: the model opened from its GGUF (`Model`: the
  binding, the Metal plan once `openMetal` built it, the names, and the piece table that `pieces.fromList` builds from
  the token types, byte runs written as UTF-8 or one U+FFFD a byte),
  `split` (35 s chunks cut at the
  quietest 100 ms of each one's last 5 s), `ReaderSource` (the same chunks
  as a file decodes), `Recording` (a source decoded a group of chunks at a
  time, the front end ahead in a task of its own), and `Transcriber`: one
  chunk, `decodeBatch` for ready ones, and a whole recording's joined text,
  which `nuclis transcribe` drives ([cohere-transcribe.md](../models/cohere-transcribe.md)).
  With its `timing` set, each chunk that brings an arena also gets its words
  and their times.
- `cohere_heads.zig`: the two timestamp heads on the CPU (`Heads`:
  `ctcLogits`, `labelScores`, `boundaryLogits`, and `time`, which times a
  chunk's words from blocks 8 and 18 and the mel frames) and `Timing`, what
  a `Transcriber` holds to keep those rows as the encoder runs.
- `cohere_heads_metal.zig`: the boundary head on Metal and a copy of block
  8's rows (`Heads`), which `Plan.encode` records into its own command
  buffer when a chunk is timed. Weights and scratch are made on the first
  timed chunk. The text is known only after decoding, so each stream of a
  group keeps those rows and the boundary logits; `cohere_heads.Heads.time`
  then computes the CTC head's columns for the text's labels and aligns them,
  on the CPU, before `Recording.next` returns. The
  kernels are `kernels/cohere_heads.metal`, `ops/cohere_heads.zig`.
- `cohere_align.zig`: the alignment, without I/O or the model's weights:
  `Labeler` (a text's words and their CTC labels), `viterbi` (the path of
  the labels over the rows), `place` (the word boundaries near it)
  ([cohere-transcribe.md § Word times](../models/cohere-transcribe.md#word-times)).
- `nemotron_asr.zig`: the family opened from its checkpoint directory or
  its GGUF (`Model`, whose `openDiagnosed` says what refused a GGUF: the
  encoder, the transducer, the piece table, the language prompts, and the
  Metal plan once `openMetal` built it) and `Transcriber`, one utterance
  stream from samples to text on either engine, which `nuclis transcribe`
  drives.

## Decoding

AudioToolbox reads the bytes through `AudioFileOpenWithCallbacks` and
`ExtAudioFileWrapAudioFileID`. The formats are WAV, AIFF, CAF, MP3,
M4A/AAC, FLAC and ALAC. The client format is float in the file's channel
count at the caller's rate: 16 kHz for the encoders here (`decode`,
`Reader`), 24 kHz for Qwen3-TTS's reference clips (`decodeAt`,
[qwen3-tts.md § Voice cloning (the Base)](../models/qwen3-tts.md#voice-cloning-the-base)).
The converter's sample-rate quality is set to its maximum (`Mastering`
complexity). Channels are averaged afterwards, as librosa's `mono=True`
does. A mono 16-bit WAV at the asked rate never reaches the bridge: each
sample over 32768 is what every decoder gives (`soundfile` and librosa
included), so it is exact on any platform. A mono float WAV at that rate
is read as stored, likewise.

Other clips match Google's only as far as two resamplers agree. On the
`north` clip, a 44.1 kHz stereo copy gives a vector at cosine 0.9999 to the
16 kHz original, and an AAC copy 0.998 (the codec's own loss).

## The front end

Google's `Gemma4AudioFeatureExtractor`, with the pinned
`processor_config.json`:

1. Pad the clip on the left with `frame_length / 2` = 160 zeros.
2. Frame i covers padded samples `[160 i, 160 i + 320)`. It is kept only
   when its last sample falls inside the clip (the extractor's mask), so a
   clip of L samples gives `⌈(L − 160) / 160⌉` frames: 4.8 s gives 479.
3. Multiply by the periodic Hann window, `np.hanning(321)[:320]`, in F32.
4. Take the magnitude (not the power) of a 512-point real FFT: 257 bins.
5. Apply 128 triangular HTK mel filters over 0–8000 Hz, unnormalized. The
   filter edges are equally spaced in mel (`2595 · log10(1 + f/700)`) and
   the bins equally spaced in hertz.
6. Take `log(mel + 1e-3)`. There is no preemphasis, no dither and no
   per-bin normalization.

`mel.Bank.features` does this in F64 with an iterative radix-2 FFT and
casts to F32. The steps are one `mel.Spec` value, `Spec.gemma`: the window
(length, periodic or symmetric, where it sits in the FFT's 512 points), the
lead (zeros before the clip), which frames a clip keeps, magnitude or power,
HTK or Slaney filters, the log guard, and pre-emphasis.
`Spec.nemotron` is Nemotron ASR's extractor
([nemotron-asr.md § The front end](../benchmarks/record/nemotron-asr.md#the-front-end-2026-10-27));
parameterizing the bank left Gemma's features bit for bit what they were.
`Spec.cohere` is Nemotron's, followed by `mel.normalize`, Cohere
Transcribe's per-bin scaling over the clip. Pre-emphasis reads zero past
the clip's end, as both extractors mask it. Each filter sums only its
nonzero bins, bit for bit the full sum
([cohere-transcribe.md § Front end and encoder](../benchmarks/record/cohere-transcribe.md#front-end-and-encoder-against-the-trace-2026-12-15)). Against the extractor's own features
(`tests/fixtures/embeddinggemma-audio-features/`) the largest difference
is 4.8e-7 on all three clips.

**The 30 s bound.** The extractor's call has `max_length = 480000` and
`truncation = True`, so Google's pipeline cuts every clip at 30 s (2,999
frames, 750 rows). The embedder takes the same bound. A longer clip is
refused unless the request truncates, which keeps its first 30 s and
reports the cut.

## The encoder

Rows per clip: two stride-2 halvings, `⌈⌈frames / 2⌉ / 2⌉` (479 frames
give 120 rows, one per 40 ms). The processor counts its placeholder tokens
the same way.

1. **Subsampling.** The frames form a one-channel image (time × 128 mel).
   Two `Conv2d` layers follow (3×3, stride 2, padding 1, no bias; 1 → 128
   → 32 channels), each followed by a LayerNorm over its channels (weight,
   no bias, ε 1e-6) and a ReLU. The output row is frequency-major,
   `f · 32 + c` (32 frequency columns × 32 channels = 1024). Then
   `a.input_projection` (F32, 1024 → 1024).
2. **12 conformer blocks.** RMS norms (ε 1e-6, with a weight) throughout:
   - **First half FFN:** `x += ½ · post(W_down · silu(W_up · pre(x)))`.
   - **Attention:** `q, k, v = W · pre(x)`. Then
     `q ·= 128^−½ / ln 2 · softplus(per_dim_scale)` and
     `k ·= ln(1 + e) / ln 2`. Query i sees keys `i − 11 … i`. Each score
     is `q·k_j + q·relk[12 − (i − j)]`, capped by `50 · tanh(s / 50)`, then
     softmaxed. The relative keys are `attn_k_rel` times 13 sinusoid rows:
     distances 12 down to 0, sines then cosines over 512 timescales from 1
     to 10⁴. Finally `x += post(W_out · attention)`.
   - **Light convolution:** `x += W_pw2 · silu(post(dwconv(glu(W_pw1 ·
     pre(x)))))`. The GLU keeps the first half times the sigmoid of the
     second. The depthwise convolution is causal with 5 taps:
     `y[t] = Σ_k w[k] · g[t − 4 + k]`.
   - **Second half FFN**, as the first.
   - **Out norm.**
3. **Output.** `a.pre_encode.out` (1024 → 1536, with a bias), then the
   embedder: an RMS norm without a weight and `mm.a.input_projection`
   (1536 → the text width).

Every attention, FFN and pointwise-convolution matrix is a **clipped
linear**: `y = clamp(W · clamp(x, in), out)`, with the four F32 scalars
from the file (±20 to ±35 here, so they bind). Q, K and V clamp their
shared input to different bounds, so each clamps its own copy. The
`gradient_clipping` clamps in Google's code are ±1e10, so they never bind
in F32, and nuclis leaves them out.

## What the file does not say

Two facts were settled by comparing the GGUF's values with the
safetensors, not by name:

- **The light convolution's norms are swapped.** The file's
  `a.blk.N.conv_norm` holds Google's `lconv1d.pre_layer_norm`, and its
  `norm_conv` holds the norm after the convolution. llama.cpp's `clip.cpp`
  loads them in reverse for the same reason (its comment blames
  `tensor_mapping.py`). Read by name, they cost a relative RMS of 0.72 on
  the rows.
- **`per_dim_scale` is stored after `softplus`.** The file holds
  `softplus(p)` and the checkpoint holds `p`; they agree to 6e-9.

And one fact about the mask: Google's `sliding_window_mask_function` keeps
distances `0 ≤ d < 12`, so a query sees 11 rows back and itself, although
each 12-row block is given 12 rows of left context and 13 relative rows.
Seeing 12 rows back costs a relative RMS of 3.8e-2 on block 0's attention.

## Metal

`gemma4a_metal.Plan` runs the subsampling convolutions on the host
(`gemma4a.subsample`, about 0.2 GFLOP for 30 s) and everything after them
on the device. The pieces:

- **Matrices** are the mapped BF16 and F32 bytes on the generic F32 matmul
  tile, with F32 activations, as the text plan's.
- **Two kernels of its own**, each tested against the CPU reference in
  `zig build test-metal`:
  - `audio_attention`: one SIMD group per (row, head), four dimensions a
    lane. It scales q and k as it reads them and softmaxes the 12 visible
    scores.
  - `glu_conv`: the GLU fused into the depthwise convolution.
- **The half step** is folded into the post-norm weights: a host copy
  times ½, through `rmsNormAdd`.
- **Clamps:** a clamped input that another matrix also reads goes through
  a copy.

The relative keys are constant per block, so they are computed once at
init on the host. Buffers are sized for 750 rows. On the BF16 file the
plan matches the CPU reference's vectors to the same `1 − cos` against
Google (about 1e-12).

`nemotron_metal.Plan` is a streaming plan and runs everything after the
front end on the device, the subsampling included: its convolutions
carry a cache, which lives on the device with the rest of a stream's
state. Its kernels are their own (`kernels/asr.metal`, `ops/asr.zig`);
it shares the generic tile, `layerNorm`, `addBiasRows`, `silu`, `add`
and `copy` with the other plans. Its matrices are the mapped file's bytes
in F32, F16 or Q8_0: a live chunk's rows (up to 8) go through
`asrMatmulRows`, which has a kernel for each of the three and reads each
weight row once for all of them; larger batches take `matmulTile`. Two
matrices need more: the last convolution's rows pass `asrFlatten`, into
the channel-major order the subsampling's linear reads, and the prompt
block's first matrix is copied without its one-hot columns, whose one
column in use joins the bias per stream. The schedule, the state and the
measurements: [nemotron-asr.md § On Metal](../benchmarks/record/nemotron-asr.md#on-metal-2026-10-27).

## Against the oracles

`zig build test-embeddinggemma -- MODEL audio --mmproj mmproj-BF16.gguf`
(gates `embeddinggemma-audio-cpu` and `embeddinggemma-audio-metal`) runs
four checks:

- the three clips' mel frames against the extractor's (bound 1e-4);
- the `north` clip's encoder rows against the `media-0` rows llama.cpp
  wrote when the fixture was pinned, as a localizer;
- each clip through the whole pipeline against Google's float32 vector;
- on Metal, a packed batch against one at a time.

The `audio` mode also traces the CPU reference stage by stage against a
hook dump of Google's tower under `.zig-cache/audio-trace/` whenever one is
there ([record, 2026-10-09](../benchmarks/record/audio.md#the-hook-dump-of-googles-tower-2026-10-09)).
