<!-- kind: record -->
# Cohere Transcribe 2.0 Nano: the record

The dated record behind [the Cohere Transcribe card](../../models/cohere-transcribe.md): the format as read from the GGUF and the authors' definition, the bring-up, the traces, and the measurements, each true on its date.

Everything in the sections dated 2026-12-15 was read that day from: the
two GGUF headers (`nuclis model inspect … --metadata --tensors` and
`scripts/fixtures/gguf-inventory.py`); the checkpoint repository
`CohereLabs/cohere-transcribe-2.0-nano` at
`d99838e261282b5198596c33d7a106ca66230ff0` (`config.json`,
`processor_config.json`, `generation_config.json`, `tokenizer_config.json`
and the card); and Hugging Face transformers at `7244d1e8`
(`models/cohere_asr_v2/modeling_cohere_asr_v2.py`,
`processing_cohere_asr_v2.py`, and `models/cohere_asr/feature_extraction_cohere_asr.py`,
whose extractor the processor names). The card says transformers runs the
model from v5.27.0. The transformers code is the definition, read and
never copied; a fact taken from it names the class or function.

## Artifacts (2026-12-15)

| Repository | Commit | File | Size (B) | SHA-256 |
| --- | --- | --- | ---: | --- |
| `handy-computer/cohere-transcribe-2.0-nano-gguf` | `e964315c3683c5c767418452ccce0819f455ac11` | `cohere-transcribe-2.0-nano-Q8_0.gguf` | 527,797,280 | `2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89` |
| | | `cohere-transcribe-2.0-nano-BF16.gguf` | 941,902,880 | `990033e5cfc4c819748a7e639e7febd901fa07e29708828a89d638411eb814c8` |
| `CohereLabs/cohere-transcribe-2.0-nano` | `d99838e261282b5198596c33d7a106ca66230ff0` | `config.json` | 1,936 | `257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95` |
| | | `processor_config.json` | 1,187 | `c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773` |
| | | `generation_config.json` | 250 | `66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4` |

Both GGUFs were pulled by `nuclis model pull` (the Q8_0 on 2026-12-13, the
BF16 on 2026-12-15), the digests verified. Their rows are in
[catalogue.md § Pinned commits and digests](catalogue.md#pinned-commits-and-digests-2026-09-11).
The repository also holds F16, Q4_K_M, Q5_K_M and Q6_K files, not used.
The checkpoint's `model.safetensors` is 912,147,414 B in BF16, with an
`fp8_scales.safetensors` for an FP8 runtime, not used. License: Apache-2.0
(the file's `general.license`, the card).

## The two files (2026-12-15)

The 915 tensor names, shapes and 130 metadata keys are the same in both
files; only the 335 matrices differ in encoding (Q8_0 or BF16: the
subsampling's output linear, the encoder's FFN, attention and pointwise
convolutions, the projector, the decoder's embedding, attention and FFN).
The other 580 are F32 in both. Q8_0 is 469.3 MB of matrices and 57.2 MB of
F32; the CTC head alone is 46.0 MB of the F32.

Tensor names map onto the definition's as follows (GGUF dimensions are
`[columns, rows]`, PyTorch's reversed):

| GGUF | transformers | Shape |
| --- | --- | --- |
| `enc.pre_encode.conv.{0,2,3,5,6}` | `encoder.subsampler.layers.{0,2,3,5,6}` (1 and 4 are SiLU) | full 3×3 1 → 256; depthwise 3×3; pointwise 1×1 256 → 256 |
| `enc.pre_encode.out` | `encoder.subsampler.linear` | 4096 → 768, bias |
| `enc.blocks.N.{norm_ff1,ff1,norm_attn,attn,norm_conv,conv,norm_ff2,ff2}` | `CohereAsrV2EncoderBlock` | `attn.linear_{q,k,v,out}` are `self_attn.{q,k,v,o}_proj` |
| `enc.blocks.N.conv.bn.{weight,bias,running_mean,running_var}` | `conv.norm` (`nn.BatchNorm1d`) | 768 |
| `enc.final_norm` | `encoder.out_norm` | 768 |
| `enc_dec_proj` | `multi_modal_projector.linear` | 768 → 1024, no bias |
| `dec.embed.token` | `decoder.embed_tokens`, tied to `lm_head` | 16,384 × 1024 |
| `dec.blocks.N.{norm_self,self_attn,norm_cross,cross_attn,norm_ff,ffn}` | `CohereAsrV2DecoderLayer` (`input_layernorm`, `self_attn`, `post_attention_layernorm`, `encoder_attn`, `final_layernorm`, `mlp`) | |
| `ts.ctc` | `alignment_head.word_timestamp_head.8` (a `Conv1d` of kernel 1) | 768 → 14,965 |
| `ts.boundary.{enc_proj,subframe_emb,mel_proj}` | `alignment_head.projector.{encoder_projection,subframe_embeddings,mel_projection}` | 768 → 256; 8 × 256; 5-tap 128 → 256 |
| `ts.boundary.blocks.N.{norm,conv,pw}`, `classifier` | `word_boundary_head.blocks.N.{norm,conv,pointwise_conv}`, `classifier` | 256, 5-tap dilated, 1×1; 256 → 2 |
| `frontend.mel_filterbank`, `frontend.window` | the extractor's `mel_filters` and window | 257 × 128; 400 |

## The front end (2026-12-15)

`CohereAsrFeatureExtractor`, with the pinned `processor_config.json`:
pre-emphasis 0.97 (`x[0]` kept, then `x[t] − 0.97 x[t−1]`, zero past the
clip); `torch.stft` with `n_fft` 512, hop 160, a symmetric Hann of 400
(`periodic=False`) centred in 512, `center=True` with constant (zero)
padding of 256 each side; the power spectrum; `mel_filter_bank` with 128
Slaney-scale, Slaney-normed filters over 0–8,000 Hz; `log(m + 2⁻²⁴)`.
That is `mel.Spec.nemotron` step for step. What differs from Nemotron's
extractor:

- **Valid frames** are `⌊(L + 512 − 512)/160⌋ = ⌊L/160⌋` of the
  `1 + ⌊L/160⌋` the STFT gives (`features_lengths`); the last is masked.
- **Per-feature normalization** over the valid frames, per mel bin: the
  mean, the variance summed over the valid frames and divided by
  `n − 1`, then `(x − μ)/(√var + 10⁻⁵)`, and the masked frames zeroed.
- **Dither** of `10⁻⁵ · N(0, 1)` is added before pre-emphasis, from a
  `torch.Generator` seeded with the clip's sample count (`_apply_dither`).
  The GGUF sets `stt.frontend.dither` to 0 and records the extractor's as
  `stt.cohere_v2.frontend.reference_dither`.

**Chunking** (`__call__`, `_split_audio_chunks_energy`,
`_find_split_point_energy`): a clip of at most `35 − 5 = 30` s is one
input. A longer one goes through the split, which leaves a clip of at most
35 s (560,000 samples) whole, so chunking starts past 35 s. Each chunk
ends where, in the 5 s (80,000 samples) before its 35 s, the window of
least RMS begins: windows of 1,600 samples start at offsets 0, 1,600, …
below `80,000 − 1,600`, so 49 windows, and the last 1,600 samples are
never scanned (`range(0, len − 1600, 1600)`); the last chunk takes what
is left. Each chunk is featurized, encoded and
decoded alone, with the same prompt (`CohereAsrV2Processor.__call__`).
`decode` joins the chunks' trimmed texts with a space, or with none when
the prompt's language is in `no_space_languages` (`ja`, `zh`) or, under
`unklang`, when the joined text is mostly Chinese characters or kana.

## The encoder (2026-12-15)

`CohereAsrV2Encoder`:

1. **Subsampling** (`CohereAsrV2EncoderSubsamplingConv2D`): the frames as a
   one-channel image (time × 128), masked to the valid frames; conv 3×3
   stride 2 padding 1 (1 → 256) and SiLU; then twice a depthwise 3×3
   stride 2 padding 1, a pointwise 1×1, and SiLU. After each convolution
   the rows past the valid length are zeroed, the length following
   `⌊(n + 2 − 3)/2⌋ + 1`. The output (256 channels × 16 bins) is
   flattened channel-major, `c · 16 + f`, then `linear` 4096 → 768 with a
   bias. There is no input scaling and no positional table.
2. **24 blocks** (`CohereAsrV2EncoderBlock`, pre-RMSNorm, no per-block
   output norm):
   `x += ½ · FFN₁(norm(x))`; `x += Attn(norm(x))`; `x += Conv(norm(x))`;
   `x += ½ · FFN₂(norm(x))`. The FFN is `down(silu(gate(x)) · up(x))`,
   every linear with a bias.
3. **Attention** (`CohereAsrV2EncoderAttention`): q, k, v without biases,
   viewed as 8 heads of 96; `q_norm` and `k_norm` (RMSNorm over the 96
   with a weight) before RoPE; NeoX rotation (`rotate_half`) with
   `inv_freq = 10⁴^(−2i/96)` at positions 0…T−1; bidirectional, masked to
   the valid rows; scale 96⁻½; `o_proj` with a bias.
4. **Convolution module** (`CohereAsrV2EncoderConvolutionModule`):
   pointwise 768 → 1536 with a bias, GLU (first half times the sigmoid of
   the second), the rows past the valid length zeroed, depthwise kernel 9
   padding 4 with a bias, `BatchNorm1d` in evaluation (running mean and
   variance, ε 10⁻⁵, weight and bias), SiLU, pointwise 768 → 768 with a
   bias.
5. **`out_norm`**, an RMSNorm, gives the encoder's rows. The timestamp
   heads read `hidden_states[layer + 1]`, the output of block `layer`
   before `out_norm` (`capture_outputs`; index 0 is the subsampling's).

Every RMSNorm here and in the decoder computes in F32 with
ε = 2.44140625 · 10⁻¹⁰ (`rms_norm_eps`).

## The decoder (2026-12-15)

`CohereAsrV2Decoder`: `embed_tokens` with no scale; 4 layers of
self-attention, cross-attention and MLP, each `x += f(norm(x))`; a final
norm; logits from the tied embedding.

- **Self-attention** (`CohereAsrV2Attention`): q 8 × 128, k and v
  4 × 128 (two query heads per key-value head), no biases; per-head
  `q_norm` and `k_norm` before RoPE (NeoX, θ 10⁴, the decoder's positions
  from 0); causal; scale 128⁻½; `o_proj` without a bias. No sliding window
  (the config has no `layer_types`).
- **Cross-attention** (`CohereAsrV2CrossAttention`): 8 heads of 128 for q,
  k and v alike; `q_norm` on the queries, `k_norm` on the keys, no RoPE;
  keys and values from the projector's rows, computed once per input and
  cached (`EncoderDecoderCache`); masked to the valid encoder rows.
- **MLP**: `down(silu(gate(x)) · up(x))`, 3,072, no biases.

**Generation** (`generate`, `generation_config.json`): greedy,
`max_length` 512 counting the prompt, `eos_token_id` 3, one sequence per
chunk.

## The prompt (2026-12-15)

`processor_config.json` `prompt_template`:
`▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`,
`<|{transcript_mode}|>`, `<|{language}|>`. The leading `▁` (13764) is
`decoder_start_token_id`, which the processor prepends
(`CohereAsrV2Processor.__call__`). `transcript_mode` is `verbatim` (the
default) or `clean`; `language` one of the 14 codes, or `unklang` when
none is given. The GGUF stores the same as ids:
`prompt.prefix_token_ids` [13764, 7, 4, 5], `transcript_style_token_ids`
[221, 222], `language_token_ids` in `prompt.languages` order (ar 28,
de 76, el 77, en 62, es 169, fr 69, it 97, ja 98, ko 110, nl 60, pl 148,
pt 149, vi 194, zh 50 as the file lists them), `auto_language_token_id`
21. `decode` drops the special tokens and trims the text. Under
`unklang` the model emits no language token (the card).

## The timestamp heads (2026-12-15)

`CohereAsrV2AlignmentHead`: the **word timestamp head**, a kernel-1
`Conv1d` 768 → 14,965 with a bias on block 8's rows, logits per 80 ms row
over the CTC vocabulary and the blank (14,964); and the **word boundary
head** on block 18's rows: `encoder_projection` 768 → 256 with a bias,
plus `subframe_embeddings` (8 × 256), giving 8 frames a row, cut or
zero-padded to the mel frame count; plus `mel_projection`, a 5-tap
`Conv1d` 128 → 256 of the normalized mels; then 4 blocks of a one-group
GroupNorm over the valid frames (ε 10⁻⁵, weight and bias), a 5-tap
convolution of dilation 1, 2, 4, 8 (padding 2 × dilation), GELU (erf), a
pointwise convolution, and a residual; then a 256 → 2 classifier: start
and end logits per 10 ms frame. `align_word_timestamps` turns both into
word times: the GGUF holds the CTC vocabulary (`stt.cohere_v2.ctc.vocab`)
and a decoder-token-to-label map (`ctc.token_to_label`), and the
alignment's window (48 frames), penalty (0.05 a frame) and minimum
duration (6 frames).

## Front end and encoder against the trace (2026-12-15)

**The trace.** `scripts/fixtures/cohere-trace.py` ran the authors'
`CohereAsrV2ForConditionalGeneration` (transformers 5.27.1, torch 2.15.0,
numpy 2.5.5, CPU, F32, in `.reference/venv-transformers/`) on the
checkpoint at `d99838e2` (`model.safetensors` SHA-256 `4b59b6ce…`, as the
Hub's LFS id) with the extractor's dither set to 0. Clips: the two of
`tests/fixtures/nemotron-asr/` (LibriSpeech under `en`, FLEURS German
under `de`; 80,880 samples, 505 frames, 64 rows) and a FLEURS Japanese
clip from the checkpoint repository's `tests/audio/` (`ja_jp-1744`,
160,320 samples, 1,002 frames, 126 rows), each decoded under its language
and under `<|unklang|>`, every greedy step's five largest logits kept.
Pinned per clip: the normalized features, the subsampling's rows, the rows
after blocks 0, 8, 18 and 23, after the final norm, and the projector's,
at rows 0–7 and the last 8; the CTC head's five largest logits per row and
the boundary head's logits per frame. 2.4 MB in
`tests/fixtures/cohere-transcribe/`. All six decodings give the clips'
text (21, 21 and 31 tokens with the end token); under `<|unklang|>` the
tokens are the same as under the clip's language.

**The front end.** `mel.Spec.cohere` is `Spec.nemotron`; `mel.normalize`
then scales each mel bin over the valid frames (F64 statistics). nuclis
runs the encoder on the `⌊L/160⌋` valid frames alone: the authors' extra
frame is masked, and their masked positions read as the zeros a
convolution pads with, so the valid rows are the same.

The Japanese clip found an error in the shared front end. Its last frame
reads 40 samples past the clip's end (L is a multiple of 160), and
`mel.Span` pre-emphasized the first of them to `−0.97 · x[L − 1]`, where
both extractors (`CohereAsrFeatureExtractor` and
`NemotronAsrStreamingFeatureExtractor`) zero every pre-emphasized sample
past the clip. That frame was 1.2e-2 off (relative to the largest
feature); everything else agreed to 2.8e-5. A sample a span does not hold
now reads zero after pre-emphasis too (a unit test holds a clip's last
frame equal to the pre-emphasized clip without it). The same frame of a
Nemotron clip changes when `L mod 160 ≤ 39`; Nemotron's pinned clips
(`L mod 160 = 80`) do not reach it.

The filter sums run over each filter's nonzero bins only. A zero weight
adds `+0.0` to a sum that is never negative, so the features are bit for
bit the dense loop's (a unit test, all three specs). On the M4 Pro
(ReleaseFast, best of 5, `zig build test-cohere-transcribe -- <file>
--bench`, a shared machine at load average 12): **26.6 µs a frame before,
3.5 after** (1.8 ms for a 5 s clip, 3.6 ms for 10 s).

**The encoder.** `inference/src/audio/cohere_encoder.zig`: each matrix
decoded to F32 per use and multiplied by `dense.matmul`, attention by
`dense.attention` (F32), the subsampling and depthwise convolutions and
the norms' statistics in F64. The gate `cohere-transcribe-encoder-cpu`
(`zig build test-cohere-transcribe -- <BF16 file>`, tier `verify-cpu`)
checks the file's own mel bank and window against nuclis's (2.9e-9 of
4.2e-2, and 1.8e-7), then each stage from the pinned features and the
projector from nuclis's own. Worst over the three clips, the largest
difference over the largest reference value and the relative RMS:

| Stage | BF16 max | BF16 RMS | Q8_0 max | Q8_0 RMS |
| --- | ---: | ---: | ---: | ---: |
| features | 2.8e-5 | 1.8e-6 | (the same) | |
| subsampling | 2.4e-6 | 1.2e-6 | 1.1e-3 | 2.0e-3 |
| block 0 | 1.2e-6 | 6.9e-7 | 1.7e-3 | 1.9e-3 |
| block 8 | 7.8e-7 | 1.7e-6 | 6.0e-3 | 4.8e-3 |
| block 18 | 4.6e-7 | 1.0e-6 | 1.4e-3 | 2.5e-3 |
| block 23 | 9.8e-7 | 6.6e-7 | 3.2e-3 | 3.1e-3 |
| final norm | 4.1e-6 | 3.5e-6 | 1.6e-2 | 1.4e-2 |
| projector | 3.3e-6 | 3.7e-6 | 1.3e-2 | 1.6e-2 |
| projector, own features | 4.1e-6 | 4.9e-6 | 1.3e-2 | 1.6e-2 |

The BF16 file is the authors' arithmetic to F32 rounding. The bounds are
about five times its worst (features 1.5e-4 and 1e-5, stages 2e-5,
nuclis's own features 2.5e-5). The Q8_0 file's deviation is its
requantization: `zig build test-cross-encoding -- <Q8_0> <BF16>` finds
its 335 matrices at cosine 0.99995 or more (mean 0.99998) and relative RMS
at most 1.0e-2 against BF16's, and 24 blocks compound that to 1.6e-2 at
the projector. `cohere-transcribe-encoder-q8_0-cpu` holds it at 5e-2;
the decoder's tokens and word error rate hold it from the next unit.

The CPU encoder takes 0.60 s for a 5 s clip and 1.06 s for 10 s on the
Q8_0 file, and 1.46 s and 1.86 s on BF16, whose rows decode more slowly
(best of 3; a reference, not a path to speed).

## Decisions (2026-12-15)

- **Where it lives.** `inference/src/audio/`, beside Nemotron, not the
  model registry: the registry's families continue a text prompt.
- **Bring-up on the BF16 file.** Its matrices are the checkpoint's BF16
  values, so the CPU reference is held to traces of the authors' code on
  the same weights; the Q8_0 file the maintainer chose is held to the BF16
  one by the cross-encoding check and to both by word error rate.
- **Encodings.** The binding accepts F32, F16, Q8_0 and BF16 matrices,
  the encodings of the files that are checked; the K-quant files are
  refused (`UnsupportedTensorEncoding`).
- **No dither**, as the GGUF says; the authors' noise is seeded through
  torch's generator, which nuclis does not reproduce.
- **Language names are read lazily.** `gguf` keeps string arrays lazy and
  retains no family's keys, so `cohere.Names.read` reads the languages,
  styles and `no_space_languages` from the directory image at open; the
  binding checks their counts and the ids.
- **The encoder runs on the valid frames alone**, not on the authors'
  padded batch with its masks: the masked positions are the zeros a
  convolution pads with, so the valid rows agree, and nothing past the
  clip is computed.
- **Two encoder gates**: the BF16 file at the trace's bounds, the Q8_0
  file at a requantized bound the cross-encoding check justifies.

## Decoder and transcription (2026-12-15)

`cohere_decoder.zig` runs the decoder on the CPU: per input, each layer's
cross-attention keys and values from the projector's rows (a dequantized
1,024 × 1,024 matrix and `dense.matmul`, then `k_norm` per head), kept
for every step; per token, the embedding row, then for each layer the
self-attention (`cpu.matvec` with F64 sums, the q and k norms, NeoX RoPE at
the token's position, the cache of at most 512 rows, `cpu.attention.apply`
over the visible tokens), the cross-attention over the valid rows, the
SwiGLU, and after the final norm the logits from the tied embedding.
`cohere_transcribe.zig` opens the model (`Model`, the binding, the names
and the piece table read from `tokenizer.ggml.*`), cuts a recording into
chunks, decodes each greedily from its prompt to `<|endoftext|>` or 506
tokens, and joins the texts.

**Against the trace.** `inference/cohere-transcribe-check.zig --part
decoder` decodes the trace's three clips (en, de, ja) under each clip's
language and under `<|unklang|>`, from the authors' features and from
nuclis's own samples, and compares every step:

| | BF16 | Q8_0 |
| --- | ---: | ---: |
| tokens equal to the authors' | 12 of 12 runs | 12 of 12 runs |
| logits, worst, of the largest | 7.9e-7 | 4.1e-3 |
| logits, worst relative RMS | 3.5e-7 | 2.4e-3 |
| text equal to the authors' | 12 of 12 | 12 of 12 |

The bounds are 5e-6 for BF16 and 2e-2 for Q8_0 (`cohere-transcribe-trace-cpu`,
`cohere-transcribe-trace-q8_0-cpu`). The texts: "Also, a popular
contrivance, whereby love-making may be suspended."; "Die Romantik hatte
ein starkes kulturell-deterministisches Element."; "ロスB数が小さいほど、磁気判定に関して星の活性が低下するわけです。"

**Long recordings.** Three recordings concatenated from the corpus, English
77.58 s, German 46.02 s and Japanese 40.08 s, each under its language and
under `auto`, against the authors' processor and `generate` (transformers
5.27.1, CPU, F32): the split points are theirs in all six runs; on the
BF16 file every chunk's text and every joined text are theirs to the
character; on Q8_0 two first chunks differ ("Cochamotal" for
"Cochamu-Tal", a missing 。).

**Word error rate**, `scripts/gate/wer.py --codes`, the Q8_0 file on the
CPU, verbatim, the speech corpus without Russian (55 clips, 457.5 s of
audio, 63.1 s of wall time with a fresh process per clip):

| Language | Clips | Words | Errors | WER |
| --- | ---: | ---: | ---: | ---: |
| English | 40 | 828 | 16 | 1.93 % |
| German | 5 | 96 | 6 | 6.25 % |
| French | 5 | 97 | 10 | 10.31 % |
| Spanish | 5 | 95 | 3 | 3.16 % |
| all | 55 | 1,116 | 35 | 3.14 % |

Under `auto`, 3.05 %. `cohere-transcribe-wer-cpu` runs six of the clips
(three English, one each German, French and Spanish): 7 errors in 126
words, 5.56 %, bound 8 %.

**Speed** (`--bench`, Q8_0, ReleaseFast, M4 Pro 48 GB, another job on
the machine at a load of about 4.6): the front end 3.1–3.2 µs a frame, the
encoder 478 ms for 5 s and 803 ms for 10 s, the decoder 12.6–13.9 ms a
step; a clip 0.12–0.15 of its length.

## Arabic (2026-12-15)

**Clips.** The speech corpus gains FLEURS's `ar_eg` test split at the
corpus's revision (`70bb2e84`, CC BY 4.0): Egyptian speakers reading
Modern Standard Arabic, the first ten sentences in id order of 4–12 s
(`scripts/fixtures/speech-corpus.py add ar_eg`; 93.2 s, 162 words). No
openly licensed recording of the Egyptian dialect with a transcript was
found: the MGB-3 and MASC derivatives on the Hub are non-commercial or
state no license. The dialect is tested by the round trip instead: the
eight sentences of `tests/fixtures/omnivoice-roundtrip.json` (six
Egyptian, two Egyptian mixed with English), spoken by VoiceTut-TTS Q8_0
on Metal with its own voice, seed 0.

| | Cohere Transcribe Q8_0, CPU | Nemotron ASR, CPU, r = 3 |
| --- | ---: | ---: |
| FLEURS `ar_eg`, language `ar` | 11 / 162, 6.79 % | 17 / 162, 10.49 % |
| FLEURS `ar_eg`, `auto` | 11 / 162, 6.79 % | |
| Egyptian round trip, WER | 4 / 49, 8.16 % | 17 / 49, 34.69 % |
| Egyptian round trip, CER | 22 / 227, 9.69 % | 34 / 227, 14.98 % |

Nemotron on Metal gives the same 17 errors on the FLEURS clips.
`wer.py`'s Arabic folds (the hamza forms of alif, waw and yaa, alif
maqsura, taa marbuta, tatweel) apply to both. Cohere's FLEURS errors are a proper name
("سوالينكي" for "سولانكي"), a German word the speaker spelled ("sie", heard
as "c" and moved), and agreement letters ("توجد" for "يوجد"); in the round
trip, "ازاك" for "ازيك" and three English words written in Arabic letters
("ميتينج", "ابديت", "ديدلاين"). Nemotron splits "النهارده" into "النهار ده"
and loses most of "ممكن كوباية شاي من فضلك". With the ten clips the whole
corpus on Nemotron, Metal, is 91 errors in 1,373 words, 6.63 %;
`nemotron-asr-wer-metal`'s bound moves from 7 % to 7.5 %, the same eleven
errors of room.

Gates: `cohere-transcribe-arabic-wer-cpu` (the ten clips, bound 9 %) and
`cohere-transcribe-egyptian-roundtrip-metal` (the eight sentences, bound
15 %).

## Decisions: transcription (2026-12-15)

- **The CPU first.** The decoder is the reference the Metal path will be
  held to; a clip already costs less than a sixth of its length.
- **Byte fallback in the piece table.** `pieces.fromList` builds the table
  from the GGUF's tokens and types (6 is a byte piece, 2, 3 and 5
  special); a run of byte pieces is written as UTF-8 when it is valid and
  as one U+FFFD per byte when it is not.
- **Verbatim by default**, as the authors' processor; `--clean` is the
  other style. Nemotron refuses `--clean`, Cohere the streaming flags.
- **Not on the server's routes** yet: the catalogue's resolver refuses a
  transcription GGUF there by name rather than open it as Nemotron.
- **A clip shorter than two frames** (320 samples) gives an empty text, not
  an error.

## On Metal (2026-12-15)

`cohere_metal.zig`'s `Plan` runs a chunk's encoder, projector and
cross-attention keys and values in one command buffer (27 dispatches a
block), then the greedy decoder 8 steps a command buffer: each step writes
its argmax to a device slot and the next gathers its embedding row from it;
steps past `<|endoftext|>` are discarded. Every product takes an F32-operand
tile or matvec over the file's own encoding. The BatchNorm is folded into
the depthwise weights in F64 when the model opens.

**Against the CPU and the trace** (`--metal`; the largest difference over
the largest reference value, the relative RMS in parentheses):

| | BF16 | Q8_0 | Bound |
| --- | ---: | ---: | ---: |
| pinned stages against the trace | 4.4e-6 (3.7e-6) | 1.6e-2 (1.6e-2) | 2e-5; 5e-2 |
| logits against the trace | 5.5e-7 | 4.1e-3 (2.4e-3) | 5e-6; 2e-2 |
| three clips, every row against the CPU | 2.6e-5 (1.4e-5) | 4.2e-5 (2.8e-5) | 2e-4 (1.5e-4) |
| a full 35 s chunk, every row against the CPU | 2.6e-5 (1.8e-5) | 3.1e-5 (1.7e-5) | 2e-4 (1.5e-4) |
| the full chunk's logits against the CPU | 6.9e-7 (4.1e-7) | 5.2e-7 (4.0e-7) | 2e-4 (1.5e-4) |

A 5 s clip decoded again after the full chunk gives the same bits at all 27
stages and 21 steps.

**Tokens, Metal against the CPU.** Equal on every step of the trace clips
(both files), of the 65 corpus clips the model has a language for (2,428
steps, both files) and of a 30- and a 10-minute recording of Egyptian Arabic
(75 chunks, 16,139 steps, Q8_0). The smallest margin between the two largest
logits there is 1.3e-5, about the backends' difference: equality is
measured, not guaranteed. Word error rate on Metal, Q8_0, the 65 clips: 46
errors in 1,278 words, 3.60 %, the CPU's.

**The half tile** (`nu_matmul_q8_0`, half operands above 32 rows) saves
7–15 ms on 35 s and changes tokens in 4 of those 75 chunks, so it is not
used. The generic F32 tile runs Q8_0 at 3.52 TFLOP/s at 768 × 2,304;
`nu_matmul_q8_0_f32`, the same arithmetic instantiated for Q8_0 and equal to
it bit for bit, at 3.70, and takes the encoder from 111.9 to about 106 ms.

**First look at the speed** (`cohere-transcribe-check <Q8_0> --metal --bench
--clip F`, ReleaseFast, M4 Pro 48 GB, best of 5, load average 4.2–4.6, K = 8;
three repeats within 0.6 ms):

| | 11.70 s clip | 34.98 s chunk | Target |
| --- | ---: | ---: | ---: |
| whole | 73.8–73.9 ms | 263.0–263.6 ms | 100; 260 ms |
| front end (CPU) | 3.7 ms | 11.1–11.3 ms | |
| encoder | 38.7 ms | 103.0–103.1 ms | 110 ms at 35 s |
| cross-attention keys and values | 1.0 ms | 2.3 ms | |
| decoder | 30.6–30.7 ms | 146.0–146.5 ms | |
| a token | 0.55 ms | 0.57 ms | 0.85 ms |
| decoder's share | 41 % | 55.6–55.7 % | |

The 35 s chunk misses its target by 3 ms. K = 4 and 16 are within noise of
8. The BF16 file takes 0.88 ms a token. Profiled, the large encoder products
run at 3.7 TFLOP/s (target 3.3) and the encoder's attention at about 2.2
(target 2.9: scores 1.85, values 3.35), 6.4 ms of the encoder in all. The
30-minute recording takes 14.3 s, 53 % of it the decoder (load average
6.5–18).

No Metal System Trace was taken: `xctrace` recorded nothing with Developer
Mode off.

**Decisions.**
- **Batched decoding is worth building**: the decoder is over half of a full
  chunk and bound by latency, not by the device's throughput.
- **One fused kernel for the decoder's one-token attention** (norms, rotation,
  cache write, scores and values): 0.529 ms of GPU time a step against 0.653
  with the separate ones.
- **A chunk at a time**: the plan's scratch holds one, so two transcribers of
  one model never run at once.

## Batched decoding (2026-12-15)

A recording's chunks run in groups of up to 8. Their encoders run one after
another, each in its own command buffer; their decoders step together, every
matrix product over one row a stream with each weight read once, and the
embedding, the attention and the argmax in one dispatch for all streams. A
stream that has ended keeps its row in the products and loses only its
attention. A task of its own reads the file, cuts it and computes the next
chunks' features into a ring of 8 while the device runs
(`Recording`, `FrontEnd` in `cohere_transcribe.zig`).

**Batched against alone** (`--batch`): each chunk decoded alone, then in
groups of 2, 4 and 8, of 8 stopped at 20 tokens, and of 8 with a second end
token that ends at least one stream at its first step. Every list of chunks
also holds one second of speech, half a second of silence and a piece
without frames, and leaves a last group that is not full.

| Chunks | File | Steps | Smallest margin | Chunks that differ |
| --- | --- | ---: | ---: | ---: |
| corpus and a 30-minute recording joined from it (the gate) | Q8_0 | 10,202 | 3.69e-4 | 0 of 125 |
| 30 minutes of Egyptian Arabic | Q8_0 | 12,438 | 9.5e-6 | 0 of 61 |
| 10 minutes of Egyptian Arabic | Q8_0 | 4,165 | 1.0e-3 | 0 of 23 |
| 10 minutes of Egyptian Arabic | BF16 | 4,173 | 1.9e-3 | 0 of 23 |

The largest logit of every step is the same float in every group size, on
both files: their multi-row kernels sum a row's terms in the single-row
kernel's order. The check fails when it is not, and when a group takes more
decoder steps than its longest stream: with one chunk a group forced, every
token still matched and the gate failed (456 steps where the group takes 85).

**Speed by group size** (`cohere-transcribe-check <Q8_0> --metal --bench
--clip F`, ReleaseFast, M4 Pro 48 GB, best of 5, the 30-minute recording,
56 chunks and 12,158 tokens, samples already in memory; load average 6.1
falling to 0.4):

| Chunks together | Whole | Real time | Decoder | A token | A step | Longest group | Device buffers |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before this change | 13.98 s | 129× | 7.77 s | 0.639 ms | 0.615 ms | | |
| 1 | 13.32 s | 135× | 7.74 s | 0.637 ms | 0.613 ms | 301 ms | 133.8 MB |
| 2 | 10.33 s | 174× | 4.76 s | 0.391 ms | 0.694 ms | 422 ms | 158.0 MB |
| 4 | 8.96 s | 201× | 3.39 s | 0.279 ms | 0.927 ms | 694 ms | 206.3 MB |
| 8 | **8.37 s** | **215×** | 2.79 s | **0.230 ms** | 1.422 ms | 1,265 ms | 303.0 MB |

Both targets are met: 0.25 ms a token at 8 streams and 200× real time. The
10-minute recording gives 0.239 ms and 214×. The BF16 file, whose products
have no kernel of their own here, gives 0.516 ms and 151×. The encoder is
now two thirds of the time (5.56 s). At 8 streams 77 % of the decoded rows
are kept; the rest are streams that ended before their group did.

- **Latency**: the first chunk as a group of its own is ready after 279 ms;
  in a group of 8 it waits for the group, up to 1.27 s. A caller stops, or
  lets other work in, between groups, and canceling is seen between
  encoders too.
- **Memory**: a stream adds 24.2 MB of device buffers (cross-attention keys
  and values 14.7, self-attention's 8.4, logits and scratch 1.1), 169 MB for
  the seven past the first. The plan grows to 1, 2, 4 and 8 streams as a
  group's chunks arrive and keeps what it grew to: 133.8 MB after a one-chunk
  recording, 158.0 after two chunks, 206.3 after four.
- **One chunk** costs what it did. The 34.98 s chunk takes 279 ms, and the
  build before this change 280 ms measured minutes apart, against the 263 ms
  of the section above: the same code ran slower this day, the decoder by
  11 % and the encoder by 1 %, for a reason not found. The 260 ms target
  stays missed. The 11.70 s clip takes 78–79 ms against the 74 ms of that
  section (two runs, best of 5 each, load average 0.4 and about 1).

**The products** (`--profile --group 8`, the first 8 chunks of a 5-minute
recording, GB/s of weights, each read once for 8 rows):

| Matrix | Calls | `nu_matvec_rows_q8_0` | `nu_cohere_rows_q8_0` |
| --- | ---: | ---: | ---: |
| 3,072 × 1,024 (gate, up) | 1,896 | 43.9 | 62.4 |
| 1,024 × 1,024 | 3,792 | 43.2 | 72.0 |
| 1,024 × 3,072 (down) | 948 | 63.1 | 108.6 |
| 16,384 × 1,024 (head) | 232 | 82.9 | 137.6 |
| 512 × 1,024 (self k, v) | 1,896 | 27.7 | 37.9 |
| GPU time of the decoder | | 438 ms | 333 ms |

The shared kernel gives a SIMD group one row and so loads all eight input
rows again for every weight row; on these narrow matrices those loads are
the bound. With four rows a SIMD group the same loads serve four. With the
shared kernel 8 streams gave 0.298 ms a token and 196×, short of both
targets. Cross-attention is per stream and reads 240 GB/s; it is 28 % of
the decoder's GPU time.

**From the command line** (`nuclis transcribe F --language ar`,
ReleaseSafe, best of 3, model load and file decoding included, load average
0.9–2.6): the recording as a 16 kHz mono WAV takes 8.41 s, as FLAC 8.41 s,
and as its own 44.1 kHz stereo MP3 **16.9 s**. The difference is
AudioToolbox's sample-rate converter at the `Mastering` setting
([audio.md § Decoding](../../engine/audio.md#decoding)), about 15 s of one
core, which the device then waits for. Peak resident memory is 430 MB.

Against the commit before, file decoding and transcription together (single
runs, ReleaseSafe, other jobs running):

| 44.1 kHz MP3 | Before | Now |
| --- | ---: | ---: |
| 30 minutes | 40.0 s (24.5 s decoding, then 15.6 s transcribing) | 16.9 s |
| 5 minutes | 5.0 s | 3.1 s |

Decoding the file now overlaps the device.

**Decisions.**
- **A kernel of the family's own** for the few-row Q8_0 product, rather than
  a change to the shared one: the values are the same, but the shared one's
  speed on Inkling 2's wider matrices was not measured against it.
- **Each caller picks its group size**: `Recording.next` decodes as many
  chunks as it is given room for, so a caller that wants its first text soon
  asks for one first. `nuclis transcribe`, which prints at the end, asks
  for 8.
- **A recording's samples are never all held**: one chunk's samples and 8
  chunks' features are.
- **A file that stops decoding late fails late**: `nuclis transcribe` used
  to decode the whole file before the first chunk ran; now the groups before
  the damage have run when it fails, with the same error and no transcript.

## Word times (2026-12-15)

The definition is `align_word_timestamps` of transformers 5.27.1
(`processing_cohere_asr_v2.py`) with torchaudio 2.11.1's `forced_align`; the
trace is `scripts/fixtures/cohere-trace.py --times`.

**The alignment vocabulary.** The processor aligns with a tokenizer of its
own, which the GGUF does not hold whole. It can be rebuilt: its vocabulary is
the 14,715 pieces that `stt.cohere_v2.ctc.vocab` and the decoder share, with
"▁" as the blank 14,964 (249 CTC labels are never written), and its 21,107
merges are the decoder's 23,069 in the same order without those that leave
it. `stt.cohere_v2.ctc.token_to_label` lowercases token by token and gives
other labels, so it is not used. The tokenizer's normalizer changes no
character of the vocabulary and is left out.

**Ties.** `forced_align` moves on only for a score above both others. When
entering a label from the blank and from the label before score the same,
which happens often when rows are counted twice, it stays, though staying
scores less. A path that resolved the tie to either move scored higher
(−83,546 against −83,569) and gave 85 of 100 words other times. `viterbi`
follows the authors' rule: in 3,000 random cases of it written out in
Python, every span was `forced_align`'s.

That text, 100 short words on 64 rows cut in two, keeps the CTC head's times,
and they are not stable: a label scores the same on both halves of its row,
so in the authors' own code relative noise of 1e-7 on the log probabilities moves up
to all 100 labels, by up to 64 frames. Times from nuclis's own logits prove
nothing there. `times.json` pins the authors' F32 log probabilities for it
(three columns by 64 rows), on which `viterbi` must give `forced_align`'s
span of every label and the words the authors' times, with no tolerance;
from the audio only its words, labels, source and order are checked.

**Labels.** The processor takes a word through NFKC, then case folding, then
its tokenizer's normalizer, which joins a letter and one mark that folding
took apart ("ῶ") and leaves a letter and two marks apart ("ΐ"). nuclis
does the same with NFC and a map of the likely compatibility characters.

**No normalisation.** The authors' scores are log probabilities, each logit
less the log Σ exp of its row over the 14,965 classes. That sum is one number
a row, and every path visits every row equally often (once, or twice when
rows are cut in two), so at any step it has added the same to all the scores
that are compared: no path changes, and it is not computed. `labelScores`
takes the text's own columns and the blank's, less the largest of them in the
row, which cancels the same way and keeps the F32 sums small. Against the
normalised scores, label by label:

| | Labels | Spans that differ | Words whose time differs |
| --- | ---: | ---: | ---: |
| the texts of `--part times`, BF16 and Q8_0, but for the next row | all | 0 | 0 |
| its 100 short words on rows cut in two, BF16 | 100 | 1, by half a row | not compared |
| 65 corpus clips, Q8_0 | 2,147 | 0 | 0 |
| 11 recordings of Egyptian Arabic, Q8_0 on Metal | 18,850 | 30, in 11 of 99 chunks | 7 of 7,213, in 2 chunks |

Where they differ, rounding decides: on the recordings a path summed in F64
is the same from either scores, and it is the one the new scores give in F32
in all 99 chunks; the normalised F32 sums, large where the text misses part
of the speech, left it in those 11. Of the seven words, two move by 1 frame
and five, in one chunk, by up to 73. The authors sum normalised F32 scores
too, so on such a chunk their times may be the other ones; that was not run.

**One deviation.** CTC times are cut at the chunk's end. The authors cut only
a word's end, so when the last row holds one to three frames (a chunk of 41
to 43) a word on that row's second half ends before it begins, 44 to 41.
nuclis cuts the start too, and the word is empty at the chunk's end.

**Against the authors.** BF16 and Q8_0 on the CPU; a frame is 10 ms.

| | BF16 | Q8_0 |
| --- | ---: | ---: |
| labels of 23 texts (209 words) | the same | the same |
| CTC head, five largest logits a row, largest difference | 4.9e-6 | 9.4e-3 |
| boundary head, largest difference | 3.6e-6 | 9.7e-3 |
| four pinned clips (51 words), language and `auto` | none moved | none moved |
| 38 corpus clips (721 words), the same | none moved | 6 moved: five by 1 frame, one by 10 |
| seven recordings, 45–79 s (861 words) | none moved | 10 moved or differ, at most 39 frames |
| English and German at 2 and 3 times the speed (93 words) | none moved | one text differs; else 3 moved, at most 5 frames |

Logit differences are of the largest. The seven recordings are corpus clips
joined (en, de, ar, fr, ja) and two of Egyptian Arabic conversation; each is
cut once or twice, and every word lies after the one before it and inside the
recording. Labels of more texts: the same for 1,565 of clips and of vocabulary
pieces, for 480 over every Greek, Latin and Vietnamese letter, and for 763
with the mapped compatibility characters in five languages. They differ for
50 of 200 texts of random letters (other compatibility characters), for 109
of 138 Japanese texts with mapped characters (split into words elsewhere:
"¼" is one word, the authors' is two), and for 114 of 529 decomposed texts,
where the tokenizer's normalizer loses an accent.

**Cost on the CPU** (`--part times --bench`, Q8_0, ReleaseFast, M4 Pro 48 GB, other jobs
on the machine at a load of 11–13, best of 3): labels, both heads and the
alignment take 22 and 31 ms for the two clips of 5 s, 53 ms for 10 s and
136 ms for a 35 s chunk, 2.2–3.8 % of the chunk's transcription. The labels
are 0.02 ms, the CTC head 64 ms and the boundary head 73 ms of the 136.
Reading the vocabularies is 3.6 ms, once.

**On Metal** blocks 8 and 18 are the encoder's; its command buffer also holds
a copy of block 8's rows and the whole boundary head. The CTC head does not
run there: once the group's texts are known, the CPU computes the columns of
each text's labels from the kept rows, then aligns. Against the CPU (Q8_0,
`--part times --compare`), no start or end moves:

| Recordings | Chunks | Words | Moved |
| --- | ---: | ---: | ---: |
| 65 corpus clips (en, de, fr, es, ar) | 65 | 1,272 | 0 |
| 11 of Egyptian Arabic, 5 s to 30 minutes | 99 | 7,213 | 0 |

On BF16 (a 35 s chunk) the largest difference from the CPU is 5.1e-6 of the
largest value in block 8's rows and 2.7e-5 of the largest boundary logit. The
CTC logits of every class, computed on the CPU from either's rows, are within
1.6e-5 of each other. From the authors' trace the CTC and boundary logits are
within 3.5e-6 and 1.4e-5. With words timed, every token and logit of the
transcript is the one without them.

Words of chunks decoded in groups of 2, 4 and 8 (`--batch --part times`) are
those each chunk gives alone, to the frame: 0 of 125 chunks (5,516 words; the
corpus and a 30-minute recording joined from it) differ, also in groups of 8
where every third chunk asks for no words.

**What a stream keeps until its text is known.** The encoders of a group run
before its first text is decoded, so each timed chunk needs its scores until
then. Ways to keep them, on the 30-minute recording (56 chunks, 12,158 tokens; best
of 5, ReleaseFast, M4 Pro 48 GB, load average 0.4–5.5; without words 8.35 s
and 303.0 MB):

| Kept for each stream | Chunks together | Whole | Device buffers |
| --- | ---: | ---: | ---: |
| every class's logits, 26 MB | 8 | 8.85 s | 547.6 MB |
| the same | 4 | 9.47 s | 343.3 MB |
| block 8's rows and each row's log sum, 1.4 MB | 8 | 8.88 s | 347.2 MB |

What runs is the last without the log sums, which need the whole CTC head on
the device, 64 rows at a time, and decide nothing (above): block 8's rows are
kept, and the CPU computes the columns of the text's own labels from them
once the text is decoded, under 1 ms for 103 words, the alignment included.
The next table has both.

**Cost on Metal** (`--part times --bench`, Q8_0, ReleaseFast, best of two
rounds of 5; `nuclis transcribe` ReleaseSafe, best of two rounds of 5 but
one for the log sums; load average 1.2–2.7). The audio is English: corpus
clips joined to 79 s, repeated, and cut to length. "With log sums" is the
same code with the device computing them, on the same files that day:

| | Without words | With words | | With log sums |
| --- | ---: | ---: | ---: | ---: |
| 34.98 s, one chunk | 214.4 ms | 219.1 ms | + 2.2 % | 223.8 ms, + 4.6 % |
| 10.03 s | 70.2 ms | 72.3 ms | + 3.0 % | 73.5 ms, + 4.1 % |
| 30 minutes, groups of 8 | 7,275 ms | 7,573 ms | + 4.1 % | 7,668 ms, + 7.2 % |
| longest group of 8 | 1,100 ms | 1,147 ms | | 1,161 ms |
| device buffers, one chunk | 133.8 MB | 164.5 MB | | 168.4 MB |
| device buffers, eight streams | 303.0 MB | 343.3 MB | | 347.2 MB |
| `nuclis transcribe`, 34.98 s | 226.9 ms | 239.4 ms | + 5.5 % | 245.7 ms, + 7.7 % |
| `nuclis transcribe`, 10.03 s | 78.6 ms | 86.3 ms | + 9.8 % | 88.0 ms, + 12.8 % |
| `nuclis transcribe`, 30 minutes | 7,243 ms | 7,467 ms | + 3.1 % | 7,835 ms, + 7.4 % |
| peak resident memory, 30 minutes | 520 MB | 561 MB | | 565 MB |

Each percentage is of the same program without words. The two rounds of the
34.98 s chunk gave + 2.2 and + 3.1 %, those of 30 minutes + 4.1 and + 4.0 %.
The target was at most 15 % on a 35 s chunk. The boundary head and the copy
add 4–5 ms to a full chunk's encoder, 9 with the log sums. A run of the
command line also pays once for the vocabularies (3.5 ms) and for making the
head, which a short clip shows.

**The transcript alone** costs what it did before the heads existed, measured
against the commit before in the same rounds (`nuclis transcribe`): 226.9 ms
against 227.7 for the 34.98 s chunk, 78.6 against 77.8 for 10.03 s and 7,243
against 7,310 for 30 minutes, with the same tokens and the same 303.0 MB of
device buffers. A model loads in 40–41 ms on both. The first load after a
build, when the system compiles every kernel, showed nothing of the heads'
(1.73–1.78 s against 1.77–1.80, three builds each, measured with the log
sum's kernel among them).

**Nemotron ASR.** Its segments share the code that changed
(`src/audio/transcript.zig`): 22 outputs of `nuclis transcribe` on seven
recordings (JSON with segments, `srt`, `vtt`, and one streamed) are the same
bytes before and after, the timings apart.

**Decisions.**
- **Words are timed only when asked for** (`--segments`, `srt`, `vtt`): the
  transcript alone costs what it did.
- **No made-up times.** Words of a chunk that cannot be aligned are listed,
  and their text spans the chunk.
- **Case folding is full Unicode folding from the UCD**, not a lowercase
  table: "ß" must become "ss" and "ς" "σ" to give the authors' labels.
- **On Metal the boundary head reads the encoder's own rows**, recorded right
  after block 18 in its command buffer, with no second submission. It is
  built by the first chunk that is timed.
- **The CTC head stays on the CPU**: a text needs a few dozen of its 14,965
  columns, and only after decoding.
- **A stream keeps block 8's rows, not every class's logits**: less than
  a fifth of the added memory at the same speed, and groups stay at 8.
- **The aligner needs no samples and no mel frames of its own.** A
  recording's samples are not held, so the boundary head reads the chunk's
  mel frames while they are there for the encoder: on Metal from the plan's
  buffer, in the same command buffer; on the CPU from a copy `Timing` takes
  of the front end's slot.
- **Words come with the group that decodes them**: `Recording.next` and
  `decodeBatch` time them before they return, for the chunks that bring an
  arena, so no caller can read a stream's scores after the next chunk has
  overwritten them.
- **The alignment stays on the CPU**: it is serial, and small beside the
  heads.
- **A subtitle cue lasts at least 10 ms.** A last word cut at the chunk's end
  can be empty, and WebVTT refuses a cue that ends where it starts; its cue
  starts one frame earlier. The JSON keeps the word's own times.

## The server's file route (2026-12-15)

`POST /v1/audio/transcriptions` on the Q8_0 file, `nuclis serve --backend
cpu`, ReleaseSafe, M4 Pro 48 GB, on commit `e45e6e2` with the route's
change, which then ran one chunk a step and gave no times. Other jobs shared
the machine at a load average of 5–17, so the times are upper bounds and not
the model's speed.

`transcription-check.py route --backend cpu`: 65 of 65 corpus clips
(550.7 s of audio, every language but Russian) give the text of `nuclis
transcribe`, byte for byte. `transcription-check.py long --backend cpu`, the
LibriSpeech clips with pauses, streamed under `en`:

| | 5 minutes | 30 minutes |
| --- | ---: | ---: |
| audio | 305.0 s | 1,802.3 s |
| wall time | 41.3 s | 261.4 s |
| deltas, one per chunk with text | 10 | 57 |
| first delta | 4.8 s | 4.8 s |
| deltas joined = `done` = `nuclis transcribe` | yes | yes |
| errors over words | 17 / 640, 2.66 % | 75 / 3,631, 2.07 % |
| upload | 9.3 MiB | 55.0 MiB |
| server's peak RSS | 712 MiB | 759 MiB |

The peak grows by 46.2 MiB for 45.7 MiB more upload, so nothing else keeps
the recording: a second copy would add as much again, and the gate allows
16 MiB. The peak includes the mapped weights (503 MiB). A chunk took 4.6 s
on average in the longer one. The pinned Japanese clip repeated to 96.2 s
gives 3 deltas under `ja` and under `auto`, the first at 4.2 s of 11.2 and
11.6 s, the text equal to the command's.

Ctrl-C eight seconds into the 30-minute file, to the server's exit (10 s of
it the drain): Cohere Transcribe 14.3 s, 13.0 s streamed; Nemotron ASR
10.7 s, 10.4 s streamed. A 25-hour
recording of silence, 19.6 MB of FLAC, is refused from its header in 9 ms.

**Decisions.**

- **A step takes the chunks that are ready**, one to eight (`Recording.ready`),
  not always eight: the first text comes after one chunk, and the worker
  waits for at most one chunk of the file to decode.
- **Beside a chat generation** Metal runs one chunk between two of its steps,
  within the quarter of the time Nemotron's pieces have. **While anything
  else is queued** the same holds for both models' files: streamed speech
  queues itself after each chunk of 320 ms of audio, and behind a group of
  eight each time it would fall behind playback. On the CPU, where a
  chunk takes seconds, a file waits for the generation to end.
- **The device buffers of a whole group, with what the word times keep for
  each of its streams, are made when the server opens the model**, not as
  files need them: the memory budget counts a model once.
- **A stream's segments come at its end**, one function for the command and
  the route: under `auto` the whole text decides how chunks join. They are
  made only when `timestamp_granularities` asks.
- **The field is `transcript_style`**, the GGUF's own name
  (`stt.cohere_v2.prompt.transcript_styles`), with its values `verbatim` and
  `clean`.
- **A streamed response's request-log fields no longer need the stdout
  line**: under `--quiet` every streaming route (chat, speech,
  transcription) lost them. The gates read `largest_group` there.
- **24 hours at most**, since the upload's size does not bound its length.

### The route on Metal (2026-12-15)

One `nuclis serve` with Qwen3-TTS 1.7B, Gemma 4 E4B and the transcription
model open, ReleaseSafe, M4 Pro 48 GB, nothing else on the GPU. The file is
10 minutes of Egyptian Arabic, a private MP3. Speech is 18.56 s of audio
streamed as PCM, the chat reply 298 streamed deltas; each was asked
1.5 s into the file, and the file outlasted both. One run each.

| | alone | beside Cohere Transcribe | beside Nemotron ASR |
| --- | ---: | ---: | ---: |
| speech, first audio | 0.13 s | 0.31 s | 0.16 s |
| speech, whole | 7.95 s | 10.35 s | 9.79 s |
| seconds a player would have waited | 0 | 0 | 0 |
| chat, deltas a second | 73.0 | 58.2 | 55.9 |
| chat, longest gap | 0.13 s | 0.26 s | 0.12 s |

| The file | Cohere Transcribe | Nemotron ASR |
| --- | ---: | ---: |
| alone | 5.8 s | 14.8 s |
| beside speech | 12.5 s | 22.7 s |
| beside the chat | 8.2 s | 18.9 s |
| alone, `verbose_json` with word times | 5.9 s | 14.8 s |

`/v1/health` counts 871,066,820 B for Cohere Transcribe when it opens and
the same after the timed file. A client that closed its connection 1.5 s into
the file left the next request served in 0.69 s; Ctrl-C at the same
point let the file finish and ended the server in 4.3 s.

The gates on Metal: `cohere-transcribe-file-route` 65 of 65 clips byte for
byte the command's; `cohere-transcribe-long`, the recordings of the CPU's
table:

| | 5 minutes | 30 minutes |
| --- | ---: | ---: |
| wall time | 1.3 s (244 times real time) | 6.8 s (264 times) |
| first delta | 0.2 s | 0.3 s |
| most chunks together | 8 | 8 |
| errors over words | 17 / 640, 2.66 % | 75 / 3,631, 2.07 % |
| server's peak RSS (372 MiB idle) | 399 MiB | 445 MiB |

## The gates on Q8_0 alone (2026-12-15)

The catalogue ships the Q8_0 file, and no gate reads the BF16 file any more.
Five did. Three are gone, their Q8_0 twins (`…-q8_0-…`) now under the plain
names; the two of the word times moved to Q8_0.

| Gate | What it held on BF16 | What holds Q8_0 |
| --- | --- | --- |
| `cohere-transcribe-encoder-cpu` | mel bank, window and features; the encoder's stages within 2e-5 of the trace | the first three at the same bounds; the stages within 5e-2 |
| `cohere-transcribe-trace-cpu` | every token and text; the logits within 5e-6 | the same tokens and texts; the logits within 2e-2, and within 2e-5 of the file's own CPU run |
| `cohere-transcribe-trace-metal` | the same on Metal, and every stage against the CPU's | the same, at Q8_0's bounds; the CPU's at the same 2e-4 |
| `cohere-transcribe-times-cpu` | labels; the two heads' logits within 2e-5; starts and ends within one frame | the same labels; the logits within 5e-2, and tightly of the file's own CPU run; starts and ends exactly |
| `cohere-transcribe-times-metal` | the same on Metal, and the heads against the CPU's | the same, at Q8_0's bounds; the CPU's at the same 2e-4 |

**The file's own run.** `tests/fixtures/cohere-transcribe/q8_0.json` (64 kB,
`zig build test-cohere-transcribe -- <Q8_0> --pin`) holds, from the pinned
features of the three clips, the five largest logits of every decoder step
and of every CTC row, and every boundary logit, rounded to 1e-4; and the
start and end of every word timed at a word boundary. First runs, the largest
difference and the relative RMS (of a step, of a row, of a clip):

| | CPU | Metal | Bound |
| --- | ---: | ---: | ---: |
| decoder, against the pinned run | 3.4e-6, 3.2e-6 | 3.4e-6, 3.2e-6 | 2e-5, 2e-5 |
| CTC head, the same | 9.4e-8, 1.3e-7 | 1.5e-5, 9.7e-6 | 7.5e-5, 5e-5 |
| boundary head, the same | 2.5e-6, 2.5e-6 | 1.7e-5, 7.6e-6 | 8.5e-5, 4e-5 |
| decoder, against the trace | 4.1e-3, 2.4e-3 | 4.1e-3, 2.4e-3 | 2e-2, 2e-2 |
| CTC head, the same | 9.4e-3, 4.3e-3 | 9.4e-3, 4.3e-3 | 5e-2, 2.5e-2 |
| boundary head, the same | 9.7e-3, 5.0e-3 | 9.7e-3, 5.0e-3 | 5e-2, 2.5e-2 |
| starts and ends moved, four clips and two given texts | 0 | 0 | 0 |

The CPU's differences from its own run are the rounding. The 100 short words
that keep the CTC head's times are not pinned: rounding alone moves them
([Word times](#word-times-2026-12-15)).

**What it catches.** Copies of the file with the last 8 input columns of one
matrix zeroed, on the CPU; the largest difference, and what failed:

| Matrix | Against the trace | Against the pinned run |
| --- | --- | --- |
| decoder layer 2, cross-attention values | logits 8.6e-3, passes; every token and text right | 1.0e-2, fails |
| encoder block 12, second FFN's output | stages 1.4e-2, logits 4.4e-3, pass; every token and text right | decoder 1.8e-3, boundary head 2.4e-3, both fail |
| CTC head | 7.4e-2 on the Japanese clip, fails; 3.8e-2 and 2.5e-2 on the others, pass | 2.1e-1, fails on all three |

The last two also move Japanese words, by up to 8 and 16 frames. On Metal the
same gates fail on the same files.

**What no gate holds any more** is the encoder, the decoder and the two heads
against the authors' numbers at F32 precision, which only the checkpoint's
own values allow.
