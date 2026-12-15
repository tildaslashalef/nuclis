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
