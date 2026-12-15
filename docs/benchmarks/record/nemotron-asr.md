<!-- kind: record -->
# Nemotron 3.5 ASR: the record

The dated record behind [the Nemotron ASR card](../../models/nemotron-asr.md): the format as read from the checkpoint and the transformers definition, the bring-up, the traces, and the measurements, each true on its date.

Everything here was read on 2026-10-27 from these sources: the pinned
repository's `config.json`, `generation_config.json`,
`processor_config.json`, `tokenizer_config.json`, `tokenizer.json` and
card; the `model.safetensors` header, read over HTTP (the file was not yet
pulled); `model_config.yaml` inside the `.nemo` archive (NeMo's own
configuration); and Hugging Face transformers at `c0d024fb`, unpacked
under `.reference/transformers-c0d024f/` (`nemotron3_5_asr/`,
`nemotron_asr_streaming/`, `parakeet/`, and `cache_utils.py`,
`masking_utils.py` from the same commit). The transformers code is the
definition, read and never copied. Where a fact comes from it rather than
from a file, the sentence names the class or function.

## Artifacts (2026-10-27)

| Repository | Commit | File | Size (B) | SHA-256 |
| --- | --- | --- | ---: | --- |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | `ea30d66debe3740a08b573244286791d423d6b3e` | `model.safetensors` | 2,552,062,944 | `9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174` |
| | | `config.json` | 1,376 | `62d186fd91f518e00e7867500f1f5819225e8ee95ea3e21b546514bf2048e845` |
| | | `generation_config.json` | 193 | `993e5d4cb74a6fe9d6e7084a76b3313c1446740679be4676570c23b664fdc07e` |
| | | `processor_config.json` | 2,519 | `ec47870f1091ea4f25539208387b45b902c92d0e3f997a30061ef88f73437ab0` |
| | | `tokenizer.json` | 752,051 | `3f3d481deb073b64c2082e8c7860d487a3a62774bf4e9e4faac83007e181f246` |
| | | `tokenizer_config.json` | 881 | `5c641c5b3f50702a60082690d27c1ce7fcb5a92c4a624793bcae0f21eda3d6e0` |

The Hub lists `model.safetensors` with the LFS object id
`9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174`, which
the pull reproduced (2026-10-27). The rows are in
[catalogue.md § Pinned commits and digests](catalogue.md#pinned-commits-and-digests-2026-09-11),
and the index entry is `nemotron-asr-0.6b`.

Not used: the `.nemo` (2,368,284,501 B, NeMo's gzipped tar of the
tokenizer, `model_config.yaml` and weights) and the `.q8_0.gguf`
(742,090,464 B, for NVIDIA's NeMo-Speech.cpp). License: OpenMDW-1.1 (the
card's `license_name` and *License/Terms of Use*).

## Configuration (2026-10-27)

From `config.json` (`Nemotron3_5AsrForRNNT`, `model_type`
`nemotron3_5_asr`) and its `encoder_config` (`nemotron_asr_streaming_encoder`):

| Key | Value |
| --- | --- |
| `encoder_config.hidden_size` / `intermediate_size` | 1024 / 4096 |
| `num_hidden_layers` / `num_attention_heads` / `num_key_value_heads` | 24 / 8 / 8 (head width 128) |
| `hidden_act` | `silu` (feed-forward and convolution module) |
| `attention_bias` / `convolution_bias` | false / false |
| `conv_kernel_size` | 9 |
| `subsampling_factor` / `subsampling_conv_channels` / kernel / stride | 8 / 256 / 3 / 2 |
| `num_mel_bins` | 128 |
| `scale_input` | false |
| `max_position_embeddings` | 5000 |
| `sliding_window` | 57 = left context 56 + 1 |
| `supported_num_lookahead_tokens` / `default_num_lookahead_tokens` | [3, 0, 6, 13] / 3 |
| `decoder_hidden_size` / `num_decoder_layers` | 640 / 2 |
| `hidden_act` (joint) | `relu` |
| `vocab_size` / `blank_token_id` / `pad_token_id` | 13088 / 13087 / 0 |
| `max_symbols_per_step` | 10 |
| `num_prompts` / `prompt_intermediate_size` / `default_prompt_id` | 128 / 2048 / 101 (`auto`) |
| `dtype` | `float32` |

`generation_config.json`: `decoder_start_token_id` 13087 (the blank).
`processor_config.json`: the feature extractor
(`NemotronAsrStreamingFeatureExtractor`: `feature_size` 128, `sampling_rate`
16000, `n_fft` 512, `win_length` 400, `hop_length` 160, `preemphasis` 0.97,
`padding_value` 0.0), the same lookahead set, and `prompt_dictionary`: 121
locale strings onto 84 prompt ids up to 104 (`en-US` and `en` 0, `de-DE` 9,
`auto` 101, …).

NeMo's `model_config.yaml` agrees and says more: `att_context_size`
[[56, 3], [56, 0], [56, 6], [56, 13]], `att_context_style`
`chunked_limited`, `self_attention_model` `rel_pos`, `untie_biases` true,
`xscaling` false, `conv_norm_type` `layer_norm`, `conv_context_size`
`causal`, `subsampling` `dw_striding`, `causal_downsampling` true,
`use_bias` false; preprocessor `normalize: NA`, `window: hann`, `log: true`,
`dither: 1.0e-05`, `pad_to: 0`; decoder `blank_as_pad: true`; decoding
`greedy_batch` with `max_symbols: 10`.

## Tensors (655) (2026-10-27)

The header is 74,584 B; the data 2,551,988,352 B; every tensor is F32,
637,997,088 parameters. Shapes are PyTorch's, `[out, in, …]`.

| Tensor | Shape |
| --- | --- |
| `encoder.subsampling.conv_in.weight` / `.bias` | [256, 1, 3, 3] / [256] |
| `encoder.subsampling.layers.{0,1}.depthwise_conv.weight` / `.bias` | [256, 1, 3, 3] / [256] |
| `encoder.subsampling.layers.{0,1}.pointwise_conv.weight` / `.bias` | [256, 256, 1, 1] / [256] |
| `encoder.subsampling.linear.weight` / `.bias` | [1024, 4352] / [1024] |
| `prompt_projector.linear_1.weight` / `.bias` | [2048, 1152] / [2048] |
| `prompt_projector.linear_2.weight` / `.bias` | [1024, 2048] / [1024] |
| `encoder_projector.weight` / `.bias` | [640, 1024] / [640] |
| `decoder.embedding.weight` | [13088, 640] |
| `decoder.lstm.weight_ih_l{0,1}` / `weight_hh_l{0,1}` | [2560, 640] / [2560, 640] |
| `decoder.lstm.bias_ih_l{0,1}` / `bias_hh_l{0,1}` | [2560] / [2560] |
| `decoder.decoder_projector.weight` / `.bias` | [640, 640] / [640] |
| `joint.head.weight` / `.bias` | [13088, 640] / [13088] |

Per block `encoder.layers.N.` (N = 0…23, 26 tensors, 31 + 24 × 26 = 655):

| Tensor | Shape |
| --- | --- |
| `norm_feed_forward1`, `norm_self_att`, `norm_conv`, `norm_feed_forward2`, `norm_out` (`.weight`, `.bias`) | [1024] each |
| `feed_forward{1,2}.linear1.weight` / `linear2.weight` | [4096, 1024] / [1024, 4096] |
| `self_attn.{q,k,v,o}_proj.weight` | [1024, 1024] |
| `self_attn.relative_k_proj.weight` | [1024, 1024] |
| `self_attn.bias_u`, `self_attn.bias_v` | [8, 128] |
| `conv.pointwise_conv1.weight` | [2048, 1024, 1] |
| `conv.depthwise_conv.weight` | [1024, 1, 9] |
| `conv.norm.weight`, `conv.norm.bias` | [1024] |
| `conv.pointwise_conv2.weight` | [1024, 1024, 1] |

No block matrix has a bias. `conv.norm` is a LayerNorm: NeMo stores it as
`conv.batch_norm` whatever its type, and the converter renames it (the
mapping comment in `convert_nemotron_asr_streaming_to_hf.py`); there is no
running mean or variance, so nothing to fold. The four LSTM matrices stack
the gates PyTorch's way, rows `[i | f | g | o]`, 640 each. The prompt
matrix's 1152 columns are the encoder row (0…1023) then the one-hot
(1024…1151), in `torch.cat([hidden_states, one_hot])` order.

**Values read from the file.** `decoder.embedding.weight` row 13087 (the
blank) is all zeros (`blank_as_pad`: the blank is the padding index); row
13086 is not (max |x| 2.57). The positional table is not stored: it is
computed (below).

## The front end (2026-10-27)

`NemotronAsrStreamingFeatureExtractor._torch_extract_fbank_features` and
`__call__`, on a clip `x` of L samples at 16 kHz:

1. **Pre-emphasis** over the clip: `y[0] = x[0]`, `y[n] = x[n] − 0.97 · x[n−1]`.
2. **Centering**: pad `y` with 256 zeros on each side (`torch.stft`,
   `center=True`, `pad_mode="constant"`).
3. **Frame k** is samples `160k − 256 … 160k + 255` of `y` (zero outside
   `[0, L)`), times a **symmetric** Hann window of 400
   (`torch.hann_window(400, periodic=False)`, `w[n] = ½ − ½ cos(2πn/399)`),
   zero-padded to 512 with 56 zeros each side. So only samples
   `160k − 200 … 160k + 199` count, and the end ones get weight 0.
4. **Power** of the 512-point real FFT: 257 bins `|X|²`.
5. **Mel**: `librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0,
   fmax=8000, norm="slaney")`, cast to F32. That is the **Slaney** scale
   (librosa's default `htk=False`): `mel(f) = 3f/200` below 1000 Hz and
   `15 + 27 ln(f/1000)/ln 6.4` above. 130 edges `f_0 … f_129` are equally
   spaced in mel over 0–8000 Hz. Filter m is the triangle `f_m → f_{m+1} →
   f_{m+2}` at bin frequencies `31.25 b`, times the **Slaney area norm**
   `2/(f_{m+2} − f_m)`.
6. `log(mel + 2⁻²⁴)` (`LOG_ZERO_GUARD_VALUE`). No per-feature
   normalization, no dither.
7. **Frames kept**: STFT gives `⌊L/160⌋ + 1` frames. The mask keeps
   `⌊L/160⌋`, and the last frame is multiplied by the mask, so it becomes
   **0**, not `log 2⁻²⁴`.

The HF converter drops NeMo's `normalize` (`NA`), `dither` (1e-5 in
NeMo's config), `window`, `log` and `pad_to`. The feature extractor
implements none of them beyond what is listed above, and nuclis follows it.

Against Gemma's front end, which `inference/src/audio/mel.zig` implements
today ([audio.md § The front end](../../engine/audio.md#the-front-end)):

| | Gemma 4 (`mel.zig`) | Nemotron |
| --- | --- | --- |
| Pre-emphasis | none | 0.97, first sample kept |
| Padding | 160 zeros on the left | 256 zeros on each side |
| Frame | 320 samples at `160 i − 160` | 512 at `160k − 256`, 400 of them windowed |
| Window | periodic Hann 320 | symmetric Hann 400, centered in 512 |
| Spectrum | magnitude | power |
| FFT, hop, filters, range | 512, 160, 128, 0–8000 Hz | same |
| Mel scale and norm | HTK, unnormalized | Slaney scale, Slaney area norm |
| Log | `log(m + 1e-3)` | `log(m + 2⁻²⁴)` |
| Frame count | `⌈(L − 160)/160⌉` | `⌊L/160⌋` (+ one zeroed frame) |
| Normalization, dither | none | none |

**Streaming features.** A mel frame depends only on its own samples, so
frame k is final once sample `160k + 199` exists and the previous sample
(for pre-emphasis) is known. The HF processor cuts audio differently but
reproduces the same frames. The first chunk is `center=True` over
`(n − 1)·160 + 200` samples. Each later chunk is `center=False` over
`n·160 + 400` samples starting at `160m − 256` (`num_samples_*_audio_chunk`,
the card's streaming example). A chunk's unfiltered first sample sits
under the window's zero padding. At the end, `is_last_audio_chunk` pads
`n_fft/2 − hop` = 96 zeros so that the last whole-clip frame is kept.

## The encoder (2026-10-27)

Notation: N mel frames, rows `x_t` of width 1024, `LN` a LayerNorm with
weight and bias and ε 1e-5 (the `nn.LayerNorm` default), `silu(z) =
z·σ(z)`.

**Subsampling** (`NemotronAsrStreamingEncoderSubsamplingConv2D`, NeMo
`dw_striding` with causal downsampling). The mel frames form a one-channel
image, time × 128. Every 3×3 convolution has stride 2 on both axes and is
**causal on both axes**. The time axis gets 2 zero rows before and 1
after (`time_pad`). The frequency axis gets 2 zero columns before and 1
after (`freq_pad`). So output `(t, f)` reads padded rows `2t … 2t+2`,
which are input rows `2t − 2 … 2t`, and likewise for columns.

1. `conv_in` (1 → 256, bias), then ReLU: 128 → 65 frequency columns.
2. Twice: `depthwise_conv` (3×3 per channel, bias), then `pointwise_conv`
   (1×1, 256 → 256, bias), then ReLU. There is no activation between the
   two. Frequency 65 → 33 → 17.
3. Flatten row t **channel-major**, `c · 17 + f` (4352 = 256 × 17, the
   `subsampling_out_hidden_size` property). Then `linear`
   (4352 → 1024, bias). Gemma's flatten is frequency-major.

Rows: `T = f(f(f(N)))` with `f(n) = ⌊n/2⌋ + 1`
(`_get_subsampling_output_length`). One row is 80 ms, and row t depends
on mel frames `≤ 8t` only. `scale_input` is false, so there is no √1024.

**Each of the 24 blocks** (`NemotronAsrStreamingEncoderBlock`):

```
x += ½ · W2₁ silu(W1₁ LN_ff1(x))                 # feed_forward1
x += W_o · MHSA(LN_att(x))                        # self_attn
x += Conv(LN_conv(x))                             # conv
x += ½ · W2₂ silu(W1₂ LN_ff2(x))                 # feed_forward2
x  = LN_out(x)
```

The encoder output is block 23's `LN_out`; there is no further norm.

**Attention**: Transformer-XL relative attention with untied per-layer
biases (`NemotronAsrStreamingEncoderAttention`; NeMo `rel_pos`,
`pos_bias_u/v`, `linear_pos`). Per head h (8 heads of 128):
`q_i, k_j, v_j` from `q/k/v_proj` (no bias). With `u = bias_u[h]`,
`v' = bias_v[h]`, and `p_d` = `relative_k_proj · pe(d)` split per head:

```
s_ij = ((q_i + u)·k_j + (q_i + v')·p_{i−j}) / √128     for visible j, else −∞
out_i = Σ_j softmax_j(s_ij) v_j ;  then o_proj
```

The relative distance is `i − j` in absolute frames: positive for keys in
the past. This is what `_rel_shift` does: with C cached keys and a
positional table spanning `L − 1 … −(L − 1)` over `L = C + q` keys, the
shifted entry `(i, j)` is distance `C + i − j`. Softmax runs in F32.
Visibility is the chunk mask under
[Cache-aware streaming](#cache-aware-streaming-2026-10-27). Every visible distance
lies in `[−r, 56 + r]`, so only 83 positional rows (r = 13) are ever
read. Like Gemma's relative keys, `p_d` is constant per layer.

**Positional table** (`NemotronAsrStreamingEncoderRelPositionalEncoding`):
`pe(d)[2m] = sin(d · ω_m)`, `pe(d)[2m+1] = cos(d · ω_m)`, `ω_m =
10000^(−2m/1024)`, m = 0…511. Sine and cosine are **interleaved**, where
Gemma's are halves. It is computed in F32 from a float position. HF
refuses more than `max_position_embeddings` = 5000 positions per forward,
so whole-clip input is limited to 400 s. A stream never comes near it.

**Convolution module** (`NemotronAsrStreamingEncoderConvolutionModule`),
on `z = LN_conv(x)`:

```
a | b = pointwise_conv1 · z          # 2048 → two halves of 1024
g     = a ⊙ σ(b)                     # GLU: first half gated by the second
y_t   = Σ_{k=0..8} w[c,k] · g_{t−8+k} # depthwise, causal, left pad 8, no bias
out   = pointwise_conv2 · silu(LN(y)) # conv.norm, then SiLU
```

**Language prompt** (`Nemotron3_5AsrForRNNT.get_audio_features`,
`Nemotron3_5AsrPromptProjector`). The prompt enters **after** the encoder,
per row. It is concatenated, not added, and it replaces the row rather
than joining a residual:

```
h'_t = linear_2 · relu(linear_1 · [h_t ; onehot₁₂₈(p)] + b₁) + b₂     # 1152 → 2048 → 1024
e_t  = encoder_projector · h'_t + b                                   # 1024 → 640
```

Since the prompt is one-hot, `linear_1`'s column `1024 + p` is a
per-language bias. The prompt touches no encoder state, so a stream can
change language between chunks without re-encoding. With no prompt given,
the model uses `default_prompt_id` 101 (`auto`).

## Cache-aware streaming (2026-10-27)

**The mask is chunked, not sliding** (`chunked_limited_mask_function`,
NeMo `att_context_style: chunked_limited`). Lookahead r gives chunks of
`r + 1` rows aligned at row 0, and `56/(r + 1)` left chunks
(`_resolve_attn_context`: left = `sliding_window − 1` = 56). Query i sees
key j when `0 ≤ ⌊i/(r+1)⌋ − ⌊j/(r+1)⌋ ≤ 56/(r+1)`: its own whole chunk
plus exactly 56 rows before it, `57 + r` keys in all. The whole-clip pass
uses the **same** mask: the processor sends `num_lookahead_tokens`
(default 3) to every forward. This checkpoint has no full-context mode.

| r | Rows per chunk | Left chunks | First chunk: mel / samples | Later chunks: mel / samples read / new audio | Latency (`(r+1)·80 ms`) |
| ---: | ---: | ---: | --- | --- | ---: |
| 0 | 1 | 56 | 1 / 200 | 8 / 1,680 / 1,280 | 80 ms |
| 3 | 4 | 14 | 25 / 4,040 | 32 / 5,520 / 5,120 | 320 ms |
| 6 | 7 | 8 | 49 / 7,880 | 56 / 9,360 / 8,960 | 560 ms |
| 13 | 14 | 4 | 105 / 16,840 | 112 / 18,320 / 17,920 | 1120 ms |

Mel counts come from `_required_stream_chunk_frames`: `1 + 8r` first,
`8(r + 1)` after. Sample counts are the processor's. Each chunk yields
exactly `r + 1` rows. The card's NeMo command also lists r = 1, and so
does the transformers processor's fallback `DEFAULT_NUM_LOOKAHEAD_TOKENS`.
This checkpoint's `att_context_size` does not, so nuclis accepts only
{0, 3, 6, 13}.

**State carried between chunks**, per stream (set up by
`NemotronAsrStreamingEncoder.forward` with `use_cache=True`):

- **Attention**: per layer, the keys and values (`k_proj`/`v_proj`
  outputs, before `bias_u`) of the last **56** rows
  (`DynamicSlidingWindowLayer` with `sliding_window` 57 keeps `−56:`
  after each update). The chunk attends to cache + itself, and the mask
  then admits all of them. The positional table spans `C + q` keys with
  `C = min(rows so far, 56)`. Size: 24 × 2 × 56 × 1024 F32 = 11.0 MB.
- **Depthwise convolution**: per layer, the last **8** GLU rows before
  the depthwise convolution (`NemotronAsrStreamingEncoderCausalConv1dCacheLayer`:
  `kernel − stride`; a chunk shorter than 8 keeps the older tail).
  Size: 24 × 8 × 1024 F32.
- **Subsampling**: per convolution (`conv_in`, `layers.0`, `layers.1`),
  the last **1** time row of its input (`NemotronAsrStreamingEncoderCausalConv2dCacheLayer`,
  `left_pad = kernel − stride`). That is a mel row (128 values), the stem's
  ReLU output (256 × 65), and the first layer's (256 × 33); the cached
  frequency padding is zeros.
- **Front end**: none in HF (it re-reads 400 overlapping samples per
  chunk); nuclis keeps the samples of open frames and the last sample.
- **Decoder**: LSTM `h, c` (2 × 640 each), the last `g` (640), and the
  rows decoded so far. Nothing resets between chunks. No symbol count
  crosses a chunk: a row is decoded to its blank or its tenth symbol as
  soon as it arrives, and every row of a chunk is final when the chunk is.

**The first chunk differs.** Its features are computed with
`center=True` (256 left zeros). Each subsampling convolution prepends one
extra zero row (`left_pad_init − left_pad`), giving the whole-clip pass's
two left zero rows. Its rows attend only to themselves (empty cache, as
chunk 0 in the whole clip). It is `1 + 8r` mel frames, because row t needs
mel frames `≤ 8t` and the first chunk ends at row r.

**Chunked equals whole-clip** at the same r, in exact arithmetic, when N =
`1 + 8r + 8(r+1)m`. In that case every convolution layer's input count is
odd, so the whole-clip pass never reads its right pad row. Every key is
valid. The cache holds exactly the rows the mask admits. Positions are
relative. The stream's rows are then the whole-clip rows, `(m + 1)(r + 1)`
of them. Frames are the same as long as the stream's mel frames are the
whole clip's, including the 256-zero tail at the end (step 3 above). For
any other N, the whole-clip pass ends with a short chunk. That chunk
attends only to its valid rows and reads one zero row of right padding
per convolution. HF's streaming refuses a short chunk ("pad the final
chunk"), and the card's example drops the tail.

## RNN-T decoding (2026-10-27)

**Prediction network** (`Nemotron3_5AsrRNNTDecoder`): `x = embedding[k]`
(row 13087, the blank, is zero), two `nn.LSTM` layers of 640, then
`decoder_projector` (640 → 640, bias). Per layer, with `z = W_ih x + b_ih
+ W_hh h + b_hh` split `[i | f | g | o]`: `c' = σ(f)c + σ(i)tanh(g)`,
`h' = σ(o) tanh(c')`. Layer 2's input is layer 1's `h'`. The start state
is zeros, and the first input is the blank (`decoder_start_token_id`
13087), so the first output is the LSTM of a zero vector from a zero
state; the state that step leaves (not zeros) is the one the first token
runs from.

**Joint** (`Nemotron3_5AsrRNNTJointNetwork`): `logits = head · relu(e_t +
g) + b_head`, 13,088 wide, where index 13087 is the blank. Greedy decoding
needs only the argmax, so no softmax is required.

**Greedy loop** (`ParakeetRNNTGenerationMixin._update_model_kwargs_for_generation`,
mirroring NeMo `greedy_batch`, `max_symbols: 10`):

```
t = 0; n = 0; g, state = pred(blank)          # zero input, zero state
while t < T:
    k = argmax joint(e_t, g)
    if k == 13087: t += 1; n = 0              # blank: next row, prediction state kept
    else:
        emit (k, t); g, state = pred(k, state); n += 1
        if n == 10: t += 1; n = 0             # the 10th symbol on one row forces an advance
```

nuclis adds one rule: a word emitted again on the row that just
emitted it advances too ([Decisions and open items](#decisions-and-open-items-2026-10-27)).

On a blank the prediction network is not run (the decoder's
"all-blank fast path" returns the cached `g`). In streaming, the loop
pulls the next chunk when `t` reaches the rows encoded so far, so the
emitted tokens are the whole-clip ones whenever the rows are.

**Language.** The prompt id comes from `prompt_dictionary` (processor
`language`, NeMo `target_lang`), and the same id is applied to every
chunk. With `auto` (101), the card says the model emits a language tag
token (`<en-US>` …) after the transcript's terminal punctuation. It is
stripped by id: the 39 tag ids (below). The card's pipeline note says the
default prompt is index 0 (`en-US`), but the code's default is 101
(`config.json` and the warning in `get_audio_features`).

**Timestamps** (`Nemotron3_5AsrProcessor.decode` with `durations`, after
NeMo's `compute_rnnt_timestamps`): a token emitted at row t starts at
`t · 0.08 s` and ends at `(t + 1) · 0.08 s` (`hop/16000 · 8`).
Punctuation keeps its own frame.

## Tokenizer (2026-10-27)

`tokenizer.json` is a `tokenizers` **BPE** model: 13,087 pieces (ids
0…13086), 3,621 merges, `byte_fallback` true with no `<0xNN>` pieces,
`fuse_unk`. Its normalizer is `Precompiled` (NeMo's SentencePiece
`nmt_nfkc`), and its pre-tokenizer and decoder are `Metaspace` (`▁`,
`prepend_scheme: always`). There are 9,296 single-character pieces and
2,300 starting with `▁`; id 0 is `<unk>`, 1 `<bg-BG>`, 2 `▁`. HF converted
it (`ParakeetConverter`) from the `.nemo`'s SentencePiece model
`universal_merged_tokenizer_latest_40` (NeMo `type: bpe`, 13,087 pieces),
whose embedded trainer spec (UNIGRAM, vocabulary 256) is one merged
source's (`bg`), not the whole's. Transcription only maps ids to pieces,
so the encoding algorithm does not matter here.

Added tokens: `<pad>` 13087 and `<blank>` 13088 were appended by the
converter, and `<unk>` and 39 language tags (`<ar-AR>` … `<zh-CN>`,
ordinary pieces in NeMo, e.g. `<en-US>` 2947, `<de-DE>` 518) are marked
special. **The model's blank, 13087, is the tokenizer's `<pad>`**:
`ParakeetTokenizer._decode` drops it as padding. The tokenizer's
`<blank>` (13088, the processor's `blank_token_id`) lies outside the
joint's output and is never produced.

**Detokenization** (the `Metaspace` decoder): concatenate the pieces of
the non-special ids, replace `▁` with a space, and drop the leading
space. With `skip_special_tokens` the language tags and `<unk>` go too.
A tag has no `▁`, so if it is kept it attaches to the preceding
punctuation. Scripts without spaces (Chinese, Japanese, Thai) simply
concatenate.

## Front end and encoder against the trace (2026-10-27)

**The implementation.** `inference/src/audio/mel.zig` computes the front
end as `Spec.nemotron` ([audio.md § The front end](../../engine/audio.md#the-front-end)),
in F64 with the products and pre-emphasis in F32, as for Gemma.
`inference/src/audio/nemotron_encoder.zig` is the CPU reference: `bind`
views the checkpoint's F32 tensors in place, `Encoder` holds the relative
keys of distances −13 … 69 per block, and `Stream` is the only path. A
whole clip is one stream fed at once and finished, so the chunked mask,
the caches, and the end of stream are one implementation. A stream keeps
the samples of open frames and the one before them, one input row per
subsampling convolution, each block's last 56 keys and values and last 8
GLU rows, and the subsampled rows of an unfinished chunk. Rows leave in
whole chunks of `r + 1`, and `finish` flushes as the whole-clip pass ends.
With synthetic weights, the unit tests show the authors' chunks
(`1 + 8r`, then `8(r + 1)` frames, at r = 0 and 3), pieces of 7 frames,
and samples in 80 ms pieces giving the whole clip's rows **bit for bit**.

**The trace.** `scripts/speech-traces/nemotron_trace.py` (retired; at
tag `v0.11.0`) ran the authors'
`Nemotron3_5AsrForRNNT` (transformers `c0d024fb`, torch 2.14.1, librosa
1.0.0, CPU, F32) on two clips of the speech corpus, each cut to 80,880
samples (505 mel frames, 64 rows): a LibriSpeech test-clean utterance
under the prompt `auto` (101), and a FLEURS German one under `de-DE` (9).
At N = 25 + 32m frames both lookaheads end on a whole chunk. It pinned the
features, the subsampling's rows, and the rows after blocks 0, 11, 23 and
the prompt block at r = 0 and 3, from the whole clip and from the authors'
streaming path (the processor's chunk features, the encoder's caches).
Rows 0–7 and 56–63 are pinned. Rows 57–63 at r = 0, and 60–63 at r = 3,
are the first that no longer see row 0. The files, 2.8 MB, are in `tests/fixtures/nemotron-asr/` with
their digests in `index.json`.

The authors' stream gives their whole clip's features exactly. Their rows
differ only by F32 rounding: at most 1.6e-3 in the subsampling (values up
to 1.2e3), 1.8e-4 after block 0, 7.7e-7 after block 23, and 3.8e-5 after
the prompt block (`index.json`, `stream_minus_whole_max_abs`).

**Against it.** The gate `nemotron-asr-encoder-cpu`
(`zig build test-nemotron-asr -- MODEL_DIR`, 9.9 s with the build cached,
M4 Pro) runs the following. Each clip's WAV goes through the front end.
The pinned features go through the whole clip and through the authors'
chunks. The samples go in 80 ms pieces, which adds the front end's own
error. Each stage gets two figures: the largest difference over the
largest reference value ("max"), and the RMS of the difference over the
reference's ("RMS"). Worst over the two clips:

| Stage | r = 0 max | r = 0 RMS | r = 3 max | r = 3 RMS |
| --- | ---: | ---: | ---: | ---: |
| features (r-independent) | 1.5e-5 | 4.5e-7 | | |
| subsampling (r-independent) | 1.5e-6 | 1.2e-6 | | |
| whole, block 0 | 5.2e-7 | 1.6e-6 | 5.0e-7 | 1.6e-6 |
| whole, block 11 | 3.6e-7 | 9.7e-7 | 3.6e-7 | 9.4e-7 |
| whole, block 23 | 9.5e-7 | 1.2e-6 | 2.8e-7 | 4.8e-7 |
| whole, prompt block | 1.9e-6 | 3.1e-6 | 1.2e-6 | 1.8e-6 |
| chunked, block 0 | 2.3e-7 | 1.4e-6 | 5.2e-7 | 1.6e-6 |
| chunked, block 23 | 5.6e-7 | 8.3e-7 | 5.9e-7 | 8.0e-7 |
| chunked, prompt block | 1.5e-6 | 2.1e-6 | 1.6e-6 | 2.7e-6 |
| samples, block 23 | 4.3e-7 | 6.6e-7 | 3.3e-7 | 6.7e-7 |
| samples, prompt block | 1.1e-6 | 1.7e-6 | 1.4e-6 | 2.4e-6 |

The features' largest difference, 2.4e-4 on values up to 16.6, is in a
near-silent bin of the LibriSpeech clip. There `log(mel + 2⁻²⁴)` magnifies
the F32 STFT's rounding: the FLEURS clip's is 1.7e-5. The encoder's
differences are F32 summation order and do not grow through the 24
blocks. The bounds sit about five times above the worst: 1e-4 max and
5e-6 RMS on the features, 1e-5 and 2e-5 on every encoder stage
(`inference/nemotron-asr-check.zig`). A whole clip of 64 rows took 0.41 to
0.45 s on the CPU reference (ReleaseFast, M4 Pro).

**The speech corpus.** `make speech-corpus` (`scripts/fixtures/speech-corpus.py`)
fetches the clips that `tests/fixtures/speech-corpus.json` pins into
`.reference/speech/`:

- 40 LibriSpeech test-clean utterances, one per speaker, the first of each
  speaker between 4 and 12 s;
- 5 FLEURS test utterances in each of German, French, Latin American
  Spanish and Russian, the first five sentences by id between 4 and 12 s.

Each clip is a member of its source archive: OpenSLR's
`test-clean.tar.gz`, or FLEURS's `test.tar.gz` per language at `70bb2e84`.
The JSON records the archive's URL and SHA-256 and the clip's own SHA-256
and transcript. The fetch streams each archive, keeps only the listed
members, stops once it has them, and refuses any clip whose digest
differs. Clips already present and correct are not fetched again.

**Found at bring-up.**

- At r = 0 the second chunk starts at sample `160 − 256 = −96`, before
  the clip. The processor's chunking then needs 96 leading zeros (the
  trace supplies them). nuclis never re-reads samples, so it has no such
  case.
- The last kept frame reads up to 40 samples past the clip when
  `L < 160⌊L/160⌋ + 40`. `finish` reads them as zeros, as the whole-clip
  STFT's padding does, so the decision under *End of stream* holds. The
  unit test with a 1.03 s clip reaches this case. The trace's clips end
  80 samples into a frame, so they do not.
- FLEURS stores its audio as 32-bit float WAV. `audio.zig`'s own RIFF
  reader took 16-bit PCM only, so those clips went through AudioToolbox,
  on macOS only; it reads float WAV too since the transducer's bring-up.
  The trace's cut clips are 16-bit. LibriSpeech's clips are FLAC, which
  only AudioToolbox reads.

## Transducer against the trace, and word error rate (2026-10-27)

**The implementation.** `inference/src/audio/nemotron_rnnt.zig` is the
transducer's CPU reference. `bind` views `encoder_projector.*`,
`decoder.*` and `joint.*` in place. `Decoder` holds the LSTM state, the
prediction `g` and the rows decoded. `push` projects a batch of encoder
rows (1024 → 640) and decodes each row in full: the joint's argmax, the
prediction network run on each emitted token, and the next row on the
blank or the tenth symbol. `reset` starts an utterance, the start blank
included. A row never waits for a later one, so rows pushed chunk by chunk
emit the whole clip's tokens. `nemotron_asr.zig` opens the directory:
`Model` holds the encoder, the transducer, the piece table
([tokenizer.md § Decode-only piece tables](../../engine/tokenizer.md#decode-only-piece-tables)),
the `prompt_dictionary` and the language tag of each special id.
`Transcriber` is one utterance from samples to tokens, text and
language. `nuclis transcribe` drives it, whole or in 80 ms pieces. Unit
tests with synthetic weights cover the gate order `[i | f | g | o]`, the
blank and the ten-symbol cap, the start state, the tag pattern, and rows
in pieces against one push.

**The trace, extended.** The same script also
pinned, for the same two cut clips at r = 0 and 3, whole and streamed: the
`encoder_projector` rows (0–7, 56–63); every step of `generate`'s greedy
decoding (the row read, and the joint's five largest logits with their
ids); the prediction network's output for the start blank; and each run's
token ids, rows and text. The regeneration reproduced every earlier array
byte for byte. The fixtures grew to 3.1 MB. The authors' own streamed
decode emits the same tokens as their whole clip. Their projector rows
differ by up to 1.6e-5.

**Against it.** The gate `nemotron-asr-trace-cpu`
(`zig build test-nemotron-asr -- MODEL_DIR --transducer`, 6.1 s with the
build cached, M4 Pro) decodes each clip twice. The first pass is the
pinned features through the encoder in one pass. The second is the
clip's samples in 80 ms pieces through a `Transcriber`. Every step's row
and argmax, and the final ids, rows and text, equal the trace's exactly
at both lookaheads in both modes: 92 and 95 steps for the LibriSpeech
clip (28 and 31 tokens), and 88 for the German one (24 tokens). The
values below are the worst over the two clips. "max" is the largest
difference over the largest reference value, "RMS" the relative RMS.
The logits run to about 1.1e3 in magnitude.

| Stage | whole r = 0 | whole r = 3 | 80 ms pieces r = 0 | 80 ms pieces r = 3 |
| --- | --- | --- | --- | --- |
| projector rows, max / RMS | 3.2e-6 / 2.4e-6 | 2.2e-6 / 1.4e-6 | 1.9e-6 / 1.3e-6 | 2.2e-6 / 1.9e-6 |
| logits at the trace's top five, max / RMS | 2.1e-6 / 1.1e-6 | 4.0e-6 / 2.0e-6 | 8.7e-7 / 3.8e-7 | 1.4e-5 / 6.8e-6 |
| margin (top 1 − top 2) vs the trace's, max abs | 1.4e-4 | 4.3e-4 | 2.4e-4 | 1.7e-3 |

The prediction network's start output is within 1.6e-7. The smallest
margins, ours and the trace's alike, are 0.060 and 0.247 (LibriSpeech,
r = 0, 3) and 0.015 and 0.011 (German). These are several times the
margins' own disagreement, so the exact argmax is not luck. The bounds
in `inference/nemotron-asr-check.zig` are 2e-5 on the projector and 1e-4
max / 5e-5 RMS on the logits. Each margin must lie within 1e-2 of the
trace's and the smallest must exceed that gap. The pinned transcripts are
those of the 5.05 s cuts: "Also a popular contrivance whereby love making may be
su" (r = 0) and "Also a popular can drivance whereby love making may be
suspende" (r = 3); "Die Romantik hatte ein starkes kulturell
deterministisches Element" (both). The whole clips through
`nuclis transcribe` (r = 3, `auto`): "Also a popular can drivance whereby
love making may be suspended but not stopped during the picnic season."
(`en-US`) and "Die Romantik hatte ein starkes kulturell
deterministisches Element, das sich aus Schriftstellern wie Goethe,
Fichte und Schlägel schöpfte." (`de-DE`).

**Speed (CPU, M4 Pro).** In the check tool (ReleaseFast), a 5.05 s clip
(64 rows) is encoded and decoded whole in 0.43–0.47 s; the transducer adds
little to the encoder's 0.41–0.45 s. Fed in 80 ms pieces it takes 1.33–1.38 s at
r = 0 (one-row chunks) and 0.73–0.75 s at r = 3. Through `nuclis
transcribe` (the ReleaseSafe build, whole clips, r = 3) the 60-clip corpus,
512.2 s of audio, transcribed in 64.5 s: 0.13× real time.

**Word error rate.** `scripts/gate/wer.py` runs the fresh binary's
`transcribe --json --backend cpu` over corpus clips. Each clip runs under
its locale, or `--auto`. Both sides are normalized the same way: NFKC,
case folded, `ё` as `е`, apostrophes dropped, other punctuation a space.
For FLEURS the reference is its normalized transcript, what the speaker
said ("dass", a repeated "sie"), not the written sentence. The script sums
edits over clips before dividing. The whole corpus at r = 3 (`nuclis`
at `1f0be96`, 67 s wall time, one process per clip):

| Language | Clips | Words | WER, locale prompt | WER, `auto` | Card, FLEURS test, LangID / auto, 320 ms |
| --- | ---: | ---: | ---: | ---: | --- |
| English (LibriSpeech test-clean) | 40 | 828 | 3.86 % | 4.11 % | 8.27 / 8.84 (FLEURS, not LibriSpeech) |
| German (FLEURS) | 5 | 96 | 14.58 % | 14.58 % | 8.83 / 8.87 |
| French (FLEURS) | 5 | 97 | 15.46 % | 15.46 % | 9.79 / 9.84 |
| Spanish, Latin American (FLEURS) | 5 | 95 | 5.26 % | 5.26 % | 4.39 / 4.48 |
| Russian (FLEURS) | 5 | 95 | 8.42 % | 7.37 % | 9.87 / 11.01 |
| all | 60 | 1211 | 6.11 % | 6.19 % | |

The card's figures are on the whole FLEURS test sets, with its own
normalization. Ours are five sentences per language under ours, so they
are a different test set and not a comparison of accuracy. The German
and French errors are concentrated in two sentences each, mostly proper
names ("Cochamó", "Goethe, Fichte").

The gate `nemotron-asr-wer-cpu` runs six clips: three LibriSpeech, and
FLEURS German 1660, French 1661 and Russian 1660. Its first run had 10
errors in 123 words, 8.13 %. The bound is 11 %, three more errors. It
runs `./zig-out/bin/nuclis`, the Metal build, because LibriSpeech's FLAC
needs AudioToolbox. The transcription itself runs on the CPU.

**Language tags, observed.** A tagged sentence ends `.`, `▁`, `<de-DE>`:
the text then ends in a space, which `transcribe` trims. Five of the 40
LibriSpeech clips end without a tag under either prompt. Under an
explicit prompt the model still emits a tag, the prompt's own locale, in
each of the other 55 clips. Under `auto`, the Latin American Spanish clips are tagged
`<es-ES>`, and under `es-US` they are tagged `<es-US>`.

## On Metal (2026-10-27)

**What runs where.** `inference/src/audio/nemotron_metal.zig` holds a
`Plan` (the device weights and the scratch its streams share) and a
`Stream` (one utterance). The front end stays on the host
(`nemotron_encoder.FrontEnd`, shared with the CPU `Stream`): it writes mel
frames straight into the stream's first device queue. Everything after
it runs on the device: the three subsampling convolutions, the 24 blocks,
the prompt block, `encoder_projector` and the joint. Only the prediction
network's LSTM runs on the CPU (`nemotron_rnnt.Decoder.predict`): two
layers and a projection, about 28 MB of weights per emitted token,
measured below at a few percent of a chunk. Matrices are the mapped F32
bytes, wrapped in place, as published. Two are copies: the subsampling's
linear with its columns permuted to `[column][channel]` (so it reads the
last convolution's rows as they are), and `prompt_projector.linear_1`'s
first 1024 columns (its one-hot column joins the bias, per stream and
prompt). The relative keys are the CPU encoder's, uploaded once.

**A stream's state lives on the device.** The bookkeeping is the CPU
`Stream`'s, run on the host so a whole push is recorded before it is
committed:

- each subsampling convolution keeps its input rows from `2·next − 2` on
  (one or two), shifted to the queue's start after each batch;
- subsampled rows wait in a pending buffer until a whole chunk of `r + 1`
  is there;
- per block, the keys and values of the last 56 rows and the last 8 GLU
  rows, each followed by room for a batch; after a batch one dispatch
  (`asr_shift`) moves every block's last 56 keys and values, and another
  every block's last 8 GLU rows, to the front.

By size, a stream's device buffers take 72 MB (the key, value and GLU
caches 50 MB); the plan creates 51 MB beside the 2.55 GB of mapped
weights. A push is one command buffer. It holds the subsampling of the new frames,
every whole chunk through the blocks, the prompt block, the projector,
and the first batch of joint logits. `finish` ends as the CPU stream
does, so a whole clip is one stream fed at once. With 512 mel frames per
batch, a batch runs at most 80 rows through the blocks: the chunks of a
whole clip share each read of the weights. At the stream's pace, a chunk
is a batch.

**Greedy decoding** (`Stream.decode`) keeps `Decoder.decodeRow`'s loop on
the host and speculates on the joint. One prediction `g` scores up to 16
rows at once (a 13,088 × 640 product over those rows), valid until the
next emitted token changes `g`. A blank moves to the next row's logits,
already computed. A token runs the LSTM on the CPU, and the next row needs
a new joint batch. So a chunk with no token is one command buffer, and
each token adds one.

**Kernels** (`kernels/asr.metal`, `ops/asr.zig`), each a `make
test-metal` case against the CPU function it mirrors (the CPU encoder's
were factored out for this, its rows bit for bit as before):

- `asr_conv2d`: a subsampling convolution, the stem or a depthwise one,
  rows from a queue, with bias, and ReLU for the stem. The pointwise
  1×1 that follows is the generic tile, then `asr_bias_relu`.
- `asr_attention`: the Transformer-XL scores `(q + u)·k + (q + v)·p`
  over the cached keys and the chunk's under the chunked mask. One SIMD
  group per (row, head), with the softmax computed online.
- `asr_glu`, `asr_depthwise` (9 taps over the held rows and the new
  ones), `asr_joint` (`relu(e + g)`), `asr_add_scaled` (the macaron
  half step), and `asr_shift` (the caches' row moves; each thread copies
  one column in increasing row order, so an overlapping move toward the
  start is safe).
- `asr_matmul_rows_t{1,2,4,8}`: a few-rows F32 product. Each weight row
  is read once for up to 8 activation rows (a chunk has 1 to 7). It takes
  up to three matrices of one shape in one dispatch (q, k, v), and its
  epilogue stores, applies SiLU, adds to the residual (`x += ½·W·h`), or
  forms the GLU from rows `r` and `r + 1024`. Batches of more than 8 rows
  (a whole clip) take the generic 32×32 F32 tile instead.

**`nuclis transcribe`** runs on Metal by default when built with it, `--backend cpu` on the reference. `Transcriber.init` takes the engine (`Model.openMetal` builds the
plan once), and both engines give the same tokens. `scripts/gate/wer.py`
passes `--backend` through. A file is decoded and fed in 2.56 s pieces
(`src/audio/transcript.zig`, as the server's file route feeds it), so a
recording of any length holds no decoded samples; on all 60 corpus clips
the tokens and rows equal one whole push. `--segments` and `--format
srt|vtt` group the tokens into segments
([api-transcription.md § Segments](../../guide/api-transcription.md#segments)).

**Against the trace.** The gate `nemotron-asr-trace-metal`
(`zig build test-nemotron-asr -- MODEL_DIR --metal`) runs the
`--transducer` check on the plan and adds the encoder's stages. Each clip
runs at r = 0 and 3, from the pinned features in one pass and from the
samples in 80 ms pieces. Every greedy step's row and argmax, every token
id, row and text equals the trace's, in all eight runs. Worst over the
two clips, relative to the largest reference value (max) and as relative
RMS:

| Stage | max | RMS | bound |
| --- | ---: | ---: | --- |
| subsampling | 1.6e-6 | 1.2e-6 | 2e-5 |
| blocks 0, 11, 23 | 1.2e-6 | 1.6e-6 | 2e-5 |
| prompt block (the encoder's output) | 2.4e-6 | 3.7e-6 | 2e-5 |
| projector rows | 4.1e-6 | 2.9e-6 | 2e-5 (the CPU's) |
| logits at the trace's top five | 8.0e-6 | 3.9e-6 | 1e-4, 5e-5 (the CPU's) |
| margins vs the trace's, max abs | 9.2e-4 | | 1e-2 |

The logits differ from the trace's by up to 7e-3 in absolute terms (they
run to 1.1e3). Their margins, which decide the argmax, agree within
9.2e-4, against a smallest margin of 0.0107. These are the CPU
reference's magnitudes or smaller. Whole clips (batches of 64 rows) take
the 32×32 tile, the 80 ms pieces the few-rows product: both are in the
table. The check also resets each streamed transcriber and feeds the clip
again in 1000-sample pieces (ending mid-frame), which gives the traced
tokens and rows again.

**Word error rate.** The gate `nemotron-asr-wer-metal` runs the whole
corpus through `nuclis transcribe --backend metal` at r = 3, each clip
under its locale. Every one of the 60 transcripts is word for word the
CPU's. The rates are therefore the CPU's:

| Language | Clips | Words | WER, Metal | WER, CPU |
| --- | ---: | ---: | ---: | ---: |
| English (LibriSpeech test-clean) | 40 | 828 | 3.86 % | 3.86 % |
| German (FLEURS) | 5 | 96 | 14.58 % | 14.58 % |
| French (FLEURS) | 5 | 97 | 15.46 % | 15.46 % |
| Spanish, Latin American (FLEURS) | 5 | 95 | 5.26 % | 5.26 % |
| Russian (FLEURS) | 5 | 95 | 8.42 % | 8.42 % |
| all | 60 | 1211 | 6.11 % | 6.11 % |

The bound is 7 %, eleven errors more than the first run. The 512.2 s of
audio took 12.2 s of transcription on Metal (0.024× real time, each clip
a fresh process, whole clips) and 71.5 s on the CPU.

**Speed.** `nemotron-asr-check MODEL_DIR [--metal] --bench --clip FILE`
(ReleaseSafe, Zig 0.17.0, M4 Pro 48 GB) times each clip after a warm-up
pass, three rounds each. It runs the whole clip at once. Then it feeds
80 ms pieces twice, back to back and paced at real time (each piece
pushed when its audio would have ended), and times every push. A
*chunk push* is one that completes a chunk and runs the encoder; the
*final delay* is the last push plus `finish`, the time from the end of
the audio to the final transcript. Measured on the bring-up branch on
2026-10-27, while another worktree ran Metal benchmarks on the same GPU.
Repeated runs moved the medians by up to 1.5×, so these are a shared
machine's figures; **Re-measured on a quiet machine** below supersedes
them.
A LibriSpeech clip of 11.70 s (`6829-68769-0000`, prompt `auto`):

| | Metal r = 0 | Metal r = 3 | CPU r = 0 | CPU r = 3 |
| --- | ---: | ---: | ---: | ---: |
| whole clip | 196 ms (0.017×) | 235 ms (0.020×) | 1,432 ms (0.122×) | 1,480 ms (0.127×) |
| chunk push, median / p90, back to back | 13.8 / 15.3 ms | 21.3 / 24.7 ms | 24.4 / 25.4 ms | 55.7 / 59.3 ms |
| chunk push, median / p90, at real time | 17.2 / 24.7 ms | 35.3 / 46.1 ms | 25.0 / 26.9 ms | 54.2 / 57.2 ms |
| other pushes, median (back to back) | — | 0.53 ms | — | 1.30 ms |
| streamed, busy time over audio (back to back) | 0.173× | 0.073× | 0.303× | 0.187× |
| final delay, median, back to back / at real time | 14.5 / 14.5 ms | 24.8 / 33.2 ms | 24.4 / 24.6 ms | 52.6 / 51.9 ms |

A FLEURS German clip of 10.38 s (`1191248392415945452`, prompt `auto`)
ran under heavier load. On Metal: whole clip 189 ms at r = 0 and 175 ms
at r = 3 (0.018× and 0.017×). The chunk push had a median of 17.7 and
24.1 ms back to back, and 25.5 and 36.9 ms at real time. The final delay
was 38.8 and 36.0 ms back to back: this clip ends inside a chunk, so
`finish` runs one more command buffer. On the CPU: whole clip 1,235 and
1,311 ms; chunk push 25.3 and 54.5 ms; final delay 51.0 and 53.1 ms.

**Where a chunk's time goes.** At r = 3 one round of the LibriSpeech
clip spent, back to back, 748 ms in the encoder's command buffers (37
chunks, each with its first joint batch, and the subsampling-only pushes
between them), 31 ms in later joint batches and 37 ms in the LSTM. The
joint's later batches and the LSTM are 8 % of the time, so the LSTM
stays on the CPU.
Each dispatch timed on its own (`Backend.enableProfiling`, which adds an
encoder boundary per dispatch), a round of the clip at r = 3 spent most
of its 720 ms in the products, the 2.5 GB of F32 weights a chunk reads:
the feed-forward matrices 352 ms (150 to 200 GB/s), q, k and v 78 ms,
`o_proj` and the convolution module's two 109 ms. LayerNorm took 62 ms
(144 dispatches a chunk), the attention 36 ms, and everything else about
75 ms together.
At about 230 GB/s the weights alone take about 11 ms a chunk. In one run
over the trace's clips, the product read its weights about as fast for
four rows as for one: 180 to 195 GB/s on the feed-forward matrices at
r = 3 and at r = 0. So an r = 3 chunk costs the device about what an
r = 0 chunk does, for four times the audio. The rest of its wall time is
its tokens' joint batches and LSTM steps, and the shared GPU.

Against the proposed target of 15 ms per r = 3 chunk: back to back the
chunk takes 17 to 25 ms across runs on this shared machine. Paced at real
time it takes 32 to 39 ms, because the GPU and CPU clock down in the 320
ms between chunks. At r = 0, with a chunk every 80 ms, the paced chunk
takes 1.2 to 1.5× the back-to-back one. What is left is in the products'
bandwidth (the few-rows kernel reaches 200 to 230 GB/s on the large
matrices when the GPU is not shared, less on the 1024-row ones) and in
about 220 small dispatches a chunk beside the 190 products (six
LayerNorms a block, the attention, the depthwise convolution, a SiLU). The next steps, measured first: LayerNorm folded into the
product that follows it, and fewer, larger dispatches for the 1024-row
matrices.

**Re-measured on a quiet machine** (2026-10-27, `519a898`, both Metal plans
merged, nothing else on the GPU; `zig build -Doptimize=ReleaseSafe
test-nemotron-asr -- MODEL_DIR --metal --bench --clip …/6829-68769-0000.flac`,
two runs, which agree within 5 %):

| | Metal r = 0 | Metal r = 3 |
| --- | ---: | ---: |
| whole clip | 189 ms (0.016×) | 219–220 ms (0.019×) |
| chunk push, median / p90, back to back | 12.6 / 13.8 ms | 32.1–33.4 / 41.4–43.7 ms |
| chunk push, median / p90, at real time | 19.7–19.9 / 26.1–26.2 ms | 36.4–36.9 / 46.8–47.6 ms |
| final delay, median, back to back / at real time | 12.9–13.1 / 19.0–23.0 ms | 37.6–39.1 / 37.0–41.1 ms |
| streamed, busy time over audio, back to back | 0.16× | 0.12× |

The r = 3 chunk is *slower* idle than it was measured beside another GPU
job (21.3 ms): with nothing else running the GPU clocks down between
chunks, so these figures are the pessimistic case, and beside a
generating language model (Muon's case) they should fall, as
[api.md § Live transcription alone and beside a chat stream](api.md#live-transcription-alone-and-beside-a-chat-stream-2026-10-27-commit-18216d7)
measures. Either way the proposed ≤ 15 ms per r = 3 chunk is not
met. Its floor is the weights: 2.5 GB of F32 read per chunk is 12.5 ms
at 200 GB/s, and the 4-row products reach 133–168 GB/s; layer norms
(5,328 dispatches per round) are the next cost. The final transcript
arrives 37–41 ms after the audio ends, an order of magnitude under the
silence a turn-taker waits for.

## Phrase boosting (2026-10-28)

The decoder can lean toward phrases a client names
(`inference/src/audio/boost.zig`): no retraining and no text prompt, which
the checkpoint does not take. Each phrase is spelled as the pieces spell
it (`▁` before each word) and matched as text against the piece table, so
any segmentation counts and no encoder is needed. At each greedy step a
piece that starts a phrase gets 2 logits added, one that continues a
phrase begun 6; the argmax is taken over the plain logits and those
candidates. A bare `▁` never gets the start bonus, since it begins every
word. The state (positions in the phrases) moves with each emitted token
and resets with the decoder; the CPU and Metal paths share `Decoder.choose`.

The two bonuses were chosen on three recorded utterances of a name the
model misheard each time (`en-US`, r = 3; the recordings stay with their
owner). One bonus for both fixed one utterance at 3; at 4–5 the others
began the name and left it, a misspelled word. A larger bonus to continue
fixed that, two of three spelled right, with the start at 2, 3, or 4
alike, so 2 is kept. The third stays wrong: its word begins with a piece
the name does not. Twenty unrelated names on the 60-clip corpus (Metal):
6.11 % → 6.19 % WER (74 → 75 errors in 1,211 words; en-US 32 → 31,
es-US 5 → 7).

## Several languages (2026-10-30)

A voice client whose user speaks two languages wants each utterance
written in the one it is in. A single prompt cannot do it: a fixed locale
transcribes its own language and returns **nothing** for most others, and
`auto` guesses from a second or two of audio. Measured (Metal, r = 3, the
same build) on 40 short Egyptian Arabic clips (ten lines, four Drama 3
voices) and 13 recorded English turns of a voice assistant's user (they
stay with their owner):

| Prompt | Arabic clips: mean CER | empty | in another script | English turns |
| --- | ---: | ---: | ---: | --- |
| `auto` | 0.252 | 3 | 3 (Devanagari, Hangul, Latin) | right |
| `ar` | 0.230 | 3 | 0 | all empty |
| `en-US` | — | 40 | 0 | right |

CER is per character after normalising alef, ta marbuta and ya, and is
partly Drama 3's: a take that says less than its line counts against the
recognizer.

**One encoder pass, a decoder per language.** The prompt enters after
the encoder ([The encoder](#the-encoder-2026-10-27), its language prompt), so a list of up
to `max_languages` = 4 prompts costs one encoder pass, then per language
its prompt block, the projector, and greedy decoding
(`nemotron_asr.Transcriber.setLanguages`; on the CPU the stream hands its
rows out before the prompt block, `Stream.raw` and
`Encoder.applyPrompt`; on Metal the stream records each prompt's block
into its own part of `e` and decodes each with its own `Decoder`). Each
`Decoder` keeps its greedy path's log probability, blanks included
(`score`).

**The choice.** The words come in stretches: a stretch ends 13 rows
(1.04 s, the segmenter's pause) after the last text of the language it
chose. Within the open stretch, at every push, the language is the one
that wrote text with the highest score gain since the stretch opened; a
language that wrote nothing does not compete, which is what a mismatched
locale does. `auto` may only come last and is the fallback: it is chosen
when no other wrote, or when it gained more than the best of them while
writing the same script (its first letter's), so `auto`'s Latin guess
cannot replace Arabic text, but its Spanish can replace `en-US`'s
English spelling of it. Until the stretch settles its tokens may change;
`Transcriber.settled` counts the ones that will not, and the file
segmenter takes only those. When a stretch settles, every language's
next one begins at its first word after `echo_rows` = 4 rows past the
stretch's last text, since another language hears the same last word a
row or two later. A single prompt takes the old path unchanged.

`ar,en-US,auto` on the same clips: mean CER 0.229, two empty, one in
another script (a 1.9 s take of a seven-word line: `ar` and `en-US`
wrote nothing, so `auto`'s Devanagari stands); the 13 English turns as
under `auto`. On 18 clips of nine other languages (Qwen3-TTS CustomVoice,
two speakers each: French, German, Spanish, Russian, Italian,
Portuguese, Japanese, Korean, English), 17 were exactly `auto`'s; on the
eighteenth `en-US` wrote "Tu peux…" with a higher gain than `auto`'s
fuller "Bonjour, tu peux…". The CPU and Metal gave the same tokens on 38
of 38 clips.

**Cost.** A 190.9 s recording of those 58 clips, whole-file, median of
five (ReleaseSafe, M4 Pro):

| Languages | Transcription | Real time |
| --- | ---: | ---: |
| `auto` | 3.0–3.1 s | 0.016× |
| `ar,en-US` | 3.3 s | 0.017× |
| `ar,en-US,auto` | 4.1 s | 0.021× |
| `ar,en-US,fr,auto` | 4.5 s | 0.023× |

A language that writes nothing is cheap (no LSTM step, few joint
batches); `auto`, which writes everywhere, costs most.

**Not solved by it.** A short name said into the word before it ("يا
مون", heard as يمن or يمون) is the acoustics', not the language's: the
greedy decoder's phrase boost cannot lift it without looping ("يا يا
يا…" at a start bonus of 8), so it needs a beam. A short word after
silence ("Hi") is lost under every prompt
([Decisions and open items](#decisions-and-open-items-2026-10-27)).

## Ranked language lists and push-size invariance (2026-11-22)

Under the 2026-10-30 arbiter, `Decoder.score` summed log-probabilities
including blanks (about 0.004–0.013 nats per blank row vs 0.2–0.3 per
token), so a language that wrote fewer tokens scored higher and stole
stretches regardless of list order. In addition, `merge` ran once per
`push`, so 32-row file pieces skipped settles that 4-row live chunks took,
making `POST /v1/audio/transcriptions` and `GET /v1/audio/transcriptions/stream`
disagree on multi-language lists. Phrase boosting also penalized the
boosted language by adding the plain log-probability of boosted pieces.

**Measured corpus.** Measured on M4 Pro 48 GB (ReleaseSafe, Zig 0.17.1,
Metal r = 3, plus CPU on the fixture join and order-flip gate) over:
(1) the four-sentence join built from pinned fixtures
(`speech-2` + 1.2 s + `speech-1` + 1.7 s + `fleurs-de` + 1.1 s +
`librispeech`), (2) the pinned `fleurs-de` and `librispeech` fixtures, and
(3) the 60-clip public speech corpus (`make speech-corpus`: 40 LibriSpeech
English, 5 each FLEURS German, French, Spanish, Russian). Private
voice-assistant recordings were not on disk on this machine and were not
measured here.

**Coverage margin selection.** On the 60-clip corpus under
`de-DE,ar,en-US,auto` (evaluating per-clip `text_rows` from
`--alternatives`):

| Margin `(mult, min_diff)` | All WER | `en-US` (40) | `de-DE` (5) | `fr-FR` (5) | `es-US` (5) | `ru-RU` (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `(1.25, 2)` | 12.72 % | 4.95 % | 13.54 % | 20.62 % | 23.16 % | 61.05 % |
| `(1.5, 3)` | 14.20 % | 5.43 % | 13.54 % | 24.74 % | 32.63 % | 62.11 % |
| `(2.0, 3)` | 18.58 % | 10.39 % | 13.54 % | 27.84 % | 42.11 % | 62.11 % |

`(1.5, 3)` (exact integer check `rows * 2 >= incumbent * 3` and
`rows >= incumbent + 3`) was chosen: it clears every partial-prefix Arabic
reading on the English clips (e.g. `ar` 10–20 rows vs `en-US` 18–63 rows,
where `(2.0, 3)` misses `ar=15 / en=25` and `ar=10 / en=18`) while
requiring a 50 % and 3-row (240 ms) lead so short equal-coverage
utterances do not flip on 1–2 row timing jitter.

**60-clip speech corpus, before vs after (Metal, r = 3, pieced):**

| `language` | Before (all / `en-US` / `de-DE`) | After (all / `en-US` / `de-DE`) |
| --- | --- | --- |
| `auto` | 6.19 % / 4.11 % / 14.58 % | 6.19 % / 4.11 % / 14.58 % |
| `ar,en-US,auto` | 11.64 % / 3.99 % / 15.62 % | 12.63 % / 4.11 % / 26.04 % |
| `de-DE,ar,en-US,auto` | 15.77 % / 9.90 % / 15.62 % | 14.37 % / 5.68 % / 14.58 % |
| `de-DE,en-US,auto` | 14.78 % / 9.90 % / 15.62 % | 13.38 % / 5.68 % / 14.58 % |
| `en-US,de-DE,auto` | 14.78 % / 9.90 % / 15.62 % | 11.73 % / 3.86 % / 25.00 % |

Before the change, `de-DE,en-US,auto` and `en-US,de-DE,auto` were
identical (14.78 %; `en-US` degraded from 4.11 % to 9.90 % because short
`de-DE` prefixes out-scored full English stretches). After the change,
putting `en-US` first restores `en-US` to 3.86 % (11.73 % overall), while
putting `de-DE` first keeps `de-DE` at 14.58 % and cuts `en-US` errors
nearly in half (9.90 % → 5.68 %).

**Push-size invariance and order-flip repro:**

- **Four-sentence join (`de-DE,ar,en-US,auto`):** before, pieced output
  dropped both English sentences (`de-DE` solo) while `--stream` kept all
  four. After rewriting the arbiter as a row-by-row replay (`Arbiter`)
  and passing `Transcriber.settledRows()` to `Segmenter`, pieced,
  `--stream`, `POST /v1/audio/transcriptions` (JSON and SSE), and
  `GET /v1/audio/transcriptions/stream` all produce the exact same text
  (141 tokens on both Metal and CPU) and the same four `alternatives`
  entries (`de-DE`, `ar-AR`, `en-US`, `auto` with `tag: "en-US"`).
- **Order flip (`fleurs-de`):** both `de-DE` and `en-US` cover 20 text
  rows. Before, both `de-DE,en-US` and `en-US,de-DE` returned `"Die
  Romantik…"`. After, `de-DE,en-US` returns `"Die Romantik…"` and
  `en-US,de-DE` returns `"The Romantik…"` identically on the CLI, file
  route, and live WebSocket route (held by gate `nemotron-asr-languages`).

## Decisions and open items (2026-10-27)

Decided 2026-10-27 and checked at bring-up:

- **End of stream** is flushed as the whole-clip pass ends: zero samples
  past the end for the open frames, one zero row of right padding per
  subsampling convolution, attention limited to the valid rows, so the
  rows equal a whole-clip pass on the same audio. The authors' streaming
  code does not define it (HF refuses short chunks; the card's example
  drops the tail); a trace confirms the equality.
- **State lives as long as the stream.** Nothing in HF resets the decoder
  or the encoder caches between utterances; nuclis carries both for the
  life of an utterance: the streaming route clears both after each final
  transcript (a client's `finish`) and when the client sends `reset`
  ([api-transcription.md § Live transcription](../../guide/api-transcription.md#live-transcription)).
- **Default language `auto`** (101), the code's default; a client names a
  locale to fix it. Language tags are stripped from the text by id and
  reported beside it. (The card's pipeline note says `en-US`.)
- **A word twice on one row ends the row** (2026-11-01), a departure
  from the greedy loop above. A Muon turn, "What is two plus two?"
  (1.92 s), gave "One is two plus" then " plus" ten times at lookahead
  3: all ten on the last row, whose right context is the end-of-stream
  padding, where the joint never picks the blank and the 10-symbol cap
  ends the loop. CPU and Metal emit the same tokens. Now a token
  that starts a word (its piece begins with U+2581), emitted again
  on the row that just emitted it, ends the row as the blank would
  (`Weights.endsRow`, in both greedy loops); a piece inside a word may
  repeat (dropping that too turned "forgetfulness" and "miss" into
  "forgetfulnes" and "mis" at lookahead 6). That clip now gives "One is
  two plus" at lookahead 3. Over the speech corpus, every one of the 60
  transcripts is the same at lookaheads 0, 3, 6 and 13 (Metal: 6.52,
  6.11, 6.44, 6.36 % WER), and the transducer trace check passes.
- **No dither**, as HF: transcription is deterministic. NeMo's config
  has `dither: 1.0e-05`; whether NeMo applies it at inference was not read.

Open, observed at bring-up rather than decided:

- **Tags in a long stream.** The card describes one tag after the
  terminal punctuation. In a continuous stream under `auto` it does:
  a 30-minute recording of 177 LibriSpeech clips joined by 1.5–3 s of
  silence emitted 110 `<en-US>` tags, one after each of its 110
  sentence-final `.`, `?`, `!`; the other clip ends carried no terminal
  punctuation, which a clip alone gets at the end of its stream. A tag
  also appears under an explicit language (observed on 55 of 60 clips:
  [Transducer against the trace](#transducer-against-the-trace-and-word-error-rate-2026-10-27)).
- **A change of language in one stream** loses words: after a clip in
  one language, the next clip's first seconds in another are often
  missing, on both engines (19.0 % WER over a 30-minute mixed recording
  against 6.3 % for its clips alone,
  [api-transcription.md § Long recordings](../../guide/api-transcription.md#long-recordings)).
- **Tag ↔ locale.** The tag `<sl-SL>` has no prompt key (Slovenian is
  `sl-SI`, 62); `mt-MT` (102) has a prompt but no tag, so what `auto`
  emits for Maltese is unknown.
- **Precision.** HF computes the STFT and the mel product in F32 with a
  librosa F32 filter bank, the encoder in F32; `mel.zig` works in F64 and
  casts. Measured against the trace:
  [Front end and encoder against the trace](#front-end-and-encoder-against-the-trace-2026-10-27).
- **Metal chunk latency.** The r = 3 chunk is above the proposed 15 ms on
  a shared machine, and twice its back-to-back time when paced at real
  time, as clocks drop between chunks
  ([On Metal](#on-metal-2026-10-27)). On Metal a whole clip and the same
  clip streamed are not bit for bit equal: batches of more than 8 rows
  take the 32×32 tile, chunks the few-rows product. Both match the trace's
  tokens.
- **A short word after silence is held or lost** (measured 2026-10-28 on
  Muon's turns: 16 kHz recordings of one or two words after 1.9–24.8 s
  of digital zeros, `en-US`). Four of six came back empty at every
  lookahead but one case at r = 13, on the CPU and Metal alike; the two
  "Hello"s heard beside them sit after as much silence. In each lost
  one the word's first piece (`▁He`, `▁H`, `▁Ha`, `▁M`) came within 0.5
  to 2 logits of the blank and lost. How long the silence before it is
  does not decide it monotonically ("Hey." heard after 3–5 s and 12 s,
  lost after 6, 8, 16, 20 s), so it is a borderline call, not a state
  that decays. What decides it is speech in the encoder's 4.5 s window:
  Muon's barge-in clip transcribed whole emits "Yeah" at 8.72 s (spoken
  8.24–8.56 s); with the first question's audio zeroed it is held to
  11.52 s, when the next words arrive; with 3 or 6 s of silence inserted
  before it, it is dropped. Text already decoded does not help (the
  inserted silence keeps it). Not remedies: a blank penalty (−1 to −3 on
  the blank logit) brings the four back but moves the first piece
  earlier and changes its spelling ("Hello." → "Hallo.", "Hey" → "Hei"
  under `en-US`); 2.5 s of unrelated speech before the word loses the
  word and the controls' "Hello" too. The numbers equal the trace, so
  this is the checkpoint's behaviour, not nuclis's.

## The GGUF (2026-12-15)

`handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf` at `53ce288f`: the
same model in transcribe.cpp's layout, `general.architecture =
"parakeet"`, 68 metadata keys and 653 tensors, in Q8_0, F16 and F32. The
Q8_0 file keeps the two pointwise convolutions of each block in F16 (48
matrices) and holds the other 227 in Q8_0; norms, biases and the
convolution kernels are F32 in all three. `parakeet.zig` checks and binds
it; everything after `Model.open` is the checkpoint's path.

**The F32 file against the safetensors**, value by value:

```sh
zig build test-nemotron-asr -Doptimize=ReleaseSafe -- \
  <...-F32.gguf> --against <checkpoint directory>
```

653 tensors, 637,991,968 values, none differs.

- The checkpoint has 655 tensors because `nn.LSTM` holds two biases a
  layer. The GGUF holds `pred.lstm.N.bias`, equal bit for bit to their F32
  sum; `Wx` and `Wh` equal `weight_ih` and `weight_hh`, so the gates are in
  the same order, `[i | f | g | o]`.
- `conv.bn` equals the checkpoint's `conv.norm`, a layer norm
  (`conv_norm_type = layer_norm`).
- The joint's 13,088 pieces, their special marks, the 39 language tags and
  the 121 prompts are equal. The blank, 13,087, is named `<blank>` where
  `tokenizer.json` says `<pad>`, special in both; `tokenizer.json` also
  lists a `<blank>` at 13,088, past the joint's outputs.
- Three things the file does not say are taken from the checkpoint: the
  cap of ten symbols a row, the mel bank's Slaney scale and norm, and the
  log's `2⁻²⁴` guard. `stt.frontend.dither = 1e-5` is checked and not
  applied: nuclis adds no dither.

`--transducer` on the F32 file passes the trace on the CPU under the
checkpoint's bounds: both clips, r = 0 and 3, whole and in 80 ms pieces,
tokens and texts as traced.

### The encodings on the CPU (2026-12-15)

The matrices are read in the file's own encoding: `dense.product`
multiplies F32 in place and decodes every other encoding four rows at a
time, so the F32 file and the safetensors keep the arithmetic they had;
the embedding's row is decoded when a token is looked up.

```sh
python3 scripts/gate/wer.py --model <file> --backend cpu --lookahead 3
```

over the corpus's 70 clips (1,373 words, 605.5 s), ReleaseSafe, Apple M4
Pro, word error rate in percent:

| Source | en-US | de-DE | fr-FR | es-US | ru-RU | ar | all | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| safetensors, F32 | 3.86 | 14.58 | 15.46 | 5.26 | 8.42 | 10.49 | 6.63 | 91 |
| GGUF F32 | 3.86 | 14.58 | 15.46 | 5.26 | 8.42 | 10.49 | 6.63 | 91 |
| GGUF F16 | 3.86 | 14.58 | 15.46 | 5.26 | 7.37 | 10.49 | 6.55 | 90 |
| GGUF Q8_0 | 3.74 | 14.58 | 15.46 | 5.26 | 8.42 | 10.49 | 6.55 | 90 |

Against the safetensors' transcripts the F32 file differs on no clip, F16
on one (Russian), Q8_0 on two (English).

**Decision: Q8_0 ships.** The rule set before the run was at most 0.3
points over the safetensors; it costs none (one error fewer, which on 1,373
words says only that the two are alike).

**Against the trace**, `--transducer`: every text of the F16 and Q8_0
files is the trace's (two clips, r = 0 and 3, whole and streamed). F16
also gives its token ids. Q8_0 gives them in two of the four clip and
lookahead pairs; in the other two the same text is split into other pieces
from one step on (the 70th of 92, the 34th of 88). So for a requantized
file the check holds the text to the trace's, and the tokens and rows to a
CPU run's of the same file: for Q8_0 the one pinned in
`tests/fixtures/nemotron-asr/q8_0.json`, on the CPU and on Metal. Its numbers are held to 5 × 10⁻² (Q8_0's worst
2.0 × 10⁻², F16's 1.0 × 10⁻³ relative RMS) and its logits to 2 × 10⁻¹ and
10⁻¹ (worst 8.4 × 10⁻² and 4.1 × 10⁻²). The F32 bounds are unchanged.

Those bounds only say that the model is the trace's: with the last 8 of
the joint head's 640 columns zeroed, a file still passes them, with the
same tokens. So the numbers are also held to the same file's, tightly, each
bound about five times the first run's worst:

| Held | to | Worst, max / relative RMS | Bound |
| --- | --- | ---: | ---: |
| Q8_0's five largest logits a step, on either engine | a CPU run's, pinned in `q8_0.json` | 1.6 × 10⁻⁵ / 1.5 × 10⁻⁵ | 7.5 × 10⁻⁵ both |
| on Metal, the subsampling, blocks 0, 11 and 23 and the prompt block, all rows | the CPU's | 3.1 × 10⁻⁶ / 3.0 × 10⁻⁶ | 1.5 × 10⁻⁵ both |
| on Metal, the device's projector rows | the CPU's | 8.5 × 10⁻⁶ / 2.3 × 10⁻⁶ | 4 × 10⁻⁵ / 1.2 × 10⁻⁵ |
| on Metal, all 13,088 logits of a step | the CPU's | 7.9 × 10⁻⁶ / 7.0 × 10⁻⁶ | 4 × 10⁻⁵ / 3.5 × 10⁻⁵ |

Logits are relative to their own step's largest; the last three rows are
the worst of Q8_0 and F16. With those 8 columns zeroed in the weights both
engines fail the pinned logits, and zeroed on the device alone Metal fails
both comparisons: a step's logits move by up to 5 to 8 × 10⁻². The check
takes 7 s on Metal and 15 s on the CPU.

**Live on the CPU.** Decoding each weight row before its product made one
row a chunk cost about 3.5 times the safetensors' (r = 0, 80 ms pieces back to
back: 4.9 to 5.2 s for 5.06 s of audio, no faster than real time). For up
to four rows `dense.product` now widens Q8_0 and F16 in the registers as
it multiplies, the same terms in the same order, so every bit and every
result above stands. `--bench` over the trace's two clips (5.06 s each),
ReleaseSafe, other work on the machine, busy time over audio:

| | Q8_0, decoded | Q8_0 | F16 | safetensors |
| --- | ---: | ---: | ---: | ---: |
| r = 0, back to back | 0.97–1.03 | 0.43–0.49 | 0.47 | 0.29 |
| r = 0, at real time | 1.06–1.21 | 0.44–0.45 | 0.47–0.48 | 0.35 |
| r = 3, back to back | 0.34–0.42 | 0.18–0.19 | 0.19 | 0.16–0.17 |
| r = 3, at real time | 0.40–0.43 | 0.31–0.32 | 0.32 | 0.30 |
| r = 0 chunk push, median, back to back | 76–81 ms | 34–38 ms | 37 ms | 23 ms |

It keeps up at r = 0 with half the time to spare, at 1.5 to 1.7 times the
safetensors' cost.

### The encodings on Metal (2026-12-15)

A chunk's few rows take `asrMatmulRows`, which gained Q8_0 and F16
kernels with F32's epilogues and its three products at once; against F64
over the decoded weights all three stay within 4.3 × 10⁻⁶ at 256 columns
(`zig build test-metal`, bound 10⁻⁵), and within 3.7 × 10⁻⁸ of the terms'
absolute sum at 256, 640 and 4,352 (bound 2 × 10⁻⁷). The first 1,024 columns of the
prompt block's matrix are copied packed and the one-hot's column is decoded
into the bias.

**Tokens.** `--agree` gives each corpus clip under `auto` to Metal at
once and in 80 ms pieces, and compares ids and rows with the CPU's:

| | r = 0 | r = 3 | r = 6 | r = 13 |
| --- | ---: | ---: | ---: | ---: |
| Q8_0, tokens over 70 clips | 4,200 | 4,258 | 4,250 | 4,257 |
| clips that differ, whole / streamed | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| F16, tokens over 70 clips | 4,197 | 4,255 | 4,249 | 4,260 |
| clips that differ, whole / streamed | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

With the specialized Q8_0 tile, which rounds weights and activations to
half, 6 of the 280 whole runs differed from the CPU (3, 2 and 1 at r = 0, 3
and 6) and no streamed one; so this plan's batches take the generic tile,
whose operands stay F32. It costs about 2 ms at r = 0 and 5 ms at r = 3 on
the clip below. F16 has no
specialized tile and never differed.

`wer.py --backend metal --lookahead 3` gives the CPU's table: Q8_0 6.55 %,
the safetensors 6.63 %, every transcript the CPU's.

**Time**, the 11.70 s LibriSpeech clip (`6829-68769-0000`, `auto`),
`--metal --bench --clip`, two runs each the same hour, ReleaseSafe, Apple
M4 Pro, load average 3 at the start:

| | Q8_0, r = 0 | safetensors, r = 0 | Q8_0, r = 3 | safetensors, r = 3 |
| --- | ---: | ---: | ---: | ---: |
| whole clip | 166–168 ms | 173–174 ms | 193–194 ms | 205 ms |
| chunk push, median, back to back | 5.6–5.7 ms | 12.4 ms | 12.6–12.9 ms | 16.9–17.1 ms |
| chunk push, median, at real time | 16.6–17.2 ms | 20.8–20.9 ms | 39.5–39.8 ms | 40.4–40.5 ms |
| final delay, median, at real time | 18.7–20.4 ms | 23.5–24.4 ms | 45.2–47.1 ms | 44.6–47.0 ms |
| busy over audio, back to back | 0.07 | 0.16 | 0.045–0.047 | 0.057 |
| LSTM a round, back to back | 46–48 ms | 35 ms | 54–62 ms | 35 ms |

Back to back a chunk reads 0.75 GB instead of 2.5 and costs half at r = 0
and three quarters at r = 3. Paced at real time the r = 3 chunk gains 1 ms:
the GPU clocks down in the 320 ms between chunks, and that decides it, not
the bytes. The back-to-back r = 3 chunk varies with the clock too: in four
runs of each file earlier in the day (load average 5.5) it was 31 to 38 ms
for Q8_0 and 37 to 41 ms for the safetensors. The record of 2026-10-27 has
32–33 ms back to back and 36–37 ms at real time; today's paced chunk is
above that for both files. The LSTM, on the CPU one row at a time, is slower in
Q8_0; keeping F32 copies of its 28 MB would give back about 12 ms of a
round of 861 to 877 ms at r = 0, and was not done.

**The subsampling's linear.** The last convolution's rows are
`[column][channel]` and the matrix wants `[channel][column]`. Until now
the plan held a permuted F32 copy of the matrix (17.8 MB); now
`asrFlatten` permutes the rows on the device, for every encoding. The two
measured the same, two runs each: Q8_0 whole clip at r = 3 187 and 191 ms
permuting the rows, 186 and 188 ms with the copy; r = 0 chunk 5.7 and
5.8 ms against 5.8 ms. So the copy went.

**Memory and load**, `nuclis transcribe --json` of that clip, whole, file
in the page cache, under `/usr/bin/time -l` (three runs on Metal, two on
the CPU):

| | Q8_0 | safetensors |
| --- | ---: | ---: |
| file mapped | 751 MB | 2,552 MB |
| device buffers the plan creates | 26.7 MB | 32.9 MB |
| peak footprint, Metal / CPU | 212 / 71 MB | 217 / 71 MB |
| maximum resident, Metal / CPU | 197 / 823 MB | 303 / 2,598 MB |
| load, Metal | 47–74 ms | 52–53 ms |
| load, CPU | 15 ms | 19 ms |
| transcription, Metal | 225–247 ms | 244–245 ms |
| transcription, CPU | 1,513–1,518 ms | 1,432–1,433 ms |

The mapped file is clean, shared memory: it is in the resident figure where
the CPU reads it, and in neither where only the GPU does.

### The server on the Q8_0 file (2026-12-15)

On Metal, ReleaseSafe, M4 Pro 48 GB, nothing else on the GPU:
`nemotron-asr-file-route` 70 of 70 clips (605.5 s) byte for byte the
command's, `nemotron-asr-stream-route` 4 of 4 finals,
`nemotron-asr-languages` on both engines. `transcription-check.py long`:

| | 5 minutes | 30 minutes |
| --- | ---: | ---: |
| wall time | 4.3 s (71.5 times real time) | 24.7 s (72.9 times) |
| first segment | 0.16 s | 0.19 s |
| segments across a join | 0 | 0 |
| words that differ from the clips alone | 12 / 641, 1.87 % | 79 / 3,635, 2.17 % |
| word error rate (the clips alone) | 5.16 % (4.06) | 4.96 % (3.86) |
| server's peak RSS (107 MiB idle) | 197 MiB | 243 MiB |

## The checkpoint path removed (2026-12-15)

nuclis no longer opens NVIDIA's safetensors checkpoint; the model runs from
its GGUF only. The commands above that name the checkpoint directory, and
the check tool's `--transducer` and `--against`, are gone. Three gates on
the checkpoint went with them:

| Gate | What it held | What holds the GGUF |
| --- | --- | --- |
| `nemotron-asr-encoder-cpu` | the front end's frames, then the subsampling, blocks 0, 11, 23 and the prompt rows against the trace at F32 bounds; the authors' chunks | `nemotron-asr-gguf-trace-cpu`: the frames at the same bound, the stages within 5e-2, the authors' chunks equal to the one pass bit for bit |
| `nemotron-asr-trace-cpu` | every greedy step, token and text of the trace, the logits at F32 bounds | `nemotron-asr-gguf-trace-cpu`: the trace's texts exactly, its logits within 2e-1, and the tokens, rows and top logits pinned from the file's own CPU run |
| `nemotron-asr-trace-metal` | the same on Metal, at F32 bounds | `nemotron-asr-gguf-trace-metal`: the same, and every stage, projector row and logit against a CPU run of the file |

The frames on the first run, one clip each: largest difference 1.45e-5 and
1.03e-6 of the trace's largest value (bound 1e-4), relative RMS 4.5e-7 and
5.9e-8 (bound 5e-6), the same on both backends' runs. What no gate holds
any more is the encoder and the transducer against the authors' numbers at
F32 precision: Q8_0 matrices are too far from them. The check tool still
applies those bounds when it is given the F32 GGUF.
