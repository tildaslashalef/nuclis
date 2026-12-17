<!-- kind: reference -->
# Gemma 4 E4B and MedGemma 2 E4B

Google's Gemma 4 E4B, the on-device size, is a `chat` family that reads
images and hears audio. One adapter, `inference/src/families/gemma4/`, runs
two catalogue entries of the same shape ([catalogue.md](catalogue.md)):

| Entry | File | Companions |
| --- | --- | --- |
| `gemma-4-e4b-qat` (Gemma 4 E4B QAT, extra, verified) | the quantization-aware-trained file: the Hub name says UD-Q4_K_XL, the header says Q4_0 | `mmproj-BF16.gguf` (vision and audio), `MTP/mtp-gemma-4-E4B-it-Q4_0.gguf` (the assistant draft head; on at draft 6, to a 32,768-token depth) |
| `medgemma-2-e4b` (MedGemma 2 E4B, extra, verified; base `google/medgemma-2-E4B-it`) | a dynamic K-quant (UD-Q4_K_XL) | its own `mmproj-BF16.gguf` (vision and audio); no draft head |

Both pin the `gemma4_e` prompt profile, thinking at `low` with a
2,048-token budget, and are marked `hears` in the catalogue. The E4B runs
on the Linux CPU build.

## Architecture and numerical contract

`model.config_e4b` is the one pinned shape, selected by
`gemma4.block_count`; `validateMetadata` holds every `gemma4.*` key to it
and any other value is `UnsupportedConfiguration`.

| Fact | Value (`model.zig`) |
| --- | --- |
| Blocks (sliding / global) | 42 (35 / 7); layer `i` is global when `i % 6 == 5` (`kindOf`) |
| Width, FFN | 2,560, 10,240 (tanh-GELU gated) |
| Query heads, KV heads (sliding / global) | 8, 2 / 2 |
| Head size, sliding / global | 256 / 512 (`Kind.headSize`); global layers have their own `attn_v` |
| Sliding window | 512 positions, its own included (`window`, `firstVisible`) |
| Per-layer embeddings | 256 wide per layer (`per_layer_input`) |
| Layers owning a cache | 0–23 (`kv_layers`); 24–41 read layer 22 (sliding) or 23 (global) (`Config.kvSource`) |
| Vocabulary, RMS epsilon | 262,144, 1e-6 |
| Output head | tied to `token_embd` (no `output.weight`), soft-capped at 30 (`final_softcap`) |
| Context declared | 131,072 |

### Forward pass

With `rms(x) = x / sqrt(mean(x²) + 1e-6)` and every norm `rms(x) · w` over
the **raw** stored weight (nothing added):

1. `x = E[token] · sqrt(2560)` (token rows only; image and audio rows are
   not scaled).
2. Per layer: `q = rope(norm_q(Wq a))`; on a cache-owning layer
   `k = rope(norm_k(Wk a))` and `v = rms(Wv a)` without a weight, never
   rotated. Scores `q · k` at **scale 1.0**, causal, sliding layers reading
   only the last 512 cache rows, no attention soft-cap.
   `h = norm_post_attn(Wo o) + h`.
3. FFN: `Wdown · (gelu_tanh(Wgate f) ⊙ Wup f)` over `f = norm_ffn(h)`,
   `h = norm_post_ffn(·) + h`; then the per-layer input (below); then the
   whole residual stream times the layer's scalar `layer_output_scale`.
4. Head: `30 · tanh(Eᵀ norm_out(h) / 30)`.

**RoPE** pairs dimensions split-half over the whole head: base 10,000 on
sliding layers; base 1,000,000 on global layers with `rope_freqs.weight`
(256 values) as per-pair divisors, so 128 of the 512 dimensions rotate.

**Per-layer embeddings.** Per token, with `x0` the scaled embedding row,
`ple = (norm_256(P · x0 / √2560) + E_pl[t] · √256) / √2`; per layer, after
the FFN residual and before the output scale,
`x += norm(proj · (gelu(inp_gate · x) ⊙ ple[il])) ⊙ post_norm`
(`cpu.zig`'s `perLayerInputs`, `finishLayer`). An image or audio row takes
its unscaled row as `x0` and the padding token's per-layer row.

**Shared KV.** Layers 24–41 project and rotate Q only and attend over the
cache `kvSource` names; the session holds 24 caches.

### Files and encodings

Matrices bind in F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ4_NL, IQ3_S,
and IQ4_XS (`model.matrixEncoding`); norms in F32; BF16 for
`per_layer_model_proj` alone (`executableEncoding`), which the K-quant
files keep unquantized and which runs the generic decode, never a fused
kernel. A K-quant file (MedGemma 2's) also stores `attn_k`, `attn_v`, and
`attn_k_norm` on the shared-KV layers in any encoding: the binder checks
their shapes and never reads them, and `nuclis model inspect` skips them
(`model.unusedTensor`). Any other tensor is `UnexpectedTensor`.

## Tokenizer and prompt profile

`tokenizer.ggml.model = "gemma4"`: SPM-style BPE over raw UTF-8 code
points, spaces escaped to `▁` before merging, runs of newlines split from
everything else, `<0xNN>` byte fallback
([tokenizer.md](../engine/tokenizer.md)). The encoder never adds BOS: the
profile writes `<bos>` as text, and `nuclis tokenize --raw` and
`nuclis generate --raw` take it in the text.

Two profiles share one implementation: `profile.zig` (`gemma4`, template
SHA-256 `845f1ee4…`) and `profile_e.zig` (`gemma4_e`, `241c50d8…`), the
E-series template, which opens no empty thought channel after the
generation prompt when thinking is off. Both catalogue entries force
`gemma4_e`. Turns are `<|turn>role\n…<turn|>\n`; thinking is a switch
(`<|think|>` in the system turn); reasoning is `<|channel>thought\n…<channel|>`
and is not kept in history. Generation stops on `<turn|>`, `<eos>`, or
`<|tool_response>`: tool calls are the template's own DSL, declarations in
the system turn and calls, results, and the follow-up inside one `model`
turn. Sampling defaults are the file's hint: temperature 1.0, top-p 0.95,
top-k 64, no penalties (`samplingDefaults`). A file whose template matches
neither digest is `UnsupportedPromptTemplate` until forced with
`--prompt-profile`.

## Images and audio

**Images** go through `gemma4v` (`vision.zig`): a 16-block SigLIP encoder
with 2-D NeoX RoPE and a 3×3 average pool, one token per 48×48 pixels in
raster order, at most 1,120 tokens. The E4B's and MedGemma 2's matrices
clamp their inputs and outputs (`Clamp`); the FFN gate binds as tanh-GELU
whether or not the file names it (MedGemma 2's records `clip.use_gelu`).
An image span is one causal prefill chunk (`prefillVision`;
[vision.md](../engine/vision.md)).

**Audio** is a user message's `input_audio` part
([api-chat.md](../guide/api-chat.md)) or `nuclis generate --audio`. The
encoder is the `gemma4a` conformer (`audio.zig`) shared with EmbeddingGemma
2 ([embeddinggemma.md](embeddinggemma.md), [audio.md](../engine/audio.md)):
log-mel frames, two strided 3×3 convolutions, 12 conformer blocks, one row
per 40 ms. Only the embedder's `mm.a.input_projection` (1,536 to 2,560)
differs from EmbeddingGemma 2's companion; MedGemma 2's encoder is
fine-tuned. A clip renders as `<|audio>`, one `<|audio|>` per encoder row
(25 a second, at most 750: 30 s, `max_seconds`), `<audio|>`; a longer clip
is refused, never cut. A message renders its images, then its clips, then
its text; the span is causal and runs through the same `prefillVision`. The
token cache keys each clip by its SHA-256 ([session.md](../engine/session.md)).

## Speculative decoding

The E4B's draft source is the `gemma4-assistant` companion (`draft.zig`):
four trained heads, one per proposed position, 256 wide, that read the
caches of the target's last sliding and last global layers and write
neither ([speculative-decoding.md](../engine/speculative-decoding.md)).
`model.bindDraft` refuses a head whose output width, KV heads, window, or
global RoPE factors differ from the target's (`DraftSourceMismatch`); a
requested draft length is capped at `max_draft_proposals` (7), the Metal
verify tile's eight rows less the seed.

## Code map

| File | Holds |
| --- | --- |
| `inference/src/families/gemma4/root.zig` | the family's surface |
| `inference/src/families/gemma4/model.zig` | `config_e4b`, `Config`, `Kind`, `kindOf`, `matrixEncoding`, `executableEncoding`, `unusedTensor`, `bind`, `bindDraft`, `attachDraft`, `family` (the chat registry entry), `inventoryDocumentE4b` |
| `inference/src/families/gemma4/cpu.zig` | `Runtime`: the CPU reference, one F32 cache per cache-owning layer, the draft `Head` |
| `inference/src/families/gemma4/gpu.zig` | `Plan`: one command buffer per token (`step`) or prompt chunk (`prefill`), `prefillVision` |
| `inference/src/families/gemma4/draft.zig` | the `gemma4-assistant` head binding (`config_e4b`, `Binding`) |
| `inference/src/families/gemma4/profile.zig`, `profile_e.zig` | the two prompt profiles, tool-call encode and decode |
| `inference/src/families/gemma4/vision.zig`, `vision_gpu.zig` | `gemma4v`: `bind`, the CPU `Runtime` (F64 accumulation), the Metal plan |
| `inference/src/families/gemma4/audio.zig`, `audio_gpu.zig` | `gemma4a`: `bind`, `Runtime`, `subsample`, `relativeKeys`, the Metal plan |
| `inference/src/families/gemma4/fixtures/` | the pinned files' tensor inventories (`gemma4-e4b.json`, `gemma4-e4b-mmproj.json`, `medgemma-2-mmproj.json`, `gemma4-head-e4b.json`) and the profile's evidence (`gemma4-text.json`, `gemma4_e-text.json`, `gemma4-tools.json`), read by the default tests with no download |

The tiny build (`config_tiny_e4b`: 12 layers of width 256, a 1,024-token
vocabulary, the second period reading layers 4 and 5) keeps the E4B's
kinds so the default tests run every path on both executors.

## Verification

<!-- gen:gates:gemma4 -->
| Gate | Tier | Model | Fixture |
| --- | --- | --- | --- |
| `gemma4-trace-cpu` | `full` | `gemma-4-e4b-qat` | `fixtures/gemma4/e4b-hello-comma.nutr` |
| `gemma4-trace-metal-f32` | `fast` | `gemma-4-e4b-qat` | `fixtures/gemma4/e4b-hello-comma.nutr` |
| `gemma4-trace-metal-f16` | `fast` | `gemma-4-e4b-qat` | `fixtures/gemma4/e4b-hello-comma.nutr` |
| `gemma4-generation-metal` | `fast` | `gemma-4-e4b-qat` | |
| `gemma4-generation-cpu` | `full` | `gemma-4-e4b-qat` | |
| `gemma4-media-metal-vision` | `fast` | `gemma-4-e4b-qat` | |
| `gemma4-media-cpu-vision` | `full` | `gemma-4-e4b-qat` | |
| `gemma4-media-metal-audio` | `fast` | `gemma-4-e4b-qat` | `fixtures/embeddinggemma/embeddinggemma-inputs` |
| `gemma4-media-metal-asr` | `fast` | `gemma-4-e4b-qat` | `fixtures/corpora/speech-corpus.json` |
| `gemma4-speculative-metal-draft-trace` | `fast` | `gemma-4-e4b-qat` | `inference/src/models/fixtures/gemma4-mtp-e4b` |
| `gemma4-speculative-cpu-draft-trace` | `full` | `gemma-4-e4b-qat` | `inference/src/models/fixtures/gemma4-mtp-e4b` |
| `gemma4-exact-vocabulary` | `fast` | `gemma-4-e4b-qat` | |
| `gemma4-perplexity-metal` | `fast` | `gemma-4-e4b-qat` | `fixtures/perplexity/gemma4-e4b-wikitext2-c512x8.json` |
| `gemma4-perplexity-metal-full` | `full` | `gemma-4-e4b-qat` | `fixtures/perplexity/gemma4-e4b-wikitext2-c512x8.json` |
| `gemma4-perplexity-metal-4k` | `full` | `gemma-4-e4b-qat` | `fixtures/perplexity/gemma4-e4b-wikitext2-c4096x4.json` |
| `gemma4-depth-metal-512` | `fast` | `gemma-4-e4b-qat` | `fixtures/runs/gemma4-e4b/prompt-512.json` |
| `gemma4-depth-metal-4k` | `fast` | `gemma-4-e4b-qat` | `fixtures/runs/gemma4-e4b/prompt-4096.json` |
| `gemma4-depth-metal-16k` | `full` | `gemma-4-e4b-qat` | `fixtures/runs/gemma4-e4b/prompt-16384.json` |
| `gemma4-depth-metal-32k` | `full` | `gemma-4-e4b-qat` | `fixtures/runs/gemma4-e4b/prompt-32639.json` |
| `gemma4-depth-metal-64k` | `full` | `gemma-4-e4b-qat` | `fixtures/runs/gemma4-e4b/prompt-65407.json` |
| `gemma4-exact-vocabulary-medgemma` | `fast` | `medgemma-2-e4b` | |
| `gemma4-trace-metal-f16-medgemma` | `fast` | `medgemma-2-e4b` | `fixtures/gemma4/medgemma-2-e4b-hello-comma.nutr` |
| `gemma4-perplexity-metal-medgemma` | `fast` | `medgemma-2-e4b` | `fixtures/perplexity/medgemma-2-e4b-wikitext2-c512x8.json` |
<!-- /gen -->

Run them with `make verify NAME=gemma4-*`; the `full` tier (CPU, full
perplexities, depths past 4,096) runs under `make verify-all`
([gates.md](../guide/gates.md)). `gemma4-trace-metal-f16` is the family's
representative gate.

- **Traces** compare three positions of every layer against a `.nutr`
  fixture: CPU and Metal F32 within 2e-3 max-abs and 1e-4 relative RMS,
  Metal with an F16 cache within 5e-2 and 2e-3. MedGemma 2's fixture is
  nuclis's own CPU trace, its F16 bound the E4B's.
- **Audio** feeds EmbeddingGemma 2's pinned clips through both projectors:
  the CPU rows before the embedder equal the twin's bit for bit, Metal
  against CPU within 2e-3 / 4e-5, then 11 greedy steps of a chat prompt
  against one prefill within 2e-2. The `asr` gate holds the word error rate
  over six speech-corpus clips (English, German, French, Spanish) at most
  5 % through `scripts/gate/wer.py`.
- **Depth** gates replay a pinned prompt at 512 to 65,407 tokens with the
  draft head on; the 64k one runs with a 65,536-token capacity.

Speed is recorded in [benchmarks.md](../benchmarks.md).

## Key decisions

- **One narrow shape.** The adapter binds the E4B and nothing else; a
  file with other keys is refused rather than run with guessed semantics.
- **Every cache at full capacity.** Sliding layers keep all rows, as the
  reference does; a ring layout is a session-layout change of its own.
- **Drafting stops at 32,768.** Past that depth drafting decodes slower
  than plain steps (`max_depth` in the catalogue's verdict).
- **MedGemma 2 is a catalogue row, not a family.** It shares the E4B's
  configuration and template byte for byte.

## Known limits

- The specialized prefill tiles round activations to half; Gemma's large
  activations make chunked prefill differ from per-token steps more than
  other families' (bounded, same greedy token).
- No gate pins a K-quant file of the E4B itself; MedGemma 2's is gated.
- The E4B does not report a speaker's tone from audio it transcribes
  correctly.
- MedGemma 2 ships no draft head, so it decodes without speculation.
