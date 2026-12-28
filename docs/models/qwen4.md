<!-- kind: reference -->
# Qwen4 35B-A3B

Qwen's hybrid sparse-attention mixture of experts
(`general.architecture = qwen4exp`), kind `chat`, and nuclis's **default
chat model**: catalogue entry `qwen4-35b-a3b`, role `default`, support
`verified`. 40 text layers plus an
embedded prediction block (block 40), four residual streams joined by
hyper-connections in place of layer norms, Gated DeltaNet on 30 layers and
Qwen Sparse Attention (QSA) with a lightning indexer on 10, a hashed n-gram
engram at block 1, and 256 routed experts (top 8) with a shared expert;
about 3B of 35B parameters are active a token.

| Pinned file | Role | Size |
| --- | --- | ---: |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | main, shard 1 | 25,096,552,544 B |
| `UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | main, shard 2 (the engram table) | 11,520,258,240 B |
| `mmproj-BF16.gguf` | mmproj (image input, [Qwen3-VL](qwen3vl.md)) | 902,822,144 B |

All from `unsloth/Qwen4-35B-A3B-GGUF` at commit `b068eecc`, digests in
`app/catalog.zig` ([catalogue.md](catalogue.md)). The two shards verify and
publish as one set. The entry forces the `qwen4` prompt profile; its draft
source is the prediction block inside shard 1, so there is no draft file.

## Architecture

The constants of `model.zig`; `bind` checks every `qwen4exp.*` key against
them and binds all 912 tensors by name, shape, and encoding:

| Fact | Value |
| --- | --- |
| Blocks | 41 stored (`blocks`): text layers 0–39 (`layers`) and the prediction block 40 (`mtp_block`) |
| Layer pattern | `il mod 4 = 3` is QSA (`isAttention`, 10 layers, and block 40); the other 30 are DeltaNet |
| Width, streams | 2,048 (`hidden`); 4 streams (`streams`), residual 8,192; hyper-connection rank 256; RMS ε 1e-6 |
| Attention | 16 Q over 2 KV heads of 256, output gate in `attn_q`; RoPE on 64 of 256 dims, base 1e7, three-axis sections `[11, 11, 10]` |
| Indexer | 4 heads of 128; 4-token blocks (`compress_ratio`); budget `top_k` 2,048 tokens = 512 blocks |
| Engram | block 1 (`engram_layer`); 16 heads of 128 (bigrams 0–7, trigrams 8–15); conv 4 taps, dilation 3 |
| DeltaNet | 16 K/Q groups and 32 V heads of 128 (inner 4,096); conv 4; sigmoid output gate |
| Experts | 256 routed + 1 shared, 512 wide, top-8 softmax renormalized, SwiGLU |
| Vocabulary | 248,320 (`gpt2`, `pre = qwen4`); EOS 248046, segment end 248044, image token 248056; untied `output` |
| Context | 1,048,576 declared |

### Forward pass

Every norm is `rms(x) · w` over the raw stored weight (the file stores the
`+1`-folded weights); grouped norms over 8,192 normalize each stream of
2,048 apart. `σ` is the logistic function.

1. **Embedding.** `x = E[t]`, unscaled, copied to the four streams `H`.
2. **Engram (block 1, before its attention read).** Exact 64-bit hash of
   the token and the two before it in its segment
   (`inference/src/cpu/engram.zig`, `rows`): bigram `(t₀·m₀) ⊕ (t₁·m₁)`,
   trigram that `⊕ (t₂·m₂)`, with `m` from `ple.layer_multipliers`; head
   `h`'s row is `offset[h] + mix mod size[h]` over 16 prime sizes summing
   to 160,003,086. A segment ends after token 248044, which also stands in
   for a missing predecessor; an image row hashes its placeholder 248056.
   The 16 gathered rows form `e`; `K = norm(ple_key · e)`, `V = ple_value ·
   e`, `Q = norm(H)`; per stream `s = Q·K / √2048`, `g = σ(sign(s) ·
   √max(|s|, 1e-6))`, `G = g·V`; then `C = silu(conv(norm(G)))`, depthwise
   causal with taps 0, −3, −6, −9 (its history does not reset); `H ← H + G + C`.
3. **Hyper-connections**, twice a layer (`hc_attn_*`, `hc_ffn_*`). Read:
   `Ĥ = norm(H)`, `w = silu(W_down Ĥ / 4)` (rank 256), `mix = σ(hc_up w)`,
   `u = ¼ Σ_c mix[c] ⊙ Ĥ[c]`. Write: `α = 2σ(W_inject Ĥ / 4)`, `H[c] ← H[c]
   + α[c] · y` (`inference/src/cpu/hyper.zig`).
4. **Gated DeltaNet.** `attn_qkv_gate` stacks q | k | v | z; causal conv
   with SiLU over q, k, v; L2-norm of each Q and K head; `β = σ(β_raw)`,
   `g = ssm_a · softplus(α + dt_bias)`; the delta rule at scale `1/√128`
   over the file's tiled V-head order; per-head norm gated by `σ(z)`;
   `ssm_out`.
5. **Sparse attention.** Per head `[q | gate]`; Q and K head norms, M-RoPE
   on dims 0–63; causal attention at scale 1/16 over the selected rows,
   gated by `σ(gate)`. The indexer's query is `q_norm(q_proj u)` rotated
   at the query's position; each complete 4-token block's key is the F32
   mean of its raw keys, normed and rotated at its first row. Score
   `(1/√128) Σ_h ReLU(q_h · k_b)`; the top 512 complete blocks (ties to
   the lower block) plus the trailing partial block. At 2,048 tokens or
   fewer every causal row is selected, so QSA equals dense attention.
6. **Experts.** Softmax over 256 router logits, top 8 renormalized; plus
   the shared expert scaled by `σ(ffn_gate_inp_shexp · u)`.
7. **Head.** `output_hc_*` reads the streams with no inject; `output`
   gives the logits.
8. **Prediction block (40).** `ê = enorm(E[t_next])`, `Ĥ = hnorm(H)` over
   the trunk's streams before `output_hc`; `eh_proj` packs
   `[fc_embedding | fc_hidden]`, so `H_mtp[c] = fc_e ê + fc_h Ĥ[c]`; block
   40 (QSA + experts) runs on it and `hc_head_*` collapses it to 2,048 for
   the shared `output`.

### Session state

61 regions (`cpu.layouts`): one per text layer (DeltaNet state: 3 × 8,192
conv history and a 32 × 128 × 128 matrix; or an attention cache of 512-wide
rows), the engram's 9 × 8,192 dilated history with its two prior ids
(stored `id + 1`) at region 40, 10 keys-only completed block-key regions
(32 slots per token: F32 for `f32`/`f16` caches, FP8 E4M3FN for `fp8_e4m3`), and
10 fixed 16-row F32 raw-key staging rings for the trailing partial block
and taped verify batches. A drafter adds block 40's block keys, staging ring, and cache
(`draftLayouts`, 64). The session is hybrid: `truncate` and `rewindTo`
refuse ([spec.md](../spec.md)). Both executors share the layout, so a
snapshot moves between them.

When `engine.kv_paging.mode` is `memory` or `ssd` (`--kv-paging`), the 10
trunk QSA layers replace their contiguous KV slots with an isolated paged
pool (`paged/`): packed `[4 K rows | 4 V rows]` pages (4 KiB in `fp8_e4m3`,
8 KiB in `f16`, 16 KiB in `f32`), a bounded GPU LRU pool
(`engine.kv_paging.cache_mb`), L-3 prefetch overlapped behind the 3
preceding DeltaNet layers via `MTLSharedEvent`, layer-L in-VRAM
reselection with an adaptive per-layer cache bonus, optional `.safetensors`
query-projection overlay, and layer-grouped prefill (10 groups of 4 layers
with sequential `ResidualStore` NVMe spill past 256 MiB). Block 40 stays
resident at the requested `kv` precision (~64 MiB at 64K, ~256 MiB at
256K, ~512 MiB at 512K with `--kv fp8_e4m3`) so drafting incurs zero SSD
stalls; `mode = off` allocates none of this state.

## Code map

All under `inference/src/families/qwen4/`:

| File | Holds |
| --- | --- |
| `model.zig` | the constants, `isAttention`, `executableEncoding`, `bind`, `Binding` (with `draft: ?Mtp`), vision spans (`addSpans`, `featureRow`) |
| `cpu.zig` | `Runtime`, the CPU reference: `step`, `prefill`, `prefillVision`, `verify`, `sparseAttention`, `indexQuery`, `blockKey`, `draftForward`, `commit`, `propose`; `layouts`, `draftLayouts` |
| `gpu.zig` | `Plan`: one command buffer per step and per chunk of 1,024 rows (`preferredChunk`), both through `recordLayers`; `verify`, `verifyGreedy`, `replayRows`, `commit`, `propose` |
| `paged/` | opt-in MFlashKV paged KV (`root.zig`, `config.zig`, `pool.zig`, `store.zig`, `cpu.zig`, `gpu.zig`, `prefill.zig`, `index_overlay.zig`); unused when `mode == off` |
| `profile.zig` | the prompt profile |

Shared CPU pieces: `inference/src/cpu/engram.zig`, `hyper.zig`,
`sparse.zig` ([cpu-reference.md](../engine/cpu-reference.md)).

**The engram stays off the GPU.** Shard 2 (11.52 GB) is never wrapped:
per row the plan hashes and decodes the 16 rows on the CPU into a shared
buffer before the command buffer runs; its mapping is advised random
access. Only shard 1 and the session are GPU-resident.

**Index-selected attention on Metal.** Each forward stores its rows' raw
index keys and finishes the blocks its rows complete; past the budget it
scores and selects on the GPU (ties to the lower block). A step reads its
list in the split decode pass; up to 16 rows the verify pass; longer
chunks a bit mask over the materialized body, or the verify pass in
slices deep in a session ([metal-kernels.md](../engine/metal-kernels.md)).

**Tokenizer and profile.** The splitter is the `qwen35` expression, which
`pre = qwen4` maps to ([tokenizer.md](../engine/tokenizer.md)); all 33
special tokens are typed control, so their spellings in user text
tokenize as text. The profile (`profile.zig`, template digest
`50383841…`, from `encoding_qwen4.py`, noted in `THIRD_PARTY_NOTICES.md`)
always opens with a system turn `Reasoning effort is set to <effort>.`
(tools inside it), offers efforts off, low, high, xhigh (`medium` maps to
`high`), ends the prompt with `<|im_start|>assistant\n<think>` (or
`<think></think>` at off), keeps every turn's reasoning, writes calls as
`<tool_call><function=NAME><parameter=KEY>`, and renders each result as its
own `tool` turn. Images are `<|vision_start|>`, one `<|image_pad|>` per
merged row, `<|vision_end|>`. Stops: `<|im_end|>`, `<|endoftext|>`.
Sampling (`samplingDefaults`): thinking 1.0 / top-p 0.95 / top-k 20; off
0.7 / 0.8 / 20 with presence 1.5.

**Images.** An image row's embedding is the projector's feature row,
copied to the four streams; the engram still hashes its placeholder, and
its rotary position is the span's three-axis one, for queries, keys,
index queries, and block keys alike ([vision.md](../engine/vision.md)).

## The prediction block as drafter

Block 40 drafts for the model itself, on by default. The verdict on shard
1's catalogue row: 2 drafts, the chain stops when the product of draft
probabilities falls under 0.3, at any depth. `nuclis generate
--speculative off` turns it off; `max_draft_proposals` is 7.

- At position `p` it reads `x_p` and the trunk's four-stream residual at
  `p − 1`; `commit` fills its caches from the target's rows.
- Chaining a second draft is nuclis's choice by measurement: the block
  takes the target's last residual plus every block residual since.
- On Metal a verify batch of up to 8 rows leaves the recurrent state as it
  was and tapes the DeltaNet and engram inputs; `replayRows` applies the
  accepted ones ([session.md](../engine/session.md),
  [speculative-decoding.md](../engine/speculative-decoding.md)). With
  `kv_paging` enabled, `verifyBatch` runs single-CB `MTLSharedEvent` L-3
  overlap, `replayRows` persists accepted blocks and rolls back rejected
  partial/complete blocks, and `prefillCommitDraft` streams block-40
  commits during Group 9 of layer-grouped prefill.

## Verification

<!-- gen:gates:qwen4 -->
| Gate | Template | Tier | Model |
| --- | --- | --- | --- |
| `qwen4-exact-vocabulary` | `exact` | `fast` | `qwen4-35b-a3b` |
| `qwen4-exact-modules` | `exact` | `full` | `qwen4-35b-a3b` |
| `qwen4-trace-cpu-f32` | `trace` | `full` | `qwen4-35b-a3b` |
| `qwen4-trace-metal-f32` | `trace` | `fast` | `qwen4-35b-a3b` |
| `qwen4-trace-metal-f16` | `trace` | `fast` | `qwen4-35b-a3b` |
| `qwen4-trace-metal-f32-long-history` | `trace` | `fast` | `qwen4-35b-a3b` |
| `qwen4-generation-metal` | `generation` | `fast` | `qwen4-35b-a3b` |
| `qwen4-media-metal-vision` | `media` | `fast` | `qwen4-35b-a3b` |
| `qwen4-media-cpu-vision` | `media` | `full` | `qwen4-35b-a3b` |
| `qwen4-speculative-metal-draft-trace` | `speculative` | `fast` | `qwen4-35b-a3b` |
| `qwen4-speculative-cpu-draft-trace` | `speculative` | `full` | `qwen4-35b-a3b` |
| `qwen4-speculative-metal` | `speculative` | `fast` | `qwen4-35b-a3b` |
| `qwen4-speculative-cpu` | `speculative` | `full` | `qwen4-35b-a3b` |
| `qwen4-speculative-metal-draft-stats` | `speculative` | `full` | `qwen4-35b-a3b` |
| `qwen4-depth-metal-512` | `depth` | `fast` | `qwen4-35b-a3b` |
| `qwen4-depth-metal-4k` | `depth` | `fast` | `qwen4-35b-a3b` |
| `qwen4-depth-metal-16k` | `depth` | `full` | `qwen4-35b-a3b` |
| `qwen4-depth-metal-32k` | `depth` | `full` | `qwen4-35b-a3b` |
| `qwen4-depth-metal-64k` | `depth` | `full` | `qwen4-35b-a3b` |
| `qwen4-perplexity-metal` | `perplexity` | `fast` | `qwen4-35b-a3b` |
| `qwen4-perplexity-metal-4k` | `perplexity` | `full` | `qwen4-35b-a3b` |
<!-- /gen -->

Run them with `make verify NAME=qwen4-*`; `make verify-all` adds the full
tier. The manifest is `inference/src/families/qwen4/verify.zon`; the media
gates take `mmproj-BF16.gguf` by path, and `qwen4-trace-metal-f16` is the
representative gate.

- `qwen4-exact-modules` holds the engram hash exactly and every float
  stage (engram, hyper-connections, router, DeltaNet slices, prediction
  input) to relative RMS 2e-5 against `fixtures/qwen4/modules`.
- The traces are the CPU reference's own runs, 3 positions of 40 layers at
  width 8,192: F32, and rounded to F16 as Metal's F16 cache stores it.
- `qwen4-trace-metal-f32-long-history` prefills 2,645 of 2,648 tokens on
  Metal past the selection budget, restores the session into the CPU
  reference, and steps the last three on both.
- Profile fixtures beside the code: `qwen4-text.json`, `qwen4-tools.json`,
  `qwen4-media.json`; header inventory `qwen4.json`.
- The tiny build (8 layers, `tiny_models`) runs this forward over two
  shards and past the selection budget in every `make check-gpu`.

Speed and memory: [benchmarks.md](../benchmarks.md).

## Key decisions and known limits

- **No Q8_0 cache.** `Plan.init` refuses `--kv q8_0`
  (`UnsupportedConfiguration`): Q8_0 keys and values move this model far
  more than F16 does. F32, F16 (default), and FP8 E4M3FN (`--kv fp8_e4m3`)
  are offered.
- **Router near-ties.** The 8th and 9th router logits often sit within
  1e-3, so the half-operand tiles' rounding can swap an expert, and a
  verify row may choose another token than a step would. The generic F32
  tiles agree; perplexity does not move, so the specialized tiles stay.
- **A deep trace cannot hold the bounds.** Past about 1,089 positions a
  near-tie sends Metal's and the CPU's histories apart, which is why the
  long gate restores one history into both.
- **Context.** The file declares 1,048,576 tokens; `max_capacity` is
  524,288 (verified up to 512K in RAM with `--kv fp8_e4m3` and SSD-paged
  with `--kv-paging ssd`); the automated gates cover up to 65,536.
