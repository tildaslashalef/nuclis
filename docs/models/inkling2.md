<!-- kind: reference -->
# Inkling 2 Mini

Thinking Machines' looped mixture of experts, kind `chat`: catalogue entry
`inkling-2-mini`, role `extra`, support `verified`. 24 stored blocks run as 48 layer applications, 128
experts (top 8) per block, sliding and global attention without RoPE, a
learned relative-position bias, short convolutions, and attention over the
depth in place of a plain residual stream.

| Pinned file | Role | Encoding | Size |
| --- | --- | --- | ---: |
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | main | F32, Q8_0, NVFP4, BF16 | 17,629,760,736 B |
| `mmproj-F16.gguf` | mmproj (image input) | F16 | 639,348,160 B |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | draft, variant `dspark` | Q8_0 | 503,889,952 B |

All three come from `unsloth/Inkling-2-Mini-GGUF` at commit `8078d149`;
`app/catalog.zig` holds the digests ([catalogue.md](catalogue.md)) and
forces the `inkling2` profile, effort `medium`, and a 2,048-token thinking
budget. `nuclis model pull inkling-2-mini --all` fetches all three.

## Architecture

From the file's `inkling2_loop.*` keys, each checked against the constants
in `model.zig` (`bind` rejects any other value with
`UnsupportedConfiguration`):

| Fact | Value |
| --- | --- |
| Width | 2,304 (`embedding`); every norm RMS with ε 1e-6 |
| Attention | 24 query over 8 KV heads of 128 on every application; no RoPE |
| Layout | 48 applications (`block_count`); sliding window 1,024; global where `il mod 6 = 5` (`isGlobal`) |
| Loop | the core, stored 6 to 17 (`core_start`, `core_end`), runs `loops` = 3 times; controller rank 64 (`gate_rank`) |
| Application → stored | `il < 6` → `il`; `6 ≤ il < 42` → `6 + (il − 6) mod 12`; `il ≥ 42` → `il − 24` (`storedBlock`) |
| Depth mix | blocks of 6 (`residual_span`) |
| Relative bias | 16 coefficients a head (`relative_length`), extent 1,024; clip 8 |
| Clips, scales | `qk_clip` 22.627 (16√2); log scale floor 8,192, α 0.1 |
| Short convolution | 4 taps (`conv_taps`), history 3 rows |
| Experts | 128, top 8, 1,152 wide; F32 router, sigmoid gating with a selection bias; weights scale 8 |
| Activation | SITU, β 4, linear β 25 |
| Head | untied `output`, soft cap 30; 201,024 rows (`padded_vocabulary`), the first 200,058 the vocabulary |
| Context | 1,048,576 declared (`context_length`) |

### Forward pass

Notation: `rms(x) = x / √(mean(x²) + 1e-6)`; `σ` the logistic function;
`c = 1/√128`. Application `il` reads stored block `ip = storedBlock(il)`.

1. **Embedding.** `x = rms(E[t]) · token_embd_norm` for a token row; an
   image row enters as the projector's feature row. No √width factor.
2. **Depth mix.** `mix(S, Q)` attends over the closed blocks and the
   current partial `cur`: keys and values `K = rms(S)` (no gain); each
   query row `q` gives `Σ_s softmax_s(q·K_s / √2304) · K_s`.
3. **Attention inputs.** For `il > 0`, `in = mix(blocks ∪ {cur},
   attn_res_query)` (one row, or three on a global block); `blk.0` reads
   `cur`. In loop passes 2 and 3 each input first passes the loop
   controller (item 6). A sliding block applies `attn_norm`, a global one
   `attn_{q,k,v}_inp_norm`.
4. **Attention.** `q = Wq in_q`, `k = conv(Wk in_k)`, `v = conv(Wv in_v)`,
   `r = Wrel in_q`, `g = Wgate in_q`, `t = Wsink in_q`; a global block adds
   input-dependent taps `Wk_conv_proj`, `Wv_conv_proj` (8 heads × 4).
   - Short convolution per channel: `(x[τ] + Σ w[i]·x[τ−3+i] + Σ
     δ[h][j]·x[τ−j]) / √(n + 1)`, `n` = 4 static taps, 8 with dynamic ones.
   - Clips: `clip(x, a) = x · min(1, a / (‖x‖ + 1e-6))` on `q ⊙
     attn_q_clip` and `k` at 22.627, on `r ⊙ attn_rel_clip` at 8; then
     `v ← rms(v)` per head.
   - Global blocks scale `q` and `r` by `1 + 0.1·ln(max(1, (pos + 1)/8192))`.
   - Scores `c·q·k + r·B[:, d]` for distance `0 ≤ d < 1024`; causal; a
     sliding block also masks `d ≥ 1024`. The softmax has a sink, `exp(t_h)`
     in its denominator, which takes mass and contributes no value.
   - Output `(p·V) ⊙ σ(g)`, then `Wo` and the post-convolution.
5. **Residuals.** At a block start (`ip mod 6 = 0`) `cur` joins `blocks`
   and `cur ← a`; otherwise `cur ← cur + a`. The FFN input is `rms(mix(…,
   ffn_res_query)) · ffn_norm`, and its output passes `ffn_post_conv`.
6. **The loop.** Before passes 2 and 3 the previous pass's core blocks
   form a bank; `blocks` and `cur` return to the prelude's. Each core block
   reads four messages (q, k, v, ffn) by mixing the bank with its
   `loop_msg_query` rows (`loopQueries`), and its controller computes
   `h = Wdown [rms(x); rms(msg)]`, `x ← (1 − tanh(Wforget h)) ⊙ x +
   tanh(Wgain h) ⊙ msg`.
7. **Experts.** Top 8 of `σ(z) + exp_probs_b`; weights `σ(z_e)` over their
   sum plus 1e-20, times 8. Each expert: `SITU(g, u) = 4·tanh(g/4)·σ(g) ·
   25·tanh(u/25)` over the stacked gate and up rows, then down; stored 0–19
   carry per-expert F32 scales.
8. **Head.** `rms(mix(…, output_res_query)) · output_norm`, then
   `30·tanh(Wout y / 30)`, the first 200,058 logits kept.

### Session state

- 48 KV caches, one per application: 8 full, 40 windowed at 1,024.
- When `engine.kv_paging.mode` is `memory` or `ssd` (`--kv-paging`), the 8
  global applications (`il mod 6 = 5`) move out of contiguous `Session`
  memory into isolated paged KV pools (`paged/`): 16-token `[K | V]` pages
  (32 KiB in `fp8_e4m3`, 64 KiB in `f16`, 128 KiB in `f32`; `q8_0` and
  `index_overlay` are refused), training-free `[K_min | K_max]` block-key
  summaries with Quest upper-bound scoring relative to per-head attention
  sinks (`budget` 512 blocks = 8,192 tokens: 2 initial + 446 selected + 64
  recent blocks covering 100% of `relative_extent = 1,024`), bounded GPU
  LRU pools (`engine.kv_paging.cache_mb`), single-CB `MTLSharedEvent` L-3
  prefetch overlapped behind two sliding MoE layers (`L - 2`, `L - 1`),
  layer-grouped prefill across the 8 six-layer groups with rotating
  `ResidualStore` planes, and DSpark `replayRows` / `recoverCommitPropose`
  verify settlement. Default runs (`mode = off`) allocate no paged state.
- Per application a recurrent region: the convolution history, 3 rows of
  6,656 F32 channels (K, V, attention output, FFN output; `cpu.layouts`).
  Attention layer `il`, recurrent layer `48 + il`.
- The session is hybrid ([spec.md](../spec.md)): `truncate` and `rewindTo`
  refuse; a rewind restores a checkpoint. The depth residual is rebuilt
  from each token and is never session state.

## Files and encodings

744 tensors; `executableEncoding` accepts F32, Q8_0, BF16, and NVFP4
(type id 40), none Q4_K despite the file name:

| Encoding | What |
| --- | --- |
| F32 | norms, router, depth and loop queries, conv taps, relative tables and clips, loop controllers, expert scales |
| Q8_0 | every projection, `token_embd`, `output`, the experts of stored 20–23 |
| NVFP4 | the experts of stored 0–19, each with an F32 `ffn_{gate_up,down}_exps.scale` |
| BF16 | `attn_sink_proj`, `attn_{k,v}_conv_proj` |

An NVFP4 block is 64 values in 36 bytes: four UE4M3 scales, then 32 bytes
of E2M1 codes ([quantization.md](../engine/quantization.md)).

**Tokenizer.** `gpt2` with `pre = inkling2`: 200,058 tokens, EOS and EOT
200006, padding 199999, no BOS. The splitter is the checkpoint's own
expression with Unicode letter classes
(`inference/src/text/tokenizer/o200k.zig`;
[tokenizer.md](../engine/tokenizer.md)).

**Prompt profile** (`profile.zig`, template digest `53a9035f…`). Messages
are `<role><content-type>…<|end_message|>`; a model turn ends with
`<|content_model_end_sampling|>`. There is no generation prompt: the
model writes `<|message_model|>` before each segment and the content type
routes it. Effort is a system message first (`effortLevel`: off `0`, low
`0.2`, medium `0.7`, high `0.9`, xhigh `0.99`). Tools are one JSON array in
a system message; a call is `<|content_invoke_tool_json|>` JSON with sorted
keys. An image is one `<|unused_200054|>` per merged row. Sampling:
temperature 1, top-k 0, top-p 1, min-p 0.

## The DSpark drafter

`draft.zig` binds the companion (recognised by its Markov head, by
content, `isDspark`, not by its header's architecture name) onto the
target through `attachDraft`; any other draft file is
`DraftSourceMismatch`.

- Three blocks at width 2,304, FFN 9,216, 24 over 8 heads of 128, RoPE base
  1e6; blocks 0 and 2 slide over 1,025 rows, block 1 is global.
- Context taps: the target's `cur` entering applications 5, 23, and 41,
  and the head's normed input (`target_layers`), mixed by `mixTaps`.
- An 8-row block `[anchor, mask × 7]` gives up to 7 proposals; a gated
  recurrent Markov head (rank 256, `markovStep`) adds a full-vocabulary
  bias per position, chained from the token chosen before it.
- It shares the target's token embedding and output head; its three
  caches are session layouts after the target's, so a rewind covers them.

The verdict in `app/catalog.zig`: on, 3 drafts, the chain stops when the
product of draft probabilities falls under 0.4, up to 32,768 context
tokens. `nuclis generate --speculative off` turns it off. Equations:
[speculative-decoding.md](../engine/speculative-decoding.md).

## Code map

All under `inference/src/families/inkling2/` (`root.zig` re-exports each):

| File | Holds |
| --- | --- |
| `model.zig` | the constants, `storedBlock`, `isGlobal`, `bind`, `Binding`, `attachDraft`, `family` (the chat registry entry) |
| `cpu.zig` | `Runtime`, the CPU reference: `step`, `prefill`, `prefillVision`, `verify`, `verifyGreedy`, `layouts` |
| `gpu.zig` | `Plan`, the Metal plan: one command buffer per step or chunk of 1,024 rows (`preferredChunk`), `replayRows`, `recoverCommitPropose` |
| `draft.zig`, `draft_cpu.zig`, `draft_gpu.zig` | the DSpark binding, its CPU reference `Draft`, and its Metal `Draft` |
| `profile.zig` | the prompt profile: `render`, `prefix`, `parseTool`, `samplingDefaults` |
| `vision.zig`, `vision_gpu.zig` | the `inkling2v` projector: `bind`, `Runtime`, `Plan` |
| `paged/` | isolated paged KV executor (`config.zig`, `cpu.zig`, `gpu.zig`, `prefill.zig`, `root.zig`) |

A Metal verify batch tapes its rows' convolution inputs for `replayRows`
([session.md](../engine/session.md), [metal-kernels.md](../engine/metal-kernels.md)).

**The projector** (`clip.projector_type = inkling2v`, separate from
[Qwen3-VL](qwen3vl.md), whose binder types it reuses): 23 pre-LayerNorm
blocks at width 1,024 (16 heads of 64, FFN 4,096) over 20-pixel patches,
a class token, a 32×32 learned position table resized to the grid, 2D
RoPE, layer scale on both branches, then a 2×2 merge into a two-layer MLP
at 2,304. Images are padded, never resized, to a multiple of 40 pixels,
1 to 4,096 tokens ([vision.md](../engine/vision.md)).

## Verification

<!-- gen:gates:inkling2 -->
| Gate | Template | Tier | Model |
| --- | --- | --- | --- |
| `inkling2-exact-vocabulary` | `exact` | `fast` | `inkling-2-mini` |
| `inkling2-trace-cpu` | `trace` | `full` | `inkling-2-mini` |
| `inkling2-trace-cpu-f16` | `trace` | `full` | `inkling-2-mini` |
| `inkling2-trace-cpu-q8_0` | `trace` | `full` | `inkling-2-mini` |
| `inkling2-trace-metal-f32` | `trace` | `fast` | `inkling-2-mini` |
| `inkling2-trace-metal-f16` | `trace` | `fast` | `inkling-2-mini` |
| `inkling2-trace-metal-q8_0` | `trace` | `fast` | `inkling-2-mini` |
| `inkling2-speculative-cpu-dspark-trace` | `speculative` | `full` | `inkling-2-mini` |
| `inkling2-speculative-metal-dspark-trace` | `speculative` | `fast` | `inkling-2-mini` |
| `inkling2-speculative-metal-dspark-trace-generic` | `speculative` | `fast` | `inkling-2-mini` |
| `inkling2-speculative-cpu-dspark` | `speculative` | `full` | `inkling-2-mini` |
| `inkling2-speculative-metal-dspark` | `speculative` | `fast` | `inkling-2-mini` |
| `inkling2-generation-metal` | `generation` | `fast` | `inkling-2-mini` |
| `inkling2-perplexity-metal` | `perplexity` | `fast` | `inkling-2-mini` |
| `inkling2-media-metal-vision` | `media` | `fast` | `inkling-2-mini` |
| `inkling2-media-cpu-vision` | `media` | `full` | `inkling-2-mini` |
<!-- /gen -->

Run them with `make verify NAME=inkling2-*`; `make verify-all` runs the
full tier too. The manifest is `inference/src/families/inkling2/verify.zon`;
the speculative gates take the DSpark file and the media gates
`mmproj-F16.gguf` by path. `inkling2-trace-metal-q8_0` is the
representative gate a shared-engine change selects.

- The trace fixtures are the CPU reference's own runs, 8 positions of 48
  layers at width 2,304: F32, and with its cache rounded to F16 and to
  Q8_0, so each Metal cache precision is held to the CPU rounded alike
  (the Q8_0 bound is wider, 0.5 / 1e-2: a last-place difference flips a
  code at application 11).
- Profile fixtures beside the code: `inkling2-text.json`,
  `inkling2-tools.json`, `inkling2-media.json`; header inventories
  `inkling2-q4_k_xl.json`, `inkling2-mmproj.json`,
  `dspark-inkling2-q8_0.json`, all in the family's own `fixtures`
  directory.
- The tiny build (`tiny_models`) keeps the schedule's shape at 24
  applications over 18 stored blocks; `make check-gpu` holds Metal to the
  CPU on it with no download.

Speed and memory: [benchmarks.md](../benchmarks.md).

## Key decisions and known limits

- **Only `inkling2_loop` binds.** The Hub's first encoding (`inkling2`, 48
  applications stored flat) is refused.
- **nuclis is its own reference.** The file was trained in NVFP4 and the
  rest requantized to Q8_0 by the converter, so it is validated against the
  CPU reference, not an external one.
- **The drafter stops at 32,768 tokens**: deeper, agent sessions measured
  no gain. The verdict lives in the catalogue, not the code.
- **Context.** The file declares 1,048,576 tokens; the KV cache costs 4 KiB
  a token per application at F16, so the Mac's memory bounds it first.
