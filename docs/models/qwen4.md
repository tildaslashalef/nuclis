<!-- kind: card -->
# Qwen4 35B-A3B

Qwen's hybrid sparse-attention mixture of experts (`general.architecture = qwen4exp`), a new family (`nuclis model inspect --against qwen3.8-27b` reports another architecture): 40 text layers plus one embedded MTP head (block 40), four-stream hyper-connections (Gated Residual) in place of layer norms, Qwen Sparse Attention (QSA) with a 4-token-block lightning indexer, a single-layer hashed n-gram engram (PLE) in a second GGUF shard, Gated DeltaNet with fused packing and a sigmoid output gate, and 256 routed experts (top 8) with a shared expert. Pinned two-shard GGUF (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-Q4_K_XL`, 36.24 GB across 2 shards) and BF16 vision projector (`mmproj-BF16.gguf`, 902.8 MB): commits and digests in [the catalogue record](../benchmarks/record/catalogue.md#pinned-commits-and-digests-2026-09-11), directory inventories in [qwen4.json](../../inference/src/models/fixtures/qwen4.json) and [qwen4-mmproj.json](../../inference/src/vision/fixtures/qwen4-mmproj.json).

Catalogue entry `qwen4-35b-a3b`, the default chat model; its perplexity references and speed are in [§ Numbers](#numbers).

## Architecture

From the 39 `qwen4exp.*` metadata keys (largest array length 41, within `gguf.retained_array_items = 64`) and `mmproj-BF16.gguf`:

| Fact | Value |
| --- | --- |
| Blocks | 41 stored: 40 text layers (`0–39`) plus block 40 (MTP head); schedule `A · B · (A C A A) × 9 · A · C · D` (`A` DeltaNet, `B` Engram + DeltaNet, `C` QSA, `D` MTP) |
| Layer pattern | `i mod 4 = 3` (10 layers) and block 40 are QSA (`compress_ratios = 4`); the other 30 are DeltaNet (`recurrent_layers = true`) |
| Width & HC | embedding 2,048; 4 residual streams (`hyper_connection.count = 4`, width 8,192), bottleneck rank 256; RMS ε 1e-6 |
| Sparse attention | 16 Q / 2 KV heads of 256; output gate in `attn_q`; RoPE 64/256 dims, base 1e7, interleaved M-RoPE `[11, 11, 10, 0]` |
| Indexer (QSA) | 4 Q / 1 KV head of 128 (`indexer.{q,k}_proj` BF16); 4-token compressed blocks (`compress_ratios = 4`); budget `top_k = 2,048` |
| Engram (PLE) | block 1 (`ple.layers = [1]`, card "layer 2"); `ngram_size = 3`, `heads_per_ngram = 8` (16 heads × 128 = 2,048); conv kernel 4, dilation 3 |
| DeltaNet | inner 4,096, state 128, 16 K/Q groups, 32 V/time-step heads, conv kernel 4, **sigmoid** output gate (`output_gate_type = sigmoid`) |
| Experts | 256 routed + 1 shared per layer, width 512, top-8 softmax router (renormalized), SwiGLU |
| Vocabulary | 248,320 tokens (`gpt2` / `qwen4`, 247,587 merges); EOS 248046, pad 248044, no BOS; untied `output.weight` |
| Context | 1,048,576 declared |
| Vision projector | `clip` / `qwen3vl_merger`: 27 blocks, width 1,152, FFN 4,304, 16 heads, patch 16, merge 2, `projection_dim = 2,048`, no deepstack |

## Forward pass

The new architectural pieces below — engram hash and block-1 PLE, block-0 HC read/write and `output_hc`, layer-3 indexer and sparse attention, block-0 router and shared gate, block-0 DeltaNet fused projection slices, and block-40 MTP input fusion and `hc_head` — are pinned in F32 under `tests/fixtures/qwen4-modules/` (`scripts/fixtures/qwen4-modules.py`, upstream `transformers` `5.26.0.dev0` @ `cff9901bbfb5`, 2026-12-06), with DeltaNet V-head tiling and norm `+1` folding cross-checked directly against `Qwen/Qwen4-35B-A3B` BF16 safetensors.

Notation: `rms(x) = x / √(mean(x²) + 1e-6)`; `σ` is sigmoid. The GGUF stores `+1`-folded F32 weights for every `Qwen4MoeTextRMSNorm` (`hc_*_norm`, `output_hc_norm`, `ple_norm_*`, `indexer.{q,k}_norm`, `attn_{q,k}_norm`, `nextn.{enorm,hnorm,hc_head_norm}`) and raw weights for `ssm_norm`, so every norm computes `rms(x) · w` over the **raw** stored GGUF weight. Grouped norms (`hc_*_norm`, `output_hc_norm`, `ple_norm_*`, `nextn.hnorm`, `nextn.hc_head_norm`, length 8,192) apply `rms` independently to each of the 4 streams of 2,048 before multiplying by `w`.

1. **Embedding.** `x = E[t] ∈ ℝ²⁰⁴⁸` (unscaled; `token_embd.weight` IQ4_NL), replicated across the 4 streams: `H = [x, x, x, x] ∈ ℝ⁴ˣ²⁰⁴⁸`.
2. **Engram (block 1 only, before `attn_hyper_connection`).**
   - **Hash (exact 64-bit integer arithmetic).** Maintain the last 2 token ids (`ngram_size − 1`), initialized to `[248044, 248044]` (`ple.eos_token_id`). A segment resets **after** `248044` (a token at `248044` still hashes with its preceding segment; the next position starts a fresh segment, substituting `248044` for any shift crossing the start or a prior `248044`). Image positions keep `ple.image_token_id = 248056` and hash identically to text tokens. Let `(t₀, t₁, t₂)` be the shifted ids at offsets `(0, 1, 2)` and `m = ple.layer_multipliers = [23703573157769, 20109073645365, 8052911324071]`. Every product `tⱼ · mⱼ < 5.9×10¹⁸ < 2⁶³−1` (no overflow; identical in `u64` and `i64`):
     - bigrams (heads `h = 0..7`): `mix₂ = (t₀·m₀) ⊕ (t₁·m₁)`;
     - trigrams (heads `h = 8..15`): `mix₃ = (t₀·m₀) ⊕ (t₁·m₁) ⊕ (t₂·m₂)`;
     - table row: `row[h] = head_offsets[h] + (mixₙ mod head_vocab_sizes[h])`, where `head_vocab_sizes` are 16 primes `10,000,019..10,000,339` (sum `160,003,086`) and `head_offsets` their running sums.
   - **Lookup, gate, and dilated conv.** Gather 16 rows of 128 from shard 2 (`per_layer_token_embd.weight`, IQ4_NL) in head order → `e ∈ ℝ²⁰⁴⁸`. Compute `K = ple_norm_key(ple_key · e) ∈ ℝ⁴ˣ²⁰⁴⁸`, `V = ple_value · e ∈ ℝ²⁰⁴⁸` (shared across streams), `Q = ple_norm_query(H) ∈ ℝ⁴ˣ²⁰⁴⁸`. Per stream `c ∈ 0..3`:
     - `s_c = (Q[c] · K[c]) / √2048`, `g_c = σ(sign(s_c) · √max(|s_c|, 1e-6))`, `G[c] = g_c · V`.
     - `C = silu(conv1d(ple_norm_conv(G), ple_conv1d))` — depthwise causal 1D conv (`ple_conv1d` F16 `4 × 8192`) with **kernel 4 and dilation 3** (taps at offsets `0, −3, −6, −9`; confirmed not to reset on EOS, step-decode parity `2.38e-6`).
     - Inject directly into the 4 streams: `H ← H + G + C`.
3. **Hyper-connections (Gated Residual, twice per layer: `hc_attn_*`, `hc_ffn_*`).** No `attn_norm`, `post_attention_norm`, or `output_norm`. Each fused `hc_*_down_inject` (`8192 × 260`) stacks rows `[W_down (256) | W_inject (4)]`:
   - **Read (4 streams → layer input):** `Ĥ = hc_norm(H)`, `w_down = silu((W_down · Ĥ) / 4) ∈ ℝ²⁵⁶`, `w_mix = σ(hc_up · w_down) ∈ ℝ⁴ˣ²⁰⁴⁸`, `u = (1/4) ∑_{c=0..3} (w_mix[c] ⊙ Ĥ[c]) ∈ ℝ²⁰⁴⁸`.
   - **Write (layer output `y` → 4 streams):** `α = 2 · σ((W_inject · Ĥ) / 4) ∈ ℝ⁴`; `H'[c] = H[c] + α[c] · y` (added to unnormalized `H`).
4. **Gated DeltaNet (`i mod 4 ≠ 3`, 30 layers).** `attn_qkv_gate` (`2048 × 12288`) stacks `[q(0:2048) | k(2048:4096) | v(4096:8192) | z(8192:12288)]`; `ssm_beta_alpha` (`2048 × 64`) stacks `[β(0:32) | α(32:64)]`. Causal depthwise `ssm_conv1d` (kernel 4, dilation 1, `SiLU`) runs on `qkv`, then L2-norm (`ε = 1e-6`) on each 128-wide Q and K head, `β = σ(β_raw)`, `g = ssm_a · softplus(α + ssm_dt.bias)` (`ssm_a` stores `−exp(A_log)`), delta recurrence with `scale = 1/√128` and GGUF tiled V-head order `gguf_vh = (hf_vh mod 2)·16 + ⌊hf_vh/2⌋` (`kh = gguf_vh mod 16`, confirmed across `v`, `z`, `β`, `α`, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d[4096:8192]`, and `ssm_out` columns), per-head `ssm_norm` gated by **`σ(z)`** (not `silu(z)` as in Qwen3.8), then `ssm_out`.
5. **Qwen Sparse Attention (`i mod 4 = 3`, 10 layers + block 40).**
   - **Main attention.** `attn_q` (`2048 × 8192`) interleaves per head `[q_h(256), gate_h(256)]`; `attn_k`/`attn_v` (`2048 × 512`). Per-head `attn_q_norm` and `attn_k_norm`, then split-half interleaved M-RoPE on dims `0..63` (base `1e7`, sections `[11, 11, 10, 0]`, dims `64..255` unrotated). Causal attention at scale `1/16` over the selected indices below, gated by `σ(gate_h)`, then `attn_output`.
   - **Indexer.** Queries: `q_idx = indexer.q_norm(indexer.q_proj · u)` (4 × 128), then the same 64-dim M-RoPE at query position `t`. Keys: raw `k_raw = indexer.k_proj · u ∈ ℝ¹²⁸` (no norm or RoPE yet) are grouped into non-overlapping 4-token blocks `[4b..4b+3]`; each complete block forms one stored index key by F32 mean of its 4 raw keys → `indexer.k_norm` → M-RoPE at the block's first token position (`4b`, retaining the first token's 3D `(T,H,W)` coordinates for multimodal inputs).
   - **Selection.** For complete block `b < ⌊(t+1)/4⌋`, `score(t, b) = (1/√128) ∑_{h=0..3} ReLU(q_idx[t, h] · k_block[b])` in F32 (equal head weights). Select the top 512 (`top_k / 4`) complete blocks with deterministic **lowest-block-index-first** tie-breaking (matching `select_topk_indices(..., deterministic=True)`) and **always append the incomplete trailing block** (`4·⌊(t+1)/4⌋ .. t`, 0–3 tokens, outside the 2,048 budget; up to 2,051 tokens). There is no separate local window: when `(t+1) mod 4 = 0`, the query's own block is complete and competes in top-512. For context `≤ 2,048` (up to `2,051`), every causal token is selected, so QSA equals dense causal attention (confirmed at pos 500: exact causal mask, max diff `2.15e-6`).
6. **Experts (every layer).** Router `z = ffn_gate_inp · u` (F32, 256) → F32 softmax → top 8, **renormalized** to sum to 1 (`norm_topk_prob = true`). Each chosen expert computes `W_down[e] · (silu(W_gate[e] · u) ⊙ W_up[e] · u)`. Shared expert `W_down_sh · (silu(W_gate_sh · u) ⊙ W_up_sh · u)` is scaled by `σ(ffn_gate_inp_shexp · u)` and added to the weighted expert sum.
7. **Output head.** `output_hc_{norm,down,up}` runs the hyper-connection read with no inject branch (`H → u_final ∈ ℝ²⁰⁴⁸`), then `logits = output.weight · u_final`.
8. **MTP (block 40, confirmed).** Takes `ê = nextn.enorm(E[t_next])` (2,048) and `Ĥ = nextn.hnorm(H_trunk)` (grouped, over the 4-stream trunk residual before `output_hc`). `nextn.eh_proj` (`4096 × 2048`) packs `[fc_embedding(0:2048) | fc_hidden(2048:4096)]` along input columns (verified against `Qwen/Qwen4-35B-A3B` BF16 safetensors, cosine `0.9993` / `0.9992`) and projects each stream `c ∈ 0..3`: `H_mtp[c] = fc_embedding · ê + fc_hidden · Ĥ[c]`. Block 40 (QSA + MoE) runs on `H_mtp`, then grouped `nextn.hc_head_{norm,down,up}` collapses the 4 streams to 2,048 for the shared `output.weight`. How drafting chains it: [§ Drafter](#drafter).

### Session state

Hybrid session (`truncate` and `rewindTo` refuse; [spec § 5.4](../spec.md#54-session-contract)). Sizes at 65,536 tokens (F16 caches, F32 recurrent states):

| Region | Layers | Geometry | At 65,536 tokens |
| --- | ---: | --- | ---: |
| Attention KV (F16) | 10 (+1 MTP) | 2 KV heads × 256 × K,V (2,048 B/tok/layer) | 1.342 GB (1.476 GB with MTP) |
| Indexer keys (F32) | 10 (+1 MTP) | 1 × 128 raw key per token plus a quarter of its block's finished key, 32 floats (640 B/tok/layer), on both backends | 419.4 MB (461.4 MB with MTP) |
| DeltaNet matrix + conv (F32) | 30 | 32 × 128 × 128 matrix + 3 × 8,192 conv history | 62.9 MB + 2.95 MB |
| Engram conv + ids (F32) | 1 (block 1) | **9 × 8,192** dilated conv history (`(4−1)×3`) + 2 token ids | 295 KB |

## CPU reference

[qwen4.zig](../../inference/src/models/qwen4.zig) binds the set: every `qwen4exp.*` key against the pinned configuration (per-layer arrays, the engram's offsets as running sums of its sizes, the table's rows as that sum rounded up to 512) and all 912 tensors by name, shape, and encoding, each departure a typed rejection. [qwen4_runtime.zig](../../inference/src/models/qwen4_runtime.zig) runs the forward above over `cpu.hyper` and `cpu.engram` ([cpu-reference.md](../engine/cpu-reference.md)), the DeltaNet and attention primitives, and the gathered experts. With `--kv f16` or `q8_0` the runtime rounds each attention key and value row as a GPU cache of that precision stores it (`cache_rounding`), the reference the Metal F16 cache is held to. The tiny variant `qwen4` ([§ Tiny models](README.md#tiny-models)) runs this forward in every `zig build test`, over two shards and past the selection budget.

- **Sparse attention** stores each token's raw index key (`indexer.k_proj · u`, 128 floats) in a keys-only session region and, once a query has more than 512 complete blocks, pools each block's four keys, normalizes and rotates them at the block's first row, scores them (dot products and the head sum in F64, rounded once to F32, so an F32 implementation may order a near-tie differently), and attends over the 512 chosen blocks and the trailing partial block, gathered in ascending row order ([`cpu.sparse`](../../inference/src/backends/cpu/sparse.zig)). Below that every causal row is selected, so it attends densely without scoring.
- **Block keys live in the session.** The forward that writes a block's last row (`4b + 3`) pools, normalizes, and rotates the block's key and stores its 128 floats in the value slots of rows `4b..4b+3`, in every phase, dense included; a query at row `t` reads only the blocks below `⌊(t+1)/4⌋`, all finished. Rewinds, snapshots, and restores move them as plain rows, and the slots of an incomplete block are unread until it completes, so a forward abandoned mid-block leaves nothing observed behind. Both backends write the same layout, so a snapshot moves between them; Metal's keys are its own F32 arithmetic, not the CPU's bits, which can reorder a near-tie in the selection.
- **Session layout:** 51 regions. Layers `i mod 4 ≠ 3` hold DeltaNet state (3 × 8,192 conv history, 32 × 128 × 128 matrix), the other ten an attention cache of 512-wide rows; region 40 is the engram's 9 × 8,192 dilated conv history with its two prior token ids in the matrix slot, stored as `id + 1` so a reset's zeros mean an empty segment; regions 41–50 are the ten attention layers' index keys, 128 raw floats per row and 32 value slots per row that hold the finished block keys. With the drafter, regions 51 and 52 are block 40's index keys and its KV cache.
- **Trace rows** are the whole four-stream residual after each layer (8,192 floats), so `qwen4-trace-cpu` compares with `--embedding 8192`.

**Validated (2026-12-12, on `d517dbc` with this reference).** `qwen4-modules-cpu` passes every stage against the pinned fixtures: hash rows exactly (four sequences, and ten positions across the end-of-text reset), the router's top-8 ids exactly and in order, every float stage within relative RMS 1.1e-6 (bound 2e-5): engram gather, value, gates, conv, and residual; both hyper-connection reads and writes and the output head's read; the DeltaNet slices; and the MTP input (`enorm`, ungrouped `hnorm`, `eh_proj` per stream, `hc_head`). Greedy on the CPU, `The capital of France is` continues ` Paris. The capital of Germany`, and `Hello,` at effort `off` answers `Hey`; that run's first three positions and logits are `tests/fixtures/qwen4-chat/`, the payload of `qwen4-trace-cpu`. Layer 3's indexer and sparse attention over 3,000 rows match too: the selected blocks at five probes exactly (ties to the lower block), block keys, scores, and index queries (text and three-axis positions) within relative RMS 4.1e-6, the attention output within 2.0e-6. `tests/fixtures/qwen4-long/` pins the last three positions and logits of a 2,648-token prompt (662 complete blocks at the last row, 150 past the budget; greedy next token `I`). Its prompt is `qwen4-long-history-metal`'s; its traces show where Metal and the CPU part ([§ Metal](#metal)).

**Cost (measured 2026-12-12; M4 Pro, 12 cores, ReleaseFast, F32 cache, warm page cache, two runs).** A decode step takes 0.16–0.19 s; opening the set and the 25-token chat prompt, 10.7 s.

## Metal

[qwen4_metal.zig](../../inference/src/models/qwen4_metal.zig) runs the CPU reference's schedule as one command buffer per token and per prompt chunk; a step is a chunk of one row, so both paths share `recordLayers`. What each piece reuses, and the kernels it adds, is in [metal-backend.md § Qwen4's pieces](../engine/metal-backend.md#qwen4s-pieces).

- **The engram stays off the GPU.** The table (shard 2, 11.52 GB) is never wrapped. Per row the plan hashes the token with its segment's prior ids and decodes the 16 rows of 128 on the CPU (`cpu.engram.gather`) into a shared buffer before the command buffer runs; the key and value projections, the gate, and the dilated conv run on the GPU. The table's mapping is advised `MADV_RANDOM` (`weights.View.adviseRandom`), as a token reads 16 scattered rows. Gemma 4 E4B's per-layer table (`per_layer_token_embd`, 10,752 × 262,144) is wrapped: it sits in the model's one file and the embed kernel reads its one row a token on the GPU. Wrapping this table would put 11.52 GB in every command buffer's residency set for 16 rows of 128 a token, which the CPU decodes before the command buffer runs; unwrapped, only shard 1 and the session are GPU-resident.
- **Index-selected attention on the GPU** ([metal-attention.md § Index-selected attention](../engine/metal-attention.md#index-selected-attention)). Per attention layer a forward stores its rows' raw index keys, finishes the block keys its rows complete, and, once its last row has more complete blocks than the 512-block budget, scores every complete block for every row (`sparse_scores`) and selects each row's blocks exactly, ties to the lower block, as an ascending list (`sparse_select`). A one-row step reads its list in the split decode pass; up to 16 rows the verify pass reads each row's own list; a longer chunk that ends within 5,120 cache rows turns the lists into one bit per block per row and runs the materialized body with those bits as its mask; past that it runs 16 rows a dispatch through the verify pass, so prefill stops slowing with depth. Below the budget nothing is scored and every path attends densely. The session holds the requested context; its layout is the CPU runtime's 51 regions, so a snapshot moves between the backends. No layer is sliding, so no region keeps a window.
- **No Q8_0 cache.** Rounding the keys and values to Q8_0 moves this model far more than F16 does (the CPU reference on the prompt of `tests/fixtures/qwen4-chat`, against its F32 trace; [record](../benchmarks/record/qwen4.md#cache-rounding-on-the-cpu-reference-2026-12-13)):

  | Rows rounded to | Layer 39, positions 0–2 (max abs / rel RMS) | Logits (max abs / rel RMS) | Top 5 |
  | --- | --- | --- | --- |
  | F16 | 1.8e-3 / 4.7e-5 | 0.0151 / 1.07e-3 | the same |
  | Q8_0 | 0.398 / 1.06e-2 | 6.02 / 0.493 | two change |

  `Plan.init` refuses `--kv q8_0` (`UnsupportedConfiguration`); F32 and F16 are offered. `qwen4-trace-f16` compares Metal's F16 cache against the CPU trace rounded alike (`tests/fixtures/qwen4-chat-f16`).
- **Long context is checked from one history.** Over the 2,648-token prompt of `tests/fixtures/qwen4-long`, Metal's F32 steps match the CPU reference's to 4e-6 relative RMS through position 1,088, still dense; at 1,089 layer 4 alone jumps to 3.4e-2, most likely a router near-tie decided the other way (the routes were not compared), and from there the two histories differ (0.32 at the last row; the CPU's own F32 and F16-rounded runs differ by 0.30 there). A fixture trace this deep cannot hold the trace bounds on any backend, so `qwen4-long-history-metal` prefills 2,645 of the tokens on Metal, restores the session into the CPU reference, and steps the last three on both: within 9.2e-7 relative RMS, past the budget, on the F32 cache only ([record](../benchmarks/record/qwen4.md#long-context-on-metal-2026-12-15)). `qwen4-generation-metal` holds the masked and indexed chunk paths to each other across the budget at 1.4e-6.
- **Chunks.** A prompt runs in chunks of 1,024 rows (`Plan.preferredChunk`). A one-row chunk takes the decode matvecs, kernels, and split attention; longer chunks the batched tiles, the verify pass up to 16 rows, and past 16 the materialized attention or, deep in a session, the verify pass in slices. The chunk is the same with the drafter on. Experts route through the gathered kernels: up to 32 rows (`matvec_expert_rows`) each slot's matvec, beyond that the per-expert lists and the K-quant tiles.
- **Router near-ties.** The router's 8th and 9th logits are often within 1e-3, so the half-operand tiles' rounding swaps experts, and the swaps compound: chunked prefill and recovery sit up to 8.3e-2 relative RMS from the steps on random tokens, with the greedy token kept, while the generic F32 tiles match them to 1e-5. The CPU reference with its `Q8_0` weights rounded to F16 moves as far, and perplexity does not move, so the specialized tiles stay ([record](../benchmarks/record/qwen4.md#why-the-half-tiles-move-this-model-so-far-2026-12-14)).


## Drafter

Block 40 is the file's own draft source, on by default: at most 2 drafts, stopped when the product of their probabilities falls under 0.3 ([the verdict](../benchmarks/record/qwen4.md#the-drafters-verdict-2026-12-16)); `--speculative off` turns it off. The catalogue states the verdict on the main file, since no draft file holds it.

- **Pairing.** At position `p` the block reads the token `x_p` and the target's four-stream residual at `p − 1` ([§ Forward pass](#forward-pass)). `commit` fills its two caches from the target's rows, 8,192 floats each, and carries the last one for the first draft. A commit records only what later rows read, the rows' keys, values and index keys, in up to 256 rows a command buffer; the block's attention and experts run for proposals alone.
- **Chaining is nuclis's choice, by measurement.** The file declares one prediction layer, and its reference drafts one token per layer, so nothing defines what a second draft pairs with. nuclis feeds it the target's last residual plus every block residual since: the best unscaled input of those compared on 686 positions, where the block's own residual alone was the worst. On two code prompts (32 greedy tokens each, CPU) the first draft matched the target's next token in 60 of 62 cases, the second in 43 of 60, the third in 21 of 58 ([record](../benchmarks/record/qwen4.md#the-prediction-block-2026-12-15)).
- **The fast path may choose another token.** A verify row of the specialized tiles rounds differently from a step, and where two experts are nearly tied it can route to the other one: one of five depths measured did, and two of its four rows then chose another token. Since then a batch of 2 to 4 rows computes its `Q8_0` projections with a step's bits; the other tiles still round, and that depth was not compared again. The generic F32 tiles, whose rounding is some thirty times smaller, agreed on every row at all five.
- **Verify and recovery on Metal.** A batch of up to 8 rows leaves the recurrent state as it was and tapes what the accepted rows need: each DeltaNet layer's convolution inputs and update terms, and the engram's convolution inputs and prior token ids. `replayRows` applies the accepted ones in one command buffer ([session.md](../engine/session.md#pending-rows-and-the-verify-tape)). Without a drafter, `verifyGreedy` still takes up to 16 rows, untaped, to price a batch.

## Numbers

M4 Pro, 48 GB, Metal, F16 cache ([the record](../benchmarks/record/qwen4.md#where-it-stands-2026-12-16)):

- **Perplexity**, WikiText-2: 7.1295 ± 0.416 over 8 windows of 512, 6.5361 ± 0.130 over 8 of 4,096; on one window the plan is 0.55 % from the CPU on the same cache, the generic kernels 0.02 %.
- **Without the drafter:** prefill 604, 625, 572, 527 and 509 tok/s at 512, 4,096, 16,384, 32,639 and 65,407 tokens; decode 48.3 falling to 44.9.
- **With it:** decode 55 to 66 tok/s, 1.27× greedy and 1.30× sampled in the mean; prefill about the same.
- **Memory:** 27.9 GB on the GPU for a 65,536-token session, 27.6 without the drafter. **Agent list:** 36/36 at `low` and 35/36 at `high`, 34/36 at both with the drafter.

## Known limits

- The file declares 1,048,576 tokens; contexts to 65,536 were measured, and at that size the GPU holds 27.9 of this Mac's 48 GB.
- No Q8_0 cache, and a verify row may choose another token than a step ([§ Metal](#metal), [§ Drafter](#drafter)).

## Vision

The projector (`mmproj-BF16.gguf`, 334 tensors) is Qwen3.8's network at width 2,048 ([vision.md § The Qwen3-VL projector](../engine/vision.md#the-qwen3-vl-projector)); no other configuration value differs. On the text side (`prefillVision` in both executors) an image row differs from a text row in two things:

- **Its embedding** is the projector's feature row, copied to the four streams as a token's is. The engram still hashes the row's placeholder id, `ple.image_token_id` (248056), as text.
- **Its rotary position** is the three-axis one of the span, sections `[11, 11, 10]`. Queries, keys, index queries, and block keys all turn with it; a block's key turns at its first row's position, whether that row is text or image.

Attention stays causal by slot, through the same selection as text. On Metal a chunk may therefore hold text and image rows together: the host writes the feature rows into the embedding buffer, and `syncRope` writes the rotary table's rows for the forward's positions, so every kernel reads them by cache row as before. A session without spans never rewrites the table.

`qwen4-vision-cpu` and `qwen4-vision-metal` hold a synthetic image's rows, the greedy tokens after it, and decode after it against one prefill, against nuclis's own CPU rows and tokens (`fixtures/qwen4v-synthetic/`, written by `--vision-pin`). The tiny model runs a span across the selection budget on both backends (`make test-tiny`).

## Files and encodings

912 tensors across two shards (36,228,357,632 B tensor payload; 36,239,364,384 B on disk):

- **Shard 2** (`11,520,258,240 B`): 1 tensor, `per_layer_token_embd.weight`, **`IQ4_NL`**, shape `128 × 160,003,584` (`11,520,258,048 B`, 72 B/row). The 16 prime head sizes sum to `160,003,086`, padded by 498 rows to a multiple of 512 (`make_ngram_vocab_size_divisible_by = 512`).
- **Shard 1** (`24,719,106,144 B`): 911 tensors (`24,708,099,584 B` payload). Every matrix uses `F32`, `BF16`, `Q8_0`, `Q4_K`, `Q5_K`, or `Q6_K`; the lone shard-1 `IQ4_NL` tensor is `token_embd.weight` (lookup only) and the lone `F16` tensor is `ple_conv1d.weight`:

| Encoding | Shard 1 tensors | Payload | Where in shard 1 |
| --- | ---: | ---: | --- |
| `F32` | 335 | 93.2 MB | all norms, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d`, `ffn_gate_inp`, `ffn_gate_inp_shexp` |
| `F16` | 1 | 65.5 KB | `blk.1.ple_conv1d.weight` (`4 × 8192`) |
| `BF16` | 24 | 70.8 MB | `blk.1.ple_{key,value}`, all 11 × 2 `indexer.{q,k}_proj` |
| `Q8_0` | 412 | 1.861 GB | blocks `0–39`: all HC, DeltaNet, QSA, and shared-expert matrices; `output_hc_{down,up}` |
| `Q4_K` | 48 | 7.248 GB | `ffn_{gate,up}_exps` on blocks `0–23` |
| `Q5_K` | 65 | 9.447 GB | `ffn_down_exps` `0–15`; `ffn_{gate,up}_exps` `24–39`; block 40 (MTP) quantized dense (14) and expert (3) matrices |
| `Q6_K` | 25 | 5.702 GB | `ffn_down_exps` `16–39` (24); `output.weight` (`2048 × 248320`, 417.2 MB) |
| `IQ4_NL` | 1 | 286.1 MB | `token_embd.weight` (`2048 × 248320`, row lookup) |

**Active weights per decode token** (40 text layers + head + 1 `token_embd` row + 16 engram rows, excluding KV/indexer caches and MTP): **3,105,667,840 B (3.106 GB)** — mixers `1,367.4 MB`, routed experts (8/256) `668.5 MB`, `output.weight` `417.2 MB`, hyper-connections `366.4 MB`, shared experts `134.0 MB`, routers `83.9 MB`, engram block 1 `42.1 MB`, indexer projections `26.2 MB`, embedding lookups `2.3 KB`. Block 40 (MTP) stores `593.9 MB` and reads `57.54 MB` active per draft step.

## Tokenizer

`tokenizer.ggml.model = "gpt2"`, `tokenizer.ggml.pre = "qwen4"`: 248,320 tokens (248,044 normal, 33 control, 0 user-defined, 243 unused), 247,587 merges; EOS 248046 (`<|im_end|>`), padding 248044 (`<|endoftext|>`), `add_bos_token = false`, no BOS.

- **Same BPE vocabulary and splitter as Qwen3.8.** `nuclis inspect --metadata --json` on the pinned Qwen4 shard and `nuclis model inspect qwen3.8-27b --metadata --json` give identical SHA-256 digests for `tokenizer.ggml.tokens` (`b7f4906b5bf6a845baf3f41fdcdcd70f0f2f234eb702aabb830ce1536604e5d6`) and `tokenizer.ggml.merges` (`a03ec8e1a8fc69401c889dcbe881f59aa304a924aeb9e6a18e991d3ce771e218`). Upstream `tokenizer_config.json` / `tokenization_qwen4.py` declare the exact `qwen35` split pattern (`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`), so `encode.zig` maps `pre = "qwen4"` to `.qwen35` ([pre.zig](../../inference/src/tokenizer/pre.zig)).
- **Control-token text is ordinary text.** Unlike Qwen3.8 (27 control, 6 user-defined), Qwen4 types all 33 special tokens — including `<think>` (248068), `</think>` (248069), `<tool_call>` (248058), `</tool_call>` (248059), `<tool_response>` (248066), and `</tool_response>` (248067) — as `.control` (`token_type` sha256 `39e0a506ff6f…` vs Qwen3.8's `d54439ef4819…`). Under `parse_special = false` or inside a prompt profile's `literal_open`/`literal_close` span (`encode.zig`), control-token spellings tokenize together with surrounding text (`"… lists. <think>"` → `… 13 361 26003 29`: `'.'`, `' <'`, `'think'`, `'>'`), matching upstream's tiktoken encoder rather than `tokenizer-compat`'s `sanitize_control_tokens` split (`' '`, `'<th'`, `'ink'`, `'>'`); unframed template markers under `parse_special = true` still resolve to their control IDs (`<think>` → `248068`).
- **Pinned checks.** `inference/src/profiles/fixtures/qwen4-text.json` and `inference/vocabulary-check.zig` pin the 36-token published example from `README-tokenizer.md` (with literal `<think>` in user text and control `<think>` at the assistant opener), plus newline runs, doubled spaces, CRLF/tabs, Unicode/emoji/combining marks, contractions/digits, and chat markers in both modes (`make gate NAME=qwen4-vocabulary` passes all 17 standalone cases, 84 distinct normal pieces, and 7 full-prompt sequences with exact round trip).

## Prompt profile

[qwen4.zig](../../inference/src/profiles/qwen4.zig), keyed by the GGUF compatibility template digest `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78` (11,373 bytes) and implementing upstream `encoding_qwen4.py` (origin in [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)).

- **System turns and effort:** always prepends `<|im_start|>system\nReasoning effort is set to <effort>.<|im_end|>\n` (with tools appended inside this first turn after `\n\n` when tools are present); caller `system` and `developer` turns render separately as `system` turns. `efforts = { .off, .low, .high, .xhigh }`, so `Profile.nearestEffort` maps `.medium` up to `.high` (the model card default; note `config.zig` defaults `agent.think` to `.low`).
- **Tight think block & preserved thinking:** generation prompts end with `<|im_start|>assistant\n<think>` (or `<think></think>` at `.off`), with no padding newlines; history renders `<think><trimmed_reasoning></think><trimmed_content><tool_calls><|im_end|>\n` (`rewritesTurn = false`, `preserve_thinking = true`, `close_lead = ""`, `close_trail = ""`). Compaction's `reasoning_dropped` clears older turns to tight `<think></think>`.
- **Tools & media:** `<tools>\n<schema-json>\n</tools>` declarations (schemas framed with `addLiteral`), calls `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>` directly after content/previous calls, and each tool result in its own `<|im_start|>tool\n<literal>\n<|im_end|>\n` turn (no `<tool_response>`). Images render `<|vision_start|>` + `w×h` `<|image_pad|>` + `<|vision_end|>` before user text. Stop tokens: `<|im_end|>` (248046), `<|endoftext|>` (248044).
- **Sampling:** model card thinking defaults (`low`–`xhigh`): `temp = 1.0, top_p = 0.95, top_k = 20, min_p = 0, presence = 0` (matching the GGUF `general.sampling.*` claim `1.0 / 0.95 / 20`); non-thinking (`off`): `temp = 0.7, top_p = 0.80, top_k = 20, min_p = 0, presence = 1.5`.
- **Fixtures & gate:** `qwen4-text.json` (17 token cases + 7 prompt cases including the 36-token README example with literal `<think>`), `qwen4-tools.json` (4 cases), `qwen4-media.json` (2 cases); `make gate NAME=qwen4-vocabulary`.

<!-- gen:gates-for:qwen4 -->
| Gate | Tier | Model | Evidence |
| --- | --- | --- | --- |
| `qwen4-vocabulary` | `verify` | qwen4 | [qwen4.md § prompt-profile](qwen4.md#prompt-profile) |
| `qwen4-modules-cpu` | `verify-cpu` | qwen4 | [qwen4.md § cpu-reference](qwen4.md#cpu-reference) |
| `qwen4-trace-cpu` | `verify-cpu` | qwen4 | [qwen4.md § cpu-reference](qwen4.md#cpu-reference) |
| `qwen4-trace-f32` | `verify` | qwen4 | [qwen4.md § metal](qwen4.md#metal) |
| `qwen4-trace-f16` | `verify` | qwen4 | [qwen4.md § metal](qwen4.md#metal) |
| `qwen4-long-history-metal` | `verify` | qwen4 | [qwen4.md § metal](qwen4.md#metal) |
| `qwen4-generation-metal` | `verify` | qwen4 | [qwen4.md § metal](qwen4.md#metal) |
| `qwen4-vision-metal` | `verify` | qwen4 | [qwen4.md § vision](qwen4.md#vision) |
| `qwen4-vision-cpu` | `verify-cpu` | qwen4 | [qwen4.md § vision](qwen4.md#vision) |
| `qwen4-draft-trace-metal` | `verify` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-draft-trace-cpu` | `verify-cpu` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-speculative-metal` | `verify` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-speculative-cpu` | `verify-cpu` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-draft-stats` | `verify-release` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-verify-depth-512` | `verify` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-verify-depth-4k` | `verify` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-verify-depth-16k` | `verify-long` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-verify-depth-32k` | `verify-long` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-verify-depth-64k` | `verify-long` | qwen4 | [speculative-decoding.md § qwen4s-prediction-block](../engine/speculative-decoding.md#qwen4s-prediction-block) |
| `qwen4-perplexity` | `verify` | qwen4 | [qwen4.md § numbers](qwen4.md#numbers) |
| `qwen4-perplexity-long` | `verify-long` | qwen4 | [qwen4.md § numbers](qwen4.md#numbers) |
<!-- /gen -->

## Sources

- Pulled GGUF headers and tensor statistics (`unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937`, 2026-12-06) via `nuclis inspect` and `scripts/fixtures/gguf-inventory.py`.
- `Qwen/Qwen4-35B-A3B` `config.json` (`transformers_version = 5.26.0.dev0`), `model.safetensors.index.json`, BF16 safetensors header/row verification, and model card.
- Hugging Face `transformers` `qwen4_moe` (`5.26.0.dev0` @ `cff9901bbfb5`, CPU F32) run via `scripts/fixtures/qwen4-modules.py` over GGUF weights decoded by `zig build dump-tensor`, pinned under `tests/fixtures/qwen4-modules/` ([provenance.md](../../tests/fixtures/provenance.md)); `eh_proj`'s packing was checked against the safetensors weights, and `nextn.hnorm`'s grouping is its `MtpLayerHC`'s, with no code copied.
