<!-- kind: reference -->
# Metal kernels

The compute kernels the [Metal backend](metal.md) records: how the source is
assembled, which kernel serves which shape, how each maps onto the GPU, and
how every one is held to the CPU reference. The command-buffer lifecycle and
the attention paths' contracts are [metal.md](metal.md); the encodings the
decoders read are [quantization.md](quantization.md).

## What it is and where it sits

The MSL source lives beside its encoders in `inference/src/gpu/metal/`:
`dequant.metal` (the block decoders) and `kernels/*.metal`, one file per kind
of operation. `kernels.zig` joins them into one library, compiled at
`Backend.init`; each kernel's typed encoder is `ops/<kind>.zig`. Every kernel
binds its data buffers at indices 0–6 and a small parameter struct at 7;
shapes come from the parameters, nothing is hard-coded to one model.

## Code map

The library, in the order `kernels.zig` joins it (later files call helpers of
earlier ones, so the order is part of the source):

| Source | Kernels | Encoder |
| --- | --- | --- |
| IQ codebooks | `nu_iq3_grid`, `nu_iq3_xxs_grid`, emitted from `core/quant/iq3-grid.zig` and `iq-codebooks.zig` | — |
| `dequant.metal` | `nu_segment`: 16 values of any decodable encoding, byte for byte as `core/quant/decode.zig` | — |
| `kernels/common.metal` | shared helpers: `nu_silu`, `nu_sigmoid`, `nu_softplus`, the saturating `nu_tanh` | — |
| `kernels/matvec.metal`, `matvec_codebook.metal` | generic and specialized matrix-vector products | `ops/matvec.zig` |
| `kernels/matvec_split.metal` | merged projections (`nu_matvec_segments`, `_rows_{2,3,4}`), `nu_matvec_multi` | `ops/matvec.zig` |
| `kernels/matvec_rows.metal` | multi-row matvecs for 2–8 activation rows | `ops/matvec.zig` |
| `kernels/experts.metal` | routing, gathered expert products, expert lists, combine | `ops/experts.zig` |
| `kernels/matmul.metal` | batched prefill tiles | `ops/matmul.zig` |
| `kernels/rowwise.metal` | embedding, norms and fused norms, RoPE, activations, epilogues | `ops/rowwise.zig` |
| `kernels/recurrent.metal`, `recurrent_chunk.metal` | DeltaNet steps, verify rows and replay, chunkwise DeltaNet, convolutions | `ops/recurrent.zig` |
| `kernels/attention.metal` | decode, head-split, verify, chunk, materialized, cache packing | `ops/attention.zig` |
| `kernels/sampling.metal` | penalties, argmax, top-k, the DSpark head | `ops/sampling.zig` |
| `kernels/encoders.metal`, `audio.metal` | LayerNorm, bias rows, full and segment attention; Gemma 4's audio encoder | `ops/encoders.zig`, `ops/audio.zig` |
| `kernels/asr.metal` | Nemotron ASR's encoder and joint | `ops/asr.zig` |
| `kernels/tts.metal` | Qwen3-TTS's codec decoder, BF16 products, device sampler | `ops/tts.zig` |
| `kernels/depth.metal` | Inkling 2's depth mixing and control modules | `ops/depth.zig` |
| `kernels/cohere.metal`, `cohere_heads.metal` | Cohere Transcribe's encoder, decoder, and boundary head | `ops/cohere.zig`, `ops/cohere_heads.zig` |
| `kernels/hyper.metal` | Qwen4's hyper-connections and engram block | `ops/hyper.zig` |
| `kernels/sparse.metal` | index-selected attention's block keys, scores, selection, masks | `ops/sparse.zig` |
| `kernels/matvec_split_k.metal` | split-K matvecs and the fragment-layout pin, benchmark builds only | `ops/matvec.zig` |

`Kernel` in `kernels.zig` names 356 shipped entry points; the
`bench_kernels` build that `metal-check` imports appends six more. A tag is
the entry point's name without its `nu_` prefix, and its value indexes the
pipeline table, so the two cannot drift.

## Kernel geometry

Thread counts are what the encoders pass to `dispatch`; a SIMD group is 32
lanes.

| Kernel | Threads / group | One threadgroup owns | Cross-lane ops | Threadgroup memory |
| --- | ---: | --- | --- | --- |
| `nu_matvec` (generic) | 32 | one output row, lanes striding 16-value segments | `simd_sum` | none |
| `nu_matvec_*` (specialized) | 128 | 16 output rows, 4 per SIMD group, 8 lanes per 256-value block | `simd_sum` | none (IQ4_XS: its 64 B table) |
| `nu_matvec_segments` plain / pair | 128 | 16 rows of one segment / 8 gate+up pairs | `simd_sum` | 64 B in pair mode |
| `nu_matvec_rows_*_t<n>` | 128 | 32 output rows × up to 8 tokens | `simd_shuffle_xor` per (row, token) | IQ4 table |
| `nu_matvec_experts_*` | 128 | 16 rows of one slot's expert (64 in the `_8` bodies) | `simd_sum`, `simd_shuffle_xor` | none |
| `nu_route` | 256 | one row of at most 256 router logits | `simd_max`, `simd_sum`, 8-way pick | a few entries |
| `nu_matmul_*` (specialized) | 128 | 64 × 64 output tile (32 × 32 for ≤ 32 tokens) | `simdgroup_float8x8` MACs | 8 KB half weights + 8 KB half activations |
| `nu_matmul_*_8`, `_f2` | 128 | 16 rows × 8 tokens; four SIMD groups split K | matrix MACs | 8 KB (`_8`), 2 KB of K partials (`_f2`) |
| `nu_matmul` (generic) | 128 | 32 × 32 output tile, F32 | matrix MACs | 8 KB + 8 KB F32 |
| `nu_attention_decode*`, `nu_attention_heads_*` | 128 to 1,024 | (KV head, split of the visible rows), its query heads | `simd_sum`; merge through the stage | 8–16 KB |
| `nu_attention_merge*` | 256 | one query head, log-sum-exp over ≤ 64 splits | none | none |
| `nu_attention_chunk*` | 128 | (query head, 32-query tile, 256 value columns) | shuffles, matrix MACs | 6–7.5 KB |
| `nu_chunk_scores`, `_stats`, `_values` | 128 / 256 | a strip of a 32-row tile | matrix MACs, `simd_max`, `simd_sum` | F32 tiles |
| `nu_delta_chunk` | 128 | (value head, 32 value rows), all sub-chunks | matrix MACs | 24 KB, `mem_device` barrier per sub-chunk |
| `nu_rmsnorm` and the fused norms | 256 | one row | `simd_sum`, 8-way combine | 8 floats |
| `nu_argmax_partial`, `nu_topk_*` | 256 | a vocabulary slice (a 2-D grid for verify batches) | `simd_max`, `simd_sum`, prefix sums, atomics | 4–17 KB |
| elementwise (`nu_add`, `nu_silu_mul`, `nu_gelu_mul`, `nu_rope*`, `nu_copy`, `nu_pack_*`, `nu_penalize`, …) | 256 | 256 elements | none | none |

Three patterns cover the table: a *reduction* gives a SIMD group one output
and reduces with `simd_sum`; a *tile* gives a threadgroup memory that its SIMD
groups multiply on the matrix unit; an *elementwise* kernel never
communicates. Threadgroup memory sets occupancy.

## Matrix products

**Matvec.** `nu_matvec` decodes 16-value segments through the encoding
switch in `nu_segment` and serves F16, IQ4_NL, and any range misaligned for
vector loads. `specializedMatvec` picks a block kernel for F32, BF16
(`_r1` at 128 rows or fewer), Q4_0, Q8_0, NVFP4, Q4_K, Q5_K, Q6_K, IQ4_XS,
IQ3_S, and IQ3_XXS when `blockAligned` holds (row offset and stride a
multiple of the load width: 16 B for F32, Q4_K, Q5_K; 8 B for IQ4_XS, BF16;
4 B for NVFP4; 2 B for Q4_0, Q8_0, Q6_K, IQ3_S, IQ3_XXS) and the input is
16-byte aligned. The kernels factor each group's scale out of the sum
(`d·s·Σ(q·x) − dmin·m·Σx`), assemble codes four at a time in the packed byte
domain, and decode Q4_K and Q5_K nibbles as half mantissas (`nu_magic`) and
codebook bytes as F16 subnormals (`matvec_codebook.metal`), keeping the
integer pipe free. With a one-hot input each equals the CPU decoder exactly.

**Merged projections.** `matvecSegments` runs up to four projections of one
input in one dispatch: plain, or a gate pair whose output is
`silu(gate)·up` or `gelu(gate)·up`, so no intermediate vector is written.
Rows are multiples of 16 and outputs disjoint; validation precedes any
recording. A merge holding an IQ3_XXS segment returns `error.MergeDeclined`
(`mergeDeclined`) because its standalone kernel is faster, and the plan
runs the segments alone. `matvecMulti` records up to eight Q8_0 or BF16
projections of one weight span.

**Multi-row matvec.** A batch of 2 to 8 rows (verify rows, a drafter's
commit) reads its weights once: `nu_matvec_rows_{q4_k,q5_k,q6_k,iq4_xs}_t2`
… `_t8`, with the token count a template parameter so accumulators stay in
registers; `_f32`, `_bf16`, and `_q8_0` bodies; `nu_matvec_rows` for the
rest. `matmul` routes here by `usesMatvecRows`: up to `small_batch_rows` (3)
rows for the K-quants, 2 for the others.

**Batched tiles.** `matmul` (`specializedMatmul`, `specializedMatmulFrag`,
`matmulGeometry`) selects by encoding, alignment, and chunk length:

| Tokens | Product |
| --- | --- |
| 2–3 | the multi-row matvec, above |
| ≤ `small_chunk_tokens` (24) | `nu_matmul_*_f2`, the register-fragment 16 × 8 tile (IQ4_NL included) |
| ≤ 32 | `nu_matmul_*_32`, activations from device (Q8_0 keeps the generic tile) |
| above | `nu_matmul_*`, 64 × 64, half operands, F32 accumulation |
| no specialized tile | `nu_matmul`, 32 × 32 F32 |

Contract: rows % 8 == 0, columns % 64 == 0, a float4-aligned input, and
activation buffers padded to `matmulPadded` (a multiple of 64 rows); padding
rows are computed and must be ignored. The half tiles assume |w| and |x|
below 65,504; `generic_only` runs every product through the F32 tile to
separate rounding from schedule. Q2_K has a layout in `core/encoding.zig` but
no decoder: `quant.validateRow` refuses it before any kernel is chosen.

## Experts, recurrence, rows, sampling

- **Experts.** `route` selects by logit (value desc, index asc) and
  normalizes the chosen probabilities as the CPU does; `routeBiased` is
  Inkling 2's sigmoid router. Decode uses `nu_matvec_experts_*` (NVFP4, Q8_0,
  Q4_K, Q5_K, Q6_K; `_situ` fuses the gate pair, `_distinct` reads each
  expert once per verify tile); prefill builds row lists (`expertLists`) and
  runs `nu_matmul_experts_*` tiles in 64/32/16-row buckets, then
  `combineExperts`. Expert indices are clamped to the tensor.
- **Recurrence.** `nu_delta` (one step), `nu_delta_rows` and
  `nu_delta_replay` (verify rows and their tape replay, bit-identical to
  steps), `nu_delta_chunk` (the WY form of `cpu.recurrent.deltaChunk`), and
  the convolution kernels, whose chunk forms equal the sequential ones by
  construction.
- **Row-wise.** Norms (`nu_rmsnorm`, `_unweighted`, `nu_rmsnorm3`,
  `nu_layernorm`), the fused decode norms (`nu_rmsnorm_add`,
  `nu_add_rmsnorm`, `nu_rmsnorm_rope`, off under
  `nuclis bench --unfused-norms`), RoPE from an F64-computed table
  (`ropeTable`, split-half or adjacent pairs), and the GELU, SiLU, SITU,
  soft-cap, and clamp epilogues. `nu_tanh` saturates at ±20 because Metal's
  `tanh` returns NaN past about ±44.
- **Sampling.** `nu_penalize` applies presence and repetition penalties from
  a history bit set; `nu_argmax_partial` + `_final` read 4 bytes back (a
  non-finite logit is reported, not chosen); the top-k chain is a 10-bit
  radix histogram, a fused exp-sum, and a bitonic sort of at most 2,048
  survivors ([sampling.md](sampling.md)).

## How it is verified

- **`make check-gpu`** runs `zig build test-metal`: the `metal-check`
  executable, `inference/checks/metal/main.zig`, with one module per op
  family (`matvec`, `matmul`, `experts`, `rowwise`, `inkling2_rowwise`,
  `recurrent`, `attention`, `attention_modes`, `sparse`, `sampling`,
  `hyper`, `audio`, `asr`, `cohere`, `tts`, `lifecycle`; sixteen) and
  `common.zig`. Dequantization must match the CPU decoders exactly on the
  pinned `core/quant/fixtures/`; F32 accumulation is held to the F64 CPU
  reference within bounds stated per section (matvec: `Σ|w·x| · 4e-6` plus a
  floor); chunk kernels must equal their sequential forms bit for bit;
  NaN is poisoned into rows a kernel must not read. Checks sharing a seeded
  PRNG stream run back to back in a fixed order. It then runs
  `zig build test-tiny`, every active family's plan against its CPU runtime.
- **`scripts/repo/kernel-hashes-check.py`** (part of `make check`) splits every
  `.metal` file into top-level units (functions, structs, constants,
  macros, template instantiations), hashes each without comments or
  indentation, and fails when one was modified or added against the
  baseline in the main checkout's `.zig-cache/kernel-hashes.json`; deleting
  whole units passes. `scripts/repo/kernel-hashes-check.py --write-baseline`
  records a new one and never replaces an existing one.
- **`make bench ARGS='kernels KIND …'`** runs one kernel family alone
  (`matvec`, `split`, `matmul`, `rows`, `experts`, `attention`) through
  `metal-check`'s benchmark modes; `--capture SUBSTRING` writes a
  `.gputrace` of the dispatches whose kernel name contains it.
- **`zig build test-metal -Dmetal=true`** runs only the fixture check.

## Key decisions

- **One library, compiled at start-up.** The source is embedded; the
  codebooks are emitted from the Zig tables, so CPU and GPU share one copy.
- **Decoders port the CPU byte for byte.** Exact dequantization makes every
  remaining difference an accumulation-order question.
- **Specialize only what decode reads.** Generic kernels serve every other
  encoding and every misaligned range; a specialized kernel is kept only
  where it was measured faster.
- **Benchmark-only kernels stay out of the application.** The split-K forms
  compile only into `metal-check`.
- **Kernels are frozen by hash.** A change to a kernel is deliberate: the
  baseline is rewritten only with the evidence that justified it.
