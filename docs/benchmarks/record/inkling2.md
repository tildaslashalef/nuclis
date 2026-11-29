<!-- kind: record -->
# Inkling 2 Mini: the record

The dated record behind [the Inkling 2 card](../../models/inkling2.md): the
CPU reference on the real file, as written on its date.

## The CPU reference on the real file (2026-11-26)

M4 Pro, 48 GB; the gates' CPU build (`ReleaseFast`, no Metal) at
`a8a7269`; the pinned `Inkling-2-Mini-UD-Q4_K_XL.gguf` (SHA-256
`e62d463c…`); an F32 cache.

- **Agreement.** On the eight ids of
  `tests/fixtures/inkling2-quick-brown/prompt-tokens.json`, fed one token
  a step, every application's output row agrees with the format's
  definition to 5 % relative RMS, and the last position's argmax is the
  same. The largest errors are at applications where the router's eighth
  expert differs at a near tie; the alternative readings the card lists
  each moved every application further away
  ([inkling2.md § Readings confirmed](../../models/inkling2.md#readings-confirmed)).
- **The pinned trace.** nuclis's own layer and logit rows for the same ids
  are the fixture `inkling2-trace-cpu` compares against; two further runs
  of the same build, and one of the `ReleaseSafe` build, matched it within
  the gate's bounds (`max_absolute` 0.002, relative RMS 1e-4).
- **Speed.** Teacher-forced, one token a step, every core busy (about 8.5
  cores of CPU time):

  | Run | Tokens | Wall time | Seconds a token |
  | --- | ---: | ---: | ---: |
  | `generate`, prompt of 8, `--ctx-size 16` | 8 | 5.33 s | 0.67 |
  | `eval`, one window of 512 | 512 | 378 s | 0.74 |

- **Perplexity**, a sanity check, not a gate: `nuclis eval --backend cpu
  --ctx-size 512 --chunks 1` on WikiText-2's `wiki.test.raw`
  (SHA-256 `173c87a5…`) is 5.238 ± 0.807 over the window's 255 scored
  tokens.

## The stepped Metal plan (2026-11-26)

M4 Pro, 48 GB; `ReleaseFast` with Metal, the plan of the commit after
`97476b9`; the same file and the `inkling2-quick-brown` prompt (8 tokens).

| Run | vs | Max abs | Relative RMS |
| --- | --- | ---: | ---: |
| Metal, F32 cache | the CPU reference's F32 trace, all 385 files | 7.6e-5 | 8.7e-7 |
| CPU, cache rows rounded to F16 | the CPU reference's F32 trace | 2.57 | 0.082 |
| Metal, F16 cache | the same | 2.57 | 0.082 |
| Metal, F16 cache | the CPU with rows rounded to F16 | 3.0e-3 | 8.8e-5 |

- The F16 rounding is the model's, not the plan's: through keys clipped to
  a norm of 22.6 it moves layer 35 by 2.57 at position 5. The logits move
  0.117 (relative 5.1e-3), and the top 5 and the greedy token hold
  (margin 2.95).
- The tiny model, five seeds: stepped against the CPU at most 9.3e-6 /
  2.2e-6. Against a reference rounded alike, the F16 cache is within
  4.3e-4 on four seeds and 1.30 / 0.34 on the fifth; Q8_0 within 6.5e-3
  on three and 0.89 / 0.23 at worst on the other two: the jump of a
  flipped code or expert.
- First speed reading, `nuclis bench`, 64 tokens after the 8-token
  prompt, F16 cache, mean of 3: decode 33.98 tok/s (29.4 ms a token);
  the stepped prefill 36.9 tok/s.

## The rounded references (2026-11-27)

The same machine, file, and prompt; the gates' CPU build at `356d69b`
plus this change, where `generate --backend cpu --kv f16|q8_0` rounds each
cache row as a Metal cache of that precision stores it. The two traces are
pinned as `tests/fixtures/inkling2-quick-brown-f16` and `-q8_0`; a second
run of each matched it exactly.

| Run | vs | Max abs | Relative RMS |
| --- | --- | ---: | ---: |
| CPU, rows rounded to Q8_0 | the CPU reference's F32 trace | 2.93 | 0.128 |
| Metal, Q8_0 cache | the CPU reference's F32 trace | 2.91 | 0.127 |
| Metal, F16 cache | the CPU with rows rounded to F16 | 2.96e-3 | 8.8e-5 |
| Metal, Q8_0 cache | the CPU with rows rounded to Q8_0 | 0.140 | 2.5e-3 |

- Q8_0 holds every position within 6e-5 through application 10. At
  application 11 or 13, positions 2 to 7 step to about 1e-3 at once: a
  block's code that a last-place difference in the key moves by one. The
  rest is that step carried forward.
- The Q8_0 rounding moves the logits 0.242; the greedy token holds.

## The chunked plan (2026-11-27)

The same machine and file, `nuclis bench` at `356d69b` plus this change,
Metal, greedy, F16 cache; the prompts are the first 512 and 4,096 tokens
of `docs/spec.md` (raw), 64 generated, context prompt + 128, mean of 3.
The machine read 10 to 15 % apart between runs this day, so each A/B
below alternates its builds.

| Prompt | Prefill tok/s | First token ms | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 8 (the trace prompt) | 80.3 | 99 | 29.7 |
| 512 | 311.5 | 1,643 | 29.3 |
| 4,096 | 292.0 | 14,026 | 27.2 |

- The stepped plan at `356d69b`, same session and method: prefill 31.5
  tok/s, decode 29.1 (and 28.7 at a 65,536 context); this change's
  decode, run straight after, 29.7 and 29.3. The 33.98 of the stepped
  record was a cooler machine, not a faster plan.
- Chunk size, 4,096 tokens, builds alternated twice: 512 rows 289 and
  278 tok/s, 1,024 rows 331 and 313. A first pass read 256 rows 196 and
  180 (512 tokens). `preferredChunk` is 1,024.
- The expert path's crossover, first token over 2 generated, mean of 5,
  by threshold (the matvec below it, the gathered tile from it):

  | Prompt | 8 | 16 | 32 | 64 |
  | ---: | ---: | ---: | ---: | ---: |
  | 8 | 113 | 107 | 92 | 127 |
  | 12 | 240 | 143 | 141 | 195 |
  | 16 | 273 | 221 | 191 | 175 |
  | 24 | 402 | 360 | 280 | 320 |
  | 32 | 423 | 434 | 393 | 355 |
  | 48 | 452 | 452 | 452 | 454 |

  32 is never worst and best or near it from 8 to 24; `matvec_expert_rows`
  is 32. Under 16 rows the verify attention runs; past it the
  materialized chunk.
- Prefill profile, 512 tokens (one encoder a dispatch, so its times are
  for shares only): 2,794 dispatches a chunk. The NVFP4 expert tiles take
  51 % (gate-up 312 ms, down 160 ms of 858); the Q8_0 projections 14 %;
  the bias table 4.6 %; `l2_clip_rows` 4.5 %; the convolutions 4.1 %.
  Stored blocks 20 to 23 hold Q8_0 experts: on the generic F32 tile they
  took 62 ms of 935 for 2 of 24 applications, on the half tile added here
  47 ms, about the NVFP4 tiles' cost a block.
- Decode profile, 8-token prompt: 2,490 dispatches a token. The expert
  matvecs take 19 % (NVFP4 gate-up 216 GB/s, down 176 GB/s); the
  controller's F32 matvecs 12 % at 22 GB/s, being 192 calls of 64 × 2,304;
  the Q8_0 projections 17 %; the head 222 GB/s.
- Correctness of the chunked paths (`generation-check --metal`, the real
  file, these thresholds): the generic F32 tiles' chunk of 32 over 40
  tokens 1.8e-5 / 2.8e-7 from stepping; the half tiles 0.117 / 3.5e-3 at
  chunks of 64 and 48, and 9.7e-4 / 2.6e-5 at 32, whose experts take the
  matvec; F16 cache chunked 0.170 / 9.7e-3, Q8_0 0.262 / 1.2e-2; eight
  verify rows within 2.6e-3 / 1.9e-4 of stepping; the greedy token held in
  each.

## The pinned main file (2026-11-27)

The same machine; nuclis at `1d63ba0` plus this change; the index's new
pin, `main` at `8078d149…` (`inkling2_loop`, SHA-256 `e6427665…`).

- **The same model.** Every CPU trace pinned from the earlier file
  (`inkling2-trace-cpu`, `-f16`, `-q8_0`, 385 files each) matches at max
  abs 0; the Metal traces read 7.6e-5, 2.96e-3, and 0.140, as before.
- **Perplexity**, `nuclis eval --backend metal`, F16 cache, WikiText-2's
  `wiki.test.raw`, eight windows of 512: 7.6582 ± 0.43, every window's
  running value equal to the earlier file's to four places (window 1
  5.2454). The CPU's first window, F32 cache, is 0.137 % below
  (395 s); rounded to F16 (`--kv f16`), 0.102 %. The rest is likely the
  chunked prefill's half-precision expert tiles (§ The chunked plan), not
  measured apart.
- **Routing**, `nuclis bench --expert-counts`, Metal, the first 1,024,
  8,192, and 32,768 tokens of `wiki.test.raw` (raw), context 34,816.
  Mean distinct experts over R consecutive prompt rows:

  | Prompt | R = 2 | 4 | 8 | 9 | 16 | 1,024-row chunk |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 1,024 | 12.8 | 20.2 | 30.7 | 32.8 | 44.2 | 109.5 |
  | 8,192 | 12.5 | 19.5 | 29.4 | 31.3 | 42.1 | 110.8 |
  | 32,768 | 12.6 | 19.6 | 29.6 | 31.6 | 42.5 | 110.1 |

  A chunk's lists hold about 74 rows each, 45 to 48 % of them under 32.
  The next token shares 3.2 to 3.5 of its 8 experts with the prompt's
  last, and 2.8 to 4.2 in decode.

## The DSpark drafter, priced (2026-11-27)

The same machine; nuclis at `ec6ffcc`, Metal, F16 cache, context 4,096;
`nuclis bench`, the first R tokens of `wiki.test.raw` as a prompt, mean
of 5. A prompt of R tokens stands for a verify batch of R rows at a
shallow depth (`--verify-rows` needs a drafter):

| Rows | 1 | 3 | 4 | 5 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First token, ms | 32.2 | 54.3 | 63.7 | 71.5 | 131.7 |

Decode reads 30.5 tokens/s, 32.7 ms a token. A block pays only if
`E · 32.7 > t(verify R) + t(draft) + t(recover)`, E being the tokens a
verify keeps; before the draft and the recovery, E must pass 1.66 at 3
rows, 1.95 at 4, 2.19 at 5, and 4.03 at 9. Recovery is not free: the
convolution history is recurrent, so a partial accept rewinds and replays
the kept rows. The new drafter (`3da00cf7…`), measured in session on prose
and code, greedy and at the profile's sampling, keeps too few to clear
these with room for its own pass and the replay at any draft length, so
it is not implemented. A later attempt starts from these costs, the
routing above, and a recovery that copies the history instead of
replaying it.

## The baseline (2026-11-27)

The same machine on AC power; nuclis at `0c6a67b` plus the `inkling2`
workloads row, `ReleaseSafe`, Metal, F16 cache, no drafter, greedy; the
pinned `main` file. `make workload NAME='inkling2/*'`: the acceptance
arrays made by `nuclis tokenize` into
`tests/fixtures/run-2026-11-27-inkling2/`, 128 tokens generated, context
32,768 (65,536 for the last column); three runs to 16,384, one past
([nuclis-2026-11-27-inkling2.json](../nuclis-2026-11-27-inkling2.json),
[-64k](../nuclis-2026-11-27-inkling2-64k.json)):

| Prompt tokens | 512 | 4,096 | 16,384 | 32,639 | 65,407 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode tok/s | 25.63 | 26.40 | 21.37 | 21.10 | 18.51 |
| Prefill tok/s | 282.43 | 325.98 | 274.39 | 281.95 | 232.03 |

The 64K run's 32,639 read 22.55 and 287.13. The shapes, mean of 3 (2 for
4,096): `prose512` decode 27.87, prefill 277.77; `prose4096` 27.35 and
339.87; `code` (a 9-token raw prompt) 31.06 decode, first token 143 ms.
The session is 2,630 MiB at a 32,768 context and 3,654 MiB at 65,536.

**Memory** (`scripts/bench/nuclis_mem_usage.py --watch 2` over a 32,639
prompt at context 32,768, peaks): the mapped weights resident 17.63 GB,
the process footprint 3.80 GB (Metal 0.90 GB, CPU 2.82 GB), 21.43 GB in
all.

**Where prefill goes** (`bench --profile-prefill`, the 32,639 array, one
run): 122.0 GPU seconds, 3,696 ms a 1,024-row chunk. The NVFP4 expert
tiles take 38.8 % (gate-up 25.7 %, down 13.1 %) and the Q8_0 experts of
stored 20–23 3.8 %; attention 24.5 % (scores with the relative bias 13.2 %,
values 8.5 %, the sink statistics 2.1 %); the Q8_0 projections 12.5 %;
`l2_clip_rows` 4.2 %, the bias table 4.1 %, the convolutions 3.3 %. At the
same length the 26B-A4B spent 236.0 seconds, 66 % of them in global
attention and 12 % in experts ([gemma4.md](gemma4.md#prefill-at-32k-todays-baseline-and-its-split-2026-11-18)):
Inkling's windows keep attention cheap and its 48 expert applications a
token cost the time instead.

## What a verify batch costs (2026-11-27)

The same machine; nuclis at `9447861`, `ReleaseSafe`, Metal, F16 cache,
context 4,096; the drafter is not bound, so every number here is the
target's own.

**Sampling.** The 512-token prose array, 128 tokens, six interleaved
pairs: greedy 28.16 to 28.46 tokens/s (mean 28.30), the profile's
sampling (temperature 1, top-k 0, top-p 1) 18.49 to 18.86 (mean 18.75),
34 % slower. Over 128 tokens the sampled path spends 18 ms a token more,
the host sorting all 200,058 logits.

**The batch split** (`bench --profile-prefill`, prompts of the first R
tokens of `wiki.test.raw`, 20 runs; profiling serializes the kernels, so
a step reads above plain decode's 28.7 GPU ms):

| Rows | 1 | 2 | 4 | 8 | ms a row |
| --- | ---: | ---: | ---: | ---: | ---: |
| Command buffer | 32.0 | 42.3 | 61.0 | 97.2 | 9.31 |
| Kernels attributed | 39.2 | 48.0 | 67.3 | 103.7 | 9.21 |
| NVFP4 experts | 7.88 | 14.89 | 29.03 | 58.45 | 7.22 |
| Q8_0 experts (stored 20–23) | 1.16 | 2.29 | 4.65 | 9.42 | 1.18 |
| Q8_0 projections and head | 11.75 | 13.75 | 14.49 | 14.83 | 0.44 |
| Everything else | 18.41 | 17.07 | 19.13 | 21.00 | 0.37 |

The experts are 91 % of what a row adds: every row reads its own eight,
and nothing else grows with the batch. Over 1,024 prose rows
(`--expert-counts`), 2 rows touch 12.8 distinct experts, 4 touch 20.2
and 8 touch 30.7: 0.80, 0.63 and 0.48 of the experts read today. An
expert kernel that read each distinct expert once would, by those
ratios (an estimate, not a measurement), take a 4-row batch's experts
from 33.7 ms to about 21 ms.

**The Q8_0 projections** (`make bench-matvec-rows ARGS='8 inkling'`,
synthetic weights of Inkling's shapes): the multi-row matmul holds
223 to 262 GB/s from 2 to 8 rows on 3072×2304, 2304×3072 and 9216×2304,
and the 201,024-row head takes 2.12 ms at 2 rows and 2.21 ms at 8,
against 1.90 ms for one. A few-row Q8_0 kernel has nothing to win. A
verify that computes the head for each row with the 1-row matvec instead
pays 1.90 ms a row: 15.3 ms at 8.

**One row.** The 1-row batch path runs the loop's 2304×64 F32 gain and
forget projections as a matvec at 24 GB/s (4.74 ms a step, 192 of them);
the 2-row path's matmul does the same in 2.08 ms. Plain decode does not
take that path: routed to the matmul, decode's GPU time stayed at 28.6 ms
a token, and the change was not kept. Decode's wall time is 31.1 ms a
token against 28.6 on the GPU.

**Depth** is not measured here: `bench --verify-rows` needs a drafter,
so the 4,096 and 16,384 tails of 2, 4 and 8 rows move to the drafter's
binding.

What it decides for the drafter: sampling from the device's top-k is
worth its own change (a third of sampled decode); the expert kernel is
the per-row cost to cut, not the Q8_0 projections; and a verify computes
its R rows' logits with the matmul.

## Sampling from the device's top-k (2026-11-27)

The same machine; nuclis at `870cec6` (before) and the same tree with
the full distribution drawn from the readback (after), `ReleaseSafe`,
Metal, F16 cache, context 4,096, no drafter. `bench --prompt-tokens
prompt-512.json --max-tokens 128 --repeat 1 --warmup 0 --temperature 1
--seed i` (the profile's options: top-k 0, top-p 1, min-p 0), eight
interleaved pairs, seeds 1 to 8, the order alternating per pair. Another
session shared the machine, so the numbers are provisional:

| Decode tok/s | Mean | Range |
| --- | ---: | ---: |
| Before (sorts 200,058 logits on the host) | 20.78 | 20.68 to 21.17 |
| After (draws from the 256-entry readback) | 31.79 | 31.66 to 31.93 |
| Greedy, after (three runs) | 34.10 | 33.87 to 34.23 |

Sampled decode is 53 % faster, 16.7 ms a token less, and 7 % below greedy
where it was 34 % below. No token of the 1,024 the pairs generated fell
back to the full logits; prefill is unchanged (305.9 to 308.9 tokens/s on
both sides).

**The same tokens.** `generate --json` on the same array, 128 tokens:
seeds 1 to 5 at temperature 1 emit the identical sequence before and
after, and so do seeds 1 and 2 at temperature 1.5 (one fallback) and 2
(101 and 114 of 128 fell back: a hot distribution puts the draw past the
256 candidates). Seeds 1 and 2 with `--logits`, which keeps the full
reference path, match the readback runs. At temperature 2 decode is 21.99
to 22.91 tokens/s after against 21.38 to 21.49 before: a fallback costs
what the old path did.

## The DSpark drafter on the CPU (2026-11-27)

The same machine; nuclis at `870cec6` with the DSpark binding and CPU
reference on top, `ReleaseFast`, CPU only. `zig build test-generation --
<UD-Q4_K_XL> --draft-stats --draft-model <dspark> --stats-tokens 160`,
seed 1: per kind the target decodes 167 tokens past the prompt, then at
each of the first 160 positions the drafter, committed up to there, runs
one block from the token taken there. Prose is the raw lighthouse
paragraph (206 tokens); code and explanation are chat turns at the
profile's medium effort (53 and 40 tokens), so their continuations open
with the model's reasoning. Temperature 1 is the full-vocabulary softmax,
no top-k or top-p.

**E(k)**, the tokens a verify of k drafts keeps (1 + the expected
accepted drafts); "draws" is the loop's rule, every emitted token a target
draw against the greedy chain (spec § 5.6), estimated as the target's
probability of each draft where the continuation matched the drafts before
it; "p/q" is `min(1, p/q)` against a chain drawn from the drafter's own
softmax (full vocabulary; the format's sampled drafting draws from its
top 64), by the coupling along the continuation:

| Kind | Rule | k=1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prose | greedy | 1.431 | 1.588 | 1.638 | 1.638 | 1.638 | 1.638 | 1.638 |
| prose | T 1, draws | 1.293 | 1.374 | 1.388 | 1.390 | 1.390 | 1.390 | 1.390 |
| prose | T 1, p/q | 1.439 | 1.596 | 1.632 | 1.639 | 1.640 | 1.640 | 1.640 |
| code | greedy | 1.794 | 2.419 | 2.875 | 3.206 | 3.425 | 3.556 | 3.631 |
| code | T 1, draws | 1.679 | 2.129 | 2.399 | 2.565 | 2.668 | 2.729 | 2.767 |
| code | T 1, p/q | 1.768 | 2.296 | 2.615 | 2.806 | 2.930 | 3.002 | 3.048 |
| explanation | greedy | 1.588 | 1.875 | 2.019 | 2.106 | 2.125 | 2.131 | 2.131 |
| explanation | T 1, draws | 1.690 | 2.147 | 2.420 | 2.580 | 2.662 | 2.703 | 2.721 |
| explanation | T 1, p/q | 1.750 | 2.217 | 2.484 | 2.633 | 2.711 | 2.747 | 2.761 |

Acceptance by depth, given the drafts before were accepted, greedy: prose
43, 36, 32 % then none past depth 3; code 79, 79, 73, 73, 66, 60, 57 %;
explanation 59, 49, 50, 61, 21, 33, 0 %. By the greedy chain's top
probability, accepted greedy / at temperature 1 (draws):

| Top probability | prose | code | explanation |
| --- | ---: | ---: | ---: |
| ≥ 0.9 | 80 / 71 % | 91 / 90 % | 84 / 88 % |
| 0.7–0.9 | 54 / 42 % | 60 / 64 % | 49 / 51 % |
| 0.5–0.7 | 26 / 25 % | 46 / 36 % | 38 / 32 % |
| < 0.5 | 17 / 15 % | 16 / 22 % | 23 / 13 % |

**Base-256 containment.** The chain's capped argmax lay among the 256
largest of its base logits (the target head on the drafter row, before
the Markov bias) at 84.1, 84.0 and 71.2 % of positions greedy (prose,
code, explanation) and 78.4, 82.3, 84.7 % at temperature 1; along the
continuation the drafter's softmax put 22, 23 and 18 % of its mass outside
those 256. The bias is not a reranking of the head's top: `markov_w2.bias`
alone gives token 220 +5.8. A device chain cut to the base top-256 would
change a sixth to over a quarter of the drafts, so the chain runs over
the full vocabulary on Metal too.

**Priced** with the costs above: decode 32.7 ms, a verify of R = k + 1
rows 28.5 + 8.6 R ms (the batch table, 2 ≤ R ≤ 8), the head on R rows
+0.3 ms, the drafter's pass 9.5 ms (an estimate: the CPU reference takes
0.73 to 0.93 s a block with its chain), recovery and commit 2.5 ms with a
tape. Speedup `E · 32.7 / C`:

| Kind | Rule | k=1 | 2 | 3 | 4 | 5 | 7 | Best |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| prose | greedy | 0.81 | 0.78 | 0.71 | 0.64 | 0.58 | 0.49 | 0.81 at 1 |
| prose | T 1, draws | 0.73 | 0.67 | 0.60 | 0.54 | 0.49 | 0.41 | 0.73 at 1 |
| code | greedy | 1.01 | 1.19 | 1.25 | 1.25 | 1.21 | 1.08 | 1.25 at 3–4 |
| code | T 1, draws | 0.95 | 1.05 | 1.04 | 1.00 | 0.94 | 0.83 | 1.05 at 2 |
| code | T 1, p/q | 1.00 | 1.13 | 1.14 | 1.09 | 1.04 | 0.91 | 1.14 at 3 |
| explanation | greedy | 0.90 | 0.92 | 0.88 | 0.82 | 0.75 | 0.64 | 0.92 at 2 |
| explanation | T 1, draws | 0.95 | 1.05 | 1.05 | 1.01 | 0.94 | 0.81 | 1.05 at 2–3 |
| explanation | T 1, p/q | 0.99 | 1.09 | 1.08 | 1.03 | 0.96 | 0.82 | 1.09 at 2 |

Code pays at every rule from 2 drafts and best at 3 to 4; explanation at
temperature 1 pays by 5 to 9 % at 2 to 3, greedy does not; raw prose
never does. The profile samples at temperature 1, where the loop's rule
reaches 1.04 to 1.05 at 3 drafts on the two chat kinds. So the work goes
on to the Metal drafter, at 3 drafts, with its cost measured rather than
estimated, and `min(1, p/q)` is worth 4 to 10 % over the loop's rule at
the same length. The entry stays off until a Metal run pays.

**Correctness.** The CPU loop with the drafter is greedy-identical to the
plain loop through `engine.runLoop` (`inkling2-dspark-speculative-cpu`:
5 of 6 drafts accepted over 12 tokens, the forced token, the budget, EOS
after 65 tokens, cancellation, and the context limit, where a block that
does not fit drafts nothing). The block's rows and greedy chain on the
`inkling2-quick-brown` prompt are pinned in `tests/fixtures/inkling2-dspark`.

## The DSpark drafter on Metal (2026-11-27)

The same machine; nuclis at `3e874ee` with the Metal drafter and the
convolution tape on top, `ReleaseSafe`, Metal, F16 cache, context 32,768,
nothing else on the GPU. The prompts are this run's token arrays
(`tests/fixtures/run-2026-11-27-inkling2/prompt-{512,4096,16384}.json`,
prefixes saved under `.zig-cache/`) and the raw code prompt.

**Correctness.** The block's rows on the `inkling2-quick-brown` prompt
meet the CPU rows in `tests/fixtures/inkling2-dspark` to 3.7e-2 max /
4.6e-3 relative RMS through the half-operand tiles and to 1.6e-4 / 3.0e-6
through the generic F32 kernels; the anchor and all 7 greedy drafts are
the CPU's either way (`inkling2-dspark-trace-metal{,-generic}`). The
loop with the drafter is greedy-identical to the plain loop through
`engine.runLoop` (`inkling2-dspark-speculative-metal`: 5 of 6 drafts
accepted over 12 tokens, and the forced token, budget, EOS, cancellation
and context checks). Recovery from the tape at every accepted length of a
4- and an 8-row batch meets sequential F32 steps within the family's
bounds, 5.1e-5 max on the generic tiles (`inkling2-generation-metal`).

**One batch** (`bench --speculative on --verify-rows R --accept R−1`,
p_min 0, 16 batches, mean of 3 runs after a warmup; ms):

| Depth | R | Propose | Verify | Recover | Commit | C | 28.5 + 8.6 R |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 | 4.77 | 41.16 | 0.32 | 0.33 | 46.68 | 45.7 |
| 512 | 4 | 6.08 | 59.24 | 0.32 | 0.33 | 66.08 | 62.9 |
| 512 | 8 | 8.73 | 94.24 | 0.31 | 0.34 | 103.72 | 97.3 |
| 4,096 | 2 | 5.15 | 45.43 | 0.32 | 0.33 | 51.33 | |
| 4,096 | 4 | 6.46 | 65.90 | 0.32 | 0.33 | 73.11 | |
| 4,096 | 8 | 9.09 | 108.05 | 0.31 | 0.34 | 117.90 | |
| 16,384 | 2 | 5.96 | 52.27 | 0.32 | 0.33 | 58.98 | |
| 16,384 | 4 | 7.28 | 79.14 | 0.32 | 0.33 | 87.18 | |
| 16,384 | 8 | 9.91 | 134.18 | 0.31 | 0.34 | 144.85 | |

At 512 a verify of R rows is 0.90 to 0.97 of the batch-split fit. With
depth the verify's rows each attend over the whole context: from 512 to
16,384 a 2-row batch gains 11.1 ms and an 8-row one 39.9 ms. The block
always runs 8 rows, so propose is 4.1 ms of block and head plus 0.66 ms
a draft. Before the block's rows shared one attention pass, each of the
8 read the cache on its own: propose at 7 drafts was 9.40, 10.63 and
13.78 ms at the three depths, against 8.73, 9.09 and 9.91 after. The
recovery's 48 history shifts take 0.31 ms.

**The matrix** (`make spec-matrix ARGS='--model inkling2_dspark_pair
--contexts 512,4096,16384,code --sampling greedy --drafts 2-7 --repeat
5'`, then `--contexts 512,4096 --sampling instruct --drafts 2-4`; 128
tokens, p_min 0.7, five interleaved off/on pairs a cell; "instruct" is the
profile's sampling, temperature 1, top-k 0, top-p 1, seed 0). Off → on
decode tokens/s and the mean ratio (range):

| Context | Draft 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 32.07 → 35.45, 1.106× | 31.99 → 36.93, 1.154× | 31.96 → 37.87, **1.186×** | 32.01 → 35.97, 1.123× | 31.99 → 35.49, 1.110× | 32.03 → 34.97, 1.093× |
| 4,096 | 30.09 → 34.93, 1.161× | 30.09 → 35.11, 1.167× | 30.04 → 34.99, 1.164× | 30.08 → 35.27, **1.174×** | 30.13 → 34.74, 1.153× | 30.09 → 34.33, 1.142× |
| 16,384 | 27.24 → 30.26, 1.110× | 27.28 → 30.62, **1.124×** | 27.25 → 29.67, 1.088× | 27.34 → 28.83, 1.056× | 27.25 → 28.74, 1.055× | 27.28 → 28.34, 1.040× |
| code | 33.69 → 44.23, 1.311× | 33.63 → 46.46, 1.381× | 33.69 → 48.01, 1.426× | 33.66 → 45.97, 1.365× | 33.68 → 48.25, 1.432× | 33.65 → 49.18, **1.462×** |
| 512, sampled | 31.51 → 32.04, 1.016× (0.99–1.04) | 31.53 → 32.74, 1.038× (1.01–1.08) | 31.51 → 31.77, 1.019× (0.91–1.10) | | | |
| 4,096, sampled | 29.84 → 29.91, 0.991× (0.95–1.11) | 29.71 → 30.13, 0.994× (0.90–1.13) | 29.71 → 29.95, 1.045× (0.88–1.09) | | | |

The greedy pairs' ranges are within 0.02 of their means. Greedy pays in
every cell, most on code (1.46× at 7 drafts, 3.53 tokens a batch); prose
peaks at 4 drafts at 512 (2.19 tokens a batch; the accepted drafts
stop rising past 5), at 5 at 4,096, and at 3 at 16,384, where the
verify's depth cost takes the rest. At the profile's sampling a batch
keeps 1.74 to 2.03 tokens and every cell is within its own noise of 1.00×:
the pairs spread by ±10 %, the two sides of a pair not sampling the same
continuation. The recovery's mean of 0.3 to 1.4 ms includes one rewind and
replay a run, at the budget, where the loop cuts a batch it had already
recovered (66.8 ms of the 83.4 ms recovery in the 512, 5-draft cell).

The entry stays off: greedy is not the profile's sampling, and sampled
decode does not gain.

## The drafter's policy and verdict (2026-11-27)

The same machine and method as the Metal drafter's section; nuclis at
`6a0891e` with the chain's stop (`draft.Stop`) on top. `make spec-matrix`
on `inkling2_dspark_pair`, 128 tokens, interleaved off/on pairs (3 greedy,
5 to 8 sampled); greedy pairs agree to ±0.01 unless noted.

**The threshold.** Greedy speedup by `--draft-p-min` and draft length:

| Context | p_min | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 0 | 1.028 | 1.048 | 1.014 | 0.877 | 0.797 | 0.734 |
| 512 | 0.5 | 1.086 | 1.141 | 1.143 | 1.062 | 1.032 | 1.019 |
| 512 | 0.7 | 1.110 | 1.156 | 1.186 | 1.131 | 1.112 | 1.097 |
| 512 | 0.9 | 1.123 | 1.189 | 1.180 | 1.158 | 1.143 | 1.131 |
| 4,096 | 0 | 1.132 | 1.086 | 0.975 | 0.927 | 0.832 | 0.757 |
| 4,096 | 0.5 | 1.157 | 1.148 | 1.132 | 1.117 | 1.081 | 1.057 |
| 4,096 | 0.7 | 1.162 | 1.170 | 1.164 | 1.172 | 1.155 | 1.140 |
| 4,096 | 0.9 | 1.187 | 1.189 | 1.187 | 1.188 | 1.175 | 1.165 |

(0.3 and 0.8 sit between their neighbours.) Without a stop, every
position past the third costs more than it keeps.

**The chain's product.** `--draft-chain-min τ` stops before a position
that would take the product of the chain's top probabilities below τ
(p_min 0), drafts 3 / 4 / 5 / 7:

| τ | 512 | 4,096 |
| ---: | --- | --- |
| 0.2 | 1.140, 1.129, 1.059, 1.023 | 1.142, 1.109, 1.102, 1.060 |
| 0.31 | 1.185, 1.176, 1.115, 1.085 | 1.195, 1.180, 1.182, 1.145 |
| **0.4** | **1.228, 1.229**, 1.166, 1.134 | **1.223**, 1.190, 1.195, 1.168 |
| 0.5 | 1.205, 1.167, 1.120, 1.087 | 1.213, 1.199, 1.198, 1.172 |
| 0.5 with p_min 0.9 | –, 1.175, 1.161, 1.132 | –, 1.210, 1.198, 1.171 |

At τ 0.4 and 3 drafts a batch keeps 2.19 tokens at 512 and 2.31 at
4,096, against 2.05 and 2.12 with p_min 0.9: the product cuts the chain
where its last positions stop paying, which a per-position threshold does
not see. Off ran at 31.96 and 30.13 tokens/s, the control's rates, so the
gain is not a slow baseline.

**Back-off.** After a batch that kept no draft, skipping the next one or
two batches (p_min 0.9, drafts 3 to 5) gave 1.128 to 1.196, and drafting
one probe position gave 1.118 to 1.224 with pairs from 0.90 to 1.59: neither
beats the control (1.158 to 1.189). Not kept.

**Sampled acceptance.** `generation-check --draft-stats` on Metal at
temperature 1, 3 drafts: `min(1, p/q)` with the chain drawn from the
drafter keeps 1.623 against 1.482 under the target-draw rule on prose,
2.397 against 2.198 on code and 2.431 against 2.359 on explanation: +0.07
to +0.20 a verify, under the +0.25 that would justify changing the
acceptance contract. The loop keeps the target-draw rule.

**The profile's sampling** (temperature 1, top-k 0, top-p 1), 512:

| p_min | Draft | Speedup (pairs) |
| ---: | ---: | --- |
| 0.7 | 2 | 1.052 (0.95–1.10), 1.057 (0.94–1.30), 1.072 (0.84–1.52) |
| 0.9 | 2 | 1.104 (0.99–1.16), 1.066 (0.95–1.33), 0.901 (0.82–1.10) |
| 0.7 | 3 | 0.963 (0.87–1.07), 1.030 (0.96–1.21) |
| 0.9 | 3 | 1.100 (0.96–1.25), 1.086 (0.93–1.40) |
| 0.7 | 4 | 0.942 (0.91–1.01), 1.053 (0.87–1.51) |
| 0.9 | 4 | 1.061 (0.89–1.32) |

A sampled pair draws both runs from one seed, but only 1 or 2 pairs in 5
to 8 emit the same tokens; the others decode different text, whose own
acceptance moves the ratio more than the drafter does. Repeats of one cell
span 0.90 to 1.10.

**Verdict.** Greedy meets the goal (1.15× at 512 and 1.08× at 4,096: 1.23
and 1.22 at τ 0.4); the profile's sampling, which is how the entry runs,
does not show 1.08× and has cells below 1.00. The entry stays off; its
verdict carries 3 drafts and the stop `chain_min 0.4` for a session that
turns drafting on, and no `max_depth` (greedy stays above 1.00× at 16,384
in the Metal drafter's section). Not measured: τ 0.4 under sampling, and
the agent's task list with drafting on.

## Decode kernel, top-k, controller, and dispatch pass (2026-11-28)

M4 Pro, 48 GB; `ReleaseSafe`, Metal, F16 cache, context 32,768; interleaved
5-pair A/B (`make speed` and sampled sibling, `fc3a590` saved base vs this
change, nothing else on the GPU), `prompt-{512,4096}.json` from
`tests/fixtures/run-2026-11-27-inkling2/`, 32 decode tokens / 16 verify
batches, prefixes restored from `.zig-cache/speed/prefix`.

| Workload | `fc3a590` | After | Change | Pairs |
| --- | ---: | ---: | ---: | --- |
| 512 decode, greedy (off) | 32.33 tok/s | 39.21 tok/s | +21.30 % | +20.86 to +21.35 % |
| 512 decode, `T=1` (off) | 31.80 tok/s | 39.02 tok/s | +22.69 % | +22.27 to +22.83 % |
| 4,096 decode, greedy (off) | 30.21 tok/s | 36.16 tok/s | +19.69 % | +19.60 to +19.76 % |
| 512 verify `R=4`, `a=1`, greedy | 72.28 ms | 65.61 ms | −6.67 ms (+9.23 %) | +8.94 to +9.65 % |
| 4,096 verify `R=4`, `a=1`, greedy | 79.06 ms | 72.38 ms | −6.68 ms (+8.45 %) | +8.06 to +8.84 % |
| 512 verify `R=4`, `a=1`, `T=1` (total) | 80.05 ms | 72.05 ms | −8.00 ms (+10.00 %) | +9.55 to +10.88 % |
| 512 verify `R=4`, `a=1`, `T=1` (verify only) | 69.93 ms | 62.37 ms | −7.56 ms (+10.81 %) | +10.65 to +10.89 % |

- **Sampling parity and agreement.** Sampled `T=1` decode sits within 0.5 %
  of greedy (39.02 vs 39.21 tok/s; unprofiled GPU busy time 24.98 vs 24.96 ms,
  host gap 0.48 ms). `generate --max-tokens 32 --json` matches `fc3a590`
  token-for-token on both greedy (`T=0`) and sampled (`T=1 --seed 1`).
- **Profile breakdown (`--profile`, 512 decode).** Dispatches per decode step
  fell from 2,492 to 1,073 (−56.9 %); attributed GPU time is 25.3 ms/step
  (24.8 ms command-buffer time), with 67.5 % in matrix kernels (17.10 ms),
  15.9 % other (4.02 ms), 12.3 % attention (3.12 ms; `attention_heads_f16_128_biased`
  alone is 2.77 ms at 37.5 GB/s), 4.3 % norms (1.08 ms), and 0.1 % selection
  (0.016 ms greedy; 0.043 ms at `T=1`, down from 0.471 ms). Loop controller
  kernels fell from 12.34 ms (480 dispatches) to 1.98 ms (144 dispatches).
- **Kept vs dropped.** Kept: 10-bit radix-histogram batched `nu_topk` (4
  passes, 1-pass `k=1` fast path, contiguous verify batch), specialized
  F32/BF16 matvecs (`_r1` for `rows <= 128`), fused/batched 3-module loop
  controller over a single wrapped `LoopSpan`, dedicated NVFP4/Q8_0 expert
  decode kernels (32 lanes/row on `columns >= 2048`, 8 lanes/row on
  `columns < 2048`), fused expert gate-up + SITU (+0.4 % decode, +0.3 %
  verify over unfused), fused FFN tail `combine_conv_add`, fused K/V
  `kv_conv_norm_store`, fused `short_conv_step_res`, `depth_mix_cur` /
  `depth_mix_cur_norm`, `rmsnorm3`, `clip_relative_bias` (1 head per 256-thread
  group; an earlier 24-head-loop 32-thread variant took 1.01 ms vs 0.48 ms),
  1-SIMD-group `route_biased_128`, merged `q+gate+rel+sink` / `k+v` /
  `k+dk` / `v+dv` projections, pre-resolved plan weights, and flat C-array
  ObjC bridge. Dropped: 8-lanes/row NVFP4 on `gate_up` (`columns = 2304`,
  regressed 245.8 → 219.3 GB/s); double-buffered `nu_embed` (unneeded with
  host gap already at 0.48 ms). Every new and touched pipeline reports
  `MAX THREADS = 1024` under `nuclis bench --kernel-stats`.

## Prefill expert tiles, relative bias fusion, and chunk attention (2026-11-28)

16-core Apple M4 Pro, 48 GB, AC power; `ReleaseSafe`, Metal, F16 cache,
context 32,768 (65,536 for 65,407), no drafter, greedy; interleaved A/B pairs
against saved base `a2342f6` (`prompt-{512,4096,16384,32639,65407}.json` from
`tests/fixtures/run-2026-11-27-inkling2/`, `--max-tokens 1`, 5 pairs at
512/4,096, 3 at 16,384, 2 at 32,639, 1 pair at 65,407):

| Prompt | 2026-11-27 baseline | `a2342f6` | After | vs `a2342f6` | Pairs |
| ---: | ---: | ---: | ---: | ---: | --- |
| 512 | 282.43 tok/s | 323.11 tok/s | **385.32 tok/s** | +19.25 % | +18.46 to +19.96 % |
| 4,096 | 325.98 tok/s | 385.44 tok/s | **451.13 tok/s** | +17.04 % | +17.01 to +17.06 % |
| 16,384 | 274.39 tok/s | 357.52 tok/s | **425.28 tok/s** | +18.95 % | +18.93 to +18.96 % |
| 32,639 | 281.95 tok/s | 321.86 tok/s | **389.08 tok/s** | +20.89 % | +20.88 to +20.89 % |
| 65,407 (64K ctx) | 232.03 tok/s | 260.27 tok/s | **308.57 tok/s** | +18.56 % | single pair |

- **Decode non-regression and agreement (`make speed`, 5 pairs vs `a2342f6`).**
  512 decode 39.07 → 39.11 tok/s (+0.09 %, NOISE), 4,096 decode 36.12 →
  36.13 tok/s (+0.04 %, NOISE). `generate --max-tokens 32 --json` matches
  `a2342f6` token-for-token on both greedy (`T=0`) and sampled (`T=1 --seed 1`).
- **Memory.** Shrinking `Plan.bias_table` from `chunk × heads × max_extent`
  to `min(chunk, max_verify_rows) × heads × max_extent` saves 99.1 MiB of
  scratch (100.7 → 1.57 MiB) with zero chunk `bias_table` traffic (9.6 GB/chunk
  eliminated).
- **32,639 chunk profile (`--profile-prefill`, 1,024-row chunk).** Attributed
  GPU time dropped from 3,696 ms (2026-11-27 baseline) to **2,663.9 ms**
  (unprofiled 2,621 ms/chunk, −27.9 %):
  - Matrix: **1,883.0 ms** (70.7 %): NVFP4 experts 1,193.9 ms (down from
    1,434 ms; `64` bucket 565.6 + 277.3, `32` bucket 133.4 + 66.0, `16` bucket
    101.2 + 50.5), Q8_0 experts 111.3 ms (down from 140 ms), Q8_0 dense
    projections 522.1 ms, F32/BF16 loop and small projections 55.7 ms.
  - Attention: **602.4 ms** (22.6 %, down from 1,057 ms including `bias_table`,
    −43.0 %): `chunk_scores_h_rel` 276.9 ms, `chunk_values_h_128` 251.8 ms,
    `chunk_stats_sink` 65.4 ms (`clip_relative_bias` 0 ms).
  - Other: **158.9 ms** (6.0 %): `short_convolution` + `_dynamic` 31.4 ms
    (down from 122 ms), `control_blend` 18.3 ms, `situ_mul_rows_h*` 17.4 ms,
    `combine_experts` 15.3 ms, `control_join` 14.7 ms, `depth_mix*` 26.3 ms,
    `l2_clip_rows` 9.8 ms (down from 155 ms, −93.7 %), `gather_rows` 8.5 ms,
    `sigmoid_gate` 4.9 ms.
  - Norms: **18.2 ms** (0.7 %): `depth_mix_cur_norm` 10.1 ms, `rmsnorm3` 5.5 ms,
    `rmsnorm` 1.4 ms, `rmsnorm_unweighted` 1.24 ms.
- **16-core M4 Pro compute ceiling.** `system_profiler` confirms 16 GPU cores
  (~6.1 TFLOP/s theoretical FP32 peak; dense `64×64` half-operand `simdgroup_matrix`
  tiles plateau at 5.25–5.32 TFLOP/s across all encodings from IQ1_S to Q8_0,
  ~87 % of peak). One 1,024-row chunk executes 8.884 TFLOP of matrix
  multiplications (1,670 ms at 5.32 TFLOP/s) plus 2.878 TFLOP of 32K attention
  (541 ms at 5.32 TFLOP/s). Adding DRAM-bound softmax (65 ms at ~273 GB/s),
  non-matrix ops and F32 controllers (~200 ms), and ~11.7 % MoE remainder
  padding (~135 ms) yields a physical floor of ~2,610 ms/chunk (~392 tok/s) at
  32,639 and ~2,260 ms/chunk (~453 tok/s) at 4,096; the measured 389.1 and
  451.1 tok/s sit within 1 % of that ceiling.
- **Kept vs dropped.** Kept: bit-manipulation `nu_tile_nvfp4` (`nu_e2m1_bits` +
  `nu_ue4m3_scaled`), 8-SG/TG `nu_l2_clip_rows` (preserving exact `v * v`
  summation order), fused `r · B` relative bias (`nu_chunk_scores_{rel,h_rel}`),
  `32×128` `DK=32` `acc[4][4]` F16 `nu_chunk_scores_h_rel` with direct
  `simdgroup_store` fast path on fully visible unbiased tiles and `p.scale`
  folded into `qs` (retaining F32 MMA on `nu_chunk_scores_h` and
  `nu_chunk_values_h` for non-Inkling families and `generic_only`), 1-pass
  `float4` `nu_chunk_stats*` (`len >= 256`), single-TG 128-col F16 `nu_chunk_values_h_128`,
  3-bucket `64×64` (4-SG) / `64×32` (2-SG `acc[4][4]`) /
  `64×16` (2-SG `acc[4][2]`) `TK=32` padded (`KS=40`) expert tiles with
  `rem >= 49` split, expert-order contiguous `gate_up` + vectorized F16
  `nu_situ_mul_rows_h*` + contiguous F16 `down` input, packed 8-SG/TG
  `nu_rmsnorm_unweighted` for V-head norm, 16-row sliding-window 2-D
  `nu_short_convolution*`, and vectorized 2-D `nu_gather_rows`,
  `nu_combine_experts`, and `nu_sigmoid_gate`. Dropped: `float4` lane
  re-association in `nu_l2_clip_rows` (1-ULP shift broke `inkling2-trace-q8_0`),
  online FlashAttention `nu_attention_chunk_h_128_rel` (`v1` row-split −4.56 %
  at 4K; `v2` register-reuse spilled −18.3 % at 4K / −24.4 % at 16K), 256-thread
  8-SG `64×64×32` `acc[4][2]` tiles (−4.7 % from 1.33 vs 2.0 MMAs/load),
  periodic-flush `simdgroup_half8x8` accumulation (spilled 8.7× on `Q8_0` and
  overflowed large pre-scale expert sums), and `thread_elements()` scaling on
  `acc[4][4]` in `nu_chunk_scores_h_rel` (spilled 277 → 580 ms). Every pipeline
  reports `MAX THREADS = 1024` under `nuclis bench --kernel-stats`.
  Microbenchmarks are recorded in
  [metal-backend.md § Prefill expert tiles, chunk attention, and rowwise kernels](metal-backend.md#prefill-expert-tiles-chunk-attention-and-rowwise-kernels-2026-11-28).

## Decode attention, distinct-expert verify, and DSpark chain (2026-11-28)

16-core Apple M4 Pro, 48 GB, AC power; `ReleaseSafe`, Metal, F16 cache,
context 32,768; interleaved 3-pair A/B against saved base `8973d55`
(`make speed`, `prompt-{512,4096,16384}.json` from
`tests/fixtures/run-2026-11-27-inkling2/`, 32 decode tokens / 16 verify
batches, prefixes restored from `.zig-cache/speed/prefix`):

| Workload | `8973d55` | After | Change | Pairs |
| --- | ---: | ---: | ---: | --- |
| 512 decode, greedy (off) | 39.26 tok/s | **44.63 tok/s** | +13.68 % | +13.46 to +13.84 % |
| 4,096 decode, greedy (off) | 36.36 tok/s | **42.87 tok/s** | +17.91 % | +17.88 to +18.12 % |
| 512 verify `R=2`, `a=0` | 47.15 ms | **41.38 ms** | −5.77 ms (+12.25 %) | KEEP |
| 512 verify `R=4`, `a=1` | 65.05 ms | **58.43 ms** | −6.62 ms (+10.18 %) | KEEP |
| 512 verify `R=8`, `a=3` | 100.62 ms | **97.23 ms** | −3.39 ms (+3.37 %) | KEEP |
| 4,096 verify `R=2`, `a=0` | 51.80 ms | **42.90 ms** | −8.90 ms (+17.18 %) | KEEP |
| 4,096 verify `R=4`, `a=1` | 72.01 ms | **62.51 ms** | −9.50 ms (+13.19 %) | KEEP |
| 4,096 verify `R=8`, `a=3` | 123.38 ms | **101.06 ms** | −22.32 ms (+18.09 %) | KEEP |
| 16,384 verify `R=2`, `a=0` | 59.83 ms | **46.40 ms** | −13.43 ms (+22.44 %) | KEEP |
| 16,384 verify `R=4`, `a=1` | 86.60 ms | **67.82 ms** | −18.78 ms (+21.69 %) | KEEP |
| 16,384 verify `R=8`, `a=3` | 142.76 ms | **108.69 ms** | −34.07 ms (+23.86 %) | KEEP |

The final `depth_mix_cur_join` fusion (−48 dispatches on decode and verify) and
5-row `nu_matvec_multi_rows` routing were added after the idle run above and
verified on a follow-up 3-pair A/B on a shared GPU (decode +18.9 % / +19.8 %,
verify +10.0 to +24.1 % across all nine cells; 512 decode dispatches fell
further from 853 to **805** per step, −67.7 % vs `fc3a590`'s 2,492). Sampled
`T=1, top_p=0.95` decode parity stays within 0.2 % of greedy with zero
readback fallbacks.

**Speculative decode (`make spec-matrix`)**, `inkling2_dspark_pair`, 128
tokens, 3 interleaved off/on pairs per cell, `draft = 3`, `chain_min = 0.4`,
`p_min = 0` (greedy, idle AC power):

| Context | Off (plain) | On (DSpark) | Speedup | Phase split (propose / verify / C) |
| --- | ---: | ---: | ---: | --- |
| 512 | 44.17 tok/s | **50.85 tok/s** | **1.151×** | 5.8 / 36.5 / 42.3 ms (recover 0.0, commit 0.0) |
| 4,096 | 42.74 tok/s | **50.47 tok/s** | **1.181×** | 6.1 / 38.0 / 44.1 ms (recover 0.0, commit 0.0) |
| 16,384 | 39.54 tok/s | **40.37 tok/s** | **1.018×** | 7.1 / 44.5 / 51.6 ms (recover 0.0, commit 0.0) |
| code | 44.72 tok/s | **58.97 tok/s** | **1.312×** | 5.8 / 41.0 / 46.8 ms (recover 0.0, commit 0.0) |

- **Sampled drafting verdict.** Under the profile's sampling (`T=1, top_k=0,
  top_p=1`), `Stop.cut` now allows `n = 0` drafts when `p_0 < chain_min` so a
  low-confidence step skips speculative verify and decodes plainly. At
  `chain_min = 0.55`, `draft = 3` (3 pairs, battery/shared GPU), speedup read
  1.069× at 512, 1.021× at 4,096, and 1.018× on code (`draft = 4` dropped to
  0.882× with only 0.37–0.40 accepted drafts/batch). Because Inkling 2's
  48-application MoE verify has a ~1.6× DRAM floor over plain decode (~16
  distinct experts/layer at `R ≈ 2.7`), sampled acceptance does not reach a
  consistent 1.08× gain without cells below 1.00×; the catalogue entry keeps
  `speculative = false`.
- **Memory and dispatch counts.** Fusing `r · B[d]` relative bias and `l2_clip`
  directly into decode/verify attention deleted `Plan.bias_table` completely
  (−1.57 MiB; −100.7 MiB total vs `fc3a590`). Decode dispatches fell from 1,073
  to **805** per token (attention share 12.3 → 7.5 %, with
  `attention_heads_f16_128_g3_rel` at 5.1 %).
- **Numerical agreement.** `inkling2-trace-f32` (max abs 4.58e-5, rel RMS
  6.99e-7), `inkling2-trace-f16` (3.04e-3 / 1.28e-4), `inkling2-trace-q8_0`
  (6.34e-2 / 2.64e-3), `inkling2-generation-metal`, and
  `inkling2-dspark-{trace-metal,trace-metal-generic,speculative-metal}` all
  hold inside their pinned tolerances; every pipeline in the library reports
  `MAX THREADS = 1024` under `nuclis bench --kernel-stats`.
  Kernel details are recorded in
  [metal-backend.md § Decode attention, distinct-expert verify, and DSpark chain](metal-backend.md#decode-attention-distinct-expert-verify-and-dspark-chain-2026-11-28).

## Combined-stack acceptance (2026-11-28)

16-core Apple M4 Pro, 48 GB, AC power, idle GPU (`WindowServer` 1.2 % GPU);
nuclis at `ec8fd6c`, `ReleaseSafe`, Metal, F16 cache, no drafter, greedy;
`make workload NAME='inkling2/*'` on the `tests/fixtures/run-2026-11-27-inkling2/`
arrays, 128 generated tokens, context 32,768 (65,536 for the last column),
mean of three runs to 32,639 and one at 65,407
([nuclis-2026-11-28-inkling2.json](../nuclis-2026-11-28-inkling2.json),
[-64k](../nuclis-2026-11-28-inkling2-64k.json)):

| Prompt tokens | 512 | 4,096 | 16,384 | 32,639 | 65,407 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Decode tok/s (2026-11-27) | 25.63 | 26.40 | 21.37 | 21.10 | 18.51 |
| **Decode tok/s (2026-11-28)** | **44.95** | **43.07** | **40.08** | **36.79** | **31.76** |
| Decode gain | 1.75× | 1.63× | 1.88× | 1.74× | 1.72× |
| Prefill tok/s (2026-11-27) | 282.43 | 325.98 | 274.39 | 281.95 | 232.03 |
| **Prefill tok/s (2026-11-28)** | **442.57** | **459.41** | **427.71** | **384.18** | **298.90** |
| Prefill gain | 1.57× | 1.41× | 1.56× | 1.36× | 1.29× |

- **Variance and shapes.** Sample standard deviations across the three repeats
  are 0.03–0.11 tok/s on decode and 0.07–0.14 tok/s on prefill through 16,384
  (6.24 at 32,639). The 64K run's 32,639 read 36.77 decode and 372.12 prefill.
  Shape workloads: `prose512` 44.99 decode / 441.50 prefill (was 27.87 /
  277.77); `prose4096` 43.20 / 460.05 (was 27.35 / 339.87); `code` 45.21
  decode, 126.1 ms first token (was 31.06, 143 ms).
- **Memory.** Session size stays 2,630 MiB at 32,768 and 3,654 MiB at 65,536;
  peak process RSS dropped 95 MiB from 3.49 GiB to **3.40 GiB** at 32,768
  (4.40 GiB at 65,536) after eliminating `Plan.bias_table`.
- **Sampled `T=1` parity.** Plain decode under Inkling 2's profile
  (`T=1, top_k=0, top_p=1`) reads 44.52 tok/s at 512 and 42.94 at 4,096
  (within 0.4 % of greedy's 44.71 / 43.04, zero readback fallbacks).

**Final `spec-matrix`** (`make spec-matrix ARGS='--model inkling2_dspark_pair
--contexts 512,4096,16384,code --sampling greedy --drafts 2-4 --p-min 0
--chain-min 0.4 --repeat 5 --fresh'`, then `--contexts 512,4096,code
--sampling instruct`, 128 tokens, 5 interleaved off/on pairs per cell):

| Context | Sampling | Draft 2 (off → on, ratio) | Draft 3 (off → on, ratio) | Draft 4 (off → on, ratio) |
| --- | --- | --- | --- | --- |
| 512 | greedy | 44.71 → 48.76 (**1.104×**, 1.03–1.11) | 44.71 → **51.35** (**1.148×**, 1.15–1.15) | 44.74 → 49.11 (**1.097×**, 1.10–1.10) |
| 4,096 | greedy | 43.04 → **52.01** (**1.209×**, 1.21–1.21) | 43.04 → 50.77 (**1.180×**, 1.18–1.18) | 42.99 → 50.16 (**1.167×**, 1.16–1.17) |
| 16,384 | greedy | 40.07 → **45.85** (**1.144×**, 1.14–1.15) | 40.15 → 42.65 (**1.063×**, 1.06–1.06) | 40.15 → 41.34 (**1.030×**, 1.03–1.03) |
| code | greedy | 44.89 → 59.47 (**1.325×**, 1.32–1.33) | 44.92 → **60.30** (**1.343×**, 1.34–1.34) | 44.90 → 58.18 (**1.296×**, 1.29–1.30) |
| 512 | instruct (`T=1`) | 44.52 → **48.26** (1.071×, 1.00–1.18) | 44.51 → 42.81 (0.992×, 0.84–1.02) | 44.50 → 41.92 (0.946×, 0.83–1.02) |
| 4,096 | instruct (`T=1`) | 42.94 → **44.82** (1.050×, 0.93–1.11) | 42.86 → 42.77 (1.002×, 0.95–1.04) | 42.87 → 40.57 (0.951×, 0.86–1.00) |
| code | instruct (`T=1`) | 44.29 → 43.56 (0.921×, 0.89–1.10) | 44.34 → 42.36 (0.950×, 0.85–1.07) | 44.28 → 40.66 (0.867×, 0.81–1.05) |

Host-timed recovery and commit stay 0.0 ms across every cell (propose
5.2–7.3 ms, verify 30.1–45.8 ms).

**Milestone goals scorecard:**
- **Plain decode (PASS):** 512 greedy 44.95 tok/s (goal ≥ 44), 512 sampled
  `T=1` 44.52 tok/s (goal ≥ 43, within 0.4 % of greedy), 4,096 greedy 43.07
  tok/s (goal ≥ 41), 32K 36.79 tok/s (goal ≥ 29), 64K 31.76 tok/s (goal ≥ 25).
- **Prefill (at 16-core ceiling):** 442.6 / 459.4 / 427.7 / 384.2 / 298.9
  tok/s across 512–65,407 (within 1 % of the 16-core M4 Pro 5.32 TFLOP/s
  half-MMA compute ceiling).
- **Speculative decode:** Greedy reaches 51.35 tok/s at 512 (`d=3`), 52.01 at
  4,096 (`d=2`), 45.85 at 16,384 (`d=2`), and **60.30 tok/s** (`1.343×`) on
  code (`d=3`) — bounded by the 16-core MoE distinct-expert DRAM floor (~16
  distinct experts/application at `R ≈ 2.7`) over the much faster 44.9 tok/s
  plain decode. Sampled `--raw` drafting stays at 0.87–1.07×, so the catalogue
  entry keeps `speculative = false` (re-measuring templated chat/agent `T=1`
  drafting on `make agent-eval` is a separate follow-up).

## Drafting in agent sessions (2026-11-29)

The same machine, AC power, the GPU otherwise idle; nuclis at `bc3ddc7`, a
Debug build (`zig build`), Metal, F16 cache, the profile's sampling
(`T=1`, `top_k 0`), effort medium; the DSpark drafter at draft 3 with
`chain_min 0.4`, turned on in the session with Ctrl-S. One `nuclis agent`
session in the nuplay workspace `spec-todo-bun` (a Bun TODO app from a
written spec), its first 25 entries, read from the session file's per-step
`stats` (`decode_seconds`, `accepted`, `drafted`, `verify_batches`):

| Steps | Context | Tokens | Decode tok/s | Drafts kept | Tokens a verify |
| --- | --- | ---: | ---: | ---: | ---: |
| 7 file writes (`write_file`) | 9,529–15,001 | 9,093 | **46.40** | 6,599 / 7,332 (90.0 %) | 3.65 |
| 1 reasoning (4,098 tokens, cut at its budget) | 5,363 | 4,153 | 43.47 | 2,537 / 3,784 (67.0 %) | 2.56 |
| 3 short calls and a prose plan | 3,886–4,228 | 1,322 | 37.06 | 774 / 1,273 (60.8 %) | 2.42 |

- **Against plain decode.** No matched off run was taken: plain decode on
  the record's workloads (`ReleaseSafe`, [Combined-stack acceptance](#combined-stack-acceptance-2026-11-28))
  is 43.07 tok/s at 4,096 and 40.08 at 16,384. File writes at 9.5–15k ran
  above both; the prose plan (36.1 tok/s, 59 % kept) ran below.
- **Across the session files.** Every Inkling session under
  `~/.nuclis/agent/sessions` with steps of at least 80 tokens (202 steps,
  drafting on in 86): calls with drafting kept 80 to 90 % of drafts at
  every depth below 32,768 and 75 % above it; reasoning kept 63 to 71 %.
  The off steps came from other sessions and builds, not pairs, so their
  rates (29 to 42 tok/s) are not a baseline.
- **Verdict.** The catalogue entry turns drafting on at draft 3 and
  `chain_min 0.4` up to 32,768 prompt tokens (`max_depth`), where the
  sessions' calls kept 75 % and gained nothing visible. Not measured: a
  matched off/on pair on the agent's task list (`make agent-eval`) in a
  `ReleaseSafe` build.

## Drafting at 32,639 (2026-11-29)

16-core Apple M4 Pro, 48 GB, AC power; nuclis at `4b8cdc6`, `ReleaseSafe`,
Metal, F16 cache, context 32,768. The GPU read 0 % device utilization over
the 20 seconds before the run (`ioreg` `IOAccelerator`) and 98 % median
during it. `make spec-matrix ARGS='--model inkling2_dspark_pair --contexts
32639 --sampling greedy --drafts 3 --p-min 0 --chain-min 0.4 --repeat 3
--fresh'`: the 32,639 `wiki.test.raw` array, 128 greedy tokens, three
interleaved off/on pairs.

| Context | Draft | Accepted / proposed a batch | Verify ms | Off → on tok/s | Ratio (pairs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32,639 | 3 | 0.84 / 1.67 | 44.7 | 36.56 → 35.25 | **0.964×** (0.96–0.97) |

- **Drafting loses at this depth on prose.** The chain stop keeps
  proposals short (1.67 a batch) and half of them are kept, which does not
  repay a 44.7 ms verify; at 16,384 the same draft gained 1.06×
  ([Combined-stack acceptance](#combined-stack-acceptance-2026-11-28)), so
  the break-even lies between the two.
- **Not settled for the agent.** Agent file writes kept 75 % of drafts
  above 32,768 ([Drafting in agent sessions](#drafting-in-agent-sessions-2026-11-29)),
  far above this prompt's 50 %, and no matched pair covers them. The
  catalogue's `max_depth` of 32,768 stands until one does.
