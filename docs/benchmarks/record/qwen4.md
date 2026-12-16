<!-- kind: record -->
# Qwen4 35B-A3B: the record

The dated record behind [the Qwen4 card](../../models/qwen4.md): the
measurements behind its Metal plan, as written on their dates.

## Cache rounding on the CPU reference (2026-12-13)

M4 Pro, 48 GB; the CPU reference on `49d6a2c` with the runtime's
`cache_rounding`; the pinned 35B-A3B set; the 25-token prompt of
`tests/fixtures/qwen4-chat` (`Hello,` at effort `off`). Each run rounds
every attention key and value row to the cache precision before storing it,
as a GPU cache of that precision does, and writes the first three positions'
layers and logits; `nuclis-gates compare` holds them against the F32 trace
(`--positions 3 --embedding 8192 --layers 40 --vocab 248320`).

| Rows rounded to | Layer 39, positions 0–2 (max abs / rel RMS) | Logits (max abs / rel RMS) | Greedy | Top 5 |
| --- | --- | --- | --- | --- |
| F16 | 1.8e-3 / 4.7e-5 | 0.0151 / 1.07e-3 | `Hey` | the same, margin 5.94 |
| Q8_0 | 0.398 / 1.06e-2 | 6.02 / 0.493 | `Hey` | two change |

F16 moves the logits about as much as the schedule's own rounding is
expected to. Q8_0 moves them by half their RMS: the residual's four
streams carry the cache's error forward through 30 recurrent layers. The
Metal plan offers F32 and F16 only, and the F16 run became
`tests/fixtures/qwen4-chat-f16`, the reference of `qwen4-trace-f16`.

## Metal plan: correctness (2026-12-14)

M4 Pro, 48 GB; the gates' Metal build (`ReleaseSafe`) of the commit that
adds this section; the pinned 35B-A3B set.

- **Stepped decode against the CPU reference.** `qwen4-trace-f32`, 40
  layers at three positions and the logits after the 25-token chat prompt:
  max abs 3.05e-5, relative RMS 1.70e-6. `qwen4-trace-f16`, against the CPU
  trace with its cache rows rounded to F16: logits 1.17e-3 / 7.41e-5, every
  layer near 1e-6. Where the two backends' F32 rows differ by a rounding, a
  row can round to the neighbouring half value, about 5e-4 relative; the
  gate's bounds are about three times the measurement (4e-3 / 2.5e-4).
- **The generic F32 tiles against the steps** (`qwen4-generation-metal`, 70
  seeded random tokens): recovery batches of 2 to 8 rows within 2.9e-6
  relative RMS, a 40-token prefill in 32-row chunks 7.9e-6. The schedule
  is the same in both paths.
- **The specialized tiles against the steps**, same tokens: prefill in
  chunks of 64 and 48 rows 6.7e-2 and 7.5e-2 relative RMS; in chunks of 32,
  whose experts take the F32 matvec, 2.4e-4; recovery batches up to 8.3e-2
  with one greedy change. Stepping with an F16 cache, with no tile at all,
  moves the same logits 7.5e-2. The gate holds the greedy token on prefill,
  bounds the rest at about three times these (chunk 2.5 / 0.25, F16
  2 / 0.25), and the generic pass at 5e-3 / 2e-4.

### Why the half tiles move this model so far (2026-12-14)

The router picks 8 of 256 experts in each of 40 layers, and its 8th and 9th
logits are often nearly equal. A probe of the CPU reference on the 25-token
chat prompt found 20 of its 1,000 (position, layer) decisions within 1e-3,
and position 10, layer 21 within 3.3e-6 at a logit of −3.95. A difference
that small swaps on any change of summation order: the generic F32 tiles
alone swap it, which moves the final logits by a constant 3.50e-3 relative
RMS on every split of the prompt that computes row 10 inside a chunk, and
not on the splits that do not. Rounding of about 5e-4 crosses many such
margins, and the swaps compound.

Two runs settle that this is the model and not a kernel. The CPU
reference with every `Q8_0` weight rounded to F16, as the small-chunk
tiles read them, moves the chat prompt's logits by 0.319 relative RMS and
4.12 max abs, the value Metal's 9- and 17-row chunks give (0.3188, 4.13);
flushing subnormal halves changes nothing. And teacher-forced perplexity
does not move (`nuclis eval`, WikiText-2's first 4,096 tokens in windows of
512, F32 cache, `ReleaseFast`):

| Prefill tiles | Perplexity | Fed |
| --- | --- | --- |
| Specialized (half operands) | 7.1187 ± 0.414 | 83.4 tok/s |
| Generic F32 | 7.1438 ± 0.417 | 55.4 tok/s |

So the plan keeps the specialized tiles.

## Metal plan: first look (2026-12-14)

M4 Pro, 48 GB; `ReleaseFast` of the commit that adds this section; the
pinned 35B-A3B set; `nuclis bench --prompt-tokens`, F16 cache, context
2,048, greedy, 128 output tokens, one warm-up and three measured runs. The
512-token prompt is the acceptance array of `tests/fixtures/run-2026-09-06`
(Qwen4 shares Qwen3.8's vocabulary, so the ids are the same text); the
1,920-token one is that harness's 4,096 array cut to fit the plan's 2,048
rows with its closing 16 template tokens kept. Not the acceptance record:
its shapes start at 4,096 tokens, past the dense plan's cap.

| Prompt | Prefill | Decode | First token |
| --- | ---: | ---: | ---: |
| 512 | 546.6 tok/s | 48.08 tok/s | 937 ms |
| 1,920 | 583.3 tok/s | 47.46 tok/s | 3,292 ms |

**The prefill chunk** (`Plan.preferredChunk`), 1,920 tokens, same method:

| Rows per command buffer | 256 (the engine's) | 512 | 1,024 | 2,048 |
| --- | ---: | ---: | ---: | ---: |
| Prefill | 448.7 tok/s | 536.2 | 583.0 | 607.2 |

1,024 is the plan's: 2,048 adds 4 % for twice the activation buffers. At
512 tokens it gives 546 tok/s against 462 at 256.

**The expert path for few rows** (`matvec_expert_rows`): first-token time
of an n-token prompt, ten runs, by the most rows each slot's gathered
matvec takes before the per-expert lists and tiles do:

| Rows | 2 | 4 | 8 | 12 | 16 | 24 | 32 | 48 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tiles past 1 row | 43.5 ms | 51.8 | 68.7 | 90.5 | 98.1 | | | | |
| Matvec to 8, then tiles | 33.2 | 38.3 | 47.5 | 90.7 | 98.4 | 121.5 | 177.0 | 248.3 | 263.2 |
| Matvec to 16 or 64 | 33.2 | 38.4 | 47.8 | 67.1 | 76.2 | 103.0 | 159.9 | 247.1 | 288.0 |

The matvec leads through 32 rows and ties at 48; the plan takes it to 32.

**Memory** (`scripts/bench/nuclis_mem_usage.py` during the 1,920-token run):
shard 1's weights 24.10 GB resident of 24.72 GB; the engram's shard 0.88 GB
of 11.52 GB in the page cache, the rows the CPU has decoded, never wrapped;
Metal buffers 0.92 GB (the 1,024-row activations and the padded mix-down
copies); session 118.6 MB; 26.15 GB in all.

## Long context on Metal (2026-12-15)

M4 Pro, 48 GB; the gates' Metal build (`ReleaseSafe`) of the commit that
adds this section, which runs index-selected sparse attention on the GPU
past the 512-block budget; the pinned 35B-A3B set.

- **The kernels against the CPU** (`sparse-metal-check`, `make
  test-metal`, the model's geometry and the tiny model's): block keys
  within 4.8e-7 relative RMS, scores 1.2e-6, the selection exactly
  `cpu.sparse.select`'s on the same scores (planted ties, zeros, and `-0`),
  the indexed verify pass (1 to 16 rows, F32 and F16 caches) 8.9e-8, the
  masked materialized chunk and its mask bits 1.2e-7.
- **The tiny model past its 4-block budget** (`make test-tiny`): every
  encoding within the bounds it held densely (F32 logits 3.9e-6 relative
  RMS); a snapshot taken mid-block and restored over six other tokens
  gives the reference's logits bit for bit.
- **A whole-prompt trace parts at position 1,089.** Metal's F32 steps over the
  2,648-token prompt of `tests/fixtures/qwen4-long` against the CPU
  reference's, every layer of every position: within 4e-6 relative RMS
  through position 1,088, all dense. At 1,089 layers 0–3 hold 1.4e-6 and
  layer 4 alone reads 3.4e-2. The likely cause is a router near-tie decided
  the other way, since the jump is one layer's and such margins are common
  here ([above](#why-the-half-tiles-move-this-model-so-far-2026-12-14)); the
  two backends' routes at that layer were not compared. From there the
  histories differ, 1.5e-2 to 1.4e-1 through the rest of
  the prompt and 0.32 at the last row, whose top two tokens swap. The CPU
  reference against itself with its cache rows rounded to F16 parts the
  same way (0.30 at the last row, top two swapped). A trace fixture this
  deep holds no backend to the trace bounds; `qwen4-trace-long-f32` was
  written and dropped.
- **One history, two backends** (`qwen4-long-history-metal`): Metal
  prefills 2,645 of the tokens in 1,024-row chunks (two dense, the third
  past the budget, masked) in 5.8 s, its F32 session is restored into the
  CPU reference, and both step the last three: logits within 4.99e-7,
  9.16e-7, and 4.97e-7 relative RMS (max abs 1.24e-5), argmax equal. The
  gate holds 2e-3 / 1e-4, the trace gates' bounds, on the F32 cache only;
  past the budget the F16 cache has the kernel checks above and no
  full-model gate.
- **Chunked against stepped across the budget** (`qwen4-generation-metal`,
  generic F32 tiles, 2,030 seeded random tokens restored into each plan,
  then 64 more): 32-row chunks (the masked body) and 16-row chunks (the
  indexed verify pass) agree with each other at both rows they share, 1.4e-6
  relative RMS. Against the steps both sit near 2e-6 through row 2,078 and
  at 5.0e-4 at row 2,094, the same in both chunked paths. The likely cause
  is a near-tie the steps' matvecs round the other way between those rows;
  the selections and routes were not compared. The two chunked paths
  are held to each other at 5e-3 / 2e-4, and to the steps at the family's
  chunk bounds with the greedy token held.

## Image input on the CPU reference (2026-12-15)

M4 Pro, 48 GB; the CPU reference (`ReleaseFast`) of the commit that adds
this section; the pinned 35B-A3B set and its `mmproj-BF16.gguf`.

- **The projector file** against Qwen3.8's, from their directories: the
  same 334 tensors, and one configuration value apart,
  `clip.vision.projection_dim` 2,048 for 5,120.
- **The fixture.** `--vision-pin` on the synthetic 96 × 64 image: 12 rows
  (4 × 3) in 7.0 s and eight greedy tokens, `fixtures/qwen4v-synthetic/`.
  `--vision-check` then repeats both exactly, and seven steps after the
  image equal one prefill of the same tokens bit for bit.
- **A real image.** `site/og.png` (1,200 × 630) at `--image-max-tokens 160`,
  "What is in this image? Two sentences.", greedy, thinking off: "This
  image is an advertisement for "nuclis," a local inference engine designed
  for Apple Silicon, written in Zig and Metal. The tagline reads "Right
  first. Then fast." with the website engine.nuclis.dev displayed at the
  bottom right." Every word it quotes is on the card.

## What a verify batch costs (2026-12-15)

M4 Pro, 48 GB, AC power; nuclis at `e9a4ac7` with the
verify-batch bench, `ReleaseSafe`, Metal, F16
cache, context 8,192, greedy; the arrays of
`tests/fixtures/run-2026-12-15-qwen4`. `nuclis bench --verify-rows R`, 32
batches a run, three runs after one warm-up, no drafter: the batch's
forward and an argmax a row, every row kept. The plain column is 64 tokens
of decode.

| Depth | Plain step | R = 1 | 2 | 3 | 4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512, ms | 21.41 | 21.34 | 35.24 | 38.16 | 41.12 |
| 512, decode steps | 1 | 1.00 | 1.65 | 1.78 | 1.92 |
| 4,096, ms | 22.35 | 22.35 | 36.15 | 39.29 | 42.72 |
| 4,096, decode steps | 1 | 1.00 | 1.62 | 1.76 | 1.91 |

Three rows cost under the 2.5 steps the unit set as its stop line, so the
drafter is built. The batch keeps no replay tape, so these are lower bounds.
The second row costs 14 ms and each one after it about 3: where the jump
comes from was not measured.

**Routing** (`--expert-counts`, the same runs): R consecutive prompt rows
touch 13.6, 18.3 and 22.5 distinct experts of 256 at R = 2, 3 and 4 (512
tokens), and 14.0, 19.2 and 23.7 (4,096). A decode step shares 3.3 and 3.5
of its 8 experts with the step before it.

## The prediction block (2026-12-15)

Block 40 as a draft source, on the CPU reference and Metal. M4 Pro, 48 GB;
acceptance and log loss on the CPU, ReleaseFast, F32 cache.

**`nextn.hnorm` is one RMS a stream.** The bring-up read it as one RMS over
all 8,192 values and pinned a fixture made the same way, so the fixture could
not refute it. The pinned `transformers` builds it grouped (`MtpLayerHC`), and
the weights agree: the log loss of the next token but one, over the same
positions of text, falls when grouped. The `mtp-head` fixture was made again;
only `hnorm_out` and `block_input` changed.

| Text | Positions | One RMS | One a stream | Difference (standard error) |
| --- | --- | --- | --- | --- |
| WikiText-2 | 209 | 2.5436 | 2.4728 | −0.0709 (0.0279) |
| Zig source | 479 | 1.0558 | 1.0218 | −0.0340 (0.0115) |

**What a second draft pairs with.** The same texts, teacher-forced, the block
run a second time on each input; `h` is the target's residual, `b` the block's
after the first draft:

| Input | Right (208 + 478) | Log loss, WikiText-2 | Log loss, Zig |
| --- | --- | --- | --- |
| `b` | 53 + 218 | 4.4958 | 3.0145 |
| `h` | 69 + 253 | 4.3446 | 2.3076 |
| `h` and `b`, each at unit RMS, summed | 70 + 278 | 4.0537 | 2.0275 |
| the same a stream | 69 + 273 | 4.0767 | 2.0740 |
| `h + b` (chosen) | 71 + 265 | 4.1087 | 2.0697 |

`h + b` against `b`: −0.387 (standard error 0.164) and −0.945 (0.097). The
scaled sums are within 0.06 of it; it needs no norm of its own. No reference
defines a second draft for this file, so this is a choice, not a fact about
the model; a third draft extends the same sum, which was not compared.

**Acceptance** (`generation-check --draft-stats`, greedy; 32 generated tokens a
prompt, each draft against the token the target chose at that position):

| Draft | `Write a Zig function that reverses a string.` | `def fibonacci(n):` |
| --- | --- | --- |
| 1st | 29/31 (93.5 %) | 31/31 (100 %) |
| 2nd | 16/30 (53.3 %) | 27/30 (90.0 %) |
| 3rd | 6/29 (20.7 %) | 15/29 (51.7 %) |
| 4th | 0/28 (0.0 %) | 4/28 (14.3 %) |

By the draft's top probability, both prompts together: 59 of 73 at 0.9 or
more, 30 of 45 from 0.7, 22 of 40 from 0.5, and 17 of 78 below.

**Tiny model** (`make test-tiny`, generic tiles, 22 tokens, past the selection
budget). Six rounds of propose, a verify batch with wrong tokens after the
accepted rows, recovery, and commit leave the next step's logits and the
block's within 4.83e-6 (2.83e-6 relative RMS) of the CPU fed the same tokens
one at a time, with the same proposals. On the CPU the two agree bit for bit.

**The pinned rows** (`qwen4-draft-trace-metal`, specialized tiles, F32 cache):
9.57e-3 max abs, 3.62e-4 relative RMS, the same two greedy tokens.

**A 4-row batch against steps at depth** (`qwen4-verify-depth-*`, F16 cache),
worst row:

| Depth | Specialized tiles | Generic F32 tiles |
| --- | --- | --- |
| 511 | 2.22e-2 / 1.42e-3 | 7.78e-4 / 4.60e-5 |
| 4,095 | 1.89e-2 / 1.51e-3 | 9.79e-4 / 6.77e-5 |
| 16,383 | 4.13e-2 / 2.31e-3 | 8.70e-4 / 4.90e-5 |
| 32,638 | 1.91e-2 / 1.23e-3 | 8.51e-4 / 6.89e-5 |
| 65,406 | 6.70 / 5.37e-1 | 6.82e-4 / 5.30e-5 |

The last specialized row is a router near-tie, not the depth. The batch's
second row takes one other expert at layer 7, with every block and expert
before it the same as the generic batch's; the rows after it differ in
experts from layer 16 on, and two of the four choose another token. Of three
other continuations from the same prefix, two stay within 3.3e-3 relative RMS
of the steps on every row, and one swaps an expert at layer 31 (8.3e-2), by
the same amount whichever of three unrelated components alone runs
specialized. A generic batch can swap one too: on one of those continuations
its fourth row is 1.8e-2 from the step's. The gate therefore holds the specialized rows before
the first swap, at least one, and the generic batch on every row.

**Vision on Metal** (`qwen4-vision-metal`): projector rows within 1.73e-6
(2.84e-6 relative RMS) of the CPU's, the same eight greedy tokens, and seven
steps after the image within 7.43e-3 of one prefill.

## Perplexity and the first speed record (2026-12-16)

M4 Pro, 48 GB, AC power; nuclis at `1ddd8f8`, `ReleaseSafe`, Metal, F16
cache, no drafter; the pinned 35B-A3B set.

**Perplexity** on `wiki.test.raw` (`nuclis eval`, the references of
`qwen4-perplexity` and `qwen4-perplexity-long`):

| Windows | Perplexity | Error |
| --- | ---: | ---: |
| 8 of 512 | 7.1295 | 0.41625 |
| 8 of 4,096 | 6.5361 | 0.12966 |

**The CPU against Metal**, the first 512-token window:

| Backend | F32 cache | F16 cache |
| --- | ---: | ---: |
| CPU reference | 3.82853 | 3.82296 |
| Metal, generic F32 kernels | 3.82855 | 3.82371 |
| Metal, the plan's kernels | 3.82996 | 3.84403 |

On the generic kernels Metal is within 0.0004 % (F32) and 0.02 % (F16) of the
CPU, so neither the schedule nor the cache is at fault. The plan's
half-operand tiles are 0.04 % away on an F32 cache and 0.55 % on an F16 one:
over the 0.05 % this check asked for, and the CPU's own two caches are 0.15 %
apart. The likely cause is the near-tied experts
[above](#why-the-half-tiles-move-this-model-so-far-2026-12-14); the routes
were not compared. One window says nothing of a bias. The references hold the
plan's kernels on an F16 cache, what a user runs.

**Speed** (`make workload NAME=qwen4/acceptance` and `acceptance64`), tok/s:

| Prompt | Context | Prefill | Decode |
| ---: | ---: | ---: | ---: |
| 512 | 32,768 | 543.22 | 47.88 |
| 4,096 | 32,768 | 567.59 | 45.86 |
| 16,384 | 32,768 | 467.88 | 45.29 |
| 32,639 | 32,768 | 366.75 | 44.80 |
| 32,639 | 65,536 | 370.09 | 45.85 |
| 65,407 | 65,536 | 266.35 | 44.05 |

Prefill at 65,407 is under the 283 tok/s the milestone asked for at least.

**Where prefill goes at 32,639** (`bench --profile-prefill`, ms per 1,024
rows; a profile times each dispatch alone): the attention scores 563, the
values 442, DeltaNet 303, the `Q8_0` 8,192 × 2,048 projections 303. The
first two grow with depth, because the masked body walks every causal key.

**The masked body against 16-row indexed slices**, prefill tok/s, one value a
run:

| Prompt | Masked | Slices |
| ---: | --- | --- |
| 4,096 | 541, 542.6, 540.5 | 525.6, 524.3, 525.1 |
| 16,384 | 443.8, 393.5 | 486.8, 450.8 |
| 65,407 | 259.3 | not finished |

## The drafter's verdict (2026-12-16)

`make spec-matrix` on the code of [Drafting overhead](#drafting-overhead-2026-12-16)
below: the six arrays, greedy and the profile's sampling (temperature 1, top-p
0.95, top-k 20), 1 and 2 drafts, the chain's stop at 0.3 and 0.4, three pairs
of 128 tokens a cell. Decode with the drafter over decode without it, at a
stop of 0.3:

| Prompt | Greedy, 1 draft | Greedy, 2 | Sampled, 1 | Sampled, 2 | tok/s, 2 drafts (greedy, sampled) |
| ---: | ---: | ---: | ---: | ---: | --- |
| 512 | 1.223 | 1.295 | 1.208 | 1.202 | 62.29, 55.97 |
| 4,096 | 1.253 | 1.240 | 1.257 | 1.230 | 57.18, 60.50 |
| 16,384 | 1.288 | 1.271 | 1.322 | 1.378 | 58.21, 60.42 |
| 32,639 | 1.258 | 1.247 | 1.360 | 1.442 | 56.63, 66.11 |
| 65,407 | 1.280 | 1.303 | 1.239 | 1.199 | 58.02, 55.47 |
| code | 1.315 | 1.271 | 1.274 | 1.357 | |
| geometric mean | 1.269 | 1.271 | 1.276 | 1.298 | |

A stop of 0.4 gives 1.260 and 1.256 greedy, 1.241 and 1.300 sampled. Three
drafts and the engine's default stop were worse on an earlier build. **On, at
2 drafts and a stop of 0.3**: no pair of it is under 1.10. One draft is the
better choice for greedy code (1.315 against 1.271).

**The agent's task list** (`make agent-eval`, 18 tasks, seeds 1 and 2):

| Run | Passed | Steps (mean) | Model seconds (median, mean) | Prefill, decode s in all |
| --- | ---: | ---: | --- | --- |
| no drafter, `low` | 36/36 | 4.28 | 9.9, 22.7 | 504, 350 |
| no drafter, `high` | 35/36 | 4.67 | 14.5, 23.3 | 410, 474 |
| drafter, `low`, 256-row prompt chunks | 34/36 | 4.25 | 10.6, 25.1 | 665, 276 |
| drafter, `high`, 256-row prompt chunks | 34/36 | 4.50 | 10.2, 23.3 | 583, 296 |
| drafter, `low` | 34/36 | 4.11 | 9.4, 22.1 | 565, 267 |
| drafter, `high` | 34/36 | 4.42 | 9.4, 21.1 | 489, 304 |

The first two drafter runs found the defect
[below](#the-prompt-with-the-drafter-on-2026-12-16). The four failures of the
last two runs are the model's: the largest of a column compared as text
(twice), 48 headings counted as 47, and a right change whose test lacks the
word the checker looks for. They recur at the same seeds, so the two pairs of
drafter runs are not independent. Inkling 2 Mini's list on this machine took
17.9 and 35.1 model seconds and 5.81 steps
([record](agent.md#inkling-2-mini-and-the-shells-git-safety-2026-11-29)).

A drafter cannot change what the target's rows say, but a verify row can round
differently from a step. The sampled text with and without the drafter was the
same in three of three pairs in every cell but three at 4,096 tokens (two of
three).

## Sparse prefill (2026-12-16)

The sections from here to [Rejected](#rejected-2026-12-16) are one round of
speed work. M4 Pro, 48 GB, AC power, nothing else running; `ReleaseSafe`,
Metal, F16 cache, the arrays of `tests/fixtures/run-2026-12-15-qwen4`.
Each change is two binaries run in alternation; the table gives medians and,
in brackets, the smallest and largest change of a pair. A change is kept
when its median gains 2 % at one context and no context loses more than 1 %,
or when it gains 1 to 2 % in every pair with little spread. The same binary
against itself at 512 tokens (3 pairs) reads +0.08 % prefill and +0.18 %
decode. `make test-metal` holds every rewritten kernel to the bits of the
one it replaces: this model's router is often a near-tie away from another
expert, so a change that rounds differently changes the text.

The first change is four together, against `1ddd8f8`:

- a chunk that ends past 5,120 cache rows attends 16 rows a dispatch through
  each row's own list, instead of masking a pass over every causal key;
- a step's `Q8_0` projections of one input run in one dispatch, and the
  convolution and its SiLU in another;
- DeltaNet's token products are computed once a value head
  ([below](#deltanet-in-a-chunk-2026-12-16));
- 32 threads touch the engram rows a chunk needs before it is gathered.

| Prompt | Pairs | Prefill tok/s | Change | Decode tok/s | Change |
| ---: | ---: | --- | --- | --- | --- |
| 512 | 3 | 542.42 → 575.90 | +6.17 % | 47.77 → 48.25 | +1.01 % |
| 4,096 | 3 | 567.84 → 605.41 | +6.62 % | 45.59 → 46.25 | +1.44 % |
| 16,384 | 3 | 453.15 → 534.87 | +18.03 % (12.61 to 18.03) | 45.24 → 45.74 | +1.11 % |
| 32,639 | 3 | 365.95 → 532.22 | +45.4 % | 44.69 → 45.27 | +1.3 % (−1.5 to 1.5) |
| 65,407 | 3 | 264.42 → 518.86 | +96.2 % | 44.00 → 44.39 | +0.9 % |

Kept. Prefill no longer falls with depth past the selection budget as the
masked body's did. The four were not priced apart.

## DeltaNet in a chunk (2026-12-16)

The chunk kernel computed a sub-chunk's token products in each of a value
head's four row groups. Two dispatches replace it: one writes the products,
the other reads them, solves, and applies. Then the forward substitution was
turned right-looking, so a solved row updates the later ones in vector
operations: prefill at 512 over 5 pairs 575.63 → 593.42 tok/s, +3.09 % (3.06
to 3.21). Kept; bit for bit the one-dispatch kernel.

## Small projections in a chunk (2026-12-16)

A hyper-connection's 260-row `Q8_0` projection of a 512-token chunk makes 40
tiles of 64 × 64, too few for the GPU's cores. At 128 such tiles or fewer the
plan takes a 32 × 32 tile of the same arithmetic: prefill at 512 over 5 pairs
593.58 → 603.79 tok/s, +1.72 % (1.60 to 1.84). A prototype at 4,096 read
+0.86 % (−0.88 to 2.66, 2 pairs). Kept; bit for bit the larger tile.

## Drafting overhead (2026-12-16)

**Verify rows with a step's bits.** A step ran its `Q8_0` projections merged;
a batch of 2 or more rows ran each through the tiles, and rounded otherwise.
`matvecSegmentsRows` runs 2 to 4 rows in one dispatch with the bits of the
one-row kernels. Milliseconds a batch at 512 tokens, taped, two runs of 192
batches:

| Rows | Tiles | Merged |
| ---: | --- | --- |
| 2 | 28.60, 28.68 | 25.06, 25.14 |
| 3 | 31.84, 31.85 | 28.85, 28.79 |
| 4 | 35.04, 35.09 | 33.80, 33.83 |
| 5 | 37.97, 38.04 | 39.08, 39.08 |

Kept up to four rows. It also settles most sampled text: with the drafter on
and off, the same seed gave the same tokens in none or one of three pairs a
cell before, and in three of three in each cell at 512 and on the code prompt
after.

**The block's commit** ran the batch's first token again, which the proposal
had already run from the same input; it now starts at the second row (1.0 →
0.7 ms a round). **The tape's replay** records its dispatches in a pass that
does not order them, since each advances a state no other touches (1.04 →
0.89 ms). Both kept.

## Rejected (2026-12-16)

Each passed `make test-metal` and was measured as above.

| Change | Prompt | Pairs | Prefill | Decode |
| --- | ---: | ---: | --- | --- |
| One concurrent pass a forward, with barriers where buffers overlap | 512 | 3 | +0.43 % (0.38 to 0.53) | −1.63 % (−1.71 to −1.59) |
| Expert hidden rows kept in expert order, with an F16 input to the down projection | 512 | 5 | +0.34 % (0.32 to 0.39) | not touched |
| the same | 4,096 | 3 | −0.11 % (−4.65 to 0.31) | not touched |
| One dispatch for a chunk's token embeddings | 512 | 5 | +0.09 % (0.05 to 0.21) | not touched |

A profile gave the embeddings 1.6 % of prefill. It times every dispatch
alone, so it charges small ones for time they share; only the pairs decide.

## The prompt with the drafter on (2026-12-16)

With a drafter loaded, `engine.commitPrompt` fed the prompt in the engine's
256-row chunks, not the 1,024 the plan asks for, and the block ran whole over
every prompt row though only its cache rows are read. Both are fixed; the first
was nearly all of the cost, and Inkling 2, which also asks for 1,024, had it
too (not measured here). Prefill tok/s with the drafter on, three runs each in
alternation, the Mac in light use:

| Prompt | Before | After | Drafter off, same runs |
| ---: | --- | --- | --- |
| 512 | 451.4, 446.4, 457.3 | 524.1, 545.4, 554.4 | 511.9 to 538.0 |
| 4,096 | 467.3, 409.5, 428.9 | 526.8, 533.9, 554.6 | 523.1 to 616.8 |

## Memory and a cold table (2026-12-16)

**Memory** of a 65,536-token session after a 65,407-token prompt, the sum of
what the GPU holds, in GB of 10⁹ bytes (`nuclis_mem_usage.py`, `bench`):

| | Shard 1 | Session | Metal buffers and driver | Sum |
| --- | ---: | ---: | ---: | ---: |
| no drafter | 24.72 | 1.83 | 1.01 | 27.56 |
| drafter | 24.72 | 2.07 | 1.12 | 27.91 |

Nothing was swapped out in either run. The first drafter run summed to 28.11;
the masked body's score scratch went from 256 to 64 MiB, since that body stops
at 5,120 rows. Prefill at 4,096 over 5 pairs: the median change is +0.2 % (−3.9
to 6.6, the Mac in use).

**A cold engram table.** Each cold run reads a fresh copy-on-write clone of
shard 2, none of whose pages are in the page cache (`mincore` reads 0 bytes
before and 65.7 MB after); the warm run reads the same clone again. It is not a
purge: shard 1 stays warm. Prefill at 4,096, four pairs, cold then warm: 568.09
and 571.01, 565.30 and 569.04, 564.04 and 566.76, 561.60 and 565.04 tok/s, so
0.5 to 0.7 % slower.

## Where it stands (2026-12-16)

Acceptance (`nuclis-2026-12-16-qwen4.json`, `-64k.json`, at `0c67d72`, no
drafter), tok/s:

| Prompt | Context | Runs | Prefill | Decode |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 32,768 | 3 | 603.79 | 48.26 |
| 4,096 | 32,768 | 3 | 625.48 | 46.35 |
| 16,384 | 32,768 | 3 | 571.96 | 45.85 |
| 32,639 | 32,768 | 3 | 526.74 | 45.28 |
| 32,639 | 65,536 | 1 | 563.77 | 45.31 |
| 65,407 | 65,536 | 1 | 509.39 | 44.93 |

Against the goals set before the work; with the drafter means its default, and
its prefill is the table above's:

| Measure | Floor | Target | Stretch | No drafter | With the drafter |
| --- | --- | --- | --- | --- | --- |
| Decode at 512, tok/s | 45 | 55 | 65 | 48.3, floor | 62.3 greedy, 56.0 sampled, target |
| Decode at 65,407 | 35 | 45 | 55 | 44.9, floor | 58.0, 55.5, stretch |
| Prefill at 512 | 460 | 600 | 700 | 603.8, target | 524 to 554, floor |
| Prefill at 65,407 | 283 | 350 | 500 | 509.4, stretch | 460.0 (one run), target |
| Drafter on code, greedy | | 1.3× | 1.5× | | 1.271×, missed |
| Drafter on code, sampled | > 1.0× | > 1.1× | 1.3× | | 1.357×, stretch |
| GPU memory at 65,536 | ≤ 28 GB | | | 27.56, met | 27.91, met |
| Cold prefill at 4,096 | recorded | ≤ 15 % slower | ≤ 5 % | 0.7 %, stretch | |
| Agent list | 34/36 | 36/36, under Inkling 2's time | and fewer steps | 36/36 `low`, stretch; 35/36 `high`, floor | 34/36, floor |

Plain decode at 512 misses its target, and at 65,407 by 0.1 tok/s.

## The default drafter's pairs (2026-12-16)

The rates behind [the verdict](#the-drafters-verdict-2026-12-16)'s greedy
column at 2 drafts and a stop of 0.3, from the same runs: the mean of three
pairs, tok/s, and the median of the pairs' ratios.

| Prompt | Drafter off | Drafter on | Ratio |
| ---: | ---: | ---: | ---: |
| 512 | 48.10 | 62.29 | 1.295 |
| 4,096 | 46.35 | 57.18 | 1.240 |
| 16,384 | 45.95 | 58.21 | 1.271 |
| 32,639 | 45.30 | 56.63 | 1.247 |
| 65,407 | 44.76 | 58.02 | 1.303 |
| code | 48.21 | 61.26 | 1.271 |
