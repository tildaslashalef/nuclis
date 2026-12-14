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
