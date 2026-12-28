<!-- kind: guide -->
# Long context and paged KV

Run 64K to 512K contexts on a 48 GB Apple Silicon Mac without swapping,
holding Inkling 2 Mini's 16K WikiText-2 perplexity within 0.003 of dense
FP8 and passing 40%-depth needle retrieval through 512K on both Qwen4
and Inkling 2 Mini. By default nuclis keeps an exact `f16` KV cache in RAM
(`engine.kv_precision = f16`, `engine.kv_paging.mode = off`). Past 64K,
two opt-in layers reduce memory without changing default runs:

1. **Exact FP8 KV in RAM (`--kv fp8_e4m3`).** Unscaled OCP `float8_e4m3fn`
   (1 byte per value, range `[-448, +448]`, verified against the CPU
   reference). Works on every chat family (`qwen4-35b-a3b`,
   `inkling-2-mini`, `gemma-4-e4b-qat`), halves KV memory, and pairs with
   Qwen4's compact sparse block-key index to fit 512K exact context in
   5.80 GiB of session RAM.
2. **SSD-paged KV (`--kv fp8_e4m3 --kv-paging ssd`).** Holds a bounded
   GPU LRU page pool (`--kv-cache-mb`, default `1024`) backed by ephemeral
   direct-I/O (`F_NOCACHE`) NVMe files under `$NUCLIS_HOME/cache/kv/`
   (unlinked on open, leaving zero files behind). Supported on
   `qwen4-35b-a3b` and `inkling-2-mini`; overlaps page reads behind
   non-attention layers via `MTLSharedEvent` and streams long prompts with
   layer-grouped prefill.

## Quick commands

Exact 256K–512K in RAM on Qwen4 35B-A3B (fits on 48 GB with room to
spare):

```sh
nuclis generate --model qwen4-35b-a3b --ctx-size 262144 --kv fp8_e4m3 \
    --prompt-file long-prompt.txt
nuclis generate --model qwen4-35b-a3b --ctx-size 524288 --kv fp8_e4m3 \
    --prompt-file long-prompt.txt
```

Bounded-RAM SSD paging up to 512K on Qwen4 35B-A3B or Inkling 2 Mini:

```sh
nuclis generate --model qwen4-35b-a3b --ctx-size 524288 \
    --kv fp8_e4m3 --kv-paging ssd --kv-cache-mb 1024 \
    --prompt-file long-prompt.txt

nuclis generate --model inkling-2-mini --ctx-size 524288 \
    --kv fp8_e4m3 --kv-paging ssd --kv-cache-mb 1024 \
    --prompt-file long-prompt.txt
```

Persist per-model defaults in `~/.nuclis/nuclis.json` with
`nuclis config set` ([configuration.md](configuration.md)):

```sh
nuclis config set engine.kv_precision fp8_e4m3
nuclis config set models.qwen4-35b-a3b.ctx_size 524288
nuclis config set models.qwen4-35b-a3b.kv_paging.mode ssd
nuclis config set models.qwen4-35b-a3b.kv_paging.cache_mb 1024
```

Clear them back to built-in defaults by setting each key to `null`.

## Choosing a mode

| Context | Mode | When to use it |
| --- | --- | --- |
| Up to 64K | `--kv f16 --kv-paging off` (default) | Fastest, exact, supports `nuclis cache` and `nuclis bench --prefix-cache` snapshots |
| 64K–512K (Qwen4 on 48 GB) | `--kv fp8_e4m3 --kv-paging off` | Keeps every KV page in RAM (2.96 GiB at 256K, 5.80 GiB at 512K), fastest 512K decode with MTP drafting (36.3 tok/s), keeps prefix snapshots working |
| 64K–512K (tight RAM or Inkling 2) | `--kv fp8_e4m3 --kv-paging ssd` | Caps session RAM at ~0.5–1.8 GiB (Qwen4) or ~1.1–2.4 GiB (Inkling 2) while keeping 95–98% cache hit rates and passing 40%-depth needle retrieval through 512K |
| Diagnostics / A/B | `--kv-paging memory` | Exercises the exact same LRU pool, L-3 prefetch, and layer-L reselection against an in-RAM backing store with no disk I/O |

## How SSD paging works

Each supported family keeps its paged executor isolated under
`inference/src/families/<name>/paged/` and allocates zero paged state when
`mode = off`:

- **Qwen4 35B-A3B** ([qwen4.md](../models/qwen4.md)): 10 trunk sparse
  attention layers store 4-token `[K | V]` pages (`4 KiB` in `fp8_e4m3`).
  At layer `L - 3`, the lightning indexer predicts the top 512 blocks
  (2,048 tokens) with a per-layer adaptive cache bonus (`--kv-read-target`,
  default 24 misses/layer/step) and prefetches misses from an 8-thread
  `F_NOCACHE` `pread` pool while the 3 intervening Gated DeltaNet layers
  run on the GPU. Layer `L` reselects strictly from resident pool pages.
  Block 40 (the MTP drafter) stays resident in RAM so speculative drafting
  incurs zero SSD stalls. An optional safetensors query-projection overlay
  can be mounted with `--kv-index-overlay`.
- **Inkling 2 Mini** ([inkling2.md](../models/inkling2.md)): 8 global
  attention layers store 16-token `[K | V]` pages (`32 KiB` in `fp8_e4m3`)
  with training-free `[K_min | K_max]` Quest upper-bound block summaries
  scored against per-head attention sinks. Budget is 512 blocks (8,192
  tokens): 2 initial blocks + 446 selected + 64 recent blocks covering
  100% of `relative_extent = 1,024` exactly. Prefetch overlaps behind two
  sliding MoE layers (`L - 2`, `L - 1`) via `MTLSharedEvent`. DSpark
  drafting runs up to 32K context.
- **Layer-grouped prefill** (`engine.kv_paging.layer_grouped_prefill`,
  default `true`): processes one attention group at a time so the active
  global layer borrows the entire unified pool (a `1024 MiB` pool holds
  1M FP8 tokens on Qwen4 at 4 KiB/4 tok and 512K FP8 tokens on Inkling 2
  at 32 KiB/16 tok) with zero SSD read-back during prompt ingestion,
  spilling inter-group residuals sequentially to disk only past 256 MiB.

## Measured numbers (Apple M4 Pro, 48 GB)

All runs below used a `ReleaseSafe` build on one Apple M4 Pro (48 GB
unified memory), temperature 0, `--think off`, and `scripts/bench/niah.py`
for 40%-depth needle retrieval with zero leaked cache files in
`~/.nuclis/cache/kv/`.

### Qwen4 35B-A3B (`UD-Q4_K_XL`, MTP drafter on)

| Context | `f16` RAM (calculated, compact index) | `fp8_e4m3` exact RAM (measured) | `fp8_e4m3` + `ssd` paged (measured, pool) |
| --- | --- | --- | --- |
| 64K (`65,536`) | 1.58 GiB session | 0.83 GiB session, 53.56 tok/s decode, needle PASS | 0.46 GiB session (256 MiB), 7.71 GiB RSS, 430.2 tok/s pp, 47.99 tok/s decode (95.3% hit), needle PASS |
| 128K (`131,072`) | 2.98 GiB session | 1.54 GiB session, 44.05 tok/s decode, needle PASS | 1.29 GiB session (1024 MiB), 10.89 GiB RSS, 387.1 tok/s pp, 40.78 tok/s decode (95.0% hit), needle PASS |
| 256K (`262,144`) | 5.91 GiB session | 2.96 GiB session, 43.97 tok/s decode, needle PASS | 1.46 GiB session (1024 MiB), 12.11 GiB RSS, 392.0 tok/s pp, 34.34 tok/s decode (95.6% hit), needle PASS |
| 512K (`524,288`) | 11.81 GiB session (~14.6 GiB pre-compact) | 5.80 GiB session, 36.32 tok/s decode, needle PASS | 1.80 GiB session (1024 MiB), 13.45 GiB RSS, 358.8 tok/s pp, 21.34 tok/s cold decode (95.6% hit), needle PASS |

*Qwen4 512K `ssd` cold decode over 64 tokens includes one-time `mmap`
page-in of trunk layers 0–35 after layer-grouped prefill finishes at
13.45 GiB peak RSS. On steady-state 64K `nuclis bench` (`55,587` prompt
tokens), SSD-paged decode measures 45.73 tok/s (`spec on`, 96.9% hit)
vs 33.41 tok/s (`spec off`, 1.37×); in the earlier pre-MTP `spec off`
run (`56,634` tokens), steady-state SSD-paged decode measured 41.87
tok/s (95.7% of 43.77 tok/s GPU-only).*

### Inkling 2 Mini (`UD-Q4_K_XL`, `--kv fp8_e4m3 --kv-paging ssd`)

16K WikiText-2 perplexity (`8,191` tokens scored past the 8,192-token
budget): exact dense FP8 `4.1866` vs. SSD-paged FP8 (`128 MiB` pool,
active evictions) `4.1837` (`-0.0029` / `-0.07%`).

| Context | Pool | Prompt tok | Session RAM | Peak RSS | Prefill | Decode | Hit rate | Needle (40% depth) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 32K (DSpark on) | 256 MiB | 28,313 | 1.27 GiB | 4.23 GiB | 267.6 tok/s | 40.94 tok/s (75.2% acc) | 97.2% | PASS |
| 64K | 256 MiB | 62,034 | 1.12 GiB | 1.89 GiB | 233.1 tok/s | 31.51 tok/s | 96.9% | PASS |
| 128K | 1024 MiB | 123,811 | 1.95 GiB | 2.72 GiB | 261.8 tok/s | 30.04 tok/s | 98.8% | PASS |
| 256K | 1024 MiB | 245,077 | 2.10 GiB | 2.89 GiB | 189.2 tok/s | 33.34 tok/s | 98.2% | PASS |
| 512K | 1024 MiB | 491,207 | 2.35 GiB | 3.15 GiB | 165.1 tok/s | 30.17 tok/s | 97.6% | PASS |

*128K was measured with the earlier 256-block budget; all other rows used
the final 512-block (8,192-token) budget.*

## Limits and notes

- **Context ceiling:** `max_capacity` is `524,288` by default. Rebuild
  with `zig build -Dmax-context=<n>` to raise it.
- **Supported precisions:** `kv_paging` accepts `fp8_e4m3`, `f16`, and
  `f32`, and refuses `q8_0`. Use `--kv fp8_e4m3` for SSD paging so page
  reads stay compact (`4 KiB` on Qwen4, `32 KiB` on Inkling 2).
- **Saved prefixes and multi-turn sessions (trade-off by design):**
  `nuclis cache`, `nuclis agent --resume`, `nuclis serve` prefix reuse,
  and `nuclis bench --prefix-cache` snapshot contiguous unpaged
  `Session.memory` (`kv_paging.mode = off`). When `kv_paging` is enabled,
  global attention KV pages live outside `Session.memory` in a bounded
  GPU LRU pool backed by ephemeral, immediately-unlinked NVMe files under
  `$NUCLIS_HOME/cache/kv/`, so snapshots and recurrent marks are disabled
  by design. Within a single live conversation in `nuclis agent` or
  `nuclis serve`, subsequent turns that extend the prompt continue
  directly in the live paged session without re-prefilling; however,
  restarting (`--resume`), interleaving multiple conversations in
  `nuclis serve`, or rewinding after a turn rewrite falls back to
  re-prefilling from token 0. When your weights and KV fit in RAM (for
  example Qwen4 35B-A3B at 256K in 2.96 GiB), prefer `--kv fp8_e4m3` with
  `kv_paging.mode = off` so instant prefix snapshots stay enabled; use
  `--kv-paging ssd` when you need the hard RAM ceiling (512K, pinned
  multi-model `nuclis serve`, or tighter-RAM machines).
- **Temporary NVMe space:** A full 512K SSD-paged prompt writes up to
  5.0 GiB of FP8 KV pages on Qwen4 (`4.72 GiB` measured at 495K prompt
  tokens) and up to 8.0 GiB on Inkling 2 (`7.50 GiB` at 491K) plus
  temporary inter-group residuals during layer-grouped prefill; all
  temporary files are unlinked on creation and reclaimed automatically
  on exit.
