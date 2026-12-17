<!-- kind: reference -->
# Benchmarks

The accepted speed records of nuclis, one table per model, rendered by
`nuclis-bench report` from `bench/results/*.json`. Change a record, then
run `make bench ARGS=report`; `make check` fails while this page and the
records differ.

## Method

- Hardware: Apple M4 Pro (12 CPU cores, 48 GB unified)
- Build: `safe`, Zig 0.17.1
- Backend: `metal`, KV cache `f16`, 128 output tokens per sample
- Method: See README.md#acceptance-runs. Each run feeds the run's token array (tests/fixtures) through `bench --prompt-tokens`; every sample is greedy with a fixed output budget and starts from an empty session; warmups are excluded from the means; peak resident memory is /usr/bin/time -l over the whole bench process (weights are memory-mapped, so it counts resident model pages).

Prefill and decode are tokens per second and TTFT the milliseconds to the
first token, each the mean over the row's measured samples. Session is the
session block (KV cache and recurrent state); Peak RSS is the whole bench
process's peak resident memory. Sizes are in mebibytes, rounded to the
nearest whole one.

## gemma-4-e4b-qat

| Context | Prompt tokens | Samples | Prefill tok/s | Decode tok/s | TTFT ms | Session MiB | Peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 512 | 3 | 549.30 | 52.88 | 932 | 1792 | 2350 |
| 32768 | 4096 | 3 | 507.42 | 51.53 | 8072 | 1792 | 2350 |
| 32768 | 16384 | 3 | 456.65 | 47.18 | 35879 | 1792 | 2351 |
| 32768 | 32639 | 3 | 358.92 | 39.71 | 91033 | 1792 | 2350 |
| 65536 | 32639 | 1 | 402.99 | 41.94 | 80992 | 1405 | 2059 |
| 65536 | 65407 | 1 | 308.18 | 32.65 | 212233 | 1405 | 2059 |

| Record | Workload | Revision | Date | Version |
| --- | --- | --- | --- | --- |
| `speed--gemma-4-e4b-qat.json` | `speed` | `a0263e5fef82` | 2026-11-19 | nuclis 0.13.0-dev+a0263e5.dirty |
| `speed-64k--gemma-4-e4b-qat.json` | `speed-64k` | `583635deb7e1` | 2026-11-19 | nuclis 0.13.0-dev+583635d.dirty |

## inkling-2-mini

| Context | Prompt tokens | Samples | Prefill tok/s | Decode tok/s | TTFT ms | Session MiB | Peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 512 | 3 | 442.57 | 44.95 | 1157 | 2630 | 3481 |
| 32768 | 4096 | 3 | 459.41 | 43.07 | 8916 | 2630 | 3482 |
| 32768 | 16384 | 3 | 427.71 | 40.08 | 38306 | 2630 | 3482 |
| 32768 | 32639 | 3 | 384.18 | 36.79 | 84972 | 2630 | 3482 |
| 65536 | 32639 | 1 | 372.12 | 36.77 | 87712 | 3654 | 4506 |
| 65536 | 65407 | 1 | 298.90 | 31.76 | 218824 | 3654 | 4506 |

| Record | Workload | Revision | Date | Version |
| --- | --- | --- | --- | --- |
| `speed--inkling-2-mini.json` | `speed` | `ec8fd6c07253` | 2026-11-28 | nuclis 0.14.0-dev+ec8fd6c.dirty |
| `speed-64k--inkling-2-mini.json` | `speed-64k` | `ec8fd6c07253` | 2026-11-28 | nuclis 0.14.0-dev+ec8fd6c.dirty |

## qwen4-35b-a3b

| Context | Prompt tokens | Samples | Prefill tok/s | Decode tok/s | TTFT ms | Session MiB | Peak RSS MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32768 | 512 | 3 | 603.79 | 48.26 | 848 | 903 | 2278 |
| 32768 | 4096 | 3 | 625.48 | 46.35 | 6549 | 903 | 2303 |
| 32768 | 16384 | 3 | 571.96 | 45.85 | 28646 | 903 | 2336 |
| 32768 | 32639 | 3 | 526.74 | 45.28 | 61972 | 903 | 2363 |
| 65536 | 32639 | 1 | 563.77 | 45.31 | 57894 | 1743 | 3244 |
| 65536 | 65407 | 1 | 509.39 | 44.93 | 128403 | 1743 | 3303 |

| Record | Workload | Revision | Date | Version |
| --- | --- | --- | --- | --- |
| `speed--qwen4-35b-a3b.json` | `speed` | `0c67d72b706b` | 2026-12-16 | nuclis 0.17.0-dev.33+0c67d72 |
| `speed-64k--qwen4-35b-a3b.json` | `speed-64k` | `0c67d72b706b` | 2026-12-16 | nuclis 0.17.0-dev.33+0c67d72.dirty |
