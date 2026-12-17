<!-- kind: guide -->
# Benchmarking nuclis

How nuclis measures speed and quality, how to run the workloads, how to
tell whether a change made things faster, and how a measurement becomes
the record on [the benchmarks page](../benchmarks.md).

## The method

A number is a measurement, never an estimate, and it is compared only
with nuclis's own previous number on the same machine, with the same
method:

- **Prefill and decode separately.** Prefill is prompt tokens per second
  over the whole prompt; decode is generated tokens per second after the
  first. One number for both hides which one moved.
- **Fixed inputs.** Prompts are token arrays pinned under
  `fixtures/runs/<model>/` (512, 4,096, 16,384, 32,639, and 65,407
  tokens), fed with `nuclis bench --prompt-tokens`, so no tokenizer change
  moves the numbers. Output is 128 tokens, greedy.
- **Fixed settings.** A speed record runs at a 32,768-token context with
  an F16 attention cache, one warm-up run, and three measured repeats;
  the 64K record runs at 65,536 with one repeat.
- **The build named.** Every record carries the git revision, the Zig
  version, the optimize mode, the machine, and the model file's commit
  and digest.
- **One GPU run at a time.** Two runs at once measure each other. Close
  other GPU work, keep the machine on power, and let it cool between
  long runs.

`nuclis bench` is the measuring command; the driver below runs it with
each workload's fixed arguments. Run by hand, it takes the engine
options and `--repeat`, `--warmup`, `--prompt-tokens`, and `--json`;
`--profile` adds a per-stage breakdown of each step.

## The driver

`make bench` runs `nuclis-bench`, built by `zig build` into `zig-out/bin/`,
with `ARGS` passed through. It always measures the freshly built
`./zig-out/bin/nuclis`; build first with `make build`.

```sh
make bench ARGS=list                          # every workload with its kind, model, and summary
make bench ARGS='run inkling2/prose512'       # one workload
make bench ARGS='run "qwen4/*" --dry-run'     # the commands, not run
make bench ARGS='run "*/speed" --save'        # the speed records' runs, reports kept
make bench ARGS=report                        # docs/benchmarks.md from the records
```

`run` takes name patterns (`*` and `?`), runs every workload without
one, and skips a workload whose model is not on disk. `--save` keeps
each report under `.zig-cache/bench/<workload>/`.

## The workloads

`bench/workloads.zon` lists every workload: a name, a kind, the
catalogue model it runs, a summary, and either the `nuclis bench`
arguments (speed and speculative) or a command with `{nuclis}`,
`{model}`, `{model_dir}`, `{entry}`, and `{fixture}` filled in. `make
check` holds every model to the catalogue and every path to the tree.

| Kind | Measures |
| --- | --- |
| `speed` | prefill and decode at fixed prompt lengths; the `speed` and `speed-64k` workloads of each chat model are its records |
| `speculative` | decode with the drafter off and on, on one loaded engine, and the drafter's acceptance by depth |
| `quality` | word error rate of transcription over the speech corpus, and the speech round trip (speak, recognize, score) |
| `memory` | long recordings: drift, word error rate, and peak resident memory |
| `agent` | the agent's task list ([development](development.md#the-agents-task-list)) |
| `kernels` | single kernels on model-shaped inputs, with no model |

<!-- gen:workloads -->
| Workload | Kind | Model | Summary |
| --- | --- | --- | --- |
| `gemma4-e4b/prose512` | speed | `gemma-4-e4b-qat` | prefill and decode on the 512-token prose array |
| `gemma4-e4b/speed` | speed | `gemma-4-e4b-qat` | the accepted speed record at 512 to 32,639 prompt tokens |
| `gemma4-e4b/speed-64k` | speed | `gemma-4-e4b-qat` | the accepted speed record at 32,639 and 65,407 tokens (-Dmax-context=65536 or more) |
| `inkling2/prose512` | speed | `inkling-2-mini` | prefill and decode on the 512-token prose array |
| `inkling2/prose4096` | speed | `inkling-2-mini` | prefill and decode on the 4,096-token prose array |
| `inkling2/code` | speed | `inkling-2-mini` | decode on a short raw code prompt |
| `inkling2/speed` | speed | `inkling-2-mini` | the accepted speed record at 512 to 32,639 prompt tokens |
| `inkling2/speed-64k` | speed | `inkling-2-mini` | the accepted speed record at 32,639 and 65,407 tokens (-Dmax-context=65536 or more) |
| `qwen4/prose512` | speed | `qwen4-35b-a3b` | prefill and decode on the 512-token prose array |
| `qwen4/prose4096` | speed | `qwen4-35b-a3b` | prefill and decode on the 4,096-token prose array |
| `qwen4/code` | speed | `qwen4-35b-a3b` | decode on a short raw code prompt |
| `qwen4/speed` | speed | `qwen4-35b-a3b` | the accepted speed record at 512 to 32,639 prompt tokens |
| `qwen4/speed-64k` | speed | `qwen4-35b-a3b` | the accepted speed record at 32,639 and 65,407 tokens (-Dmax-context=65536 or more) |
| `inkling2/prose512-draft` | speculative | `inkling-2-mini` | decode speedup of the default draft on the 512-token prose array |
| `inkling2/code-draft` | speculative | `inkling-2-mini` | decode speedup of the default draft on the raw code prompt |
| `qwen4/prose512-draft` | speculative | `qwen4-35b-a3b` | decode speedup of the built-in prediction block on the 512-token prose array |
| `qwen4/code-draft` | speculative | `qwen4-35b-a3b` | decode speedup of the built-in prediction block on the raw code prompt |
| `qwen4/draft-stats` | speculative | `qwen4-35b-a3b` | the per-depth acceptance table (zig build verify-harness first) |
| `nemotron-asr/wer` | quality | `nemotron-asr-0.6b` | word error rate over the speech corpus |
| `cohere-transcribe/wer` | quality | `cohere-transcribe-2.0-nano` | word error rate over the speech corpus, each locale as its language code |
| `cohere-transcribe/wer-arabic` | quality | `cohere-transcribe-2.0-nano` | word error rate over the ten FLEURS ar_eg clips |
| `gemma4-e4b/audio-asr` | quality | `gemma-4-e4b-qat` | word error rate of the language model hearing six clips |
| `qwen3-tts/roundtrip` | quality | `qwen3-tts-1.7b-customvoice` | speak each sentence, recognize it with nemotron-asr-0.6b, and score the words |
| `nemotron-asr/long` | memory | `nemotron-asr-0.6b` | 5- and 30-minute recordings: drift and peak RSS growth |
| `cohere-transcribe/long` | memory | `cohere-transcribe-2.0-nano` | 5- and 30-minute recordings: word error rate and peak RSS growth |
| `agent/eval` | agent |  | the agent's task list against the generated playground |
| `kernels/matvec` | kernels |  | achieved GB/s of each matvec kernel |
| `kernels/split` | kernels |  | split-K matvec GB/s on the row-poor shapes at 1/2/4/8 splits |
| `kernels/matmul` | kernels |  | throughput of the batched prefill matmul |
| `kernels/rows` | kernels |  | multi-row matvec against the 16x8 tile at 1-8 rows |
| `kernels/experts` | kernels |  | GB/s of the gathered expert kernels |
| `kernels/attention` | kernels |  | prefill chunk attention, row-split against register-reuse |
<!-- /gen -->

The `speed-64k` workloads need a build that allows the context:
`zig build -Doptimize=ReleaseSafe -Dmax-context=65536`. The quality and
memory workloads fetch the speech corpus into the main checkout's
`.zig-cache/data/` on first use.

## Did a change make it faster?

`make bench ARGS='ab'` answers that for one change: it runs a saved base
binary and the tree's binary in interleaved pairs, so drift in the
machine's state falls on both.

```sh
make build && make bench ARGS='ab --save-base'     # on the base revision, before the change
# make the change
make build && make bench ARGS='ab --model qwen4-35b-a3b --contexts 512,4096'
```

| Flag | Meaning |
| --- | --- |
| `--save-base` | copy `./zig-out/bin/nuclis` with its revision to the main checkout's `.zig-cache/speed/base/` |
| `--model` | `inkling-2-mini` (the default), `gemma-4-e4b-qat`, or `qwen4-35b-a3b` |
| `--contexts` | prompt lengths from 512, 4096, 16384, 32639 (default 512) |
| `--pairs` | interleaved base and tree pairs per length (default 3) |
| `--max-tokens` | decode tokens per run (default 128) |
| `--kv` | attention cache precision: `f16` (default), `f32`, `q8_0` |

Each metric gets a verdict: **NOISE** when the change is under 1.5 % or
within twice the standard error of the pairs' differences, otherwise
**FASTER** or **SLOWER**. A claim of a speed-up in a commit cites the A/B
table; NOISE is a result, not a failure. The base stays until the next
`--save-base`, and every worktree shares it.

## Kernels

```sh
make bench ARGS='kernels matvec'                       # GB/s of each matvec kernel
make bench ARGS='kernels matmul'                       # the batched prefill tile
make bench ARGS='kernels attention --capture chunk'    # and record matching cases
```

`KIND` is `matvec`, `split`, `matmul`, `rows`, `experts`, or `attention`,
each a `zig build bench-<kind>` step with Metal on and ReleaseSafe.
Kernel numbers measure; they never gate. `--capture <substring>` records
each case whose label contains it into `.zig-cache/trace/kernels/`, for
Xcode's counters ([development](development.md#gpu-counters-by-capture)).

`nuclis bench --kernel-stats` needs no model: it compiles every pipeline
and prints its threadgroup limits and static threadgroup memory.
`nuclis bench --profile` on a model shows where a step's time goes, by
stage.

## The records

A record is one workload's rows on one model, in
`bench/results/<workload>--<model>.json` (schema 1): per prompt length,
the means over the measured repeats, with the revision, the build, the
machine, and the model file's identity. A workload with a `result` path
is the source of one record; its saved report from `run --save` is what
the record holds.

```sh
make bench ARGS=report            # rewrite docs/benchmarks.md from bench/results/*.json
make bench ARGS='report --check'  # only compare
```

[docs/benchmarks.md](../benchmarks.md) is never edited by hand: `report`
writes it, rounding in integer arithmetic so the page does not depend on
float formatting, and `make check` holds it to the records byte for byte.
How the page reads is its [method section](../benchmarks.md#method).

A new record is accepted with the change that earns it: the commit's
evidence cites the run, the record is replaced in the same commit, and
the page is rendered again. A slower record is accepted when the change
is worth it, and the commit says why.

## Quality without speed

Speed workloads never judge correctness; the gates do
([verification](verification.md)). The quality workloads measure what a
gate pins only as a bound: the word error rate of each transcription
model (`nemotron-asr/wer`, `cohere-transcribe/wer`), a language model
hearing audio (`gemma4-e4b/audio-asr`), and speech recognized back into
its text (`qwen3-tts/roundtrip`), all through `scripts/gate/wer.py`.
