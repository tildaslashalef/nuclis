<!-- kind: guide -->
# Verifying nuclis

How nuclis shows that what it computes is right, and the commands that
check a change. Run them from the repository root; every one of them uses
the freshly built binaries under `zig-out/`, never an installed copy.

## nuclis is its own reference

No outside implementation is an oracle. Each new piece of work is checked
against something nuclis has already validated, in this chain:

1. **The CPU reference.** Every family has a plain Zig forward pass
   (`cpu.zig` in its folder) that follows the format and the mathematical
   contract directly: F32 accumulation, no fused shortcuts
   ([the CPU reference](../engine/cpu-reference.md)). It is slow and
   meant to be read.
2. **Metal against the CPU.** The Metal forward (`gpu.zig`) is compared
   with the CPU reference layer by layer, on the same tokens, within
   tolerances each gate states.
3. **Another encoding of the same model.** A second quantization of a
   validated model is compared with the first: the same answers, and a
   perplexity within a stated distance.
4. **Pinned fixtures.** Traces and token sequences produced by a
   validated path are packed into `.nutr` files and committed beside the
   family, so a later change is held to them without the reference
   running again.

A tokenizer is held to the model's own vocabulary and merges, a prompt
profile to the chat template the model was published with, and a drafter
to the target model it drafts for: a speculative run must produce exactly
the tokens a plain run does.

## The four commands

| Command | What it runs | Needs |
| --- | --- | --- |
| `make check` | formatting, the Python lint, input-safety and kernel-hash checks, the package graph, every package's unit tests, the manifests and workloads, and the generated documents | nothing: no GPU, no model, no network |
| `make check-gpu` | `zig build test-metal` (each Metal kernel against its CPU arithmetic, on fixtures) and `zig build test-tiny` (Metal against the CPU reference on tiny generated models) | a Metal device; no download |
| `make verify` | the gates the change selects, against the real model files | the models on disk; a skip for each one missing |
| `make verify-all` | every gate of both tiers; a skip fails | every model the manifests name |

Run `make check` on every change and `make check-gpu` when a change
touches Metal or a kernel. `make verify` selects from the working tree's
change against `HEAD` (`BASE=` names another base); `make verify
NAME='qwen4-*'` runs gates by name or pattern, in either tier.
`make verify-all` is what a release needs.

### Tiny models

A tiny model is a generated, random-weight model that goes through the
real load and forward paths, with no download
(`inference/checks/tiny.zig`). Inside `zig build test`, each family's
tiny model loads on the CPU and its forward is finite and deterministic;
a hybrid family's session splits, restores, rewinds, and resets bit for
bit. `zig build test-tiny -Dmetal=true` runs the active catalogue
variants on Metal against the CPU reference, each with a negative
control; `-- <variant>` runs one, `-- all` every variant, and a trailing
seed changes the weights. A new encoding or block kind is first held to
the CPU reference here.

## The gates

A gate checks one property of one family on a real model file: a trace
against the CPU reference, a generation against its expected text, a
speculative run against a plain one, a perplexity against its pinned
value. Each family declares its gates in `verify.zon` beside its code
(`inference/src/families/<name>/verify.zon`); the server's are in
`server/verify.zon`. A manifest names its models by alias, each a
catalogue name or a path, and lists each gate as a template plus the
fields that template needs.

| Template | What it checks |
| --- | --- |
| `trace` | one forward pass's per-layer activations against a pinned trace, within `max_abs` and `rel_rms` |
| `generation` | greedy tokens against the expected text |
| `speculative` | a drafted run produces exactly the tokens of a plain run |
| `media` | an image or audio input through the projector, against the expected text |
| `perplexity` | perplexity over WikiText-2 against the pinned value, within `max_ppl_delta` |
| `depth` | the model still answers correctly deep into its context |
| `stages` | a pipeline's stages against a pinned trace (declared; reported as a skip) |
| `exact` | a command run as is, passing on exit status 0 |

Each gate also has an executor (`metal` by default, `cpu`, or `none`) and
a tier: `fast` gates run in `make verify`; `full` gates (over a minute: a
deep context, a whole perplexity) only in `make verify-all`. A gate's
name is derived, never written:
`<family>-<template>[-<executor>][-<cache>][-<variant>]`, so the server's
gate is `server-exact-metal-api-check`.

<!-- gen:gates-by-tier -->
| Tier | Gates | Names |
| --- | --- | --- |
| `fast` | 55 | `cohere_transcribe-exact-metal-trace`, `cohere_transcribe-exact-metal-times`, `cohere_transcribe-exact-metal-times-batch`, `cohere_transcribe-exact-metal-batch`, `cohere_transcribe-exact-metal-file-route`, `embeddinggemma-exact-metal-vectors`, `embeddinggemma-exact-metal-google`, `embeddinggemma-exact-metal-images`, `embeddinggemma-exact-metal-audio`, `gemma4-trace-metal-f32`, `gemma4-trace-metal-f16`, `gemma4-generation-metal`, `gemma4-media-metal-vision`, `gemma4-media-metal-audio`, `gemma4-media-metal-asr`, `gemma4-speculative-metal-draft-trace`, `gemma4-exact-vocabulary`, `gemma4-perplexity-metal`, `gemma4-depth-metal-512`, `gemma4-depth-metal-4k`, `gemma4-exact-vocabulary-medgemma`, `gemma4-trace-metal-f16-medgemma`, `gemma4-perplexity-metal-medgemma`, `inkling2-exact-vocabulary`, `inkling2-trace-metal-f32`, `inkling2-trace-metal-f16`, `inkling2-trace-metal-q8_0`, `inkling2-speculative-metal-dspark-trace`, `inkling2-speculative-metal-dspark-trace-generic`, `inkling2-speculative-metal-dspark`, `inkling2-generation-metal`, `inkling2-perplexity-metal`, `inkling2-media-metal-vision`, `laya-exact-vocabulary`, `laya-exact-cpu`, `laya-exact-metal`, `nemotron_asr-exact-metal-trace`, `nemotron_asr-exact-metal-file-route`, `nemotron_asr-exact-metal-stream-route`, `nemotron_asr-exact-metal-languages`, `qwen3_tts-exact-metal-talker`, `qwen3_tts-exact-metal-codec`, `qwen3_tts-exact-metal-roundtrip`, `qwen4-exact-vocabulary`, `qwen4-trace-metal-f32`, `qwen4-trace-metal-f16`, `qwen4-trace-metal-f32-long-history`, `qwen4-generation-metal`, `qwen4-media-metal-vision`, `qwen4-speculative-metal-draft-trace`, `qwen4-speculative-metal`, `qwen4-depth-metal-512`, `qwen4-depth-metal-4k`, `qwen4-perplexity-metal`, `server-exact-metal-api-check` |
| `full` | 38 | `cohere_transcribe-exact-cpu-encoder`, `cohere_transcribe-exact-cpu-trace`, `cohere_transcribe-exact-cpu-times`, `embeddinggemma-exact-cpu-traces`, `embeddinggemma-exact-cpu-vectors`, `embeddinggemma-exact-cpu-google`, `embeddinggemma-exact-cpu-images`, `embeddinggemma-exact-cpu-audio`, `gemma4-trace-cpu`, `gemma4-generation-cpu`, `gemma4-media-cpu-vision`, `gemma4-speculative-cpu-draft-trace`, `gemma4-perplexity-metal-full`, `gemma4-perplexity-metal-4k`, `gemma4-depth-metal-16k`, `gemma4-depth-metal-32k`, `gemma4-depth-metal-64k`, `inkling2-trace-cpu`, `inkling2-trace-cpu-f16`, `inkling2-trace-cpu-q8_0`, `inkling2-speculative-cpu-dspark-trace`, `inkling2-speculative-cpu-dspark`, `inkling2-media-cpu-vision`, `nemotron_asr-exact-cpu-trace`, `qwen3_tts-exact-cpu-codec`, `qwen3_tts-exact-cpu-talker`, `qwen3_tts-exact-cpu-clone`, `qwen3_tts-exact-cpu-design`, `qwen4-exact-modules`, `qwen4-trace-cpu-f32`, `qwen4-media-cpu-vision`, `qwen4-speculative-cpu-draft-trace`, `qwen4-speculative-cpu`, `qwen4-speculative-metal-draft-stats`, `qwen4-depth-metal-16k`, `qwen4-depth-metal-32k`, `qwen4-depth-metal-64k`, `qwen4-perplexity-metal-4k` |

93 gates across 9 manifests.
<!-- /gen -->

### The runner

`make verify` and `make verify-all` drive `nuclis-verify`, built by
`zig build` into `zig-out/bin/`. It reads every manifest, resolves each
model through `app/catalog.json` or under `~/.nuclis`, and runs each gate
through `zig-out/bin/verify-harness` (traces, perplexity, and the family
checks) or `zig-out/bin/nuclis`. Called directly:

```sh
zig-out/bin/nuclis-verify --list                    # every gate with its tier, executor, and model
zig-out/bin/nuclis-verify --family gemma4 --dry-run # the commands, not run
zig-out/bin/nuclis-verify --gate 'qwen4-trace-*' --no-cache
zig-out/bin/nuclis-verify --validate                # every manifest against the schema and the tree
```

`--validate` runs inside `make check`: a manifest naming a missing
fixture, an unknown model, or a malformed field fails before any gate
runs.

### What a change selects

`--changed` maps the change to gates:

- A file in a family's folder selects that family's fast gates, and its
  CPU gates too when the CPU reference changed (its `cpu.zig`, or
  `inference/src/cpu/` and `inference/src/core/`).
- A shared engine file runs every family's representative trace gate,
  plus the CPU gates when the CPU reference changed, and asks for
  `make check-gpu`.
- `server/` or `app/` selects the server's gate.
- Documents, `cli/`, and `scripts/` select none.

### Caching

A pass is remembered in the main checkout's `.zig-cache/gates/`, keyed on
everything the gate's result depends on: its definition and models, the
compiler and optimize mode, the build files, the runner and shared
scripts, the shared engine and the gate's family (or the server and the
application), its fixture, and its model files' identity. A remembered
pass covers the gate until any of those change; a failure or a skip
always runs again. `--no-cache` runs anyway. Each run's seconds are kept beside, and a fast gate that takes
over a minute is named, since it belongs in the full tier.

A gate whose model is not on disk is a skip, said so in the summary;
`--strict` (and `make verify-all`) makes a skip fail. WikiText-2 and the
speech corpus are fetched into the main checkout's `.zig-cache/data/`
the first time a selected gate needs them.

## Traces and `.nutr` files

A trace is one forward pass's activations, layer by layer, written by
`verify-harness` or by `nuclis generate --trace-dir`. A pinned trace is
packed into one `.nutr` file: the magic `NUTR0001`, a JSON header, and
8-byte-aligned payloads, each with its SHA-256.

```sh
zig-out/bin/nuclis-verify pack-trace trace/ ref.nutr
zig-out/bin/nuclis-verify verify-trace ref.nutr       # every payload against its digest
zig-out/bin/nuclis-verify inspect-trace ref.nutr      # the header and each entry
zig-out/bin/nuclis-verify unpack-trace ref.nutr out/
zig-out/bin/nuclis-verify compare-trace out/ ref.nutr --positions N --embedding E --layers L --vocab V
```

`compare-trace` takes two trace directories or `.nutr` files and reports
each layer's largest absolute difference and relative RMS against
`--max-abs` and `--rel-rms`; `--draft` compares a drafter's trace and
`--stages` a pipeline's.

## Fixtures and their provenance

Fixtures live beside the code that uses them: a family's under its
`fixtures/` folder, shared ones under `fixtures/`. Every fixture has an
entry in `fixtures/provenance.zon`: its path, how it was made, the
revision and date, and the SHA-256 of the model it came from. A fixture
is made by nuclis's own validated path, never copied from another
implementation.

The fixtures share a budget, held by `zig build test`: 70 MiB in all,
and at most 6 MiB for any one trace.

## Evaluation

`nuclis eval` measures perplexity over a text file in fixed windows, the
same measure the `perplexity` gates pin:

```sh
python3 scripts/fixtures/eval-corpus.py              # WikiText-2 into .zig-cache/data/eval/
nuclis eval --file .zig-cache/data/eval/wikitext-2-raw/wiki.test.raw --chunks 8
nuclis eval --file wiki.test.raw --write-reference ref.json --model gemma-4-e4b-qat
nuclis eval --file wiki.test.raw --reference ref.json --model gemma-4-e4b-qat --kv q8_0
```

`--chunks` limits the windows and `--ctx-size` sets their length.
`--write-reference` saves the per-window results, and `--reference`
compares a later run with them: another encoding, another KV precision,
another backend. A change that moves perplexity past a gate's
`max_ppl_delta` fails that gate.

## Hostile input

Every parser of untrusted bytes (GGUF headers, `tokenizer.json`, audio
and image containers, HTTP heads, WebSocket frames, multipart bodies) has
a fuzz test. `make fuzz` lists them and `make fuzz TARGET=<name>` runs one
under the fuzzer ([development](development.md#hostile-input)).

## When to run what

| The change touches | Run |
| --- | --- |
| anything | `make check`, `make build-linux` |
| Metal or a kernel | `make check-gpu` |
| platform code: I/O, threads, the CPU kernels' SIMD | `make test-linux` |
| a family, the engine, the server | `make verify` before the commit |
| what the CPU reference computes, or a new family or drafter | the family's CPU gates (`make verify` selects them) |
| attention, the KV cache, a windowed schedule | the depth gates: `make verify NAME='*-depth*'` |
| a release | `make verify-all` |
