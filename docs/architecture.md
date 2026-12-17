<!-- kind: reference -->
# Architecture

How nuclis is put together: the package graph and its rules, the three
kinds of memory a model run touches, the two executors every family
writes, one layer followed through both, and the shared application state
above the engine. Scope and guarantees are [spec.md](spec.md); each
application package has its own page under `app/`.

## The package graph

One package per directory, every module created once in the root
`build.zig` and given exactly the imports below. An import outside the
table fails to compile.

| Package | Root | Imports of ours | Holds |
| --- | --- | --- | --- |
| `inference` | `inference/src/root.zig` (path dependency) | none (`fixtures` for tests) | the engine: formats, quantization, tokenizer, profiles, sampling, session, families, CPU reference, Metal backend |
| `huggingface` | `huggingface/src/root.zig` (path dependency) | none | Hub downloads over Xet |
| `term` | `term/root.zig` | none | the terminal toolkit and command-output kit ([app/terminal.md](app/terminal.md)) |
| `app` | `app/root.zig` | `inference` | shared application state (below) |
| `agent` | `agent/root.zig` | `app`, `inference` | the headless agent ([app/agent.md](app/agent.md)) |
| `server` | `server/root.zig` | `app`, `inference`, `term` | `nuclis serve` ([app/server.md](app/server.md)) |
| `cli` | `cli/main.zig`, the `nuclis` executable | all of the above | arguments, commands, the chat screen ([app/cli.md](app/cli.md)) |
| `verify` | `verify/main.zig`, `nuclis-verify` | none | the gate runner over `verify.zon` manifests |
| `bench` | `bench/main.zig`, `nuclis-bench` | none | the benchmark driver over `bench/workloads.zon` |
| `fixtures` | `fixtures/root.zig` | none | small attributable test data, importable by any package's tests |

```text
cli ──► agent ──► app ──► inference
 │                 ▲          ▲
 ├──► server ──────┘──────────┘   server ──► term
 ├──► term
 └──► huggingface                 (cli also imports app and inference)
```

Rules beyond the table: `inference` and `huggingface` never import
anything of ours; `huggingface` is imported by `cli` only; `agent` never
imports `term` or `server`; `server` never imports `agent` or `cli`.
Above `inference`, packages reach it through its public root, never a
family's, vision's, or audio's internals: `make arch-check` (part of `make
check`) fails on any `inference.models.`, `inference.families.`,
`inference.audio.`, or `inference.vision.` named in `cli/`, `term/`,
`app/`, `agent/`, or `server/`. `verify` and `bench` call `zig build` and
the built binaries themselves, so nothing in the build runs them.

Each package is its own test compilation unit: `zig build test` runs the
executable's tests, each application package's, `fixtures`', `verify`'s,
`bench`'s, and the two path dependencies' own `test` steps; `zig build
check` compiles them all without emitting binaries.

## The engine inside `inference/`

| Directory | Holds |
| --- | --- |
| `core/` | `backend.zig` (`Backend`), `encoding.zig`, `formats/` (GGUF, safetensors), `quant/` (decode, encode), `runtime/` (`session.zig`, `weights.zig`, `draft.zig`, `prefix_cache.zig`, `observer.zig`) |
| `text/` | `tokenizer/`, `profiles/` (prompt contracts and stream decoders), `sampling/` |
| `kinds/` | one contract per model kind (`chat`, `decision`, `embedding`, `speech`, `transcription`) and the registry built over it |
| `families/` | one folder per family: `model.zig` (validation and binding), `cpu.zig` (`Runtime`), `gpu.zig` (`Plan`), `profile.zig`, `verify.zon` |
| `families.zig` | the family table per kind; `Adapter` and `engine.Executors` derive from `chat` |
| `cpu/` | architecture-neutral F32 reference operations (`attention`, `experts`, `recurrent`, `depth`, `hyper`, `sparse`, `engram`, `rope`, `dense`) |
| `gpu/metal/` | `root.zig` (`Backend`), `bridge.m`, `kernels/*.metal`, `ops/*.zig` |
| `engine/` | `open.zig` (`Engine.open`), `model.zig` (`Model`), `loop.zig` (`runLoop`, `complete`), `speculative.zig`, `media.zig`, `bench.zig` |
| `vision/`, `audio/`, `media/`, `blocks/` | image and audio encoders, preprocessing, shared building blocks |

`Engine.open` maps the file, selects the family from `general.architecture`
through `families.chat`, binds its weights, chooses the profile by
template digest, and builds the executor for the requested `Backend`.
Every `Model` method is an `inline else` switch over `Executors`, so the
per-token path never compares a string.

## Three kinds of memory

| Memory | Lifetime | Owner | Rule |
| --- | --- | --- | --- |
| **Weights** | the open model | `core/runtime/weights.zig`: read-only `mmap` of a file or shard set | Immutable and shared; tensors stay in their file's encoding; the mapping outlives every submitted GPU command that reads it. |
| **Attention state** | one session | `core/runtime/session.zig` `Session`, `Layout.attention` | Rows per position at a `Precision` (`f32` on the CPU reference, `f16` by default on Metal, `q8_0` on request); a sliding layer keeps a window plus `room`. Rewindable by position. |
| **Recurrent state** | one session | the same block, `Layout.recurrent` | Fixed-size per layer: Gated DeltaNet matrices (Qwen4) or short-convolution histories (Inkling 2). Kept in F32. Carries no history, so it cannot be rewound by truncating the attention length; `truncate` and `rewindTo` refuse on a hybrid session. |

Both kinds of session state live in one page-aligned byte block, so Metal
wraps it once as a shared buffer and layers borrow typed views. A family
declares its layouts (Inkling 2's `cpu.zig` `layouts`: attention layers
`[0, 48)`, recurrent layers `[48, 96)`); the session knows nothing of the
architecture. Rollback is `snapshot`/`restore`, which copy the used extent
behind a digest of layouts and capacity, and inside a verify batch
`checkpoint`/`rewind` (`saveRecurrent`/`restoreRecurrent`). A failed step
calls `fail` and poisons the session until `reset`. The CPU never reads or
resets session memory while a command buffer that writes it is in flight;
the Metal backend's `commit` waits, which makes that true by construction
([engine/session.md](engine/session.md)).

Per-step scratch (the residual, projections, logits) is each executor's
workspace, never session state.

## Two executors

Every family writes its forward twice:

- **The CPU reference** (`families/<family>/cpu.zig` `Runtime`, over
  `inference/src/cpu/`): F32 arithmetic, obvious and slow by design, whose
  `matvec` splits rows across `Io` tasks without changing any sum, so its
  results are the same bits on one core or many. It is the oracle
  ([engine/cpu-reference.md](engine/cpu-reference.md)).
- **The Metal plan** (`families/<family>/gpu.zig` `Plan`, over
  `inference/src/gpu/metal/`): records the whole step into one command
  buffer through `Backend`'s typed encoders, between `begin()` and
  `commit()`. The bridge (`bridge.m`) owns device handles behind opaque
  pointers with matched create/destroy pairs; Zig owns the plan
  ([engine/metal.md](engine/metal.md), [engine/metal-kernels.md](engine/metal-kernels.md)).

`core/backend.zig` `Backend` (`cpu`, `metal`) is the one type every kind
and family takes, so a caller picks a backend once. `-Dmetal` defaults on for
macOS aarch64 only, so a Linux build offers `cpu` alone. Both executors expose
the same surface to `engine.Model`: `step`, `prefill`, `prefillVision`,
`verify`, `verifyGreedy`, `reset`, and a `drafter`.

## One layer, both executors: Inkling 2 Mini

Inkling 2 Mini (`families/inkling2/`, [models/inkling2.md](models/inkling2.md))
is a looped decoder: 24 stored blocks applied 48 times, the core (stored
6–17) three times over. `model.storedBlock` maps an application to the
block whose weights it reads, and `model.isGlobal` makes every sixth
application global, the rest sliding over a 1,024-row window. One step of
the CPU reference (`cpu.zig` `Runtime.stepRow`) for application `il`:

1. **Depth mix.** The input to the block is not the last residual but a
   learned mix over the closed blocks' states (`mixWithCur`, `cpu.depth`);
   on the core's second and third passes, the loop's message controllers
   (`model.Loop`, `cpu.depth.control`) gate the q, k, v, and FFN inputs.
2. **Attention** (`Runtime.attention`): RMS norm (one on a sliding block, a
   norm per projection on a global one); the Q, K, V, relative, gate, and
   sink projections; K and V pass through a four-tap **short convolution**
   (`cpu.recurrent.shortConvolution`) whose history is the layer's
   recurrent state, with input-dependent taps on global blocks; L2 clip of
   queries and keys, an RMS norm of values, a log-position scale on global
   blocks; the K and V rows are rounded as the cache stores them
   (`roundRow`) and written at the session's position; attention over the
   window (or everything) with a relative-position bias table and sinks
   (`cpu.attention.apply`); a sigmoid output gate, the output projection,
   and a post-convolution.
3. **Residual.** Every sixth stored block closes a residual span: its state
   is banked for later depth mixes; otherwise the projection adds to the
   residual.
4. **Experts** (`Runtime.feedForward`): another depth mix, norm, a
   128-way biased router choosing 8 (`cpu.experts.routeBiased`), the
   gathered expert FFN with its activation (`cpu.experts.ffn`), and a
   post-convolution.
5. After the last application, a final mix and norm, the output matrix,
   and a soft cap of 30 on the logits; every value is checked finite.

The Metal plan (`gpu.zig` `Plan`) computes the same stages for a batch of
rows in one command buffer: a decode step is one row on the decode
kernels; a prompt chunk or a verify batch uses tiled matmuls, gathered
experts, and materialized attention. The session is the CPU runtime's
layout wrapped whole, so snapshots and resets are the session's; the
residual bookkeeping is host integers, identical for every row. A verify
batch leaves the convolution histories at its start, and `replayRows`
shifts in only the accepted rows, the history being a pure shift register
of its inputs. Bound weights are F32, Q8_0, BF16, and NVFP4
(`model.executableEncoding`); anything else is refused at bind.

The test-only `tiny_models` build shrinks depth, widths, windows, experts,
and vocabulary while keeping the schedule's shape, so `make check-gpu`
compares the plan against the reference with no download.

## Shared application state: `app/`

| Module | Role |
| --- | --- |
| `config.zig` | `nuclis.json`: the sparse file, `Config`, the six precedence layers (`Source`), `resolve`, `set`, `register`, `writeSparse` |
| `catalog.zig`, `catalog.json` | the catalogue: `artifacts`, each with its `Role` and `Support`, comptime-checked |
| `catalogue_pick.zig` | what `model pull --full-catalogue` chooses from, grouped by kind, and the `statvfs` free-space check |
| `registry.zig` | the on-disk registry: the `<file>.nuclis.json` sidecar (`Sidecar`) beside every verified file, and `list` |
| `paths.zig` | the data root (`root`, `NUCLIS_HOME`), `configPath`, `agentPath`, `prefixCachePath`, `voicesPath`, `modelPath` |
| `completer.zig`, `completer/cache.zig` | the completion side of a conversation: renders through the profile, continues the live session when the render extends it, else restores the longest saved state, else prefills; used by the agent and the server's chat service |
| `engine.zig` | the executable-side view of `inference.engine` |
| `web/` | the web search and fetch client and tool definitions shared by the agent and the server |
| `decision/`, `embedding/`, `audio/` | per-kind request and response wire formats, catalogues, voices, WAV |
| `memory.zig`, `layout.zig`, `inventory.zig` | `inspect --context` memory at a context length, `inspect --layout` block schedule, adapter-neutral inventories and their diff; all pure |
| `theme.zig`, `timing.zig`, `interrupt.zig`, `errors.zig`, `input.zig` | theme names as configured, timings, the interrupt flag, error text, bounded reads of a named file or stdin |

## Key decisions

- **Graph in one file.** Layering is a compile error from `build.zig`,
  not review; `make arch-check` closes the gap a public re-export leaves.
- **Schedules written twice.** The CPU reference and the Metal plan are
  separate code; no shared operation list.
- **One session block.** Attention and recurrent state share one
  page-aligned allocation so the GPU wraps it once and snapshots are one copy.
- **Hybrid sessions never truncate.** Recurrent layers keep no history; a
  rewind is a restore.
- **Tooling stands apart.** `verify` and `bench` import nothing of ours and
  drive the built binaries, so neither can bend the code it measures.
