<!-- kind: reference -->
# The GPU contract

How the engine chooses where a forward runs, what any GPU executor must
promise the rest of `inference/`, and why 1.0 binds that promise to Metal
directly. The Metal backend itself is [metal.md](metal.md); its kernels are
[metal-kernels.md](metal-kernels.md); the arithmetic every GPU result is held
to is [cpu-reference.md](cpu-reference.md).

## What it is and where it sits

nuclis has two executors per family: the F32 CPU reference and a
GPU-resident plan. Both run the same schedule, own a `session.Session` of the
same layout, and answer the same step, prefill, verify, rewind, and reset
calls; the engine holds one of them per open model
([architecture.md § 6](../architecture.md#6-two-executors-one-schedule)).

The choice is one enum, `inference/src/core/backend.zig`:

```zig
pub const Backend = enum { cpu, metal };
```

Every kind (`kinds/chat.zig`, `kinds/embedding.zig`, `kinds/decision.zig`,
`kinds/speech.zig`, `kinds/transcription.zig`) and the engine
(`engine/model.zig`, `engine/open.zig`) name this one type, re-exported as
`inference.Backend`, so a caller picks a backend once and passes it to any
of them. `gpu/metal/` is the only GPU in the tree.

## Code map

| File | Holds |
| --- | --- |
| `inference/src/core/backend.zig` | `Backend`, the CPU-or-Metal choice |
| `inference/src/engine/model.zig` | `Executor(Family)`: `union(enum) { cpu: Family.Runtime, metal: struct { backend, plan: Family.Plan } }`, and `Model`, an `inline else` switch over the families' executors |
| `inference/src/engine/open.zig` | `openExecutor`: builds the runtime, or heap-allocates a `metal.Backend` and calls `Family.Plan.init` on it |
| `inference/src/engine/media.zig` | the projector and audio encoders' executors, `union(Backend)` |
| `inference/src/gpu/metal/root.zig` | `metal.Backend`, `metal.Buffer`, `metal.Created`, `metal.enabled` |
| `inference/src/blocks/chat_plan.zig` | `Readout`: the logits, penalties, argmax, top-k, and verify readbacks the chat plans share |
| `inference/src/families/<family>/gpu.zig` | each family's `Plan`: its layer schedule recorded against `metal.Backend` |
| `inference/src/blocks/vision/plan_metal.zig`, `blocks/codec/gpu.zig` | the shared GPU plans of the vision towers and the speech codec |
| `inference/checks/tiny.zig` | every family's plan against its runtime on generated weights |

## Contracts

**The executor pair.** `Executor(Family)` requires a `Family.Runtime` and a
`Family.Plan` with the same method set: `step`, `prefill`, `verify`,
`rewind`, `reset`, and the optional `prefillVision` and drafter hooks, which
the engine reaches through `@hasDecl`. A method the plan lacks is a typed
refusal (`error.VisionUnsupported`, `error.HiddenUnsupported`), never a silent
CPU fallback.

**What a plan may read back.** The plan returns the logits only when asked
(`logits: ?[]f32`); otherwise it selects on the device: `greedy` reads one
`u32` back (`Backend.argmax`), `topk` reads the partial top-k
(`Backend.topk`, [sampling.md](sampling.md)), and `penalties` are applied to
the device logits before either, so the readback is the vector the CPU
sampler would sort. The CPU runtime ignores all three and its caller samples
from `logits`. The selections must agree token for token with the CPU path
on the same logits.

**Session parity.** A plan's session has the CPU runtime's layout
([session.md](session.md)): the same regions, the same rows, the same
recurrent state. The cache precision (`session.Precision`: `f32`, `f16`,
`q8_0`) is a GPU option; the CPU runtime keeps F32 except where it can round
each row as the GPU cache stores it (`cache_rounding`), which is how the
lossy caches are checked.

**Lifetimes.** `openExecutor` heap-allocates the `metal.Backend` so the
plan's pointer survives the engine being returned by value. The plan owns
every buffer it creates; weights are wrapped, not copied: the mapped file
(`core/runtime/weights.zig`) outlives the backend, and a plan `unwrap`s its
session ranges on `deinit`. A plan's `init` records what it creates in a
`metal.Created` so a failure part way releases all of it.

**Synchronous submission.** `Backend.commit` waits for the command buffer to
complete. A plan therefore never has two command buffers in flight, CPU reads
of any buffer after `commit` are race-free, and freeing after `commit` never
overlaps GPU work. The `serve` scheduler adds the process-wide rule of one
GPU pass at a time ([spec.md](../spec.md)).

**Builds without Metal.** `metal.enabled` is the `metal` build option.
Without it (every Linux build, `make build-linux`) the backend compiles to
stubs: `Backend.init` returns `error.MetalNotEnabled`, `kinds/decision.zig`'s
`default_backend` is `.cpu`, and no Objective-C is compiled.

## The 1.1 GPU seam

1.0 keeps the family plans written directly against `metal.Backend`: a
`Plan` calls typed encoders (`backend.matvec`, `backend.attentionDecode`,
`backend.topk`) and Metal's shared storage mode makes every buffer visible to
both processors. Two things are absent on purpose:

- **A generic plan.** A `Plan(comptime Gpu)` parameterized over a small GPU
  interface (buffers, `begin` / `commit` / `discard`, and the typed
  encoders) is deferred to 1.1. With one GPU in the tree the interface would
  be shaped by Metal alone, an abstraction around variation that does not
  exist; the second backend is what defines it.
- **Explicit residency.** On Apple's unified memory a wrapped `mmap` range is
  a GPU buffer with no copy (`nu_metal_buffer_wrap`), so 1.0 has no upload or
  eviction step and no per-buffer residency state. A discrete GPU needs both:
  which tensors live on the device, when a range is uploaded, and when a
  readback is due. That model is deferred to 1.1 with the generic plan.

What 1.0 already holds that the seam reuses:

- the bridge is model-independent (no layer, encoding, or shape knowledge in
  `bridge.m`), and the encoders under `gpu/metal/ops/` validate every shape
  before recording, so a second backend's encoders have a contract to match;
- `blocks/chat_plan.zig` and `blocks/vision/plan_metal.zig` already separate
  what every chat or vision plan shares from each family's schedule;
- `Executor(Family)` already treats the GPU plan as one tagged arm, so a
  second GPU is one more arm and one more `Backend` tag;
- the CPU reference is the oracle for any backend, through the same checks
  (`inference/checks/tiny.zig`, the `nuclis-verify` gates).

## How it is verified

- `make check-gpu` runs `zig build test-metal` (every kernel against the CPU
  reference and the bridge's lifecycle; [metal-kernels.md](metal-kernels.md))
  and `zig build test-tiny` (each active family's Metal plan against its CPU
  runtime on generated weights, with a negative control per variant;
  [models/README.md § Tiny models](../models/README.md#tiny-models)).
- `make test-tiny-all` adds the archived families' generated models.
- The default tests (`make test`) load every tiny family on the CPU only and
  need no GPU.
- `make verify` runs the gates the change selects: real artifacts, Metal
  against the CPU reference and against the same model in an encoding
  already validated
  ([models/README.md § 4](../models/README.md#4-validate-against-nuclis-itself)).
- `make build-linux` proves the tree builds with the backend disabled.

## Key decisions

- **One `Backend` enum for every kind.** A caller's choice reaches the
  engine, the embedder, the decider, the synthesizer, and the transcriber
  unchanged.
- **The CPU reference is the oracle, not a fallback.** A GPU plan that cannot
  run a request refuses it with a typed error; the caller chooses the CPU.
- **Selection on the device.** Argmax, top-k, and penalties run on the GPU so
  a decode step reads back bytes, not the vocabulary.
- **Synchronous commits.** Simpler lifetimes and cancellation outweigh the
  overlap a pipelined submission would buy at one sequence per model.
- **Direct Metal plans in 1.0; the generic `Plan(comptime Gpu)` and explicit
  residency in 1.1.** The interface is drawn when a second GPU makes its
  variation concrete.
