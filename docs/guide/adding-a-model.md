<!-- kind: guide -->
# Adding a model

How a model nuclis does not run becomes a catalogue entry: decide
what kind of new it is, bring it up in order (format, tokenizer, prompt,
CPU reference, Metal, a second encoding), declare its gates, and pin its
files. Every step is checked against something nuclis has already
validated ([verification](verification.md#nuclis-is-its-own-reference)).

## Which kind of new

A release of a family nuclis already runs is usually not a new family.
Decide which of three it is before writing code:

```sh
nuclis model inspect <hub-url> --against <nearest catalogue name>
```

`inspect` reads the remote file's header (or safetensors headers and
`config.json`) with no download, says whether every encoding has a kernel
and what the adapter binds, and `--against` names the difference: with
block numbers and the architecture prefix folded, the keys and tensors
only one side has, then the values, shapes, and block sets that differ
under a shared name.

| What differs | It is | Start at |
| --- | --- | --- |
| nothing but the encodings or the file | a new file of a model nuclis runs | [a second encoding](#a-second-encoding) or [re-pinning a file](#re-pinning-a-file) |
| keys and tensors an existing adapter can bind as a new configuration: an optional block, a layer pattern, a size | a configuration of that adapter | its `model.zig` binding and its `gpu.zig` plan; MedGemma 2 joined Gemma 4 this way |
| a new `general.architecture`, or an operation no adapter computes | a new family | [the container](#the-container-and-the-inventory) onward |

A new architecture that loops stored blocks is a new family even when its
blocks resemble one nuclis runs: the map from applications to blocks, the
per-application caches, and the passes' state belong to the adapter
([Inkling 2](../models/inkling2.md)). A configuration still takes the
whole bring-up for its own file (CPU traces, Metal gates, a tiny variant
when its shape is new, the catalogue entry, a perplexity reference, a
speed record), without a second copy of the schedule.

## Where a family lives

A family is one folder under `inference/src/families/<name>/`, registered
by one line in `inference/src/families.zig`, in the table of its kind:
`chat`, `decision`, `embedding`, `speech`, or `transcription`. Each kind's
contract is a comptime check in `inference/src/kinds/<kind>.zig`: a chat
family declares the `general.architecture` it binds, the encodings its
kernels execute (`executableEncoding`), a `bind` that validates metadata
and binds tensors by name, a `Runtime` (the CPU reference), and a `Plan`
(the Metal executor). Optional hooks (a draft head in the file, a
companion drafter, a preferred prefill chunk) are checked for consistency
by the same contract.

A chat family's folder, after Gemma 4:

| File | Holds |
| --- | --- |
| `root.zig` | the family's public surface |
| `model.zig` | metadata validation, the binding, the family declaration |
| `cpu.zig` | the CPU reference forward |
| `gpu.zig` | the Metal plan |
| `profile.zig` | the prompt profile |
| `draft.zig` | a drafter, when the family has one |
| `paged/` | opt-in paged KV cache (`config.zig`, `root.zig`, executor), when applicable |
| `vision.zig`, `audio.zig` (and their `_gpu`) | projectors, when it sees or hears |
| `verify.zon` | the family's gates |
| `fixtures/` | the inventory, profile fixtures, projector inventories |

Pinned traces go under `fixtures/<name>/` at the root, each with its
entry in `fixtures/provenance.zon`. Above `inference/`, nothing names a
family's files: the application reaches it through the engine's public
root, so a new family needs no change in `app/`, `agent/`, `server/`, or
`cli/` beyond its catalogue entry.

## The container and the inventory

- Pick the checkpoint and quantization with
  `nuclis model inspect <owner/repo> --file <name>`: the encodings per
  tensor and the verdict (`supported`, `runnable`, or `not runnable`
  naming the first tensor no kernel executes). An encoding the tree does
  not execute is a kernel of its own, added first; nothing is ever
  requantized. Bring the adapter up on a file the kernels already
  execute, if the repository offers one, and check the new encoding
  against it afterwards.
- Pull it (`nuclis model pull <owner/repo> --file <name>`); the sidecar
  records the commit, size, and SHA-256 the catalogue entry needs.
- `python3 scripts/fixtures/gguf-inventory.py <file> --out inference/src/families/<name>/fixtures/<name>.json`
  writes the header as JSON: every metadata key, every tensor's name,
  shape, and encoding, and the chat template as a digest. It is an
  independent reader using only the standard library, and its JSON is the
  binder's test fixture.
- Write the facts in the family's card under `docs/models/`, as
  [Gemma 4](../models/gemma4.md#architecture-and-numerical-contract)
  does: the forward pass in equations, norms (raw or shifted weights),
  RoPE pairing and factors, attention scale, activation, soft caps, tied
  heads, layer patterns (`nuclis inspect --layout` prints them), and
  where each fact came from.

Watch for format capacities disguised as model facts: raising a bound in
the GGUF parser is allowed; adding a family's key to it is not.

## The tokenizer

Implement from the format's definition: the GGUF vocabulary
(`tokenizer.ggml.*`) or the checkpoint's `tokenizer.json`
([the tokenizer](../engine/tokenizer.md)). The tokenizer lives in
`inference/src/text/tokenizer/`; a new `tokenizer.ggml.model` or `pre`
value needs its own splitter in `pre.zig`, with unit tests pinning the
pieces of the regex case by case.

Pin expected ids from the checkpoint's published tokenizer tests where
they exist, otherwise from strings checked by hand: newline runs,
doubled spaces, CRLF, tabs, emoji, chat markers inside text.
`nuclis tokenize --raw --json --model <file> --prompt <text>` prints the
ids and byte offsets. nuclis's encoder never adds BOS: a family that
needs it writes `<bos>` as text. Every token type other than `normal` and
`byte` is structure the stream decoder keeps out of the text.

## The prompt profile

Extract the chat template (`gguf-inventory.py --max-string 30000`, kept
under `.zig-cache/`, never in the tree) and implement from its text what
the agent renders: system and developer, user, assistant with separate
reasoning, the thinking control, tools, and media placeholders
([prompt profiles](../engine/profiles.md)).

The family's `profile.zig` names the template's digest (which selects the
profile, never the architecture), the stop tokens as texts (resolved at
load; a vocabulary without them is refused), the reasoning markers the
model emits, the stream markers, the tool-call encoder and streaming
decoder, and the sampling defaults with where they came from. It is
registered in `inference/src/text/profiles/root.zig`.

The fixtures (`fixtures/<name>-text.json`, `-tools.json`, and media
cases) are written by hand from the template: each case's messages, the
rendered prompt, and its ids. Read the template for what it sends rather
than what the card says. The family's vocabulary gate then holds every
fixture prompt to its ids.

## The CPU reference

`cpu.zig` is the forward pass written from the equations in the card:
F32 accumulation, every weight decoded by the shared row decoders, no
fused shortcuts ([the CPU reference](../engine/cpu-reference.md)). It is
the root the rest is checked against, so it is checked first:

- **Its own arithmetic.** Unit tests of each block on small hand-made
  inputs.
- **Log loss.** A short perplexity over WikiText-2 with `nuclis eval
  --backend cpu` must be what the model's size and quantization lead you
  to expect; a wrong norm or a swapped RoPE half shows here as a loss
  several times too high.
- **Generation.** Greedy text on a few prompts must read correctly.

Then pin it: `verify-harness` writes the CPU trace of a short prompt,
`nuclis-verify pack-trace` packs it into `fixtures/<name>/`, and the
family's `trace` gate with `executor = .cpu` holds later changes to it.

## Metal

`gpu.zig` builds the family's plan from the engine's blocks and kernels
([the Metal backend](../engine/metal.md),
[the kernels](../engine/metal-kernels.md)). Its `trace` gates compare each
layer with the pinned CPU trace within stated tolerances; a tolerance
looser than another family's needs its reason shown on the CPU (for
example, by rounding the keys there and seeing the same error).

- Route every attention kind's long prefill chunks through the
  materialized attention path, which takes a window.
- Give a sliding layer a `.window` layout, so its cache is the window,
  not the whole context ([sessions](../engine/session.md#windowed-regions)).
- Take the decode matvec for a one-row chunk, never the matmul tile.
- Measure prefill with the drafter on as well as off.

Then add a tiny variant: one row of `variants` in
`inference/src/models/tiny.zig`, plus an `emit` for a new family, so
`zig build test-tiny -Dmetal=true` checks Metal against the CPU on a
generated file in every encoding with no download.

## A second encoding

Another quantization of a validated model is checked against the first:

```sh
nuclis eval --file wiki.test.raw --model <first> --write-reference ref.json
nuclis eval --file wiki.test.raw --model <second> --reference ref.json
```

The perplexity moves by what the encoding's precision predicts, and the
`generation` gate's text stays the same. The pair becomes a `perplexity`
gate with its `max_ppl_delta`.

### Re-pinning a file

A publisher re-uploads a file under the same name. Read the new commit,
size, and digest with `nuclis model inspect <owner/repo> --file <name>`,
edit the entry in `app/catalog.zig`, run `make gen`, pull, and run the
family's gates (`make verify NAME='<family>-*'`). A trace gate that moves
is a new file, not a regression: re-pin the trace from the CPU
reference, record why in the commit, and re-measure its speed records.

## Paged KV cache

Long-context chat families with global or sparse attention layers can
opt into the shared paged KV configuration contract
(`inference/src/core/runtime/kv_paging.zig`, exposed as
`engine.kv_paging.*`, `models.<name>.kv_paging.*`, and `--kv-paging`):

- **Strict isolation.** Keep all family paging code under
  `inference/src/families/<name>/paged/` (`config.zig`, `root.zig`,
  `pool.zig`, `store.zig`, `cpu.zig`, `gpu.zig`, `prefill.zig`, and
  optional `index_overlay.zig`) and any
  dedicated kernels in `gpu/metal/{kernels,ops}/sparse_paged.*`. Re-export
  `kv_paging.Config`, expose `pub fn supportsMode(mode: Config.Mode) bool`,
  and declare `pub const paged = @import("paged/root.zig");` on the family's
  `model.zig` `family` struct. `kinds/chat.zig` validates the hook at
  compile time and `engine/open.zig` refuses unsupported modes with
  `UnsupportedConfiguration`.
- **Zero default impact.** When `mode == .off`, allocate zero paged state,
  no events, and run unchanged default gates. Pair every paged Metal path
  with a paged CPU reference verified in `make check-gpu`.
- **Single-CB `MTLSharedEvent` overlap.** During decode and speculative
  verify, project an early index query several layers ahead (e.g. L-3
  before 3 recurrent layers) and call `encodeSignalEvent` inside the open
  command buffer. A persistent coordinator thread blocks in `eventWaitCpu`,
  resolves LRU misses from the backing store directly into shared GPU pool
  memory, and calls `eventSignalCpu`; layer L calls `encodeWaitEvent` right
  before reading the pool so NVMe reads overlap behind intervening layers
  with zero command-buffer splits.
- **Ephemeral `F_NOCACHE` `SsdStore`.** Create per-session backing files
  under `$NUCLIS_HOME/cache/kv/` with `0o600`, immediately unlink them so
  even crashes or cancellations leave zero leaked files, set `F_NOCACHE` on
  macOS to bypass the OS page cache, and service cold 4 KiB page reads with
  a persistent `pread` worker pool (8 threads beat `MTLIOCommandQueue` by
  ~2x on Apple Silicon NVMe).
- **Layer-grouped prefill with `ResidualStore` spill.** Allocate one
  contiguous GPU `pool_storage` buffer shared across all paged layers so
  prefill runs one layer group at a time with the active layer borrowing
  the full pool (zero SSD read-back up to 512K+) and flushing completed
  blocks sequentially once per group. Keep inter-group hidden residuals in
  RAM below a bounded threshold (256 MiB) and spill sequentially in 4 MiB
  chunks to an immediately unlinked `F_NOCACHE` scratch file past it, then
  seed each layer's decode LRU pool before entering decode.
- **Drafter integration.** Keep a small embedded drafter's single attention
  layer resident at the session's `kv` precision (compact under
  `fp8_e4m3`), stream prompt commits to it from the final prefill group
  (`prefillCommitDraft`), and defer backing-store writes during taped
  verify batches until `replayRows` persists accepted blocks, restores
  `tail_buf`, and invalidates rejected blocks from the LRU pool.

## Draft sources

A drafter is a model that proposes tokens the target verifies in one
batch; it is accepted when a drafted run produces exactly the tokens of a
plain run ([speculative decoding](../engine/speculative-decoding.md)). It
comes as a companion file (`bindDraft`, or `attachDraft` when the family
decides), or as a block inside the target's own file (`embedded_draft`).
Its gates: a CPU and Metal trace of the draft head, and a `speculative`
gate per executor. Its catalogue verdict (draft length, the depth past
which drafting stops paying) comes from
`make bench ARGS='run <model>/prose512-draft'` and the code workload
([benchmarking](benchmarking.md)).

## The gates

Declare them in the family's `verify.zon`:

```zig
.{
    .family = "mynew",
    .models = .{ .{ .alias = "main", .catalog = "mynew-8b" } },
    .gates = .{
        .{ .template = .trace, .executor = .cpu, .model = "main", .fixture = "fixtures/mynew/hello.nutr", .positions = 3, .embedding = 4096, .layers = 32, .vocab = 151936, .max_abs = 0.002, .rel_rms = 1e-4 },
        .{ .template = .trace, .cache = .f16, .representative = true, .model = "main", .fixture = "fixtures/mynew/hello.nutr", .positions = 3, .embedding = 4096, .layers = 32, .vocab = 151936, .max_abs = 0.05, .rel_rms = 0.002 },
        .{ .template = .generation, .model = "main", .expected = "Hello", .max_tokens = 8 },
        .{ .template = .perplexity, .tier = .full, .model = "main", .max_ppl_delta = 0.02 },
    },
}
```

`zig-out/bin/nuclis-verify --validate` checks it against the schema and
the tree, and `make verify NAME='mynew-*'` runs it. One `trace` gate is <!-- ok: example placeholder family name -->
`representative`: the one a shared engine change runs for the family.

## The catalogue entry

An entry in `app/catalog.zig` names the model (after the model, never
the quantization), its title, kind, role (`default` or `extra`), support,
a summary of at most 90 bytes, the Hub repository and the 40-character
commit, the architecture, and each file by role, path, size, and
SHA-256 ([the catalogue](../models/catalogue.md#how-an-entry-is-built)).
Its defaults (prompt profile, draft variant, agent effort) and a
drafter's verdict cite the measurement that chose them. `make gen`
rewrites `app/catalog.json` and every page that lists the index;
`make check` fails until it has run.

A new default replaces the old one in the same change: a kind has
exactly one, and it is `verified`.

## Done

- the card under `docs/models/` and its row in
  [the documentation index](../README.md#models);
- `make check`, `make check-gpu`, `make build-linux`;
- the family's gates with `make verify`, CPU gates included;
- speed records for a chat model (`make bench ARGS='run <workload> --save'`)
  and `make bench ARGS=report`.

## Mistakes already made once

| Symptom | Cause | Where it is handled |
| --- | --- | --- |
| `validate` rejects a 48-layer file | the GGUF parser's retained-array bound was 16 | the bound is 64, a format capacity |
| `UnknownArchitecture` although the adapter exists | the family is not in its kind's table | one line in `inference/src/families.zig` |
| NaN in the first GPU step | `tanh` through `exp` overflows in Metal | the kernel's `tanh` clamps at ±20 |
| `InvalidShape` from a plan that ran before | wrapped buffers cached by address across a free | `Backend.unwrap` on the plan's `deinit` |
| F16 comparison far worse than another family's | unscaled attention amplifies key rounding | shown on the CPU with rounded keys; the tolerance records the reason |
| The model stops on `<bos>`, or never on `<eos>` | a stop rule borrowed from another family | `stop_tokens` on the profile, resolved at load |
| Thinking never folds in the chat | the split marker was a literal closing tag | `reasoning` markers on the profile |
| One family sampled with another's penalties | the settings guessed the profile from a bare path | the engine's profile corrects the sampler after load |
| Long prefill at a fraction of the expected speed | a layer kind's long chunks left on the online attention body | every kind routes to the materialized attention path, with a window |
| A session of gigabytes for a model with small windows | sliding layers allocated for the whole context | `.window` on the layer's attention layout |
| A wrong norm passed its fixture | the fixture was made from the code's own reading | the norm re-pinned from its definition and checked by log loss |
| A drafter that speeds decode leaves the agent no faster | with a drafter, the prompt ran in the engine's chunks, not the plan's | `commitPrompt` takes the plan's chunk; prefill is measured with the drafter on |
| A verify with nothing drafted costs more than a decode step | a one-row chunk through the matmul tile | the plan takes the decode matvec at one row |
