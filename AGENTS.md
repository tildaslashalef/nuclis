# AGENTS.md — nuclis

Instructions for coding agents working in this repository.

## Project and sources of truth

nuclis is a modular local inference engine and evaluation CLI built with
Zig 0.17, for open-weight models on an Apple M4 Pro with 48 GB of unified
memory. A lean agent loop embedded in `nuclis agent` (see the agent section
of [docs/spec.md](docs/spec.md)) gives the playground small coding task
abilities; it is not a second product.

Read [docs/architecture.md](docs/architecture.md) for the stack overview and
[docs/spec.md](docs/spec.md) for scope and acceptance criteria. A new model, a new
release of a family nuclis runs, or a new drafter starts at
[docs/models/README.md](docs/models/README.md), whose first section decides
which of those it is. Workflow and
toolchain conventions live in [docs/development.md](docs/development.md);
every other document is listed in [docs/README.md](docs/README.md), one
folder per kind (`guide/`, `models/`, `engine/`, `app/`, `benchmarks/`).

## The session protocol

This is the protocol of the v1.0.0 refactor, on the branch `v1`. Work
arrives as **units**, grouped into **milestones**: one unit is one commit on
`v1`, however many tasks it holds. No tracker and no pull request is part
of it: a tracker `AGENTS.local.md` names is not this work's queue.

| Where | Holds |
| --- | --- |
| `~/Downloads/nuclis-v1-refactor-plan.md` | the queue: the milestones and their units, in order, each with its design, and the decisions behind them |
| `~/Downloads/nuclis-v1-handoff.md` | the hand-off: what was delivered, what remains, the next unit |
| the unit's commit | the record, as its body: what changed and why, the evidence, what remains |

**A fresh session reads the plan and the hand-off first.** Summarize the
hand-off and the next unit, then continue that unit; do not replan. Where
the plan and an older document disagree, the plan wins.

**A unit's design is written for whoever implements it next**, which may
be another model: files, functions, numbers, and gate commands, not intent.
Refer to code and documents by name and heading, never by line number. A
unit whose design waits on facts reads them first and rewrites its design
at that level before any code.

**Each unit has its own worktree** under `.worktrees/`, on its own branch
from `v1`, and becomes one commit on `v1` once reviewed. Worktrees share the
main checkout's global Zig cache, speed-loop base, kernel baseline, and
downloads (`.zig-cache/` and `.reference/` there); `zig-out` and the rest of
`.zig-cache` are each worktree's own.

**One GPU run at a time**, across every worktree and session: a gate, a
benchmark, or a model run waits for the one before it. Two at once
invalidate each other's timings and can exhaust the 48 GB.

**Finishing a unit**: the checks pass, here and for Linux (`make
build-linux`); the unit is one commit with a Conventional Commit subject,
the record as its body, and no attribution trailer; the hand-off names the
next unit. A session that ends early leaves the hand-off saying what was
delivered and what remains.

**Nothing lands silently.** A side fix found inside a unit, and work the
user asks for during a session, belong to that unit's commit and its
record.

**`docs/` describes 0.x until milestone 9**, which rewrites it. Until then a
unit changes there only what `make check` holds to the code
(`docs/facts.json`), and records what milestone 9 must say in its commit
body. Where a document contradicts the code on `v1`, the code is right. The
lesson files under `~/Downloads/nuclis-v1-lessons/` are the map of what has
moved meanwhile: read them, not `docs/`, to find where a 0.x path went.

**External references are temporary.** A checkout read as the definition of
a format goes under `.zig-cache/ref/`; nothing is copied from it into the
tree.

**Session hygiene.** One session per unit. Compact only between units,
with a note of what to keep: the unit, the changed files, the gate
commands, and measured numbers not yet recorded. Never let
auto-compaction fire mid-measurement. Keep tool output out of the context
(pipe builds and benchmarks through `grep`/`tail`, read documents by
section) and write measurements into the hand-off as soon as they are
taken.

## Working mode

Act as an implementation collaborator: design, implement, test, review, and
document the requested work. Complete authorized work without unnecessary
confirmation; respect requests to discuss or draft first. Resolve routine
choices within the task; raise material ambiguity with a concrete
recommendation. Inspect files and diffs before changing them, and preserve
unrelated user work.

This project is also the user's way to understand Zig deeply. Teach in
chat, not in code comments: periodically explain the component being built
and its role in the inference stack, building on earlier explanations. The
agent writes complete code; there is no lesson or exercise workflow.

[docs/llm-guide.md](docs/llm-guide.md) is the user's companion on the
inference stack. **Extend it only when the user asks**; then read it first
and keep its examples grounded in what is implemented.

Use [docs/spec.md](docs/spec.md) to control scope. Distinguish accepted
decisions, proposed targets, and measured results. On `v1` the plan decides
scope where the two differ.

## Repository architecture

- The tree is one package per directory:

  | Directory | Holds | Imports of ours |
  | --- | --- | --- |
  | `inference/` | the engine: runtime, quantization, tokenizer, sampling, backends, kernels | none |
  | `huggingface/` | Hub downloads over Xet | none |
  | `term/` | the terminal toolkit and command-output kit | none |
  | `app/` | shared application state: config, catalogue, model registry, paths, completer, wire formats, web tools | `inference` |
  | `agent/` | the headless agent: loop, tools, sessions, events, diff | `app`, `inference` |
  | `server/` | `nuclis serve`: transport, scheduling, services | `app`, `inference`, `term` |
  | `cli/` | the executable: argument parsing, commands, the chat surface | everything above |
  | `verify/` | the gate runner (`nuclis-gates`, now `tools/gates/`) | none |
  | `bench/` | the benchmark driver and its records | set when it arrives |
  | `fixtures/` | small, attributable test fixtures | — |
  | `scripts/` | the remaining tooling by purpose: `gate/`, `bench/`, `repo/`, `app/`, `fixtures/`, `lib/` | — |
  | `docs/` | the documents | — |

- The graph is strict and wired once, in the root `build.zig`: every module
  is created there and given exactly the imports in the table, so an import
  outside it fails to compile. `inference/` never depends on anything of
  ours; `huggingface/` is imported by `cli/` only; `agent/` never imports
  `term/` or `server/`; `server/` never imports `agent/` or `cli/`; only
  `cli/` imports everything. Above `inference/`, packages reach it through
  its public root, never a family's internals (`make arch-check`, part of
  `make check`).
- During the refactor `src/` empties into `term/`, `app/`, `agent/`,
  `server/`, and `cli/`; until it is gone, `src/main.zig` is the executable's
  root and stands in for `cli/`. Build only from the root, so the root's
  `.zig-cache` and `zig-out` are the only ones. Each package is its own test
  compilation unit in `zig build test` and `zig build check`.
- Root `build.zig` and `build.zig.zon` compose `inference/` and
  `huggingface/` through path dependencies (their own `build.zig` stays,
  read by `scripts/repo/docs-gen.py`). Do not add fictitious dependencies
  for unimplemented packages.
- Executable `main.zig` files only parse arguments and dispatch.
- Keep application utilities in the lowest application package that needs
  them until reuse justifies moving them to `inference/`.
- `site/` is the engine.nuclis.dev website: static files, no build, and out
  of the v1 refactor's scope.

## Engineering rules

- Pass allocators and Io explicitly; no global allocator. Document
  ownership and borrowed lifetimes, and clean up partially initialized
  state. Keep pure logic independent of I/O.
- Prefer small interfaces that hide substantial implementation. Add
  abstractions around concrete variation, not hypothetical plugins.
- Validate untrusted input (files, sockets, model output) and bound
  allocations, output, and execution time. Use typed errors for expected
  failures; never panic on bad input.
- Human-readable and machine-readable output derive from the same result
  types.
- **nuclis is its own reference.** Implement from the format or the
  mathematical contract, and validate new work against nuclis's
  already-validated paths: the CPU reference, Metal against it, and the
  same model in an encoding already validated
  ([docs/models/README.md § 4](docs/models/README.md#4-validate-against-nuclis-itself)).
  External implementations are never sources to copy and are not oracles;
  read one only as the definition of a format that has no other. Fixtures
  pinned from them earlier stay. Third-party material that must be in the
  tree is recorded in `THIRD_PARTY_NOTICES.md`, with no per-directory
  license files.

### The inference engine

- Zig owns model semantics and execution planning. Objective-C exposes a
  C-compatible Metal interface behind opaque handles; Metal Shading
  Language implements the GPU kernels.
- Shared runtime, quantization, tokenizer, sampling, and backend modules
  must not embed a family's layer schedule or prompt assumptions. Model
  adapters own weight mapping, graph construction, and state layout; prompt
  profiles are separate from numerical architecture.
- Keep immutable weights separate from mutable session state. Recurrent
  state cannot be reset or rewound by truncating an attention KV cache.
- Validate GGUF metadata, dimensions, offsets, and actual tensor encodings.
  Reject unsupported combinations explicitly; never requantize silently.
- Read a model file's header with `nuclis model inspect` (an index name,
  or `<owner/repo> --file <name>` before downloading), never a hand-written
  parser or `strings`. When it does not show what you need, extend
  `inspect` in the same unit rather than scripting around it.
- Numerical correctness precedes optimization. Measure prefill and decode
  separately, against nuclis's own previous record on the same machine and
  method.
- GPU resources must outlive submitted work. Test synchronization,
  cancellation, and cleanup separately from allocator leak checks.
- Benchmarks identify hardware, build, artifact, context, and method, and
  cite the git revision (the release tag once one exists). Never present an
  estimate as a measurement.

### The embedded agent

The agent in `nuclis agent` is a bounded playground loop, not a platform.

- Native tool-call conversion (encode and streaming decode) belongs to the
  model profile in `inference/`; execution belongs to the agent.
- Few, strong tools; bounded output sizes, result counts, and step budgets;
  truncation is always marked. Exceeding a limit is a typed tool result,
  not an abort. Failures are results; only inference-transport failure ends
  a turn.
- The workspace is the process's working directory; limits are host
  constants, never model-supplied.

## Validation and definition of done

1. Build the affected package and run the relevant tests, error paths
   included. Unit tests live beside the source in `test` blocks and use
   `std.testing.allocator`; default tests need no network, credentials,
   GPU, or model download.
2. Format with `make fmt` (Zig and Python); `make check` holds both
   formats and lints the Python.
3. Exercise the happy path with the freshly built `./zig-out/bin/nuclis`,
   never an installed copy. A change to the chat surface (`src/tui/`,
   `src/agent/root.zig`, and where they move) is exercised through the
   screenshot harness, `make shot ARGS='<steps>'`, and the record cites the
   captures
   ([docs/development.md § Looking at the agent without a person at the
   keyboard](docs/development.md#looking-at-the-agent-without-a-person-at-the-keyboard)).
   `make trace` (`MODE=capture` for a `.gputrace`) looks inside a GPU run.
4. Run the checks and gates
   ([docs/development.md § Gates](docs/development.md#gates)). Always:
   `make check` and `make build-linux`. When the unit touches Metal or a
   kernel: `make check-gpu`. When it touches platform code (I/O, threads,
   the CPU kernels' SIMD paths): `make test-linux`, which runs the Linux
   build's tests on a Linux machine through the untracked
   `scripts/local/test-linux.sh`. Before a unit's commit: `make verify`
   (the fast Metal tier; `NAME=` for one gate or pattern), or `make
   verify-auto` while it remains, which selects the families the change
   reaches and names any further tier. Run a named tier only when it
   applies: `verify-cpu` when a unit changes what the CPU reference computes
   (an existing CPU kernel's or decoder's arithmetic, a family's
   `*_runtime.zig` forward, a projector's CPU `Runtime`) or brings up a
   family or draft source; `verify-long` when it changes attention, the KV
   cache, or a windowed schedule. `make verify-all`, every tier strict,
   before a tag.
5. A change to the agent's system prompt, a tool description, or the
   loop's behaviour is measured on the task list before and after
   (`make agent-eval VARIANT=…`,
   [docs/development.md § The agent's task list](docs/development.md#the-agents-task-list));
   the pinned prompt is re-pinned only with the new table.
6. Update the command help the change touches, and run `make gen` when it
   changes the index or what `docs/facts.json` records; `docs/` otherwise
   waits for milestone 9 (§ The session protocol). Do not claim a build or
   test that did not run.
7. Report what changed, what was validated, and what remains.

## Local toolchain

- The project's Zig is `~/.local/opt/zig/stable`, managed by the user's
  fish function `zigup`. Read the standard library at `stable/lib/std/` and
  the language reference at `stable/doc/langref.html`, never from the web.
  `~/.local/bin/zig` follows `current`, which the user may point elsewhere:
  check `zig version` against `stable/zig version` before building and say
  so if they differ. Switching links is the user's call; `zigup install
  x.y.z` fetches another version without switching, for A/B builds.
- Zig 0.17 has no `**` array-repetition operator: repeat with `@splat`
  (`&@as([64]u8, @splat('m'))`); `++` still concatenates. Check any
  construct remembered from older Zig against the langref before writing it.
- The active developer directory is the Command Line Tools, which is what
  `zig build` uses for the Objective-C bridge. Do not switch it globally.
  Tools that ship only with Xcode are reached per process
  (`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun …`);
  `make trace` (and `make trace MODE=capture`) wraps them
  ([docs/development.md § GPU counters by capture](docs/development.md#gpu-counters-by-capture)).
  Keep traces under `.zig-cache/trace/`; never commit them.

## Versioning and releases

Annotated Git tags (`vX.Y.Z`) are the single source of truth for the version:
`build.zig` derives `nuclis --version` from `git describe` (`src/version_tag.zig`),
and the three packages' `build.zig.zon` `.version` is `"1.0.0"`, which no
build reads. Semantic Versioning; until `v1.0.0` is tagged, the 0.x
convention holds: the minor is the breaking axis. Tags never move. The Zig
toolchain is its own axis, and a Zig upgrade is its own unit
([docs/development.md § Versioning](docs/development.md#versioning)).

When the user says "release", an agent:

1. runs `make release-draft` and writes the highlights to
   `.zig-cache/highlights-vX.Y.Z.txt`, at the version it suggests unless
   the user names one;
2. runs `make check`, `make check-gpu`, `make build-linux`, and the release
   tiers the user wants (`make verify-all`, or single tiers; the tiers may
   be skipped when no engine code changed);
3. shows the user the highlights and stops.

`make release V=X.Y.Z` happens only on the user's word for that release.
Releases are local; there is no CI. It creates the annotated tag on `main`
from the highlights and pushes it, and is to build and package the release
binaries into `dist/` on this machine once the local packager lands
(milestone 10); until then it tags and pushes only.

## Repository hygiene

### Commits and pull requests

[Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/#specification):
`type(optional-scope): short description`, with `feat`, `fix`, `docs`,
`build`, `test`, `refactor`, `perf`, `ci`, or `chore`, and `!` or a
`BREAKING CHANGE:` footer for a breaking change. The body is the unit's
record; no attribution trailer (`Co-Authored-By:`, "Generated with"). Work
is named by what it does, never by an invented identifier.

The record has three sections, each a short paragraph or list:

- **What and why:** what changed, for whom, and why now; the documents it
  changed, or what milestone 9 must say.
- **Evidence:** the checks and gates run locally, with their result lines;
  measured numbers with their method; the screenshots cited for the chat
  surface.
- **Remaining:** what it leaves open, measured limits, follow-ups. "None"
  is an answer.

Commit each coherent, verified step while a unit is in progress; when it is
finished, fold the steps into the unit's one commit. Inspect the staged
diff and run the applicable checks before committing.

**Authorized without asking:** commits on `v1` and on a unit's worktree
branch. **Ask first, every time:** pushing any branch. **Never:** a push to
`main`, force-pushing a branch others may have fetched, rewriting `main`'s
history, or opening issues or pull requests on GitHub.

### Code comments

A comment earns its place by saying what the code cannot: an invariant, an
ownership rule, a non-obvious reason, a hazard.

- **Module doc (`//!`):** what the module is, where it sits, and the one or
  two facts needed to use or change it safely; about a dozen lines. Design
  history and format specifications belong in a document under `docs/`:
  summarize and link.
- **Declarations (`///`):** the contract in one or two sentences: what it
  does, what it owns, what it may return.
- **Inline (`//`):** the non-obvious why, never the what.
- **No history or plan narration** ("was X, now Y", "step 7", "phase 2"): a
  comment must stay true after the plan is gone.
- Prefer one to three lines. A paragraph almost always belongs in a
  document.

### User data and documents

`~/.nuclis` is the user's configuration and data root (`NUCLIS_HOME`, an
absolute path, overrides it): models under `models/`, settings and sessions
in tool-specific subdirectories. Do not commit build caches, binaries,
model weights, downloaded datasets, credentials, or session data. Use
small, attributable test fixtures.

`docs/` holds exactly one authoritative spec
([docs/spec.md](docs/spec.md)). Every document is listed in
[docs/README.md](docs/README.md) and lives in the folder its kind names.
Each document states its kind on its first line: a `reference` or `card`
says what is true now, a `guide` gives commands that work now, a `record`
is dated and never edited after; how something came to be goes to the
record, and the reference links it
([docs/README.md § Three kinds of document](docs/README.md#three-kinds-of-document)).
What the code knows (commands, flags, settings, the index, gates, limits,
encodings) is a generated block, rewritten by `make docs-gen`, never by
hand. `make docs-check` holds every link, the kinds' rules, and the
budgets; `make docs-check ARGS='--move old=new'` moves a document or a
section's anchor with its references.
