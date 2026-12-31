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
[docs/guide/adding-a-model.md](docs/guide/adding-a-model.md), whose first
section decides which of those it is. Workflow and toolchain conventions
live in [docs/guide/development.md](docs/guide/development.md), and the
gates in [docs/guide/verification.md](docs/guide/verification.md); every
other document is listed in [docs/README.md](docs/README.md), one folder
per subject (`guide/`, `models/`, `engine/`, `app/`).

## The session protocol

Work arrives as **units**, grouped into **milestones**, in the maintainer's
tracker (see § Tracker below; server URL lives in `git config forgejo.url`).
Tracked text never names the tracker's address.

| Where | Holds |
| --- | --- |
| the milestone | the goal, the gates that say it is done, and its branch |
| the unit's issue | the design, when the unit is done, and its gate commands; its comments hold the hand-off: what was delivered, what was measured, what remains |
| the unit's commit | the record, as its body: what changed and why, the evidence, what remains |

**A fresh session reads the milestone and the unit in progress first.**
Summarize where it stands, then continue that unit; do not replan.

**A unit's design is written for whoever implements it next**, which may
be another model: files, functions, numbers, and gate commands, not intent.
Refer to code and documents by name and heading, never by line number. A
unit whose design waits on facts reads them first and rewrites its design
at that level before any code.

**One unit is one commit** on its milestone's branch, however many tasks it
holds. Units that run side by side each have a worktree under `.worktrees/`,
on their own branch from the milestone's. Worktrees share the main
checkout's global Zig cache, speed-loop base, kernel baseline, and
downloads (`.zig-cache/` and `.reference/` there); `zig-out` and the rest of
`.zig-cache` are each worktree's own.

**One GPU run at a time**, across every worktree and session: a gate, a
benchmark, or a model run waits for the one before it. Two at once
invalidate each other's timings and can exhaust the 48 GB.

**Finishing a unit**: the checks pass, here and for Linux (`make
build-linux`); the unit is one commit with a Conventional Commit subject,
the record as its body, and no attribution trailer. A session that ends
early leaves a comment on the issue saying what was delivered and what
remains.

**Nothing lands silently.** A side fix found inside a unit, and work the
user asks for during a session, belong to that unit's commit and its
record.

**`make check` holds `docs/` to the code**: the generated blocks against
`docs/facts.json` and the manifests, and every link, kind, name, and budget
through `scripts/repo/docs-check.py`. A unit that changes what a document
states updates that document in the same commit. Where a document
contradicts the code, the code is right, and the document is fixed.

**External references are temporary.** A checkout read as the definition of
a format goes under `.zig-cache/ref/`; nothing is copied from it into the
tree.

**Session hygiene.** One session per unit. Compact only between units,
with a note of what to keep: the unit, the changed files, the gate
commands, and measured numbers not yet recorded. Never let
auto-compaction fire mid-measurement. Keep tool output out of the context
(pipe builds and benchmarks through `grep`/`tail`, read documents by
section) and write measurements down as soon as they are taken.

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

Use [docs/spec.md](docs/spec.md) to control scope. Distinguish accepted
decisions, proposed targets, and measured results.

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
  | `verify/` | the gate runner (`nuclis-verify`) | none |
  | `bench/` | the benchmark driver (`nuclis-bench`) and its records | none |
  | `fixtures/` | small, attributable test fixtures | — |
  | `scripts/` | the remaining tooling by purpose: `gate/`, `bench/`, `repo/`, `app/`, `fixtures/`, `lib/` | — |
  | `docs/` | the documents | — |

- The graph is strict and wired once, in the root `build.zig`: every module
  is created there and given exactly the imports in the table, so an import
  outside it fails to compile. `inference/` never depends on anything of
  ours; `huggingface/` is imported by `cli/` only; `agent/` never imports
  `term/` or `server/`; `server/` never imports `agent/` or `cli/`; only
  `cli/` imports everything. Above `inference/`, packages reach it through
  its public root, never a family's internals (`make check` refuses one).
- `cli/main.zig` is the executable's root. Build only from the repository's
  root, so its `.zig-cache` and `zig-out` are the only ones. Each package is
  its own test compilation unit in `zig build test` and `zig build check`.
- Root `build.zig` and `build.zig.zon` compose `inference/` and
  `huggingface/` through path dependencies (their own `build.zig` stays,
  read by `scripts/repo/docs-gen.py`). Do not add fictitious dependencies
  for unimplemented packages.
- Executable `main.zig` files only parse arguments and dispatch.
- Keep application utilities in the lowest application package that needs
  them until reuse justifies moving them to `inference/`.
- `site/` is the engine.nuclis.dev website: static files, no build. It is
  public and shows the last public release, on GitHub (v1.3.0): its links
  and its latest-release lookup stay there. A push to `origin` does not
  deploy it; `npx wrangler deploy` in `site/` does, on the user's word. A
  push to GitHub's `main` deploys it too, through Cloudflare's Workers
  Builds.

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
  ([docs/guide/verification.md](docs/guide/verification.md)).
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
   never an installed copy. A change to the chat surface (`cli/chat/`) is exercised through the
   screenshot harness, `make shot ARGS='<steps>'`, and the record cites the
   captures ([docs/guide/development.md](docs/guide/development.md)).
   `make trace` (`MODE=capture` for a `.gputrace`) looks inside a GPU run.
4. Run the checks and gates
   ([docs/guide/verification.md](docs/guide/verification.md)). Always:
   `make check` and `make build-linux`. When the unit touches Metal or a
   kernel: `make check-gpu`. When it touches platform code (I/O, threads,
   the CPU kernels' SIMD paths): `make test-linux`, which runs the Linux
   build's tests on a Linux machine through the untracked
   `scripts/local/test-linux.sh`. Before a unit's commit: `make verify`,
   the `fast` gates of the families the change reaches (`NAME=` for one
   gate or pattern). The `full` tier (the CPU executor, long context, whole
   perplexities) runs under `make verify-all`, every tier strict: when a
   unit changes what the CPU reference computes (an existing CPU kernel's
   or decoder's arithmetic, a family's CPU forward, a projector's CPU
   `Runtime`), brings up a family or draft source, or changes attention,
   the KV cache, or a windowed schedule; and before a tag.
5. A change to the agent's system prompt, a tool description, or the
   loop's behaviour is measured on the task list before and after
   (`make bench ARGS='run agent/eval'`,
   [docs/guide/benchmarking.md](docs/guide/benchmarking.md)); the pinned
   prompt is re-pinned only with the new table.
6. Update the command help and the documents the change touches, and run
   `make gen` when it changes the index, what `docs/facts.json` records, a
   manifest, or a benchmark record. Do not claim a build or test that did
   not run.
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
  ([docs/guide/development.md](docs/guide/development.md)).
  Keep traces under `.zig-cache/trace/`; never commit them.

## Versioning and releases

Annotated Git tags (`vX.Y.Z`) are the single source of truth for the version:
`build.zig` derives `nuclis --version` from `git describe`, and the
packages' `build.zig.zon` `.version` is `"1.0.0"`, which no build reads.
Semantic Versioning; tags never move. The Zig toolchain is its own axis, and
a Zig upgrade is its own unit
([docs/guide/development.md](docs/guide/development.md)).

There is no CI. Releases are built, packaged, and published on the Forgejo
repository from this machine, once `main` is pushed. The files of versions
up to v1.3.0 are on GitHub, where nothing is pushed any more.

When the user says "release", an agent:

1. runs `make release-draft` and writes the highlights to
   `.zig-cache/highlights-vX.Y.Z.txt`, at the version it suggests unless
   the user names one;
2. runs `make check`, `make check-gpu`, `make build-linux`, and the release
   gates the user wants (`make verify-all`, or `make verify NAME=…` for
   some; the gates may be skipped when no engine code changed);
3. shows the user the highlights and stops.

`make release V=X.Y.Z` (`scripts/repo/release.py tag`) happens only on the
user's word for that release, after `main` matches `origin/main`:

1. creates the annotated tag `vX.Y.Z` on `main` from
   `.zig-cache/highlights-vX.Y.Z.txt` and pushes the tag;
2. checks out `vX.Y.Z` in a clean detached worktree, builds macOS Apple
   Silicon Metal and Linux x86-64 CPU `ReleaseSafe` binaries, verifies both
   carry `nuclis X.Y.Z`, and packages rooted tarballs, the source archive,
   `SHA256SUMS`, and composed `notes.md` into gitignored `dist/`;
3. creates the release on the Forgejo repository and uploads the four assets
   (`nuclis-vX.Y.Z-aarch64-macos.tar.gz`, `nuclis-vX.Y.Z-x86_64-linux.tar.gz`,
   `nuclis-vX.Y.Z-src.tar.gz`, `SHA256SUMS`), then downloads each without a
   token and compares it.

If it stops after the tag is pushed, `python3 scripts/repo/release.py package
X.Y.Z --publish` finishes it: keep `dist/`, because a rebuilt archive has
other bytes. A published file is never replaced; a mistake is fixed in the
next version. `ARGS=--no-publish` pushes the tag and packages without
uploading. The repository's address is in `git config forgejo.url` and
`forgejo.repo`, never in a tracked file, and `forgejo-cli` makes the writes.

## Repository hygiene

### Commits and landing

[Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/#specification):
`type(optional-scope): short description`, with `feat`, `fix`, `docs`,
`build`, `test`, `refactor`, `perf`, `ci`, or `chore`, and `!` or a
`BREAKING CHANGE:` footer for a breaking change. The body is the unit's
record; no attribution trailer (`Co-Authored-By:`, "Generated with"). Work
is named by what it does, never by an invented identifier.

The record has three sections, each a short paragraph or list:

- **What and why:** what changed, for whom, and why now; the documents it
  changed.
- **Evidence:** the checks and gates run locally, with their result lines;
  measured numbers with their method; the screenshots cited for the chat
  surface.
- **Remaining:** what it leaves open, measured limits, follow-ups. "None"
  is an answer.

Commit each coherent, verified step while a unit is in progress; when it is
finished, fold the steps into the unit's one commit. Inspect the staged
diff and run the applicable checks before committing.

`origin` is the Forgejo repository. It takes no pull requests: work happens on
local branches, which are not pushed. To land a branch: rebase it onto
`origin/main`, pass its gates on the rebased tip, fast-forward `main` to it
(`git merge --ff-only`), push `main`, and delete the branch. `main` stays
linear, without merge commits.

**Authorized without asking:** committing verified changes, fast-forwarding
verified branches into `main`, and pushing `main` to `origin`. **Ask first,
every time:** a tag or a release. **Never:** a force push, rewriting `main`'s
history, or pushing to GitHub.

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
[docs/README.md](docs/README.md) and lives in the folder of its subject.
Each document states its kind on its first line: a `reference` says what
is true now, a `guide` gives commands that work now; how something came to
be goes to the unit's commit record, not a document
([docs/README.md § Two kinds of document](docs/README.md#two-kinds-of-document)).
What the code knows (commands, flags, settings, the index, gates,
workloads, limits, encodings) is a generated block, rewritten by `make
gen`, never by hand. `make check` holds every link, the kinds' rules, the
names, and the budgets (`scripts/repo/docs-check.py`);
`python3 scripts/repo/docs-check.py --move old=new` moves a document or a
section's anchor with its references.

## Tracker

Use the `tracker` skill and follow `~/.agents/skills/tracker/references/protocol.md`
(server address lives in `git config forgejo.url`, never committed). This
project's choices:

- **Hosting:** forgejo (`git config forgejo.repo` at `git config forgejo.url`);
  pull requests, Actions, and the wiki are off; no runners.
- **GitHub:** frozen at v1.3.0; push nothing there.
- **Proposals:** issues; decided design goes into the owning doc under `docs/`.
- **Owner:** the maintainer.
- **Extra labels:** `type/perf`.
- **`area/*`:** `models`, `metal`, `cpu`, `quant`, `tokenizer`, `vision`,
  `audio`, `agent`, `tui`, `cli`, `server`, `hub`, `gates`, `build`, `site`.
- **Version command for bug reports:** `nuclis --version`.
- **Milestones & units:** a milestone's branch is named in its Forgejo
  description. One commit per unit on the milestone branch (`Closes #N`, plus
  `status/done`); milestone lands by fast-forward into `main` and push to
  `origin` once checks pass. Before each unit's commit: `make check`, `make verify-auto` (+ tiers
  it names), `make build-linux`, then `scripts/local/test-linux.sh`.
- **Waiting upstream:** Zig, a model or drafter release, or Apple.

## Linux tests

`scripts/local/test-linux.sh` (excluded via `.git/info/exclude`, never
committed) packs the working tree and runs `zig build test -Dmetal=false` + CPU
build on the Linux dev VM via `artoo` (~90 s). Tracked text and issues never
name the lab: *"Linux unit tests pass on a Linux x86-64 VM (Zig <version>)"*.

## Specialists

Unified roles live in `~/.agents/skills/` (Jedi tiers in `~/.agents/tiers.json`,
subagent shims in `~/.gemini/config/agents/` and `~/.pi/agent/agents/`). Base
branch in every brief: the milestone branch from its Forgejo description.

| Role | Tier | When | Brief carries |
| --- | --- | --- | --- |
| `airlock` | `padawan` | After every unit, before commit, and at session start | Gate 1: `make check`, `make build-linux`, `scripts/local/test-linux.sh` (read-only, report failures only). Also `start`, `land`, `handoff`. |
| `airlock` | `padawan` | Before commit (separate call) | Gate 2: `make verify-auto` + tiers it names (`verify-cpu`, `verify-long`); budgets in `gates.json`. |
| `chronos` | `knight` | Change may affect speed, memory, or output quality; before claiming "faster" | `make speed-base` / `make speed` / `make workload` / `make bench*`; thresholds in `docs/benchmarks/README.md`, `workloads.json`, `gates.json`. Never run alongside another GPU/perf gate. |
| `atlas` | `knight` | Unsure of a Zig std/build API, or mapping a subsystem | Question, `zig version`, `zig env` (`std_dir` / `lib_dir` `doc/langref.html`). |
| `sentinel` | `master` | Before finishing a unit, before landing a branch, and after risky changes (shared code, allocators, GPU lifetimes, input parsing) | `git diff <base>`, `docs/spec.md`, `docs/architecture.md`, owning doc under `docs/`, `docs/development.md`, `AGENTS.md` Engineering rules, `make docs-check` drift. |
| `sherlock` | `master` | Stubborn crashes, GPU/Metal bugs, numerical mismatches, allocator/concurrency bugs | Exact repro/trace, failing tier/prompt, files involved, what was ruled out. |
| `cerebro` | `master`+ | Only when the user asks for a cross-agent second opinion (`agy` ↔ `pi`) | Review brief (`--brief -`, `-b <base>`). Never auto-invoked. |
| `yoda` | `grandmaster` | Hard design decision, bug resisting two attempts, or large refactor plan | Question, what failed, files, `AGENTS.md`, `docs/spec.md` sections. |

Not used: `shuri` (only UI is the Zig TUI and static `site/`).

Order around a commit: `make fmt` (+ `make lint-py` if Python changed) →
`airlock` Gate 1 + `sentinel` in parallel → `airlock` Gate 2 (`chronos` only
when GPU is idle) → Conventional Commit on milestone branch, no trailers.

Rules:
- Run specialist checks in an isolated subagent (`agy` `invoke_subagent` or `pi`
  `subagent` tool) at the role's tier; every brief names files, commands, base
  branch, and expected output.
- All roles here are read-only; verify reports before repeating. Never run
  GPU-sharing gates concurrently.
- Call `yoda` (default: `agy` Gemini Carbon) only on the hardest choices or
  after two failed attempts; pass its execution verdict on to the user.
