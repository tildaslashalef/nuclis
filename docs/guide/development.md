<!-- kind: guide -->
# Developing nuclis

How to build, test, look at, and release nuclis from a checkout. The
instructions for coding agents working in the tree are
[AGENTS.md](../../AGENTS.md); how correctness is shown is
[verification](verification.md); how speed is measured is
[benchmarking](benchmarking.md).

## Toolchain

- **Zig 0.17.1.** `build.zig.zon` names it as `minimum_zig_version`.
  Read the standard library and the language reference of the installed
  version (`lib/std/` and `doc/langref.html` beside the compiler), since
  APIs move between releases. A Zig upgrade is a change of its own.
- **macOS on Apple Silicon** with the Command Line Tools. They are what
  `zig build` uses for the Objective-C Metal bridge; Metal compiles the
  shaders at run time. Tools that ship only with Xcode (`xctrace`) are
  reached per process with `DEVELOPER_DIR`, which `make trace` sets; do
  not switch the active developer directory.
- **Python 3** for the scripts under `scripts/`, formatted and linted
  with `ruff`.
- **Rex**, the terminal, for `make shot`.

## Layout

One package per directory, each its own test compilation unit; the root
`build.zig` creates every module and gives it exactly the imports below,
so an import outside the graph fails to compile.

| Directory | Holds | Imports of ours |
| --- | --- | --- |
| `inference/` | the engine: runtime, quantization, tokenizer, sampling, the families, the CPU and Metal executors | none |
| `huggingface/` | Hub downloads over Xet | none |
| `term/` | the terminal toolkit and the command-output kit | none |
| `app/` | shared application state: settings, the catalogue, the registry, paths, the completer, web tools | `inference` |
| `agent/` | the headless agent: loop, tools, sessions | `app`, `inference` |
| `server/` | `nuclis serve` | `app`, `inference`, `term` |
| `cli/` | the executable: parsing, commands, the chat surface | everything above |
| `verify/` | `nuclis-verify`, the gate runner | none |
| `bench/` | `nuclis-bench`, the benchmark driver, and its records | none |
| `fixtures/` | small attributed fixtures and their provenance | — |
| `scripts/` | tooling by purpose: `gate/`, `bench/`, `repo/`, `app/`, `fixtures/`, `lib/` | — |

Above `inference/`, packages reach the engine through its public root,
never a family's internals; `make check` holds that. Inside the engine,
each family is one folder under `inference/src/families/`
([architecture](../architecture.md)).

## The make targets

`make help` lists these with one line each.

| Target | What it does |
| --- | --- |
| `make build` | the release build into `zig-out/` (`OPT=ReleaseSafe`; Metal on) |
| `make build-linux` | the CPU-only x86-64 Linux build into `.zig-cache/linux/` (glibc 2.35, x86-64-v3; `LINUX_OPT=` sets the mode) |
| `make install` | the build as `PREFIX/bin/nuclis` (`PREFIX=~/.local`) |
| `make fmt` | format the Zig sources and the Python scripts in place |
| `make watch` | compile errors on every save, about a quarter of a second after it |
| `make check` | formats, Python lint, input safety, kernel hashes, the package graph, unit tests, manifests, workloads, scripts, generated documents |
| `make check-gpu` | the Metal kernel checks and the tiny models on Metal |
| `make verify` | the gates the change selects (`NAME=` for gates by name or pattern) |
| `make verify-all` | every gate, strict |
| `make test-linux` | the Linux build's tests on a Linux machine |
| `make fuzz` | one fuzz test under the fuzzer (`TARGET=`, `SECONDS=`) |
| `make bench` | the benchmark driver (`ARGS='list'`, `run`, `ab`, `kernels`, `report`) |
| `make shot` | drive `nuclis agent` in a Rex terminal and capture its screen |
| `make trace` | a Metal System Trace of one run; `MODE=capture` for a `.gputrace` |
| `make gen` | rewrite `app/catalog.json`, `docs/facts.json`, and every generated block |
| `make release-draft` | what landed since the last tag and the suggested version |
| `make release` | tag `V=X.Y.Z`, build & package `dist/`, and publish on the Forgejo repository |
| `make clean` | remove `zig-out/` |
| `make distclean` | also remove `.zig-cache/`, the downloaded corpora included |

`MODEL`, `BACKEND`, and `PROMPT` choose what `make shot` and `make trace`
run; `ARGS` passes the rest through.

## The everyday loop

```sh
make watch                  # in one terminal, while editing
make fmt && make check      # before each commit
make check-gpu              # when Metal or a kernel changed
make verify                 # before a change to an engine family or the server lands
make build-linux            # always: the Linux build must keep compiling
```

Unit tests live beside the code in `test` blocks, use
`std.testing.allocator` (so every test is also a leak check), and need no
network, GPU, or model. `zig build test` runs every package's tests. A
new parser or loader brings tests of its error paths with it.

## Hostile input

Every parser of bytes nuclis does not control is a fuzz target: a test
named `fuzz <target>:` that runs on its seed corpus inside
`zig build test`, and under the fuzzer on request. The targets cover GGUF
and safetensors headers, the tokenizer, WAV and image (PPM) input, the
audio decoder, HTTP heads, WebSocket frames, multipart bodies, chat
templates and tool calls, saved sessions, diffs, terminal keys, and the
markdown renderer.

```sh
make fuzz                               # list the targets
make fuzz TARGET=gguf SECONDS=300       # one target for five minutes
```

A crash the fuzzer finds becomes a corpus entry and a typed error; bad
input never panics. `make check` also runs
`scripts/repo/input-safety-check.py`: in code that reads outside input,
every construct that can panic (`unreachable`, `@intCast`, an assert, `.?`)
carries a `// checked: <where>` comment naming the guard that keeps it
from firing.

## Linux

`make build-linux` cross-compiles from the Mac; it compiles only. On
Linux the executor is the CPU, the memory budget reads `sysinfo` (capped
by a cgroup's `memory.max`), and image and audio input are refused. For
another host, build for its glibc and CPU directly:

```sh
zig build -Dmetal=false -Doptimize=ReleaseSafe -Dtarget=x86_64-linux-gnu.2.43 -Dcpu=x86_64_v4
```

`make test-linux` runs the Linux build's tests on a Linux machine
through `test-linux.sh` in the main checkout's untracked `local`
directory under the scripts (`make help` names the path). The script is
untracked because it names your machine: write it to build with
`make build-linux`, copy the result over, and run the tests there. Run
it when a change touches platform code: I/O, threads, or the CPU
kernels' SIMD paths.

## Looking at the agent without a person at the keyboard

`make shot ARGS='<steps>'` (`scripts/app/tui-shot.py`) starts
`nuclis agent` in a Rex session named `nuclis-shot`, pinned to a fixed
size (`--size`, 160×45) and fixed colours, so captures do not depend on
the app's theme. The steps run in order:

| Step | What it does |
| --- | --- |
| `keys=<text>`, `enter`, `key=<key>` | type, press Enter, press a key in Rex's syntax (`ctrl+c`, `tab`, `escape`) |
| `paste=<text>` | a bracketed paste, as a dropped file's path arrives |
| `wait=<s>`, `until=<text>,<s>` | sleep, or wait for text on screen (and print how long it took) |
| `resize=<cols>x<rows>` | a window resize |
| `capture=<name>` | the screen as `.txt`, `.ansi`, `.tagged.txt` (each styled run as `[fg=#hex bg=#hex bold]…[/]`), and `.html` under `.zig-cache/tui/` |
| `burst=<name>,<s>,<hz>` | captures at a rate, keeping the frames that change, with their mean interval |
| `buffer=<name>` | the newest clipboard copy (OSC 52) |

```sh
make shot ARGS='until=ready,60 capture=idle keys="list the files" enter until=ready,120 capture=answer --stop'
```

This is the loop for every change to the chat surface: `make build`, one
`make shot` run that drives the feature, the `.txt` for the layout and the
`.tagged.txt` for the colours, then the fix and the same run again. A
crash lands in the capture as the panic and its trace. `--png` renders
each capture with headless Chrome; `--stop` ends the session, which
otherwise stays up to be watched from the Rex sidebar. Captures are
evidence for a commit's record, never fixtures.

## The agent's task list

A change to the agent's system prompt, a tool description, or the loop is
measured before and after on a fixed list of small tasks, run against a
generated playground: a tiny Python package that
`scripts/app/playground.py` writes under `.zig-cache/playground/` and
commits as its baseline. Each task is one `nuclis agent --print` turn
with a fixed seed, checked by its own predicate and scored on steps, tool
calls and errors, tokens, seconds, and counted habits.

```sh
make bench ARGS='run agent/eval'                         # the list, as the workload
python3 scripts/app/agent-eval.py --binary zig-out/bin/nuclis --variant base
python3 scripts/app/agent-eval.py --binary zig-out/bin/nuclis --variant cand1 --system-prompt p.txt
python3 scripts/app/agent-eval.py --compare base cand1
```

Results land under `.zig-cache/agent-eval/<variant>/`. Every task runs
once per seed (`--seeds 1,2`); two seeds cannot resolve a small
difference in seconds, so judge a change on the pass marks, the habit
counts, and the medians. `scripts/app/agent-tokens.py <variant>` shows
where a variant's prefill went, per tool. The commit's record cites the
table.

## GPU counters by capture

`make trace` records a Metal System Trace of one `nuclis bench` run under
`xctrace` (`RUN="<binary> <args>"` traces another command) into
`.zig-cache/trace/`. The M4 Pro's counter profile is not readable from
`xctrace`, so counters come from a capture replayed in Xcode:

```sh
make trace MODE=capture MODEL=gemma-4-e4b-qat    # one decode step into .zig-cache/trace/decode.gputrace
```

Open the `.gputrace` in Xcode, tick *Profile after replay*, replay, and
read *Performance*: ALU utilization and limiters, occupancy, caches per
dispatch. A capture holds every buffer the step reads, weights included,
so it is as large as the model: delete it when done, and never commit
one. Xcode profiles a command buffer in full only below a run-time
limit, so counters for one kernel come from capturing a kernel
micro-benchmark (`make bench ARGS='kernels matvec --capture <label>'`)
rather than a whole model.

`nuclis bench --kernel-stats` needs no model and no capture: it compiles
the kernels and prints each pipeline's threadgroup limits and static
threadgroup memory.

## Commits

Each change is one commit with a [Conventional
Commits](https://www.conventionalcommits.org/en/v1.0.0/#specification)
subject (`feat`, `fix`, `docs`, `build`, `test`, `refactor`, `perf`,
`ci`, `chore`; `!` for a breaking change) and its record as the body:

- **What and why:** what changed, for whom, and why now.
- **Evidence:** the checks and gates run, with their result lines;
  measured numbers with their method; the captures cited for the chat
  surface.
- **Remaining:** what it leaves open. "None" is an answer.

The history is where the reasons live; the documents say what is true
now ([the documentation](../README.md#two-kinds-of-document)). Before
committing: `make fmt`, `make check`, `make build-linux`, and the gates
the change selects.

## Versioning

Annotated Git tags (`vX.Y.Z`) are the only source of the version.
`build.zig` runs `git describe` at configure time (`cli/version_tag.zig`):
a clean checkout of a tag reports that version; commits after it, or a
dirty tree, report a prerelease of the next version
(`1.1.0-dev.5+48e8e1e.dirty`); outside Git, `-Dversion=X.Y.Z` sets it.
The `build.zig.zon` files say `1.0.0`, which no build reads.

Versions follow Semantic Versioning from 1.0.0: a breaking change bumps
the major, a feature the minor, a fix the patch. A tag never moves; a
mistake is fixed by the next number. The Zig toolchain is its own axis:
`minimum_zig_version` pins source compatibility, and benchmark records
name the exact compiler.

## Releases

Releases are built, packaged, and published from this machine, from `main`
(there is no CI):

| Step | Command | What it does |
| --- | --- | --- |
| Gather | `make release-draft` | the commits since the last tag with the first paragraph of each record, the suggested version, and where the highlights go |
| Write | by hand | two to four sentences in `.zig-cache/highlights-vX.Y.Z.txt` for someone who uses nuclis: what changed for them, measured numbers only |
| Check | `make check`, `make check-gpu`, `make build-linux`, `make verify-all` | the release's checks; the gates may be skipped when no engine code changed |
| Release | `make release V=X.Y.Z` | creates and pushes the annotated tag on a clean `main` matching `origin/main`, builds macOS Metal and Linux x86-64 `ReleaseSafe` binaries in a clean tag worktree, packages tarballs + source archive + `SHA256SUMS` + `notes.md` into `dist/`, publishes them on the Forgejo repository, and compares what a download gives (`ARGS=--no-publish` skips the upload) |
| Finish | `python3 scripts/repo/release.py package X.Y.Z --publish` | after a release that stopped halfway: uses `dist/` again while it holds this tag's files, compares what is already uploaded, and adds what is missing |

Each step refuses before changing anything when its conditions fail: a
dirty tree, a version not above the last, a tag that exists, no
highlights, a version-string mismatch in either binary, an `origin` that is
not the repository the clone's git config names (`forgejo.url`,
`forgejo.repo`), one that cannot be read without signing in, or a published
file that differs from `dist/` (`scripts/repo/release.py`). `forgejo-cli`
holds the token. The files of versions up to v1.1.0 are on GitHub.

## Third-party material

nuclis implements each format from its specification and each model from
its mathematical contract. Another implementation is read only as the
definition of a format that has no other, from a checkout under
`.zig-cache/ref/`, and nothing is copied from it. Third-party material
that must be in the tree is listed in
[THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).
