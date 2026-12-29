<!-- kind: reference -->
# The executable: `cli/`

`cli/` is the `nuclis` executable: argument parsing, one file per command,
`nuclis model`, shell completion, the help pages, and the interactive chat
screen of `nuclis agent`. It is the only package that imports everything
else (`inference`, `huggingface`, `term`, `app`, `agent`, `server`,
`fixtures`), and it holds no model semantics of its own: each command
resolves a model and its settings through `app`, runs it through
`inference`, and renders the result through the `term` output kit. The
commands, flags, and their help are the stable surface of 1.0
([spec.md](../spec.md)); the package's Zig API is not.

Where it sits: [architecture.md](../architecture.md) draws the package
graph. The headless agent loop it drives is [agent.md](agent.md), the
terminal toolkit it draws with is [terminal.md](terminal.md), and
`nuclis serve` is [server.md](server.md). The command table and every
synopsis are generated into [spec.md](../spec.md); this page does not
repeat them.

## Code map

### Entry, parsing, dispatch

| File | Key symbols | Role |
| --- | --- | --- |
| `cli/main.zig` | `main`, `panic`, `std_options`, `reportError` | The process root: parses, runs, flushes stdout on every exit, turns a failure into one `nuclis: <message>` line and an exit code. |
| `cli/cli.zig` | `Options`, `parse`, `parseArgs`, `run` | The command line as one `Options` value, and the dispatch that loads the root and the configuration and calls the command. |
| `cli/help.zig` | `Topic`, `write` | `nuclis --help`, `nuclis help <command>`, and one self-contained page per command. |
| `cli/completion.zig` | `commands`, `resolve`, `candidates`, `run`, `script`, `Shell` | `nuclis completion fish\|bash\|zsh` and the hidden `nuclis __complete <words…>` the shims call on every Tab. |
| `cli/version_tag.zig` | `fromDescribe`, `unknown` | `nuclis --version` from `git describe --match 'v[0-9]*' --long`, run by `build.zig` at configure time. |

`main.zig` only parses and dispatches. `cli.run` handles the commands that
need no root first (`__complete`, `__index`, `completion`, `help`,
`--version`, `bench --kernel-stats`), then resolves the root
(`app.paths.root`, from `NUCLIS_HOME` or `HOME`) and the configuration
file beneath it. `model` and `cache` read only what they need from the
file; `decide`, `embed`, `transcribe`, `speak`, `voice`, and `serve` take
their own words and parse them in their own module (or, for `serve`, in
`server.parseArgs`); the text-generation commands go through
`config.resolve` and a model path from `app.paths.modelPath`.

### Commands

| File | Command | What the module owns |
| --- | --- | --- |
| `cli/generate.zig` | `generate` | Bounded generation: prompt construction, the profile's stream decoder (`Split` keeps reasoning apart from the answer), output files. |
| `cli/bench.zig` | `bench` | Repeated prefill and decode on one loaded engine; every sample reported, means over the non-warmup samples; `kernelStats` compiles the kernels only. |
| `cli/eval.zig` | `eval` | Teacher-forced perplexity over a text file in `ctx`-token windows, with `--reference` and `--write-reference`. |
| `cli/tokenize.zig` | `tokenize` | The prompt exactly as `generate` and `bench` feed it, from the GGUF header alone, with each token's byte offset. |
| `cli/inspect.zig`, `cli/inspect_extras.zig` | `inspect` | One snapshot of a model file's header for text and JSON; `--layout`, `--context`, `--against` render `app.layout`, `app.memory`, `app.inventory`. |
| `cli/validate.zig` | `validate` | Structural validation of a file against its adapter. |
| `cli/decide.zig` | `decide` | Typed questions about states through a Laya checkpoint (`inference.decide`); three input tiers, one request. |
| `cli/embed.zig` | `embed` | Text, image, and audio inputs into unit vectors (`inference.embed`), with cosines between several. |
| `cli/speak.zig` | `speak` | Text into 24 kHz mono 16-bit WAV through Qwen3-TTS (`inference.speech.Voice`), `--stream` chunk by chunk. |
| `cli/transcribe.zig` | `transcribe` | Speech to text with Nemotron ASR (`inference.transcription.stream`) or Cohere Transcribe (`runCohere`); transcript, JSON, or subtitles. |
| `cli/config_cli.zig` | `config show` | The effective configuration with each value's source, as rows or JSON. `config set` is in `cli.zig` over `app.config.set`. |
| `cli/cache_cli.zig` | `cache ls`, `cache clear` | The token cache's saved states (`app.completer.cache`) from one `Listing`. |
| `cli/voice_cli.zig` | `voice` | The saved-voice store (`app.audio.voices`). |

`agent` runs through `cli/chat/` (below), `agent --print` through the
headless `agent.print`, and `agent ls`, `rm`, `export` through the agent
package's session store. `serve` calls `server.serve` with the loaded
configuration, the models registry, and the version string.

### `nuclis model`

| File | Key symbols | Role |
| --- | --- | --- |
| `cli/model/root.zig` | `PullOptions`, `isRegistryName`, `fromRegistry`, `resolveRole` | The module's one public face, re-exporting each subcommand, plus what they share. |
| `cli/model/pull.zig` | `pull`, `selectFiles`, `groupByOrigin`, `catalogueSelection`, `pullCatalogue`, `pullFullCatalogue` | Resolve a catalogue name, registry entry, or `owner/repo` to files and a commit; download or verify each through `huggingface`; write sidecars; `--register` writes a registry entry. |
| `cli/model/ls.zig` | `ls`, `rm`, `runnableModels` | What the models directory holds (`app.registry`), and removal that keeps any file another present entry uses. |
| `cli/model/adopt.zig` | `adopt`, `fileDigest` | A hand-placed file (or a shard set from shard 1) hashed, matched against the index by size and SHA-256, and given its sidecar. |
| `cli/model/inspect.zig` | `inspect`, `pullJudged`, `isHubReference`, `Verdict` | Judge a Hub file from its directory alone, by ranged reads, before any download; `--pull` fetches exactly what was judged. |

Files land at `<root>/models/<owner>/<repo>/<file>`, mirroring the Hub, and
each verified file has a `<file>.nuclis.json` sidecar (repository, commit,
SHA-256, size, role, time, writing version), written only after the
`huggingface` package's atomic publication or full-hash verification.

**`pull --catalogue`** takes every default entry (`--extra` adds the extras
not archived), prints the plan (`renderCataloguePlan`), and pulls each.
**`pull --full-catalogue`** opens `term.checklist`: every entry not
archived, grouped by kind in `app.catalogue_pick.kind_order`, each kind's
default ticked (`catalogue_pick.defaultTicked`), each row showing its size
and whether it is here, partly here, or to fetch, and a footer totalling
the ticked bytes against the free space. Both paths meet in `pullEntries`,
which runs `checkFetchSpace` before the first byte: the bytes still
missing (all of them with `--force`) against
`catalogue_pick.freeSpaceBytes` (`statvfs(3)` on macOS and Linux), and
refuses with `InsufficientSpace`; an unknown free space lets the pull go
ahead. An entry that fails is reported and the rest continue
(`CatalogueIncomplete` at the end); an interrupt stops them all.

### The chat screen: `cli/chat/`

| File | Key symbols | Role |
| --- | --- | --- |
| `cli/chat/root.zig` | `run`, `Switching`, `resume_mod`, `print_mode` | The composition layer of `nuclis agent`: owns the engine, the conversation, the session log, and drives the `agent` loop and the surface. |
| `cli/chat/tui.zig` | re-exports | The surface's public face: `term`'s modules plus `transcript`, `status`, and the agent's `event` and `diff`. |
| `cli/chat/transcript.zig` | `Transcript`, `Block`, `Row` | Events in, rows out; a closed block is written to scrollback exactly once (`takeClosed`, `liveRows`, `replayRows`). |
| `cli/chat/status.zig` | `Status`, `Paint`, `causePhrase` | The status bar as a value with a pure `paint`; only measurements and settings, an unmeasured rate prints `—`. |
| `cli/chat/commands.zig` | `table`, `parse`, `help`, `retired`, `completePaths` | Slash commands (`/model`, `/skill`, `/resume`, `/compact`, `/steps`, `/jobs`, `/clear`, `/help`), the `!` and `!!` shell forms (`isShell`), and `@path` completion. |
| `cli/chat/resume_replay.zig` | `ls`, `render`, `replay` | `nuclis agent ls` as a table, and a stored conversation replayed into the transcript. |

The screen owns no full-screen grid: startup clears the visible screen
(scrollback kept), prints a banner, and anchors a small live region at the
bottom; finished turns are written once above it. Keys are listed by
`commands.help` (the `/help` page): Enter steers a running turn,
Alt-Enter queues, Esc cancels, Ctrl-T cycles effort, Ctrl-W the context
window, Ctrl-S speculative decoding, Ctrl-O the tool rows' view. The
input box's frame takes the effort's colour, or purple while the input is a
`!` command. A `!` command runs through `bash.runTyped`: a server it
starts, or a `&` job it leaves holding the output, keeps running as a job
(`bash.Jobs`, at most 8) whose output the driver drains on every poll;
the result names its address (`*:8000` reads `http://localhost:8000`),
`/jobs` lists and stops the jobs, and quitting stops them.

## Contracts, ownership, and invariants

- **One result, two forms.** Every command builds one value and renders it
  as text or, with `--json`, as JSON from the same value. Text is styled
  only on a terminal (`kit.Ui.detect`); `--json` is never styled.
- **stdout is the result, stderr the rest.** Progress (`kit.Step`), pull
  progress, warnings, and the preview notice go to stderr; stdout is a
  streaming writer (an `>>`-opened file is appended, never overwritten) and
  is flushed on every exit, so a report printed before a typed failure is
  kept.
- **Errors are lines, not traces.** An expected failure prints
  `nuclis: <message>`, the message from the command's `Diagnostic` or
  else `app.errors.describe`; a usage error adds its hint and exits 2, a
  cancel exits 130, anything else 1 (`app.errors.exitCode`). A panic first
  restores a leased terminal and writes the request log's last line
  under `serve`.
- **Model kinds route by command.** A text-generation command given a
  decision, embedding, speech, or transcription model fails with a
  diagnostic naming the command that runs it (`catalog.kindOf`).
- **A broken `nuclis.json` never blocks a download.** `model pull`,
  `adopt`, and `inspect` read no configuration; `model ls` lists without
  registry names when the file fails to load; a pull by registry name and
  `model rm` are the only model actions that need it.
- **Configuration layers.** The command line's layer is `config.Flags`,
  only what was stated, so `config.resolve` puts it above the file and the
  model entry ([configuration.md](../guide/configuration.md)). A resumed
  agent session continues with its own model, context, effort, and
  drafting unless a flag names one (`adoptSession`).
- **The picker needs a person.** `pull --full-catalogue` refuses with
  `PickerRequiresTerminal` unless stdin and stdout are terminals, and
  conflicts with `--json` and every per-file flag; a cancel or an empty
  choice fetches nothing and is not an error.
- **The surface knows no engine.** `cli/chat/tui.zig` and everything it
  re-exports import nothing from `inference`; `cli/chat/root.zig` alone
  joins them. Multi-turn chat prefills only the unseen suffix when the
  render extends it, and replays otherwise; recurrent state is never
  rewound by hand.
- **Ownership.** `cli.run` takes the process allocator and `Io`
  explicitly; each `model` subcommand allocates into one arena freed on
  return; `inspect`'s snapshot borrows the parsed `Document`, so it renders
  before the directory is freed.
- **The version is derived.** `cli.version` comes from `build_options`,
  set from the Git tags; no version string is written in the tree.

## How it is verified

- **Unit tests** beside the source, run by `zig build test` with the
  executable's root module (part of `make check`). They need
  no model, GPU, or network:
  - `cli/cli.zig`: parsing per command, conflicting flags, and `config`,
    `model ls`, and `agent export` run against a temporary `NUCLIS_HOME`.
  - `cli/main.zig`: the error line and a usage error's hint.
  - `cli/help.zig`: every page self-contained, with the standard sections,
    within 80 columns, colour only on a terminal.
  - `cli/completion.zig`: every flag in the completion table is one the
    parser takes and appears on its help page, and every flag the parser
    spells is in the table.
  - `cli/version_tag.zig`: `fromDescribe` and the SemVer ordering of dev
    builds.
  - `cli/model/pull.zig` and `app/catalogue_pick.zig`: catalogue
    selection, the picker's grouping and default ticks, the terminal
    requirement, and a pull larger than the free space refused before the
    first byte.
  - `cli/chat/`: transcript blocks written once, the status bar's layout at
    every width, slash-command parsing, and replay of a stored session.
- **The chat screen** is exercised through the screenshot harness,
  `make shot ARGS='<steps>'` (`scripts/app/tui-shot.py`), which drives
  `nuclis agent` in a Rex terminal and captures its screen; its own
  self-test runs in `make check`.
- **Package boundaries**: `make check` holds that `cli/` names no
  family, audio, or vision internals of `inference`.
- **Linux**: `make build-linux` builds the executable for Linux x86-64
  (CPU only).
- **Generated documentation**: the command table, synopses, and limits in
  [spec.md](../spec.md) are rewritten from the built binary's help by
  `make gen` and held by `make check`.

## Key decisions

- **One executable, one command table.** Help, completion, and the parser
  are held to each other by tests rather than generated from one schema.
- **Completion asks the binary.** The shell shims call `nuclis __complete`,
  so a new flag or a newly pulled model completes without regenerating a
  script; a failure completes nothing.
- **Per-kind commands parse their own words.** `decide`, `embed`,
  `transcribe`, `speak`, `voice`, and `serve` own their flags, keeping
  `cli.zig` to dispatch.
- **Free space is checked up front.** A multi-entry pull either fits or
  stops before the first byte, rather than failing mid-download.
- **The chat surface is a module of the executable, not a package.** Its
  engine-free half is `term/`; what joins it to a model stays in
  `cli/chat/root.zig`.
- **Catalogue models run by name.** A catalogue pull registers nothing;
  `--register` is for an `owner/repo` pull outside the catalogue
  ([catalogue.md](../models/catalogue.md)).
