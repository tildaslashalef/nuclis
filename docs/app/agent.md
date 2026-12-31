<!-- kind: reference -->
# The agent

`agent/` is the headless agent behind `nuclis agent`: the loop that turns a
user message into model steps and tool calls, the tools themselves, the
session file, resume, compaction, and the system prompt. It is a bounded
playground loop for small coding tasks, not a platform
([spec.md](../spec.md)).

## Where it sits

The package imports `app` and `inference` only, wired once in the root
`build.zig` (`agent_mod`); it never imports `term` or `server`, and nothing
but `cli/` imports it ([architecture.md](../architecture.md)). It has no
terminal: it emits typed events, and a front end renders them. Two front
ends drive it:

| Driver | Where | What it does with the events |
| --- | --- | --- |
| The chat surface | `cli/chat/` ([cli.md](cli.md)) | paints the transcript, the live row, and the status bar with `term` ([terminal.md](terminal.md)) |
| Print mode | `agent/print.zig` | writes the answer text, or every event as one JSON line (`--json`), to a pipe |

The model side is `app`'s `Completer` (`app/completer.zig`), which renders
through the prompt profile and `inference.engine` and owns the token cache
(`app/completer/cache.zig`). The web tools' client and their shared
definitions are `app/web/` (`client.zig`, `tools.zig`), because
`nuclis serve` runs the same tools ([server.md](server.md)).

## Code map

| File | Holds | Key symbols |
| --- | --- | --- |
| `agent/root.zig` | the package root; names every file so its tests run | — |
| `agent/loop.zig` | the loop: steps, budgets, tool execution, compaction, hand-off | `Agent` (`init`, `turn`, `proceed`, `steer`, `restore`, `adoptSystem`, `handoff`, `abortTurn`), `Events`, `Record`, `Step`, `Result`, `Stop`, `resultBudget`, `low_water_percent`, `max_replay_tokens`, `max_turns` |
| `agent/event.zig` | the typed event union every consumer reads | `Event` (`writeJson`), `StopReason`, `TurnStats`, `Replay`, `Phase` |
| `agent/diff.zig` | a pure line diff: structured rows and unified text from one edit script | `compute`, `Diff`, `Row`, `cloneRows`, `context_lines`, `unified_context_lines` |
| `agent/tools/root.zig` | the registry, the workspace, argument checks | `Tool`, `Result`, `Workspace` (`resolve`, `resolveTarget`, `replaceFile`, `webTier`, `hasSkills`, `offeredTools`), `Tick`, `Web`, `Offered`, `offered`, `findOffered`, `checkArguments` |
| `agent/tools/*.zig` | one file per tool: `read_file`, `glob`, `grep`, `write_file`, `edit_file`, `bash`, `load_skill`, `web_search`, `web_fetch`, `web_context`; `sandbox.zig` is the OS Safe Auto sandbox (Seatbelt / Landlock); `ignore.zig` is the `.gitignore` subset the walks honour | each exports `tool` |
| `agent/session.zig` | the append-only JSONL session file and its markdown export | `Session`, `create`, `Header`, `Entry`, `load`, `parseText`, `exportMarkdown`, `format_version`, `filePath` |
| `agent/record.zig` | one mapping from a loop `Record` to a session `Entry`, shared by both drivers | `entry`, `Scratch` |
| `agent/resume.zig` | listing, finding, and deleting sessions; rebuilding the message list | `list`, `find`, `match`, `delete`, `conversation`, `lastBoundary`, `lastConfig`, `latest`, `pick` |
| `agent/handoff.zig` | the pure pieces of the hand-off message | `Ledger`, `write`, `argumentStub`, `instruction`, `header` |
| `agent/skills.zig` | progressive-disclosure skill discovery, frontmatter parser, sandboxed loader | `discover`, `Catalog`, `Skill`, `parseFrontmatter`, `loadBody`, `loadFile`, `wrapForUser`, `max_skills`, `max_index_bytes`, `max_skill_bytes` |
| `agent/system_prompt.zig` | the system prompt, built from sections | `build`, `Options`, `guideline`, `load` (instructions file), `max_instructions_bytes`, `default_files` |
| `agent/print.zig` | `nuclis agent --print`: one turn, no terminal | `run`, `Options` |
| `agent/history.zig` | prompt history on disk (`<root>/agent/history.jsonl`) | `load`, `append`, `max_read`, `max_persisted` |
| `agent/ahead.zig` | an attachment encoded on a background task while the user types | `Ahead` (`settle`, `pump`) |
| `agent/clip.zig` | a dropped audio file's length checked from its header | — |
| `agent/peek.zig` | a look inside a tool call still being written, for the live row | — |
| `agent/text.zig` | thousands grouping, control-byte stripping, one-row cuts | `safe`, `fit` |

## The loop

A turn is a sequence of steps; a step is one completion followed by the
sequential execution of every call the response holds:

```text
user message ──▶ render + complete ──▶ decoded calls
                       ▲                    │
                       └── tool results ◀───┘  (until no calls, budget, or cancel)
```

`Agent` owns the application's side of the conversation: the system block,
the message history, the step budget, and the host correlation ids that
match a result to its call. It owns **no model syntax**: the profile in
`inference` renders the tool definitions and the native history and decodes
generated calls into typed `ToolCall`s ([profiles.md](../engine/profiles.md)).
Each decoded call becomes a host id, an assistant message carrying the
`tool_calls`, and one `.tool` result message per call.

Two seams make the loop testable without a model or a terminal:

- **`Model`** (`app/completer.zig`) is the completion side. `Completer`
  implements it over `inference.engine`, prefilling only the suffix the
  session has not consumed; a test supplies a stub answering from a script.
- **`Events`** is the presentation side: `send` takes an `event.Event` for
  display, `record` takes a `loop.Record` for the session file. They are
  separate because an entry is not an event: one turn emits hundreds of
  `answer_delta` events and records one `assistant` entry.

A turn ends with `Stop.done` (a response with no calls), `Stop.budget` (the
step budget is spent; the chat surface offers `proceed`), or
`Stop.cancelled`. Further stops guard against loops the model cannot leave:
two consecutive steps of only dropped calls, or two whose every call
repeats an earlier failing call, end the turn. `steer` queues up to
`max_steering` user messages delivered at the next step boundary.

**Cancellation.** A cancelled step is display-only: it is not appended to
the history and records no calls, because a call without its result would
make the session unloadable. A cancel between the calls of one step answers
the remaining unexecuted calls with a typed `[not run: the user cancelled the turn]`
result, so every call keeps a result.

## Tools and host limits

Six tools are always offered (`tools.all`): `read_file`, `glob`, `grep`,
`write_file`, `edit_file`, `bash`. `load_skill` is offered when at least
one model-visible skill is discovered (`agent/skills.zig`). The web tools
are offered by tier (`tools.Web`): `off`, `search` (adds `web_search`,
`web_fetch`), or `context` (adds `web_context` when the service's
`/v1/health` probe lists `/v1/context`). Optional tools are fixed for a
session, so the primed prompt prefix stays valid; `Agent.init` derives both
the prompt and the definitions from `Workspace.offeredTools()`, so they
cannot disagree.

The contract every tool keeps:

- A tool validates its own arguments (`checkArguments` against the schema
  first) and returns a `tools.Result`. Expected failures, a missing file, a
  bad argument, a workspace escape, are results with `is_error`, which the
  model reads; only allocation failure is a Zig error.
- **The workspace is the process's working directory**, canonicalized once.
  `Workspace.resolve` canonicalizes every path, following symlinks, and
  refuses anything outside the root or the system temp directories
  (`scratchRoots`). `resolveTarget` does the same for a target that may not
  exist yet; writes go through `replaceFile`, a temp-file replacement.
  `load_skill` reads only inside each discovered skill's own canonical
  directory (`agent/skills.zig`), keeping the file tools' workspace jail
  untouched.
- **Every limit is a host constant**, never model-supplied, and exceeding
  one is a result with `truncated` set, never an abort. A result is also
  cut to `resultBudget` tokens, a sixth of the prompt ceiling and at least
  `min_result_budget`, and the cut is marked.
- Results are shaped for the model's reading, since each is prefill the
  next step pays for: a page rather than a file, an outline before a body,
  matches grouped under their path, a diff with one line of context, a long
  command output's head and tail (`bash.head_lines`, `bash.tail_lines`),
  and a pointer instead of a range the turn already read unchanged.

`bash` is the one tool that creates a process. The command runs through
`/bin/sh -c` with stderr folded into stdout (`exec 2>&1`), bounded at 1 MiB
of output and `agent.bash_timeout` seconds (default 300 s, host ceiling
900 s; the model may pass an optional shorter `timeout`, clamped to
`[1, agent.bash_timeout]`), as the leader of its own process group. Cancel,
timeout, overflow, and clean exit of a model-invoked command all end any
process left in the group (`SIGTERM`, polling up to the grace window, then
`SIGKILL`) before reaping the shell, so processes remaining in the
command's process group (including background jobs with redirected stdio)
cannot outlive the call while normal exits incur zero idle delay. A quiet command
listening on TCP is stopped as a foreground server only when no sibling
foreground process (such as a polling loop or test runner) is active beside
the listener. Model-invoked `bash` runs under **Safe Auto**
(`agent.sandbox`: `auto` default, `off` opt-out; `agent/tools/sandbox.zig`):
on macOS, Seatbelt (`sandbox-exec`, falling back when nested) allows
read/write/delete in workspace, `/tmp`, `$TMPDIR`, and package/build caches
(never `$PATH` prefixes), keeps `~/Downloads`–`~/Music`, sibling repos
under `dirname(workspace)` (except under `/`, `$HOME`, or temp roots),
dotfiles, and `~/Library` read-only, hides credentials (`~/.ssh`,
`~/.gnupg`, `~/.aws`, `~/.config/{forgejo,gh,gcloud}`, `~/Library/Keychains`,
`~/.npmrc`, `~/.pypirc`, `~/.netrc`, `~/.git-credentials`,
`~/.docker/config.json`, `~/.kube/config`), and blocks out-of-workspace
deletes and hard links while allowing new `$HOME` app dirs; on Linux,
Landlock syscalls keep everything outside workspace, temp, and caches
read-only (failing closed on errors, degrading on older kernels). A static
guard (`destructiveRefusal`) blocks out-of-workspace `rm`/`rmdir`,
`sudo`/`doas`, `dd of=/dev/...`, `mkfs*`, destructive `diskutil`, and
out-of-workspace recursive `chmod`/`chown`; kernel denials and nested Seatbelt/Keychain failures append a note.
User `!` commands (`runTyped`) run unsandboxed. On disposable VMs, `nuclis
agent --yolo` confirms `yolo` on a TTY and lifts the OS sandbox, static and
git discard guards, `Workspace` file jail, and env filter while keeping host
bounds and `fixed_env`. The child sees only `PATH`, `HOME`, `LANG`, `TERM`,
`TMPDIR`, and `CHROME_PATH` from the parent (or the full parent environment in `--yolo` mode)
plus fixed values (`fixed_env`) that silence git's editor, pager, and
prompts and ssh's questions. A git command that would discard uncommitted
work (`discardsWork`) is refused as a result. While it runs, `bash` calls
the workspace's `Tick` once per poll so the chat surface can read Ctrl-C (a
key, not a signal, in raw mode) and repaint; print mode installs none.

`grep` (literal, native) and `glob` honour `.gitignore` (`tools/ignore.zig`),
skip generated trees (`node_modules`, `target`, …) unless named, and follow
no symlinks; a regex is one `bash` call away. `edit_file`
validates up to `max_edits` hunks in one pass (all or none), reporting all
failing edits with approximate near-miss hints down to 0.45 similarity;
`write_file` replace keeps its diff for the transcript (`echo = false`)
and returns a compact `+A −R` summary plus trailing seam. Limits are in
[spec.md](../spec.md).

The web tools call a search service on another host, named by `web.url`
and enabled by `agent.web` ([configuration.md](../guide/configuration.md)).
`app/web/client.zig` bounds each request by a deadline and waits in beats
the driver can cancel; a `Service` answers at most `max_billed_calls`
uncached calls per turn. Queries and URLs leave the machine; the system
prompt tells the model never to put workspace code or secrets in them.

## Sessions and resume

A conversation is one append-only JSONL file,
`<root>/agent/sessions/<cwd-slug>/<stamp>_<id>.jsonl` (`session.filePath`),
written lazily: a session that records nothing writes no file. Its rules:

- One `write` per entry; a truncated last line is dropped on load, any
  other unparseable line is a typed error naming it.
- `format_version` (2) is the migration key; a newer file is refused with
  `UnsupportedSessionVersion`, and nothing rewrites a file it did not
  create. Adding a key to an entry kind is compatible; a new kind bumps it.
- Entries (`session.Entry`) store what the model saw and produced: `user`
  (attachments by path and digest, never pixels), `assistant` (reasoning,
  answer, native `tool_calls` with host ids, stats, and the token-cache
  `boundary` on a turn's last step), `tool_result`, the configuration
  changes `effort`, `context`, `drafting`, `model`, and the cuts
  `compaction`, `cut`, `handoff`, `system`. `nuclis agent export` derives
  markdown from the same entries; there is no second transcript format.

**A resume is a replay, never a state restore.** An engine session holds
attention rows and, for a hybrid model, recurrent state that truncating a
cache cannot rewind ([session.md](../engine/session.md)); none of it
survives a process. `resume.conversation` rebuilds the `Profile.Message`
list from the entries, applying each recorded cut where it was written, so
the resumed conversation is the one the model last saw. `Agent.restore`
appends it to a fresh loop and continues the correlation ids past the
highest restored one; `Agent.adoptSystem` renders under the session's own
system block when only its date or skills index differ (reloading when project instructions change). The next turn
prefills the replay, unless the token cache restores a state at the file's
last `boundary` (`resume.lastBoundary`, `Completer.resumeFrom`).

## Compaction and the hand-off

When a render does not fit the window (`completer.Overflow`), `compact`
cuts to `low_water_percent` (50) of the prompt ceiling so following steps do
not re-compact at once. When `target` and the post-cut estimate both exceed
`max_replay_tokens` (32,768), `compact` hands off directly instead of
mutating Turn 1 and triggering a full KV re-prefill; otherwise it runs:

1. drop the reasoning of steps before the last `keep_steps` (`reasoning_dropped`);
2. shorten earlier `write_file` and `edit_file` arguments to their path and
   a stub (`handoff.argumentStub`, `arguments_stubbed`);
3. replace the conversation with a **hand-off** (`Agent.handoff`): one user
   message holding a ledger the host built from what it observed (every
   request, the files written, the last failing command), a summary the
   model writes in one tool-less step over a condensed render, and the
   request in progress;
4. only when the hand-off cannot run: drop earlier turns, oldest first
   (`context_full`), then stub the turn's own older results
   (`results_elided`), keeping the freshest two.

A turn that starts above 85% of the ceiling compacts before its first step.
`/compact` runs the hand-off on demand. Every cut is a `compaction` or
`handoff` record, which `resume.conversation` replays.

## The system prompt

`system_prompt.build` assembles sections: identity and workspace, the
working rules, one guideline per offered tool, the cost rule, the
environment (date, platform, the user's own `$ ` shell lines), the
project instructions file (`agent.instructions`: `auto` reads `AGENTS.md`
then `CLAUDE.md`, at most `max_instructions_bytes`), and `<available_skills>`
when skills are discovered (`agent.skills`: `auto` scans `.agents/skills`
then `~/.agents/skills`, excluding `agent.skills_ignore` and skills whose
`agents` frontmatter omits `nuclis`; `disable-model-invocation: true`
omits a skill from the index and `load_skill`, keeping it manual-only via
`/skill` or `--skill`). Only YAML frontmatter is read at startup so full
bodies stay out of context until loaded on demand. The profile renders the
tool definitions; this text follows them. `--system-prompt <file>` replaces
the built sections for measurement; the instructions and skill index still
follow.

## Print mode

`print.run` runs one turn through the same loop, profile, and events, so a
print turn executes tools too. The default output is the answer text as the
chat surface showed it, control bytes stripped (`text.safe`); `--json`
writes every event as one object per line (`Event.writeJson`), the
scripting form. A session file is written only when `--session <path>`
names one; `--resume` and `-c` replay a saved session first.

## How it is verified

- **Unit tests** beside the source, on `std.testing.allocator`, with no
  model or GPU: the loop runs against a scripted `Model` stub and a
  capturing `Events` sink, pinning budgets, cancellation, `not run`
  results, compaction at each cut, the hand-off, and resume of every
  record kind. `zig build test` runs `agent/` as its own compilation unit.
- **Fuzz tests** (`make fuzz TARGET=…`): any bytes as a session file load,
  rebuild, and export or give a typed error (`resume.zig`); any two texts
  diff without a panic or leak (`diff.zig`); any arguments to a file tool
  give a result and touch nothing outside the workspace (`tools/root.zig`).
- **Pinned prompt**: `agent/fixtures/system_prompt.txt` and
  `system_prompt_web_context.txt` are the exact built prompts; a change to
  the prompt, a tool description, or the loop's behaviour is measured on
  the task list (`scripts/app/agent-eval.py`) before the fixture is
  re-pinned ([development.md](../guide/development.md)).
- **The chat surface** is exercised through `make shot`
  ([terminal.md](terminal.md)).

## Key decisions

- **Headless package.** Events, not a terminal: the chat surface and print
  mode cannot make the loop behave differently.
- **Tool syntax lives in the profile.** The loop carries native tool
  history; the wire format exists in one place per model.
- **Failures are results.** Only an inference-transport failure ends a
  turn; a tool error, a limit, or a cancel is something the model reads.
- **Replay, not restore.** Session files store the conversation, never
  numerical state a later build could misread; the token cache recovers the
  prefill cost.
- **Hand-off before dropping.** Compaction keeps every request; turns are
  dropped only when the summary step cannot run.
- **Web tools are opt-in and remote.** Hostile pages are fetched and parsed
  on another host; with the tools off, the prompt is byte-identical to a
  build without them.
