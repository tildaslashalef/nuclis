<!-- kind: reference -->
# nuclis — specification

What nuclis 1.0 is, what it must do, and which surfaces are stable:
requirements and decisions, not status. Structure is
[architecture.md](architecture.md), components are listed in
[README.md](README.md), numbers are [benchmarks.md](benchmarks.md). *Must*
is a requirement, *should* a default departed from only with a recorded
reason. Lists the code holds are generated blocks, never edited by hand.

## 1. Purpose and scope

nuclis runs open-weight models locally with its own kernels, for one user:
**an inference library** (`inference/`: formats, tokenizer, profiles,
families, CPU reference, Metal backend, sampling, speculative decoding);
**an evaluation and service CLI** (`cli/`: generation, measurement,
decisions, embeddings, speech, transcription, model management, and `nuclis
serve`, the HTTP and WebSocket API for every kind); and **an embedded
agent** (`nuclis agent`, [app/agent.md](app/agent.md)), a bounded loop with
a few strong tools for small coding tasks.

Targets: **macOS on an Apple M4 Pro with 48 GB** of unified memory, Metal
the production backend; **Linux x86-64**, a CPU-only build that runs the
models the CPU reference runs fast enough. The toolchain is Zig 0.17.

## 2. What 1.0 stabilizes

Stable from `v1.0.0`; a breaking change to any of these is a major version:

| Surface | Defined by |
| --- | --- |
| Commands, actions, and flags; `--json` result shapes; exit codes (2 for usage) | the help pages, § 6 |
| `nuclis.json` keys and their values | `app/config.zig` `Config`, § 5 |
| HTTP and WebSocket routes, request and response shapes, error bodies | `server/`, [guide/api.md](guide/api.md) |
| Agent session files and the saved-state (prefix) cache format | `agent/session.zig`, `app/completer/cache.zig`, `inference/src/core/runtime/prefix_cache.zig` |
| The catalogue's entry names | `app/catalog.json` |

Internal, free to change in any release: every Zig package's API, the
Metal bridge and kernels, the in-memory session layout, `verify.zon`,
`bench/`, and `scripts/`.

## 3. Decisions

| Decision | Reason |
| --- | --- |
| Zig owns loading, planning, tokenization, sampling, and the application; Objective-C exposes a C-compatible Metal interface behind opaque handles; Metal Shading Language implements the kernels. | One language for semantics, one thin bridge for the platform. |
| Every family writes its schedule twice: an F32 CPU reference and a Metal plan; no shared op list. | The variation between families is in kernels and instantiations, not operation order; the reference stays obviously correct. |
| nuclis is its own reference: new work is validated against the CPU reference, Metal against it, and the same model in an already-validated encoding. External code is never copied and never an oracle. | Implementation follows the format and the mathematics ([guide/adding-a-model.md](guide/adding-a-model.md)). |
| A new architecture no validated path computes is validated by data: word or character error rate on pinned public clips, synthesized speech recognized back, a pinned trace taken once. | Ground truth outlives any implementation. |
| Weights are memory-mapped, immutable, and stay in their file's encoding, never requantized; session state is separate, opaque, one page-aligned block. | The file's arithmetic is what was validated; sessions never copy weights. |
| Session state is never rewound by truncating attention alone; rollback is snapshot/restore, and inside a verify batch checkpoint/rewind. | Recurrent layers keep no history to truncate back to. |
| A prompt profile is chosen by the chat template's SHA-256, never by architecture; it owns rendering, the stop set, reasoning markers, and tool-call encoding and decoding. | Two files of one family can ship different templates. |
| Families register in one table per kind (`inference/src/families.zig`); the package graph is wired once, in the root `build.zig`. | A family costs its folder and one line; layering is a compile error ([architecture.md](architecture.md)). |
| Speculative decoding is exact; off is the ordinary loop bit for bit. | A speedup claim needs a true baseline. |
| The agent renders inline in the scrollback; its sessions are append-only JSONL, deleted only when asked. | Native scroll and copy; one truncated line is the whole crash story. |
| `bench/` measures; `verify/` gates. Neither imports a package of ours. | A gate never depends on timing, a benchmark never on a pass. |

## 4. Models

Five kinds, each with its registry in `inference/src/kinds/`; a command
refuses another kind's model by name.

| Kind | Families | Command | Route |
| --- | --- | --- | --- |
| generation (`chat`) | `gemma4`, `inkling2`, `qwen4` (its vision projector `qwen3vl`) | `generate`, `agent`, `bench`, `eval` | `/v1/chat/completions` |
| decision | `laya` | `decide` | `/v1/decisions`, `/v1/systemone` |
| embedding | `embeddinggemma` | `embed` | `/v1/embeddings` |
| speech | `qwen3_tts` | `speak`, `voice` | `/v1/audio/speech`, `/v1/audio/voices` |
| transcription | `nemotron_asr`, `cohere_transcribe` | `transcribe` | `/v1/audio/transcriptions`, `/v1/audio/transcriptions/stream` |

The catalogue (`app/catalog.json`, read by `app/catalog.zig`) pins, per
entry, the Hub repository, revision, every file's SHA-256 and size, the
kind, profile, role, support, and companions (vision projector, draft,
codec). Each kind has exactly one `default` (comptime-checked); the rest
are `extra`. A `verified` entry is gated; `preview` is gated and names why
it lacks verified status; `archived` pulls and runs by name with no gate.

<!-- gen:catalogue -->
| Name | Kind | Role | Support | Encoding | Main file |
| --- | --- | --- | --- | --- | --- |
| `qwen4-35b-a3b` | generation | default | verified | UD-Q4_K_XL | 36.62 GB |
| `inkling-2-mini` | generation | extra | verified | UD-Q4_K_XL | 17.63 GB |
| `gemma-4-e4b-qat` | generation | extra | verified | Q4_0 (QAT) | 4.22 GB |
| `medgemma-2-e4b` | generation | extra | verified | UD-Q4_K_XL | 5.13 GB |
| `laya` | decision | default | verified | F16 | 842.6 MB |
| `embeddinggemma-2` | embedding | default | verified | Q8_0 | 309.9 MB |
| `qwen3-tts-1.7b-customvoice` | speech | default | verified | BF16 | 3.83 GB |
| `nemotron-asr-0.6b` | transcription | default | verified | Q8_0 | 751.1 MB |
| `cohere-transcribe-2.0-nano` | transcription | extra | verified | Q8_0 | 527.8 MB |
<!-- /gen -->

Qwen3-TTS 1.7B **Base** (voice cloning from a reference clip) and
**VoiceDesign** (a voice described by the instruction) are not catalogue
entries; the `qwen3_tts` family binds them by `config.json`'s
`tts_model_type`, opened by path or by a registered `models.<name>` entry
([models/qwen3-tts.md](models/qwen3-tts.md)). Any other file whose
architecture has an adapter is *runnable* the same way; it is *supported*
only as a catalogue entry ([models/catalogue.md](models/catalogue.md)).

The loader **must** validate architecture, dimensions, metadata, tensor
names, shapes, offsets, and actual encodings, naming the first offending
tensor in a typed error ([engine/formats.md](engine/formats.md)). `model
pull` **must** verify every digest before publishing a file atomically
beside its `<file>.nuclis.json` sidecar. A missing companion is a typed
load error, never an implicit download.

## 5. Configuration

The data root is `~/.nuclis` (`NUCLIS_HOME`, absolute, moves it): models
under `models/<owner>/<repo>/<file>`, then `agent/sessions/`, `cache/`, and
`voices/`. 1.0 starts from a fresh root; nothing older is migrated.

`nuclis.json` is **sparse**: it holds only what the user changed; a missing
file and `{}` are the same. No command writes the whole file: `config
show` prints every effective value with the layer that produced it, `config
set` writes one key, `model pull --register` writes a non-catalogue entry.
Six layers combine, lowest first (`app/config.zig` `Source`):
`default < profile < catalogue < file < model < flag`: the built-in
defaults, the model's sampling profile, the catalogue's measured defaults
for that model (draft verdict, agent effort), the file's global sections,
its `models.<name>` entry, the command line. An unknown key or out-of-range
value **must** be a typed error naming the key; `bench` ignores the file's
sampling and budget. The keys are [guide/configuration.md](guide/configuration.md).

## 6. Command-line interface

<!-- gen:cli-commands -->
| Command | What it does |
| --- | --- |
| `agent` | The interactive chat; -p <text> runs one turn |
| `generate` | One completion from a prompt |
| `bench` | Repeated prefill and decode measurements |
| `tokenize` | The prompt's token ids and byte offsets, no model run |
| `eval` | Perplexity of a text file, teacher-forced |
| `inspect` | An artifact's identity, dimensions, tensor encodings |
| `validate` | Whether a file binds to its architecture's adapter |
| `model` | Pull, list, judge, and remove Hugging Face Hub artifacts |
| `cache` | List or clear the agent's saved model states |
| `decide` | Typed questions about text or JSON, by Laya |
| `embed` | Text, images, audio into vectors, by EmbeddingGemma 2 |
| `speak` | Speech from text, by Qwen3-TTS |
| `voice` | Saved voices for speak and the server |
| `transcribe` | Text from speech, by Nemotron ASR or Cohere Transcribe |
| `serve` | The nuclis API over HTTP, models kept open |
| `config` | Show the settings, or set a key of ~/.nuclis/nuclis.json |
| `completion` | The shell completion script for fish, bash, or zsh |
| `help` | Show help for a command |
<!-- /gen -->

Contracts per command: [app/cli.md](app/cli.md). Every command writes
results to stdout and `nuclis: <message>` diagnostics to stderr; `--json`
derives from the same value as the text; every stop has a named reason, no
prompt is silently truncated, streamed text is valid UTF-8, a usage error
exits 2. `serve` binds loopback and warns on any other address (no
authentication). Environment variables are read only where listed:

<!-- gen:env -->
| Variable | Read in |
| --- | --- |
| `NUCLIS_ASCII` | `term/theme.zig` |
| `NUCLIS_CAPTURE` | `inference/checks/metal/main.zig` |
| `NUCLIS_CHECK_INJECT_NAN` | `inference/checks/metal/main.zig` |
| `NUCLIS_HOME` | `cli/cli.zig`, `cli/completion.zig`, `agent/print.zig`, `huggingface/src/root.zig` |
| `NUCLIS_NO_NOTIFY` | `term/terminal.zig` |
| `NUCLIS_NO_PREVIEW` | `term/graphics.zig` |
| `NUCLIS_NO_SCROLL_REGION` | `term/screen.zig` |
| `NUCLIS_PANIC_HOOK` | `term/panic_hook.zig` |
<!-- /gen -->

## 7. Engine requirements

- **Interface.** A caller opens a model, creates a session, prefills,
  steps, verifies a batch, streams, resets, and releases, with typed
  results; allocators and `Io` are explicit; every returned slice says
  whether it is owned or borrowed. Adapters, profiles, kernels, and stop
  tokens resolve at load, never per token.
- **Loading.** Parsing is bounds-checked against the file size with
  overflow-checked sizes before any weight byte is read; a bad file is a
  typed error, never a panic. Every encoding has a CPU decoder pinned on
  hand-built blocks and a bit-identical GPU decoder
  ([engine/quantization.md](engine/quantization.md)).
- **Memory.** GPU-visible memory outlives submitted work; the CPU never
  touches session memory while a command buffer that writes it is in flight.
- **Session.** A step is `ready → updating → ready`; a failed step leaves
  the session failed until `reset`. `snapshot`/`restore` copy the used
  extent behind a digest of layouts and capacity; a mismatch touches
  nothing ([engine/session.md](engine/session.md)).
- **Execution.** Chunked prefill agrees with the stepped path within the
  family's tolerance; decode records one token into one command buffer
  ([engine/gpu.md](engine/gpu.md)). Sampling is a policy over a caller-owned
  history; a GPU sampler produces the reference's token for the same seed
  ([engine/sampling.md](engine/sampling.md)).
- **Speculation.** A draft source proposes, the target verifies in one
  batch, the session recovers to the accepted prefix; every emitted token
  is a target draw. The switch and depth default to the entry's measured
  verdict ([engine/speculative-decoding.md](engine/speculative-decoding.md)).
- **Context.** 65,536 tokens is the supported ceiling the gates cover; the
  configuration accepts up to the build's ceiling (524,288, `-Dmax-context`)
  with a notice past the supported one, and refuses past the file's own.
- **Extension.** A new family costs its folder, profile, tests, fixtures,
  `verify.zon`, and any new mathematics (a `cpu/` function, a kernel with a
  Metal check); never an edit to the parsers, sampling, the session, the
  loop, or the Metal lifecycle ([guide/adding-a-model.md](guide/adding-a-model.md)).

## 8. Host limits

Limits are host constants, never caller- or model-supplied; exceeding one
is a typed result or refusal, and truncation is always marked:

<!-- gen:limits -->
| Limit | Value | Declared in |
| --- | --- | --- |
| context ceiling (tokens) | 524,288 | inference/build.zig `default_max_context` |
| supported context (tokens) | 65,536 | inference/src/core/runtime/session.zig `supported_context` |
| output budget (tokens) | 16,384 | app/config.zig `max_output_tokens` |
| draft length | 15 | inference/src/engine/speculative.zig `max_draft_length` |
| prefill chunk (tokens) | 256 | inference/src/engine/open.zig `prefill_chunk` |
| config file (bytes) | 65,536 | app/config.zig `max_file_bytes` |
| agent steps per turn (`agent.max_steps`) | 32 | app/config.zig `default_max_steps` |
| agent steps per turn, most | 128 | app/config.zig `max_steps` |
| agent bash timeout (`agent.bash_timeout`, seconds) | 300 | app/config.zig `default_bash_timeout` |
| agent bash timeout, most (seconds) | 900 | app/config.zig `max_bash_timeout` |
| agent turns per session | 256 | agent/loop.zig `max_turns` |
| agent instructions file (bytes) | 8,192 | agent/system_prompt.zig `max_instructions_bytes` |
| agent skills discovered | 64 | agent/skills.zig `max_skills` |
| agent skill index (bytes) | 4,096 | agent/skills.zig `max_index_bytes` |
| agent skill body (bytes) | 16,384 | agent/skills.zig `max_skill_bytes` |
| read_file lines per call | 2,000 | agent/tools/read_file.zig `max_lines` |
| read_file default lines | 120 | agent/tools/read_file.zig `default_lines` |
| read_file bytes | 1,048,576 | agent/tools/read_file.zig `max_bytes` |
| grep matches shown | 50 | agent/tools/grep.zig `max_shown` |
| grep files scanned | 20,000 | agent/tools/grep.zig `max_files` |
| grep seconds | 10 | agent/tools/grep.zig `max_seconds` |
| edit_file edits per call | 16 | agent/tools/edit_file.zig `max_edits` |
| glob results | 200 | agent/tools/glob.zig `max_results` |
| image tokens per image | 4,096 | inference/src/vision/root.zig `max_image_tokens` |
| server output tokens | 16,384 | server/chat/wire.zig `max_output_tokens` |
| server audio clip (bytes) | 16,777,216 | server/chat/wire.zig `max_audio_bytes` |
| server web rounds | 6 | server/chat/service.zig `max_web_rounds` |
| server speech input (bytes) | 16,384 | server/speech/wire.zig `max_input_bytes` |
| server live transcriptions | 16 | server/transcription/stream.zig `max_sessions` |
| decision questions per call | 32 | inference/src/kinds/decision.zig `max_questions` |
| decision states per call | 64 | inference/src/kinds/decision.zig `max_states` |
<!-- /gen -->

## 9. Correctness and verification

nuclis guarantees, and the gates hold:

1. **Hostile input is a typed error.** GGUF, safetensors, tokenizer, WAV,
   session files, HTTP, multipart, WebSocket, and key input are fuzzed
   (`zig build fuzz`, `make fuzz`).
2. **No silent requantization.** A tensor runs in its encoding or is refused.
3. **The CPU reference is the oracle.** Every Metal kernel and every
   family's plan matches it (`make check-gpu`, then the family gates).
4. **Chunking changes nothing.** Chunked prefill equals stepped decode
   within tolerance; a streamed clip transcribes as the whole.
5. **Speculation is exact.** Off is the ordinary loop bit for bit; on,
   every emitted token is the target's.
6. **State is never rewound by truncation.** Hybrid sessions restore from
   snapshot or checkpoint, guarded by a layout digest.
7. **Quality against ground truth.** Perplexity on WikiText-2, error rates
   on pinned clips, voices recognized back, embeddings and decisions
   against pinned values.
8. **Default tests need nothing.** `zig build test` needs no network, GPU, or
   model, and runs under a leak-checking allocator, error paths included.

Gates are declared beside what they check, in each family's
`inference/src/families/<family>/verify.zon` and `server/verify.zon`, and
run by `nuclis-verify` (`verify/`) through the `verify-harness` binary or
the freshly built `nuclis`: `make verify` selects by changed paths, `make
verify-all` runs every tier strict before a tag
([guide/verification.md](guide/verification.md)). Benchmarks are separate:
`nuclis-bench` (`bench/`) runs `bench/workloads.zon` and keeps its records
in `bench/results/`, rendered as [benchmarks.md](benchmarks.md); a
measurement names hardware, build, artifact, context, and method, and is
compared only with nuclis's own previous record
([guide/benchmarking.md](guide/benchmarking.md)).

## 10. Not in scope

Deferred: constrained decoding, other GPU backends, video input. Outside
nuclis: OpenAI's Responses API, tool execution in the server, permissions,
MCP, or subagents in the agent, a personal index. Non-goals: training,
conversion or quantization tooling, universal GGUF support.
