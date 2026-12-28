<!-- kind: guide -->
# nuclis documentation

nuclis is a local inference engine for Apple Silicon with a command line,
a small coding agent, and a local HTTP server. This page lists every
document, says which kind each is, and names the one place each fact the
code knows is written.

Start with [the project README](../README.md), then
[getting started](guide/getting-started.md). [The spec](spec.md) says what
1.0 promises; [the architecture](architecture.md) is the map of the
packages and how a token moves through them.

## Two kinds of document

Every document states its kind on its first line, as
`<!-- kind: reference -->` or `<!-- kind: guide -->`.

- **A reference** says what is true now, in the present tense: a model
  card, an engine page, the spec. At most 300 lines outside generated
  blocks; a longer subject splits into pages.
- **A guide** gives commands that work now, in the imperative: install,
  configure, call the API, add a model. At most 450 lines outside
  generated blocks (`README.md` at most 180; `guide/api.md` at most 1,200
  so every HTTP and WebSocket route stays searchable on one page).

Neither kind narrates how something came to be. History lives in the
commit bodies: each commit's body records what changed and why,
its evidence, and what it leaves open. A reference says what holds and
links the code; `git log` on that code finds the reasons.

## Generated blocks

What the code knows (commands and flags, settings and their defaults, the
model index, the gates, the benchmark workloads, encodings, prompt
profiles, host limits, environment variables) is written between a
`<!-- gen:NAME -->` line and a `<!-- /gen -->` line, never by hand.
`make gen` rewrites every block from its source; `make check` fails when a
block differs from what its source would write. The sources:

| Source | Feeds |
| --- | --- |
| `docs/facts.json` | commands, flags, settings, limits, environment variables, encodings, prompt profiles; written by the binary itself |
| `app/catalog.json` | the model index and the models by kind |
| the `verify.zon` manifests | the gates by tier and a family's gates |
| `bench/workloads.zon` | the benchmark workloads |

[docs/benchmarks.md](benchmarks.md) is rendered whole by
`make bench ARGS=report` from the records in `bench/results/*.json`;
`make bench ARGS='report --check'` holds it to them.

## Who owns which fact

Each fact the code knows is written in full in exactly one document, in
the named block; every other document links there.

| Fact | Owner (block) |
| --- | --- |
| Commands | [spec.md](spec.md#6-command-line-interface) (`cli-commands`) |
| Settings, defaults, and bounds | [guide/configuration.md](guide/configuration.md#every-setting) (`config-keys`) |
| Host limits | [spec.md](spec.md#8-host-limits) (`limits`) |
| The model index | [models/catalogue.md](models/catalogue.md) (`catalogue`) |
| Gates and tiers | [guide/verification.md](guide/verification.md#the-gates) (`gates-by-tier`) |
| Benchmark workloads | [guide/benchmarking.md](guide/benchmarking.md#the-workloads) (`workloads`) |
| Encodings | [engine/quantization.md](engine/quantization.md) (`encodings`) |
| Prompt profiles | [engine/profiles.md](engine/profiles.md) (`profiles`) |
| Environment variables | [spec.md](spec.md) (`env`) |

## Top level

| Document | Kind | What it holds |
| --- | --- | --- |
| [README](../README.md) | guide | what nuclis is, the quick start, the models |
| [spec.md](spec.md) | reference | scope, decisions, commands, limits, what 1.0 stabilizes |
| [architecture.md](architecture.md) | reference | the package graph, the engine, memory, the two executors |
| [benchmarks.md](benchmarks.md) | reference | measured speed of the chat models, rendered from the records |

## Guides

| Guide | What it walks through |
| --- | --- |
| [getting-started.md](guide/getting-started.md) | build, install, fetch models, the commands |
| [configuration.md](guide/configuration.md) | the sparse settings file, precedence, per-model overrides |
| [long-context.md](guide/long-context.md) | 64K–512K context with `--kv fp8_e4m3` and SSD-paged KV (`--kv-paging ssd`) |
| [api.md](guide/api.md) | `nuclis serve`: running the server, conventions, errors, chat completions, decisions, embeddings, speech, voices, transcription, models, health, request log |
| [development.md](guide/development.md) | toolchain, layout, make targets, fuzzing, the screenshot harness, releases |
| [verification.md](guide/verification.md) | the own-reference chain, the gates, traces, fixtures |
| [adding-a-model.md](guide/adding-a-model.md) | which kind of new, bring-up order, the catalogue entry |
| [benchmarking.md](guide/benchmarking.md) | the method, the workloads, A/B runs, the records |

## Models

| Card | What it covers |
| --- | --- |
| [catalogue.md](models/catalogue.md) | the index: every entry, its files, and how to get them |
| [gemma4.md](models/gemma4.md) | Gemma 4 E4B and MedGemma 2: text, images, audio, MTP drafting |
| [inkling2.md](models/inkling2.md) | Inkling 2 Mini: the looped mixture of experts and DSpark |
| [qwen4.md](models/qwen4.md) | Qwen4 35B-A3B: the hybrid mixture of experts and its prediction block |
| [qwen3vl.md](models/qwen3vl.md) | the Qwen3-VL vision projector Qwen4 uses |
| [laya.md](models/laya.md) | Laya: typed decisions |
| [embeddinggemma.md](models/embeddinggemma.md) | EmbeddingGemma 2: text, images, and audio embeddings |
| [qwen3-tts.md](models/qwen3-tts.md) | Qwen3-TTS: CustomVoice, the Base, VoiceDesign |
| [nemotron-asr.md](models/nemotron-asr.md) | Nemotron 3.5 ASR: streaming transcription |
| [cohere-transcribe.md](models/cohere-transcribe.md) | Cohere Transcribe 2.0 Nano: whole recordings |

## Engine

| Page | What it covers |
| --- | --- |
| [formats.md](engine/formats.md) | GGUF, shard sets, mapped weights, safetensors |
| [quantization.md](engine/quantization.md) | the weight encodings and their equations |
| [tokenizer.md](engine/tokenizer.md) | BPE, decoding, Hugging Face `tokenizer.json` |
| [profiles.md](engine/profiles.md) | prompt profiles, rendering, tool calls, sampling defaults |
| [sampling.md](engine/sampling.md) | the selection chain and its bounds |
| [session.md](engine/session.md) | session state, snapshots, rewind, saved prefixes |
| [speculative-decoding.md](engine/speculative-decoding.md) | the draft contract, draft sources, the verify batch |
| [lora.md](engine/lora.md) | LoRA adapters: the format, the deltas, storage, Hub downloads |
| [cpu-reference.md](engine/cpu-reference.md) | the CPU executor and its arithmetic rules |
| [gpu.md](engine/gpu.md) | the seam between the engine and a GPU backend |
| [metal.md](engine/metal.md) | the Metal backend, attention, profiling |
| [metal-kernels.md](engine/metal-kernels.md) | kernel geometry, matrix products, experts |
| [vision.md](engine/vision.md) | the image contract and projectors |
| [audio.md](engine/audio.md) | decoding, the front end, speech in and out |

## Application

| Page | What it covers |
| --- | --- |
| [agent.md](app/agent.md) | the agent loop, tools, sessions, the system prompt |
| [terminal.md](app/terminal.md) | the terminal toolkit and the chat surface |
| [server.md](app/server.md) | `nuclis serve`: transport, scheduling, services |
| [cli.md](app/cli.md) | the executable: parsing, commands, output |

## Elsewhere

| File | What it holds |
| --- | --- |
| [AGENTS.md](../AGENTS.md) | instructions for coding agents working in the tree |
| [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) | third-party material and its licences |
