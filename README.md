<!-- kind: guide -->
<h3 align="center"><img src="docs/branding/nuclis.png" alt="nuclis logo: two teal bands forming an N around an amber diamond" width="160"></h3>

# NUCLIS Engine

A local inference engine for open-weight models on Apple Silicon, written from
scratch in Zig and Metal, with a bounded coding agent, typed decision models,
multimodal embeddings, speech in and out, and an OpenAI-compatible server on
top. **Right first, then fast**: every model family starts as a plain Zig CPU
reference, the Metal kernels are checked against it layer by layer, tiny
generated models exercise every weight encoding (`make test-tiny`), and
per-model gates run from `make check` to the release tiers
([docs/development.md § Gates](docs/development.md#gates)).

On an Apple M4 Pro with 48 GB of unified memory, the headline model is
**Inkling 2 Mini** — Thinking Machines' looped mixture of experts (24 stored
blocks run as 48 applications, NVFP4 experts) — decoding up to **44.95
tokens/s** plain (`31.76` at a 64K prompt) and **60.30 tokens/s** on greedy
code with its DSpark drafter, now on by default (agent file writes at **46.40
tokens/s**, 90 % of drafts kept), while passing 34 of 36 agent runs. Beside it
sit **Qwen4 35B-A3B**, the default chat model — a hybrid mixture of experts, 3B
of 35B active, decoding at **48.26 tokens/s** plain (`44.93` at a 64K prompt)
and **62.29** with its built-in drafter, and reading prompts at up to **625
tokens/s** ([2026-12-16](docs/benchmarks/record/qwen4.md#where-it-stands-2026-12-16)) —
and **Gemma 4 E4B QAT**, the compact 4.2 GB model that hits 53 and hears audio.

![nuclis agent with Inkling 2 Mini finding and fixing a failing test, then adding one](docs/media/agent.gif)

*`nuclis agent` with Inkling 2 Mini on an M4 Pro, speculative decoding on: it
finds the broken `rect_perimeter` in a small Python project, fixes it, adds a
test for a square, and runs the suite, in 9 steps and 30 seconds. Recorded in
real time, pauses over 1.5 s shortened (`scripts/app/agent-demo.py`).*

**Why another local engine?** nuclis is an experimental project built in my
free time to understand how an inference stack actually works — from GGUF
bytes on disk and custom Metal quantization kernels to speculative decoding,
prefix caching, and a real coding agent — and to learn Zig deeply along the
way. Every number in the repository was measured on one machine against
nuclis's own previous record, never estimated. The version is 0.x, and
breaking changes arrive without notice.

## Quick start

From source: macOS on Apple Silicon, Zig 0.17.1, and the Command Line Tools.

```sh
make metal                                          # release build, Metal backend
./zig-out/bin/nuclis model pull qwen4-35b-a3b --all # 37 GB, pinned commit, SHA-256 verified
./zig-out/bin/nuclis config init                    # ~/.nuclis/nuclis.json, from what is installed
./zig-out/bin/nuclis agent                          # the chat, with tools, in this directory
```

`nuclis model pull --catalogue` fetches each kind's default below (about 45
GB), `--extra` the rest (about 59 GB more).
[Releases](https://github.com/tildaslashalef/nuclis/releases) ship the macOS
binary and an x86-64 Linux build that runs on the CPU only, for the small
models ([getting-started.md](docs/guide/getting-started.md)). `nuclis --help`
lists every command, `make help` the development targets.

## Models

The catalogue names one default per job, which the configuration starts
from, and the extras beside it. Each entry pins its repository, commit, and
SHA-256, so `nuclis model pull <name>` fetches exactly the bytes that were
measured.

<!-- gen:models-by-kind -->
**Chat**

| Name | What it is | Size |
| --- | --- | --- |
| `qwen4-35b-a3b` (default) | the flagship: a hybrid mixture of experts, 3B of 35B active, that drafts for itself | 36.2 GB |
| `qwen3.8-27b` | where nuclis started: a dense 27B coder with DFlash2 and MTP drafters | 16.6 GB |
| `gemma-4-e4b-qat` | the small, efficient brain: hears audio, runs on the Linux CPU build | 4.2 GB |
| `medgemma-2-e4b` | Google's medical E4B: clinical text, medical images, and audio; fine-tuned from `google/medgemma-2-E4B-it` | 5.1 GB |
| `inkling-2-mini` | Thinking Machines' looped mixture of experts: 24 stored blocks run as 48 | 17.6 GB |

**Decision**

| Name | What it is | Size |
| --- | --- | --- |
| `laya` (default) | fast typed answers about text, one pass per question | 0.8 GB |
| `clef-flash` | typed answers about long states and images, on a Qwen3.5 backbone | 6.7 GB |

**Embedding**

| Name | What it is | Size |
| --- | --- | --- |
| `embeddinggemma-2` (default) | text, images, and audio into one vector space | 0.3 GB |

**Speech**

| Name | What it is | Size |
| --- | --- | --- |
| `qwen3-tts-1.7b-customvoice` (default) | nine built-in voices that take direction ("warmly, smiling") | 4.5 GB |
| `voicetut-tts` | Egyptian Arabic speech with Arabic-English code-switching, voice design, cloning; fine-tuned from `k2-fsa/OmniVoice` | 1.4 GB |

**Transcription**

| Name | What it is | Size |
| --- | --- | --- |
| `nemotron-asr-0.6b` (default) | streaming recognition with punctuation and word times | 0.8 GB |
| `cohere-transcribe-2.0-nano` | 14 languages, language detection, a clean or verbatim transcript; whole recordings | 0.5 GB |

Archived, still pulled and run by name; not offered: `gemma-4-12b-qat`, `gemma-4-26b-a4b`, `muse-glimmer-30b`, `laya-multilingual`, `qwen3-tts-0.6b-customvoice`, `qwen3-tts-1.7b-base`, `qwen3-tts-0.6b-base`, `qwen3-tts-1.7b-voicedesign`, `drama-3`.
<!-- /gen -->

**Anything else** runs when its architecture has an adapter: finetunes,
other quantizations, Prism ML's ternary Bonsai 2; `nuclis model inspect`
judges a file before the download.

## Results

Apple M4 Pro, 48 GiB, macOS 27.2.1, ReleaseSafe, Metal, F16 cache; every
number is measured against nuclis's own previous record
([docs/benchmarks](docs/benchmarks/README.md)). On the agent's eighteen tasks
Qwen4 35B-A3B passes 34 of 36 runs with its drafter and 36 of 36 without it, at
low effort ([2026-12-16](docs/benchmarks/record/qwen4.md#the-drafters-verdict-2026-12-16)),
Inkling 2 Mini 34 of 36 ([2026-11-27](docs/benchmarks/record/agent.md#inkling-2-mini-by-effort-2026-11-27)),
and Gemma 4 E4B QAT 46 of 54 ([2026-11-18](docs/benchmarks/record/agent.md#where-an-agent-turn-goes-2026-11-18)).
Tokens per second by prompt length, no drafter, 128 greedy tokens ([2026-11-28](docs/benchmarks/record/inkling2.md#combined-stack-acceptance-2026-11-28);
Qwen4 [2026-12-16](docs/benchmarks/record/qwen4.md#where-it-stands-2026-12-16);
Gemma [2026-11-19](docs/benchmarks/record/gemma4.md#sliding-layers-on-the-materialized-body-2026-11-19)):

| Decode | 512 | 4,096 | 16,384 | 32,639 | 65,407 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 44.95 | 43.07 | 40.08 | 36.79 | 31.76 |
| Qwen4 35B-A3B | 48.26 | 46.35 | 45.85 | 45.31 | 44.93 |
| Gemma 4 E4B QAT | 53.19 | 50.13 | 47.22 | 41.90 | 33.03 |

| Prefill | 512 | 4,096 | 16,384 | 32,639 | 65,407 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 442.57 | 459.41 | 427.71 | 384.18 | 298.90 |
| Qwen4 35B-A3B | 603.79 | 625.48 | 571.96 | 563.77 | 509.39 |
| Gemma 4 E4B QAT | 585.95 | 551.42 | 500.96 | 437.29 | 337.20 |

**Speculative decoding**, off → on: greedy, each model's default draft length,
the median of matched pairs (Inkling [2026-11-28](docs/benchmarks/record/inkling2.md#combined-stack-acceptance-2026-11-28),
[2026-11-29](docs/benchmarks/record/inkling2.md#drafting-at-32639-2026-11-29);
Qwen4 [2026-12-16](docs/benchmarks/record/qwen4.md#the-default-drafters-pairs-2026-12-16);
Gemma [2026-11-20](docs/benchmarks/record/benchmarks.md#the-two-chat-models-with-their-drafters-2026-11-20)).
In agent sessions Inkling writes files at 46.40 tokens/s with 90 % of drafts kept
([2026-11-29](docs/benchmarks/record/inkling2.md#drafting-in-agent-sessions-2026-11-29)).
Qwen4 drafts at 65,407 too, 58.02 greedy (1.30×) and 55.47 sampled (1.20×), and
on code, 61.26 (1.27×); with the drafter on it prefills 512 tokens at 524 to 554.

| Model | Draft | 512 | 32,639 |
| --- | ---: | ---: | ---: |
| Inkling 2 Mini | 3 | 44.71 → 51.35 (1.15×) | 36.56 → 35.25 (0.96×) |
| Qwen4 35B-A3B | 2 | 48.10 → 62.29 (1.29×) | 45.30 → 56.63 (1.25×) |
| Gemma 4 E4B QAT | 6 | 53.08 → 88.53 (1.67×) | 41.56 → 47.77 (1.15×) |

## Beyond chat

[docs/README.md](docs/README.md) lists every document; start with
[architecture.md](docs/architecture.md) and [llm-guide.md](docs/llm-guide.md). Every change is a [merged pull request](https://github.com/tildaslashalef/nuclis/pulls?q=is%3Apr+is%3Amerged) with its evidence.

**Coding agent & opt-in web tools.** `nuclis agent` runs inside the working
directory with six local tools (`bash`, `read_file`, `grep`, `glob`,
`edit_file`, `write_file`) and host-enforced limits on steps, output, and
results. It stays strictly offline by default; enabling `agent.web` (or
`serve.web` for the HTTP API) and pointing `web.url` at an external search
gateway such as [Holocron](https://github.com/tildaslashalef/holocron) adds
opt-in `web_search`, `web_fetch`, and `web_context`
([configuration.md](docs/guide/configuration.md),
[api-chat.md § Hosted web tools](docs/guide/api-chat.md#hosted-web-tools)).

**Decisions.** `nuclis decide` asks Laya or clef-flash a typed question
(yes/no, a choice, a level) and gets the answer in one pass: Laya judges a
500-token log in 0.1–0.2 s; clef-flash reads up to 16,384 tokens and images
([laya.md](docs/models/laya.md), [clef-flash.md](docs/models/clef-flash.md)).

**HTTP.** `nuclis serve` keeps models open behind a local API: OpenAI's Chat
Completions (tools, images, streaming, a cache of what a conversation already
sent), TypeSafe's Jev protocol for decisions, embeddings, speech, and
transcription ([api.md](docs/guide/api.md)).

**Embeddings.** `nuclis embed` maps text, images, audio, or a mix to one
768-number vector with EmbeddingGemma 2, within `1 − cos` ≤ 5e-11 of Google's
pipeline on the BF16 file ([embeddinggemma.md](docs/models/embeddinggemma.md)).

**Speech.** `nuclis speak` (Qwen3-TTS, VoiceTut-TTS) and `nuclis transcribe`
(Nemotron ASR; Cohere Transcribe, for whole recordings in 14 languages, Arabic
among them) are a voice and ears beside the language model in `nuclis serve`
([api-speech.md](docs/guide/api-speech.md), [qwen3-tts.md](docs/models/qwen3-tts.md), [omnivoice.md](docs/models/omnivoice.md), [nemotron-asr.md](docs/models/nemotron-asr.md), [cohere-transcribe.md](docs/models/cohere-transcribe.md)).

## Design rules

Explicit allocators and I/O, typed errors instead of panics, bounded inputs
and outputs, and numerical correctness before optimization. Nothing is
requantized: a file the engine cannot execute exactly is refused. nuclis is
its own reference: new work is checked against its CPU reference, Metal
against that, and the same model in an encoding already validated; other
implementations are never sources to copy
([docs/models/README.md § 4](docs/models/README.md#4-validate-against-nuclis-itself)).

## Contributions

Issues are off, and the project takes no issue reports or pull requests: the
work is set by what I want to understand next. Fork freely.

## Disclosure

This code is written with heavy assistance from AI coding agents, with me
directing what gets built, deciding what counts as evidence, and keeping or
discarding the result. Their instructions are in [AGENTS.md](AGENTS.md), and
every number in the documentation was measured, never estimated.

None of it would exist without [llama.cpp](https://github.com/ggml-org/llama.cpp)
and GGML: the GGUF format is theirs, and while nuclis bootstrapped, a pinned
llama.cpp build was the oracle its first families were checked against. The
Metal bridge follows antirez's [ds4](https://github.com/antirez/ds4).
Third-party material is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Name and licence

*nuclis* plays on *nucleus*, Latin for "kernel": the small, dense core where
the mass is. MIT, see [LICENSE](LICENSE); model weights are not covered by
it, and each artifact carries its publisher's licence.
