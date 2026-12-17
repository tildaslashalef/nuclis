<!-- kind: guide -->
<h3 align="center"><img src="docs/branding/nuclis.png" alt="nuclis logo: two teal bands forming an N around an amber diamond" width="160"></h3>

# NUCLIS Engine

A local inference engine for open-weight models on Apple Silicon, written
from scratch in Zig and Metal. One machine gets a brain, ears, and a voice,
each one command away, with embeddings and typed decisions beside them:

- **A brain: chat and coding.** `nuclis agent` opens a bounded coding agent
  in the working directory; `nuclis generate` writes one completion. The
  default is **Inkling 2 Mini** (`inkling-2-mini`), a looped mixture of
  experts (24 blocks run as 48) with its DSpark drafter. **Qwen4 35B-A3B**
  (`qwen4-35b-a3b`), a hybrid mixture of experts with 3B of 35B active
  that drafts for itself, and **Gemma 4 E4B QAT** (`gemma-4-e4b-qat`), a
  small model that sees images, hears audio, and runs on the Linux CPU
  build, sit beside it.
- **Ears: live and whole-recording transcription.** `nuclis transcribe`
  runs **Nemotron 3.5 ASR** (`nemotron-asr-0.6b`), streaming recognition
  with punctuation and word times, and **Cohere Transcribe 2.0 Nano**
  (`cohere-transcribe-2.0-nano`) for whole recordings in 14 languages.
- **A voice: speech with direction, cloning, and design.** `nuclis speak`
  runs **Qwen3-TTS 1.7B CustomVoice** (`qwen3-tts-1.7b-customvoice`): nine
  built-in voices that take direction ("warmly, smiling"); a registered
  Base checkpoint clones a saved voice, and VoiceDesign makes one from a
  description.
- **Beside them: embeddings and typed decisions.** `nuclis embed` maps
  text, images, and audio into one vector space with **EmbeddingGemma 2**
  (`embeddinggemma-2`); `nuclis decide` answers typed questions (yes or no,
  a choice, a level) about text or JSON in one pass with **Laya**
  (`laya`). `nuclis serve` keeps all of them open behind a local HTTP API:
  OpenAI's Chat Completions, embeddings, speech, and transcription,
  TypeSafe's Jev protocol for decisions, and live transcription over a
  WebSocket.

**Right first, then fast.** Every family starts as a plain Zig CPU
reference; the Metal kernels are checked against it layer by layer, tiny
generated models exercise every weight encoding with no download, and
each family's gates hold the real files to their pinned traces. Every
number is measured on one machine against nuclis's own previous record,
never estimated: [docs/benchmarks.md](docs/benchmarks.md).

![nuclis agent with Inkling 2 Mini finding and fixing a failing test, then adding one](docs/media/agent.gif)

*`nuclis agent` with Inkling 2 Mini on an M4 Pro, speculative decoding on:
it finds the broken `rect_perimeter` in a small Python project, fixes it,
adds a test for a square, and runs the suite. Recorded in real time,
pauses over 1.5 s shortened (`scripts/app/agent-demo.py`).*

**Why another local engine?** nuclis is built in my free time to
understand how an inference stack actually works, from GGUF bytes on disk
and custom Metal quantization kernels to speculative decoding, prefix
caching, and a real coding agent, and to learn Zig deeply along the way.

## Quick start

From source: macOS on Apple Silicon, Zig 0.17.1, and the Command Line
Tools.

```sh
make build                                          # ./zig-out/bin/nuclis, release build, Metal on
./zig-out/bin/nuclis model pull --full-catalogue    # tick models in a checklist, each kind's default ticked
./zig-out/bin/nuclis agent                          # the chat, with tools, in this directory
```

No configuration file is needed: every setting has a built-in default,
and `~/.nuclis/nuclis.json` holds only what you change. `nuclis model pull
--catalogue` fetches each kind's default without the checklist (about
26 GB), for a script or a machine without a terminal. `make install` puts
the binary on your `PATH`; `make build-linux` cross-compiles the CPU-only
x86-64 Linux build for the small models. `nuclis --help` lists every
command and `make help` the development targets.
[docs/guide/getting-started.md](docs/guide/getting-started.md) walks
through the rest.

## Models

The catalogue names one default per kind and the extras beside it. Each
entry pins its repository, commit, and SHA-256, so `nuclis model pull
<name>` fetches exactly the bytes that were measured.

<!-- gen:models-by-kind -->
**Chat**

| Name | What it is | Size |
| --- | --- | --- |
| `inkling-2-mini` (default) | the flagship: a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter | 17.6 GB |
| `gemma-4-e4b-qat` | the small, efficient brain: hears audio, runs on the Linux CPU build | 4.2 GB |
| `medgemma-2-e4b` | Google's medical E4B: clinical text, medical images, and audio; fine-tuned from `google/medgemma-2-E4B-it` | 5.1 GB |
| `qwen4-35b-a3b` | Qwen's hybrid mixture of experts, 3B of 35B active, that drafts for itself | 36.2 GB |

**Decision**

| Name | What it is | Size |
| --- | --- | --- |
| `laya` (default) | fast typed answers about text, one pass per question | 0.8 GB |

**Embedding**

| Name | What it is | Size |
| --- | --- | --- |
| `embeddinggemma-2` (default) | text, images, and audio into one vector space | 0.3 GB |

**Speech**

| Name | What it is | Size |
| --- | --- | --- |
| `qwen3-tts-1.7b-customvoice` (default) | nine built-in voices that take direction ("warmly, smiling") | 4.5 GB |

**Transcription**

| Name | What it is | Size |
| --- | --- | --- |
| `nemotron-asr-0.6b` (default) | streaming recognition with punctuation and word times | 0.8 GB |
| `cohere-transcribe-2.0-nano` | 14 languages, language detection, a clean or verbatim transcript; whole recordings | 0.5 GB |
<!-- /gen -->

**Anything else** runs when its architecture has an adapter: fine-tunes
and other quantizations of these families. `nuclis model inspect` judges a
Hub file from its headers before the download.

## Documentation

[docs/README.md](docs/README.md) lists every document: the guides
(getting started, configuration, the API, development, verification,
adding a model, benchmarking), the model cards, and the engine and
application references. [docs/architecture.md](docs/architecture.md) is
the map of the packages and how a token moves through them.

## Design rules

Explicit allocators and I/O, typed errors instead of panics, bounded
inputs and outputs, and numerical correctness before optimization.
Nothing is requantized: a file the engine cannot execute exactly is
refused. nuclis is its own reference: new work is checked against its CPU
reference, Metal against that, and the same model in an encoding already
validated; other implementations are never sources to copy
([docs/guide/verification.md](docs/guide/verification.md)).

## Contributions

nuclis is a personal project: the work is set by what I want to
understand next, so outside changes are not merged. Fork freely under the
licence.

## Disclosure

This code is written with heavy assistance from AI coding agents, with me
directing what gets built, deciding what counts as evidence, and keeping
or discarding the result. Their instructions are in
[AGENTS.md](AGENTS.md), and every number in the documentation was
measured, never estimated.

None of it would exist without
[llama.cpp](https://github.com/ggml-org/llama.cpp) and GGML: the GGUF
format is theirs, and while nuclis bootstrapped, a pinned llama.cpp build
was the oracle its first families were checked against. The Metal bridge
follows antirez's [ds4](https://github.com/antirez/ds4). Third-party
material is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Name and licence

*nuclis* plays on *nucleus*, Latin for "kernel": the small, dense core
where the mass is. MIT, see [LICENSE](LICENSE); model weights are not
covered by it, and each artifact carries its publisher's licence.
