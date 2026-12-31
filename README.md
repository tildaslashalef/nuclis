<!-- kind: guide -->
<h3 align="center"><img src="docs/branding/nuclis.png" alt="nuclis logo: two teal bands forming an N around an amber diamond" width="160"></h3>

# NUCLIS Engine

A local inference engine for open-weight models on Apple Silicon, written
from scratch in Zig and Metal. One machine gets a brain, ears, and a voice,
each one command away, with embeddings and typed decisions beside them:

- **A brain: chat and coding.** `nuclis agent` opens a bounded coding agent
  in the working directory; `nuclis generate` writes one completion. The
  default is **Qwen4 35B-A3B** (`qwen4-35b-a3b`), a hybrid mixture of
  experts with 3B of 35B active that drafts for itself. **Inkling 2 Mini**
  (`inkling-2-mini`), a looped mixture of experts (24 blocks run as 48)
  with its DSpark drafter, and **Gemma 4 E4B QAT** (`gemma-4-e4b-qat`), a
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
  (`laya`).

![nuclis agent with Qwen4 35B-A3B building a Go command from one prompt, then charting nuclis's own sources with it](docs/media/agent.gif)

*`nuclis agent` 1.3.0 with Qwen4 35B-A3B on an M4 Pro, at a 256K context with
an FP8 KV cache, speculative decoding on. From one prompt in an empty folder
it looks up GitHub's language colors on the web, writes a Go command and its
tests, adds a flag asked for while it was still writing, and runs it; the
command then charts nuclis's own sources. The agent's work, 1m 38s, plays at
three times its speed, the typing in real time (`scripts/app/agent-demo.py`).*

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

## Local API

`nuclis serve` exposes every model over HTTP on `http://127.0.0.1:9000/v1`,
so any OpenAI-compatible agent, editor, or SDK works locally by changing its
base URL: Chat Completions (streaming, tool calls, images, audio, prefix
caching), embeddings, speech synthesis and voice cloning, whole-file and
live WebSocket transcription, and TypeSafe's Jev decision routes. See
[docs/guide/api.md](docs/guide/api.md) for every route and request shape.

## Web search for a local agent

A local model knows nothing newer than its training. With
[Holocron](https://github.com/tildaslashalef/holocron), a small search
server I wrote for nuclis (one static Go binary), `nuclis agent` can search
the web, read a page as clean Markdown, or gather passages from several
pages in one call. Point nuclis at the one you run:

```sh
nuclis config set web.url https://search.example.net
nuclis config set agent.web true
```

The model still runs on your machine; only the searches and the pages it
asks for leave it, through Holocron and the search provider you gave it a
key for (Parallel or Brave). Holocron refuses private network addresses, so
a page cannot steer the agent into your LAN. Web tools are off until you
turn them on, `serve.web` gives them to the API too, and any service that
speaks the same small HTTP contract works
([docs/guide/configuration.md](docs/guide/configuration.md#web-tools)).

## Models

The catalogue names one default per kind and the extras beside it. Each
entry pins its repository, commit, and SHA-256, so `nuclis model pull
<name>` fetches exactly the bytes that were measured.

<!-- gen:models-by-kind -->
**Language**

| Name | What it is | Size |
| --- | --- | --- |
| `qwen4-35b-a3b` (default) | Qwen's hybrid mixture of experts, 3B of 35B active, that drafts for itself | 36.6 GB |
| `inkling-2-mini` | a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter | 17.6 GB |
| `gemma-4-e4b-qat` | the small, efficient brain: hears audio, runs on the Linux CPU build | 4.2 GB |
| `medgemma-2-e4b` | Google's medical E4B: clinical text, medical images, and audio; fine-tuned from `google/medgemma-2-E4B-it` | 5.1 GB |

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

## Long context

Default runs keep an exact `f16` KV cache in RAM. Past 64K on a 48 GB
Apple Silicon Mac, two opt-in layers push context to 512K without
swapping: `--kv fp8_e4m3` halves KV memory across every chat family
(5.80 GiB session RAM at 512K on Qwen4 35B-A3B, 36.3 tok/s with its
drafter), and `--kv-paging ssd` holds a bounded GPU LRU pool backed by
ephemeral direct-I/O NVMe files (1.80 GiB session RAM and 21.3 tok/s cold
decode at 512K on Qwen4 with MTP drafting; 2.35 GiB and 30.2 tok/s at
512K on Inkling 2 Mini, 16K WikiText-2 perplexity within 0.003 of dense
FP8; both pass 40%-depth needle retrieval from 64K to 512K).

```sh
./zig-out/bin/nuclis generate --model qwen4-35b-a3b --ctx-size 524288 --kv fp8_e4m3 --prompt-file prompt.txt
./zig-out/bin/nuclis generate --model qwen4-35b-a3b --ctx-size 524288 --kv fp8_e4m3 --kv-paging ssd --prompt-file prompt.txt
./zig-out/bin/nuclis generate --model inkling-2-mini --ctx-size 524288 --kv fp8_e4m3 --kv-paging ssd --prompt-file prompt.txt
```

See [docs/guide/long-context.md](docs/guide/long-context.md) for the
full 64K–512K measurements, pool sizing, and configuration keys.

## Documentation

[docs/README.md](docs/README.md) lists every document: the guides
(getting started, configuration, long context, the API, development,
verification, adding a model, benchmarking), the model cards, and the
engine and application references. [docs/architecture.md](docs/architecture.md) is
the map of the packages and how a token moves through them.

## Verification and benchmarking

**Right first, then fast.** Every family starts as a plain Zig CPU
reference, Metal is checked against it layer by layer through tiny
generated models and lossless `.nutr` trace gates, and nothing is silently
requantized ([docs/guide/verification.md](docs/guide/verification.md)).
Prefill, decode, TTFT, and peak RSS are measured on one M4 Pro with
interleaved A/B pairs against nuclis's previous binary, never estimated
([docs/guide/benchmarking.md](docs/guide/benchmarking.md)): see the current
records for [Inkling 2 Mini](docs/benchmarks.md#inkling-2-mini),
[Qwen4 35B-A3B](docs/benchmarks.md#qwen4-35b-a3b), and
[Gemma 4 E4B QAT](docs/benchmarks.md#gemma-4-e4b-qat).

## Contributions

v1.3.0 is the last release published on GitHub; development continues in a
private repository.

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
