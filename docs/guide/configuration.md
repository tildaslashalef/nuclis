<!-- kind: guide -->
# Configuring nuclis

Every setting lives in one file, `~/.nuclis/nuclis.json`, and a
command-line flag overrides it for one run. Where the file and the rest of
`~/.nuclis` live: [getting-started.md § User directories](getting-started.md#user-directories).
The schema and its defaults are `src/config.zig`.

## Configuration file

```sh
nuclis config init               # write the file: defaults, every installed model registered
nuclis config sync               # register what was installed since, take the index's newest defaults (--prune drops what is gone)
nuclis config show               # every setting in effect, and where it came from
nuclis config set <key> <value>  # change one setting by its dotted name
```

`init` refuses a file that already exists (`sync` updates it), and ends by
saying what to run next, or which model to pull when none is installed. The file has one section per scope, not per command:

| Section | Holds | Read by |
| --- | --- | --- |
| `engine` | the model and its session: backend, context, cache precision | every model command |
| `generation` | how tokens are produced: output budget, reasoning effort, speculative decoding, sampling | `generate`, `agent` |
| `agent` | the chat surface's own settings | `agent` |
| `decide` | the decision model | `decide`, `serve` |
| `embed` | the embedding model | `embed`, `serve` |
| `speech` | the speech model and its voice | `speak`, `serve` |
| `transcribe` | the transcription model | `transcribe`, `serve` |
| `serve` | where the API listens, its logs, memory, and pinned models | `serve` |
| `web` | the search service behind the web tools | `agent`, `serve` |
| `cache` | the agent's saved model states | `agent` |
| `models` | your named models (the registry) | anything that takes `--model` |

`bench` reads only `engine`; its output budget, repetitions, and greedy
sampling stay on its command line so runs remain comparable.

A file as `init` writes it with no model installed; with one, `models`
holds its entry ([the registry](#naming-your-models-the-registry)):

<!-- gen:config-init-example -->
```json
{
  "schema_version": 1,
  "engine": {
    "model": "qwen3.8-27b",
    "backend": "metal",
    "ctx_size": 65536,
    "kv_precision": "f16"
  },
  "generation": {
    "max_tokens": 8192,
    "think": "off",
    "speculative": false,
    "draft_length": 4,
    "draft_max_depth": null,
    "image_max_tokens": "auto",
    "sampling": {
      "temperature": null,
      "top_k": null,
      "top_p": null,
      "min_p": null,
      "presence_penalty": null,
      "repetition_penalty": null
    }
  },
  "agent": {
    "think": "low",
    "fold_thinking": true,
    "theme": "gruvbox-dark",
    "instructions": "auto",
    "thinking_budget": 2048,
    "max_steps": 32,
    "web": false
  },
  "decide": {
    "model": "laya"
  },
  "embed": {
    "model": "embeddinggemma-2"
  },
  "speech": {
    "model": "qwen3-tts-1.7b-customvoice",
    "voice": "sohee"
  },
  "transcribe": {
    "model": "nemotron-asr-0.6b"
  },
  "serve": {
    "host": "127.0.0.1",
    "port": 9000,
    "log": true,
    "request_log": true,
    "timeout": 300,
    "memory_bytes": null,
    "web": false,
    "pin": [],
    "transcription_bytes": 268435456
  },
  "web": {
    "url": null
  },
  "cache": {
    "memory_bytes": 4294967296,
    "disk_bytes": 8589934592
  },
  "models": {}
}
```
<!-- /gen -->

## What overrides what

From weakest to strongest:

1. the built-in defaults;
2. the model's sampling profile (the official settings for its reasoning mode);
3. the file's sections;
4. the registry entry of the model in use;
5. command-line flags.

There are no per-key environment variables and no per-project files;
`NUCLIS_HOME` only moves the root.

## The settings

Every key, as `nuclis config --help` lists them:

<!-- gen:config-keys -->
```text
engine.*         model, backend, ctx_size, kv_precision
generation.*     max_tokens, think, speculative, draft_length,
                 draft_max_depth, image_max_tokens, sampling.{temperature,
                 top_k, top_p, min_p, presence_penalty, repetition_penalty}
agent.*          think, fold_thinking, theme, instructions, thinking_budget,
                 max_steps, web
decide.*         model
embed.*          model
speech.*         model, voice
transcribe.*     model
serve.*          host, port, log, request_log, timeout, memory_bytes, web,
                 pin, transcription_bytes
web.*            url
cache.*          memory_bytes, disk_bytes
models.<name>.*  Path, or repo + file + revision; mmproj, draft (a file; mtp
                 is its old name), profile, ctx_size, generation.*, agent.*
                 for that model only, and generation.draft: an index model's
                 draft variant (qwen3.8-27b: mtp, dflash2). Entries are
                 created by init, sync, and model pull --register, never by
                 set.
A null sampling key takes the profile's value. agent.instructions is auto
(AGENTS.md then CLAUDE.md), off, or a path.
```
<!-- /gen -->

Each section's defaults and meanings. Every per-kind model key
(`engine.model`, `decide.model`, `embed.model`, `speech.model`,
`transcribe.model`) defaults to the catalogue's `default` entry of that
kind ([models/catalogue.md § The catalogue](../models/catalogue.md#the-catalogue)):

### `engine`

| Key | Default | Meaning |
| --- | --- | --- |
| `model` | `qwen3.8-27b`, the chat default (`config init` writes the first installed chat model when that one is absent) | a registry entry, an index name, or a path (under `~/.nuclis/models` unless absolute), tried in that order; flag `--model` |
| `backend` | `metal` (`cpu` in a build without Metal) | where the model runs |
| `ctx_size` | `65536` | the context window in tokens, from 1 to the build's ceiling (131,072 in a release build; `nuclis --help` prints it). 65,536 is the supported ceiling; 131,072 is accepted, unmeasured by the gates, and needs a more powerful machine. A length past the model file's own context length is refused |
| `kv_precision` | `f16` | the attention cache on the GPU: `f16` halves its memory and the bytes read per token; `q8_0` (blocks of 32 eight-bit codes and an F16 scale) about halves them again, for long contexts; `f32` otherwise. The CPU always keeps F32. Flag `--kv` |

### `generation`

| Key | Default | Meaning |
| --- | --- | --- |
| `max_tokens` | `8192` | the most tokens one completion (one agent step) produces, 1..16,384 |
| `think` | `off` | reasoning effort: `off`, `low`, `medium`, `high`, `xhigh` |
| `speculative` | `false` | speculative decoding with the model's drafter; flag `--speculative` |
| `draft_length` | `4` | drafted tokens per step |
| `draft_max_depth` | `null` | the context depth drafting stops at: a run whose prompt reaches it decodes plainly. `null` takes the draft file's measured verdict (32,768 for both Gemma 4 drafters, none for the others), `0` never stops, a number stops there; per model under `models.<name>.generation`; flag `--draft-max-depth` |
| `image_max_tokens` | `auto` | the most tokens one image becomes, or a positive integer |
| `sampling.*` | `null` | overrides of the profile: `temperature`, `top_k`, `top_p`, `min_p`, `presence_penalty`, `repetition_penalty` |

`null` sampling keys take the official profile for the reasoning mode
([engine/sampling.md](../engine/sampling.md#sampling-profiles-and-the-selection-chain)),
so the file never freezes a model's recommended settings.

Speculation is decided per model: each index entry `init` writes carries
its default draft's measured verdict in its own `generation.speculative`
and `draft_length` (on where it pays, off where it does not;
[benchmarks/record/benchmarks.md](../benchmarks/record/benchmarks.md#speculation-pairs-2026-10-05)). The
global `generation.speculative` applies to models without an entry. A
model with several draft variants (`qwen3.8-27b`: `mtp`, `dflash2`) runs
its default unless `--draft <variant>` or the entry's `generation.draft`
names another; `--draft` brings that variant's verdict over the entry's,
and `--speculative` or `--draft-length` still beat both. The depth cap is
never copied into an entry: the draft file in use brings its verdict's
unless a flag, the entry, or the global key sets one. Verdicts are measured
on the M4 Pro; on another machine `make spec-matrix` measures them again.

### `agent`

| Key | Default | Meaning |
| --- | --- | --- |
| `think` | `low` | the agent's reasoning effort |
| `fold_thinking` | `true` | start with reasoning folded (Tab unfolds) |
| `theme` | `gruvbox-dark` | the terminal palette |
| `instructions` | `auto` | the project file the agent reads: `auto` (`AGENTS.md`, then `CLAUDE.md`), `off`, or a path in the workspace |
| `thinking_budget` | `2048` | the most reasoning tokens a step spends at `low` before the engine closes the reasoning; `0` for no cap |
| `web` | `false` | offer `web_search` and `web_fetch`, and `web_context` when the service has it, served by `web.url` ([below](#web)); needs `web.url` |

### `decide`, `embed`, `speech`, `transcribe`, and `serve`

| Key | Default | Meaning |
| --- | --- | --- |
| `decide.model` | `laya`, the decision default | the decision model `nuclis decide` opens, and `nuclis serve` for a decision request that names none: a registry entry of kind `decision`, a decision catalogue name, or a directory. A text model is refused |
| `embed.model` | `embeddinggemma-2`, the embedding default | the embedding model `nuclis embed` opens: a registry entry of kind `embedding`, an embedding catalogue name, or a GGUF path. Another kind's name is refused |
| `speech.model` | `qwen3-tts-1.7b-customvoice`, the speech default | the speech model `nuclis speak` opens, and `POST /v1/audio/speech` for a request that names none: a registry entry of kind `speech`, a speech catalogue name (`qwen3-tts-1.7b-customvoice`, `qwen3-tts-0.6b-customvoice`), or (for `speak`) a checkpoint directory. Another kind's name is refused |
| `speech.voice` | `sohee` | the voice a `speak` or speech request that names none gets: on CustomVoice one of the model's speakers (Qwen's checkpoints have nine; a fine-tune may have its own), on a Base a saved voice (`nuclis voice list`); VoiceDesign ignores it |
| `transcribe.model` | `nemotron-asr-0.6b`, the transcription default | the transcription model `nuclis transcribe` opens, and the server's default: a registry entry of kind `transcription`, the catalogue name, or (for `transcribe`) a GGUF of either transcription model or a Nemotron ASR checkpoint directory |
| `serve.host` | `127.0.0.1` | an IP literal or `localhost`; beyond loopback the API is reachable from the network with no authentication. Flag `--host` |
| `serve.port` | `9000` | flag `--port` |
| `serve.log` | `true` | a line per request on stdout; `--quiet` turns it off |
| `serve.request_log` | `true` | the request log, two JSON lines a request under `~/.nuclis/logs/` ([api.md § The request log](api.md#the-request-log)); `--quiet` leaves it on |
| `serve.timeout` | `300` | seconds a request may wait for the GPU before `529 timeout` (a clef-flash request can hold it for minutes); flag `--timeout` |
| `serve.memory_bytes` | `null` | what every model `nuclis serve` keeps open may hold together, whatever their kind; null is physical memory less a third, at most 16 GiB. Flag `--memory <GiB>` ([api.md § Memory](api.md#memory)) |
| `serve.pin` | `[]` | models `nuclis serve` opens at start and its memory budget never closes, by name, any kind: a JSON list (`["gemma-4-e4b-qat", "qwen3-tts-1.7b-customvoice"]`) or one comma-separated string (what `nuclis config set serve.pin a,b` writes); at most 8. Flag `--pin`, repeated, replaces it ([api.md § Memory](api.md#memory)) |
| `serve.transcription_bytes` | `268435456` (256 MiB) | the largest upload `POST /v1/audio/transcriptions` takes, held in memory while it is transcribed: two hours of 16 kHz 16-bit mono WAV fit; past it `413 payload_too_large`. 1 byte to 4 GiB ([api-transcription.md § Transcription (files)](api-transcription.md#transcription-files)) |
| `serve.web` | `false` | run the hosted `web_search`, `web_fetch`, and `web_context` tool types a chat request asks for, through `web.url` ([api-chat.md § Hosted web tools](api-chat.md#hosted-web-tools)); off refuses them. Needs `web.url` |

### `web`

The search service behind the web tools: a separate program the user runs
on another host, speaking the contract in
[app/agent.md § 11](../app/agent.md#11-the-web-tools-a-hosts-search-service-opt-in). The tools
are off until a surface opts in, `agent.web` for the agent and `serve.web`
for the API; either one on without a URL is a load error. `nuclis serve
--web-url <url>` turns the API's on against a URL without the file (the
same rule as `web.url`), and `--no-web` turns them off whatever `serve.web`
says ([api-chat.md § Hosted web tools](api-chat.md#hosted-web-tools)).

| Key | Default | Meaning |
| --- | --- | --- |
| `web.url` | `null` | the service's base URL: `https`, or `http` on a loopback host for a local stand-in (`scripts/app/search-gateway-stub.py`); no credentials, query, or fragment |

`web_context` needs a service that offers `/v1/context`: the agent offers
it only when the service's health lists it at startup. Every limit, the
context's budget and the six billed calls a turn may make (uncached
searches, contexts, and fetches with a question), is a host constant, not
a key.

Turning a surface on sends what the model searches for and the URLs it
fetches to that service, which passes them to its search providers and the sites
([app/agent.md § 11](../app/agent.md#11-the-web-tools-a-hosts-search-service-opt-in)).

### `cache`

| Key | Default | Meaning |
| --- | --- | --- |
| `memory_bytes` | 4 GiB | the agent's saved model states kept in memory; `0` keeps none |
| `disk_bytes` | 8 GiB | the same under `~/.nuclis/cache/prefix/`; `0` disables it |

## Naming your models: the registry

`models` maps a name to a model, so `--model <name>` and `engine.model`
can use it. Entries are optional for index models (an index name works
without one) and are written by `config init`, `config sync`, and `model
pull --register`, never by `config set`.

| Field | Meaning |
| --- | --- |
| `repo` + `file` (+ `revision`) | a downloaded model in the layout `model pull` writes, `~/.nuclis/models/<repo>/<file>` |
| `path` | instead, a file anywhere (under `~/.nuclis/models` unless absolute) |
| `mmproj`, `draft` | companion files: the vision projector and the drafter (`mtp` is the old spelling of `draft`; `model ls`, `config show`, and `config sync` print a notice), relative to the model file's folder or absolute. A Qwen3.8 file without its own prediction block (Saluki) can name Qwen's `MTP/mtp-Qwen3.8-27B-Q4_0.gguf` from another repository's folder |
| `profile` | force a prompt profile (`qwen38`, `gemma4`, …) whatever the file's template |
| `ctx_size`, `generation`, `agent` | overrides that apply only while this model is in use; `null` means the global value. `generation.draft` names an index draft variant (`mtp`, `dflash2`) instead of the default |
| `kind` | `"decision"` for a decision model (`nuclis decide` opens it), `"embedding"` for an embedding model (`nuclis embed` opens it), `"speech"` for a speech model (`nuclis speak` opens it), `"transcription"` for a transcription model; text commands refuse all four |

- **Names** are 1..64 printable characters, no `/`, not ending in `.gguf`.
- **A registry name wins over a catalogue name** for `--model` and
  `engine.model`; `model pull` tries the catalogue first.
- **Entries pin no digest.** Pulling by entry name takes the Hub's.
- **A forced `profile`** runs a finetune converted with another revision of
  its family's template, which nuclis would otherwise refuse
  (`UnsupportedPromptTemplate`). The agent says so at startup, and the
  prompt is rendered the pinned way, not necessarily the file's own
  ([engine/prompt-profile.md](../engine/prompt-profile.md#evidence-and-reproduction)).
  `--prompt-profile` does the same for one run.

## Registering what is installed

`nuclis config init [--dry-run] [--json]` writes the file from what
`nuclis model ls` lists; `nuclis config sync [--prune] [--dry-run]
[--json]` brings an existing file up to date the same way:

- **Index models:** every installed verified chat model, default or
  extra, gets its index entry (repository, file, commit, companions, the
  index's speculation verdict). Preview and archived models and the other
  kinds need no entry: their names resolve through the index.
- **Skipped:** files an entry already locates, and companions (the files
  `model ls` lists under a model: by sidecar role, or a name carrying
  `mmproj`, `mtp`, or `dflash`). Every other skipped file is reported with
  its reason.
- **Judged**, for a file outside the index, as `nuclis model inspect` judges: an adapter for the
  architecture, every tensor in the executable set, the binding.
- **Named** after the repository's last path segment, lower-cased, `-gguf`
  dropped; a taken name gains the quantization, then a counter. Never a
  catalogue name.
- **Filled:** `repo`, `file`, and `revision` from the sidecar (or `path`
  without one); companions listed with the file as `mmproj` and `draft`; the
  family's `profile` when the template matches none (a finetune); the
  speculation verdict of the catalogue entry with the same architecture
  and, where the catalogue records one, the same layer count (a Gemma 4
  26B-A4B finetune takes the 26B-A4B's verdict, not the 12B's).
- **Refreshed**, by `sync`: an index entry's measured defaults
  (`generation.speculative` and `generation.draft_length` from the
  verdict of the draft it runs, `agent.think`, `agent.thinking_budget`)
  and its companions (`mmproj`, `draft`, when the index's file is on disk)
  are set to what the index says now, each change printed as `key old ->
  new`. A key the entry leaves `null` already follows the index and is not
  written. A per-model value set by hand in an index entry is overwritten
  the same way; `--dry-run` shows it first. An entry whose `revision` is
  not the index's is reported and left, since the files on disk are its
  revision.
- **Added**, by `sync`: keys of the schema the file lacks (a setting a
  newer nuclis introduced), at their defaults, outside `models`. A key the
  file has keeps its value.
- **Pruned**, with `sync --prune`: entries whose files are gone (the ones
  `model ls` lists without a file).
- `engine.model`: `init` keeps the default when it is installed and
  otherwise names the first installed chat model; `sync` never changes it
  and says so when it names a model that is not installed.
- `--dry-run` reports without writing. `config init --discover` is the
  old spelling of `config init` and prints a notice.

## Changing one setting

```sh
nuclis config set engine.model gemma-4-e4b-qat
nuclis config set generation.sampling.temperature 0.7
nuclis config set models.gemma-4-e4b-qat.ctx_size 32768
nuclis config set generation.sampling.top_k null     # clear an override
```

- The file's own text is edited, so your keys and their order survive.
- The result is validated before it is written; a refused value leaves the
  file as it was and names the key.
- `engine.model` must resolve to a file that exists.
- `models.<name>.<key>` needs an existing entry (create one with `model
  pull --register`).

## Seeing what is in effect

`nuclis config show [--json]` prints every key's effective value and its
source: `default`, `profile`, `file`, `model` (the registry entry), or
`flag`, one section per part of the file (`engine`, `generation`, …). Its
header names the model, how it resolved (registry entry, catalogue name,
or path), and its profile; after the sections come each registry entry's
own keys, as `models.<name>`.

The profile named there is the catalogue's, chosen without opening the
file. A run samples with the profile of the file it opens (chosen by its
template digest), so a Gemma file reached by path still gets Gemma's
defaults. Each command's own report (`generate --json`, `bench`) shows the
flags it ran with.

## Validation

- Unknown keys are rejected with their dotted path
  (`models.<name>.imatrix` included).
- Wrong types and values name the key and the accepted form; ranges are the
  flags' (context 1..131,072, tokens 1..16,384, sampling options as the
  sampler checks them).
- An entry must locate its model one way: `path`, or `repo` + `file`.
- The file is limited to 64 KiB.
- A `schema_version` other than 1 is an error that states the migration:
  move the file aside, run `config init`, copy your settings back. A new
  key with a default does not change the version.
