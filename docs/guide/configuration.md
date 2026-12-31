<!-- kind: guide -->
# Configuring nuclis

nuclis runs with no settings file. Every setting has a built-in default,
each catalogue model carries the defaults measured for it, and
`~/.nuclis/nuclis.json` holds only the keys you change. This guide shows
how a value is chosen, how to read and change one, and how to give one
model its own settings.

## The file

The file is `~/.nuclis/nuclis.json` (`$NUCLIS_HOME/nuclis.json` when
`NUCLIS_HOME`, an absolute path, is set). It is sparse: a missing file
and `{}` mean the same thing, built-in values everywhere. A file that
sets two keys is complete:

```json
{
  "engine": { "model": "qwen4-35b-a3b" },
  "agent": { "think": "medium" }
}
```

Rules the loader holds:

- An unknown key, a value of the wrong type, or an out-of-range value is
  an error that names the key; nothing runs on a file it refuses.
- `schema_version`, when present, is `1`; another version is refused.
- The file is at most 64 KiB.

Write the file with `nuclis config set` rather than by hand: it validates
before writing and keeps the file in schema order with only the keys you
set.

## Where a value comes from

Six layers, each overriding the one before:

| Layer | Where it lives | Example |
| --- | --- | --- |
| default | built into nuclis | `engine.ctx_size` 65536 |
| profile | the model's prompt profile | sampling temperature for its family |
| catalogue | the catalogue entry's measured defaults | `inkling-2-mini` drafts with DSpark |
| file | the top-level sections of `nuclis.json` | `generation.max_tokens` |
| model | `models.<name>` in `nuclis.json` | one model's context size |
| flag | the command line | `--ctx-size 16384` |

The model layer applies only to the model the command runs; the
catalogue layer only to a catalogue entry.

## Read the settings

```sh
nuclis config show
nuclis config show --json
```

`nuclis config show` prints the file's path and the model in effect,
whether it is a catalogue name, a registry entry, or a path, and its
profile. Every key follows with its effective value and the layer it came
from (`default`, `profile`, `catalogue`, `file`, `model`, or `flag`). The
file need not exist; the header says so.

`--json` gives one object: `path`, `found`, `config` (the file as
loaded), `effective` (every value, with `model_kind` and `profile`), and
`sources` (each key's layer), for a script.

## Change a setting

```sh
nuclis config set engine.model gemma-4-e4b-qat
nuclis config set generation.sampling.temperature 0.7
nuclis config set agent.think medium
nuclis config set serve.pin '["laya", "embeddinggemma-2"]'
nuclis config set generation.sampling.temperature null
```

The key is a dotted name. The value is read as JSON when it parses as
JSON and as a string otherwise, so `0.7`, `true`, and `["a"]` are typed and
`gemma-4-e4b-qat` needs no quotes. Token counts (`ctx_size`, `max_tokens`,
`thinking_budget`, `draft_max_depth`, and the matching CLI flags) also
accept binary `k`/`m` shorthands (`32k`, `64k`, `128k`, `256k`, `512k`),
and byte-limit keys (`cache.*_bytes`, `serve.*_bytes`) accept `k`/`m`/`g`
shorthands (`256m`, `4g`, `8g`), stored as canonical integers in
`nuclis.json`. `null` clears a key: the next layer down takes over, and a
section left empty is removed. A refused value leaves the file as it was.
`schema_version` and the `models` section itself are not set directly; set
a key inside a model entry instead.

## One model's settings

`models.<name>` overrides settings for one model, above the file's
top-level values and below flags. An entry holds `ctx_size`,
`kv_paging.*`, `profile`, `loras`, `generation.*`, and `agent.*`:

```sh
nuclis config set models.inkling-2-mini.ctx_size 16384
nuclis config set models.inkling-2-mini.generation.draft dspark
nuclis config set models.qwen4-35b-a3b.agent.think high
nuclis config set models.inkling-2-mini.loras style:0.8,tone
```

For a catalogue name, the first key set creates the entry. Clearing its
last key removes it. `generation.draft` picks among a catalogue model's
draft variants (for `inkling-2-mini`, `dspark`).

`loras` lists the [LoRA adapters](../engine/lora.md) the model opens
with, up to eight, applied in order. Each is a path, a file name under
`~/.nuclis/loras/`, or a Hub URL, with a scale that defaults to 1. In the
file, the list is an array:

```json
"models": {
  "inkling-2-mini": {
    "loras": [{ "path": "style", "scale": 0.8 }, { "path": "tone" }]
  }
}
```

`--lora` on the command line replaces the list for that run. A Hub adapter
is downloaded the first time a command opens the model. `/model` in the
chat and `nuclis serve` use only adapters already on disk.

### Models outside the catalogue

An entry with any other name is a registry entry: a model nuclis finds by
that name. It needs `path` (absolute, or under `~/.nuclis/models/`), or
`repo` and `file` (with optional `revision`, `mmproj`, and `draft`), but
not both. `nuclis model pull --register` writes one after a verified
download:

```sh
nuclis model pull unsloth/medgemma-2-E4B-it-GGUF \
    --file medgemma-2-E4B-it-UD-Q4_K_XL.gguf --register medic
nuclis config set models.medic.ctx_size 32768
nuclis agent --model medic
```

`nuclis config set` on a name with no entry, outside the catalogue, is an
error that points to `--register`. A name is non-empty, has no `/`, and
does not end in `.gguf`. `--profile` with `--register` forces the prompt
profile when the file's metadata does not settle it.

## Per-kind defaults

Each command reads the model of its kind: `engine.model` for `agent`,
`generate`, and the server's chat route; `decide.model`, `embed.model`,
`speech.model`, and `transcribe.model` for the others. `speech.voice` is
the default speaker. `--model` on a command overrides its kind's model
for that run.

## Long context and paged KV

By default `engine.kv_precision` is `f16` and `engine.kv_paging.mode` is
`off`. For 256K–512K contexts on unified memory:

- Set `engine.kv_precision` to `fp8_e4m3` (`--kv fp8_e4m3`) to halve KV
  memory across every chat family while keeping all KV in RAM.
- On Qwen4 and Inkling 2, enable `engine.kv_paging.mode` (or
  `models.<name>.kv_paging.mode`) as `ssd` (`--kv-paging ssd`) to hold a
  bounded GPU LRU page pool (`cache_mb`, default 1024 MiB) backed by
  ephemeral direct-I/O NVMe files under `$NUCLIS_HOME/cache/kv/`
  (immediately unlinked, zero leaks), or `memory` for in-RAM paging
  simulation. `read_target` tunes the per-layer adaptive cache bonus
  (default 24 blocks/step), `layer_grouped_prefill` (default `true`) avoids
  SSD read thrashing during long prompts, and `index_overlay` optionally
  mounts a safetensors `indexer.q_proj` file on Qwen4.

```sh
nuclis config set engine.kv_precision fp8_e4m3
nuclis config set models.qwen4-35b-a3b.ctx_size 524288
nuclis config set models.qwen4-35b-a3b.kv_paging.mode ssd
nuclis config set models.qwen4-35b-a3b.kv_paging.cache_mb 1024
```

See [long-context.md](long-context.md) for mode selection, pool sizing,
and 64K–512K measurements on 48 GB unified memory.

## The agent

`agent.think` sets the reasoning effort (`off`, `low`, `medium`,
`high`, `xhigh`), `agent.thinking_budget` caps the reasoning tokens of a turn
(0 to 16384), `agent.max_steps` bounds the tool calls of a turn, and
`agent.bash_timeout` sets the host wall-clock ceiling in seconds for one
`bash` call (default 300, max 900). `agent.sandbox` controls the Safe Auto
OS `bash` sandbox (`auto` default, `off` explicit opt-out for disposable
VMs).
`agent.instructions` is `auto` (read `AGENTS.md`, then `CLAUDE.md`, from
the working directory), `off`, or a path. `agent.skills` is `auto`
(discover skills from `.agents/skills` in the workspace then
`~/.agents/skills`), `global`, `project`, `off`, or a directory path;
`agent.skills_ignore` lists skill names to exclude when a global skills
directory is shared with other agents. `agent.fold_thinking` folds the
reasoning after each answer. [The agent](../app/agent.md) covers the
loop.

## Web tools

The agent and the server can search the web and read pages
(`web_search`, `web_fetch`, `web_context`) through a search service you
run or trust, such as [Holocron](https://github.com/tildaslashalef/holocron),
the one written for nuclis. They are off until a service is named:

```sh
nuclis config set web.url https://search.example.net
nuclis config set agent.web true
nuclis config set serve.web true
```

`web.url` is `https`; plain `http` is accepted only on a loopback
address. Turning `agent.web` or `serve.web` on without `web.url` is an
error. For one server run, `nuclis serve --web-url` names the service and
`nuclis serve --no-web` turns the tools off.

## The server and the cache

`serve.host` and `serve.port` set where `nuclis serve` listens
(127.0.0.1:9000). `serve.memory_bytes` caps the memory its open models
take (null: physical memory less a third, keeping at most 16 GiB back),
and `serve.pin` names models kept open. `serve.request_log` writes one
JSON line per request under `~/.nuclis/logs/`. [The API guide](api.md)
covers each.

`cache.memory_bytes` and `cache.disk_bytes` bound the agent's saved
model states in memory and on disk (`nuclis cache`); a disk budget of 0
turns the saved states off.

## Every setting

The keys, from the binary's own help:

<!-- gen:config-keys -->
```text
engine.*         model, backend, ctx_size, kv_precision, kv_paging.{mode,
                 cache_mb, read_target, index_overlay, layer_grouped_prefill}
generation.*     max_tokens, think, speculative, draft_length,
                 draft_max_depth, image_max_tokens, sampling.{temperature,
                 top_k, top_p, min_p, presence_penalty, repetition_penalty}
agent.*          think, fold_thinking, theme, instructions, skills,
                 skills_ignore, thinking_budget, max_steps, bash_timeout,
                 sandbox, web
decide.*         model
embed.*          model
speech.*         model, voice
transcribe.*     model
serve.*          host, port, log, request_log, timeout, memory_bytes, web,
                 pin, transcription_bytes
web.*            url
cache.*          memory_bytes, disk_bytes
models.<name>.*  Overrides for one model: ctx_size, kv_paging.*, profile,
                 loras ([{"path", "scale"}], or "a.gguf:0.5,b"), generation.*,
                 agent.*; generation.draft picks a catalogue model's draft
                 variant (inkling-2-mini: dspark). A name outside the
                 catalogue also needs path, or repo + file (+ revision,
                 mmproj, draft), which model pull --register writes.
A null sampling key takes the profile's value. agent.instructions is auto
(AGENTS.md then CLAUDE.md), off, or a path. agent.skills is auto
(.agents/skills then ~/.agents/skills), global, project, off, or a path;
agent.skills_ignore excludes shared skills by name. agent.sandbox is auto
(Safe Auto bash sandbox) or off.
```
<!-- /gen -->

Every built-in default, as a complete file would state it. A null
sampling key takes the profile's value; `null` for `serve.memory_bytes`
is the computed budget.

<!-- gen:config-init-example -->
```json
{
  "schema_version": 1,
  "engine": {
    "model": "qwen4-35b-a3b",
    "backend": "metal",
    "ctx_size": 65536,
    "kv_precision": "f16",
    "kv_paging": {
      "mode": "off",
      "cache_mb": 1024,
      "read_target": 24,
      "index_overlay": null,
      "layer_grouped_prefill": true
    }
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
    "skills": "auto",
    "skills_ignore": [],
    "thinking_budget": 2048,
    "max_steps": 64,
    "bash_timeout": 300,
    "sandbox": "auto",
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

Bounds the loader holds: `engine.kv_paging.cache_mb` 64 to 16384;
`engine.kv_paging.read_target` 1 to 512; `generation.max_tokens` 1 to
16384; `generation.image_max_tokens` 1 to 4096 or `auto`;
`agent.thinking_budget` 0 to 16384; `serve.port` 0 to 65535;
`agent.theme` `gruvbox-dark`. The host's own limits (output sizes, step
budgets, request sizes) are constants, not settings:
[the spec](../spec.md#8-host-limits).
