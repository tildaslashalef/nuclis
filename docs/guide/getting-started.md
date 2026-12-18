<!-- kind: guide -->
# Getting started

Build nuclis, fetch the models, and run each command once. No settings
file is needed at any point: every setting has a built-in default, and
[configuration](configuration.md) covers changing one.

## Build and install

nuclis builds from source. On macOS you need Apple Silicon, Zig 0.17.1
(`build.zig.zon` names the minimum), and the Command Line Tools
(`xcode-select --install`); Metal is on by default.

```sh
make build          # ./zig-out/bin/nuclis, ReleaseSafe, Metal on
make install        # the same binary into ~/.local/bin (PREFIX= moves it)
./zig-out/bin/nuclis --version
```

`nuclis --help` lists every command; `nuclis <command> --help` gives its
usage, options, examples, and notes. `nuclis completion fish` (or `bash`,
`zsh`) prints a completion script.

### Linux

`make build-linux` cross-compiles the CPU-only build for x86-64 Linux
(glibc 2.35, x86-64-v3) into `.zig-cache/linux/bin/nuclis`, Debug by
default (`LINUX_OPT=ReleaseFast` for speed). It runs every command on the
CPU executor, which is the engine's reference rather than a fast path:
the small models (`gemma-4-e4b-qat`, `laya`, `embeddinggemma-2`,
`nemotron-asr-0.6b`, `cohere-transcribe-2.0-nano`) are practical there,
the large ones are not.

## Where nuclis keeps things

Everything lives under `~/.nuclis`; set `NUCLIS_HOME` to an absolute path
to move it.

| Path | What it holds |
| --- | --- |
| `nuclis.json` | your settings, only the ones you change; absent until the first `nuclis config set` |
| `models/<owner>/<repo>/<file>` | model files, each with a `<file>.nuclis.json` sidecar naming its commit and digest |
| `loras/` | LoRA adapters; a Hub download as `<owner>/<repo>/<file>` with its sidecar |
| `agent/` | the agent's history, recorded sessions, and exports |
| `cache/prefix/` | the agent's saved model states (`nuclis cache`) |
| `voices/` | saved voices for speech (`nuclis voice`) |
| `logs/` | the server's daily request logs |

## Fetch models

The catalogue names one default model per kind (chat, decision,
embedding, speech, transcription) and the extras beside them;
[the catalogue](../models/catalogue.md) lists each entry, its files, and
its size.

```sh
nuclis model pull --full-catalogue       # pick in a checklist
nuclis model pull --catalogue            # each kind's default, about 26 GB
nuclis model pull --catalogue --extra    # every extra too, about 49 GB more
nuclis model pull inkling-2-mini --all   # one entry with its projector and drafter
```

`--full-catalogue` opens a checklist of the catalogue grouped by kind,
each kind's default ticked. Space toggles a row, Enter fetches what is
ticked, and Esc, `q`, or Ctrl-C leaves without fetching. The footer adds
up the ticked sizes against the free space on the disk; a choice larger
than the free space is refused before any download. The checklist needs a
terminal on both input and output; in a script, use `--catalogue` or name
the entries.

Every file is fetched over Xet, checked against the digest the catalogue
pins, and published atomically. A second pull of the same file downloads
nothing; `--force` fetches again. Ctrl-C stops a pull and removes the
partial file. `HF_TOKEN` is read only for gated repositories.

```sh
nuclis model ls                          # what is installed, by kind
nuclis model ls --available              # the whole index, pulled or not
nuclis model rm qwen4-35b-a3b --all      # a model and its companions
```

### Before a download: inspect

`nuclis model inspect` judges a Hub file from its headers alone, without
the weights: architecture, encodings, whether nuclis runs it, and the
memory each context length needs.

```sh
nuclis model inspect unsloth/medgemma-2-E4B-it-GGUF --file medgemma-2-E4B-it-UD-Q4_K_XL.gguf
nuclis model inspect qwen4-35b-a3b --context 32768,max
nuclis model inspect gemma-4-e4b-qat --pull     # judge, then fetch at the commit read
```

A file outside the catalogue is fetched by repository and file, and
`--register` gives it a name every command accepts:

```sh
nuclis model pull unsloth/medgemma-2-E4B-it-GGUF \
    --file medgemma-2-E4B-it-UD-Q4_K_XL.gguf --register medic
nuclis generate --model medic --prompt "What does an ACE inhibitor do?"
```

A file placed by hand under `~/.nuclis/models/` is matched to the index
with `nuclis model adopt <path>`.

## The commands

Every command takes `--model` (a catalogue name, a registered name, or a
path) and `--backend` (`metal` or `cpu`), and `--json` where its output is
data. Each model kind has its own default, so each command runs with no
flags.

### Chat and the agent

```sh
nuclis agent                                   # the chat, with tools, in this directory
nuclis agent -p "Why does the test in tests/ fail?"   # one task, printed, then exit
nuclis agent --continue                        # resume the last session here
nuclis generate --prompt "Explain mmap in two sentences."
nuclis generate --model gemma-4-e4b-qat --image photo.jpg --prompt "What is in this picture?"
nuclis generate --model gemma-4-e4b-qat --audio memo.wav --prompt "Summarize this."
```

`nuclis agent` works in the current directory: it reads and searches
files, edits them, and runs commands, within fixed step and output
bounds ([the agent](../app/agent.md)). `--think` sets the reasoning
effort, and sessions are kept under `~/.nuclis/agent/` (`nuclis agent ls`,
`nuclis agent rm`, `nuclis agent export`). `nuclis generate` writes one
completion and stops; `--speculative` turns on the model's drafter
([speculative decoding](../engine/speculative-decoding.md)).

### LoRA adapters

`--lora` opens a model with an adapter over its weights, in `agent`,
`generate`, `bench`, and `eval`. The value is a path, a file name under
`~/.nuclis/loras/`, or a Hub URL, with an optional `:<scale>` (default 1).
The flag repeats, for up to eight adapters applied in order:

```sh
nuclis generate --lora ./style.gguf:0.8 --prompt "Describe the sea."
nuclis agent --lora style --lora tone:0.5
nuclis generate --model qwen4-35b-a3b \
    --lora https://huggingface.co/<owner>/<repo>/blob/main/<file>.gguf \
    --prompt "Hello"
```

A Hub adapter is judged from its header against the model's architecture,
then downloaded once into `~/.nuclis/loras/<owner>/<repo>/`. Later runs
use the saved copy without a request. `nuclis model inspect <owner/repo>
--file <file>.gguf` judges one without downloading it, and
`models.<name>.loras` gives a model its adapters every time
([configuration](configuration.md#one-models-settings)). The format and
its limits are in [LoRA adapters](../engine/lora.md).

### Decisions and embeddings

```sh
nuclis decide --noul "Will they cancel?" --state "Refund me or I go."
nuclis decide --request ticket.json --json     # a full Jev request
nuclis embed "a cat" "a kitten" "a tax form"   # three vectors and their cosines
nuclis embed --image cat.jpg "a photo of a cat"
```

`nuclis decide` answers typed questions (yes or no, a choice, a level)
about text or JSON in one pass of [Laya](../models/laya.md); `--explain`
shows the scores. `nuclis embed` prints a vector from
[EmbeddingGemma 2](../models/embeddinggemma.md) for text, an image, or
audio, in one shared space.

### Speech and transcription

```sh
nuclis speak "Good morning. The build is green." -o morning.wav
nuclis speak --instruct "Whisper." "Good night." -o night.wav
nuclis voice add anna anna.m4a --text "Hello, it's Anna."
nuclis transcribe memo.m4a
nuclis transcribe talk.wav --stream --lookahead 0      # partials as they come
nuclis transcribe call.m4a --model cohere-transcribe-2.0-nano --language ja
```

`nuclis speak` runs [Qwen3-TTS CustomVoice](../models/qwen3-tts.md): nine
built-in voices, each taking a direction through `--instruct`.
`nuclis voice` saves a clip for the Base checkpoint to clone.
`nuclis transcribe` runs [Nemotron ASR](../models/nemotron-asr.md) by
default, chunk by chunk with `--stream`, and
[Cohere Transcribe](../models/cohere-transcribe.md) for whole recordings
in 14 languages; `--format srt` writes subtitles.

### The server

```sh
nuclis serve                                   # 127.0.0.1:9000
curl -s localhost:9000/v1/health
```

`nuclis serve` keeps the models open behind a local HTTP API: chat
completions, decisions, embeddings, speech, and transcription, file and
live. [The API guide](api.md) covers it.

### The rest

| Command | What it does |
| --- | --- |
| `nuclis tokenize` | the tokens a prompt renders to, under a profile |
| `nuclis inspect` | a local file's header, tensors, and memory per context |
| `nuclis validate` | load a model and check its tensors against its adapter |
| `nuclis eval` | perplexity over a text file ([verification](verification.md#evaluation)) |
| `nuclis bench` | prefill and decode speed of one model ([benchmarking](benchmarking.md)) |
| `nuclis cache` | the agent's saved model states, and `nuclis cache clear` |
| `nuclis config` | `show` every setting and its source, `set` one ([configuration](configuration.md)) |

## Where to go next

- [Configuration](configuration.md): the settings file and per-model
  overrides.
- [The API](api.md): `nuclis serve` from another program.
- [The catalogue](../models/catalogue.md): every model, its files, and its
  defaults.
- [Development](development.md): building, testing, and changing nuclis.
