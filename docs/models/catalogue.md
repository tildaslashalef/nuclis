<!-- kind: reference -->
# The catalogue

The catalogue is the set of model artifacts nuclis can pull, verify, and
run by name. It is one table, `artifacts` in `app/catalog.zig`, of one type
(`catalog.Artifact`); everything nuclis means by *supported* is a row of
it. Each family's architecture and gates are on its card
([§ The families](#the-families)).

## The entries

nuclis 1.0 pins nine artifacts across five kinds. Each kind has exactly
one `default`, the model its command opens when nothing names another.

<!-- gen:catalogue -->
| Name | Kind | Role | Support | Encoding | Main file |
| --- | --- | --- | --- | --- | --- |
| `gemma-4-e4b-qat` | generation | extra | verified | Q4_0 (QAT) | 4.22 GB |
| `medgemma-2-e4b` | generation | extra | verified | UD-Q4_K_XL | 5.13 GB |
| `inkling-2-mini` | generation | default | verified | UD-Q4_K_XL | 17.63 GB |
| `qwen4-35b-a3b` | generation | extra | verified | UD-Q4_K_XL | 36.24 GB |
| `laya` | decision | default | verified | F16 | 842.6 MB |
| `embeddinggemma-2` | embedding | default | verified | Q8_0 | 309.9 MB |
| `qwen3-tts-1.7b-customvoice` | speech | default | verified | BF16 | 3.83 GB |
| `nemotron-asr-0.6b` | transcription | default | verified | Q8_0 | 751.1 MB |
| `cohere-transcribe-2.0-nano` | transcription | extra | verified | Q8_0 | 527.8 MB |
<!-- /gen -->

### Chat (`generation`)

Opened by `nuclis generate`, `nuclis agent`, and the server's chat
routes. The kind's tag in files is `generation`; `nuclis
model ls` prints it as "chat". Every chat entry pins its prompt profile
(`Defaults.profile`), a comptime check.

| Entry | Family | Companions |
| --- | --- | --- |
| `inkling-2-mini` (default) | [inkling2.md](inkling2.md): looped mixture of experts, 24 stored blocks run as 48 | `mmproj` (image input), `draft` variant `dspark` |
| `qwen4-35b-a3b` | [qwen4.md](qwen4.md): hybrid mixture of experts, 3B of 35B active, two GGUF shards | `mmproj` ([qwen3vl.md](qwen3vl.md)); its drafter is the prediction block inside the main file |
| `gemma-4-e4b-qat` | [gemma4.md](gemma4.md): on-device E4B, quantization-aware trained to Q4_0 | `mmproj` (image and audio input), `draft` (an MTP head) |
| `medgemma-2-e4b` | [gemma4.md](gemma4.md): Google's medical fine-tune of the E4B (`base` `google/medgemma-2-E4B-it`) | `mmproj` (image and audio input) |

`inkling-2-mini` is the default, so `engine.model` names it when the
configuration does not. The two E4B entries carry the `hears` trait: their
projector holds an audio encoder as well as the vision tower
([engine/audio.md](../engine/audio.md)). Image input in general is
[engine/vision.md](../engine/vision.md).

### Decision

`laya` ([laya.md](laya.md)): a ModernBERT-large encoder with a
typed-decision head, as F16 safetensors with four named support files
(`encoder/config.json`, `rl_agent_config.json`, and the tokenizer pair).
Only `nuclis decide` and `POST /v1/decisions` open it; `decide.model`
defaults to it.

### Embedding

`embeddinggemma-2` ([embeddinggemma.md](embeddinggemma.md)): the Q8_0
text model, and with its BF16 `mmproj` the vision and audio encoders, into
one vector space. Only `nuclis embed` and `POST /v1/embeddings` open it;
`embed.model` defaults to it.

### Speech

`qwen3-tts-1.7b-customvoice` ([qwen3-tts.md](qwen3-tts.md)): the BF16
talker and its F32 codec (`speech_tokenizer/model.safetensors`, role
`codec`, pulled with the main file), nine built-in speakers that take a
delivery instruction. Only `nuclis speak` and the speech route open it;
`speech.model` defaults to it.

The family's other two 1.7B checkpoints run through the same code and are
kept out of the table:

| Checkpoint | Hub repository | Voice |
| --- | --- | --- |
| Qwen3-TTS 1.7B Base | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | a saved voice, cloned from a clip (`nuclis voice add`) |
| Qwen3-TTS 1.7B VoiceDesign | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | the instruction describes the voice |

Each is reached by path or by a registry entry:
`nuclis model pull <owner/repo> --file model.safetensors --register <name>`
takes the weights and their support files and writes a `"kind": "speech"`
entry once the `config.json` parses as `nuclis speak` parses it; the codec
is the separate pull `--file speech_tokenizer/model.safetensors`, and
`nuclis speak --model <name>` then opens it. The voice mode
is `config.json`'s `tts_model_type` (`catalog.SpeechMode`). Neither is
pinned, so neither is *supported* in the sense below.

### Transcription

Opened by `nuclis transcribe` and the transcription routes; each is one
GGUF holding encoder, decoder, and tokenizer, and its
`general.architecture` says which engine runs it.

| Entry | Architecture | Card | What it is for |
| --- | --- | --- | --- |
| `nemotron-asr-0.6b` (default) | `parakeet` | [nemotron-asr.md](nemotron-asr.md) | streaming recognition with punctuation and word times |
| `cohere-transcribe-2.0-nano` | `cohere_v2` | [cohere-transcribe.md](cohere-transcribe.md) | 14 languages, language detection, whole recordings |

A GGUF of another architecture, or a `parakeet` file of another network,
is refused by name by `transcribe`, `--register`, and the server.

## The families

Each runnable family lives in `inference/src/families/<name>/` with a
`verify.zon` of its gates and a card here:

| Family directory | Card | Catalogue entries |
| --- | --- | --- |
| `gemma4` | [gemma4.md](gemma4.md) | `gemma-4-e4b-qat`, `medgemma-2-e4b` |
| `inkling2` | [inkling2.md](inkling2.md) | `inkling-2-mini` |
| `qwen4` | [qwen4.md](qwen4.md) | `qwen4-35b-a3b` |
| `qwen3vl` | [qwen3vl.md](qwen3vl.md) | the vision projector of `qwen4-35b-a3b` |
| `laya` | [laya.md](laya.md) | `laya` |
| `embeddinggemma` | [embeddinggemma.md](embeddinggemma.md) | `embeddinggemma-2` |
| `qwen3_tts` | [qwen3-tts.md](qwen3-tts.md) | `qwen3-tts-1.7b-customvoice`; Base and VoiceDesign by path |
| `nemotron_asr` | [nemotron-asr.md](nemotron-asr.md) | `nemotron-asr-0.6b` |
| `cohere_transcribe` | [cohere-transcribe.md](cohere-transcribe.md) | `cohere-transcribe-2.0-nano` |

## How an entry is built

An `Artifact` has a `name` after the model, never the quantization (a
re-pin edits a row instead of renaming it in every configuration), a
`title`, a `kind`, a `role`, a `support`, a `summary` of at most 90 bytes,
a `base` when it is a fine-tune, the Hub `repo` and the 40-character
`revision` every digest was read at, the main file's
`general.architecture`, and its `files`.

- **Files.** The main file first (or a contiguous
  `-NNNNN-of-MMMMM.gguf` shard set, as `qwen4-35b-a3b`'s two shards),
  then companions by role: `mmproj` for image (and audio) input, `draft`
  for speculative decoding, `codec` for a speech model. Each is pinned by
  path, size, and SHA-256; plain git files beside safetensors weights
  (configuration, tokenizer) are listed by name in `support`, since the
  Hub gives them blob ids, not SHA-256.
- **Role.** `default` or `extra`. A comptime check fails the build on a
  kind with no default or two, and on a default that is not `verified`.
  `catalog.defaultFor` reads the default at compile time, so the
  configuration's per-kind key (`engine.model`, `decide.model`,
  `embed.model`, `speech.model`, `transcribe.model`) and the table cannot
  disagree.
- **Support.** `verified`: every release runs its gates. `preview`: gated,
  but resting on something still moving; it names a `reason`, printed on
  stderr when it runs, and what promotes it. `archived`: pulls, verifies,
  and runs by name, never pulled by `--catalogue`, with no gate required.
  Every 1.0 entry is `verified`.
- **Defaults.** The prompt profile forced at open, the draft variant when
  several exist, and the agent's effort and thinking budget; each
  non-trivial value cites the measurement that chose it.
- **Verdicts.** A drafter's measured verdict: on or off, its draft length,
  the context depth past which drafting stops paying (`max_depth`), and
  its chain stop. `inkling-2-mini`'s `dspark` drafts 3 to 32,768;
  `gemma-4-e4b-qat`'s MTP head drafts 6 to 32,768; `qwen4-35b-a3b`'s
  in-file prediction block drafts 2 at any depth
  ([engine/speculative-decoding.md](../engine/speculative-decoding.md)).
- **Traits.** Per-kind facts: a chat entry's block count, `hears` for a
  projector with an audio encoder, a speech entry's speakers and whether
  it takes an instruction.

## Getting the models

<!-- gen:cli-synopsis:model -->
```text
nuclis model ls [-l] [--available [--all]] [--json]
nuclis model pull <name> [--with mmproj,draft[=<v>] | --all [--variants]]
[--force] [--json]
nuclis model pull --catalogue [--extra] [--force] [--json]
nuclis model pull --full-catalogue [--force]
nuclis model pull <owner/repo> [--file <name>] [--revision <rev>] [--role <r>]
[--register <name> [--profile <p>]] [--force] [--json]
nuclis model inspect <name|hub-url> [--metadata] [--tensors] [--tensor <name>]
[--against <ref>] [--layout] [--context <lengths>]
[--pull [pull's flags]] [--json]
nuclis model inspect <owner/repo> --file <name> [--revision <rev>]
[same flags]
nuclis model adopt <path> [--force] [--json]
nuclis model rm <name> [--with mmproj,draft | --all] [--json]
```
<!-- /gen -->

- `nuclis model pull <name>` fetches one entry's main file and what is
  always pulled with it (a codec); `--with mmproj,draft` or `--all` adds
  companions, `--all --variants` every draft variant.
- `nuclis model pull --catalogue` fetches every default with its
  companions, so one command sets a machine up; `--extra` adds every extra
  that is not archived. The plan prints first; an entry that fails is
  reported and the rest continue.
- `nuclis model pull --full-catalogue` opens a checklist of every entry
  that is not archived, grouped by kind with each kind's default ticked,
  and shows the free space beside the total; the ticked entries pull as
  `--catalogue` pulls its own. It needs a terminal on stdin and stdout
  (`PickerRequiresTerminal` otherwise); a cancel or an empty choice
  fetches nothing.
- Every digest is checked against the table; a file that differs fails
  the pull (`CatalogMismatch`).
- `nuclis model ls` lists what is installed, grouped by kind;
  `--available` lists the table with each kind's default first, `-l` the
  files, sizes, commits, and status. Status (`present`, `absent`,
  `mismatch`, `unverified`) is read from sidecars, never by hashing.

## On disk

Files land at `<root>/models/<owner>/<repo>/<path>` (`~/.nuclis/models` by
default), the Hub path without the commit, the repository's own
subdirectories kept (`MTP/`, `speech_tokenizer/`). Beside each verified
file sits `<file>.nuclis.json`, its provenance sidecar (`registry.Sidecar`,
schema 2): `repo`, `file`, the resolved 40-character `revision`, `sha256`,
`size`, `role` (`main`, `mmproj`, `draft`, `imatrix`, `support`, or
`codec`), the `artifact` and `variant` it belongs to, `downloaded_at` or
`adopted_at`, `git_blob` for a plain git file, and `nuclis_version`. A
sidecar is written only after the file verified, so its presence means
the bytes were checked. `nuclis model adopt <path>` hashes a file placed
by hand and writes the sidecar a pull would have.

## The table as data

`app/catalog.json` is the table rendered as JSON (`schema_version` 2), for
the gate runner and the benchmark driver, which import none of nuclis.
`make index` rewrites it after an edit to `app/catalog.zig`, and the unit
test `app/catalog.json is the table` fails until it does. `make gen` runs
`make index` and rewrites this page's generated blocks with the rest.

## Adding or changing an entry

A new family, a new release of one, or a new drafter starts at the guide
for adding a model, `docs/guide/adding-a-model.md`. A re-pin edits the row's
`revision`, sizes, and digests from `nuclis model inspect <owner/repo>
--file <name>`, then `make index`, then the family's gates
(`make verify`). Nothing is requantized: a file whose tensors fall outside
its adapter's encodings is refused ([engine/quantization.md](../engine/quantization.md)).
