<!-- kind: reference -->
# Nemotron 3.5 ASR streaming 0.6B

[Nemotron 3.5 ASR streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
(NVIDIA, OpenMDW-1.1) is a streaming speech recognizer, kind
`transcription`: 16 kHz mono audio in, punctuated and capitalized text out,
with word times, in 40 locales. It is the default transcription model:
`nuclis transcribe`, and the file route and the live WebSocket route of
`nuclis serve` ([api.md](../guide/api.md#live-transcription)).

Catalogue entry `nemotron-asr-0.6b`: the Q8_0 file of
[handy-computer's GGUF conversion](https://huggingface.co/handy-computer/nemotron-3.5-asr-streaming-0.6b-gguf),
751,094,240 B, revision and digest in `app/catalog.json`
([catalogue.md](catalogue.md)). One file holds the weights, the language
prompts, and the tokenizer; a checkpoint directory is refused, naming the
pull that fetches the GGUF.

## Architecture and numerical contract

`encoder.Config.nemotron` and `rnnt.Config.nemotron` are the one
configuration nuclis runs; `bind` checks the file's metadata against them.

| Part | What it is |
| --- | --- |
| Front end | `mel.Spec.nemotron`: pre-emphasis 0.97; 512-point FFT of a symmetric Hann 400 centred in 512, hop 160; power spectrum; 128 Slaney-scale, Slaney-normed mel bins over 0–8 kHz; `log(m + 2⁻²⁴)`; `⌊L/160⌋` frames, the last zeroed; no normalization, no dither |
| Subsampling | three 3×3 stride-2 convolutions of 256 channels, causal on time and frequency (`dw_striding`), flattened channel-major (256 × 17), then 4352 → 1024: one row per 80 ms (`rnnt.seconds_per_row`) |
| Encoder | 24 FastConformer blocks, width 1024, FFN 4096 SiLU in two macaron halves, 8 heads of 128, no matrix biases, LayerNorm ε 1e-5 (`encoder.epsilon`), a final `norm_out` per block |
| Attention | Transformer-XL relative attention with untied `bias_u`/`bias_v` and an interleaved sin/cos table; a chunked mask: chunks of `r + 1` rows, each seeing its chunk and the `left` = 56 rows before it, the same mask whole or streamed |
| Convolution module | GLU (2048 → 1024), causal depthwise kernel 9, LayerNorm, SiLU, pointwise |
| Language prompt | after the encoder, per row: `[h ; onehot₁₂₈(p)]` → 2048 ReLU → 1024 (`Encoder.applyPrompt`); touches no encoder state |
| Transducer | RNN-T: `encoder_projector` 1024 → 640, a 2-layer LSTM of 640 over a 13,088-row embedding (the blank, 13087, a zero row), joint `head · relu(e + g)` over 13,088 outputs, greedy |

**Lookahead** r is 0, 3 (the default), 6, or 13 rows (`max_lookahead`),
80–1,120 ms of latency; the model has no full-context mode, and r = 1 is
absent because `supported_num_lookahead_tokens` is `[3, 0, 6, 13]`. An
`encoder.Stream` carries per block the last 56 keys and values and the
last 8 GLU rows, one input row per subsampling convolution, the open mel
frames, and the LSTM state. Chunked equals whole-clip at the same r:
`Stream.finish` ends as a whole-clip pass ends (zero samples, one zero row
of right padding per convolution, attention over valid rows), so a whole
clip is one stream fed at once. A chunk reads only the
`Config.positions` (83) relative positions it can see, so no input is too
long for the encoder.

**Greedy decoding** (`rnnt.Decoder`) is the authors' loop: a blank
advances the row, and the tenth symbol on one row (`max_symbols`) forces
an advance. One nuclis rule: a token that starts a word (its piece begins
with `▁`), emitted again on the row that just emitted it, ends the row as
a blank would (`Weights.endsRow`).

## Files and encodings

The GGUF says `general.architecture = "parakeet"` and
`stt.variant = "nemotron-3.5-asr-streaming-0.6b"`: 653 tensors and 68
metadata keys. The file holds no symbols-per-row cap and no mel bank;
both are the published model's, in `rnnt.Config.nemotron` and
`mel.Spec.nemotron`. A `parakeet` file of another network is refused with
what refuses it named.

| File | Tensors by encoding | |
| --- | --- | --- |
| `…-Q8_0.gguf` | 227 Q8_0, 48 F16 (the pointwise convolutions), 378 F32 | the catalogue's |
| `…-F16.gguf` | 275 F16, 378 F32 | by path |
| `…-F32.gguf` | 653 F32 | by path |

The weights are the mapped file's bytes, on the CPU and on Metal, each
matrix in its encoding. `stt.frontend.dither` (1e-5) is a training aid:
nuclis adds none.

**Tokenizer**: decode only, a piece table of 13,088 pieces, `Metaspace`
([tokenizer.md § Decode-only piece tables](../engine/tokenizer.md#decode-only-piece-tables)),
read lazily by `bind.readTable`. The last piece, 13087, is the blank; the
language tags are stripped from the text by id (`rnnt.languageTag`) and
reported beside it.

## Languages and phrases

No chat profile. The language prompt is an id of `prompt_dictionary`
(`bind.readPrompts`, `Model.promptId`): `--language` takes a locale such
as `en-US` or `de-DE`; the default is `auto`, under which the model emits
a language tag after terminal punctuation. A fixed locale transcribes its
own language and returns nothing for most others.

**Several languages.** `--language de-DE,ar,en-US,auto` takes up to
`max_languages` = 4 prompts for one encoder pass, then per language the
prompt block, the projector, and its own `Decoder`
(`Transcriber.setLanguages`; `Model.languages` refuses an unknown,
duplicate, or fifth locale, and `auto` anywhere but last). List order is
priority: within an open stretch the earliest listed language that wrote
text keeps it unless a later one out-covers it by at least 3/2 as many
text rows and at least 3 more (`coverage_num`/`coverage_den`,
`coverage_min_diff`; or 2 more across distinct scripts such as Latin vs
Arabic, `cross_script_min_diff`, plus an acoustic log-probability
tie-breaker on short unboosted cross-script replies of at most 4 rows).
`auto` is the fallback: chosen when no listed language wrote text, or when
it out-covers the incumbent by the same margin in the same script
(`scriptOf`). The `Arbiter` replays row by row, so the choice is
independent of push size. A stretch settles `choose_again_rows` = 13 rows
(1.04 s) after the chosen language's last text (`Transcriber.settled`,
`Transcriber.settledRows`); each language's next stretch begins `echo_rows`
= 4 rows past the last text. For mid-utterance code-switching (e.g.
English/Arabic in one sentence), if the incumbent goes silent for
`switch_gap_rows` = 4 rows (320 ms) while another language that did not
overlap its stretch writes at least `switch_min_rows` = 2 rows past it,
the incumbent settles without losing its words and hands off immediately.
Each multi-language decoder resets its own LSTM after `choose_again_rows`
consecutive blank rows so stale context from another language does not
suppress words after a switch. Opt-in `Transcriber.alternatives` returns
every listed language's reading (`--alternatives`).

**Phrase boosting** (`--phrase`, at most `max_phrases` = 64 of at most 48
bytes; `boost.zig`). A phrase is matched as text against the pieces the
decoder may emit next, so every segmentation counts; a piece that starts
a phrase gets `default_bonus` 2 added to its logit, one that continues it
`default_follow` 6, and the argmax is taken over the plain logits and
those candidates (`boost.State.choose`). Decoding without phrases is
unchanged; CPU and Metal share `Decoder.choose`.

## Engines

`nuclis transcribe` runs on Metal by default when built with it, and on
the CPU reference with `--backend cpu`; both give the same tokens. On
Metal (`gpu.Plan`, `gpu.Stream`) the front end and the LSTM
(`rnnt.Decoder.predict`) stay on the host; the subsampling, the 24
blocks, the prompt block, the projector, and the joint run on the device.
A chunk's few rows go through `asrMatmulRows`, a batch's (up to
`max_rows` = 128) through the tile; a push is one command buffer, each
token adding one. A file is decoded and fed in pieces, so a recording of
any length holds no decoded samples. State lives as long as the
utterance: the live route clears it after each final transcript and on
`reset`.

## Code map

`inference/src/families/nemotron_asr/`, implementing
`kinds/transcription.zig`:

| File | Holds |
| --- | --- |
| `model.zig` | `Model.open`, `Model.openMetal`, `Transcriber` (`push`, `finish`, `reset`, `setLanguages`, `setBeam`, `setLookahead`, `setBoost`, `alternatives`), `Arbiter` |
| `bind.zig` | `bind`, `bindDiagnosed`, `encoderWeights`, `transducerWeights`, `readPrompts`, `readTable` |
| `encoder.zig` | `Config.nemotron`, `Encoder`, `Stream`, `FrontEnd` (CPU reference) |
| `rnnt.zig` | `Config.nemotron`, `Decoder`, `Weights.endsRow`, `languageTag` |
| `beam.zig` | `Beam`, `max_beam` (time-synchronous RNN-T beam search) |
| `boost.zig` | `Boost`, `State` (case-insensitive phrase boosting, completion-safe in beam search) |
| `gpu.zig` | `Plan`, `Stream` on Metal |
| `verify.zon` | the gates below |

## Verification

<!-- gen:gates:nemotron_asr -->
| Gate | Template | Tier | Model |
| --- | --- | --- | --- |
| `nemotron_asr-exact-cpu-trace` | `exact` | `full` | `nemotron-asr-0.6b` |
| `nemotron_asr-exact-metal-trace` | `exact` | `fast` | `nemotron-asr-0.6b` |
| `nemotron_asr-exact-metal-file-route` | `exact` | `fast` | `nemotron-asr-0.6b` |
| `nemotron_asr-exact-metal-stream-route` | `exact` | `fast` | `nemotron-asr-0.6b` |
| `nemotron_asr-exact-metal-languages` | `exact` | `fast` | `nemotron-asr-0.6b` |
<!-- /gen -->

Run them with `make verify NAME=nemotron_asr-*`, or every tier with
`make verify-all`. What each holds:

- **trace**: the Q8_0 file against the trace pinned from NVIDIA's F32
  checkpoint under the authors' code (two clips, lookaheads 0 and 3): the
  front end tightly, since no weight touches it, the texts exactly; the
  authors' chunks as a stream equal to one pass bit for bit; each step's
  largest logits within 7.5e-5 of the file's own pinned CPU run
  (`fixtures/nemotron_asr/q8_0.json`). On Metal every number is held to a
  CPU run of the same file (stages 1.5e-5, projector rows and logits
  4e-5); this gate is the family's representative.
- **file-route**: every corpus clip through `POST /v1/audio/transcriptions`
  equal to `nuclis transcribe --json` on Metal, byte for byte.
- **stream-route**: four corpus clips over the live WebSocket at three
  times real time, every final equal to the command's.
- **languages**: pinned fixtures joined with silence under several
  languages, streamed equal to pieced on Metal and the CPU, and the listed
  order deciding the reading.

Traces live under `fixtures/nemotron_asr/` (`librispeech/`, `fleurs-de/`,
`index.json`); the binding's tests read the Q8_0 inventory in
`inference/src/families/nemotron_asr/fixtures/`. Word error rates and
speed are the benchmark driver's, not gates: [benchmarks.md](../benchmarks.md).

## Key decisions

- **The GGUF only.** One file with its prompts and tokenizer; the
  safetensors checkpoint is refused.
- **Every input is a stream.** A whole clip is one stream fed at once, so
  whole and streamed give the same tokens on the CPU.
- **The repeated-word rule** keeps a word-start piece from repeating on
  the row that emitted it.
- **Language arbitration**: coverage of text rows with mid-utterance
  code-switch handoff and cross-script short-reply confidence tie-breaking
  (disabled whenever phrase boosting touched either stretch, so boosting
  never penalizes a language).

## Known limits

- A short word after silence ("Hey" after seconds of digital zeros) is
  held or lost: its first piece comes within 0.5–2 logits of the blank.
  It matches the trace, so it is the model's behaviour.
- A change of language in one stream loses words at the switch.
- A tag appears under an explicit language too, the prompt's own locale;
  `<sl-SL>` has no prompt key, and `mt-MT` has a prompt but no tag.
- At real time the r = 3 chunk is many small dispatches, and the GPU
  clocks down between chunks.
- On Metal a whole clip and the same clip streamed are not bit for bit
  equal (a batch takes the tile, a chunk the few-rows product); both match
  the trace's tokens.
- A short name said into the word before it may not be lifted by greedy
  decoding (`beam = 1`); raise `--beam` / `beam` (e.g. `4`) for beam
  search with completion-safe phrase boosting.
