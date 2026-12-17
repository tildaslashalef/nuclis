<!-- kind: reference -->
# Cohere Transcribe 2.0 Nano

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Cohere, Apache-2.0) is a speech recognizer for whole recordings, kind
`transcription`: 16 kHz mono audio in, punctuated text out, in 14
languages (Arabic, Chinese, Dutch, English, French, German, Greek,
Italian, Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese), with
language detection, a verbatim or a clean transcript, and word times to
10 ms by forced alignment. It is the extra transcription model beside the
default, [Nemotron 3.5 ASR](nemotron-asr.md); unlike Nemotron it does not
stream. It runs on Metal and on the CPU reference.

Catalogue entry `cohere-transcribe-2.0-nano`: the Q8_0 file of
`handy-computer/cohere-transcribe-2.0-nano-gguf`, 527,797,280 B, revision
and digest in `app/catalog.json` ([catalogue.md](catalogue.md)).

## Architecture and numerical contract

The constants are `bind.zig`'s; `bind` checks every metadata key the
forward pass depends on against them.

| Part | What it is |
| --- | --- |
| Front end | `mel.Spec.cohere`, Nemotron's log-mel (pre-emphasis 0.97; 512-point FFT of a symmetric Hann 400 centred in 512, hop 160; power; 128 Slaney mels over 0–8 kHz; `log(m + 2⁻²⁴)`), `⌊L/160⌋` valid frames, then each mel bin normalized over the valid frames: `(x − μ)/(σ + 10⁻⁵)`, σ from the unbiased variance |
| Subsampling | dw-striding ×8: a 3×3 stride-2 convolution 1 → 256, SiLU, then twice a depthwise 3×3 stride 2 and a pointwise 256 → 256, SiLU; flattened channel-major (256 × 16), then 4096 → 768 with a bias: one row per 80 ms |
| Encoder | 24 Conformer blocks, width 768: ½ SwiGLU FFN (2,304, biases), attention, convolution module, ½ SwiGLU FFN, each pre-RMSNorm (ε 2.44 · 10⁻¹⁰) and residual; a final RMSNorm |
| Attention | 8 heads of 96, bidirectional over the chunk; per-head RMS norms on q and k, then NeoX RoPE (θ 10⁴) from row 0; scale 96⁻½; an output bias |
| Convolution module | pointwise 768 → 1536 and GLU, depthwise kernel 9 centred, BatchNorm with its running statistics (ε 10⁻⁵), SiLU, pointwise 768 → 768, all with biases |
| Projector | 768 → 1024, no bias: the rows the decoder cross-attends to |
| Decoder | 4 pre-RMSNorm layers, width 1024: causal self-attention (8 query and 4 KV heads of 128, per-head q/k norms, NeoX RoPE θ 10⁴), cross-attention (8 heads of 128, per-head q/k norms, no RoPE), SwiGLU 3,072 without biases; a final RMSNorm and the tied 16,384-token head |
| Timestamp heads | a CTC head (768 → 14,965, the blank last) on block 8's rows; a boundary head over block 18's rows and the mel frames: 768 → 256 plus 8 learned sub-frame rows, a 5-tap convolution of the mels, 4 blocks of GroupNorm, a dilated 5-tap convolution (dilations 1, 2, 4, 8), GELU and a pointwise convolution, then word-start and word-end logits per 10 ms frame |

The authors pad a clip by one zeroed frame and mask what lies past its
valid frames; the masked positions read as the zeros a convolution pads
with, so the encoder runs on the valid frames alone and gives the same
valid rows.

**Decoding** is greedy from a six-token prompt to `<|endoftext|>`
(`eos_token` 3), at most `max_tokens` = 512 with the prompt.
`Decoder.start` computes a chunk's cross-attention keys and values once;
`Decoder.feed` takes one token at the next position.

**Long audio** (`split`): a recording over 35 s (`chunk_samples`) is cut
into chunks of at most 35 s, each ending at the start of the quietest
100 ms window (`energy_window`) in its last 5 s (`boundary_samples`; the
final window is not scanned). Each chunk is transcribed alone and the
texts are joined with a space, or with none in Chinese and Japanese.

## Word times

With `--segments`, or `--format srt` or `vtt` (only then do the heads
run), each chunk's text is aligned to its audio as the authors' processor
does it (`align.zig`, `heads.Timing.alignText`):

1. The text is split at white space; Chinese and Japanese (by the
   prompt's language, or by the text's letters under `auto`,
   `mostlyChineseOrJapanese`) into the decoder's BPE pieces, each timed
   alone.
2. A word's CTC labels (`Labeler`) are the BPE pieces of the word
   normalized and case-folded ("ß" to "ss"), ordinals, raised and lowered
   digits, fractions, full-width ASCII, №, ™, ℃ and ℉ written out, and
   without punctuation, symbols and control characters, but for a decimal
   point between digits. The vocabulary is the pieces of
   `stt.cohere_v2.ctc.vocab` the decoder also has, with the decoder's
   merges among them, not the file's `ctc.token_to_label`.
3. The best path of the labels over the CTC head's 80 ms rows (`viterbi`)
   puts each word; speech with more labels than rows has each row counted
   twice (`stepsPerRow`).
4. The boundary head moves each start and end within `window_frames` = 48
   frames of 10 ms, at a `penalty` of 0.05 a frame, words in order and
   each at least `min_frames` = 6 (60 ms) long (`place`). Where no such
   placement exists the words keep the CTC path's times (`Source.ctc`).

A word of punctuation alone has no label: it stays in the segment's text
and out of `words`. A chunk with more than two labels a row cannot be
aligned (`Source.none`): its text becomes one segment over the chunk's
span and its words are listed as unaligned, so no time is made up and no
text lost. Segments break as
[Nemotron's do](../guide/api-transcription.md#segments), also across
chunks.

## Files and encodings

One GGUF (`general.architecture = "cohere_v2"`, transcribe.cpp's layout),
915 tensors, 130 metadata keys under `stt.*` and `tokenizer.ggml.*`.
`bind` binds every tensor by name, shape, and encoding. Everything but
the 335 matrices is F32: the convolutions, norms, biases, BatchNorm
statistics, the two timestamp heads, and the file's own mel filter bank
and window, which nuclis checks against its own and does not compute
with. Matrices are accepted in F32, F16, Q8_0, and BF16; the repository's
K-quant files are refused (`UnsupportedTensorEncoding`).
`stt.frontend.dither` must be 0.

The vocabulary is BPE over 16,384 pieces with `▁` spaces and `<0xNN>`
byte fallback; nuclis decodes it (`textOf`) and never encodes text.

## Prompt

No chat profile. The decoder's prompt (`Model.promptIds`) is
`▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|style|> <|language|>`:
ids `[13764, 7, 4, 5]` (`stt.cohere_v2.prompt.prefix_token_ids`), the
`Style` (`verbatim` keeps fillers and repetitions, `clean` drops them;
`verbatim` by default, `--clean` for the other), and a language code's
token or `<|unklang|>`, under which the model detects the language and
emits no tag. The names are read from the directory image when the model
opens (`bind.Names.read`); the parser keeps those string arrays lazy.

```sh
nuclis model pull cohere-transcribe-2.0-nano
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --language ar
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --clean --json
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --format srt
```

`--stream`, `--lookahead`, `--phrase`, and `--alternatives` are refused
by name for this model.

## On Metal

`gpu.Plan.encode` runs a chunk's mel frames through the encoder, the
projector, and the decoder's cross-attention keys and values in one
command buffer; `gpu.Plan.generate` decodes up to `max_streams` (8)
chunks in step, up to `max_steps` (16) decoder steps a command buffer.
Every product reads the mapped matrix in its own encoding with F32
operands; the BatchNorm is folded into the depthwise weights
(`foldNorm`). A timed chunk records the boundary head into the encoder's
command buffer (`heads_gpu.Heads`); the CTC head runs on the CPU once the
text is known. A `Plan` owns its backend, so one group of chunks runs at
a time. Recordings decode 8 chunks together with the tokens each gives
alone (`Transcriber.decodeBatch`, `Recording`).

## Code map

`inference/src/families/cohere_transcribe/`, implementing
`kinds/transcription.zig`:

| File | Holds |
| --- | --- |
| `model.zig` | `Model.open`, `Model.openMetal`, `Transcriber` (`transcribe`, `transcribeFrom`, `decodeBatch`), `Recording`, `split` |
| `bind.zig` | the constants, `bind`, `Binding`, `Names` |
| `encoder.zig`, `decoder.zig` | `Encoder`, `Decoder` (CPU reference) |
| `gpu.zig` | `Plan`, `Stream` on Metal |
| `heads.zig`, `heads_gpu.zig` | the CTC and boundary heads, `Timing` |
| `align.zig` | `Labeler`, `viterbi`, `place` (the module is `alignment`) |
| `verify.zon` | the gates below |

## Verification

<!-- gen:gates:cohere_transcribe -->
| Gate | Tier | Model | Fixture |
| --- | --- | --- | --- |
| `cohere_transcribe-exact-cpu-encoder` | `full` | `cohere-transcribe-2.0-nano` | |
| `cohere_transcribe-exact-cpu-trace` | `full` | `cohere-transcribe-2.0-nano` | |
| `cohere_transcribe-exact-cpu-times` | `full` | `cohere-transcribe-2.0-nano` | |
| `cohere_transcribe-exact-metal-trace` | `fast` | `cohere-transcribe-2.0-nano` | |
| `cohere_transcribe-exact-metal-times` | `fast` | `cohere-transcribe-2.0-nano` | |
| `cohere_transcribe-exact-metal-times-batch` | `fast` | `cohere-transcribe-2.0-nano` | `fixtures/corpora/speech-corpus.json` |
| `cohere_transcribe-exact-metal-batch` | `fast` | `cohere-transcribe-2.0-nano` | `fixtures/corpora/speech-corpus.json` |
| `cohere_transcribe-exact-metal-file-route` | `fast` | `cohere-transcribe-2.0-nano` | `fixtures/corpora/speech-corpus.json` |
<!-- /gen -->

Run them with `make verify NAME=cohere_transcribe-*`, or every tier with
`make verify-all`. What each holds:

- **encoder**: the front end and encoder stages against the trace pinned
  from the authors' code (three clips: en, de, ja), within 5e-2, which
  allows for the file's requantization.
- **trace**: greedy decoding, every token the trace's, each step's
  largest logits within 2e-5 of the file's own pinned CPU run
  (`fixtures/cohere_transcribe/q8_0.json`); on Metal within 2e-4 of the
  CPU, and a full 35 s chunk's tokens the CPU's. The Metal trace gate is
  the family's representative.
- **times**: word times against the authors' alignment on the pinned
  clips (`fixtures/cohere_transcribe/times.json`), every start and end
  theirs and the pinned run's; on Metal every time the CPU gate's.
- **batch** and **times-batch**: the corpus and a 30- (10-) minute
  recording decoded in groups of 2, 4, and 8, every chunk's tokens, end,
  logits, words, and times the ones it gives alone.
- **file-route**: every corpus clip in the 14 languages through
  `POST /v1/audio/transcriptions` equal to `nuclis transcribe --json`
  byte for byte, and srt, vtt, `verbose_json`, and the stream's events
  the command's.

Traces live under `fixtures/cohere_transcribe/` (`librispeech/`,
`fleurs-ar/`, `fleurs-de/`, `fleurs-ja/`, `index.json`); the binding's
tests read the Q8_0 inventory in
`inference/src/families/cohere_transcribe/fixtures/`. Word error rates
and speed are the benchmark driver's, not gates:
[benchmarks.md](../benchmarks.md).

## Key decisions

- **The Q8_0 file**, held tightly to its own pinned CPU run as well as
  loosely to the authors' trace, since a bound that allows for
  requantization also passes a damaged matrix.
- **The authors' chunking and alignment**, reproduced, so long recordings
  and word times match their processor.
- **No dither**: the GGUF sets it to 0, the binding refuses another value.

## Known limits

- **No streaming**: the server's live route refuses it; its
  [file route](../guide/api-transcription.md#cohere-transcribe) does not.
- **Rare compatibility characters have rough labels**: only those named
  under [Word times](#word-times) are written out; others are labelled by
  their bytes or not at all, and have no time in Chinese and Japanese.
- **Q8_0 is not the authors' text word for word** on long recordings;
  a word time can move by up to 0.4 s against the BF16 file's.
- **English words in Arabic speech come out in Arabic letters**, which a
  word error rate counts as errors.
