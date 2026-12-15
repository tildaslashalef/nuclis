<!-- kind: card -->
# Cohere Transcribe 2.0 Nano

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Cohere, Apache-2.0) is a speech recognizer for whole recordings: 16 kHz
mono audio in, punctuated text out, in 14 languages (Arabic, Chinese,
Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish, Vietnamese), with language detection, a verbatim or a
clean transcript, and word times. It is nuclis's second transcription
model, beside [Nemotron 3.5 ASR](nemotron-asr.md); unlike Nemotron it does
not stream, and its word times are a forced alignment to 10 ms. It runs on
Metal and on the CPU. The file is transcribe.cpp's GGUF,
`handy-computer/cohere-transcribe-2.0-nano-gguf`, in Q8_0. The format as
read from the file and the authors' definition:
[record, 2026-12-15](../benchmarks/record/cohere-transcribe.md).

## Architecture

| Part | What it is |
| --- | --- |
| Front end | Nemotron's log-mel (pre-emphasis 0.97; 512-point FFT of a symmetric Hann 400 centred in 512, hop 160; power; 128 Slaney mels over 0–8 kHz; `log(m + 2⁻²⁴)`), `⌊L/160⌋` valid frames, then each mel bin normalized over the valid frames: `(x − μ)/(σ + 10⁻⁵)`, σ from the unbiased variance |
| Subsampling | dw-striding ×8: a 3×3 stride-2 convolution 1 → 256, SiLU, then twice a depthwise 3×3 stride 2 and a pointwise 256 → 256, SiLU; flattened channel-major (256 × 16), then 4096 → 768 with a bias: one row per 80 ms |
| Encoder | 24 Conformer blocks, width 768: ½ SwiGLU FFN (2,304, biases), attention, convolution module, ½ SwiGLU FFN, each pre-RMSNorm (ε 2.44 · 10⁻¹⁰) and residual; a final RMSNorm |
| Attention | 8 heads of 96, bidirectional over the chunk; RMS norms per head on q and k, then NeoX RoPE (θ 10⁴) from row 0; scale 96⁻½; an output bias |
| Convolution module | pointwise 768 → 1536 and GLU, depthwise kernel 9 centred, BatchNorm with its running statistics (ε 10⁻⁵), SiLU, pointwise 768 → 768, all with biases |
| Projector | 768 → 1024, no bias: the rows the decoder cross-attends to |
| Decoder | 4 pre-RMSNorm layers, width 1024: causal self-attention (8 query and 4 key-value heads of 128, per-head q/k norms, NeoX RoPE θ 10⁴), cross-attention (8 heads of 128, per-head q/k norms, no RoPE), SwiGLU 3,072 without biases; a final RMSNorm and the tied 16,384-token head |
| Timestamp heads | a CTC head (768 → 14,965, the blank last) on block 8's rows; a boundary head over block 18's rows and the mel frames: 768 → 256 plus 8 learned sub-frame rows, a 5-tap convolution of the mels, 4 blocks of GroupNorm, a dilated 5-tap convolution (dilations 1, 2, 4, 8), GELU and a pointwise convolution, then word-start and word-end logits per 10 ms frame |

**Decoding** is greedy from a six-token prompt to `<|endoftext|>` (3), at
most 512 tokens with the prompt. **Long audio**: a recording over 35 s is
cut into chunks of at most 35 s, each ending at the start of the quietest
100 ms window in its last 5 s (the final window of the 5 s is not
scanned); each chunk is transcribed alone and the texts are joined with a
space, or with none in Chinese and Japanese.

## Word times

With `--segments`, `srt` or `vtt` (only then do the two heads run), each
chunk's text is aligned to its audio as the authors' processor does it
([files](../engine/audio.md)).

1. The text is split at white space; Chinese and Japanese (by the prompt's
   language, or by the text's letters under `auto`) into the decoder's BPE
   pieces, each timed alone.
2. A word's CTC labels are the BPE pieces of the word case-folded ("ß" to
   "ss"), with ordinals, raised and lowered digits, fractions, full-width
   ASCII, №, ™, ℃ and ℉ written out ("1.ª" is "1a", "m²" "m2"), and
   without punctuation, symbols and control characters, but for a decimal
   point between digits. The vocabulary is the pieces of
   `stt.cohere_v2.ctc.vocab` the decoder also has, with the decoder's merges
   among them, not the file's `ctc.token_to_label`, which gives other labels.
3. The best path of the labels over the CTC head's 80 ms rows puts each
   word; speech with more labels than rows has each row counted twice.
4. The boundary head moves each start and end within 48 frames of 10 ms, at
   a cost of 0.05 a frame, words in order and each at least 60 ms long.
   Where no such placement exists the words keep the CTC head's times, cut at
   the chunk's end (the JSON's `word_times`: `ctc`, null without words).

A word of punctuation alone has no label: it stays in the segment's text and
out of `words`, and is a segment only when nothing else was heard. A chunk
with more than two labels a row cannot be aligned (`none`): its text becomes
one segment over the chunk's span and its words are listed in
`unaligned_words`, so no time is made up and no text lost. Segments break
[as Nemotron's do](../guide/api-transcription.md#segments), also across chunks.

## Files and encodings

One GGUF, 915 tensors, 130 metadata keys under `stt.*` and
`tokenizer.ggml.*`. `inference/src/audio/cohere.zig` checks every key the
forward pass depends on (`facts`) and binds every tensor by name, shape and
encoding.

| File | Size | Matrices | Role |
| --- | ---: | --- | --- |
| `cohere-transcribe-2.0-nano-Q8_0.gguf` | 527.8 MB | Q8_0 | the file nuclis runs |
| `cohere-transcribe-2.0-nano-BF16.gguf` | 941.9 MB | BF16 (the checkpoint's own values) | bring-up: the same weights as the authors' checkpoint |

Everything but the 335 matrices is F32 in both: the convolutions, norms,
biases, BatchNorm statistics, the two timestamp heads, and the file's own
mel filter bank and window, which nuclis checks against its own and does
not compute with. The
binding accepts matrices in F32, F16, Q8_0 and BF16; the repository's
K-quant files are refused. The vocabulary is BPE over 16,384 pieces with
`▁` spaces and `<0xNN>` byte fallback; nuclis decodes it and never
encodes text.

## Prompt profile

No chat profile. The decoder's prompt is
`▁ <|startofcontext|> <|startoftranscript|> <|pnc|> <|style|> <|language|>`:
ids `[13764, 7, 4, 5]` (`stt.cohere_v2.prompt.prefix_token_ids`), the
style (`verbatim` 221 keeps fillers and repetitions, `clean` 222 drops
them; `verbatim` by default), and a language code's token
(`stt.cohere_v2.prompt.languages` and `language_token_ids`) or
`<|unklang|>` (21), under which the model detects the language and emits
no tag. The names are read from the directory image when the model opens
(`cohere.Names`); the parser keeps those string arrays lazy.

## Use

```sh
nuclis model pull cohere-transcribe-2.0-nano
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --language ar
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --clean --json
nuclis transcribe talk.wav --model cohere-transcribe-2.0-nano --format srt > talk.srt
```

`--language` takes one of the 14 codes or `auto` (the default), `--clean`
asks for the clean style, and a recording of any length is cut into 35 s
chunks as above. It runs on Metal where the build has it, or with
`--backend cpu` on the CPU reference; `--stream`, `--lookahead`,
`--phrase` and `--alternatives` are refused by name.

## Verified

<!-- gen:gates-for:cohere-transcribe -->
| Gate | Tier | Model | Evidence |
| --- | --- | --- | --- |
| `cohere-transcribe-encoder-cpu` | `verify-cpu` | cohere_transcribe_bf16 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-encoder-q8_0-cpu` | `verify-cpu` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-trace-cpu` | `verify-cpu` | cohere_transcribe_bf16 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-trace-q8_0-cpu` | `verify-cpu` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-times-cpu` | `verify-cpu` | cohere_transcribe_bf16 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-wer-cpu` | `verify-cpu` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-arabic-wer-cpu` | `verify-cpu` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-trace-metal` | `verify` | cohere_transcribe_bf16 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-trace-q8_0-metal` | `verify` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-times-metal` | `verify` | cohere_transcribe_bf16 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-wer-metal` | `verify` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-times-batch` | `verify` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-batch` | `verify` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-egyptian-roundtrip-metal` | `verify` | cohere_transcribe_q8_0 | [cohere-transcribe.md](cohere-transcribe.md) |
| `cohere-transcribe-file-route` | `verify` | cohere_transcribe_q8_0 | [api-transcription.md § cohere-transcribe](../guide/api-transcription.md#cohere-transcribe) |
| `cohere-transcribe-long` | `verify` | cohere_transcribe_q8_0 | [api-transcription.md § cohere-transcribe](../guide/api-transcription.md#cohere-transcribe) |
<!-- /gen -->

Greedy decoding on the CPU against the authors' `generate` on the same
three clips, under each clip's language and `<|unklang|>`, from their
features and from nuclis's own: every step's token is theirs, and the
logits agree to 7.9e-7 of the largest on the BF16 file and 4.1e-3 on Q8_0
(`cohere-transcribe-trace-cpu`, `cohere-transcribe-trace-q8_0-cpu`).
Three recordings of 40–78 s are cut where the authors' processor cuts them,
and on the BF16 file their texts are the authors' to the character
([record](../benchmarks/record/cohere-transcribe.md#decoder-and-transcription-2026-12-15)).

Word times against the authors' `align_word_timestamps`: on the BF16 file
every word, label, start and end of the four pinned clips (en, de, ja, ar),
38 corpus clips and seven recordings of 45–79 s is theirs. On Q8_0 six words
of the 38 clips' 721 move, five by 10 ms and one by 100
([record](../benchmarks/record/cohere-transcribe.md#word-times-2026-12-15)).
On Metal every time is the CPU's, over 65 corpus clips and 50 minutes of
Egyptian Arabic, and chunks decoded together give the times each gives alone.

The front end and the encoder on the CPU, against a trace of the authors'
code on three clips (en, de, ja): the BF16 file agrees with it to 4.1e-6
of the largest value at every stage, the Q8_0 file to 1.6e-2, its
requantization (gates `cohere-transcribe-encoder-cpu` and
`cohere-transcribe-encoder-q8_0-cpu`;
[record](../benchmarks/record/cohere-transcribe.md#front-end-and-encoder-against-the-trace-2026-12-15)).

## Current numbers

Word error rate of `nuclis transcribe` on the Q8_0 file, CPU, verbatim,
each clip under its language (2026-12-15, M4 Pro 48 GB; the corpus without
Russian, which the model does not speak; Nemotron ASR from its F32 checkpoint):

| Language | Clips | Words | WER | Nemotron ASR |
| --- | ---: | ---: | ---: | ---: |
| English (LibriSpeech test-clean) | 40 | 828 | 1.93 % | 3.86 % |
| German (FLEURS) | 5 | 96 | 6.25 % | 14.58 % |
| French (FLEURS) | 5 | 97 | 10.31 % | 15.46 % |
| Spanish, Latin American (FLEURS) | 5 | 95 | 3.16 % | 5.26 % |
| Arabic, Egyptian speakers (FLEURS `ar_eg`) | 10 | 162 | 6.79 % | 10.49 % |
| all | 65 | 1,278 | 3.60 % | |

Under `auto` the first four give 3.05 % against 3.14 %, and Arabic the
same 6.79 %. **Egyptian Arabic dialect**: the eight sentences of
`tests/fixtures/omnivoice-roundtrip.json` (six Egyptian, two mixed with
English) spoken by VoiceTut-TTS give 8.16 % WER and 9.69 % CER, three of the
four errors English words written in Arabic letters ("ميتينج" for
*meeting*); Nemotron ASR gives 34.69 % and 14.98 % on the same audio
(`cohere-transcribe-egyptian-roundtrip-metal`). Speed: 3.1 µs a frame of
front end, the encoder 0.48 s for 5 s of audio and 0.80 s for 10 s, the
decoder 12.6–13.9 ms a token; a clip takes 0.12–0.15 of its length,
model load excluded. On Metal the same 65 clips give the same 3.60 %,
the 11.70 s clip takes 74–79 ms and a 35 s chunk 263–279 ms. Longer
recordings decode 8 chunks together, at 0.23 ms a token against 0.64 for one
alone and with the same tokens (`cohere-transcribe-batch`): 30 minutes take
8.4 s, 215 times real time, when the file is already at 16 kHz; a 44.1 kHz
MP3 takes 16.9 s, most of it resampling
([record](../benchmarks/record/cohere-transcribe.md#batched-decoding-2026-12-15)).
Word times add 2–3 % to a 35 s chunk on Metal and 4 % to 30 minutes, and
40 MB for eight chunks together; without them nothing is spent.

The binding, on the Q8_0 file's inventory
(`inference/src/audio/fixtures/cohere-transcribe-q8_0.json`): a bind, one
rejection per checked fact, wrong kinds, a missing key, the prompt's ids,
tensors missing, misshapen, in another encoding, extra or duplicated, and
every allocation failure. `nuclis model inspect` names the file a
transcription model and reports the binding's verdict.

## Known limits

- **No streaming**: the server's live route refuses it, its
  [file route](../guide/api-transcription.md#cohere-transcribe) does not.
- **Rare compatibility characters have rough labels.** The processor labels
  a word's NFKC; nuclis writes out only those named under
  [Word times](#word-times). Others (circled digits, "㎡", "ϖ", a lone "¨") are
  labelled by their bytes or not at all, and have no time in Chinese and Japanese.
- **Q8_0 is not the authors' text word for word**: on long recordings two
  of six first chunks differ from the BF16 file's ("Cochamotal" for
  "Cochamu-Tal", a missing 。), the requantization's. Its word times are
  usually the BF16 file's to 10 ms, but a word can move by up to 0.4 s.
- **English words in Arabic speech come out in Arabic letters**, which a
  word error rate counts as errors.
- **No dither.** The authors' extractor adds Gaussian noise of 10⁻⁵ seeded
  by torch's generator; the GGUF sets `stt.frontend.dither` to 0, the
  binding refuses another value, and nuclis adds none.
