<!-- kind: card -->
# Cohere Transcribe 2.0 Nano

[Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(Cohere, Apache-2.0) is a speech recognizer for whole recordings: 16 kHz
mono audio in, punctuated text out, in 14 languages (Arabic, Chinese,
Dutch, English, French, German, Greek, Italian, Japanese, Korean, Polish,
Portuguese, Spanish, Vietnamese), with language detection, a verbatim or a
clean transcript, and word times. It is nuclis's second transcription
model, beside [Nemotron 3.5 ASR](nemotron-asr.md); unlike Nemotron it does
not stream. The file is transcribe.cpp's GGUF,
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

## Verified

The front end and the encoder on the CPU, against a trace of the authors'
code on three clips (en, de, ja): the BF16 file agrees with it to 4.1e-6
of the largest value at every stage, the Q8_0 file to 1.6e-2, its
requantization (gates `cohere-transcribe-encoder-cpu` and
`cohere-transcribe-encoder-q8_0-cpu`;
[record](../benchmarks/record/cohere-transcribe.md#front-end-and-encoder-against-the-trace-2026-12-15)).
The front end takes 3.5 µs a frame on the M4 Pro.

The binding, on the Q8_0 file's inventory
(`inference/src/audio/fixtures/cohere-transcribe-q8_0.json`): a bind, one
rejection per checked fact, wrong kinds, a missing key, the prompt's ids,
tensors missing, misshapen, in another encoding, extra or duplicated, and
every allocation failure. `nuclis model inspect` names the file a
transcription model and reports the binding's verdict.

## Known limits

- **nuclis does not transcribe with it yet**: the encoder runs on the CPU
  in the check tool; nothing runs the decoder.
- **No dither.** The authors' extractor adds Gaussian noise of 10⁻⁵ seeded
  by torch's generator; the GGUF sets `stt.frontend.dither` to 0, the
  binding refuses another value, and nuclis adds none.
- **`model pull --register` refuses it**: `transcribe.model` opens
  Nemotron's checkpoints only.
