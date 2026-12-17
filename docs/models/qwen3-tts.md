<!-- kind: reference -->
# Qwen3-TTS 12Hz 1.7B: CustomVoice, Base, and VoiceDesign

[Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice)
(Qwen, Apache-2.0) is a text-to-speech family, kind `speech`: text in,
24 kHz mono PCM out, streamed a chunk of frames at a time. It is the voice
of `nuclis speak` and `POST /v1/audio/speech`
([api-speech.md](../guide/api-speech.md)). The weights run as published
(BF16 talker, F32 codec), never requantized
([spec § 3](../spec.md#3-decisions)).

| Checkpoint | How nuclis reaches it | Voice | Instruction |
| --- | --- | --- | --- |
| `qwen3-tts-1.7b-customvoice` | the catalogue's default `speech` entry | nine built-in speakers | yes (delivery) |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | checkpoint directory, or `nuclis model pull <owner/repo> --register` | cloned from a reference clip | no |
| `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | checkpoint directory, or `--register` | described by the instruction | yes (the voice) |

The Base and VoiceDesign have no catalogue entry; their gates name them
by path ([Verification](#verification)). A CustomVoice pull fetches the
codec, `speech_tokenizer/model.safetensors`, with the weights
([catalogue.md](catalogue.md)).

## Architecture and numerical contract

Three networks in two files. The **talker** predicts code group 0 of each
80 ms frame; the **code predictor** fills groups 1–15 of the same frame;
the **codec decoder** turns frames of 16 codes into samples. A Base adds
a speaker encoder and the codec's encoder.

| Part | 1.7B |
| --- | --- |
| Talker | 28 layers, width 2048, SwiGLU FFN 6144, 16 query / 8 KV heads of 128, Q/K RMSNorm, no biases, causal |
| Talker RoPE | `mrope_section` [24, 20, 20] with three equal position components: plain NeoX RoPE, base 1e6, one position per frame |
| Talker vocabulary | 3,072 codec ids: `codebook_size` 2,048 audio codes, then the markers (`CodecIds`) |
| Code predictor | 5 layers, width 1024, 1-D RoPE at positions 0–15, a fresh cache each frame; 15 codec tables talker-wide and `small_to_mtp_projection` (2048 → 1024) on every input row |
| Input row | the sum of a text track (`text_embedding`, then a 2-layer SiLU MLP to the talker's width) and a codec track; never concatenated |
| Next frame's row | the 16 groups' embeddings summed, plus the trailing text row (or `tts_pad`) |
| Codec decoder | split RVQ (`groups` = 16 codebooks of 2,048, vectors of 256, quantized width 512), a causal pre-convolution, an 8-layer transformer (16 heads of 64, a 72-key sliding window, layer scale), two ×2 ConvNeXt upsamplers, four SnakeBeta blocks (×8, 5, 4, 3): 1,920 samples a frame (`Config.samplesPerFrame`) |

Norm weights apply raw (`weight * x`); `position_id_per_seconds` is read
by nothing. Norms, RoPE, and attention keep F64 statistics on the CPU.
The codec decoder is causal: a `codec.Stream` carries every convolution's
history and the window's 71 keys and values per layer, so pieces of any
size give one whole-clip `decode`'s samples bit for bit, at any length
(no re-warming every 300 frames as the authors' batch decode does).

### Voice cloning (the Base)

A Base voice is a speaker embedding and, with a transcript, the clip's
codes; `nuclis voice add <name> <audio> --text <transcript>` computes them
once (`Voice.speakerEmbedding`, `Voice.referenceCodes`) and saves them.

- **Speaker encoder** (`ecapa.zig`, CPU only): a 24 kHz log-mel
  (`fft` 1024, `hop` 256, `filters` 128, reflection padding, Slaney
  filters) into an ECAPA-TDNN (a TDNN, SE-Res2Net blocks, `mfa`, attentive
  statistics pooling) and `fc` to the talker's width: the prompt's
  speaker row.
- **Codec encoder** (`codec_encoder.zig`, CPU only): Mimi's causal SEANet,
  an 8-layer causal transformer, a stride-2 downsample to 12.5 Hz, and the
  first 16 quantizers. Its codebooks and projections are the decoder's;
  the file's encoder copies must equal them byte for byte, or `bind`
  refuses the file.
- **Two modes.** Clip alone (x-vector): one speaker row. Clip and
  transcript (ICL): the reference frames join the prompt with the
  reference text, and the decoder is primed with them
  (`Prompt.primer`), their samples discarded.

### VoiceDesign

The CustomVoice's tensors with no speakers: `parseConfig` accepts
`voice_design` (`Config.designs`), and the prompt is CustomVoice's
without a speaker row, the instruction describing the voice. A designed
voice is sampled anew each time; to keep one, save a clip and clone it on
the Base.

### Prompt and sampling

No chat profile. `encodeText` renders the authors' texts and slices them
by position as they do: `<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n`,
the instruction as `<|im_start|>user\n{instruct}<|im_end|>\n`, a Base's
reference (`encodeReference`) as `<|im_start|>assistant\n{ref}<|im_end|>\n`.
`Prompt.build` lays out the rows: the role, the codec prefix (`think`,
`think_bos`, the language, `think_eos`, or `nothink` for `auto`; a dialect
speaker swaps in its dialect), the speaker, then `tts_bos`. CustomVoice
and VoiceDesign prefill the whole text; a Base (`Prompt.buildClone`) sums
it into the generated rows. Refusals: `VoiceRequired` (a Base through
`build`), `CloningUnsupported` (a CustomVoice through `buildClone`),
`InstructionUnsupported` (`Config.takesInstruction` false), and
`UnknownSpeaker`, `UnknownLanguage`, `EmptyText`.

`Generation` holds `generation_config.json` as written, the authors'
defaults where a key is absent: group 0 at temperature 0.9, top-k 50,
repetition penalty 1.05 over the generated codes, the end code blocked
for `min_new_tokens` (2) frames and the marker ids suppressed; groups
1–15 at temperature 0.9, top-k 50, no penalty. `do_sample` false makes a
network greedy. A seed gives nuclis's own stream of draws (`Sampler`),
not torch's.

**The frame budget.** `frameBudget` stops an utterance at
`min(max_new_tokens, budget_floor_frames + budget_frames_per_token × text tokens)`,
50 + 20 a token; `Finish` says why it stopped (`eos`, or `length` at the
budget). `nuclis speak` warns at `length`; `nuclis serve` reports it as
`finish_reason`.

**Chunks.** `Synthesizer.read` decodes `default_first_chunk` (1) frame
first, so the first audio leaves after 80 ms, then `default_chunk` (4)
frames a call, at most `max_chunk` (32). The pieces change no sample.

## Files and encodings

A checkpoint directory: `config.json`, `generation_config.json`,
`vocab.json`, `merges.txt`, `model.safetensors` (talker and predictor,
BF16, 404 tensors, 76 more under `speaker_encoder.` on a Base) and
`speech_tokenizer/model.safetensors` (the codec, F32, the same bytes in
every 1.7B checkpoint).

- `parseConfig` takes `tts_model_type` `custom_voice`, `base`, or
  `voice_design`; anything else is `UnsupportedModelType`.
- `bind` checks every tensor by name and shape; an unknown one is
  `UnexpectedTensor`, named; `small_to_mtp_projection` is required exactly
  when the predictor is narrower than the talker (`Config.projects`).
- The CPU reference (`Model.init`) decodes every bound tensor but the text
  embedding to F32 (about 6.4 GB); text rows are widened from the mapped
  BF16 file per id, so the checkpoint outlives the model.
- Tokenizer: byte-level BPE from `vocab.json` and `merges.txt`
  (`loadTokenizer`) with the case-seam split the authors' pinned
  `transformers` applies
  ([tokenizer.md § Vocabulary and merges files](../engine/tokenizer.md#vocabulary-and-merges-files)).

### On Metal

`gpu.Plan` runs the talker and predictor on the BF16 matrices wrapped in
place (nothing widened), norms and biases as F32 buffers; the talker's
cache is F32 or F16 (`Precision`), grown on demand to `max_capacity`
(16,384) rows; a prefill command buffer runs `chunk_rows` (128) prompt
rows. `Plan.frameOnDevice` records a whole frame
in one command buffer, sampling groups 1–15 on the device with the
uniforms the host sampler would draw; the host then decides every group
again from the same logits and its code stands where they differ, so the
codes are always the host sampler's (`--host-sampling` writes the same
WAV). The codec decoder (`codec_gpu.Decoder`) runs the CPU stream's
schedule in pieces of at most `max_frames` (8) frames per command buffer.
Between `read` calls no command buffer is in flight, so a request is
cancelled by `deinit`; one synthesizer at a time per voice.

## Code map

`inference/src/families/qwen3_tts/`, implementing `kinds/speech.zig`:

| File | Holds |
| --- | --- |
| `model.zig` | `Config`, `parseConfig`, `bind`, `Binding`, `loadTokenizer`, `encodeText`, `encodeReference`, `Prompt.build`, `Prompt.buildClone` |
| `cpu.zig` | `Model`, `Talker`, `Predictor`, `Sampler`, `Synthesizer`, `Voice.open` (either backend), `Encoding`, `frameBudget` |
| `gpu.zig` | `Plan` (talker and predictor on Metal), `Plan.frameOnDevice` |
| `codec.zig` | the codec decoder's `bind`, `Runtime`, `Stream` (CPU reference) |
| `codec_gpu.zig` | `Decoder` and `Stream` on Metal |
| `ecapa.zig`, `codec_encoder.zig` | a Base's speaker and codec encoders (CPU only) |
| `verify.zon` | the gates below |

## Verification

<!-- gen:gates:qwen3_tts -->
| Gate | Tier | Model | Fixture |
| --- | --- | --- | --- |
| `qwen3_tts-exact-cpu-codec` | `full` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | |
| `qwen3_tts-exact-cpu-talker` | `full` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | |
| `qwen3_tts-exact-metal-talker` | `fast` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | |
| `qwen3_tts-exact-metal-codec` | `fast` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | |
| `qwen3_tts-exact-metal-roundtrip` | `fast` | `qwen3-tts-1.7b-customvoice` | `fixtures/qwen3_tts/tts-roundtrip.json` |
| `qwen3_tts-exact-cpu-clone` | `full` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base` | |
| `qwen3_tts-exact-cpu-design` | `full` | `~/.nuclis/models/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | |
<!-- /gen -->

Run them with `make verify NAME=qwen3_tts-*`, or every tier with
`make verify-all`. What each holds:

- **codec**: the authors' traced codes through the codec decoder, every
  stage within relative RMS 2e-5 and samples within 1e-5; on Metal within
  1.5e-5 of the CPU and the trace, and pieces of 1, 3, and 7 frames equal
  to the whole decode bit for bit.
- **talker**: the fox case with and without an instruction replayed from
  the authors' codes, ids and prompt rows exactly, every stage within
  relative RMS 1.5e-5; on Metal the F32 cache within 1.5e-5 and the F16
  within 3e-3. The talker gate on Metal is the family's representative.
- **roundtrip**: 20 pinned sentences spoken on Metal and recognized by
  `nemotron-asr-0.6b`, word error rate at most 6 % (`scripts/gate/wer.py`).
- **clone** and **design**: the Base's speaker and codec encoders within
  relative RMS 1e-4, codes equal; the VoiceDesign's
  `1.7b-design-keeper-fox` case replayed like the talker.

Traces live under `fixtures/qwen3_tts/` (one directory per case, listed in
its `index.json`). Speed: [benchmarks.md](../benchmarks.md).

## Key decisions

- **As published.** BF16 talker and F32 codec, no quantized variant; the
  CPU widens to F32, Metal reads BF16 in place.
- **The host sampler decides.** Device sampling is a fast path whose every
  code the host confirms, so a seed gives the same WAV on both backends.
- **A causal codec stream.** Pieces never change a sample, so the first
  chunk can be one frame.
- **A frame budget** bounds a model that never samples the end code.
- **The 1.7B only.** `Config` also reads the smaller size the authors
  publish (`tts_model_size` `0b6`, which drops the instruction), but no
  catalogue entry or gate names it.

## Known limits

- The clone gate finds no pinned 1.7B Base reference case under
  `fixtures/qwen3_tts/`, so it reports no case.
- Prefill grows fast with the prompt's rows: a cloned voice with a
  transcript, or a long description, speaks later.
- The first audio of an ICL voice grows with its clip (12.5 frames a
  second of reference): prefer a short clip with its exact words.
- Text is fed whole, a sentence at a time (the authors' non-streaming
  mode); text arriving piecemeal is not fed as it comes.
- The tokenizer's case seam is ASCII-only: a word of a non-ASCII capital
  then ASCII capitals splits differently from the authors' run.
- A text that begins with a newline shifts the authors' positional
  slicing (`\n\n` is one token); nuclis slices by position as they do.
