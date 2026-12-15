<!-- kind: card -->
# OmniVoice / VoiceTut-TTS

[VoiceTut-TTS](https://huggingface.co/mohammedaly22/VoiceTut-TTS-GGUF) is a
speech synthesizer built on the [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice)
architecture, fine-tuned for Egyptian Arabic (`arz`) and Arabic–English
code-switching. It ships as one self-contained `audio.cpp` GGUF
(`voicetut-tts-q8_0.gguf`, 1.26 GiB) carrying the backbone weights, the
Higgs Audio V2 audio tokenizer, and the embedded Qwen3 BPE tokenizer and
configuration files.

Licences: VoiceTut-TTS weights are Apache-2.0; the OmniVoice base is
CC-BY-NC; the Higgs Audio V2 tokenizer carries the Higgs Audio 2 Community
License.

The artifact inventory, container schema, and verified forward equations live
in [the record](../benchmarks/record/omnivoice.md#sources-2026-11-22), and its
pinned commit and SHA-256 in
[catalogue.md § Pinned commits and digests](../benchmarks/record/catalogue.md#pinned-commits-and-digests-2026-09-11).

## Architecture

| Part | Geometry and equations |
| --- | --- |
| Backbone | Qwen3-0.6B bidirectional masked-diffusion transformer: 28 layers, width 1,024, FFN 3,072 (SwiGLU / SiLU), 16 query / 8 KV heads × 128, Q and K per-head RMSNorm (`eps = 1e-6`), NeoX RoPE (`theta = 1e6`), no attention bias |
| Audio tokens | 8 codebooks × 1,025 entries (`0..1023` codes, `1024` mask id), packed into `weights/audio_embeddings.weight` `[1024, 8200]` and `weights/audio_heads.weight` `[1024, 8200]` with `weights/codebook_layer_offsets` `[0, 1025, 2050, 3075, 4100, 5125, 6150, 7175]` (`I64`) |
| Diffusion schedule | Iterative parallel unmasking: `num_step = 32`, `t_shift = 0.1`, classifier-free guidance `guidance_scale = 2.0`, `layer_penalty_factor = 5.0`, `position_temperature = 5.0`, `class_temperature = 0.0`, codebook loss weights `[8, 8, 6, 6, 4, 4, 2, 2]` |
| Audio codec | HiggsAudioV2Tokenizer (`bosonai/higgs-audio-v2-tokenizer`): 24 kHz output, 25 fps (960 samples/frame), 8 RVQ codebooks of 1,024 (codebook dim 64), DAC acoustic decoder (hidden 1,024, upsampling ratios `[8, 5, 4, 2, 3]`) and DAC + 12-layer HuBERT-Base semantic encoder (16 kHz semantic branch, 768 width) |

## Files and encodings

One GGUF, `voicetut-tts-q8_0.gguf` (1,350,264,224 B): GGUF v3, 16 metadata
keys, 840 tensors, directory 11,568,567 B. Its inventory is
`inference/src/models/fixtures/omnivoice-voicetut-q8_0.json`.

- **Container**: `general.architecture = "audiocpp"`,
  `audiocpp.model_spec.family = "omnivoice"`, `audiocpp.weight_type = "q8_0"`,
  `audiocpp.tensor_name_format = "native"`, `audiocpp.source_format = "packed"`.
- **Embedded sidecars**: six files stored as one lazy `uint8` array
  (`audiocpp.embedded_files.data`, 11,433,692 B) indexed by
  `audiocpp.embedded_files.names` and `audiocpp.embedded_files.offsets`:
  `config.json`, `tokenizer_config.json`, `tokenizer.json`,
  `chat_template.jinja`, `audio_tokenizer/config.json`, and
  `audio_tokenizer/preprocessor_config.json`.
- **Long tensor names**: codec tensor names exceeding 64 bytes are stored as
  `_audiocpp.2`…`_audiocpp.526` in the GGUF tensor table and mapped back to
  their native names via `audiocpp.tensor_names` (840 strings), paired with
  `audiocpp.tensor_ranks` and `audiocpp.tensor_shapes`.
- **Encodings**: 513 F32, 37 F16 (`weights/audio_embeddings.weight`,
  `weights/llm.embed_tokens.weight`, and codec projections), 289 Q8_0 (the
  28 Qwen3 backbone layers, `weights/audio_heads.weight`, and HuBERT
  projections), and 1 I64 (`weights/codebook_layer_offsets`).

## Voice modes

VoiceTut-TTS has no bundled speaker clips. One file serves three modes:

- **Auto-voice**: no reference clip and no voice-design tags; the model
  samples a voice per seed.
- **Voice design**: comma-separated OmniVoice attribute tags (gender, age,
  pitch, style, English accent, or Chinese dialect) inside
  `<|instruct_start|>…<|instruct_end|>`, mutually exclusive with a reference
  clip.
- **Zero-shot voice cloning**: a saved reference clip and transcript
  (`nuclis voice add`), encoded through the Higgs Audio V2 tokenizer.

## Prompt format and tokenizer

No chat profile. `omnivoice_text` builds OmniVoice's conditional prompt
verbatim (no implicit text normalizer):

```text
[<|denoise|>]<|lang_start|>{lang}<|lang_end|><|instruct_start|>{instruct}<|instruct_end|><|text_start|>[{ref_text} ]{text}<|text_end|>
```

- **Control tokens**: seven added special tokens (`151669` `<|denoise|>` through
  `151675` `<|text_end|>`), matched before NFC normalization by the embedded
  Qwen3 BPE tokenizer (`hf_json.Shape.qwen2`: `NFC` +
  `Sequence([Split(qwen2 regex, Isolated), ByteLevel(use_regex=false)])` +
  `ByteLevel` decoder, 151,643 vocab, 151,387 merges, 33 added tokens).
- **Language**: defaults to `arz` (Egyptian Arabic); `None` leaves the language
  unspecified.
- **Instruct tags**: validated strictly against OmniVoice's five categories, at
  most one tag per category — gender (`male`, `female`, `男`, `女`), age
  (`child`, `teenager`, `young adult`, `middle-aged`, `elderly`, and Chinese
  equivalents), pitch (`very low pitch`…`very high pitch`), style (`whisper`,
  `耳语`), and English accents / Chinese dialects. Unknown or conflicting tags
  return a typed error, and `instruct` is mutually exclusive with a reference
  clip.
- **Duration and chunking**: explicit `duration_sec` overrides `speed` and
  automatic script-aware frame estimation (25 fps, bounded to 10–1,500 frames).
  Long text splits on Arabic and English sentence ends (`.!?;…`, newlines,
  `؟؛۔`) without breaking `<|...|>` or `[...]` tags.
- **Gates**: `omnivoice-vocabulary` (`make gate NAME=omnivoice-vocabulary`)
  checks the full structural binding, embedded `config.json`,
  `weights/codebook_layer_offsets`, and pinned English, Egyptian Arabic,
  code-switching, diacritics, and prompt token sequences.
  `omnivoice-codec-cpu` (`make gate NAME=omnivoice-codec-cpu`, tier
  `verify-cpu`) checks `higgs_codec_encoder` and `higgs_codec` on the CPU
  against the 50-frame `HiggsAudioV2Tokenizer` trace (400/400 RVQ codes exact,
  samples within `1.7e-6` relative RMS,
  [record](../benchmarks/record/omnivoice.md#the-codec-on-the-cpu-2026-11-22)).
  `omnivoice-trace-cpu` (`make gate NAME=omnivoice-trace-cpu`, tier
  `verify-cpu`) checks `omnivoice_runtime` on the CPU against the step-0
  conditional and unconditional backbone traces (worst `2.2e-6` relative RMS,
  all 192/192 codebook logit argmax equal,
  [record](../benchmarks/record/omnivoice.md#the-backbone-on-the-cpu-2026-11-22)).
  On Metal, `omnivoice_metal.Plan` packs conditional and unconditional CFG
  sequences into one command buffer per step via `attentionSegmentsGrouped` and
  `higgs_codec_metal.Decoder` decodes all 5 DAC blocks in one command buffer
  (`omnivoice-trace-metal` and `omnivoice-codec-metal`, tier `verify`,
  [record](../benchmarks/record/omnivoice.md#on-metal-2026-11-22)).

## Verified

- `omnivoice-vocabulary` (`verify`): structural binding (313 generator + 527
  codec tensors), embedded `config.json` and `tokenizer.json`, and pinned
  English, Egyptian Arabic, code-switching, diacritics, and prompt token IDs.
- `omnivoice-codec-cpu` (`verify-cpu`) and `omnivoice-codec-metal` (`verify`):
  50-frame Higgs Audio V2 encoder (400/400 RVQ codes exact) and decoder
  (`rel RMS ≤ 2e-6` against both CPU and author trace).
- `omnivoice-trace-cpu` (`verify-cpu`) and `omnivoice-trace-metal` (`verify`):
  step-0 conditional, unconditional, and packed CFG backbone traces
  (CPU `rel RMS ≤ 2.4e-6`, 192/192 codebook logit argmax equal; Metal, whose
  Q8_0 projections take half tiles, `rel RMS ≤ 2.6e-4`, one argmax flipped
  between near-tied logits; cancel and cleanup verified).
- `omnivoice-roundtrip-metal` (`verify`): 8 pinned Egyptian Arabic and
  Arabic–English code-switching sentences synthesized on Metal and recognized
  by `nemotron-asr-0.6b` (`CER ≤ 22 %`; measured `15.42 %` with its F32 checkpoint).

## Current numbers

Apple M4 Pro (48 GiB), `ReleaseSafe`, Metal
([record](../benchmarks/record/omnivoice.md#round-trip-and-speed-baseline-2026-11-22)):

- **Auto-voice / voice design**: 1.15–1.30× real time (short 2.16 s in 1.81 s;
  medium 6.19 s in 4.76 s; code-switching 7.57 s in 6.11 s); load ~180 ms;
  peak RSS 408 MiB.
- **Zero-shot voice cloning**: 0.80–0.84× real time with a 2.16 s reference
  clip; first-use CPU reference encoding takes ~1.0 s (cached thereafter in
  `voice.json`).

## Known limits

- Masked diffusion generates an entire text chunk (32 steps) before decoding
  audio, so time-to-first-audio equals one chunk's diffusion time (~1.8–6.1 s)
  rather than one frame.
- Zero-shot voice cloning requires a saved transcript (`--text` /
  `reference_text`) and cannot be combined with `--instruct` / `instructions`.
- Voice design accepts only OmniVoice's fixed attribute tags (not free-form
  descriptions).
- CPU synthesis is a reference path (~120× slower than real time); interactive
  use requires Metal.




