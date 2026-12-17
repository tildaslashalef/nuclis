<!-- kind: reference -->
# EmbeddingGemma 2

[EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Google
DeepMind, Apache-2.0) is the `embedding` family: it maps text, images,
audio, and mixtures of them in one input to a single 768-dimensional,
L2-normalized vector. It decodes nothing. Its catalogue entry is
`embeddinggemma-2`, the default of its kind, so `embed.model` names it
unless the configuration overrides it ([catalogue.md](catalogue.md));
`nuclis embed` and `POST /v1/embeddings`
([api-embeddings.md](../guide/api-embeddings.md)) run it. A GGUF whose
header says `gemma-embedding2` registers as `"kind": "embedding"` through
`nuclis model pull <owner/repo> --register <name>`.

## Architecture and numerical contract

A 24-block Gemma 4–style text model with bidirectional attention; the
vision and audio encoders are Gemma 4's, in one mmproj file
([gemma4.md](gemma4.md)). `model.Config` is the pinned file's shape, and
`validateMetadata` holds every `gemma-embedding2.*` key to it: any other
value, an unknown key, or a causal file is `UnsupportedConfiguration`.

| Fact | Value (`model.zig`) | Unlike Gemma 4 |
| --- | --- | --- |
| Blocks (sliding / global) | 24 (20 / 4; global at 5, 11, 17, 23, from `sliding_window_pattern`) | |
| Width, FFN, output | 512, 2,048, 768 (`embedding`, `feed_forward`, `embedding_out`) | an `output.weight` projection, not a tied head |
| Heads | 4 query; KV 2 × 256 (sliding) / 1 × 512 (global) (`Kind.kvHeads`, `Kind.headSize`) | global layers have their own `attn_v` |
| Attention | bidirectional, no cache; sliding layers see `\|i − j\| ≤ 512` (`half_window`) | a symmetric window (`sliding_window` 1,024 is its full width) |
| Per-layer inputs | 512 wide, from `per_layer_model_proj` alone | no token table, no `/√2` |
| RoPE | NeoX over the whole head, base 1e6 global / 1e4 sliding (`Kind.ropeBase`) | no `rope_freqs` |
| Norm epsilon | 1e-6 (`rms_epsilon`) | |
| Pooling | mean over every row (BOS, prefix, EOS included), then L2 (`cpu.pool`) | no logits, no soft-cap |
| Vocabulary | 262,144 (Gemma 4's) | |
| Context | 8,192 tokens per input, every modality together (`max_tokens`) | the header's `context_length` is the base model's and is not read |

Per block, as Gemma 4: raw-weight RMS norms, Q/K norms, a weightless V norm,
attention scale 1.0, a tanh-GELU gated FFN, then the per-layer input
`x += rmsnorm_w(proj · (gelu(inp_gate · x) ⊙ ple[l]), post_norm)` and the
per-layer output scale (`layer_output_scale`, one F32 scalar). Token rows
are scaled by √512; projector rows are taken as they are.

**Precision: F32 only.** The activations exceed F16's range (Google's card
warns against float16), so residuals, activations, and attention stay F32.
`model.executableEncoding` admits F32, Q8_0, and BF16 matrices only (a
K-quant is `UnsupportedTensorEncoding`: its prefill tiles hold activations
as half), and Metal runs each of them on the generic F32 tile; no
half-operand tile runs this family.

### Files and encodings

The catalogue pins the Q8_0 text file (309,855,520 B, 413 tensors, its
`per_layer_model_proj` kept BF16) and the BF16 mmproj (982,074,880 B, both
encoders); text needs only the first, images and audio take it with
`--with mmproj`. Q8_0 because embedding is one prefill-only pass, so weight
bandwidth barely matters, while stored vectors pay quantization noise
forever. The unpinned BF16 text file is what the `google`, `images`, and
`audio` gates measure the accuracy claim on.

## Tokenizer and task prefixes

The Gemma 4 vocabulary (`tokenizer.ggml.model = "gemma4"`); an input is
`<bos>` … `<eos>`. Text parts are **literal**: a control token's spelling in
a document is text, never the token, and media positions come from the
order of the parts, so content cannot change an input's framing.

No task is implied. With `--task` (or the API's `task`), the prefix opens
the input, before any media part (`Task.prefix` in
`app/embedding/request.zig`):

| Task | Prefix |
| --- | --- |
| `search_query`, `question_answering`, `fact_checking`, `code_retrieval` | `task: search result \| query: `, `task: question answering \| query: `, … |
| `classification`, `clustering`, `similarity` | `task: classification \| query: `, …, `task: sentence similarity \| query: ` |
| `document` | `title: {title or none} \| text: ` |

**Widths.** The leading 768, 512, 256, or 128 values, renormalized, are
trained embeddings (`embedding.widths`, `embedding.truncate`); others are
`UnsupportedDimensions`. Vectors of different widths or files are not
comparable, and each response names its space
(`embeddinggemma-2@6f1bd4ac6c5d/768` for the catalogue's file).

## The input contract

One input is an ordered list of parts and gives one vector, in one pass of
at most 8,192 tokens (`Embedder.prepare`). An input over the limit is
refused unless the request truncates, which keeps the final EOS and reports
the cut.

| Part | Becomes | Budget |
| --- | --- | --- |
| Text | its tokens | 1 per subword |
| Image | `<\|image>`, the projector rows, `<image\|>` | 70, 140, 280 (default), 560, or 1120 |
| Audio | `<\|audio>`, the projector rows, `<audio\|>` | 25 per second, at most 30 s (`max_audio_seconds`) |

**Images** follow Google's `Gemma4ImageProcessor`, not the chat path's
pipeline (`Embedder.encodeImage`): the stored 8-bit values (alpha dropped,
no colour management), the largest 48-pixel grid of the image's ratio within
the budget (`gemma4v.googleGrid`), torchvision's antialiased bicubic
(`preprocess.resizeWith(…, .torchvision)`), F32 patches `2x − 1`, and
`gelu_pytorch_tanh` in the encoder's FFN. The vision encoder is built on the
first image.

**Audio** is 16 kHz mono, Google's log-mel frames, and the Gemma 4
conformer ([audio.md](../engine/audio.md)), whose layer-norm epsilon is read
from this file's header (1e-6) (`Embedder.encodeAudio`). The encoder is
built on the first clip. A 16 kHz mono 16-bit WAV is read exactly; other
formats go through the platform's resampler.

## Code map

| File | Holds |
| --- | --- |
| `inference/src/families/embeddinggemma/root.zig` | the family's surface: `model`, `cpu`, `gpu` |
| `inference/src/families/embeddinggemma/model.zig` | `architecture`, `Config`, `Kind`, `executableEncoding`, `Binding`, `bind`, `inventoryDocument` |
| `inference/src/families/embeddinggemma/cpu.zig` | `Runtime.init`, `Runtime.embed`, `inputRows`, `pool`: the F32 CPU reference, no resident F32 copy (each matrix decoded into one reused scratch before its matmul) |
| `inference/src/families/embeddinggemma/gpu.zig` | `Plan.create`, `Plan.run`, `Plan.destroy`, `max_rows`, `batchRows`: the Metal plan |
| `inference/src/families/embeddinggemma/fixtures/` | the pinned files' tensor inventories (`embeddinggemma-2-q8_0.json`, `embeddinggemma-2-mmproj.json`), bound by the default tests with no download |
| `inference/src/kinds/embedding.zig` | `Embedder` (open, prepare, embed, embedBatch, the media encoders), `widths`, `truncate`: the kind's contract |
| `app/embedding/` | the request shape (`Task`, `Part`, `Input`) the command and the server share |
| `inference/checks/embeddinggemma.zig` | the `verify-harness` check every gate runs |

**On Metal** (`gpu.Plan`) inputs sit back to back in batches of at most
8,192 rows, each starting on an 8-row boundary (`batchRows`); padding rows
are a zero-input segment of their own. Attention reads each row's
`[begin, end)` from a bounds buffer, its query tiles never mix inputs, and a
global layer's scores run in chunks of at most 128 MB. Token rows are
decoded and pooling done on the host with the CPU's own functions, so a
vector does not depend on what it is packed with, bit for bit.

## Verification

<!-- gen:gates:embeddinggemma -->
| Gate | Tier | Model | Fixture |
| --- | --- | --- | --- |
| `embeddinggemma-exact-cpu-traces` | `full` | `embeddinggemma-2` | |
| `embeddinggemma-exact-cpu-vectors` | `full` | `embeddinggemma-2` | |
| `embeddinggemma-exact-cpu-google` | `full` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
| `embeddinggemma-exact-cpu-images` | `full` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
| `embeddinggemma-exact-cpu-audio` | `full` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
| `embeddinggemma-exact-metal-vectors` | `fast` | `embeddinggemma-2` | |
| `embeddinggemma-exact-metal-google` | `fast` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
| `embeddinggemma-exact-metal-images` | `fast` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
| `embeddinggemma-exact-metal-audio` | `fast` | `~/.nuclis/models/unsloth/embeddinggemma-2-GGUF/embeddinggemma-2-BF16.gguf` | |
<!-- /gen -->

The image and audio gates also take the pinned mmproj. Every gate runs
`verify-harness embeddinggemma`, which reads its recorded oracles from
`fixtures/embeddinggemma/` (inputs, vectors, image and audio cases; their
provenance is `fixtures/provenance.zon`). `embeddinggemma-exact-metal-vectors`
is the family's representative gate. Run them with
`make verify NAME=embeddinggemma-*`; the `full` (CPU) tier runs under
`make verify-all` ([gates.md](../guide/gates.md)).

| Variant | Holds |
| --- | --- |
| `traces` | every stage of two texts against a recorded F32 pass over the same weights |
| `vectors` | 97 texts on the Q8_0 file, cosine ≥ 0.99999; on Metal, packed batches equal one at a time bit for bit |
| `google` | 97 texts on the BF16 file against Google's float32 vectors, cosine ≥ 0.9999999 |
| `images` | the vision encoder against recorded projector rows, then images through Google's pipeline, cosine ≥ 0.9999999 |
| `audio` | log-mel frames within 1e-4 of Google's extractor, the encoder against recorded rows, every clip, cosine ≥ 0.9999999 |

The accuracy claim is the BF16 file against Google's float32 pipeline:
`1 − cos` about 4e-12 on text, images, and audio, the size of summation
order. The Q8_0 file costs about 5e-5 of cosine on text. Speed is recorded
in [benchmarks.md](../benchmarks.md).

## Key decisions

- **Q8_0 text, BF16 projector.** Weight bandwidth is cheap in one pass;
  quantization noise in stored vectors is not.
- **F32 operands throughout.** The F16 hazard rules out every half-operand
  tile, so the family pays the 20–25 % such a tile would save.
- **Literal text.** Framing comes from the parts, never from text a
  document carries.
- **Google's processor for media**, not the chat path's, so vectors match
  Google's.

## Known limits

- Video is not embedded.
- On Linux, images and audio are refused (`unsupported_feature`): the
  decoders are the macOS bridges.
- A text containing a control token's spelling differs from Google's
  vector, which parses it.
- Image budgets are the five Google's processor takes; a clip over 30 s is
  refused unless truncated.
- The binding is narrow: only the pinned shape opens.
