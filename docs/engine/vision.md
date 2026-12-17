<!-- kind: reference -->
# Vision through the companion projectors

A *projector file* is a model's `mmproj` companion: a GGUF of architecture
`clip`. Given a decoded image, a projector returns one *feature row* per
output token at the language model's embedding width. The prompt carries
an *image span*, a run of placeholder tokens; at prefill the engine
writes the feature rows where those tokens' embedding rows would be.
Three projectors are kept: Qwen3-VL's merger (Qwen4), Gemma 4's SigLIP
encoder (Gemma 4 E4B, MedGemma 2, EmbeddingGemma 2), and Inkling 2's ViT.
Each has a CPU reference with F64 accumulation and a Metal plan checked
against it. Per-model facts are on [gemma4.md](../models/gemma4.md),
[qwen4.md](../models/qwen4.md), [inkling2.md](../models/inkling2.md) and
[embeddinggemma.md](../models/embeddinggemma.md).

## Code map

| File | Holds |
| --- | --- |
| `inference/src/vision/root.zig` | the package's surface: `Span`, `max_image_tokens` (4,096), and the adapters under their public names |
| `inference/src/media/image.zig` | `Rgb8`, `decode` (ImageIO on macOS), `decodePpm` (any platform) |
| `inference/src/media/image_bridge.m` | the ImageIO decoder behind `nu_image_decode` |
| `inference/src/media/preprocess.zig` | `smartSize`, `resizeLetterbox`, `resize`/`resizeWith` (bicubic, Lanczos), `patches` |
| `inference/src/blocks/vision/projector.zig` | `Projector` and `Grid`: one loaded projector whatever its family |
| `inference/src/blocks/vision/rows_cpu.zig` | `rowsTimes`, the batched F64 products of the CPU references |
| `inference/src/blocks/vision/plan_metal.zig` | `Weight`, `created`, `wrapped`, `weight`, `paddedDown`, shared by the Metal plans |
| `inference/src/blocks/vision/attention_metal.zig` | `Spans`, `Window`: the encoders' bidirectional attention on Metal |
| `inference/src/families/qwen3vl/` | `model.zig` (`bind`, `gridFor`, `Runtime`), `gpu.zig` (`Plan`) |
| `inference/src/families/gemma4/vision.zig`, `vision_gpu.zig` | `gemma4v`: `bind`, `gridFor`, `googleGrid`, `Runtime`; `Plan` |
| `inference/src/families/inkling2/vision.zig`, `vision_gpu.zig` | `inkling2v`: `bind`, `layoutFor`, `prepare`, `Runtime`; `Plan` |
| `inference/src/engine/media.zig` | `Vision`, `PreparedImage`, `ImagePrefill`, `MediaPrefill` |
| `inference/src/engine/open.zig` | `Engine.loadVision`, `encodeImage`, `imagePadId`, `locateImageSpans`, `mediaSpans` |
| `inference/src/kinds/embedding.zig` | `Embedder.encodeImage`, EmbeddingGemma 2's image path |
| `inference/checks/generation.zig` | `visionCheck` (`--vision-check`), `--vision-pin`, `--vision-profile` |

## Contracts and invariants

### The contract

`Projector.init(alloc, io, doc, view, backend)` binds the file and builds
its executor in place: `inkling2v.matches` is tried first, then
`gemma4.kindOf` (`clip.vision.projector_type = gemma4v`), and anything
else goes to `qwen3vl.bind`, which accepts only
`clip.projector_type = qwen3vl_merger`. A null `backend` selects the CPU
reference. The executor borrows the binding, so a `Projector` must not
move after `init`, and the mapped file must outlive it. The engine keeps
the projector in a heap-allocated `media.Vision` for that reason.

The methods the engine and the checks call:

- `grid(size)` gives an image's placeholder grid, `width_tokens ×
  height_tokens`, under the cap in effect.
- `prepare(alloc, rgb, grid)` resizes the image and lays out the patch rows.
- `encode(patches, grid, out)` fills `grid.tokens() × outputWidth()`
  floats.
- `outputWidth()` is the language model's width. `loadVision` refuses a
  mismatch with the artifact's `<architecture>.embedding_length`
  (`VisionSourceMismatch`).
- `tokenRange()` and `limitTokens(requested)`: a null request is the
  family's maximum; a number is clamped into `[min, max]`, so one
  setting (`generation.image_max_tokens`) serves every family.

| Family | Tokens | Token side | Resize |
| --- | --- | --- | --- |
| Qwen3-VL | 8–1,024 | 32 px (patch 16, merge 2) | smart size, bicubic letterbox |
| Gemma 4 | 70–1,120 | 48 px (patch 16, pool 3) | smart size, bicubic letterbox |
| Inkling 2 | 1–4,096 | 40 px (patch 20, merge 2) | padded; bicubic only past the cap |

**Decoding.** `image.decode` refuses more than 32 MiB of bytes
(`max_bytes`) or 64 M pixels (`max_pixels`). Both are host constants.
On macOS, `image_bridge.m` reads PNG, JPEG, HEIC, WebP, TIFF, GIF and
BMP through `CGImageSourceCreateWithData`. An 8-bit RGB image whose alpha
is straight is copied as stored, with alpha dropped and no colour
conversion; drawing it into a context would premultiply translucent
pixels. Any other layout is drawn into an RGBA8 context. The Linux build
has no bridge: `decodePpm` reads P6 PPM only, which the fixtures use.

**Preprocessing.** `smartSize` rounds each side to the grid, then scales
the image into `[min_pixels, max_pixels]`. A side held at one cell cuts
the other, so the result never passes the maximum. The resize matches
Pillow's `ImagingResample`: weights normalized in F64 and rounded to
22-bit fixed point, then a horizontal pass and a vertical pass through
8 bits. `resizeWith(…, .torchvision)` rounds the weights as torchvision's
uint8 path does; EmbeddingGemma 2 uses it. `patches` writes rows in the
merge walk (blocks raster, then top-left, top-right, bottom-left,
bottom-right inside a block), each channel-planar (`c · patch² + ky ·
patch + kx`). Values are `(v/255 − mean)/std`, then `· scale + bias`,
rounded to F16 when `half` is set, as the reference's im2col reads them.

### Image spans in the language model

`Span { start, count, width_tokens, height_tokens }` is one run of the
profile's placeholder (`Profile.imagePlaceholder`: `<|image_pad|>` for
Qwen4, `<|image|>` for Gemma 4, `<|unused_200054|>` for Inkling 2).
`Engine.mediaSpans` pairs the image placeholder's runs with the prepared
images, and the audio placeholder's runs with clips, in token order. A
run whose length differs from its item's row count, or an item with no
run, is `ImageSpanMismatch`. `runLoop` hands the spans and the
concatenated rows (`ImagePrefill`) to `Model.prefillVision`. Speculation
is off for that prefill; decode afterwards is unchanged.

- **Qwen4** registers each span in the session (`model.addSpans`). A span
  row's rotary triple is `(t, t + i / columns, t + i % columns)`, and the
  span advances the text position by `max(width_tokens, height_tokens)`
  (`Session.ropeTriple`). The sections `[11, 11, 10]` interleave the axes
  over the rotary pairs: pair i turns with axis `i mod 3`
  (`cpu.rope.applyMultiAxis`, the Metal plan's `syncRope`). Cache row and
  rotary position then differ for the rest of the session. A truncation
  inside a span is `SpanStraddlesPosition`.
- **Gemma 4** feeds a span's rows unscaled, since the √width embedding
  scale applies to token rows only. They take the padding token's
  per-layer embedding and attend causally. The CPU runtime runs a span as
  one batched pass per layer (`prefillSpan`). The Metal plan runs it as
  one chunk: `loadVision` reserves rows for the largest image at the cap
  (`reserveVisionRows`, when `Projector.bidirectional()` holds).
- **Inkling 2** feeds image rows past the token norm, causally. The Metal
  plan chunks text runs and spans separately.

### The Qwen3-VL projector

The file is `clip.projector_type = qwen3vl_merger`, image size 768. It has
27 pre-LayerNorm blocks of width 1,152 (16 heads of 72, FFN 4,304), patch
16, merge 2, LayerNorm ε 1e-6, and `clip.use_gelu` set. The projection
width is checked against `output_widths`, which holds only 2,048 (Qwen4).
A file with deepstack layers is refused. Graph:

1. The two temporal slices of the 3-D patch convolution are summed into
   one F32 kernel (`patchKernel`), then the bias is added.
2. The 48×48 learned position table is bilinearly resized to the patch
   grid with corners aligned (`positionRows`).
3. Each block: LayerNorm; fused QKV with bias; 2-D RoPE, with pairs
   `[0, 18)` turned by the patch's y and `[18, 36)` by its x, at base
   1e4 (`ropeTable`); full bidirectional attention at `1/√72`; output
   projection; residual; LayerNorm; tanh-GELU FFN; residual.
4. `v.post_ln`, then each 2×2 block's four rows concatenated to 4,608
   through `mm.0`, GELU, and `mm.2` to the output width.

The Metal plan (`qwen3vl/gpu.zig`) records all of it in one command
buffer. It wraps the mapped weights in place, except the summed patch
kernel and the FFN down matrices, whose 4,304 columns are zero-padded to
the tile's 4,352 (`paddedDown`). Activations are sized for
`max_patches` = 4,096.

### Gemma 4's projectors

`gemma4v` is a 16-block SigLIP encoder of width 768 (12 heads of 64, FFN
3,072), selected by `clip.vision.block_count` (`siglip.small`). The 3×3
pool makes one token per 48×48 pixels, in raster order. Per image:

- patches of `2x − 1` rounded to F16 (`patchOptions`), the F32 patch
  kernel without a bias, plus the x and y rows of the position table
  (`positionRows`, a `[768, 10240, 2]` table);
- per block, all norms RMS with ε 1e-6: `x += rms(W_o · attn(h)) ·
  attn_post_norm` with `h = rms(x) · ln1`. q, k and v have no biases; q
  and k get a per-head RMS with a weight, v one without. 2-D NEOX RoPE at
  base 100 turns the first half-head by the patch's x and the second by
  its y. Attention is bidirectional at scale 1;
- then `x += rms(W_down(gelu_tanh(W_gate h) ⊙ W_up h)) · ffn_post_norm`
  with `h = rms(x) · ln2`;
- the 3×3 average pool times √768 (`poolRows`), an RMS norm without a
  weight, and `mm.input_projection` to the output width.

The E4B's and MedGemma 2's matrices are *clipped linears*,
`clamp(W · clamp(x, in), out)`, with optional F32 scalars per matrix
(`Clamp`, `clampBounds`). EmbeddingGemma 2's have none. The gate is tanh
GELU whether or not the file records `clip.use_gelu`; a file naming
another gate (`clip.use_silu`, or `clip.use_gelu = false`) is refused.
`Activation.gelu_quick` exists only so a check can match fixtures that an
oracle ran with that default. A file's `a.*` and `mm.a.*` tensors belong
to the audio encoder ([audio.md](audio.md)) and are left unbound.
`googleGrid` is Google's processor grid under the budgets 70, 140, 280,
560 and 1,120, used by `Embedder.encodeImage`. The Metal plan pools on the
host between two command buffers, applies clamps as `clamp` dispatches
around each matmul, and pads the FFN down matrices to a multiple of 64.

### Inkling 2's projector

The file is `inkling2v`: 23 pre-LayerNorm blocks of width 1,024 (16 heads
of 64, FFN 4,096), patch 20, merge 2, LayerNorm ε 1e-5. Matrices are F16
with F32 biases. Both residual branches have per-channel layer scales
`ls1`/`ls2`. There is a `v.pre_ln` and no post-norm, a class token, a
32×32 position table, and the adapter `mm.1`/`mm.2` (4,096 → 4,096 →
2,304) without biases.

- `layoutFor` pads each side up to a multiple of 40 with `pad_value`
  before normalization. Only if that passes the cap is the image resized
  (bicubic), keeping its aspect ratio.
- Row 0 is the class token at rotary position (0, 0); patch (x, y) sits
  at (x + 1, y + 1). Adjacent-pair RoPE at base 1e4: pair j < 16 turns by
  the column, j ≥ 16 by the row. Attention is bidirectional at scale 1/8.
- Per block: `x += ls1 ⊙ (W_o·attn(LN(x)·ln1 + b) + b)`, then
  `x += ls2 ⊙ (W_down·gelu_erf(W_up·(LN(x)·ln2 + b) + b) + b)`.
- `merge2x2` drops the class row. Token (ox, oy) holds, at element
  `s · 1024 + c`, channel c of patch `(2ox + dx, 2oy + dy)` with
  `s = 2dy + dx`. Then `mm.1`, erf GELU, `mm.2`.

The CPU reference multiplies through `rows_cpu.rowsTimes`. The Metal plan
widens the patch kernel to F32, pads it from 1,200 to 1,216 columns, and
merges on the host between two command buffers. Activations are sized for
16,385 rows.

### Encoder attention

All three encoders' bidirectional attention on Metal goes through
`attention_metal.Spans` over the segments kernels with materialized F32
scores (`Backend.attentionSegmentsGrouped`; `nu_segments_scores`,
`nu_segments_stats`, `nu_segments_values` in `kernels/encoders.metal`). A
`Spans` holds per-row `[begin, end)` bounds and query tiles for one
window covering every row. The score buffer holds `score_capacity`
floats (128 MB), and an image runs in as many chunks as its strips need.
`plan` writes host-visible bounds, so it must run before the command
buffer that reads them, and never while one is in flight. Device buffers
belong to the backend ([metal.md](metal.md)).

## How it is verified

- **Unit tests** (`zig build test`): `preprocess.zig` (smart size,
  letterbox, Pillow and torchvision resizes against
  `inference/src/media/fixtures/synthetic-96x64*.ppm`); each adapter's
  `bind` against its weight-free inventory
  (`inference/src/families/qwen3vl/fixtures/qwen4-mmproj.json`,
  `gemma4/fixtures/gemma4-e4b-mmproj.json`,
  `medgemma-2-mmproj.json`, `inkling2/fixtures/inkling2-mmproj.json`),
  including refusals for a wrong projector type or a changed shape;
  `capWithin`; `featureRow` and `addSpans`.
- **Kernels** (`zig build test-metal`, part of `make check-gpu`): LayerNorm,
  bias, layer-scale, GELU and the segments attention against F64
  references on the encoders' shapes.
- **Gates** (`make verify`, `nuclis-verify`): `qwen4-media-metal-vision`,
  `gemma4-media-metal-vision`, `inkling2-media-metal-vision`, and their
  `-cpu-` twins in the full tier. Each runs `verify-harness generation
  <model> --vision-check <mmproj>` on the synthetic 96×64 image and
  compares:
  - the feature rows with the pinned rows under
    `inference/src/vision/fixtures/` (Qwen4 and Inkling 2 within 1e-5 and
    1e-4: nuclis's own CPU rows, written by `--vision-pin`; Gemma 4 E4B
    against an oracle within 0.2 max abs and 2.5e-2 relative RMS;
    MedGemma 2 against its own CPU rows within 1e-4);
  - on the pinned rows, the rendered prompt's tokens and best logits
    where the fixture has them, and the first greedy tokens;
  - each decode step after the image against one batched prefill of the
    same tokens, within the family's chunk bound.
- EmbeddingGemma 2's image path is gated by
  `embeddinggemma-exact-metal-images` and `embeddinggemma-exact-cpu-images`
  against `fixtures/embeddinggemma/`.

## Key decisions

- **One `Projector`, three adapters.** The file's projector type picks
  the family; callers never name an adapter.
- **Pixels exactly as the reference reads them.** Fixed-point Pillow
  resampling, F16 patch rounding and unpremultiplied alpha cost little
  and remove a source of row drift.
- **The cap is a smaller grid, not a crop.** Fewer tokens, the same image.
- **Spans are causal on every kept family.** The text plans need no
  vision-specific attention mode. Gemma 4 keeps a span in one chunk.
- **Host constants bound every input.** Bytes, pixels and tokens are
  limited before any allocation that scales with the image.
