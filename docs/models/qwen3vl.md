<!-- kind: reference -->
# Qwen3-VL projector

The Qwen3-VL vision tower, kind `vision projector`: not a chat family and
no catalogue entry of its own, but the image encoder of the `mmproj`
companion that [Qwen4 35B-A3B](qwen4.md) pulls with it
(`clip.projector_type = qwen3vl_merger`). It turns an image into one
feature row per 2×2 block of 16-pixel patches at the language model's
width, which the text model reads in place of its image placeholders.

| Used by | Companion file | Size | Output width |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b` | `unsloth/Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf` | 902,822,144 B | 2,048 |

`nuclis model pull qwen4-35b-a3b --with mmproj` fetches it at the entry's
pinned commit ([catalogue.md](catalogue.md)). The other projectors are
separate networks in their families: Inkling 2's `inkling2v`
([inkling2.md](inkling2.md)) and Gemma 4's vision and audio encoders
([gemma4.md](gemma4.md)). They reuse this family's GGUF binder (`Binder`),
its metadata readers (`stringValue`, `unsignedValue`, `floatTriple`), its
`Norm` and `Linear` types, and its `Error` set, which is why
`inference/src/families/qwen3vl/` stands as a family of its own.

## Architecture

The constants of `model.zig`; `bind` checks each metadata key against them
and rejects any other value with `UnsupportedConfiguration`:

| Fact | Value | Key |
| --- | --- | --- |
| Architecture | `clip`, projector `qwen3vl_merger` | `general.architecture`, `clip.projector_type` |
| Blocks | 27 pre-LayerNorm transformer blocks (`blocks`) | `clip.vision.block_count` |
| Width | 1,152 (`hidden`); FFN 4,304 (`ffn`) | `clip.vision.embedding_length`, `feed_forward_length` |
| Heads | 16 of 72 (`heads`, `head_dim`), bidirectional | `clip.vision.attention.head_count` |
| Patch | 16 pixels (`patch`); image size 768 declared | `clip.vision.patch_size`, `image_size` |
| Merge | 2×2 (`merge`): 4,608-wide merged rows | `clip.vision.spatial_merge_size` |
| Output | 2,048 (`output_widths`) | `clip.vision.projection_dim` |
| LayerNorm ε | 1e-6 | `clip.vision.attention.layer_norm_epsilon` |
| Activation | GELU (tanh form) | `clip.use_gelu` true |
| Positions | a learned 48×48 table (`position_side`) plus 2D RoPE, base 10,000 | |
| Normalization | per-channel mean and std from the file (0.5, 0.5) | `clip.vision.image_mean`, `image_std` |
| Deepstack | none: any deepstack layer is refused | `clip.vision.is_deepstack_layers` |

### Forward pass

`Runtime.encode` (CPU) and `Plan.encode` (Metal) compute the same schedule:

1. **Grid.** `gridFor` sizes the image to a multiple of 32 pixels (one
   merge block) by the shared smart-size rule, between 8 and the caller's
   maximum of at most 1,024 output tokens (`min_tokens`, `max_tokens`),
   so one image is at most 4,096 patches. Larger images are scaled down.
2. **Patches.** Each 16×16×3 patch, normalized by the file's mean and
   std, in merge order (`patchPosition`: each 2×2 block's four patches
   consecutive). The file's 3D patch convolution has two temporal slices
   (`v.patch_embd.weight`, `.weight.1`); a still image is both frames, so
   `patchKernel` sums them once at load into one F32 `1,152 × 768`
   matrix. Then the patch bias.
3. **Positions.** `positionRows` resizes the 48×48 learned table
   bilinearly to the patch grid, corners aligned, and adds it.
4. **Blocks**, 27 times:
   - `h = LayerNorm₁(x)`; `qkv = W_qkv h + b` (fused, 3,456 wide).
   - RoPE on each Q and K head, split-half pairs `(j, j + 36)`: pairs 0–17
     turn with the patch's row `y`, pairs 18–35 with its column `x`, both
     at frequencies `10000^(−2j/36)` (`ropeTable`; F64 angles rounded to
     F32, as the text tables are).
   - Attention over every patch, scale `1/√72`; `x += W_out o + b`.
   - `x += W_down GELU(W_up LayerNorm₂(x) + b) + b`.
5. **Merge.** `v.post_ln`, then each merge block's four rows concatenated
   (4,608), `mm.0` (4,608 → 4,608), GELU, `mm.2` (4,608 → 2,048).

## Files and encodings

334 tensors: per block `ln1`, `attn_qkv`, `attn_out`, `ln2`, `ffn_up`,
`ffn_down` (weight and bias each), the two patch slices and their bias,
the position table, `v.post_ln`, `mm.0`, and `mm.2`. `bind` takes every
tensor by name and shape and rejects a missing, duplicated, misshapen, or
unexpected one (`MissingTensor`, `DuplicateTensor`, `InvalidTensorShape`,
`UnexpectedTensor`).

- Vectors, the patch kernel, and the position table are F32.
- Weight matrices may be F32, F16, BF16, or Q8_0, all through the generic
  decoders on both executors; the pinned file stores BF16.
- `ffn_down` must be an element encoding (F32, F16, or BF16): the Metal
  plan pads its 4,304 columns to the tile's 4,352 (`ffn_padded`).

## Code map

All under `inference/src/families/qwen3vl/`:

| File | Holds |
| --- | --- |
| `model.zig` | the constants, `bind` and `Binding`, `Binder`, `gridFor`, `patchPosition`, `ropeTable`, `positionRows`, `patchKernel`, `layerNorm`, and `Runtime`, the CPU reference (every product through `cpu.matvec` with F64 accumulation, LayerNorm and attention in F64) |
| `gpu.zig` | `Plan`: the reference's schedule as one command buffer, over the batched matmul tiles, the LayerNorm, bias, and GELU kernels, materialized-score attention over the whole patch set, and the per-row RoPE table |
| `root.zig` | re-exports `model` and `gpu` |

The host builds the position rows, the rotary table, and the summed patch
kernel for both executors. Weights on Metal are the mapped file's bytes
wrapped in place, except the summed patch kernel and the padded
`ffn_down` copies. The plan sizes its activations for the largest image.

`inference/src/blocks/vision/projector.zig` opens a companion file by its
projector type and picks `Runtime` or `Plan` by backend; the text side
places the feature rows (`prefillVision` in Qwen4's executors, which give
each image row the span's three-axis rotary position). The vision
pipeline as a whole is [vision.md](../engine/vision.md).

## Verification

This family has no `verify.zon`: the Qwen4 gates exercise it end to end
([qwen4.md § Verification](qwen4.md#verification)).

| Gate | Tier | What it holds |
| --- | --- | --- |
| `qwen4-media-metal-vision` | fast | Metal: a synthetic image's feature rows, the greedy tokens after it, and decode after it against one prefill |
| `qwen4-media-cpu-vision` | full | the same on the CPU reference |

Run them with `make verify NAME=qwen4-media-*`, or every tier with
`make verify-all`; both take `mmproj-BF16.gguf` by path.

- `fixtures/qwen4-mmproj.json` beside the code is the pinned file's header
  and tensor inventory, read by `inventoryDocument`; the unit tests in
  `model.zig` bind it with no download, and Gemma 4's vision tests start
  from it too.

Speed: [benchmarks.md](../benchmarks.md).

## Key decisions and known limits

- **One image, at most 1,024 tokens.** The bound keeps an image at 4,096
  patches, the bidirectional attention's row limit; images are scaled
  down to fit, never tiled.
- **Still images only.** The two temporal slices are summed at load; video
  input is not offered.
- **No deepstack.** A file with deepstack layers would feed extra rows into
  the language model's early layers; the graph does not, so `bind`
  refuses one.
- **One output width.** Only 2,048, Qwen4's embedding width, is accepted;
  another backbone's width is `UnsupportedConfiguration` until a model
  that needs it is pinned.
- **F64 CPU reference.** The CPU accumulates in F64, so it is the
  reference the Metal plan's F32 arithmetic is held to.
