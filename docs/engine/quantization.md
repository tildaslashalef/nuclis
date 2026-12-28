<!-- kind: reference -->
# Quantized encodings

A GGUF tensor stores its values in an encoding: a block of a fixed number
of values in a fixed number of bytes. nuclis sizes
<!-- gen:encodings-count -->14<!-- /gen --> encodings, decodes thirteen of
them on the CPU, and writes two KV cache formats (Q8_0 and FP8 E4M3FN) at
run time. The layouts live in `inference/src/core/encoding.zig`; the CPU
decoders, the cache encoders, and the codebooks live in
`inference/src/core/quant/`. The decoders are the numerical reference:
every Metal decoder and every CPU matrix product is held to them
([cpu-reference.md](cpu-reference.md),
[metal-kernels.md](metal-kernels.md)).

<!-- gen:encodings -->
| ID | Encoding | Values per block | Bytes per block |
| --- | --- | --- | --- |
| 0 | `F32` | 1 | 4 |
| 1 | `F16` | 1 | 2 |
| 2 | `Q4_0` | 32 | 18 |
| 8 | `Q8_0` | 32 | 34 |
| 10 | `Q2_K` | 256 | 84 |
| 12 | `Q4_K` | 256 | 144 |
| 13 | `Q5_K` | 256 | 176 |
| 14 | `Q6_K` | 256 | 210 |
| 18 | `IQ3_XXS` | 256 | 98 |
| 20 | `IQ4_NL` | 32 | 18 |
| 21 | `IQ3_S` | 256 | 110 |
| 23 | `IQ4_XS` | 256 | 136 |
| 30 | `BF16` | 1 | 2 |
| 40 | `NVFP4` | 64 | 36 |
<!-- /gen -->

Any other ID has no layout, so a GGUF file holding one is rejected when its
directory is parsed, with the tensor named ([formats.md](formats.md)).
Q2_K is sized but never decoded: MedGemma 2 E4B stores its 36 shared-KV
tensors in Q2_K, which no graph reads, and binding must still size every
tensor. That file's other low-bit matrices are IQ3_XXS, which is decoded.

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| [encoding.zig](../../inference/src/core/encoding.zig) | `layout(id)`, `Layout.byteCount(dims)` | block sizes; the only list of known IDs |
| [quant/decode.zig](../../inference/src/core/quant/decode.zig) | `row(id, bytes, out)`, `validateRow(id, bytes, elements)`, `ue4m3`, `e2m1_values`, `fp8E4m3Decode`, `fp8E4m3Row` | CPU row decoders |
| [quant/encode.zig](../../inference/src/core/quant/encode.zig) | `q8_0Row(input, output)`, `fp8E4m3Encode`, `fp8E4m3Row(input, output)` | the Q8_0 and FP8 E4M3FN encoders of the attention cache |
| [quant/iq3-grid.zig](../../inference/src/core/quant/iq3-grid.zig) | `values` (512 entries) | the IQ3_S codebook |
| [quant/iq-codebooks.zig](../../inference/src/core/quant/iq-codebooks.zig) | `iq3_xxs` (256 entries) | the IQ3_XXS codebook |
| [quant/sample.zig](../../inference/src/core/quant/sample.zig) | `row(id, random, rms, bytes)` | seeded legal blocks for generated test models |

The public names are `inference.encoding`, `inference.quant` (the decoder),
and `inference.quant_encode`.

## Contracts

`Layout.byteCount(dimensions)` requires dimension 0 (the contiguous row) to
hold whole blocks: divisibility of the whole tensor is not enough. Every
product is overflow-checked.

`quant.row(id, bytes, output)` decodes one nonempty contiguous row into
caller-owned F32. `output.len` is the element count; `bytes` must be exactly
that row's size. Both are borrowed for the call and must not overlap; the
decoder allocates nothing, performs no I/O, and retains nothing. Every check
runs first (`validateRow`): an unsupported ID is `UnsupportedTensorEncoding`,
a partial block `InvalidRowLength`, a byte count that does not match
`InvalidByteLength`. Lengths are compared by quotient, never by multiplying
a caller-supplied count. On error the output is untouched.

Bytes are read as explicit little-endian integers, so unaligned spans in a
mapped file are valid input and no host-endian aliasing occurs. F16 and
BF16 widen exactly; IEEE infinities and NaNs propagate. A successful decode
validates storage, not the fitness of the weights.

## Layouts and equations

| Encoding | Block | Value |
| --- | --- | --- |
| F32, F16 | one value | the IEEE value; F16 widened by `@floatCast` |
| BF16 | one value | the high half of an F32: `bits << 16`, never rounded |
| Q8_0 | F16 `d`, 32 signed bytes | `d · q` |
| Q4_0 | F16 `d`, 16 bytes of nibbles | `d · (q − 8)` |
| IQ4_NL | F16 `d`, 16 bytes of nibbles | `d · table[q]`, a fixed nonuniform 16-entry table |
| Q4_K, Q5_K | F16 `d`, F16 `dmin`, 12 bytes of 6-bit scales and minimums, payload | `d · scale_g · q − dmin · min_g`, 8 groups of 32 |
| Q6_K | 128 low-nibble bytes, 64 high-bit bytes, 16 signed byte scales, F16 `d` | `d · scale_g · (q − 32)`, 16 groups of 16 |
| IQ4_XS | F16 `d`, 16-bit high scale bits, 4 bytes of low scale nibbles, 128 code bytes | `d · (s_g − 32) · table[q]`, 8 groups of 32 |
| IQ3_S | F16 `d`, 64 index bytes, 8 high-bit bytes, 32 sign bytes, 4 scale bytes | `d · (1 + 2 s_g) · ±grid[i]`, 9-bit index to four magnitudes |
| IQ3_XXS | F16 `d`, 64 index bytes, 8 words of signs and scale | `d · (0.5 + s) / 2 · ±grid[i]`, 8-bit index to four magnitudes |
| NVFP4 | 4 UE4M3 scale bytes, 32 code bytes | `e2m1(q) · ue4m3(d_s)`, 4 sub-blocks of 16 |

Details that the table does not carry:

- **Nibble order.** Q4_0, IQ4_NL, and IQ4_XS put a 32-value group's first
  16 values in the low nibbles and the next 16 in the high nibbles: adjacent
  nibbles are not adjacent values. Q4_0 and IQ4_NL share the 18-byte block
  and this order; only the code-to-value map differs.
- **K scales.** In Q4_K and Q5_K the first four groups take scale and
  minimum from the low six bits of separate bytes; the last four join a
  nibble with the two high bits left over in those bytes. Q5_K's 32
  high-bit bytes give each of the eight groups one bit of the same column.
  Both share `kBlock(comptime fifth_bit, …)`.
- **Q6_K quarters.** Within each 128-value half, low nibbles pair quarters
  0/2 and 1/3, and one high-bit byte packs two bits for all four quarters.
- **IQ3_XXS signs.** Each 32-bit word holds four 7-bit sign indices and a
  4-bit scale in its top bits. The eighth sign of each octet is the parity
  of the seven, so every eight values carry an even number of negatives.
- **NVFP4.** In sub-block `s`, byte `j` holds value `j` (low nibble) and
  value `j + 8` (high nibble). E2M1 is a sign bit over the magnitudes
  {0, 0.5, 1, 1.5, 2, 3, 4, 6}; code 8 decodes to +0. All 256 UE4M3 bytes
  are defined: `0x00` and `0x7F` are 0, otherwise bit 7 is ignored and the
  low seven bits are a 4-bit exponent (bias 7) over a 3-bit mantissa,
  `man · 2⁻⁹` at exponent 0. Every product has at most six significant
  bits, so the decode is exact in F32. The per-expert F32 `.scale` tensors
  beside NVFP4 experts are not part of the block; the expert FFN applies
  them (`cpu.experts.Ffn`).

### Cache formats written at run time

- **Q8_0 (`quant_encode.q8_0Row`).** Used by the `q8_0` attention cache
  ([session.md](session.md)). Per 32-value block, `d = f16(max |x| / 127)`
  and `q = clamp(round(x / d), −127, 127)`, rounding half away from zero. A
  block whose `d` is zero or not finite stores zero codes, and a NaN codes
  as zero.
- **FP8 E4M3FN (`quant_encode.fp8E4m3Row`, `quant.fp8E4m3Row`).** Used by
  the `fp8_e4m3` attention cache: plain, unscaled OCP `float8_e4m3fn`
  (1 byte/element, S=1, E=4 bias 7, M=3; finite `[-448, +448]` plus quiet
  NaN `0x7F`/`0xFF`, no infinities). Encoded with pure `u32` IEEE-754
  round-to-nearest-even (saturating `|x| >= 448` and infinities to `±448`,
  preserving NaN as `sign | 0x7F`), bit-identical to Metal's
  `nu_pack_fp8_e4m3`. Every finite E4M3FN value is an exact F16 normal or
  signed zero, so unpacking to F16 for chunk prefill is lossless.
Metal's `nu_pack_q8_0` computes the same arithmetic and is held bit-identical
to it under `make check-gpu`; `quant.row` reads the blocks back.

## Where each encoding is used

| Family binder | Weight encodings it executes |
| --- | --- |
| Gemma 4 (Gemma 4 E4B QAT, MedGemma 2 E4B) | F32, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S, IQ3_XXS; BF16 for `per_layer_model_proj` only; Q2_K sized, never read |
| Qwen4 | F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, BF16 |
| Inkling 2 | F32, Q8_0, BF16, NVFP4 (experts of blocks 0–19, with per-expert F32 scales; Q8_0 experts after) |
| EmbeddingGemma 2, Nemotron ASR, Cohere Transcribe | Q8_0 files |

A family's binder states which encodings each tensor may use (for Gemma 4,
`matrixEncoding` and `executableEncoding` in
`inference/src/families/gemma4/model.zig`; Qwen4's and Inkling 2's
`model.zig` have their own) and refuses any other with a typed error.
nuclis never requantizes a weight to make a file fit.

## How it is verified

The decoders are pinned by `test` blocks in `quant/decode.zig`, run by
`zig build test` and `make check`, with no model, checkout, or GPU:

- **Fixtures pinned from the format's reference decoders**:
  [simple.json](../../inference/src/core/quant/fixtures/simple.json) (Q8_0
  over all 256 byte values, IQ4_NL, and Q4_0 on the same payloads),
  [k-affine.json](../../inference/src/core/quant/fixtures/k-affine.json)
  (Q4_K, Q5_K), [k-signed.json](../../inference/src/core/quant/fixtures/k-signed.json)
  (Q6_K), and [iq.json](../../inference/src/core/quant/fixtures/iq.json)
  (every one of IQ3_S's 512 grid entries, IQ4_XS). The Zig output matches
  exactly; no tolerance is needed. Comparisons use deliberately offset
  slices to exercise unaligned input.
- **Fixtures nuclis made itself**:
  [nvfp4.json](../../inference/src/core/quant/fixtures/nvfp4.json) (18
  blocks from the format's equations by
  `scripts/fixtures/nvfp4-fixture.py`: every code in both nibble orders
  under the edge-case scale bytes, then random codes) and
  [codebook.json](../../inference/src/core/quant/fixtures/codebook.json)
  (two real IQ3_XXS blocks with the values of the decoder that the
  cross-encoding check validated).
- **Hand-calculated blocks** for every field: signed extremes and
  independent block scales, every IQ4 index, half-row ordering, each K
  group's six-bit fields and Q5_K's high-bit plane, Q6_K's quarter order,
  IQ3_S component and sign order, IQ3_XXS sign parity and grid pairing,
  all 256 NVFP4 scale bytes times all 16 codes, BF16 and F16 subnormals,
  signed zero, infinity, and NaN.
- **Refusals**: for every decoded ID, empty rows, short and long byte
  counts, and partial blocks return the typed error with the output
  untouched; Q2_K is refused even at its exact block size.
- **Encoder**: the Q8_0 round trip is within half a step per value; zero
  blocks, extremes, and refusals are tested.
- **A new decoder without an external oracle**: `verify-harness
  cross-encoding NEW VALIDATED` decodes the same model's matrices from two
  files and compares sampled rows by cosine and relative RMS against a
  negative control, the method of
  [verification.md](../guide/verification.md).
- **Metal**: `make check-gpu` (`zig build test-metal`) tiles these same
  fixture rows into matrices and holds every GPU decode path (matvec,
  batched matmul, gathered experts) to the CPU decoder, exactly
  where the arithmetic allows ([metal-kernels.md](metal-kernels.md)).

## Key decisions

- **One list of IDs.** `encoding.layout` is the only place an encoding
  becomes known; parse, decode, Metal, and the generated docs all read it.
- **Decode rows, never whole models.** The CPU reference decodes one row
  into bounded scratch; weights stay encoded in the mapping.
- **Exact or refused.** A decoder either matches its pinned fixture bit for
  bit or the encoding is not in the table. Encodings no kept model stores
  were removed with their kernels.
- **Sized is not supported.** An encoding may have a layout so a file
  binds (Q2_K) without a decoder; reading it is a typed error.
- **Codebooks are format constants**, written once from the format's
  definition with their provenance in
  [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md); the Metal
  backend emits the same IQ3_S table into its shader.
- **Q8_0 and FP8 E4M3FN are the run-time cache encodings**, giving compact
  attention caches whose CPU and GPU encoders agree bit for bit: Q8_0 for
  general models, and plain unscaled OCP `float8_e4m3fn` (`[-448, +448]`,
  exact 4 KiB per 4-token Qwen4 block) across every chat family.
