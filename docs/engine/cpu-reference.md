<!-- kind: reference -->
# The CPU reference

nuclis is its own oracle. The CPU reference in `inference/src/cpu/` is a
set of architecture-neutral numerical primitives (matrix-vector products,
norms, activations, RoPE, attention, recurrences, expert routing) written
for explicit arithmetic rather than speed. Each family composes them into a
full CPU forward (`inference/src/families/<family>/cpu.zig`), selected with
`Backend.cpu` (`inference/src/core/backend.zig`). Metal is validated
against that forward, and a new encoding of a model against the encoding
already validated
([models § 4](../models/README.md#4-validate-against-nuclis-itself)).

The reference runs on any target Zig builds: it is the only backend of the
Linux build (`make build-linux`: x86-64 with AVX2, glibc 2.35 or newer).

## Code map

| File | Entry symbols | Contract |
| --- | --- | --- |
| [root.zig](../../inference/src/cpu/root.zig) | `Matrix`, `matvec`, `matvecScratch`, re-exports | encoded matrix times F32 vector, F64 sums |
| [vector.zig](../../inference/src/cpu/vector.zig) | `rmsNorm`, `l2Norm`, `l2Clip`, `softmax`, `sigmoid`, `silu`, `gelu`, `geluQuick`, `geluErf`, `softplus`, `situ`, `logPositionScale` | F32 in and out, F64 inside |
| [rope.zig](../../inference/src/cpu/rope.zig) | `apply`, `applyMultiAxis`, `Options`, `Pairing` | unscaled rotary embedding of one head |
| [attention.zig](../../inference/src/cpu/attention.zig) | `apply`, `Input`, `Bias` | one query position of grouped-query attention |
| [sparse.zig](../../inference/src/cpu/sparse.zig) | `pool`, `scores`, `select` | index-selected sparse attention's block choice |
| [recurrent.zig](../../inference/src/cpu/recurrent.zig) | `convolution`, `shortConvolution`, `delta`, `deltaChunk` | causal convolution and DeltaNet state |
| [experts.zig](../../inference/src/cpu/experts.zig) | `ExpertMatrix`, `route`, `routeBiased`, `ffn` | mixture-of-experts routing and gathered FFN |
| [depth.zig](../../inference/src/cpu/depth.zig) | `mix`, `control` | attention over the depth, gated message controller |
| [hyper.zig](../../inference/src/cpu/hyper.zig) | `read`, `write`, `groupedNorm` | multi-stream gated residual |
| [engram.zig](../../inference/src/cpu/engram.zig) | `rows`, `advance`, `gather`, `block` | hashed n-gram embedding |
| [dense.zig](../../inference/src/cpu/dense.zig) | `matmul`, `product`, `layerNorm`, `attention` | F32 SIMD encoder kernels (not the oracle) |

The decoders the matrix products read are in `inference/src/core/quant/`
([quantization.md](quantization.md)). Fixtures pinned for these primitives
are under `inference/src/cpu/fixtures/`.

## Arithmetic rules

These rules are what make the reference an oracle rather than a second
implementation with its own rounding:

- **F64 inside, F32 at the edges.** Inputs and outputs are F32; every
  intermediate (dot products, squares, exponentials, sums, rotations) is
  F64, rounded once to F32 when written. A large finite dot product never
  narrows to infinity before a softmax; squaring a large F32 cannot
  overflow.
- **Fixed summation order.** `matvec` decodes each row to F32, widens
  weights and inputs to F64, and sums from column 0 to the last. Rows may
  run on several `Io` tasks (`matvecScratch(columns)` gives each core a
  decode row), but each row is still one sum in column order, so the
  result is the same bits on one core or many: a test holds it.
- **Validate, then write.** Every expected error (shape, scratch size,
  encoding, nonfinite input, invalid parameter) is checked before any
  output or scratch is modified; a failure leaves every writable buffer
  as it was. Recurrent updates are transactional across channels.
- **No hidden policy.** Primitives take an explicit scale, epsilon,
  rotary width, visible prefix, and head mapping. Learned norm weights,
  gating, causal masks, sliding windows, and which layer runs where belong
  to the family's adapter.
- **Borrowed buffers, no allocation, no I/O.** Exact aliasing of input and
  output is allowed where documented (`vector`, `rope`, `delta`'s state);
  partial overlap is forbidden. Scratch is caller-sized and only its
  documented prefix changes.
- **Nonfinite values propagate** through `matvec` and the activations;
  primitives that need finite input (norms, softmax over unmasked entries,
  attention) refuse it with `NonFiniteInput`.

### The primitives

**Matrix-vector.** `Matrix` is a borrowed descriptor (`encoding`, `rows`,
`columns`, contiguous `bytes`); GGUF dimension 0 is `columns`. `matvec`
divides the byte length by the row count after checking exact divisibility,
then `quant.validateRow` checks one row: no product of dimensions can
overflow. Matrices under 65,536 weights stay on the calling thread.

**Vector functions.** `rmsNorm` is `x / sqrt(mean(x²) + ε)` with no learned
weight. `l2Norm` clamps the norm after the root, `x / max(‖x‖, ε)`.
`softmax` subtracts the maximum in F64; −∞ masks an entry and an all-masked
input is `EmptySupport`. `sigmoid` splits by sign to avoid overflow;
`softplus` is `max(x, 0) + log1p(exp(−|x|))`. Constants in their tests were
checked at 80 decimal digits.

**RoPE.** `rope.apply` rotates the leading `dimensions` channels of one head
by `θᵢ = position · base^(−2i/dimensions) / factorᵢ`, pairing split-half
(`i`, `i + d/2`) or adjacent (`2i`, `2i + 1`); the tail is copied. A factor
of 1e30 leaves a pair unrotated within one ulp. `applyMultiAxis` takes three
position streams over sections for multimodal positions.

**Attention.** `attention.apply` computes, for each query head,
`softmax(scale · q·k + bias) · V` over the first `visible_tokens` rows, with
`kv_head = query_head / (query_heads / kv_heads)`. Queries are
`[head][channel]`, keys and values `[token][kv_head][channel]`. An optional
distance bias (`Bias`, by rows back from the query's own row) and optional
per-head sinks (a logit in the denominator, no value) cover the families
that use them; without either, the arithmetic is bit-identical to the plain
softmax. Scratch is `visible_tokens` F64. The reference's KV cache is F32:
`session.Rows.floats` asserts an `f32` region, and the CPU forward never
asks for F16 or Q8_0, which are GPU layouts held to it
([session.md](session.md)).

**Recurrences.** `convolution` is a depthwise causal convolution whose
history drops its oldest sample after a successful step;
`shortConvolution` adds the residual, optional per-head dynamic taps, and
the `1/√n` scale. `delta` is one scalar-gated DeltaNet head: the prediction
reads the decayed state, the output reads the updated one; state rounds to
F32 between steps. `deltaChunk` computes `C` steps at once in the WY form
(a strictly lower-triangular solve over key inner products), the shape a
GPU kernel batches; it matches F64 sequential steps bit for bit after the
F32 cast.

**Experts.** `route` takes the top-k logits (value descending, index
ascending) and renormalizes their softmax, the sum floored at the smallest
F16 normal; `routeBiased` selects on `σ(logit) + bias` and weights by the
gate alone. `ffn` sums each chosen expert's gated FFN (GELU or SITU) in F64,
with optional per-expert scales; at most 1,024 experts.

**Depth, hyper-connections, engram, sparse.** `depth.mix` and
`depth.control`, `hyper.read`/`write`, the engram's exact integer row
hashing, and `sparse`'s block pooling, ReLU scores, and budgeted
selection (ties to the lower index) are the neutral pieces of Qwen4 and
Inkling 2; their equations are in the family cards
([qwen4.md](../models/qwen4.md), [inkling2.md](../models/inkling2.md)).

### `dense.zig` is not the oracle

`dense.zig` runs encoders (audio, vision, speech codecs) at usable speed:
8-lane `@Vector(8, f32)` sums, matmul and attention split across `Io`
tasks, a direct Q8_0 and F16 path for few rows. Its results match an F32
reference to rounding, not bit for bit. `product` is bit-identical to a
matmul over the decoded weights, which a test holds.

## Full-model composition

Each family's CPU forward composes these primitives and the session's F32
cache: `families/gemma4/cpu.zig`, `families/qwen4/cpu.zig`,
`families/inkling2/cpu.zig` (and `draft_cpu.zig`),
`families/embeddinggemma/cpu.zig`, `families/qwen3_tts/cpu.zig`,
`families/laya/encoder_cpu.zig`, and the vision encoder's
`blocks/vision/rows_cpu.zig`. The engine selects it with `Backend.cpu`
(`--backend cpu` on the commands that run a model). It is slow by design:
it exists to be right and to produce the fixtures Metal is held to.

## How it is verified

- **Unit tests** beside each primitive, under `zig build test` and
  `make check`: hand-calculated cases, nonfinite limits, aliasing,
  malformed shapes and overflow, and validation before writes. `matvec`
  has basis-vector tests selecting first, interior, and last columns of
  every quantized encoding's pinned rows, a cancellation case that tells
  F64 accumulation from F32, and the one-thread-versus-many test.
- **Pinned fixtures** in `inference/src/cpu/fixtures/`:
  [vector.json](../../inference/src/cpu/fixtures/vector.json) (L2 and RoPE,
  `1e-7` and `5e-6` through position 127, `1e-3` at 32,767, where the
  fixture's F32 angle recurrence drifts from the F64 direct power),
  [attention.json](../../inference/src/cpu/fixtures/attention.json) (six
  small GQA graphs within `2e-6`), and
  [recurrent.json](../../inference/src/cpu/fixtures/recurrent.json) (three
  convolution and DeltaNet steps, `1e-6`). They were pinned once from an
  external CPU graph and stay as regression pins.
- **Generated tiny models**: `make check-gpu` runs `zig build test-tiny`,
  which writes seeded models in every layout (`quant/sample.zig`,
  `formats/gguf_writer.zig`) and holds Metal to this forward, with no
  download.
- **Full-model gates**: the `cpu`-executor gates in each family's
  `verify.zon` (traces of every layer and the logits, media, draft traces)
  are in the full tier, run by `make verify-all` or by name with
  `nuclis-verify --gate '*-cpu'`.
- **Linux**: `make build-linux` compiles the CPU-only build, and
  `make test-linux` runs its tests on a Linux machine, which covers the
  `@Vector` paths and the `Io` task splits on another ISA and OS.

## Key decisions

- **The CPU is the oracle, not a product backend.** Every primitive
  favors explicit F64 arithmetic over throughput; Metal tolerances are
  stated against it, never the reverse.
- **Parallel without changing a bit.** Rows split across cores, sums do
  not, so a reference result never depends on the machine.
- **F32 cache only.** Reduced-precision caches are GPU layouts measured
  against this one, so the reference has one layout to be right about.
- **Neutral primitives, family composition.** Nothing in `cpu/` knows a
  layer schedule; adapters own the order, the weights, and the masks.
- **Fast kernels are labelled.** The only F32-SIMD code lives in
  `dense.zig`, outside the oracle's rules, so the two are never confused.
