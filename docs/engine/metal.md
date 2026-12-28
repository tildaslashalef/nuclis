<!-- kind: reference -->
# The Metal backend

The one GPU nuclis runs on: an Objective-C bridge that owns the device, the
compiled library, and the buffers, and a Zig `Backend` that records typed,
validated kernel dispatches into one command buffer at a time. It knows
kernel contracts and shapes, never a model: the layer schedules are the
family plans' ([gpu.md](gpu.md)). The kernels themselves are
[metal-kernels.md](metal-kernels.md).

## What it is and where it sits

`inference/src/gpu/metal/` is imported as `inference.metal`. A family's
`Plan` (`families/<family>/gpu.zig`) and the shared plans
(`blocks/chat_plan.zig`, `blocks/vision/plan_metal.zig`,
`blocks/codec/gpu.zig`) call its encoders; nothing above `inference/` does.
It is compiled only with the `metal` build option (`metal.enabled`); without
it every entry point returns `error.MetalNotEnabled`.

## Code map

| File | Holds |
| --- | --- |
| `gpu/metal/bridge.m` | the C ABI (`nu_metal_create`, `_pipeline`, `_buffer_create`, `_buffer_wrap`, `_buffer_release`, `_event_*`, `_begin`, `_dispatch`, `_commit`, `_discard`, `_profile_enable`, `_profile_read`, `_capture_next`) over device, queue, library, pipelines, buffers, and `MTLSharedEvent`s |
| `gpu/metal/root.zig` | `Backend` (init, buffers, `eventCreate`/`eventDestroy`/`encodeSignalEvent`/`encodeWaitEvent`/`eventWaitCpu`/`eventSignalCpu`, `begin` / `beginIndependent` / `commit` / `discard`, `dispatch` / `dispatch2`) and one alias line per encoder; `Buffer`; `Event`; `Precision` |
| `gpu/metal/kernels.zig` | the MSL source (codebooks, `dequant.metal`, then `kernels/*.metal` in order) and `Kernel`, whose tags name the entry points |
| `gpu/metal/created.zig` | `Created`, the init-local record a plan's `init` releases on failure |
| `gpu/metal/profile.zig` | `Profile`, `Shape`, `Tick`, `PipelineStats` |
| `gpu/metal/ops/*.zig` | one encoder file per kernel file: `matvec`, `matmul`, `experts`, `rowwise`, `recurrent`, `attention`, `sparse`, `sparse_paged`, `sampling`, `encoders`, `audio`, `asr`, `cohere`, `cohere_heads`, `tts`, `depth`, `hyper` |
| `media/image_bridge.m`, `media/audio_bridge.m` | ImageIO and AudioToolbox decoding, separate from the GPU bridge ([vision.md](vision.md), [audio.md](audio.md)) |

## The bridge

- **One library from source.** `nu_metal_create` compiles `kernels.source`
  with `MTLMathModeSafe`: no reassociation or contraction, so GPU arithmetic
  stays comparable with the CPU reference. `Backend.init` then builds one
  pipeline per `Kernel` tag (`nu_` plus the tag), indexed by the tag's
  value, so a pipeline and its name cannot drift apart. A compile or
  pipeline failure writes the device's message into the caller's diagnostic
  buffer.
- **Buffers by id.** `create` makes a zero-filled shared buffer the backend
  owns (`created_bytes` counts them); `wrap` makes a no-copy buffer over
  borrowed page-backed memory (the mapped weights, a session's regions),
  covering whole pages and returning the offset of the exact start.
  Repeated wraps of one start address reuse the buffer and must name the
  same length. `release` and `unwrap` free an id that is never reused, so a
  stale `Buffer` fails its dispatch instead of aliasing another range.
- **Bindings.** A dispatch binds at most seven buffers at indices 0–6 and its
  parameter struct at index 7 (`setBytes`). `Buffer.slice` derives a
  sub-range without a new binding; `Buffer.overlaps` is the encoders'
  aliasing test.
- **The fast path.** Outside profiling, `nu_metal_dispatch` keeps the
  encoder's pipeline cached and avoids per-dispatch autorelease pools and
  Objective-C collections: a decode token records over a thousand dispatches.

## The command-buffer lifecycle

| Call | Contract |
| --- | --- |
| `begin()` | opens a command buffer with one serial compute pass: each dispatch sees the writes of those before it; `error.MetalAlreadyRecording` while one is open |
| `beginIndependent()` | a concurrent pass: no dispatch may read or write what another writes |
| `dispatch(kernel, buffers, params, groups, threads, shape)` | for `ops/` only; `error.MetalNotRecording` outside a pass |
| `commit()` | ends the pass, submits, and waits; after it every write is visible to the CPU |
| `discard()` | drops the open command buffer unsubmitted: none of its dispatches run; plans `errdefer` it after `begin` |

Every encoder validates shapes, alignment, lengths, and aliasing before it
records (`error.InvalidShape`), so a refused call leaves nothing half
recorded and a plan can fall back (a merged projection that returns
`error.MergeDeclined`, for one) without replaying work. With a `tick`, the
wait in `commit` is a semaphore timed out about every 100 ms to call back:
an interactive caller repaints there and must not touch the backend.

Plans record one command buffer per decode step and one per prompt chunk;
`release` and `unwrap` are valid only between commits.

## Attention

`ops/attention.zig` holds the decode, verify, and chunk paths over a cache
of `session.Precision` `f32`, `f16`, `q8_0`, or `fp8_e4m3`
([session.md](session.md)). Queries, scores, and outputs are F32 throughout.

### Decode

`attentionDecode` is flash decoding: a split pass over the visible rows,
then a merge, and no score buffer. Splits hold `decode_split_rows` (256)
rows each, at most `decode_splits_max` (64); the count keeps enough
threadgroups to fill the GPU at short contexts. When keys and values share a
width of 128, 256, or 512 and a KV head's query heads fit one threadgroup,
the head-split instantiation `nu_attention_heads_<precision>_<width>` runs;
otherwise the general `nu_attention_decode` (wide variants above 256, up to
512). A `bias` or relative bias takes a biased instantiation, `sinks` (and
an optional output `gate`) the merge's sink instantiation. The three-pass
`attention` (scores, softmax, values) is kept as the checks' oracle.

### Verify rows

`attentionVerify` runs a verify batch or a drafter's commit, at most
`verify_max_rows` (16) rows, through the same split pass with up to eight
rows folded into each threadgroup, so one pass over the cache serves them
all. It reads a `q8_0` cache directly.

### Prefill chunks

`attentionChunk` is one dispatch per layer: a threadgroup per (query head,
32-query tile, 256 value columns), causal over `[0, position + t]` or the
last `window` rows. At value width 256 and at most
`attention_reuse_max_rows` (64) rows it takes the register-reuse body,
which splits value columns instead of query rows. A `Span` makes chunk rows
attend bidirectionally among themselves (an image span on a sliding layer).
Above `materialized_min_rows` (16) a plan may route to
`attentionChunkMaterialized`: F32 score strips, a statistics pass, and P·V
as matmul tiles, in groups of tiles that fit `strip_scratch_bytes`
(256 MiB). A chunk covers at most `max_chunk_rows` (16,384) rows.

### Q8_0 and FP8 E4M3FN caches

`packQ8` writes a cache row with the arithmetic of the CPU's
`quant_encode.q8_0Row`, bit for bit; `packFp8` matches
`quant_encode.fp8E4m3Row`; `packHalf` rounds to nearest even as
`@floatCast` does. Decode and verify read `q8_0` and `fp8_e4m3` blocks in
place; the materialized chunk bodies expand visible rows to F16 first
(`unpackQ8` / `unpackFp8`). `storeRows` picks the encoder from the
precision, so a plan's cache write is one call.

### Index-selected and paged attention

Qwen4's sparse layers keep completed block keys and a 16-row raw staging
ring in the session (`sparseBlockKeysCompact`, `sparseRingWrite`).
`sparseScores` and `sparseSelect` choose each query row's `budget` best
complete blocks (`cpu.sparse` is the reference, ties to the lower block).
Attention over the chosen rows is `attentionVerify` with a `BlockIndex`,
or the materialized body with a `BlockMask` from `sparseMask`; while a
row's complete blocks fit the budget it reads every row.

When `kv_paging` is enabled, `ops/sparse_paged.zig` (`sparse_paged.metal`)
adds `sparseBlendQuery`, `sparseScoresCached` (bonus for L-3 prefetch,
resident-only mask for layer-L reselection), `pagedTailPromote`,
`pagedKvWrite`, `attentionPaged` (with a head-split `head_size == 256`
variant reusing `nu_attention_merge`), and the Inkling 2 training-free
paged kernels `pagedBlockMinMax`, `inklingBlockScoresCached` (1-row and
tiled Quest upper-bound scoring), and `attentionPagedRel` (fused relative
bias reusing `nu_attention_merge_sink_gate`). Single-CB decode and verify
overlap uses `MTLSharedEvent` (`encodeSignalEvent` at L-3, host
`eventWaitCpu` -> NVMe fetch -> `eventSignalCpu`, and `encodeWaitEvent` at
layer L).

### Encoders' attention

`ops/encoders.zig` serves the vision towers and audio encoders: full
bidirectional attention (`attentionFull`, at most 4,096 rows), attention
over packed sequences (`attentionSegments`, `attentionSegmentsGrouped`),
LayerNorm, and per-row bias. The ASR and speech families have their own
encoders (`ops/asr.zig`, `ops/cohere.zig`, `ops/tts.zig`, `ops/audio.zig`).

## Profiling and traces

- **Per-dispatch timing.** `enableProfiling(max_dispatches)` puts every
  later dispatch in its own compute encoder, timestamped at its start and
  end (Apple GPUs sample only at encoder boundaries). `commit` pairs the
  durations with the recorded kernels in `Profile.totals`, keyed by kernel,
  encoding, rows, and columns; a dispatch the GPU did not time counts in
  `unsampled`, never as zero. The encoder boundaries cost GPU time, which
  `gpu_seconds` exposes. `nuclis bench --profile` and `--profile-prefill`
  print the table.
- **Pipeline statistics.** `pipelineStats` reports each pipeline's thread
  limit, SIMD width, and static threadgroup memory
  (`nuclis bench --kernel-stats`).
- **Captures.** `captureNext(path)` records the next submitted command
  buffer into a `.gputrace` for Xcode's Metal debugger; the process needs
  `MTL_CAPTURE_ENABLED=1` (`nuclis bench --capture`). `make trace` records a
  Metal System Trace of one `bench` run under `xctrace`; `make trace
  MODE=capture` takes one decode step into a `.gputrace`. Both write under
  `.zig-cache/trace/`.

## How it is verified

- `make check-gpu` runs the Metal fixture check, `inference/checks/metal/`
  ([metal-kernels.md § How it is verified](metal-kernels.md#how-it-is-verified)):
  its lifecycle module covers wrap and unwrap, `Created` cleanup, discarded
  recordings, the commit tick, the recording contract
  (`MetalAlreadyRecording`, `MetalNotRecording`), and profiling with
  capacity overflow; its attention modules hold every path above against
  F64 references, with NaN poisoned into rows a kernel must not read.
- `zig build test-tiny` runs each family's plan against its CPU runtime.
- `make verify` holds whole models against the CPU reference.

## Key decisions

- **Safe math mode.** The compiler may not reassociate or fuse, so a GPU
  result differs from the reference only by its stated reduction order.
- **Compile at start-up from embedded source.** No `.metallib` artifact to
  ship or keep in step; pipelines are built once per backend.
- **Shared storage and no-copy wraps.** Unified memory makes the mapped file
  a GPU buffer; nothing is uploaded.
- **Validate before recording.** An encoder either records a correct
  dispatch or returns a typed error with nothing recorded.
- **Synchronous commit.** One command buffer in flight; lifetimes and
  cancellation stay simple ([gpu.md](gpu.md)).
- **Profiling as a separate mode.** Exact per-dispatch times cost encoder
  boundaries; the report shows that cost instead of hiding it.
