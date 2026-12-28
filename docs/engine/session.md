<!-- kind: reference -->
# Session state: layouts, windows, checkpoints, and saved prefixes

`inference/src/core/runtime/session.zig` owns every mutable byte of an
inference session and nothing else: no weights, no activations, no model
knowledge. A family's executor describes what it needs as `Layout`s; the
session allocates one block, carves typed views, and enforces the rule
[spec § 7](../spec.md#7-engine-requirements) insists on: recurrent state is
never rewound by changing a length. `prefix_cache.zig` beside it puts a
snapshot on disk.

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| `inference/src/core/runtime/session.zig` | `Session`, `Layout`, `Precision`, `Rows`, `Layer`, `Snapshot`, `Recurrent`, `PositionSpan` | the block, its views, the state machine, every copy and rewind |
| `inference/src/core/runtime/kv_paging.zig` | `Config`, `Stats` | shared paged KV contract (`engine.kv_paging.*`); family executors stay under `families/<name>/paged/` |
| `inference/src/core/runtime/prefix_cache.zig` | `Key`, `save`, `load`, `modelDigest`, `modelDigestWithExtras`, `tokenDigest`, `fileName` | a snapshot on disk, keyed by model, adapters/overlay, tokens, and layout |
| `inference/src/core/runtime/draft.zig` | `Drafter.carried` | what a drafter keeps outside the session, copied with it |
| `inference/src/core/runtime/observer.zig` | `Observer`, `Phase` | layer-boundary callbacks; an error from one fails the step |
| `inference/src/engine/model.zig` | `Model.snapshot`, `restore`, `saveRecurrent`, `restoreRecurrent`, `checkpoint`, `recover`, `rewindTo`, `hold`, `abandon` | the session's operations on both executors, with the drafter's carried row |
| `inference/src/engine/loop.zig` | `rewindSession`, `runLoop` | the loop's resets, cancels, and rewinds |

Each family's CPU `Runtime` and Metal `Plan` own one `Session` (`state`);
`Executor.session()` reaches it on either.

## Layouts and views

| Layout | Regions | View the layer sees |
| --- | --- | --- |
| `attention { key_row, value_row, precision, window, room }` | `capacity` key rows and `capacity` value rows, or `windowRows(window, room, capacity)` of each with a `window`, stored as F32, F16, Q8_0, or FP8 E4M3FN (`Precision`) | `Rows`: `range(first, count)` is the byte range a GPU binds, `first` a logical row at or past `base`; `floats(first, count)` is the F32 view the CPU reference reads (asserts `f32`) |
| `recurrent { history, matrix }` | that many F32 values each, whole | `[]f32` |

- **One block.** `Session.memory` is one page-aligned byte block
  (`[]align(16384) u8`, `page`), so the Metal backend wraps it once with no
  copy (`offsetOf` gives a region's byte offset). Every region starts on a
  16-byte boundary; padding belongs to nobody. Past `max_bytes` (16 GiB)
  `init` is `SessionTooLarge`.
- **Precision.** `Precision.bytes(n)`: 4n for F32, 2n for F16, `n` for
  FP8 E4M3FN (plain unscaled OCP `float8_e4m3fn`, range `[-448, +448]`),
  and for Q8_0 `n / 32 × 34` (an F16 scale and 32 `i8` codes,
  [quantization.md](quantization.md)), so a Q8_0 row is whole blocks
  (`Precision.fits`). The CPU reference stores F32; a runtime with
  `cache_rounding` rounds each row as a lossy cache would, for the cache
  gates. Recurrent state is always F32. Qwen4's plan accepts F32, F16,
  and FP8 E4M3FN, and refuses Q8_0 (`UnsupportedConfiguration`).
- **Keys-only.** `value_row = 0` carves an empty values view: Qwen4's
  sparse-attention indexer keeps index keys and no values. It holds no
  bytes, reports its keys' `slots()` so ranges stay bounded, and costs
  nothing to compact, rewind, or restore. `key_row = 0` is `InvalidShape`.
- **Digest.** `layout_digest` hashes the layouts and the capacity; equal
  digests mean byte-compatible state, which every restore requires.
- **Capacity.** `max_capacity` is 524,288 unless `zig build
  -Dmax-context=<n>` sets another; `supported_context` (65,536) is the
  longest context the gates cover.

### Windowed regions

A windowed layer (Gemma 4's and Inkling 2's sliding layers) holds
`window + window_margin + rewind_rows + max(room_rows, room)` rows, that is
the window plus 16, 8,192, and at least 1,024, capped at the capacity. Slot
0 holds logical row `base`. When a chunk would overflow the region,
`beginChunk` compacts: rows from the lowest of the position, the hold, and
the checkpoint, less the window and the margin, move to slot 0 and `base`
follows. `hold(position)` (the completer's mark) asks compactions to keep
that position in reach and is dropped when it no longer fits; then so is a
checkpoint, which a live verify keeps at its batch's start. A chunk that
still does not fit is `ContextFull`; `truncate`, `rewindTo`, and
`restoreRecurrent` past a window's reach are `RewindOutOfRange`.

### Position spans

An image under multi-axis RoPE occupies more rows than it advances the
text position. `addSpan` records a `PositionSpan { row, count, advance,
columns }` before its rows commit (at most `max_spans`, 64, in row order,
never overlapping). `ropePosition(row)` subtracts the rows earlier spans did
not advance; `ropeTriple(row)` gives `(t, t + i / columns, t + i % columns)`
inside a span. Spans travel with snapshots and checkpoints, and a rewind
that would split one is `SpanStraddlesPosition`.

## The state machine

```text
ready --begin/beginChunk--> updating --commit/commitChunk--> ready
                              |
                         fail/abandon --> failed --reset/restore*--> ready
```

`beginChunk(count)` admits the whole chunk or nothing (`ContextFull`), then
compacts windows; `commitChunk` advances `position`. A failure between the
two leaves the session `failed`: recurrent updates are in place and
nontransactional, so partial state must never pass for committed state.
`abandon` ends a cancelled forward: an attention-only session is ready as
it stood (its rows lie past the position), a recurrent one stays failed
until `restoreRecurrent`, `restore`, or `reset` (a memset of the block).

**GPU invariant.** `reset`, `fail`, `snapshot`, `restore`, every copy, and
any CPU read of a view are valid only while no submitted GPU work can still
write the block. The Metal backend waits on every command buffer, so they
hold between steps.

## Snapshot and restore

`Session.snapshot(gpa)` copies the **used** extent into a caller-owned
`Snapshot`: each attention layer's rows `[0, position)` (a windowed layer's
window plus up to `window_margin` rows below it, `Snapshot.margin`), and each
recurrent layer's history and matrix whole, in layer order, with the spans,
position, capacity, and digest. Its size follows the position, never the
capacity. An updating or failed session is `SessionNotReady`.

`Session.restore(&snap)` requires a ready session of the same capacity and
digest and a byte count that matches; anything else is `SnapshotMismatch`
with the session untouched. It sets windowed bases from the margin; rows
past the position are not cleared, and nothing reads them.

`Session.saveRecurrent` copies only the recurrent layers (`Recurrent`): a
hybrid model's way back to a prompt's end in megabytes while its attention
rows stand. Only the latest copy restores (`serial`), and only while no row
below it was written again (`recurrent_low`); otherwise `RewindOutOfRange`.

`Model.snapshot`, `restore`, `saveRecurrent`, and `restoreRecurrent` also
carry what a loaded drafter keeps outside the session (`Drafter.carried`:
an MTP head's pending hidden row, DSpark's context feature) and refuse a
copy whose carried length differs before touching the session.

## Checkpoint and rewind

A speculative verify must be undone inside one decode step, after the batch
is fed. `Session.init(…, want_checkpoint)` therefore reserves one
page-aligned **checkpoint region** after the layer regions: one copy of
every recurrent layer, F32, on the layer views' boundaries. Attention-only
layouts reserve zero bytes. The region is outside `layout_digest`, never in
a snapshot, and bound with the rest of the block.

| Call | Effect |
| --- | --- |
| `checkpoint()` | copies the recurrent state into the region and records the position and span count; `SessionNotReady`, `ReplayPending`, or `NoCheckpointRegion` otherwise |
| `checkpointPositionOnly()` | records the position alone, for a taped verify that leaves the recurrent layers untouched |
| `rewind()` | back to the checkpoint: restores the copy (or checks the tape kept the state) and sets the position; `NoCheckpoint` without one |
| `truncate(position)` | moves the position back within `[checkpoint, position]` without touching memory; refused with a recurrent layer (`RecurrentStateNotRewindable`) |
| `rewindTo(position)` | the same to any earlier position, clearing the checkpoint; attention-only layouts alone |

Attention rows `[0, position)` never depend on later rows, so accepting
`a` drafts of a batch at `P` is `truncate(P + a + 1)`. Recurrent state is a
function of every token fed, so it is rewound and the accepted prefix
replayed, or replayed from a tape. `Model.recover(accepted)` picks: tape
replay when rows are pending, nothing when every row was kept, else
`rewind` then a `step` (one row) or `prefill`; `truncate` on an
attention-only model. `engine.rewindSession` re-feeds a loaded drafter the
last token after `rewindTo`, since its pending row lies outside the session.

A drafter's own caches (Qwen4's block 40, DSpark's three blocks) are more
layouts in the same session, so checkpoint, rewind, truncate, and reset
cover them with no second mechanism.

## Pending rows and the verify tape

A Metal plan that declares `verify_uses_tape` (Qwen4 and Inkling 2, with a
drafter) does not advance its recurrent layers in a verify batch. It copies
each row's convolution inputs (and, for DeltaNet, its normalized keys,
decays, and corrections) to a tape in plan memory and calls
`Session.deferRows(count)`: `pending_rows` says the recurrent layers still
hold the state at `position - pending_rows`.

`Plan.replayRows(kept)` applies the kept prefix in one command buffer
(`convolutionHistory` and `deltaReplay` per DeltaNet layer on Qwen4,
`convolutionHistoryBatch` over all 48 histories on Inkling 2) and
`Session.settleRows(kept)` drops the rest. On Qwen4 and Inkling 2 with
`kv_paging` enabled, `replayRows` (and Inkling 2's `recoverCommitPropose`)
also settles pending paged verify state (persisting accepted completed
blocks to the backing store, restoring `tail_buf`, and invalidating
rejected blocks from the LRU pool). Every other plan entry, and
`Model.snapshot`, `checkpoint`, and `rewindTo`, first replays all pending
rows. While rows are pending, `beginChunk`, `checkpoint`, `snapshot`,
`saveRecurrent`, `truncate`, and `rewindTo` refuse with `ReplayPending`;
`rewind`, `reset`, and `restore` drop them.

| Plan | Tape rows | Per row | Tape bytes |
| --- | --- | --- | --- |
| Qwen4 | `max_draft_rows` (8) | 30 DeltaNet layers × (8,192 inputs + 6,176 update floats), and the engram's 8,192 inputs and prior ids | 14,055,424 |
| Inkling 2 | `max_verify_rows` (16) | 48 applications × 6,656 convolution inputs (K, V, attention output, FFN output) | 20,447,232 |

## Saved prefixes

`prefix_cache.zig` writes a model's snapshot to disk so a long-context
benchmark (`nuclis bench --prefix-cache`) or a long verify gate restores
its prompt in seconds instead of prefilling it. The file is
`<model>-<tokens>-<layout>.snap` (16 hex digits each): `Key.model` is
`modelDigestWithExtras` over each file's size and first MiB (every shard
of a set, the draft companion, LoRAs, and any `kv_paging.index_overlay`),
`Key.tokens` the prefix's Wyhash, `Key.layout` the session digest. Saved
prefixes snapshot contiguous `Session` memory (unpaged runs); paged KV
pools use ephemeral NVMe backing files under `$NUCLIS_HOME/cache/kv/`. The
file holds a `Header` (`NUCLSNAP`, version 3), the spans, the session
bytes, and the carried floats, written through an atomic rename in pieces
of at most 1 GiB.

`load` returns null when no file exists, `PrefixMismatch` for a header,
key, size, or span set that does not match (spans must pass `validSpans`),
and `PrefixCorrupt` when the content digest differs. Files stay private to
the machine that wrote them and are never committed. A numerical change to
prefill leaves a saved prefix valid to time or compare from; a layout change
misses by digest.

## The agent's token cache

The agent keeps snapshots and recurrent copies at turn boundaries, in
memory and on disk, and restores the longest one a render starts with: an
application design on top of this contract,
[app/agent.md § Sessions and resume](../app/agent.md#sessions-and-resume).

## How it is verified

- **Unit tests** in `session.zig` (`zig build test`, `make check`): snapshot
  round trips and refusals, precisions and whole Q8_0 blocks, chunk
  admission, checkpoint and rewind against the state machine, truncation
  refused on recurrent state, pending rows refused until settled, recurrent
  copies and abandoned forwards, windowed compaction with holds and
  checkpoints, keys-only regions, spans, and the byte limit.
  `prefix_cache.zig` tests round trips, changed sizes and contents, spans,
  an older version, and a changed second shard.
- **Generation gates** (`inference/checks/generation.zig`, run through
  `nuclis-verify`): reset and isolation, failure until reset, cancellation,
  snapshot and restore, and `recoveryCheck` at every accepted length against
  sequential steps on both executors, for every family; `make verify
  NAME='*-generation-*'`.
- **Long-context gates**: Qwen4's `long-history` gate prefills on Metal,
  restores the session into the CPU reference, and steps both; the
  `verify-depth` gates run a verify batch at depth up to 65,536.
  `make verify-all` runs every tier.

## Key decisions

- **One block, bytes not floats:** one GPU buffer covers all state, and an
  attention layer may store F16 or Q8_0 while recurrent state stays F32.
- **Copy, never truncate, recurrent state:** a recurrent matrix after token
  *n* depends on every token before it, so a snapshot or a tape replay is
  the only rewind.
- **Checkpoint region inside the block:** a verify's undo costs no
  allocation and no second binding.
- **Windows keep a margin and a rewind budget:** compaction keeps 8,192 rows
  behind the window so a step's own output stays in reach of a rewind.
- **Saved prefixes key on the file heads, not the weights:** the catalogue
  pins files by SHA-256, and hashing 1 MiB per shard keeps the key cheap.
