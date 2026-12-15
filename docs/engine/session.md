<!-- kind: reference -->
# Session state: layouts, the byte block, and snapshots

`inference/src/runtime/session.zig` owns every mutable byte of an inference
session and nothing else: no weights, no activations, no model knowledge.
Model adapters describe what they need as `Layout`s; the session allocates
one block, carves typed views, and enforces the one rule the spec insists
on: recurrent state is never rewound by changing a length.

## Layouts and views

| Layout | Regions | View the layer sees |
| --- | --- | --- |
| `attention { key_row, value_row, precision, window, room }` | `capacity` key rows and `capacity` value rows, or `windowRows` of each with a `window`, stored as F32, F16, or Q8_0 blocks (`precision`) | `Rows`: `range(first, count)` is a byte range for a GPU binding, `first` a logical row at or past `base`; `floats(first, count)` is the F32 view the CPU reference reads (asserts `f32`); a `q8_0` row is a whole number of 32-value blocks (`Precision.bytes`) |
| `recurrent { history, matrix }` | that many F32 values each, whole | `[]f32` |

`Session.memory` is one page-aligned byte block (`[]align(16384) u8`), so a
GPU backend wraps it once with no copy; every region starts on a 16-byte
boundary and each view is exact (padding belongs to nobody).
`Session.bytes()` is the block, page padding included: 2.15 GiB at 32,768
tokens with the F16 cache, 4.15 with F32, and about 1.2 with Q8_0
(1,088 MiB of attention rows), of which 150 MB is recurrent state. A session built with a checkpoint region adds another 150 MB on
Qwen (`checkpoint_region`, below). `layout_digest` hashes the layouts and
the capacity; equal digests mean byte-compatible state.
A windowed layer (Gemma 4's sliding layers, `window` set by the plan)
holds `window + window_margin + rewind_rows + max(room_rows, room)` rows,
16 + 8,192 + 1,024 past its window, whose slot 0 is logical row `base`.
When a chunk would overflow the region, `beginChunk` compacts: rows from
the lowest of the position, the hold, and the checkpoint, less the window
and the margin, move to slot 0 and `base` follows. `hold(position)` (the
completer's mark) asks compactions to keep that position in reach and is
dropped when it no longer fits, and so then is a checkpoint, which a live
verify keeps at its batch's start and only an earlier step's lies so far
behind; `rewindTo` and `truncate` past the reach
are `RewindOutOfRange`. A snapshot packs a windowed layer's window and up
to `window_margin` rows below it (`Snapshot.margin`), and `restore` sets
`base` from them. On the 26B-A4B at 32,768 tokens the F16 session is
2.77 GB where every row kept was 7.38
([record, 2026-11-19](../benchmarks/record/gemma4.md#sliding-layers-keep-their-window-2026-11-19)).
Inkling 2 is the first layout with both kinds: 48 attention layers, 40 of
them windowed, and 48 recurrent ones holding only short-convolution
history (a matrix region of one unread value: `init` refuses an empty one). Its
windows compact as Gemma's do, `truncate` and `rewindTo` refuse, and a
checkpoint copies the 48 histories
([inkling2.md § Session state](../models/inkling2.md#session-state)).

An attention layout may be **keys-only**, `value_row = 0`: Qwen4's
sparse-attention indexer keeps one 128-value key row per token per layer
and no values. The values view is empty, holds no bytes in the block or a
snapshot, and costs nothing to compact, rewind, or restore; it reports the
keys' `slots()` so ranges stay bounded, and its `range` is an empty slice.
`key_row = 0` is still `InvalidShape`.

`max_capacity` is 131,072 in a release build and `supported_context`
65,536, the length the gates cover; `zig build -Dmax-context=<n>` changes
the ceiling ([spec § 8](../spec.md#8-performance-requirements)).

## The state machine

```text
ready --begin/beginChunk--> updating --commit/commitChunk--> ready
                              |
                             fail  -->  failed --reset--> ready
```

A step admits its positions (`ContextFull` if they do not fit), writes, and
commits `position += count`. A failure between the two leaves the session
`failed`: DeltaNet updates are in place and nontransactional, so partially
updated state must never be mistaken for committed state. Only `reset()`
(a memset of the whole block) leaves that state.

**GPU invariant.** `reset`, `fail`, `snapshot`, `restore`, and any CPU read
of a view are valid only while no submitted GPU work can still write the
block. The synchronous Metal backend waits on every command buffer, so
these are always valid between steps; an asynchronous backend would have to
fence first.

## Snapshot and restore

`Session.snapshot(gpa)` copies the **used** extent into a caller-owned
`Snapshot`: each attention layer's rows `[0, position)` (keys then values,
at the layout's precision) and each recurrent layer's history and matrix
whole, packed in layer order with the position, capacity, and layout
digest. It is refused on an updating or failed session (`SessionNotReady`):
there is no committed state to keep. Its size is 150 MB plus the cache up
to the position (64 KiB per token with F16), never the capacity.

`Session.restore(&snap)` copies the bytes back and sets the position. It
requires a ready session (reset a failed one first) of the same capacity
and layout digest and a snapshot whose byte count matches its position;
anything else is `SnapshotMismatch` with the session untouched. Rows past
the restored position are not cleared, and nothing reads them: attention
sees `[0, position + 1)` after its own write, recurrent state is whole.

The agent keeps snapshots at turn boundaries and restores the longest one
a render starts with, in memory and on disk: see
[app/agent.md § 12](../app/agent.md#12-the-agents-token-cache).

Why copy instead of rewind: 48 of the 64 layers are recurrent, and their
matrix after token *n* is a function of every token before it. Truncating a
KV length would leave those matrices at token *n* while attention believed
it was at *m < n*. A snapshot is the only rewind that exists, and it is
explicit about its cost.

`engine.Model.snapshot`/`restore` expose the pair on both executors; the
agent's token cache is their caller. The model's pair also carries what a loaded
drafter keeps outside the session (`Drafter.carried`: an MTP head's
pending target hidden row, 20 KB for Qwen), in `Snapshot.carried`, and
refuses a snapshot whose carried length differs before touching the
session: without it a restored prefix proposed its first draft from a
zeroed row. `bench --prefix-cache` writes the model's snapshot to disk
([benchmarks § The speed loop](../benchmarks/README.md#the-speed-loop)).

The round trip's checks: [record, 2026-09-10](../benchmarks/record/session.md#snapshot-and-restore-evidence-2026-09-10).

## Checkpoint and rewind

A snapshot copies at `snapshot()` time whatever the caller then holds in
the heap; the recovery of a speculative verify batch cannot pay that: it
must be taken and undone inside one decode step, and the batch is fed
before the accept decision. `Session.init`'s `checkpoint` flag therefore
reserves one **page-aligned region inside the block**, after the layer
regions, holding one copy of every recurrent layer's history and matrix in
layer order (F32, on the same 16-byte boundaries the layer views use).
Attention-only layouts reserve zero bytes. The region is not part of
`layout_digest` and is never packed into a `Snapshot`; `bytes()` includes
it, and a GPU binds it with the rest of the shared block, no second
binding.

| Call | Effect |
| --- | --- |
| `checkpoint()` | `SessionNotReady` unless ready; `NoCheckpointRegion` if the session was built without one; else copies the recurrent state into the region and records the position. A no-op copy on attention-only layouts, but the position is still recorded. |
| `rewind()` | Returns to the recorded checkpoint: restores the recurrent copy and sets the position. `NoCheckpoint` without one; `SessionNotReady` on an updating or failed session. |
| `truncate(position)` | Moves the position back without touching layer memory. Allowed only when no layer is recurrent (`RecurrentStateNotRewindable`) and only within `[checkpoint_position, position]` (`RewindOutOfRange`). |
| `rewindTo(position)` | The same move to any earlier position, clearing the checkpoint; refused on a recurrent layout. The token cache's way back to a prompt's end (`engine.rewindSession`, which re-feeds a loaded drafter the last token: its pending row lies outside the session). |

Two state kinds, two rewinds. Attention rows `[0, position)` are
independent of later rows, so a verify batch writes `[P, P + k + 1)` and
accepting `a` drafts costs `truncate(P + a + 1)` and nothing else; rows
past the position are left as they are, exactly as `restore` documents.
Recurrent state is a function of every token fed, so `rewind` restores the
copy and the accepted prefix is then **replayed** through `prefill` — the
batch's rows are rewritten by the same forward, and never by truncating a
position alone. Qwen's Metal plan avoids both the rewind and the forward:
its verify leaves the recurrent state at the batch's start and keeps a
tape that replays the accepted rows
([§ Pending rows and the verify tape](#pending-rows-and-the-verify-tape)).

`reset()` and `restore()` clear the recorded position: both rewrite the
state, so the region's bytes are stale and are only read after a fresh
`checkpoint()`. `engine.Model.checkpoint/rewind/truncate` forward on both
executors, and `engine.Model.recover(accepted)` is the accepted-prefix
operation used by the loop: the tape replay when the batch kept one, else
rewind then `prefill(accepted)` on a recurrent model, and
`truncate(checkpoint + accepted.len)` on an attention-only one.

A model with an embedded draft block (Qwen's `blk.64`) adds the
block's attention cache as **one more layout in the same session** while the
drafter is loaded, so the checkpoint/rewind/truncate contract above covers
it with no second mechanism: the block's rows are rewritten by `commit`
after a rewind, and `reset` memsets them with the rest.

The region is 156,893,184 bytes on Qwen and zero on attention-only
layouts; its costs and the recovery check: [record, 2026-09-19](../benchmarks/record/session.md#checkpoint-and-rewind-costs-2026-09-19).

## Pending rows and the verify tape

A verify batch of at most `max_draft_rows` (8) on Qwen's Metal plan does
not advance the recurrent layers. Per DeltaNet layer it copies the rows'
convolution inputs to the plan's tape, skips the history shift, and runs
`nu_delta_rows` (`Backend.deltaRows`): `nu_delta`'s per-token arithmetic
with each state row in registers, reading the state once and never writing
it. Each row also writes its normalized keys, decays, and corrections to the
tape. The plan then calls `Session.deferRows(count)`, and
`Session.pending_rows` says the recurrent layers still hold the state at
`position - pending_rows`.

`Plan.replayRows(kept)` applies the kept prefix in one command buffer,
`nu_convolution_history` over the taped inputs and `nu_delta_replay` per
layer, and `Session.settleRows(kept)` drops the rest of the batch from the
position. `engine.Model.recover` calls it when rows are pending; every other
plan entry (`step`, the prefills, `verify*`, `propose`, `commit`) and
`Model.snapshot`/`checkpoint` first replay all pending rows, so a caller
that never recovers still sees the batch applied. While rows are pending,
`begin`/`beginChunk`, `checkpoint`, `snapshot`, and `truncate` refuse with
`ReplayPending`; `rewind`, `reset`, and `restore` drop the rows with the
rest of the state they rewrite.

The tape is plan memory, not session memory: per DeltaNet layer 8 × 10,240
convolution inputs, 8 × (16 × 128 keys + 48 decays), and 8 × 6,144
corrections, 591,360 bytes; 28,385,280 bytes for Qwen's 48 layers, only
with a drafter. A batch past 8 rows updates the state in place
(`nu_delta_chunk`) and recovery rewinds and replays. The replayed state is
bit-identical to the same rows stepped through `nu_delta` (`make
test-metal`); `make gate NAME=qwen38-generation-metal` checks the recovery
at every accepted length of a 4- and an 8-row batch against sequential
steps and exercises the refusals.

Inkling 2's Metal plan keeps a tape for its convolution histories while a
drafter is loaded. A verify batch of at most `max_verify_rows` (16) copies
each application's 6,656 convolution inputs (K, V, attention output, FFN
output) to the tape instead of shifting the history, and
`Plan.replayRows(kept)` shifts the kept rows in, one
`nu_convolution_history` per application in one command buffer; the
pending rows, the settle points, and the refusals are Qwen's. The tape is
48 × 16 × 6,656 floats, 20,447,232 bytes. Recovery at every accepted
length of a 4- and an 8-row batch meets sequential F32 steps within the
family's bounds, 5.1e-5 on the generic tiles (`make gate
NAME=inkling2-generation-metal`).

Qwen4's Metal plan tapes its 30 DeltaNet layers as Qwen3.8's does, in 8
rows of 8,192 convolution inputs and 6,176 update floats a layer, and after
them the engram's 8 rows of 8,192 convolution inputs; the batch convolves
over a copy of the engram's history, and the plan keeps the prior token ids
after each row. `replayRows` shifts the kept rows into both kinds of
history, replays the matrices, and stores the ids of the last kept row. The
tape is 14,055,424 bytes, only with the drafter.

The tape replaced per-row recurrent checkpoints ([record, 2026-10-01](../benchmarks/record/session.md#the-row-checkpoints-the-tape-replaced-2026-10-01)).

## The agent's token cache

The snapshots the agent keeps at turn boundaries, in memory and on disk,
are an application design:
[app/agent.md § 12](../app/agent.md#12-the-agents-token-cache).
