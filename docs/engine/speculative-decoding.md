<!-- kind: reference -->
# Speculative decoding: the draft contract, verify batches, and recovery

A drafter proposes a short chain of tokens; the main model verifies the seed
and the chain in one forward, the longest agreeing prefix is kept, and the
session returns to the state after it. Three draft sources ship: Gemma 4
E4B's assistant heads, Inkling 2 Mini's DSpark drafter, and Qwen4's own
prediction block (block 40). The requirements are
[spec § 7](../spec.md#7-engine-requirements); the measured speedups are in
[benchmarks.md](../benchmarks.md).

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| `inference/src/core/runtime/draft.zig` | `Drafter`, `Stop` | the model-independent draft contract and the chain's stop rule |
| `inference/src/engine/speculative.zig` | `speculativeBatch`, `commitKept`, `Speculative`, `SpeculativeScratch`, `max_draft_length`, `draft_p_min`, `draftsAt` | one verify batch: propose, checkpoint, verify, accept |
| `inference/src/engine/loop.zig` | `runLoop`, `commitPrompt`, `rewindSession` | the batches in the decode loop, their cuts, recovery, and the drafter's commits |
| `inference/src/engine/model.zig` | `DraftRequest`, `VerifyOutput`, `Model.verify`, `verifyGreedy`, `readVerifyRow`, `checkpointForVerify`, `recover`, `recoverCommitPropose` | the executors' verify and recovery surface |
| `inference/src/engine/open.zig` | `Engine.open` | binds a companion or an embedded block, checks it, sizes the scratch |
| `inference/src/text/sampling/speculative.zig` | `decide`, `draw`, `Verdict` | sampled acceptance |
| `inference/src/core/runtime/session.zig` | `checkpoint`, `checkpointPositionOnly`, `truncate`, `deferRows`, `settleRows` | the state recovery acts on ([session.md](session.md)) |
| `inference/src/families/gemma4/draft.zig` | `bind`, `config_e4b` | the assistant head's binding; executed by `gemma4/cpu.zig` and `gemma4/gpu.zig` |
| `inference/src/families/inkling2/draft.zig`, `draft_cpu.zig`, `draft_gpu.zig` | `attachDraft`, `Draft` | the DSpark drafter: binding, CPU reference, Metal |
| `inference/src/families/qwen4/model.zig`, `cpu.zig`, `gpu.zig` | `Mtp`, `embedded_draft`, `replayRows` | the embedded block 40 and the taped verify |

## The draft contract

A family exposes a `Drafter`: a `host` pointer (passed per call, so the
value survives the engine moving), the target hidden width `hidden` its
commits consume, its block bound `max_proposals`, and five functions.

- `propose(token, out, stop)` returns greedy candidates chained from the
  state after the last committed token, `token` being the chosen seed the
  drafter has not seen, and cut by `stop`. Verification needs no draft distribution.
- `commit(tokens, h_rows)` advances the drafter over tokens the main model
  committed, with their target rows (`hidden` floats each).
- `reset()` clears its state on a session reset.
- `carried()` is the state it keeps outside the session (an MTP head's
  pending hidden row, DSpark's context feature), which `Model.snapshot`,
  `restore`, `saveRecurrent`, and `restoreRecurrent` copy with the session.
- `bytes()` reports the workspace it owns beyond the session.

There is no drafter rewind: a drafter's own caches are more layouts in the
target's `Session`, so its checkpoint, rewind, and truncate cover them.
`max_proposals` is 7 for every shipped source; `propose` never returns more,
and `verify` refuses a batch above `max_proposals + 1` rows. The host bound
`max_draft_length` (15) caps the configured length.

**The stop.** `draft.Stop { p_min, chain_min }` cuts a chain on each
position's top-candidate probability `p` (full-vocabulary softmax): after a
position with `p < p_min` (that position still proposed), and before a
position that would take the chain's product below `chain_min` (none at all
when `p_0 < chain_min`). 0 turns either off. The engine's default is
`draft_p_min` = 0.7; a draft file's verdict may name its own.

## Draft sources

`Engine.open` takes a `DraftRequest`: `.none` (no drafter weights, scratch,
or cache), `.embedded` (the file's own block), `.optional_embedded` (the
block when there is one, for `bench`), `.file = path`, or `.preferred` (the
embedded block when the family binds one, else the entry's companion). A
companion keeps its own `weights.View`. A missing source is
`DraftSourceMissing`; a companion whose vocabulary count or architecture
differs from the target's is `DraftSourceMismatch`; a family with neither
`attachDraft` nor `bindDraft` is `DraftSourceUnsupported`. The catalogue
entry's draft verdict sets the defaults, each one on:

| Entry | Source | Default length | Stop | Depth cap |
| --- | --- | --- | --- | --- |
| `gemma-4-e4b-qat` | assistant head companion (`gemma4-assistant`) | 6 | `p_min` 0.7 | 32,768 |
| `inkling-2-mini` | DSpark companion (variant `dspark`) | 3 | `chain_min` 0.4 | 32,768 |
| `qwen4-35b-a3b` | embedded block 40 | 2 | `chain_min` 0.3 | none |

### Gemma 4's assistant heads

The companion GGUF (`general.architecture = gemma4-assistant`) is a
four-block head, three sliding blocks and one global (`Kind`, pattern
`[1,1,1,0]`), pinned to one configuration: `config_e4b`, keyed by the
E4B's width 2560 (residual 256, FFN 2048, 4 query heads, window 512). A file
whose keys differ is `UnsupportedConfiguration`.

- **Input.** `[sqrt(n_embd_out) · embed(x_p); h_{p-1}]`, the target's token
  embedding and its post-`output_norm` hidden, through
  `nextn.pre_projection` [5120 → 256].
- **Attention.** The head has no key or value projections: its sliding
  blocks read the target's sliding cache (layer `n_layer − 2`) and its global
  block the global cache (layer `n_layer − 1`), and write neither.
- **Output.** `output_norm` feeds the target's tied embedding for the greedy
  candidate, and `nextn.post_projection` [256 → 2560] the next position's
  `h`.
- **Commit and recovery.** `commit` stores the last target hidden as the
  carried row; the head owns no cache, so recovery is the attention
  truncate alone. A verify batch is at most `max_verify_rows` (8) rows, and
  the Metal `verify` applies Gemma's final soft-cap to every row, as `step`
  does.

### Inkling 2's DSpark drafter

`draft.zig` binds the companion (its `draft.architecture` id, told apart
from other files of that id by its Markov head's tensors) through
`inkling2.attachDraft`; its
configuration is pinned to the one file.

- **Block.** `[anchor, mask × 7]` at `P … P + 7` (`block_size` 8): three
  blocks of 24 query and 8 KV heads of 128 at width 2304, q/k norms, RoPE
  base 1e6, non-causal inside the block. Blocks 0 and 2 slide at 1,025 rows
  counted from the anchor; block 1 sees every committed row.
- **Commit.** A row is the target's residual entering applications 5, 23,
  and 41 and its final normed hidden (`target_layers`): 9,216 floats. Each
  block keys and values a mix of those rows into its own cache; the mixed
  context feature `f_rnn` of the last committed row is `carried`, tagged
  with its position.
- **The Markov head.** Draft `i` starts from the target's head on row `i`'s
  hidden; `joint_proj · [state; markov_w1[prev]; hidden_i; f_rnn]` gives a
  gate, a candidate, and the Markov state, `markov_w2` a bias over the full
  vocabulary, and `30 · tanh((base + bias) / 30)` the draft's logits.
- **Execution.** `draft_cpu.zig` is the reference. `draft_gpu.zig` runs a
  commit and a proposal as one command buffer each, gathering each
  position's codebook row by the previous argmax's id on the device, so the
  chain needs no host round trip. The target plan tapes its 48 convolution
  histories ([session.md § Pending rows and the verify
  tape](session.md#pending-rows-and-the-verify-tape)) and fuses replay,
  commit, and the next proposal into `recoverCommitPropose`.

### Qwen4's prediction block

Block 40 of the main file (`qwen4exp.nextn_predict_layers = 1`), bound as
`Binding.draft` (`Mtp`), so `embedded_draft` is true and no companion
exists. It pairs the token at `p` with the target's 8,192-float residual at
`p − 1` (`nextn.eh_proj`, `enorm`, `hnorm`) and runs a sparse-attention and
expert layer whose KV cache and index keys follow the target's regions in
the session. A chained draft pairs with the target's last residual plus the
block's residuals since: nuclis's choice, by measurement
([qwen4.md § The prediction block as drafter](../models/qwen4.md#the-prediction-block-as-drafter)). A commit records only
what later rows read, in up to 256 rows a command buffer. A verify batch
with the drafter is at most `max_draft_rows` (8) rows, taped; without one
`verifyGreedy` takes up to 16.

## The verify batch

`speculativeBatch` proposes `k` drafts from the seed (or takes the count a
fused `recoverCommitPropose` already wrote), calls `checkpointForVerify`
(position-only on a plan with `verify_uses_tape`), and verifies
`[seed] ++ drafts`:

- **Greedy:** `verifyGreedy` returns each row's argmax with no logit
  readback; drafts are accepted while they equal it, and the first
  disagreeing argmax is the correction.
- **Sampled:** `verify` fills a `VerifyOutput`, either `rows` (every row's
  logits) or `topk` (one `sampling.TopK` per row from the device, the logits
  left resident). Row `i`'s draw from its shaped distribution, with the
  history advanced through the drafts before it, accepts the draft when they
  agree and is the correction when not; after the last accepted row the same
  draw is the bonus token. A row the top-k readback cannot decide reads its
  logits back (`readVerifyRow`, counted as a fallback).

`h_rows`, when given, receives each row's commit input. On Metal the batch
records the layer stack once and runs the head through the batched matmul;
the CPU reference runs the family's `verify`, or steps row by row.

## The loop

`runLoop` speculates when `Speculative.enabled`, a drafter is loaded, no
per-layer observer is installed, and `draftsAt(max_position, prompt_end)`:
a run whose prompt ends at or past the depth cap decodes plainly, one that
starts below drafts to its end. It commits the prompt to the drafter
(`commitPrompt`, in the plan's chunks), then per batch:

1. `k = min(draft_length, capacity − position − 1, budget left)`, and a
   length above the drafter's `max_proposals` is `InvalidDraftLength`;
2. `speculativeBatch` returns the accepted count and the correction;
3. the accepted drafts and the correction pass the ordinary per-token
   checks in order; EOS, the budget, or a forced token cuts the batch;
4. `Model.recover` returns the session to the kept rows, and `commitKept`
   advances the drafter over them; on a plan with `recoverCommitPropose`
   (Inkling 2's Metal plan) replay, commit, and the next proposal are one
   command buffer. The correction seeds the next batch.

A cancelled batch resets the session and reports `cancelled`; a batch with
no room stops at the context limit. `Timing` records batches, proposed and
accepted drafts, and the propose, verify, accept, checkpoint, recover
(rewind and replay, per accepted length), and commit times.

## Acceptance is a target draw

Every emitted token is a draw from the target, whatever the drafts: the
drafts decide only how many of a batch's draws are used. The `min(1, p/q)`
rejection rule with a residual correction is exact only for drafts sampled
from the draft's own distribution, which greedy chains are not, so it is
deliberately not used. Greedy speculation is token-for-token equal to plain
greedy decoding.

## Configuration

`generation.speculative`, `generation.draft_length`, and
`generation.draft_max_depth` in `nuclis.json`, per-entry overrides, and the
flags `--speculative`, `--draft-length`, `--draft`, and `--draft-max-depth`
on `nuclis generate`, `nuclis agent`, and `nuclis bench` resolve over the
catalogue verdict ([guide/configuration.md](../guide/configuration.md)).
The commands open the model with `.preferred` when the switch is on and
`.none` otherwise. `nuclis bench --draft-p-min` and `--draft-chain-min`
override the stop; `bench` with the switch on measures every run as an
off/on pair on the one loaded model.

## How it is verified

- **Unit tests:** `draft.zig` (the stop's cuts), `speculative.zig` (the
  depth cap), `text/sampling/speculative.zig` (an emitted token is a target
  draw; a point mass accepts exactly its token).
- **Generation gates** (`inference/checks/generation.zig`):
  `recoveryCheck` at every accepted length against sequential steps,
  `draftRecoveryCheck` for the drafter's checkpoint and reset,
  `speculativeCheck` for greedy equivalence and the loop's edges (partial
  acceptance, budget, EOS, cancellation, context), and on Metal
  `verifyTopKCheck`, whose `topk` decisions must equal `select` on the
  `rows` row.
- **Draft traces:** `qwen4-draft-trace-{metal,cpu}` against the pinned
  `qwen4-mtp` rows, `gemma4-e4b-draft-trace-{metal,cpu}` against the pinned
  `gemma4-mtp-e4b` rows, and
  `inkling2-dspark-trace-{cpu,metal,metal-generic}`; `qwen4-draft-stats`
  prints per-depth acceptance; `{qwen4,gemma4-e4b}-verify-depth-*` compare a
  verify batch against steps at depths to 65,536.
  `make verify NAME='*speculative*'` runs the loop gates.

## Key decisions

- **Recovery is the session's:** drafter caches are session layouts, so one
  checkpoint and one rewind cover target and drafter alike.
- **Tape, not copy, on hybrid models:** a taped verify leaves recurrent
  state at the batch's start and replays the kept rows in one command
  buffer, so the checkpoint copies nothing.
- **Greedy chains, target draws:** drafters propose argmax chains and
  acceptance draws from the target, exact without a draft distribution.
- **`draft_p_min` 0.7:** below it measured drafts were accepted 14–22 % of
  the time, while stopping there trims about 38 % of proposed positions.
- **A depth cap per run:** each verify row attends over the whole context
  while the tokens saved do not grow, so a run past the cap decodes plainly.
