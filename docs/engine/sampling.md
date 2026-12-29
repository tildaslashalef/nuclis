<!-- kind: reference -->
# Sampling

Sampling turns one position's logits into the next token: seeded,
independent of the model's architecture and of how the text is presented.
The reference sampler is `inference/src/text/sampling/root.zig`; sampled
speculative acceptance is `inference/src/text/sampling/speculative.zig`; the
device side, which lets the Metal plan decide most tokens from a 2 KB
readback instead of the whole vocabulary, is
`inference/src/gpu/metal/ops/sampling.zig` over
`inference/src/gpu/metal/kernels/sampling.metal`. The generation loop in
`inference/src/engine/loop.zig` chooses between them per token; the
[prompt profile](profiles.md) supplies the checkpoint's defaults.

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| `inference/src/text/sampling/root.zig` | `Options`, `Overrides`, `Sampler`, `History`, `Penalties`, `TopK`, `Candidate`, `total_band` | the selection chain, CPU and readback paths |
| `inference/src/text/sampling/speculative.zig` | `draw`, `decide`, `Verdict` | sampled acceptance of draft tokens |
| `inference/src/gpu/metal/ops/sampling.zig` | `topk`, `topkBatch`, `topkBuffers`, `penalize`, `argmax`, `TopKParams` | the device passes, as `Backend` methods |
| `inference/src/gpu/metal/kernels/sampling.metal` | `nu_penalize`, `nu_argmax_partial`, `nu_argmax_final`, `nu_topk_partial`, `nu_topk_threshold`, `nu_topk_collect_expsum`, `nu_topk_final`, `nu_topk1_partial`, `nu_topk1_final`, `nu_expsum_partial` | the kernels |
| `inference/src/engine/loop.zig` | the decode step | greedy on device, readback, or full-logit fallback |
| `inference/checks/metal/sampling.zig` | `checkArgmaxTopK`, `checkPenalties` | the device against the CPU sort |

## Options and the selection chain

`Options` holds `temperature` (0, greedy), `top_k` (0, off), `top_p` (1),
`min_p` (0), `presence_penalty` (0), and `repetition_penalty` (1): the
sampler's own defaults are neutral. `Overrides` mirrors it with optional
fields; `Overrides.merge` layers a configuration file under command-line
flags, and `Options.override` applies the result to a profile's defaults.

`Sampler.init(seed, options)` validates before the RNG exists
(`InvalidSamplingOptions`): temperature finite and ≥ 0, `top_p` in (0, 1],
`min_p` in [0, 1], presence penalty finite, repetition penalty finite and
> 0. `setOptions` replaces them without touching the RNG (a chat rebuilds
them per turn from the current effort).

The chain, pinned by the unit tests:

1. **Penalties** on the raw logit of every token in the session's
   `History`: repetition first (`l / r` for positive, `l · r` for negative
   logits), then `l − presence`. They apply to greedy decoding too.
2. **Greedy**: with temperature 0, the argmax; ties take the lowest id.
3. **Sort** by (value descending, id ascending), then the **top-k** cut.
4. **Temperature** inside the exponentiation, relative to the largest
   candidate, in F64: a weight is exactly `p / p_max`.
5. **`min_p`**: survivors are the leading candidates with weight ≥ `min_p`
   (always a prefix; the top candidate always survives).
6. **Top-p** walk over the survivors' sum, then **one seeded draw**.

`History` is conversation state, not policy: one bit per vocabulary entry,
owned by the caller, observed for every prompt and generated token, and
reset wherever the model session resets. Its `revision` changes only when
the set does, so a GPU executor re-uploads the bits once per change.
Nonfinite logits are `NonFiniteResult`; validation finishes before the RNG
advances.

## Profile defaults

The profile, selected by the file's template digest, supplies the
checkpoint's recommended options per effort (`Profile.samplingDefaults`):

| Profile | Effort | temperature | top_p | top_k | min_p | presence | repetition |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen4` | `off` | 0.7 | 0.8 | 20 | 0 | 1.5 | 1 |
| `qwen4` | `low` … `xhigh` | 1.0 | 0.95 | 20 | 0 | 0 | 1 |
| `gemma4`, `gemma4_e` | every | 1.0 | 0.95 | 64 | 0 | 0 | 1 |
| `inkling2` | every | 1.0 | 1.0 | 0 | 0 | 0 | 1 |

`generate` and `agent` sample with these unless a setting or
flag overrides an option (`--temperature`, `--top-k`, `--top-p`, `--min-p`,
`--presence-penalty`, `--repetition-penalty`; `--temperature 0` is greedy,
still with any profile penalty unless `--presence-penalty 0` too). `bench`
applies no profile: unflagged runs are greedy so its numbers stay
comparable. `--seed` sets the RNG.

## Sampling on the GPU

The CPU path, `Sampler.select`, sorts every logit. On the Metal plan the
same token comes from a readback of the best 256 logits:

- **Device passes.** After the output head, `nu_penalize` applies active
  penalties from the uploaded history bits; then `topk` runs four passes
  (`nu_topk_partial`, `nu_topk_threshold`, `nu_topk_collect_expsum`,
  `nu_topk_final`; `nu_topk1_*` with `nu_expsum_partial` when `k = 1`):
  a 10-bit radix-histogram filter keeps the best `TopK.capacity` = 256 in
  the reference order, ties to the lower id, and Σ exp((l − max) / T) over
  every logit arrives as 64 F32 partial sums the host adds in F64 in fixed
  order. `topkBatch` runs all rows of a verify batch in one 2-D grid. The
  vocabulary bound is `topk_max_count` = 262,144.
- **Exact by construction.** `Sampler.selectFrom` redoes every
  floating-point step that touches the chosen token (exponentiation, sums,
  threshold, draw) on the CPU in the reference order on the same values,
  so the token is bit-identical to `select`'s. The device contributes only
  the candidate set and the denominator.
- **When the readback decides.** Greedy: always (`nu_argmax_*`, after
  `nu_penalize` when penalties are active). Sampled with `1 ≤ top_k ≤ 256`:
  always. `top_k = 0` with `min_p > 0`: unless all 256 survive. A nucleus
  (`top_p < 1`): when the threshold comparison clears the denominator's
  uncertainty `total_band` = 1e-5. The full distribution (`top_p = 1`,
  Inkling 2's default): when both ends of the draw's uncertainty interval
  walk to the same candidate, drawn from a copy of the RNG that is kept
  only on a decision. `top_k > 256` is never eligible.
- **Penalties.** A readback taken before active penalties cannot decide
  (`TopK.penalized` false). `selectFromHistory` can still decide a top-k
  draw on the host when the penalties only lower values and the k-th
  penalized candidate clears the readback's smallest raw value.
- **Fallback.** Otherwise the loop reads the full logits
  (`Model.readLogits`) and calls `select`; the RNG has not advanced, so
  the token equals the reference path's. `generate --json` reports
  `gpu_topk_fallbacks`; `bench` shows a fallback column. `--logits` needs
  the whole vector and always takes this path.

## Speculative acceptance

With a drafter, each verify row's decision is the target's own draw from
its shaped distribution (`Sampler.distribution`, the chain without the
draw): `speculative.decide` accepts the draft when the draw equals it and
otherwise emits the draw as the correction; after the last accepted row the
same draw is the bonus token. Every emitted token is a draw from the target
whatever proposed the drafts, and greedy speculation equals greedy decoding
token for token. The `min(1, p/q)` rule is deliberately not used: it is
exact only for drafts sampled from `q`, and the drafters chain greedy
candidates. The verify modes and rewind are in
[speculative-decoding.md](speculative-decoding.md).

## Bounds

Output budget and context are bounded by host constants; the prompt plus
the output budget must fit the context:

<!-- gen:limits -->
| Limit | Value | Declared in |
| --- | --- | --- |
| context ceiling (tokens) | 524,288 | inference/build.zig `default_max_context` |
| supported context (tokens) | 65,536 | inference/src/core/runtime/session.zig `supported_context` |
| output budget (tokens) | 16,384 | app/config.zig `max_output_tokens` |
| draft length | 15 | inference/src/engine/speculative.zig `max_draft_length` |
| prefill chunk (tokens) | 256 | inference/src/engine/open.zig `prefill_chunk` |
| config file (bytes) | 65,536 | app/config.zig `max_file_bytes` |
| agent steps per turn (`agent.max_steps`) | 32 | app/config.zig `default_max_steps` |
| agent steps per turn, most | 128 | app/config.zig `max_steps` |
| agent bash timeout (`agent.bash_timeout`, seconds) | 300 | app/config.zig `default_bash_timeout` |
| agent bash timeout, most (seconds) | 900 | app/config.zig `max_bash_timeout` |
| agent turns per session | 256 | agent/loop.zig `max_turns` |
| agent instructions file (bytes) | 8,192 | agent/system_prompt.zig `max_instructions_bytes` |
| agent skills discovered | 64 | agent/skills.zig `max_skills` |
| agent skill index (bytes) | 4,096 | agent/skills.zig `max_index_bytes` |
| agent skill body (bytes) | 16,384 | agent/skills.zig `max_skill_bytes` |
| read_file lines per call | 2,000 | agent/tools/read_file.zig `max_lines` |
| read_file default lines | 120 | agent/tools/read_file.zig `default_lines` |
| read_file bytes | 1,048,576 | agent/tools/read_file.zig `max_bytes` |
| grep matches shown | 50 | agent/tools/grep.zig `max_shown` |
| grep files scanned | 20,000 | agent/tools/grep.zig `max_files` |
| grep seconds | 10 | agent/tools/grep.zig `max_seconds` |
| edit_file edits per call | 16 | agent/tools/edit_file.zig `max_edits` |
| glob results | 200 | agent/tools/glob.zig `max_results` |
| image tokens per image | 4,096 | inference/src/vision/root.zig `max_image_tokens` |
| server output tokens | 16,384 | server/chat/wire.zig `max_output_tokens` |
| server audio clip (bytes) | 16,777,216 | server/chat/wire.zig `max_audio_bytes` |
| server web rounds | 6 | server/chat/service.zig `max_web_rounds` |
| server speech input (bytes) | 16,384 | server/speech/wire.zig `max_input_bytes` |
| server live transcriptions | 16 | server/transcription/stream.zig `max_sessions` |
| decision questions per call | 32 | inference/src/kinds/decision.zig `max_questions` |
| decision states per call | 64 | inference/src/kinds/decision.zig `max_states` |
<!-- /gen -->

These are allocation and execution bounds, not performance claims. The
profile's stop tokens end a turn; the outcome's stop reason is `eos`,
`token_budget`, `context_limit`, or `cancelled`. Cancellation is checked at
each layer boundary through the observer's `check` callback, costing no GPU
synchronization; a cancelled session is reset before reuse.

## Numerical traces

`nuclis generate --logits PATH` writes the last prompt position's logits as
little-endian F32; `--trace-dir DIR` writes every layer's output per
position. The gates hold the Metal plan to the CPU reference's traces, which
are packed `.nutr` fixtures under `fixtures/<family>/`: `verify-harness
trace` steps the pinned tokens and `verify/compare.zig` checks each layer
and the logits against bounds pinned per gate in the family's `verify.zon`
(Qwen4: 0.002 maximum absolute and 1e-4 relative RMS with an F32 cache,
0.004 and 2.5e-4 with F16; `make verify NAME=qwen4-trace-metal-f32`). Traces may
contain prompt text; keep them under `.zig-cache/`.

## How it is verified

- **Unit tests** (`zig build test`): the chain's order, ties, `min_p` as a
  prefix, validation, override merging, `History` revisions, and
  `selectFrom` against `select` on the same logits and seed for every
  eligibility branch, including the deferrals that must leave the RNG
  untouched; `speculative.zig` checks that emitted tokens follow the
  target distribution whatever the draft.
- **Device** (`make check-gpu`): `checkArgmaxTopK` holds greedy argmax and
  top-k over a 248,320-entry vector to the CPU sort, with ties, non-finite
  logits reported rather than chosen, the exp-sum's relative error within
  2e-6 (five times inside `total_band`), shape refusals, batched rows, and
  `k = 1`; `checkPenalties` holds `nu_penalize` to `Sampler.penalize`.
- **End to end**: a `--logits` run and a plain run at the same seed must
  produce the same tokens; the trace gates bound the logits themselves.

## Key decisions

- **One chain, two inputs.** The CPU sort and the device readback share the
  truncation and draw code (`exponentiate`, `finish`), so they cannot drift.
- **Defer, never approximate.** When the readback cannot prove the
  reference token, the sampler asks for the full vocabulary before the RNG
  moves.
- **Penalties on presence only.** The history is a bit set, cheap to upload
  and identical on both paths.
- **Profile defaults, neutral sampler.** Recommended settings belong to the
  checkpoint; the shared sampler defaults to greedy.
- **Sampled acceptance by the target's draw.** Exact for greedy drafters,
  where the textbook ratio rule is not.
