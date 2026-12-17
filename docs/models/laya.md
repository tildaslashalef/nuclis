<!-- kind: reference -->
# Laya

Laya (`convaiinnovations/laya`, Apache-2.0) is the `decision` family: a
ModernBERT encoder under a typed-decision head. It answers a typed question
(`choice`, `score`, or `noul`, a yes/no probability) about a state (text, or
a JSON document) in one forward pass, with no decoding. Its catalogue entry
is `laya`, the English root checkpoint (ModernBERT-large) at commit
`55cf4c4e`, the default of its kind: `decide.model` names it unless the
configuration overrides it ([catalogue.md](catalogue.md)).

**Where it pays beside a language model.** Every question re-reads its
state (the encoder is bidirectional, so nothing is shared between
questions), and a language model spends decode tokens writing each
question, so handing over one decision it could make itself saves nothing.
It pays as a **filter**: one question fanned out over many states the
language model never reads (search hits, log sections, diff hunks), where
the language model's prefill is the cost avoided.

## Architecture and numerical contract

The shapes come from the checkpoint's `encoder/config.json`;
`encoder.parseConfig` reads the Transformers 4.x and 5.x spellings
(`layer_types` or `global_attn_every_n_layers`; `rope_parameters` or
`global_rope_theta`/`local_rope_theta`).

| Fact | `laya` |
| --- | --- |
| Encoder layers, hidden, heads | 28, 1,024, 16 of 64 |
| Intermediate (GeGLU) | 2,624 |
| Vocabulary | 50,368 (byte-level BPE) |
| Attention | global where `i % 3 == 0`, else `\|i − j\| ≤ 64` (half of `local_attention`) |
| RoPE theta, global / local | 160,000 / 10,000 |
| Sequence and head budgets | 512, 192 (`profile.Budget`) |
| Special tokens | `[CLS]`, `[SEP]`, `[MASK]` |

**The encoder.** No biases; LayerNorm eps from the config (1e-5) with a
weight and no bias. `parseConfig` rejects a `model_type` other than
`modernbert`, any bias, an activation other than exact GELU, a head width
not a multiple of 8, more than 256 layers, and an unknown layer type
(`UnsupportedConfiguration` or `InvalidConfig`).

```
x = LayerNorm(embed[ids])
per layer:  x += Wo(attention(rope(Wqkv(attn_norm(x)))))     # attn_norm: identity on layer 0
            a, g = halves of Wi(mlp_norm(x));  x += mlp.Wo(gelu(a) * g)
x = LayerNorm_final(x)
```

`Wqkv` rows are q, k, v, each `[heads][64]`. RoPE is split-half (pairs `d`
and `d + 32`), each angle rounded to F32 before its cosine and sine, as the
reference forms it (`encoder_cpu.Rope`). Attention is bidirectional, scale
1/8. GELU is the exact erf form.

**The head** (`model.safetensors`, unprefixed; `model.HeadRefs.bind`):
`type_emb.weight [3, hidden]` added to every row (choice 0, score 1, noul
2); then as many `head.layers.N.*` PyTorch `TransformerEncoderLayer`s as
the checkpoint holds (two in `laya`; at most 16 are probed), each
`norm_first`, heads of 64, ReLU, LayerNorm eps 1e-5 with bias, every linear
with bias, feed-forward width read from `linear1` (4,096). At each option's
`[MASK]` row the scorer gives the option's logit: `LayerNorm → Linear →
GELU → Linear(→ 1)` (`scorer.0`, `scorer.1`, `scorer.3`). `act_head.*` and
`temperature` are known and unused; `Laya.open` rejects any other tensor
(`UnexpectedTensor`) and any missing or misshapen one.

### Files and encodings

A checkpoint directory: `encoder/config.json`, `tokenizer/tokenizer.json`
and `tokenizer/tokenizer_config.json`
([tokenizer.md](../engine/tokenizer.md)), `rl_agent_config.json`, and
`model.safetensors` in F16 (842,609,210 B). `nuclis model pull laya`
fetches the weights and those support files at the pinned commit.

- **CPU** (`encoder_cpu.Model`, `model.Head`): decodes every matrix but the
  embedding table to F32 at open (about 1.4 GB); embedding rows decode from
  the mapped checkpoint as ids need them, so the checkpoint outlives the
  model. Kernels are `cpu/dense.zig`, each output summed by one task in a
  fixed order, so results do not depend on the core count.
- **Metal** (`gpu.Plan`): matrices are the mapping's F16 or F32 bytes
  wrapped in place for the generic F32 matmul tile; vectors decode to F32
  buffers; BF16 is refused. Sequences pack back to back into batches of at
  most `gpu.max_rows` (2,048) rows with no padding: a bounds buffer gives
  each row its sequence's `[begin, end)` keys (and the window), a per-row
  table its RoPE position. A logit is bit-identical alone or packed.

## The input contract

As the `laya` 0.3.20 package defines it, in `profile.zig` (pure: no file
reads, no model):

- **Questions** (`profile.parseQuestion`). `{"type", "instructions",
  "criteria", "labels"}`. `choice` takes criteria as an object of key →
  description or a list of keys; `score` a non-empty list of levels, lowest
  first; `noul` an optional object keyed only `true`/`false`
  (case-insensitive), with optional `labels` (two distinct non-empty
  strings) that word the options without changing which is true. Every
  failure names the question.
- **Options.** choice `"key: description"` (or `"key"`); score
  `"level i: text"`; noul the false option, then the true one. Structured
  values render as Python's `json.dumps(…, ensure_ascii=False)`
  (`pythonJson`), since the model read that text in training.
- **The sequence** (`profile.prepare`, `profile.assemble`).
  `[CLS] tok("<type> question: <instructions>") [SEP]`, then per option
  `[MASK] tok(" " + text)` (first 48 tokens), `[SEP]`, the state's tokens,
  `[SEP]`, with the special tokens `tokenizer_config.json` names
  (`Specials.find`); the mask's spelling in any text becomes a space. If
  the options leave under 16 of the head budget, each is cut to
  `max(4, (head − 16) / count)`; the question keeps `max(8, what remains)`;
  the state gets the rest of 512, cut at its tail, or at its head for a list
  state (a conversation, newest last). Options that still do not fit are
  `OptionsExceedBudget`.

## Calibration and answers

`p = softmax(logits / T)` in F32 (`profile.calibrate`). `T` comes from
`rl_agent_config.json` (`parseAgentConfig`): `temperature_by_options` by
bucket `"<type>:<2|3-5|6-10|11+>"`, else `temperature[type]`, **clamped to
[0.5, 5.0]** (`clampTemperature`; a non-number applies as 1.0); the same
file may set `max_len` (at most 8,192) and `head_max_len`. `--uncalibrated`
uses T = 1.

| Type | Value | `confidence` | `answer_confidence` |
| --- | --- | --- | --- |
| choice | the argmax key | `1 − H(p) / ln k`, clipped (1 when k < 2) | `max(p)` |
| score | `Σ i·p[i]` (zero-based) | the same | `max(p)` |
| noul | `p[1]` = P(true) | `max(p1, 1 − p1)` | `max(p)` |

`answer_confidence` is the one temperature scaling fits, so the terminal
view shows it. Numbers are rounded to 4 places as Python's `round` does
(`round4`).

## `nuclis decide`

<!-- gen:cli-synopsis:decide -->
```text
nuclis decide --request <file|-> [flags]
nuclis decide --questions <file> <states> [flags]
nuclis decide <inline questions> <states> [flags]
<states>: --state <text> and --state-file <path>, repeatable
<inline questions>: --choice <text> --option <key[=desc]>…,
--score <text> --level <text>…, --noul <text>; each [--id <name>]
```
<!-- /gen -->

`--request` takes Jev's shape (`{"questions": {id: definition}, "state":
…}`, plus `"states": [...]` and `{"file": path}` states). One state renders
every answer with its distribution; several render ranked by the first
question, a cut state flagged. `--explain` shows each sequence decoded, its
budget split, bucket, and logits; `--truncate` picks the end of a long state
that is cut; `--backend` picks `cpu` or `metal` (default metal in a Metal
build). `--json` gives one result per state, each a complete Jev response,
nuclis's own fields under a `nuclis` object. The checkpoint is `--model` or
`decide.model`: a registry entry of kind `decision`, the catalogue entry, or
a directory. `nuclis serve` answers the same request as
`POST /v1/decisions` and Jev's `POST /v1/systemone`
([api-decisions.md](../guide/api-decisions.md)).

## Code map

| File | Holds |
| --- | --- |
| `inference/src/families/laya/root.zig` | the family's public surface: `encoder`, `encoder_cpu`, `model`, `gpu`, `profile`, `Backend` |
| `inference/src/families/laya/encoder.zig` | `Config`, `parseConfig`, `Weights`, `bind`, `Binder`: the ModernBERT config and tensor binding, pure |
| `inference/src/families/laya/encoder_cpu.zig` | `Model.load`, `Model.forward`, `Rope`: the F32 CPU encoder |
| `inference/src/families/laya/model.zig` | `Laya.open`, `Laya.logits`, `Laya.logitsBatch`, `HeadRefs`, `Head`, `Sequence`, `writeTiny` |
| `inference/src/families/laya/gpu.zig` | `Plan.create`, `Plan.run`, `Plan.destroy`, `max_rows`: the Metal plan |
| `inference/src/families/laya/profile.zig` | `parseQuestion`, `prepare`, `assemble`, `Budget`, `Specials`, `parseAgentConfig`, `calibrate`, `round4` |
| `inference/src/kinds/decision.zig` | `Decider`, the `decision` kind's contract the family implements |
| `inference/checks/laya.zig` | the `verify-harness` check: the forward against the oracle's recorded requests and activations |
| `cli/decide.zig`, `app/decision/` | the command, its request and response shapes |

`model.writeTiny` writes a tiny checkpoint in Laya's layout (hidden 64, two
encoder layers of eight heads of eight) that the default tests open on both
backends, so no download is needed to test the code.

## Verification

<!-- gen:gates:laya -->
| Gate | Tier | Model | Fixture |
| --- | --- | --- | --- |
| `laya-exact-vocabulary` | `fast` | `~/.nuclis/models/convaiinnovations/laya` | |
| `laya-exact-cpu` | `fast` | `~/.nuclis/models/convaiinnovations/laya` | |
| `laya-exact-metal` | `fast` | `~/.nuclis/models/convaiinnovations/laya` | |
<!-- /gen -->

The model is the checkpoint directory, not one file. `laya-exact-metal` is
the family's representative gate. Run them with `make verify NAME=laya-*`;
`make verify-all` runs every family strict
([gates.md](../guide/gates.md)).

The fixtures are the oracle's requests and per-stage activations, embedded
in the `verify-harness` check. Bounds are relative, because the pre-norm
residual carries outliers up to about 1.65·10⁴: per tensor, the largest
difference and the difference's RMS over the reference's at most 1e-5; per
logit, at most 1e-4 of max(1, |logit|). The Metal check also holds that one
packed batch of every request gives exactly the logits of one at a time.

Speed is recorded in [benchmarks.md](../benchmarks.md).

## Key decisions

- **F32 everywhere.** Half-operand tiles would round the residual's
  outliers to F16 and break the bounds, so Metal reads F16 weights into an
  F32 tile.
- **Packed, never padded.** Every question about every state goes to one
  `logitsBatch`; rows of one sequence attend only to that sequence.
- **No router.** The caller picks the checkpoint.

## Known limits

- Metal's attention is a scalar per-(row, head) kernel; its share of a
  forward grows with the sequence.
- A batch holds at most 2,048 rows, which also bounds one sequence on Metal
  (`SequenceTooLong`).
- On Metal, Laya shares the GPU with a language model in the same process;
  a decision delays the model's next step by its encode time.
- The checkpoint does not identify a sentence's language reliably; it
  reads English.
- `action.act_probability`, the package's language-specific temperatures,
  and its `Router` are absent.
- `decide --model` completes directories, not decision entry names.
