<!-- kind: reference -->
# LoRA adapters

A LoRA adapter adds a low-rank correction to a model's projection matrices
without rewriting them. nuclis opens up to eight adapters over one base
model, on the CPU reference and on Metal. It reads them from GGUF files,
keeps them in a directory of their own, and gives an adapted model its own
saved prefixes. This page covers the format and the rules nuclis applies,
where the arithmetic happens, and how the application finds and stores
adapters. [Getting started](../guide/getting-started.md) shows the flag,
and [configuration](../guide/configuration.md) the per-model list.

## The file

An adapter is a GGUF file (see [formats.md](formats.md)) whose metadata
says what it is:

| Key | Value |
| --- | --- |
| `general.type` | `adapter` |
| `adapter.type` | `lora` (control vectors and other types are refused) |
| `general.architecture` | the base model's architecture, matched exactly |
| `adapter.lora.alpha` | optional (`adapter.lora_alpha` is also read); a finite, positive number |

Its tensors come in pairs named after the base tensor they correct:
`<base>.lora_a` and `<base>.lora_b`, optionally with a scalar
`<base>.alpha` that overrides the global alpha for that pair. Factors are
F32, F16, or BF16. With rank `r`, a pair on a matrix of `in` inputs and
`out` outputs is shaped like this (row-major):

| Target | A | B | Delta |
| --- | --- | --- | --- |
| a matrix `[out][in]` | `[r][in]` | `[out][r]` | `B·A` |
| an expert stack `[experts][out][in]` | `[experts][r][in]` | `[experts][out][r]` | `B·A` per expert |
| a token embedding `[vocab][hidden]` | `[vocab][r]` | `[hidden][r]` | `A·Bᵀ` |

The pair's effective factor is `scale · alpha / r`. Here `scale` is the
user's number (default 1; zero and negative values are valid), and `alpha`
defaults to `r` when neither the pair nor the file gives one. Adapters on
the same base tensor stack in the order they are given.

### What is refused

`inference.lora.inspectHeader` checks a file's directory without reading
any tensor data, so a header fetched from the Hub is enough to judge it.
`Set.load` repeats these checks against the base file. Each refusal is a
typed error:

| Error | Cause |
| --- | --- |
| `NotAnAdapter`, `UnsupportedAdapterType` | the metadata above is missing or names another kind |
| `AdapterArchitectureMismatch` | the adapter was made for another architecture |
| `InvalidMetadata` | the alpha is missing, not finite, or not positive; a per-pair alpha is not a single element |
| `InvalidLoraTensor`, `MissingLoraPair` | a name does not end in `.lora_a`, `.lora_b`, or `.alpha`; a factor is given twice; a pair is incomplete |
| `UnsupportedTensorEncoding` | a factor is not F32, F16, or BF16 |
| `InvalidLoraShape` | the shapes disagree with each other or with the base tensor, or the rank is outside 1 to 256 |
| `UnknownLoraTarget` | the base file has no tensor of that name |
| `UnsupportedLoraTarget` | the target is not a projection (see below) |
| `LimitExceeded` | more than 8 adapters, or more than 2 GiB of decoded factors in total |
| `NonFiniteScale` | a user scale is NaN or infinite |

A target must be a 2-D or 3-D projection. Norms, biases, scales,
convolutions (`_conv`, `ssm_conv1d`), clips, relative-position biases,
the per-layer token embedding, and the loop and residual query vectors are
refused. Their deltas would not be low-rank corrections of a product.

## Where the arithmetic happens

`lora.Set` decodes every factor to host F32 when the model opens, and then
unmaps the adapter files. It indexes each entry by the mapped address of
its base tensor. A set is therefore valid only together with the mapping
it was loaded against, and `weights.Mapped.setLora` binds the two. The
base weights stay mapped read-only and are never requantized or merged.

- **The CPU reference** (see [cpu-reference.md](cpu-reference.md)) adds the
  deltas inside its products (`cpu.applyLora`). A row read through
  `weights.View.row` (an embedding lookup) gets its delta added the same
  way. This is the path the other backends are validated against.
- **Metal** (see [metal.md](metal.md)) uploads the decoded factors once, at
  open (`attachLora` in `inference/src/gpu/metal/ops/lora.zig`), keyed by
  the same addresses. The matvec, matmul, embedding, and gathered-expert
  encoders record the base dispatch, then two more: one product into a
  rank-wide intermediate in a scratch buffer made at attach, and one that
  adds `B` times that intermediate into the output. Recording never
  allocates. The five kernels are in `kernels/lora.metal`:
  `nu_lora_a_rows`, `nu_lora_b_add_rows`, `nu_lora_embed_add`,
  `nu_lora_experts_a`, and `nu_lora_experts_b_add`, all in F32.
- **Fused kernels.** An encoder that fuses work past the product (a merged
  gate and up projection, for example) declines an adapted tensor and
  records nothing. Its caller then takes the unfused path, which adds the
  delta, so an adapter never silently drops out.
- **Cost without adapters.** With no set attached, every hook is one null
  check, and the encoders record what they record without LoRA support.

`make check-gpu` holds Metal to the CPU reference on adapted matrices,
expert stacks, and embeddings.

The draft source of [speculative decoding](speculative-decoding.md) is not
adapted; only the model being verified is.

## Saved prefixes

The prefix cache (see [session.md](session.md)) keys a saved state by a
digest of the model file and the draft. With adapters, that digest also
covers `Engine.loraDigest`, which identifies each adapter's content, the
order, and the scales (`modelDigestWithLora`). An adapted model therefore
never restores a state saved by the bare model, or by another adapter set,
and the reverse holds too. Without adapters the key is the same as before,
so existing saved states stay valid. The agent's saved states and
`bench --prefix-cache` use the same key.

## Storage and lookup

Adapters live in `~/.nuclis/loras/` (under `NUCLIS_HOME` when it is set),
separately from the models directory. One downloaded from the Hub is stored
as `<owner>/<repo>/<file>` with a provenance sidecar beside it
(`<file>.nuclis.json`, as for models: the repository, file, commit,
SHA-256, and size). A file put there by hand needs no sidecar.

A `--lora` value or a `models.<name>.loras` path resolves in this order
(`paths.loraPath`):

1. An absolute path, or one starting `./` or `../`, as given.
2. A path that exists relative to the working directory, as given.
3. Otherwise a path under `~/.nuclis/loras/`. A segment `..` is refused.
   A bare name (no `/`) that is not a file there is searched for at most
   four levels deep, by file name or by stem (`style` for `style.gguf`).
   One match is used, and two or more are refused as ambiguous.

On the command line, a value ending in `:<number>` sets the scale. The
split is at the last colon after the last `/`, so a URL is not cut, and a
file whose name ends in `:2` is still taken as a file when it exists.

### Hub adapters

A Hub URL (`https://huggingface.co/<owner>/<repo>/blob/<revision>/<file>`,
or `hf.co`) names one `.gguf` file. Before downloading anything,
nuclis reads the file's header with ranged requests and judges it against
the base model's architecture. A refused adapter is reported with
"nothing downloaded". An accepted one is downloaded once, verified by its
SHA-256, and written with its sidecar, pinned to the commit the revision
resolved to. Later runs find it on disk and make no request when the
sidecar matches: the same repository, file, and size, and a revision of
`main`, the full commit, or an abbreviation of it of at least seven
characters. Ctrl-C cancels a download; the `.partial` file it leaves is
skipped by lookups and by completion.

Only the commands that open a model on the command line (`generate`,
`bench`, `eval`, `agent`) download. `/model` in the chat surface opens a
model's configured adapters only if they are already on disk, and `serve`
never downloads: a configured Hub adapter must be fetched first by running
a command once.

## Checking a file

`nuclis model inspect <owner/repo> --file <adapter>.gguf` judges an adapter
from its header before it is downloaded. An accepted one reads:

```text
adapter (lora, <architecture>, <n> sites, rank <r>[–<r2>], alpha <a>); load with --lora on a <architecture> model
```

The alpha is the rank when the file gives none. A refused file names its
error, for example `LoRA adapter rejected: MissingLoraPair`. Shell completion offers the files saved under
`~/.nuclis/loras/` after `--lora`, each described by its architecture and
size.
