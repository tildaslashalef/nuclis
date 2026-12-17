<!-- kind: reference -->
# Model containers: GGUF and safetensors

nuclis reads model weights from two containers: GGUF (every chat,
embedding, and transcription model, single files and shard sets) and
safetensors (the checkpoints that ship only that way: Laya's and Qwen3-TTS's).
Both readers live in `inference/src/core/formats/`, beside the mapped-weight
runtime in `inference/src/core/runtime/weights.zig`. They read the
directory only, never the weights; a family's binder then asks the mapped
file for the spans it needs. Both are parsers of outside bytes, so every
length, count, and offset is bounded before it reaches an allocator or a
slice.

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| [gguf.zig](../../inference/src/core/formats/gguf.zig) | `parse`, `parseDiagnosed`, `open`, `Document`, `Limits`, `ArrayReader`, `Rejection` | GGUF v3 directory reader |
| same | `Set`, `ShardName`, `parseShardName`, `shardPath`, `splitField`, `firstMissingShard`, `Missing` | split files (`-NNNNN-of-MMMMM.gguf`) as one document |
| [gguf_writer.zig](../../inference/src/core/formats/gguf_writer.zig) | `image`, `directory`, `splitAt` | GGUF writer for generated test models only |
| [safetensors.zig](../../inference/src/core/formats/safetensors.zig) | `parse`, `open`, `Document`, `Dtype`, `Checkpoint`, `Ref.decode` | safetensors header and mapped checkpoint |
| [weights.zig](../../inference/src/core/runtime/weights.zig) | `Mapped`, `View`, `Shard` | read-only memory maps of a GGUF file or set |
| [encoding.zig](../../inference/src/core/encoding.zig) | `layout`, `Layout.byteCount` | the block layouts that size every GGUF tensor |
| `inference.models.inventory` | hydrate a fixture into a `gguf.Document` | adapters' tests without a download |
| [tensor_dump.zig](../../inference/checks/tensor_dump.zig) | `zig build dump-tensor` | decode tensors or rows to F32 for bring-up |

`inference.gguf`, `inference.safetensors`, and `inference.weights` are the
public names (`inference/src/root.zig`); the application reaches nothing
else here. `nuclis model inspect` prints a file's header through this
reader, local or by `<owner/repo> --file <name>` before a download.

## GGUF

### The directory

`parse(gpa, reader, file_bytes, limits)` reads, in order: the magic
`GGUF` (`0x46554747`), version 3 only, the tensor and metadata counts, each
metadata entry, then each tensor descriptor. It returns a `Document` that
owns an arena: keys, names, scalar values, dimensions, and small arrays
survive the reader. The file is closed by `open` before it returns.

Metadata values decode by tag (`Type`, 0–12) into `Value`: unsigned,
signed, float (F32 widened to F64), boolean, string, or array. Arrays keep
a descriptor (`Array`: element type, count, file offset). Numeric and
boolean arrays of at most `retained_array_items` (64) elements also keep
their values, for per-layer patterns and RoPE sections; larger arrays and
every string array stay lazy. `ArrayReader` walks a lazy array (string,
`uint8`, `int32`, `uint64`, `int64`) over a borrowed directory image
(`Mapped.directory()`), allocation-free and bounds-checked per element;
`ArrayReader.byteSlice` borrows a whole `uint8` payload. That is how the
tokenizer reads a vocabulary of hundreds of thousands of strings without a
copy.

Each `Tensor` records its name, 1 to 4 dimensions (GGUF order: dimension 0
is the contiguous row), `encoding_id`, offset relative to the data section,
byte size, element count, and `shard` (0 in a single file).

### What a document guarantees

Before a `Document` exists the reader has checked:

- every key and tensor name is nonempty, at most 65,535 bytes, valid UTF-8,
  without control bytes, and unique (`DuplicateMetadata`, `DuplicateTensor`);
- `general.alignment`, when present, is a `uint32` power of two (default
  32), and every tensor offset is a multiple of it;
- each tensor's encoding has a layout in `encoding.layout`
  (`UnsupportedTensorType` otherwise), every dimension is nonzero, the
  element product does not overflow, and dimension 0 holds whole blocks
  (`Layout.byteCount`);
- the data section starts at the aligned end of the directory, every tensor
  lies inside the file (`TensorOutOfBounds`), and, sorted by offset, no two
  tensors overlap (`OverlappingTensors`); the caller still sees the
  directory's own order;
- booleans are 0 or 1, nested arrays are refused, and a metadata tag outside
  the table is `InvalidMetadataType` before its value is read.

`Limits` bounds the directory at 64 MiB, 16,384 metadata entries, 100,000
tensors, 1 MiB per string, 32,000,000 array items, and 64 shards. The cursor
compares each advance against both the file size and the directory limit by
subtraction, so a hostile length cannot overflow before it is refused.
`parseDiagnosed` fills a `Rejection` with the first offending tensor's name
and encoding, which `nuclis model inspect` prints instead of a bare error
name.

### Shard sets

A split file is named `<prefix>-NNNNN-of-MMMMM.gguf` (`parseShardName`: five
digits each, `1 ≤ index ≤ total`). `Set.open` takes shard 1's path, refuses a
later shard (`NotFirstShard`), opens every sibling, and on a missing one
returns `ShardMissing` with its path in `Missing`. `Set.initWithPaths`
validates the set before taking ownership: every shard's `split.count`
equals the number of files and its `split.no` its position, the tensor
counts sum to shard 0's `split.tensors.count`, any shard naming
`general.architecture` names shard 0's, and no tensor name repeats across
shards. A single file is a set of one, and may still carry
`split.count = 1`.

The merged `Set.document` takes shard 0's metadata and every shard's tensors
in order, each with its `shard` index. It borrows the set: release the set
with `Set.deinit`, never the merged document.

## Mapped weights

`weights.Mapped.open(alloc, io, path)` opens a file or a shard set the same
way, maps each shard read-only (`populate = false`, so pages fault in on
first use), and parses each shard's directory. A shard of zero bytes or over
128 GiB is refused. A partial open closes what it opened.

`Mapped.view()` returns a `View`: per-shard mapped bytes and data offsets.
Its accessors borrow the mapping:

| Accessor | Returns |
| --- | --- |
| `bytes(tensor)` | the tensor's span, rechecked against its own shard |
| `matrix(tensor)` | a 2-D `cpu.Matrix` (`columns` = dimension 0) |
| `expertMatrix(tensor)` | a 3-D `cpu.ExpertMatrix` (`[experts][rows][columns]`) |
| `row(tensor, index, out)` | one row decoded to F32 by `quant.row` |
| `scalar`, `vector` | F32 tensors read explicitly as little endian |
| `adviseRandom(tensor)` | `MADV_RANDOM` on a lookup table read a few rows per token |

Lifetimes: the `Mapped` owns the files, mappings, and the parsed set. Every
view, slice, `Matrix`, and Metal buffer that wraps the mapping borrows it,
so the `Mapped` outlives every session and every submitted GPU command. The
files must not change while open. Weights are immutable; nothing writes
through a mapping, and mutable state lives in the session
([session.md](session.md)).

## Safetensors

`safetensors.parse` reads the 8-byte little-endian header length, checks it
against `Limits.header_bytes` (100,000,000, the format's own bound) and the
file size before allocating, then reads the JSON header with
`std.json.Scanner`. The header is one object: `__metadata__` (string to
string) and one entry per tensor with `dtype`, `shape`, and
`data_offsets`. The document is accepted only if:

- each dtype is one of the format's sixteen (`Dtype`: boolean, the 8- to
  64-bit signed and unsigned integers, the three F8 types, `F16`, `BF16`,
  `F32`, and `F64`), at most rank 8, with `elements × size` equal to the
  span's length;
- sorted by offset, the tensors tile the byte buffer exactly: no hole
  (`UnindexedBytes`), no overlap, nothing past the end of the file;
- names are unique and counts stay within `Limits` (100,000 tensors,
  16,384 metadata keys).

Offsets need no alignment. Shapes are row-major, outermost first: the
reverse of GGUF's order.

`Checkpoint.open` accepts a `.safetensors` file, an
`*.safetensors.index.json`, or a directory holding exactly one of them. With
an index, every shard is mapped and every tensor must be in the shard the
index names, and the index may name nothing a shard does not hold
(`IndexMismatch`). `Checkpoint.get(name)` returns a `Ref`; `Ref.decode`
converts F32, F16, and BF16 to F32 with unaligned little-endian reads and
refuses other dtypes. Every `Ref` borrows a mapping and dies with
`Checkpoint.deinit`.

## How it is verified

- **Unit tests** beside each reader, under `zig build test`: well-formed
  documents and lazy arrays; truncated directories and payloads; bad magic
  and unknown tags; every typed rejection; hostile lengths refused before
  allocating; corrupted files returning a document or an error, never a
  panic or a leak; every allocation failure cleaned up (`alloc_check`);
  shard sets merged, mismatched, missing, or opened from a later shard;
  checkpoints that decode unaligned F32, F16, and BF16 and indexes that
  disagree with their shards.
- **Fuzz tests**: `fuzz gguf` and `fuzz safetensors` run their seed corpus
  under `zig build test`, and under the fuzzer with `make fuzz`
  ([code.md § Hostile input](../guide/code.md#hostile-input)).
- **Input safety**: `make input-safety` (part of `make check`) runs
  `scripts/repo/input-safety-check.py` over `inference/src/core/formats/`
  (the writer excluded): every `@intCast`, `unreachable`, `assert`, and
  `.?` outside a test carries a `// checked:` comment naming its guard.
- **Inventories**: adapter tests bind a real file's exact metadata and
  tensor list from a JSON capture made by
  `scripts/fixtures/gguf-inventory.py`, which reads the header with Python's
  standard library and shares no code with the Zig reader.
- **The writer** round-trips: an `image` reads back through the strict
  parser with its values and spans intact, and `splitAt` writes a two-shard
  set that `Set` accepts. Generated tiny models
  ([cpu-reference.md](cpu-reference.md)) are written with it.

## Key decisions

- **Directory only.** Parsing never reads weights; tensors are validated as
  byte ranges, then mapped. A 20 GB file costs its directory to open.
- **Unknown encodings are refused at parse time**, not at first use: an
  unsized tensor cannot be range-checked, so the whole file is rejected
  with the offending tensor named.
- **Lazy large arrays.** Vocabulary-sized arrays stay descriptors read from
  the mapping, not millions of allocations.
- **One document per set.** A shard set is merged once; families bind
  against one tensor list and never know how many files there were.
- **Read-only maps, owned once.** `Mapped` owns every mapping; everything
  else borrows, which is why it is opened first and closed last.
- **Safetensors is read, not converted.** Its F16 and BF16 tensors are
  decoded on demand by the families that use them; nothing is requantized.
