<!-- kind: reference -->
# Native tokenizer

Text becomes token ids and ids become bytes entirely inside nuclis: no
tokenizer library, no host Unicode database. The tokenizer lives in
`inference/src/text/tokenizer/` and is reached through
[`inference/src/text/root.zig`](../../inference/src/text/root.zig) as
`vocabulary`, `bpe`, `tokenizer` (the encoder), `hf_tokenizer`, and
`text_stream`. It knows storage, splitting, and merges; it never inserts
BOS or EOS, never renders a conversation (that is the
[prompt profile's](profiles.md) job), and never reads a tensor.

Four sources load into one `Vocabulary`:

| Source | Loader | Used by |
| --- | --- | --- |
| GGUF `tokenizer.ggml.*`, `model = "gpt2"` | `vocabulary.load` | Qwen4 (`pre` = `qwen4`), Inkling 2 (`inkling2`) |
| GGUF `tokenizer.ggml.*`, `model = "gemma4"` | `vocabulary.load` | Gemma 4, MedGemma, EmbeddingGemma |
| GGUF keys under a model's own prefix | `vocabulary.loadKeys` | no kept family; unit-tested |
| Hugging Face `tokenizer.json` | `hf_tokenizer.parse` | Laya |
| `vocab.json` + `merges.txt` | `vocab_merges.load` | Qwen3-TTS |

The speech recognizers only decode, through a piece table
([below](#decode-only-piece-tables)).

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| `vocabulary.zig` | `Vocabulary`, `load`, `loadKeys`, `TokenType`, `Limits` | owned token and merge storage |
| `encode.zig` | `Encoder`, `Splitter`, `literal_open`, `literal_close`, `withoutLiteralMarks` | full text encoding |
| `bpe.zig` | `encodePiece`, `encodePieceBudget`, `encodeSpmBudget`, `byteToken`, `decode` | merges of one piece; ids to bytes |
| `pre.zig` | `Iterator`, `charAt`, `Char` | the `qwen35`/`qwen4` splitter and the shared category table |
| `o200k.zig` | `Iterator` | the `inkling2` splitter |
| `gpt2.zig`, `cased.zig` | `Iterator` | the Hugging Face byte-level and case-seam splitters |
| `hf_json.zig` | `parse`, `Tokenizer`, `Shape` | Hugging Face `tokenizer.json` |
| `vocab_merges.zig` | `load` | `vocab.json` + `merges.txt` |
| `table.zig` | `build`, `Added` | the shared Hugging Face id table |
| `nfc.zig`, `nfc_table.zig` | NFC of validated UTF-8 | normalization for the Hugging Face paths |
| `fold.zig`, `fold_table.zig`, `case_table.zig` | full case folding; Lu/Lt and Ll ranges | Cohere Transcribe's aligner; o200k's case runs |
| `pieces.zig` | `Table`, `fromList`, `Kind` | decode-only tables |
| `stream.zig` | `Stream` | incremental UTF-8 presentation |
| `unicode-ranges.bin` | 1,921 five-byte range records | letter, mark, number, space membership |

The explicit artifact check is
[`inference/checks/vocabulary.zig`](../../inference/checks/vocabulary.zig),
run as `verify-harness vocabulary MODEL|LAYA_DIR`.

## Vocabulary storage

`vocabulary.load(allocator, document, directory, limits)` takes a parsed GGUF
document and the same file's directory image (bytes `0..directory_bytes`);
the pure loader receives no Io and reads no tensor payload. It accepts
`tokenizer.ggml.model` = `gpt2`, which requires a nonempty UTF-8
`tokenizer.ggml.pre` of at most 128 bytes, or `gemma4`, whose `pre` is
implied as `gemma4`; anything else is `UnsupportedTokenizer`. Tokens and
merges are string arrays with matching int32 token types.

- An arena owns the copied strings, entries, and the `token_ids` and
  `merge_ranks` tables, so the document and directory may be released as
  soon as `load` returns. Release with `deinit`, once.
- Array positions are ids; merge positions are ranks, lower merging first.
  `tokenId` takes the stored encoded string; `mergeRank` takes two encoded
  strings separated by one ASCII space. Neither encodes raw text.
- BOS, EOS, and padding ids are optional; present ones must be inside the
  vocabulary (`InvalidSpecialToken`).
- Empty or invalid UTF-8 tokens, unknown types, duplicate tokens or pairs,
  and merges without exactly two nonempty parts are rejected.
- The spellings `<|start|>`, `<|message|>`, `<|channel|>`, and
  `<|constrain|>` are re-typed `user_defined` wherever a vocabulary has
  them, so the encoder matches them in plain text.
- `loadKeys` reads a byte-level vocabulary under caller-named keys: no
  token types, only an added-id list typed `user_defined`, and the `pre`
  label the caller supplies.

Default limits: 1,000,000 tokens and merges each, 64 MiB of copied text,
and the GGUF reader's own directory and string limits. The text limit is not
a total allocator budget. Failures are typed and release partial state.

## Full text encoding

`tokenizer.Encoder.init(allocator, &vocabulary)` selects a `Splitter` from
the vocabulary's `pre` label and owns a sorted special-id index (at most
8,192 markers, each 1 to 256 bytes). The borrowed vocabulary must outlive it.

| `pre` | `Splitter` | Rules |
| --- | --- | --- |
| `qwen35`, `qwen4` | `qwen35` (`pre.zig`) | contractions, letter and mark runs with an optional prefix, single digits, punctuation with trailing CR/LF, whitespace backtracking |
| `inkling2` | `o200k` (`o200k.zig`) | the checkpoint's o200k expression with Unicode case classes: Lu/Lt only in the capital run, Ll only in the lower, Lm, Lo, and marks in both; contraction suffix; digit runs of up to three |
| `gemma4` | `spm` | one piece per line (`[^\n]+\|[\n]+`), SentencePiece BPE over code points with `<0xNN>` byte fallback |

Any other label is `UnsupportedPreTokenizer`. `encoder.encode(allocator,
text, parse_special, limits)` validates UTF-8, partitions special markers,
splits each remaining fragment, and runs BPE on each piece separately, so no
merge crosses a split. Control and unknown markers match only with
`parse_special = true`; user-defined markers always match. Marker kinds are
claimed longest spelling first, ties by id; a claimed span is never split by
a later marker.

Category data is the checked-in `unicode-ranges.bin`, written once from
pinned Unicode data (`THIRD_PARTY_NOTICES.md`); case comes from
`case_table.zig` (UCD 17.0.0, `scripts/fixtures/tokenizer-case.py`). There is
no normalization on the GGUF paths: every source byte survives.

Encoding defaults bound input to 8 MiB, output to 1,048,576 ids, marker
search to a 1 GiB comparison budget (a vectorized first-byte scan charged
per 16-byte block), and BPE work to 128 MiB of pair lookups across the call.
Work limits may refuse costly input below the byte and token limits.

### Literal spans

`tokenizer.literal_open` (`0xFE`) and `tokenizer.literal_close` (`0xFD`)
frame a span in which no special token matches, whatever its kind. They are
bytes UTF-8 never uses, so content cannot forge them; `encode` drops them
before validating UTF-8, and a framed span tokenizes exactly as the same
bytes unframed. A text whose first mark is a close starts inside a span.
Profiles frame every piece of conversation content this way
([profiles.md § Content is data](profiles.md#content-is-data));
`withoutLiteralMarks` returns the bytes the encoder read, for round trips.

## BPE and decoding

`bpe.encodePiece` merges one already-separated piece. Bytes map reversibly
to the GPT-2 byte alphabet (33–126, 161–172, and 174–255 keep their code
points; the rest map in order from U+0100, so space is `Ġ`). The adjacent
pair with the lowest rank merges first, the leftmost on ties; there is no
longest-match or whole-piece shortcut. Final symbols must be normal tokens.

A piece of up to 32 symbols rescans its pairs after each merge; a longer one
(a Gemma line) keeps pairs in a queue ordered by rank then position, each
looked up once when it forms, so a piece costs O(n log n). A randomized
test holds the queue to the scan over ties and chained merges. Per-piece
limits: 1 MiB in, 1,048,576 ids out, 64 MiB of encoded pair bytes
(`WorkLimitExceeded`).

`bpe.decode(allocator, vocabulary, ids, special, limits)` returns owned
bytes. Byte-level normal tokens reverse the alphabet; control and
user-defined tokens write their spelling only with `special = true`.
SPM-style vocabularies (`gemma4`, a Metaspace `tokenizer.json`) turn `▁` into
a space, write `<0xNN>` as its byte, and always write user-defined markers.
Unknown and unused tokens are `UnsupportedTokenType`. Decode defaults: one
million ids in, 4 MiB out, allocated only after the whole output is counted.

A token can end inside a UTF-8 scalar, so `text_stream.Stream` keeps at most
one incomplete scalar between pieces; malformed bytes and an unfinished
final scalar become U+FFFD. Token ids remain the lossless record.

## Hugging Face `tokenizer.json`

`hf_tokenizer.parse(allocator, bytes, limits)` reads a whole
`tokenizer.json` image into a `Tokenizer`: the shared `Vocabulary`, the
added tokens by pass, and a `Shape` named by the pre-tokenizer.

| `Shape` | Pre-tokenizer | Normalizer | Merging |
| --- | --- | --- | --- |
| `byte_level` | `ByteLevel` with `use_regex` (`gpt2.zig`) | absent or `NFC` | byte-alphabet BPE |
| `qwen2` | `Sequence([Split(qwen2 regex, Isolated), ByteLevel(use_regex=false)])` | absent or `NFC` | byte-alphabet BPE |
| `metaspace` | `Metaspace`, `▁`, `prepend_scheme: always` | `Replace " " → "▁"` | SentencePiece BPE with byte fallback |
| `cased` | the case-seam pattern (`cased.zig`) | NFC | byte-alphabet BPE; only from `vocab_merges.zig` |

The model must be `BPE` without dropout, affixes, or `ignore_merges`
(`UnsupportedModel`); `single_word` and `rstrip` added tokens are refused.
Other normalizers, pre-tokenizers, and decoders are rejected by name. The
post-processor, truncation, and padding are call-time policy and ignored.

Ids are dense from zero across the model vocabulary and added tokens, built
by `table.build`: an added token may fill a gap or sit over a vocabulary
entry it spells exactly (re-typing it); any other overlap is
`InvalidAddedToken`. Added tokens are `control` when `special`, else
`user_defined`. In the Metaspace shape a byte without an `<0xNN>` token must
be unreachable, or the load fails, so byte fallback never misses.

`Tokenizer.encode` never adds tokens:

1. Added tokens with `normalized: false` split the raw text, leftmost then
   longest; one with `lstrip` also takes the whitespace before it.
2. Each gap is NFC-normalized (`nfc.zig`; UCD 17.0.0 tables from
   `scripts/fixtures/tokenizer-nfc.py`), then split by the `normalized: true`
   tokens.
3. The shape's pre-tokenizer splits what remains and `bpe.zig` merges it.
   Metaspace instead turns spaces into `▁`, prepends one to each gap, cuts
   before each `▁`, and has no NFC.

Matching is charged to `limits.special_work`, merges to `limits.bpe_work`.

### Decode-only piece tables

Nemotron ASR and Cohere Transcribe only map ids to text.
`pieces.fromList(allocator, words, kinds, replacement, limits)` builds a
`Table` whose pieces are normal, special, or `<0xNN>` bytes. Decoding follows
the `Metaspace` decoder: special ids are skipped, `▁` becomes a space, the
first piece loses one leading space, and byte runs join as `ByteFallback`
does. Empty or non-UTF-8 pieces are refused.

## Vocabulary and merges files

Qwen3-TTS ships no `tokenizer.json`.
`vocab_merges.load(allocator, vocab_json, merges_txt, tokenizer_config_json,
limits)` builds the same `hf_tokenizer.Tokenizer` from `vocab.json`,
`merges.txt` (one pair a line in rank order; a leading `#version` line is
skipped), and `tokenizer_config.json`'s `added_tokens_decoder` through
`table.build`. It refuses another `tokenizer_class`, `add_prefix_space`, and
the `single_word` and `rstrip` flags. Encoding is NFC then the `cased`
shape: the processor's `fix_mistral_regex` replaces the Qwen2 pattern with a
case-seam split (`McDonald` is `Mc`, `Donald`), single digits, no
contraction alternative, and punctuation that absorbs a trailing `/`
([qwen3-tts.md](../models/qwen3-tts.md)).

## How it is verified

- **Unit tests** (`zig build test`, no model or GPU): synthetic GGUF
  vocabularies for ownership after release, ids, ranks, types, malformed and
  duplicate metadata, exact limits, and allocation failures; BPE over all
  256 bytes, partial UTF-8, rank against longest match, ties, and the
  queue-against-scan test; splitter cases per label; Hugging Face shapes
  from inline fixtures; NFC against UCD 17.0.0 `NormalizationTest.txt` when
  `scripts/fixtures/tokenizer-nfc.py` has cached it.
- **Fuzz**: `encode.zig` draws hostile byte strings through
  `inference/src/fuzz.zig`; `make fuzz` runs it beyond the seed corpus.
- **Artifact check**: `verify-harness vocabulary MODEL` selects the profile
  by template digest, checks the pinned counts (Qwen4: 248,320 tokens,
  247,587 merges; Gemma 4: 262,144 and 514,906; Inkling 2: 200,058 and
  424,413), BOS, EOS, padding, control ids and kinds, re-encodes the
  profile's prompt fixtures, and decodes them byte for byte. A Laya
  directory selects the `tokenizer.json` check against its token fixtures.
  The gates are `qwen4-exact-vocabulary`, `gemma4-exact-vocabulary`,
  `gemma4-exact-vocabulary-medgemma`, `inkling2-exact-vocabulary`, and
  `laya-exact-vocabulary` (`make verify NAME='*-exact-vocabulary*'`).
- **End to end**: `nuclis tokenize --prompt 'Hi' --json` prints the ids the
  engine feeds; each family's `*-trace-*` gates compare whole rendered
  prompts' ids with the fixture's.

## Key decisions

- **No tokenizer dependency.** Splitters, merges, NFC, and folding are
  implemented from their definitions; pinned tables are generated once.
- **Splitter by `pre` label, not by model.** A new vocabulary with a known
  label works; an unknown label is refused, never guessed.
- **Never insert BOS or EOS.** The profile owns the opening token
  (`Profile.bosToken`); the encoder's policy is `add_special = false`.
- **Literal marks, not escaping.** Two bytes UTF-8 cannot hold frame
  content, so a conversation can never spell a control token.
- **Bounded work, typed errors.** Every pass has an input, output, and work
  budget; exceeding one is an error, never truncation.
