<!-- kind: reference -->
# Native tokenizer

The library exposes `vocabulary.load(allocator, document, directory, limits)` in
[vocabulary.zig](../../inference/src/tokenizer/vocabulary.zig). This implements
owned vocabulary storage for GPT-2-family and Gemma 4 GGUF tokenizers. The library also exposes `bpe.encodePiece`
and `bpe.decode` in [bpe.zig](../../inference/src/tokenizer/bpe.zig), composed
by `tokenizer.Encoder` with the splitter the vocabulary's `pre` label selects:
`qwen35` ([pre.zig](../../inference/src/tokenizer/pre.zig)), `llama4`
([gpt4o.zig](../../inference/src/tokenizer/gpt4o.zig), Muse Glimmer),
`inkling2` ([o200k.zig](../../inference/src/tokenizer/o200k.zig), Inkling 2), and
Gemma 4's SPM-style `gemma4` ([gemma4.md § Tokenizer](../models/gemma4.md#tokenizer)).
The explicit artifact check matches all [prompt/token fixtures](prompt-profile.md).
A Hugging Face `tokenizer.json` (Laya's ModernBERT and mmBERT tokenizers)
loads into the same `Vocabulary` through [hf_json.zig](../../inference/src/tokenizer/hf_json.zig)
and encodes on its own path, [below](#hugging-face-tokenizerjson).

## Input and ownership

The caller supplies a parsed GGUF document and the same file's directory image,
starting at file offset zero and ending at `document.directory_bytes`. Keep the
file unchanged between parsing and reading that image. No tensor payload is
needed. The pure loader receives no Io; the caller owns file access and bounds
the directory read before allocation.

`gguf.ArrayReader` traverses string and int32 arrays with count, offset, input,
and per-string limits. Returned strings borrow the directory image. It does not
change inspection's lazy-array behavior or materialize unrelated metadata.

The vocabulary copies text and builds token-ID and merge-rank lookup tables in
an owned arena. Release it with `deinit`; its source document and directory may
be released immediately after loading. Token array positions remain IDs; merge
positions remain ranks, with lower ranks taking priority. `tokenId` takes the
stored encoded string. `mergeRank` takes the stored pair representation, two
encoded strings separated by one ASCII space. Neither method encodes raw text.

## Validation and limits

The loader accepts two values of `tokenizer.ggml.model`: `gpt2`, with a
nonempty UTF-8 `tokenizer.ggml.pre` label up to 128 bytes, and `gemma4`
(Gemma 4's SPM-style storage, which has no `pre` key; the label is then
`gemma4`). Any other is `UnsupportedTokenizer`. It requires tokens and merges
as string arrays and matching int32 token types. It retains the
pre-tokenizer name without treating arbitrary names as supported
tokenization algorithms; the encoder decides that. It rejects empty or
invalid UTF-8 tokens, unknown token types, duplicate tokens/pairs, and merge
strings without exactly two nonempty space-separated parts. It does not
validate the byte alphabet or that merge parts correspond to available
pieces.

BOS, EOS, and padding IDs are optional; present IDs must be unsigned and inside
the vocabulary. Token kinds preserve normal, unknown, control, user-defined,
unused, and byte categories, with one override the reference applies to every
vocabulary at load: the spellings `<|start|>`, `<|message|>`, `<|channel|>`,
and `<|constrain|>` become user-defined, so the encoder matches them in plain
text even with `parse_special=false` (Muse Glimmer carries the first two; the
Qwen and Gemma vocabularies carry none). Other tokenizer options and
special-ID metadata are not interpreted; successful loading does not
establish full compatibility.

Defaults allow one million tokens and merges each, 64 MiB of copied token/merge
text, and the GGUF defaults of a 64 MiB directory and 1 MiB individual strings.
Entry arrays, lookup tables, pre-label storage, and arena capacity are additional
memory. The aggregate text limit is not a total allocator budget. Expected
failures return typed errors and release partially initialized state.

## Full text encoding

`tokenizer.Encoder.init(allocator, &vocabulary)` accepts `pre` = `qwen35`,
`llama4`, `inkling2`, or `gemma4` (any other label is `UnsupportedPreTokenizer`) and
owns a sorted special-ID index. The borrowed immutable vocabulary must outlive
the encoder. Call `deinit` once. Initialization accepts at most 8,192 special
markers, each between 1 and 256 bytes.

`encoder.encode(allocator, text, parse_special, limits)` returns owned token IDs.
It validates UTF-8, partitions special markers, splits remaining text with the
selected splitter's rules, then runs BPE separately on each piece. It never adds
BOS/EOS; its policy corresponds to the fixtures' `add_special=false`.

Control and unknown markers are recognized only with `parse_special=true`.
User-defined markers are always recognized, matching the reference convention.
Marker types are processed by descending spelling length; equal-length types
use token-ID order. Previously claimed spans cannot be split by later markers.
This precedence differs from simply choosing the first marker found left to
right. The decoder's supported kinds remain separately documented below.

The allocation-free `qwen35` iterator uses ordered alternatives for contractions,
letter/combining-mark runs with an optional prefix, individual Unicode numbers,
punctuation with trailing CR/LF, and whitespace. It preserves all source bytes;
there is no Unicode normalization. Whitespace backtracking can leave one space
attached to a following word. Returned pieces borrow their input fragment.

The `llama4` iterator (the gpt-4o pattern the reference assigns to that
label) differs in four places: the contraction is a suffix of the word
(`don't` is one piece), letter runs are cut at a case seam, numbers go in
runs of up to three, and a punctuation run also absorbs trailing `/`. The
case seam is the reference's, not Unicode's: it folds every letter class to
one and rewrites uppercase as "letter that is not ASCII a–z" and lowercase as
"letter that is not ASCII A–Z", so `HelloWORLD` splits into `Hello` and
`WORLD` but `ABCÀÉ` stays whole and `ÀBC` splits into `À` and `BC`; combining
marks are not letters here (`e\u0301` is `e` then `\u0301`). The rules and
their evidence are in [muse-glimmer.md § Tokenizer](../models/muse-glimmer.md#tokenizer).
No table change was needed: the seam only reads ASCII case.

The `inkling2` iterator is that expression with Unicode's own classes, as
the checkpoint writes it: a cased capital (Lu, Lt) is only in the capital
run, Ll only in the lower one, Lm, Lo and marks in both, so `ÉCOLE` and `ÇA`
stay whole; the contraction folds `ſ` to `s`. Cases and the comparison:
[inkling2.md § Tokenizer](../models/inkling2.md#tokenizer).

Category data comes from pinned llama.cpp `unicode-data.cpp`, not the host's
Unicode library. The compact checked-in table contains 1,921 five-byte range
records (9,605 bytes) for letter, mark, number, and whitespace membership.
The retired `tokenizer-unicode.py` (at tag `v0.11.0`) wrote it after verifying
source SHA-256 `95170cd1c105a5b41a1b2dce73b0fae8ce8011ef7897600828bb2babe8b26e5d`;
its own is `462abaa4ae40898a30bdde54e46ea081a917c77ec7c786a0a7f7cdcc74c26ebd`
([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)). Two more tables come from UCD 17.0.0:
case, [case_table.zig](../../inference/src/tokenizer/case_table.zig) (1,322 Lu/Lt and Ll
ranges, by `scripts/fixtures/tokenizer-case.py`), and full case folding,
[fold_table.zig](../../inference/src/tokenizer/fold_table.zig) (by `tokenizer-fold.py`),
which `fold.zig` applies to the words Cohere Transcribe's aligner labels.

Encoding defaults bound input to 1 MiB, output to 1,048,576 IDs, special-marker
search to a conservative 1 GiB comparison budget (each marker's pass over the
text is a vectorized search for its first byte, charged per 16-byte block,
plus one comparison per candidate: Muse Glimmer's 2,048 reserved markers
would otherwise exhaust the budget on 18 KB of text, as Muse Glimmer's
acceptance run found on 2026-09-19), and aggregate BPE scanning to 64 MiB across the entire
call. Per-piece BPE limits also apply. Work limits may
reject expensive input below the byte/token limits. Temporary marker storage
is proportional to input bytes; output capacity may exceed its logical length.
All allocations are explicit, and partial failures release owned state. The
reference algorithms prioritize correctness over speed; no tokenizer throughput
claim has been measured.

### Literal spans

`tokenizer.literal_open` (`0xFE`) and `tokenizer.literal_close` (`0xFD`)
frame a span of the text in which no special token matches, whatever its
kind: control, unknown, and user-defined alike, so a marker that straddles a
mark matches neither. They are bytes UTF-8 never uses, so they cannot come
from valid content; `encode` drops them before validating UTF-8, and the
pieces and merges run over the unframed bytes, so a framed span tokenises
exactly as the same bytes unframed. A text whose first mark is a close
starts inside a span (a cut taken inside one). The prompt profiles frame the
content they render as data
([prompt-profile.md § Content is data](prompt-profile.md#content-is-data));
`tokenizer.withoutLiteralMarks` gives the bytes the encoder read, for a
round-trip check.

## BPE and ID-to-byte decoding

`bpe.encodePiece(allocator, vocabulary, bytes, limits)` returns owned token IDs
for one piece already separated by the caller. It accepts arbitrary bytes,
including incomplete UTF-8. Each byte maps reversibly to one scalar in the GPT-2
byte alphabet: visible ranges 33–126, 161–172, and 174–255 keep their code points;
other bytes map in order to U+0100 onward. For example, space maps to `Ġ`.
This is an encoding of bytes, not Unicode normalization.

Merges join the adjacent pair with the lowest merge rank and resolve equal
ranks at the leftmost occurrence. A linked list represented by array indices
keeps merged spans contiguous in one encoded buffer. It does not use
longest-token matching, and it does not shortcut merely because a whole piece
exists in the vocabulary. Final symbols must resolve to normal tokens; missing
tokens and unsupported kinds return errors instead of dropping bytes.

A piece of up to 32 symbols (a word) rescans its pairs after every merge,
which costs fewer lookups than any bookkeeping at that size. A longer piece
keeps its pairs in a queue ordered by rank then position: each pair is
looked up once when it forms (at most 3n lookups for n symbols), and a
queued pair whose symbols have since merged is skipped, so the piece costs
O(n log n). The two must choose the same pairs in the same order; a
randomized test holds the queue to the scan over 400 inputs with ties and
chained merges, and a real corpus proves it at scale: wikitext-2's
1.29 MB test text encodes to the same ids for all three families
(2026-09-24). Gemma 4's splitter makes each line one piece, so this is what
lets a long single-line prompt through: the scan needed ~4.5 s and a
multi-gigabyte work budget for that corpus, and refused a 40 KB line at the
chat's defaults; the queue encodes the corpus in 0.26 s and a 200 KB line
within the defaults. Word-piece families (Qwen3.8, Muse) are 3–4 % slower on
the corpus (185 against 178 ms), within noise at a chat prompt's size.

Defaults bound one piece to 1 MiB (the encoder's input bound, since a Gemma
line has no inner splits), output to 1,048,576 IDs, and lookups to 64 MiB of
encoded pair bytes, including separators; exceeding the budget returns
`WorkLimitExceeded`. Scratch storage is proportional to the piece and
released before returning. The caller frees returned IDs.
**Do not pass an entire prompt as one piece:** doing so permits merges across
boundaries required by the pre-tokenizer.

`bpe.decode(allocator, vocabulary, ids, special, limits)` returns owned raw
bytes. Normal tokens reverse the byte alphabet. Control and user-defined tokens
emit their literal spelling when `special=true` and are omitted otherwise.
SPM-style vocabularies (`gemma4`, and a Metaspace `tokenizer.json`) differ:
normal tokens turn `▁` back into a space, `<0xNN>` byte tokens write their
byte, and user-defined tokens (the visible chat markers) are always written.
Unknown and unused tokens, and byte tokens in a GPT-2 vocabulary, are
`UnsupportedTokenType`. Invalid IDs and invalid encoded scalars fail.
Defaults allow one million input IDs and 4 MiB of output; allocation occurs only
after validating and counting the complete output.

Decoding neither strips BOS/EOS IDs nor applies text cleanup. A token can end
inside a UTF-8 character, so the streaming renderer,
[stream.zig](../../inference/src/tokenizer/stream.zig)'s `Stream`, keeps at
most one incomplete scalar between pieces; malformed bytes and an unfinished
final scalar become U+FFFD. Both APIs borrow an immutable vocabulary for the call
and retain no references after returning. Neither inserts special IDs.

The byte alphabet is the GPT-2 byte-level mapping the vocabulary is stored in
([notices](../../THIRD_PARTY_NOTICES.md)).
The scan-based merge core is an independent implementation, checked against
synthetic ordering examples and against the token ids the
[pinned llama.cpp build](../benchmarks/llama-cpp.md) produced when the
fixtures were captured.

## Hugging Face `tokenizer.json`

`hf_tokenizer.parse(allocator, bytes, limits)` reads a whole `tokenizer.json`
image (the caller reads and bounds the file) into a `Tokenizer`: the shared
`Vocabulary`, plus the added tokens split by pass. It accepts two shapes,
told apart by the pre-tokenizer, and rejects the rest by name. Both need a
`BPE` model without dropout, subword affixes, or `ignore_merges`
(`UnsupportedModel`), and no added token may set `single_word` or `rstrip`
(`UnsupportedAddedToken`):

| | byte-level (ModernBERT, Laya's root set) | Metaspace (mmBERT, Laya's `multilingual/`) |
| --- | --- | --- |
| `Vocabulary.pre` | `"gpt2"` | `"metaspace"` |
| model | no `unk_token`, no `byte_fallback` | `byte_fallback` (its `unk_token` is never reached, below) |
| normalizer | absent or `NFC` | `Replace` `" "` → `"▁"` |
| pre-tokenizer | `ByteLevel`, `use_regex`, no `add_prefix_space` | `Metaspace`, replacement `▁`, `prepend_scheme` `always`, `split` |
| decoder | absent or `ByteLevel` | absent or `Replace ▁ → " "`, `ByteFallback`, `Fuse` |
| added tokens | either pass | `normalized: false` only |

The post-processor, truncation, and padding are call-time policy and are
ignored: `encode` never inserts tokens.

Ids are the model vocabulary's and the added tokens' together, dense from
zero. Both Hugging Face sources build this table through
[table.zig](../../inference/src/tokenizer/table.zig) (`table.build`), with
one overlay rule: an added token may fill a gap, or sit over a vocabulary
entry it spells exactly, which it re-types; one that spells something else
there, or a second added token on the same id, is `InvalidAddedToken`. The
reason is the format: an added token names a token by id and content, and
the library gives a content already in `model.vocab` that entry's id, so an
entry over a vocabulary id is the same token listed twice (byte-level
vocabularies list `<|endoftext|>` in both) and a different spelling there is
a contradiction. Added tokens become `control` when `special`, else
`user_defined`, and keep their raw text, so decoding writes them verbatim.
Merges may be `"a b"` strings or `["a", "b"]` pairs. In the Metaspace shape
the `<0xNN>` tokens become `byte` tokens, and a byte without one must be
unreachable: never a UTF-8 byte, or ASCII whose character is a token of its
own (mmBERT lacks `<0x09>`, and tab is a token). Otherwise the load fails
with `UnsupportedModel`, so byte fallback can never miss and the reference
library's `<unk>` path does not exist here.

`Tokenizer.encode` reproduces the reference library's encoding without
special tokens, checked against it (below):

1. Added tokens with `normalized: false` split the raw text: at each step
   the leftmost match, the longest there. A token with `lstrip` also takes
   the whitespace before it, back to the previous match (`"a   [MASK]"` is
   `a`, `[MASK]`).
2. Each gap is NFC-normalized ([nfc.zig](../../inference/src/tokenizer/nfc.zig),
   UCD 17.0.0 tables generated by `scripts/fixtures/tokenizer-nfc.py`), then split
   the same way by the `normalized: true` tokens: ModernBERT's whitespace
   runs of 2 to 24 spaces are such tokens, so `"x   y"` is `x`, `"   "`, `y`.
   Because the first pass sees raw text, `"<|padding|>\u0338"` keeps its
   U+0338, which NFC would otherwise compose with `>`.
3. What remains is split by the GPT-2 pattern
   ([gpt2.zig](../../inference/src/tokenizer/gpt2.zig): case-sensitive
   contractions, unbounded digit runs, marks outside letters, the
   `\s+(?!\S)` lookahead) and merged by `bpe.zig`.

The Metaspace shape runs the first of those steps as written (every mmBERT added token,
newline and tab runs and HTML tags among them, matches the raw text, and
`<mask>` takes the spaces before it). Then each gap has its spaces turned
into `▁` and gets one `▁` prepended unless it already starts with one, so
every gap, not just the first, begins a word (`"a <mask>b"` is `▁a`,
`<mask>`, `▁b`). It is then cut before each `▁` (`"a  b"` is `▁a`, `▁`,
`▁b`), and each piece merges as SentencePiece BPE over code points
(`bpe.encodeSpmBudget`, Gemma's), a character the vocabulary lacks falling
back to its bytes. There is no NFC: decomposed text stays decomposed.

Matching is charged to `limits.special_work`, merges to `limits.bpe_work`.
The reference library may carry an older Unicode version; text with scalars
assigned since then could normalize differently there. Nothing in the
fixtures does.

### Decode-only piece tables

A speech recognizer only maps ids to text, so its `tokenizer.json` never
needs the encoder above (which refuses Nemotron ASR's `Precompiled`
normalizer by name). `pieces.parse(allocator, bytes, limits)`
([pieces.zig](../../inference/src/tokenizer/pieces.zig)) reads a `BPE`
model's vocabulary and the added tokens (with their `special` flag) into a
`Table` by id, under a `Metaspace` decoder only; normalizer, pre-tokenizer
and merges are not read. Decoding follows the library's `Metaspace`
decoder: special ids are skipped, the replacement (`▁`) becomes a space,
and the first piece written loses one leading `▁` unless the scheme is
`never`. Ids are bounded by `limits.tokens`, copied piece bytes by
`limits.text_bytes`; a piece that is empty or not UTF-8, an id given twice,
or an added token that contradicts the vocabulary is refused. Nemotron
ASR's use: [nemotron-asr.md § Tokenizer](../benchmarks/record/nemotron-asr.md#tokenizer-2026-10-27).
`pieces.fromList` builds a table with `<0xNN>` byte pieces from GGUF tokens ([audio.md](audio.md#the-package)).
## Vocabulary and merges files

A `Qwen2Tokenizer` stored the slow way (Qwen3-TTS ships no
`tokenizer.json`) loads through
[vocab_merges.zig](../../inference/src/tokenizer/vocab_merges.zig):
`vocab_merges.load(allocator, vocab_json, merges_txt, tokenizer_config_json,
limits)` builds the same `hf_tokenizer.Tokenizer` from `vocab.json` (the
model vocabulary), `merges.txt` (one `a b` pair a line in rank order; a
leading `#version` line is skipped), and `tokenizer_config.json`'s
`added_tokens_decoder` (ids dense after the vocabulary; `special` ones
`control`, the others `user_defined`; the overlay rule is `tokenizer.json`'s,
through the same `table.build`, since `added_tokens_decoder` is the same
id-and-content list and GPT-2-shaped vocabularies list `<|endoftext|>` in
both files). An empty `vocab.json` is
`InvalidVocabJson`, an empty `tokenizer.json` vocabulary
`InvalidTokenizerJson`. It refuses another
`tokenizer_class`, `add_prefix_space`, and the `single_word` and `rstrip`
flags by name. Encoding is the path above with NFC on and the third shape,
`cased`:

The split is not `Qwen2Tokenizer`'s own pattern. Qwen's processor loads the
tokenizer with `fix_mistral_regex=True`, and `transformers` 4.57.3, the
version the package pins, applies that flag to any local checkpoint whose
`config.json` names a `transformers_version` after 4.57.2 and before 5.0,
whatever its model type: Qwen3-TTS's says 4.57.3, so its pre-tokenizer is
replaced by the case-seam pattern of
[cased.zig](../../inference/src/tokenizer/cased.zig) (checked by printing
the loaded processor's pre-tokenizer in the pinned venv, 2026-10-27; in
`transformers` 5.x the check returns before the replacement). Against
`Qwen2Tokenizer`'s pattern it cuts words at case seams (`McDonald` is `Mc`,
`Donald`; `iPhone` is `i`, `Phone`), has no contraction alternative (`'t`
is a prefix and a letter run instead: the same pieces for lowercase
contractions), lets a punctuation run absorb trailing `/`, and counts
combining marks in both letter classes. The category table has no case, so
"upper" is a letter that is not ASCII a–z and "lower" one that is not
ASCII A–Z: exact for ASCII and for caseless scripts; a word whose non-ASCII
capital is followed by ASCII capitals (`ÉCOLE`) splits after that capital,
where the reference keeps it whole. The unit test pins the reference's
pieces for 12 strings and that one difference; the gates
`qwen3-tts-*-trace-cpu` compare the whole rendered prompts' ids with the
trace's.

## Validation evidence

Default tests use a tiny synthetic GGUF and cover ownership after source release,
IDs/ranks/types, missing or malformed metadata, duplicates, invalid strings and
special IDs, exact limits, truncation, and allocation failures. BPE tests cover
all 256 bytes, partial UTF-8, ranks versus longest match, leftmost ties, changing
neighbors, exact work limits, decoding policy, and allocation failures. Unicode/encoder tests add
combining marks, supplementary categories, contractions, whitespace backtracking,
marker precedence, cross-piece merge prevention, shared budgets, and cleanup. No model or GPU
is required. An explicit check uses a pinned artifact, selecting its
expectations and fixture through the profile its template digest selects
(`qwen38`, `gemma4`, `gemma4_e`; a `muse_glimmer` file has no pinned facts
there and is refused with `UnsupportedProfile`):

```sh
zig build test-vocabulary -- \
  "$HOME/.nuclis/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_M.gguf"
```

The inference package also exposes `zig build test-vocabulary` independently
(the gates `qwen38-vocabulary`, `gemma4-e4b-vocabulary`, and
`laya-vocabulary` run it per pinned file). The helper
is separate from the shipped nuclis CLI; inspection and structural validation
do not automatically load the vocabulary.

The Laya checkpoint's directory selects the Hugging Face check instead,
with the fixture set its vocabulary size names. For the root set (gate
`laya-vocabulary`) that is all 50,368 ids and 50,009 merges, the marker
ids its `tokenizer_config.json` names, the 32 texts of `inference/src/models/fixtures/laya/tokens.json`
(accents composed and decomposed, Hangul jamo, composition exclusions, CJK,
emoji, code, whitespace runs, controls, every added-token kind), and every
text the 8 oracle requests of `requests.json` tokenized, found in their
recorded sequences. For the multilingual set (the archived multilingual
checkpoint, ungated) it is 256,000 ids, 580,604 merges, and 59
texts (those 32, then French, German, Spanish, Arabic, Hindi, Russian, and
Thai, code points outside the vocabulary for byte fallback, `<mask>` and
`[MASK]` in text, turn markers, HTML tags, tab and newline runs, a literal
`▁`, and spaces at every position) plus the 16 requests of
`fixtures/laya-multilingual/`. The fixtures come from the retired
`laya-reference.py [--subfolder multilingual]` (at
tag `v0.11.0`; the `laya` 0.3.20
package and its `tokenizers` 0.23.2). The NFC tables
pass every NFC column of UCD 17.0.0's `NormalizationTest.txt` whenever
`scripts/fixtures/tokenizer-nfc.py` has cached it.

The 2026-09-07 check loaded all 248,320 tokens and 247,587 merges and verified
the `qwen35` label, BOS/EOS/padding IDs, and six token IDs from the captured
fixtures. The extended check also matches six single-piece fixture cases (three
inputs captured in two modes), re-encodes all 116 distinct normal token pieces
observed in the fixtures, and decodes all 20 standalone and 20 prompt sequences
byte-for-byte. Full native encoding also matches every captured standalone
and prompt sequence in Debug and ReleaseSafe. This does not verify the file
checksum or establish correctness for inputs outside the tested cases. Artifact identity remains pinned in the [spec](../spec.md).
