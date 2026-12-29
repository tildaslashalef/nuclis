<!-- kind: reference -->
# Prompt profiles and tool calling

A prompt profile is a checkpoint's conversation convention: how messages,
reasoning, images, audio, and tool definitions become prompt text, which
tokens stop a turn, how generated tokens split into reasoning, answer, and
tool calls, and the checkpoint's recommended sampling. It lives in
`inference/src/text/profiles/`, beside the [tokenizer](tokenizer.md) and
[sampling](sampling.md), and owns no numerical architecture: a profile is
selected by the SHA-256 of the artifact's `tokenizer.chat_template`, never
by the model family, so a conversation is never interpreted with a template
the profile's fixtures did not verify.

## Code map

| File | Entry symbols | Role |
| --- | --- | --- |
| `inference/src/text/profiles/root.zig` | `Profile`, `forDocument`, `forTemplate`, `validate`, `Builder`, `Message`, `ToolCall`, `ToolDefinition`, `Effort`, `Limits`, `StreamMarkers` | the registry and the shared conversation types |
| `inference/src/text/profiles/stream.zig` | `Decoder`, `Markers`, `Tool`, `Channel`, `opensInReasoning`, `ParseTool`, `ParseToolWithTools` | incremental decoding of generated tokens |
| `inference/src/text/profiles/decision.zig` | `Question`, `Kind`, `Diagnostic`, `pythonJson` | the decision request shape (Laya) |
| `inference/src/families/qwen4/profile.zig` | `render`, `prefix`, `parseTool`, `parseToolWithTools`, `samplingDefaults` | Qwen4 |
| `inference/src/families/gemma4/profile.zig` | `render`, `renderWith`, `prefix`, `parseTool`, `samplingDefaults` | Gemma 4, MedGemma |
| `inference/src/families/gemma4/profile_e.zig` | `render`, `rewritesTurn` | the Gemma 4 E-series template |
| `inference/src/families/inkling2/profile.zig` | `render`, `prefix`, `parseTool`, `effortLevel` | Inkling 2 |
| `inference/src/families/laya/profile.zig` | the input contract | a decision model, outside the registry |
| `inference/src/events.zig` | `Event`, `ToolCall`, `ToolCut`, `CutReason` | what the decoder emits |

Each profile module exposes the same surface, read by `inline` dispatch
over `Profile`: `template_sha256`, `template_aliases`, `render`, `prefix`,
`samplingDefaults`, `efforts`, `stop_tokens`, `bos_token`, `reasoning`,
`stream_markers`, `image_placeholder`, `audio_placeholder` (optional),
`generation_prompts`, and `rewritesTurn`. Adding a profile is a tag in
`Profile` and its module; nothing else lists them.

## The registry

<!-- gen:profiles -->
| Profile | Template SHA-256 |
| --- | --- |
| `qwen4` | `50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78` |
| `gemma4` | `845f1ee48e39fc942fe190da9df6a1c5db229e17a96ea08966ad1c9274e73d1b` |
| `gemma4_e` | `241c50d86bdfe5e43307da87f559cd2416aacd67a8de46c15acc0105ef2200b7` |
| `inkling2` | `53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc` |
<!-- /gen -->

`profiles.forDocument(document)` hashes the header's template and returns
the profile whose digest or alias matches, or null; it reads only the
header, so `nuclis tokenize` can ask without building a model. A file
whose template no profile implements needs `--prompt-profile` (on
`generate`, `agent`, `bench`, and `tokenize`), which names a profile
explicitly. Every `template_aliases` list is empty.

| Profile | Stop tokens | BOS | Image / audio placeholder | Efforts |
| --- | --- | --- | --- | --- |
| `qwen4` | `<\|im_end\|>`, `<\|endoftext\|>` | none | `<\|image_pad\|>` / none | off, low, high, xhigh |
| `gemma4`, `gemma4_e` | `<turn\|>`, `<eos>`, `<\|tool_response>` | `<bos>` | `<\|image\|>` / `<\|audio\|>` | off, low, medium |
| `inkling2` | `<\|content_model_end_sampling\|>` | none | `<\|unused_200054\|>` / none | off, low, medium, high, xhigh |

## Rendering

`Profile.render(allocator, messages, tools, effort, limits)` returns owned
UTF-8 for a completion-ready conversation: one that ends with a user
message or a fully answered tool-result group. Every profile first calls
`profiles.validate`, so the shared rules cannot drift:

- at most 1,024 messages, 64 tools, 1 MiB of input, 2 MiB of output
  (`Limits`); bounds are `LimitExceeded`, never truncation;
- valid UTF-8 everywhere; tool names unique and nonempty; parameters a JSON
  object;
- system and developer messages only lead; `reasoning_content` only on
  assistant messages (`UnsupportedContent` otherwise);
- tool history as groups: each assistant message with calls is answered by
  one `.tool` message per call, in execution order, matched by the host's
  `tool_call_id`; orphans, duplicates, gaps, and interleaving are
  `InvalidConversation`.

`Effort` is shared (`off`, `low`, `medium`, `high`, `xhigh`); each profile
says what a value means. `Profile.efforts` lists the levels that render
distinctly and `nearestEffort` maps any other up to the next supported one
(Qwen4's `medium` renders as `high`).

| Profile | Reasoning in the prompt | Tool definitions | A call | A result |
| --- | --- | --- | --- | --- |
| `qwen4` | a synthetic system turn `Reasoning effort is set to <level>.`; `<think>…</think>`, kept in history | `# Tools` block with `<tools>` JSON in that system turn | `<tool_call>` `<function=NAME>` `<parameter=KEY>…</parameter>` `</function>` `</tool_call>` | its own `<\|im_start\|>tool` turn |
| `gemma4` | `<\|think\|>` switch; `<\|channel>thought\n…<channel\|>`, dropped from history once a user follows | `<\|tool>declaration:…<tool\|>` in the system turn | `<\|tool_call>call:NAME{key:…}<tool_call\|>`, strings between `<\|"\|>` | `<\|tool_response>response:NAME{value:…}<tool_response\|>` in the same model turn |
| `inkling2` | `Thinking effort level: <0…1>` system message; `<\|message_model\|><\|content_thinking\|>` segments | a `tool_declare` system message, one compact JSON array, keys sorted | `<\|message_model\|>NAME<\|content_invoke_tool_json\|>{"name":…,"args":{…}}` | a `<\|message_tool\|>NAME` message |

`Profile.prefix` is the render's byte prefix for the system messages and
tools alone, without a generation prompt: what a session primes before the
first user message. `promptEnd(full)` finds where a render stops being
conversation and becomes the generation prompt, so the next turn's render
starts with `full[0..end]`; `rewritesTurn(effort)` says whether the history
render of a generated answer differs from what its generation consumed
(Qwen4 and Inkling 2: never; Gemma 4: always; Gemma 4 E-series: only with
thinking on). The [session](session.md) and its prefix cache read both.

### Content is data

`Builder.add` writes the template's own text; `Builder.addLiteral` writes
content the conversation supplied. With `Limits.literal_marks` set, which
every render the engine encodes sets, content is framed by
`tokenizer.literal_open` and `literal_close`, so no system, user, or tool
text can spell a control token
([tokenizer.md § Literal spans](tokenizer.md#literal-spans)). The fixtures
compare unframed bytes. A tool name or quoted argument that carries one of
the template's markers is refused, and the assistant's own past text loses
them on re-render.

### Gemma 4 E-series

`gemma4_e` is the `gemma4` profile with one rendered difference read from
the two templates' diff: with thinking off, the generation prompt opens no
empty thought channel (`renderWith(.{ .empty_thought_when_off = false })`).
Turns, tools, reasoning markers, stop tokens, and sampling are Gemma 4's.

## Streaming decode and tool calls

Native tool-call conversion belongs here; executing a call belongs to the
agent ([app/agent.md](../app/agent.md)). `Profile.decoder(allocator,
vocabulary, effort, prompt)` (and `Profile.decoderWithTools`, which passes
the offered `ToolDefinition`s for schema-aware parsing) resolves the
profile's `stream_markers` to ids once per completion and returns a
`stream.Decoder`; `feed(token, piece, sink)` turns each generated token into
`Event`s, and `end(outcome, sink)` flushes and emits the single `stop`.

- **Recognized by id.** A marker spelled with ordinary tokens is ordinary
  text; any token that is neither `normal` nor `byte` is structure, never
  shown (`Markers.isHidden`).
- **Two grammars.** The bracket grammar (Qwen4, Gemma 4) has reasoning
  open and close tokens and tool brackets. The channel grammar (Inkling 2)
  is a run of messages `HEADER<content-type>BODY<|end_message|>`, where
  `<|content_thinking|>` and `<|content_invoke_tool_json|>` route the body;
  a header over 256 bytes is released as answer text.
- **Start state.** A completion starts in reasoning only when the prompt's
  last reasoning control is the opening one (`opensInReasoning`) and the
  effort is not `off`.
- **Calls.** Body pieces collect between the brackets with `tool_progress`
  every 64 bytes; the close parses them with the profile's `parseTool` (or
  `parseToolWithTools` where supplied: Qwen4 keeps parameters whose schema
  declares `"type": "string"` verbatim as JSON strings instead of parsing
  embedded JSON literals, preserving both file formatting and incremental
  KV-cache byte parity) into one `tool_call` whose `arguments` is a complete
  JSON object. A body that
  does not parse is a `tool_cut` with a `CutReason`, the profile's
  diagnosis, and its one-line `cut_hint`. Qwen4 and Gemma 4 set
  `tool_unparsed = .cut`: their brackets are control tokens, so a refused
  body is no answer text either. A call open at EOS is parsed as if closed
  (under the channel grammar a tool body ends with the turn); at any other
  stop it is cut.
- **Reasoning budget.** `cutToken(reasoning, budget)` returns the token
  that closes reasoning once the budget is spent, waiting up to
  `min(64, budget / 4)` tokens for a sentence or line boundary (exact below
  32), and writing the newline the history render puts before the close,
  so the next turn continues the session instead of rewriting it.
- **UTF-8.** Repair is local to each channel; a partial scalar never
  crosses a control token. Scratch is reused per piece.

## Sampling defaults

`Profile.samplingDefaults(effort)` returns the checkpoint's recommended
`sampling.Options`; `samplingOptions(effort, overrides)` applies the
caller's per-option overrides. The values are in
[sampling.md § Profile defaults](sampling.md#profile-defaults).

## Decision requests

Laya answers questions rather than conversations: `decision.zig` holds the
request's `Question` and `Kind` and writes structured values as Python's
`json.dumps` text, which the model read in training; Laya's own
`profile.zig` parses a question definition into a `Question`
([models/laya.md](../models/laya.md)).

## Evidence and reproduction

Each profile is pinned by fixtures written from its template, under its
family's `fixtures/`:

| Profile | Fixtures |
| --- | --- |
| `qwen4` | `qwen4-text.json`, `qwen4-tools.json`, `qwen4-media.json` |
| `gemma4` | `gemma4-text.json`, `gemma4-tools.json` |
| `gemma4_e` | `gemma4_e-text.json` (14 cases, `<bos>` prepended) |
| `inkling2` | `inkling2-text.json`, `inkling2-tools.json`, `inkling2-media.json` |

- **Unit tests** (`zig build test`) embed each fixture, assert its
  `template_sha256` equals the profile's, and render every case byte for
  byte; they cover `validate`'s refusals, `prefix` as a byte prefix of
  `render`, `promptEnd`, tool rendering and `parseTool` round trips,
  allocation failure (`alloc_check`), and the decoder's events over
  scripted token streams. `root.zig` and `stream.zig` carry fuzz tests of
  hostile conversations and token streams (`make fuzz`).
- **Token ids**: `verify-harness vocabulary MODEL` encodes every fixture
  prompt with the artifact's vocabulary and compares the captured ids
  (`qwen4-exact-vocabulary`, `gemma4-exact-vocabulary`,
  `inkling2-exact-vocabulary`).
- **End to end**: `nuclis tokenize --prompt 'Hi' --think off` shows the
  rendered prompt's ids for the file's profile.

A template revision joins `template_aliases` only with the evidence that it
renders every fixture case identically; a revision that differs needs its
own profile.

## Key decisions

- **Keyed by template digest.** Architecture says nothing about the
  conversation format; an unknown template is refused, not approximated.
- **Shared validation, per-template rendering.** One `validate` holds the
  conversation rules; modules hold only what their template does.
- **Tool calls decoded by token id, at the profile boundary.** The agent
  and the server see one `ToolCall` shape with JSON arguments, whatever the
  wire syntax.
- **Cut, never guess.** A malformed or truncated call is reported with a
  reason and a hint, never executed and never shown as answer text.
- **Sampling defaults are the checkpoint's.** The shared sampler is
  neutral; the profile carries the model card's settings.
