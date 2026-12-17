<!-- kind: guide -->
# Text, decisions, and embeddings over HTTP

The text routes of `nuclis serve`: OpenAI's chat completions for the
language models, TypeSafe's Jev protocol for the decision model, and
OpenAI's embeddings call. Start the server, its memory budget, its
conventions, `GET /v1/models`, and the error body are in
[the API guide](api.md); speech and transcription are in
[the audio routes](api-audio.md). Every example below assumes
`nuclis serve` on its default address, `127.0.0.1:9000`.

| Route | Models | Default |
| --- | --- | --- |
| `POST /v1/chat/completions` | `inkling-2-mini`, `qwen4-35b-a3b`, `gemma-4-e4b-qat`, `medgemma-2-e4b` | `engine.model` (`inkling-2-mini`) |
| `POST /v1/decisions`, `POST /v1/systemone` | `laya` | `decide.model` (`laya`) |
| `POST /v1/embeddings` | `embeddinggemma-2` | `embed.model` (`embeddinggemma-2`) |

A request names its model by registry entry or catalogue name, never a
path ([per-kind defaults](configuration.md#per-kind-defaults)). A model
opens on its first request and counts against the server's
[memory budget](api.md#memory). Every route answers a failure with the
shared body of [errors](api.md#errors).

## Chat completions

`POST /v1/chat/completions` is OpenAI's Chat Completions. A program
written against an OpenAI SDK, or an agent configured for an
OpenAI-compatible server, works with the base URL
`http://127.0.0.1:9000/v1` and any API key.

```sh
curl -s localhost:9000/v1/chat/completions -d '{
  "model": "inkling-2-mini",
  "messages": [{"role": "user", "content": "Name a prime number above 50."}],
  "reasoning_effort": "none"
}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="nuclis")
stream = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain a KV cache in two sentences."}],
    reasoning_effort="low",
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

One language model is open at a time. It opens with the settings
`nuclis agent` resolves for the same name (context window, attention cache
precision, speculative decoding, `agent.think`, `agent.thinking_budget`),
so a served conversation runs as the agent would run it. A request naming
another model closes the open one and pays the load.

### The request

| Field | In nuclis |
| --- | --- |
| `model` | a language model's registry entry or catalogue name. Absent: the open model, else `engine.model` |
| `messages` | 1 to 1,024 messages; roles `system`, `developer`, `user`, `assistant`, `tool`. `content` is a string, null (an assistant turn of calls only), or a list of `text`, `image_url`, and `input_audio` parts; images and audio go on user messages only |
| assistant `reasoning_content` | the turn's reasoning, given back as it was returned (`reasoning` is read too); the model's template keeps or drops it |
| assistant `tool_calls`, tool `tool_call_id` | earlier calls and their results; a result must answer an earlier call |
| `tools` | at most 64; `{"type": "function", "function": {name, description, parameters}}`, rendered by the model's own template. With hosted web tools on, also the [hosted types](#hosted-web-tools) |
| `tool_choice` | `auto` (the default) or `none`, which renders no tools |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` (`max` reads as `xhigh`), mapped to the model's nearest level. `minimal` is `low` with its reasoning closed at half of `agent.thinking_budget`. Absent: `agent.think` |
| `max_completion_tokens`, `max_tokens` | the output budget, reasoning included; absent, the model's `max_tokens` setting. Above 16,384 it is capped, and the window caps it further |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | each overrides one option of the model's sampling; `temperature: 0` is greedy |
| `seed` | the sampler's seed for this request |
| `stream`, `stream_options.include_usage` | server-sent events instead of one body ([streaming](#streaming)) |
| `nuclis_web_text` | `true`: each finished hosted call reports what the model read ([hosted web tools](#hosted-web-tools)) |

Accepted and ignored, because they change nothing here: `user`, `store`,
`metadata`, `prompt_cache_key`, `service_tier`, `parallel_tool_calls`,
`n: 1`, `logprobs: false`, `frequency_penalty: 0`, an empty `stop`.

### Images and audio

An `image_url` part carries a base64 data URL
(`data:image/png;base64,…`); the server fetches no URL. An `input_audio`
part is `{"type": "input_audio", "input_audio": {"data": "<base64>",
"format": "wav"}}`, with `format` one of `wav`, `mp3`, `aiff`, `flac`, or
`m4a` (the decoder reads the bytes; the name is checked, not trusted).

- A request carries at most 8 images and 8 clips, each at most 16 MiB
  encoded; a clip is at most 30 s (`400 input_too_long`, never cut). The
  route's body limit is 32 MiB.
- Images need the model's projector:
  `nuclis model pull <name> --with mmproj` fetches it
  (`400 images_unsupported` until then).
- Audio is heard by the E4B models, `gemma-4-e4b-qat` and
  `medgemma-2-e4b`, with the projector pulled; another model answers
  `400 audio_unsupported`, and a clip that does not decode
  `400 invalid_audio`.
- The model reads a message's images, then its clips, then its text
  ([Gemma 4 § Images and audio](../models/gemma4.md#images-and-audio)).

### What is refused

`400 unsupported_feature`, with `param` naming the field, for what would
change the result and cannot be honoured:

| Field | Why |
| --- | --- |
| `response_format` other than `text`; `tool_choice` `required` or a named function | they need constrained decoding, which the sampler does not have |
| `n` above 1, `logprobs: true`, `top_logprobs` | one choice per request; log probabilities are not returned |
| a non-empty `stop`, `logit_bias`, `frequency_penalty` other than 0 | the model's own end of turn stops it; `presence_penalty` and `repetition_penalty` are the penalties |
| `audio`, `prediction`, `modalities` beyond `text` | text is the only output |
| a part type other than `text`, `image_url`, `input_audio`; an audio format outside the five; an image URL that is not a data URL | text, images, and audio in, by value |
| a hosted web tool type while hosted tools are off | the server runs no web tools unless configured to |

A function named like a hosted tool the request also enables is
`400 invalid_request`: the calls would be ambiguous.

### The response

`message.content` is the answer, null when the turn is only calls;
`message.reasoning_content` the reasoning, when there was any;
`message.tool_calls` the calls, each with a fresh `call_` id and its
`arguments` a JSON object as text. `finish_reason` is `tool_calls` when
the turn made calls, `length` when it reached the output budget or the
window, `no_answer` when hosted calls ran and the model ended its turn
without a word, `stop` otherwise. `usage.prompt_tokens` is the whole
rendered conversation, `completion_tokens` everything generated
(`completion_tokens_details.reasoning_tokens` of it reasoning), and
`prompt_tokens_details.cached_tokens` the prompt reused from a kept state.

A tool call the model writes and that does not parse is a
`500 malformed_tool_call`: nothing ran, and a retry usually succeeds.
Tool-call encoding and streaming decode belong to the model's profile
([profiles § Streaming decode and tool calls](../engine/profiles.md#streaming-decode-and-tool-calls)).

### Streaming

With `"stream": true` the answer is `text/event-stream`: one `data:` line
per `chat.completion.chunk`, then `data: [DONE]`.

- The first chunk carries `delta.role`. Then each piece of reasoning is a
  `delta.reasoning_content` and each piece of the answer a
  `delta.content`, as the model writes them; a character split across
  tokens is held until it is whole.
- Each tool call is one chunk with `delta.tool_calls[{index, id, type,
  function{name, arguments}}]`, its arguments whole.
- The last choice chunk carries `finish_reason`; with
  `stream_options.include_usage`, one more chunk with no choices carries
  the usage.
- The status and headers go out at once, before the request waits for the
  GPU. A stream silent for 10 s gets an SSE comment saying where the
  request stands (`: queued`, `: prefill 4096/6635`, `: generating 812`),
  so a client's idle timeout does not fire during a long prefill.
- An error after the stream began (the model fails, or the request waited
  `serve.timeout` without reaching the GPU) is one
  `data: {"error": {…}}` line, and the stream ends.

A client that closes the connection stops its request, streamed or not:
the model stops at its next step, a request still queued leaves the queue,
and the server's log line says `cancelled`.

### Conversations and the cache

A client sends the whole conversation every request; no response id
carries state. The model's state is reused anyway, through the same
completer the agent uses: the server continues the session it holds when
the new conversation extends what it last consumed, otherwise restores the
longest earlier state it kept (at the end of an answer, or of a system
prompt of 64 tokens or more, within `cache.memory_bytes`), and prefills
only the rest. Images and clips count by their bytes, so a conversation
resent with the same media reuses its state. Changing the model empties
the cache. `usage.prompt_tokens_details.cached_tokens` reports the reuse.

Decisions, embeddings, and speech do not wait for a running generation:
their passes run between its steps (after each token, after each prefill
chunk).

### Hosted web tools

With hosted tools on (`serve.web` with `web.url`, or
`nuclis serve --web-url <url>`; `nuclis serve --no-web` turns them off,
[configuration § Web tools](configuration.md#web-tools)), a request may
list `{"type": "web_search"}`, `{"type": "web_fetch"}`, and
`{"type": "web_context"}` among its tools. They render through the
model's template with the definitions the agent uses, and the server runs
their calls itself.

```json
{"model": "gemma-4-e4b-qat",
 "messages": [{"role": "user", "content": "What does PEP 8 say about line length?"}],
 "tools": [{"type": "web_search"}, {"type": "web_fetch"}]}
```

- `web_search` (`query`, optional `freshness`: `day`, `week`, `month`,
  `year`) returns at most 8 results, each a title, URL, and snippet.
  `web_fetch` (`url`, optional `offset` or `question`) reads one page or
  PDF as Markdown, 16,000 characters at a time, or only the parts that
  answer `question`. `web_context` (`query`, optional `freshness`) returns
  passages from several pages that answer the question, each under its
  page's title and URL.
- `web_context` needs a search service that offers it; on one without
  it, the call's result says so and the model goes on.
- One request makes at most 6 billed calls (uncached searches, contexts,
  and fetches with a `question`); the next one answers that the budget is
  spent, without reaching the service.
- A completion whose calls are all hosted is not returned: the server
  runs them, appends the results, and completes again, up to 6
  completions per request; the last runs without the web tools, so it
  answers from what it has. When a completion also calls one of the
  request's functions, its hosted calls run and the function calls are
  returned as usual (`finish_reason: "tool_calls"`).
- A call to a web tool the request did not enable (and defines no
  function of that name) is answered as a failed result, never returned.
- The client never sees the hosted calls as messages, so the server keeps
  them: when a later request resends the assistant message a request
  returned, after the same conversation, the hosted rounds are put back in
  front of it, so the prompt matches what the model processed and its
  state stays reusable. It keeps the last 64 such exchanges, up to 8 MiB,
  for an hour.
- Each hosted call is reported in `message.nuclis_web_calls`, an extension
  OpenAI clients ignore: `name`, `arguments`, `summary` (`8 results`, or
  the failure's sentence), and `is_error`. Streamed, each call is two
  chunks whose `delta.nuclis_web_calls` entry carries its `index` and a
  `status`: `started` as it is about to run, then `finished` with the
  outcome. With `"nuclis_web_text": true`, each finished entry adds
  `text`, what the model read; the request log never holds it.

  ```json
  {"delta": {"nuclis_web_calls": [{"index": 0, "status": "started", "name": "web_search", "arguments": "{\"query\":\"PEP 8 line length\"}"}]}}
  {"delta": {"nuclis_web_calls": [{"index": 0, "status": "finished", "name": "web_search", "arguments": "{\"query\":\"PEP 8 line length\"}", "summary": "8 results", "is_error": false}]}}
  ```

- A round after hosted calls that ends with no text and no call runs once
  more on the same prompt (a `seed` moves on by one); still empty, the
  `finish_reason` is `no_answer`. A round whose only call does not parse
  runs once more the same way while no answer text has reached the client.
- The usage counts every completion of the request.

## Decisions

The decision routes speak TypeSafe's Jev protocol, so a client written for
`api.typesafe.ai` switches by changing its base URL. The decision model,
`laya` ([Laya](../models/laya.md)), answers typed questions about a
**state**: text, or any JSON (an object, a record, a conversation as a
list). Each question is answered on its own; nothing is generated.

A request names its model by registry entry (kind `decision`) or
catalogue name; absent, `decide.model`. A TypeSafe id (`jev-latest`,
`jev-1.13.0`, any `jev-…`) means the default decision model unless the
registry has an entry by that exact name. The server keeps at most two
decision models open. Request failures here are `422`, with codes such as
`invalid_request`, `model_not_found`, `request_too_large`, and
`images_unsupported` (Laya reads no images; a non-empty `images` is
refused rather than ignored).

### Questions and answers

`questions` maps an id to `{"type", "instructions", "criteria"}`;
`instructions` is required. `instructions` and every criterion may be a
string, an object, or an array (structured values are rendered as JSON
text for the model).

| Type | `criteria` | Answer fields |
| --- | --- | --- |
| `noul` | optional `{"true": …, "false": …}`, what a yes and a no mean; `labels` (`{"false": …, "true": …}`) rewords the answer | `type`, `noul`: P(yes), 0 to 1 |
| `choice` | an object, option → description (or `null`), or a list of option names | `type`, `choice` (the most probable option), `probabilities` (option → p), `confidence` |
| `score` | a list of level descriptions, level 0 first | `type`, `score` (Σ level × p, may fall between levels), `legend` (level → description), `probabilities` (level → p), `confidence` |

`confidence` is 1 − H(p)/ln k: 1 for a certain answer, 0 for a uniform
one. Numbers are rounded to 4 places. A request holds at most 32
questions of at most 255 options each. A state longer than the model's
512-token sequence (the question and options included) is cut, a list
state at its start and any other at its end, and flagged `truncated`
([Laya § Calibration and answers](../models/laya.md#calibration-and-answers)).

### `POST /v1/systemone`

TypeSafe's Jev call: one `state`, Jev's answers, nothing else.

```sh
curl -s localhost:9000/v1/systemone -d '{
  "model": "jev-latest",
  "state": "Help! My payouts have been failing for 3 days.",
  "questions": {
    "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
    "frustration": {"type": "score", "instructions": "How frustrated is the customer?",
                    "criteria": ["Calm", "Frustrated", "Very angry"]}
  }
}'
```

The response is `model` (the nuclis model that answered), `answers` (one
per question id, exactly Jev's fields), and `usage`: `input_tokens` is
what the model read over every question's sequence, `output_tokens` is
always 0. A body with `states` is refused; use `POST /v1/decisions`.

### `POST /v1/decisions`

The nuclis call: one state or many, and everything the model computed.
The body is what `nuclis decide --request` reads, and the response is what
`nuclis decide --json` writes for it, timings aside.

```sh
curl -s 'localhost:9000/v1/decisions?explain=1' -d '{
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "invoices, refunds", "technical": "bugs, outages"}}
  },
  "states": ["I was charged twice!", {"customer": "acme", "error": "500 on checkout"}]
}'
```

The request holds `questions` and exactly one of `state` or `states` (a
non-empty list, at most 64); `model` as above. `?explain=1` adds
`sequence_tokens` and `state_kept` to each answer's `nuclis` object.

| Response field | |
| --- | --- |
| `schema_version` | 1; a breaking change to this body raises it |
| `model`, `repo`, `revision` | the model as the request named it, and the Hub repository and commit its weights came from (null for a local directory) |
| `timings_ms` | `load` (opening the model for this request; 0 when it was open), `tokenize`, `encode` (the GPU pass this request ran in, shared when batched) |
| `results` | one per state, in order: a Jev response (`answers`, `usage`) plus `nuclis`: `state` (a label, `state[i]`), `state_tokens`, `truncated` |
| `answers.<id>.nuclis` | `answer_confidence` (the top probability), `logits` (one per option, in order), `temperature` (applied before the softmax), `bucket` (the temperature's bucket) |

### Batching

Requests run on the GPU one pass at a time. Decision requests that wait
together share a pass: when the GPU frees, the server takes the oldest
waiting request's model and every request waiting for that model, in
arrival order, while their sequences fit one pass of 2,048 tokens. A
request is never split, and the first always runs. There is no waiting
window, so a lone request starts at once. A sequence's answer does not
depend on what shares its pass: batching changes timing, never answers.
At most 64 decision requests wait at once; one more is `529 busy`.

## Embeddings

`POST /v1/embeddings` is OpenAI's embeddings call for `embeddinggemma-2`
([EmbeddingGemma](../models/embeddinggemma.md)): one unit vector per
input, in input order. OpenAI's SDKs work unchanged; in Python, with the
`client` of the chat example:

```sh
curl -s localhost:9000/v1/embeddings -d '{"input": "how do auroras form?", "task": "search_query"}'
```

```python
r = client.embeddings.create(model="embeddinggemma-2", input=["a cat", "a kitten"],
                             dimensions=256, extra_body={"task": "similarity"})
```

### The embeddings request

| Field | Meaning |
| --- | --- |
| `model` | an embedding model's registry entry or catalogue name; absent, `embed.model` |
| `input` | a string, or a list of at most 2,048 items, each a string or a list of content parts: `{"type": "text", "text": …}`, `{"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}}` (a data URL or bare base64), `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`. Each item gives one vector; its parts are read in order, in one pass |
| `dimensions` | `768` (the default), `512`, `256`, or `128`: the vector's leading values, renormalized (the widths the model is trained for) |
| `encoding_format` | `float` (the default) or `base64`, the vector's little-endian f32 bytes |
| `task` | nuclis's: what the vectors are for. Absent, text is embedded exactly as given. `search_query`, `question_answering`, `fact_checking`, `code_retrieval`, `classification`, `clustering`, and `similarity` open each input with the model's `task: … \| query: ` prefix; `document` opens it with `title: … \| text: ` |
| `title` | nuclis's: a document's title, with `"task": "document"` only |
| `truncate` | nuclis's: `true` cuts an input over 8,192 tokens at its end instead of refusing it, and a clip over 30 s to its first 30 s; an image or clip the cut would split is dropped whole |
| `image_tokens` | nuclis's: soft tokens per image, `70`, `140`, `280` (the default), `560`, or `1120`; more is finer and slower, and changes the vector |
| `user` | accepted and ignored |

For retrieval, embed the corpus with `"task": "document"` and the queries
with `"task": "search_query"`: the two are trained to meet
([EmbeddingGemma § Tokenizer and task prefixes](../models/embeddinggemma.md#tokenizer-and-task-prefixes)).

Images (PNG, JPEG, HEIC, WebP, TIFF, GIF, BMP) and clips (`wav`, `mp3`,
`aiff`, `flac`, `m4a`) need the model's projector,
`nuclis model pull embeddinggemma-2 --with mmproj`, and the macOS build.
The route's body limit is 32 MiB.

### What an embedding request may not carry

- **Token arrays** (`[1, 2, 3]` or `[[1, 2], [3]]`):
  `400 unsupported_feature`. They would be another model's vocabulary;
  send text. LangChain's `OpenAIEmbeddings` sends them by default; set
  `check_embedding_ctx_length=False`.
- **An image by URL** (`https://…`), an audio format outside the five,
  or media without the projector: `400 unsupported_feature`.
- **Media that do not decode**: `400 invalid_image` or
  `400 invalid_audio`, naming the input.
- **An input over 8,192 tokens or a clip over 30 s** without `truncate`:
  `400 input_too_long`, with the input's index.
- **Other widths**: `400 unsupported_feature`.

### The embeddings response

```json
{"object": "list",
 "data": [{"object": "embedding", "index": 0, "embedding": [0.014093, -0.0013, …]}],
 "model": "embeddinggemma-2",
 "usage": {"prompt_tokens": 25, "total_tokens": 25},
 "nuclis": {"space": "embeddinggemma-2@6f1bd4ac6c5d/768", "dimensions": 768, "task": "search_query",
            "image_tokens": null, "tokens": [25], "truncated": [],
            "timings_ms": {"load": 0.0, "tokenize": 0.3, "embed": 58.9}}}
```

- A `float` value is the shortest decimal that reads back to the same
  f32; `base64` carries those bits exactly.
- `usage` counts every token the model read, each input's framing
  included.
- `space` names where the vectors live: the model, the first 12 hex digits
  of its file's SHA-256, and the width. Vectors compare only within one
  space; store it beside them.
- `image_tokens` is the image budget when the request held an image, else
  null; `tokens` is each input's token count, `truncated` the indexes of
  the inputs that were cut, `timings_ms` the open, the tokenizing and
  media encoding, and the passes the request was in.

### Passes

Embedding requests share GPU passes of at most 2,048 rows. When the GPU
frees, the server takes the oldest waiting request's model and fills a
pass with the inputs of every request waiting for it, in arrival order; a
request whose inputs do not fit continues in the next pass, ahead of later
ones, and an input longer than a pass runs alone. A pass runs between a
chat generation's steps, so a generation and an indexing job share the
GPU. A vector does not depend on what shares its pass. One embedding model
is open at a time; at most 64 requests wait at once, and one more is
`529 busy`.
