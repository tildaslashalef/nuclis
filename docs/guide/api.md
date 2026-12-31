<!-- kind: guide -->
# The nuclis API

`nuclis serve` runs a local HTTP/1.1 and WebSocket server on
`http://127.0.0.1:9000/v1` (by default). Every route follows a protocol
clients already speak — OpenAI's Chat Completions, Embeddings, and Audio
calls, plus TypeSafe's Jev decision protocol — so any agent, editor, or SDK
integrates locally by pointing its base URL at `http://127.0.0.1:9000/v1`
with any non-empty API key.

**Quick checklist for integrators:**
1. Query `GET /v1/models` to discover installed models (`present: true`),
   exact ids, modalities, and valid `options`.
2. Send the full message list on every `/v1/chat/completions` turn (prefix
   caching reuses session state automatically).
3. Treat `error.code` as stable for branching and retry HTTP `529` (`busy` /
   `timeout`) with backoff.

How the server is built internally is in [the server reference](../app/server.md).

## Route map

| Service | Route | Compatible format | Default model | Jump to |
| --- | --- | --- | --- | --- |
| **Chat & coding** | `POST /v1/chat/completions` | OpenAI Chat Completions | `engine.model` (`inkling-2-mini`) | [Chat completions](#chat-completions) |
| **Decisions** | `POST /v1/systemone`, `POST /v1/decisions` | TypeSafe Jev / nuclis | `decide.model` (`laya`) | [Decisions](#decisions) |
| **Embeddings** | `POST /v1/embeddings` | OpenAI Embeddings | `embed.model` (`embeddinggemma-2`) | [Embeddings](#embeddings) |
| **Speech** | `POST /v1/audio/speech` | OpenAI Audio Speech | `speech.model` (`qwen3-tts-1.7b-customvoice`) | [Speech](#speech) |
| **Saved voices** | `POST`, `GET`, `DELETE /v1/audio/voices[/{name}]` | OpenAI Voices | Qwen3-TTS Base | [Voices](#voices) |
| **File transcription** | `POST /v1/audio/transcriptions` | OpenAI Transcriptions | `transcribe.model` (`nemotron-asr-0.6b`) | [Transcription from a file](#transcription-from-a-file) |
| **Live transcription** | `GET /v1/audio/transcriptions/stream` | WebSocket (RFC 6455) | `transcribe.model` (`nemotron-asr-0.6b`) | [Live transcription](#live-transcription) |
| **Model list** | `GET /v1/models`, `GET /v1/models/{id}` | OpenAI Models | all kinds | [`GET /v1/models`](#get-v1models) |
| **Server health** | `GET /v1/health` | nuclis | — | [`GET /v1/health`](#get-v1health) |

Every example below assumes `nuclis serve` on its default address,
`127.0.0.1:9000`. A request names its model by catalogue or registry name,
never a file path ([per-kind defaults](configuration.md#per-kind-defaults)).

## Running the server

```sh
nuclis serve                                       # http://127.0.0.1:9000/v1, models open on first request
nuclis serve --model laya --model qwen4-35b-a3b    # open two models before listening
```

| Option | Meaning |
| --- | --- |
| `--host <ip>` | address to listen on: an IP literal or `localhost`; default `serve.host` (`127.0.0.1`). Beyond loopback prints a warning ([trust](#who-may-use-the-server)) |
| `--port <n>` | default `serve.port` (`9000`) |
| `--model <name>` | model opened before listening, of any kind, by catalogue or registry name; repeatable. Without it, each model opens on its first request |
| `--pin <name>` | model opened at start that the memory budget never closes; repeatable, at most 8; replaces `serve.pin` |
| `--memory <GiB>` | combined budget for all open models; default `serve.memory_bytes` |
| `--backend cpu\|metal` | execution backend; default `metal` in a Metal build |
| `--quiet` | suppress per-request stdout lines (`serve.log: false`); request log file is unaffected |
| `--timeout <s>` | max wait for the GPU before `529 timeout`; default `serve.timeout` (`300`) |
| `--web-url <url>`, `--no-web` | configure or disable hosted web tools for this run ([configuration](configuration.md#web-tools)) |

Settings in `~/.nuclis/nuclis.json` hold defaults (`nuclis config set serve.port 8080`);
CLI flags override them for one run.

Ctrl-C stops the server gracefully: it stops accepting connections, waits up
to 10 s for running decisions, stops file transcription after the current
chunk (`503 shutting_down`), closes connections, and exits 0. A second
Ctrl-C exits immediately.

### Memory

Every open model counts against one unified budget: by default physical
memory minus a third, keeping at most 16 GiB free for the OS (32 GiB on a
48 GB machine). A model counts its files and device buffers; a language
model also counts its attention cache, active drafter, image projector once
used, and saved prefix states (`cache.memory_bytes`). Per-request buffers
(uploads, live sessions) are not counted.

The server keeps at most two decision models and two transcription models
open, and one model of each other kind (so Nemotron ASR and Cohere Transcribe
can stay open side by side). Before opening a new model, least-recently-used
models close until it fits; an in-use model is never closed (the waiting
request queues). A model exceeding the whole budget returns `model_too_large`.

**Pinned models** (`--pin`, `serve.pin`) open at start and are never evicted
for budget, so a voice stack stays warm:

```sh
nuclis serve --pin gemma-4-e4b-qat --pin qwen3-tts-1.7b-customvoice --pin nemotron-asr-0.6b
```

A request naming another model of the same kind still replaces the pinned
one in its slot. `GET /v1/models` reports each model's `memory_bytes` before
it opens, and `GET /v1/health` reports resident usage.

### Who may use the server

`nuclis serve` has no authentication. It binds loopback by default; any
client that can reach it may call every route and select any catalogue or
registry model (never an arbitrary path). Bind beyond loopback only on a
trusted network, or put an authenticating reverse proxy in front of it. The
server reads no client-named files and writes only its request log.

## Conventions and errors

- Every route lives under `/v1`. Bodies are UTF-8 JSON
  (`content-type: application/json`), except multipart uploads (voices, file
  transcription) and audio streams.
- HTTP/1.1 keep-alive is supported (sequential per connection, no pipelining).
- `authorization` and other unknown headers are accepted and ignored.
- Every response carries `x-request-id` (UUIDv7); a client's
  `X-Client-Request-Id` (printable ASCII, at most 128 bytes) is echoed and logged.

| Host limit | Value | Past it |
| --- | --- | --- |
| request line and headers | 16 KiB | `431 headers_too_large`, connection closed |
| request body | 4 MiB; 32 MiB for chat/embeddings/voices; `serve.transcription_bytes` (256 MiB) for files | `413 payload_too_large`, connection closed |
| open connections / GPU queue | 64 each | `529 busy` |
| header timeout / body & write stall | 10 s / 30 s | connection closed |
| GPU queue wait | `serve.timeout` (300 s) | `529 timeout`; a started pass always finishes |

All host constants are listed in [the spec](../spec.md#8-host-limits).

### Errors

Every error returns one JSON envelope:

```json
{"error": {"code": "model_not_found", "message": "qwen4-35b-a3b: not pulled (nuclis model pull qwen4-35b-a3b)", "type": "invalid_request_error", "param": "model"}}
```

`code` is stable for branching; `message` is human-readable; `type`
(`invalid_request_error` for 4xx, `server_error` otherwise) and `param`
match OpenAI's SDKs. Decision routes return `422` for validation failures
(TypeSafe convention); OpenAI-shaped routes return `400`. Both return `529`
under load for backoff retry.

| Status | Code | When |
| --- | --- | --- |
| 400 | `bad_request` | malformed HTTP request line or header; connection closes |
| 404 | `not_found` | unknown path |
| 405 | `method_not_allowed` | wrong method (`HEAD` answered as `GET`) |
| 413 | `payload_too_large` | body exceeds the route's limit |
| 415 | `unsupported_encoding` | compressed body (`content-encoding`) |
| 400 or 422 | `invalid_json`, `invalid_request` | bad JSON or malformed field (`param` names it) |
| 404 or 422 | `model_not_found` | `model` names nothing pulled |
| 400 or 422 | `model_too_large` | model exceeds the memory budget |
| 431 | `headers_too_large` | request head exceeds 16 KiB |
| 500 | `model_failed`, `internal` | model failed to open or run, or server fault |
| 503 | `shutting_down` | server is stopping |
| 529 | `busy`, `timeout` | queue/connections full, memory held by running work, or `serve.timeout` reached |

## Chat completions

`POST /v1/chat/completions` implements OpenAI Chat Completions for
`qwen4-35b-a3b` (default), `inkling-2-mini`, `gemma-4-e4b-qat`, and
`medgemma-2-e4b`. Any OpenAI SDK or compatible coding agent works by setting
`base_url="http://127.0.0.1:9000/v1"` and any non-empty API key.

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

One language model is open at a time, using the same resolved settings as
`nuclis agent` (context window, KV precision, drafter, `agent.think`,
`agent.thinking_budget`). Naming a different chat model closes the current
one and loads the new one.

### Chat request fields

| Field | In nuclis |
| --- | --- |
| `model` | catalogue or registry language model. Absent: the open model, else `engine.model` |
| `messages` | 1 to 1,024 messages (`system`, `developer`, `user`, `assistant`, `tool`). `content` is a string, null (assistant calls only), or a list of `text`, `image_url`, and `input_audio` parts (media on user messages only) |
| `reasoning_content` | assistant reasoning passed back (`reasoning` also accepted); kept or dropped per template |
| `tool_calls`, `tool_call_id` | prior calls and results; each tool result must match an earlier call |
| `tools` | at most 64 function tools (`{type: "function", function: {name, description, parameters}}`) plus [hosted web types](#hosted-web-tools) when enabled |
| `tool_choice` | `auto` (default) or `none` (omits tools) |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` (`max` aliases `xhigh`), mapped to the model's nearest level. `minimal` caps `low` reasoning at half `agent.thinking_budget`. Absent: `agent.think` |
| `max_completion_tokens`, `max_tokens` | output budget including reasoning; absent uses the model's `max_tokens`; capped at 16,384 and by remaining context |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `repetition_penalty` | per-request sampling overrides (`temperature: 0` is greedy) |
| `seed` | sampler seed for this request |
| `stream`, `stream_options.include_usage` | SSE streaming ([below](#streaming-chat)) |
| `nuclis_web_text` | `true`: include fetched page text on finished hosted web calls |

Accepted and ignored: `user`, `store`, `metadata`, `prompt_cache_key`,
`service_tier`, `parallel_tool_calls`, `n: 1`, `logprobs: false`,
`frequency_penalty: 0`, and empty `stop`.

### Images and audio

- `image_url` must be a base64 data URL (`data:image/png;base64,…`); the
  server never fetches remote URLs.
- `input_audio` is `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "wav"}}`,
  with `format` one of `wav`, `mp3`, `aiff`, `flac`, or `m4a`.
- Limits: at most 8 images and 8 clips per request (16 MiB encoded each;
  32 MiB total body; clips at most 30 s, else `400 input_too_long`).
- Images need the model's projector (`nuclis model pull <name> --with mmproj`,
  else `400 images_unsupported`).
- Audio input is supported on `gemma-4-e4b-qat` and `medgemma-2-e4b` with
  their projector (`400 audio_unsupported` elsewhere; `400 invalid_audio` on
  corrupt bytes). Within a message, the model reads images, then clips, then
  text ([Gemma 4 § Images and audio](../models/gemma4.md#images-and-audio)).

### Refused chat features

`400 unsupported_feature` (`param` names the field) whenever honoring the
field would change behavior nuclis does not implement:

- `response_format` other than `text`; `tool_choice` `required` or a named function (no constrained decoding)
- `n > 1`, `logprobs: true`, `top_logprobs`
- non-empty `stop`, `logit_bias`, `frequency_penalty != 0`
- `audio`, `prediction`, or `modalities` beyond `text`
- unknown content part types, non-data-URL images, unsupported audio formats
- hosted web tool types while hosted web tools are off (a function colliding
  with an enabled hosted tool name returns `400 invalid_request`)

### Chat response and streaming

<a id="streaming-chat"></a>

- Non-streaming responses return `message.content` (null when tool-calls
  only), `message.reasoning_content` (when present), `message.tool_calls`
  (fresh `call_` ids, JSON-object string `arguments`), and `finish_reason`
  (`stop`, `tool_calls`, `length`, or `no_answer`).
- `usage` reports `prompt_tokens`, `completion_tokens`,
  `completion_tokens_details.reasoning_tokens`, and
  `prompt_tokens_details.cached_tokens`.
- Unparseable model tool calls return `500 malformed_tool_call` (nothing
  executed; [profiles](../engine/profiles.md#streaming-decode-and-tool-calls)).
- With `"stream": true`, the response is `text/event-stream` (`data:` JSON
  chunks ending with `data: [DONE]`): first chunk carries `delta.role`,
  reasoning streams in `delta.reasoning_content`, answer in `delta.content`
  (valid UTF-8 boundaries), each tool call arrives whole in
  `delta.tool_calls`, and `stream_options.include_usage` appends a final
  usage chunk.
- Stream headers flush immediately before GPU queueing. Every 10 s of
  silence emits an SSE keepalive comment (`: queued`, `: prefill 4096/6635`,
  `: generating 812`). Post-header errors emit one `data: {"error": {…}}`
  line and close. Client disconnects cancel queued or running work promptly.

Non-streaming response shape (tool calls and reasoning included):

```json
{
  "id": "chatcmpl-019a3412",
  "object": "chat.completion",
  "model": "inkling-2-mini",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": null,
      "reasoning_content": "Check main.zig first.",
      "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"main.zig\"}"}}]
    },
    "finish_reason": "tool_calls"
  }],
  "usage": {
    "prompt_tokens": 1420,
    "completion_tokens": 48,
    "total_tokens": 1468,
    "prompt_tokens_details": {"cached_tokens": 1100},
    "completion_tokens_details": {"reasoning_tokens": 14}
  }
}
```

Streaming SSE chunks (`"stream": true`, `"stream_options": {"include_usage": true}`):

```text
data: {"id":"chatcmpl-019a3412","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-019a3412","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"Thinking…"},"finish_reason":null}]}

data: {"id":"chatcmpl-019a3412","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"53"},"finish_reason":null}]}

data: {"id":"chatcmpl-019a3412","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-019a3412","object":"chat.completion.chunk","choices":[],"usage":{"prompt_tokens":28,"completion_tokens":4,"total_tokens":32,"prompt_tokens_details":{"cached_tokens":0}}}

data: [DONE]
```

### Prefix caching and interleaving

Clients send the full message list every turn. Behind the scenes, the shared
completer continues the live session when the rendered conversation extends
it, otherwise restores the longest matching snapshot kept in
`cache.memory_bytes` (including hashed media bytes), and prefills only the
delta (`cached_tokens` reports reuse). Switching chat models clears the
cache. Decisions, embeddings, and speech interleave between generation steps
and prefill chunks so they do not wait for a long chat turn to finish.

### Hosted web tools

When enabled (`serve.web` + `web.url`, or `--web-url <url>`;
[configuration § Web tools](configuration.md#web-tools)), requests may
include `{"type": "web_search"}`, `{"type": "web_fetch"}`, and
`{"type": "web_context"}` in `tools`:

- `web_search` (`query`, optional `freshness`: `day|week|month|year`): up to 8 results.
- `web_fetch` (`url`, optional `offset` or `question`): reads a page or PDF as Markdown (16,000 chars per slice, or focused on `question`).
- `web_context` (`query`, optional `freshness`): passages across pages (requires gateway support).
- Limits per request: at most 6 billed calls and 6 server-side tool rounds
  (the final round runs without web tools so the model answers). If the
  model also emits client function calls, hosted calls run and client calls
  return with `finish_reason: "tool_calls"`.
- Completed hosted exchanges are cached (last 64 exchanges, up to 8 MiB, 1 h)
  so subsequent turns preserve prompt prefix continuity.
- Hosted calls are surfaced in `message.nuclis_web_calls` (and streamed as
  `started` / `finished` entries in `delta.nuclis_web_calls`; set
  `"nuclis_web_text": true` to include fetched text).

## Decisions

`POST /v1/systemone` and `POST /v1/decisions` run `laya`
([Laya](../models/laya.md)) to answer typed questions about a text or JSON
**state** in a single encoder pass (no token generation). TypeSafe ids
(`jev-latest`, `jev-*`) resolve to `decide.model` unless registered by exact
name. Validation errors return `422` (`invalid_request`, `model_not_found`,
`request_too_large`, `images_unsupported` — Laya reads text/JSON only).

| Question `type` | `criteria` | Answer fields |
| --- | --- | --- |
| `noul` | optional `{"true": …, "false": …}`; optional `labels` | `type`, `noul` (P(yes), 0..1) |
| `choice` | object (`option -> description\|null`) or list of option names | `type`, `choice`, `probabilities`, `confidence` |
| `score` | list of level descriptions (level 0 first) | `type`, `score` (expected level), `legend`, `probabilities`, `confidence` |

`confidence` is 1 − H(p)/ln k (rounded to 4 decimals). Limits: at most 32
questions per request, 255 options per question, 512 tokens per sequence
(longer states truncate and set `truncated`;
[Laya § Calibration](../models/laya.md#calibration-and-answers)).

### `POST /v1/systemone` (TypeSafe Jev)

Single `state`, Jev response shape (`model`, `answers`, `usage` with
`output_tokens: 0`; `states` is refused):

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

Response shape:

```json
{
  "model": "laya",
  "answers": {
    "is_urgent": {"type": "noul", "noul": 0.9642},
    "frustration": {"type": "score", "score": 1.612, "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
                    "probabilities": {"0": 0.012, "1": 0.364, "2": 0.624}, "confidence": 0.3614}
  },
  "usage": {"input_tokens": 94, "output_tokens": 0}
}
```

### `POST /v1/decisions` (nuclis batch & diagnostics)

Accepts `state` or `states` (1 to 64), matching `nuclis decide --request` /
`--json`. Add `?explain=1` for `sequence_tokens` and `state_kept`.

```sh
curl -s 'localhost:9000/v1/decisions?explain=1' -d '{
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "invoices, refunds", "technical": "bugs, outages"}}
  },
  "states": ["I was charged twice!", {"customer": "acme", "error": "500 on checkout"}]
}'
```

Returns `schema_version` (1), `model`, `repo`, `revision`, `timings_ms`
(`load`, `tokenize`, `encode`), and `results[]` (each with Jev `answers` /
`usage`, `nuclis` state info, and per-answer `logits`, `temperature`,
`bucket`, `answer_confidence`). Waiting decision requests for the same model
automatically share GPU passes up to 2,048 tokens (identical answers,
lower latency; up to 64 queued before `529 busy`).

## Embeddings

`POST /v1/embeddings` runs `embeddinggemma-2`
([EmbeddingGemma](../models/embeddinggemma.md)) with OpenAI's embeddings
shape, supporting text, images, and audio in one 768-dimensional unit space.

```sh
curl -s localhost:9000/v1/embeddings -d '{"input": "how do auroras form?", "task": "search_query"}'
```

```python
r = client.embeddings.create(
    model="embeddinggemma-2",
    input=["a cat", "a kitten"],
    dimensions=256,
    extra_body={"task": "similarity"},
)
```

| Field | Meaning |
| --- | --- |
| `model` | embedding model name; absent uses `embed.model` |
| `input` | string, or list of up to 2,048 items (each a string or multimodal `text` / `image_url` data URL / `input_audio` part list) |
| `dimensions` | `768` (default), `512`, `256`, or `128` (leading values, renormalized) |
| `encoding_format` | `float` (default) or `base64` (little-endian f32 bytes) |
| `task`, `title` | nuclis extensions: `search_query`, `document` (optional `title`), `question_answering`, `fact_checking`, `code_retrieval`, `classification`, `clustering`, `similarity` ([prefixes](../models/embeddinggemma.md#tokenizer-and-task-prefixes)) |
| `truncate` | `true` cuts inputs past 8,192 tokens or clips past 30 s instead of returning `400 input_too_long` |
| `image_tokens` | soft tokens per image: `70`, `140`, `280` (default), `560`, or `1120` |

Refused with `400`: token-ID arrays (`unsupported_feature`; in LangChain set
`check_embedding_ctx_length=False`), remote image URLs, unsupported
dimensions, media without `--with mmproj` (macOS only; 32 MiB body limit),
or corrupt media (`invalid_image` / `invalid_audio`).

The response carries OpenAI's `data[]` and `usage` plus a `nuclis` block
with `space` (store beside saved vectors so only same-space vectors are
compared), `tokens`, `truncated`, and `timings_ms`:

```json
{
  "object": "list",
  "data": [{"object": "embedding", "index": 0, "embedding": [0.014093, -0.0013]}],
  "model": "embeddinggemma-2",
  "usage": {"prompt_tokens": 25, "total_tokens": 25},
  "nuclis": {
    "space": "embeddinggemma-2@6f1bd4ac6c5d/768",
    "dimensions": 768,
    "task": "search_query",
    "image_tokens": null,
    "tokens": [25],
    "truncated": [],
    "timings_ms": {"load": 0.0, "tokenize": 0.3, "embed": 58.9}
  }
}
```

Waiting requests batch into GPU passes up to 2,048 rows and interleave with
chat generation (up to 64 queued before `529 busy`).

## Speech

`POST /v1/audio/speech` synthesizes 24 kHz 16-bit mono audio with Qwen3-TTS
([qwen3-tts.md](../models/qwen3-tts.md)), streaming from the first 80 ms
frame (then 4-frame chunks).

```sh
curl -s localhost:9000/v1/audio/speech -o hello.wav -d '{
  "input": "Hello there. This is nuclis speaking through the API.",
  "voice": "vivian",
  "instructions": "Speak warmly, with a smile."
}'
```

```python
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts-1.7b-customvoice",
    voice="ryan",
    input="The build passed. Shall I commit it?",
    instructions="Calm and matter-of-fact.",
    response_format="wav",
    extra_body={"seed": 7, "language": "english"},
) as response:
    response.stream_to_file("reply.wav")
```

| Model checkpoint | How to reach it | Voice | `instructions` |
| --- | --- | --- | --- |
| `qwen3-tts-1.7b-customvoice` | catalogue default (`speech.model`) | 9 speakers: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee` (default), `uncle_fu`, `vivian` | delivery direction |
| Qwen3-TTS 1.7B Base | pull & `--register` ([Voices](#voices)) | saved voice name or `{"id": "<name>"}` | refused (`400 instructions_unsupported`) |
| Qwen3-TTS 1.7B VoiceDesign | pull & `--register` | ignored | describes the voice itself |

| Request field | In nuclis |
| --- | --- |
| `input` | UTF-8 text, at most 16 KiB (`400 request_too_large`); send a sentence or two at a time for lowest latency |
| `model` | catalogue or registry speech model; absent uses open speech model, else `speech.model` |
| `voice`, `instructions` | per checkpoint table above |
| `response_format` | `wav` (`audio/wav`, streaming header, default) or `pcm` (`audio/pcm`, raw s16le 24 kHz mono) |
| `stream_format` | `audio` (default chunked bytes) or `sse` (`speech.audio.delta` base64 chunks + `speech.audio.done` with `finish_reason` `eos`\|`length` and `usage`) |
| `language`, `seed`, `speed` | `language`: `auto` or one of the 10 supported languages; `seed`: default `0`; `speed`: only `1` accepted |

Route-specific refusals: `400 unsupported_feature` (`mp3`/`opus`/`aac`/`flac`,
`speed != 1`), `400 not_a_speech_model`, `404 model_not_found`,
`400 invalid_request`, `400 voice_cloning_unsupported`,
`400 instructions_unsupported`, `404 voice_not_found`, `529 busy` (64 queued).
Speech interleaves with chat generation and paces output while a chat turn
is active (5 s backpressure buffer). With `"stream_format": "sse"`, events
follow:

```text
data: {"type":"speech.audio.delta","audio":"UklGRv////9XQVZFZm10IBAAAAA…"}

data: {"type":"speech.audio.done","finish_reason":"eos","usage":{"input_tokens":31,"output_tokens":52,"total_tokens":83}}
```

## Voices

Saved voices live under `~/.nuclis/voices/<name>/` (shared with
`nuclis voice`) and clone any 1–30 s clip on a registered Qwen3-TTS Base:

```sh
nuclis model pull Qwen/Qwen3-TTS-12Hz-1.7B-Base --file model.safetensors --register base
nuclis model pull Qwen/Qwen3-TTS-12Hz-1.7B-Base --file speech_tokenizer/model.safetensors

curl -s localhost:9000/v1/audio/voices -F name=anna -F audio_sample=@anna.m4a \
  -F 'reference_text=Hello, it is Anna. I am reading the news today.'
curl -s localhost:9000/v1/audio/speech -o hi.wav -d '{
  "model": "base", "input": "Good morning.", "voice": {"id": "anna"}
}'
```

| Route | Behavior |
| --- | --- |
| `POST /v1/audio/voices` | saves a voice (`201`); multipart `name`, `audio_sample` (WAV/AIFF/MP3/M4A/FLAC/CAF, ≤ 32 MiB, 1–30 s), optional `reference_text` (≤ 2 KiB, improves fidelity) |
| `GET /v1/audio/voices` | lists saved voices (`{"object": "list", "data": […]}`) |
| `GET /v1/audio/voices/{name}` | one voice object (`id`, `name`, `created_at`, `reference_text`, `seconds`), or `404 voice_not_found` |
| `DELETE /v1/audio/voices/{name}` | deletes voice and cached features (`{"id", "object": "audio.voice.deleted", "deleted": true}`) |

Names are 1–64 chars of `a-z`, `0-9`, `_`, `-` (starting alphanumeric, not a
CustomVoice speaker). Limits: 256 voices (`400 too_many_voices`), duplicate
name `409 voice_exists`. To lock in a VoiceDesign voice, generate a short
sample with VoiceDesign, save it here, and speak with Base.

## Transcription from a file

`POST /v1/audio/transcriptions` transcribes whole recordings (lectures,
meetings, hours of audio) via `multipart/form-data`, matching
`nuclis transcribe` byte-for-byte.

```sh
curl -s localhost:9000/v1/audio/transcriptions \
  -F file=@meeting.m4a -F response_format=verbose_json \
  -F 'timestamp_granularities[]=segment' -F 'timestamp_granularities[]=word'
curl -s localhost:9000/v1/audio/transcriptions -F file=@lecture.wav -F response_format=srt > lecture.srt
```

| Model | Strengths |
| --- | --- |
| `nemotron-asr-0.6b` (default, `transcribe.model`) | 40 locales, multi-language lists (up to 4), `phrases` biasing, punctuation, 80 ms word times |
| `cohere-transcribe-2.0-nano` | 14 languages (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`), `verbatim` or `clean` style, 10 ms forced-alignment word times ([word times](../models/cohere-transcribe.md#word-times)) |

| Multipart field | In nuclis |
| --- | --- |
| `file` | WAV, AIFF, MP3, M4A, FLAC, or CAF (Linux CPU build: 16 kHz mono WAV only); max `serve.transcription_bytes` (256 MiB, else `413`). Bad audio: `400 invalid_audio` |
| `model` | catalogue or registry transcription model; absent picks open model if compatible, else `transcribe.model` |
| `language` | `auto` (default); Nemotron takes a locale/code or up to 4 priority-ordered (`de,ar,en,auto`); Cohere takes one of its 14 codes |
| `response_format` | `json` (default), `text`, `verbose_json`, `srt`, `vtt` |
| `timestamp_granularities[]` | `segment`, `word`, or both (with `verbose_json` or `stream`) |
| `stream` | `true`: SSE events (`transcript.text.delta`, `transcript.text.segment`, `: progress X of Y s`, `transcript.text.done`; not with `srt`/`vtt`) |
| `lookahead`, `beam`, `phrases`, `alternatives` | Nemotron only: `lookahead` `0|3|6|13` (80 ms rows); `beam` `1..8` (default `1` greedy; `4` enables RNN-T beam search with completion-safe phrase boosting); `phrases` JSON array (≤ 64 names, ≤ 48 B each, [languages & phrases](../models/nemotron-asr.md#languages-and-phrases)); `alternatives=true` returns each listed language's reading |
| `transcript_style` | Cohere only: `verbatim` (default) or `clean` |

Decoding is greedy by default (`beam=1`, `temperature` ignored; Nemotron accepts `beam=1..8`). `prompt`, `include[]`, or
model-mismatched options return `400 unsupported_feature`; recordings over
24 h on Cohere return `400 audio_too_long`. Files run sequentially (up to 16
queued before `529 busy`) and yield to active chat generation (at most 25 %
of GPU time beside chat). With `stream=true`, SSE events follow:

```text
data: {"type":"transcript.text.delta","delta":"The thrall's eyes flashed."}

data: {"type":"transcript.text.segment","id":0,"start":3.6,"end":4.96,"text":"The thrall's eyes flashed.","language":"en-US"}

: progress 61.44 of 1802.25 s

data: {"type":"transcript.text.done","text":"…","usage":{"type":"duration","seconds":1802.25}}
```

## Live transcription

`GET /v1/audio/transcriptions/stream` upgrades to a WebSocket (RFC 6455) for
real-time microphone audio using Nemotron ASR (Cohere Transcribe returns
`400 unsupported_feature`). Reference client:
`python3 scripts/gate/ws-transcribe.py clip.wav --language en-US`.

Query parameters: `model`, `language` (`auto`, locale, or up to 4),
`lookahead` (`0|3|6|13` → partial every 80/320/560/1,120 ms),
`beam` (`1..8`, default `1` greedy),
`alternatives` (`true`), `silence_gate` (`true`: hold silent audio in a 400 ms
pre-roll buffer until speech exceeds −45 dBFS, avoiding idle GPU wakeups).
Pre-upgrade refusals use the standard HTTP error envelope (`426`, `400`,
`404`, `529 busy` at 16 live sessions).

- **Client → Server:** binary frames of raw 16 kHz mono 16-bit LE PCM (any
  chunk size), plus JSON text commands (≤ 8 KiB): `{"type": "finish"}`
  (finalize utterance and start next; optional `"pad_ms": 0..1000` appends
  trailing silence at GPU speed to resolve boundary words without real-time
  waiting), `{"type": "reset"}` (discard current utterance),
  `{"type": "language", "language": "de-DE"}`,
  `{"type": "phrases", "phrases": ["Siobhan"]}`,
  `{"type": "lookahead", "lookahead": 0}` (switch lookahead mid-session,
  e.g. `0` during TTS playback for fast barge-in),
  `{"type": "beam", "beam": 4}` (switch RNN-T beam width `1..8`), and
  `{"type": "silence_gate", "enabled": true}` (toggle idle silence gating).
- **Server → Client (JSON text frames):**
  - `{"type": "ready", "model": "nemotron-asr-0.6b", "lookahead": 3, "language": "auto", "sample_rate": 16000}`
  - `{"type": "partial", "text": "…", "settled": "…", "language": "en-US", "audio_seconds": 2.813}` (full utterance so far — replace previous partial; `settled` is the immutable prefix, `language` is the active or detected locale or `null`)
  - `{"type": "final", "text": "…", "language": "en-US", "words": [{"word": "…", "start": 0.8, "end": 1.2}], "audio_seconds": 4.160}`
  - `{"type": "error", "code": "…", "message": "…"}` (`invalid_message`, `invalid_language`, `audio_backlog` / close `1008` past 10 s queued, `model_failed`, `model_too_large`, `busy`)

Idle disconnect: 60 s (`1008`); max message: 1 MiB (`1009`); clean close
waits up to 5 s for an in-flight `finish`.

```python
import json, time, wave
from websockets.sync.client import connect

with connect("ws://127.0.0.1:9000/v1/audio/transcriptions/stream?language=en-US") as ws, \
        wave.open("clip.wav") as clip:  # 16 kHz mono 16-bit
    print(ws.recv())                     # ready
    while chunk := clip.readframes(320):  # 20 ms per message
        ws.send(chunk)
        time.sleep(0.02)
    ws.send(json.dumps({"type": "finish"}))
    while (event := json.loads(ws.recv()))["type"] != "final":
        print(event)
    print(event["text"])
```

## `GET /v1/models`

OpenAI's model-list shape plus a `nuclis` object describing each catalogue
and registry model (pulled or not). `GET /v1/models/{id}` returns one entry
or `404 model_not_found`. Both send strong `ETag` headers (`304` on
`If-None-Match`).

```json
{
  "object": "list",
  "data": [
    {
      "id": "laya",
      "object": "model",
      "created": 0,
      "owned_by": "convaiinnovations",
      "nuclis": {
        "schema_version": 1,
        "kind": "decision",
        "name": "laya",
        "source": "catalogue",
        "present": true,
        "loaded": false,
        "memory_bytes": 842609210,
        "memory_source": "estimate",
        "default": true,
        "endpoints": ["/v1/decisions", "/v1/systemone"],
        "input_modalities": ["text"],
        "output_modalities": ["decision"]
      }
    }
  ]
}
```

Key `nuclis` fields: `schema_version` (`1`), `kind`
(`decision|language|embedding|speech|transcription`), `name`,
`architecture`, `quantization`, `size_bytes`, `detail`, `source`
(`catalogue|registry`), `download_bytes`, `present`, `loaded`, `pinned`,
`default`, `memory_bytes`, `memory_source` (`open` = live count, `measured`
= cached in `~/.nuclis/cache/memory.json`, `estimate` = file-based),
`endpoints`, `input_modalities`, `output_modalities`, `options` (including
speakers, saved voices, languages, `sample_rate`), `repo`, `revision`.

## `GET /v1/health`

```json
{
  "status": "ok",
  "version": "1.0.0",
  "backend": "metal",
  "loaded": ["laya"],
  "language": "inkling-2-mini",
  "embedding": null,
  "speech": null,
  "transcription": "nemotron-asr-0.6b",
  "transcriptions": ["nemotron-asr-0.6b", "cohere-transcribe-2.0-nano"],
  "web": "off",
  "memory": {"limit": 34359738368, "resident": 20154736640,
             "models": [{"name": "inkling-2-mini", "kind": "language", "bytes": 19254736640, "pinned": false, "in_use": true}]},
  "queue": {"queued": 0, "running": 1, "completed": 1709},
  "decisions": {"waiting": 0, "batches": 1707, "requests": 3136},
  "embeddings": {"waiting": 0, "passes": 0, "requests": 0},
  "speech_requests": {"waiting": 0, "speaking": 0, "answered": 0},
  "connections": 2,
  "in_flight": [{"id": "019a3412-6f1e-7c2a-9b4d-0e5f6a7b8c9d", "method": "POST", "path": "/v1/chat/completions", "running_ms": 1505.6}]
}
```

`loaded` lists open decision models; `language`, `embedding`, `speech`, and
`transcription` name the open model of each kind (`transcription` is the most
recently used when two are open, and `transcriptions` lists all open
transcription models); `web` is `off`, `ok`, or `down` (5 s health probe);
`memory`, `queue`, per-service counters, and `in_flight` show live load.

## The request log

`nuclis serve` appends two JSON lines per request to
`~/.nuclis/logs/serve-YYYY-MM-DD.jsonl` (`0600`, rotated after 14 days,
disabled with `serve.request_log: false`; `GET /v1/health` is not logged):
`request.start` and `request.end`.

- **Never logs payloads:** no prompt text, replies, images, audio, vectors,
  or query strings — only timestamps, ids, sizes, counts, durations, resolved
  names, and error codes.
- **On panic:** writes one `server.panic` line naming the active and
  in-flight requests and exits so a supervisor (`launchd` `KeepAlive`,
  `systemd` `Restart=on-failure`) restarts cleanly.

```json
{"time":"2026-12-17T09:12:04.318Z","schema":1,"event":"request.start","id":"019a3412-6f1e-7c2a-9b4d-0e5f6a7b8c9d","client_id":"turn-41","method":"POST","path":"/v1/embeddings"}
{"time":"2026-12-17T09:12:04.402Z","schema":1,"event":"request.end","id":"019a3412-6f1e-7c2a-9b4d-0e5f6a7b8c9d","client_id":"turn-41","status":200,"duration_ms":84.1,"bytes_in":212,"bytes_out":6480,"model":"embeddinggemma-2","inputs":2,"input_tokens":19}
```

## Checking a server

`scripts/app/api-check.py` exercises every route of a running server and
validates every response shape; `make verify NAME='server-*'` runs it via
`server-exact-metal-api-check` ([verification](verification.md)).
