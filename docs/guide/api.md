<!-- kind: guide -->
# The nuclis API

`nuclis serve` runs the nuclis API: an HTTP/1.1 server on this machine.
Each service follows a format clients already speak, so a client written
for it switches by changing its base URL.

| Service | Routes | Format | Guide |
| --- | --- | --- | --- |
| Chat: the language models | `POST /v1/chat/completions` | OpenAI's Chat Completions | [api-text.md](api-text.md) |
| Decisions: typed questions about text or JSON | `POST /v1/decisions`, `POST /v1/systemone` | TypeSafe's Jev | [api-text.md](api-text.md) |
| Embeddings: text, images, and audio into vectors | `POST /v1/embeddings` | OpenAI's | [api-text.md](api-text.md) |
| Speech and saved voices | `POST /v1/audio/speech`, `/v1/audio/voices` | OpenAI's | [api-audio.md](api-audio.md) |
| Transcription: a file, or live | `POST /v1/audio/transcriptions`, `GET /v1/audio/transcriptions/stream` | OpenAI's; a WebSocket | [api-audio.md](api-audio.md) |
| The models on offer | `GET /v1/models`, `GET /v1/models/{id}` | OpenAI's | [below](#get-v1models) |
| The server's state | `GET /v1/health` | nuclis's | [below](#get-v1health) |

This page covers what every route shares. How the server is built is
[the server reference](../app/server.md).

## Running the server

```sh
nuclis serve                                   # http://127.0.0.1:9000/v1, nothing open yet
nuclis serve --model laya --model qwen4-35b-a3b   # open two models before listening
```

| Option | Meaning |
| --- | --- |
| `--host <ip>` | the address to listen on: an IP literal or `localhost`; default `serve.host`, `127.0.0.1`. An address beyond loopback prints a warning ([who may use it](#who-may-use-the-server)) |
| `--port <n>` | default `serve.port`, `9000` |
| `--model <name>` | a model opened before the server listens, of any kind, by catalogue or registry name; repeated. Without it each model opens on its first request: the request's `model`, else its kind's default (`engine.model`, `decide.model`, `embed.model`, `speech.model`, `transcribe.model`) |
| `--pin <name>` | a model opened at start that the memory budget never closes; repeated, at most 8; replaces `serve.pin` |
| `--memory <GiB>` | what every open model may hold together; default `serve.memory_bytes` |
| `--backend cpu\|metal` | where the models run; default `metal` in a Metal build |
| `--quiet` | no line per request on stdout (`serve.log: false` does the same); the request log file is unaffected |
| `--timeout <s>` | how long a request may wait for the GPU before `529 timeout`; default `serve.timeout`, `300` |
| `--web-url <url>`, `--no-web` | name the search service for hosted web tools, or turn them off, for this run ([configuration](configuration.md#web-tools)) |

The settings file holds the defaults (`nuclis config set serve.port 8080`);
the flags override them for one run.

At start the server prints a header, a line for each model opened, what
it serves (the default decision model, the memory budget, the pins, the
web tools, the request log), and the address; then one line per response
(time, method, path, status, latency, size, and what was done or the
error).

Ctrl-C stops the server gracefully: it accepts no new connections, waits
up to 10 s for decisions already running, stops a file transcription
after the piece it is on (`503 shutting_down`), closes every connection,
and exits 0. A second Ctrl-C ends the process at once.

### Memory

Every open model counts against one budget, whatever its kind: by
default physical memory less a third of it, keeping at most 16 GiB back
for the system (32 GiB on a 48 GB machine). A model counts its files and
the device memory it creates on opening; a language model also counts
its attention cache, its drafter when speculative decoding is on, its
image projector once an image arrives, and the saved states it may keep
(`cache.memory_bytes`). What a request holds while it runs (an upload, a
live session) is not counted.

The server keeps at most two decision models open, and one model of each
other kind. Before a model opens, the least recently used others close
until it fits. A model is never closed while a request runs on it: the
request that needs its memory waits. A model larger than the whole budget
is refused with `model_too_large`, which states the sizes.

A **pinned** model (`--pin`, `serve.pin`) opens at start and is never
closed to make room, so a voice assistant's models stay ready:

```sh
nuclis serve --pin gemma-4-e4b-qat --pin qwen3-tts-1.7b-customvoice --pin nemotron-asr-0.6b
```

A model that does not fit beside the pinned ones is refused at once. A
pin guards against the budget, not against a request: a request naming
another model of the same kind still replaces the pinned one in its slot.
`GET /v1/models` gives each model's `memory_bytes` before it opens, and
`GET /v1/health` what is resident.

### Who may use the server

`nuclis serve` has no authentication. It listens on loopback by default,
and any client that can connect may call every route and name any model
of the catalogue or the registry (never a path). Bind it beyond loopback
only on a network you trust, and put an authenticating reverse proxy in
front of it for anything else. The server reads no files on a client's
behalf and writes nothing but its log.

## Conventions

- Every route is under `/v1`. Request and response bodies are JSON
  (`content-type: application/json`), UTF-8, except a file transcription's
  multipart upload and audio responses.
- HTTP/1.1 keep-alive is supported; requests on one connection are
  answered in order, without pipelining.
- `authorization` and other unknown headers are accepted and ignored.
- Every response carries `x-request-id`, a UUIDv7; a client's
  `X-Client-Request-Id` (printable ASCII, at most 128 bytes) is echoed
  back and logged.

Limits, fixed by the host:

| Limit | Value | Past it |
| --- | --- | --- |
| request line and headers | 16 KiB | `431 headers_too_large`, connection closed |
| request body | 4 MiB; 32 MiB for chat and embeddings; `serve.transcription_bytes` (256 MiB) for file transcriptions | `413 payload_too_large`, connection closed |
| open connections | 64 | `529 busy`, connection closed |
| requests waiting for the GPU | 64 | `529 busy` |
| the head to arrive | 10 s | connection closed |
| a pause inside a body, one write to a client that does not read | 30 s | connection closed |
| wait before a request starts on the GPU | `serve.timeout` (300 s) | `529 timeout`; a started pass always finishes |

Each route's own counts (inputs, questions, states, tokens) are in its
guide; the host constants are in [the spec](../spec.md#8-host-limits).

## Errors

Every error has the same body, with the HTTP status that fits:

```json
{"error": {"code": "model_not_found", "message": "qwen4-35b-a3b: not pulled (nuclis model pull qwen4-35b-a3b)", "type": "invalid_request_error", "param": "model"}}
```

`code` is stable and meant for branching; `message` is for people; `type`
(`invalid_request_error` for a 4xx, `server_error` otherwise) and `param`
(the request field at fault, or null) are the fields OpenAI's SDKs read.
The decision routes follow TypeSafe's statuses (`422` for a body that
fails validation); the OpenAI-shaped routes answer `400`. Both answer
`529` when the server is overloaded: retry with backoff, as both families
of SDKs do by default.

The codes every route shares:

| Status | Code | When |
| --- | --- | --- |
| 400 | `bad_request` | not HTTP: a malformed request line or header; the connection closes |
| 404 | `not_found` | no route at that path |
| 405 | `method_not_allowed` | the path exists, the method does not (`HEAD` is answered as `GET`) |
| 413 | `payload_too_large` | the body exceeds the route's limit |
| 415 | `unsupported_encoding` | a compressed body (`content-encoding`) |
| 400 or 422 | `invalid_json`, `invalid_request` | the body is not JSON, or a field is malformed (`param` names it) |
| 404 or 422 | `model_not_found` | `model` names nothing pulled |
| 400 or 422 | `model_too_large` | the model alone needs more than the budget leaves |
| 431 | `headers_too_large` | the head exceeds 16 KiB |
| 500 | `model_failed`, `internal` | the model could not be opened or failed on the GPU; a fault on the server's side |
| 503 | `shutting_down` | the server is stopping |
| 529 | `busy` | the queue or the connections are full, or the memory a model needs is held by a running request |
| 529 | `timeout` | the request waited `serve.timeout` without reaching the GPU |

A route's own codes (a model of the wrong kind, input too long, media
that does not decode) are in its guide.

## `GET /v1/models`

OpenAI's list shape, so an OpenAI client reads the ids; a `nuclis` object
on each entry describes the model well enough to choose one, build a
request for it, or offer its pull. `GET /v1/models/{id}` returns one
entry, or `404 model_not_found`. Both answer with a strong `ETag`; a
request whose `If-None-Match` holds it gets an empty `304`. The tag
changes whenever the listing does: a pull, a removal, a registration, a
setting, a model opening or closing.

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

The list holds every catalogue and registry model of each kind, pulled
or not (archived catalogue entries only when present). The fields under
`nuclis`:

| Field | Meaning |
| --- | --- |
| `schema_version` | 1; raised only when a field changes incompatibly |
| `kind` | `decision`, `language`, `embedding`, `speech`, or `transcription` |
| `name`, `architecture`, `quantization`, `size_bytes`, `detail` | what the model is and what it holds on disk |
| `source` | `catalogue` or `registry` |
| `download_bytes` | what `nuclis model pull <id>` fetches; null when unknown |
| `present`, `loaded`, `pinned`, `default` | on disk, open now, kept open, what a request without `model` gets |
| `memory_bytes`, `memory_source` | what it counts against the budget once open, and how that is known (below) |
| `endpoints` | the routes that serve it |
| `input_modalities`, `output_modalities` | `text`, `image`, `audio` in; `text`, `audio`, `embedding`, `decision` out |
| `options` | the request fields it takes, by name, each with its type and bounds |
| `repo`, `revision` | where its files came from |

| `memory_source` | `memory_bytes` |
| --- | --- |
| `open` | what it counts now, the number `/v1/health` reports |
| `measured` | what it counted the last time it opened with the same files and settings; kept in `~/.nuclis/cache/memory.json` |
| `estimate` | computed from its files before it first opens; exact for decision and embedding models, below the count for the others |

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

`loaded` lists the open decision models; `language`, `embedding`,
`speech`, and `transcription` name the open model of each kind (null
before its first request). `memory` is the budget: its `limit`, what is
`resident`, and each resident model, most recently used first, with
`pinned` and `in_use`. `queue` is the GPU's; `decisions`, `embeddings`,
and `speech_requests` count each service's waiting, running, and answered
requests since the start. `web` is `off` when the hosted web tools are,
otherwise `ok` or `down` from the search service's own health call
(waited on for at most 5 s). `in_flight` lists the requests under way,
newest first, with the fields the request log has for them so far.

## The request log

`nuclis serve` writes two JSON lines per request to
`~/.nuclis/logs/serve-YYYY-MM-DD.jsonl` (one file per UTC day): a
`request.start` once the head is read, and a `request.end` once the
response is written, its stream ended, or its WebSocket closed.
`GET /v1/health` is not logged. `serve.request_log: false` turns the
file off; the stdout line (`serve.log`, `--quiet`) is separate.

**Never a payload.** No text, message, image, clip, vector, transcript,
or audio, in or out, and no query string: sizes, counts, durations, the
names nuclis resolved (model, voice), and nuclis's own error codes and
messages.

**Files.** Any number of servers append safely (one write per line, at
most 4 KiB a line). Files are created `0600`; at start a server deletes
files older than 14 days. A failed write never fails a request.

**A line.** An object: `time` (RFC 3339, UTC, milliseconds), `schema`
(1), `event`, `id`, then snake_case fields whose names carry their
units. A field a request did not reach is absent.

```json
{"time":"2026-12-17T09:12:04.318Z","schema":1,"event":"request.start","id":"019a3412-6f1e-7c2a-9b4d-0e5f6a7b8c9d","client_id":"turn-41","method":"POST","path":"/v1/embeddings"}
{"time":"2026-12-17T09:12:04.402Z","schema":1,"event":"request.end","id":"019a3412-6f1e-7c2a-9b4d-0e5f6a7b8c9d","client_id":"turn-41","status":200,"duration_ms":84.1,"bytes_in":212,"bytes_out":6480,"model":"embeddinggemma-2","inputs":2,"input_tokens":19}
```

Every `request.end` has `status`, `duration_ms`, `bytes_in`, `bytes_out`,
and for an error its `error` code and `message`; each route adds its own
counts (the model, tokens, audio seconds, finish reason). An error a
stream reports after its `200` is the end line's `error` beside the
`200`.

**A panic** ends the process, since the server's state can no longer be
trusted: its last line is a `server.panic` naming the request being
served, every request still in flight, and the message. Run
`nuclis serve` under a supervisor that restarts it (launchd's
`KeepAlive`, systemd's `Restart=on-failure`); a client sees its
connection close and retries.

## Checking a server

`scripts/app/api-check.py` drives every route of a running server and
checks each answer's shape; the gate `server-exact-metal-api-check` runs
it on `inkling-2-mini` ([verification](verification.md)).
