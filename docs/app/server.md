<!-- kind: reference -->
# The server

`server/` is `nuclis serve`: the nuclis HTTP API over every model kind the
engine runs (decision, language, embedding, speech, transcription). It is a
library package; the executable parses nothing of it beyond handing the
words after `serve` to `parseArgs` and calling `serve` (`runServe` in
`cli/cli.zig`). What a client sends and receives is in
[the API guide](../guide/api.md); this page is how the package is built.

## Where it sits

The root `build.zig` gives `server` exactly four imports: `app`,
`inference`, `term`, and `fixtures` (tests only). It never imports `agent`
or `cli`, so a compile fails the moment it tries; above `inference/` it
reaches the engine only through its public root (`make check`,
[architecture](../architecture.md)). From `app` it takes the configuration
(`app.config`), the catalogue and registry (`app.catalog`), paths, the
interrupt flag, the completer that continues a conversation, and the hosted
web tools (`app.web`); from `term` only the command-output kit
(`term.ui`) for its start lines and request log.

Three layers stay apart, and the package's shape follows from it:

- **Transport** (`http.zig`, `websocket.zig`, `router.zig`, `deadline.zig`)
  knows no model.
- **Services** (`chat/`, `decisions/`, `embeddings/`, `speech/`,
  `transcription/`) validate requests on the connection's task and never
  touch a socket or a model directly.
- **The GPU executor** (`gpu.zig`) is the only task that opens, runs, or
  closes a model.

## Code map

| File | Holds |
| --- | --- |
| `server/root.zig` | `Options`, `parseArgs`, `opened`, `byKind`, `Context`, `serve`; the `Server` struct (accept task, connection task, `/v1/health`), `limits` |
| `server/http.zig` | HTTP/1.1 transport: `serve`, `Limits`, `Request`, `Response`, `Handler`, `Stream`, `Body`, `Upgrade`, `Peer`, `writeClosing`, `overloaded` (529) |
| `server/router.zig` | `Router` with `add`, `addLimited` (per-route body limit), `addSubtree`; `prefix` is `/v1` |
| `server/websocket.zig` | RFC 6455 server side: handshake checks, client frames into whole messages, unfragmented server frames |
| `server/deadline.zig` | `Guard` (per-connection read and write deadlines, `Phase`) and `Watch(capacity)`, the task that cuts expired sockets |
| `server/errors.zig` | `ApiError`, `body`, `write`: the shared `{"error": {code, message, type, param}}` body |
| `server/gpu.zig` | `Executor` (`submit`, `wait`, `withdraw`, `poll`, `run`, `runShort`, `stop`, `stats`) and `Item` |
| `server/memory.zig` | `Budget` (`reserve`, `canFit`, `add`, `resize`, `remove`, `touch`, `pin`, `keep`, `snapshot`, `refusal`, `measure`, `load`), `Kind`, `Closer`, `defaultLimit` |
| `server/batch.zig` | `Batcher(Job, Pool, hooks)`: the arrival-order queue the decision and embedding services share |
| `server/slot.zig` | `Slot(Model, kind)` and `Pool(Model, kind, cap)`: open models of a kind, independently held and budgeted; `Opening` opens any kind on the worker |
| `server/pipe.zig` | `Pipe`: bounded byte queue from the worker to a streaming connection |
| `server/models.zig` | `GET /v1/models` and `GET /v1/models/{id}`, OpenAI's shape plus a `nuclis` object per entry |
| `server/multipart.zig` | bounded `multipart/form-data` reader over a body already held whole |
| `server/log.zig` | `Log`: one stdout line per response, never interleaved |
| `server/request_log.zig` | `Book`, `Record`, `Fields`, `Flight`: the on-disk JSON request log and the in-flight list; `armPanic`, `writePanic` |
| `server/chat/` | `service.zig` (`POST /v1/chat/completions`), `wire.zig` (request and response shapes), `model.zig` (the open language model and its `Completer`), `stash.zig` (hosted web exchanges kept between requests) |
| `server/decisions/` | `service.zig` (`POST /v1/decisions`, `POST /v1/systemone`), `pool.zig` (at most `capacity` = 2 open), `batcher.zig` |
| `server/embeddings/` | `service.zig` (`POST /v1/embeddings`), `pool.zig` (one open), `batcher.zig` (packs inputs while they fit `pass_rows`) |
| `server/speech/` | `service.zig` (`POST /v1/audio/speech`), `wire.zig` (PCM, WAV header, `speech.audio.delta` / `speech.audio.done` events), `voices.zig` (`/v1/audio/voices`: `POST`, `GET`, `DELETE`) |
| `server/transcription/` | `service.zig` (the pool, up to `capacity` = 2 open), `file.zig` (`POST /v1/audio/transcriptions`), `chunked.zig` (Cohere Transcribe over 35 s chunks), `stream.zig` (`GET /v1/audio/transcriptions/stream`, WebSocket), `model.zig` |
| `server/verify.zon` | the server's gate manifest |

### Routes

Every route is registered by its service in `Server.register`:

| Method and path | Service |
| --- | --- |
| `POST /v1/chat/completions` | chat |
| `POST /v1/decisions`, `POST /v1/systemone` | decisions |
| `POST /v1/embeddings` | embeddings |
| `POST /v1/audio/speech` | speech |
| `POST`, `GET`, `DELETE /v1/audio/voices[/{id}]` | speech (`voices.zig`) |
| `POST /v1/audio/transcriptions` | transcription (`file.zig`) |
| `GET /v1/audio/transcriptions/stream` (WebSocket) | transcription (`stream.zig`) |
| `GET /v1/models[/{id}]` | `models.zig`, filled by every service |
| `GET /v1/health` | `root.zig` |

## Contracts, ownership, and invariants

**One connection, one task.** The accept task in `Server.accept` starts a
connection task per stream on an `std.Io.Group`, up to
`limits.connections` (64); one more is answered `529` with code `busy` and
closed (`refuse`). A connection task owns its read and write buffers on
its own stack and a `deadline.Guard` registered with the `Watch`.

**Transport.** `http.serve` reads one request at a time (keep-alive, no
pipelining) whole into the connection's arena, calls the router's
`Handler`, writes the answer with `Content-Length` in one flush or as a
chunked `Stream`, and resets the arena after every response, so nothing of
a request outlives it. `Handler.handle` cannot fail: an expected failure is
an error `Response` (`Response.fromError`). Limits are host constants, never
the client's: a 16 KiB head, a 4 MiB body unless a route sets its own
(`addLimited`: 32 MiB for chat and embeddings, `serve.transcription_bytes`
for file transcription), 10 s for the head including idle keep-alive, 30 s
between body pieces, 30 s per write. An unknown path is 404, a known path
with another method 405, both with the shared error body.

**Deadlines.** A `Guard` is pinned (its vtables find it by
`@fieldParentPtr`): initialised in place, never moved. Every blocking read
or write stamps a deadline; the `Watch` task checks all guards every
500 ms and shuts down the socket of one past its own, which wakes the
blocked call.

**The single GPU executor.** `gpu.Executor` owns the GPU: services submit
`Item`s, one worker (`Executor.run`, started with `io.concurrent` in
`serve`) runs them one at a time in arrival order, so two models never run
at once and only the worker touches a model's buffers. The queue holds
`limits.queued_jobs` (64); a full queue is `error.Busy`. An item lives in
its submitter's frame, so `wait` returns only once the worker can no
longer touch it: a waiter that times out withdraws an item that has not
started and otherwise waits for it to finish. An item marked `short`
(a batch drain, a speech chunk, a transcription piece) may run between the
steps of a long one: the chat generation calls `Executor.runShort` between
its steps, so a decision pass or a speech chunk does not wait for a whole
completion.

**Memory budget.** One `memory.Budget` covers every open model of every
kind. Before a model opens, `reserve` closes the least recently used
others through their `Closer` until it fits. Two never close: a model
pinned for a running request (`pin`) and a model kept for the server's
life (`keep`, from `--pin` or `serve.pin`). A model that cannot fit beside
the kept ones is `ModelTooLarge`, and `refusal` gives the sizes for the
message. The limit is `--memory` / `serve.memory_bytes`, else
`defaultLimit`: physical memory less a third, at most 16 GiB of reserve
(32 GiB on the 48 GiB machine). Counts measured once open are kept by a
`basis` hash in a record under the root (`paths.memoryRecordPath`), so the
next start budgets a model before opening it. Every change happens on the
worker; `snapshot` may be called from any task.

**Per-kind services.**

- *Decisions* keep at most two models open (`decisions/pool.zig`
  `capacity`); requests that arrive together share one pass through the
  `Batcher`, a job is never split, and batching changes timing, never
  answers.
- *Chat* keeps one language model (`chat/model.zig`), opened with the same
  settings `nuclis agent` resolves for that name, and continues or restores
  the conversation through `app`'s `Completer`, so the prefix cache serves
  the API as it serves the agent. A request naming another model swaps it.
  A streamed response drains through a `Pipe`; a client that leaves cancels
  the run. Hosted web tools run only when `serve.web` or `--web-url` turns
  them on, at most `max_web_rounds` (6) rounds, and `stash.zig` keeps the
  exchanges between requests, bounded by count, bytes, and age.
- *Embeddings* keep one model (`embeddings/pool.zig`); a pass packs the
  oldest job's inputs while they fit, a larger job continues in the next
  pass ahead of later arrivals, and packing never changes a vector.
- *Speech* keeps one voice in a `Slot`; a saved voice is encoded on the
  connection's task before the job is queued, the head waits for the
  prompt's prefill so a refusal is still a status, and audio streams a
  chunk of frames per short item.
- *Transcription* keeps up to two transcribers open side by side
  (`transcription/model.zig` `capacity` = 2, e.g. Nemotron ASR for live
  streams and Cohere Transcribe for dictation and files), each independently
  held while in use. A file is decoded piece by piece (2.56 s for Nemotron, up to
  35 s for Cohere), never held whole; a live session is a WebSocket whose
  one short item per session owns its `Transcriber`.

Models open by catalogue or registry name, never by a client's path, and
only what `--model` and the pins name opens at start (`opened`, `byKind`);
every other opens on its first request. `byKind` refuses more of a kind
than its service keeps open.

**Request logging.** With `serve.log` (off with `--quiet`) `log.zig` prints
one line per response. Unless `serve.request_log` is off, `request_log.Book`
writes a `request.start` and a `request.end` JSON line per request into one
file per UTC day under `<root>/logs/`, keeps `keep_days` (14), and lists
the requests in flight for `/v1/health`. Fields are typed and named at
compile time, never a payload. Every request but health's gets an
`x-request-id`; a valid `x-client-request-id` is echoed. The executable's
panic handler writes through `armPanic`'s book, so a crash is logged
against the request that caused it.

**Shutdown.** Ctrl-C sets `app.interrupt`; the main task cancels accepting,
waits up to `limits.drain_seconds` (10) for queued decisions, embeddings,
and speech, then cancels the connection group. A second Ctrl-C ends the
process at once.

**Exposure.** The API has no authentication. Listening beyond loopback
(`--host 0.0.0.0`) is allowed and printed as a warning at start.

## How it is verified

- **Unit tests** beside every file, run by `zig build test` as the
  `server` compilation unit (`make check`): the transport's keep-alive,
  oversized and malformed requests, HTTP/1.0, streams, upgrades, and each
  deadline (`http.zig`, `deadline.zig`); route matching, 404, 405, and
  subtree routes (`router.zig`); the budget's eviction, pins, kept models,
  and default limit (`memory.zig`); batching order, timeouts, and a full
  queue (`batch.zig`); the pipe's back-pressure and deadlines
  (`pipe.zig`); argument parsing, `byKind`, and `/v1/health`'s body
  (`root.zig`); each service's wire and refusals.
- **Fuzz tests** over untrusted bytes, each a `std.testing.fuzz` with a
  seed corpus: `fuzz http` (any bytes on a connection are answered or end
  it), `fuzz websocket`, `fuzz multipart`. They run as plain tests in
  `make check` and under the fuzzer with `make fuzz TARGET=<name>`.
- **The gate**, `server/verify.zon`: `server-exact-metal-api-check` runs
  `scripts/app/api-check.py` against a freshly built `nuclis serve` on
  `inkling-2-mini`, the OpenAI-compatible routes end to end on a real
  model. `make verify` selects it when `server/` or `app/` changes;
  `make verify NAME=server-exact-metal-api-check` runs it alone
  ([verification](../guide/verification.md)).
- **Linux**: `make build-linux` builds the package for the CPU-only
  target; `defaultLimit` reads `sysinfo` and the cgroup limit there.

## Key decisions

- **One GPU worker, not a lock per model.** Arrival order and a bounded
  queue make overload a `529`, and the GPU's memory is touched by one task.
- **Short items between long steps** keep decisions, speech, and live
  transcription responsive during a long chat generation without a second
  GPU queue.
- **One budget across kinds** replaces per-kind limits: the least recently
  used model closes, whatever its kind, and pins say what never may.
- **The transport knows no model and a service no socket**, so each is
  tested alone with in-memory readers and writers.
- **Typed, payload-free request logs** keep prompts and audio off disk
  while still tying a failure to its request id.
- **Batching never changes an answer**: packed sequences are independent,
  so decisions and embeddings are identical alone or batched.

See also: [the spec](../spec.md), [configuration](../guide/configuration.md)
for the `serve` keys, [the CLI](cli.md), and [the agent](agent.md), whose
completer the chat service shares.
