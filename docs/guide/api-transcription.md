<!-- kind: guide -->
# Transcription

The transcription routes of [the nuclis API](api.md), which covers
running the server, its memory budget, its limits, and its errors: a
WebSocket for a live microphone, and OpenAI's call for a whole file.

| Model | Live | Files |
| --- | --- | --- |
| Nemotron 3.5 ASR (`nemotron-asr-0.6b`, the default) | yes | every format, word times, 40 locales, phrases |
| Cohere Transcribe 2.0 Nano (`cohere-transcribe-2.0-nano`) | no: `400 unsupported_feature` | every format, word times, 14 languages, [its own fields](#cohere-transcribe) |

The server keeps one of them open. A request that names the other closes
it, unless a live session or a file is using it: then the answer is `busy`.
`GET /v1/models` says per model whether it streams (`streaming`,
`endpoints`) and which fields it takes (`options`).

## Live transcription

### `GET /v1/audio/transcriptions/stream`

A WebSocket ([RFC 6455](https://www.rfc-editor.org/rfc/rfc6455)) for a
voice client's microphone: the client streams audio as it is captured,
the server answers with the transcript as it forms, and with a final
transcript and word times when the client says the utterance ended. It
runs Nemotron 3.5 ASR streaming 0.6B, the model `nuclis transcribe`
runs ([nemotron-asr.md](../models/nemotron-asr.md)).

```sh
python3 scripts/gate/ws-transcribe.py clip.wav --language en-US   # a client in the standard library
```

The handshake is a `GET` with `upgrade: websocket`, `connection:
upgrade`, a `sec-websocket-key`, and `sec-websocket-version: 13`; the
server answers `101` and negotiates no subprotocol and no extension.
The session is set by the query:

| Parameter | In nuclis |
| --- | --- |
| `model` | a registry entry of kind `transcription` or `nemotron-asr-0.6b`; never a path. Absent: the open one if it streams, else `transcribe.model` |
| `language` | a locale of the model's prompt dictionary (`en-US`, `de-DE`, `fr`, `es-419`, …) or `auto` (the default: the model tags the language it heard), or a comma-separated list of up to four, `auto` only last ([several languages](#several-languages)) |
| `lookahead` | `0`, `3` (the default), `6`, or `13` rows of 80 ms the encoder waits for: a chunk, and so a possible partial, every 80, 320, 560, or 1,120 ms of audio |
| `alternatives` | `true` or `false` (default): include each listed language's reading (`alternatives`) on every `final` event |

A refusal before the upgrade is an ordinary HTTP response with the
shared error body: `426 upgrade_required` (with `upgrade: websocket`) to
a request that is not a WebSocket handshake, `426 unsupported_version`
(with `sec-websocket-version: 13`) to another version, `400
bad_handshake` (no `connection: upgrade`, a key that is not 16 bytes in
base64, not a `GET`), `400 invalid_request` (a malformed parameter,
`param` names it), `400 not_a_transcription_model`, `400
unsupported_feature` with `param` `model` (Cohere Transcribe, which does
not stream), `404 model_not_found`, `529 busy` (16 live transcriptions run already).

**The client sends** binary messages of 16 kHz mono 16-bit
little-endian samples, of any size (a sample may straddle two messages),
and text messages, each a JSON object:

| Message | Meaning |
| --- | --- |
| `{"type": "finish"}` | the utterance ended: the audio sent before it is transcribed to its end, a `final` follows, and the next audio begins a new utterance (the recognizer's state is reset) |
| `{"type": "reset"}` | drop the utterance in progress and every sample waiting to be transcribed, without a `final` |
| `{"type": "language", "language": "de-DE"}` | the language prompt from the next chunk on (`auto` the default's), or a list (`"ar,en,auto"`); an unknown locale is an `error` event and the language stays |
| `{"type": "phrases", "phrases": ["Siobhan", "Dun Laoghaire"]}` | names or words to expect, from the next chunk on, until the next `phrases` (`[]` clears them); send it first to have them from the start. At most 64, each at most 48 bytes; more is an `error` event and the list stays ([phrases](#phrases-to-expect)) |

A command applies after every sample sent before it. Pings are answered
with pongs; a close is answered once what was asked before it (a
`finish`) has been answered, within 5 s.

**The server sends** text messages, each a JSON object:

```json
{"type": "ready", "model": "nemotron-asr-0.6b", "lookahead": 3, "language": "auto", "sample_rate": 16000}
{"type": "partial", "text": "Kenneth and Beth refrain from telling", "audio_seconds": 2.813}
{"type": "final", "text": "Kenneth and Beth refrain from telling the other girls or Uncle John of Old Will Rogers' visit, but they got Mister Watson in the library and questioned him closely about the penalty for forging a check.",
 "language": "en-US", "words": [{"word": "Kenneth", "start": 0.800, "end": 1.200}, …], "audio_seconds": 11.700}
{"type": "error", "code": "invalid_message", "message": "a text message is a JSON object with a \"type\""}
```

- `ready` once the model is open and the session's recognizer exists
  (audio sent before it waits, within the backlog limit).
- `partial` when a chunk changed the utterance's text: the whole text so
  far, never a delta, so a stale one is simply replaced; `audio_seconds`
  is the audio of the utterance it covers. Chunks that add nothing send
  nothing.
- `final` after `finish`: the text (equal to `nuclis transcribe --json`'s
  for the same samples, lookahead, and language), the language tag the
  model emitted (`null` if none), the words, the utterance's length, and
  when `alternatives=true`, an `alternatives` array with one entry per
  listed language (`language`, `text`, `tokens`, `text_rows`, and `tag`
  for `auto` if it emitted one).
  Words are grouped as a file's are ([segments](#segments)): a word
  starts at a piece that begins with a space; its `start` and `end` are
  the 80 ms encoder rows its pieces were emitted at (a late punctuation
  mark's row left out), from the utterance's start, which trail the
  speech by up to the lookahead. An
  utterance with no audio has an empty final.
- `error` with a stable `code` (below); the session continues unless a
  close follows.

**Limits**, fixed by the host:

| Limit | Value | Past it |
| --- | --- | --- |
| a message (its fragments together) | 1 MiB | close `1009` |
| a text message | 4 KiB | `error` `invalid_message` |
| audio received and waiting to be transcribed | 10 s | `error` `audio_backlog`, close `1008` |
| events queued for a client that does not read | 1 MiB | close `1008` |
| silence: no message, ping, or pong received | 60 s | close `1008` |
| live transcriptions at once | 16 (each holds 72 MB of encoder state on the device) | `529 busy` at the handshake (`1013` if two race for the last) |
| open connections | 64, shared with every route | `529 busy` |

**Scheduling.** Each connection is one short item on the GPU worker,
which pushes one encoder chunk a run (4 rows of 80 ms at lookahead 3,
about 20–35 ms on Metal) and is queued again while audio waits, so live
transcription runs between a chat generation's steps, and several
connections take turns a chunk at a time. Audio is buffered on the
connection until a chunk is complete, whatever the message sizes: the
transcript does not depend on how the client splits its audio, or how
fast it sends it. Opening the model is the exception: a connection
whose model is not open waits for a running generation to end, since
opening may close the language model it runs on. Every connection has
its own recognizer state over the one open model, which the memory
budget never closes while a connection uses it.

**Cancellation.** A client that disconnects, with or without a close
frame, stops its session at once: nothing more of its audio is
transcribed, and its recognizer is freed at the worker's next turn. On
Ctrl-C the server closes every session with `1001`.

**Errors and closes:**

| Event `code` / close | When |
| --- | --- |
| `invalid_message` | a text message that is not one of the commands, or over 4 KiB; the session continues |
| `invalid_language` | a `language` command naming no locale of the model (the session continues), or a `language` query that does not (close `1008`) |
| `audio_backlog`, close `1008` | more than 10 s of audio waits for the GPU |
| `model_failed` | the transcription failed on the device: the utterance is dropped and the session continues; if the model did not open, close `1011` |
| `model_too_large`, close `1011` | the model needs more than the budget leaves beside the pinned models |
| `busy`, close `1013` | the memory it needs is held by a running request, or another transcription model is in use; retry |
| close `1002` | a frame RFC 6455 forbids (unmasked, a reserved bit or opcode, a control frame fragmented or over 125 bytes) |
| close `1007` | a text message that is not UTF-8 |
| close `1001` | the server is stopping |

**For a voice assistant.** Stream the microphone continuously; send
`finish` when the turn ends (the client's own voice activity detection
decides), and read the `final` about 40 ms later; the next audio starts
the next utterance with no further message. Send `reset` to drop an
utterance (a barge-in the assistant ignores). The server transcribes
what it is sent: echo cancellation, so the assistant does not hear its
own voice, is the client's.

## Transcription (files)

### `POST /v1/audio/transcriptions`

OpenAI's transcription call for a whole recording, built for long ones (a
lecture, a meeting, an hour or more): the transcript as text, JSON with
segments and words, or subtitles, at once or streamed as segments are
final. The model is Nemotron 3.5 ASR or Cohere Transcribe, and the route's
text is `nuclis transcribe`'s, byte for byte (the gates
`nemotron-asr-file-route` and `cohere-transcribe-file-route`). What
follows is Nemotron's; [Cohere Transcribe](#cohere-transcribe) says where
the other differs.

```sh
curl -s localhost:9000/v1/audio/transcriptions \
  -F file=@meeting.m4a -F response_format=verbose_json \
  -F 'timestamp_granularities[]=segment' -F 'timestamp_granularities[]=word'
curl -s localhost:9000/v1/audio/transcriptions -F file=@lecture.wav -F response_format=srt > lecture.srt
```

The upload is held in memory while it is transcribed and is limited to
256 MiB (`serve.transcription_bytes`; past it `413
payload_too_large`): two hours of 16 kHz 16-bit mono WAV (230 MB), or
many hours of a compressed format. Files queue in arrival order, one
transcribed at a time; at most 16 wait (`529 busy`), and one that waits
`serve.timeout` without starting is `529 timeout`.

### The file transcription request

`multipart/form-data`, as OpenAI's SDKs send it. Parts are bounded (at
most 32, each part's headers 1 KiB, a field's value 1 KiB), and exactly
one is a file (`phrases` may be 8 KiB).

| Field | In nuclis |
| --- | --- |
| `file` | the recording: WAV, AIFF, MP3, M4A/AAC, FLAC, ALAC, or CAF (AudioToolbox, macOS), resampled to 16 kHz and mixed to mono; a 16 kHz mono WAV, 16-bit or float, is read directly on any platform |
| `model` | a registry entry of kind `transcription`, `nemotron-asr-0.6b`, or `cohere-transcribe-2.0-nano`; never a path. Absent: the open one when it takes the request's other fields, else `transcribe.model`. OpenAI's names (`whisper-1`, `gpt-4o-transcribe`) are `404 model_not_found` |
| `language` | `auto` (the default), or a locale or two-letter code the model knows (`en-US`, `de-DE`, `fr`, …; 121 keys), or a comma-separated list of up to four, `auto` only last ([several languages](#several-languages)); an unknown one is `400 invalid_request` |
| `response_format` | `json` (the default), `text`, `verbose_json`, `srt`, `vtt` |
| `timestamp_granularities[]` | `segment`, `word`, or both (repeat the field); with `verbose_json` or `stream`. Absent: segments |
| `stream` | `true`: server-sent events (below); not with `srt` or `vtt` |
| `lookahead` | nuclis's: rows of 80 ms the encoder waits for, `0`, `3` (the default), `6`, `13`; as `nuclis transcribe --lookahead` |
| `alternatives` | nuclis's: `true` or `false` (default); include each listed language's reading (`alternatives`) in `json`, `verbose_json`, and `transcript.text.done` events |
| `phrases` | nuclis's: a JSON array of names or words to expect, `["Siobhan", "Dun Laoghaire"]` (at most 64, each at most 48 bytes, the field 8 KiB); as `nuclis transcribe --phrase` ([phrases](#phrases-to-expect)) |

Refused with `400 unsupported_feature`: a `prompt` (the model takes no
text; `phrases` and `language` are its hints) and `include[]` (the decoder is
greedy and keeps no log probabilities), and `transcript_style`, which is
Cohere Transcribe's. Other fields OpenAI defines are
ignored (`temperature`: decoding is greedy).

### Cohere Transcribe

```sh
curl -s localhost:9000/v1/audio/transcriptions -F file=@talk.m4a \
  -F model=cohere-transcribe-2.0-nano -F language=ar -F transcript_style=clean
```

[Cohere Transcribe 2.0 Nano](../models/cohere-transcribe.md) reads a
recording in chunks of at most 35 s, each transcribed alone, on Metal
several together.

| Field | With Cohere Transcribe |
| --- | --- |
| `language` | `auto` (the default) or one code: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`; a locale, a list, or another code is `400 invalid_request` |
| `transcript_style` | nuclis's: `verbatim` (the default) keeps fillers and repetitions, `clean` drops them; as `nuclis transcribe --clean` |
| `response_format` | all five; `verbose_json`, `srt` and `vtt` time the words, `json` and `text` spend nothing on them |
| `timestamp_granularities[]` | as above with `verbose_json`; with `stream`, absent means no times |
| `stream` | `true`: server-sent events |
| `lookahead`, `phrases`, `alternatives` | `400 unsupported_feature`: Nemotron's |

With `stream=true` each chunk that has text is one
`transcript.text.delta`, and `transcript.text.done` has the whole text.
With `timestamp_granularities[]` every `transcript.text.segment` comes
together, just before `done`: how chunks join, and so where a segment ends,
is known only then. Chunks join with a space, in
Chinese and Japanese without one. Under `auto` the script of the text so
far decides for a delta and that of the whole text for `done`, so in a
recording that changes between those scripts and others the deltas may
differ from `done` by such spaces: keep `done`.

Times are a forced alignment to 10 ms ([word
times](../models/cohere-transcribe.md#word-times)); the segments, words and
subtitles are `nuclis transcribe`'s. A chunk whose words cannot be aligned
is one segment over its span, its text kept and absent from `words`.
`language` is the request's, null under `auto`: the model does not name
what it heard.

**Length and memory.** A recording may last 24 hours (past it `400
audio_too_long`). Memory is the upload, one chunk of samples (2.2 MB), the
features of up to eight, and the text, with its words when they are timed.
On Metal the open model also holds device buffers for eight chunks and the
word times, all made when it opens: `GET /v1/health` gives its memory.

**Scheduling.** A group of chunks is one item on the worker, and whatever
waits runs between two groups. A group is the chunks already decoded from
the file, at most eight: the first is usually one chunk, so the first text
comes early.

- **On Metal, alone**: a request that comes during a group waits for it:
  1.1 s measured for eight full chunks of speech, and for one chunk of the
  file to decode when none was ready (about 0.3 s for a 44.1 kHz MP3).
- **On Metal, beside a chat generation, speech, or any other request in the
  queue**: one chunk at a time, 0.2 s measured for a full one, and at most a
  quarter of the time, as for Nemotron's pieces. Neither waits for the file
  to decode. Several files do not slow each other: they run in turn.
- **The worst case** is longer: chunks that all run to the limit of 506
  tokens. From the measured time a token that is about 0.5 s for one chunk
  and 2 s for eight, computed and not measured.
- **On the CPU** a chunk takes seconds
  ([record](../benchmarks/record/cohere-transcribe.md#the-servers-file-route-2026-12-15)),
  so a file waits for a running generation to end, and a request that comes
  during a chunk waits for the chunk.

The times are those of [the engine
alone](../benchmarks/record/cohere-transcribe.md#word-times-2026-12-15). A
client that closes the connection, and Ctrl-C, stop the transcription before
the next group.
A file that waits for a generation still counts as waiting: at
`serve.timeout` it is `529 timeout`, and it leaves with its client.

### Phrases to expect

Nemotron ASR knows no names it was not trained on, and takes no text
prompt. A client that knows the names in its user's life lists them in
`phrases`; the decoder then leans toward them: a piece that starts one
gains 2 logits over the blank and the other pieces, a piece that continues
one 6 (`docs/models/nemotron-asr.md` § Phrase boosting). Write each as it
should be spelled. Without phrases nothing changes.

What phrases fix and cost: [record, 2026-10-28](../benchmarks/record/api.md#phrases-to-expect-2026-10-28).

### Several languages

A user who speaks more than one language lists them in priority order:
`language: "de,ar,en,auto"` on either route (`nuclis transcribe --language
de-DE,ar,en-US,auto`). The audio is encoded once and decoded under each.
Within each stretch of words up to a pause, the earliest listed language
that wrote text keeps the stretch unless a later one covers at least 1.5×
as many text rows and at least 3 more text rows. `auto`, only last, is
the fallback: it is used when none of the others wrote, or when it
out-covers the incumbent by the same margin while writing the same script.
Arbitration replays row by row, so the live WebSocket route, the file
route, and `nuclis transcribe` choose identically for the same audio and
list. The response's `language` (a final's on the live route) names the
language chosen, from its tag or, without one, the locale. Partials may
change language until the pause; segments and finals do not.

When a client asks for `alternatives=true` (or `--alternatives` on the
CLI), the final response includes `alternatives`: one object per listed
language in list order with `language`, `text`, `tokens`, `text_rows`,
and `tag` (for `auto`, if it emitted a language tag). No log-probabilities
are reported (`include[]` remains refused).

What a list costs and gains: [record, 2026-10-30](../benchmarks/record/api.md#several-languages-2026-10-30) and [ranked lists, 2026-11-22](../benchmarks/record/nemotron-asr.md#ranked-language-lists-and-push-size-invariance-2026-11-22).

### The file transcription response

- `json` (`application/json`): `{"text", "usage": {"type": "duration",
  "seconds"}}`.
- `text` (`text/plain`): the transcript and a newline.
- `verbose_json`: `{"task": "transcribe", "language", "duration",
  "text", "segments", "words", "usage"}`, `segments` and `words` as the
  granularities ask. `language` is the locale of the last language tag
  the model emitted (`en-US`, `de-DE`), or the request's, or with a list
  the one chosen, where OpenAI writes a name (`english`).
- `srt` (`text/plain`) and `vtt` (`text/vtt`): one cue per segment,
  `HH:MM:SS,mmm` and `HH:MM:SS.mmm`, numbered from 1 in SRT, under a
  `WEBVTT` header in VTT, whose text has `&`, `<` and `>` escaped. A cue
  lasts at least 10 ms: one that would not starts that much earlier.

A segment is `{"id", "start", "end", "text", "language"}`, a word
`{"word", "start", "end"}`, times in seconds. The text is the segments'
texts joined by spaces.

With `stream=true` the response is `text/event-stream`, in OpenAI's
events, a segment at a time as each becomes final:

```
data: {"type": "transcript.text.delta", "delta": "The thrall's eyes flashed."}

data: {"type": "transcript.text.segment", "id": 0, "start": 3.6, "end": 4.96, "text": "The thrall's eyes flashed.", "language": "en-US"}

: progress 61.44 of 1802.25 s

data: {"type": "transcript.text.done", "text": "…", "usage": {"type": "duration", "seconds": 1802.25}}
```

Each final segment is a `transcript.text.delta` (its text, with a
leading space after the first: the deltas joined are the text) then a
`transcript.text.segment` (OpenAI's diarized event, with `language`
for `speaker`, and `words` when asked). A comment `: progress <done> of
<total> s` comes at most once a second, and `: transcribing` after 10 s
of silence. The head is sent once the model is open and the language
checked, so those refusals are still statuses; an error after it (the
file stops decoding) is one `data: {"error": {…}}` event before the end.
A client that closes the connection stops its transcription before the
next 2.56 s piece; a client that does not read keeps at most 64 KiB of
events queued, and the transcription waits for it rather than hold the
GPU.

### Segments

Segments come from the transcriber's tokens and their rows (80 ms each),
by one function `nuclis transcribe --segments` shares
(`src/audio/transcript.zig`). A new segment starts at a word that follows
terminal punctuation (`.`, `?`, `!`, `…`, `。`, `？`, `！`, then perhaps
closing quotes), a pause of 1.04 s or more since the last word's sound,
or 30 s into a segment. The model emits punctuation late, after the pause
it marks (up to 2.6 s after the word in the speech corpus), so times and
pauses follow the pieces holding a letter or digit, and a segment without
terminal punctuation stays open 4 s for a late comma or period. A
segment's language is the tag the model emitted at its end, else the
last before it, else the request's locale. Times are the rows that
emitted the tokens, not a forced alignment: a word's start is its first
piece's row, its end one row past its last sounding piece.

Why the pause is 1.04 s: [record, 2026-10-27](../benchmarks/record/api.md#segments-2026-10-27).

### Long recordings

The upload is decoded in pieces (`inference/src/audio/audio.zig`
`Reader`, AudioToolbox read 4,096 frames at a time) and fed to one
stream 2.56 s (32 rows) at a time, each piece a short GPU item: it runs
between a chat generation's steps and speech's chunks, never waiting for
a generation to end. Beside a generation, speech, or another request in
the queue a file takes at most a quarter of the GPU's time (a piece runs
only once three times its length has passed since the last), since it has
no deadline and they wait for each piece; alone it runs back to back. Memory is the upload, the transcriber's state (on
Metal 72 MB of device buffers, the front end's pending samples), and the
segments, never the decoded samples: peak RSS rose 46 MiB from a
5-minute to a 30-minute recording whose upload is 45.7 MiB larger
([record](../benchmarks/record/api.md#file-transcription-2026-10-27-commit-c4fe892)). A 2-hour 16 kHz 16-bit WAV would hold its 230 MB plus
the same fixed part, about 100 MB above an idle server (an estimate from
those two, not measured). The tokens (8 bytes each) and the segments
grow with the length, a few hundred kilobytes for two hours.

Fed in 2.56 s pieces, every clip of the corpus gives the same tokens and
rows as pushed whole (60 of 60, Metal), so `nuclis transcribe` feeds
files the same way. On a 30-minute recording the piece size changes the
transcript by a few characters (20,647 to 20,651 for pieces of 8 to 64
rows): the encoder's batches round differently. The state carries from
one utterance into the next, which changes a few first words (2 % of the
words against each clip transcribed alone, [record](../benchmarks/record/api.md#file-transcription-2026-10-27-commit-c4fe892)). A recording
that **changes language** loses words after each switch: the 30-minute
recording of the corpus's five languages, under `auto`, scored 19.0 %
WER against 6.3 % for its clips alone, the first seconds after a switch
often missing (the CPU reference drops the same words from the first
45 s of it), and two segments ran across a join. One language per
recording is what it transcribes well.

