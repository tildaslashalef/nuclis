<!-- kind: guide -->
# Speech and transcription over HTTP

The audio routes of [the nuclis API](api.md): text to speech, the saved
voices a cloning model speaks in, and speech to text from a file or live
from a microphone. Each follows OpenAI's audio calls, so an OpenAI client
points its base URL at `http://127.0.0.1:9000/v1` and works; the live
route is a WebSocket of nuclis's own. Running the server, its memory
budget, its shared limits, and the error body are in [api.md](api.md)
([conventions](api.md#conventions), [errors](api.md#errors),
[memory](api.md#memory)); every request is recorded in
[the request log](api.md#the-request-log), never its audio or text.

| Route | Does | Models |
| --- | --- | --- |
| `POST /v1/audio/speech` | speaks a text, streamed as it is made | Qwen3-TTS ([qwen3-tts.md](../models/qwen3-tts.md)) |
| `POST`, `GET`, `DELETE /v1/audio/voices[/{id}]` | saves, lists, and removes voices for cloning | a Qwen3-TTS Base |
| `POST /v1/audio/transcriptions` | transcribes a whole recording | [Nemotron ASR](../models/nemotron-asr.md), [Cohere Transcribe](../models/cohere-transcribe.md) |
| `GET /v1/audio/transcriptions/stream` | transcribes live audio over a WebSocket | Nemotron ASR |

The server keeps one speech model and one transcription model open beside
the others. Each opens on its first request, or at start with `--model`
or `--pin`; a request naming another model of the same kind replaces it.
`GET /v1/models` lists the audio models with what each takes (`options`),
its speakers or saved voices, its languages, and its `sample_rate`
([GET /v1/models](api.md#get-v1models)).

## Speech

`POST /v1/audio/speech` turns a JSON body into 16-bit mono audio at
24 kHz. The audio streams as it is made: the first chunk is one 80 ms
frame, the later ones four, so a player that starts on the first bytes
rarely waits.

```sh
curl -s localhost:9000/v1/audio/speech -o hello.wav -d '{
  "input": "Hello there. This is nuclis speaking through the API.",
  "voice": "vivian",
  "instructions": "Speak warmly, with a smile."
}'
```

Three kinds of Qwen3-TTS 1.7B checkpoint speak here:

| Model | How to reach it | Voice | `instructions` |
| --- | --- | --- | --- |
| `qwen3-tts-1.7b-customvoice` | the catalogue's default (`speech.model`) | one of nine built-in speakers | how to say it |
| a Base | pull `Qwen/Qwen3-TTS-12Hz-1.7B-Base` and register it ([voices](#voices)) | a saved voice, cloned from a clip | refused |
| a VoiceDesign | pull `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` and register it the same way | described by `instructions` | the voice itself |

### The speech request

| Field | In nuclis |
| --- | --- |
| `input` | the text, UTF-8, at most 16 KiB (`400 request_too_large`); a request's text is read whole before the first frame, so send a sentence or two at a time |
| `model` | a registry entry of kind `speech` or a catalogue speech name; never a path. Absent: the open speech model, else `speech.model` |
| `voice` | on CustomVoice a speaker: `aiden`, `dylan`, `eric`, `ono_anna`, `ryan`, `serena`, `sohee`, `uncle_fu`, `vivian`; absent, `speech.voice` (`sohee`). On a Base a saved voice, by name or as OpenAI's custom voice `{"id": "<name>"}`. On VoiceDesign it is ignored (OpenAI's clients always send one) |
| `instructions` | on CustomVoice the delivery (`"Whisper, as if telling a secret."`); on VoiceDesign the voice (`"A calm elderly man with a deep, gravelly voice."`), sampled anew each request. On a Base, `400 instructions_unsupported` |
| `response_format` | `wav` (the default) or `pcm` |
| `stream_format` | `audio` (the default) or `sse` ([streaming](#streaming-speech)) |
| `language` | nuclis's: `auto` (the default) or one of the model's: `english`, `chinese`, `german`, `spanish`, `french`, `italian`, `portuguese`, `russian`, `japanese`, `korean` |
| `seed` | nuclis's: the sampler's seed, default 0. The same text, voice, and seed give the same audio |
| `speed` | OpenAI's; only `1` is taken |

Other fields OpenAI defines are ignored. The route's own refusals:

| Status | Code | When |
| --- | --- | --- |
| 400 | `unsupported_feature` | `response_format` `mp3`, `opus`, `aac`, or `flac` (no encoder here), or a `speed` other than 1 |
| 400 | `not_a_speech_model` | `model` names a model of another kind |
| 404 | `model_not_found` | `model` names nothing pulled, a path, or one of OpenAI's names (`tts-1`) |
| 400 | `invalid_request` | an unknown speaker or language (the message lists them), a speaker's name on a Base, or an empty `input` |
| 400 | `voice_cloning_unsupported` | `{"id": …}` on CustomVoice or VoiceDesign: a saved voice needs a Base |
| 400 | `instructions_unsupported` | `instructions` on a model that performs none |
| 404 | `voice_not_found` | a Base asked for a voice nobody saved |
| 529 | `busy` | 64 speech requests wait already |

A refusal found on the GPU (an unknown speaker or language) is still a
status: the response's head waits until the prompt is prefilled, which
comes before the first audio anyway.

`wav` (`audio/wav`) is a WAV header, then the samples; the length is
unknown when the header leaves, so both its sizes are the largest a field
holds, which players read as "to the end of the stream". `pcm`
(`audio/pcm`) is the samples alone, 16-bit little-endian mono at 24 kHz.

### Streaming speech

With the default `stream_format` `audio` the body is the bytes as they
are made (`transfer-encoding: chunked`). With `sse` it is
`text/event-stream`, each event one line of JSON:

```
data: {"type":"speech.audio.delta","audio":"UklGRv////9XQVZFZm10IBAAAAA…"}

data: {"type":"speech.audio.done","finish_reason":"eos","usage":{"input_tokens":31,"output_tokens":52,"total_tokens":83}}
```

Each `speech.audio.delta` carries the next bytes of the same stream in
base64 (for `wav`, the header is in the first). `speech.audio.done`
counts the prompt's rows in and the frames out; `finish_reason` is `eos`
when the model ended the speech and `length` when
[the frame budget](../models/qwen3-tts.md#prompt-and-sampling) stopped
it, which a client may treat as a failed line. An event stream silent
for 10 s gets a comment (`: speaking`). An error after the head is one
`data: {"error": {…}}` event; a raw stream ends without its last chunk,
which an HTTP client reports as a truncated body.

One synthesizer speaks: requests queue in arrival order and each one's
head leaves when its turn begins. Speech runs on the GPU a chunk at a
time, between the steps of a chat generation, and beside one it makes
audio only as fast as playback needs. A client that stops reading holds
at most about 5 s of audio on the server; the request then waits for it.
A client that closes the connection stops its request before the next
chunk, and a request still queued leaves the queue.

### From the OpenAI SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:9000/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="qwen3-tts-1.7b-customvoice",
    voice="ryan",
    input="The build passed. Shall I commit it?",
    instructions="Calm and matter-of-fact.",
    response_format="wav",
) as response:
    response.stream_to_file("reply.wav")
```

The key is ignored ([who may use the server](api.md#who-may-use-the-server)).
nuclis's own fields go in `extra_body`: `extra_body={"seed": 7, "language": "english"}`.

## Voices

A Base speaks in a voice saved from a clip of 1 to 30 s: with the clip
alone it takes the speaker's timbre; with the clip's exact words
(`reference_text`) it comes closest. The Base and VoiceDesign checkpoints
are not in the catalogue; pull the weights and the codec and register the
weights under a name:

```sh
nuclis model pull Qwen/Qwen3-TTS-12Hz-1.7B-Base --file model.safetensors --register base
nuclis model pull Qwen/Qwen3-TTS-12Hz-1.7B-Base --file speech_tokenizer/model.safetensors
```

Then save a voice and speak in it:

```sh
curl -s localhost:9000/v1/audio/voices -F name=anna -F audio_sample=@anna.m4a \
  -F 'reference_text=Hello, it is Anna. I am reading the news today.'
curl -s localhost:9000/v1/audio/speech -o hi.wav -d '{
  "model": "base", "input": "Good morning.", "voice": {"id": "anna"}
}'
```

Saving opens no model. The first speech request in a voice on a Base
encodes the clip on the CPU (a second or less; the connection waits, the
GPU does not) and keeps the result for every later request. With a
transcript the clip's frames join every prompt, so a long clip delays the
first audio: a few clean sentences clone best.

| Route | Does |
| --- | --- |
| `POST /v1/audio/voices` | saves a voice; `201` with its object. Multipart: `audio_sample` (the clip: WAV, AIFF, MP3, M4A, FLAC, or CAF; the body at most 32 MiB), `name`, and nuclis's `reference_text` (what the clip says, at most 2 KiB). OpenAI's `consent` is ignored |
| `GET /v1/audio/voices` | `{"object": "list", "data": [voice, …]}` |
| `GET /v1/audio/voices/{name}` | one voice, or `404 voice_not_found` |
| `DELETE /v1/audio/voices/{name}` | `{"id", "object": "audio.voice.deleted", "deleted": true}`; the clip and all made of it go |

A voice object is OpenAI's `{"id", "object": "audio.voice", "name",
"created_at"}` (`id` is the name, `created_at` Unix seconds) with
nuclis's `reference_text` (or null) and `seconds`, the clip's length.

A name is 1 to 64 of `a-z`, `0-9`, `_`, and `-`, starting with a letter or
digit, and not one of CustomVoice's speakers. Refused: a taken name
(`409 voice_exists`), more than 256 voices (`400 too_many_voices`), and a
bad name, a clip that does not decode or lies outside 1 to 30 s, or a
transcript over 2 KiB (`400 invalid_request`, `param` naming the field).

Voices live under the server's user root, `~/.nuclis/voices/<name>/`,
shared with `nuclis voice`. nuclis asks for no consent: clone only a
voice you have the right to use. For a designed voice that stays the
same, speak a line or two on VoiceDesign, save that audio with its text
as a voice, and speak in it on a Base.

## Transcription from a file

`POST /v1/audio/transcriptions` is OpenAI's transcription call for a
whole recording, built for long ones: a lecture, a meeting, an hour or
more. The transcript comes back as text, as JSON with segments and word
times, or as subtitles, at once or streamed as segments become final. The
text equals `nuclis transcribe`'s for the same file and options.

```sh
curl -s localhost:9000/v1/audio/transcriptions \
  -F file=@meeting.m4a -F response_format=verbose_json \
  -F 'timestamp_granularities[]=segment' -F 'timestamp_granularities[]=word'
curl -s localhost:9000/v1/audio/transcriptions -F file=@lecture.wav -F response_format=srt > lecture.srt
```

| Model | Strengths |
| --- | --- |
| `nemotron-asr-0.6b` (the default, `transcribe.model`) | streams, punctuates, word times, 40 locales, phrases to expect, several languages at once |
| `cohere-transcribe-2.0-nano` | 14 languages, a verbatim or clean transcript, word times by forced alignment; reads a recording in chunks of at most 35 s, each alone |

The upload is held in memory while it is transcribed, at most
`serve.transcription_bytes` (256 MiB by default,
[configuration](configuration.md#the-server-and-the-cache); past it
`413 payload_too_large`); the decoded samples never are. Files are
transcribed one at a time in arrival order, at most 16 waiting
(`529 busy`). From the OpenAI SDK, `client.audio.transcriptions.create(model="nemotron-asr-0.6b", file=f, response_format="verbose_json", timestamp_granularities=["word"])`.

### The file request

`multipart/form-data`, as OpenAI's SDKs send it: at most 32 parts, one of
them the file, each field's value at most 1 KiB (`phrases` 8 KiB).

| Field | In nuclis |
| --- | --- |
| `file` | the recording: WAV, AIFF, MP3, M4A, FLAC, or CAF, resampled to 16 kHz mono. The Linux build reads 16 kHz mono WAV only. Anything else is `400 invalid_audio` |
| `model` | a registry entry of kind `transcription` or a catalogue name; never a path. Absent: the open transcription model when it takes the request's fields, else `transcribe.model` |
| `language` | `auto` (the default). Nemotron: a locale or a two-letter code (`en-US`, `de-DE`, `fr`), or a list of up to four ([several languages](#several-languages)). Cohere Transcribe: one code of `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh` |
| `response_format` | `json` (the default), `text`, `verbose_json`, `srt`, `vtt` |
| `timestamp_granularities[]` | `segment`, `word`, or both (repeat the field); with `verbose_json` or `stream` only. Absent: segments |
| `stream` | `true`: server-sent events ([below](#streamed-file-transcription)); not with `srt` or `vtt` |
| `lookahead` | nuclis's, Nemotron's: rows of 80 ms the encoder waits for, `0`, `3` (the default), `6`, or `13` |
| `phrases` | nuclis's, Nemotron's: a JSON array of names or words to expect ([phrases](#phrases-to-expect)) |
| `alternatives` | nuclis's, Nemotron's: `true` adds every listed language's reading (`alternatives`) to `json`, `verbose_json`, and the `done` event |
| `transcript_style` | nuclis's, Cohere Transcribe's: `verbatim` (the default) keeps fillers and repetitions, `clean` leaves them out |

`temperature` and the other fields OpenAI defines are ignored: decoding is
greedy. Refused with `400 unsupported_feature`: a `prompt` (the models
take no text prompt), `include[]` (no log probabilities are kept), and a
field the chosen model does not take (`lookahead`, `phrases`, or
`alternatives` on Cohere Transcribe; `transcript_style` on Nemotron).
Other refusals: `400 not_a_transcription_model`, `404 model_not_found`,
`400 invalid_request` for an unknown language, and
`400 audio_too_long` for a recording over 24 hours on Cohere Transcribe.

### The file response

- `json` (`application/json`): `{"text", "usage": {"type": "duration", "seconds"}}`.
- `text` (`text/plain`): the transcript and a newline.
- `verbose_json`: `{"task": "transcribe", "language", "duration", "text",
  "segments", "words", "usage"}`, `segments` and `words` as the
  granularities ask. A segment is `{"id", "start", "end", "text",
  "language"}`, a word `{"word", "start", "end"}`, in seconds. `language`
  is a locale (`en-US`) where OpenAI writes a name; Cohere Transcribe
  gives the request's code, or null under `auto`.
- `srt` (`text/plain`) and `vtt` (`text/vtt`): one cue per segment.

A segment ends after terminal punctuation, at a pause of 1.04 s, or 30 s
in. Nemotron's times are the 80 ms encoder rows that emitted each word;
Cohere Transcribe's are a forced alignment to 10 ms
([word times](../models/cohere-transcribe.md#word-times)), and a chunk
that cannot be aligned is one segment over its span, its words absent
from `words`.

### Streamed file transcription

With `stream=true` the response is `text/event-stream` in OpenAI's
events, sent as text becomes final:

```
data: {"type":"transcript.text.delta","delta":"The thrall's eyes flashed."}

data: {"type":"transcript.text.segment","id":0,"start":3.6,"end":4.96,"text":"The thrall's eyes flashed.","language":"en-US"}

: progress 61.44 of 1802.25 s

data: {"type":"transcript.text.done","text":"…","usage":{"type":"duration","seconds":1802.25}}
```

- `transcript.text.delta`: the next text; the deltas joined are the
  transcript.
- `transcript.text.segment`: a final segment, with its `words` when
  `timestamp_granularities[]` asks for them. Cohere Transcribe sends its
  segments together before `done`, and only when
  `timestamp_granularities[]` is given.
- `transcript.text.done`: the whole text and the usage (and
  `alternatives` when asked); under Cohere Transcribe's `auto`, keep this
  text over the deltas, which may differ from it by a space where a chunk
  joins.
- Comments: `: progress <done> of <total> s` at most once a second, and
  `: transcribing` after 10 s without an event.

The head leaves once the model is open and the language checked, so those
refusals are still statuses; an error after it is one
`data: {"error": {…}}` event before the end.

A file runs on the GPU a piece at a time: 2.56 s of audio for Nemotron, a
group of chunks for Cohere Transcribe. Beside a chat generation or other
requests it takes at most a quarter of the GPU's time, since it has no
deadline and they do. A client that closes the connection stops the
transcription before the next piece; one that does not read keeps at
most 64 KiB of events queued, and the transcription waits for it.

### Several languages

Nemotron decodes up to four languages from one encoder pass: list them in
priority order, `language=de,ar,en,auto` (`auto` only last, as the
fallback). Within each stretch of speech up to a pause, the earliest
listed language that wrote text keeps it unless a later one covers
clearly more ([languages and phrases](../models/nemotron-asr.md#languages-and-phrases)).
The response's `language` names the one chosen. The same list gives the
same choice on the file route, the live route, and `nuclis transcribe`.
A recording that switches language loses words after each switch: one
language per recording transcribes best.

### Phrases to expect

Nemotron takes no text prompt and knows no names it was not trained on.
List the names in a user's life in `phrases`
(`["Siobhan", "Dun Laoghaire"]`, at most 64, each at most 48 bytes),
spelled as they should be written, and the decoder leans toward them.
Without phrases nothing changes.

## Live transcription

`GET /v1/audio/transcriptions/stream` is a WebSocket
([RFC 6455](https://www.rfc-editor.org/rfc/rfc6455)) for a voice client's
microphone: the client streams audio as it is captured, and the server
answers with the transcript as it forms, then a final transcript with
word times when the client says the utterance ended. It runs Nemotron
ASR; Cohere Transcribe does not stream (`400 unsupported_feature`).

```sh
python3 scripts/gate/ws-transcribe.py clip.wav --language en-US   # a client in the standard library
```

The handshake is a `GET` with `upgrade: websocket`, `connection: upgrade`,
a 16-byte `sec-websocket-key`, and `sec-websocket-version: 13`; the server
answers `101` with no subprotocol and no extension. The query sets the
session:

| Parameter | In nuclis |
| --- | --- |
| `model` | a transcription model that streams. Absent: the open one if it streams, else `transcribe.model` |
| `language` | `auto` (the default), a locale (`en-US`, `de-DE`, `fr`), or a list of up to four, `auto` only last |
| `lookahead` | `0`, `3` (the default), `6`, or `13` rows of 80 ms: a chunk, and so a possible partial, every 80, 320, 560, or 1,120 ms of audio |
| `alternatives` | `true` adds every listed language's reading to each `final` |

A refusal before the upgrade is an ordinary HTTP response with the shared
error body: `426 upgrade_required` (not a WebSocket handshake),
`426 unsupported_version`, `400 bad_handshake`, `400 invalid_request`
(`param` names the parameter), `400 not_a_transcription_model`,
`400 unsupported_feature`, `404 model_not_found`, and `529 busy` when 16
live sessions run already.

### What the client sends

Binary messages of 16 kHz mono 16-bit little-endian samples, of any size
(a sample may straddle two messages), and text messages, each a JSON
command of at most 8 KiB:

| Message | Meaning |
| --- | --- |
| `{"type": "finish"}` | the utterance ended: the audio before it is transcribed to its end, a `final` follows, and the next audio begins a new utterance |
| `{"type": "reset"}` | drop the utterance in progress and the audio waiting, with no `final` |
| `{"type": "language", "language": "de-DE"}` | the language, or a list (`"ar,en,auto"`), from the next chunk on |
| `{"type": "phrases", "phrases": ["Siobhan"]}` | names to expect from the next chunk on (`[]` clears them); send it first to have them from the start |

A command applies after all the audio sent before it. The transcript does
not depend on how the client splits its audio or how fast it sends it.

### What the server sends

Text messages, each a JSON event:

```json
{"type": "ready", "model": "nemotron-asr-0.6b", "lookahead": 3, "language": "auto", "sample_rate": 16000}
{"type": "partial", "text": "Kenneth and Beth refrain from telling", "audio_seconds": 2.813}
{"type": "final", "text": "Kenneth and Beth refrain from telling the other girls.", "language": "en-US", "words": [{"word": "Kenneth", "start": 0.800, "end": 1.200}], "audio_seconds": 4.160}
{"type": "error", "code": "invalid_message", "message": "a text message is a JSON object with a \"type\""}
```

- `ready`: the model is open and the session's recognizer exists; audio
  sent before it waits.
- `partial`: a chunk changed the text. It is the utterance's whole text
  so far, never a delta, so a client replaces the last one;
  `audio_seconds` is the audio it covers.
- `final`: after `finish`, the text (equal to `nuclis transcribe`'s for
  the same samples, lookahead, and language), the language tag the model
  emitted (or null), the words with their times from the utterance's
  start, the utterance's length, and `alternatives` when asked. A
  `finish` with no audio gives an empty final.
- `error`: a stable `code`. The session continues unless a close follows.

| Event `code` / close | When |
| --- | --- |
| `invalid_message` | a text message that is no command, over 8 KiB, or a bad `phrases` list (the list stays) |
| `invalid_language` | a `language` command naming no language of the model (the language stays); for the query's, close `1008` |
| `audio_backlog`, close `1008` | more than 10 s of audio waits for the GPU |
| `model_failed` | the transcription failed on the device: the utterance is dropped and the session continues; if the model did not open, close `1011` |
| `model_too_large`, close `1011` | the model needs more than the memory budget leaves |
| `busy`, close `1013` | the memory it needs is held by a running request, or another transcription model is in use; retry |

### Closing and limits

The client closes with a close frame; the server answers it once the
`finish` sent before it is answered, within 5 s. A client that
disconnects without one stops its session at once. Pings are answered
with pongs. The server closes with `1001` when it stops, `1002` for a
frame RFC 6455 forbids, `1007` for text that is not UTF-8, `1008` after
60 s with nothing received or 1 MiB of events unread, `1009` for a
message over 1 MiB, and `1013` when two clients race for the last of the
16 sessions. Each session runs on the GPU one encoder chunk at a time,
between a chat generation's steps, so sessions and a generation take
turns.

**For a voice assistant.** Stream the microphone continuously; send
`finish` when the turn ends (the client's voice activity detection
decides) and read the `final`; the next audio starts the next utterance.
Send `reset` to drop an utterance the assistant ignores. Echo
cancellation, so the assistant does not hear its own voice, is the
client's.

A minimal client with the `websockets` package, sending a file at real
time as a microphone would (faster, a long clip passes the 10 s backlog):

```python
import json, time, wave
from websockets.sync.client import connect

with connect("ws://127.0.0.1:9000/v1/audio/transcriptions/stream?language=en-US") as ws, \
        wave.open("clip.wav") as clip:  # 16 kHz mono 16-bit
    print(ws.recv())                     # ready
    while chunk := clip.readframes(320):  # 20 ms a message
        ws.send(chunk)
        time.sleep(0.02)
    ws.send(json.dumps({"type": "finish"}))
    while (event := json.loads(ws.recv()))["type"] != "final":
        print(event)
    print(event["text"])
```
