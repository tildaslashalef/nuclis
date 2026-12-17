#!/usr/bin/env python3
"""`POST /v1/audio/transcriptions` against `nuclis transcribe`, and long
recordings through it. The gates (verify.zon) of both transcription models
and the measurements of docs/benchmarks/record/api.md § File transcription:

    transcription-check.py route --model PATH  # the corpus: route text == CLI text, per clip
    transcription-check.py long --model PATH   # synthetic 5- and 30-minute recordings
    transcription-check.py long --model PATH --minutes 30 --chat gemma-4-e4b-qat   # beside a chat

Each run starts a fresh `nuclis serve` (`--nuclis`, default the fresh
./zig-out/bin/nuclis) under a temporary NUCLIS_HOME whose registry names
the model at PATH `transcription-check` (with `--chat`, the user's
own home and catalogue names instead), so the user's configuration is not
read; `--backend` is the server's and the command's. The corpus is fetched by
`scripts/fixtures/speech-corpus.py fetch` into the main checkout's `.zig-cache/data/speech/`.

`route`: every clip goes through the route (`response_format=json`,
`language` its locale) and through `nuclis transcribe --json --language`
on the same backend; the two texts must be equal, byte for byte.

`long`: a recording is built from the corpus clips of `--languages`
(default `en-US`, the 40 LibriSpeech clips: one speaker's language, as a
note-taking app records) in a seeded order, 16-bit 16 kHz mono, each clip
followed by a silence of 1.5 to 3 s, until it reaches the duration
(`--minutes`, default 5 and 30), under
`.zig-cache/transcription/` (never committed). It is transcribed with
`response_format=verbose_json` while the server's RSS is sampled. Checks:
every segment lies within one clip's span, widened by one 80 ms row, so
every join is a segment boundary; the words of each clip's segments equal
the clip transcribed alone (`nuclis transcribe` of the same samples) but
for at most `--max-drift` of the words (edits over words: the encoder's
and the decoder's state carry from one clip into the next, so a clip's
first words can differ; the word error rate against the corpus's
references is reported for both); and the peak
RSS of the longest recording exceeds the shortest's by at most the bytes
its larger upload adds plus `--rss-margin-mb`. Then once with
`stream=true`: the time to the first segment event. With `--chat`, a
chat stream runs during the transcription and alone, for its rate.

PATH is a GGUF or a checkpoint directory. For Cohere Transcribe's GGUF
(`cohere_v2`, as `nuclis inspect` reads it), `route` requires
the model's listing to name exactly the 14 languages in `CODES`, and
takes the `CLIPS` clips of the corpus in them, each under its code. Before
them, a German and a Japanese recording of several chunks: `srt` and `vtt`
must be the command's bytes, and the segments and words of `verbose_json`
and of the stream's events those of its `--json --segments`; the German
one's text with `transcript_style=clean` that of `--clean`.
`long` sends the pinned Japanese clip, repeated past one 35 s chunk,
under `ja` and `auto`, then the same recordings as above under `--code`
(default `en`), all with `stream=true`. Each time the deltas joined, the
`done` event and `nuclis transcribe` on the same file must give one text,
in one delta per chunk of the command's that has text, the first within
the first half of the wait for `done` (0.8 of it for the Japanese clip's
three chunks). On Metal the server's request log must show that it
transcribed several chunks together. The word error rate against the
corpus's references is at most `--max-wer`, and the peak RSS as above.

Both modes fail when the server says the model runs on another backend
than `--backend`, or the command reports another.

Standard library only; `afconvert` (macOS) decodes LibriSpeech's FLAC.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass, field
from typing import Any, cast

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import serve  # noqa: E402
import wer  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / ".zig-cache/transcription"
RATE = 16000
ROW = 0.08
ENTRY = "transcription-check"
Json = dict[str, Any]

# Cohere Transcribe's languages, and the corpus clips in them.
CODES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
CLIPS = 65
# Its longest chunk, in seconds.
CHUNK_S = 35.0
JAPANESE = ROOT / "fixtures/cohere_transcribe/fleurs-ja/clip.wav"


# A server that does not start fails the same way as everything else here.
Failure = serve.Failed


class Server(serve.Server):
    """A fresh `nuclis serve` with the transcription model open: alone under
    a temporary root that registers it, or beside `chat` under the user's."""

    def __init__(self, nuclis: str, model: str, chat: str | None = None, backend: str = "metal") -> None:
        env = dict(os.environ)
        self.home: tempfile.TemporaryDirectory[str] | None = None
        if chat is None:
            self.home = tempfile.TemporaryDirectory(prefix="nuclis-transcription-")
            config = {"schema_version": 1, "models": {ENTRY: {"kind": "transcription", "path": model}}}
            pathlib.Path(self.home.name, "nuclis.json").write_text(json.dumps(config))
            env["NUCLIS_HOME"] = self.home.name
            args = ["--model", ENTRY]
            self.model = ENTRY
        else:
            args = ["--model", model, "--model", chat]
            self.model = model
        super().__init__(nuclis, [*args, "--backend", backend], env=env)

    def close(self) -> None:
        self.stop()
        if self.home is not None:
            self.home.cleanup()


def multipart(fields: list[tuple[str, str]], audio: bytes, filename: str) -> tuple[bytes, str]:
    return serve.multipart(fields, "file", filename, "application/octet-stream", audio)


def post(port: int, fields: list[tuple[str, str]], audio: bytes, filename: str) -> bytes:
    body, content_type = multipart(fields, audio, filename)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    connection.request("POST", "/v1/audio/transcriptions", body, {"content-type": content_type})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    if response.status != 200:
        raise Failure(f"HTTP {response.status}: {data[:400]!r}")
    return data


def transcribe_http(port: int, fields: list[tuple[str, str]], audio: bytes, filename: str) -> Json:
    return cast(Json, json.loads(post(port, fields, audio, filename)))


@dataclass
class Streamed:
    first_segment_s: float | None = None
    segments: list[Json] = field(default_factory=list)
    deltas: list[str] = field(default_factory=list)
    first_delta_s: float | None = None
    done: Json | None = None
    done_s: float = 0.0
    progress: int = 0


def transcribe_stream(port: int, fields: list[tuple[str, str]], audio: bytes, filename: str) -> Streamed:
    body, content_type = multipart([*fields, ("stream", "true")], audio, filename)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    started = time.monotonic()
    connection.request("POST", "/v1/audio/transcriptions", body, {"content-type": content_type})
    response = connection.getresponse()
    if response.status != 200:
        raise Failure(f"HTTP {response.status}: {response.read()[:400]!r}")
    out = Streamed()
    for raw in response:
        line = raw.decode().rstrip("\n")
        if line.startswith(": progress"):
            out.progress += 1
        if not line.startswith("data: "):
            continue
        event = cast(Json, json.loads(line[len("data: ") :]))
        kind = event.get("type")
        if kind == "transcript.text.segment":
            if out.first_segment_s is None:
                out.first_segment_s = time.monotonic() - started
            out.segments.append(event)
        elif kind == "transcript.text.delta":
            if out.first_delta_s is None:
                out.first_delta_s = time.monotonic() - started
            out.deltas.append(cast(str, event["delta"]))
        elif kind == "transcript.text.done":
            out.done = event
            out.done_s = time.monotonic() - started
        else:
            raise Failure(f"unexpected event {line[:200]}")
    connection.close()
    return out


def cli(
    nuclis: str,
    model: str,
    path: pathlib.Path,
    language: str,
    backend: str,
    *,
    stream: bool = False,
    alternatives: bool = False,
) -> Json:
    command = [
        nuclis,
        "transcribe",
        str(path),
        "--json",
        "--backend",
        backend,
        "--model",
        model,
        "--language",
        language,
    ]
    if stream:
        command.append("--stream")
    if alternatives:
        command.append("--alternatives")
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise Failure(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr}")
    report = cast(Json, json.loads(done.stdout))
    if report["backend"] != backend:
        raise Failure(f"nuclis transcribe ran on {report['backend']}, not {backend}")
    return report


def cli_output(args: argparse.Namespace, path: pathlib.Path, language: str, *flags: str) -> bytes:
    command = [args.nuclis, "transcribe", str(path), "--backend", args.backend]
    command += ["--model", args.model, "--language", language, *flags]
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode != 0:
        raise Failure(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr.decode(errors='replace')}")
    return done.stdout


def corpus(speech: pathlib.Path) -> list[Json]:
    clips = cast(list[Json], json.loads(wer.CORPUS.read_text())["clips"])
    for clip in clips:
        if not (speech / clip["file"]).is_file():
            raise Failure(f"{speech / clip['file']}: missing; run python3 scripts/fixtures/speech-corpus.py fetch")
    return clips


def is_cohere(args: argparse.Namespace) -> bool:
    """Whether --model is Cohere Transcribe's GGUF, by the architecture its header declares."""
    if not str(args.model).endswith(".gguf"):
        return False
    command = [args.nuclis, "inspect", "--json", "--model", args.model]
    done = subprocess.run(command, capture_output=True, check=False)
    if done.returncode != 0:
        raise Failure(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr.decode(errors='replace')}")
    return cast(Json, json.loads(done.stdout))["architecture"] == "cohere_v2"


def get_json(port: int, path: str) -> Json:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    connection.request("GET", path)
    response = connection.getresponse()
    data = response.read()
    connection.close()
    if response.status != 200:
        raise Failure(f"GET {path}: HTTP {response.status}")
    return cast(Json, json.loads(data))


def served_model(server: Server, backend: str) -> Json:
    """The model's listing, once the server says it runs on `backend`."""
    details = cast(Json, get_json(server.port, f"/v1/models/{server.model}")["nuclis"])
    if details["backend"] != backend:
        raise Failure(f"the server runs the model on {details['backend']}, not {backend}")
    return details


def with_codes(clips: list[Json], codes: list[str]) -> list[Json]:
    """The clips of the languages in `codes`, their locales as codes."""
    kept = [{**c, "language": c["language"].split("-")[0]} for c in clips]
    return [c for c in kept if c["language"] in codes]


def check_times(verbose: Json, streamed: Streamed, segments: list[Json]) -> str | None:
    """Why the route's segments and words are not the command's `segments`."""
    words = [w for s in segments for w in s["words"]]
    if not words:
        return "the command timed no word"
    if verbose["words"] != words:
        return "verbose_json: the words differ"
    if verbose["segments"] != [{k: v for k, v in s.items() if k != "words"} for s in segments]:
        return "verbose_json: the segments differ"
    if [{k: v for k, v in s.items() if k != "type"} for s in streamed.segments] != segments:
        return "stream: the segment events differ"
    if streamed.done is None or not "".join(streamed.deltas) == streamed.done["text"] == verbose["text"]:
        return "stream: the texts differ"
    return None


def formats(args: argparse.Namespace, server: Server) -> None:
    """The answers with times, byte for byte the command's, on recordings of
    several chunks: one with spaces between words, one without."""
    german, _ = build([c for c in corpus(args.speech) if c["language"] == "de-DE"], args.speech, 0.8)
    for path, language in ((german, "de"), (japanese_recording(), "ja")):
        audio = path.read_bytes()
        fields = [("model", server.model), ("language", language)]
        for subtitles in ("srt", "vtt"):
            served = post(server.port, [*fields, ("response_format", subtitles)], audio, path.name)
            if served != cli_output(args, path, language, "--format", subtitles):
                raise Failure(f"{path.name}: the route's {subtitles} differs from nuclis transcribe's")
        both = [*fields, ("timestamp_granularities[]", "segment"), ("timestamp_granularities[]", "word")]
        verbose = transcribe_http(server.port, [*both, ("response_format", "verbose_json")], audio, path.name)
        streamed = transcribe_stream(server.port, both, audio, path.name)
        segments = json.loads(cli_output(args, path, language, "--json", "--segments"))["segments"]
        problem = check_times(verbose, streamed, segments)
        if problem:
            raise Failure(f"{path.name}: {problem}")
        print(f"{path.name}: srt, vtt, verbose_json and stream equal, {len(segments)} segments")
    fields = [("model", server.model), ("language", "de"), ("transcript_style", "clean")]
    clean = transcribe_http(server.port, fields, german.read_bytes(), german.name)
    if clean["text"] != json.loads(cli_output(args, german, "de", "--json", "--clean"))["text"]:
        raise Failure(f"{german.name}: the clean text differs from nuclis transcribe --clean's")
    print(f"{german.name}: the clean text equal")


def route(args: argparse.Namespace) -> int:
    clips = corpus(args.speech)
    server = Server(args.nuclis, args.model, backend=args.backend)
    started = time.monotonic()
    different = 0
    audio_s = 0.0
    try:
        listed = served_model(server, args.backend)
        if is_cohere(args):
            if listed["languages"] != CODES:
                raise Failure(f"the server lists {listed['languages']}, not {CODES}")
            clips = with_codes(clips, CODES)
            if len(clips) != CLIPS:
                raise Failure(f"{len(clips)} clips of the corpus are in its languages, not {CLIPS}")
            formats(args, server)
        for clip in clips:
            path = args.speech / clip["file"]
            served = transcribe_http(
                server.port, [("model", server.model), ("language", clip["language"])], path.read_bytes(), path.name
            )
            alone = cli(args.nuclis, args.model, path, clip["language"], args.backend)
            audio_s += cast(float, alone["audio_seconds"])
            same = served["text"] == alone["text"]
            different += not same
            print(f"{clip['id']:<34} {'same' if same else 'DIFFERENT'}")
            if not same:
                print(f"  route {served['text']!r}\n  cli   {alone['text']!r}")
    finally:
        server.close()
    print(
        f"\n{len(clips) - different} of {len(clips)} clips equal ({audio_s:.1f} s of audio, {time.monotonic() - started:.1f} s)"
    )
    return 1 if different else 0


# ----- long recordings -----


def read_wav(data: bytes) -> list[float] | bytes:
    """A 16 kHz mono WAV's samples: 16-bit as bytes, float as values."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise Failure("not a WAV")
    at = 12
    tag = bits = 0
    while at + 8 <= len(data):
        chunk, size = data[at : at + 4], struct.unpack_from("<I", data, at + 4)[0]
        body = data[at + 8 : at + 8 + size]
        if chunk == b"fmt ":
            tag, channels, rate = struct.unpack_from("<HHI", body)
            bits = struct.unpack_from("<H", body, 14)[0]
            if tag == 0xFFFE:
                tag = struct.unpack_from("<H", body, 24)[0]
            if channels != 1 or rate != RATE:
                raise Failure(f"a WAV of {channels} channels at {rate} Hz")
        elif chunk == b"data":
            if tag == 1 and bits == 16:
                return body
            if tag == 3 and bits == 32:
                return list(struct.unpack(f"<{len(body) // 4}f", body))
            raise Failure(f"WAV format {tag}/{bits}")
        at += 8 + size + (size & 1)
    raise Failure("a WAV without data")


def pcm16(samples: list[float] | bytes) -> bytes:
    if isinstance(samples, bytes):
        return samples
    return struct.pack(f"<{len(samples)}h", *(max(-32768, min(32767, round(s * 32768))) for s in samples))


def wav16(pcm: bytes) -> bytes:
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(pcm),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        RATE,
        2 * RATE,
        2,
        16,
        b"data",
        len(pcm),
    )
    return header + pcm


def clip_pcm(path: pathlib.Path) -> bytes:
    """The clip as 16-bit samples, cached under .zig-cache/transcription/clips."""
    cached = CACHE / "clips" / (path.stem + ".wav")
    if not cached.is_file():
        cached.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".wav":
            data = path.read_bytes()
        else:
            with tempfile.TemporaryDirectory() as directory:
                out = pathlib.Path(directory, "clip.wav")
                subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEF32@16000", "-c", "1", str(path), str(out)], check=True
                )
                data = out.read_bytes()
        cached.write_bytes(wav16(pcm16(read_wav(data))))
    return cast(bytes, read_wav(cached.read_bytes()))


@dataclass
class Placed:
    clip: Json
    start: float
    end: float


def build(clips: list[Json], speech: pathlib.Path, minutes: float) -> tuple[pathlib.Path, list[Placed]]:
    """The recording of about `minutes`, and where each clip sits in it."""
    order = random.Random(1)
    target = minutes * 60 * RATE
    pieces: list[bytes] = []
    placed: list[Placed] = []
    samples = 0
    while samples < target:
        shuffled = clips[:]
        order.shuffle(shuffled)
        for clip in shuffled:
            pcm = clip_pcm(speech / clip["file"])
            placed.append(Placed(clip, samples / RATE, (samples + len(pcm) // 2) / RATE))
            pieces.append(pcm)
            samples += len(pcm) // 2
            silence = order.choice((1.5, 2.0, 2.5, 3.0))
            pieces.append(bytes(2 * round(silence * RATE)))
            samples += round(silence * RATE)
            if samples >= target:
                break
    languages = "-".join(sorted({c["language"] for c in clips}))
    path = CACHE / f"long-{minutes:g}min-{languages}.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav16(b"".join(pieces)))
    return path, placed


def alone_texts(args: argparse.Namespace, clips: list[Json]) -> dict[str, list[str]]:
    """Each clip's words, transcribed alone from the same 16-bit samples under `auto`."""
    out: dict[str, list[str]] = {}
    for clip in clips:
        clip_pcm(args.speech / clip["file"])
        path = CACHE / "clips" / (pathlib.Path(clip["file"]).stem + ".wav")
        out[clip["id"]] = wer.normalize(cli(args.nuclis, args.model, path, "auto", args.backend)["text"])
    return out


@dataclass
class Long:
    minutes: float
    upload: int
    audio_s: float
    wall_s: float
    peak_rss: int
    idle_rss: int
    segments: int
    score: Score


@dataclass
class Score:
    """Segments outside every clip's span; edits against the clips alone over
    their words, and clips unequal; the long recording's and the clips
    alone's edits against the references, over the references' words."""

    misplaced: list[str]
    drift: int = 0
    words: int = 0
    unequal: int = 0
    errors: int = 0
    alone_errors: int = 0
    reference_words: int = 0


def check_segments(result: Json, placed: list[Placed], alone: dict[str, list[str]]) -> Score:
    misplaced: list[str] = []
    by_clip: list[list[str]] = [[] for _ in placed]
    k = 0
    for segment in cast(list[Json], result["segments"]):
        start, end = cast(float, segment["start"]), cast(float, segment["end"])
        while k < len(placed) and placed[k].end + ROW < start:
            k += 1
        if k == len(placed) or not (placed[k].start - ROW <= start and end <= placed[k].end + ROW + 1e-9):
            misplaced.append(f"{start:.2f}-{end:.2f} {segment['text'][:60]!r}")
            continue
        by_clip[k].append(cast(str, segment["text"]))
    score = Score(misplaced)
    for p, texts in zip(placed, by_clip, strict=True):
        got = wer.normalize(" ".join(texts))
        want = alone[p.clip["id"]]
        reference = wer.normalize(p.clip.get("normalized") or p.clip.get("text", ""))
        e = wer.edits(want, got)
        score.drift += e
        score.words += len(want)
        score.unequal += e > 0
        score.errors += wer.edits(reference, got)
        score.alone_errors += wer.edits(reference, want)
        score.reference_words += len(reference)
    return score


def chat_rate(port: int, model: str, stop: threading.Event | None, out: list[float]) -> None:
    """Streams a long chat answer; appends its content chunks per second (while `stop` is unset, if given)."""
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1200,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Tell a long story about a lighthouse keeper, in plain prose."}],
    }
    times = [
        at
        for at, chunk in serve.chat_stream(port, body, timeout=3600)
        if serve.content(chunk) and (stop is None or not stop.is_set())
    ]
    if len(times) > 1:
        out.append((len(times) - 1) / (times[-1] - times[0]))


class PeakRss:
    """The server's largest RSS while the block runs, sampled every 50 ms."""

    def __init__(self, server: Server) -> None:
        self.server = server
        self.idle = self.peak = server.rss()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample)

    def sample(self) -> None:
        while not self.stop.wait(0.05):
            self.peak = max(self.peak, self.server.rss())

    def __enter__(self) -> PeakRss:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop.set()
        self.thread.join()


def check_stream(streamed: Streamed, alone: Json, first: float = 0.5) -> str | None:
    """Why the events are not the command's transcript, sent as it was made:
    the first delta within `first` of the wait for `done`."""
    if streamed.done is None:
        return "the stream ended without its done event"
    text = cast(str, streamed.done["text"])
    if "".join(streamed.deltas) != text:
        return "the deltas joined differ from the done event's text"
    if text != alone["text"]:
        return "the route's text differs from nuclis transcribe's"
    expected = sum(1 for c in cast(list[Json], alone["chunks"]) if c["text"])
    if len(streamed.deltas) != expected:
        return f"{len(streamed.deltas)} deltas for {expected} chunks with text"
    if expected * CHUNK_S < cast(float, alone["audio_seconds"]):
        return f"{expected} chunks with text cannot cover {alone['audio_seconds']:.1f} s"
    if streamed.first_delta_s is None or streamed.first_delta_s > first * streamed.done_s:
        return f"the first delta came at {streamed.first_delta_s} s, done at {streamed.done_s:.1f} s"
    return None


def largest_group(server: Server) -> int:
    """The most chunks the server transcribed together for its last
    transcription, from its request log, written once the response ended."""
    assert server.home is not None
    for _ in range(50):
        for log in sorted(pathlib.Path(server.home.name, "logs").glob("serve-*.jsonl"), reverse=True):
            found = logged_group(log.read_text())
            if found is not None:
                return found
        time.sleep(0.1)
    raise Failure("the request log has no transcription that ended")


def logged_group(log: str) -> int | None:
    for line in reversed(log.splitlines()):
        entry = cast(Json, json.loads(line))
        if entry["event"] == "request.end" and "largest_group" in entry:
            return cast(int, entry["largest_group"])
    return None


def japanese_recording() -> pathlib.Path:
    """The pinned clip eight times, 2 s apart: 96 s."""
    clip = pcm16(read_wav(JAPANESE.read_bytes()))
    path = CACHE / "long-japanese.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav16((clip + bytes(2 * 2 * RATE)) * 8))
    return path


def japanese(args: argparse.Namespace) -> None:
    """Chunks that join without a space, the language named and detected."""
    path = japanese_recording()
    server = Server(args.nuclis, args.model, backend=args.backend)
    try:
        served_model(server, args.backend)
        for language in ("ja", "auto"):
            fields = [("model", server.model), ("language", language)]
            streamed = transcribe_stream(server.port, fields, path.read_bytes(), path.name)
            alone = cli(args.nuclis, args.model, path, language, args.backend)
            # Three chunks, two of them together: the first is a large share.
            problem = check_stream(streamed, alone, first=0.8)
            if problem is None and " " in cast(str, alone["text"]):
                problem = "a space in the text"
            if problem:
                raise Failure(f"Japanese under {language}: {problem}")
            print(
                f"Japanese under {language}: {len(streamed.deltas)} deltas, {alone['audio_seconds']:.1f} s of audio;"
                f" first delta at {streamed.first_delta_s:.1f} of {streamed.done_s:.1f} s; text equal to the command's",
                flush=True,
            )
    finally:
        server.close()


def long_cohere(args: argparse.Namespace) -> int:
    clips = [c for c in corpus(args.speech) if c["language"].split("-")[0] == args.code]
    if not clips:
        raise Failure(f"no clip of the corpus is in {args.code}")
    japanese(args)
    failed = False
    sizes: list[tuple[int, int]] = []
    for m in sorted(float(m) for m in str(args.minutes).split(",")):
        path, placed = build(clips, args.speech, m)
        audio = path.read_bytes()
        server = Server(args.nuclis, args.model, backend=args.backend)
        try:
            served_model(server, args.backend)
            with PeakRss(server) as rss:
                started = time.monotonic()
                fields = [("model", server.model), ("language", args.code)]
                streamed = transcribe_stream(server.port, fields, audio, path.name)
                wall = time.monotonic() - started
            group = largest_group(server)
        finally:
            server.close()
        # The CPU transcribes one chunk at a time.
        if args.backend == "metal" and group < 2:
            raise Failure(f"{m:g} min: the server never transcribed two chunks together")
        sizes.append((len(audio), rss.peak))
        alone = cli(args.nuclis, args.model, path, args.code, args.backend)
        problem = check_stream(streamed, alone)
        if problem:
            raise Failure(f"{m:g} min: {problem}")
        text = cast(str, alone["text"])
        reference = [w for p in placed for w in wer.normalize(p.clip.get("normalized") or p.clip.get("text", ""))]
        errors = wer.edits(reference, wer.normalize(text))
        rate = errors / len(reference)
        seconds = cast(float, alone["audio_seconds"])
        failed |= rate > args.max_wer
        print(
            f"{m:g} min: {len(placed)} clips, {len(streamed.deltas)} deltas, the first at {streamed.first_delta_s:.1f} s, at most {group} chunks together,"
            f" {seconds:.1f} s of audio in {wall:.1f} s ({seconds / wall:.1f}x); text equal to the command's; WER {errors}/{len(reference)} = {rate:.2%}"
            f" (at most {args.max_wer:.2%}); peak RSS {rss.peak >> 20} MiB (idle {rss.idle >> 20},"
            f" upload {len(audio) / (1 << 20):.1f} MiB)",
            flush=True,
        )
    grown, allowed = sizes[-1][1] - sizes[0][1], sizes[-1][0] - sizes[0][0] + (args.rss_margin_mb << 20)
    if len(sizes) > 1:
        print(f"peak RSS growth {grown / (1 << 20):.1f} MiB (at most {allowed / (1 << 20):.1f})")
        failed |= grown > allowed
    return 1 if failed else 0


def long(args: argparse.Namespace) -> int:
    if is_cohere(args):
        return long_cohere(args)
    languages = str(args.languages).split(",")
    clips = [c for c in corpus(args.speech) if "all" in languages or c["language"] in languages]
    minutes = sorted(float(m) for m in str(args.minutes).split(","))
    print("transcribing each clip alone…")
    alone = alone_texts(args, clips)
    results: list[Long] = []
    for m in minutes:
        path, placed = build(clips, args.speech, m)
        audio = path.read_bytes()
        server = Server(args.nuclis, args.model, args.chat, args.backend)
        try:
            served_model(server, args.backend)
            idle = server.rss()
            peak = [idle]
            running = threading.Event()
            running.set()

            def sample(server: Server = server, peak: list[int] = peak, running: threading.Event = running) -> None:
                while running.is_set():
                    peak[0] = max(peak[0], server.rss())
                    time.sleep(0.05)

            sampler = threading.Thread(target=sample)
            sampler.start()
            rates: list[float] = []
            chat_thread: threading.Thread | None = None
            stop = threading.Event()
            if args.chat:
                chat_thread = threading.Thread(target=chat_rate, args=(server.port, args.chat, stop, rates))
                chat_thread.start()
                time.sleep(2)
            started = time.monotonic()
            fields = [("model", server.model), ("response_format", "verbose_json"), ("language", "auto")]
            result = transcribe_http(server.port, fields, audio, path.name)
            wall = time.monotonic() - started
            stop.set()
            running.clear()
            sampler.join()
            if chat_thread is not None:
                chat_thread.join()
                alone_rates: list[float] = []
                chat_rate(server.port, args.chat, None, alone_rates)
                print(
                    f"  chat: {rates[0] if rates else 0:.1f} tokens/s beside the transcription, {alone_rates[0]:.1f} alone"
                )
            streamed = transcribe_stream(server.port, fields[:1] + fields[2:], audio, path.name)
        finally:
            server.close()
        score = check_segments(result, placed, alone)
        if (
            streamed.done is None
            or streamed.done["text"] != result["text"]
            or "".join(streamed.deltas) != result["text"]
        ):
            raise Failure("the stream's text differs from the response's")
        audio_s = cast(float, result["duration"])
        r = Long(m, len(audio), audio_s, wall, peak[0], idle, len(cast(list[Json], result["segments"])), score)
        results.append(r)
        print(
            f"{m:g} min: {len(placed)} clips, {r.segments} segments, {audio_s:.1f} s of audio in {wall:.1f} s "
            f"({audio_s / wall:.1f}× real time); first segment {streamed.first_segment_s or 0:.2f} s into the stream "
            f"({streamed.progress} progress comments); upload {len(audio) / 2**20:.1f} MiB; RSS {idle / 2**20:.0f} MiB idle, "
            f"peak {peak[0] / 2**20:.0f} MiB; {score.drift} word edits against the clips alone in {score.words} words "
            f"({score.drift / max(1, score.words):.2%}), {score.unequal} clips unequal; WER against the references "
            f"{score.errors / max(1, score.reference_words):.2%} (the clips alone {score.alone_errors / max(1, score.reference_words):.2%}); "
            f"{len(score.misplaced)} segments across a join"
        )
        for line in score.misplaced[:10]:
            print(f"  across a join: {line}")
    failed = False
    for r in results:
        if r.score.misplaced:
            print(f"FAIL {r.minutes:g} min: {len(r.score.misplaced)} segments cross a join", file=sys.stderr)
            failed = True
        if r.score.drift > args.max_drift * r.score.words:
            print(f"FAIL {r.minutes:g} min: {r.score.drift} word edits, above {args.max_drift:.1%}", file=sys.stderr)
            failed = True
    if len(results) > 1 and not args.chat:
        short, longest = results[0], results[-1]
        allowed = (longest.upload - short.upload) + args.rss_margin_mb * 2**20
        grown = longest.peak_rss - short.peak_rss
        print(
            f"peak RSS {short.minutes:g} → {longest.minutes:g} min: +{grown / 2**20:.0f} MiB (allowed +{allowed / 2**20:.0f})"
        )
        if grown > allowed:
            print("FAIL: peak RSS grows with the duration beyond the upload", file=sys.stderr)
            failed = True
    return 1 if failed else 0


def build_fixture_join() -> pathlib.Path:
    """Four pinned fixtures joined by silence, under .zig-cache/transcription/."""
    fixtures = ROOT / "fixtures"
    parts = [
        (fixtures / "embeddinggemma/embeddinggemma-inputs/speech-2.wav", 1.2),
        (fixtures / "embeddinggemma/embeddinggemma-inputs/speech-1.wav", 1.7),
        (fixtures / "nemotron_asr/fleurs-de/clip.wav", 1.1),
        (fixtures / "nemotron_asr/librispeech/clip.wav", 0.0),
    ]
    pieces: list[bytes] = []
    for path, gap in parts:
        raw = read_wav(path.read_bytes())
        pcm = raw if isinstance(raw, bytes) else pcm16(raw)
        pieces.append(pcm)
        if gap > 0:
            pieces.append(bytes(2 * round(gap * RATE)))
    CACHE.mkdir(parents=True, exist_ok=True)
    out = CACHE / "fixtures-join4.wav"
    out.write_bytes(wav16(b"".join(pieces)))
    return out


def languages(args: argparse.Namespace) -> int:
    """Multi-language arbiter gate: stream == pieced on CPU and Metal, and
    list order flips equal-coverage choice on fleurs-de."""
    join4 = build_fixture_join()
    fleurs_de = ROOT / "fixtures/nemotron_asr/fleurs-de/clip.wav"
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    for backend in backends:
        pieced = cli(args.nuclis, args.model, join4, "de-DE,ar,en-US,auto", backend, alternatives=True)
        streamed = cli(args.nuclis, args.model, join4, "de-DE,ar,en-US,auto", backend, stream=True, alternatives=True)
        if pieced["text"] != streamed["text"]:
            raise Failure(
                f"{backend} join4 pieced != stream:\n  pieced: {pieced['text']!r}\n  stream: {streamed['text']!r}"
            )
        if backend == "cpu" and pieced["tokens"] != streamed["tokens"]:
            raise Failure("cpu join4 tokens differ between pieced and --stream")
        alts = cast(list[Json], pieced.get("alternatives") or [])
        if len(alts) != 4:
            raise Failure(f"{backend} join4 expected 4 alternatives, got {len(alts)}")
        for alt in alts:
            for key in ("language", "text", "tokens", "text_rows"):
                if key not in alt:
                    raise Failure(f"{backend} alternative missing {key}: {alt}")
        if alts[3]["language"] != "auto" or not alts[3].get("tag"):
            raise Failure(f"{backend} join4 auto alternative missing emitted tag: {alts[3]}")

        de_pieced = cli(args.nuclis, args.model, fleurs_de, "de-DE,en-US", backend)
        de_stream = cli(args.nuclis, args.model, fleurs_de, "de-DE,en-US", backend, stream=True)
        en_pieced = cli(args.nuclis, args.model, fleurs_de, "en-US,de-DE", backend)
        en_stream = cli(args.nuclis, args.model, fleurs_de, "en-US,de-DE", backend, stream=True)
        if de_pieced["text"] != de_stream["text"] or en_pieced["text"] != en_stream["text"]:
            raise Failure(f"{backend} fleurs-de pieced != stream")
        if not cast(str, de_pieced["text"]).startswith("Die"):
            raise Failure(f"{backend} de-DE,en-US expected 'Die...', got {de_pieced['text']!r}")
        if not cast(str, en_pieced["text"]).startswith("The"):
            raise Failure(f"{backend} en-US,de-DE expected 'The...', got {en_pieced['text']!r}")
        print(
            f"{backend}: join4 stream==pieced ({len(pieced['tokens'])} tokens, 4 alternatives); "
            f"fleurs-de order flip OK ({de_pieced['text'][:16]!r} vs {en_pieced['text'][:16]!r})"
        )
    return 0


class Tests(unittest.TestCase):
    def test_wav(self) -> None:
        pcm = struct.pack("<3h", 0, 16384, -32768)
        self.assertEqual(read_wav(wav16(pcm)), pcm)
        self.assertEqual(pcm16([0.0, 0.5, -1.0, 2.0]), struct.pack("<4h", 0, 16384, -32768, 32767))

    def test_codes(self) -> None:
        clips = [{"id": "a", "language": "de-DE"}, {"id": "b", "language": "ru-RU"}]
        self.assertEqual(with_codes(clips, ["de", "en"]), [{"id": "a", "language": "de"}])

    def test_stream(self) -> None:
        alone = {"text": "One. Two.", "audio_seconds": 60.0, "chunks": [{"text": "One."}, {"text": "Two."}]}

        def made(**changed: Any) -> Streamed:
            fields = {"deltas": ["One.", " Two."], "first_delta_s": 2.0, "done": {"text": "One. Two."}, "done_s": 5.0}
            return Streamed(**{**fields, **changed})

        self.assertIsNone(check_stream(made(), alone))
        self.assertIn("without its done", check_stream(made(done=None), alone) or "")
        self.assertIn("joined", check_stream(made(deltas=["One.", "Two."]), alone) or "")
        self.assertIn("transcribe's", check_stream(made(deltas=["One."], done={"text": "One."}), alone) or "")
        self.assertIn("1 deltas for 2", check_stream(made(deltas=["One. Two."]), alone) or "")
        self.assertIn("cannot cover", check_stream(made(), {**alone, "audio_seconds": 71.0}) or "")
        self.assertIn("first delta", check_stream(made(first_delta_s=3.9), alone) or "")
        self.assertIsNone(check_stream(made(first_delta_s=3.9), alone, first=0.8))
        self.assertIn("first delta", check_stream(made(first_delta_s=4.9), alone, first=0.8) or "")

    def test_group(self) -> None:
        ended = '{"event":"request.end","path":"/v1/audio/transcriptions","chunks":9,"largest_group":%d}\n'
        self.assertEqual(logged_group(ended % 1 + ended % 8 + '{"event":"request.start"}\n'), 8)
        self.assertIsNone(logged_group('{"event":"request.end","status":200}\n'))

    def test_times(self) -> None:
        word = {"word": "One.", "start": 0.1, "end": 0.4}
        bare = {"id": 0, "start": 0.1, "end": 0.4, "text": "One.", "language": "en"}
        segments: list[Json] = [{**bare, "words": [word]}]
        verbose: Json = {"text": "One.", "segments": [bare], "words": [word]}
        event = {"type": "transcript.text.segment", **segments[0]}
        streamed = Streamed(segments=[event], deltas=["One."], done={"text": "One."})
        self.assertIsNone(check_times(verbose, streamed, segments))
        self.assertIn("no word", check_times(verbose, streamed, [{**bare, "words": []}]) or "")
        self.assertIn("words differ", check_times({**verbose, "words": []}, streamed, segments) or "")
        self.assertIn("segments differ", check_times({**verbose, "segments": []}, streamed, segments) or "")
        self.assertIn("events differ", check_times(verbose, Streamed(done={"text": "One."}), segments) or "")
        wrong = Streamed(segments=[event], deltas=["One."], done={"text": "Two."})
        self.assertIn("texts differ", check_times(verbose, wrong, segments) or "")

    def test_placement(self) -> None:
        placed = [Placed({"id": "a"}, 0.0, 2.0), Placed({"id": "b"}, 4.0, 6.0)]
        alone = {"a": ["one", "two"], "b": ["three"]}
        result = {
            "segments": [
                {"start": 0.0, "end": 1.0, "text": "One"},
                {"start": 1.2, "end": 2.08, "text": "two."},
                {"start": 3.92, "end": 5.0, "text": "Three!"},
            ]
        }
        score = check_segments(result, placed, alone)
        self.assertEqual((score.misplaced, score.drift, score.words, score.unequal), ([], 0, 3, 0))
        across = {"segments": [{"start": 1.0, "end": 4.5, "text": "two three"}]}
        score = check_segments(across, placed, alone)
        self.assertEqual(len(score.misplaced), 1)
        self.assertEqual((score.drift, score.unequal), (3, 2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("route", "long", "languages", "self-test"))
    parser.add_argument("--nuclis", default=str(ROOT / "zig-out/bin/nuclis"), help="the binary to run")
    parser.add_argument("--model", help="a GGUF or a checkpoint directory (with --chat, a catalogue name)")
    parser.add_argument("--backend", default="metal", choices=("cpu", "metal"), help="the CLI's, as the server's")
    parser.add_argument("--backends", default="metal,cpu", help="languages: comma-separated backends to check")
    parser.add_argument("--speech", type=pathlib.Path, default=wer.SPEECH, help="the fetched corpus")
    parser.add_argument("--minutes", default="5,30", help="long: the recordings' durations")
    parser.add_argument("--languages", default="en-US", help="long: the clips' locales, comma-separated, or all")
    parser.add_argument("--max-drift", type=float, default=0.03, help="long: edits against the clips alone, over words")
    parser.add_argument("--code", default="en", help="long, Cohere Transcribe: the clips' language code")
    parser.add_argument("--max-wer", type=float, default=0.05, help="long, Cohere Transcribe: errors over words")
    parser.add_argument("--rss-margin-mb", type=int, default=64, help="long: peak RSS growth allowed beyond the upload")
    parser.add_argument("--chat", help="long: a language model to stream a chat beside it (the user's home)")
    args = parser.parse_args()
    if args.mode == "self-test":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    if not args.model:
        parser.error("--model is required")
    if not shutil.which("afconvert") and args.mode == "long":
        parser.error("long needs afconvert (macOS)")
    try:
        if args.mode == "route":
            return route(args)
        if args.mode == "languages":
            return languages(args)
        return long(args)
    except Failure as failure:
        print(f"transcription-check: FAILED: {failure}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
