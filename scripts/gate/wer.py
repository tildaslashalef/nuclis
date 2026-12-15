#!/usr/bin/env python3
"""Word error rate of `nuclis transcribe` on the speech corpus.

Runs the given binary (by default the fresh `./zig-out/bin/nuclis`) as

    nuclis transcribe <clip> --json --backend <cpu|metal> --model <dir> --language <locale>

over the clips of `tests/fixtures/speech-corpus.json` (fetched by `make
speech-corpus` into `.reference/speech/`), each under its own locale unless
`--auto` (`--codes`: the locale's language code, `de-DE` as `de`, and no
`--lookahead`, for Cohere Transcribe), and reports the word error rate per language and over all: the
edits (substitutions, deletions, insertions) of a word-level alignment over
the reference's words, summed over clips before dividing.

Both sides are normalized alike: NFKC, case folded, `ё` as `е`, apostrophes
dropped, every other punctuation mark a space. The reference is FLEURS's
normalized transcript where the corpus has one (what the speaker said, which
can differ from the written sentence), else the transcript (LibriSpeech's).

`--max-wer` makes it a gate: the overall rate must not exceed it. Standard
library only. docs/benchmarks/record/nemotron-asr.md § Transducer against the trace,
and word error rate.

`--speak SENTENCES` scores text to speech instead: each sentence of the
list (`tests/fixtures/tts-roundtrip.json`) is spoken by `nuclis speak
--model <--tts-model> --backend <--tts-backend>` with its seed, recognized
as above, and its words scored against the text, normalized alike;
`--own-voice` drops the list's speaker and language (Drama 3).
docs/benchmarks/record/qwen3-tts.md § The round trip.

`--chat` scores a language model that hears audio instead: each clip goes
to `nuclis generate --model <--model> --audio <clip> --prompt CHAT_PROMPT
--temperature 0 --think off --json --backend <--backend>` and its answer is
the transcript, normalized alike. docs/models/gemma4.md § Audio input on
the E4B.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile
import time
import unicodedata
import unittest
from dataclasses import dataclass
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPUS = ROOT / "tests/fixtures/speech-corpus.json"
SPEECH = ROOT / ".reference/speech"
APOSTROPHES = "'’ʼ`´"
# Arabic diacritics, tatweel, and orthographic folds (Egyptian-aware).
ARABIC_FOLDS = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
        "ؤ": "و",
        "ئ": "ي",
        "\u0640": "",  # tatweel
    }
)
# The fixed request `--chat` sends with every clip.
CHAT_PROMPT = "Transcribe this audio in the language it is spoken in. Write only the transcript."


def normalize(text: str) -> list[str]:
    """The words of `text`, normalized for scoring (including Egyptian-aware Arabic folding)."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е").translate(ARABIC_FOLDS)
    out: list[str] = []
    for ch in text:
        if ch in APOSTROPHES:
            continue
        code = ord(ch)
        if 0x064B <= code <= 0x065F or code == 0x0670 or 0x06D6 <= code <= 0x06ED:
            continue
        out.append(" " if unicodedata.category(ch).startswith("P") or ch.isspace() else ch)
    return "".join(out).split()


def edits(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein distance over sequences (words or characters): substitutions, deletions, insertions."""
    previous = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        for j, other in enumerate(hypothesis, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (word != other))
        previous = current
    return previous[-1]


def char_edits(reference: list[str], hypothesis: list[str]) -> tuple[int, int]:
    """Character-level edit distance and reference character count (ignoring spaces)."""
    ref_chars = list("".join(reference))
    hyp_chars = list("".join(hypothesis))
    return edits(ref_chars, hyp_chars), len(ref_chars)


@dataclass
class Result:
    clip: str
    language: str
    reference: list[str]
    hypothesis: list[str]
    errors: int
    seconds: float
    transcribe_ms: float
    detected: str | None


def recognize(
    nuclis: str, model: str, path: pathlib.Path, language: str, lookahead: int | None, backend: str = "cpu"
) -> dict[str, Any]:
    """`nuclis transcribe --json --backend <backend>` of one file: its report. No `--lookahead` when None."""
    command = [nuclis, "transcribe", str(path), "--json", "--backend", backend]
    if lookahead is not None:
        command += ["--lookahead", str(lookahead)]
    command += ["--model", model, "--language", language]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr}")
    return json.loads(done.stdout)


def hear(nuclis: str, model: str, path: pathlib.Path, backend: str, samples: int) -> dict[str, Any]:
    """`nuclis generate --audio` of one file, greedy: a report shaped as `recognize`'s."""
    command = [nuclis, "generate", "--model", model, "--audio", str(path), "--prompt", CHAT_PROMPT]
    command += ["--temperature", "0", "--think", "off", "--json", "--backend", backend]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr}")
    report = json.loads(done.stdout)
    spent = report.get("audio_milliseconds", 0) + report["prefill_milliseconds"] + report["decode_milliseconds"]
    return {
        "text": report["text"],
        "audio_seconds": samples / 16000,
        "timings": {"transcribe_ms": spent},
        "language": None,
    }


def transcribe(
    nuclis: str,
    model: str,
    clip: dict[str, Any],
    speech: pathlib.Path,
    auto: bool,
    lookahead: int,
    backend: str,
    chat: bool = False,
    codes: bool = False,
) -> Result:
    path = speech / clip["file"]
    if not path.is_file():
        raise SystemExit(f"{path}: missing; run make speech-corpus")
    if chat:
        report = hear(nuclis, model, path, backend, clip["samples"])
    else:
        language = "auto" if auto else clip["language"].split("-")[0] if codes else clip["language"]
        report = recognize(nuclis, model, path, language, None if codes else lookahead, backend)
    reference = normalize(clip.get("normalized") or clip["text"])
    hypothesis = normalize(report["text"])
    return Result(
        clip=clip["id"],
        language=clip["language"],
        reference=reference,
        hypothesis=hypothesis,
        errors=edits(reference, hypothesis),
        seconds=report["audio_seconds"],
        transcribe_ms=report["timings"]["transcribe_ms"],
        detected=report["language"],
    )


def speak_and_recognize(
    nuclis: str,
    tts_model: str,
    backend: str,
    asr_model: str,
    sentence: dict[str, Any],
    plan: dict[str, Any],
    directory: pathlib.Path,
    lookahead: int,
    own_voice: bool,
    codes: bool = False,
) -> Result:
    """One sentence spoken, then recognized: its words against the text. With `codes`, the first
    listed locale's language code and no `--lookahead`."""
    wav = directory / f"{sentence['id']}.wav"
    command = [
        nuclis,
        "speak",
        "--model",
        tts_model,
        "--backend",
        backend,
    ]
    if not own_voice:
        command += ["--voice", plan["speaker"], "--language", plan["language"]]
    command += ["--seed", str(sentence["seed"]), "-o", str(wav), "--", sentence["text"]]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SystemExit(f"{' '.join(command)}: exit {done.returncode}\n{done.stderr}")
    language = sentence.get("asr_language") or plan["asr_language"]
    if codes:
        language = language.split(",")[0].split("-")[0]
    report = recognize(nuclis, asr_model, wav, language, None if codes else lookahead)
    reference = normalize(sentence["text"])
    hypothesis = normalize(report["text"])
    return Result(
        clip=sentence["id"],
        language=plan["language"],
        reference=reference,
        hypothesis=hypothesis,
        errors=edits(reference, hypothesis),
        seconds=report["audio_seconds"],
        transcribe_ms=report["timings"]["transcribe_ms"],
        detected=report["language"],
    )


def summarize(results: list[Result]) -> dict[str, dict[str, float]]:
    """Per language and `all`: clips, words, errors, WER, chars, CER, audio and transcription seconds."""
    table: dict[str, dict[str, float]] = {}
    for key in sorted({r.language for r in results}) + ["all"]:
        chosen = [r for r in results if key in ("all", r.language)]
        words = sum(len(r.reference) for r in chosen)
        errors = sum(r.errors for r in chosen)
        c_err = 0
        c_tot = 0
        for r in chosen:
            ce, ct = char_edits(r.reference, r.hypothesis)
            c_err += ce
            c_tot += ct
        table[key] = {
            "clips": len(chosen),
            "words": words,
            "errors": errors,
            "wer": errors / words if words else 0.0,
            "chars": c_tot,
            "char_errors": c_err,
            "cer": c_err / c_tot if c_tot else 0.0,
            "audio_s": sum(r.seconds for r in chosen),
            "transcribe_s": sum(r.transcribe_ms for r in chosen) / 1000,
        }
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nuclis", default="./zig-out/bin/nuclis", help="the binary to run")
    parser.add_argument(
        "--model",
        help="a GGUF or checkpoint directory (required unless --self-test); with --chat, a language model's name",
    )
    parser.add_argument(
        "--chat", action="store_true", help="a language model hears each clip (nuclis generate --audio)"
    )
    parser.add_argument("--speech", type=pathlib.Path, default=SPEECH, help="the fetched corpus (.reference/speech)")
    parser.add_argument("--clips", help="comma-separated corpus ids; default every clip")
    parser.add_argument("--auto", action="store_true", help="the prompt auto instead of each clip's locale")
    parser.add_argument("--lookahead", type=int, default=3, choices=(0, 3, 6, 13))
    parser.add_argument(
        "--codes", action="store_true", help="each locale as its language code (de-DE as de), no --lookahead"
    )
    parser.add_argument(
        "--backend", default="cpu", choices=("cpu", "metal"), help="where transcribe runs (default cpu)"
    )
    parser.add_argument("--max-wer", type=float, help="fail when the overall word error rate exceeds this")
    parser.add_argument("--max-cer", type=float, help="fail when the overall character error rate exceeds this")
    parser.add_argument("--json", type=pathlib.Path, help="write every clip's result and the summary here")
    parser.add_argument("--verbose", action="store_true", help="print each clip's words")
    parser.add_argument("--self-test", action="store_true", help="run the normalizer's and the alignment's tests")
    parser.add_argument("--speak", type=pathlib.Path, help="a sentence list: speak each, then recognize it")
    parser.add_argument("--tts-model", help="the speech model's directory (with --speak)")
    parser.add_argument(
        "--tts-backend", default="metal", choices=("cpu", "metal"), help="where it speaks (with --speak)"
    )
    parser.add_argument(
        "--own-voice",
        action="store_true",
        help="no --voice or --language: the model's own voice, the language from the text (Drama 3)",
    )
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        return 0 if unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful() else 1
    if not args.model:
        parser.error("--model is required")
    if args.speak:
        if not args.tts_model:
            parser.error("--speak needs --tts-model")
        return round_trip(args)
    corpus = json.loads(CORPUS.read_text())
    clips: list[dict[str, Any]] = corpus["clips"]
    if args.clips:
        wanted = args.clips.split(",")
        known = {c["id"]: c for c in clips}
        missing = [w for w in wanted if w not in known]
        if missing:
            raise SystemExit(f"not in the corpus: {', '.join(missing)}")
        clips = [known[w] for w in wanted]
    started = time.monotonic()
    results: list[Result] = []
    for clip in clips:
        result = transcribe(
            args.nuclis, args.model, clip, args.speech, args.auto, args.lookahead, args.backend, args.chat, args.codes
        )
        results.append(result)
        rate = result.errors / max(1, len(result.reference))
        print(
            f"{result.clip:<34} {result.language:<6} {result.errors:>3}/{len(result.reference):<3} {rate:6.1%}  {result.detected or '-'}"
        )
        if args.verbose and result.errors:
            print(f"  ref {' '.join(result.reference)}\n  hyp {' '.join(result.hypothesis)}")
    elapsed = time.monotonic() - started
    table = summarize(results)
    print(f"\n{'language':<8} {'clips':>5} {'words':>6} {'errors':>6} {'WER':>7} {'audio s':>8} {'run s':>7}")
    for key, row in table.items():
        print(
            f"{key:<8} {row['clips']:>5.0f} {row['words']:>6.0f} {row['errors']:>6.0f} {row['wer']:>7.2%} "
            f"{row['audio_s']:>8.1f} {row['transcribe_s']:>7.1f}"
        )
    print(f"wall time {elapsed:.1f} s (each clip a fresh process: model load included)")
    if args.json:
        payload = {"results": [r.__dict__ for r in results], "summary": table, "wall_s": elapsed}
        args.json.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    if args.max_wer is not None and table["all"]["wer"] > args.max_wer:
        print(f"WER {table['all']['wer']:.2%} exceeds the bound {args.max_wer:.2%}", file=sys.stderr)
        return 1
    return 0


def round_trip(args: argparse.Namespace) -> int:
    """`--speak`: every sentence spoken and recognized; the rate over all of them."""
    plan = json.loads(args.speak.read_text())
    sentences: list[dict[str, Any]] = plan["sentences"]
    if args.clips:
        wanted = set(args.clips.split(","))
        sentences = [s for s in sentences if s["id"] in wanted]
    started = time.monotonic()
    results: list[Result] = []
    with tempfile.TemporaryDirectory(prefix="nuclis-roundtrip-") as directory:
        for sentence in sentences:
            result = speak_and_recognize(
                args.nuclis,
                args.tts_model,
                args.tts_backend,
                args.model,
                sentence,
                plan,
                pathlib.Path(directory),
                args.lookahead,
                args.own_voice,
                args.codes,
            )
            results.append(result)
            rate = result.errors / max(1, len(result.reference))
            print(
                f"{result.clip:<14} {result.errors:>3}/{len(result.reference):<3} {rate:6.1%}  {result.seconds:5.2f} s of audio"
            )
            if args.verbose and result.errors:
                print(f"  ref {' '.join(result.reference)}\n  hyp {' '.join(result.hypothesis)}")
    table = summarize(results)
    row = table["all"]
    print(
        f"\n{row['clips']:.0f} sentences, {row['words']:.0f} words, {row['errors']:.0f} errors: "
        f"WER {row['wer']:.2%} · CER {row['cer']:.2%} ({row['char_errors']:.0f}/{row['chars']:.0f} chars)"
    )
    print(
        f"{row['audio_s']:.1f} s of audio; wall time {time.monotonic() - started:.1f} s (every sentence two fresh processes)"
    )
    if args.json:
        payload = {"results": [r.__dict__ for r in results], "summary": table}
        args.json.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    if args.max_wer is not None and row["wer"] > args.max_wer:
        print(f"WER {row['wer']:.2%} exceeds the bound {args.max_wer:.2%}", file=sys.stderr)
        return 1
    if args.max_cer is not None and row["cer"] > args.max_cer:
        print(f"CER {row['cer']:.2%} exceeds the bound {args.max_cer:.2%}", file=sys.stderr)
        return 1
    return 0


class Tests(unittest.TestCase):
    def test_normalize(self) -> None:
        self.assertEqual(
            normalize("Il n'a pas chiffré ces réductions, disant…"),
            ["il", "na", "pas", "chiffré", "ces", "réductions", "disant"],
        )
        self.assertEqual(normalize("Das Cochamó-Tal – Chiles"), ["das", "cochamó", "tal", "chiles"])
        self.assertEqual(normalize("ЁМКОСТИ, ёлка"), ["емкости", "елка"])
        self.assertEqual(normalize("HE BEGAN A CONFUSED COMPLAINT"), normalize("He began a confused complaint."))
        self.assertEqual(
            normalize("أَهْلاً بِيكَ في القَاهِرَة، إِزَّيَّك؟"),
            ["اهلا", "بيك", "في", "القاهره", "ازيك"],
        )
        self.assertEqual(normalize("إلى متى؟"), normalize("الي متي"))
        self.assertEqual(char_edits(["النهارده"], ["النهار", "ده"]), (0, 8))

    def test_round_trip_list(self) -> None:
        plan = json.loads((ROOT / "tests/fixtures/tts-roundtrip.json").read_text())
        ids = [s["id"] for s in plan["sentences"]]
        self.assertEqual(len(ids), 20)
        self.assertEqual(len(set(ids)), 20)
        for sentence in plan["sentences"]:
            self.assertTrue(normalize(sentence["text"]))
            self.assertFalse(any(ch.isdigit() for ch in sentence["text"]), sentence["id"])

    def test_edits(self) -> None:
        self.assertEqual(edits(["a", "b", "c"], ["a", "b", "c"]), 0)
        self.assertEqual(edits(["a", "b", "c"], ["a", "x", "c"]), 1)
        self.assertEqual(edits(["a", "b", "c"], ["a", "c"]), 1)
        self.assertEqual(edits(["a", "b"], ["a", "b", "c", "d"]), 2)
        self.assertEqual(edits([], ["a"]), 1)


if __name__ == "__main__":
    sys.exit(main())
