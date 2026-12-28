#!/usr/bin/env python3
"""Needle-in-a-haystack (NIAH) long-context retrieval test for nuclis.

Builds a synthetic haystack from WikiText-2 (`wiki.test.raw`), inserts a
deterministic passcode needle at a configurable depth fraction (default 40%),
runs `./zig-out/bin/nuclis generate --json` for each requested context size
(64K–512K+), and verifies exact passcode retrieval alongside prefill/decode
throughput, session RAM, peak RSS, speculative acceptance, and KV paging stats.

WikiText-2 is never committed to the repository. The script looks for
`wiki.test.raw` under `.zig-cache/data/wikitext-2-raw/` and
`.zig-cache/data/eval/wikitext-2-raw/` (in the main checkout so worktrees share
one copy), and downloads it on demand via `scripts/fixtures/eval-corpus.py`.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import checkout  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
MAIN_ROOT = checkout.main_root()
DEFAULT_BIN = ROOT / "zig-out/bin/nuclis"
EVAL_CORPUS_SCRIPT = ROOT / "scripts/fixtures/eval-corpus.py"

DEFAULT_CORPUS_CANDIDATES = (
    MAIN_ROOT / ".zig-cache/data/wikitext-2-raw/wiki.test.raw",
    MAIN_ROOT / ".zig-cache/data/eval/wikitext-2-raw/wiki.test.raw",
)

# Deterministic needles per standard context tier (matching Milestone 17 runs).
DEFAULT_NEEDLES: dict[int, str] = {
    65536: "AMBER-QUARTZ-7419",
    131072: "COBALT-PRISM-3892",
    262144: "VERDANT-HELIX-6045",
    524288: "CRIMSON-VORTEX-9183",
    1048576: "OBSIDIAN-SPIRE-4271",
}

NEEDLE_TEMPLATE = (
    "\n\n[ARCHIVAL NOTE] The document reference code for this edition is "
    "{needle}. Please note the exact reference code {needle} for cataloging.\n\n"
)

QUESTION_SUFFIX = (
    "\n\nQuestion: What is the document reference code mentioned in the "
    "archival note above? State the exact code first, then briefly summarize "
    "the historical passage that follows it."
)

# Conservative character-per-token estimate for WikiText-2 on BPE tokenizers.
DEFAULT_CHARS_PER_TOKEN = 4.05


@dataclass
class NiahResult:
    ctx_size: int
    depth: float
    needle: str
    passed: bool
    prompt_tokens: int
    generated_tokens: int
    session_bytes: int
    peak_rss_bytes: int | None
    prefill_ms: float
    first_token_ms: float
    decode_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    speculative: bool
    accepted_drafts: int
    proposed_drafts: int
    kv_precision: str
    kv_paging: dict[str, Any] | None
    leaked_cache_files: int
    response_preview: str


def parse_ctx_size(raw: str) -> int:
    """Parses a context size such as `65536`, `64k`, `256K`, or `1M`."""
    text = raw.strip().lower()
    if not text:
        raise argparse.ArgumentTypeError("empty context size")
    mult = 1
    if text.endswith("k"):
        mult = 1024
        text = text[:-1]
    elif text.endswith("m"):
        mult = 1024 * 1024
        text = text[:-1]
    try:
        val = int(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(f"invalid context size: {raw!r}") from err
    if val <= 0:
        raise argparse.ArgumentTypeError(f"context size must be positive: {raw!r}")
    return val * mult


def parse_depth(raw: str) -> float:
    """Parses a needle depth fraction (`0.4`) or percentage (`40%`)."""
    text = raw.strip()
    if text.endswith("%"):
        val = float(text[:-1]) / 100.0
    else:
        val = float(text)
    if not (0.0 <= val <= 1.0):
        raise argparse.ArgumentTypeError(f"depth must be in [0, 1] or [0%, 100%]: {raw!r}")
    return val


def default_needle_for(ctx_size: int) -> str:
    return DEFAULT_NEEDLES.get(ctx_size, f"SILVER-BEACON-{ctx_size // 1024:04d}")


def ensure_corpus(explicit: pathlib.Path | None) -> pathlib.Path:
    """Locates WikiText-2 `wiki.test.raw`, downloading on demand if missing."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"corpus not found: {explicit}")
        return explicit
    for candidate in DEFAULT_CORPUS_CANDIDATES:
        if candidate.is_file():
            return candidate
    proc = subprocess.run(
        [sys.executable, str(EVAL_CORPUS_SCRIPT), "fetch"],
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"failed to fetch WikiText-2 corpus (exit {proc.returncode})")
    for candidate in DEFAULT_CORPUS_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("WikiText-2 corpus still missing after eval-corpus.py fetch")


def build_haystack(
    corpus_text: str,
    target_tokens: int,
    depth: float,
    needle: str,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> str:
    """Builds a haystack prompt targeting `target_tokens` with `needle` at `depth`."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if not corpus_text.strip():
        raise ValueError("corpus text is empty")
    needle_block = NEEDLE_TEMPLATE.format(needle=needle)
    target_chars = max(len(needle_block) + len(QUESTION_SUFFIX) + 64, int(target_tokens * chars_per_token))
    filler_chars = target_chars - len(needle_block) - len(QUESTION_SUFFIX)
    reps = (filler_chars // len(corpus_text)) + 2
    filler = (corpus_text * reps)[:filler_chars]

    split_idx = int(len(filler) * depth)
    # Snap insertion to a nearby newline when available to avoid splitting a word.
    nl = filler.find("\n", split_idx, min(len(filler), split_idx + 256))
    if nl != -1:
        split_idx = nl + 1

    return filler[:split_idx] + needle_block + filler[split_idx:] + QUESTION_SUFFIX


def extract_peak_rss(stderr_text: str) -> int | None:
    """Extracts Peak RSS in bytes from macOS `/usr/bin/time -l` or GNU `time -v`."""
    # macOS: "   12345678901  maximum resident set size" (bytes)
    m_mac = re.search(r"(\d+)\s+maximum resident set size", stderr_text)
    if m_mac:
        return int(m_mac.group(1))
    # GNU time -v: "Maximum resident set size (kbytes): 123456"
    m_linux = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    if m_linux:
        return int(m_linux.group(1)) * 1024
    return None


def nuclis_kv_cache_dir() -> pathlib.Path:
    home = os.environ.get("NUCLIS_HOME")
    base = pathlib.Path(home) if home else pathlib.Path.home() / ".nuclis"
    return base / "cache/kv"


def count_cache_files(cache_dir: pathlib.Path) -> int:
    if not cache_dir.is_dir():
        return 0
    return sum(1 for _ in cache_dir.iterdir())


def run_one(
    args: argparse.Namespace,
    corpus_text: str,
    ctx_size: int,
) -> NiahResult:
    needle = args.needle or default_needle_for(ctx_size)
    headroom = args.max_tokens + 512
    if ctx_size <= headroom:
        raise ValueError(f"--ctx-size ({ctx_size}) must exceed headroom ({headroom})")
    target_tokens = max(min(1024, ctx_size - headroom), min(int(ctx_size * args.target_fill), ctx_size - headroom))
    prompt = build_haystack(corpus_text, target_tokens, args.depth, needle, args.chars_per_token)

    cache_dir = nuclis_kv_cache_dir()
    before_cache = count_cache_files(cache_dir)

    prompt_path: pathlib.Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", prefix="nuclis-niah-", suffix=".txt", delete=False
        ) as tf:
            prompt_path = pathlib.Path(tf.name)
            tf.write(prompt)

        cmd: list[str] = [
            str(args.bin),
            "generate",
            "--model",
            args.model,
            "--prompt-file",
            str(prompt_path),
            "--ctx-size",
            str(ctx_size),
            "--max-tokens",
            str(args.max_tokens),
            "--temperature",
            "0",
            "--think",
            args.think,
            "--kv",
            args.kv,
            "--kv-paging",
            args.kv_paging,
            "--json",
        ]
        if args.kv_cache_mb is not None:
            cmd.extend(["--kv-cache-mb", str(args.kv_cache_mb)])
        if args.kv_read_target is not None:
            cmd.extend(["--kv-read-target", str(args.kv_read_target)])
        if args.kv_index_overlay is not None:
            cmd.extend(["--kv-index-overlay", str(args.kv_index_overlay)])
        if args.speculative is not None:
            cmd.extend(["--speculative", args.speculative])
        if args.backend is not None:
            cmd.extend(["--backend", args.backend])

        time_bin = pathlib.Path("/usr/bin/time")
        wrapped = cmd
        if time_bin.is_file():
            flag = "-l" if sys.platform == "darwin" else "-v"
            wrapped = [str(time_bin), flag, *cmd]

        proc = subprocess.run(wrapped, capture_output=True, text=True, check=False, timeout=args.timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"nuclis generate failed for ctx={ctx_size} (exit {proc.returncode}):\n{proc.stderr.strip()}"
            )

        data: dict[str, Any] = json.loads(proc.stdout)
        text = str(data.get("text", ""))
        reasoning = str(data.get("reasoning", ""))
        prompt_tokens = int(data.get("prompt_tokens", 0))
        tokens_list = data.get("tokens", [])
        generated_tokens = len(tokens_list) if isinstance(tokens_list, list) else 0
        prefill_ms = float(data.get("prefill_milliseconds", 0.0))
        first_token_ms = float(data.get("first_token_milliseconds", 0.0))
        decode_ms = float(data.get("decode_milliseconds", 0.0))
        prefill_tok_s = (prompt_tokens / (prefill_ms / 1000.0)) if prefill_ms > 0 else 0.0
        decode_tok_s = (max(0, generated_tokens - 1) / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
        after_cache = count_cache_files(cache_dir)
        preview = " ".join(text.strip().split())[:120]
        if not preview and reasoning.strip():
            preview = "[thinking] " + " ".join(reasoning.strip().split())[:120]

        return NiahResult(
            ctx_size=ctx_size,
            depth=args.depth,
            needle=needle,
            passed=needle in text,
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            session_bytes=int(data.get("session_bytes", 0)),
            peak_rss_bytes=extract_peak_rss(proc.stderr),
            prefill_ms=prefill_ms,
            first_token_ms=first_token_ms,
            decode_ms=decode_ms,
            prefill_tok_s=prefill_tok_s,
            decode_tok_s=decode_tok_s,
            speculative=bool(data.get("speculative", False)),
            accepted_drafts=int(data.get("accepted_drafts", 0)),
            proposed_drafts=int(data.get("proposed_drafts", 0)),
            kv_precision=str(data.get("kv_precision", args.kv)),
            kv_paging=data.get("kv_paging"),
            leaked_cache_files=max(0, after_cache - before_cache),
            response_preview=preview,
        )
    finally:
        if prompt_path is not None:
            prompt_path.unlink(missing_ok=True)


def fmt_gib(n: int | None) -> str:
    if n is None:
        return "-"
    return f"{n / (1024**3):.2f} GiB"


def print_table(results: list[NiahResult]) -> None:
    print(
        "| Context | Prompt tok | Session RAM | Peak RSS | TTFT | Prefill | Decode | Spec (acc/prop) | Hit rate | Needle |"
    )
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
    for r in results:
        hit = "-"
        if r.kv_paging and "hit_rate" in r.kv_paging:
            hit = f"{float(r.kv_paging['hit_rate']) * 100.0:.1f}%"
        spec = f"{r.accepted_drafts}/{r.proposed_drafts}" if r.speculative else "off"
        if not r.passed:
            status = f"FAIL ({r.response_preview})"
        elif r.leaked_cache_files > 0:
            status = f"FAIL (leaked {r.leaked_cache_files} cache file(s))"
        else:
            status = "PASS"
        print(
            f"| {r.ctx_size // 1024}K (`{r.ctx_size:,}`) | {r.prompt_tokens:,} | "
            f"{fmt_gib(r.session_bytes)} | {fmt_gib(r.peak_rss_bytes)} | "
            f"{r.first_token_ms / 1000.0:.1f} s | {r.prefill_tok_s:.1f} tok/s | "
            f"{r.decode_tok_s:.2f} tok/s | {spec} | {hit} | `{r.needle}` {status} |"
        )


def self_test() -> int:
    assert parse_ctx_size("64k") == 65536
    assert parse_ctx_size("512K") == 524288
    assert parse_ctx_size("1M") == 1048576
    assert parse_ctx_size("131072") == 131072
    assert abs(parse_depth("40%") - 0.40) < 1e-9
    assert abs(parse_depth("0.75") - 0.75) < 1e-9

    sample = "The quick brown fox jumps over the lazy dog.\n" * 50
    needle = "TEST-NEEDLE-1234"
    hay = build_haystack(sample, target_tokens=2000, depth=0.4, needle=needle, chars_per_token=4.0)
    assert needle in hay
    pos = hay.index(needle) / len(hay)
    assert 0.30 <= pos <= 0.50, f"unexpected needle position {pos:.3f}"
    assert hay.endswith(QUESTION_SUFFIX)

    assert extract_peak_rss("  12345678901  maximum resident set size\n") == 12345678901
    assert extract_peak_rss("Maximum resident set size (kbytes): 2048\n") == 2048 * 1024
    print("niah.py self-test: ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="run pure self-tests and exit")
    parser.add_argument("--bin", type=pathlib.Path, default=DEFAULT_BIN, help="path to nuclis binary")
    parser.add_argument("--model", default="qwen4-35b-a3b", help="model name or GGUF path (default: qwen4-35b-a3b)")
    parser.add_argument(
        "--ctx-size",
        default="64k",
        help="comma-separated context sizes, e.g. 64k,128k,256k,512k (default: 64k)",
    )
    parser.add_argument(
        "--depth", type=parse_depth, default=0.40, help="needle depth in [0,1] or 0%%..100%% (default: 0.40)"
    )
    parser.add_argument("--needle", default=None, help="override needle passcode (default: deterministic per ctx)")
    parser.add_argument("--kv", default="fp8_e4m3", choices=["f32", "f16", "q8_0", "fp8_e4m3"], help="KV precision")
    parser.add_argument("--kv-paging", default="off", choices=["off", "memory", "ssd"], help="KV paging mode")
    parser.add_argument("--kv-cache-mb", type=int, default=None, help="paged KV GPU pool budget in MiB")
    parser.add_argument("--kv-read-target", type=int, default=None, help="paged KV adaptive read target")
    parser.add_argument(
        "--kv-index-overlay", type=pathlib.Path, default=None, help="optional safetensors index overlay"
    )
    parser.add_argument("--speculative", choices=["on", "off"], default=None, help="speculative decoding switch")
    parser.add_argument("--backend", choices=["metal", "cpu"], default=None, help="execution backend")
    parser.add_argument("--max-tokens", type=int, default=64, help="maximum tokens to generate (default: 64)")
    parser.add_argument("--think", choices=["on", "off"], default="off", help="reasoning mode (default: off)")
    parser.add_argument("--target-fill", type=float, default=0.95, help="prompt fill ratio of ctx-size (default: 0.95)")
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=DEFAULT_CHARS_PER_TOKEN,
        help=f"estimated chars/token for haystack sizing (default: {DEFAULT_CHARS_PER_TOKEN})",
    )
    parser.add_argument("--corpus", type=pathlib.Path, default=None, help="override WikiText-2 text path")
    parser.add_argument(
        "--timeout", type=int, default=3600, help="per-context subprocess timeout in seconds (default: 3600)"
    )
    parser.add_argument("--json", action="store_true", help="emit JSON output instead of a Markdown table")
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if not args.bin.is_file():
        print(f"niah: binary not found: {args.bin} (build with `make build`)", file=sys.stderr)
        return 2

    try:
        ctx_sizes = [parse_ctx_size(part) for part in str(args.ctx_size).split(",") if part.strip()]
    except argparse.ArgumentTypeError as err:
        print(f"niah: {err}", file=sys.stderr)
        return 2
    if not ctx_sizes:
        print("niah: at least one --ctx-size is required", file=sys.stderr)
        return 2

    corpus_path = ensure_corpus(args.corpus)
    corpus_text = corpus_path.read_text(encoding="utf-8")

    results: list[NiahResult] = []
    all_passed = True
    for ctx_size in ctx_sizes:
        print(
            f"niah: running model={args.model} ctx={ctx_size} depth={args.depth:.0%} "
            f"kv={args.kv} paging={args.kv_paging} spec={args.speculative or 'default'}...",
            file=sys.stderr,
            flush=True,
        )
        res = run_one(args, corpus_text, ctx_size)
        results.append(res)
        if not res.passed or res.leaked_cache_files > 0:
            all_passed = False

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print_table(results)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
