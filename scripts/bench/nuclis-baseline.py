#!/usr/bin/env python3
"""nuclis on the reference workload: prompts, runs, and a benchmark record.

Runs `nuclis bench --prompt-tokens` on a run's token arrays under
tests/fixtures/ (the first runs pinned from llama.cpp before nuclis became
its own reference; tests/fixtures/provenance.md), one process per prompt
length under /usr/bin/time -l for peak resident memory, and writes a compact
record under docs/benchmarks/. `--make-prompts` makes the arrays a run lacks
the same way (template prefix, the corpus's tokens, closing and template
suffix, all from `nuclis tokenize`) and holds the ones it has to what it
would make: a new family's first run makes its own set. Before any run it
checks with `nuclis tokenize` that nuclis tokenizes the synthetic corpus into
the reference's body tokens, and renders each prompt as text beside the
record for reading (the reference concatenated token sequences, so the text's
canonical token count can differ by one at the cut; the record states it).
Standard library only; no network; nothing outside the repository is read but
the model file.
"""

import argparse
import datetime
import hashlib
import json
import os
import pathlib
import re
import statistics
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/bench"))
from manifest import KV_PRECISIONS  # noqa: E402

MARKER = "NUCLIS_BENCH_CONTENT"
CLOSING = "\n```\n\nGive your review."
# The reference harness's template marker per family:
# thinking off where the template can switch it, the default strength line for Muse.
THINKING_OFF = {
    "qwen4": "<think></think>",
    "gemma4": "<|channel>thought\n<channel|>",
    "gemma4-e": "<turn|>\n<|turn>model\n",
    "muse-glimmer": "Reasoning strength: high.",
}
# The thinking switch a template must not carry when its off marker is a bare generation prompt.
THINKING_ON = {"gemma4-e": "<|think|>"}


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def capture(*command, timeout=30):
    """Best-effort environment evidence; None when the tool is missing or fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# The default model's acceptance run and file.
DEFAULT_RUN = "run-2026-11-27-inkling2"
DEFAULT_MODEL = "models/unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf"

CORPUS_FUNCTIONS = 1200
# Twice the reference's functions: 171K tokens, past a 131,072 context.
LONG_FUNCTIONS = 2400


def corpus(count=CORPUS_FUNCTIONS):
    """The synthetic Zig corpus the reference runs tokenized; its digest is
    pinned in each run's prompt-construction.json. A longer corpus starts
    with the shorter one, byte for byte."""
    header = (
        "Review this synthetic Zig module for overflow and API design. "
        "Give a concise review with concrete improvements.\n\n```zig\n"
    )
    functions = []
    for index in range(count):
        functions.append(
            f"pub fn sum_{index:04d}(values: []const u32) u64 {{\n"
            "    var total: u64 = 0;\n"
            "    for (values) |value| {\n"
            f"        total += @as(u64, value) * {index % 17 + 1};\n"
            "    }\n"
            "    return total;\n"
            "}\n\n"
        )
    return header + "".join(functions)


class Tokenizer:
    """`nuclis tokenize --raw --json` on a file: IDs and byte offsets, no model run."""

    def __init__(self, nuclis, model, scratch):
        self.nuclis, self.model, self.scratch = nuclis, model, scratch

    def __call__(self, text, raw=True):
        path = self.scratch / "tokenize-input.txt"
        path.write_text(text)
        result = subprocess.run(
            [self.nuclis, "tokenize", "--model", self.model, "--json", "--prompt-file", str(path)]
            + (["--raw"] if raw else []),
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            raise RuntimeError("nuclis tokenize failed: " + result.stderr.strip())
        report = json.loads(result.stdout)
        if not report["round_trip"]:
            raise RuntimeError("token IDs do not decode back to the prompt; offsets are not cut points")
        return report


def template_of(tokenize):
    """The family's template as nuclis renders one user turn (reasoning off):
    its text with the marker, and the token IDs before and after the
    marker, the closing line included in the suffix."""
    chat = tokenize(MARKER + CLOSING, raw=False)
    marker = tokenize(MARKER)["ids"]
    ids = chat["ids"]
    at = next((i for i in range(len(ids)) if ids[i : i + len(marker)] == marker), None)
    if at is None or chat["text"].count(MARKER) != 1:
        raise RuntimeError("the rendered turn does not hold the marker as its own tokens")
    head, tail = chat["text"].split(MARKER)
    if not tail.startswith(CLOSING):
        raise RuntimeError("the rendered turn does not carry the closing line as written")
    return head + MARKER + tail[len(CLOSING) :], ids[:at], ids[at + len(marker) :]


def make_array(size, prefix, suffix, body):
    """Template prefix, the corpus's first tokens, closing and suffix: `size` tokens."""
    take = size - len(prefix) - len(suffix)
    if take <= 0 or take > len(body):
        raise RuntimeError(f"a {size}-token prompt needs {take} corpus tokens; the corpus holds {len(body)}")
    return prefix + body[:take] + suffix


def make_prompts(fixtures, run, family, lengths, tokenize):
    """Writes each array `run` lacks and holds the ones it has to what nuclis
    makes now; a run without prompt-construction.json gets one. Returns the
    construction."""
    directory = fixtures / run
    path = directory / "prompt-construction.json"
    template, prefix, suffix = template_of(tokenize)
    construction = json.loads(path.read_text()) if path.is_file() else None
    if construction is not None and (
        construction["prefix_tokens"] != prefix or construction["suffix_tokens"] != suffix
    ):
        raise RuntimeError(f"{shown(path)}: nuclis renders the template to other tokens")
    body = tokenize(corpus(LONG_FUNCTIONS))["ids"]
    kin = same_template(fixtures, run) if construction is not None else [directory]
    made = []
    for size in lengths:
        array = make_array(size, prefix, suffix, body)
        target = directory / f"prompt-{size}.json"
        held = next((d / target.name for d in kin if (d / target.name).is_file()), None)
        if held is not None:
            if json.loads(held.read_text()) != array:
                raise RuntimeError(f"{shown(held)}: nuclis no longer makes this array")
            print(f"{shown(held)}: nuclis makes it token for token", flush=True)
            continue
        directory.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(array, separators=(",", ":")) + "\n")
        made.append(size)
        print(f"made {shown(target)}", flush=True)
    if construction is None:
        construction = {
            "family": family,
            "template": template,
            "corpus_sha256": hashlib.sha256(corpus().encode()).hexdigest(),
            "prefix_tokens": prefix,
            "suffix_tokens": suffix,
            "method": "prefix + truncated synthetic-code token sequence + suffix",
        }
    if made:
        construction.setdefault("made_by_nuclis", []).append(
            {
                "lengths": made,
                "corpus_functions": LONG_FUNCTIONS,
                "corpus_sha256": hashlib.sha256(corpus(LONG_FUNCTIONS).encode()).hexdigest(),
                "revision": capture("git", "-C", str(ROOT), "rev-parse", "HEAD"),
                "date": datetime.date.today().isoformat(),
            }
        )
        path.write_text(json.dumps(construction, indent=2) + "\n")
    return construction


def previous_record(benchmarks, suffix, output):
    """The latest committed nuclis record of this row before `output`, the
    comparison a run is read against; None for a family's first."""
    pattern = re.compile(r"nuclis-\d{4}-\d{2}-\d{2}" + (f"-{re.escape(suffix)}" if suffix else "") + r"\.json")
    names = sorted(p.name for p in benchmarks.glob("nuclis-*.json") if pattern.fullmatch(p.name) and p != output)
    if not names:
        return None
    record = json.loads((benchmarks / names[-1]).read_text())
    return {
        "record": names[-1],
        "git_revision": record.get("git_revision"),
        "rows": [
            {
                "prompt_tokens": r["prompt_tokens"],
                "prefill_tokens_per_second": r["prefill_tokens_per_second"]["mean"],
                "decode_tokens_per_second": r["decode_tokens_per_second"]["mean"],
            }
            for r in record.get("summary", [])
        ],
    }


def record_suffix(output):
    """The row's suffix in a record name `nuclis-<date>[-<suffix>].json`."""
    match = re.fullmatch(r"nuclis-\d{4}-\d{2}-\d{2}(?:-(.+))?\.json", pathlib.Path(output).name)
    return (match.group(1) or "") if match else ""


def default_output(run, date, label):
    """The record name of `run-<date>-<suffix>`: its suffix names the row, so
    the previous record compared against is the same model's."""
    match = re.fullmatch(r"run-\d{4}-\d{2}-\d{2}(-.+)?", run)
    suffix = (match.group(1) or "") if match else ""
    return f"nuclis-{date}{suffix}{'-cold' if label == 'cold' else ''}.json"


def shown(path):
    """`path` relative to the repository when inside it."""
    path = pathlib.Path(path)
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def same_template(fixtures, run):
    """`run`, then every other run whose construction has its template tokens:
    never another family's."""
    own = json.loads((fixtures / run / "prompt-construction.json").read_text())
    out = [fixtures / run]
    for path in sorted(fixtures.glob("*/prompt-construction.json")):
        if path.parent.name == run:
            continue
        other = json.loads(path.read_text())
        if (other.get("prefix_tokens"), other.get("suffix_tokens")) == (own["prefix_tokens"], own["suffix_tokens"]):
            out.append(path.parent)
    return out


def load_reference_prompt(fixtures, run, size):
    """The token array for `size`: the named run's, else a run of the same template's."""
    for directory in same_template(fixtures, run):
        candidate = directory / f"prompt-{size}.json"
        if candidate.is_file():
            return json.loads(candidate.read_text()), shown(candidate)
    raise RuntimeError(f"no run of {run}'s template holds a {size}-token prompt under {fixtures}")


def build_prompt(size, construction, corpus, corpus_report, reference_ids, tokenize, prompt_dir):
    """Verify the tokenizer against the reference's array and render it as text.

    The check that matters: nuclis's tokens for the corpus equal the reference's
    body tokens, and the template prefix and suffix are the recorded ones. The
    text file is for reading; its own token count is recorded, not required to
    match (the 512 array ends its body on a lone space token that canonical
    tokenization merges with the suffix's newline).
    """
    prefix_len, suffix_len = len(construction["prefix_tokens"]), len(construction["suffix_tokens"])
    prefix_text, template_suffix = construction["template"].split(MARKER)
    suffix_text = CLOSING + template_suffix
    if (
        reference_ids[:prefix_len] != construction["prefix_tokens"]
        or reference_ids[-suffix_len:] != construction["suffix_tokens"]
    ):
        raise RuntimeError(f"the {size}-token fixture does not start and end with the recorded template tokens")
    body = reference_ids[prefix_len:-suffix_len]
    if corpus_report["ids"][: len(body)] != body:
        raise RuntimeError(
            f"nuclis tokenizes the corpus differently from the reference within the first {len(body)} tokens"
        )
    text = prefix_text + corpus.encode()[: corpus_report["offsets"][len(body)]].decode() + suffix_text
    report = tokenize(text)
    path = prompt_dir / f"prompt-{size}.txt"
    path.write_text(text)
    return {
        "prompt_tokens": size,
        "corpus_tokens": len(body),
        "text_file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "text_bytes": len(text.encode()),
        "text_tokens": report["tokens"],
        "text_ids_equal_reference": report["ids"] == reference_ids,
    }


def memory_snapshot():
    return {"timestamp": timestamp(), "swap": capture("sysctl", "-n", "vm.swapusage")}


def run_bench(args, prompt, repetitions, warmup):
    command = [
        "/usr/bin/time",
        "-l",
        args.nuclis,
        "bench",
        "--model",
        args.model,
        "--backend",
        "metal",
        "--prompt-tokens",
        str(ROOT / prompt["reference_fixture"]),
        "--max-tokens",
        str(args.generate),
        "--ctx-size",
        str(args.ctx_size),
        "--kv",
        args.kv,
        "--repeat",
        str(repetitions),
        "--warmup",
        str(warmup),
        "--json",
    ]
    print(
        f"Starting {args.label}: prompt={prompt['prompt_tokens']}, output={args.generate}, "
        f"warmup={warmup}, repetitions={repetitions}",
        flush=True,
    )
    before = memory_snapshot()
    result = subprocess.run(command, capture_output=True, text=True, timeout=4 * 3600)
    after = memory_snapshot()
    if result.returncode != 0:
        raise RuntimeError(f"nuclis bench failed for {prompt['prompt_tokens']} tokens: {result.stderr.strip()[-2000:]}")
    report = json.loads(result.stdout)
    rss = re.search(r"(\d+)\s+maximum resident set size", result.stderr)
    footprint = re.search(r"(\d+)\s+peak memory footprint", result.stderr)
    if report["prompt_source"] != "tokens" or report["kv_precision"] != args.kv or report["context"] != args.ctx_size:
        raise RuntimeError("the report does not describe the requested run")
    for sample in report["samples"]:
        if (
            sample["stop_reason"] != "token_budget"
            or sample["prompt_tokens"] != prompt["prompt_tokens"]
            or sample["generated_tokens"] != args.generate
        ):
            raise RuntimeError(f"a run did not meet the fixed workload: {sample}")
    measured = [s for s in report["samples"] if not s["warmup"]]
    for sample in measured:
        print(
            f"  prefill={sample['prefill_tokens_per_second']:.2f} tok/s, decode={sample['decode_tokens_per_second']:.2f} tok/s, "
            f"first token={sample['first_token_milliseconds'] / 1000:.1f}s",
            flush=True,
        )
    return {
        "prompt_tokens": prompt["prompt_tokens"],
        "command": command[2:],
        "peak_resident_bytes": int(rss.group(1)) if rss else None,
        "peak_footprint_bytes": int(footprint.group(1)) if footprint else None,
        "memory_before": before,
        "memory_after": after,
        "report": report,
    }


def summarize(runs):
    rows = []
    for run in runs:
        measured = [s for s in run["report"]["samples"] if not s["warmup"]]
        row = {"prompt_tokens": run["prompt_tokens"], "samples": len(measured)}
        for key, metric in (
            ("prefill_tokens_per_second", "prefill_tokens_per_second"),
            ("decode_tokens_per_second", "decode_tokens_per_second"),
            ("first_token_milliseconds", "first_token_milliseconds"),
        ):
            values = [s[metric] for s in measured]
            row[key] = {
                "mean": statistics.mean(values),
                "sample_stdev": statistics.stdev(values) if len(values) > 1 else None,
            }
        row["session_bytes"] = run["report"]["session_bytes"]
        row["peak_resident_bytes"] = run["peak_resident_bytes"]
        rows.append(row)
    return rows


def reference_revision(benchmarks, names):
    """The one reference revision the committed records were measured at."""
    revisions = {
        json.loads((benchmarks / name).read_text())["reference_revision"]
        for name in names
        if (benchmarks / name).is_file()
    }
    if len(revisions) > 1:
        raise RuntimeError(
            "the reference records were measured at different revisions: " + ", ".join(sorted(revisions))
        )
    return revisions.pop() if revisions else None


def reference_rows(benchmarks, names):
    """Means of the accepted reference samples, read from the committed records.

    The first record holding a prompt length supplies all of its samples, so a
    re-run listed first replaces that length of a later record.
    """
    rows = {}
    for name in names:
        path = benchmarks / name
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        taken = set(rows)
        for sample in record.get("samples", []):
            if sample["prompt_tokens"] in taken:
                continue
            if sample.get("phase") not in ("warm", "measured", "capacity"):
                continue
            if sample.get("phase") == "capacity" and not sample.get("accepted", False):
                continue
            timings = sample["timings"]
            entry = rows.setdefault(sample["prompt_tokens"], {"prefill": [], "decode": [], "source": name})
            entry["prefill"].append(timings["prompt_per_second"])
            entry["decode"].append(timings["predicted_per_second"])
    return [
        {
            "prompt_tokens": size,
            "samples": len(e["prefill"]),
            "source": e["source"],
            "prefill_tokens_per_second": statistics.mean(e["prefill"]),
            "decode_tokens_per_second": statistics.mean(e["decode"]),
        }
        for size, e in sorted(rows.items())
    ]


def self_test():
    """The paths and the pinned corpus, without a model (make workloads-validate)."""
    problems = []
    if not (ROOT / "build.zig").is_file():
        problems.append(f"ROOT {ROOT} is not the repository root")
    digest = hashlib.sha256(corpus().encode()).hexdigest()
    for construction in sorted((ROOT / "tests/fixtures").glob("run-*/prompt-construction.json")):
        pinned = json.loads(construction.read_text())
        if pinned.get("corpus_sha256") != digest:
            problems.append(f"{construction.relative_to(ROOT)}: the corpus digest differs")
        for made in pinned.get("made_by_nuclis", []):
            if hashlib.sha256(corpus(made["corpus_functions"]).encode()).hexdigest() != made["corpus_sha256"]:
                problems.append(f"{construction.relative_to(ROOT)}: a made set's corpus digest differs")
    if not corpus(LONG_FUNCTIONS).startswith(corpus()):
        problems.append("the long corpus does not start with the reference's")
    if make_array(6, [1], [9, 9], [5, 6, 7, 8]) != [1, 5, 6, 7, 9, 9]:
        problems.append("make_array does not cut prefix + body + suffix")
    try:
        make_array(9, [1], [9], [5])
        problems.append("make_array accepted a corpus too short")
    except RuntimeError:
        pass
    if (
        record_suffix("docs/benchmarks/nuclis-2026-11-18-gemma4-e4b.json"),
        record_suffix("nuclis-2026-11-18.json"),
    ) != (
        "gemma4-e4b",
        "",
    ):
        problems.append("record_suffix misreads a record name")
    if (
        default_output("run-2026-11-27-inkling2", "2026-12-17", "warm"),
        default_output("run-2026-11-27-inkling2", "2026-12-17", "cold"),
    ) != ("nuclis-2026-12-17-inkling2.json", "nuclis-2026-12-17-inkling2-cold.json"):
        problems.append("default_output does not name the run's row")
    if not (ROOT / "tests/fixtures" / DEFAULT_RUN / "prompt-construction.json").is_file():
        problems.append(f"the default run {DEFAULT_RUN} is not under tests/fixtures")

    def fake(text, raw=True):
        # One token per character, the marker one token; the turn wraps the text in <u>…</u>.
        rendered = text if raw else "<u>" + text + "</u>"
        ids, i = [], 0
        while i < len(rendered):
            if rendered.startswith(MARKER, i):
                ids.append(0)
                i += len(MARKER)
            else:
                ids.append(ord(rendered[i]))
                i += 1
        return {"ids": ids, "text": rendered}

    template, prefix, suffix = template_of(fake)
    if (
        template != "<u>" + MARKER + "</u>"
        or prefix != [ord(c) for c in "<u>"]
        or suffix != [ord(c) for c in CLOSING + "</u>"]
    ):
        problems.append("template_of does not split the rendered turn at the marker")
    for problem in problems:
        print(f"nuclis-baseline: {problem}", file=sys.stderr)
    if problems:
        sys.exit(1)
    print(
        f"nuclis-baseline: self-test ok ({len(list((ROOT / 'tests/fixtures').glob('run-*/prompt-construction.json')))} pinned runs)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true", help="check the paths and the pinned corpus; run nothing")
    parser.add_argument(
        "--nuclis",
        default=str(ROOT / "zig-out/bin/nuclis"),
        help="freshly built binary (default: ./zig-out/bin/nuclis)",
    )
    parser.add_argument(
        "--model",
        default=os.path.join(
            os.environ.get("NUCLIS_HOME", os.path.expanduser("~/.nuclis")),
            DEFAULT_MODEL,
        ),
    )
    parser.add_argument(
        "--fixtures",
        default=str(ROOT / "tests/fixtures"),
        type=pathlib.Path,
        help="directory holding the reference run fixtures",
    )
    parser.add_argument("--prompt-dir", default=str(ROOT / ".zig-cache/prompts/reference"), type=pathlib.Path)
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        help="record path (default docs/benchmarks/nuclis-<date>-<the run's suffix>.json); never overwritten",
    )
    parser.add_argument("--prompt-lengths", default="512,4096,16384,32639")
    parser.add_argument("--generate", type=int, default=128)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--boundary-repetitions",
        type=int,
        default=3,
        help="repetitions for a prompt that fills the context with the output",
    )
    parser.add_argument("--ctx-size", type=int, default=32768)
    parser.add_argument("--kv", default="f16", choices=KV_PRECISIONS)
    parser.add_argument(
        "--label",
        default="warm",
        choices=("warm", "cold"),
        help="cold: one process after `sudo purge`; pass --purge to run it here",
    )
    parser.add_argument(
        "--purge", action="store_true", help="run `sudo purge` before the first run (asks for a password)"
    )
    parser.add_argument("--model-sha256", help="skip hashing the model (16 GB) when the digest is known")
    parser.add_argument("--prompts-only", action="store_true", help="build and verify the prompts, run nothing")
    parser.add_argument(
        "--run",
        default=DEFAULT_RUN,
        help="the reference run directory under --fixtures holding prompt-construction.json and the token arrays",
    )
    parser.add_argument(
        "--reference-records",
        default="",
        help="comma-separated record names under docs/benchmarks whose accepted samples are the reference rows "
        "(default: none)",
    )
    parser.add_argument(
        "--make-prompts",
        action="store_true",
        help="make the arrays --run lacks and hold the ones it has to what nuclis makes",
    )
    parser.add_argument("--family", help="the family a new run's prompt-construction.json names")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    try:
        lengths = [int(n) for n in args.prompt_lengths.split(",")]
    except ValueError:
        parser.error("--prompt-lengths must be comma-separated integers")
    if not lengths or min(lengths) <= 0 or len(lengths) != len(set(lengths)):
        parser.error("prompt lengths must be positive and unique")
    if args.generate <= 0 or args.repetitions <= 0 or args.warmup < 0 or args.boundary_repetitions <= 0:
        parser.error("output budget and repetitions must be positive; warmup non-negative")
    if max(lengths) + args.generate > args.ctx_size:
        parser.error("the longest prompt plus the output must fit the context; nothing is truncated")
    if not pathlib.Path(args.nuclis).is_file():
        parser.error(f"{args.nuclis} is not a file; build first (make metal)")
    if not pathlib.Path(args.model).is_file():
        parser.error(f"model not found: {args.model}")
    record_name = default_output(args.run, datetime.date.today().isoformat(), args.label)
    output = args.output or ROOT / "docs/benchmarks" / record_name
    if output.exists() and not args.prompts_only:
        parser.error(f"{output} exists; choose another --output")

    args.prompt_dir.mkdir(parents=True, exist_ok=True)
    construction_path = args.fixtures / args.run / "prompt-construction.json"
    if not args.make_prompts and not construction_path.is_file():
        parser.error(f"{construction_path} does not exist; --make-prompts makes the run")
    if args.make_prompts and not construction_path.is_file() and not args.family:
        parser.error("a new run needs --family")
    with tempfile.TemporaryDirectory() as scratch:
        tokenize = Tokenizer(args.nuclis, args.model, pathlib.Path(scratch))
        if args.make_prompts:
            make_prompts(args.fixtures, args.run, args.family, lengths, tokenize)
        construction = json.loads(construction_path.read_text())
        family = construction["family"]
        if family in THINKING_OFF and (
            THINKING_OFF[family] not in construction["template"]
            or THINKING_ON.get(family, "\0") in construction["template"]
        ):
            raise RuntimeError("expected the run's text template with reasoning disabled")
        if hashlib.sha256(corpus().encode()).hexdigest() != construction["corpus_sha256"]:
            raise RuntimeError("the synthetic corpus no longer matches the run's digest")
        corpus_text = corpus(LONG_FUNCTIONS)
        corpus_report = tokenize(corpus_text)
        prompts = []
        for size in lengths:
            reference_ids, source = load_reference_prompt(args.fixtures, args.run, size)
            if len(reference_ids) != size:
                raise RuntimeError(f"{source} holds {len(reference_ids)} tokens, not {size}")
            prompt = build_prompt(
                size, construction, corpus_text, corpus_report, reference_ids, tokenize, args.prompt_dir
            )
            prompt["reference_fixture"] = source
            prompt["reference_fixture_sha256"] = sha256_file(ROOT / source)
            prompts.append(prompt)
            print(
                f"prompt {size}: run input {source}; corpus tokens match the reference through token {prompt['corpus_tokens']}; "
                f"text {prompt['text_file']} ({prompt['text_bytes']} bytes) tokenizes to {prompt['text_tokens']}"
                f"{'' if prompt['text_ids_equal_reference'] else ' (IDs differ at the cut)'}",
                flush=True,
            )
    if args.prompts_only:
        return

    if args.purge:
        subprocess.run(["sudo", "purge"], check=True)
    started = timestamp()
    version = capture(args.nuclis, "--version")
    runs = []
    for prompt in prompts:
        boundary = (
            prompt["prompt_tokens"] + args.generate == args.ctx_size - 1
            or prompt["prompt_tokens"] + args.generate == args.ctx_size
        )
        repetitions = args.boundary_repetitions if boundary else args.repetitions
        runs.append(run_bench(args, prompt, repetitions, args.warmup))
    model_sha256 = args.model_sha256 or sha256_file(args.model)
    references = [name for name in args.reference_records.split(",") if name]
    record = {
        "schema_version": 1,
        "date": datetime.date.today().isoformat(),
        "label": args.label,
        "purged_before_first_run": args.purge,
        "started_at": started,
        "finished_at": timestamp(),
        "methodology": "See README.md#acceptance-runs. Each run feeds the run's token array "
        "(tests/fixtures) through `bench --prompt-tokens`; every sample is greedy with a "
        "fixed output budget and starts from an empty session; warmups are excluded from the means; peak resident "
        "memory is /usr/bin/time -l over the whole bench process (weights are memory-mapped, so it counts resident "
        "model pages).",
        "nuclis_version": version,
        "git_revision": capture("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "git_dirty": bool(capture("git", "-C", str(ROOT), "status", "--porcelain")),
        "build_mode": runs[0]["report"]["build_mode"] if runs else None,
        "zig_version": capture("zig", "version"),
        "hardware": {
            "cpu": capture("sysctl", "-n", "machdep.cpu.brand_string"),
            "memory_bytes": int(capture("sysctl", "-n", "hw.memsize") or 0),
            "cpu_cores": int(capture("sysctl", "-n", "hw.ncpu") or 0),
            "gpu": capture("system_profiler", "SPDisplaysDataType", "-detailLevel", "mini", timeout=60),
        },
        "os": capture("sw_vers"),
        "power": capture("pmset", "-g", "batt"),
        "model_path": args.model,
        "model_sha256": model_sha256,
        "backend": "metal",
        "kv_precision": args.kv,
        "context": args.ctx_size,
        "output_tokens": args.generate,
        "warmup_runs": args.warmup,
        "repetitions": args.repetitions,
        "boundary_repetitions": args.boundary_repetitions,
        "prompts": prompts,
        "summary": summarize(runs),
        "family": family,
        "run": args.run,
        "previous": previous_record(ROOT / "docs/benchmarks", record_suffix(output), output),
        "reference": {
            "about": "llama.cpp's rows from records pinned before nuclis became its own reference: a dated comparison",
            "revision": reference_revision(ROOT / "docs/benchmarks", references),
            "run": args.run,
            "rows": reference_rows(ROOT / "docs/benchmarks", references),
        }
        if references
        else None,
        "runs": runs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2) + "\n")
    print("Completed: " + str(output), flush=True)
    before = {r["prompt_tokens"]: r for r in (record["previous"] or {}).get("rows", [])}
    for row in record["summary"]:
        was = before.get(row["prompt_tokens"])
        if was:
            print(
                f"  {row['prompt_tokens']:>6} tokens against {record['previous']['record']}: prefill "
                f"{row['prefill_tokens_per_second']['mean'] / was['prefill_tokens_per_second']:.3f}x, decode "
                f"{row['decode_tokens_per_second']['mean'] / was['decode_tokens_per_second']:.3f}x",
                flush=True,
            )
        print(
            f"  {row['prompt_tokens']:>6} tokens: prefill {row['prefill_tokens_per_second']['mean']:.2f} tok/s, "
            f"decode {row['decode_tokens_per_second']['mean']:.2f} tok/s, session {row['session_bytes'] / 2**20:.0f} MiB, "
            f"peak RSS {(row['peak_resident_bytes'] or 0) / 2**30:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(1)
