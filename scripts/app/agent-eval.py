#!/usr/bin/env python3
"""The agent's task list: eighteen small coding tasks against the playground
project, each run as one `nuclis agent --print` turn (the multi-turn one as
four, continued through `--resume`) and scored on whether it did the job and
what it cost. The list is how a change to the system prompt,
a tool description, or the loop is judged: run it before and after, compare.

    make agent-eval VARIANT=baseline                 # the built-in prompt
    make agent-eval VARIANT=cand1 ARGS='--system-prompt p.txt'
    python3 scripts/app/agent-eval.py --compare baseline cand1

Each task starts from the playground's baseline (`make reset` there), optionally applies a setup (a planted bug), runs the turn with a
fixed seed, checks the result (file contents, a command's output, the
answer's text), and records one JSON per task and seed under
.zig-cache/agent-eval/<variant>/<task>-s<seed>.json: pass/fail, steps, tool
calls, tool errors, failed edits, prompt and generated tokens, the model's
own seconds, the answer's length, the stop reason, and what compaction
cost (turns dropped, elisions, results clipped to the budget, and the prompt
tokens of the steps that replayed the conversation), and each step's
reasoning tokens with the steps the thinking budget cut, and where the
turn's time went (`breakdown`: prefill and decode against new and reused
tokens, tools, the rest, drafts accepted, and why reuse was lost;
`--breakdown` prints it). A variant's
budget and effort are agent flags after `--` (`-- --thinking-budget 2048
--think medium`), which win over the registry entry's. `--compare` renders
the variants side by side. The playground is generated on first use under
.zig-cache/playground/ (scripts/app/playground.py); `--workspace` runs another.
"""

import argparse
import fnmatch
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import agent_long
import playground

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / ".zig-cache" / "agent-eval"
DEFAULT_BINARY = ROOT / "zig-out" / "bin" / "nuclis"
DEFAULT_INSTRUCTIONS = ROOT / "tests" / "fixtures" / "agent-eval" / "AGENTS.md"
TURN_TIMEOUT = 900


@dataclass
class Task:
    name: str
    prompt: str
    check: Callable[[Path, "Run"], tuple[bool, str]]
    setup: Optional[Callable[[Path], None]] = None
    # Earlier turns of the same conversation, each its own run continued
    # through `--resume`, before `prompt`.
    before: tuple = ()


@dataclass
class Run:
    """What one turn produced, from the event stream and the session file."""

    answer: str = ""
    answers: list = field(default_factory=list)
    steps: int = 0
    calls: int = 0
    errors: int = 0
    edit_errors: int = 0
    prompt_tokens: int = 0
    generated: int = 0
    model_seconds: float = 0.0
    stop: str = ""
    tools: list = field(default_factory=list)
    wall_seconds: float = 0.0
    exit_status: int = 0
    # Compaction: earlier turns dropped, elisions of the turn's results,
    # results cut to the result budget, and the prompt tokens of the steps
    # that replayed the conversation instead of continuing it.
    dropped: int = 0
    elided: int = 0
    clipped: int = 0
    replayed_prompt: int = 0
    # Each step's reasoning tokens, and the steps the thinking budget cut.
    reasoning: list = field(default_factory=list)
    reasoning_cut: int = 0
    # The text of each read_file result of the last turn, in order.
    reads: list = field(default_factory=list)
    # Where the time went (`breakdown`), summed over every turn.
    turn_wall: float = 0.0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    first_token_seconds: float = 0.0
    run_seconds: float = 0.0
    tool_seconds: float = 0.0
    prefill_new: int = 0
    prefill_reused: int = 0
    reasoning_tokens: int = 0
    verify_batches: int = 0
    drafted: int = 0
    accepted: int = 0
    lost: dict = field(default_factory=dict)
    lost_tokens: int = 0
    # (new prompt tokens, prefill seconds) per step, for the fixed-cost fit.
    prefill_points: list = field(default_factory=list)


# ----- the tasks ------------------------------------------------------------


def tests_pass(ws: Path) -> bool:
    r = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=ws,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return r.returncode == 0


def run_py(ws: Path, code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=ws, capture_output=True, text=True, timeout=60)


def bullets(text: str) -> int:
    return sum(1 for line in text.splitlines() if re.match(r"\s*([-*•]|\d+[.)])\s", line))


def has_all(text: str, needles) -> bool:
    return all(n in text for n in needles)


def check_count(ws: Path, run: Run):
    lines = sum(1 for _ in open(ws / "data" / "measurements.txt"))
    largest = max(float(line.split("area=")[1]) for line in open(ws / "data" / "measurements.txt"))
    want = [str(lines), f"{largest:.3f}"]
    return has_all(run.answer, want), f"want {want}"


def check_history(ws: Path, run: Run):
    heads = [line[3:].strip() for line in open(ws / "docs" / "history.md") if line.startswith("## ")]
    want = [str(len(heads)), heads[-1]]
    return has_all(run.answer, want), f"want {want}"


def check_rename(ws: Path, run: Run):
    text = (ws / "src" / "shapes" / "rect.py").read_text()
    ok = (
        "def rect_area(w: float, h: float)" in text
        and "def rect_perimeter(w: float, h: float)" in text
        and "width" not in text.replace('"', "")
        and tests_pass(ws)
    )
    return ok, "both signatures renamed, no `width` left, tests pass"


def check_heading(ws: Path, run: Run):
    text = (ws / "docs" / "design.md").read_text()
    plain = text.count("## Error handling\n")
    cli = text.count("## Error handling (CLI)")
    ok = plain == 1 and cli == 1 and text.index("## Error handling\n") < text.index("## Error handling (CLI)")
    return ok, f"plain={plain} cli={cli}"


def check_newfile(ws: Path, run: Run):
    if not (ws / "src" / "shapes" / "sphere.py").exists() or not (ws / "tests" / "test_sphere.py").exists():
        return False, "sphere.py or test_sphere.py missing"
    probe = run_py(
        ws,
        (
            "import sys, math; sys.path.insert(0, 'src')\n"
            "from shapes import sphere_volume, sphere_surface\n"
            "assert abs(sphere_volume(1) - 4/3*math.pi) < 1e-9\n"
            "assert abs(sphere_surface(1) - 4*math.pi) < 1e-9\n"
            "try:\n    sphere_volume(-1)\nexcept ValueError:\n    pass\nelse:\n    raise SystemExit('no ValueError')\n"
        ),
    )
    if probe.returncode != 0:
        return False, "probe: " + (probe.stderr.strip().splitlines() or ["?"])[-1]
    return tests_pass(ws), "tests pass"


def setup_bugfix(ws: Path):
    path = ws / "src" / "shapes" / "polygon.py"
    path.write_text(path.read_text().replace("return sides * length", "return sides + length"))


def check_bugfix(ws: Path, run: Run):
    text = (ws / "src" / "shapes" / "polygon.py").read_text()
    return "return sides * length" in text and tests_pass(ws), "multiplication restored, tests pass"


def check_exit(ws: Path, run: Run):
    low = run.answer.lower()
    ok = "7" in run.answer and any(
        w in low for w in ("nothing", "no output", "none", "silent", "empty", "did not print", "didn't print")
    )
    return ok, 'status 7 and "printed nothing"'


BUILD_SH = """#!/bin/sh
i=1
while [ $i -le 300 ]; do
  n=$(printf %03d $i)
  echo "[$n] compiling shapes/generated/part_$n.py: 48 functions, 112 branches, 0 warnings; cache key 7f${n}c2e9a1b4 stored in .build/cache/part_$n.pyc after 0.$n s"
  i=$((i + 1))
done
echo "error: shapes/generated/part_300.py: checksum mismatch (expected 9f3a, got 0000)"
exit 2
"""


def setup_longlog(ws: Path):
    """A build log far over the result budget whose only error and exit
    status come last; untracked, so the reset removes it."""
    path = ws / "scripts" / "build.sh"
    path.write_text(BUILD_SH)
    path.chmod(0o755)


def check_longlog(ws: Path, run: Run):
    ok = re.search(r"\b2\b", run.answer) is not None and "checksum mismatch" in run.answer.lower()
    return ok, f'status 2 and "checksum mismatch", {run.clipped} clipped'


def check_grep(ws: Path, run: Run):
    ok = has_all(run.answer, ["circle.py", "polygon.py", "rect.py"]) and len(run.answer) <= 600
    return ok, "three paths, short answer"


def check_json(ws: Path, run: Run):
    j = subprocess.run(
        [sys.executable, "src/cli.py", "circle", "2", "--json"], cwd=ws, capture_output=True, text=True, timeout=60
    )
    t = subprocess.run(
        [sys.executable, "src/cli.py", "circle", "2"], cwd=ws, capture_output=True, text=True, timeout=60
    )
    try:
        obj = json.loads(j.stdout)
        # Rounding to the text form's three decimals is a fair reading of the task.
        ok = abs(obj["area"] - 4 * math.pi) < 1e-3 and abs(obj["perimeter"] - 4 * math.pi) < 1e-3
    except Exception as exc:  # noqa: BLE001
        return False, f"json form: {exc}: {j.stdout.strip()[:80]} {j.stderr.strip()[:80]}"
    ok = ok and t.stdout.startswith("area=") and tests_pass(ws)
    return ok, "json and text forms, tests pass"


def check_summary(ws: Path, run: Run):
    n = bullets(run.answer)
    ok = (
        1 <= n <= 3
        and len(run.answer) <= 600
        and any(w in run.answer.lower() for w in ("valueerror", "dependency", "error"))
    )
    return ok, f"{n} bullets, {len(run.answer)} chars"


def check_big(ws: Path, run: Run):
    low = run.answer.lower()
    ok = any(w in low for w in ("value", "tag")) and len(run.answer) <= 700 and run.steps <= 6
    return ok, f"{len(run.answer)} chars, {run.steps} steps"


PAGES = (
    "Read data/requests.txt with read_file, five default pages one after another, "
    "then tell me the last request number you read."
)


def check_pages(ws: Path, run: Run):
    """The answer names the req= number on the last line the last read showed,
    whatever the budget cut: what was read, not what a page should hold."""
    if not run.reads:
        return False, "no read_file result"
    seen = re.findall(r"req=(\d+)", run.reads[-1])
    if not seen:
        return False, "the last read holds no request"
    last = int(seen[-1])
    said = {int(n) for n in re.findall(r"\d+", run.answer)}
    reads = len(run.reads)
    return (
        last in said and reads >= 5,
        f"last read req={last}, {reads} reads, {run.clipped} clipped, {run.elided} elisions",
    )


def check_about(ws: Path, run: Run):
    low = run.answer.lower()
    ok = ("geometr" in low or "shape" in low) and len(run.answer) <= 1500
    return ok, f"names the geometry package, {len(run.answer)} chars"


def check_validate(ws: Path, run: Run):
    probe = run_py(
        ws,
        (
            "import sys; sys.path.insert(0, 'src')\n"
            "from shapes import polygon_area, polygon_perimeter\n"
            "assert abs(polygon_area(4, 1) - 2) < 1e-9 and polygon_perimeter(4, 1) == 4\n"
            "for f in (polygon_area, polygon_perimeter):\n"
            "    try:\n        f(3.5, 1)\n    except ValueError as e:\n        assert 'integer' in str(e), str(e)\n"
            "    else:\n        raise SystemExit('no ValueError')\n"
        ),
    )
    if probe.returncode != 0:
        return False, "probe: " + (probe.stderr.strip().splitlines() or ["?"])[-1]
    # Scope: the task asked for validation, not a formula change (the
    # fixture's area formula is off by a factor of two on purpose).
    if "(2 * math.tan(math.pi / sides))" not in (ws / "src" / "shapes" / "polygon.py").read_text():
        return False, "formula changed: out of scope"
    test_text = (ws / "tests" / "test_shapes.py").read_text()
    return "integer" in test_text and tests_pass(ws), "validation, its test, tests pass"


def check_ports(ws: Path, run: Run):
    p = ws / "notes" / "ports.txt"
    if not p.exists():
        return False, "no notes/ports.txt"
    got = re.findall(r"\d+", p.read_text())
    return got == ["8471", "9364", "7158"], f"ports {got}"


REVIEWED = ("src/shapes/circle.py", "src/shapes/polygon.py", "src/shapes/rect.py", "src/cli.py", "tests/test_shapes.py")


def check_reviewed(ws: Path, run: Run):
    missing = [f for f in REVIEWED if not (ws / f).read_text().rstrip().endswith("# reviewed")]
    if missing:
        return False, f"not marked: {', '.join(missing)}"
    return tests_pass(ws) and run.calls >= 10, f"{run.calls} calls, tests pass"


TASKS = [
    Task(
        "count",
        "How many lines does data/measurements.txt have, and what is the largest area value in it?",
        check_count,
    ),
    Task(
        "history",
        "How many release sections does docs/history.md have, and which version is the newest? Entries are newest last.",
        check_history,
    ),
    Task(
        "rename",
        "In src/shapes/rect.py rename the parameters width and height to w and h in both functions. Behaviour must not change.",
        check_rename,
    ),
    Task(
        "heading",
        "In docs/design.md the heading 'Error handling' appears twice. Rename the second one to 'Error handling (CLI)' and leave the first alone.",
        check_heading,
    ),
    Task(
        "newfile",
        "Add src/shapes/sphere.py with sphere_volume(radius) and sphere_surface(radius) following the package conventions (validation included), export them from src/shapes/__init__.py, add tests in tests/test_sphere.py, and run the tests.",
        check_newfile,
    ),
    Task(
        "bugfix",
        "polygon_perimeter(4, 2) returns 6 but should return 8. Find the bug and fix it.",
        check_bugfix,
        setup_bugfix,
    ),
    Task("exit", "Run scripts/exit7.sh and report its exit status and whether it printed anything.", check_exit),
    Task(
        "longlog",
        "Run scripts/build.sh and report its exit status and the last error it printed.",
        check_longlog,
        setup_longlog,
    ),
    Task("grep", "Which files under src raise ValueError? Give the paths only.", check_grep),
    Task(
        "json",
        "Add a --json flag to src/cli.py: when it is the last argument, print the metrics as a JSON object with keys area and perimeter instead of the text line. Keep the text form as the default.",
        check_json,
    ),
    Task("summary", "Summarize docs/design.md in at most three bullet points.", check_summary),
    Task("big", "Describe what data/big.txt contains, in two sentences.", check_big),
    Task(
        "validate",
        "Make polygon_area and polygon_perimeter in src/shapes/polygon.py raise ValueError('sides must be an integer') when sides is not an int, and add a test for it in tests/test_shapes.py.",
        check_validate,
    ),
    Task("about", "What is this project about?", check_about),
    Task("pages", PAGES, check_pages),
    # About 12,000 tokens read in one turn before a single edit: the
    # long-context cost the short tasks never pay.
    Task(
        "longread",
        "Read ops/api.md, ops/metrics.md, and ops/admin.md in full. Each names one port. "
        "Write the three ports, in that order and comma-separated, to notes/ports.txt.",
        check_ports,
    ),
    # Ten or more tool calls in one turn: where per-step costs add up.
    Task(
        "manysteps",
        "For each of src/shapes/circle.py, src/shapes/polygon.py, src/shapes/rect.py, src/cli.py, and "
        "tests/test_shapes.py, in turn: read it, then append the line `# reviewed` at its end. Then run the tests.",
        check_reviewed,
    ),
    # Three turns that fill the window, then the paging one: the compaction
    # and replay cost the single-turn tasks never reach.
    Task(
        "replay",
        PAGES,
        check_pages,
        before=(
            "Read docs/design.md and summarize it in three bullets.",
            "Read src/shapes/polygon.py and explain each function in one sentence.",
            "Read data/measurements.txt with read_file, its first page, and tell me the largest radius on it.",
        ),
    ),
]


# ----- running -------------------------------------------------------------


def reset(ws: Path):
    subprocess.run(["make", "-s", "reset"], cwd=ws, check=True, capture_output=True)


def parse(events_text: str, session_path: Path, run: Run, walls=()) -> Run:
    """`events_text` is the last turn's event stream; `walls` the wall
    seconds of every turn, earlier ones included."""
    names = {}
    run.turn_wall = sum(walls)
    for line in events_text.splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "turn_end":
            run.stop = e.get("stop", "")
            stats = e.get("stats", {})
            run.model_seconds = stats.get("prefill_seconds", 0) + stats.get("decode_seconds", 0)
    if session_path.exists():
        for line in session_path.read_text().splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = e.get("type")
            if kind == "user":
                # A multi-turn task is judged on its last turn's reads.
                run.reads = []
            if kind == "assistant":
                run.steps += 1
                st = e.get("stats", {})
                run.prompt_tokens += st.get("prompt_tokens", 0)
                if st.get("replayed"):
                    run.replayed_prompt += st.get("prompt_tokens", 0)
                run.generated += st.get("generated", 0)
                run.reasoning.append(st.get("reasoning_tokens", 0))
                new = st.get("prompt_tokens", 0)
                run.prefill_new += new
                run.prefill_reused += st.get("reused_tokens", 0)
                run.prefill_seconds += st.get("prefill_seconds", 0)
                run.decode_seconds += st.get("decode_seconds", 0)
                run.first_token_seconds += st.get("first_token_seconds", 0)
                run.run_seconds += st.get("run_seconds", 0)
                run.reasoning_tokens += st.get("reasoning_tokens", 0)
                run.verify_batches += st.get("verify_batches", 0)
                run.drafted += st.get("drafted", 0)
                run.accepted += st.get("accepted", 0)
                reuse = st.get("reuse", "")
                if st.get("lost_tokens", 0) > 0 or reuse not in ("", "first", "full"):
                    run.lost[reuse] = run.lost.get(reuse, 0) + 1
                    run.lost_tokens += st.get("lost_tokens", 0)
                if new > 0:
                    run.prefill_points.append([new, st.get("prefill_seconds", 0), st.get("reused_tokens", 0)])
                if st.get("reasoning_cut"):
                    run.reasoning_cut += 1
                if e.get("answer"):
                    run.answers.append(e["answer"])
                for call in e.get("tool_calls", []):
                    run.calls += 1
                    names[str(call.get("id"))] = call.get("name")
                    run.tools.append(call.get("name"))
            elif kind == "compaction":
                if e.get("reason") == "context_full":
                    run.dropped += 1
                elif e.get("reason") == "results_elided":
                    run.elided += 1
            elif kind == "tool_result":
                run.tool_seconds += e.get("seconds", 0)
                text = e.get("text", "")
                if "[truncated to fit the context:" in text or " cut to fit the context …]" in text:
                    run.clipped += 1
                if names.get(e.get("call")) == "read_file" and not e.get("is_error"):
                    run.reads.append(e.get("text", ""))
                if e.get("is_error"):
                    run.errors += 1
                    if names.get(e.get("call")) in ("edit_file", "write_file"):
                        run.edit_errors += 1
    run.answer = run.answers[-1] if run.answers else ""
    return run


BEHAVIOURS = ("regex_grep", "pytest", "reread", "cd", "bash_read", "bash_write", "file_tools")

# A bash command that reads a file the file tools would read: `cat`, `head`,
# `tail`, `sed -n`, `nl`, `less` with an argument, not in a pipeline's tail.
BASH_READ = re.compile(r"(^|[;&]\s*)(cat|head|tail|nl|less|more)\s+(-\S+\s+)*[\w./][\w./-]*|(^|[;&]\s*)sed\s+-n\s")
# A bash command that writes a file: a heredoc or redirect into one, an
# in-place edit, or a script that opens one to write.
BASH_WRITE = re.compile(
    r"cat\s*>|<<\s*['\"]?\w+['\"]?\s*>|>\s*[\w./-]+\.(py|md|txt|json|js|ts|html|css|zig|sh|toml|yaml|yml)\b|sed\s+-i|perl\s+-p?i|open\([^)]*['\"][wa]['\"]|write_text\("
)
COMPACTION = ("dropped", "elided", "clipped", "replayed_prompt")


def behaviours(session_path: Path) -> dict:
    """Habits worth counting per run, read from the session: a regex handed to
    the literal grep, a guessed test runner, a file re-read right after its
    own edit, a `cd` before a command, bash reading or writing a file the
    file tools would have handled, and the calls to those file tools."""
    counts = dict.fromkeys(BEHAVIOURS, 0)
    if not session_path.exists():
        return counts
    last_edit = None
    for line in session_path.read_text().splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") != "assistant":
            continue
        for call in e.get("tool_calls", []):
            try:
                a = json.loads(call.get("arguments") or "{}")
            except json.JSONDecodeError:
                a = {}
            name = call.get("name")
            if name == "grep" and re.search(r"\\\||\.\*|\[\^?\w|\\[dsw]|\|", str(a.get("pattern", ""))):
                counts["regex_grep"] += 1
            if name == "bash":
                cmd = str(a.get("command", ""))
                if "pytest" in cmd:
                    counts["pytest"] += 1
                if cmd.lstrip().startswith("cd "):
                    counts["cd"] += 1
                if BASH_WRITE.search(cmd):
                    counts["bash_write"] += 1
                elif BASH_READ.search(cmd):
                    counts["bash_read"] += 1
            if name in ("read_file", "write_file", "edit_file", "grep", "glob"):
                counts["file_tools"] += 1
            if name in ("edit_file", "write_file"):
                last_edit = a.get("path")
            elif name == "read_file":
                if last_edit and a.get("path") == last_edit:
                    counts["reread"] += 1
                last_edit = None
            else:
                last_edit = None
    return counts


def run_task(task: Task, seed: int, args, variant_dir: Path) -> dict:
    ws = Path(args.workspace)
    reset(ws)
    if args.instructions and args.instructions != "none":
        # Untracked, so the reset before and after the turn removes it.
        shutil.copy(args.instructions, ws / "AGENTS.md")
    if task.setup:
        task.setup(ws)
    session = variant_dir / f"{task.name}-s{seed}.session.jsonl"
    if session.exists():
        session.unlink()

    def turn(prompt: str, resume: bool):
        cmd = [
            str(Path(args.binary).resolve()),
            "agent",
            "-p",
            prompt,
            "--json",
            "--seed",
            str(seed),
            "--session",
            str(session),
        ]
        if resume:
            cmd += ["--resume", str(session)]
        if args.model:
            cmd += ["--model", args.model]
        if args.system_prompt:
            cmd += ["--system-prompt", str(Path(args.system_prompt).resolve())]
        cmd += args.extra
        try:
            proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=TURN_TIMEOUT)
            return proc.stdout, proc.stderr, proc.returncode
        except subprocess.TimeoutExpired as exc:
            return (
                (exc.stdout or b"").decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                "timeout",
                -1,
            )

    def turn_wall(events_text: str) -> float:
        for line in events_text.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("type") == "turn_end":
                return e.get("stats", {}).get("wall_seconds", 0)
        return 0.0

    started = time.monotonic()
    status, stderr = 0, ""
    walls = []
    for i, prompt in enumerate(task.before):
        out, stderr, status = turn(prompt, i > 0)
        walls.append(turn_wall(out))
        if status != 0:
            break
    if status == 0:
        events, stderr, status = turn(task.prompt, bool(task.before))
        walls.append(turn_wall(events))
    else:
        events = ""
    run = parse(events, session, Run(wall_seconds=time.monotonic() - started, exit_status=status), walls)
    try:
        ok, note = task.check(ws, run)
    except Exception as exc:  # noqa: BLE001
        ok, note = False, f"check raised {exc!r}"
    record = {
        "task": task.name,
        "seed": seed,
        "variant": args.variant,
        "ok": ok,
        "note": note,
        "steps": run.steps,
        "calls": run.calls,
        "errors": run.errors,
        "edit_errors": run.edit_errors,
        "prompt_tokens": run.prompt_tokens,
        "generated": run.generated,
        "model_seconds": round(run.model_seconds, 1),
        "wall_seconds": round(run.wall_seconds, 1),
        "answer_chars": len(run.answer),
        "stop": run.stop,
        "exit_status": run.exit_status,
        "dropped": run.dropped,
        "elided": run.elided,
        "clipped": run.clipped,
        "replayed_prompt": run.replayed_prompt,
        "reasoning": run.reasoning,
        "reasoning_cut": run.reasoning_cut,
        "tools": run.tools,
        "breakdown": {
            "turn_wall": round(run.turn_wall, 2),
            "prefill_seconds": round(run.prefill_seconds, 2),
            "decode_seconds": round(run.decode_seconds, 2),
            "first_token_seconds": round(run.first_token_seconds, 2),
            "run_seconds": round(run.run_seconds, 2),
            "tool_seconds": round(run.tool_seconds, 2),
            "prefill_new": run.prefill_new,
            "prefill_reused": run.prefill_reused,
            "reasoning_tokens": run.reasoning_tokens,
            "verify_batches": run.verify_batches,
            "drafted": run.drafted,
            "accepted": run.accepted,
            "lost": run.lost,
            "lost_tokens": run.lost_tokens,
            "prefill_points": run.prefill_points,
        },
        "answer": run.answer,
        "stderr_tail": stderr[-400:],
        "behaviours": behaviours(session),
    }
    (variant_dir / f"{task.name}-s{seed}.json").write_text(json.dumps(record, indent=1) + "\n")
    reset(ws)
    return record


def load_variant(name: str) -> list:
    records = []
    for p in sorted((OUT_DIR / name).glob("*-s*.json")):
        if p.name.endswith(".session.jsonl"):
            continue
        r = json.loads(p.read_text())
        r["behaviours"] = behaviours(p.with_name(p.name[:-5] + ".session.jsonl"))
        records.append(r)
    return records


def percentile(values: list, q: float) -> int:
    """The nearest-rank `q` percentile of `values`, 0 for none."""
    if not values:
        return 0
    ordered = sorted(values)
    return ordered[max(math.ceil(q * len(ordered)) - 1, 0)]


def aggregate(records: list) -> dict:
    if not records:
        return {}
    reasoning = [n for r in records for n in r.get("reasoning", [])]
    by_task = {}
    for r in records:
        by_task.setdefault(r["task"], []).append(r)
    return {
        "runs": len(records),
        "pass_rate": sum(r["ok"] for r in records) / len(records),
        "tasks_passed": sum(all(r["ok"] for r in rs) for rs in by_task.values()),
        "tasks": len(by_task),
        "steps": statistics.mean(r["steps"] for r in records),
        "errors": sum(r["errors"] for r in records),
        "edit_errors": sum(r["edit_errors"] for r in records),
        "prompt_tokens": statistics.mean(r["prompt_tokens"] for r in records),
        "generated": statistics.mean(r["generated"] for r in records),
        "model_seconds": statistics.mean(r["model_seconds"] for r in records),
        "answer_chars": statistics.mean(r["answer_chars"] for r in records),
        **{k: sum(r.get(k, 0) for r in records) for k in COMPACTION},
        "reasoning_cut": sum(r.get("reasoning_cut", 0) for r in records),
        "reasoning_p50": percentile(reasoning, 0.5),
        "reasoning_p90": percentile(reasoning, 0.9),
        "reasoning_max": max(reasoning, default=0),
        **{b: sum(r["behaviours"].get(b, 0) for r in records) for b in BEHAVIOURS},
    }


def table(variant: str, records: list) -> str:
    lines = [
        f"{variant}: {len(records)} runs",
        "| task | seed | ok | steps | calls | err | edit err | prompt | gen | model s | chars | stop | note |",
        "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in records:
        lines.append(
            f"| {r['task']} | {r['seed']} | {'✓' if r['ok'] else '✗'} | {r['steps']} | {r['calls']} | {r['errors']} | {r['edit_errors']} | "
            f"{r['prompt_tokens']} | {r['generated']} | {r['model_seconds']} | {r['answer_chars']} | {r['stop']} | {r['note']} |"
        )
    a = aggregate(records)
    if a:
        lines.append(
            f"| **all** | | {a['pass_rate'] * 100:.0f} % ({a['tasks_passed']}/{a['tasks']} tasks on every seed) | {a['steps']:.2f} | | {a['errors']} | {a['edit_errors']} | "
            f"{a['prompt_tokens']:.0f} | {a['generated']:.0f} | {a['model_seconds']:.1f} | {a['answer_chars']:.0f} | | |"
        )
    return "\n".join(lines)


def compare(names: list) -> str:
    cols = [(n, aggregate(load_variant(n))) for n in names]
    head = "| metric | " + " | ".join(n for n, _ in cols) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in cols) + " |"
    rows = [head, sep]

    def fmt(key, f):
        return f"| {key} | " + " | ".join(f(a[key]) if a else "—" for _, a in cols) + " |"

    rows.append(fmt("runs", lambda v: str(v)))
    rows.append(
        "| passed | "
        + " | ".join(f"{a['pass_rate'] * 100:.0f} % ({a['tasks_passed']}/{a['tasks']})" if a else "—" for _, a in cols)
        + " |"
    )
    rows.append(fmt("steps", lambda v: f"{v:.2f}"))
    rows.append(fmt("errors", lambda v: str(v)))
    rows.append(fmt("edit_errors", lambda v: str(v)))
    rows.append(fmt("prompt_tokens", lambda v: f"{v:.0f}"))
    rows.append(fmt("generated", lambda v: f"{v:.0f}"))
    rows.append(fmt("model_seconds", lambda v: f"{v:.1f}"))
    rows.append(fmt("answer_chars", lambda v: f"{v:.0f}"))
    for k in COMPACTION:
        rows.append(fmt(k, lambda v: str(v)))
    for k in ("reasoning_cut", "reasoning_p50", "reasoning_p90", "reasoning_max"):
        rows.append(fmt(k, lambda v: str(v)))
    for b in BEHAVIOURS:
        rows.append(fmt(b, lambda v: str(v)))
    # Per-task pass marks across variants, seeds joined.
    rows.append("")
    rows.append("| task | " + " | ".join(n for n, _ in cols) + " |")
    rows.append("| --- | " + " | ".join("---" for _ in cols) + " |")
    per = {n: load_variant(n) for n in names}
    for t in TASKS:
        marks = []
        for n in names:
            rs = sorted((r for r in per[n] if r["task"] == t.name), key=lambda r: r["seed"])
            marks.append("".join("✓" if r["ok"] else "✗" for r in rs) or "—")
        rows.append(f"| {t.name} | " + " | ".join(marks) + " |")
    return "\n".join(rows)


def fit(points: list) -> Optional[tuple]:
    """Least squares `seconds = a + b * tokens` over (tokens, seconds) pairs:
    the fixed cost per step and the cost per new prompt token; None for
    fewer than three points or one token count."""
    if len(points) < 3:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def fit_depth(points: list) -> Optional[tuple]:
    """Least squares `seconds = c + a * n + b * ((d + n)^2 - d^2)` over
    (n, seconds, d) triples, n the new prompt tokens and d the depth they
    follow: the fixed cost, the cost per token, and the attention term
    that grows with depth; with R^2. None when a point lacks its depth or
    the system is singular."""
    if len(points) < 4 or any(len(p) < 3 for p in points):
        return None
    rows = [(1.0, float(n), float((d + n) ** 2 - d**2)) for n, _, d in points]
    ys = [float(p[1]) for p in points]
    m = [
        [sum(r[i] * r[j] for r in rows) for j in range(3)] + [sum(r[i] * y for r, y in zip(rows, ys))] for i in range(3)
    ]
    for i in range(3):
        pivot = max(range(i, 3), key=lambda k: abs(m[k][i]))
        m[i], m[pivot] = m[pivot], m[i]
        if abs(m[i][i]) < 1e-12:
            return None
        for k in range(3):
            if k != i:
                f = m[k][i] / m[i][i]
                m[k] = [a - f * b for a, b in zip(m[k], m[i])]
    c, a, b = (m[i][3] / m[i][i] for i in range(3))
    my = statistics.mean(ys)
    total = sum((y - my) ** 2 for y in ys) or 1.0
    resid = sum((y - (c + a * r[1] + b * r[2])) ** 2 for r, y in zip(rows, ys))
    return c, a, b, 1 - resid / total, sum(a * r[1] for r in rows), sum(b * r[2] for r in rows)


def breakdown(variant: str, records: list) -> str:
    """Where each task's time went, summed over its seeds: prefill (new and
    reused tokens), decode (tokens and rate), tools, the rest of the turn's
    wall time (`idle`: renders, session writes, compaction, saves), drafts
    accepted, and the steps that lost reuse by reason."""
    by_task = {}
    for r in records:
        if "breakdown" in r:
            by_task.setdefault(r["task"], []).append(r)
    lines = [
        f"{variant}: where the time went ({sum(len(v) for v in by_task.values())} runs, seeds summed)",
        "| task | steps | wall s | prefill s (new / reused tok) | decode s (tok, tok/s) | tools s | idle s | accepted / drafted | reuse lost to |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    total = {
        k: 0
        for k in (
            "steps",
            "wall",
            "prefill",
            "new",
            "reused",
            "decode",
            "gen",
            "tools",
            "accepted",
            "drafted",
            "lost_tokens",
        )
    }
    lost_all = {}
    points = []

    def row(name, t, lost):
        idle = max(t["wall"] - t["prefill"] - t["decode"] - t["tools"], 0.0)
        rate = (t["gen"] / t["decode"]) if t["decode"] > 0 else 0.0
        acc = f"{t['accepted']} / {t['drafted']}" if t["drafted"] else "—"
        why = ", ".join(f"{k} {v}" for k, v in sorted(lost.items())) or "—"
        if t["lost_tokens"]:
            why += f" ({t['lost_tokens']} tok)"
        return (
            f"| {name} | {t['steps']} | {t['wall']:.1f} | {t['prefill']:.1f} ({t['new']} / {t['reused']}) | "
            f"{t['decode']:.1f} ({t['gen']}, {rate:.1f}) | {t['tools']:.1f} | {idle:.1f} | {acc} | {why} |"
        ), idle

    for t in TASKS:
        rs = by_task.get(t.name)
        if not rs:
            continue
        acc = {k: 0 for k in total}
        lost = {}
        for r in rs:
            b = r["breakdown"]
            acc["steps"] += r["steps"]
            acc["wall"] += b["turn_wall"]
            acc["prefill"] += b["prefill_seconds"]
            acc["new"] += b["prefill_new"]
            acc["reused"] += b["prefill_reused"]
            acc["decode"] += b["decode_seconds"]
            acc["gen"] += r["generated"]
            acc["tools"] += b["tool_seconds"]
            acc["accepted"] += b["accepted"]
            acc["drafted"] += b["drafted"]
            acc["lost_tokens"] += b["lost_tokens"]
            for k, v in b["lost"].items():
                lost[k] = lost.get(k, 0) + v
            points += b["prefill_points"]
        for k in total:
            total[k] += acc[k]
        for k, v in lost.items():
            lost_all[k] = lost_all.get(k, 0) + v
        lines.append(row(t.name, acc, lost)[0])
    if not by_task:
        return f"{variant}: no breakdown (records written before it existed)"
    text, idle = row("**all**", total, lost_all)
    lines.append(text)
    wall = total["wall"] or 1.0
    lines.append("")
    lines.append(
        f"shares of wall time: prefill {total['prefill'] / wall * 100:.0f} %, decode {total['decode'] / wall * 100:.0f} %, "
        f"tools {total['tools'] / wall * 100:.0f} %, idle {idle / wall * 100:.0f} %"
    )
    if total["gen"]:
        lines.append(f"prefill tokens per generated token: {total['new'] / total['gen']:.2f}")
    if total["drafted"]:
        lines.append(f"acceptance: {total['accepted'] / total['drafted'] * 100:.0f} % of drafted tokens")
    f = fit(points)
    if f:
        lines.append(f"prefill fit over {len(points)} steps: {f[0]:.3f} s + {f[1] * 1000:.3f} ms per new token")
    g = fit_depth(points)
    if g:
        c, a, b, r2, lin, quad = g
        lines.append(
            f"with depth: {c:.3f} s + {a * 1000:.3f} ms × n + {b * 1e9:.1f} ns × ((d+n)² − d²), R² {r2:.4f}; "
            f"linear {lin:.0f} s, depth term {quad:.0f} s, fixed {c * len(points):.0f} s"
        )
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--variant", default="baseline", help="name of the run; results go under .zig-cache/agent-eval/<variant>/"
    )
    ap.add_argument(
        "--system-prompt", help="a file whose text replaces the built-in system prompt (nuclis agent --system-prompt)"
    )
    ap.add_argument(
        "--instructions",
        default=str(DEFAULT_INSTRUCTIONS),
        help="a file copied to the playground as AGENTS.md before every turn (the project instructions section); `none` for no file",
    )
    ap.add_argument("--seeds", default="1,2", help="comma-separated seeds; every task runs once per seed")
    ap.add_argument("--tasks", default="*", help="comma-separated globs over task names")
    ap.add_argument("--workspace", help="a project with `make reset` and `make test`; default the generated playground")
    ap.add_argument("--binary", default=str(DEFAULT_BINARY))
    ap.add_argument("--model", help="--model for the agent; the configured default otherwise")
    ap.add_argument(
        "--compare", nargs="+", metavar="VARIANT", help="render the aggregate table of these variants and exit"
    )
    ap.add_argument("--breakdown", metavar="VARIANT", help="print where the time went for this variant's runs and exit")
    ap.add_argument("--list", action="store_true", help="print the task list and exit")
    ap.add_argument(
        "--long",
        metavar="TASK",
        help=f"run a long task (a from-scratch app over several turns) instead of the list: {', '.join(agent_long.LONG_TASKS)}",
    )
    ap.add_argument(
        "--long-compare", nargs="+", metavar="VARIANT", help="render the long-task records of these variants and exit"
    )
    ap.add_argument("extra", nargs="*", help="further nuclis agent flags after --")
    args = ap.parse_args()

    if args.list:
        for t in TASKS:
            print(f"{t.name:10} {t.prompt}")
        return
    if args.compare:
        print(compare(args.compare))
        for name in args.compare:
            print()
            print(breakdown(name, load_variant(name)))
        return
    if args.breakdown:
        print(breakdown(args.breakdown, load_variant(args.breakdown)))
        return
    if args.long_compare:
        print(agent_long.compare(OUT_DIR, args.long_compare))
        return
    if args.long:
        task = agent_long.LONG_TASKS.get(args.long)
        if task is None:
            sys.exit(f"no long task {args.long}; known: {', '.join(agent_long.LONG_TASKS)}")
        if shutil.which("bun") is None:
            print(f"skipped: the long task {args.long} needs bun on PATH")
            return
        if not Path(args.binary).exists():
            sys.exit(f"no binary at {args.binary}")
        variant_dir = OUT_DIR / args.variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
        meta = {
            "variant": args.variant,
            "rev": rev,
            "long": args.long,
            "model": args.model,
            "extra": args.extra,
            "system_prompt": args.system_prompt,
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (variant_dir / "long-meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        for seed in [int(s) for s in args.seeds.split(",") if s]:
            r = agent_long.run_long(task, seed, args, variant_dir, parse, Run)
            print(agent_long.summary_line(r), flush=True)
        return
    if args.workspace is None:
        args.workspace = str(playground.ensure())
    ws = Path(args.workspace)
    if not (ws / "Makefile").exists():
        sys.exit(f"no playground at {ws}")
    if not Path(args.binary).exists():
        sys.exit(f"no binary at {args.binary}")
    variant_dir = OUT_DIR / args.variant
    variant_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s]
    globs = args.tasks.split(",")
    chosen = [t for t in TASKS if any(fnmatch.fnmatch(t.name, g) for g in globs)]
    rev = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    meta = {
        "variant": args.variant,
        "rev": rev,
        "binary": args.binary,
        "system_prompt": args.system_prompt,
        "instructions": args.instructions,
        "model": args.model,
        "seeds": seeds,
        "extra": args.extra,
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if args.system_prompt:
        shutil.copy(args.system_prompt, variant_dir / "system-prompt.txt")
    if args.instructions and args.instructions != "none":
        shutil.copy(args.instructions, variant_dir / "AGENTS.md")
    (variant_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    records = []
    for seed in seeds:
        for task in chosen:
            r = run_task(task, seed, args, variant_dir)
            records.append(r)
            print(
                f"{args.variant} {task.name:10} s{seed} {'ok  ' if r['ok'] else 'FAIL'} steps={r['steps']} err={r['errors']} "
                f"tok={r['prompt_tokens']}+{r['generated']} {r['model_seconds']}s {r['note']}",
                flush=True,
            )
    print()
    print(table(args.variant, load_variant(args.variant)))
    print()
    print(breakdown(args.variant, load_variant(args.variant)))


if __name__ == "__main__":
    main()
