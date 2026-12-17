#!/usr/bin/env python3
"""Fails when a Metal function was modified or added; deleting whole ones is fine.

Every `.metal` file under inference/src is split into its top-level units:
functions, and what they compile against (structs, constants, `#define`s,
template instantiations, macro calls). Each unit is hashed without its comments
and indentation and compared with the baseline, which lives in the main
checkout so every worktree answers to the same one:

    <main checkout>/.zig-cache/kernel-hashes.json

A unit is keyed by its file's name, not its path, so moving a file between
directories changes nothing; two files of one name are an error.

Without a baseline there is nothing to hold the kernels to, and the check
passes with a note. `--write-baseline` records this tree's units, and refuses
to replace a baseline that exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import checkout  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BASELINE = checkout.main_root() / ".zig-cache" / "kernel-hashes.json"
SCHEMA = 1

# `file.metal::name` to the sorted digests of the units so named (overloads share one).
Inventory = dict[str, list[str]]

STRING = re.compile(r'"(?:\\.|[^"\\\n])*"')
STRING_OR_COMMENT = re.compile(r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/', re.DOTALL)
MACRO_CALL = re.compile(r"[A-Z_][A-Z0-9_]*\s*\(")
TERMINATOR = re.compile(r"\s*;")


class Malformed(Exception):
    """A source the splitter cannot follow, or a baseline it did not write."""


# ---- splitting a source into units -------------------------------------------


def strip_comments(source: str) -> str:
    def replace(match: re.Match[str]) -> str:
        text = match[0]
        if text.startswith('"'):
            return text
        return " " if text.startswith("/*") else ""

    return STRING_OR_COMMENT.sub(replace, source)


def normalize(text: str) -> str:
    """Line by line without indentation, runs of blanks, or empty lines."""
    lines = (" ".join(line.split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def directive_end(text: str, start: int) -> int:
    """Past the preprocessor line at `start`, continuations included."""
    at = start
    while True:
        end = text.find("\n", at)
        if end < 0:
            return len(text)
        if not text[at:end].rstrip().endswith("\\"):
            return end
        at = end + 1


def unit_end(text: str, start: int) -> int:
    """Past the declaration at `start`: a function's closing brace, a macro
    call's closing parenthesis (either with its `;`, if any), else the `;`."""
    macro = MACRO_CALL.match(text, start) is not None
    function = False
    depth = 0
    at = start
    while at < len(text):
        string = STRING.match(text, at)
        if string:
            at = string.end()
            continue
        c = text[at]
        if c in "([{":
            if c == "{" and depth == 0:
                function = text[start:at].rstrip().endswith(")")
            depth += 1
        elif c in ")]}":
            depth -= 1
            if depth < 0:
                raise Malformed(f"unbalanced {c!r} after {text[start : start + 60]!r}")
            if depth == 0 and ((c == "}" and function) or (c == ")" and macro)):
                terminator = TERMINATOR.match(text, at + 1)
                return terminator.end() if terminator else at + 1
        elif c == ";" and depth == 0:
            return at + 1
        at += 1
    raise Malformed(f"no end to {text[start : start + 60]!r}")


def without_template(head: str) -> str:
    """`head` past its leading `template <...>` parameter lists."""
    while re.match(r"template\s*<", head):
        depth = 0
        for at, c in enumerate(head):
            depth += (c == "<") - (c == ">")
            if c == ">" and depth == 0:
                head = head[at + 1 :].lstrip()
                break
        else:
            return head
    return head


def name_of(unit: str) -> str:
    """What a report calls the unit; the entry point's name where it has one."""
    if unit.startswith("#"):
        define = re.match(r"#\s*define\s+(\w+)", unit)
        return f"#define {define[1]}" if define else unit.split("\n", 1)[0]
    if MACRO_CALL.match(unit):
        return " ".join(unit.split())
    head = " ".join(unit.split("{", 1)[0].split())
    host = re.search(r'host_name\(\s*"([^"]+)"', head)
    if host:
        return host[1]
    head = without_template(re.sub(r"\[\[.*?\]\]", " ", head).strip())
    aggregate = re.match(r"(?:struct|enum|union)\s+(?:class\s+)?(\w+)", head)
    if aggregate:
        return aggregate[1]
    paren, equals = head.find("("), head.find("=")
    if paren >= 0 and (equals < 0 or paren < equals):
        called = re.search(r"([\w:]+)\s*(?:<[^()]*>)?\s*\(", head)
    else:
        called = re.search(r"(\w+)\s*(?:\[[^\]]*\]\s*)*(?:=|;|$)", head)
    return called[1] if called else head


def units(source: str) -> Iterator[tuple[str, str]]:
    """Every top-level unit of `source` as its name and normalized text."""
    text = strip_comments(source)
    at = 0
    while True:
        while at < len(text) and text[at].isspace():
            at += 1
        if at == len(text):
            return
        end = directive_end(text, at) if text[at] == "#" else unit_end(text, at)
        unit = normalize(text[at:end])
        yield name_of(unit), unit
        at = end


def inventory(sources: dict[str, str]) -> Inventory:
    found: Inventory = {}
    for path, source in sources.items():
        try:
            for name, unit in units(source):
                digest = hashlib.sha256(unit.encode()).hexdigest()
                found.setdefault(f"{path}::{name}", []).append(digest)
        except Malformed as error:
            raise Malformed(f"{path}: {error}") from error
    return {key: sorted(found[key]) for key in sorted(found)}


# ---- comparing -----------------------------------------------------------------


@dataclass
class Difference:
    modified: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)


def compare(baseline: Inventory, current: Inventory) -> Difference:
    difference = Difference(removed=[key for key in baseline if key not in current])
    for key, digests in current.items():
        if key not in baseline:
            difference.added.append(key)
        elif Counter(digests) - Counter(baseline[key]):
            difference.modified.append(key)
    return difference


def load_baseline(text: str) -> Inventory:
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise Malformed(f"not JSON: {error}") from error
    found = document.get("units") if isinstance(document, dict) and document.get("schema") == SCHEMA else None
    if not isinstance(found, dict) or not all(isinstance(digests, list) for digests in found.values()):
        raise Malformed(f"not a schema {SCHEMA} baseline; move it away and run this script with --write-baseline")
    return found


def by_name(paths: Iterable[Path]) -> dict[str, Path]:
    """Each path under its file name, which must be its alone."""
    found: dict[str, Path] = {}
    for path in paths:
        other = found.setdefault(path.name, path)
        if other != path:
            raise Malformed(f"two files are named {path.name}: {other} and {path}")
    return found


def tree() -> dict[str, str]:
    paths = by_name(sorted((ROOT / "inference/src").rglob("*.metal")))
    return {name: path.read_text(encoding="utf-8") for name, path in paths.items()}


def write_baseline() -> int:
    current = inventory(tree())
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with BASELINE.open("x", encoding="utf-8") as file:
            json.dump({"schema": SCHEMA, "units": current}, file, indent=1)
            file.write("\n")
    except FileExistsError:
        print(f"kernel-hashes-check: {BASELINE} exists; move it away first", file=sys.stderr)
        return 1
    print(f"kernel-hashes-check: wrote {len(current)} units to {BASELINE}")
    return 0


def check() -> int:
    if not BASELINE.exists():
        print(f"kernel-hashes-check: skipped, no baseline at {BASELINE}")
        return 0
    try:
        baseline = load_baseline(BASELINE.read_text(encoding="utf-8"))
    except Malformed as error:
        raise Malformed(f"{BASELINE}: {error}") from error
    current = inventory(tree())
    difference = compare(baseline, current)
    for label, keys in (("modified", difference.modified), ("added", difference.added)):
        for key in keys:
            print(f"{label}: {key}")
    count = len(difference.modified) + len(difference.added)
    if count:
        print(f"kernel-hashes-check: {count} Metal unit(s) modified or added", file=sys.stderr)
        return 1
    print(f"kernel-hashes-check: {len(current)} units unchanged, {len(difference.removed)} removed")
    return 0


# ---- self-test -------------------------------------------------------------------

SAMPLE = """\
// A comment with "a quote and an { open brace.
struct Params { uint width; uint rows[4]; };
constant float scales[2] = { 1, 2 };
#define NU_KERNEL(NAME) \\
kernel void nu_##NAME(uint i [[thread_position_in_grid]]) { \\
}
NU_KERNEL(one)
NU_KERNEL(two)
template <typename T, uint N = 4>
inline T helper(thread const T * x, constant Params & p [[buffer(0)]]) {
#if N == 4
    return x[0]; // the first
#else
    return x[1];
#endif
}
inline float helper(float x) { return x; }
template [[host_name("nu_fast")]] kernel void nu_t<float, 4>(device float *);
kernel void nu_last(device float * out [[buffer(0)]]) { out[0] = 1; }
"""


def self_test() -> None:
    def expect(what: str, got: object, want: object) -> None:
        if got != want:
            raise SystemExit(f"self-test failed: {what}\n got  {got}\n want {want}")

    def against(source: str) -> tuple[list[str], list[str], list[str]]:
        d = compare(base, inventory({"k.metal": source}))
        return d.modified, d.added, d.removed

    names = [name for name, _ in units(SAMPLE)]
    want = ["Params", "scales", "#define NU_KERNEL", "NU_KERNEL(one)", "NU_KERNEL(two)"]
    expect("names", names, [*want, "helper", "helper", "nu_fast", "nu_last"])

    base = inventory({"k.metal": SAMPLE})
    expect("unchanged", against(SAMPLE), ([], [], []))
    commented = SAMPLE.replace("// the first", "/* reworded */").replace("    return", "  return")
    expect("comments and indentation", against(commented), ([], [], []))

    last = "kernel void nu_last(device float * out [[buffer(0)]]) { out[0] = 1; }\n"
    expect("removed function", against(SAMPLE.replace(last, "")), ([], [], ["k.metal::nu_last"]))
    expect("removed macro call", against(SAMPLE.replace("NU_KERNEL(two)\n", "")), ([], [], ["k.metal::NU_KERNEL(two)"]))
    overload = "inline float helper(float x) { return x; }\n"
    expect("removed overload", against(SAMPLE.replace(overload, "")), ([], [], []))
    expect("removed file", compare(base, {}).removed, list(base))

    expect("modified body", against(SAMPLE.replace("out[0] = 1", "out[0] = 2")), (["k.metal::nu_last"], [], []))
    expect("modified overload", against(SAMPLE.replace("return x; }", "return -x; }")), (["k.metal::helper"], [], []))
    expect("modified constant", against(SAMPLE.replace("{ 1, 2 }", "{ 1, 3 }")), (["k.metal::scales"], [], []))
    expect("added function", against(SAMPLE + "kernel void nu_new() {}\n"), ([], ["k.metal::nu_new"], []))
    expect("added file", compare(base, {**base, "n.metal::f": ["0"]}).added, ["n.metal::f"])

    old, new = Path("backends/metal/k.metal"), Path("gpu/metal/k.metal")
    expect("moved file", list(by_name([old])), list(by_name([new])))
    try:
        by_name([old, new])
    except Malformed:
        pass
    else:
        raise SystemExit("self-test failed: accepted two files of one name")

    expect("baseline round trip", load_baseline(json.dumps({"schema": SCHEMA, "units": base})), base)
    for text in ("{", "[]", '{"schema": 0, "units": {}}', '{"k.metal": "00"}'):
        try:
            load_baseline(text)
        except Malformed:
            continue
        raise SystemExit(f"self-test failed: accepted the baseline {text}")
    for source in ("kernel void f() {", "}", "constant int x = 1"):
        try:
            list(units(source))
        except Malformed:
            continue
        raise SystemExit(f"self-test failed: split {source!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--self-test", action="store_true", help="test the splitter and the comparison")
    mode.add_argument("--write-baseline", action="store_true", help="record this tree's units as the baseline")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("kernel-hashes-check: self-test passed")
        return 0
    try:
        return write_baseline() if args.write_baseline else check()
    except Malformed as error:
        print(f"kernel-hashes-check: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
