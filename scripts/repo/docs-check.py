#!/usr/bin/env python3
"""The documents hold: their links resolve, they keep their kind's rules, and they move cleanly.

Links: each relative Markdown link and its `#anchor` in the tracked `*.md`
files (test fixtures and `site/` aside), and each link into a tagged
revision of this repository. Anchors follow GitHub's rule (lowercase,
punctuation but `-` and `_` dropped, spaces to hyphens, `-1`, `-2` for
repeats) plus explicit `<a id>`/`<a name>`. No work-unit identifier
(`AREA-NN`) appears in a tracked Markdown file.

Documents (`README.md` and `docs/**/*.md`, docs/README.md § Two kinds of
document): the first line is `<!-- kind: reference -->` or `<!-- kind:
guide -->`; every document under `docs/` is listed in `docs/README.md`; each
owner in its § Who owns which fact carries its generated block; prose uses
no plan words; code spans name only `make` targets, `scripts/` paths,
`nuclis` commands and flags, gates, and workloads that exist; each keeps to
its line budget (generated blocks not counted).

Move (`--move old=new[,old=new…]`): `git mv` the files, then re-point every
Markdown link and root-relative `docs/….md` path; `old.md#a=new.md#b` moves
a section's anchor. Standard library only; reads tracked files, no network.
"""

import argparse
import fnmatch
import importlib.util
import json
import os
import posixpath
import re
import subprocess
import sys
import unittest
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
REPO = "tildaslashalef/nuclis"
LINK = re.compile(r"(!?\[(?:[^\]\[]|\[[^\]]*\])*\]\()([^)\s]+)((?:\s+\"[^\"]*\")?\))")
REF_DEF = re.compile(r"^( {0,3}\[[^\]]+\]:\s+)(\S+)", re.MULTILINE)
# A code span: a run of backticks, then text without that run or a blank line
# (spans may wrap lines), then the same run.
CODE_SPAN = re.compile(r"(`+)((?:(?!\n[ \t]*\n)(?!\1)[\s\S])*?)\1")
HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
HTML_ID = re.compile(r"<a\s+(?:id|name)=\"([^\"]+)\"")
ROOT_PATH = re.compile(r"(?<![\w./-])(docs/[\w./-]+\.md)(#[\w-]+)?")
# A link into a tagged revision of this repository, checked against that tag.
TAG_LINK = re.compile(rf"^https://github\.com/{REPO}/blob/(v[\w.-]+)/([\w./-]+?)(?:#([\w-]+))?$")
# A retired work-unit identifier, and the strings of that shape that are not one.
UNIT_ID = re.compile(r"\b[A-Z]{3,5}-[0-9]{2}\b")
NOT_UNIT_IDS = {"UTF-16", "UTF-32"}


# ---- links (covered by --self-test) -------------------------------------------


def slug(heading):
    """GitHub's anchor for a heading's text (inline Markdown reduced to its text)."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = text.replace("`", "").replace("*", "")
    text = re.sub(r"[^\w\- ]", "", text.lower())
    return text.replace(" ", "-")


def anchors(markdown):
    """Every anchor a Markdown document defines."""
    seen, out = {}, set()
    fence = None
    for line in markdown.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            fence = None if fence == marker else (fence or marker)
            continue
        if fence:
            continue
        out.update(HTML_ID.findall(line))
        m = HEADING.match(line)
        if m:
            base = slug(m[2])
            n = seen.get(base, 0)
            seen[base] = n + 1
            out.add(base if n == 0 else f"{base}-{n}")
    return out


def mask_fences(markdown):
    """`markdown` with fenced blocks blanked (code spans kept), offsets kept."""
    out, fence = [], None
    for line in markdown.splitlines(keepends=True):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[:3]
            fence = None if fence == marker else (fence or marker)
            out.append(re.sub(r"[^\n]", " ", line))
        else:
            out.append(re.sub(r"[^\n]", " ", line) if fence else line)
    return "".join(out)


def mask_code(markdown):
    """`markdown` with fenced blocks and code spans blanked, offsets kept."""
    return CODE_SPAN.sub(lambda m: re.sub(r"[^\n]", "x", m[0]), mask_fences(markdown))


def links(markdown):
    """(start, end, target, text span or None) of each link outside code, in document order.

    Link text may wrap onto following lines, as Markdown allows.
    """
    masked = mask_code(markdown)
    out = []
    for m in LINK.finditer(masked):
        if "\n\n" in m[1]:
            continue
        lead = 2 if m[1].startswith("!") else 1
        out.append((m.start(2), m.end(2), markdown[m.start(2) : m.end(2)], (m.start(1) + lead, m.end(1) - 2)))
    for m in REF_DEF.finditer(masked):
        out.append((m.start(2), m.end(2), markdown[m.start(2) : m.end(2)], None))
    return sorted(out)


def unit_ids(text):
    """(line, identifier) for each work-unit identifier in a text."""
    return [(text.count("\n", 0, m.start()) + 1, m[0]) for m in UNIT_ID.finditer(text) if m[0] not in NOT_UNIT_IDS]


def is_external(target):
    return re.match(r"^[a-z][a-z0-9+.-]*:", target) is not None


def split_target(target):
    path, _, anchor = target.partition("#")
    return path, anchor


def resolve(source, target):
    """The repository path a relative link in `source` points at (`source` itself for `#x`)."""
    path, _ = split_target(target)
    if not path:
        return source
    if path.startswith("/"):
        return posixpath.normpath(path.lstrip("/"))
    return posixpath.normpath(posixpath.join(posixpath.dirname(source), path))


def relative(source, target_path):
    """The link from `source` to `target_path`, both repository paths."""
    return posixpath.relpath(target_path, posixpath.dirname(source) or ".")


def display(path):
    """How link text names a document: its path under docs/, a folder for its README."""
    rel = path.removeprefix("docs/")
    return posixpath.dirname(rel) if posixpath.basename(rel) == "README.md" else rel


def rename_text(label, old, new, written=None):
    """Link text naming `old` (by root path, docs path, file name, or the link's own
    relative path `written` -> its rewritten form) renamed to `new`."""
    forms = [
        *([written] if written else []),
        (old, "docs/" + display(new)),
        (old.removeprefix("docs/"), display(new)),
        (posixpath.basename(old), posixpath.basename(display(new)) or display(new)),
    ]
    forms = sorted({f for f in forms if f[0] != f[1]}, key=lambda f: -len(f[0]))
    if not forms:
        return label
    pattern = re.compile(r"(?<![\w./-])(" + "|".join(re.escape(o) for o, _ in forms) + r")(?![\w/-])")
    lookup = dict(forms)
    return pattern.sub(lambda m: lookup[m[1]], label)


def rewrite_markdown(text, old_source, new_source, moves, anchor_moves):
    """`text` with each relative link re-pointed after `moves` ({old: new} paths).

    Links are read from `old_source`'s directory and written from `new_source`'s;
    link text that names a moved document is renamed with it.
    """
    parts, last = [], 0
    for start, end, target, span in links(text):
        if is_external(target):
            continue
        path, anchor = split_target(target)
        old_target = resolve(old_source, target)
        new_target = moves.get(old_target, old_target)
        key = (old_target, anchor)
        if anchor and key in anchor_moves:
            new_target, anchor = anchor_moves[key]
        if not path:
            same = new_target == new_source or new_target == old_source
            new = f"#{anchor}" if same else relative(new_source, new_target) + (f"#{anchor}" if anchor else "")
        else:
            trailing = "/" if path.endswith("/") and not new_target.endswith("/") else ""
            new = relative(new_source, new_target) + trailing + (f"#{anchor}" if anchor else "")
        if new != target and (new_target != old_target or new_source != old_source or key in anchor_moves):
            if span and new_target != old_target:
                label = text[span[0] : span[1]]
                parts.append(text[last : span[0]])
                parts.append(rename_text(label, old_target, new_target, (path, split_target(new)[0])))
                last = span[1]
            parts.append(text[last:start])
            parts.append(new)
            last = end
    parts.append(text[last:])
    return "".join(parts)


def rewrite_paths(text, moves, anchor_moves):
    """Root-relative `docs/….md[#a]` paths re-pointed."""

    def swap(m):
        path, anchor = m[1], (m[2] or "").lstrip("#")
        if anchor and (path, anchor) in anchor_moves:
            path, anchor = anchor_moves[(path, anchor)]
        else:
            path = moves.get(path, path)
        return path + (f"#{anchor}" if anchor else "")

    return ROOT_PATH.sub(swap, text)


def parse_moves(spec):
    """`old=new,…` -> ({old: new} file moves, {(old, anchor): (new, anchor)})."""
    moves, anchor_moves = {}, {}
    for item in filter(None, (s.strip() for s in spec.split(","))):
        old, _, new = item.partition("=")
        if not new:
            raise ValueError(f"--move {item!r}: expected old=new")
        if "#" in old:
            op, oa = split_target(old)
            np, na = split_target(new)
            anchor_moves[(op, oa)] = (np, na or oa)
        else:
            moves[old] = new
    return moves, anchor_moves


# ---- the repository ------------------------------------------------------------


def tracked():
    """Tracked files and new ones git does not ignore."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [p for p in out.splitlines() if (ROOT / p).is_file()]


def is_markdown(path):
    """A Markdown document: not the website, not a test fixture."""
    return path.endswith(".md") and not path.startswith(("site/", "fixtures/")) and "/fixtures/" not in path


def at_tag(tag, path):
    """The text of `path` at `tag`, or None when the tag or the path is absent."""
    out = subprocess.run(["git", "show", f"{tag}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return out.stdout if out.returncode == 0 else None


def check(files):
    """Every broken link and unit identifier in the Markdown `files`."""
    problems = []
    cache = {}
    tagged = {}

    def judge_tagged(where, tag, path, anchor):
        if (tag, path) not in tagged:
            text = at_tag(tag, path)
            tagged[(tag, path)] = None if text is None else anchors(text)
        found = tagged[(tag, path)]
        if found is None:
            known = subprocess.run(
                ["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=ROOT, capture_output=True
            )
            if known.returncode:
                return f"{where}: tag {tag} is not in this clone (git fetch --tags)"
            return f"{where}: {path} does not exist at {tag}"
        if anchor and anchor not in found:
            return f"{where}: {path} at {tag} has no #{anchor}"
        return None

    def judge(where, path, anchor):
        target = ROOT / path
        if not target.exists():
            return f"{where}: {path} does not exist"
        if anchor and path.endswith(".md") and target.is_file():
            if path not in cache:
                cache[path] = anchors(target.read_text())
            if anchor not in cache[path]:
                return f"{where}: {path} has no #{anchor}"
        return None

    for path in filter(is_markdown, files):
        text = (ROOT / path).read_text()
        for line, found in unit_ids(text):
            problems.append(f"{path}:{line}: {found} is a unit identifier; name the work by what it does")
        for start, _, target, _ in links(text):
            where = f"{path}:{text.count(chr(10), 0, start) + 1}"
            tagged_link = TAG_LINK.match(target)
            if tagged_link:
                problem = judge_tagged(where, *tagged_link.groups())
            elif is_external(target):
                continue
            else:
                problem = judge(where, resolve(path, target), split_target(target)[1])
            if problem:
                problems.append(problem)
    return problems


def move(spec):
    moves, anchor_moves = parse_moves(spec)
    files = tracked()
    moved_now = {}
    for old, new in moves.items():
        if old in files:
            os.makedirs(ROOT / posixpath.dirname(new), exist_ok=True)
            subprocess.run(["git", "mv", old, new], cwd=ROOT, check=True)
            moved_now[new] = old
        elif new not in files:
            raise SystemExit(f"docs-check: {old} is not a tracked file")
    # A resumed move: a file moved by an earlier run is already rewritten from
    # its new place, so only this run's moves are read from their old one.
    changed = 0
    for new_path in filter(is_markdown, tracked()):
        old_path = moved_now.get(new_path, new_path)
        file = ROOT / new_path
        text = file.read_text()
        out = rewrite_paths(rewrite_markdown(text, old_path, new_path, moves, anchor_moves), moves, anchor_moves)
        if out != text:
            file.write_text(out)
            changed += 1
    print(f"docs-check: moved {len(moves)} file(s), {len(anchor_moves)} anchor(s); rewrote {changed} file(s)")


# ---- the documents' rules ------------------------------------------------------

KINDS = {"reference": 300, "guide": 450}
# Single-page exceptions: README stays compact; the HTTP/WebSocket API guide
# keeps every route searchable on one page instead of splitting by modality.
BUDGET_OVERRIDES = {"README.md": 180, "docs/guide/api.md": 1200}
KIND_LINE = re.compile(r"^<!-- kind: (\w+) -->\n")
PLAN_WORDS = re.compile(r"\b(will|not yet|planned|future|TODO|for now|phase \d+|step \d+)\b", re.IGNORECASE)
OK_MARK = re.compile(r"<!-- ok: [^>]+ -->")
GEN_BLOCK = re.compile(r"(?<!`)<!-- gen:[\w:.-]+ -->.*?<!-- /gen -->", re.DOTALL)
QUOTE = re.compile(r"\"[^\"\n]*\"|“[^”\n]*”")
SPAN = re.compile(r"(`+)(.+?)\1", re.DOTALL)
GLOBAL_FLAGS = {"--help", "-h", "--version", "--json"}
# verify/manifest.zig `Template`: the second word of every gate name.
TEMPLATES = {"trace", "generation", "speculative", "media", "perplexity", "depth", "stages", "exact"}


def governed(path):
    return path == "README.md" or (path.startswith("docs/") and path.endswith(".md"))


def blank_generated(text):
    """`text` with every generated block blanked, offsets kept."""
    return GEN_BLOCK.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), text)


def budget_lines(text):
    """Lines that count against a budget: a generated block's body does not."""
    return GEN_BLOCK.sub(lambda m: m[0].split("-->", 1)[0] + "--><!-- /gen -->", text).count("\n")


def plan_words(text):
    """(line, word) for each plan word in prose: code, quotes, generated blocks, blockquotes, and `ok:` lines excluded."""
    found = []
    for n, line in enumerate(mask_code(blank_generated(text)).splitlines(), 1):
        if OK_MARK.search(line) or line.lstrip().startswith(">"):
            continue
        line = re.sub(r"<!--.*?-->", "", QUOTE.sub("", line))
        found += [(n, m[1]) for m in PLAN_WORDS.finditer(line)]
    return found


def make_targets(makefile):
    return {m[1] for m in re.finditer(r"^([a-zA-Z0-9_.-]+):(?!=)", makefile, re.MULTILINE)}


def expand(pattern):
    """A name pattern's alternatives: `{a,b}` braces expanded; `*` kept for fnmatch."""
    m = re.search(r"\{([^{}]*)\}", pattern)
    if not m:
        return [pattern]
    return [x for alt in m[1].split(",") for x in expand(pattern[: m.start()] + alt + pattern[m.end() :])]


def matches_any(pattern, names):
    return all(any(fnmatch.fnmatchcase(n, alt) for n in names) for alt in expand(pattern))


class Names:
    """What a document may name: from the Makefile, the tree, the facts, the index, and the manifests.

    `verify` is the parsed `verify.zon` manifests and `workloads` the parsed
    `bench/workloads.zon` (docs-gen.py's `load_verify_gates` and `load_workloads`)."""

    def __init__(self, makefile, files, facts, verify, workloads, catalog):
        self.targets = make_targets(makefile)
        self.files = set(files)
        self.dirs = {"/".join(f.split("/")[:i]) for f in files for i in range(1, f.count("/") + 1)}
        self.cli = facts.get("cli", {})
        self.gates = [g["name"] for m in verify for g in m["gates"]]
        self.families = {m["family"] for m in verify}
        self.workloads = [w["name"] for w in workloads]
        self.artifacts = {a["name"] for a in catalog.get("artifacts", [])}

    def path_exists(self, path):
        path = path.rstrip("/").rstrip(".,;:")
        if any(c in path for c in "*?{<"):
            return any(fnmatch.fnmatchcase(f, alt) for f in self.files for alt in expand(path.split("<")[0] + "*"))
        return path in self.files or path in self.dirs

    def is_gate_shaped(self, word):
        """`<family>-<template>-…`: a word only a gate name has."""
        parts = word.split("-")
        return len(parts) > 1 and parts[0] in self.families and parts[1] in TEMPLATES

    def problems(self, span):
        """What in one code span names something that does not exist."""
        out = []
        words = span.split()
        if not words:
            return out
        if words[0] == "make" and len(words) > 1 and re.fullmatch(r"[\w.-]+", words[1]):
            target = words[1]
            if target not in self.targets:
                out.append(f"make target `{target}`")
            rest = " ".join(words[2:])
            m = re.search(r"\bNAME=['\"]?([^'\"\s]+)", rest)
            if m and target == "verify" and "<" not in m[1] and not matches_any(m[1], self.gates):
                out.append(f"gate `{m[1]}`")
            m = re.search(r"\bARGS=['\"]?run\s+([^'\"\s]+)", rest)
            if m and target == "bench" and "<" not in m[1] and not matches_any(m[1], self.workloads):
                out.append(f"workload `{m[1]}`")
        for w in words:
            if w.startswith("scripts/") and not self.path_exists(w):
                out.append(f"path `{w}`")
        binary = next((i for i, w in enumerate(words) if w in ("nuclis", "./zig-out/bin/nuclis")), None)
        if binary is not None and binary + 1 < len(words):
            cmd = words[binary + 1]
            if re.fullmatch(r"[a-z]+", cmd):
                if cmd not in self.cli:
                    out.append(f"command `nuclis {cmd}`")
                else:
                    known = set(self.cli[cmd]["flags"]) | GLOBAL_FLAGS
                    for w in words[binary + 2 :]:
                        flag = w.split("=")[0]
                        if re.fullmatch(r"--[a-z][\w-]*", flag) and flag not in known:
                            out.append(f"flag `{flag}` of `nuclis {cmd}`")
        if (
            len(words) == 1
            and re.fullmatch(r"[a-z0-9_]+(-[a-z0-9_.*{},]+)+", span)
            and self.is_gate_shaped(span)
            and span not in self.artifacts
            and not matches_any(span, self.gates)
        ):
            out.append(f"gate `{span}`")
        return out


def named_problems(text, names):
    """(line, what) for each code span in prose that names something missing."""
    body = mask_fences(blank_generated(text))
    out = []
    for m in SPAN.finditer(body):
        end = body.find("\n", m.end())
        if OK_MARK.search(body[m.end() : end if end >= 0 else len(body)]):
            continue
        line = body.count("\n", 0, m.start()) + 1
        out += [(line, what) for what in names.problems(m[2].replace("\n", " "))]
    return out


def owner_problems(index, read):
    """Each row of docs/README.md § Who owns which fact names a block its owner must carry."""
    head = "## Who owns which fact"
    section = index.split(head, 1)[1].split("\n## ", 1)[0] if head in index else ""
    out = []
    for m in re.finditer(r"^\| ([^|]+) \| \[[^\]]*\]\(([^)#]+)[^)]*\) \(`([\w:-]+)`\) \|$", section, re.MULTILINE):
        fact, target, block = m[1].strip(), resolve("docs/README.md", m[2]), m[3]
        text = read(target)
        if text is None:
            out.append(f"docs/README.md: {target}, the owner of {fact.lower()}, does not exist")
        elif f"<!-- gen:{block} -->" not in text:
            out.append(f"docs/README.md: {target} owns {fact.lower()} but carries no `{block}` block")
    return out


def document_problems(path, text, names, listed):
    """Every rule of docs/README.md § Two kinds of document that one document breaks."""
    out = []
    if path.startswith("docs/") and path != "docs/README.md" and path not in listed:
        out.append(f"{path}: not listed in docs/README.md")
    m = KIND_LINE.match(text)
    if m is None or m[1] not in KINDS:
        out.append(f"{path}:1: the first line is not `<!-- kind: reference -->` or `<!-- kind: guide -->`")
        return out
    kind = m[1]
    out += [
        f"{path}:{n}: plan word `{w}` (state what is true, or mark `<!-- ok: why -->`)" for n, w in plan_words(text)
    ]
    out += [f"{path}:{n}: no such {what}" for n, what in named_problems(text, names)]
    limit = BUDGET_OVERRIDES.get(path, KINDS[kind])
    used = budget_lines(text)
    if used > limit:
        label = "README" if path == "README.md" else kind
        out.append(f"{path}: {used} lines, over the {label} budget of {limit} (two subjects?)")
    return out


def docs_gen() -> ModuleType:
    """scripts/repo/docs-gen.py, whose ZON reader loads the manifests."""
    spec = importlib.util.spec_from_file_location("docs_gen", Path(__file__).with_name("docs-gen.py"))
    if spec is None or spec.loader is None:
        raise SystemExit("docs-check: cannot load scripts/repo/docs-gen.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_json(path):
    try:
        return json.loads((ROOT / path).read_text())
    except (OSError, ValueError):
        return {}


def rules(files):
    """Every document rule the governed files break."""
    gen = docs_gen()
    names = Names(
        (ROOT / "Makefile").read_text(),
        files,
        load_json("docs/facts.json"),
        gen.load_verify_gates(ROOT),
        gen.load_workloads(ROOT),
        load_json("app/catalog.json"),
    )
    index_path = ROOT / "docs/README.md"
    index = index_path.read_text() if index_path.is_file() else ""
    listed = {resolve("docs/README.md", t) for _, _, t, _ in links(index)}

    def read(path):
        return (ROOT / path).read_text() if (ROOT / path).is_file() else None

    out = owner_problems(index, read)
    for path in filter(governed, files):
        out += document_problems(path, (ROOT / path).read_text(), names, listed)
    return out


def run():
    files = tracked()
    problems = check(files) + rules(files)
    for p in problems:
        print(f"docs-check: {p}", file=sys.stderr)
    if problems:
        print(f"docs-check: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    print("docs-check: ok")
    return 0


# ---- self-test ---------------------------------------------------------------


class SelfTest(unittest.TestCase):
    def test_slug(self):
        self.assertEqual(slug("The benchmarks on macOS 27 (2026-10-04)"), "the-benchmarks-on-macos-27-2026-10-04")
        self.assertEqual(slug("Gates — The tiers"), "gates--the-tiers")
        self.assertEqual(slug("The `--replay` option"), "the---replay-option")
        self.assertEqual(slug("See [bench](bench.md) here"), "see-bench-here")

    def test_anchors_repeat_and_skip_code(self):
        doc = '# A\n## A\n```\n# B\n```\n<a id="x"></a>\n'
        self.assertEqual(anchors(doc), {"a", "a-1", "x"})

    def test_code_spans_wrap_lines(self):
        doc = "see `git show\nv0.6.0:x` (`| [ID](#anchor) |`) and [real](y.md)\n"
        self.assertEqual([t for _, _, t, _ in links(doc)], ["y.md"])

    def test_links_skip_code(self):
        doc = "[a](x.md) `[b](y.md)` [`c`](z.md#q)\n```\n[d](w.md)\n```\n[r]: ref.md\n"
        self.assertEqual([t for _, _, t, _ in links(doc)], ["x.md", "z.md#q", "ref.md"])

    def test_is_markdown(self):
        self.assertTrue(is_markdown("docs/guide/verification.md"))
        self.assertTrue(is_markdown("THIRD_PARTY_NOTICES.md"))
        self.assertFalse(is_markdown("site/index.md"))
        self.assertFalse(is_markdown("fixtures/gemma4/README.md"))
        self.assertFalse(is_markdown("inference/src/models/fixtures/x/README.md"))
        self.assertFalse(is_markdown("docs/facts.json"))

    def test_resolve_and_relative(self):
        self.assertEqual(resolve("docs/guide/a.md", "../spec.md#x"), "docs/spec.md")
        self.assertEqual(resolve("docs/a.md", "#x"), "docs/a.md")
        self.assertEqual(relative("docs/models/gemma4.md", "docs/engine/gguf.md"), "../engine/gguf.md")

    def test_rewrite_target_moved(self):
        moves = {"docs/guide/gates.md": "docs/guide/verification.md"}
        out = rewrite_markdown("see [g](guide/gates.md#tiers)", "docs/spec.md", "docs/spec.md", moves, {})
        self.assertEqual(out, "see [g](guide/verification.md#tiers)")

    def test_rewrite_source_moved(self):
        moves = {"docs/reference/gemma4.md": "docs/models/gemma4.md"}
        text = "[s](../spec.md) [g](gguf.md#a) [self](#x)"
        out = rewrite_markdown(text, "docs/reference/gemma4.md", "docs/models/gemma4.md", moves, {})
        self.assertEqual(out, "[s](../spec.md) [g](../reference/gguf.md#a) [self](#x)")

    def test_link_text_follows_the_move(self):
        moves = {
            "docs/reference/bench.md": "docs/benchmarks/README.md",
            "docs/reference/clef.md": "docs/models/clef-flash.md",
        }
        text = "[bench.md § Runs](reference/bench.md#runs) [reference/clef.md](reference/clef.md) [the clef](reference/clef.md)"
        out = rewrite_markdown(text, "docs/spec.md", "docs/spec.md", moves, {})
        self.assertEqual(
            out,
            "[benchmarks § Runs](benchmarks/README.md#runs) [models/clef-flash.md](models/clef-flash.md) [the clef](models/clef-flash.md)",
        )

    def test_rewrite_anchor_moved(self):
        am = {("docs/development.md", "config"): ("docs/guide/configuration.md", "config")}
        out = rewrite_markdown("[c](development.md#config) [d](development.md#gates)", "docs/a.md", "docs/a.md", {}, am)
        self.assertEqual(out, "[c](guide/configuration.md#config) [d](development.md#gates)")

    def test_rewrite_paths(self):
        moves = {"docs/development.md": "docs/guide/development.md"}
        am = {("docs/spec.md", "old"): ("docs/architecture.md", "new")}
        out = rewrite_paths("see `docs/development.md#gates` and docs/spec.md#old", moves, am)
        self.assertEqual(out, "see `docs/guide/development.md#gates` and docs/architecture.md#new")

    def test_tag_link(self):
        m = TAG_LINK.match("https://github.com/tildaslashalef/nuclis/blob/v0.6.0/docs/worklog.md#kern--x")
        assert m is not None
        self.assertEqual(m.groups(), ("v0.6.0", "docs/worklog.md", "kern--x"))
        self.assertIsNone(TAG_LINK.match("https://github.com/tildaslashalef/nuclis/blob/main/docs/x.md"))

    def test_unit_ids(self):
        text = "UTF-16 and IQ4_XS and SHA-256\nsee [KERN-03](x.md), ENGN-21\n"
        self.assertEqual(unit_ids(text), [(2, "KERN-03"), (2, "ENGN-21")])

    def test_plan_words(self):
        text = 'It will run.\n`will` in code\n> will quoted\nthe "will" word\nfuture rows <!-- ok: cache rows -->\nstep 3 here\n'
        self.assertEqual(plan_words(text), [(1, "will"), (6, "step 3")])
        self.assertEqual(plan_words("<!-- gen:x -->\nwill\n<!-- /gen -->\n"), [])

    def test_budget_skips_generated(self):
        self.assertEqual(budget_lines("a\n<!-- gen:x -->\n1\n2\n3\n<!-- /gen -->\nb\n"), 3)

    NAMES = (
        "check:\n\tx\nverify:\n\ty\nbench:\nOPT := 1\nBASE ?= HEAD\n",
        ["scripts/repo/docs-check.py"],
        {"cli": {"generate": {"usage": [], "flags": ["--prompt"]}}},
        [
            {"family": "qwen4", "gates": [{"name": "qwen4-trace-metal-f32"}, {"name": "qwen4-exact-vocabulary"}]},
            {"family": "server", "gates": [{"name": "server-exact-metal-api-check"}]},
        ],
        [{"name": "qwen4/speed"}, {"name": "agent/eval"}],
        {"artifacts": [{"name": "qwen4-35b-a3b"}]},
    )

    def test_names(self):
        names = Names(*self.NAMES)
        self.assertEqual(names.problems("make check"), [])
        self.assertEqual(names.problems("make nope"), ["make target `nope`"])
        self.assertEqual(names.problems("make OPT"), ["make target `OPT`"])
        self.assertEqual(names.problems("make BASE"), ["make target `BASE`"])
        self.assertEqual(names.problems("make verify NAME='qwen4-*'"), [])
        self.assertEqual(names.problems("make verify NAME=qwen4-trace-metal-f32"), [])
        self.assertEqual(names.problems("make verify NAME=qwen4-trace-f32"), ["gate `qwen4-trace-f32`"])
        self.assertEqual(names.problems("make verify NAME=<family>-trace-*"), [])
        self.assertEqual(names.problems("make bench ARGS='run agent/eval'"), [])
        self.assertEqual(names.problems("make bench ARGS='run qwen4/nope'"), ["workload `qwen4/nope`"])
        self.assertEqual(names.problems("make bench ARGS='list'"), [])
        self.assertEqual(names.problems("scripts/repo/gone.py --x"), ["path `scripts/repo/gone.py`"])
        self.assertEqual(names.problems("scripts/repo/"), [])
        self.assertEqual(names.problems("nuclis generate --prompt x --json"), [])
        self.assertEqual(names.problems("nuclis generate --nope"), ["flag `--nope` of `nuclis generate`"])
        self.assertEqual(names.problems("nuclis chat"), ["command `nuclis chat`"])

    def test_gate_shaped_spans(self):
        names = Names(*self.NAMES)
        self.assertEqual(names.problems("qwen4-trace-metal-f32"), [])
        self.assertEqual(names.problems("qwen4-trace-*"), [])
        self.assertEqual(names.problems("qwen4-trace-f32"), ["gate `qwen4-trace-f32`"])
        self.assertEqual(names.problems("qwen4-trace-{f32,f16}"), ["gate `qwen4-trace-{f32,f16}`"])
        self.assertEqual(names.problems("server-exact-api"), ["gate `server-exact-api`"])
        # Model, file, and family names that share a family's prefix are not gates.
        for word in ("qwen4-35b-a3b", "qwen4-nope", "qwen3-tts", "gemma4-e4b", "qwen4-mtp.gguf"):
            self.assertEqual(names.problems(word), [], word)

    def test_named_problems_skip_fences_blocks_and_ok(self):
        names = Names(*self.NAMES)
        text = (
            "`make nope`\n```\nmake nope\n```\n<!-- gen:x -->\n`make nope`\n<!-- /gen -->\n`make nope` <!-- ok: x -->\n"
        )
        self.assertEqual(named_problems(text, names), [(1, "make target `nope`")])

    def test_owner(self):
        index = "## Who owns which fact\n\n| Fact | Owner |\n| --- | --- |\n| Encodings | [q](engine/q.md) (`encodings`) |\n"
        texts = {"docs/engine/q.md": "no block"}
        self.assertEqual(len(owner_problems(index, texts.get)), 1)
        texts["docs/engine/q.md"] = "<!-- gen:encodings -->\n<!-- /gen -->"
        self.assertEqual(owner_problems(index, texts.get), [])
        self.assertIn("does not exist", owner_problems(index, {}.get)[0])

    def test_document_rules(self):
        names = Names(*self.NAMES)
        listed = {"docs/guide/a.md"}
        ok = "<!-- kind: guide -->\n# A\n\nRun `make check`.\n"
        self.assertEqual(document_problems("docs/guide/a.md", ok, names, listed), [])
        self.assertEqual(
            document_problems("docs/guide/b.md", ok, names, listed), ["docs/guide/b.md: not listed in docs/README.md"]
        )
        for kind in ("card", "record", ""):
            found = document_problems("docs/guide/a.md", f"<!-- kind: {kind} -->\n# A\n", names, listed)
            self.assertEqual(len(found), 1, kind)
            self.assertIn(":1: the first line", found[0])
        found = document_problems("docs/guide/a.md", ok + "It will run `make nope`.\n", names, listed)
        self.assertEqual(len(found), 2)
        self.assertIn("docs/guide/a.md:5: plan word `will`", found[0])
        self.assertEqual(found[1], "docs/guide/a.md:5: no such make target `nope`")
        long = "<!-- kind: reference -->\n" + "x\n" * 300
        listed = {"docs/a.md"}
        self.assertIn("over the reference budget of 300", document_problems("docs/a.md", long, names, listed)[0])
        self.assertEqual(document_problems("docs/a.md", long[:-2], names, listed), [])
        readme = "<!-- kind: guide -->\n" + "x\n" * 180
        self.assertIn("over the README budget of 180", document_problems("README.md", readme, names, set())[0])

    def test_parse_moves(self):
        moves, am = parse_moves("a.md=b.md, c.md#x=d.md")
        self.assertEqual(moves, {"a.md": "b.md"})
        self.assertEqual(am, {("c.md", "x"): ("d.md", "x")})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--move", help="old=new[,old=new…] files, or old.md#a=new.md[#b] sections, then rewrite references")
    ap.add_argument("--self-test", action="store_true", help="run the unit tests of the pure functions")
    args = ap.parse_args()
    if args.self_test:
        sys.argv = sys.argv[:1]
        unittest.main(module=__name__, verbosity=1)
    if args.move:
        move(args.move)
    return run()


if __name__ == "__main__":
    sys.exit(main())
