#!/usr/bin/env python3
"""The documents' generated blocks: what the code and the manifests know, written once.

A block is the text between `<!-- gen:NAME -->` and `<!-- /gen -->` (or
`<!-- gen:NAME:ARG -->` for one command, kind, or family). Blocks render from
`docs/facts.json` and the committed manifests (`app/catalog.json`, and the
retired `gates.json` and `workloads.json` while present), so checking them
needs no build.
`docs/facts.json` is collected from the source tables (encodings, profiles,
limits, `NUCLIS_*` variables) and the built binary's help pages.

  docs-gen.py                     rewrite every block from the committed facts
  docs-gen.py --facts BIN         collect the facts with BIN first, then rewrite
  docs-gen.py --check             fail when a block differs from its rendering
  docs-gen.py --check-facts BIN   fail when docs/facts.json differs from BIN's

A block is never edited by hand: prose around it explains, the block states
(docs/README.md § Generated blocks). Standard library only.
"""

import argparse
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FACTS = "docs/facts.json"
BLOCK = re.compile(r"(?<!`)<!-- gen:([\w-]+)(?::([\w.-]+))? -->(.*?)<!-- /gen -->", re.DOTALL)

# Host constants a document states, by the file and declaration that own them.
LIMITS = [
    ("context ceiling (tokens)", "inference/build.zig", "default_max_context"),
    ("supported context (tokens)", "inference/src/core/runtime/session.zig", "supported_context"),
    ("output budget (tokens)", "app/config.zig", "max_output_tokens"),
    ("draft length", "inference/src/engine/speculative.zig", "max_draft_length"),
    ("prefill chunk (tokens)", "inference/src/engine/open.zig", "prefill_chunk"),
    ("config file (bytes)", "app/config.zig", "max_file_bytes"),
    ("agent steps per turn (`agent.max_steps`)", "app/config.zig", "default_max_steps"),
    ("agent steps per turn, most", "app/config.zig", "max_steps"),
    ("agent turns per session", "agent/loop.zig", "max_turns"),
    ("agent instructions file (bytes)", "agent/system_prompt.zig", "max_instructions_bytes"),
    ("read_file lines per call", "agent/tools/read_file.zig", "max_lines"),
    ("read_file default lines", "agent/tools/read_file.zig", "default_lines"),
    ("read_file bytes", "agent/tools/read_file.zig", "max_bytes"),
    ("grep matches shown", "agent/tools/grep.zig", "max_shown"),
    ("grep files scanned", "agent/tools/grep.zig", "max_files"),
    ("grep seconds", "agent/tools/grep.zig", "max_seconds"),
    ("edit_file edits per call", "agent/tools/edit_file.zig", "max_edits"),
    ("glob results", "agent/tools/glob.zig", "max_results"),
    ("image tokens per image", "inference/src/vision/root.zig", "max_image_tokens"),
    ("server output tokens", "server/chat/wire.zig", "max_output_tokens"),
    ("server audio clip (bytes)", "server/chat/wire.zig", "max_audio_bytes"),
    ("server web rounds", "server/chat/service.zig", "max_web_rounds"),
    ("server speech input (bytes)", "server/speech/wire.zig", "max_input_bytes"),
    ("server live transcriptions", "server/transcription/stream.zig", "max_sessions"),
    ("decision questions per call", "inference/src/kinds/decision.zig", "max_questions"),
    ("decision states per call", "inference/src/kinds/decision.zig", "max_states"),
]
ENV_SOURCES = ("cli", "term", "app", "agent", "server", "inference", "huggingface")
ENV = re.compile(r'"(NUCLIS_[A-Z_]+)"')
LAYOUT = re.compile(r'(\d+) => \.\{ \.name = "(\w+)", \.elements_per_block = (\d+), \.bytes_per_block = (\d+) \}')
TEMPLATE = re.compile(r'pub const template_sha256 = "([0-9a-f]{64})";')


# ---- facts --------------------------------------------------------------------


def constant(text, name):
    """The integer a `const NAME = <literal or product>;` declares, or None."""
    m = re.search(rf"\bconst {name}\s*(?::\s*\w+)?\s*=\s*([0-9_ *]+);", text)
    if not m:
        return None
    value = 1
    for factor in m[1].split("*"):
        value *= int(factor.strip().replace("_", ""))
    return value


def help_sections(page):
    """A help page's sections by title (`Usage:` → its indented lines); a
    one-line `Usage: nuclis x …` is that section with one line."""
    sections, title = {}, None
    for line in page.splitlines():
        if line.startswith("Usage: "):
            sections["Usage"] = ["  " + line[len("Usage: ") :]]
            title = None
        elif line and not line.startswith(" ") and line.endswith(":"):
            title = line[:-1]
            sections[title] = []
        elif title and line.startswith("  "):
            sections[title].append(line.rstrip())
        elif not line.strip():
            continue
        else:
            title = None
    return sections


def two_columns(lines):
    """(term, text) rows of a help section; a line indented to the text's
    column continues the row before it (a long-only flag is indented less)."""
    rows, column = [], None
    for line in lines:
        indent = len(line) - len(line.lstrip(" "))
        if rows and column is not None and indent >= column:
            rows[-1][1] += " " + line.strip()
            continue
        if rows and column is None and not rows[-1][1] and indent > 6:
            # The text of a name too wide for the column, on its own line.
            rows[-1][1] = line.strip()
            column = indent
            continue
        m = re.match(r"^( {2,})(\S.*?)\s{2,}(\S.*)$", line)
        if m:
            rows.append([m[2], m[3]])
            column = m.start(3)
        else:
            rows.append([line.strip(), ""])
            column = None
    return rows


def flags(lines):
    """Every `--flag` an Options section names."""
    found = []
    for term, _ in two_columns(lines):
        for flag in re.findall(r"(?<![\w-])(--[a-z][\w-]*|-[a-zA-Z])\b", term):
            if flag not in found:
                found.append(flag)
    return found


def run_help(binary, *args):
    out = subprocess.run([binary, *args], capture_output=True, text=True, env={**os.environ, "NO_COLOR": "1"})
    if out.returncode != 0:
        raise SystemExit(f"docs-gen: {binary} {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout


def collect(binary):
    """Every fact a block renders from: the source tables and BIN's help pages."""
    encoding = (ROOT / "inference/src/core/encoding.zig").read_text()
    encodings = [
        {"id": int(i), "name": n, "elements_per_block": int(e), "bytes_per_block": int(b)}
        for i, n, e, b in LAYOUT.findall(encoding)
    ]
    if not encodings:
        raise SystemExit("docs-gen: no layouts found in inference/src/core/encoding.zig `layout`")
    profiles = []
    profiles_dir = ROOT / "inference/src/text/profiles"
    root = (profiles_dir / "root.zig").read_text()
    # A profile's source is wherever the registry imports it from (a family's
    # folder, or beside the registry), so a move needs no change here.
    sources = dict(re.findall(r'^pub const (\w+) = @import\("([^"]+\.zig)"\);', root, re.MULTILINE))
    names = re.search(r"pub const Profile = enum \{([^}]*?)\n\n", root)
    for name in re.findall(r"^\s*(\w+),", names[1], re.MULTILINE) if names else []:
        m = TEMPLATE.search((profiles_dir / sources.get(name, f"{name}.zig")).read_text())
        profiles.append({"name": name, "template_sha256": m[1] if m else None})
    limits = []
    for label, path, name in LIMITS:
        value = constant((ROOT / path).read_text(), name)
        if value is None:
            raise SystemExit(f"docs-gen: {path} declares no integer `{name}`")
        limits.append({"limit": label, "value": value, "source": f"{path} `{name}`"})
    env = {}
    for top in ENV_SOURCES:
        for path in sorted((ROOT / top).rglob("*.zig")):
            rel = path.relative_to(ROOT).as_posix()
            if "/test" in rel or rel.endswith("-check.zig") or "fixtures" in rel:
                continue
            for var in ENV.findall(path.read_text(errors="replace")):
                env.setdefault(var, [])
                if rel not in env[var]:
                    env[var].append(rel)
    overview = help_sections(run_help(binary, "--help"))
    commands = two_columns(overview.get("Commands", []))
    cli = {}
    for topic in topics(commands):
        page = help_sections(run_help(binary, topic, "--help"))
        usage = [line.strip() for line in page.get("Usage", [])]
        named = flags(page.get("Flags", page.get("Options", [])))
        named += [f for f in re.findall(r"(?<![\w-])(--[a-z][\w-]*)", " ".join(usage)) if f not in named]
        cli[topic] = {"usage": usage, "flags": named}
    # `help` has no page of its own: it is the pages' alias.
    cli["help"] = {"usage": ["nuclis help [<command> [<action>]]"], "flags": []}
    config_page = help_sections(run_help(binary, "config", "--help"))
    with tempfile.TemporaryDirectory() as home:
        shown = subprocess.run(
            [binary, "config", "show", "--json"],
            env={**os.environ, "NUCLIS_HOME": home},
            capture_output=True,
            text=True,
            check=True,
        )
        config_init = json.dumps(json.loads(shown.stdout)["config"], indent=2) + "\n"
    return {
        "$comment": "Written by scripts/repo/docs-gen.py --facts; never by hand (docs/README.md § Generated blocks).",
        "commands": [{"command": c, "summary": s} for c, s in commands],
        "cli": cli,
        "config_keys": config_page.get("Keys", []),
        "config_init": config_init,
        "encodings": encodings,
        "profiles": profiles,
        "limits": limits,
        "env": [{"variable": k, "read_in": v} for k, v in sorted(env.items())],
    }


def topics(commands):
    """Command names with a page: the overview's terms (`help` is the pages' alias)."""
    out = []
    for term, _ in commands:
        out += [t.strip() for t in term.split(",") if t.strip() != "help"]
    return out


# ---- rendering ----------------------------------------------------------------


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in rows]
    return "\n".join(lines)


def size(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def link(source, target):
    """A Markdown link to a `docs/…#anchor` evidence path from the file `source`."""
    path, _, anchor = target.partition("#")
    rel = posixpath.relpath(path, posixpath.dirname(source))
    label = posixpath.basename(path) + (f" § {anchor}" if anchor else "")
    return f"[{label}]({rel}{'#' + anchor if anchor else ''})"


KIND_TITLES = {
    "generation": "Chat",
    "decision": "Decision",
    "embedding": "Embedding",
    "speech": "Speech",
    "transcription": "Transcription",
}
# What a plain pull fetches with the main file (catalog.pulledWith).
PULLED_WITH = ("main", "codec")


def models_by_kind(catalog):
    """One table per kind, its default first, then a line naming the archived entries."""
    parts = []
    for kind, title in KIND_TITLES.items():
        entries = [a for a in catalog["artifacts"] if a["kind"] == kind and a["support"] != "archived"]
        entries.sort(key=lambda a: a["role"] != "default")
        if not entries:
            raise ValueError(f"no artifacts of kind {kind}")
        rows = []
        for a in entries:
            name = f"`{a['name']}`" + (" (default)" if a["role"] == "default" else "")
            what = a["summary"] + (f"; fine-tuned from `{a['base']}`" if a.get("base") else "")
            if a["support"] == "preview":
                what = f"*preview:* {what}"
            pulled = sum(f["size"] for f in a["files"] if f["role"] in PULLED_WITH)
            rows.append([name, what, f"{pulled / 1e9:.1f} GB"])
        parts.append(f"**{title}**\n\n" + table(["Name", "What it is", "Size"], rows))
    archived = [f"`{a['name']}`" for a in catalog["artifacts"] if a["support"] == "archived"]
    if archived:
        parts.append("Archived, still pulled and run by name; not offered: " + ", ".join(archived) + ".")
    return "\n\n".join(parts)


def shape_kind(shape):
    """A workload shape's kind; a shape with a `base` and a `pair` is a speculative pair."""
    return shape.get("kind") or ("speculative pair" if "pair" in shape else "")


def render(name, arg, source, facts, manifests):
    """The text of one block, without its surrounding newlines; ValueError if unknown."""
    catalog, gates, workloads = manifests
    if name == "cli-commands":
        return table(["Command", "What it does"], [[f"`{c['command']}`", c["summary"]] for c in facts["commands"]])
    if name == "cli-synopsis":
        cmds = [arg] if arg else list(facts["cli"])
        if arg and arg not in facts["cli"]:
            raise ValueError(f"no command {arg}")
        lines = [u for c in cmds for u in facts["cli"][c]["usage"]]
        return "```text\n" + "\n".join(lines) + "\n```"
    if name == "config-keys":
        return "```text\n" + "\n".join(line[2:] for line in facts["config_keys"]) + "\n```"
    if name == "config-init-example":
        return "```json\n" + facts["config_init"].rstrip("\n") + "\n```"
    if name == "catalogue":
        rows = []
        for a in catalog["artifacts"]:
            if arg and a["kind"] != arg:
                continue
            main_size = sum(f["size"] for f in a["files"] if f["role"] == "main")
            rows.append([f"`{a['name']}`", a["kind"], a["role"], a["support"], a["quantization"], size(main_size)])
        if not rows:
            raise ValueError(f"no artifacts of kind {arg}")
        return table(["Name", "Kind", "Role", "Support", "Encoding", "Main file"], rows)
    if name == "models-by-kind":
        return models_by_kind(catalog)
    if name == "gates-by-tier":
        tiers = {}
        for g in gates["gates"]:
            tiers.setdefault(g["tier"], []).append(g["name"])
        rows = [[f"`{t}`", len(n), ", ".join(f"`{x}`" for x in n)] for t, n in tiers.items()]
        return table(["Tier", "Gates", "Names"], rows) + f"\n\n{len(gates['gates'])} gates."
    if name == "gates-for":
        rows = [
            [f"`{g['name']}`", f"`{g['tier']}`", g.get("model") or "", link(source, g["evidence"])]
            for g in gates["gates"]
            if g["family"] == arg
        ]
        if not rows:
            raise ValueError(f"no gates for family {arg}")
        return table(["Gate", "Tier", "Model", "Evidence"], rows)
    if name == "workloads":
        rows = [
            [f"`{row}/{shape}`", m["model"], shape_kind(workloads["shapes"][shape])]
            for row, m in workloads["models"].items()
            for shape in m["shapes"]
        ]
        return table(["Workload", "Model", "Kind"], rows)
    if name == "encodings":
        rows = [[e["id"], f"`{e['name']}`", e["elements_per_block"], e["bytes_per_block"]] for e in facts["encodings"]]
        return table(["ID", "Encoding", "Values per block", "Bytes per block"], rows)
    if name == "encodings-count":
        return str(len(facts["encodings"]))
    if name == "profiles":
        rows = [
            [f"`{p['name']}`", f"`{p['template_sha256']}`" if p["template_sha256"] else ""] for p in facts["profiles"]
        ]
        return table(["Profile", "Template SHA-256"], rows)
    if name == "limits":
        return table(
            ["Limit", "Value", "Declared in"], [[x["limit"], f"{x['value']:,}", x["source"]] for x in facts["limits"]]
        )
    if name == "env":
        rows = [[f"`{e['variable']}`", ", ".join(f"`{p}`" for p in e["read_in"])] for e in facts["env"]]
        return table(["Variable", "Read in"], rows)
    raise ValueError(f"unknown block {name}")


def rewrite(text, source, facts, manifests):
    """`text` with every block re-rendered; raises ValueError naming a bad block."""

    def one(m):
        body = render(m[1], m[2], source, facts, manifests)
        inner = body if "\n" not in body and "\n" not in m[3] else f"\n{body}\n"
        head = f"<!-- gen:{m[1]}{':' + m[2] if m[2] else ''} -->"
        return f"{head}{inner}<!-- /gen -->"

    return BLOCK.sub(one, text)


def markdown_files():
    out = subprocess.run(["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True)
    return [p for p in out.stdout.split() if (ROOT / p).exists()]


# The retired gate and workload registries: until their blocks render from
# verify.zon and bench/workloads.zon, an absent file renders as none.
NO_GATES = {"models": {}, "gates": []}
NO_WORKLOADS = {"shapes": {}, "models": {}}


def load_or(name, default):
    """The JSON file `name` at the root, or `default` when it is absent."""
    path = ROOT / name
    return json.loads(path.read_text()) if path.exists() else default


def load():
    facts = json.loads((ROOT / FACTS).read_text())
    manifests = (
        json.loads((ROOT / "app/catalog.json").read_text()),
        load_or("gates.json", NO_GATES),
        load_or("workloads.json", NO_WORKLOADS),
    )
    return facts, manifests


def blocks(write):
    facts, manifests = load()
    stale = []
    for path in markdown_files():
        text = (ROOT / path).read_text()
        if "<!-- gen:" not in text:
            continue
        try:
            new = rewrite(text, path, facts, manifests)
        except ValueError as e:
            stale.append(f"{path}: {e}")
            continue
        if new != text:
            if write:
                (ROOT / path).write_text(new)
            stale.append(f"{path}: generated block out of date (make docs-gen)")
    return stale


def write_facts(facts):
    (ROOT / FACTS).write_text(json.dumps(facts, indent=2, ensure_ascii=False) + "\n")


# ---- self-test ------------------------------------------------------------------


class SelfTest(unittest.TestCase):
    PAGE = (
        "Usage: nuclis x [--a] <file>\n\nA thing\n\nFlags:\n"
        "  -a, --alpha    One\n                 two\n      --beta N   Three\n\n"
        "Examples:\n  nuclis x\n"
    )

    def test_sections_and_flags(self):
        s = help_sections(self.PAGE)
        self.assertEqual(s["Usage"], ["  nuclis x [--a] <file>"])
        self.assertEqual(two_columns(s["Flags"]), [["-a, --alpha", "One two"], ["--beta N", "Three"]])
        self.assertEqual(flags(s["Flags"]), ["-a", "--alpha", "--beta"])

    def test_constant(self):
        self.assertEqual(constant("pub const max_bytes: usize = 4 * 1024 * 1024;", "max_bytes"), 4 << 20)
        self.assertEqual(constant("const max_walk = 20_000;", "max_walk"), 20000)
        self.assertIsNone(constant("const other = 1;", "max_walk"))

    def test_rewrite_block_and_inline(self):
        facts = {"encodings": [{"id": 0, "name": "F32", "elements_per_block": 1, "bytes_per_block": 4}]}
        text = "n = <!-- gen:encodings-count -->9<!-- /gen -->\n<!-- gen:encodings -->\nold\n<!-- /gen -->\n"
        out = rewrite(text, "docs/a.md", facts, ({}, {}, {}))
        self.assertIn("n = <!-- gen:encodings-count -->1<!-- /gen -->", out)
        self.assertIn("<!-- gen:encodings -->\n| ID |", out)
        self.assertEqual(rewrite(out, "docs/a.md", facts, ({}, {}, {})), out)

    def test_unknown_block(self):
        with self.assertRaises(ValueError):
            rewrite("<!-- gen:nothing -->\n<!-- /gen -->", "docs/a.md", {}, ({}, {}, {}))

    def test_models_by_kind(self):
        def entry(name, kind, role, support, base=None):
            files = [{"role": "main", "size": 2_000_000_000}, {"role": "mmproj", "size": 9}]
            return {
                "name": name,
                "kind": kind,
                "role": role,
                "support": support,
                "summary": name,
                "base": base,
                "files": files,
            }

        kinds = ("generation", "decision", "embedding", "speech", "transcription")
        catalog = {
            "artifacts": [
                entry("x", "generation", "extra", "preview", "o/base"),
                entry("old", "generation", "extra", "archived"),
            ]
            + [entry(k, k, "default", "verified") for k in kinds]
        }
        out = models_by_kind(catalog)
        self.assertTrue(out.startswith("**Chat**\n\n| Name | What it is | Size |\n| --- | --- | --- |\n"))
        self.assertIn(
            "| `generation` (default) | generation | 2.0 GB |\n| `x` | *preview:* x; fine-tuned from `o/base` |", out
        )
        self.assertTrue(out.endswith("\n\nArchived, still pulled and run by name; not offered: `old`."))
        self.assertEqual(out.count("(default)"), len(kinds))

    def test_link(self):
        self.assertEqual(
            link("docs/models/gemma4.md", "docs/engine/sampling.md#traces"),
            "[sampling.md § traces](../engine/sampling.md#traces)",
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--facts", metavar="BIN", help="collect docs/facts.json with this nuclis binary first")
    ap.add_argument("--check", action="store_true", help="fail when a block is out of date; write nothing")
    ap.add_argument("--check-facts", metavar="BIN", help="fail when docs/facts.json differs from what BIN reports")
    ap.add_argument("--self-test", action="store_true", help="run the unit tests of the pure functions")
    args = ap.parse_args()
    if args.self_test:
        sys.argv = sys.argv[:1]
        unittest.main(module=__name__, verbosity=1)
    if args.check_facts:
        fresh = json.dumps(collect(args.check_facts), indent=2, ensure_ascii=False) + "\n"
        if fresh != (ROOT / FACTS).read_text():
            print(f"docs-gen: {FACTS} is out of date with the code (make docs-gen)", file=sys.stderr)
            return 1
        print(f"docs-gen: {FACTS} ok")
        return 0
    if args.facts:
        write_facts(collect(args.facts))
    problems = blocks(write=not args.check)
    if args.check:
        for p in problems:
            print(f"docs-gen: {p}", file=sys.stderr)
        if problems:
            return 1
        print("docs-gen: every generated block is current")
        return 0
    for p in problems:
        print(f"docs-gen: {p.replace('out of date (make docs-gen)', 'rewritten')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
