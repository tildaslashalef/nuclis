#!/usr/bin/env python3
"""Check the engine.nuclis.dev site in site/ before it deploys; needs no model or network.

Every local `href`/`src` resolves and every `#fragment` names an id on its
page; nothing is loaded from another origin (links out go only to GitHub);
the head carries the canonical, description, Open Graph and Twitter tags; no
inline style or executable inline script exists for the CSP in `_headers`
to forbid; the JSON-LD and the `#bench` block parse; the download fallback points at
`/releases/latest` with the `data-release-*` hooks `site.js` updates live;
and the `#bench` `today` figures equal `docs/benchmarks.md` (with `speculative`
checked against a speculative table if present, or validated for schema, types,
and ratios).

    python3 scripts/repo/site-check.py
    python3 scripts/repo/site-check.py --self-test

Standard library only.
"""

import argparse
import html.parser
import json
import pathlib
import re
import struct
import sys
import unittest
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[2]
SITE = ROOT / "site"
ORIGIN = "https://engine.nuclis.dev"
# Links out may go here; nothing may be *loaded* from anywhere but the site.
LINK_HOSTS = {"github.com", "engine.nuclis.dev"}
REQUIRED_FILES = [
    "index.html",
    "404.html",
    "style.css",
    "site.js",
    "_headers",
    "robots.txt",
    "sitemap.xml",
    "site.webmanifest",
    "llms.txt",
    "og.png",
    "wrangler.jsonc",
    ".assetsignore",
]
# Canonical speed tables in docs/benchmarks.md, keyed by (Context, Prompt tokens).
TODAY_CONTEXTS = ("512", "4096", "16384", "32639", "65407")
BENCH_HEADER = (
    "| Context | Prompt tokens | Samples | Prefill tok/s | Decode tok/s | TTFT ms | Session MiB | Peak RSS MiB |"
)
MODEL_DISPLAY = {
    "inkling-2-mini": "Inkling 2 Mini",
    "qwen4-35b-a3b": "Qwen4 35B-A3B",
    "gemma-4-e4b-qat": "Gemma 4 E4B QAT",
}
TODAY_SOURCE_CONTEXT = {
    "512": "32768",
    "4096": "32768",
    "16384": "32768",
    "32639": "65536",
    "65407": "65536",
}
SPEC_HEADER = "| Model | Draft | 512 | 32,639 |"


# ---- pure functions (covered by --self-test) --------------------------------


class Page(html.parser.HTMLParser):
    """What a page references and declares: the facts every check reads."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids: set[str] = set()
        self.refs: list[tuple[str, str, str]] = []  # (tag, attribute, value)
        self.meta: dict[str, str] = {}
        self.links: dict[str, str] = {}  # rel -> href (first of each)
        self.inline_styles = 0
        self.scripts: list[tuple[str | None, str | None]] = []  # (type, src)
        self.data_blocks: dict[str, str] = {}  # id or type -> text
        self.title = ""
        self.lang = None
        self.text_of: dict[str, str] = {}  # data-release-* attribute -> text of the element
        self._in: str | None = None
        self._script_key: str | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if "id" in a:
            self.ids.add(a["id"])
        if "style" in a:
            self.inline_styles += 1
        if tag == "html":
            self.lang = a.get("lang")
        for attr in ("href", "src"):
            if attr in a:
                # A <link> is named by its rel: canonical points elsewhere, a stylesheet loads.
                self.refs.append((f"link {a.get('rel', '')}" if tag == "link" else tag, attr, a[attr]))
        if tag == "meta":
            key = a.get("name") or a.get("property")
            if key:
                self.meta[key] = a.get("content", "")
        if tag == "link" and "rel" in a:
            for rel in a["rel"].split():
                self.links.setdefault(rel, a.get("href", ""))
        if tag == "script":
            self.scripts.append((a.get("type"), a.get("src")))
            self._script_key = a.get("id") or a.get("type")
            self._in, self._buf = "script", []
        elif tag == "title":
            self._in, self._buf = "title", []
        for k in ("data-release-tag", "data-release-name"):
            if k in a:
                self._in, self._buf, self._script_key = k, [], k

    def handle_data(self, data):
        if self._in:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if self._in == "script" and tag == "script":
            if self._script_key:
                self.data_blocks[self._script_key] = "".join(self._buf)
        elif self._in == "title" and tag == "title":
            self.title = "".join(self._buf).strip()
        elif self._in in ("data-release-tag", "data-release-name") and tag in ("small", "span"):
            self.text_of.setdefault(self._in, "".join(self._buf).strip())
        else:
            return
        self._in = None


def parse_page(text):
    page = Page()
    page.feed(text)
    return page


def table_rows(markdown, header):
    """The cells of each row of the Markdown table whose header line is `header`."""
    lines = markdown.splitlines()
    try:
        start = lines.index(header)
    except ValueError:
        return None
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def benchmarks_today(markdown):
    """{model: {"decode": {"512": rate, ...}, "prefill": {...}}} from docs/benchmarks.md."""
    lines = markdown.splitlines()
    out = {}
    i = 0
    current_slug = None
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            current_slug = line[3:].strip()
        elif line == BENCH_HEADER and current_slug is not None:
            model = MODEL_DISPLAY.get(current_slug, current_slug)
            rows: dict[tuple[str, str], tuple[float, float]] = {}
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if len(cells) < 5:
                    raise ValueError(f"{model} benchmark row has {len(cells)} columns, want >= 5")
                ctx, prompt, _samples, prefill, decode = cells[:5]
                rows[(ctx, prompt)] = (float(prefill), float(decode))
                i += 1
            entry: dict[str, dict[str, float]] = {"decode": {}, "prefill": {}}
            for prompt in TODAY_CONTEXTS:
                want_ctx = TODAY_SOURCE_CONTEXT[prompt]
                if (want_ctx, prompt) not in rows:
                    raise ValueError(f"{model} missing ({want_ctx}, {prompt}) in docs/benchmarks.md")
                prefill_rate, decode_rate = rows[(want_ctx, prompt)]
                entry["decode"][prompt] = decode_rate
                entry["prefill"][prompt] = prefill_rate
            out[model] = entry
            continue
        i += 1
    return out or None


def compare_today(bench, today):
    problems = []
    rows = bench.get("today", [])
    site = {r["model"]: r for r in rows}
    if len(site) != len(rows):
        problems.append("bench today lists a model more than once")
    if set(site) != set(today):
        problems.append(f"bench today models {sorted(site)} != docs/benchmarks.md {sorted(today)}")
    for model, want in today.items():
        got = site.get(model)
        if got is None:
            continue
        for phase in ("decode", "prefill"):
            for ctx in TODAY_CONTEXTS:
                if got.get(phase, {}).get(ctx) != want[phase][ctx]:
                    problems.append(
                        f"{model} today {phase} {ctx}: site {got.get(phase, {}).get(ctx)} != docs/benchmarks.md {want[phase][ctx]}"
                    )
    return problems


RATIO_RE = re.compile(r"^\d+\.\d+$")


def validate_spec_schema(bench):
    """Validate structure, types, and ratio consistency of `#bench.speculative`."""
    problems = []
    rows = bench.get("speculative")
    if not isinstance(rows, list) or not rows:
        return ["site/index.html: #bench speculative must be a non-empty list"]
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"speculative[{idx}] must be an object")
            continue
        model = row.get("model")
        if not isinstance(model, str) or not model.strip():
            problems.append(f"speculative[{idx}].model must be a non-empty string")
            model = f"speculative[{idx}]"
        draft = row.get("draft")
        if isinstance(draft, bool) or not isinstance(draft, int) or draft <= 0:
            problems.append(f"{model} draft must be a positive int, got {draft!r}")
        ratio_map = row.get("ratio")
        if not isinstance(ratio_map, dict):
            problems.append(f"{model} ratio must be an object")
            continue
        for ctx in ("512", "32639"):
            val = row.get(ctx)
            shown = ratio_map.get(ctx)
            if val is None and shown is None:
                continue
            if (
                not isinstance(val, list)
                or len(val) != 2
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or x <= 0 for x in val)
            ):
                problems.append(f"{model} speculative {ctx} must be null or [off, on] positive numbers, got {val!r}")
                continue
            if not isinstance(shown, str) or not RATIO_RE.match(shown):
                problems.append(f"{model} speculative {ctx} ratio must be a decimal string, got {shown!r}")
                continue
            computed = val[1] / val[0]
            if abs(float(shown) - computed) > 0.02:
                problems.append(
                    f"{model} speculative {ctx} ratio {shown} disagrees with {val[1]} / {val[0]} ({computed:.2f})"
                )
    return problems


SPEC_CELL = re.compile(r"^([\d.]+) → ([\d.]+) \(([\d.]+)×\)$")


def readme_speculative(markdown):
    """{model: {"draft": k, "512": [off, on], "32639": [...], "ratios": {...}}} from the speculation table."""
    rows = table_rows(markdown, SPEC_HEADER)
    if rows is None:
        return None
    out = {}
    for model, draft, c512, c32k in rows:
        entry = {"draft": int(draft), "ratios": {}}
        for ctx, cell in (("512", c512), ("32639", c32k)):
            if cell == "—":  # not measured: the site shows no marks
                entry[ctx] = None
                entry["ratios"][ctx] = None
                continue
            m = SPEC_CELL.match(cell)
            if not m:
                raise ValueError(f"speculation cell {cell!r} for {model}")
            entry[ctx] = [float(m[1]), float(m[2])]
            entry["ratios"][ctx] = m[3]
        out[model] = entry
    return out


def compare_spec(bench, spec):
    problems = []
    site_spec = {r["model"]: r for r in bench.get("speculative", [])}
    if list(site_spec) != list(spec):
        problems.append(f"bench speculative models {list(site_spec)} != README {list(spec)}")
    for model, want in spec.items():
        got = site_spec.get(model)
        if got is None:
            continue
        if got["draft"] != want["draft"]:
            problems.append(f"{model} draft: site {got['draft']} != README {want['draft']}")
        for ctx in ("512", "32639"):
            if got[ctx] != want[ctx]:
                problems.append(f"{model} speculation {ctx}: site {got[ctx]} != README {want[ctx]}")
            # The README's ratio comes from unrounded rates; the site prints it as given.
            shown = got.get("ratio", {}).get(ctx)
            if shown != want["ratios"][ctx]:
                problems.append(f"{model} speculation {ctx}: the site shows {shown}×, README {want['ratios'][ctx]}×")
    return problems


def check_ref(page_dir, value, ids, site=SITE):
    """A problem string for one href/src, or None. External URLs are judged by the caller."""
    if value.startswith("#"):
        return None if value[1:] in ids else f"no id {value!r} on the page"
    url = urllib.parse.urlsplit(value)
    if url.scheme or value.startswith("//"):
        return None
    path = url.path
    if not path:
        return None
    target = (site / path.lstrip("/")) if path.startswith("/") else (page_dir / path)
    if path.endswith("/"):
        target = target / "index.html"
    return None if target.exists() else f"{value!r} does not exist"


LATEST_RELEASE_URL = "https://github.com/tildaslashalef/nuclis/releases/latest"


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", data[16:24])


# ---- the check --------------------------------------------------------------


def check_page(path, problems, index=False):
    page = parse_page(path.read_text())
    rel = path.relative_to(ROOT)
    for tag, attr, value in page.refs:
        url = urllib.parse.urlsplit(value)
        if url.scheme in ("http", "https"):
            loads = attr == "src" or (tag.startswith("link") and tag != "link canonical")
            if loads:
                problems.append(f"{rel}: <{tag} {attr}> loads from another origin: {value}")
            elif url.hostname not in LINK_HOSTS:
                problems.append(f"{rel}: link to {url.hostname} outside the allowed hosts {sorted(LINK_HOSTS)}")
            continue
        if url.scheme:
            problems.append(f"{rel}: unexpected scheme in {value!r}")
            continue
        if problem := check_ref(path.parent, value, page.ids):
            problems.append(f"{rel}: <{tag} {attr}> {problem}")
    if page.inline_styles:
        problems.append(f"{rel}: {page.inline_styles} inline style attribute(s); the CSP forbids them")
    for kind, src in page.scripts:
        if src is None and kind not in ("application/json", "application/ld+json"):
            problems.append(f"{rel}: an inline executable <script>; the CSP forbids it")
    if not page.lang:
        problems.append(f"{rel}: <html> has no lang")
    if not page.title:
        problems.append(f"{rel}: no <title>")
    if index:
        check_index_head(page, rel, problems)
    return page


def check_index_head(page, rel, problems):
    desc = page.meta.get("description", "")
    if not 50 <= len(desc) <= 200:
        problems.append(f"{rel}: description is {len(desc)} characters, want 50–200")
    if page.links.get("canonical") != ORIGIN + "/":
        problems.append(f"{rel}: canonical is {page.links.get('canonical')!r}, want {ORIGIN + '/'!r}")
    for key in ("og:title", "og:description", "og:image", "og:url", "twitter:card", "viewport"):
        if not page.meta.get(key):
            problems.append(f"{rel}: missing <meta> {key}")
    image = page.meta.get("og:image", "")
    if not image.startswith(ORIGIN + "/"):
        problems.append(f"{rel}: og:image {image!r} is not on {ORIGIN}")
    else:
        local = SITE / image.removeprefix(ORIGIN + "/")
        if not local.exists():
            problems.append(f"{rel}: og:image {image!r} has no file")
        elif png_size(local.read_bytes()) != (1200, 630):
            problems.append(f"{rel}: og:image is {png_size(local.read_bytes())}, want (1200, 630)")
    for rel_name in ("icon", "apple-touch-icon", "manifest"):
        if rel_name not in page.links:
            problems.append(f"{rel}: missing <link rel={rel_name}>")


def check_release_hooks(page, problems):
    try:
        ld = json.loads(page.data_blocks.get("application/ld+json", ""))
    except json.JSONDecodeError as e:
        problems.append(f"site/index.html: JSON-LD does not parse: {e}")
        ld = {}
    if "softwareVersion" in ld:
        problems.append(
            f"site/index.html: JSON-LD hardcodes softwareVersion {ld['softwareVersion']!r}; versions live in Git tags"
        )
    if ld.get("downloadUrl") != LATEST_RELEASE_URL:
        problems.append(f"site/index.html: JSON-LD downloadUrl {ld.get('downloadUrl')!r}, want {LATEST_RELEASE_URL!r}")
    if not page.text_of.get("data-release-tag"):
        problems.append("site/index.html: missing data-release-tag download label")
    if not page.text_of.get("data-release-name"):
        problems.append("site/index.html: missing data-release-name archive placeholder")
    if not any(v == LATEST_RELEASE_URL for _, _, v in page.refs):
        problems.append(f"site/index.html: no fallback link to {LATEST_RELEASE_URL}")
    for _, _, value in page.refs:
        if "releases/download/v" in value:
            problems.append(f"site/index.html: hardcoded release version URL {value!r}; link {LATEST_RELEASE_URL}")


def check_files(problems):
    for name in REQUIRED_FILES:
        if not (SITE / name).exists():
            problems.append(f"site/{name}: missing")
    headers = (SITE / "_headers").read_text() if (SITE / "_headers").exists() else ""
    csp = next((line.split(":", 1)[1] for line in headers.splitlines() if "Content-Security-Policy:" in line), "")
    if not csp:
        problems.append("site/_headers: no Content-Security-Policy")
    for origin in sorted(set(re.findall(r"fetch\(\s*\"(https://[^/\"]+)", (SITE / "site.js").read_text()))):
        if origin not in csp:
            problems.append(f"site/site.js fetches {origin}, which the CSP's connect-src does not allow")
    ignored = (SITE / ".assetsignore").read_text().split() if (SITE / ".assetsignore").exists() else []
    if "wrangler.jsonc" not in ignored:
        problems.append("site/.assetsignore: wrangler.jsonc would be served as a page")
    robots = (SITE / "robots.txt").read_text() if (SITE / "robots.txt").exists() else ""
    if f"Sitemap: {ORIGIN}/sitemap.xml" not in robots:
        problems.append("site/robots.txt: no Sitemap line for the origin")
    sitemap = (SITE / "sitemap.xml").read_text() if (SITE / "sitemap.xml").exists() else ""
    if f"<loc>{ORIGIN}/</loc>" not in sitemap:
        problems.append("site/sitemap.xml: does not list the home page")
    try:
        manifest = json.loads((SITE / "site.webmanifest").read_text())
        for icon in manifest.get("icons", []):
            if not (SITE / icon["src"].lstrip("/")).exists():
                problems.append(f"site/site.webmanifest: icon {icon['src']} does not exist")
    except (OSError, json.JSONDecodeError) as e:
        problems.append(f"site/site.webmanifest: {e}")


def run():
    problems: list[str] = []
    check_files(problems)
    index = check_page(SITE / "index.html", problems, index=True)
    check_page(SITE / "404.html", problems)
    check_release_hooks(index, problems)
    benchmarks_md = (ROOT / "docs/benchmarks.md").read_text()
    readme = (ROOT / "README.md").read_text()
    try:
        today = benchmarks_today(benchmarks_md)
    except ValueError as e:
        problems.append(f"docs/benchmarks.md: {e}")
        today = None
    spec = readme_speculative(benchmarks_md) or readme_speculative(readme)
    if today is None:
        problems.append("docs/benchmarks.md: missing benchmark tables; update site-check.py")
    else:
        try:
            bench = json.loads(index.data_blocks.get("bench", ""))
            problems += compare_today(bench, today)
            if spec is not None:
                problems += compare_spec(bench, spec)
            else:
                problems += validate_spec_schema(bench)
        except json.JSONDecodeError as e:
            problems.append(f"site/index.html: #bench does not parse: {e}")
    for p in problems:
        print(f"site-check: {p}", file=sys.stderr)
    if problems:
        print(f"site-check: {len(problems)} problem(s)", file=sys.stderr)
        return 1
    spec_note = "speculative table matched" if spec is not None else "speculative schema ok"
    print(
        f"site-check: ok ({len(index.refs)} references on the home page; today matches docs/benchmarks.md; {spec_note})"
    )
    return 0


# ---- self-test ---------------------------------------------------------------


class SelfTest(unittest.TestCase):
    BENCHMARKS = (
        f"## inkling-2-mini\n\n"
        f"{BENCH_HEADER}\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        "| 32768 | 512 | 3 | 539.50 | 57.14 | 949 | 100 | 200 |\n"
        "| 32768 | 4096 | 3 | 434.52 | 54.22 | 9426 | 100 | 200 |\n"
        "| 32768 | 16384 | 3 | 374.42 | 48.63 | 43758 | 100 | 200 |\n"
        "| 32768 | 32639 | 3 | 310.00 | 41.00 | 99999 | 100 | 200 |\n"
        "| 65536 | 32639 | 1 | 316.58 | 41.47 | 103100 | 100 | 200 |\n"
        "| 65536 | 65407 | 1 | 239.04 | 32.13 | 273600 | 100 | 200 |\n"
    )
    README = (
        f"{SPEC_HEADER}\n"
        "| --- | ---: | ---: | ---: |\n"
        "| Inkling 2 Mini | 7 | 11.5 → 17.4 (1.51×) | 8.9 → 11.2 (1.26×) |\n"
    )

    def bench(self):
        return {
            "speculative": [
                {
                    "model": "Inkling 2 Mini",
                    "draft": 7,
                    "512": [11.5, 17.4],
                    "32639": [8.9, 11.2],
                    "ratio": {"512": "1.51", "32639": "1.26"},
                }
            ],
            "today": [
                {
                    "model": "Inkling 2 Mini",
                    "decode": {"512": 57.14, "4096": 54.22, "16384": 48.63, "32639": 41.47, "65407": 32.13},
                    "prefill": {"512": 539.5, "4096": 434.52, "16384": 374.42, "32639": 316.58, "65407": 239.04},
                }
            ],
        }

    def test_speculation_parses_and_matches(self):
        spec = readme_speculative(self.README)
        assert spec is not None
        self.assertEqual(spec["Inkling 2 Mini"]["ratios"], {"512": "1.51", "32639": "1.26"})
        self.assertEqual(compare_spec(self.bench(), spec), [])

    def test_spec_schema_validation(self):
        self.assertEqual(validate_spec_schema(self.bench()), [])
        bad = self.bench()
        bad["speculative"][0]["ratio"]["512"] = "9.99"
        self.assertTrue(any("disagrees" in p for p in validate_spec_schema(bad)))
        bad_draft = self.bench()
        bad_draft["speculative"][0]["draft"] = 0
        self.assertTrue(any("draft" in p for p in validate_spec_schema(bad_draft)))

    def test_a_length_not_measured_matches_null(self):
        readme = self.README.replace("| 8.9 → 11.2 (1.26×) |", "| — |")
        spec = readme_speculative(readme)
        assert spec is not None
        self.assertIsNone(spec["Inkling 2 Mini"]["32639"])
        bench = self.bench()
        bench["speculative"][0]["32639"] = None
        bench["speculative"][0]["ratio"]["32639"] = None
        self.assertEqual(compare_spec(bench, spec), [])
        self.assertEqual(validate_spec_schema(bench), [])
        self.assertNotEqual(compare_spec(self.bench(), spec), [])

    def test_today_parses_and_matches(self):
        today = benchmarks_today(self.BENCHMARKS)
        assert today is not None
        self.assertEqual(today["Inkling 2 Mini"]["prefill"]["65407"], 239.04)
        self.assertEqual(compare_today(self.bench(), today), [])

    def test_a_drifted_number_today_is_named(self):
        bench = self.bench()
        bench["today"][0]["prefill"]["65407"] = 239.4
        self.assertEqual(
            compare_today(bench, benchmarks_today(self.BENCHMARKS)),
            ["Inkling 2 Mini today prefill 65407: site 239.4 != docs/benchmarks.md 239.04"],
        )

    def test_a_short_row_today_is_an_error(self):
        with self.assertRaises(ValueError):
            benchmarks_today(self.BENCHMARKS.replace("| 239.04 | 32.13 | 273600 | 100 | 200 |", "| 239.04 |"))

    def test_a_ratio_that_would_read_differently_is_caught(self):
        readme = self.README.replace("(1.51×)", "(1.52×)")
        problems = compare_spec(self.bench(), readme_speculative(readme))
        self.assertTrue(any("the site shows 1.51×, README 1.52×" in p for p in problems))

    def test_a_changed_header_reads_as_missing(self):
        self.assertIsNone(benchmarks_today(self.BENCHMARKS.replace("| Context |", "| Ctx |")))

    def test_a_missing_length_on_the_site_is_named(self):
        bench = self.bench()
        del bench["today"][0]["prefill"]["4096"]
        self.assertEqual(
            compare_today(bench, benchmarks_today(self.BENCHMARKS)),
            ["Inkling 2 Mini today prefill 4096: site None != docs/benchmarks.md 434.52"],
        )

    def test_page_facts(self):
        page = parse_page(
            '<html lang="en"><head><title>t</title><link rel="canonical" href="https://engine.nuclis.dev/">'
            '<script type="application/json" id="bench">{"x": 1}</script></head>'
            '<body><a href="#top">x</a><div id="top" style="color:red"></div>'
            "<small data-release-tag>v1.2.3</small><script>alert(1)</script></body></html>"
        )
        self.assertEqual(page.links["canonical"], "https://engine.nuclis.dev/")
        self.assertIn(("link canonical", "href", "https://engine.nuclis.dev/"), page.refs)
        self.assertEqual(json.loads(page.data_blocks["bench"]), {"x": 1})
        self.assertEqual(page.inline_styles, 1)
        self.assertIn((None, None), page.scripts)
        self.assertEqual(page.text_of["data-release-tag"], "v1.2.3")

    def test_references(self):
        site = pathlib.Path(__file__).resolve().parents[2] / "site"
        self.assertIsNone(check_ref(site, "#a", {"a"}, site))
        self.assertIsNotNone(check_ref(site, "#b", {"a"}, site))
        self.assertIsNone(check_ref(site, "https://github.com/x", set(), site))
        self.assertIsNotNone(check_ref(site, "/no-such-file.css", set(), site))

    def test_png_and_release_hooks(self):
        header = b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\x0dIHDR" + struct.pack(">II", 1200, 630)
        self.assertEqual(png_size(header), (1200, 630))
        ok_page = parse_page(
            f'<html lang="en"><head><script type="application/ld+json">{{"downloadUrl": "{LATEST_RELEASE_URL}"}}</script></head>'
            f'<body><a href="{LATEST_RELEASE_URL}"><small data-release-tag>latest</small></a>'
            "<span data-release-name>nuclis-vX.Y.Z-aarch64-macos</span></body></html>"
        )
        problems: list[str] = []
        check_release_hooks(ok_page, problems)
        self.assertEqual(problems, [])
        stale = parse_page(
            '<html lang="en"><head><script type="application/ld+json">{"softwareVersion": "0.15.0"}</script></head>'
            '<body><a href="https://github.com/tildaslashalef/nuclis/releases/download/v0.15.0/nuclis-v0.15.0-aarch64-macos.tar.gz">dl</a></body></html>'
        )
        bad: list[str] = []
        check_release_hooks(stale, bad)
        self.assertTrue(any("softwareVersion" in p for p in bad))
        self.assertTrue(any("hardcoded release version URL" in p for p in bad))


def main():
    parser = argparse.ArgumentParser(description="Check the engine.nuclis.dev site in site/ before it deploys.")
    parser.add_argument("--self-test", action="store_true", help="run the parser and comparison tests")
    args = parser.parse_args()
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest))
        return 0 if result.wasSuccessful() else 1
    return run()


if __name__ == "__main__":
    sys.exit(main())
