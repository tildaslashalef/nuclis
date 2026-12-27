#!/usr/bin/env python3
"""The release, in two steps an agent runs when the user says "release".

    release.py draft                 what landed since the last tag, for the highlights
    release.py tag X.Y.Z             the annotated tag on main, pushed, packaged, and published
    release.py package X.Y.Z         build and package an existing tag into dist/ (--publish uploads it, or finishes an upload)
    release.py notes vX.Y.Z          the release notes' list of changes

Milestones merge by rebase, one commit per unit, so what a release holds is
the Conventional Commit subjects on main since the last tag, grouped by type.

The highlights are a file, `.zig-cache/highlights-vX.Y.Z.txt`: the agent
writes it from `draft`'s output, the user reads it, and `tag` makes it the
annotated tag's message on `main`, packages macOS Metal + Linux x86-64 +
source tarballs and `SHA256SUMS` into `dist/` from a clean tag worktree, and
publishes them on the Forgejo repository, then downloads them and compares.
Every step checks before it changes anything.

The forge is this clone's own setting, never a tracked one: `git config
forgejo.url` (https://git.example.com) and `git config forgejo.repo`
(OWNER/REPO). `forgejo-cli` holds the token and makes the two kinds of write;
every read is made without a token, as anyone downloading makes it.

When publishing stops halfway, `package X.Y.Z --publish` finishes it: `dist/`
is used again while it holds this tag's files (a rebuilt archive has other
bytes), and what is already uploaded is compared before anything is added.
Standard library; `git`, `zig`, `tar`, `curl`, and `forgejo-cli` do the work.
"""

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

# The checkout the script sits in; `--root` names another, for a copy run from
# outside it.
ROOT = pathlib.Path(__file__).resolve().parents[2]
SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:-[0-9A-Za-z.-]+)?$")
TITLE = re.compile(r"^(?P<type>[a-z]+)(?:\([^)]*\))?(?P<breaking>!)?: ")

# ---- pure functions (covered by --self-test) --------------------------------


def parse_version(text):
    """`"0.6.0"` -> (0, 6, 0); None when it is not semver."""
    m = SEMVER.match(text)
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def suggest_version(current, titles):
    """The next version from the merged titles: before 1.0, breaking or `feat`
    bumps the minor, anything else the patch; from 1.0, breaking bumps the major."""
    major, minor, patch = current
    kinds = [TITLE.match(t) for t in titles]
    breaking = any(k and k["breaking"] for k in kinds) or any("BREAKING CHANGE" in t for t in titles)
    feature = any(k and k["type"] == "feat" for k in kinds)
    if major == 0:
        return (0, minor + 1, 0) if breaking or feature else (0, minor, patch + 1)
    if breaking:
        return (major + 1, 0, 0)
    return (major, minor + 1, 0) if feature else (major, minor, patch + 1)


def what_and_why(body):
    """The first paragraph of a commit record's or pull request
    description's *What and why* (a `## ` heading or a bare line), or of the
    text itself when it has no such section."""
    text = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    m = re.search(
        r"^(?:## )?What and why\s*\n(.*?)(?=^## |^(?:Evidence|Remaining|Checklist)\s*$|\Z)", text, flags=re.S | re.M
    )
    section = m[1] if m else text
    for para in re.split(r"\n\s*\n", section.strip()):
        if para.strip() and not para.lstrip().startswith("#"):
            return " ".join(line.strip() for line in para.strip().splitlines())
    return ""


GROUPS = (
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("perf", "Performance"),
    ("refactor", "Refactoring"),
    ("docs", "Documentation"),
    ("test", "Tests"),
    ("build", "Build"),
    ("ci", "CI"),
    ("chore", "Chores"),
)


def grouped(subjects):
    """Commit subjects as Markdown sections by Conventional Commit type, in
    `GROUPS` order (anything else last); breaking ones marked; the version
    bump left out."""
    sections = {}
    for subject in subjects:
        if subject.startswith("chore(release):"):
            continue
        m = TITLE.match(subject)
        kind = m["type"] if m and m["type"] in dict(GROUPS) else None
        mark = " **(breaking)**" if m and m["breaking"] else ""
        sections.setdefault(kind, []).append(f"- {subject}{mark}")
    order = [k for k, _ in GROUPS] + [None]
    names = dict(GROUPS) | {None: "Other"}
    return "\n\n".join(f"### {names[k]}\n\n" + "\n".join(sections[k]) for k in order if k in sections)


def highlights_path(version):
    return ROOT / ".zig-cache" / f"highlights-v{version}.txt"


LINUX_TARGET = "x86_64-linux-gnu.2.35"
LINUX_CPU = "x86_64_v3"

RELEASE_FOOTER = """\
---

### The attached builds

**macOS on Apple Silicon**, release mode, with the Metal backend. It is **not
signed or notarized** — there is no Apple Developer ID for this project — so
macOS quarantines it on download. After unpacking:

```sh
shasum -a 256 -c SHA256SUMS               # optional, and worth it
tar -xzf nuclis-*-aarch64-macos.tar.gz
xattr -d com.apple.quarantine nuclis-*/nuclis
./nuclis-*/nuclis --help
```

**Linux on x86-64**, release mode, CPU only (no GPU backend): it needs a
CPU with AVX2 and glibc 2.35 or newer (Ubuntu 22.04, Debian 12).

```sh
shasum -a 256 -c SHA256SUMS
tar -xzf nuclis-*-x86_64-linux.tar.gz
./nuclis-*/nuclis --help
```

A source archive (`nuclis-*-src.tar.gz`) is attached alongside the binaries.
Building from source needs only Zig 0.17.1 and the Command Line Tools, and
takes about a minute:

```sh
zig build -Doptimize=ReleaseSafe
```

Every number in this repository was measured on one machine — an M4 Pro with
48 GiB — and nothing has been run on other hardware. Full records are in
`docs/benchmarks.md`, in the repository and in the source archive.
"""


def asset_names(tag):
    return (
        f"nuclis-{tag}-aarch64-macos.tar.gz",
        f"nuclis-{tag}-x86_64-linux.tar.gz",
        f"nuclis-{tag}-src.tar.gz",
        "SHA256SUMS",
    )


def format_sha256sums(paths):
    """`shasum -a 256` format over sorted files in one directory."""
    lines = []
    for path in sorted(paths, key=lambda p: p.name):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest}  {path.name}")
    return "\n".join(lines) + "\n"


def compose_notes(highlights, changes, footer=RELEASE_FOOTER):
    parts = [p.strip() for p in (highlights, changes, footer) if p and p.strip()]
    return "\n\n".join(parts) + "\n"


def is_prerelease(version):
    return "-" in version


def dist_holds(dist, tag_name, tag_sha):
    """Whether `dist` holds the files packaged for this very tag, unchanged."""
    marker, sums = dist / "TAG", dist / "SHA256SUMS"
    tarballs = [dist / name for name in asset_names(tag_name) if name.endswith(".tar.gz")]
    if not all(path.is_file() for path in (marker, sums, dist / "notes.md", *tarballs)):
        return False
    return marker.read_text().strip() == tag_sha and sums.read_text() == format_sha256sums(tarballs)


def forge_tag_sha(refs, tag_name):
    """The object a tag names in Forgejo's answer to `git/refs/tags/TAG`, which
    lists every tag that starts with that name; None when it is not there."""
    for ref in refs if isinstance(refs, list) else [refs]:
        if ref.get("ref") == f"refs/tags/{tag_name}":
            return ref["object"]["sha"]
    return None


# ---- the repository ------------------------------------------------------------


def run(*cmd, check=True, cwd=None, env=None):
    out = subprocess.run(cmd, cwd=cwd or ROOT, capture_output=True, text=True, env=env)
    if check and out.returncode != 0:
        detail = out.stderr.strip() or out.stdout.strip()
        raise SystemExit(f"release: {' '.join(str(c) for c in cmd)} failed: {detail}")
    return out.stdout.strip()


def refuse(message):
    raise SystemExit(f"release: refusing: {message}")


def last_tag():
    return run("git", "describe", "--tags", "--abbrev=0", "--match", "v*", "origin/main")


def fetch():
    run("git", "fetch", "--quiet", "--tags", "origin", "main")


def commits_between(start, end):
    """(subject, body) of each commit after `start` up to `end`, oldest first."""
    return parse_log(run("git", "log", "--reverse", "--format=%s%x1f%b%x1e", f"{start}..{end}"))


def parse_log(log):
    """(subject, body) pairs from `%s%x1f%b%x1e` output. str.strip() counts the
    separators as whitespace, so the last commit's may be gone when its body is empty."""
    pairs = []
    for entry in log.split("\x1e"):
        subject, _, body = entry.strip("\n").partition("\x1f")
        if subject.strip():
            pairs.append((subject, body))
    return pairs


def draft(args):
    fetch()
    tag = args.since or last_tag()
    commits = commits_between(tag, "origin/main")
    subjects = [subject for subject, _ in commits]
    current = parse_version(tag.lstrip("v")) or refuse(f"{tag} is not semver")
    nxt = ".".join(map(str, suggest_version(current, subjects)))
    print(f"# Since {tag}: {len(commits)} commit(s)\n")
    if not commits:
        print("Nothing landed since the last tag: nothing to release.")
        return
    for subject, body in commits:
        if subject.startswith("chore(release):"):
            continue
        print(f"## {subject}\n")
        summary = what_and_why(body)
        print(f"{summary}\n" if summary else "(no record)\n")
    print(f"Suggested version: {nxt}")
    print(f"Highlights go to: {highlights_path(nxt).relative_to(ROOT)}")
    print("Highlights: two to four sentences for a user; what changed for them first; measured numbers only.")


def notes_text(tag_name):
    previous = run("git", "describe", "--tags", "--abbrev=0", "--match", "v*", f"{tag_name}^", check=False)
    start = previous or run("git", "rev-list", "--max-parents=0", tag_name).splitlines()[0]
    return f"## Changes since {previous or 'the first commit'}\n\n" + grouped(
        [subject for subject, _ in commits_between(start, tag_name)]
    )


def notes(args):
    print(notes_text(args.tag))


# ---- the forge -------------------------------------------------------------------


def forge():
    """(address, OWNER/REPO) of the Forgejo repository, from this clone's git config."""
    url = run("git", "config", "forgejo.url", check=False).rstrip("/")
    slug = run("git", "config", "forgejo.repo", check=False)
    if not url or not slug:
        refuse("git config forgejo.url and forgejo.repo do not name the Forgejo repository")
    return url, slug


def read(url):
    """(HTTP status, body) of a GET without a token."""
    with tempfile.TemporaryDirectory() as work:
        body = pathlib.Path(work) / "body"
        status = run("curl", "-sSL", "-o", str(body), "-w", "%{http_code}", url)
        return int(status), body.read_bytes() if body.is_file() else b""


def check_forge():
    """Refuses unless anyone can read the repository and `origin` is that repository:
    the tag goes to one and the release to the other."""
    url, slug = forge()
    if shutil.which("forgejo-cli") is None:
        refuse("forgejo-cli is not on PATH")
    status, body = read(f"{url}/api/v1/repos/{slug}")
    if status != 200:
        refuse(f"{url} answered {status} for {slug}: can it be read without signing in?")
    repo = json.loads(body)
    origin = run("git", "remote", "get-url", "origin")
    if origin not in (repo.get("ssh_url"), repo.get("clone_url")):
        refuse(f"origin ({origin}) is not {url}/{slug}")


def check_forge_tag(tag_name):
    """Refuses unless the forge has this very tag; creating a release for a
    missing one would make a tag there."""
    url, slug = forge()
    status, body = read(f"{url}/api/v1/repos/{slug}/git/refs/tags/{tag_name}")
    sha = forge_tag_sha(json.loads(body), tag_name) if status == 200 else None
    if sha != run("git", "rev-parse", f"refs/tags/{tag_name}"):
        refuse(f"{tag_name} at {url}/{slug} is not the tag here (is it pushed?)")


def published_files(tag_name):
    """The names of the release's files; None when there is no release."""
    url, slug = forge()
    status, body = read(f"{url}/api/v1/repos/{slug}/releases/tags/{tag_name}")
    if status == 404:
        return None
    if status != 200:
        refuse(f"{url} answered {status} for the release {tag_name}")
    return [asset["name"] for asset in json.loads(body)["assets"]]


def compare_published(tag_name, path):
    url, slug = forge()
    status, body = read(f"{url}/{slug}/releases/download/{tag_name}/{path.name}")
    if status != 200:
        refuse(f"{url} answered {status} for {path.name}")
    if body != path.read_bytes():
        refuse(f"{path.name} on the forge is not the one in dist/; release the next version")


def package_release(version, publish=False):
    if parse_version(version) is None:
        refuse(f"{version} is not X.Y.Z")
    tag_name = f"v{version}"
    if run("git", "cat-file", "-t", tag_name, check=False) != "tag":
        refuse(f"{tag_name} is not an annotated tag")
    # Subject and body, not `contents`: that has a signed tag's signature too.
    highlights = run("git", "tag", "-l", "--format=%(contents:subject)%0a%0a%(contents:body)", tag_name)
    if not highlights.strip():
        refuse(f"{tag_name} has an empty tag message")

    if publish:
        check_forge()
        check_forge_tag(tag_name)

    dist = ROOT / "dist"
    tag_sha = run("git", "rev-parse", f"refs/tags/{tag_name}")
    if dist_holds(dist, tag_name, tag_sha):
        print(f"release: dist/ holds {tag_name} already (remove it to build again)", flush=True)
    else:
        build_dist(version, tag_name, highlights, dist)
        (dist / "TAG").write_text(tag_sha + "\n")

    if publish:
        publish_release(version, tag_name, dist)


def build_dist(version, tag_name, highlights, dist):
    worktree = ROOT / ".worktrees" / f"release-{tag_name}"
    if worktree.exists():
        run("git", "worktree", "remove", "--force", str(worktree))
    worktree.parent.mkdir(parents=True, exist_ok=True)
    run("git", "worktree", "add", "--detach", str(worktree), tag_name)
    try:
        print(f"release: building macOS Metal binary for {tag_name}...", flush=True)
        run("zig", "build", "-Dmetal=true", "-Doptimize=ReleaseSafe", cwd=worktree)
        print(f"release: building Linux x86-64 CPU binary for {tag_name}...", flush=True)
        run(
            "zig",
            "build",
            "-Dmetal=false",
            "-Doptimize=ReleaseSafe",
            f"-Dtarget={LINUX_TARGET}",
            f"-Dcpu={LINUX_CPU}",
            "--prefix",
            "zig-out/linux",
            cwd=worktree,
        )

        mac_bin = worktree / "zig-out" / "bin" / "nuclis"
        linux_bin = worktree / "zig-out" / "linux" / "bin" / "nuclis"
        expected = f"nuclis {version}"
        reported = run(str(mac_bin), "--version", cwd=worktree)
        if reported != expected:
            refuse(f"macOS binary reports {reported!r}, want {expected!r}")
        if expected.encode() not in linux_bin.read_bytes():
            refuse(f"Linux binary does not carry {expected!r}")

        if dist.exists():
            shutil.rmtree(dist)
        dist.mkdir(parents=True)

        tar_env = os.environ.copy()
        tar_env["COPYFILE_DISABLE"] = "1"
        for suffix, binary in (("aarch64-macos", mac_bin), ("x86_64-linux", linux_bin)):
            stem = f"nuclis-{tag_name}-{suffix}"
            stage = dist / stem
            stage.mkdir()
            shutil.copy2(binary, stage / "nuclis")
            for doc in ("README.md", "THIRD_PARTY_NOTICES.md", "LICENSE"):
                src = worktree / doc
                if src.is_file():
                    shutil.copy2(src, stage / doc)
            run("tar", "--no-xattrs", "-czf", f"{stem}.tar.gz", stem, cwd=dist, env=tar_env)
            shutil.rmtree(stage)

        run(
            "git",
            "archive",
            "--format=tar.gz",
            f"--prefix=nuclis-{tag_name}-src/",
            "-o",
            str(dist / f"nuclis-{tag_name}-src.tar.gz"),
            tag_name,
        )
        tarballs = [dist / name for name in asset_names(tag_name) if name.endswith(".tar.gz")]
        sums_path = dist / "SHA256SUMS"
        sums_text = format_sha256sums(tarballs)
        sums_path.write_text(sums_text)
        notes_path = dist / "notes.md"
        notes_path.write_text(compose_notes(highlights, notes_text(tag_name)))
        print(f"release: packaged {tag_name} into dist/:\n{sums_text.rstrip()}", flush=True)
    finally:
        run("git", "worktree", "remove", "--force", str(worktree), check=False)


def publish_release(version, tag_name, dist):
    print(f"release: publishing; if it stops, finish with `release.py package {version} --publish`", flush=True)
    url, slug = forge()
    # forgejo-cli prefers the variable to the git config: the writes go where the reads do.
    env = os.environ | {"FORGEJO_URL": url}
    assets = [dist / name for name in asset_names(tag_name)]
    present = published_files(tag_name)
    if present is None:
        title = ["--name", f"nuclis {tag_name}", "--body-file", str(dist / "notes.md")]
        kind = ["--prerelease"] if is_prerelease(version) else []
        run("forgejo-cli", "release", "create", tag_name, "--repo", slug, *title, *kind, env=env)
        present = []
    for path in assets:
        if path.name in present:
            compare_published(tag_name, path)
    for path in assets:
        if path.name not in present:
            run("forgejo-cli", "release", "upload", tag_name, str(path), "--repo", slug, env=env)
    for path in assets:
        compare_published(tag_name, path)
    print(f"release: published {tag_name}: {url}/{slug}/releases/tag/{tag_name}", flush=True)


def package(args):
    package_release(args.version, publish=args.publish)


def tag(args):
    version = args.version
    wanted = parse_version(version)
    if wanted is None:
        refuse(f"{version} is not X.Y.Z")
    fetch()
    if run("git", "status", "--porcelain"):
        refuse("the working tree has changes")
    if run("git", "branch", "--show-current") != "main":
        refuse("not on main")
    if run("git", "rev-parse", "HEAD") != run("git", "rev-parse", "origin/main"):
        refuse("main is not origin/main (git pull)")
    prev = last_tag()
    current = parse_version(prev.lstrip("v"))
    if current is None or wanted is None or wanted <= current:
        refuse(f"{version} is not above the last tag {prev}")
    path = highlights_path(version)
    if not path.is_file() or not path.read_text().strip():
        refuse(f"no highlights in {path.relative_to(ROOT)}")
    if run("git", "tag", "-l", f"v{version}") or run("git", "ls-remote", "--tags", "origin", f"refs/tags/v{version}"):
        refuse(f"v{version} exists")
    if not args.no_publish:
        check_forge()
    run("git", "tag", "-a", f"v{version}", "-F", str(path))
    run("git", "push", "origin", f"v{version}")
    package_release(version, publish=not args.no_publish)


# ---- self-test ---------------------------------------------------------------


class SelfTest(unittest.TestCase):
    def test_parse_log_keeps_a_last_commit_without_body(self):
        log = "feat: a\x1fwhy\nmore\x1e\nchore(release): v1.0.0\x1f\x1e".strip()
        self.assertEqual(parse_log(log), [("feat: a", "why\nmore"), ("chore(release): v1.0.0", "")])

    def test_parse_version(self):
        self.assertEqual(parse_version("0.6.0"), (0, 6, 0))
        self.assertEqual(parse_version("1.2.3-rc1"), (1, 2, 3))
        self.assertIsNone(parse_version("v0.6.0"))

    def test_suggest_version(self):
        self.assertEqual(suggest_version((0, 6, 0), ["fix(metal): a race", "docs: a page"]), (0, 6, 1))
        self.assertEqual(suggest_version((0, 6, 0), ["feat(agent): a tool"]), (0, 7, 0))
        self.assertEqual(suggest_version((0, 6, 0), ["refactor!: the API"]), (0, 7, 0))
        self.assertEqual(suggest_version((1, 2, 3), ["feat: x", "fix!: y"]), (2, 0, 0))
        self.assertEqual(suggest_version((1, 2, 3), ["feat: x"]), (1, 3, 0))

    def test_what_and_why(self):
        body = "<!-- the template's note -->\n## What and why\n\nThe first\nparagraph.\n\nThe second.\n\n## Evidence\n\n- x\n"
        self.assertEqual(what_and_why(body), "The first paragraph.")
        self.assertEqual(what_and_why("Plain description.\n\nMore."), "Plain description.")
        self.assertEqual(what_and_why(""), "")

    def test_what_and_why_reads_a_commit_record(self):
        body = "What and why\n\n- A fix\n  in two lines.\n- Another.\n\nEvidence\n\n- tests\n"
        self.assertEqual(what_and_why(body), "- A fix in two lines. - Another.")

    def test_grouped(self):
        text = grouped(["fix(cli): a", "feat!: b", "chore(release): v0.7.0", "wip c", "feat(x): d"])
        self.assertEqual(
            text,
            "### Features\n\n- feat!: b **(breaking)**\n- feat(x): d\n\n### Fixes\n\n- fix(cli): a\n\n### Other\n\n- wip c",
        )

    def test_packaging_helpers(self):
        self.assertEqual(
            asset_names("v1.0.0"),
            (
                "nuclis-v1.0.0-aarch64-macos.tar.gz",
                "nuclis-v1.0.0-x86_64-linux.tar.gz",
                "nuclis-v1.0.0-src.tar.gz",
                "SHA256SUMS",
            ),
        )
        self.assertFalse(is_prerelease("1.0.0"))
        self.assertTrue(is_prerelease("1.0.0-rc1"))
        self.assertEqual(
            compose_notes("Hi.\n", "## Changes\n- a", "---\nfoot"), "Hi.\n\n## Changes\n- a\n\n---\nfoot\n"
        )

    def test_dist_holds_only_this_tags_files(self):
        with tempfile.TemporaryDirectory() as work:
            dist = pathlib.Path(work)
            tarballs = [dist / name for name in asset_names("v1.0.0") if name.endswith(".tar.gz")]
            for path in tarballs:
                path.write_bytes(path.name.encode())
            (dist / "SHA256SUMS").write_text(format_sha256sums(tarballs))
            (dist / "notes.md").write_text("notes\n")
            self.assertFalse(dist_holds(dist, "v1.0.0", "abc"))
            (dist / "TAG").write_text("abc\n")
            self.assertTrue(dist_holds(dist, "v1.0.0", "abc"))
            self.assertFalse(dist_holds(dist, "v1.0.0", "def"))
            self.assertFalse(dist_holds(dist, "v1.0.1", "abc"))
            tarballs[0].write_bytes(b"damaged")
            self.assertFalse(dist_holds(dist, "v1.0.0", "abc"))

    def test_forge_tag_sha(self):
        refs = [
            {"ref": "refs/tags/v1.0.0-rc1", "object": {"sha": "a"}},
            {"ref": "refs/tags/v1.0.0", "object": {"sha": "b"}},
        ]
        self.assertEqual(forge_tag_sha(refs, "v1.0.0"), "b")
        self.assertEqual(forge_tag_sha(refs[1], "v1.0.0"), "b")
        self.assertIsNone(forge_tag_sha(refs[:1], "v1.0.0"))


def main():
    if "--self-test" in sys.argv:
        sys.argv = sys.argv[:1]
        unittest.main(module=__name__, verbosity=1)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=pathlib.Path, help="the repository to act on (default: the one this script is in)")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("draft", help="what merged since the last tag, for the highlights")
    d.add_argument("--since", help="the tag to start from (default: the last one)")
    d.set_defaults(fn=draft)
    t = sub.add_parser("tag", help="create & push the annotated tag on main, package dist/, and publish")
    t.add_argument("version")
    t.add_argument("--no-publish", action="store_true", help="push the tag and package dist/, but upload nothing")
    t.set_defaults(fn=tag)
    p = sub.add_parser("package", help="build & package an existing tag into dist/ (and optionally publish)")
    p.add_argument("version")
    p.add_argument("--publish", action="store_true", help="publish dist/, or finish publishing it")
    p.set_defaults(fn=package)
    n = sub.add_parser("notes", help="the release notes' list of changes, from the previous tag to TAG")
    n.add_argument("tag")
    n.set_defaults(fn=notes)
    args = ap.parse_args()
    if args.root:
        global ROOT
        ROOT = args.root.resolve()
    args.fn(args)


if __name__ == "__main__":
    main()
