#!/usr/bin/env python3
"""Fetch WikiText-2's raw test split, the perplexity gates' text.

The manifest (`fixtures/corpora/wikitext-2.json`) names the archive's URL,
the member to take from it, the file it becomes, and that file's SHA-256.
The text is never committed; nuclis-verify runs

    python3 scripts/fixtures/eval-corpus.py fetch

when a selected perplexity gate needs it and it is absent. A file already in
place with the pinned digest is kept without a download; otherwise the
archive is downloaded, the one member read from it, and the file written
only when its digest is the pinned one. It goes into the main checkout's
`.zig-cache/data/eval/`, so worktrees share one download. Standard library
only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import urllib.request
import zipfile
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "lib"))
import checkout  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "fixtures/corpora/wikitext-2.json"
# In the main checkout, so worktrees share one download.
OUT = checkout.main_root() / ".zig-cache/data/eval"
USER_AGENT = "nuclis-eval-corpus/1"
# The member is about 1.3 MB; anything far larger is not the pinned file.
MAX_MEMBER_BYTES = 64 << 20


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: pathlib.Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, path.open("wb") as f:  # noqa: S310 - pinned https URL
        while chunk := response.read(1 << 20):
            f.write(chunk)


def fetch(manifest: dict[str, Any], out: pathlib.Path) -> int:
    """Puts the pinned file under `out`; 0 when it is there and verified, else 1."""
    target = out / manifest["file"]
    want = manifest["sha256"]
    if target.is_file():
        if sha256_file(target) == want:
            print(f"{target}: present and verified", file=sys.stderr)
            return 0
        print(f"{target}: digest differs, fetching again", file=sys.stderr)
    out.mkdir(parents=True, exist_ok=True)
    print(f"fetching {manifest['url']}", file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=out, prefix=".fetch-") as scratch:
        archive = pathlib.Path(scratch) / "archive.zip"
        download(manifest["url"], archive)
        with zipfile.ZipFile(archive) as zf:
            try:
                info = zf.getinfo(manifest["member"])
            except KeyError:
                print(f"{manifest['member']} is not in the archive", file=sys.stderr)
                return 1
            if info.file_size > MAX_MEMBER_BYTES:
                print(f"{manifest['member']}: {info.file_size} bytes, more than the pinned file", file=sys.stderr)
                return 1
            data = zf.read(info)
        got = hashlib.sha256(data).hexdigest()
        if got != want:
            print(f"{manifest['member']}: SHA-256 {got} is not the pinned {want}; refused", file=sys.stderr)
            return 1
        partial = pathlib.Path(scratch) / "member"
        partial.write_bytes(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial.replace(target)
    print(f"{target}: fetched and verified", file=sys.stderr)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="fetch", choices=["fetch"])
    parser.add_argument(
        "--out", type=pathlib.Path, default=OUT, help="where the text goes (default .zig-cache/data/eval)"
    )
    args = parser.parse_args()
    manifest: dict[str, Any] = json.loads(MANIFEST.read_text())
    return fetch(manifest, args.out)


if __name__ == "__main__":
    sys.exit(main())
