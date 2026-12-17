"""Where the main checkout is: linked worktrees share its caches and downloads."""

from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main_root() -> Path:
    """The main checkout's root, or this tree's own outside a git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ROOT
    return Path(result.stdout.strip()).parent
