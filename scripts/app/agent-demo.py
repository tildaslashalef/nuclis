#!/usr/bin/env python3
"""Record the README's GIF: `nuclis agent` with Qwen4 35B-A3B, drafting on, a
256K context and an FP8 KV cache, building a small Go command from one prompt
in an empty folder. `tally` counts lines of code per language and draws a bar
chart in the colors the agent finds on the web; a steering message adds a flag
mid-turn, and the finished command runs on a clone of nuclis itself.

The agent runs on a data root of its own (`HOME_DIR`): the settings below and
a link to the user's models, so no personal setting is recorded. The search
service's address comes from the user's settings, and a recording that shows it,
or a home directory, is refused before it is rendered.

The shell runs in a Rex terminal (rexterm.py, the one the screenshot
harness uses) under this script's `--record` mode: a pty between the
terminal and the shell that writes everything the shell's side prints into
an asciicast v2 file, from the first clear of the screen on. `agg` renders
that to docs/media/agent.gif. vhs's browser terminal stalls the TUI's
frames, so it is not used. Needs the `rex` CLI, Go, agg (`brew install agg`),
and a release build in zig-out/ (or `--binary`). Run from anywhere:
`python3 scripts/app/agent-demo.py`.
"""

import argparse
import codecs
import fcntl
import json
import os
import pathlib
import pty
import re
import select
import struct
import subprocess
import sys
import termios
import time
import tty
import urllib.parse

from rexterm import BACKGROUND, FOREGROUND, PALETTE16, Terminal

ROOT = pathlib.Path(__file__).resolve().parents[2]
NUCLIS = ROOT / "zig-out/bin/nuclis"
WORK = pathlib.Path("/tmp/tally")
SOURCE = pathlib.Path("/tmp/nuclis")  # the clone the finished command counts
CAST = ROOT / ".zig-cache/demo/agent.cast"
GIF = ROOT / "docs/media/agent.gif"
# Wide enough for side-by-side diffs (96), and no wider: a README shows the
# GIF about 850 points across, so fewer columns are larger letters. The font
# size renders it at twice that, sharp on a dense screen.
COLUMNS, ROWS = 100, 30
FONT, FONT_SIZE = "JetBrainsMono Nerd Font Mono,JetBrains Mono,Menlo", "28"
# The recording terminal's own colours, as agg takes them.
THEME = ",".join(c.lstrip("#") for c in (BACKGROUND, FOREGROUND, *PALETTE16))
HOME_DIR = ROOT / ".zig-cache/demo/home"
SETTINGS = {
    "schema_version": 1,
    "engine": {"model": "qwen4-35b-a3b", "ctx_size": 262144, "kv_precision": "fp8_e4m3"},
    "agent": {"think": "low", "thinking_budget": 1024, "web": True, "skills": "off"},
}
TASK = (
    "Build tally, a small Go command run as `./tally [flags] <folder>`: count lines of code per "
    "language, reading files concurrently, and print a bar chart, largest first. Ten common languages are enough, "
    "Zig, Metal, and Objective-C among them; search the web for GitHub's colors and draw each bar "
    "in its own, as a 24-bit ANSI color (decimal r;g;b). "
    "Standard library only, main.go and main_test.go. Build ./tally and try it."
)
STEER = "also add a -top N flag that shows only the N largest"
TERM: Terminal | None = None  # the Rex terminal main() starts


def term() -> Terminal:
    assert TERM is not None, "main() starts the terminal first"
    return TERM


CLEAR = b"\x1b[2J"
ESCAPES = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def record(cast, columns, rows, argv):
    """Runs inside the Rex terminal: `argv` on a pty of a fixed size, whatever
    an app showing the session makes of the terminal's, the keys to it, its output to the terminal and,
    from its first clear of the screen on, to `cast` as asciicast v2."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(argv[0], argv)

    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))
    saved = termios.tcgetattr(0)
    tty.setraw(0)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    start = None
    with open(cast, "w") as out:
        while True:
            try:
                ready, _, _ = select.select([0, fd], [], [])
            except InterruptedError:
                continue
            if fd in ready:
                try:
                    data = os.read(fd, 65536)
                except OSError:
                    data = b""
                if not data:
                    break
                os.write(1, data)
                if start is None and CLEAR in data:
                    data = b"\x1b[H" + data[data.index(CLEAR) :]
                    start = time.monotonic()
                    header = {"version": 2, "width": columns, "height": rows, "timestamp": int(time.time())}
                    header["env"] = {"TERM": "xterm-256color", "SHELL": "/bin/bash"}
                    out.write(json.dumps(header) + "\n")
                if start is not None:
                    text = decoder.decode(data)
                    if text:
                        out.write(json.dumps([round(time.monotonic() - start, 4), "o", text]) + "\n")
                        out.flush()
            if 0 in ready:
                data = os.read(0, 65536)
                if data:
                    os.write(fd, data)
    os.waitpid(pid, 0)
    termios.tcsetattr(0, termios.TCSAFLUSH, saved)


def screen():
    return term().capture("text")


def until(pattern, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if re.search(pattern, screen()):
            return
        time.sleep(0.5)
    sys.exit("agent-demo: %r not seen within %ss" % (pattern, seconds))


def type_text(text, delay=0.02):
    for ch in text:
        term().send_text(ch)
        time.sleep(delay)


def enter():
    term().send_key("enter")


def make_home():
    """The recording's data root: SETTINGS, and the user's models by link."""
    HOME_DIR.mkdir(parents=True, exist_ok=True)
    user = pathlib.Path(os.environ.get("NUCLIS_HOME") or pathlib.Path.home() / ".nuclis")
    url = json.loads((user / "nuclis.json").read_text()).get("web", {}).get("url")
    if not url:
        sys.exit("agent-demo: the demo searches the web; set web.url first")
    (HOME_DIR / "nuclis.json").write_text(json.dumps(SETTINGS | {"web": {"url": url}}, indent=2) + "\n")
    models = HOME_DIR / "models"
    if not models.is_symlink():
        models.symlink_to(user / "models")
    return urllib.parse.urlsplit(url).hostname


def refuse_private(host):
    """Stops before rendering when the cast's text, its escapes removed,
    names the search service or the home directory."""
    events = [json.loads(line) for line in CAST.read_text().splitlines()[1:]]
    text = ESCAPES.sub("", "".join(e[2] for e in events))
    for private in (host, str(pathlib.Path.home())):
        if private in text:
            sys.exit("agent-demo: the recording shows a private name; %s is not rendered" % CAST)


def make_project():
    # An empty repository for the agent, and nuclis's sources to run on.
    subprocess.run(["rm", "-rf", str(WORK), str(SOURCE)], check=True)
    subprocess.run(["git", "init", "-q", str(WORK)], check=True)
    subprocess.run(["git", "clone", "-q", "--shared", str(ROOT), str(SOURCE)], check=True)


def record_session(binary):
    """Types the demo into a Rex terminal, writing CAST."""
    CAST.parent.mkdir(parents=True, exist_ok=True)
    global TERM
    # PS1 is set on bash itself: the /bin/sh in between drops it.
    shell = "%s %s --record %s -- env 'PS1=$ ' bash --norc --noprofile" % (
        sys.executable,
        pathlib.Path(__file__).resolve(),
        CAST,
    )
    env = ["PATH=%s:%s" % (binary.resolve().parent, os.environ.get("PATH", "")), "NUCLIS_HOME=%s" % HOME_DIR]
    TERM = Terminal("nuclis-demo", (COLUMNS, ROWS), shell, WORK, env=env)
    TERM.start()
    time.sleep(1)
    try:
        # Clear inside the recording so the cast starts from a blank screen.
        type_text("clear", 0)
        enter()
        time.sleep(1)
        type_text("nuclis agent")
        enter()
        until(r"○ ready", 180)
        time.sleep(1.5)
        type_text(TASK)
        time.sleep(0.5)
        enter()
        # Steer once the first Go file is on its way, while the turn still runs.
        until(r"Write\(main\.go", 600)
        time.sleep(1)
        type_text(STEER)
        enter()
        time.sleep(10)
        until(r"○ ready", 900)
        time.sleep(4)
        TERM.send_key("ctrl+c")
        time.sleep(1.5)
        # A fresh screen for the ending: the files, the tests, the command.
        type_text("clear", 0)
        enter()
        time.sleep(0.5)
        type_text("ls && go test ./...")
        enter()
        until(r"(?m)^(ok|FAIL)\s", 120)
        time.sleep(1.5)
        type_text("./tally -top 4 %s" % SOURCE)
        enter()
        time.sleep(4)
    finally:
        TERM.stop()


def retime(speed):
    """The cast with the warm-up and the agent's work played `speed` times as
    fast; the typing, the steering message included, and the ending keep
    their pace."""
    lines = CAST.read_text().splitlines()
    out, clock, before, fast = CAST.with_suffix(".timed.cast"), 0.0, 0.0, False
    with open(out, "w") as f:
        f.write(lines[0] + "\n")
        for line in lines[1:]:
            at, kind, text = json.loads(line)
            clock += (at - before) / (speed if fast else 1)
            before = at
            f.write(json.dumps([round(clock, 4), kind, text]) + "\n")
            shown = ESCAPES.sub("", text)
            if "> " + STEER[:4] in shown or "○ ready" in shown:
                fast = False
            elif re.search(r"warming up|step \d+", shown):
                fast = True
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--record", metavar="CAST", help=argparse.SUPPRESS)
    parser.add_argument(
        "--speed", type=float, default=3, help="playback speed of the warm-up and the agent's work (default 3)"
    )
    parser.add_argument("--render", action="store_true", help="render the last recording again, without a new one")
    parser.add_argument("--idle", default="2", help="agg idle-time limit in seconds (default 2)")
    parser.add_argument("--binary", type=pathlib.Path, default=NUCLIS, help="the nuclis to record (default zig-out's)")
    parser.add_argument("--out", type=pathlib.Path, default=GIF, help="the GIF to write (default docs/media/agent.gif)")
    parser.add_argument("--prepare", action="store_true", help="make the scratch project and data root, then stop")
    if "--record" in sys.argv:
        at = sys.argv.index("--record")
        return record(sys.argv[at + 1], COLUMNS, ROWS, sys.argv[sys.argv.index("--", at) + 1 :])
    args = parser.parse_args()

    host = make_home()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not args.render:
        make_project()
        if args.prepare:
            return
        record_session(args.binary)
    refuse_private(host)
    subprocess.run(
        [
            "agg",
            "--idle-time-limit",
            args.idle,
            "--font-family",
            FONT,
            "--font-size",
            FONT_SIZE,
            "--theme",
            THEME,
            "--fps-cap",
            "10",
            "--last-frame-duration",
            "6",
            str(retime(args.speed)),
            str(args.out),
        ],
        check=True,
    )
    print("wrote %s (%.1f MB)" % (args.out, args.out.stat().st_size / 1e6))


if __name__ == "__main__":
    main()
