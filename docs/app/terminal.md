<!-- kind: reference -->
# The terminal toolkit

`term/` is the bottom of the application stack: raw-mode input, the live
region the chat repaints, Unicode width, the markdown and syntax renderer,
the prompt editor, the pickers, and the command-output kit every command's
text report goes through. It knows nothing about models, tokens, sessions,
or HTTP; the chat screen that drives it is in [cli.md](cli.md), the agent
it shows in [agent.md](agent.md), and the server's use of it (request-log
and error lines) in [server.md](server.md).

## Where it sits

- **Imports of ours: none.** The root `build.zig` creates `term_mod` from
  `term/root.zig` with only `fixtures` (tests) and `build_options` (the
  panic-hook switch), so an `@import("app")` or `@import("inference")` here
  fails to compile. `make check` additionally refuses any
  `inference.(models|audio|vision|families).` name under `term/`.
- **Imported by** `server/` (`text.printable` for request-log lines, the
  `ui` kit and `ui.values` for its startup and log output, `panic_hook`)
  and `cli/` (every command's report, the chat surface,
  the model checklist). `agent/` never imports it: the agent emits events,
  and `cli/chat/` turns them into rows.
- `link_libc = true`: `terminal.zig` calls termios, `poll`, and `ioctl`
  through `std.posix`, and Linux links no libc unless asked.
- One test compilation unit: `term/root.zig`'s `test` block references
  every file, and `zig build test` / `zig build check` build it alone.

## Code map

| File | Holds | Key symbols |
| --- | --- | --- |
| `term/terminal.zig` | the POSIX terminal lease, OSC helpers, turn-end notifications | `Terminal` (`init`, `deinit`, `acquire`, `release`, `read`, `size`, `cursorPosition`, `copy`, `notify`), `emergencyRestore`, `restoreOnTermination`, `findCursorReport`, `editExternally`, `notification`, `shouldNotify` |
| `term/keys.zig` | pure decoding of raw input, legacy bytes and the kitty protocol | `Key`, `Decoded`, `next`, `loneEscape`, `reportedInterrupt` |
| `term/screen.zig` | the live region: the only file that writes a cursor-movement escape | `Screen` (`paint`, `paintFrom`, `paintWith`, `insertAbove`, `canReplace`, `replaceAbove`, `resized`, `finish`, `slack`), `Row`, `Cursor`, `Caps.detect` |
| `term/view.zig` | width, wrapping, and sanitizing of text into rows | `width`, `Wrap`, `lines`, `wrapStyled`, `fit`, `styledWidth`, `safe`, `expandTabs` |
| `term/graphemes.zig` | UAX #29 cluster boundaries and the cell-width policy | `clusterNext`, `clusterPrev`, `clusterWidth`, `width`, `Iterator`, `decode` |
| `term/graphemes_table.zig` | the generated Unicode 17.0.0 property intervals | `Props`, `Interval` |
| `term/markdown.zig` | streaming markdown to pre-styled, pre-wrapped rows | `split`, `Split`, `Carry`, `render`, `renderFrom`, `firstPlainLine` |
| `term/highlight.zig` | heuristic line-at-a-time syntax colouring for fenced code | `Language`, `detect`, `State`, `line` |
| `term/editor.zig` | the prompt editor: buffer, cursor, paste and attachment chips, history | `Editor` (`handleKey`, `insert`, `layout`, `attachImage`, `attachAudio`, `attachFile`, `setNote`, `remember`, `seedHistory`), `Chip`, `Attachment`, `Probe`, `Action`, `max_input` |
| `term/choice.zig` | the inline completion list (`/command`, `@path`) | `Choice` (`set`, `move`, `current`, `layout`) |
| `term/picker.zig` | the searchable chooser with options and in-place confirmation | `Picker` (`open`, `handle`, `setOptions`, `setNote`, `confirm`, `chosen`, `layout`), `Item`, `Option`, `Action` |
| `term/checklist.zig` | the grouped multi-select list with a free-space footer | `State`, `Item`, `Outcome`, `handleKey`, `render`, `run` |
| `term/fuzzy.zig` | the one fuzzy matcher, shared by `@path` and every picker | `score` |
| `term/theme.zig` | palettes, semantic styles, colour levels, glyph sets | `Theme` (`detect`, `detectNamed`, `paint`, `glyphs`), `Style`, `Palette`, `Name`, `Glyphs`, `GlyphSet` |
| `term/style.zig` | the theme applied to one-shot reports | `Style` |
| `term/graphics.zig` | inline image previews over the kitty graphics protocol | `enabled`, `box`, `scaleDown`, `sequence` |
| `term/banner.zig` | the welcome rows above the first prompt | `Info`, `rows`, `shortened` |
| `term/text.zig` | comptime repetition and the log/terminal sanitizer | `repeat`, `printable` |
| `term/ui.zig`, `term/ui/` | the command-output kit | `Ui` (`detect`, `forJson`), `blocks`, `table`, `values`, `text.clean`, `Step`, `style.Role` |
| `term/panic_hook.zig` | deliberate panics for a `-Dpanic-hook=true` test build | `at` |
| `term/fuzz.zig` | the fuzz tests' byte source and seed-corpus encoding | `bytes`, `corpus` |

## Contracts and invariants

### The terminal lease

`Terminal.init` refuses with `error.ChatRequiresTerminal` unless stdin
and stdout are both TTYs, then switches to raw mode (no echo, no
canonical input, no signals from keys, no flow control) and enables the
kitty keyboard protocol's disambiguate level (`CSI > 1 u`, so Shift+Enter
is reportable), bracketed paste (`CSI ? 2004 h`), and focus reports
(`CSI ? 1004 h`). It never uses the alternate screen.

The lease is given back on every way out, and the restore also ends a
synchronized frame and resets the scroll region, both of which a failure
mid-paint leaves set:

- `deinit` is idempotent, so a `defer` right after `init` covers startup
  failures and an earlier explicit call can order teardown.
- `emergencyRestore` uses only `write` and `tcsetattr`
  (async-signal-safe) and runs from the executable's panic handler.
- `restoreOnTermination` installs `SIGTERM`/`SIGHUP` handlers that
  restore and then re-raise with the default action, since a model step
  can hold the loop for seconds.
- `release`/`acquire` hand the terminal to a child (`editExternally`, an
  external `$EDITOR`) and take it back.

`size` clamps the window to 8–200 rows and 20–400 columns. A finished
turn that ran long while the window was unfocused can send an OSC 9
notification (`notification`, `shouldNotify`); `NUCLIS_NO_NOTIFY` or a
`dumb` `TERM` turns it off.

### Keys

`keys.next` consumes one key from the front of a buffer and always at
least one byte; an incomplete UTF-8 or escape sequence at the end is
reported so the caller waits for more bytes. Both legacy bytes and kitty
`CSI code ; modifiers u` reports decode to the same `Key` union.

### The live region

`Screen` writes to a plain `std.Io.Writer`, never allocates, and is the
only code that moves the cursor. Completed turns are written once into the
terminal's own scrollback and never repainted; only the region under them
(the streaming block, the editor, the status bar) is.

- `paint`/`paintFrom` rewrite the region in place inside synchronized
  output (`CSI ? 2026 h/l`), from the first changed row.
- `paintWith` puts rows that closed since the last frame above the region
  in the same frame, so a row leaving the region for the transcript moves
  nothing.
- `insertAbove` first opens blank rows under a shrunken region with `IL`;
  once the region ends on the last row it narrows the scrolling region
  (`DECSTBM`, top margin row 1 so scrolled-off rows reach the scrollback)
  and scrolls only the rows above.
- `replaceAbove` rewrites the last rows above the region (a fold toggle,
  a resize) only when `canReplace` says they are all still on screen.
- `resized` rebuilds the geometry from the row the terminal reports the
  cursor on, walking back the lines a reflow made of each written row from
  a 512-row width ledger (`Screen.ledger_rows`).

`Caps.detect` turns both capabilities on by default; a `dumb` or unset
`TERM` turns both off, and `NUCLIS_NO_SCROLL_REGION` forces the cursor-up
rewrite fallback. A `Row` is plain text written through `view.safe` unless
it is `raw` (markdown output that carries its own SGR and was already
sanitized). A code row paints its band with erase-to-end, never padding,
so a selection copies only the code and a reflow wraps nothing.

### Text, width, and untrusted bytes

Every byte from a model, a tool, a file, or the Hub is data. `view.safe`
and the markdown renderer drop C0 controls and the UTF-8 encoded C1
controls (`U+0080`–`U+009F`); tabs expand to the next four-cell stop;
`ui.text.clean` does the same for the command kit; `text.printable`
replaces anything that could steer a terminal or break JSON with `?` for
log lines. Model-supplied ANSI can never reach stdout.

Width and line breaking work in grapheme clusters, never code points or
bytes. `graphemes.clusterWidth` is the one policy: VS15 makes a cluster
one cell; an emoji-presentation cluster, a skin-tone modifier, or a
regional-indicator pair is two; otherwise the cluster sums its code
points, with combining marks, joiners, variation selectors, Hangul V/T
jamo, and default-ignorables zero and East Asian Ambiguous one. The
property data is `graphemes_table.zig`, generated from a pinned UCD by
`scripts/fixtures/grapheme-table.py`; only `graphemes.zig` reads it.

`view.Wrap` has two modes: `.word` (break at the last space that fits) for
anything read, `.character` only for rows truncated to one line anyway
(the status bar, the key hint). No row is ever wider than the width asked
for, whatever the input.

### Markdown and streaming

`markdown.split(text, carry)` returns the prefix whose rendering can no
longer change and the open tail; `renderFrom` renders that prefix and
returns a `Carry` (the fence it stopped in, with the highlighter's
`State`) for the next prefix. A blank line ends any block; a heading,
rule, quote, list item, or closing fence ends one at its newline; a
paragraph, table, or open fence stays open. The invariant: the rows of
the rendered prefixes, joined, are exactly the rows of one render of the
whole. That is what lets a streaming answer reach the scrollback line by
line, rendered once per block rather than once per token. An http(s)
link becomes an OSC 8 hyperlink; a code block carries no box glyphs, only
a caption row and the block background. `highlight.line` is a readability
aid (keywords, strings, comments, numbers for `Language`'s eight values),
not a parser.

### The editor and the pickers

`Editor` owns its buffer, chips, attachments, draft, and history through
one allocator; `layout` borrows a short-lived allocator for the rows of
one frame. `handleKey` returns an `Action` instead of mutating shared
state. The input holds at most `editor.max_input` (128 KiB): past it a
paste stops growing and is refused at its end marker. A long paste
becomes a chip over the buffer, never a copy; a dropped path is asked of
the caller's `Probe`, so the editor never touches the file system and an
image, an audio clip, or a text file becomes an `[image #N]`,
`[audio #N]`, or `[file …]` chip. A name with spaces is written
`@"my shot.png"` (what completion inserts, `atWord`), or escaped as a
terminal drops it (`my\ shot.png`); an image or clip accepted from the
`@path` list becomes its chip at once, a typed one at Enter.

`Choice` (completion), `Picker` (search, options, `confirm`), and the
checklist all copy the strings they are given, so callers may build them
from a frame arena; `fuzzy.score` ranks every search the same way.
`Choice` and `Picker` render inside the live region. `checklist.run` is
the exception: it takes the alternate screen through its own stdout
writer, so a caller flushes its buffered output first. `checklist.State`
totals the ticked items' `bytes_to_fetch` (saturating) against
`free_bytes`; `nuclis model pull --full-catalogue` opens it
([cli.md](cli.md)).

### Colour, glyphs, and the command-output kit

Three layers in `theme.zig`: a `Palette` (named colours, each with a
24-bit value and its 256-colour approximation; `Name` lists one,
`gruvbox-dark`, selected by `agent.theme`), a semantic `Style` enum whose
roles a theme never changes (so a theme changes colour, never layout), and
a level (truecolor, 256, the sixteen ANSI colours, or attributes only).
Every SGR string is composed at compile time, so `Theme.paint` is a table
lookup. `NO_COLOR`, a `dumb` or unknown `TERM`, a pipe, and `--json` turn
colour off; the bytes are otherwise identical. Glyphs are a separate
axis: every decoration is named in `Glyphs` with a Unicode and an ASCII
table, the ASCII one chosen when no locale variable claims UTF-8 or
`NUCLIS_ASCII` is set. Layout measures a glyph with `view.width`.

The command-output kit (`term/ui.zig` and `term/ui/`) is how every
command's text report looks the same: `blocks` (header, aligned detail
sections, the plan before a download or write, status and result lines,
the run summary), `table` (natural widths; on a narrow terminal optional
columns drop first, then truncatable ones shrink; identifier columns are
never cut), `values` (one formatter each for counts, decimal sizes,
durations, percentages, times), and `Step` (one live progress line on
stderr, timestamped lines off a terminal; its write errors never fail the
command). A command takes a `Ui` from `Ui.detect` on the stream it writes;
`Ui.plain` is the uncoloured, unbounded form the tests pin. Human and
JSON output render from the same result values; the kit only renders.

### Previews

`graphics.enabled` says whether the terminal draws kitty graphics (by
`TERM_PROGRAM`, `TERM`, `KITTY_WINDOW_ID`, or Ghostty's variable; never
under `TMUX`; `NUCLIS_NO_PREVIEW` disables it). `sequence` builds one
direct transmission (`f=24`, base64 in 4096-byte chunks) placed with the
cursor kept; the caller reserves the rows and carries the sequence as one
raw row. Previews are never in a golden test.

## How it is verified

- **Unit tests beside the source**, with `std.testing.allocator` and no
  TTY: `screen.zig` pins every escape stream (synchronized frames,
  insertion with and without a scrolling region, slack rows, folds,
  resize and reflow walks, `finish`); `terminal.zig` covers notification
  text, OSC 52 and OSC 9 framing, cursor-report parsing, and an
  external-editor round trip; `view.zig` covers wrapping, C1 controls,
  tabs, and OSC zero width; `editor.zig` drives chips, history, and the
  `max_input` boundary by keys; `markdown.zig` streams documents byte by
  byte and counts renders; `checklist.zig` and the `ui/` files pin rows
  with `Ui.plain`.
- **Unicode conformance:** `graphemes.zig` runs the Unicode project's
  `term/fixtures/GraphemeBreakTest.txt` (17.0.0) through the same iterator
  the editor and the wrapper use.
- **Fuzz tests**, drawn through `term/fuzz.zig`: `fuzz keys` (any input
  decodes key by key, each key consuming at least one byte) and
  `fuzz markdown` (any text renders at any width with no control byte and
  no row past the edge). `zig build test` runs their seed corpora as
  ordinary cases; `make fuzz TARGET=keys` runs one under the fuzzer.
- **Screenshots:** `make shot ARGS='<steps>'` (`scripts/app/tui-shot.py`)
  drives a freshly built `nuclis agent` in a Rex terminal pinned to a size
  and fixed colours, and writes `.txt`, `.ansi`, `.tagged.txt`, and
  `.html` captures under `.zig-cache/tui/`. Any change to the chat surface
  cites its captures; `make check` runs the harness's
  self-test. See [guide/development.md](../guide/development.md).
- **Panic restore:** a `zig build -Dpanic-hook=true` build with
  `NUCLIS_PANIC_HOOK=terminal` panics right after the lease is taken, so a
  check can watch `emergencyRestore` put the terminal back.

## Key decisions

- **No alternate screen for the chat.** Scrolling, search, selection, and
  copy stay the terminal's, and the conversation survives exit; the price
  is that a printed row can be rewritten only while it is still on screen.
- **One module owns movement.** Everything else produces `Row`s, so the
  geometry is testable as an escape stream.
- **Grapheme clusters, from a generated table.** No dependency for one
  table; the data layer is replaceable behind `graphemes.zig`.
- **Prefix-stable markdown.** Rendering a closed prefix yields a prefix of
  rendering the whole, so streaming never shifts text already shown.
- **Pure components, `Action` results.** Editor, picker, and checklist
  return what a key meant; the caller decides what it does.
- **Styling is an explicit value.** `Theme`, `style.Style`, and `Ui` are
  passed like an allocator; no global decides whether output is coloured.
- **Colour and glyphs are independent axes.** `NO_COLOR` keeps Unicode;
  an ASCII locale keeps colour.
