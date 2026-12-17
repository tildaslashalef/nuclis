//! `cli/chat/tui.zig` — the terminal surface of `nuclis agent`, as a module of
//! the executable rather than a package (docs/spec.md § Decisions). The rule
//! that defines it: **this module imports nothing from `inference`**. It knows
//! about rows, cells, keys, colours, and escape sequences; it knows nothing
//! about tokens, sessions, models, or prompts. `cli/chat/root.zig` owns those
//! and drives the surface.
//!
//! What lives here:
//!
//! | Module | Role |
//! | --- | --- |
//! | `terminal` | the terminal lease: raw mode, kitty keys, bracketed paste, size |
//! | `screen` | the live region: repaint, insertion above it, cursor geometry |
//! | `editor` | the prompt buffer: word wrap, paste chips, history, layout |
//! | `event` | the typed events a turn is made of: the producer/consumer seam |
//! | `transcript` | blocks built from events; each closed one written once |
//! | `status` | the instrumented bar, as a value with a pure `paint` |
//! | `choice` | an inline list with a selection: completion |
//! | `picker` | the chooser: search, current mark, option rows, confirmation |
//! | `fuzzy` | the matcher completion and the pickers share |
//! | `keys` | pure decoding of input bytes into `Key` values |
//! | `view` | display width, wrapping, escape-aware truncation, control-byte sanitization |
//! | `markdown` | small markdown into pre-styled, pre-wrapped rows |
//! | `graphemes` | grapheme clusters and their display width |
//! | `highlight` | the heuristic code highlighter `markdown` calls |
//! | `diff` | a change as structured rows, side by side or unified |
//! | `graphics` | inline image previews through the kitty graphics protocol |
//! | `banner` | the welcome: wordmark and what the session runs with |
//! | `theme` | named palettes behind a semantic style enum |
//! | `style` | the same palette applied to one-shot command reports |
//!
//! Only `terminal` touches the OS (termios, `poll`, the window-size ioctl);
//! `screen` writes to a plain `std.Io.Writer` and everything else is a value
//! type over an allocator, which is what makes the golden tests possible
//! without a TTY — including the tests that pin the escape stream itself.
//!
//! All but `event`, `transcript`, `status`, and `diff` live in the `term`
//! package and are re-exported here; `event` and `diff` are the `agent`
//! package's, which emits them.
//!
//! Zig note. A file that only re-exports is the module's public face:
//! importers say `tui.view.lines(...)` instead of reaching into a file path,
//! and the `test` block below pulls every file's tests into `zig build test`
//! (Zig only compiles what is referenced, so an unreferenced file's tests
//! would silently never run).
const term = @import("term");

pub const terminal = term.terminal;
pub const screen = term.screen;
pub const editor = term.editor;
pub const transcript = @import("transcript.zig");
pub const status = @import("status.zig");
pub const choice = term.choice;
pub const picker = term.picker;
pub const fuzzy = term.fuzzy;
pub const event = @import("agent").event;
pub const keys = term.keys;
pub const view = term.view;
pub const graphemes = term.graphemes;
pub const markdown = term.markdown;
pub const highlight = term.highlight;
pub const diff = @import("agent").diff;
pub const graphics = term.graphics;
pub const theme = term.theme;
pub const style = term.style;
pub const banner = term.banner;

// The `term` and `agent` packages run their own tests; only the files still
// here are listed.
test {
    _ = transcript;
    _ = status;
}
