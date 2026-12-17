//! The terminal toolkit and command-output kit: styling, layout, input, and
//! the renderers that turn result types into human-readable and
//! machine-readable output.
//!
//! It sits at the bottom of the application stack and imports nothing of
//! nuclis's own packages, so `server` and `cli` can both build on it. Wiring
//! lives in the root `build.zig`; a new import here breaks that rule.

pub const banner = @import("banner.zig");
pub const checklist = @import("checklist.zig");
pub const choice = @import("choice.zig");
pub const editor = @import("editor.zig");
pub const fuzzy = @import("fuzzy.zig");
pub const graphemes = @import("graphemes.zig");
pub const graphemes_table = @import("graphemes_table.zig");
pub const graphics = @import("graphics.zig");
pub const highlight = @import("highlight.zig");
pub const keys = @import("keys.zig");
pub const markdown = @import("markdown.zig");
pub const picker = @import("picker.zig");
pub const screen = @import("screen.zig");
pub const style = @import("style.zig");
pub const terminal = @import("terminal.zig");
pub const theme = @import("theme.zig");
pub const view = @import("view.zig");
pub const ui = @import("ui.zig");
pub const text = @import("text.zig");
pub const panic_hook = @import("panic_hook.zig");
pub const fuzz = @import("fuzz.zig");

test {
    _ = banner;
    _ = checklist;
    _ = choice;
    _ = editor;
    _ = fuzzy;
    _ = graphemes;
    _ = graphemes_table;
    _ = graphics;
    _ = highlight;
    _ = keys;
    _ = markdown;
    _ = picker;
    _ = screen;
    _ = style;
    _ = terminal;
    _ = theme;
    _ = view;
    _ = ui;
    _ = text;
    _ = panic_hook;
    _ = fuzz;
}
