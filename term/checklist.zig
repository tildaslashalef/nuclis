//! A grouped multi-select checklist: a title, items under group headers,
//! each with a checkbox, a one-line summary, a size, and a status, then a
//! footer that totals what is ticked against the free space. Commands that
//! choose several things to fetch at once open it.
//!
//! `State`, `handleKey`, and `render` are pure, so the rows are pinned by
//! tests with `Ui.plain`; `run` alone touches the terminal. It draws on the
//! alternate screen through its own stdout writer, so a caller flushes its
//! own buffered output before calling it. Item strings are borrowed for the
//! state's life and cleaned (`ui.text.clean`) before they reach a row.
const std = @import("std");
const keys = @import("keys.zig");
const terminal = @import("terminal.zig");
const view = @import("view.zig");
const ui_mod = @import("ui.zig");
const text = ui_mod.text;
const values = ui_mod.values;

pub const Item = struct {
    group: []const u8,
    name: []const u8,
    summary: []const u8,
    size_text: []const u8,
    status_text: []const u8,
    /// True when the item is already present on disk (renders with ok/muted status).
    present: bool = false,
    bytes_to_fetch: u64 = 0,
    ticked: bool = false,
};

pub const State = struct {
    title: []const u8,
    items: []Item,
    cursor: usize = 0,
    /// The first list line shown (group headers count as lines); `run`
    /// keeps it so the cursor stays visible, `render` never moves it.
    scroll: usize = 0,
    free_bytes: ?u64 = null,

    pub fn selectedCount(self: *const State) usize {
        var n: usize = 0;
        for (self.items) |item| n += @intFromBool(item.ticked);
        return n;
    }

    /// Saturates rather than overflowing on absurd sizes.
    pub fn selectedBytes(self: *const State) u64 {
        var total: u64 = 0;
        for (self.items) |item| {
            if (item.ticked) total +|= item.bytes_to_fetch;
        }
        return total;
    }

    pub fn toggle(self: *State) void {
        if (self.cursor >= self.items.len) return;
        self.items[self.cursor].ticked = !self.items[self.cursor].ticked;
    }

    pub fn moveUp(self: *State) void {
        self.cursor = @min(self.cursor, self.items.len -| 1) -| 1;
    }

    pub fn moveDown(self: *State) void {
        self.cursor = @min(self.cursor + 1, self.items.len -| 1);
    }

    /// Moves `scroll` so the cursor is visible in a frame `height` rows tall.
    pub fn ensureVisible(self: *State, height: usize) void {
        self.scroll = visibleTop(self, listRows(height));
    }
};

pub const Outcome = enum { confirmed, cancelled };

/// What one key does: moves, toggles, or ends the checklist.
pub fn handleKey(state: *State, key: keys.Key) ?Outcome {
    switch (key) {
        .up => state.moveUp(),
        .down => state.moveDown(),
        .home => state.cursor = 0,
        .end => state.cursor = state.items.len -| 1,
        .enter => return .confirmed,
        .escape => return .cancelled,
        .ctrl => |c| if (c == 'c') return .cancelled,
        .text => |t| if (t.len == 1) switch (t[0]) {
            'k' => state.moveUp(),
            'j' => state.moveDown(),
            ' ' => state.toggle(),
            'q' => return .cancelled,
            else => {},
        },
        else => {},
    }
    return null;
}

/// Rows the frame spends outside the list: the title and two footer lines.
const chrome_rows = 3;

fn listRows(height: usize) usize {
    return @max(height -| chrome_rows, 1);
}

fn startsGroup(items: []const Item, i: usize) bool {
    return i == 0 or !std.mem.eql(u8, items[i].group, items[i - 1].group);
}

/// The list line item `i` sits on, its group headers counted.
fn lineOf(items: []const Item, i: usize) usize {
    var headers: usize = 0;
    for (0..i + 1) |j| headers += @intFromBool(startsGroup(items, j));
    return i + headers;
}

/// The first list line to show in `rows` lines: `state.scroll`, moved only
/// as far as the cursor (and its group header, on a group's first item)
/// needs.
fn visibleTop(state: *const State, rows: usize) usize {
    const items = state.items;
    if (items.len == 0) return 0;
    const total = lineOf(items, items.len - 1) + 1;
    const cursor = @min(state.cursor, items.len - 1);
    const line = lineOf(items, cursor);
    const want = if (startsGroup(items, cursor)) line - 1 else line;
    var top = @min(state.scroll, total -| rows);
    if (want < top) top = want;
    if (line >= top + rows) top = line + 1 - rows;
    return top;
}

/// Writes the frame as `\n`-ended lines, none wider than `width` cells and
/// at most `max(height, 4)` of them. Allocates only from `arena`.
pub fn render(arena: std.mem.Allocator, state: *const State, width: usize, height: usize, ui: ui_mod.Ui, out: *std.Io.Writer) !void {
    const w = @max(width, 1);
    const g = ui.glyphs;
    var line: std.Io.Writer.Allocating = .init(arena);
    const lw = &line.writer;

    try lw.print("{s}{s} {s}{s}", .{ ui.on(.title), g.mark, try text.clean(arena, state.title), ui.off(.title) });
    try emit(arena, out, &line, w);

    const items = state.items;
    if (items.len == 0) {
        try lw.print("  {s}nothing to list{s}", .{ ui.on(.muted), ui.off(.muted) });
        try emit(arena, out, &line, w);
    } else {
        // Column widths over every item, so scrolling never shifts them.
        var name_max: usize = 0;
        var size_w: usize = 0;
        var status_w: usize = 0;
        for (items) |item| {
            name_max = @max(name_max, text.width(try text.clean(arena, item.name)));
            size_w = @max(size_w, text.width(try text.clean(arena, item.size_text)));
            status_w = @max(status_w, text.width(try text.clean(arena, item.status_text)));
        }
        // "  ▸ [x] " then the columns, two spaces apart.
        const fixed = 8 + 2 + size_w + 2 + status_w;
        const avail = w -| fixed;
        var name_w = if (name_max + 12 <= avail) name_max else @min(name_max, avail / 2);
        var summary_w = avail -| name_w -| 2;
        if (summary_w < 4) {
            summary_w = 0;
            name_w = @min(name_max, avail);
        }

        const rows = listRows(height);
        const top = visibleTop(state, rows);
        var at: usize = 0; // the list line of the next header or item
        for (items, 0..) |item, i| {
            if (at >= top + rows) break;
            if (startsGroup(items, i)) {
                if (at >= top) {
                    try lw.print("{s}{s}{s}", .{ ui.on(.emphasis), try text.clean(arena, item.group), ui.off(.emphasis) });
                    try emit(arena, out, &line, w);
                }
                at += 1;
                if (at >= top + rows) break;
            }
            defer at += 1;
            if (at < top) continue;

            const here = i == state.cursor;
            try lw.writeAll("  ");
            if (here) {
                try lw.print("{s}{s}{s} ", .{ ui.on(.high), g.step, ui.off(.high) });
            } else try lw.writeAll("  ");
            if (item.ticked) {
                try lw.print("{s}[x]{s} ", .{ ui.on(.ok), ui.off(.ok) });
            } else try lw.print("{s}[ ]{s} ", .{ ui.on(.muted), ui.off(.muted) });
            const name_role: ui_mod.style.Role = if (here) .high else .text;
            try lw.writeAll(ui.on(name_role));
            try text.writeFit(lw, try text.clean(arena, item.name), name_w, .left, g.ellipsis, true);
            try lw.writeAll(ui.off(name_role));
            if (summary_w > 0) {
                try lw.print("  {s}", .{ui.on(.muted)});
                try text.writeFit(lw, try text.clean(arena, item.summary), summary_w, .left, g.ellipsis, true);
                try lw.writeAll(ui.off(.muted));
            }
            try lw.writeAll("  ");
            try text.writeFit(lw, try text.clean(arena, item.size_text), size_w, .right, g.ellipsis, true);
            const status_role: ui_mod.style.Role = if (item.present) .ok else .muted;
            try lw.print("  {s}", .{ui.on(status_role)});
            try text.writeFit(lw, try text.clean(arena, item.status_text), status_w, .left, g.ellipsis, false);
            try lw.writeAll(ui.off(status_role));
            try emit(arena, out, &line, w);
        }
    }

    const selected = state.selectedBytes();
    try lw.print("{d} selected {s} {f} to fetch", .{ state.selectedCount(), g.dot, values.size(selected) });
    if (state.free_bytes) |free| {
        if (selected > free) {
            try lw.print(" {s} {s}{s} only {f} free{s}", .{ g.dot, ui.on(.warn), g.warn, values.size(free), ui.off(.warn) });
        } else try lw.print(" {s} {s}{f} free{s}", .{ g.dot, ui.on(.muted), values.size(free), ui.off(.muted) });
    }
    try emit(arena, out, &line, w);
    try lw.print("{s}Space toggle {s} Enter confirm {s} Esc cancel{s}", .{ ui.on(.muted), g.dot, g.dot, ui.off(.muted) });
    try emit(arena, out, &line, w);
}

/// Writes the line built in `line`, cut to `width` cells, and empties it.
fn emit(arena: std.mem.Allocator, out: *std.Io.Writer, line: *std.Io.Writer.Allocating, width: usize) !void {
    const built = line.written();
    if (view.styledWidth(built) <= width) {
        try out.writeAll(built);
    } else {
        try out.writeAll((try view.wrapStyled(arena, built, width, .character))[0]);
        // The cut may have dropped a span's closing escape.
        if (std.mem.indexOfScalar(u8, built, 0x1b) != null) try out.writeAll("\x1b[0m");
    }
    try out.writeByte('\n');
    line.writer.end = 0;
}

/// Alternate screen, cursor hidden; and back.
const screen_enter = "\x1b[?1049h\x1b[?25l";
const screen_leave = "\x1b[?1049l\x1b[?25h";

/// Runs the checklist on the terminal until Enter or Esc; `state` holds the
/// ticks either way. Fails with `error.ChatRequiresTerminal` off a terminal.
/// The terminal's mode and screen are restored on every return.
pub fn run(gpa: std.mem.Allocator, io: std.Io, state: *State, ui: ui_mod.Ui) !Outcome {
    var buffer: [4096]u8 = undefined;
    var output = std.Io.File.stdout().writerStreaming(io, &buffer);
    const out = &output.interface;
    var term = try terminal.Terminal.init(io, out);
    defer term.deinit();
    try out.writeAll(screen_enter);
    // Runs before `term.deinit`: the main screen is back before the lease ends.
    defer {
        out.writeAll(screen_leave) catch {};
        out.flush() catch {};
    }

    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var pending: [64]u8 = undefined;
    var held: usize = 0;
    var size: terminal.Size = .{ .rows = 0, .columns = 0 };
    var dirty = true;
    while (true) {
        const now = term.size();
        if (now.rows != size.rows or now.columns != size.columns) {
            size = now;
            dirty = true;
        }
        if (dirty) {
            _ = arena_state.reset(.retain_capacity);
            try draw(arena_state.allocator(), out, state, size, ui);
            dirty = false;
        }
        // A lone ESC is the Esc key only when nothing follows it soon.
        const lone = keys.loneEscape(pending[0..held]);
        const n = term.read(pending[held..], if (lone) 50 else 250) catch |err| switch (err) {
            error.EndOfStream => return .cancelled,
            else => return err,
        };
        if (n == 0) {
            if (lone) {
                held = 0;
                if (handleKey(state, .escape)) |outcome| return outcome;
            }
            continue;
        }
        held += n;
        var at: usize = 0;
        while (at < held) {
            const decoded = keys.next(pending[at..held]) orelse break;
            at += decoded.consumed;
            if (handleKey(state, decoded.key)) |outcome| return outcome;
            dirty = true;
        }
        std.mem.copyForwards(u8, pending[0 .. held - at], pending[at..held]);
        held -= at;
        // An incomplete sequence that never ends cannot wedge the reader.
        if (held == pending.len) held = 0;
    }
}

/// One frame from the top-left corner, as one synchronized update.
fn draw(arena: std.mem.Allocator, out: *std.Io.Writer, state: *State, size: terminal.Size, ui: ui_mod.Ui) !void {
    state.ensureVisible(size.rows);
    var frame: std.Io.Writer.Allocating = .init(arena);
    // One column short of the edge: a row filling the last column leaves the
    // cursor pending a wrap on that cell, and the `CSI K`/`CSI J` after it
    // would erase the row's last character.
    try render(arena, state, size.columns -| 1, size.rows, ui, &frame.writer);
    try out.writeAll("\x1b[?2026h\x1b[H");
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, frame.written(), "\n"), '\n');
    var first = true;
    while (lines.next()) |l| {
        if (!first) try out.writeAll("\r\n");
        first = false;
        try out.writeAll(l);
        try out.writeAll("\x1b[K");
    }
    try out.writeAll("\x1b[J\x1b[?2026l");
    try out.flush();
}

// ----- tests -----

const testing = std.testing;

fn rendered(a: std.mem.Allocator, state: *const State, width: usize, height: usize, ui: ui_mod.Ui) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    try render(a, state, width, height, ui, &w.writer);
    return w.written();
}

fn sample() [3]Item {
    return .{
        .{ .group = "Weights", .name = "qwen3.8-27b", .summary = "Q4_K_M weights for the 27B dense model", .size_text = "16.46 GB", .status_text = "to fetch", .bytes_to_fetch = 16_460_000_000, .ticked = true },
        .{ .group = "Weights", .name = "qwen3.8-27b-q8", .summary = "Q8_0", .size_text = "28.10 GB", .status_text = "here", .present = true },
        .{ .group = "Drafters", .name = "qwen3.8-0.6b", .summary = "small drafter", .size_text = "620.0 MB", .status_text = "partly here", .bytes_to_fetch = 310_000_000, .ticked = true },
    };
}

test "the rows group items, mark the cursor and the ticks, cut the summary, and total the footer" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var items = sample();
    const state: State = .{ .title = "Pull models", .items = &items, .free_bytes = 100_000_000_000 };
    try testing.expectEqualStrings(
        \\◆ Pull models
        \\Weights
        \\  ▸ [x] qwen3.8-27b     Q4_K_M weights for the 2…  16.46 GB  to fetch
        \\    [ ] qwen3.8-27b-q8  Q8_0                       28.10 GB  here
        \\Drafters
        \\    [x] qwen3.8-0.6b    small drafter              620.0 MB  partly here
        \\2 selected · 16.77 GB to fetch · 100.00 GB free
        \\Space toggle · Enter confirm · Esc cancel
        \\
    , try rendered(a, &state, 72, 20, .plain));
}

test "no line is wider than the terminal, painted or not" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var items = sample();
    const state: State = .{ .title = "Pull models", .items = &items, .free_bytes = 1 };
    const lit: ui_mod.Ui = .{ .paint = .{ .theme = .{ .kind = .truecolor }, .enabled = true } };
    const ascii: ui_mod.Ui = .{ .glyphs = &ui_mod.style.ascii };
    for (1..141) |width| {
        for ([_]ui_mod.Ui{ .plain, lit, ascii }) |ui| {
            const frame = try rendered(a, &state, width, 20, ui);
            var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, frame, "\n"), '\n');
            var count: usize = 0;
            while (lines.next()) |l| : (count += 1) try testing.expect(view.styledWidth(l) <= width);
            try testing.expectEqual(@as(usize, 8), count);
        }
    }
    // Plain output carries no escapes at all.
    try testing.expect(std.mem.indexOfScalar(u8, try rendered(a, &state, 90, 20, .plain), 0x1b) == null);
}

test "the footer warns when the ticked items need more than the free space" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var items = sample();
    var state: State = .{ .title = "Pull models", .items = &items, .free_bytes = 5_000_000_000 };
    const frame = try rendered(a, &state, 100, 20, .plain);
    try testing.expect(std.mem.indexOf(u8, frame, "2 selected · 16.77 GB to fetch · ▲ only 5.00 GB free\n") != null);
    // Unticking the large one brings it back under.
    state.toggle();
    const fits = try rendered(a, &state, 100, 20, .plain);
    try testing.expect(std.mem.indexOf(u8, fits, "1 selected · 310.0 MB to fetch · 5.00 GB free\n") != null);
    // No free space known: no free-space clause.
    state.free_bytes = null;
    try testing.expect(std.mem.indexOf(u8, try rendered(a, &state, 100, 20, .plain), "1 selected · 310.0 MB to fetch\n") != null);
}

test "keys move, toggle, and end the checklist" {
    var items = sample();
    var state: State = .{ .title = "t", .items = &items };
    try testing.expectEqual(@as(usize, 2), state.selectedCount());
    try testing.expectEqual(@as(u64, 16_770_000_000), state.selectedBytes());

    try testing.expectEqual(@as(?Outcome, null), handleKey(&state, .up));
    try testing.expectEqual(@as(usize, 0), state.cursor); // clamped at the top
    _ = handleKey(&state, .down);
    _ = handleKey(&state, .{ .text = "j" });
    _ = handleKey(&state, .{ .text = "j" });
    try testing.expectEqual(@as(usize, 2), state.cursor); // clamped at the bottom
    _ = handleKey(&state, .{ .text = "k" });
    try testing.expectEqual(@as(usize, 1), state.cursor);
    try testing.expectEqual(@as(?Outcome, null), handleKey(&state, .{ .text = " " }));
    try testing.expect(items[1].ticked);
    try testing.expectEqual(@as(usize, 3), state.selectedCount());
    _ = handleKey(&state, .end);
    try testing.expectEqual(@as(usize, 2), state.cursor);
    _ = handleKey(&state, .home);
    try testing.expectEqual(@as(usize, 0), state.cursor);
    _ = handleKey(&state, .{ .text = "x" }); // unbound
    _ = handleKey(&state, .tab);
    try testing.expectEqual(@as(usize, 0), state.cursor);

    try testing.expectEqual(@as(?Outcome, .confirmed), handleKey(&state, .enter));
    try testing.expectEqual(@as(?Outcome, .cancelled), handleKey(&state, .escape));
    try testing.expectEqual(@as(?Outcome, .cancelled), handleKey(&state, .{ .text = "q" }));
    try testing.expectEqual(@as(?Outcome, .cancelled), handleKey(&state, .{ .ctrl = 'c' }));
    try testing.expectEqual(@as(?Outcome, null), handleKey(&state, .{ .ctrl = 'd' }));
    // The keys arrive decoded from the terminal's bytes.
    _ = handleKey(&state, keys.next("\x1b[B").?.key);
    try testing.expectEqual(@as(usize, 1), state.cursor);
}

test "a long list scrolls only as far as the cursor needs, with its group header" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const names = [_][]const u8{ "a0", "a1", "a2", "a3", "a4", "b0", "b1", "b2" };
    var items: [names.len]Item = undefined;
    for (names, &items) |name, *item| item.* = .{ .group = name[0..1], .name = name, .summary = "", .size_text = "1 B", .status_text = "here" };
    var state: State = .{ .title = "t", .items = &items };
    // Height 6: three list lines between the title and the footer.
    const Expect = struct {
        fn list(al: std.mem.Allocator, s: *State, want: []const []const u8) !void {
            s.ensureVisible(6);
            const frame = try rendered(al, s, 40, 6, .plain);
            var lines = std.mem.splitScalar(u8, frame, '\n');
            _ = lines.next(); // the title
            for (want) |w| {
                const l = lines.next().?;
                try testing.expect(std.mem.indexOf(u8, l, w) != null);
            }
            try testing.expect(std.mem.startsWith(u8, lines.next().?, "0 selected"));
        }
    };
    try Expect.list(a, &state, &.{ "a", "▸ [ ] a0", "a1" });
    for (0..3) |_| state.moveDown();
    try Expect.list(a, &state, &.{ "a1", "a2", "▸ [ ] a3" });
    try testing.expectEqual(@as(usize, 2), state.scroll);
    state.moveDown();
    state.moveDown(); // b0: its header comes into view with it
    try Expect.list(a, &state, &.{ "a4", "b", "▸ [ ] b0" });
    state.moveUp();
    state.moveUp(); // a3: scrolls back by one line only
    try Expect.list(a, &state, &.{ "▸ [ ] a3", "a4", "b" });
    _ = handleKey(&state, .end);
    try Expect.list(a, &state, &.{ "b0", "b1", "▸ [ ] b2" });
    _ = handleKey(&state, .home);
    try Expect.list(a, &state, &.{ "a", "▸ [ ] a0", "a1" });
    try testing.expectEqual(@as(usize, 0), state.scroll);
}

test "an empty checklist moves, toggles, and renders without trapping" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var none: [0]Item = .{};
    var state: State = .{ .title = "Nothing", .items = &none, .free_bytes = 0 };
    state.moveUp();
    state.moveDown();
    state.toggle();
    _ = handleKey(&state, .end);
    _ = handleKey(&state, .{ .text = " " });
    state.ensureVisible(10);
    try testing.expectEqual(@as(usize, 0), state.cursor);
    try testing.expectEqual(@as(usize, 0), state.selectedCount());
    try testing.expectEqual(@as(u64, 0), state.selectedBytes());
    try testing.expectEqual(@as(?Outcome, .confirmed), handleKey(&state, .enter));
    try testing.expectEqualStrings(
        \\◆ Nothing
        \\  nothing to list
        \\0 selected · 0 B to fetch · 0 B free
        \\Space toggle · Enter confirm · Esc cancel
        \\
    , try rendered(arena.allocator(), &state, 60, 10, .plain));
}

test "control bytes in an item never reach a row" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var items = [_]Item{.{ .group = "g\x1b[2J", .name = "we\x07ird", .summary = "\x1b[31mred", .size_text = "1 B", .status_text = "here" }};
    const state: State = .{ .title = "t\x1b]0;x\x07", .items = &items };
    const frame = try rendered(arena.allocator(), &state, 60, 10, .plain);
    try testing.expect(std.mem.indexOfScalar(u8, frame, 0x1b) == null);
    try testing.expect(std.mem.indexOfScalar(u8, frame, 0x07) == null);
}
