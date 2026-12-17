//! The status bar: one row of measured state, painted as one string.
//!
//! Everything on it is a measurement or a setting, never an estimate dressed
//! up as a measurement: a rate that was not measured prints `—`, and the
//! prefill countdown is marked `~` because it is extrapolated from the rate
//! measured so far this turn. `paint` is pure (a width, a palette, the clock
//! readings in `Paint`), so the layout is tested without a model or terminal.
//!
//! Three zones, set apart by space: what the turn is doing (a dot in the
//! phase's colour), how far it has got (the step, a context gauge, the
//! rates), and what runs it (model, effort, drafting), right-aligned. A bar
//! too narrow for all drops the right zone's cells (effort, draft, model), then whole
//! measurement cells (the replay, the rates); only the activity and context
//! cells are cut at the column, since a wrapped bar would break the cursor
//! arithmetic in `screen.zig`. The row is padded to exactly `width` cells.
const std = @import("std");
const theme = @import("term").theme;
const view = @import("term").view;
const event_mod = @import("agent").event;
const Event = event_mod.Event;

/// Padding for the bar's background; terminals clamp width to 400.
const spaces: [512]u8 = @splat(' ');

/// Ends a styled run: normal intensity and the default foreground, leaving
/// the bar's background (and its reverse video, at the plain level) alone.
const unstyled = "\x1b[22;39m";

/// The space between cells of the left zone, and the least between zones.
const gap = "   ";

/// Cells of the context gauge: one for each tenth of the window.
pub const gauge_cells = 10;

pub const Paint = struct {
    width: usize,
    th: theme.Theme,
    /// Seconds since the turn started, at paint time. The caller has the
    /// clock; this module has none.
    elapsed_seconds: f64 = 0,
    /// Seconds since the live phase (thinking, answering) began.
    phase_seconds: f64 = 0,
};

/// A running tool: its display name and the seconds since its call
/// started, from the caller's clock.
pub const Running = struct { name: []const u8, seconds: f64 };

/// A call being written: the tool's display name (empty before the profile
/// has named it) and the bytes written so far.
pub const Writing = struct { name: []const u8, bytes: usize };

/// What the model is doing between tool calls, as the live row in the chat
/// body names it. `none` shows the bar's message instead.
pub const Live = enum { none, reading, thinking, answering };

/// The share of the context past which the bar marks its cell: compaction
/// is near.
pub const context_warn_percent = 80;

pub const Status = struct {
    /// The word on the left: "ready", "prefill", "generating", or why a turn
    /// stopped.
    message: []const u8 = "ready",
    busy: bool = false,
    phase: event_mod.Phase = .prefill,
    live: Live = .none,
    /// Prefill progress, from the engine's beat: how many of the turn's
    /// prompt tokens have been consumed.
    position: usize = 0,
    target: usize = 0,
    rates: event_mod.Rates = .{},
    prompt_tokens: usize = 0,
    generated: usize = 0,
    context_used: usize = 0,
    /// The window the model opened, as configured.
    context_capacity: usize = 0,
    /// Where compaction starts: the window less one step's output reserve;
    /// the share is marked from `context_warn_percent` of it. Zero is the
    /// window.
    context_ceiling: usize = 0,
    /// Reasoning effort, as its name: the surface does not know the engine's
    /// enum, and does not need to.
    effort: []const u8 = "off",
    /// The model's short name (the registry or catalogue name, else the
    /// artifact's own).
    model: []const u8 = "",
    /// The agent loop's step in progress (1-based) against its budget, while a
    /// turn runs. `budget == 0` means the surface has no loop to report.
    step: usize = 0,
    budget: usize = 0,
    /// Messages typed during the turn and waiting for its next step.
    steering: usize = 0,
    /// Set when the turn re-prefilled the conversation.
    replay: ?event_mod.Replay = null,
    /// The tool call running now, if any: it takes the activity cell, since
    /// the last model phase says nothing while a command holds the turn.
    running: ?Running = null,
    /// The tool call the model is writing, if any.
    writing: ?Writing = null,
    /// Mean accepted drafts per verify batch, from the turn's engine timing;
    /// null on an ordinary run.
    accepted_per_step: ?f64 = null,
    /// The speculative switch as the session runs it: on only when a draft
    /// source is loaded.
    speculative: bool = false,
    draft_length: usize = 0,

    /// Folds a turn event into the bar. Only two kinds say anything about it:
    /// the progress beat and the end of a turn.
    pub fn apply(self: *Status, e: Event) void {
        switch (e) {
            .status => |beat| {
                self.phase = beat.phase;
                self.position = beat.position;
                self.target = beat.target;
                self.rates = beat.rates;
            },
            .turn_end => |end| {
                self.busy = false;
                self.rates = .{};
                self.prompt_tokens = end.stats.prompt_tokens;
                self.generated = end.stats.generated;
                self.replay = end.stats.replay;
                self.accepted_per_step = end.stats.accepted_per_step;
                if (end.stats.prompt_tokens > 0 and end.stats.prefill_seconds > 0)
                    self.rates.prefill = @as(f64, @floatFromInt(end.stats.prompt_tokens)) / end.stats.prefill_seconds;
                if (end.stats.generated > 1 and end.stats.decode_seconds > 0)
                    self.rates.decode = @as(f64, @floatFromInt(end.stats.generated - 1)) / end.stats.decode_seconds;
            },
            else => {},
        }
    }

    /// Seconds left in the prefill at the rate measured so far, or null
    /// before there is a measurement to extrapolate from.
    pub fn eta(self: Status, elapsed_seconds: f64) ?f64 {
        if (self.position == 0 or self.position >= self.target or elapsed_seconds <= 0) return null;
        const per_token = elapsed_seconds / @as(f64, @floatFromInt(self.position));
        return per_token * @as(f64, @floatFromInt(self.target - self.position));
    }

    /// `text` without control characters, a newline as a space: one row.
    fn plain(a: std.mem.Allocator, text: []const u8) ![]const u8 {
        var out: std.Io.Writer.Allocating = .init(a);
        try view.safe(&out.writer, text);
        const cleaned = out.written();
        std.mem.replaceScalar(u8, cleaned, '\n', ' ');
        return cleaned;
    }

    /// `● composing Write 3.2 KB`: the phase's dot, what is happening, and
    /// its size or time, dimmed. Idle, a hollow dot and the message.
    fn activityCell(self: Status, a: std.mem.Allocator, options: Paint) ![]const u8 {
        const th = options.th;
        const gl = th.glyphs();
        var cell: std.Io.Writer.Allocating = .init(a);
        const w = &cell.writer;
        // The bar is a raw row: its free text (a tool or model name comes
        // from the model or a file) is cleaned here.
        if (!self.busy) {
            try w.print("{s}{s}{s} {s}", .{ th.paint(.dim), gl.idle, unstyled, try plain(a, self.message) });
        } else if (self.running) |tool| {
            try w.print("{s}{s}{s} running {s} {s}{d:.0}s{s}", .{ th.paint(.op_running), gl.dot, unstyled, try plain(a, tool.name), th.paint(.dim), @floor(tool.seconds), unstyled });
        } else if (self.writing) |call| {
            try w.print("{s}{s}{s} composing {s}", .{ th.paint(.op_write), gl.dot, unstyled, if (call.name.len > 0) try plain(a, call.name) else "a call" });
            if (call.bytes > 0) {
                try w.print(" {s}", .{th.paint(.dim)});
                try writeBytes(w, call.bytes);
                try w.writeAll(unstyled);
            }
        } else if (self.phase == .prefill and self.target > 0 and self.position < self.target) {
            try w.print("{s}{s}{s} reading ", .{ th.paint(.ui_changed), gl.dot, unstyled });
            try writeCount(w, self.position);
            try w.print("{s}/", .{th.paint(.dim)});
            try writeCount(w, self.target);
            if (self.eta(options.elapsed_seconds)) |seconds_left| try w.print(" ~{d:.0}s", .{seconds_left});
            try w.writeAll(unstyled);
        } else switch (self.live) {
            .thinking, .answering => |phase| try w.print("{s}{s}{s} {s} {s}{d:.0}s{s}", .{
                th.paint(if (phase == .thinking) .number else .accent), gl.dot,         unstyled,
                @tagName(phase),                                        th.paint(.dim), @floor(options.phase_seconds),
                unstyled,
            }),
            .reading => try w.print("{s}{s}{s} reading", .{ th.paint(.ui_changed), gl.dot, unstyled }),
            .none => try w.print("{s}{s}{s} {s}", .{ th.paint(.progress), gl.dot, unstyled, try plain(a, self.message) }),
        }
        return cell.written();
    }

    /// `▰▰▰▰▰▰▱▱▱▱ 65% of 64k`: how full the window is, in tenths, the
    /// window in the 1,024-token units its size is set in; the gauge and the
    /// share turn to the warning colour once compaction is near.
    fn contextCell(self: Status, a: std.mem.Allocator, th: theme.Theme) ![]const u8 {
        const gl = th.glyphs();
        var cell: std.Io.Writer.Allocating = .init(a);
        const w = &cell.writer;
        if (self.context_capacity == 0) {
            try w.writeAll("ctx ");
            try writeWindow(w, self.context_used);
            return cell.written();
        }
        const used = @min(self.context_used, self.context_capacity);
        const filled = used * gauge_cells / self.context_capacity;
        const ceiling = if (self.context_ceiling > 0) self.context_ceiling else self.context_capacity;
        const warn = self.context_used * 100 >= ceiling * context_warn_percent;
        try w.writeAll(th.paint(if (warn) .warning else .accent));
        for (0..filled) |_| try w.writeAll(gl.gauge_full);
        try w.print("{s}{s}", .{ unstyled, th.paint(.dim) });
        for (filled..gauge_cells) |_| try w.writeAll(gl.gauge_empty);
        try w.print("{s} {s}{d}%{s} {s}of ", .{ unstyled, if (warn) th.paint(.warning) else "", used * 100 / self.context_capacity, if (warn) unstyled else "", th.paint(.dim) });
        try writeWindow(w, self.context_capacity);
        try w.writeAll(unstyled);
        return cell.written();
    }

    /// `↓130 ↑35 tok/s`: the prefill (reading) and decode (writing) rates,
    /// live in a turn and the last turn's after it; null when nothing was
    /// measured and no turn runs.
    fn ratesCell(self: Status, a: std.mem.Allocator, th: theme.Theme) !?[]const u8 {
        if (!self.busy and self.rates.prefill == null and self.rates.decode == null) return null;
        const gl = th.glyphs();
        var cell: std.Io.Writer.Allocating = .init(a);
        const w = &cell.writer;
        if (!self.busy) try w.print("{s}last turn{s} ", .{ th.paint(.dim), unstyled });
        try w.print("{s}{s}{s}", .{ th.paint(.dim), gl.read_rate, unstyled });
        try writeRate(w, self.rates.prefill);
        try w.print(" {s}{s}{s}", .{ th.paint(.dim), gl.write_rate, unstyled });
        try writeRate(w, self.rates.decode);
        try w.print(" {s}tok/s{s}", .{ th.paint(.dim), unstyled });
        return cell.written();
    }

    pub fn paint(self: Status, a: std.mem.Allocator, options: Paint) ![]const u8 {
        const th = options.th;
        // The left zone, each cell its own string: the first (activity, step,
        // steering) and the context always stay; the rest drop whole from
        // the right once the right zone has gone.
        var head: std.Io.Writer.Allocating = .init(a);
        try head.writer.print(" {s}", .{try self.activityCell(a, options)});
        // The last two steps of a budget are marked: the turn is about to stop.
        if (self.busy and self.budget > 0) {
            if (self.step + 1 >= self.budget)
                try head.writer.print("{s}{s}step {d}/{d}{s}", .{ gap, th.paint(.warning), self.step, self.budget, unstyled })
            else
                try head.writer.print("{s}step {d}{s}/{d}{s}", .{ gap, self.step, th.paint(.dim), self.budget, unstyled });
        }
        if (self.busy and self.steering > 0)
            try head.writer.print("{s}steering ×{d}", .{ gap, self.steering });
        var measures: std.ArrayList([]const u8) = .empty;
        try measures.append(a, head.written());
        try measures.append(a, try self.contextCell(a, th));
        if (try self.ratesCell(a, th)) |cell| try measures.append(a, cell);
        if (self.replay) |r| if (r.prefilled >= replay_shown) {
            var cell: std.Io.Writer.Allocating = .init(a);
            try cell.writer.writeAll("re-read ");
            try writeCount(&cell.writer, r.prefilled);
            try cell.writer.print(" tokens {s}({s}){s}", .{ th.paint(.dim), causePhrase(r.cause), unstyled });
            try measures.append(a, cell.written());
        };

        // The right zone: what runs the turn. A narrow bar drops its cells
        // by rank, keeping the order of the rest: the effort first (the input
        // frame's colour shows it too), then the draft, the model last.
        var cells: std.ArrayList([]const u8) = .empty;
        var ranks: std.ArrayList(u8) = .empty;
        if (self.model.len != 0) {
            try cells.append(a, try plain(a, self.model));
            try ranks.append(a, 3);
        }
        if (std.mem.eql(u8, self.effort, "off"))
            try cells.append(a, try a.print("{s}no thinking{s}", .{ th.paint(.dim), unstyled }))
        else
            try cells.append(a, try a.print("{s}{s}{s}", .{ th.paint(effortStyle(self.effort)), self.effort, unstyled }));
        try ranks.append(a, 1);
        if (self.speculative) {
            if (self.accepted_per_step) |accepted|
                try cells.append(a, try a.print("draft {d} {s}({d:.2} kept){s}", .{ self.draft_length, th.paint(.dim), accepted, unstyled }))
            else
                try cells.append(a, try a.print("draft {d}", .{self.draft_length}));
            try ranks.append(a, 2);
        }
        const dot = try a.print(" {s}·{s} ", .{ th.paint(.dim), unstyled });

        var left = try std.mem.join(a, gap, measures.items);
        var left_width = view.styledWidth(left);
        var keep = cells.items.len;
        var right: []const u8 = "";
        while (keep > 0) : (keep -= 1) {
            right = try std.mem.join(a, dot, cells.items);
            // A gap at least, and one cell of margin at the right edge.
            if (left_width + gap.len + view.styledWidth(right) + 1 <= options.width) break;
            const lowest = std.mem.indexOfMin(u8, ranks.items);
            _ = cells.orderedRemove(lowest);
            _ = ranks.orderedRemove(lowest);
        }
        if (keep == 0) {
            right = "";
            var kept = measures.items.len;
            while (left_width > options.width and kept > always_kept) {
                kept -= 1;
                left = try std.mem.join(a, gap, measures.items[0..kept]);
                left_width = view.styledWidth(left);
            }
        }
        const right_width = view.styledWidth(right);
        const body = if (right.len == 0) left else blk: {
            const fill = options.width - left_width - right_width - 1;
            break :blk try std.mem.concat(a, u8, &.{ left, spaces[0..@min(fill, spaces.len)], right, " " });
        };
        const wrapped = try view.wrapStyled(a, body, options.width, .character);
        const pad = options.width -| view.styledWidth(wrapped[0]);
        return std.mem.concat(a, u8, &.{ wrapped[0], spaces[0..@min(pad, spaces.len)] });
    }
};

/// The effort's colour, the one the input box is framed with.
fn effortStyle(effort: []const u8) theme.Style {
    const styles = [_]struct { []const u8, theme.Style }{
        .{ "low", .frame_low },
        .{ "medium", .frame_medium },
        .{ "high", .frame_high },
        .{ "xhigh", .frame_xhigh },
    };
    for (styles) |pair| if (std.mem.eql(u8, pair[0], effort)) return pair[1];
    return .accent;
}

/// A rate as a whole number of tokens a second, `—` when not measured.
fn writeRate(w: *std.Io.Writer, value: ?f64) !void {
    if (value) |v| return w.print("{d:.0}", .{v});
    try w.writeAll("—");
}

/// The measurement cells a narrow bar never drops: the activity and context.
const always_kept = 2;

/// The fewest re-read tokens the bar names: a smaller replay (a resume's,
/// a short cancelled step's) is noise on a row read every turn. Every
/// replay, whatever its size, stays in the session file and `--print --json`.
pub const replay_shown = 1024;

/// A replay's cause (`completer.Replay.Cause`, by name) in plain words; an
/// unknown name is shown as it is.
pub fn causePhrase(cause: []const u8) []const u8 {
    const phrases = [_][2][]const u8{
        .{ "resumed", "after a resume" },
        .{ "cancel", "after a cancel" },
        .{ "rewrite", "an earlier message changed" },
        .{ "rewind_out_of_reach", "after the window moved on" },
        .{ "effort", "the effort changed" },
        .{ "context", "the context size changed" },
        .{ "model", "the model changed" },
        .{ "failure", "after a failure" },
    };
    for (phrases) |pair| if (std.mem.eql(u8, pair[0], cause)) return pair[1];
    return cause;
}

test "every replay cause has its own phrase on the bar" {
    inline for (@typeInfo(@import("agent").loop.Replay.Cause).@"enum".field_names) |name| {
        const phrase = causePhrase(name);
        try std.testing.expect(!std.mem.eql(u8, phrase, name));
    }
}

/// A byte count for a narrow row: `812 B`, `3.2 KB`.
pub fn writeBytes(w: *std.Io.Writer, n: usize) !void {
    if (n < 1024) return w.print("{d} B", .{n});
    try w.print("{d:.1} KB", .{@as(f64, @floatFromInt(n)) / 1024.0});
}

/// A token count for a narrow row: exact under a thousand, `2.3k` above.
/// Tokens of a context window: below 1,024 as they are, else in 1,024s
/// (`64k` for 65,536), as window sizes are set.
fn writeWindow(w: *std.Io.Writer, n: usize) !void {
    if (n < 1024) return w.print("{d}", .{n});
    if (n % 1024 == 0) return w.print("{d}k", .{n / 1024});
    try w.print("{d:.1}k", .{@as(f64, @floatFromInt(n)) / 1024.0});
}

pub fn writeCount(w: *std.Io.Writer, n: usize) !void {
    if (n < 1000) return w.print("{d}", .{n});
    try w.print("{d:.1}k", .{@as(f64, @floatFromInt(n)) / 1000.0});
}

// ----- tests -----

const testing = std.testing;

/// The bar as a reader sees it: painted, then stripped of its escape
/// sequences, since the styles are pinned in `theme.zig` and what matters
/// here is the text and its order.
fn painted(a: std.mem.Allocator, status: Status, options: Paint) ![]const u8 {
    const row = try status.paint(a, options);
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < row.len) {
        if (row[i] == 0x1b) {
            i += 1;
            if (i < row.len and row[i] == '[') {
                i += 1;
                while (i < row.len and row[i] >= 0x20 and row[i] <= 0x3f) i += 1;
            }
            if (i < row.len) i += 1;
            continue;
        }
        try out.append(a, row[i]);
        i += 1;
    }
    return out.items;
}

test "an idle bar states the settings and no rate it did not measure" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const status: Status = .{ .context_used = 129, .context_capacity = 4096, .effort = "low" };
    const row = try painted(a, status, .{ .width = 100, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.startsWith(u8, row, " ○ ready   ▱▱▱▱▱▱▱▱▱▱ 3% of 4k "));
    try testing.expect(std.mem.indexOf(u8, row, "tok/s") == null);
    try testing.expect(std.mem.endsWith(u8, row, " low "));
    try testing.expect(std.mem.indexOf(u8, row, "draft") == null);
    // The row is exactly as wide as the bar, so its background spans it.
    try testing.expectEqual(@as(usize, 100), view.styledWidth(try status.paint(a, .{ .width = 100, .th = .{ .kind = .plain } })));
    const off: Status = .{ .context_capacity = 4096 };
    try testing.expect(std.mem.endsWith(u8, try painted(a, off, .{ .width = 100, .th = .{ .kind = .plain } }), " no thinking "));
}

test "three zones: activity, progress, and what runs the turn at the right edge" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .step = 19, .budget = 32, .context_used = 42906, .context_capacity = 65536, .context_ceiling = 59392, .effort = "medium", .speculative = true, .draft_length = 3, .model = "inkling-2-mini", .writing = .{ .name = "Bash", .bytes = 512 } };
    status.rates = .{ .prefill = 129.88, .decode = 35.04 };
    const row = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expectEqual(@as(usize, 160), view.width(row));
    try testing.expect(std.mem.startsWith(u8, row, " ● composing Bash 512 B   step 19/32   ▰▰▰▰▰▰▱▱▱▱ 65% of 64k   ↓130 ↑35 tok/s "));
    try testing.expect(std.mem.endsWith(u8, row, "inkling-2-mini · medium · draft 3 "));
    // The gap between the zones is blank.
    const left_end = std.mem.indexOf(u8, row, "tok/s").? + 5;
    const right_start = std.mem.indexOf(u8, row, "inkling").?;
    try testing.expect(std.mem.allEqual(u8, row[left_end..right_start], ' '));
    // The kept share joins the draft cell after a speculative turn.
    status.accepted_per_step = 2.65;
    try testing.expect(std.mem.endsWith(u8, try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } }), "draft 3 (2.65 kept) "));
    // ASCII draws the same bar in its own glyphs.
    const ascii = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain, .glyph_set = .ascii } });
    try testing.expect(std.mem.indexOf(u8, ascii, "* composing Bash") != null);
    try testing.expect(std.mem.indexOf(u8, ascii, "######---- 65% of 64k   v130 ^35 tok/s") != null);
}

test "a narrow bar drops the right zone by rank, then the rates, then truncates" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .step = 3, .budget = 32, .context_used = 934, .context_capacity = 29696, .effort = "low", .speculative = true, .draft_length = 4, .model = "qwen3.8-27b", .live = .thinking };
    status.rates = .{ .prefill = 84.2, .decode = 20.2 };
    const options: Paint = .{ .width = 0, .th = .{ .kind = .plain }, .phase_seconds = 41 };
    // The left zone is 66 cells; the right needs a gap of 3 and a margin of 1.
    var at = options;
    at.width = 98;
    const at98 = try painted(a, status, at);
    try testing.expect(std.mem.indexOf(u8, at98, "qwen3.8-27b · low · draft 4") != null);
    // The effort goes first, then the draft; the model stays longest.
    at.width = 92;
    const at92 = try painted(a, status, at);
    try testing.expect(std.mem.endsWith(u8, at92, "qwen3.8-27b · draft 4 "));
    at.width = 81;
    const at81 = try painted(a, status, at);
    try testing.expect(std.mem.endsWith(u8, at81, "↓84 ↑20 tok/s   qwen3.8-27b "));
    at.width = 60;
    const at60 = try painted(a, status, at);
    try testing.expectEqualStrings(" ● thinking 41s   step 3/32   ▱▱▱▱▱▱▱▱▱▱ 3% of 29k", std.mem.trimEnd(u8, at60, " "));
    // Only the activity and context cells are ever cut.
    at.width = 20;
    try testing.expect(std.mem.startsWith(u8, try painted(a, status, at), " ● thinking 41s"));
    for ([_]usize{ 200, 100, 80, 60, 40, 20 }) |width| {
        try testing.expectEqual(width, view.styledWidth(try status.paint(a, .{ .width = width, .th = .{ .kind = .truecolor } })));
    }
}

test "a replay keeps its cell over the right zone, and drops before the rates" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .context_used = 4900, .context_capacity = 32768, .effort = "low", .speculative = true, .draft_length = 4, .model = "qwen3.8-27b", .replay = .{ .cause = "rewrite", .prefilled = 4900 } };
    status.rates = .{ .prefill = 400, .decode = 30 };
    const at120 = try painted(a, status, .{ .width = 120, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, at120, "last turn ↓400 ↑30 tok/s   re-read 4.9k tokens (an earlier message changed)") != null);
    try testing.expect(std.mem.indexOf(u8, at120, "qwen3.8-27b") == null);
    const at80 = try painted(a, status, .{ .width = 80, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, at80, "re-read") == null);
    try testing.expect(std.mem.indexOf(u8, at80, "↓400 ↑30 tok/s") != null);
}

test "a model name or message from a file cannot write escapes on the raw bar" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const status: Status = .{ .message = "bad\x1b]0;x\x07\nnews", .model = "evil\x1b[2J\u{9b}2Jname" };
    const row = try status.paint(a, .{ .width = 200, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOfScalar(u8, row, 0x07) == null);
    try testing.expect(std.mem.indexOf(u8, row, "\x1b]") == null);
    try testing.expect(std.mem.indexOf(u8, row, "\x1b[2J") == null);
    try testing.expect(std.mem.indexOf(u8, row, "\u{9b}") == null);
    try testing.expect(std.mem.indexOfScalar(u8, row, '\n') == null);
    try testing.expect(std.mem.indexOf(u8, row, "evil[2J2Jname") != null);
}

test "a prefilling bar counts tokens and marks its estimate" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .message = "prefill" };
    status.apply(.{ .status = .{ .phase = .prefill, .position = 768, .target = 1226 } });
    const row = try painted(a, status, .{ .width = 120, .th = .{ .kind = .plain }, .elapsed_seconds = 6 });
    // 768 tokens in 6 s leaves 458 at the same rate: about 4 seconds.
    try testing.expect(std.mem.startsWith(u8, row, " ● reading 768/1.2k ~4s   "));
    // Before the first chunk there is nothing to extrapolate from.
    var fresh: Status = .{ .busy = true };
    fresh.apply(.{ .status = .{ .phase = .prefill, .position = 0, .target = 1226 } });
    try testing.expect(fresh.eta(3) == null);
    const early = try painted(a, fresh, .{ .width = 120, .th = .{ .kind = .plain }, .elapsed_seconds = 3 });
    try testing.expect(std.mem.indexOf(u8, early, "reading 0/1.2k ") != null);
    try testing.expect(std.mem.indexOf(u8, early, "~") == null);
    try testing.expect(std.mem.indexOf(u8, early, "↓— ↑— tok/s") != null);
}

test "a decoding bar names its phase, and the end freezes the measurements" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .message = "generating", .live = .answering, .speculative = true, .draft_length = 4 };
    status.apply(.{ .status = .{ .phase = .decode, .position = 12, .target = 400, .rates = .{ .prefill = 84.26, .decode = 26.1 } } });
    const row = try painted(a, status, .{ .width = 120, .th = .{ .kind = .plain }, .phase_seconds = 2.4 });
    try testing.expect(std.mem.startsWith(u8, row, " ● answering 2s   "));
    try testing.expect(std.mem.indexOf(u8, row, "↓84 ↑26 tok/s") != null);

    status.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{
        .prompt_tokens = 31,
        .generated = 400,
        .prefill_seconds = 0.5,
        .decode_seconds = 10,
        .accepted_per_step = 2.33,
        .replay = .{ .cause = "cancel", .prefilled = 31, .restored = 15800 },
    } } });
    const done = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(!status.busy);
    try testing.expect(std.mem.startsWith(u8, done, " ○ generating "));
    try testing.expect(std.mem.indexOf(u8, done, "last turn ↓62 ↑40 tok/s") != null); // 31 / 0.5, 399 / 10
    try testing.expect(std.mem.indexOf(u8, done, "draft 4 (2.33 kept)") != null);
    // A 31-token replay is below the bar's threshold: its figures stay in
    // the session file, not on the row.
    try testing.expect(std.mem.indexOf(u8, done, "re-read") == null);
    try testing.expect(std.mem.indexOf(u8, done, "15800") == null);

    // A turn that produced one token has no decode interval to divide by.
    var single: Status = .{};
    single.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .generated = 1, .decode_seconds = 0.1 } } });
    try testing.expect(single.rates.decode == null);
}

test "a busy bar shows the loop's step against its budget" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .message = "prefill", .step = 3, .budget = 16 };
    status.apply(.{ .status = .{ .phase = .prefill, .position = 10, .target = 100 } });
    const row = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, row, "   step 3/16   ") != null);
    try testing.expect(std.mem.indexOf(u8, row, "steering") == null);
    status.steering = 2;
    const steering_row = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, steering_row, "step 3/16   steering ×2   ") != null);
    // An idle bar carries no step: the loop is not running.
    const idle: Status = .{};
    const idle_row = try painted(a, idle, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, idle_row, "step ") == null);
}

test "the bar truncates to its width instead of wrapping, in either glyph set" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const status: Status = .{ .message = "generating", .context_used = 30000, .context_capacity = 32768, .effort = "xhigh" };
    for ([_]theme.GlyphSet{ .unicode, .ascii }) |glyphs| {
        for ([_]usize{ 20, 40, 100, 400 }) |width| {
            const row = try status.paint(a, .{ .width = width, .th = .{ .kind = .truecolor, .glyph_set = glyphs } });
            try testing.expectEqual(width, view.styledWidth(row));
            try testing.expect(std.mem.indexOfScalar(u8, row, '\n') == null);
        }
    }
}

test "a running tool takes the activity cell, timed from its call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .message = "generating", .phase = .decode, .live = .thinking, .step = 2, .budget = 25, .context_used = 2310, .context_capacity = 13312 };
    const thinking = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain }, .phase_seconds = 6 });
    try testing.expect(std.mem.startsWith(u8, thinking, " ● thinking 6s   step 2/25   ▰▱▱▱▱▱▱▱▱▱ 17% of 13k"));
    status.running = .{ .name = "Bash", .seconds = 6.8 };
    const running = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain }, .phase_seconds = 31 });
    try testing.expect(std.mem.startsWith(u8, running, " ● running Bash 6s   step 2/25"));
    // An idle bar never names a tool.
    status.busy = false;
    try testing.expect(std.mem.indexOf(u8, try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } }), "running") == null);
}

test "the bar names a replay only from 1,024 re-read tokens, in plain words" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .context_used = 2310, .context_capacity = 12288 };
    status.replay = .{ .cause = "cancel", .prefilled = 260, .restored = 1964 };
    const small = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, small, "re-read") == null);
    try testing.expect(std.mem.indexOf(u8, small, "1964") == null);
    status.replay = .{ .cause = "cancel", .prefilled = 2300, .restored = 1964 };
    const large = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, large, "   re-read 2.3k tokens (after a cancel)") != null);
    try testing.expect(std.mem.indexOf(u8, large, "restored") == null);
    status.replay = .{ .cause = "rewrite", .prefilled = replay_shown };
    try testing.expect(std.mem.indexOf(u8, try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } }), "re-read 1.0k tokens (an earlier message changed)") != null);
    status.replay = .{ .cause = "effort", .prefilled = replay_shown - 1 };
    try testing.expect(std.mem.indexOf(u8, try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } }), "re-read") == null);
}

test "a call being written names its tool and size, and the limits are marked" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var status: Status = .{ .busy = true, .message = "generating", .phase = .decode, .step = 31, .budget = 32, .context_used = 50000, .context_capacity = 65536, .context_ceiling = 59392, .writing = .{ .name = "Write", .bytes = 3277 } };
    const row = try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } });
    try testing.expect(std.mem.startsWith(u8, row, " ● composing Write 3.2 KB   step 31/32   ▰▰▰▰▰▰▰▱▱▱ 76% of 64k"));
    // 76 % of the window is past 80 % of the ceiling: the gauge and the
    // share take the warning colour, as the budget's last steps do.
    const th: theme.Theme = .{ .kind = .c16 };
    const colored = try status.paint(a, .{ .width = 160, .th = th });
    const warning = th.paint(.warning);
    try testing.expect(std.mem.indexOf(u8, colored, try std.mem.concat(a, u8, &.{ warning, "step 31/32" })) != null);
    try testing.expect(std.mem.indexOf(u8, colored, try std.mem.concat(a, u8, &.{ warning, "▰▰▰▰▰▰▰" })) != null);
    try testing.expect(std.mem.indexOf(u8, colored, try std.mem.concat(a, u8, &.{ warning, "76%" })) != null);
    // A call whose name has not streamed yet.
    status.writing = .{ .name = "", .bytes = 0 };
    try testing.expect(std.mem.startsWith(u8, try painted(a, status, .{ .width = 160, .th = .{ .kind = .plain } }), " ● composing a call   step"));
}
