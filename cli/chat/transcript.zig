//! The transcript: events in, rows out, and the rule that a completed block
//! is written to the terminal exactly once.
//!
//! A finished turn belongs to the terminal's scrollback and is never
//! repainted, while a bounded live region at the bottom holds what is still
//! moving (docs/spec.md § The agent, Surface). This module draws that line: it
//! keeps the current turn's blocks, each *closed* or open, and offers three
//! views:
//!
//! - `takeClosed` — rows for everything closed since the last call, marked
//!   written so it cannot return twice; an answer flushes whatever
//!   `markdown.split` says is stable, about a line at a time, so it moves
//!   to the scrollback while written.
//! - `liveRows` — rows for what is still open, tail-clamped under a
//!   `… N lines above` marker; nothing is lost, it appears in full on close.
//! - `replayRows` — every written block again, for a fold toggle or a resize;
//!   the caller rewrites as many rows as the count changed by.
//!
//! The transcript copies what it keeps: events borrow their strings
//! (`event.zig`), blocks own theirs, and the three views allocate rows from a
//! short-lived caller arena. `Block` is a tagged union, so the renderer's
//! switch is exhaustive.
const std = @import("std");
const screen = @import("term").screen;
const theme = @import("term").theme;
const markdown = @import("term").markdown;
const view = @import("term").view;
const diff = @import("agent").diff;
const Event = @import("agent").event.Event;
const event_mod = @import("agent").event;

const Allocator = std.mem.Allocator;
pub const Row = screen.Row;

/// Above this many display rows a diff folds under an `… N lines` marker; a
/// whole-file rewrite should not push the live region off the screen.
pub const max_diff_rows: usize = 40;
/// At or above this terminal width a diff is drawn side by side (old | new);
/// below it there is not room for two readable panes, so the unified
/// single-column form is used instead.
pub const side_by_side_min_width: usize = 96;

/// One block of the transcript. The kinds are the specification's, and phase
/// 2 produces the three this phase only renders (tool call, tool result,
/// diff).
pub const Block = union(enum) {
    user: User,
    thinking: Thinking,
    answer: Answer,
    tool_call: struct { id: event_mod.Id, name: []u8, summary: []u8, detail: ?[]u8 = null, running: bool = true, failed: bool = false, cancelled: bool = false },
    tool_result: struct { id: event_mod.Id, text: []u8, truncated: bool, is_error: bool, cancelled: bool = false, summary: []u8, seconds: f64 = 0, exit_code: ?u8 = null },
    diff: Diff,
    notice: []u8,
    /// A command's answer, at the terminal's own foreground.
    info: []u8,
    /// The end of a turn: its stop marker, if it needs one, and the blank row
    /// that separates it from the next turn.
    turn_end: struct { stop: event_mod.StopReason },
    /// What a run of tool calls amounted to (`Read 2 files, ran 1 shell
    /// command`), written where the model's text resumes after them.
    ops: []u8,
    /// The dim row under a turn of several steps, whole and without its
    /// time breakdown: the renderer takes the short one when the whole does
    /// not fit the width.
    turn_summary: struct { full: []u8, short: []u8 },

    /// A prompt and the detail row per attachment under it; a detail may
    /// carry an inline preview: a raw row placed over `rows` blank ones.
    pub const User = struct {
        text: []u8,
        details: std.ArrayList(Detail) = .empty,
    };
    pub const Detail = struct { label: []u8, preview: ?[]u8 = null, rows: usize = 0 };

    pub const Thinking = struct {
        text: std.ArrayList(u8) = .empty,
        /// The step's reasoning time, from its first reasoning token to the
        /// end of the channel; null while the block is open and after a cancelled turn
        /// (the bare label). Zero when a replayed session never kept it.
        seconds: ?f64 = null,
        closed: bool = false,
    };

    /// A mutation's change: the path and the structured rows, both owned.
    pub const Diff = struct { path: []u8, rows: []diff.Row };

    pub const Answer = struct {
        text: std.ArrayList(u8) = .empty,
        /// Bytes already written above the live region.
        flushed: usize = 0,
        /// What the render of `text[0..flushed]` left for the rest: the
        /// fence it stopped inside, with its highlighter state.
        carry: markdown.Carry = .{},
        closed: bool = false,
    };

    fn deinit(self: *Block, alloc: Allocator) void {
        switch (self.*) {
            .notice, .info, .ops => |text| alloc.free(text),
            .turn_summary => |t| {
                alloc.free(t.full);
                alloc.free(t.short);
            },
            .user => |*u| {
                alloc.free(u.text);
                for (u.details.items) |d| {
                    alloc.free(d.label);
                    if (d.preview) |p| alloc.free(p);
                }
                u.details.deinit(alloc);
            },
            .thinking => |*t| t.text.deinit(alloc),
            .answer => |*a| a.text.deinit(alloc),
            .tool_call => |c| {
                alloc.free(c.name);
                alloc.free(c.summary);
                if (c.detail) |detail| alloc.free(detail);
            },
            .tool_result => |r| {
                alloc.free(r.text);
                alloc.free(r.summary);
            },
            .diff => |d| {
                alloc.free(d.path);
                diff.freeRows(alloc, d.rows);
            },
            .turn_end => {},
        }
    }

    /// Whether the block can still change. The two streaming kinds answer
    /// false until they close, and a tool call stays open until the result
    /// with the same id arrives, so its line keeps a spinner in the live
    /// region rather than being written to the scrollback before it settles.
    fn closed(self: Block) bool {
        return switch (self) {
            .thinking => |t| t.closed,
            .answer => |a| a.closed,
            .tool_call => |c| !c.running,
            else => true,
        };
    }
};

/// Tool calls counted by what they did, for the `ops` row. A call counts
/// when its result arrives; a failed one (its row red) counts only as
/// failed, a cancelled one only as cancelled.
pub const OpsCount = struct {
    reads: usize = 0,
    searches: usize = 0,
    commands: usize = 0,
    writes: usize = 0,
    web_searches: usize = 0,
    fetches: usize = 0,
    failed: usize = 0,
    cancelled: usize = 0,

    fn any(self: OpsCount) bool {
        return self.reads + self.searches + self.commands + self.writes + self.web_searches + self.fetches + self.failed + self.cancelled > 0;
    }

    fn add(self: *OpsCount, name: []const u8, is_error: bool, cancelled: bool) void {
        if (cancelled) self.cancelled += 1 else if (is_error) self.failed += 1 else if (std.mem.eql(u8, name, "read_file")) self.reads += 1 else if (std.mem.eql(u8, name, "grep") or std.mem.eql(u8, name, "glob")) self.searches += 1 else if (std.mem.eql(u8, name, "bash")) self.commands += 1 else if (isWrite(name)) self.writes += 1 else if (std.mem.eql(u8, name, "web_search") or std.mem.eql(u8, name, "web_context")) self.web_searches += 1 else if (std.mem.eql(u8, name, "web_fetch")) self.fetches += 1 else self.commands += 1;
    }

    /// `Read 2 files, searched 3 times, ran 1 shell command, wrote 1 file,
    /// searched the web 2 times, fetched 1 page, 2 calls failed, 1
    /// cancelled`; alone, `1 call cancelled`.
    fn text(self: OpsCount, a: Allocator) ![]u8 {
        var w: std.Io.Writer.Allocating = .init(a);
        var parts: usize = 0;
        if (self.reads > 0) try part(&w.writer, &parts, "Read {d} file{s}", self.reads);
        if (self.searches > 0) try part(&w.writer, &parts, "searched {d} time{s}", self.searches);
        if (self.commands > 0) try part(&w.writer, &parts, "ran {d} shell command{s}", self.commands);
        if (self.writes > 0) try part(&w.writer, &parts, "wrote {d} file{s}", self.writes);
        if (self.web_searches > 0) try part(&w.writer, &parts, "searched the web {d} time{s}", self.web_searches);
        if (self.fetches > 0) try part(&w.writer, &parts, "fetched {d} page{s}", self.fetches);
        if (self.failed > 0) try part(&w.writer, &parts, "{d} call{s} failed", self.failed);
        if (self.cancelled > 0) {
            if (parts > 0) {
                try w.writer.print(", {d} cancelled", .{self.cancelled});
                parts += 1;
            } else try part(&w.writer, &parts, "{d} call{s} cancelled", self.cancelled);
        }
        const out = try w.toOwnedSlice();
        if (out.len > 0) out[0] = std.ascii.toUpper(out[0]);
        return out;
    }

    fn part(w: *std.Io.Writer, parts: *usize, comptime fmt: []const u8, n: usize) !void {
        if (parts.* > 0) try w.writeAll(", ");
        try w.print(fmt, .{ n, if (n == 1) "" else "s" });
        parts.* += 1;
    }
};

fn isWrite(name: []const u8) bool {
    return std.mem.eql(u8, name, "write_file") or std.mem.eql(u8, name, "edit_file");
}

/// What every rendering needs: the width to wrap at and the palette.
pub const Render = struct { width: usize, th: theme.Theme };

/// The live region's view: the same, plus the rows it can spend and the label
/// of a thinking block that has not closed yet. The label is the caller's
/// because it animates from a clock, and this module takes no `Io`.
pub const Live = struct {
    width: usize,
    th: theme.Theme,
    budget: usize,
    thinking_label: []const u8 = "",
    /// The spinner frame drawn before a running tool call. The caller owns it
    /// because it advances from a clock; the transcript has no `Io`. Empty
    /// falls back to the settled call glyph.
    spinner: []const u8 = "",
    /// The running dot's phase: lit or dim. The caller alternates it on its
    /// repaint cadence, so a long call blinks slowly.
    pulse: bool = true,
    /// Seconds the running call has run, from the caller's clock; shown
    /// after its row from the first whole second.
    call_seconds: f64 = 0,
};

/// The tool views Ctrl-O cycles through, in order.
pub const ToolView = enum {
    /// The call row, its detail, and the result's one summary row.
    summary,
    /// The summary and the result's text under it, up to `max_output_rows`.
    output,
    /// The call row alone; a diff keeps its header.
    folded,

    pub fn next(self: ToolView) ToolView {
        return switch (self) {
            .summary => .output,
            .output => .folded,
            .folded => .summary,
        };
    }
};

/// Above this many display rows a result's text folds under an `… N more
/// lines` marker; the whole text is in the session file.
pub const max_output_rows: usize = 40;

pub const Transcript = struct {
    alloc: Allocator,
    /// Tool calls since the last `ops` row, by kind, for the next one.
    ops: OpsCount = .{},
    blocks: std.ArrayList(Block) = .empty,
    /// Blocks fully written above the live region.
    written: usize = 0,
    /// Rows those blocks occupy, for a fold or resize replay.
    rows: usize = 0,
    /// Fold state of thinking blocks, toggled by Tab. It applies to whatever
    /// is rendered next; blocks already scrolled out of reach keep what they
    /// were printed with, which is the rendering model's rule.
    expanded: bool = false,
    /// How much of each tool call is shown, cycled by Ctrl-O. The same rule
    /// as `expanded`.
    tools: ToolView = .summary,

    pub fn deinit(self: *Transcript) void {
        self.clear();
        self.blocks.deinit(self.alloc);
    }

    /// Drops every block: a new turn, a new session. The rows already written
    /// stay in the terminal's scrollback, where they belong.
    pub fn reset(self: *Transcript) void {
        self.clear();
        self.written = 0;
        self.rows = 0;
        self.ops = .{};
    }

    fn clear(self: *Transcript) void {
        for (self.blocks.items) |*block| block.deinit(self.alloc);
        self.blocks.clearRetainingCapacity();
    }

    /// Closes the streaming blocks without ending the turn. The live path
    /// closes them with `turn_end`; a replay of a stored conversation emits
    /// each assistant step in turn and needs the next step's answer to open a
    /// fresh block rather than grow one already written.
    pub fn closeOpen(self: *Transcript) void {
        for (self.blocks.items) |*block| switch (block.*) {
            .thinking => |*t| t.closed = true,
            .answer => |*a| a.closed = true,
            else => {},
        };
    }

    /// Is anything still open, or unwritten?
    pub fn pending(self: *const Transcript) bool {
        return self.written < self.blocks.items.len;
    }

    // ----- events -----

    pub fn apply(self: *Transcript, e: Event) !void {
        switch (e) {
            .user => |text| try self.blocks.append(self.alloc, .{ .user = .{ .text = try self.alloc.dupe(u8, text) } }),
            .attachment => |a| {
                // A detail belongs under the prompt it came with; anywhere
                // else it is still worth a line.
                if (self.blocks.items.len > 0 and self.blocks.items[self.blocks.items.len - 1] == .user) {
                    const user = &self.blocks.items[self.blocks.items.len - 1].user;
                    const label = try self.alloc.dupe(u8, a.label);
                    errdefer self.alloc.free(label);
                    const preview: ?[]u8 = if (a.preview) |p| try self.alloc.dupe(u8, p.sequence) else null;
                    errdefer if (preview) |p| self.alloc.free(p);
                    try user.details.append(self.alloc, .{ .label = label, .preview = preview, .rows = if (a.preview) |p| p.rows else 0 });
                } else {
                    try self.blocks.append(self.alloc, .{ .notice = try self.alloc.print("  {s}", .{a.label}) });
                }
            },
            .notice => |text| {
                // The calls above a notice are counted above it, so a budget
                // stop reads after what the turn did.
                try self.summarizeOps();
                try self.blocks.append(self.alloc, .{ .notice = try self.alloc.dupe(u8, text) });
            },
            .info => |text| try self.blocks.append(self.alloc, .{ .info = try self.alloc.dupe(u8, text) }),
            .thinking_delta => |text| {
                try self.summarizeOps();
                const block = try self.openThinking();
                try block.text.appendSlice(self.alloc, text);
            },
            .thinking_end => |seconds| {
                const block = try self.openThinking();
                block.seconds = seconds;
                block.closed = true;
            },
            .answer_delta => |text| {
                try self.summarizeOps();
                const block = try self.openAnswer();
                try block.text.appendSlice(self.alloc, text);
            },
            .tool_call => |call| {
                // A call ends the step's text: an answer streamed before it
                // would otherwise stay open until the turn ends and hold
                // everything after it in the live region.
                self.closeOpen();
                const name = try self.alloc.dupe(u8, call.name);
                errdefer self.alloc.free(name);
                const summary = try self.alloc.dupe(u8, call.summary);
                errdefer self.alloc.free(summary);
                const detail: ?[]u8 = if (call.detail) |detail| try self.alloc.dupe(u8, detail) else null;
                errdefer if (detail) |d| self.alloc.free(d);
                try self.blocks.append(self.alloc, .{ .tool_call = .{ .id = call.id, .name = name, .summary = summary, .detail = detail } });
            },
            .tool_result => |result| {
                // The call this result answers is settled now: its line stops
                // animating and can be written to the scrollback.
                for (self.blocks.items) |*block| {
                    if (block.* == .tool_call and block.tool_call.id == result.id and block.tool_call.running) {
                        block.tool_call.running = false;
                        block.tool_call.cancelled = result.cancelled;
                        block.tool_call.failed = result.is_error and !result.cancelled;
                        self.ops.add(block.tool_call.name, result.is_error, result.cancelled);
                    }
                }
                const text = try self.alloc.dupe(u8, result.text);
                errdefer self.alloc.free(text);
                const summary = try self.alloc.dupe(u8, result.summary);
                errdefer self.alloc.free(summary);
                try self.blocks.append(self.alloc, .{ .tool_result = .{ .id = result.id, .text = text, .truncated = result.truncated, .is_error = result.is_error, .cancelled = result.cancelled, .summary = summary, .seconds = result.seconds, .exit_code = result.exit_code } });
            },
            .diff => |d| {
                const path = try self.alloc.dupe(u8, d.path);
                errdefer self.alloc.free(path);
                const rows = try diff.cloneRows(self.alloc, d.rows);
                errdefer diff.freeRows(self.alloc, rows);
                try self.blocks.append(self.alloc, .{ .diff = .{ .path = path, .rows = rows } });
            },
            // A status beat is the bar's, not the transcript's: it describes
            // the turn's progress, never a row of the conversation.
            .status, .call_progress => {},
            .turn_end => |end| {
                // Everything still open is final now, whatever it was waiting
                // for: a cancelled turn keeps the text it reached.
                for (self.blocks.items) |*block| switch (block.*) {
                    .thinking => |*t| t.closed = true,
                    .answer => |*a| a.closed = true,
                    // A call no result answered (the turn failed between
                    // them) settles as failed, or it would hold back every
                    // row after it, the failure's notice included.
                    .tool_call => |*c| if (c.running) {
                        c.running = false;
                        c.failed = true;
                    },
                    else => {},
                };
                try self.summarizeOps();
                // The answer is the last thing on screen; the tool rows that
                // said "cut" have scrolled away, so the warning goes under it.
                var note: [192]u8 = undefined;
                if (end.stats.partialNote(&note)) |text| try self.blocks.append(self.alloc, .{ .notice = try self.alloc.dupe(u8, text) });
                if (try self.turnSummary(end.stats)) |summary| {
                    errdefer {
                        self.alloc.free(summary.full);
                        self.alloc.free(summary.short);
                    }
                    try self.blocks.append(self.alloc, .{ .turn_summary = .{ .full = summary.full, .short = summary.short } });
                }
                try self.blocks.append(self.alloc, .{ .turn_end = .{ .stop = end.stop } });
            },
        }
    }

    /// The dim row under a turn of several steps: what it took, where the
    /// time went, and what it changed (`— 9 steps · 1m 52s (prefill 14s,
    /// decode 58s, tools 31s) · 2 files changed: index.html, app.js`), the
    /// files from the turn's diffs; `short` leaves out the parenthesis.
    /// Both owned; null for a one-step turn.
    fn turnSummary(self: *Transcript, stats: event_mod.TurnStats) !?struct { full: []u8, short: []u8 } {
        if (stats.steps < 2) return null;
        var head: std.Io.Writer.Allocating = .init(self.alloc);
        defer head.deinit();
        try head.writer.print("  — {d} steps · ", .{stats.steps});
        const whole: u64 = @intFromFloat(@max(0, @round(stats.wall_seconds)));
        if (whole >= 60) try head.writer.print("{d}m {d}s", .{ whole / 60, whole % 60 }) else try head.writer.print("{d}s", .{whole});
        var times: std.Io.Writer.Allocating = .init(self.alloc);
        defer times.deinit();
        const parts = [_]struct { name: []const u8, seconds: f64 }{
            .{ .name = "prefill", .seconds = stats.prefill_seconds },
            .{ .name = "decode", .seconds = stats.decode_seconds },
            .{ .name = "tools", .seconds = stats.tool_seconds },
        };
        for (parts) |part| if (part.seconds >= 0.05) {
            try times.writer.writeAll(if (times.written().len == 0) " (" else ", ");
            try times.writer.print("{s} ", .{part.name});
            try writeDuration(&times.writer, part.seconds);
        };
        if (times.written().len > 0) try times.writer.writeByte(')');
        var out: std.Io.Writer.Allocating = .init(self.alloc);
        defer out.deinit();
        const w = &out.writer;
        var paths: [64][]const u8 = undefined;
        var count: usize = 0;
        for (self.blocks.items) |block| if (block == .diff) {
            const path = block.diff.path;
            const seen = for (paths[0..count]) |p| {
                if (std.mem.eql(u8, p, path)) break true;
            } else false;
            if (!seen and count < paths.len) {
                paths[count] = path;
                count += 1;
            }
        };
        if (count > 0) {
            try w.print(" · {d} file{s} changed: ", .{ count, if (count == 1) "" else "s" });
            const shown = @min(count, 4);
            for (paths[0..shown], 0..) |p, i| {
                if (i > 0) try w.writeAll(", ");
                try view.safe(w, std.fs.path.basename(p));
            }
            if (count > shown) try w.print(" (+{d})", .{count - shown});
            if (stats.unverified_edits) try w.writeAll(" · not checked");
        }
        if (stats.compactions == 1)
            try w.writeAll(" · compacted")
        else if (stats.compactions > 1)
            try w.print(" · compacted ×{d}", .{stats.compactions});
        const full = try std.mem.concat(self.alloc, u8, &.{ head.written(), times.written(), out.written() });
        errdefer self.alloc.free(full);
        const short = try std.mem.concat(self.alloc, u8, &.{ head.written(), out.written() });
        return .{ .full = full, .short = short };
    }

    /// Writes the `ops` row for the calls made since the last one, if any.
    /// Called where the model's text resumes and at the end of a turn.
    fn summarizeOps(self: *Transcript) !void {
        if (!self.ops.any()) return;
        const text = try self.ops.text(self.alloc);
        errdefer self.alloc.free(text);
        try self.blocks.append(self.alloc, .{ .ops = text });
        self.ops = .{};
    }

    /// The open thinking block, created when there is none. Only the *last*
    /// block can be open, which is what keeps the rule intact: a block that
    /// has been written never changes again, so a model that reopened its
    /// reasoning channel after answering would start a second block rather
    /// than grow one whose rows are already in the scrollback.
    fn openThinking(self: *Transcript) !*Block.Thinking {
        if (self.blocks.lastPtr()) |last| {
            if (last.* == .thinking and !last.thinking.closed) return &last.thinking;
        }
        const block = try self.blocks.addOne(self.alloc);
        block.* = .{ .thinking = .{} };
        return &block.thinking;
    }

    fn openAnswer(self: *Transcript) !*Block.Answer {
        if (self.blocks.lastPtr()) |last| {
            if (last.* == .answer and !last.answer.closed) return &last.answer;
        }
        const block = try self.blocks.addOne(self.alloc);
        block.* = .{ .answer = .{} };
        return &block.answer;
    }

    // ----- views -----

    /// Rows for everything that closed since the last call, marked written.
    /// The caller inserts them above the live region; calling it twice
    /// returns the second time only what closed in between, which is the
    /// "exactly once" rule of the rendering model.
    pub fn takeClosed(self: *Transcript, a: Allocator, options: Render) ![]const Row {
        var out: std.ArrayList(Row) = .empty;
        while (self.written < self.blocks.items.len) {
            const block = &self.blocks.items[self.written];
            if (!block.closed()) {
                // An open answer still flushes the markdown blocks that have
                // closed inside it; everything after it waits its turn.
                if (block.* == .answer) try self.flushAnswer(a, &out, self.written, &block.answer, options);
                break;
            }
            if (self.written > 0 and needsGap(self.blocks.items[self.written - 1], block.*)) {
                const already_started = block.* == .answer and (block.answer.flushed > 0 or block.answer.text.items.len == 0);
                if (!already_started) try out.append(a, .{ .text = "" });
            }
            try self.render(a, &out, block.*, options, .remainder);
            if (block.* == .answer) block.answer.flushed = block.answer.text.items.len;
            self.written += 1;
        }
        self.rows += out.items.len;
        return out.items;
    }

    /// The stable part of an answer that is still being written: the one
    /// place a streaming answer moves to the scrollback.
    fn flushAnswer(self: *Transcript, a: Allocator, out: *std.ArrayList(Row), index: usize, answer: *Block.Answer, options: Render) !void {
        const rest = answer.text.items[answer.flushed..];
        const stable = markdown.split(rest, answer.carry).closed;
        if (stable.len == 0) return;
        if (answer.flushed == 0 and index > 0 and needsGap(self.blocks.items[index - 1], self.blocks.items[index])) {
            try out.append(a, .{ .text = "" });
        }
        try self.pushMarkdown(a, out, stable, options, &answer.carry);
        answer.flushed += stable.len;
    }

    /// Rows for what is still open, tail-clamped to the budget.
    pub fn liveRows(self: *Transcript, a: Allocator, options: Live) ![]const Row {
        var out: std.ArrayList(Row) = .empty;
        var budget = options.budget;
        const shape: Render = .{ .width = options.width, .th = options.th };
        for (self.blocks.items[self.written..], self.written..) |block, idx| {
            var produced: std.ArrayList(Row) = .empty;
            if (idx > 0 and needsGap(self.blocks.items[idx - 1], block)) {
                const skip_gap = block == .answer and (block.answer.flushed > 0 or block.answer.text.items.len == 0);
                if (!skip_gap) try produced.append(a, .{ .text = "" });
            }
            switch (block) {
                .thinking => |t| {
                    // The open label animates, so it is the caller's; a block
                    // that closed but is not written yet wears its fold label.
                    // The text under it is shown only when unfolded, and only its tail.
                    const label = if (t.closed) try foldLabel(a, t, self.expanded, options.th) else options.thinking_label;
                    try produced.append(a, .{ .text = label, .style = .thinking_header });
                    if (self.expanded and t.text.items.len > 0) {
                        try produced.append(a, .{ .text = "" });
                        const text = try wrapped(a, t.text.items, options.width, .thinking);
                        try appendTail(a, &produced, text, @max(budget / 2, 1), options.th);
                    }
                },
                .answer => |ans| {
                    // Everything up to `flushed` is already in the scrollback:
                    // the region holds what is not stable yet (the line being
                    // written, a table, a held paragraph), raw until it is.
                    try pushRaw(a, &produced, ans.text.items[ans.flushed..], options.width);
                },
                .tool_call => |call| {
                    // A running call keeps its dot pulsing here, in the
                    // region, until the result settles it into the scrollback.
                    if (call.running) {
                        var row = try callRow(a, call, options.th, options.pulse);
                        if (options.call_seconds >= 1) row.text = try a.print("{s} {s}· {d:.0}s{s}", .{ row.text, options.th.paint(.dim), @floor(options.call_seconds), theme.reset });
                        try produced.append(a, row);
                        if (call.detail) |detail| if (self.tools != .folded) try pushDetail(a, &produced, options.th.glyphs(), detail, options.width, .tool_result);
                    } else try self.render(a, &produced, block, shape, .remainder);
                },
                else => try self.render(a, &produced, block, shape, .remainder),
            }
            const before = out.items.len;
            try appendTail(a, &out, produced.items, @max(budget, 1), options.th);
            budget -|= out.items.len - before;
        }
        return out.items;
    }

    /// Every written block rendered again: what a fold toggle or a resize
    /// rewrites. `rows` is updated to the new count, so the caller passes the
    /// old one to `Screen.replaceAbove` and this becomes the new height.
    pub fn replayRows(self: *Transcript, a: Allocator, options: Render) ![]const Row {
        var out: std.ArrayList(Row) = .empty;
        for (self.blocks.items[0..self.written], 0..) |block, idx| {
            if (idx > 0 and needsGap(self.blocks.items[idx - 1], block)) {
                const empty_answer = block == .answer and block.answer.text.items.len == 0;
                if (!empty_answer) try out.append(a, .{ .text = "" });
            }
            try self.render(a, &out, block, options, .written);
        }
        // A partially flushed answer is written up to `flushed` and no further.
        if (self.written < self.blocks.items.len) {
            const block = self.blocks.items[self.written];
            if (block == .answer and block.answer.flushed > 0) {
                if (self.written > 0 and needsGap(self.blocks.items[self.written - 1], block)) {
                    try out.append(a, .{ .text = "" });
                }
                var carry: markdown.Carry = .{};
                try self.pushMarkdown(a, &out, block.answer.text.items[0..block.answer.flushed], options, &carry);
            }
        }
        self.rows = out.items.len;
        return out.items;
    }

    // ----- block rendering -----

    /// Which part of a streaming block a render covers: what has *not* been
    /// written yet (an insertion above the region) or what *has* (a replay of
    /// the scrollback). Every other block kind renders the same either way.
    const Scope = enum { remainder, written };

    /// One block's rows. `render` is the definition of what each event kind
    /// looks like; the three views above only decide how much of it is shown
    /// and where it goes.
    fn render(self: *const Transcript, a: Allocator, out: *std.ArrayList(Row), block: Block, options: Render, scope: Scope) !void {
        const th = options.th;
        const gl = th.glyphs();
        switch (block) {
            .user => |u| {
                try pushWrapped(a, out, u.text, options.width, .user);
                for (u.details.items) |d| {
                    try pushDetail(a, out, gl, d.label, options.width, .dim);
                    if (d.preview) |p| {
                        // The blank rows make room; the raw row climbs over
                        // them, places the image, and comes back, so the
                        // picture sits above the cursor and below the label.
                        var n: usize = 0;
                        while (n < d.rows) : (n += 1) try out.append(a, .{ .text = "" });
                        try out.append(a, .{ .text = try a.print("\x1b[{d}A{s}\x1b[{d}B", .{ d.rows, p, d.rows }), .raw = true });
                        continue;
                    }
                }
                try out.append(a, .{ .text = "" });
            },
            .thinking => |t| {
                try out.append(a, .{ .text = try foldLabel(a, t, self.expanded, th), .style = .thinking_header });
                if (self.expanded and t.text.items.len > 0) {
                    try out.append(a, .{ .text = "" });
                    try pushWrapped(a, out, t.text.items, options.width, .thinking);
                }
            },
            .answer => |ans| {
                // The remainder continues from where the flushed part
                // stopped; the written part is one render from the start.
                var carry: markdown.Carry = if (scope == .remainder) ans.carry else .{};
                try self.pushMarkdown(a, out, switch (scope) {
                    .remainder => ans.text.items[ans.flushed..],
                    .written => ans.text.items[0..ans.flushed],
                }, options, &carry);
            },
            .tool_call => |call| {
                try out.append(a, try callRow(a, call, th, true));
                if (call.detail) |detail| if (self.tools != .folded) try pushDetail(a, out, gl, detail, options.width, .tool_result);
            },
            .ops => |text| try pushWrapped(a, out, text, options.width, .dim),
            .turn_summary => |t| try pushWrapped(a, out, if (view.width(t.full) <= options.width) t.full else t.short, options.width, .dim),
            .tool_result => |result| {
                // The result text is the model's; the reader gets one row
                // (the tool's summary), or the message when the call failed,
                // and the text itself in the output view.
                // A call that ran a second or more says how long, after
                // the row it settles on.
                if (self.tools == .folded) {} else if (result.cancelled) {
                    // The text is the model's, ending in the tool's note; the
                    // row says what happened and the output view shows it.
                    try pushDetail(a, out, gl, try cancelledRow(a, result.summary, result.seconds), options.width, .dim);
                    if (self.tools == .output) try pushOutput(a, out, gl, result.text, options.width);
                } else if (self.tools == .output) {
                    if (result.summary.len > 0 or ranLong(result.seconds)) try pushDetail(a, out, gl, try timed(a, result.summary, result.seconds), options.width, if (result.is_error) .error_text else .dim);
                    if (result.exit_code) |code| {
                        // A command's output ends with its status on a line
                        // of its own, in place of the model's note.
                        try pushOutput(a, out, gl, withoutExitNote(result.text), options.width);
                        try out.append(a, .{ .text = try a.print("  exit {d}", .{code}), .style = if (code == 0) .dim else .error_text });
                    } else try pushOutput(a, out, gl, result.text, options.width);
                } else if (result.is_error and result.summary.len > 0) {
                    // A command that failed: the reason in red (`exit 1`),
                    // then the output's last lines as they are, where its
                    // error usually is; the tool's own notes stay out.
                    try pushDetail(a, out, gl, try timed(a, result.summary, result.seconds), options.width, .error_text);
                    var body = std.mem.trimEnd(u8, result.text, "\n");
                    while (std.mem.lastIndexOfScalar(u8, body, '\n')) |nl| {
                        if (!std.mem.startsWith(u8, body[nl + 1 ..], "[bash:")) break;
                        body = std.mem.trimEnd(u8, body[0..nl], "\n");
                    } else if (std.mem.startsWith(u8, body, "[bash:")) body = "";
                    const tail = tailRows(body, max_error_rows);
                    if (tail.len < body.len) try out.append(a, .{ .text = try a.print("  {s}", .{gl.ellipsis}), .style = .dim });
                    if (tail.len > 0) {
                        var lines = std.mem.splitScalar(u8, tail, '\n');
                        while (lines.next()) |line| try pushWrapped(a, out, try a.print("  {s}", .{line}), options.width, .dim);
                    }
                } else if (result.is_error) {
                    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, result.text, "\n"), '\n');
                    var shown: usize = 0;
                    while (lines.next()) |line| : (shown += 1) {
                        if (shown == max_error_rows) {
                            try out.append(a, .{ .text = try a.print("  {s}", .{gl.ellipsis}), .style = .dim });
                            break;
                        }
                        if (shown == 0) try pushDetail(a, out, gl, try timed(a, line, result.seconds), options.width, .error_text) else try pushWrapped(a, out, try a.print("  {s}", .{line}), options.width, .error_text);
                    }
                } else if (result.summary.len > 0) {
                    try pushDetail(a, out, gl, try timed(a, result.summary, result.seconds), options.width, .dim);
                } else if (result.truncated) {
                    try pushDetail(a, out, gl, try timed(a, "truncated", result.seconds), options.width, .dim);
                } else if (ranLong(result.seconds)) {
                    try pushDetail(a, out, gl, try timed(a, "", result.seconds), options.width, .dim);
                }
            },
            .diff => |d| try self.renderDiff(a, out, d, options),
            .notice => |text| {
                if (isBanner(text)) {
                    try pushBanner(a, out, gl, text[banner_prefix.len..], options.width);
                } else {
                    try pushWrapped(a, out, text, options.width, .dim);
                }
            },
            .info => |text| {
                try pushWrapped(a, out, text, options.width, null);
                try out.append(a, .{ .text = "" });
            },
            .turn_end => |end| {
                switch (end.stop) {
                    .token_budget => try out.append(a, .{ .text = "  — output budget reached (max-tokens)", .style = .dim }),
                    .cancelled => try out.append(a, .{ .text = "  — cancelled", .style = .dim }),
                    .context_limit => try out.append(a, .{ .text = "  — context full", .style = .dim }),
                    // A failure always arrives with a notice naming it, so
                    // the stop reason adds a row only where it says something
                    // the conversation does not.
                    .failure, .eos => {},
                }
                try out.append(a, .{ .text = "" });
            },
        }
    }

    /// A diff block: the path header, then the rows laid out for the width.
    /// Wide terminals get the two-pane view, narrow ones the unified form;
    /// a diff taller than `max_diff_rows` folds under an `… N lines` marker.
    fn renderDiff(self: *const Transcript, a: Allocator, out: *std.ArrayList(Row), d: Block.Diff, options: Render) !void {
        const gl = options.th.glyphs();
        var added: usize = 0;
        var removed: usize = 0;
        for (d.rows) |row| switch (row.kind) {
            .add => added += 1,
            .remove => removed += 1,
            .context => {},
        };
        const arrow = if (self.tools == .folded) gl.fold_closed else gl.fold_open;
        try out.append(a, .{ .text = try a.print("{s} {s}  {s}{d} {s}{d}", .{ arrow, d.path, gl.diff_add, added, gl.diff_remove, removed }), .style = .diff_header });
        if (self.tools == .folded) return;
        var produced: std.ArrayList(Row) = .empty;
        if (options.width >= side_by_side_min_width) {
            try renderSideBySide(a, &produced, d.rows, options);
        } else {
            try renderUnified(a, &produced, d.rows, options);
        }
        if (produced.items.len > max_diff_rows and max_diff_rows > 1) {
            const hidden = produced.items.len - (max_diff_rows - 1);
            try out.appendSlice(a, produced.items[0 .. max_diff_rows - 1]);
            try out.append(a, .{ .text = try a.print("{s} {d} lines", .{ gl.ellipsis, hidden }), .style = .dim });
        } else try out.appendSlice(a, produced.items);
    }

    fn pushMarkdown(self: *const Transcript, a: Allocator, out: *std.ArrayList(Row), text: []const u8, options: Render, carry: *markdown.Carry) !void {
        _ = self;
        const rendered = try markdown.renderFrom(a, text, options.width, options.th, carry);
        for (rendered) |line| try out.append(a, .{ .text = line, .raw = true });
    }
};

/// The gutter's column widths: the widest old and new line number.
const Gutter = struct {
    old: usize,
    new: usize,

    fn measure(rows: []const diff.Row) Gutter {
        var g: Gutter = .{ .old = 1, .new = 1 };
        for (rows) |row| {
            if (row.old_line) |n| g.old = @max(g.old, decimals(n));
            if (row.new_line) |n| g.new = @max(g.new, decimals(n));
        }
        return g;
    }
};

/// The unified single-column form: both line numbers in one gutter, the
/// marker cell, then the text on its band.
fn renderUnified(a: Allocator, out: *std.ArrayList(Row), rows: []const diff.Row, options: Render) !void {
    const th = options.th;
    const g = Gutter.measure(rows);
    const gutter = g.old + 1 + g.new + 1;
    const cells = options.width -| (gutter + 2);
    for (rows) |row| {
        var w: std.Io.Writer.Allocating = .init(a);
        try w.writer.writeAll(th.paint(.dim));
        try writeNumber(&w.writer, row.old_line, g.old);
        try w.writer.writeByte(' ');
        try writeNumber(&w.writer, row.new_line, g.new);
        try w.writer.writeByte(' ');
        try w.writer.writeAll(theme.reset);
        try writeBanded(&w.writer, a, row, cells, th);
        try out.append(a, .{ .text = w.written(), .raw = true });
    }
}

const banner_prefix = "── ";

fn isBanner(text: []const u8) bool {
    return std.mem.startsWith(u8, text, banner_prefix);
}

fn isBannerBlock(block: Block) bool {
    return block == .notice and isBanner(block.notice);
}

/// Whether one blank row separates `prev` from `cur`: keeps tool calls, their
/// results/diffs, and their `ops` summary tight as one burst while giving
/// breathing room between thinking, answer text, tool bursts, and banners.
fn needsGap(prev: Block, cur: Block) bool {
    switch (prev) {
        .user, .info, .turn_end => return false,
        else => {},
    }
    switch (cur) {
        .turn_end, .turn_summary => return false,
        else => {},
    }
    if (isBannerBlock(cur) or isBannerBlock(prev)) return true;
    return switch (prev) {
        .tool_call, .tool_result, .diff => cur == .thinking or cur == .answer or cur == .notice,
        .ops => cur == .thinking or cur == .answer or cur == .notice or cur == .tool_call,
        .thinking => cur == .answer or cur == .tool_call or cur == .notice or cur == .thinking,
        .answer => cur == .tool_call or cur == .thinking,
        .notice => cur == .thinking or cur == .answer or cur == .tool_call,
        else => false,
    };
}

/// Renders a high-visibility divider notice (`── <label> ────`) padded to the
/// terminal width with `gl.rule` in the warning accent; wraps on narrow widths.
fn pushBanner(a: Allocator, out: *std.ArrayList(Row), gl: theme.Glyphs, label: []const u8, width: usize) !void {
    const head = try a.print("{s}{s} {s}", .{ gl.rule, gl.rule, label });
    const head_w = view.width(head);
    if (width > head_w + 2) {
        var w: std.Io.Writer.Allocating = .init(a);
        try w.writer.writeAll(head);
        try w.writer.writeByte(' ');
        const pad = width - head_w - 1;
        for (0..pad) |_| try w.writer.writeAll(gl.rule);
        try out.append(a, .{ .text = w.written(), .style = .warning });
    } else {
        try pushWrapped(a, out, head, width, .warning);
    }
}

/// The two-pane form: old line number and text on the left, new on the right,
/// a removal paired with the addition it became on one display row.
fn renderSideBySide(a: Allocator, out: *std.ArrayList(Row), rows: []const diff.Row, options: Render) !void {
    const g = Gutter.measure(rows);
    // Two gutters with their spaces, two marker cells with theirs, ` │ `.
    const overhead = g.old + 1 + g.new + 1 + 4 + 3;
    const pane = if (options.width > overhead + 8) (options.width - overhead) / 2 else 8;
    // An odd width leaves one cell; the right pane takes it so the bands
    // reach the edge.
    const panes: [2]usize = .{ pane, if (options.width > overhead + 8) options.width - overhead - pane else pane };

    var i: usize = 0;
    while (i < rows.len) {
        if (rows[i].kind == .context) {
            try sideRow(a, out, rows[i], rows[i], g, panes, options.th);
            i += 1;
            continue;
        }
        var removes_end = i;
        while (removes_end < rows.len and rows[removes_end].kind == .remove) removes_end += 1;
        var adds_end = removes_end;
        while (adds_end < rows.len and rows[adds_end].kind == .add) adds_end += 1;
        const removes = removes_end - i;
        const adds = adds_end - removes_end;
        const pairs = @max(removes, adds);
        for (0..pairs) |k| {
            const left: ?diff.Row = if (k < removes) rows[i + k] else null;
            const right: ?diff.Row = if (k < adds) rows[removes_end + k] else null;
            try sideRow(a, out, left, right, g, panes, options.th);
        }
        i = adds_end;
    }
}

fn sideRow(a: Allocator, out: *std.ArrayList(Row), left: ?diff.Row, right: ?diff.Row, g: Gutter, panes: [2]usize, th: theme.Theme) !void {
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.writeAll(th.paint(.dim));
    try writeNumber(&w.writer, if (left) |row| row.old_line else null, g.old);
    try w.writer.writeByte(' ');
    try w.writer.writeAll(theme.reset);
    if (left) |row| try writeBanded(&w.writer, a, row, panes[0], th) else try writeBlank(&w.writer, panes[0] + 2);
    try w.writer.writeAll(th.paint(.dim));
    try w.writer.writeByte(' ');
    try w.writer.writeAll(th.glyphs().table_bar);
    try w.writer.writeByte(' ');
    try writeNumber(&w.writer, if (right) |row| row.new_line else null, g.new);
    try w.writer.writeByte(' ');
    try w.writer.writeAll(theme.reset);
    if (right) |row| try writeBanded(&w.writer, a, row, panes[1], th) else try writeBlank(&w.writer, panes[1] + 2);
    try out.append(a, .{ .text = w.written(), .raw = true });
}

/// The marker cell, a space, and the row's text fitted to `cells`, all on
/// the row's band, padded to the full width so the band reads as one. A
/// context row has no band and its text is dim.
fn writeBanded(w: *std.Io.Writer, a: Allocator, row: diff.Row, cells: usize, th: theme.Theme) !void {
    const gl = th.glyphs();
    const base: theme.Style = switch (row.kind) {
        .add => .diff_add,
        .remove => .diff_remove,
        .context => .dim,
    };
    const marker = switch (row.kind) {
        .add => gl.diff_add,
        .remove => gl.diff_remove,
        .context => " ",
    };
    // A CRLF file's rows keep their `\r`; the terminal must not see it.
    const text = std.mem.trimEnd(u8, row.text, "\r");
    const fitted = try view.fit(a, text, cells);
    try w.writeAll(th.paint(base));
    try w.writeAll(marker);
    try w.writeByte(' ');
    try writeHighlighted(w, fitted, clampSpan(row.change, fitted.len), base, th);
    var pad = cells -| view.width(fitted);
    while (pad > 0) : (pad -= 1) try w.writeByte(' ');
    try w.writeAll(theme.reset);
}

fn writeBlank(w: *std.Io.Writer, cells: usize) !void {
    var pad = cells;
    while (pad > 0) : (pad -= 1) try w.writeByte(' ');
}

fn writeNumber(w: *std.Io.Writer, number: ?usize, width: usize) !void {
    var buffer: [24]u8 = undefined;
    const text = if (number) |n| std.fmt.bufPrint(&buffer, "{d}", .{n}) catch "?" else "";
    var pad = width -| text.len;
    while (pad > 0) : (pad -= 1) try w.writeByte(' ');
    try w.writeAll(text);
}

/// Writes `text`, wrapping the changed bytes in the row's highlight style
/// and returning to `base` afterwards. The bytes come from a file, so they
/// are sanitized here: the row is `raw` and the screen will not do it.
fn writeHighlighted(w: *std.Io.Writer, text: []const u8, change: ?diff.Span, base: theme.Style, th: theme.Theme) !void {
    const span = change orelse return view.safe(w, text);
    const start = @min(span.start, text.len);
    const end = @min(span.start + span.len, text.len);
    if (end <= start) return view.safe(w, text);
    const highlight: theme.Style = if (base == .diff_remove) .diff_remove_change else .diff_add_change;
    try view.safe(w, text[0..start]);
    try w.writeAll(th.paint(highlight));
    try view.safe(w, text[start..end]);
    // A reset, not just the base: at the plain level the highlight is an
    // attribute and the base paints nothing that would clear it.
    try w.writeAll(theme.reset);
    try w.writeAll(th.paint(base));
    try view.safe(w, text[end..]);
}

fn clampSpan(change: ?diff.Span, len: usize) ?diff.Span {
    const span = change orelse return null;
    const start = @min(span.start, len);
    const end = @min(span.start + span.len, len);
    if (end <= start) return null;
    return .{ .start = start, .len = end - start };
}

fn decimals(n: usize) usize {
    var value = n;
    var count: usize = 1;
    while (value >= 10) : (value /= 10) count += 1;
    return count;
}

/// The fold label of a closed thinking block, with its measured time when the
/// turn reached an answer.
fn foldLabel(a: Allocator, t: Block.Thinking, expanded: bool, th: theme.Theme) ![]const u8 {
    const gl = th.glyphs();
    const arrow = if (expanded) gl.fold_open else gl.fold_closed;
    const hint = if (expanded) "Tab to fold" else "Tab to unfold";
    if (t.seconds) |seconds| {
        if (seconds > 0) return a.print("{s} Thought for {d:.1}s ({s})", .{ arrow, seconds, hint });
        return a.print("{s} Thought ({s})", .{ arrow, hint });
    }
    return a.print("{s} thinking ({s})", .{ arrow, hint });
}

/// A command's text without the note that states its exit status, which
/// the row's last line says instead; borrowed.
fn withoutExitNote(text: []const u8) []const u8 {
    var body = std.mem.trimEnd(u8, text, "\n");
    for ([_][]const u8{ "[bash: no output, exit 0]", "[bash: exit code " }) |note| {
        const at = std.mem.lastIndexOf(u8, body, note) orelse continue;
        if (at > 0 and body[at - 1] != '\n') continue;
        if (std.mem.indexOfScalarPos(u8, body, at, '\n') != null) continue;
        body = std.mem.trimEnd(u8, body[0..at], "\n");
    }
    return body;
}

/// `4.2s` under ten seconds, `38s` under a minute, `1m 52s` from there.
fn writeDuration(w: *std.Io.Writer, seconds: f64) !void {
    const s = @max(0, seconds);
    if (s < 9.95) return w.print("{d:.1}s", .{s});
    const whole: u64 = @intFromFloat(@round(s));
    if (whole >= 60) try w.print("{d}m {d}s", .{ whole / 60, whole % 60 }) else try w.print("{d}s", .{whole});
}

/// Whether a call ran long enough to state its time: under a second it
/// would be noise on every row.
fn ranLong(seconds: f64) bool {
    return seconds >= 1;
}

/// `text` with the call's time after it (`… · 20.1s`), or the time alone
/// when there is no text; unchanged for a call under a second.
fn timed(a: Allocator, text: []const u8, seconds: f64) ![]const u8 {
    if (!ranLong(seconds)) return text;
    if (text.len == 0) return a.print("{d:.1}s", .{seconds});
    return a.print("{s} · {d:.1}s", .{ text, seconds });
}

/// A cancelled call's row: `cancelled after 6.1s`, then the tool's summary
/// (`· 3 lines of output`); `cancelled` alone for a call that never ran.
fn cancelledRow(a: Allocator, summary: []const u8, seconds: f64) ![]const u8 {
    const head = if (seconds > 0) try a.print("cancelled after {d:.1}s", .{seconds}) else "cancelled";
    if (summary.len == 0) return head;
    return a.print("{s} · {s}", .{ head, summary });
}

/// The rows of an error result are bounded; the message's head is what the
/// reader needs, the rest is in the session file.
const max_error_rows: usize = 3;

/// One detail row under a tool call: the corner glyph and the text.
/// The call's row: the dot in the state's colour, then `Name(argument)`.
/// Raw, since the dot and the name carry different styles; the summary is
/// the model's argument and is sanitized here.
fn callRow(a: Allocator, call: anytype, th: theme.Theme, pulse: bool) !Row {
    const dot: theme.Style = if (call.running)
        (if (pulse) .op_running else .dim)
    else if (call.cancelled)
        .dim
    else if (call.failed)
        .op_error
    else if (isWrite(call.name))
        .op_write
    else
        .op_ok;
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.print("{s}{s}{s} {s}", .{ th.paint(dot), th.glyphs().dot, theme.reset, th.paint(.tool_call) });
    try view.safe(&w.writer, call.summary);
    try w.writer.writeAll(theme.reset);
    return .{ .text = w.written(), .raw = true };
}

/// The last `n` lines of `text`, borrowed.
fn tailRows(text: []const u8, n: usize) []const u8 {
    var start = text.len;
    var seen: usize = 0;
    while (start > 0) : (start -= 1) {
        if (text[start - 1] == '\n') {
            seen += 1;
            if (seen == n) break;
        }
    }
    return text[start..];
}

fn pushDetail(a: Allocator, out: *std.ArrayList(Row), gl: theme.Glyphs, text: []const u8, width: usize, style: ?theme.Style) !void {
    try pushWrapped(a, out, try a.print("{s} {s}", .{ gl.detail, text }), width, style);
}

/// A result's text, indented and dim, cut at `max_output_rows`.
fn pushOutput(a: Allocator, out: *std.ArrayList(Row), gl: theme.Glyphs, text: []const u8, width: usize) !void {
    const body = std.mem.trimEnd(u8, text, "\n");
    if (body.len == 0) return;
    const rows = try view.lines(a, try view.expandTabs(a, body), width -| 2, .word);
    for (rows[0..@min(rows.len, max_output_rows)]) |line| try out.append(a, .{ .text = try a.print("  {s}", .{line}), .style = .dim });
    if (rows.len > max_output_rows) try out.append(a, .{ .text = try a.print("  {s} {d} more lines", .{ gl.ellipsis, rows.len - max_output_rows }), .style = .dim });
}

fn pushWrapped(a: Allocator, out: *std.ArrayList(Row), text: []const u8, width: usize, style: ?theme.Style) !void {
    for (try view.lines(a, try view.expandTabs(a, text), width, .word)) |line| try out.append(a, .{ .text = line, .style = style });
}

fn pushRaw(a: Allocator, out: *std.ArrayList(Row), text: []const u8, width: usize) !void {
    try pushWrapped(a, out, text, width, null);
}

fn wrapped(a: Allocator, text: []const u8, width: usize, style: ?theme.Style) ![]const Row {
    var out: std.ArrayList(Row) = .empty;
    try pushWrapped(a, &out, text, width, style);
    return out.items;
}

/// Appends at most the last `max` rows of `produced`, under a marker when the
/// head was dropped. What is hidden here is never lost: it appears in full
/// once its block closes and moves into the scrollback.
fn appendTail(a: Allocator, out: *std.ArrayList(Row), produced: []const Row, max: usize, th: theme.Theme) !void {
    if (produced.len > max and max > 1) {
        const hidden = produced.len - (max - 1);
        try out.append(a, .{ .text = try a.print("{s} {d} lines above", .{ th.glyphs().ellipsis, hidden }), .style = .dim });
        try out.appendSlice(a, produced[hidden..]);
        return;
    }
    try out.appendSlice(a, produced[produced.len -| max..]);
}

// ----- tests -----

const testing = std.testing;

fn transcript() Transcript {
    return .{ .alloc = testing.allocator };
}

/// The text of every row, joined and stripped of escapes: the tests assert
/// on content and order, and the styles are pinned in `theme.zig`.
fn texts(a: Allocator, rows: []const Row) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    for (rows) |row| {
        // A banded diff row is padded to the width; the pad says nothing.
        try out.appendSlice(a, std.mem.trimEnd(u8, try stripped(a, row.text), " "));
        try out.append(a, '\n');
    }
    return out.toOwnedSlice(a);
}

fn stripped(a: Allocator, text: []const u8) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] == 0x1b) {
            i += 1;
            while (i < text.len and text[i] != 'm') i += 1;
            continue;
        }
        try out.append(a, text[i]);
    }
    return out.items;
}

test "a closed block is written exactly once" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };

    try tr.apply(.{ .user = "hello there" });
    const first = try tr.takeClosed(a, options);
    try testing.expectEqual(@as(usize, 2), first.len); // the prompt and its blank row
    try testing.expectEqualStrings("hello there", first[0].text);
    try testing.expectEqual(@as(usize, 2), tr.rows);
    // Nothing new: the second call returns nothing at all.
    try testing.expectEqual(@as(usize, 0), (try tr.takeClosed(a, options)).len);
    try testing.expectEqual(@as(usize, 2), tr.rows);
}

test "an answer flushes as it streams" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };

    try tr.apply(.{ .answer_delta = "First paragraph." });
    // Nothing has closed yet: the line is still being written.
    try testing.expectEqual(@as(usize, 0), (try tr.takeClosed(a, options)).len);
    const live = try tr.liveRows(a, .{ .width = 40, .th = options.th, .budget = 10 });
    try testing.expectEqualStrings("First paragraph.", live[0].text);

    // Its newline closes it, and the blank line after it.
    try tr.apply(.{ .answer_delta = "\n\nSecond" });
    const flushed = try tr.takeClosed(a, options);
    const written = try texts(a, flushed);
    try testing.expectEqualStrings("First paragraph.\n\n", written);
    // The open block is what the live region shows now.
    const rest = try tr.liveRows(a, .{ .width = 40, .th = options.th, .budget = 10 });
    try testing.expectEqualStrings("Second\n", try texts(a, rest));

    // The turn ends: the rest of the answer and the closing blank row follow,
    // and nothing that was already written repeats.
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    try testing.expectEqualStrings("Second\n\n", try texts(a, try tr.takeClosed(a, options)));
    try testing.expectEqual(@as(usize, 0), (try tr.liveRows(a, .{ .width = 40, .th = options.th, .budget = 10 })).len);
}

test "the replay renders exactly what was written, with the current fold state" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };

    try tr.apply(.{ .user = "why?" });
    try tr.apply(.{ .thinking_delta = "because" });
    try tr.apply(.{ .thinking_end = 3.42 });
    try tr.apply(.{ .answer_delta = "Because.\n\n" });
    _ = try tr.takeClosed(a, options);
    const folded = try texts(a, try tr.replayRows(a, options));
    try testing.expect(std.mem.indexOf(u8, folded, "▸ Thought for 3.4s (Tab to unfold)") != null);
    try testing.expect(std.mem.indexOf(u8, folded, "because") == null);
    const rows_folded = tr.rows;

    // Unfolding shows the reasoning text and makes the block taller; the row
    // count follows, which is what the screen needs to rewrite it.
    tr.expanded = true;
    const open = try texts(a, try tr.replayRows(a, options));
    try testing.expect(std.mem.indexOf(u8, open, "▾ Thought for 3.4s (Tab to fold)") != null);
    try testing.expect(std.mem.indexOf(u8, open, "because") != null);
    try testing.expect(tr.rows > rows_folded);
}

test "a flushed answer replays as one render of the same bytes" {
    // The scrollback holds the concatenation of the flushed segments; a fold
    // toggle rewrites it as one render. The two must produce the same rows,
    // or the replay would drift from what is on the screen.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 30, .th = .{ .kind = .plain } };
    const document = "# Heading\n\nA paragraph that is long enough to wrap twice over.\n\n- one\n- two\n\n```zig\nconst x = 1;\n```\n\nDone.\n";
    var streamed: std.ArrayList(Row) = .empty;
    for (document) |byte| {
        try tr.apply(.{ .answer_delta = &.{byte} });
        try streamed.appendSlice(a, try tr.takeClosed(a, options));
    }
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    try streamed.appendSlice(a, try tr.takeClosed(a, options));
    const replayed = try tr.replayRows(a, options);
    // The replay leaves out the turn's closing rows, which belong to the
    // block after the answer; compare what the answer produced.
    const one = try texts(a, replayed);
    const many = try texts(a, streamed.items);
    try testing.expect(std.mem.startsWith(u8, many, one));
    // The code block is there, in the fenced block's own styling (the
    // highlighter breaks the literal text up, so the plain part is enough).
    try testing.expect(std.mem.indexOf(u8, one, "x = ") != null);
}

test "every block kind renders, tool calls, results, and diffs included" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 60, .th = .{ .kind = .plain } };
    const changed = [_]diff.Row{
        .{ .old_line = 1, .new_line = 1, .kind = .context, .text = "context" },
        .{ .old_line = 2, .kind = .remove, .text = "old" },
        .{ .new_line = 2, .kind = .add, .text = "new" },
    };
    try tr.apply(.{ .user = "edit it" });
    try tr.apply(.{ .tool_call = .{ .id = 7, .name = "read_file", .summary = "Reading src/main.zig" } });
    try tr.apply(.{ .tool_result = .{ .id = 7, .text = "line one\nline two\n", .truncated = true, .is_error = false, .summary = "lines 1 to 2 of 9 · truncated, continue with offset=3" } });
    try tr.apply(.{ .diff = .{ .path = "src/main.zig", .rows = &changed } });
    try tr.apply(.{ .tool_result = .{ .id = 8, .text = "no such file", .truncated = false, .is_error = true } });
    try tr.apply(.{ .notice = "older turns dropped from context to fit" });
    try tr.apply(.{ .info = "  /help  keys and commands" });
    try tr.apply(.{ .status = .{ .phase = .decode } }); // never a row
    try tr.apply(.{ .turn_end = .{ .stop = .token_budget } });
    const rows = try tr.takeClosed(a, options);
    const s = try texts(a, rows);
    try testing.expect(std.mem.indexOf(u8, s, "● Reading src/main.zig") != null); // the summary as given; describe() shapes the real one
    // The result's text is the model's; the reader sees the tool's one row.
    try testing.expect(std.mem.indexOf(u8, s, "line one") == null);
    try testing.expect(std.mem.indexOf(u8, s, "└ lines 1 to 2 of 9 · truncated, continue with offset=3") != null);
    try testing.expect(std.mem.indexOf(u8, s, "▾ src/main.zig  +1 −1") != null);
    try testing.expect(std.mem.indexOf(u8, s, "− old") != null);
    try testing.expect(std.mem.indexOf(u8, s, "+ new") != null);
    try testing.expect(std.mem.indexOf(u8, s, "└ no such file") != null);
    try testing.expect(std.mem.indexOf(u8, s, "older turns dropped") != null);
    // A command's answer is content: it carries no style at all, so it is
    // painted at the terminal's own foreground rather than dimmed.
    for (rows) |row| {
        if (std.mem.indexOf(u8, row.text, "keys and commands") != null) try testing.expect(row.style == null);
    }
    try testing.expect(std.mem.indexOf(u8, s, "output budget reached") != null);
    // The styles a reader needs to tell them apart, in the order rendered.
    // The call row's and the diff's styles are embedded in their `raw` rows
    // rather than set on the row, so only the header appears here.
    var styles: std.ArrayList(theme.Style) = .empty;
    for (rows) |row| if (row.style) |style| try styles.append(a, style);
    try testing.expect(std.mem.indexOfScalar(theme.Style, styles.items, .diff_header) != null);
    try testing.expect(std.mem.indexOfScalar(theme.Style, styles.items, .error_text) != null);
}

test "an answer that rests on partial reads ends with one dim row under it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 120, .th = .{ .kind = .plain } };
    try tr.apply(.{ .answer_delta = "Page 5 ends at line 600." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .results_cut = 5, .results_elided = 4 } } });
    const rows = try tr.takeClosed(a, options);
    try testing.expectEqualStrings(
        "Page 5 ends at line 600.\n" ++
            "  — this answer used partial reads: 5 results cut, 4 elided · /clear or a larger --ctx-size gives it more room\n" ++
            "\n",
        try texts(a, rows),
    );
    try testing.expectEqual(theme.Style.dim, rows[1].style.?);

    // A turn whose reads were whole says nothing.
    try tr.apply(.{ .answer_delta = "Done." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    try testing.expectEqualStrings("Done.\n\n", try texts(a, try tr.takeClosed(a, options)));
}

test "a turn that ends while a call runs settles the call and writes what follows" {
    var tr: Transcript = .{ .alloc = testing.allocator };
    defer tr.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    try tr.apply(.{ .user = "go" });
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(ls)" } });
    try tr.apply(.{ .notice = "  — WriteFailed" });
    try tr.apply(.{ .turn_end = .{ .stop = .failure } });
    var text: std.ArrayList(u8) = .empty;
    for (try tr.takeClosed(a, options)) |row| {
        try text.appendSlice(a, row.text);
        try text.append(a, '\n');
    }
    try testing.expect(std.mem.indexOf(u8, text.items, "WriteFailed") != null);
    try testing.expectEqual(tr.blocks.items.len, tr.written);
}

test "a cancelled call reads as cancelled, with its time and any output, and counts apart" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    // No output: the row is the cancel and its time, never the blank first
    // line of the model's text.
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(sleep 20)" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "\n[bash: cancelled]", .truncated = false, .is_error = true, .cancelled = true, .seconds = 6.08 } });
    try tr.apply(.{ .turn_end = .{ .stop = .cancelled } });
    try testing.expectEqualStrings(
        \\● Bash(sleep 20)
        \\└ cancelled after 6.1s
        \\1 call cancelled
        \\  — cancelled
        \\
        \\
    , try texts(a, try tr.takeClosed(a, options)));
    try testing.expect(!tr.blocks.items[0].tool_call.failed);

    // With output, the row counts it, and the output view shows it under
    // the row; a call the cancel kept from running is cancelled too.
    tr.reset();
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Bash(make)" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "ok\n", .truncated = false, .is_error = false, .seconds = 1.2 } });
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "bash", .summary = "Bash(make test)" } });
    try tr.apply(.{ .tool_result = .{ .id = 3, .text = "one\ntwo\n\n[bash: cancelled]", .truncated = false, .is_error = true, .cancelled = true, .summary = "2 lines of output", .seconds = 3.0 } });
    try tr.apply(.{ .tool_call = .{ .id = 4, .name = "bash", .summary = "Bash(make lint)" } });
    try tr.apply(.{ .tool_result = .{ .id = 4, .text = "[not run: the user cancelled the turn]", .truncated = false, .is_error = true, .cancelled = true } });
    try tr.apply(.{ .answer_delta = "Stopped." });
    try tr.apply(.{ .turn_end = .{ .stop = .cancelled } });
    const summary_view = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, summary_view, "└ cancelled after 3.0s · 2 lines of output\n● Bash(make lint)\n└ cancelled\n") != null);
    try testing.expect(std.mem.indexOf(u8, summary_view, "Ran 1 shell command, 2 cancelled\n") != null);
    try testing.expect(std.mem.indexOf(u8, summary_view, "one") == null);
    tr.tools = .output;
    var rows: std.ArrayList(Row) = .empty;
    try tr.render(a, &rows, tr.blocks.items[3], options, .written);
    const shown = try texts(a, rows.items);
    try testing.expect(std.mem.startsWith(u8, shown, "└ cancelled after 3.0s · 2 lines of output\n"));
    try testing.expect(std.mem.indexOf(u8, shown, "one\n") != null);
    try testing.expect(std.mem.indexOf(u8, shown, "[bash: cancelled]") != null);
}

test "a running call counts its seconds, and the settled row keeps the tool's own time" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const th: theme.Theme = .{ .kind = .truecolor };
    const options: Render = .{ .width = 80, .th = th };
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(sleep 20)" } });
    // Under a second the row is bare; from then on it counts whole seconds.
    const fresh = try tr.liveRows(a, .{ .width = 80, .th = th, .budget = 10, .call_seconds = 0.4 });
    try testing.expectEqualStrings("● Bash(sleep 20)", try stripped(a, fresh[0].text));
    const later = try tr.liveRows(a, .{ .width = 80, .th = th, .budget = 10, .call_seconds = 6.7 });
    try testing.expectEqualStrings("● Bash(sleep 20) · 6s", try stripped(a, later[0].text));
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "", .truncated = false, .is_error = false, .summary = "exit 0", .seconds = 20.08 } });
    const settled = try tr.takeClosed(a, options);
    try testing.expectEqualStrings("● Bash(sleep 20)", try stripped(a, settled[0].text));
    try testing.expectEqualStrings("└ exit 0 · 20.1s", settled[1].text);
    // A call under a second states no time, and one with no summary gets the time alone.
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "read_file", .summary = "Read(a.txt)" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "x", .truncated = false, .is_error = false, .summary = "lines 1 to 1 of 1", .seconds = 0.2 } });
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "bash", .summary = "Bash(make)" } });
    try tr.apply(.{ .tool_result = .{ .id = 3, .text = "", .truncated = false, .is_error = false, .summary = "", .seconds = 3.26 } });
    const quick = try tr.takeClosed(a, options);
    try testing.expectEqualStrings("└ lines 1 to 1 of 1", quick[1].text);
    try testing.expectEqualStrings("└ 3.3s", quick[3].text);
}

test "a running call's dot pulses in the region and settles to the state's colour" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const th: theme.Theme = .{ .kind = .truecolor };
    const options: Render = .{ .width = 80, .th = th };
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(make test)", .detail = "$ make test" } });
    // Running: the dot is lit in one phase and dim in the other, the text the same.
    const lit = try tr.liveRows(a, .{ .width = 80, .th = th, .budget = 10, .pulse = true });
    const dimmed = try tr.liveRows(a, .{ .width = 80, .th = th, .budget = 10, .pulse = false });
    try testing.expectEqualStrings("● Bash(make test)", try stripped(a, lit[0].text));
    try testing.expectEqualStrings("● Bash(make test)", try stripped(a, dimmed[0].text));
    try testing.expect(std.mem.startsWith(u8, lit[0].text, th.paint(.op_running)));
    try testing.expect(std.mem.startsWith(u8, dimmed[0].text, th.paint(.dim)));
    try testing.expect(!std.mem.eql(u8, lit[0].text, dimmed[0].text));
    try testing.expectEqualStrings("└ $ make test", lit[1].text);
    // Nothing has closed: the line is still in flight.
    try testing.expectEqual(@as(usize, 0), (try tr.takeClosed(a, options)).len);
    // The result settles it: a clean run's dot is green and it is written once.
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "ok\n", .truncated = false, .is_error = false } });
    const closed = try tr.takeClosed(a, options);
    try testing.expectEqual(@as(usize, 2), closed.len);
    try testing.expect(std.mem.startsWith(u8, closed[0].text, th.paint(.op_ok)));
    try testing.expectEqualStrings("● Bash(make test)", try stripped(a, closed[0].text));
    try testing.expectEqualStrings("└ $ make test", closed[1].text);

    // A failed call is red, a write is blue; the ascii set uses a star.
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Bash(false)" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "", .truncated = false, .is_error = true, .summary = "exit 1 · 0 lines" } });
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "write_file", .summary = "Write(a.txt)" } });
    try tr.apply(.{ .tool_result = .{ .id = 3, .text = "created a.txt (6 bytes)", .truncated = false, .is_error = false, .summary = "Wrote 1 line to a.txt" } });
    const more = try tr.takeClosed(a, options);
    try testing.expect(std.mem.startsWith(u8, more[0].text, th.paint(.op_error)));
    try testing.expect(std.mem.startsWith(u8, more[2].text, th.paint(.op_write)));
    try testing.expectEqualStrings("└ Wrote 1 line to a.txt", more[3].text);
    var ascii = transcript();
    defer ascii.deinit();
    try ascii.apply(.{ .tool_call = .{ .id = 1, .name = "read_file", .summary = "Read(x)" } });
    try ascii.apply(.{ .tool_result = .{ .id = 1, .text = "", .truncated = false, .is_error = false } });
    const star = try ascii.takeClosed(a, .{ .width = 80, .th = .{ .kind = .plain, .glyph_set = .ascii } });
    try testing.expectEqualStrings("* Read(x)", try stripped(a, star[0].text));
    // The summary is the model's argument: control bytes never reach the row.
    try ascii.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Bash(\x1b[2Jls)" } });
    try ascii.apply(.{ .tool_result = .{ .id = 2, .text = "", .truncated = false, .is_error = false } });
    const clean = try ascii.takeClosed(a, .{ .width = 80, .th = .{ .kind = .plain, .glyph_set = .ascii } });
    try testing.expect(std.mem.indexOf(u8, clean[0].text, "\x1b[2J") == null);
    try testing.expectEqualStrings("* Bash([2Jls)", try stripped(a, clean[0].text));
}

test "a run of tool calls is summed up where the text resumes, and at the end of the turn" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "read_file", .summary = "Read(a)" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "read_file", .summary = "Read(b)" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "grep", .summary = "Grep(x)" } });
    try tr.apply(.{ .tool_result = .{ .id = 3, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .tool_call = .{ .id = 4, .name = "bash", .summary = "Bash(ls)" } });
    try tr.apply(.{ .tool_result = .{ .id = 4, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .tool_call = .{ .id = 5, .name = "edit_file", .summary = "Edit(a)" } });
    try tr.apply(.{ .tool_result = .{ .id = 5, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .answer_delta = "Done." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    const rows = try tr.takeClosed(a, options);
    const s = try texts(a, rows);
    const summary = std.mem.indexOf(u8, s, "Read 2 files, searched 1 time, ran 1 shell command, wrote 1 file").?;
    try testing.expect(summary > std.mem.indexOf(u8, s, "Edit(a)").?);
    try testing.expect(summary < std.mem.indexOf(u8, s, "Done.").?);
    for (rows) |row| if (std.mem.indexOf(u8, row.text, "Read 2 files") != null) try testing.expectEqual(theme.Style.dim, row.style.?);
    // One summary per run: the next turn's counters start empty, and a turn
    // that ends on a call still gets its row.
    tr.reset();
    try tr.apply(.{ .tool_call = .{ .id = 6, .name = "bash", .summary = "Bash(make)" } });
    try tr.apply(.{ .tool_result = .{ .id = 6, .text = "", .truncated = false, .is_error = false } });
    try tr.apply(.{ .turn_end = .{ .stop = .cancelled } });
    const cancelled = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, cancelled, "Ran 1 shell command") != null);
    try testing.expect(std.mem.indexOf(u8, cancelled, "Read 2") == null);
    // A turn without tools writes nothing of the kind.
    tr.reset();
    try tr.apply(.{ .answer_delta = "Just text." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    const plain = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, plain, "shell command") == null);
}

test "a failed command shows its reason in red and its output's last three rows" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Running command", .detail = "$ zig build" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "error: one\nerror: two\nerror: three\nerror: four\n[bash: exit code 1]", .truncated = false, .is_error = true, .summary = "exit 1 · 4 lines" } });
    const closed = try tr.takeClosed(a, options);
    try testing.expectEqual(@as(usize, 7), closed.len);
    try testing.expectEqualStrings("└ exit 1 · 4 lines", closed[2].text);
    try testing.expectEqual(theme.Style.error_text, closed[2].style.?);
    try testing.expectEqualStrings("  …", closed[3].text);
    try testing.expectEqualStrings("  error: two", closed[4].text);
    // The output recedes; the reason keeps its red.
    try testing.expectEqual(theme.Style.dim, closed[4].style.?);
    try testing.expectEqualStrings("  error: four", closed[6].text);
}

test "an empty result row is skipped unless the result was truncated" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "glob", .summary = "Listing **/*.zig" } });
    try tr.apply(.{ .tool_result = .{ .id = 3, .text = "a.zig\nb.zig", .truncated = true, .is_error = false } });
    const closed = try tr.takeClosed(a, options);
    try testing.expectEqual(@as(usize, 2), closed.len);
    try testing.expectEqualStrings("└ truncated", closed[1].text);
}

test "a diff renders side by side when wide and unified when narrow" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const rows = [_]diff.Row{
        .{ .old_line = 1, .new_line = 1, .kind = .context, .text = "keep this" },
        .{ .old_line = 2, .kind = .remove, .text = "old value", .change = .{ .start = 0, .len = 3 } },
        .{ .new_line = 2, .kind = .add, .text = "new value", .change = .{ .start = 0, .len = 3 } },
        .{ .old_line = 3, .new_line = 3, .kind = .context, .text = "keep this too" },
    };
    const wide = blk: {
        try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
        break :blk try texts(a, try tr.takeClosed(a, .{ .width = 120, .th = .{ .kind = .plain } }));
    };
    // Both panes carry the change, the removal left and the addition right.
    const old_at = std.mem.indexOf(u8, wide, "old value") orelse return error.TestUnexpectedResult;
    const new_at = std.mem.indexOf(u8, wide, "new value") orelse return error.TestUnexpectedResult;
    try testing.expect(old_at < new_at);
    // The two-pane separator is present.
    try testing.expect(std.mem.indexOf(u8, wide, "│") != null);

    tr.reset();
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
    const narrow = try texts(a, try tr.takeClosed(a, .{ .width = 60, .th = .{ .kind = .plain } }));
    // The unified form shows the change too, but as `-`/`+` rows with no
    // second pane.
    try testing.expect(std.mem.indexOf(u8, narrow, "− old value") != null);
    try testing.expect(std.mem.indexOf(u8, narrow, "+ new value") != null);
    try testing.expect(std.mem.indexOf(u8, narrow, "│") == null);
}

/// The rows of a diff as text: escapes stripped, trailing pad removed.
fn diffTexts(a: Allocator, rows: []const Row) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (rows) |row| try out.append(a, std.mem.trimEnd(u8, try stripped(a, row.text), " "));
    return out.items;
}

test "the diff gutter, marker, and bands: unified and side by side, unicode and ascii" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // An insertion, a deletion, a paired replacement with a changed span,
    // CRLF context, and a two-digit gutter.
    const rows = [_]diff.Row{
        .{ .old_line = 9, .new_line = 9, .kind = .context, .text = "keep\r" },
        .{ .old_line = 10, .kind = .remove, .text = "old value", .change = .{ .start = 0, .len = 3 } },
        .{ .new_line = 10, .kind = .add, .text = "new value", .change = .{ .start = 0, .len = 3 } },
        .{ .new_line = 11, .kind = .add, .text = "inserted" },
        .{ .old_line = 11, .new_line = 12, .kind = .context, .text = "tail" },
        .{ .old_line = 12, .kind = .remove, .text = "gone" },
        .{ .old_line = 13, .new_line = 13, .kind = .context, .text = "end" },
    };
    const plain: theme.Theme = .{ .kind = .plain };
    var tr = transcript();
    defer tr.deinit();

    // Unified at 80: one gutter with both numbers, the marker, the text.
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
    const unified = try tr.takeClosed(a, .{ .width = 80, .th = plain });
    const expected_unified = [_][]const u8{
        "▾ a.zig  +2 −2",
        " 9  9   keep",
        "10    − old value",
        "   10 + new value",
        "   11 + inserted",
        "11 12   tail",
        "12    − gone",
        "13 13   end",
    };
    const got_unified = try diffTexts(a, unified);
    try testing.expectEqual(expected_unified.len, got_unified.len);
    for (expected_unified, got_unified) |want, got| try testing.expectEqualStrings(want, got);
    // Every diff row is padded to the full width, so a band spans it, and
    // the CRLF row's `\r` never reaches the terminal.
    for (unified[1..]) |row| try testing.expectEqual(@as(usize, 80), view.styledWidth(row.text));
    try testing.expect(std.mem.indexOf(u8, unified[1].text, "\r") == null);

    // Side by side at 120: the pair on one row, an unpaired side blank.
    tr.reset();
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
    const wide = try tr.takeClosed(a, .{ .width = 120, .th = plain });
    const got_wide = try diffTexts(a, wide);
    try testing.expectEqual(@as(usize, 7), got_wide.len);
    try testing.expect(std.mem.startsWith(u8, got_wide[1], " 9   keep"));
    try testing.expect(std.mem.endsWith(u8, got_wide[1], " │  9   keep"));
    try testing.expect(std.mem.startsWith(u8, got_wide[2], "10 − old value"));
    try testing.expect(std.mem.endsWith(u8, got_wide[2], " │ 10 + new value"));
    try testing.expect(std.mem.startsWith(u8, got_wide[3], "    "));
    try testing.expect(std.mem.endsWith(u8, got_wide[3], " │ 11 + inserted"));
    try testing.expect(std.mem.startsWith(u8, got_wide[5], "12 − gone"));
    try testing.expect(std.mem.endsWith(u8, got_wide[5], " │"));
    for (wide[1..]) |row| try testing.expectEqual(@as(usize, 120), view.styledWidth(row.text));

    // The styles: the gutter dim, the row on its band, the span on the tint.
    const th: theme.Theme = .{ .kind = .truecolor };
    tr.reset();
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
    const styled = try tr.takeClosed(a, .{ .width = 80, .th = th });
    try testing.expect(std.mem.startsWith(u8, styled[2].text, th.paint(.dim)));
    try testing.expect(std.mem.indexOf(u8, styled[2].text, th.paint(.diff_remove)) != null);
    try testing.expect(std.mem.indexOf(u8, styled[2].text, th.paint(.diff_remove_change)) != null);
    try testing.expect(std.mem.indexOf(u8, styled[3].text, th.paint(.diff_add_change)) != null);
    try testing.expect(std.mem.indexOf(u8, styled[4].text, th.paint(.diff_add)) != null);
    try testing.expect(std.mem.indexOf(u8, styled[4].text, th.paint(.diff_add_change)) == null);

    // ASCII: the markers and the bar from the other table.
    tr.reset();
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &rows } });
    const ascii = try diffTexts(a, try tr.takeClosed(a, .{ .width = 120, .th = .{ .kind = .plain, .glyph_set = .ascii } }));
    try testing.expectEqualStrings("v a.zig  +2 -2", ascii[0]);
    try testing.expect(std.mem.startsWith(u8, ascii[2], "10 - old value"));
    try testing.expect(std.mem.endsWith(u8, ascii[2], " | 10 + new value"));
}

test "a diff taller than the budget folds under a marker" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    var rows: std.ArrayList(diff.Row) = .empty;
    for (0..100) |i| {
        try rows.append(a, .{ .old_line = i + 1, .new_line = i + 1, .kind = .add, .text = try a.print("added line {d}", .{i}) });
    }
    try tr.apply(.{ .diff = .{ .path = "big.zig", .rows = rows.items } });
    const s = try texts(a, try tr.takeClosed(a, .{ .width = 60, .th = .{ .kind = .plain } }));
    try testing.expect(std.mem.indexOf(u8, s, "… ") != null);
    try testing.expect(std.mem.indexOf(u8, s, "lines") != null);
    try testing.expect(std.mem.indexOf(u8, s, "added line 0") != null);
    try testing.expect(std.mem.indexOf(u8, s, "added line 99") == null);
}

test "the live region shows the tail of what is open, and says how much is above" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const th: theme.Theme = .{ .kind = .plain };
    try tr.apply(.{ .thinking_delta = "one\ntwo\nthree\nfour\nfive" });
    const rows = try tr.liveRows(a, .{ .width = 20, .th = th, .budget = 4, .thinking_label = "⠋ thinking… 2s" });
    // Folded: the label alone, because the text is not shown.
    try testing.expectEqual(@as(usize, 1), rows.len);
    try testing.expectEqualStrings("⠋ thinking… 2s", rows[0].text);
    tr.expanded = true;
    const open = try tr.liveRows(a, .{ .width = 20, .th = th, .budget = 4, .thinking_label = "⠋ thinking… 2s" });
    const s = try texts(a, open);
    try testing.expect(std.mem.indexOf(u8, s, "… 4 lines above") != null);
    try testing.expect(std.mem.indexOf(u8, s, "five") != null);
    try testing.expect(std.mem.indexOf(u8, s, "one") == null);
}

test "a step that answers and then calls a tool closes its text; a closed thought never wears the busy label" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };
    const live: Live = .{ .width = 40, .th = options.th, .budget = 10, .thinking_label = "⠋ thinking… 9s" };

    try tr.apply(.{ .user = "largest radius?" });
    try tr.apply(.{ .thinking_delta = "read it" });
    try tr.apply(.{ .thinking_end = 2.0 });
    try tr.apply(.{ .answer_delta = "The file is long.\n\n" });
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Running command", .detail = "$ wc -l x" } });
    // The call closed the answer, so the whole step is written; only the running call stays live.
    const written = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, written, "Thought for 2.0s") != null);
    try testing.expect(std.mem.indexOf(u8, written, "The file is long.") != null);
    try testing.expect(std.mem.indexOf(u8, try texts(a, try tr.liveRows(a, live)), "thinking…") == null);

    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "400 x", .truncated = false, .is_error = false, .summary = "" } });
    try tr.apply(.{ .thinking_delta = "so 400 lines" });
    var rows = try texts(a, try tr.liveRows(a, live));
    try testing.expect(std.mem.indexOf(u8, rows, "⠋ thinking… 9s") != null);
    try tr.apply(.{ .thinking_end = 3.0 });
    // Closed but not yet written: the fold label, not the animated one.
    rows = try texts(a, try tr.liveRows(a, live));
    try testing.expect(std.mem.indexOf(u8, rows, "thinking…") == null);
    try testing.expect(std.mem.indexOf(u8, rows, "Thought for 3.0s") != null);
}

test "a turn that is cancelled mid-thought keeps its text and its bare label" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };
    tr.expanded = true;
    try tr.apply(.{ .thinking_delta = "half a thought" });
    try tr.apply(.{ .turn_end = .{ .stop = .cancelled } });
    const s = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, s, "▾ thinking (Tab to fold)") != null);
    try testing.expect(std.mem.indexOf(u8, s, "half a thought") != null);
    try testing.expect(std.mem.indexOf(u8, s, "— cancelled") != null);
}

test "reset drops the blocks and the counters, not the scrollback" {
    var tr = transcript();
    defer tr.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const options: Render = .{ .width = 40, .th = .{ .kind = .plain } };
    try tr.apply(.{ .user = "one" });
    _ = try tr.takeClosed(arena.allocator(), options);
    try testing.expect(tr.rows > 0);
    tr.reset();
    try testing.expectEqual(@as(usize, 0), tr.rows);
    try testing.expectEqual(@as(usize, 0), tr.written);
    try testing.expect(!tr.pending());
}

test "the closed part of a streamed answer is rendered once; the open tail never goes through markdown" {
    // The cache is the answer's `flushed` offset: everything before it is in
    // the scrollback and is never handed to the renderer again. A render
    // happens only when `split` closes something, plus one for the tail at the
    // end of the turn; the live region shows the open tail as raw text.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 30, .th = .{ .kind = .plain } };
    const live: Live = .{ .width = 30, .th = options.th, .budget = 10 };
    const document = "# Heading\n\nA paragraph that is long enough to wrap twice over.\n\n- one\n- two\n\n```zig\nconst x = 1;\n```\n\nDone.\n";
    // The renders the stream should cost: one per prefix at which the closed
    // part grows, and one for the remainder at the end of the turn.
    var expected: usize = 1;
    var closed: usize = 0;
    for (1..document.len + 1) |n| {
        const now = markdown.split(document[0..n], .{}).closed.len;
        if (now > closed) expected += 1;
        closed = now;
    }
    markdown.render_calls = 0;
    for (document) |byte| {
        try tr.apply(.{ .answer_delta = &.{byte} });
        _ = try tr.takeClosed(a, options);
        const before = markdown.render_calls;
        _ = try tr.liveRows(a, live);
        try testing.expectEqual(before, markdown.render_calls);
    }
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    _ = try tr.takeClosed(a, options);
    try testing.expectEqual(expected, markdown.render_calls);
    // About a dozen closes for a hundred-odd bytes: the hit rate of the cache.
    try testing.expect(markdown.render_calls * 8 < document.len);
}

/// Streams `document` into an answer one byte at a time, flushing after
/// each byte as the agent's repaint does, and checks the live region never
/// holds more than `max_live` rows. Returns the scrollback rows, the turn's
/// closing rows left out.
fn streamAnswer(a: Allocator, tr: *Transcript, document: []const u8, options: Render, max_live: usize) ![]const Row {
    var streamed: std.ArrayList(Row) = .empty;
    for (document) |byte| {
        try tr.apply(.{ .answer_delta = &.{byte} });
        try streamed.appendSlice(a, try tr.takeClosed(a, options));
        const live = try tr.liveRows(a, .{ .width = options.width, .th = options.th, .budget = 38 });
        try testing.expect(live.len <= max_live);
    }
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    const tail = try tr.takeClosed(a, options);
    // The turn's end adds its one blank row after the answer.
    try streamed.appendSlice(a, tail[0 .. tail.len - 1]);
    return streamed.items;
}

fn expectRowsEqual(expected: []const []const u8, actual: []const Row) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, row| try testing.expectEqualStrings(e, row.text);
}

test "a long plain list streams to the scrollback line by line, as one render would draw it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 60, .th = .{ .kind = .truecolor } };
    var document: std.ArrayList(u8) = .empty;
    try document.appendSlice(a, "Here are the files:\n\n");
    for (1..301) |n| try document.print(a, "many/item-{d:0>3}.txt\n", .{n});
    try document.appendSlice(a, "\nThat is all 300.");
    // At most the line being written, wrapped once, is ever live.
    const streamed = try streamAnswer(a, &tr, document.items, options, 2);
    try expectRowsEqual(try markdown.render(a, document.items, options.width, options.th), streamed);
}

test "a long fence streams line by line with the highlighting of one render" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 60, .th = .{ .kind = .truecolor } };
    var document: std.ArrayList(u8) = .empty;
    try document.appendSlice(a, "The loop:\n```c\n");
    // A block comment opens on one line and closes lines later, so the
    // highlighter's state has to cross the flushes.
    for (0..60) |n| try document.print(a, "{s}int x{d} = \"{d}\"; /* note\n", .{ if (n % 5 == 4) "*/ " else "", n, n });
    try document.appendSlice(a, "*/\n```\nDone.\n");
    const streamed = try streamAnswer(a, &tr, document.items, options, 2);
    try expectRowsEqual(try markdown.render(a, document.items, options.width, options.th), streamed);
}

test "a resize mid-stream replays the flushed part as one render at the new width" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const wide: Render = .{ .width = 60, .th = .{ .kind = .truecolor } };
    const narrow: Render = .{ .width = 24, .th = wide.th };
    const document = "A first line that is long enough to wrap when narrow.\nsecond\n```zig\nconst a = 1; /* open\nstill */ const b = 2;\n```\n| a | b |\n| - | - |\n";
    // Stop inside the fence, then inside the table, and replay each time.
    for ([_]usize{ std.mem.indexOf(u8, document, "still").? + 3, document.len }) |stop| {
        tr.reset();
        for (document[0..stop]) |byte| {
            try tr.apply(.{ .answer_delta = &.{byte} });
            _ = try tr.takeClosed(a, wide);
        }
        const flushed = tr.blocks.items[tr.written].answer.flushed;
        try testing.expect(flushed > 0);
        try expectRowsEqual(try markdown.render(a, document[0..flushed], narrow.width, narrow.th), try tr.replayRows(a, narrow));
        // The stream goes on at the new width, and what follows still
        // matches one render of the whole at that width.
        var rest: std.ArrayList(Row) = .empty;
        for (document[stop..]) |byte| {
            try tr.apply(.{ .answer_delta = &.{byte} });
            try rest.appendSlice(a, try tr.takeClosed(a, narrow));
        }
        try tr.apply(.{ .turn_end = .{ .stop = .eos } });
        try rest.appendSlice(a, try tr.takeClosed(a, narrow));
        const whole = try markdown.render(a, document, narrow.width, narrow.th);
        const before = (try markdown.render(a, document[0..flushed], narrow.width, narrow.th)).len;
        try expectRowsEqual(whole[before..], rest.items[0 .. rest.items.len - 1]);
    }
}

test "a `!` command is a Bash block with its output under it, never summed up as the model's" {
    // The agent emits the same events a tool call does, then the output as
    // an `info` block (bounded there), and clears the ops counter.
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const th: theme.Theme = .{ .kind = .truecolor };
    const options: Render = .{ .width = 80, .th = th };
    try tr.apply(.{ .tool_call = .{ .id = 9, .name = "bash", .summary = "Bash(ls src)" } });
    const running = try tr.liveRows(a, .{ .width = 80, .th = th, .budget = 10 });
    try testing.expectEqualStrings("● Bash(ls src)", try stripped(a, running[0].text));
    try tr.apply(.{ .tool_result = .{ .id = 9, .text = "agent\ntui\n", .truncated = false, .is_error = false, .summary = "" } });
    tr.ops = .{};
    try tr.apply(.{ .info = "agent\ntui" });
    const rows = try tr.takeClosed(a, options);
    try testing.expectEqual(@as(usize, 4), rows.len);
    try testing.expect(std.mem.startsWith(u8, rows[0].text, th.paint(.op_ok)));
    try testing.expectEqualStrings("agent", rows[1].text);
    try testing.expectEqualStrings("tui", rows[2].text);
    try testing.expect(rows[1].style == null);
    try testing.expectEqualStrings("", rows[3].text);
    // The next turn starts clean: no `Ran 1 shell command` row appears.
    try tr.apply(.{ .answer_delta = "ok" });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    const next = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, next, "shell command") == null);
    // A failed command settles red and shows its message.
    try tr.apply(.{ .tool_call = .{ .id = 10, .name = "bash", .summary = "Bash(false)" } });
    try tr.apply(.{ .tool_result = .{ .id = 10, .text = "\n[bash: exit code 1]", .truncated = false, .is_error = true, .summary = "exit 1 · 0 lines" } });
    const failed = try tr.takeClosed(a, options);
    try testing.expect(std.mem.startsWith(u8, failed[0].text, th.paint(.op_error)));
    // Its reason is the red row; the output's last lines follow as they are.
    try tr.apply(.{ .tool_call = .{ .id = 11, .name = "bash", .summary = "Bash(wc -l a b c)" } });
    try tr.apply(.{ .tool_result = .{ .id = 11, .text = "  1 a\n  2 b\n  4 c\n  7 total\n\n[bash: exit code 1]", .truncated = false, .is_error = true, .summary = "exit 1 · 4 lines" } });
    const counted = try tr.takeClosed(a, .{ .width = 80, .th = .{ .kind = .plain } });
    try testing.expectEqualStrings("└ exit 1 · 4 lines", counted[1].text);
    try testing.expectEqual(@as(?theme.Style, .error_text), counted[1].style);
    try testing.expectEqualStrings("  …", counted[2].text);
    try testing.expectEqualStrings("    2 b", counted[3].text);
    try testing.expectEqualStrings("    7 total", counted[5].text);
    try testing.expectEqual(@as(?theme.Style, .dim), counted[5].style);
}

test "Ctrl-O cycles the tool views: summary, output, folded (the call row stays, the detail, result, and diff rows go)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    const changed = [_]diff.Row{
        .{ .old_line = 1, .kind = .remove, .text = "old" },
        .{ .new_line = 1, .kind = .add, .text = "new" },
    };
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(make)", .detail = "$ make" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "boom", .truncated = false, .is_error = true, .summary = "exit 2 · 1 line" } });
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "edit_file", .summary = "Edit(a.zig)" } });
    try tr.apply(.{ .diff = .{ .path = "a.zig", .rows = &changed } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "edited", .truncated = false, .is_error = false, .summary = "Edited a.zig: +1 −1 lines" } });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    _ = try tr.takeClosed(a, options);
    const open = try texts(a, try tr.replayRows(a, options));
    try testing.expectEqualStrings(
        "● Bash(make)\n└ $ make\n└ exit 2 · 1 line\n  boom\n● Edit(a.zig)\n▾ a.zig  +1 −1\n1   − old\n  1 + new\n└ Edited a.zig: +1 −1 lines\nWrote 1 file, 1 call failed\n\n",
        open,
    );
    const rows_open = tr.rows;
    tr.tools = tr.tools.next();
    const output = try texts(a, try tr.replayRows(a, options));
    try testing.expectEqualStrings(
        "● Bash(make)\n└ $ make\n└ exit 2 · 1 line\n  boom\n● Edit(a.zig)\n▾ a.zig  +1 −1\n1   − old\n  1 + new\n└ Edited a.zig: +1 −1 lines\n  edited\nWrote 1 file, 1 call failed\n\n",
        output,
    );
    tr.tools = tr.tools.next();
    try testing.expectEqual(ToolView.folded, tr.tools);
    const folded = try texts(a, try tr.replayRows(a, options));
    try testing.expectEqualStrings("● Bash(make)\n● Edit(a.zig)\n▸ a.zig  +1 −1\nWrote 1 file, 1 call failed\n\n", folded);
    try testing.expect(tr.rows < rows_open);
    // A running call folds its detail too.
    try tr.apply(.{ .tool_call = .{ .id = 3, .name = "bash", .summary = "Bash(sleep 9)", .detail = "$ sleep 9" } });
    const live = try tr.liveRows(a, .{ .width = 80, .th = options.th, .budget = 10 });
    try testing.expectEqual(@as(usize, 1), live.len);
}

test "the output view cuts a long result at max_output_rows and dims it" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    tr.tools = .output;
    var long: std.ArrayList(u8) = .empty;
    for (0..max_output_rows + 5) |i| try long.print(a, "line {d}\n", .{i});
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "read_file", .summary = "Read(a.txt)" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = long.items, .truncated = false, .is_error = false, .summary = "45 lines" } });
    const rows = try tr.takeClosed(a, .{ .width = 80, .th = .{ .kind = .plain } });
    // The call, the summary, 40 rows, the marker.
    try testing.expectEqual(@as(usize, 2 + max_output_rows + 1), rows.len);
    try testing.expectEqualStrings("  line 0", rows[2].text);
    try testing.expectEqual(theme.Style.dim, rows[2].style.?);
    try testing.expectEqualStrings("  … 5 more lines", rows[rows.len - 1].text);
}

test "a command's row ends with its exit status, exit 0 included" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    var tr = transcript();
    defer tr.deinit();
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(make test)", .detail = "$ make test" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "ok 1\nok 2\n", .truncated = false, .is_error = false, .summary = "exit 0 · 2 lines", .exit_code = 0 } });
    // The summary view: one dim row that names the status.
    const summary = try tr.takeClosed(a, options);
    try testing.expectEqualStrings("└ exit 0 · 2 lines", summary[2].text);
    try testing.expectEqual(theme.Style.dim, summary[2].style.?);
    // The call row keeps its colours: the detail is the command, not output.
    try testing.expectEqual(theme.Style.tool_result, summary[1].style.?);

    // The output view: the output dim, then the status on its own last line.
    var out = transcript();
    defer out.deinit();
    out.tools = .output;
    try out.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(make test)", .detail = "$ make test" } });
    try out.apply(.{ .tool_result = .{ .id = 1, .text = "ok 1\nok 2\n", .truncated = false, .is_error = false, .summary = "exit 0 · 2 lines", .exit_code = 0 } });
    try out.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Bash(false)", .detail = "$ false" } });
    try out.apply(.{ .tool_result = .{ .id = 2, .text = "boom\n\n[bash: exit code 2]", .truncated = false, .is_error = true, .summary = "exit 2 · 1 line", .exit_code = 2 } });
    try out.apply(.{ .tool_call = .{ .id = 3, .name = "bash", .summary = "Bash(true)", .detail = "$ true" } });
    try out.apply(.{ .tool_result = .{ .id = 3, .text = "[bash: no output, exit 0]", .truncated = false, .is_error = false, .summary = "exit 0 · no output", .exit_code = 0 } });
    const rows = try out.takeClosed(a, options);
    const s = try texts(a, rows);
    try testing.expectEqualStrings("● Bash(make test)\n└ $ make test\n└ exit 0 · 2 lines\n  ok 1\n  ok 2\n  exit 0\n" ++
        "● Bash(false)\n└ $ false\n└ exit 2 · 1 line\n  boom\n  exit 2\n" ++
        "● Bash(true)\n└ $ true\n└ exit 0 · no output\n  exit 0\n", s);
    try testing.expectEqual(theme.Style.dim, rows[5].style.?);
    try testing.expectEqual(theme.Style.error_text, rows[10].style.?);
}

test "an attachment is a dim detail row under its prompt, and a preview reserves its rows" {
    const a = testing.allocator;
    var tr: Transcript = .{ .alloc = a };
    defer tr.deinit();
    const th: theme.Theme = .{ .kind = .plain };
    try tr.apply(.{ .user = "what is this?" });
    try tr.apply(.{ .attachment = .{ .label = "image #1: shot.png (640×480 → 16×12 tokens)" } });
    try tr.apply(.{ .attachment = .{ .label = "image #2: b.png (32×32 → 2×2 tokens)", .preview = .{ .sequence = "\x1b_Gq=2;\x1b\\", .rows = 3 } } });
    try tr.apply(.{ .answer_delta = "a photo" });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const rows = try tr.takeClosed(arena.allocator(), .{ .width = 80, .th = th });
    // Prompt, two details, three blank rows, the raw row, the blank.
    try testing.expectEqualStrings("what is this?", rows[0].text);
    try testing.expect(std.mem.indexOf(u8, rows[1].text, "image #1: shot.png") != null);
    try testing.expectEqual(theme.Style.dim, rows[1].style.?);
    try testing.expect(std.mem.indexOf(u8, rows[2].text, "image #2") != null);
    try testing.expectEqualStrings("", rows[3].text);
    try testing.expectEqualStrings("", rows[5].text);
    try testing.expect(rows[6].raw);
    try testing.expectEqualStrings("\x1b[3A\x1b_Gq=2;\x1b\\\x1b[3B", rows[6].text);
    try testing.expectEqualStrings("", rows[7].text);
    // A detail with no prompt before it is still shown, as a notice.
    var lone: Transcript = .{ .alloc = a };
    defer lone.deinit();
    try lone.apply(.{ .attachment = .{ .label = "image #1: x.png" } });
    try testing.expect(lone.blocks.items[0] == .notice);
}

test "the tally counts a call by its result: web calls as searches and pages, a failure only as failed, a cancel only as cancelled" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };
    const calls = [_]struct { name: []const u8, is_error: bool, cancelled: bool = false }{
        .{ .name = "web_search", .is_error = false },
        .{ .name = "web_search", .is_error = false },
        .{ .name = "web_fetch", .is_error = false },
        .{ .name = "read_file", .is_error = false },
        // A refused fetch, a command that exited 1, and a cancelled search.
        .{ .name = "web_fetch", .is_error = true },
        .{ .name = "bash", .is_error = true },
        .{ .name = "web_search", .is_error = true, .cancelled = true },
    };
    for (calls, 1..) |call, id| {
        try tr.apply(.{ .tool_call = .{ .id = @intCast(id), .name = call.name, .summary = call.name } });
        try tr.apply(.{ .tool_result = .{ .id = @intCast(id), .text = "", .truncated = false, .is_error = call.is_error, .cancelled = call.cancelled } });
    }
    // A call still running when the text resumes has no result to count.
    try tr.apply(.{ .tool_call = .{ .id = 99, .name = "web_fetch", .summary = "Fetch(x)" } });
    try tr.apply(.{ .answer_delta = "Done." });
    var tally: ?[]const u8 = null;
    for (tr.blocks.items) |block| if (block == .ops) {
        tally = block.ops;
    };
    try testing.expectEqualStrings("Read 1 file, searched the web 2 times, fetched 1 page, 2 calls failed, 1 cancelled", tally.?);
    // A failure alone still writes the row.
    tr.reset();
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "web_fetch", .summary = "Fetch(x)" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "web_fetch: upstream_failed", .truncated = false, .is_error = true } });
    try tr.apply(.{ .turn_end = .{ .stop = .cancelled } });
    const alone = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, alone, "1 call failed\n") != null);
    try testing.expect(std.mem.indexOf(u8, alone, "fetched") == null);
}

test "a turn of several steps ends with what it took and the files it changed" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 100, .th = .{ .kind = .plain } };
    const rows = [_]diff.Row{.{ .new_line = 1, .kind = .add, .text = "x" }};
    try tr.apply(.{ .user = "build it" });
    try tr.apply(.{ .diff = .{ .path = "src/index.html", .rows = &rows } });
    try tr.apply(.{ .diff = .{ .path = "src/app.js", .rows = &rows } });
    try tr.apply(.{ .diff = .{ .path = "src/index.html", .rows = &rows } });
    try tr.apply(.{ .answer_delta = "Done." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .steps = 9, .wall_seconds = 112.4 } } });
    const s = try texts(a, try tr.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, s, "— 9 steps · 1m 52s · 2 files changed: index.html, app.js") != null);

    // Where the time went, from the turn's stats, while the width holds it.
    var timed_turn = transcript();
    defer timed_turn.deinit();
    try timed_turn.apply(.{ .user = "fix it" });
    try timed_turn.apply(.{ .diff = .{ .path = "src/stats.py", .rows = &rows } });
    try timed_turn.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .steps = 9, .wall_seconds = 85.2, .prefill_seconds = 14.4, .decode_seconds = 58.1, .tool_seconds = 4.25 } } });
    const wide = try texts(a, try timed_turn.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, wide, "  — 9 steps · 1m 25s (prefill 14s, decode 58s, tools 4.3s) · 1 file changed: stats.py\n") != null);
    // A narrow terminal drops the breakdown first and keeps the row whole.
    const narrow = try texts(a, try timed_turn.replayRows(a, .{ .width = 60, .th = .{ .kind = .plain } }));
    try testing.expect(std.mem.indexOf(u8, narrow, "  — 9 steps · 1m 25s · 1 file changed: stats.py\n") != null);

    var one = transcript();
    defer one.deinit();
    try one.apply(.{ .user = "hi" });
    try one.apply(.{ .answer_delta = "Hello." });
    try one.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .steps = 1, .wall_seconds = 3 } } });
    const quiet = try texts(a, try one.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, quiet, "steps") == null);

    // Unverified edits are called out beside the changed-files list.
    var unchecked = transcript();
    defer unchecked.deinit();
    try unchecked.apply(.{ .user = "edit it" });
    try unchecked.apply(.{ .diff = .{ .path = "src/app.js", .rows = &rows } });
    try unchecked.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .steps = 2, .wall_seconds = 5, .unverified_edits = true } } });
    const unchecked_text = try texts(a, try unchecked.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, unchecked_text, "1 file changed: app.js · not checked") != null);

    // Compaction count is surfaced in the turn summary too.
    var compacted_turn = transcript();
    defer compacted_turn.deinit();
    try compacted_turn.apply(.{ .user = "work" });
    try compacted_turn.apply(.{ .answer_delta = "Done." });
    try compacted_turn.apply(.{ .turn_end = .{ .stop = .eos, .stats = .{ .steps = 8, .wall_seconds = 30, .compactions = 1 } } });
    const comp_text = try texts(a, try compacted_turn.takeClosed(a, options));
    try testing.expect(std.mem.indexOf(u8, comp_text, "— 8 steps · 30s · compacted\n") != null);
}

test "phase spacing separates thinking, answer, tool bursts, and compaction banners consistently across live, closed, and replay" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tr = transcript();
    defer tr.deinit();
    const options: Render = .{ .width = 80, .th = .{ .kind = .plain } };

    try tr.apply(.{ .user = "build" });
    try tr.apply(.{ .thinking_delta = "plan it" });
    try tr.apply(.{ .thinking_end = 1.2 });
    try tr.apply(.{ .answer_delta = "Running check." });
    try tr.apply(.{ .tool_call = .{ .id = 1, .name = "bash", .summary = "Bash(ls)" } });
    try tr.apply(.{ .tool_result = .{ .id = 1, .text = "ok", .truncated = false, .is_error = false, .summary = "exit 0" } });
    try tr.apply(.{ .tool_call = .{ .id = 2, .name = "bash", .summary = "Bash(pwd)" } });
    try tr.apply(.{ .tool_result = .{ .id = 2, .text = "ok", .truncated = false, .is_error = false, .summary = "exit 0" } });
    try tr.apply(.{ .notice = "── context compacted · 59,000 → 20,000 tokens (20 earlier thoughts dropped)" });
    try tr.apply(.{ .thinking_delta = "next step" });
    try tr.apply(.{ .thinking_end = 0.8 });
    try tr.apply(.{ .answer_delta = "All set." });
    try tr.apply(.{ .turn_end = .{ .stop = .eos } });

    const closed = try tr.takeClosed(a, options);
    const closed_text = try texts(a, closed);
    const replayed_text = try texts(a, try tr.replayRows(a, options));
    try testing.expectEqualStrings(closed_text, replayed_text);

    // Blank line between folded thinking and prose, prose and first tool call,
    // and around the compaction banner; consecutive tool calls stay tight.
    try testing.expect(std.mem.indexOf(u8, closed_text, "(Tab to unfold)\n\nRunning check.\n\n● Bash(ls)") != null);
    try testing.expect(std.mem.indexOf(u8, closed_text, "└ exit 0\n● Bash(pwd)") != null);
    try testing.expect(std.mem.indexOf(u8, closed_text, "└ exit 0\nRan 2 shell commands\n\n── context compacted · 59,000 → 20,000 tokens") != null);
    try testing.expect(std.mem.indexOf(u8, closed_text, "────\n\n▸ Thought for 0.8s") != null);
    // Banner row carries the warning style.
    var saw_banner = false;
    for (closed) |row| {
        if (std.mem.startsWith(u8, row.text, "── context compacted")) {
            try testing.expectEqual(theme.Style.warning, row.style.?);
            saw_banner = true;
        }
    }
    try testing.expect(saw_banner);
}
