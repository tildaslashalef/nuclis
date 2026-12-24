//! The prompt editor: a flat UTF-8 buffer, a cursor, paste chips, and prompt
//! history — everything needed to compose a turn, and nothing about models,
//! tokens, or files. Rows wrap at the last space that fits; a scrolled view
//! keeps the cursor's row and marks hidden ones `… N lines above`.
//!
//! A paste longer than a few lines is not inserted as text: the bytes go into
//! the buffer and a `Chip` records the range, rendering as
//! `[pasted 96 lines, 6.1 KB]`. The chip is a view over the buffer, never a
//! copy — what is sent is the text itself. Cursor motion steps over a chip,
//! Backspace at its edge deletes it whole, Ctrl-E expands it, and any edit
//! inside it expands it too. Up/Down move within a multi-line input and reach
//! history only from the first or last row.
//!
//! A paste that is one file's path (a drop) is asked of the caller's `Probe`:
//! an image or an audio clip becomes an `[image #N]` or `[audio #N]` chip
//! whose bytes are that marker and whose path waits in `attachments`; a text
//! file becomes a `[file name, N lines]` chip over its content. The editor never touches the file system:
//! the probe does, so the tests supply one.
//!
//! The editor owns its buffer, chips, attachments, draft, and history through
//! one allocator; `layout` borrows a short-lived allocator for the rows it
//! returns, which die with the frame. `handleKey` returns an `Action` rather
//! than mutating shared UI state, so a test drives it with keys and asserts
//! on `layout`. See docs/spec.md § Editor for the contract.
const std = @import("std");
const repeat = @import("text.zig").repeat;
const theme = @import("theme.zig");
const screen = @import("screen.zig");
const keys = @import("keys.zig");
const view = @import("view.zig");
const graphemes = @import("graphemes.zig");

const Allocator = std.mem.Allocator;

/// The editor refuses input past this; a prompt is a prompt, not a file.
pub const max_input = 128 * 1024;
/// Submitted prompts kept for recall.
pub const max_history = 200;
/// A paste at or above either bound becomes a chip instead of visible text.
pub const chip_min_lines = 4;
pub const chip_min_bytes = 400;
/// Images one prompt may carry (the vision contract's per-turn bound); the
/// markers stay single-digit, which `renumber` relies on.
pub const max_images = 8;
/// Audio clips one prompt may carry (the chat API's per-request bound), as
/// single-digit as the images.
pub const max_clips = 8;

/// A range of the buffer shown as one token. `start`/`end` are byte offsets
/// into `buffer` and move with every edit before them.
pub const Chip = struct {
    start: usize,
    end: usize,
    /// Line count of the pasted text or file content, for the label (counted
    /// once: the bytes never change while the chip exists).
    lines: usize,
    kind: Kind = .paste,
    /// Index into `attachments` for an image, audio, or file chip.
    attachment: usize = 0,

    pub const Kind = enum { paste, image, audio, file };

    /// A chip whose bytes are its `[kind #N]` marker.
    pub fn isMarker(self: Chip) bool {
        return self.kind == .image or self.kind == .audio;
    }

    pub fn contains(self: Chip, offset: usize) bool {
        return offset > self.start and offset < self.end;
    }
};

/// A file behind an image, audio, or file chip, in the order it was attached.
pub const Attachment = struct {
    kind: Kind,
    /// Owned by the editor.
    path: []u8,
    /// The caller's word on an image or audio chip (`encoding…`, `676
    /// tokens`), shown inside it; empty shows the bare marker.
    note_buffer: [max_note]u8 = undefined,
    note_len: u8 = 0,

    pub const max_note = 32;
    pub const Kind = enum { image, audio, file };
    pub fn note(self: *const Attachment) []const u8 {
        return self.note_buffer[0..self.note_len];
    }
};

/// What a dropped path turned out to be: an image or an audio clip, to attach
/// by path, or a text file whose content (owned by the editor's allocator
/// from then on) becomes a file chip.
pub const Dropped = union(enum) { image, audio, text: []u8 };

/// The caller's file-system side of a drop: null means "not a droppable
/// file", and the paste stays text.
pub const Probe = struct {
    context: *anyopaque,
    call: *const fn (*anyopaque, Allocator, path: []const u8) ?Dropped,
};

/// Whether a path's extension names an image the vision contract decodes.
pub fn looksLikeImage(path: []const u8) bool {
    const dot = std.mem.lastIndexOfScalar(u8, path, '.') orelse return false;
    const ext = path[dot + 1 ..];
    inline for (.{ "png", "jpg", "jpeg", "gif", "webp", "heic", "tiff", "tif", "bmp", "ppm" }) |known| {
        if (std.ascii.eqlIgnoreCase(ext, known)) return true;
    }
    return false;
}

/// Whether a path's extension names an audio file the agent attaches (what
/// the audio decoder reads, `inference.media.audio.readable`).
pub fn looksLikeAudio(path: []const u8) bool {
    const dot = std.mem.lastIndexOfScalar(u8, path, '.') orelse return false;
    const ext = path[dot + 1 ..];
    inline for (.{ "wav", "m4a", "mp3", "flac", "aiff", "aif" }) |known| {
        if (std.ascii.eqlIgnoreCase(ext, known)) return true;
    }
    return false;
}

/// The one path a drop pasted, or null when the text is not shaped like one:
/// a single line, a `file://` prefix removed, backslash escapes and a pair of
/// quotes (Terminal.app, iTerm2) undone. Caller owns the result.
pub fn droppedPath(alloc: Allocator, pasted: []const u8) !?[]u8 {
    var t = std.mem.trim(u8, pasted, " \t\r\n");
    if (t.len == 0 or std.mem.indexOfScalar(u8, t, '\n') != null) return null;
    if (std.mem.startsWith(u8, t, "file://")) t = t["file://".len..];
    const quoted = t.len >= 2 and (t[0] == '\'' or t[0] == '"') and t[t.len - 1] == t[0];
    if (quoted) t = t[1 .. t.len - 1];
    if (t.len == 0 or t[0] != '/' and t[0] != '~' and t[0] != '.') return null;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < t.len) : (i += 1) {
        if (t[i] == '\\' and i + 1 < t.len) {
            i += 1;
        } else if (t[i] == ' ' and !quoted) {
            // An unescaped space outside quotes: two words, not a path.
            out.deinit(alloc);
            return null;
        }
        try out.append(alloc, t[i]);
    }
    return try out.toOwnedSlice(alloc);
}

/// The path an `@word` names: the `@`, a pair of quotes or one still open,
/// and otherwise backslash escapes removed. Caller owns the result.
pub fn atPath(alloc: Allocator, word: []const u8) ![]u8 {
    const t = if (word.len > 0 and word[0] == '@') word[1..] else word;
    if (t.len > 0 and (t[0] == '"' or t[0] == '\'')) {
        const closed = t.len >= 2 and t[t.len - 1] == t[0];
        return alloc.dupe(u8, t[1 .. t.len - @intFromBool(closed)]);
    }
    var out: std.ArrayList(u8) = try .initCapacity(alloc, t.len);
    errdefer out.deinit(alloc);
    var i: usize = 0;
    while (i < t.len) : (i += 1) {
        if (t[i] == '\\' and i + 1 < t.len) i += 1;
        out.appendAssumeCapacity(t[i]);
    }
    return out.toOwnedSlice(alloc);
}

/// The `@word` that names `path`, the inverse of `atPath`: bare when it can
/// be, else quoted (left open after a directory, to go on into it), else
/// escaped when the path holds a quote itself. Caller owns the result.
pub fn atWord(alloc: Allocator, path: []const u8) ![]u8 {
    if (std.mem.indexOfAny(u8, path, " \t\\'\"") == null) return alloc.print("@{s}", .{path});
    if (std.mem.indexOfScalar(u8, path, '"') == null)
        return alloc.print("@\"{s}{s}", .{ path, if (std.mem.endsWith(u8, path, "/")) "" else "\"" });
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(alloc);
    try out.append(alloc, '@');
    for (path) |c| {
        if (std.mem.indexOfScalar(u8, " \t\\'\"", c) != null) try out.append(alloc, '\\');
        try out.append(alloc, c);
    }
    return out.toOwnedSlice(alloc);
}

/// What a key did. `ignored` means the editor does not own that key and the
/// caller should decide (the agent's Ctrl-T, Ctrl-W, Tab, quit keys).
pub const Action = enum { none, ignored, submit };

pub const Layout = struct {
    rows: []const screen.Row,
    /// Index into `rows` of the row holding the insertion point.
    cursor_row: usize,
    /// Display column of the insertion point, 0-based inside the text area.
    cursor_col: usize,
};

pub const Options = struct {
    /// Display cells available for text, excluding the two-cell prompt.
    width: usize,
    /// The idle height of the box, padded with empty rows.
    min_rows: usize,
    max_rows: usize,
    theme: theme.Theme,
};

/// How the box is framed. `width` is the frame's outer width; the text area
/// inside is `width - frame_cells`, which is what `layout` must have been
/// given.
pub const Frame = struct {
    width: usize,
    theme: theme.Theme,
    /// The frame's colour: the effort ramp, chosen by the caller.
    style: theme.Style = .frame_off,
    /// Drawn in the top edge after the corner while a turn runs; empty when
    /// idle.
    spinner: []const u8 = "",
    /// Dim text shown in the first row of an empty box: the keys that matter
    /// now. Cut at the text area's width; empty draws nothing.
    placeholder: []const u8 = "",
};

/// Cells the frame and the prompt take from a row: the two edges, a space
/// inside each, and the two-cell prompt.
pub const frame_cells: usize = 6;
/// Cells before the first text cell of a framed row: edge, space, prompt.
pub const frame_lead: usize = 4;

/// The framed box: the top edge, every layout row between two edges, and the
/// bottom edge. Rows are raw; the frame is the only decoration; the caller places the cursor `frame_lead` cells in on row
/// `1 + cursor_row`.
pub fn frame(a: Allocator, layout: Layout, options: Frame) ![]const screen.Row {
    const th = options.theme;
    const gl = th.glyphs();
    var rows: std.ArrayList(screen.Row) = .empty;
    const inner = options.width -| 2;
    var top: std.Io.Writer.Allocating = .init(a);
    try top.writer.print("{s}{s}", .{ th.paint(options.style), gl.box_tl });
    var drawn: usize = 0;
    if (options.spinner.len > 0 and inner >= 3) {
        try top.writer.print("{s}{s}{s}", .{ gl.box_h, options.spinner, gl.box_h });
        drawn = 3;
    }
    for (drawn..inner) |_| try top.writer.writeAll(gl.box_h);
    try top.writer.print("{s}{s}", .{ gl.box_tr, theme.reset });
    try rows.append(a, .{ .text = top.written(), .raw = true });
    const text_width = options.width -| frame_cells;
    for (layout.rows, 0..) |row, i| {
        var text = row.text;
        if (i == 0 and options.placeholder.len > 0) {
            const shown = try view.fit(a, options.placeholder, text_width);
            const pad = text_width -| view.width(shown);
            var padded: std.ArrayList(u8) = .empty;
            try padded.print(a, "{s}{s}{s}", .{ th.paint(.dim), shown, theme.reset });
            try padded.appendNTimes(a, ' ', pad);
            text = padded.items;
        }
        var w: std.Io.Writer.Allocating = .init(a);
        try w.writer.print("{s}{s}{s} {s}{s} {s}{s}{s}", .{
            th.paint(options.style), gl.box_v,    theme.reset,
            row.prefix,              text,        th.paint(options.style),
            gl.box_v,                theme.reset,
        });
        try rows.append(a, .{ .text = w.written(), .raw = true });
    }
    var bottom: std.Io.Writer.Allocating = .init(a);
    try bottom.writer.print("{s}{s}", .{ th.paint(options.style), gl.box_bl });
    for (0..inner) |_| try bottom.writer.writeAll(gl.box_h);
    try bottom.writer.print("{s}{s}", .{ gl.box_br, theme.reset });
    try rows.append(a, .{ .text = bottom.written(), .raw = true });
    return rows.items;
}

/// A row of the wrapped buffer, as byte offsets. `end` excludes the newline
/// or the space a wrap broke on, so rendering a span never shows it.
const Span = struct { start: usize, end: usize };

pub const Editor = struct {
    alloc: Allocator,
    buffer: std.ArrayList(u8) = .empty,
    /// Insertion point, always on a UTF-8 code point boundary and never
    /// strictly inside a chip.
    cursor: usize = 0,
    chips: std.ArrayList(Chip) = .empty,
    /// The files behind image, audio, and file chips, in attachment order; a
    /// marker's number is its rank among the attachments of its kind.
    attachments: std.ArrayList(Attachment) = .empty,
    /// Consulted by `endPaste` for a paste shaped like one path.
    probe: ?Probe = null,
    /// Bytes of a bracketed paste in progress; committed by `endPaste`.
    pending: std.ArrayList(u8) = .empty,
    pasting: bool = false,
    /// The paste in progress passed `max_input`: the rest of it is dropped
    /// as it arrives, and the whole paste is refused at its end.
    paste_overflow: bool = false,
    /// A paste was refused for its size since the driver last asked
    /// (`takeRefusedPaste`).
    refused_paste: bool = false,
    /// Submitted prompts, oldest first; `index` is null when not browsing
    /// and the draft holds the input the first recall displaced: its bytes,
    /// its chips, and its attachments (owned, moved back when it returns).
    history: std.ArrayList([]const u8) = .empty,
    index: ?usize = null,
    draft: std.ArrayList(u8) = .empty,
    draft_chips: std.ArrayList(Chip) = .empty,
    draft_attachments: std.ArrayList(Attachment) = .empty,
    /// First visible row of the wrapped buffer.
    scroll: usize = 0,
    /// Text width of the last `layout`, so vertical motion knows where the
    /// rows break. Zero before the first layout: Up/Down are history then.
    last_width: usize = 0,

    pub fn deinit(self: *Editor) void {
        self.buffer.deinit(self.alloc);
        self.chips.deinit(self.alloc);
        self.dropAttachments();
        self.attachments.deinit(self.alloc);
        self.pending.deinit(self.alloc);
        for (self.history.items) |item| self.alloc.free(item);
        self.history.deinit(self.alloc);
        self.draft.deinit(self.alloc);
        self.draft_chips.deinit(self.alloc);
        self.dropDraftAttachments();
        self.draft_attachments.deinit(self.alloc);
    }

    fn dropDraftAttachments(self: *Editor) void {
        for (self.draft_attachments.items) |att| self.alloc.free(att.path);
        self.draft_attachments.clearRetainingCapacity();
    }

    /// The text a turn would send: the buffer as typed, chips expanded,
    /// because a chip was only ever a way to look at it.
    pub fn text(self: *const Editor) []const u8 {
        return self.buffer.items;
    }

    pub fn isEmpty(self: *const Editor) bool {
        return self.buffer.items.len == 0;
    }

    pub fn clear(self: *Editor) void {
        self.buffer.clearRetainingCapacity();
        self.chips.clearRetainingCapacity();
        self.dropAttachments();
        // A draft displaced by a recalled prompt that was sent is gone.
        self.dropDraftAttachments();
        self.cursor = 0;
        self.index = null;
        self.scroll = 0;
    }

    /// The files behind the prompt's chips, in attachment order; the image
    /// and audio ones, in this order, are what `[image #N]` and `[audio #N]`
    /// number.
    pub fn attachmentList(self: *const Editor) []const Attachment {
        return self.attachments.items;
    }

    /// Sets attachment `index`'s note (cut at `Attachment.max_note` bytes,
    /// on a code point boundary). Only the label changes, never the bytes.
    pub fn setNote(self: *Editor, index: usize, note: []const u8) void {
        const att = &self.attachments.items[index];
        var n = @min(note.len, Attachment.max_note);
        while (n > 0 and n < note.len and note[n] & 0xC0 == 0x80) n -= 1;
        @memcpy(att.note_buffer[0..n], note[0..n]);
        att.note_len = @intCast(n);
    }

    pub fn imageCount(self: *const Editor) usize {
        return self.countOf(.image);
    }

    pub fn clipCount(self: *const Editor) usize {
        return self.countOf(.audio);
    }

    fn countOf(self: *const Editor, kind: Attachment.Kind) usize {
        var count: usize = 0;
        for (self.attachments.items) |att| count += @intFromBool(att.kind == kind);
        return count;
    }

    /// Attaches an image by path and inserts its `[image #N]` chip at the
    /// cursor (a drop, a typed path). `TooManyImages` past `max_images`.
    pub fn attachImage(self: *Editor, path: []const u8) !void {
        if (self.imageCount() >= max_images) return error.TooManyImages;
        try self.attachMarked(.image, path);
    }

    /// Attaches an audio clip by path and inserts its `[audio #N]` chip at
    /// the cursor. `TooManyClips` past `max_clips`.
    pub fn attachAudio(self: *Editor, path: []const u8) !void {
        if (self.clipCount() >= max_clips) return error.TooManyClips;
        try self.attachMarked(.audio, path);
    }

    fn attachMarked(self: *Editor, kind: Attachment.Kind, path: []const u8) !void {
        const owned = try self.alloc.dupe(u8, path);
        errdefer self.alloc.free(owned);
        try self.attachments.append(self.alloc, .{ .kind = kind, .path = owned });
        errdefer _ = self.attachments.pop();
        var label: [16]u8 = undefined;
        const marker = try std.fmt.bufPrint(&label, "[{s} #{d}]", .{ @tagName(kind), self.countOf(kind) });
        try self.insertChip(marker, .{ .start = 0, .end = 0, .lines = 1, .kind = if (kind == .image) .image else .audio, .attachment = self.attachments.items.len - 1 });
    }

    /// Attaches a text file: its content, fenced and headed by the path, is
    /// the chip's bytes. Takes ownership of `content`. `LimitExceeded` when
    /// the input limit would be passed; the content is freed either way.
    pub fn attachFile(self: *Editor, path: []const u8, content: []u8) !void {
        defer self.alloc.free(content);
        const body = std.mem.trimEnd(u8, content, "\n");
        const bytes = try self.alloc.print("```{s}\n{s}\n```", .{ path, body });
        defer self.alloc.free(bytes);
        if (self.buffer.items.len + bytes.len > max_input) return error.LimitExceeded;
        const owned = try self.alloc.dupe(u8, path);
        errdefer self.alloc.free(owned);
        try self.attachments.append(self.alloc, .{ .kind = .file, .path = owned });
        errdefer _ = self.attachments.pop();
        try self.insertChip(bytes, .{ .start = 0, .end = 0, .lines = std.mem.count(u8, body, "\n") + 1, .kind = .file, .attachment = self.attachments.items.len - 1 });
    }

    /// At submit: every word outside a chip (`wordEnd`: a quoted or escaped
    /// path is one) that names an image or a clip the probe accepts (a path
    /// as a terminal without bracketed paste types a drop, or an `@path`)
    /// becomes its chip in place, so what is recorded shows what was
    /// attached. Returns how many were.
    pub fn attachTypedMedia(self: *Editor) !usize {
        const probe = self.probe orelse return 0;
        // The words first, so a replacement never moves one still to be
        // scanned; then the replacements in prompt order, each shifting the
        // ranges after it.
        const Range = struct { start: usize, end: usize };
        var words: std.ArrayList(Range) = .empty;
        defer words.deinit(self.alloc);
        var at: usize = 0;
        while (at < self.buffer.items.len) {
            const items = self.buffer.items;
            if (self.chipStartingAt(at)) |i| {
                at = self.chips.items[i].end;
                continue;
            }
            if (std.ascii.isWhitespace(items[at])) {
                at += 1;
                continue;
            }
            const end = self.wordEnd(at);
            const name = std.mem.trimEnd(u8, items[at..end], "'\"");
            if (looksLikeImage(name) or looksLikeAudio(name)) try words.append(self.alloc, .{ .start = at, .end = end });
            at = end;
        }
        var attached: usize = 0;
        var shift_by: isize = 0;
        for (words.items) |word| {
            const start: usize = @intCast(@as(isize, @intCast(word.start)) + shift_by);
            const end: usize = @intCast(@as(isize, @intCast(word.end)) + shift_by);
            const typed = self.buffer.items[start..end];
            // `@path` names a workspace file the way completion offers it.
            const path = (if (typed[0] == '@') try atPath(self.alloc, typed) else try droppedPath(self.alloc, typed)) orelse continue;
            defer self.alloc.free(path);
            const full = if (looksLikeImage(path)) self.imageCount() >= max_images else self.clipCount() >= max_clips;
            if (full) continue;
            const dropped = probe.call(probe.context, self.alloc, path) orelse continue;
            const kind: Attachment.Kind = switch (dropped) {
                .image => .image,
                .audio => .audio,
                .text => |content| {
                    self.alloc.free(content);
                    continue;
                },
            };
            try self.remove(start, end);
            self.cursor = start;
            try self.attachMarked(kind, path);
            shift_by += @as(isize, @intCast(self.cursor - start)) - @as(isize, @intCast(end - start));
            attached += 1;
        }
        self.cursor = self.buffer.items.len;
        return attached;
    }

    /// The end of the word starting at `at`, never inside a chip: a quoted
    /// path whole (`'/a b.png'`, `@"a b.png"`; other quoted text is words),
    /// else up to the next whitespace no backslash escapes.
    fn wordEnd(self: *const Editor, at: usize) usize {
        const items = self.buffer.items;
        const open = at + @intFromBool(items[at] == '@');
        if (open + 1 < items.len and (items[open] == '"' or items[open] == '\'') and
            (open > at or std.mem.indexOfScalar(u8, "/~.", items[open + 1]) != null))
        {
            var end = open + 1;
            while (end < items.len and items[end] != '\n' and self.chipStartingAt(end) == null) : (end += 1) {
                if (items[end] == items[open]) return end + 1;
            }
        }
        var end = at;
        while (end < items.len and self.chipStartingAt(end) == null) : (end += 1) {
            if (std.ascii.isWhitespace(items[end]) and !(items[end] == ' ' and end > at and items[end - 1] == '\\')) break;
        }
        return end;
    }

    /// Inserts `bytes` at the cursor as one chip (`kind` and `attachment`
    /// from `template`).
    fn insertChip(self: *Editor, bytes: []const u8, template: Chip) !void {
        if (self.buffer.items.len + bytes.len > max_input) return error.LimitExceeded;
        const start = self.cursor;
        self.expandAt(start);
        try self.buffer.insertSlice(self.alloc, start, bytes);
        self.shift(start, @intCast(bytes.len));
        var chip = template;
        chip.start = start;
        chip.end = start + bytes.len;
        try self.chips.append(self.alloc, chip);
        std.mem.sort(Chip, self.chips.items, {}, lessThan);
        self.cursor = start + bytes.len;
        self.index = null;
    }

    /// Forgets attachment `index` and renumbers the markers after it.
    fn dropAttachment(self: *Editor, index: usize) void {
        self.alloc.free(self.attachments.items[index].path);
        _ = self.attachments.orderedRemove(index);
        for (self.chips.items) |*chip| {
            if (chip.kind != .paste and chip.attachment > index) chip.attachment -= 1;
        }
        self.renumber();
    }

    fn dropAttachments(self: *Editor) void {
        for (self.attachments.items) |att| self.alloc.free(att.path);
        self.attachments.clearRetainingCapacity();
    }

    /// Rewrites every marker to its rank among the attachments of its kind.
    /// Markers are single-digit (`max_images`, `max_clips`), so the bytes
    /// keep their length and no offset moves.
    fn renumber(self: *Editor) void {
        for (self.chips.items) |chip| {
            if (!chip.isMarker()) continue;
            const kind = self.attachments.items[chip.attachment].kind;
            var rank: usize = 0;
            for (self.attachments.items[0 .. chip.attachment + 1]) |att| rank += @intFromBool(att.kind == kind);
            var label: [16]u8 = undefined;
            const marker = std.fmt.bufPrint(&label, "[{s} #{d}]", .{ @tagName(kind), rank }) catch unreachable;
            if (marker.len == chip.end - chip.start) @memcpy(self.buffer.items[chip.start..chip.end], marker);
        }
    }

    // ----- keys -----

    pub fn handleKey(self: *Editor, key: keys.Key) !Action {
        // A bracketed paste is content: nothing inside it is a command, and
        // the bytes accumulate until the end marker so the whole paste can
        // be weighed at once.
        switch (key) {
            .paste_begin => {
                self.pasting = true;
                self.paste_overflow = false;
                self.pending.clearRetainingCapacity();
                return .none;
            },
            .paste_end => {
                try self.endPaste();
                return .none;
            },
            else => {},
        }
        if (self.pasting) {
            const piece: []const u8 = switch (key) {
                .text => |t| t,
                .enter, .newline => "\n",
                // No tab width here; four spaces keep the cursor honest.
                .tab => "    ",
                else => "",
            };
            if (self.pending.items.len + piece.len > max_input) {
                self.paste_overflow = true;
            } else if (!self.paste_overflow) try self.pending.appendSlice(self.alloc, piece);
            return .none;
        }
        switch (key) {
            .text => |t| try self.insert(t),
            .enter, .alt_enter => return .submit,
            .newline => try self.insert("\n"),
            .backspace => try self.backspace(),
            .delete => try self.deleteForward(),
            .left => self.cursor = self.prev(self.cursor),
            .right => self.cursor = self.next(self.cursor),
            .home => self.cursor = 0,
            .end => self.cursor = self.buffer.items.len,
            .up => try self.vertical(.up),
            .down => try self.vertical(.down),
            .ctrl => |c| switch (c) {
                'j' => try self.insert("\n"),
                'e' => try self.expandChip(),
                else => return .ignored,
            },
            else => return .ignored,
        }
        return .none;
    }

    // ----- editing -----

    /// Inserts typed text at the cursor. Input past the limit is refused
    /// whole rather than truncated: half a paste is worse than none.
    pub fn insert(self: *Editor, t: []const u8) !void {
        if (t.len == 0 or self.buffer.items.len + t.len > max_input) return;
        self.expandAt(self.cursor);
        try self.buffer.insertSlice(self.alloc, self.cursor, t);
        self.shift(self.cursor, @intCast(t.len));
        self.cursor += t.len;
        self.index = null;
    }

    /// Commits a bracketed paste: a long one becomes a chip over the bytes,
    /// a short one is ordinary typed text.
    fn endPaste(self: *Editor) !void {
        self.pasting = false;
        const pasted = self.pending.items;
        if (self.paste_overflow or self.buffer.items.len + pasted.len > max_input) {
            self.paste_overflow = false;
            self.refused_paste = true;
            self.pending.clearRetainingCapacity();
            return;
        }
        if (pasted.len == 0) return;
        // A drop: one path, which the probe turns into an image, audio, or
        // file chip. Anything it does not recognize is pasted as typed.
        if (self.probe) |probe| if (try droppedPath(self.alloc, pasted)) |path| {
            defer self.alloc.free(path);
            if (probe.call(probe.context, self.alloc, path)) |dropped| {
                defer self.pending.clearRetainingCapacity();
                switch (dropped) {
                    .image => self.attachImage(path) catch |err| switch (err) {
                        error.TooManyImages, error.LimitExceeded => return,
                        else => return err,
                    },
                    .audio => self.attachAudio(path) catch |err| switch (err) {
                        error.TooManyClips, error.LimitExceeded => return,
                        else => return err,
                    },
                    .text => |content| self.attachFile(path, content) catch |err| switch (err) {
                        error.LimitExceeded => return,
                        else => return err,
                    },
                }
                return;
            }
        };
        const line_count = std.mem.count(u8, pasted, "\n") + 1;
        const chip = line_count >= chip_min_lines or pasted.len >= chip_min_bytes;
        const start = self.cursor;
        self.expandAt(start);
        try self.buffer.insertSlice(self.alloc, start, pasted);
        self.shift(start, @intCast(pasted.len));
        if (chip) {
            try self.chips.append(self.alloc, .{ .start = start, .end = start + pasted.len, .lines = line_count });
            std.mem.sort(Chip, self.chips.items, {}, lessThan);
        }
        self.cursor = start + pasted.len;
        self.index = null;
        self.pending.clearRetainingCapacity();
    }

    /// Drops a paste in progress, for a paste whose end marker never came:
    /// until then it takes every key as text.
    pub fn abandonPaste(self: *Editor) void {
        self.pasting = false;
        self.paste_overflow = false;
        self.pending.clearRetainingCapacity();
    }

    /// Whether a paste was refused for its size since the last call.
    pub fn takeRefusedPaste(self: *Editor) bool {
        defer self.refused_paste = false;
        return self.refused_paste;
    }

    fn lessThan(_: void, a: Chip, b: Chip) bool {
        return a.start < b.start;
    }

    fn backspace(self: *Editor) !void {
        if (self.chipEndingAt(self.cursor)) |i| return self.removeChip(i);
        const start = self.prev(self.cursor);
        if (start == self.cursor) return;
        try self.remove(start, self.cursor);
        self.cursor = start;
    }

    fn deleteForward(self: *Editor) !void {
        if (self.chipStartingAt(self.cursor)) |i| return self.removeChip(i);
        const end = self.next(self.cursor);
        if (end == self.cursor) return;
        try self.remove(self.cursor, end);
    }

    fn removeChip(self: *Editor, i: usize) !void {
        const chip = self.chips.items[i];
        _ = self.chips.orderedRemove(i);
        try self.remove(chip.start, chip.end);
        self.cursor = chip.start;
        if (chip.kind != .paste) self.dropAttachment(chip.attachment);
    }

    /// Forgets chip `i` and, for an attachment, the file behind it; the
    /// bytes stay in the buffer as ordinary text.
    fn forgetChip(self: *Editor, i: usize) void {
        const chip = self.chips.orderedRemove(i);
        if (chip.kind != .paste) self.dropAttachment(chip.attachment);
    }

    /// Deletes `[from, to)` and moves every chip that outlives it.
    fn remove(self: *Editor, from: usize, to: usize) !void {
        try self.buffer.replaceRange(self.alloc, from, to - from, "");
        const len: isize = @intCast(to - from);
        var i: usize = 0;
        while (i < self.chips.items.len) {
            const chip = &self.chips.items[i];
            // A chip the deletion touched at all is no longer what was
            // pasted: it becomes ordinary text.
            if (chip.start < to and from < chip.end) {
                self.forgetChip(i);
                continue;
            }
            if (chip.start >= to) {
                chip.start = @intCast(@as(isize, @intCast(chip.start)) - len);
                chip.end = @intCast(@as(isize, @intCast(chip.end)) - len);
            }
            i += 1;
        }
        self.index = null;
    }

    fn shift(self: *Editor, at: usize, len: isize) void {
        for (self.chips.items) |*chip| {
            if (chip.start >= at) {
                chip.start = @intCast(@as(isize, @intCast(chip.start)) + len);
                chip.end = @intCast(@as(isize, @intCast(chip.end)) + len);
            }
        }
    }

    /// Ctrl-E on a chip: drop the range so the pasted text is editable. An
    /// image chip expands to its path, since its marker is not the file.
    fn expandChip(self: *Editor) !void {
        const i = self.chipStartingAt(self.cursor) orelse self.chipEndingAt(self.cursor) orelse return;
        const chip = self.chips.items[i];
        if (chip.isMarker()) {
            const path = try self.alloc.dupe(u8, self.attachments.items[chip.attachment].path);
            defer self.alloc.free(path);
            _ = self.chips.orderedRemove(i);
            try self.remove(chip.start, chip.end);
            self.cursor = chip.start;
            self.dropAttachment(chip.attachment);
            try self.insert(path);
            return;
        }
        self.forgetChip(i);
    }

    /// Any edit strictly inside a chip expands it first.
    fn expandAt(self: *Editor, offset: usize) void {
        for (self.chips.items, 0..) |chip, i| {
            if (chip.contains(offset)) {
                self.forgetChip(i);
                return;
            }
        }
    }

    fn chipStartingAt(self: *const Editor, offset: usize) ?usize {
        for (self.chips.items, 0..) |chip, i| if (chip.start == offset) return i;
        return null;
    }
    fn chipEndingAt(self: *const Editor, offset: usize) ?usize {
        for (self.chips.items, 0..) |chip, i| if (chip.end == offset) return i;
        return null;
    }
    fn chipAt(self: *const Editor, offset: usize) ?Chip {
        for (self.chips.items) |chip| if (chip.start == offset) return chip;
        return null;
    }

    /// Byte offset of the grapheme cluster before `from`, stepping over a chip.
    fn prev(self: *const Editor, from: usize) usize {
        if (self.chipEndingAt(from)) |i| return self.chips.items[i].start;
        return graphemes.clusterPrev(self.buffer.items, from);
    }
    /// Byte offset of the grapheme cluster after `from`, stepping over a chip.
    fn next(self: *const Editor, from: usize) usize {
        if (self.chipStartingAt(from)) |i| return self.chips.items[i].end;
        return graphemes.clusterNext(self.buffer.items, from);
    }

    // ----- completion -----

    /// The word the cursor is at the end of: everything back to the last
    /// space or newline, an escaped space and those of an open `@"` being
    /// part of the word. Empty when the cursor follows one of those, or when
    /// it sits inside a paste chip, where a completion would be meaningless.
    pub fn wordBefore(self: *const Editor) []const u8 {
        for (self.chips.items) |chip| {
            if (chip.contains(self.cursor) or chip.end == self.cursor) return "";
        }
        return self.buffer.items[self.wordStart()..self.cursor];
    }

    fn wordStart(self: *const Editor) usize {
        const items = self.buffer.items[0..self.cursor];
        if (self.openQuote(items)) |at| return at;
        var start = items.len;
        while (start > 0) : (start -= 1) {
            const c = items[start - 1];
            const escaped = c == ' ' and start >= 2 and items[start - 2] == '\\';
            if (!escaped and (c == ' ' or c == '\t' or c == '\n')) break;
        }
        return start;
    }

    /// Where the `@"` on the last line of `items` starts, when its quote is
    /// still open and no chip lies in or after it.
    fn openQuote(self: *const Editor, items: []const u8) ?usize {
        const line = if (std.mem.lastIndexOfScalar(u8, items, '\n')) |n| n + 1 else 0;
        const at = line + (std.mem.lastIndexOf(u8, items[line..], "@\"") orelse return null);
        if (at > 0 and !std.ascii.isWhitespace(items[at - 1])) return null;
        if (std.mem.indexOfScalar(u8, items[at + 2 ..], '"') != null) return null;
        for (self.chips.items) |chip| if (chip.end > at and chip.start < items.len) return null;
        return at;
    }

    /// Whether the word under the cursor is the first thing in the buffer,
    /// which is the only place a slash command can be.
    pub fn atFirstWord(self: *const Editor) bool {
        return self.wordStart() == 0;
    }

    /// Replaces that word with `replacement` (accepting a completion). The
    /// cursor lands after it, as if the text had been typed.
    pub fn replaceWord(self: *Editor, replacement: []const u8) !void {
        const start = self.wordStart();
        if (start < self.cursor) {
            try self.remove(start, self.cursor);
            self.cursor = start;
        }
        try self.insert(replacement);
    }

    /// Deletes `word` before the cursor (just accepted, about to become its
    /// chip). False when it is not there: an insert past the limit is refused.
    pub fn dropBefore(self: *Editor, word: []const u8) !bool {
        if (!std.mem.endsWith(u8, self.buffer.items[0..self.cursor], word)) return false;
        const start = self.cursor - word.len;
        try self.remove(start, self.cursor);
        self.cursor = start;
        return true;
    }

    // ----- history -----

    /// Archives a submitted prompt. Duplicates of the newest entry are not
    /// repeated, so Up is not full of the same line.
    pub fn remember(self: *Editor, t: []const u8) !void {
        if (t.len == 0) return;
        if (self.history.items.len > 0 and std.mem.eql(u8, self.history.items[self.history.items.len - 1], t)) {
            self.index = null;
            return;
        }
        const copy = try self.alloc.dupe(u8, t);
        errdefer self.alloc.free(copy);
        try self.history.append(self.alloc, copy);
        self.index = null;
        if (self.history.items.len > max_history) self.alloc.free(self.history.orderedRemove(0));
    }

    /// Seeds the history from storage (oldest first), as `src/agent/` loads
    /// it at startup. Takes ownership of nothing: every entry is copied.
    pub fn seedHistory(self: *Editor, items: []const []const u8) !void {
        for (items) |item| try self.remember(item);
    }

    /// Up from the first row and Down from the last reach the history;
    /// anywhere else they move the cursor by one display row.
    fn vertical(self: *Editor, direction: enum { up, down }) !void {
        if (self.last_width > 0) {
            var arena = std.heap.ArenaAllocator.init(self.alloc);
            defer arena.deinit();
            const spans = try self.wrap(arena.allocator(), self.last_width);
            const row = self.rowOf(spans, self.cursor);
            const target: ?usize = switch (direction) {
                .up => if (row > 0) row - 1 else null,
                .down => if (row + 1 < spans.len) row + 1 else null,
            };
            if (target) |t| {
                const column = self.columnIn(spans[row], self.cursor);
                self.cursor = self.offsetIn(spans[t], column);
                return;
            }
        }
        try self.recall(if (direction == .up) .older else .newer);
    }

    /// Recalls the previous or next submitted prompt. The input is saved as
    /// a draft before the first recall and restored past the newest.
    fn recall(self: *Editor, which: enum { older, newer }) !void {
        if (self.history.items.len == 0) return;
        const idx = self.index orelse blk: {
            if (which == .newer) return;
            self.draft.clearRetainingCapacity();
            try self.draft.appendSlice(self.alloc, self.buffer.items);
            self.draft_chips.clearRetainingCapacity();
            try self.draft_chips.appendSlice(self.alloc, self.chips.items);
            self.dropDraftAttachments();
            std.mem.swap(std.ArrayList(Attachment), &self.draft_attachments, &self.attachments);
            break :blk self.history.items.len;
        };
        const target: ?usize = switch (which) {
            .older => if (idx == 0) null else idx - 1,
            .newer => if (idx + 1 < self.history.items.len) idx + 1 else null,
        };
        if (which == .older and target == null) return; // already at the oldest
        self.index = target;
        const t = if (target) |i| self.history.items[i] else self.draft.items;
        self.buffer.clearRetainingCapacity();
        self.chips.clearRetainingCapacity();
        self.dropAttachments();
        if (target == null) {
            try self.chips.appendSlice(self.alloc, self.draft_chips.items);
            std.mem.swap(std.ArrayList(Attachment), &self.draft_attachments, &self.attachments);
        }
        try self.buffer.appendSlice(self.alloc, t);
        self.cursor = self.buffer.items.len;
        self.scroll = 0;
    }

    // ----- layout -----

    /// Wraps the buffer into rows, breaking at the last space that fits and
    /// treating a chip as one unbreakable token. Returns byte spans, so the
    /// cost of laying out a large buffer is an array of offsets.
    fn wrap(self: *const Editor, a: Allocator, width: usize) ![]const Span {
        var spans: std.ArrayList(Span) = .empty;
        const items = self.buffer.items;
        const columns = @max(width, 1);
        var start: usize = 0;
        var offset: usize = 0;
        var used: usize = 0;
        // Byte offset just after the last space seen on this row, and the
        // width of everything after it: where a word wrap breaks.
        var break_at: ?usize = null;
        var since_break: usize = 0;
        while (offset < items.len) {
            if (self.chipAt(offset)) |chip| {
                const w = self.chipWidth(chip);
                if (used + w > columns and used > 0) {
                    try spans.append(a, .{ .start = start, .end = breakEnd(items, break_at, offset) });
                    start = break_at orelse offset;
                    used = if (break_at != null) since_break else 0;
                    break_at = null;
                    since_break = 0;
                }
                used += w;
                since_break += w;
                offset = chip.end;
                continue;
            }
            const end = graphemes.clusterNext(items, offset);
            const cluster = items[offset..end];
            const w = graphemes.clusterWidth(cluster);
            if (cluster.len == 1 and cluster[0] == '\n') {
                try spans.append(a, .{ .start = start, .end = offset });
                offset = end;
                start = offset;
                used = 0;
                break_at = null;
                since_break = 0;
                continue;
            }
            const is_space = cluster.len == 1 and cluster[0] == ' ';
            // One space past the edge is never drawn there: it becomes the
            // next break point instead of breaking the row, so a word that
            // ends exactly at the last column keeps it; a second breaks the
            // row, so a run of spaces never hangs over the box (same rule as
            // `view.lines`).
            if (used + w > columns and used > 0 and !(is_space and used <= columns)) {
                try spans.append(a, .{ .start = start, .end = breakEnd(items, break_at, offset) });
                start = break_at orelse offset;
                used = if (break_at != null) since_break else 0;
                break_at = null;
                since_break = 0;
            }
            used += w;
            since_break += w;
            offset = end;
            if (is_space) {
                break_at = offset;
                since_break = 0;
            }
        }
        try spans.append(a, .{ .start = start, .end = items.len });
        return spans.toOwnedSlice(a);
    }

    /// Where a row ends: before the space a word wrap broke on, so the
    /// trailing space is not drawn at the edge of the box.
    fn breakEnd(items: []const u8, break_at: ?usize, offset: usize) usize {
        const at = break_at orelse return offset;
        return if (at > 0 and items[at - 1] == ' ') at - 1 else at;
    }

    fn chipWidth(self: *const Editor, chip: Chip) usize {
        var buffer: [96]u8 = undefined;
        return view.width(self.chipLabel(&buffer, chip));
    }

    fn chipLabel(self: *const Editor, buffer: []u8, chip: Chip) []const u8 {
        const bytes = chip.end - chip.start;
        switch (chip.kind) {
            // The marker is the buffer's own bytes, with the note inside it.
            .image, .audio => {
                const marker = self.buffer.items[chip.start..chip.end];
                const note = self.attachments.items[chip.attachment].note();
                if (note.len == 0 or marker.len < 2) return marker;
                return std.fmt.bufPrint(buffer, "{s} · {s}]", .{ marker[0 .. marker.len - 1], note }) catch marker;
            },
            .file => {
                const name = std.fs.path.basename(self.attachments.items[chip.attachment].path);
                return std.fmt.bufPrint(buffer, "[file {s}, {d} line{s}]", .{ name, chip.lines, if (chip.lines == 1) "" else "s" }) catch "[file]";
            },
            .paste => {},
        }
        if (bytes < 1024) return std.fmt.bufPrint(buffer, "[pasted {d} lines, {d} B]", .{ chip.lines, bytes }) catch "[pasted]";
        const kb = @as(f64, @floatFromInt(bytes)) / 1024.0;
        return std.fmt.bufPrint(buffer, "[pasted {d} lines, {d:.1} KB]", .{ chip.lines, kb }) catch "[pasted]";
    }

    fn rowOf(self: *const Editor, spans: []const Span, offset: usize) usize {
        _ = self;
        for (spans, 0..) |span, i| {
            if (offset <= span.end) return i;
            // A wrap break swallows the space between the rows: an offset
            // inside that gap belongs to the row that follows.
            if (i + 1 < spans.len and offset < spans[i + 1].start) return i + 1;
        }
        return spans.len -| 1;
    }

    /// Display column of `offset` inside a row.
    fn columnIn(self: *const Editor, span: Span, offset: usize) usize {
        var column: usize = 0;
        var at = span.start;
        const items = self.buffer.items;
        while (at < @min(offset, span.end)) {
            if (self.chipAt(at)) |chip| {
                column += self.chipWidth(chip);
                at = chip.end;
                continue;
            }
            const end = graphemes.clusterNext(items, at);
            column += graphemes.clusterWidth(items[at..end]);
            at = end;
        }
        return column;
    }

    /// The offset in a row nearest to a display column: vertical motion
    /// keeps the column it started from, clamped to the row's end.
    fn offsetIn(self: *const Editor, span: Span, column: usize) usize {
        var used: usize = 0;
        var at = span.start;
        const items = self.buffer.items;
        while (at < span.end) {
            if (self.chipAt(at)) |chip| {
                if (used + self.chipWidth(chip) > column) return at;
                used += self.chipWidth(chip);
                at = chip.end;
                continue;
            }
            const end = graphemes.clusterNext(items, at);
            const w = graphemes.clusterWidth(items[at..end]);
            if (used + w > column) return at;
            used += w;
            at = end;
        }
        return span.end;
    }

    /// The rows to paint, the cursor's place among them, and the scroll
    /// indicator when the buffer is taller than the box. Rows are padded to
    /// the box width and carry the editor background, so the caller appends
    /// them to the live region unchanged.
    pub fn layout(self: *Editor, a: Allocator, options: Options) !Layout {
        self.last_width = options.width;
        const spans = try self.wrap(a, options.width);
        const cursor_row = self.rowOf(spans, self.cursor);
        const capacity = @max(options.max_rows, 1);
        // Keep the cursor's row visible. A scrolled view spends one row on
        // the indicator, so the content it can show is one less than the
        // box — which is exactly the row the cursor would otherwise fall
        // off the bottom of.
        if (spans.len <= capacity or (cursor_row < capacity and self.scroll == 0)) {
            self.scroll = 0;
        } else {
            const content = capacity - 1;
            if (self.scroll == 0) self.scroll = cursor_row + 1 - content;
            if (cursor_row < self.scroll) self.scroll = cursor_row;
            if (cursor_row >= self.scroll + content) self.scroll = cursor_row + 1 - content;
            if (self.scroll + content > spans.len) self.scroll = spans.len - content;
        }
        // A scrolled view spends its first row on the indicator.
        const hidden = self.scroll;
        const content_rows = if (hidden > 0) capacity - 1 else capacity;
        const shown = @min(spans.len - hidden, content_rows);

        var rows: std.ArrayList(screen.Row) = .empty;
        if (hidden > 0) {
            const label = try a.print("{s} {d} lines above", .{ options.theme.glyphs().ellipsis, hidden });
            try rows.append(a, try self.styledRow(a, label, options, .dim, "  "));
        }
        var i: usize = 0;
        while (i < shown) : (i += 1) {
            const span = spans[hidden + i];
            const rendered = try self.renderSpan(a, span, options.theme);
            const prefix: []const u8 = if (rows.items.len == 0) "> " else "  ";
            try rows.append(a, try self.styledRow(a, rendered, options, null, prefix));
        }
        while (rows.items.len < options.min_rows) {
            try rows.append(a, try self.styledRow(a, "", options, null, "  "));
        }
        return .{
            .rows = rows.items,
            .cursor_row = (cursor_row - hidden) + @intFromBool(hidden > 0),
            .cursor_col = self.columnIn(spans[cursor_row], self.cursor),
        };
    }

    /// One box row: pre-styled text padded to the box width, so the editor
    /// background spans it exactly.
    fn styledRow(self: *const Editor, a: Allocator, t: []const u8, options: Options, style: ?theme.Style, prefix: []const u8) !screen.Row {
        _ = self;
        var w: std.Io.Writer.Allocating = .init(a);
        if (style) |s| try w.writer.writeAll(options.theme.paint(s));
        try w.writer.writeAll(t);
        if (style != null) try w.writer.writeAll(theme.reset);
        const pad = options.width -| view.styledWidth(w.written());
        try w.writer.splatByteAll(' ', pad);
        return .{ .text = w.written(), .raw = true, .editor = true, .prefix = prefix };
    }

    /// Renders one row: the buffer's bytes with control characters removed,
    /// and every chip replaced by its label in the chip style.
    fn renderSpan(self: *const Editor, a: Allocator, span: Span, th: theme.Theme) ![]const u8 {
        var w: std.Io.Writer.Allocating = .init(a);
        var at = span.start;
        var plain = span.start;
        while (at < span.end) {
            if (self.chipAt(at)) |chip| {
                try view.safe(&w.writer, self.buffer.items[plain..at]);
                var buffer: [96]u8 = undefined;
                try w.writer.writeAll(th.paint(if (chip.isMarker()) .op_write else .chip));
                try w.writer.writeAll(self.chipLabel(&buffer, chip));
                try w.writer.writeAll(theme.reset);
                at = @min(chip.end, span.end);
                plain = at;
                continue;
            }
            at += @min(std.unicode.utf8ByteSequenceLength(self.buffer.items[at]) catch 1, span.end - at);
        }
        try view.safe(&w.writer, self.buffer.items[plain..span.end]);
        return w.written();
    }
};

// ----- tests -----

const testing = std.testing;

fn editor() Editor {
    return .{ .alloc = testing.allocator };
}

fn typeText(e: *Editor, t: []const u8) !void {
    try e.insert(t);
}

fn paste(e: *Editor, t: []const u8) !void {
    _ = try e.handleKey(.paste_begin);
    _ = try e.handleKey(.{ .text = t });
    _ = try e.handleKey(.paste_end);
}

test "rows break at the last space that fits, not mid-word" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "the quick brown fox jumps");
    const spans = try e.wrap(a, 12);
    try testing.expectEqual(@as(usize, 3), spans.len);
    try testing.expectEqualStrings("the quick", e.buffer.items[spans[0].start..spans[0].end]);
    try testing.expectEqualStrings("brown fox", e.buffer.items[spans[1].start..spans[1].end]);
    try testing.expectEqualStrings("jumps", e.buffer.items[spans[2].start..spans[2].end]);
}

test "a word longer than the row still breaks, because it must" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "supercalifragilistic");
    const spans = try e.wrap(a, 8);
    try testing.expectEqual(@as(usize, 3), spans.len);
    try testing.expectEqualStrings("supercal", e.buffer.items[spans[0].start..spans[0].end]);
}

test "explicit newlines end a row without a wrap" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "a\n\nb");
    const spans = try e.wrap(a, 20);
    try testing.expectEqual(@as(usize, 3), spans.len);
    try testing.expectEqualStrings("", e.buffer.items[spans[1].start..spans[1].end]);
}

test "a long paste becomes one chip over the buffer, and the buffer is the text" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "look: ");
    const pasted = repeat("line\n", 96);
    try paste(&e, pasted);
    try testing.expectEqual(@as(usize, 1), e.chips.items.len);
    // The text sent is the paste itself, chip or no chip.
    try testing.expectEqualStrings("look: " ++ pasted, e.text());
    const l = try e.layout(a, .{ .width = 40, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    // One row: the typed prefix, then the chip's label in the chip style.
    try testing.expect(std.mem.startsWith(u8, l.rows[0].text, "look: "));
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "[pasted 97 lines, 480 B]") != null);
    try testing.expectEqual(@as(usize, 0), l.cursor_row);
    // The chip is one token wide, so the whole paste occupies one row.
    try testing.expectEqual(@as(usize, 30), l.cursor_col);
}

test "a short paste is ordinary text" {
    var e = editor();
    defer e.deinit();
    try paste(&e, "two\nlines");
    try testing.expectEqual(@as(usize, 0), e.chips.items.len);
    try testing.expectEqualStrings("two\nlines", e.text());
}

test "the cursor steps over a chip, and Backspace at its edge deletes it whole" {
    var e = editor();
    defer e.deinit();
    try paste(&e, repeat("x\n", 8));
    try typeText(&e, "!");
    const end = e.cursor;
    // Left from after the "!" lands after the chip, then before it.
    _ = try e.handleKey(.left);
    try testing.expectEqual(end - 1, e.cursor);
    _ = try e.handleKey(.left);
    try testing.expectEqual(@as(usize, 0), e.cursor);
    // Right steps over it in one move.
    _ = try e.handleKey(.right);
    try testing.expectEqual(@as(usize, 16), e.cursor);
    // Backspace at the chip's end removes the whole paste.
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("!", e.text());
    try testing.expectEqual(@as(usize, 0), e.chips.items.len);
}

test "the cursor steps and deletes a whole grapheme cluster" {
    var e = editor();
    defer e.deinit();
    try typeText(&e, "a");
    try typeText(&e, "👩‍🚀");
    // Left crosses the whole ZWJ sequence in one move; Right returns.
    _ = try e.handleKey(.left);
    try testing.expectEqual(@as(usize, 1), e.cursor);
    _ = try e.handleKey(.right);
    try testing.expectEqual(@as(usize, 12), e.cursor);
    // Backspace removes the cluster, not one code point.
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("a", e.text());

    // A base plus a combining mark is one cluster too.
    try typeText(&e, "e\u{301}");
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("a", e.text());
}

test "a cluster wraps as one unit and is measured in cells" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "ab👩‍🚀cd");
    const spans = try e.wrap(a, 4); // "ab" + the 2-cell emoji fill the row
    try testing.expectEqual(@as(usize, 2), spans.len);
    try testing.expectEqualStrings("ab👩‍🚀", e.buffer.items[spans[0].start..spans[0].end]);
    try testing.expectEqualStrings("cd", e.buffer.items[spans[1].start..spans[1].end]);
}

test "Ctrl-E expands a chip so the text can be edited in place" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try paste(&e, repeat("keep\n", 5));
    e.cursor = 0;
    _ = try e.handleKey(.{ .ctrl = 'e' });
    try testing.expectEqual(@as(usize, 0), e.chips.items.len);
    const l = try e.layout(arena.allocator(), .{ .width = 40, .min_rows = 3, .max_rows = 8, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "keep") != null);
}

test "an edit inside a chip expands it rather than corrupting the range" {
    var e = editor();
    defer e.deinit();
    try paste(&e, repeat("a\n", 8));
    e.cursor = 5; // strictly inside
    try typeText(&e, "Z");
    try testing.expectEqual(@as(usize, 0), e.chips.items.len);
    try testing.expectEqual(@as(usize, 17), e.text().len);
}

test "chips move with edits before them" {
    var e = editor();
    defer e.deinit();
    try paste(&e, repeat("p\n", 6));
    const before = e.chips.items[0];
    e.cursor = 0;
    try typeText(&e, "hi ");
    try testing.expectEqual(before.start + 3, e.chips.items[0].start);
    try testing.expectEqual(before.end + 3, e.chips.items[0].end);
    // Deleting before the chip moves it back; Right would have stepped
    // over the whole chip, so walk left into the typed text instead.
    _ = try e.handleKey(.left);
    _ = try e.handleKey(.backspace);
    try testing.expectEqual(before.start + 2, e.chips.items[0].start);
    try testing.expectEqual(before.end + 2, e.chips.items[0].end);
}

test "a scrolled editor shows how many rows are hidden and keeps the cursor visible" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "r1\nr2\nr3\nr4\nr5\nr6\nr7\nr8");
    const l = try e.layout(a, .{ .width = 20, .min_rows = 3, .max_rows = 4, .theme = .{ .kind = .plain } });
    try testing.expectEqual(@as(usize, 4), l.rows.len);
    // The indicator row carries the dim style, so it is not a bare prefix.
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "… 5 lines above") != null);
    try testing.expect(std.mem.startsWith(u8, l.rows[3].text, "r8"));
    // The cursor is on the last row, which is visible.
    try testing.expectEqual(@as(usize, 3), l.cursor_row);
    try testing.expectEqual(@as(usize, 2), l.cursor_col);

    // Home scrolls back to the top and the indicator goes.
    _ = try e.handleKey(.home);
    const top = try e.layout(a, .{ .width = 20, .min_rows = 3, .max_rows = 4, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.startsWith(u8, top.rows[0].text, "r1"));
    try testing.expectEqual(@as(usize, 0), top.cursor_row);
}

test "the box is padded to its idle height and to the box width" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const l = try e.layout(arena.allocator(), .{ .width = 10, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    try testing.expectEqual(@as(usize, 3), l.rows.len);
    try testing.expectEqualStrings("> ", l.rows[0].prefix);
    try testing.expectEqualStrings("  ", l.rows[1].prefix);
    for (l.rows) |row| {
        try testing.expect(row.editor);
        try testing.expectEqual(@as(usize, 10), view.styledWidth(row.text));
    }
}

test "Up and Down move inside the input and reach the history only at the edges" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try e.remember("older");
    try typeText(&e, "one\ntwo\nthree");
    _ = try e.layout(a, .{ .width = 20, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    // From the last row, Up walks the input.
    _ = try e.handleKey(.up);
    try testing.expectEqual(@as(usize, 7), e.cursor); // end of "two"
    _ = try e.handleKey(.up);
    try testing.expectEqual(@as(usize, 3), e.cursor); // end of "one"
    // Another Up is on the first row: the history takes over.
    _ = try e.handleKey(.up);
    try testing.expectEqualStrings("older", e.text());
    // Down past the newest restores the draft.
    _ = try e.handleKey(.down);
    try testing.expectEqualStrings("one\ntwo\nthree", e.text());
}

test "a recall and back restores the draft's chips and attachments" {
    var e = editor();
    defer e.deinit();
    try e.remember("older");
    try e.attachImage("/tmp/a.png");
    _ = try e.handleKey(.paste_begin);
    _ = try e.handleKey(.{ .text = "1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n11\n12" });
    _ = try e.handleKey(.paste_end);
    const chips = e.chips.items.len;
    const typed = try testing.allocator.dupe(u8, e.text());
    defer testing.allocator.free(typed);
    try testing.expect(chips >= 2);
    _ = try e.handleKey(.up);
    try testing.expectEqualStrings("older", e.text());
    try testing.expectEqual(@as(usize, 0), e.attachments.items.len);
    _ = try e.handleKey(.down);
    try testing.expectEqualStrings(typed, e.text());
    try testing.expectEqual(chips, e.chips.items.len);
    try testing.expectEqual(@as(usize, 1), e.attachments.items.len);
    try testing.expectEqualStrings("/tmp/a.png", e.attachments.items[0].path);
}

test "history keeps its bound and does not repeat the newest entry" {
    var e = editor();
    defer e.deinit();
    try e.remember("a");
    try e.remember("a");
    try testing.expectEqual(@as(usize, 1), e.history.items.len);
    var i: usize = 0;
    var buffer: [8]u8 = undefined;
    while (i < max_history + 10) : (i += 1) {
        try e.remember(try std.fmt.bufPrint(&buffer, "p{d}", .{i}));
    }
    try testing.expectEqual(max_history, e.history.items.len);
    try testing.expectEqualStrings("p209", e.history.items[max_history - 1]);
}

test "input past the limit is refused whole" {
    var e = editor();
    defer e.deinit();
    const big = try testing.allocator.alloc(u8, max_input - 4);
    defer testing.allocator.free(big);
    @memset(big, 'x');
    try e.insert(big);
    try testing.expectEqual(max_input - 4, e.text().len);
    try e.insert("12345"); // would exceed: nothing is inserted
    try testing.expectEqual(max_input - 4, e.text().len);
    try e.insert("1234");
    try testing.expectEqual(max_input, e.text().len);
}

test "a paste past the limit holds no more than the limit and is refused at its end" {
    var e = editor();
    defer e.deinit();
    const chunk: [4096]u8 = @splat('x');
    _ = try e.handleKey(.paste_begin);
    for (0..(max_input / chunk.len) * 4) |_| _ = try e.handleKey(.{ .text = &chunk });
    try testing.expect(e.pending.items.len <= max_input);
    _ = try e.handleKey(.paste_end);
    try testing.expectEqual(@as(usize, 0), e.text().len);
    try testing.expect(e.takeRefusedPaste());
    try testing.expect(!e.takeRefusedPaste());
    // The next paste starts clean.
    _ = try e.handleKey(.paste_begin);
    _ = try e.handleKey(.{ .text = "ok" });
    _ = try e.handleKey(.paste_end);
    try testing.expectEqualStrings("ok", e.text());
}

test "an abandoned paste leaves nothing, and keys are keys again" {
    var e = editor();
    defer e.deinit();
    _ = try e.handleKey(.paste_begin);
    _ = try e.handleKey(.{ .text = "half a paste" });
    e.abandonPaste();
    try testing.expect(!e.pasting);
    _ = try e.handleKey(.{ .text = "typed" });
    try testing.expectEqualStrings("typed", e.text());
}

test "the word before the cursor is what a completion replaces" {
    var e = editor();
    defer e.deinit();
    try typeText(&e, "/ct");
    try testing.expectEqualStrings("/ct", e.wordBefore());
    try testing.expect(e.atFirstWord());
    try e.replaceWord("/ctx ");
    try testing.expectEqualStrings("/ctx ", e.text());
    // After a space the word is empty again, and no longer the first.
    try testing.expectEqualStrings("", e.wordBefore());
    try testing.expect(!e.atFirstWord());
    try typeText(&e, "look at @src/ma");
    try testing.expectEqualStrings("@src/ma", e.wordBefore());
    try e.replaceWord("@src/main.zig");
    try testing.expectEqualStrings("/ctx look at @src/main.zig", e.text());
    // A name with spaces: escaped, or in a quote still open.
    e.clear();
    try typeText(&e, "see @my\\ sh");
    try testing.expectEqualStrings("@my\\ sh", e.wordBefore());
    try e.replaceWord("@\"my shots/");
    try typeText(&e, "a b");
    try testing.expectEqualStrings("@\"my shots/a b", e.wordBefore());
    try e.replaceWord("@\"my shots/a b.md\"");
    try testing.expectEqualStrings("see @\"my shots/a b.md\"", e.text());
    try testing.expect(!try e.dropBefore("@other.md"));
    try testing.expect(try e.dropBefore("@\"my shots/a b.md\""));
    try testing.expectEqualStrings("see ", e.text());
    try e.replaceWord("@\"my shots/a b.md\"");
    // Closed, the quote holds nothing typed after it.
    try typeText(&e, " and");
    try testing.expectEqualStrings("and", e.wordBefore());
    // Inside or at the end of a paste chip there is nothing to complete.
    var pasted = editor();
    defer pasted.deinit();
    try paste(&pasted, repeat("x\n", 8));
    try testing.expectEqualStrings("", pasted.wordBefore());
}

test "keys the editor does not own are reported back to the caller" {
    var e = editor();
    defer e.deinit();
    try testing.expectEqual(Action.ignored, try e.handleKey(.{ .ctrl = 't' }));
    try testing.expectEqual(Action.ignored, try e.handleKey(.tab));
    try testing.expectEqual(Action.submit, try e.handleKey(.enter));
    try testing.expectEqual(Action.none, try e.handleKey(.{ .ctrl = 'j' }));
    try testing.expectEqualStrings("\n", e.text());
}

test "a pasted Enter is text, and a pasted control key is not a command" {
    var e = editor();
    defer e.deinit();
    _ = try e.handleKey(.paste_begin);
    _ = try e.handleKey(.{ .text = "a" });
    _ = try e.handleKey(.enter);
    _ = try e.handleKey(.{ .ctrl = 'c' });
    _ = try e.handleKey(.tab);
    _ = try e.handleKey(.{ .text = "b" });
    _ = try e.handleKey(.paste_end);
    try testing.expectEqualStrings("a\n    b", e.text());
}

test "control bytes in the buffer never reach the row" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try typeText(&e, "a\x07b");
    const l = try e.layout(arena.allocator(), .{ .width = 20, .min_rows = 1, .max_rows = 4, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOfScalar(u8, l.rows[0].text, 0x07) == null);
}

test "a 5 KB bracketed paste arrives in read-sized chunks and lays out as one chip" {
    // The shape the terminal actually delivers: CSI 200~, the bytes split
    // across 4 KiB reads, CSI 201~ — decoded by `keys.next` exactly as the
    // agent's poll loop does it, so a regression in either half shows here.
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var stream: std.ArrayList(u8) = .empty;
    defer stream.deinit(testing.allocator);
    try stream.appendSlice(testing.allocator, "\x1b[200~");
    for (0..80) |_| try stream.appendSlice(testing.allocator, "The quick brown fox jumps over the lazy dog near the riverbank. ");
    try stream.appendSlice(testing.allocator, "\x1b[201~");

    var offset: usize = 0;
    while (offset < stream.items.len) {
        const chunk = stream.items[offset..@min(offset + 4096, stream.items.len)];
        var i: usize = 0;
        while (i < chunk.len) {
            const decoded = keys.next(chunk[i..]) orelse break;
            i += decoded.consumed;
            _ = try e.handleKey(decoded.key);
        }
        // A split sequence would stall the loop; the chunk size is chosen so
        // this stays a whole-chunk decode, as the agent's `pending` handles
        // the general case.
        try testing.expectEqual(chunk.len, i);
        offset += chunk.len;
    }
    try testing.expectEqual(@as(usize, 1), e.chips.items.len);
    try testing.expectEqual(@as(usize, 5120), e.text().len);
    const l = try e.layout(a, .{ .width = 97, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .truecolor } });
    try testing.expectEqual(@as(usize, 3), l.rows.len);
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "[pasted 1 lines, 5.0 KB]") != null);
    // The whole paste is one token, so the cursor sits just past the chip.
    try testing.expectEqual(@as(usize, 0), l.cursor_row);
    try testing.expectEqual(@as(usize, 24), l.cursor_col);
}

/// A row's text without its escapes: these goldens pin the cells, the
/// styles are pinned in theme.zig.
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

test "the frame wraps the box: edges around every row, the spinner in the top edge while busy" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "hello\nworld");
    const plain: theme.Theme = .{ .kind = .plain };
    const l = try e.layout(a, .{ .width = 30 - frame_cells, .min_rows = 3, .max_rows = 6, .theme = plain });
    const idle = try frame(a, l, .{ .width = 30, .theme = plain });
    try testing.expectEqual(@as(usize, 5), idle.len);
    for (idle) |row| {
        try testing.expect(row.raw);
        try testing.expectEqual(@as(usize, 30), view.styledWidth(row.text));
    }
    try testing.expectEqualStrings("╭" ++ repeat("─", 28) ++ "╮", try stripped(a, idle[0].text));
    try testing.expectEqualStrings("│ > hello" ++ repeat(" ", 19) ++ " │", try stripped(a, idle[1].text));
    try testing.expectEqualStrings("│   world" ++ repeat(" ", 19) ++ " │", try stripped(a, idle[2].text));
    try testing.expectEqualStrings("│  " ++ repeat(" ", 25) ++ " │", try stripped(a, idle[3].text));
    try testing.expectEqualStrings("╰" ++ repeat("─", 28) ++ "╯", try stripped(a, idle[4].text));
    // The cursor sits after "world": row 1 of the layout, column 5.
    try testing.expectEqual(@as(usize, 1), l.cursor_row);
    try testing.expectEqual(@as(usize, 5), l.cursor_col);

    const busy = try frame(a, l, .{ .width = 30, .theme = plain, .spinner = "⠋", .style = .frame_high });
    try testing.expectEqualStrings("╭─⠋" ++ repeat("─", 26) ++ "╮", try stripped(a, busy[0].text));
    try testing.expectEqual(@as(usize, 30), view.styledWidth(busy[0].text));

    const ascii = try frame(a, l, .{ .width = 30, .theme = .{ .kind = .plain, .glyph_set = .ascii }, .spinner = "|" });
    try testing.expectEqualStrings("+-|" ++ repeat("-", 26) ++ "+", try stripped(a, ascii[0].text));
    try testing.expectEqualStrings("| > hello" ++ repeat(" ", 19) ++ " |", try stripped(a, ascii[1].text));

    // A coloured theme paints the frame; the width holds.
    const styled = try frame(a, l, .{ .width = 30, .theme = .{ .kind = .truecolor }, .style = .frame_low });
    try testing.expect(std.mem.indexOf(u8, styled[1].text, "\x1b[") != null);
    try testing.expectEqual(@as(usize, 30), view.styledWidth(styled[1].text));
}

test "an empty box shows its placeholder dimmed, cut to the text area" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const plain: theme.Theme = .{ .kind = .plain };
    const l = try e.layout(a, .{ .width = 30 - frame_cells, .min_rows = 2, .max_rows = 6, .theme = plain });
    const rows = try frame(a, l, .{ .width = 30, .theme = plain, .placeholder = "Ask anything · /help for keys" });
    for (rows) |row| try testing.expectEqual(@as(usize, 30), view.styledWidth(row.text));
    try testing.expectEqualStrings("│ > Ask anything · /help for │", try stripped(a, rows[1].text));
    try testing.expect(std.mem.indexOf(u8, rows[1].text, plain.paint(.dim)) != null);
    try testing.expectEqualStrings("│  " ++ repeat(" ", 25) ++ " │", try stripped(a, rows[2].text));
}

test "a scrolled box keeps its indicator row inside the frame" {
    var e = editor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try typeText(&e, "1\n2\n3\n4\n5\n6");
    const plain: theme.Theme = .{ .kind = .plain };
    const l = try e.layout(a, .{ .width = 24, .min_rows = 3, .max_rows = 3, .theme = plain });
    const boxed = try frame(a, l, .{ .width = 30, .theme = plain });
    try testing.expectEqual(@as(usize, 5), boxed.len);
    try testing.expect(std.mem.startsWith(u8, try stripped(a, boxed[1].text), "│   … 4 lines above"));
    try testing.expectEqualStrings("│   6" ++ repeat(" ", 23) ++ " │", try stripped(a, boxed[3].text));
}

// ----- attachments -----

/// A probe for the tests: `.png` paths are images, audio extensions clips
/// (but `refused.wav`, as a model that does not hear refuses it), `.md` paths
/// text files with a fixed content, anything else is not a file.
fn testProbe(_: *anyopaque, alloc: Allocator, path: []const u8) ?Dropped {
    if (looksLikeImage(path)) return .image;
    if (looksLikeAudio(path)) return if (std.mem.endsWith(u8, path, "refused.wav")) null else .audio;
    if (std.mem.endsWith(u8, path, ".md")) return .{ .text = alloc.dupe(u8, "# Title\n\nbody\n") catch return null };
    return null;
}

fn probedEditor() Editor {
    var e = editor();
    var dummy: u8 = 0;
    e.probe = .{ .context = @ptrCast(&dummy), .call = testProbe };
    return e;
}

test "a dropped image path becomes an [image #N] chip whose marker is the text" {
    var e = probedEditor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try typeText(&e, "what is this? ");
    try paste(&e, "/tmp/shot\\ one.png ");
    try paste(&e, "file:///tmp/two.PNG");
    try testing.expectEqualStrings("what is this? [image #1][image #2]", e.text());
    try testing.expectEqual(@as(usize, 2), e.attachmentList().len);
    try testing.expectEqualStrings("/tmp/shot one.png", e.attachmentList()[0].path);
    try testing.expectEqualStrings("/tmp/two.PNG", e.attachmentList()[1].path);
    const l = try e.layout(arena.allocator(), .{ .width = 60, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "[image #1]") != null);
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "[image #2]") != null);
    // A path the probe does not know stays a paste, as typed.
    try paste(&e, "/tmp/notes.pdf");
    try testing.expectEqualStrings("what is this? [image #1][image #2]/tmp/notes.pdf", e.text());
    try testing.expectEqual(@as(usize, 2), e.attachmentList().len);
}

test "an image chip shows its note inside the marker, and the text stays the marker" {
    var e = probedEditor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try paste(&e, "/a.png");
    try typeText(&e, " why?");
    e.setNote(0, "encoding…");
    const options: Options = .{ .width = 60, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } };
    var l = try e.layout(arena.allocator(), options);
    try testing.expect(std.mem.indexOf(u8, try stripped(arena.allocator(), l.rows[0].text), "[image #1 · encoding…] why?") != null);
    e.setNote(0, "676 tokens");
    l = try e.layout(arena.allocator(), options);
    try testing.expect(std.mem.indexOf(u8, try stripped(arena.allocator(), l.rows[0].text), "[image #1 · 676 tokens] why?") != null);
    try testing.expectEqualStrings("[image #1] why?", e.text());
    // A note past the bound is cut on a code point boundary.
    e.setNote(0, repeat("é", 20));
    try testing.expectEqual(@as(usize, 32), e.attachmentList()[0].note().len);
}

test "deleting an image chip drops its file and renumbers the markers after it" {
    var e = probedEditor();
    defer e.deinit();
    try paste(&e, "/a.png");
    try paste(&e, "/b.png");
    try paste(&e, "/c.png");
    try testing.expectEqualStrings("[image #1][image #2][image #3]", e.text());
    // Backspace at the end of the first chip.
    e.cursor = 10;
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("[image #1][image #2]", e.text());
    try testing.expectEqual(@as(usize, 2), e.attachmentList().len);
    try testing.expectEqualStrings("/b.png", e.attachmentList()[0].path);
    try testing.expectEqual(@as(usize, 0), e.chips.items[0].attachment);
    try testing.expectEqual(@as(usize, 1), e.chips.items[1].attachment);
    // Clearing the prompt forgets the files too.
    e.clear();
    try testing.expectEqual(@as(usize, 0), e.attachmentList().len);
}

test "a dropped text file becomes a file chip over its fenced content" {
    var e = probedEditor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try typeText(&e, "summarize ");
    try paste(&e, "/docs/README.md");
    try testing.expectEqualStrings("summarize ```/docs/README.md\n# Title\n\nbody\n```", e.text());
    try testing.expectEqual(@as(usize, 1), e.attachmentList().len);
    try testing.expect(e.attachmentList()[0].kind == .file);
    const l = try e.layout(arena.allocator(), .{ .width = 60, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, l.rows[0].text, "[file README.md, 3 lines]") != null);
    // Ctrl-E leaves the content as editable text and forgets the file.
    _ = try e.handleKey(.{ .ctrl = 'e' });
    try testing.expectEqual(@as(usize, 0), e.chips.items.len);
    try testing.expectEqual(@as(usize, 0), e.attachmentList().len);
}

test "Ctrl-E on an image chip leaves its path as text" {
    var e = probedEditor();
    defer e.deinit();
    try paste(&e, "/tmp/a.png");
    _ = try e.handleKey(.{ .ctrl = 'e' });
    try testing.expectEqualStrings("/tmp/a.png", e.text());
    try testing.expectEqual(@as(usize, 0), e.attachmentList().len);
}

test "typed image paths are attached at submit, and the ninth image is refused" {
    var e = probedEditor();
    defer e.deinit();
    try typeText(&e, "compare /tmp/a.png and /tmp/b.png please");
    try testing.expectEqual(@as(usize, 2), try e.attachTypedMedia());
    try testing.expectEqualStrings("compare [image #1] and [image #2] please", e.text());
    try testing.expectEqualStrings("/tmp/a.png", e.attachmentList()[0].path);
    try testing.expectEqualStrings("/tmp/b.png", e.attachmentList()[1].path);
    // An `@path`, as completion offers it, attaches the workspace file.
    try typeText(&e, " and @shots/c.png");
    try testing.expectEqual(@as(usize, 1), try e.attachTypedMedia());
    try testing.expectEqualStrings("shots/c.png", e.attachmentList()[2].path);
    var n: usize = 3;
    while (n < max_images) : (n += 1) try e.attachImage("/tmp/more.png");
    try testing.expectError(error.TooManyImages, e.attachImage("/tmp/nine.png"));
    // A drop past the bound is refused silently: the prompt is unchanged.
    const before = try testing.allocator.dupe(u8, e.text());
    defer testing.allocator.free(before);
    try paste(&e, "/tmp/nine.png");
    try testing.expectEqualStrings(before, e.text());
}

test "typed paths with spaces attach whole, escaped or quoted, and quoted prose does not" {
    var e = probedEditor();
    defer e.deinit();
    try typeText(&e, "a /tmp/Shot\\ 1.png b '/tmp/Shot 2.png' c @\"Shot 3.png\" d @Shot\\ 4.png e");
    try testing.expectEqual(@as(usize, 4), try e.attachTypedMedia());
    try testing.expectEqualStrings("a [image #1] b [image #2] c [image #3] d [image #4] e", e.text());
    for ([_][]const u8{ "/tmp/Shot 1.png", "/tmp/Shot 2.png", "Shot 3.png", "Shot 4.png" }, e.attachmentList()) |want, att|
        try testing.expectEqualStrings(want, att.path);
    // Words inside quoted prose are still words; an unclosed quote is one too.
    e.clear();
    try typeText(&e, "\"look at /tmp/a.png please\" @\"open.png");
    try testing.expectEqual(@as(usize, 2), try e.attachTypedMedia());
    try testing.expectEqualStrings("\"look at [image #1] please\" [image #2]", e.text());
    try testing.expectEqualStrings("open.png", e.attachmentList()[1].path);
}

test "an @word names its path back, whatever the name holds" {
    const alloc = testing.allocator;
    const Case = struct { path: []const u8, word: []const u8 };
    for ([_]Case{
        .{ .path = "src/main.zig", .word = "@src/main.zig" },
        .{ .path = "Shot 1.png", .word = "@\"Shot 1.png\"" },
        .{ .path = "my shots/", .word = "@\"my shots/" },
        .{ .path = "a \"b\".png", .word = "@a\\ \\\"b\\\".png" },
        .{ .path = "it's.md", .word = "@\"it's.md\"" },
        .{ .path = "", .word = "@" },
    }) |case| {
        const word = try atWord(alloc, case.path);
        defer alloc.free(word);
        try testing.expectEqualStrings(case.word, word);
        const path = try atPath(alloc, word);
        defer alloc.free(path);
        try testing.expectEqualStrings(case.path, path);
    }
}

test "a dropped clip is an [audio #N] chip, numbered apart from the images" {
    var e = probedEditor();
    defer e.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    try paste(&e, "/a.png");
    try paste(&e, "'/Users/me/Voice Memos/memo.m4a'");
    try paste(&e, "/b.png");
    try paste(&e, "/c.WAV");
    try testing.expectEqualStrings("[image #1][audio #1][image #2][audio #2]", e.text());
    try testing.expectEqual(@as(usize, 2), e.clipCount());
    try testing.expect(e.attachmentList()[1].kind == .audio);
    try testing.expectEqualStrings("/Users/me/Voice Memos/memo.m4a", e.attachmentList()[1].path);
    // The note sits inside the marker, as an image's does.
    e.setNote(1, "12.4 s → 310 tokens");
    const l = try e.layout(arena.allocator(), .{ .width = 80, .min_rows = 3, .max_rows = 6, .theme = .{ .kind = .plain } });
    try testing.expect(std.mem.indexOf(u8, try stripped(arena.allocator(), l.rows[0].text), "[audio #1 · 12.4 s → 310 tokens]") != null);
    // Deleting the first image renumbers the images only.
    e.cursor = 10;
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("[audio #1][image #1][audio #2]", e.text());
    // Deleting the first clip renumbers the clips only.
    e.cursor = 10;
    _ = try e.handleKey(.backspace);
    try testing.expectEqualStrings("[image #1][audio #1]", e.text());
    try testing.expectEqualStrings("/c.WAV", e.attachmentList()[1].path);
    // Ctrl-E turns a clip back into its path.
    e.cursor = e.text().len;
    _ = try e.handleKey(.{ .ctrl = 'e' });
    try testing.expectEqualStrings("[image #1]/c.WAV", e.text());
    try testing.expectEqual(@as(usize, 0), e.clipCount());
}

test "a refused clip stays the paste, typed clips attach at submit, and the ninth is refused" {
    var e = probedEditor();
    defer e.deinit();
    try paste(&e, "/tmp/refused.wav");
    try testing.expectEqualStrings("/tmp/refused.wav", e.text());
    try testing.expectEqual(@as(usize, 0), e.attachmentList().len);
    e.clear();
    try typeText(&e, "what does /tmp/a.flac say? and @memos/b.mp3 and /tmp/refused.wav");
    try testing.expectEqual(@as(usize, 2), try e.attachTypedMedia());
    try testing.expectEqualStrings("what does [audio #1] say? and [audio #2] and /tmp/refused.wav", e.text());
    try testing.expectEqualStrings("memos/b.mp3", e.attachmentList()[1].path);
    var n: usize = 2;
    while (n < max_clips) : (n += 1) try e.attachAudio("/tmp/more.aiff");
    try testing.expectError(error.TooManyClips, e.attachAudio("/tmp/nine.aiff"));
    const before = try testing.allocator.dupe(u8, e.text());
    defer testing.allocator.free(before);
    try paste(&e, "/tmp/nine.aiff");
    try testing.expectEqualStrings(before, e.text());
    // A ninth clip leaves room for an image.
    try paste(&e, "/tmp/still.png");
    try testing.expectEqual(@as(usize, 1), e.imageCount());
}

test "a dropped path is one line, unescaped, with file:// and quotes removed" {
    const alloc = testing.allocator;
    const Case = struct { in: []const u8, want: ?[]const u8 };
    for ([_]Case{
        .{ .in = "/tmp/a b.png\n", .want = null },
        .{ .in = "  file:///Users/me/Shot\\ 1.png  ", .want = "/Users/me/Shot 1.png" },
        .{ .in = "'/tmp/x y.png'", .want = "/tmp/x y.png" },
        .{ .in = "./rel.png", .want = "./rel.png" },
        .{ .in = "two\nlines", .want = null },
        .{ .in = "hello there", .want = null },
        .{ .in = "", .want = null },
    }) |case| {
        const got = try droppedPath(alloc, case.in);
        defer if (got) |g| alloc.free(g);
        if (case.want) |want| try testing.expectEqualStrings(want, got.?) else try testing.expect(got == null);
    }
    try testing.expect(looksLikeImage("a/b.JPG"));
    try testing.expect(!looksLikeImage("a/b.txt"));
    for ([_][]const u8{ "a.wav", "b.M4A", "c.mp3", "d.flac", "e.aiff", "f.aif" }) |name| try testing.expect(looksLikeAudio(name));
    for ([_][]const u8{ "a.ogg", "b.mp4", "wav", "c.wav.txt" }) |name| try testing.expect(!looksLikeAudio(name));
}
