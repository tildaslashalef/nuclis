//! Incremental profile decoding, before token boundaries are lost.
//!
//! Every chat profile decodes through this one state machine, configured by
//! its actual control tokens. A marker spelled with ordinary tokens is
//! ordinary text. Only the channel header's non-special suffix needs a small
//! hold-back; reasoning and answer content stream without marker-sized delays.
//! UTF-8 repair is local to each channel, so a partial scalar cannot cross a
//! control token. Scratch storage is reused per piece, never per completion.
//!
//! A profile whose template defines tool calling supplies `Markers.tool`: the
//! two control tokens that bracket a call and a parser for the body between
//! them. The decoder recognises those tokens by id (the only structural signal
//! a byte-stream consumer cannot see), collects the body as ordinary pieces,
//! and emits one `tool_call` event when the closing token arrives, with
//! `tool_progress` events while the body grows. A call still open when the
//! completion stops is parsed as if closed at EOS; otherwise (or when it does
//! not parse) it is dropped with a `tool_cut` event: a partial call is
//! neither an action nor answer text. A body that closes but does not parse
//! is released as text, exactly as the model wrote it, or dropped the same
//! way where the profile says so (`Tool.unparsed`).
//!
//! The second grammar (`Markers.channel`, Muse Glimmer) is a sequence of
//! messages `HEADER<|message|>BODY` ended by `<|eom|>` or the next
//! `<|start|>`: the header is ordinary text (`assistant to=self`) that
//! routes the body to thinking, the answer, or a tool parser, and a tool
//! body is complete at the end of the turn (`<|eot|>` is a stop token), not
//! at a closing bracket, so `end` completes it on EOS and cuts it on any
//! other stop. Inkling 2 shares it with content-type tokens in place of
//! `<|message|>`: `<|content_thinking|>` and `<|content_invoke_tool_json|>`
//! route the body themselves, whatever the header (the tool's name) says.
const std = @import("std");
const alloc_check = @import("../../alloc_check.zig");
const Utf8 = @import("../tokenizer/stream.zig").Stream;
const events = @import("../../events.zig");
const ToolCall = events.ToolCall;
const Token = @import("../tokenizer/vocabulary.zig").Token;
const ToolDefinition = @import("root.zig").ToolDefinition;

/// A template's native call grammar: the bracket tokens and the body parser.
/// `parse` returns an owned call (the slices live until the caller frees
/// them), or null for a body that is not one complete, well-formed call.
pub const ParseTool = *const fn (alloc: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!?ToolCall;
/// Schema-aware variant of `ParseTool` receiving the offered tool definitions.
pub const ParseToolWithTools = *const fn (alloc: std.mem.Allocator, body: []const u8, tools: []const ToolDefinition) std.mem.Allocator.Error!?ToolCall;
/// Why a body that `ParseTool` refused is not a call, and the name it gave,
/// for the report the consumer turns into a result. `name` borrows `body`.
pub const Diagnosis = struct { reason: events.CutReason, at: usize, name: []const u8 = "" };
pub const Diagnose = *const fn (alloc: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!Diagnosis;
pub const Tool = struct {
    open: u32,
    close: u32,
    parse: ParseTool,
    /// Optional schema-aware parser; when set, called with `tools` instead of `parse`.
    parse_with_tools: ?ParseToolWithTools = null,
    /// Offered tool definitions borrowed for the decoder's lifetime.
    tools: []const ToolDefinition = &.{},
    /// Explains a refused body; without it a cut says only `malformed`.
    diagnose: ?Diagnose = null,
    /// The profile's one-line reminder of its call syntax, sent with a cut.
    cut_hint: []const u8 = "",
    /// A closed body that does not parse: released as the model wrote it, or
    /// dropped with `tool_cut` where the brackets are control tokens a reader
    /// must never be shown.
    unparsed: Unparsed = .text,

    pub const Unparsed = enum { text, cut };

    fn parseBody(self: Tool, alloc: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!?ToolCall {
        if (self.parse_with_tools) |p| return p(alloc, body, self.tools);
        return self.parse(alloc, body);
    }
};

/// The message-header grammar: `start` opens a header, `message` ends it
/// and starts the body, `eom` ends a message. `parse` reads a tool body.
/// `thinking` and `tool`, where a template has them, also end a header and
/// route the body to reasoning or to `parse` without reading the header.
pub const Channel = struct {
    start: u32,
    message: u32,
    eom: u32,
    parse: ?ParseTool = null,
    /// Explains a refused or truncated body; without it a cut falls back to
    /// the channel header name and `malformed`.
    diagnose: ?Diagnose = null,
    /// The profile's one-line reminder of its call syntax, sent with a cut.
    cut_hint: []const u8 = "",
    thinking: ?u32 = null,
    tool: ?u32 = null,
};
/// A header longer than this is not one: its bytes are released as answer
/// text (a model writing prose where a header belongs hides nothing).
pub const header_limit = 256;
/// Tokens past its budget a reasoning may still write so a cut lands after
/// text rather than inside trailing whitespace the render would trim.
pub const cut_grace = 32;
/// Tokens past its budget a reasoning may still write while looking for a
/// sentence or line boundary so a cut does not land mid-thought. Scaled to
/// zero for tiny budgets (< 32) so tight budgets stay exact.
pub const boundary_grace = 64;

/// The whitespace the profiles' renders trim from reasoning.
fn isSpace(byte: u8) bool {
    return switch (byte) {
        ' ', '\t', '\r', '\n', 0x0b, 0x0c => true,
        else => false,
    };
}
/// A call body is reported each time it grows past a multiple of this: often
/// enough that a consumer can show the call being written as it streams.
pub const progress_step = 64;

pub const Markers = struct {
    open: u32,
    close: u32,
    /// Gemma's channel token is followed by ordinary `thought\n` text.
    open_suffix: []const u8 = "",
    /// Present only when the template defines a native call grammar.
    tool: ?Tool = null,
    /// Present for the message-header grammar, which replaces the bracket
    /// grammar above (`open`/`close`/`tool` are then unused).
    channel: ?Channel = null,
    /// The bracket grammar's history renders reasoning trimmed, then this
    /// newline token, then `close`, then `close_trail`: a cut that writes the
    /// same leaves the next step's render continuing the session instead of
    /// rewriting it (`cutToken`). Null: a cut forces `close` alone.
    close_lead: ?u32 = null,
    close_trail: ?u32 = null,
    /// The artifact's tokens: one that is neither `normal` nor `byte` is
    /// structure, never text, wherever the model writes it. The markers above
    /// keep their place in the grammar. Borrowed.
    tokens: []const Token = &.{},

    pub fn isHidden(self: *const Markers, token: u32) bool {
        if (token >= self.tokens.len) return false;
        return switch (self.tokens[token].kind) {
            .normal, .byte => false,
            else => true,
        };
    }
};

/// Whether a completion of `prompt` starts inside the reasoning channel: the
/// prompt's last reasoning control is the opening one. Qwen's thinking prompt
/// ends inside `<think>`; Gemma's opens its channel only after tool results
/// and otherwise leaves it to the model, which may answer without one.
pub fn opensInReasoning(markers: Markers, prompt: []const u32) bool {
    var i = prompt.len;
    while (i > 0) {
        i -= 1;
        if (prompt[i] == markers.close) return false;
        if (prompt[i] == markers.open) return true;
    }
    return false;
}

pub const Decoder = struct {
    alloc: std.mem.Allocator,
    markers: Markers,
    thinking: bool,
    initial: bool = true,
    header: bool = false,
    matched: usize = 0,
    trim_answer: bool = false,
    utf8: Utf8 = .{},
    scratch: std.Io.Writer.Allocating,
    /// True between the opening and closing call-control tokens.
    in_tool: bool = false,
    /// The body of the call being collected, ordinary pieces only.
    tool_buf: std.ArrayList(u8) = .empty,
    /// The decoded text of the bracket tokens, copied (a piece is the
    /// caller's per-token buffer), kept so a malformed or truncated call can
    /// be released exactly as the model wrote it.
    tool_open_text: std.ArrayList(u8) = .empty,
    tool_close_text: std.ArrayList(u8) = .empty,
    /// Channel grammar: true while a header is being collected (from the
    /// start of the completion, since the prompt ends inside one).
    in_header: bool = false,
    header_buf: std.ArrayList(u8) = .empty,
    /// Tool name read from the channel header when entering `in_tool`, kept
    /// so a cut call still names its tool after `header_buf` is cleared.
    channel_tool_name: std.ArrayList(u8) = .empty,
    /// The last bytes of the reasoning written since it last opened, and
    /// how many there were (at most two): where a cut can close it so the
    /// text matches the trimmed render (`cutToken`).
    reasoning_tail: [2]u8 = .{ 0, 0 },
    reasoning_seen: u2 = 0,

    pub fn init(alloc: std.mem.Allocator, markers: Markers, thinking: bool) Decoder {
        const channel = markers.channel != null;
        // Under the channel grammar the first header decides the channel.
        return .{ .alloc = alloc, .markers = markers, .thinking = thinking and !channel, .in_header = channel, .scratch = .init(alloc) };
    }

    pub fn deinit(self: *Decoder) void {
        self.scratch.deinit();
        self.tool_buf.deinit(self.alloc);
        self.tool_open_text.deinit(self.alloc);
        self.tool_close_text.deinit(self.alloc);
        self.header_buf.deinit(self.alloc);
        self.channel_tool_name.deinit(self.alloc);
        self.* = undefined;
    }

    /// The completion boundary is shared by the real loop and fake token
    /// sources. Flush text before the single terminal event; finish itself is
    /// also used at channel boundaries and therefore never emits a stop.
    /// Under the channel grammar a tool body open at EOS is a complete call.
    pub fn end(self: *Decoder, outcome: @import("../../engine/root.zig").Outcome, sink: anytype) !void {
        if (self.in_tool) try self.endTool(outcome.stop == .eos, sink);
        try self.finish(sink);
        try sink.send(.{ .stop = outcome });
    }

    /// The token that ends the reasoning once `reasoning` tokens have spent
    /// `budget`, or null: never inside a call or a header being written, and
    /// again after every reopen, so a model that resumes thinking past its
    /// budget writes an empty block instead of unbounded thought.
    ///
    /// For budgets of at least 32 tokens, a non-empty block waits up to
    /// `min(boundary_grace, budget / 4)` tokens past `budget` for a sentence
    /// or line boundary (relaxing to clause endings in the second half) before
    /// cutting mid-thought.
    ///
    /// With `close_lead`, the cut writes what the history renders: text
    /// then the lead newline then the close. A reasoning that ends in one
    /// newline after text closes at once; one that ends in other whitespace,
    /// which the render trims, waits up to `cut_grace` tokens for text.
    pub fn cutToken(self: *const Decoder, reasoning: usize, budget: usize) ?u32 {
        if (!self.thinking or self.in_tool or self.in_header or self.header or reasoning < budget) return null;
        const grace = if (budget < 32) 0 else @min(boundary_grace, budget / 4);
        if (self.reasoning_seen > 0 and reasoning < budget + grace) {
            if (!self.atReasoningBoundary(reasoning >= budget + grace / 2)) return null;
        }
        if (self.markers.channel) |channel| return channel.eom;
        const lead = self.markers.close_lead orelse return self.markers.close;
        if (self.reasoning_seen == 0) return lead;
        const last = self.reasoning_tail[1];
        if (!isSpace(last)) return lead;
        if (last == '\n' and (self.reasoning_seen == 1 or !isSpace(self.reasoning_tail[0]))) return self.markers.close;
        if (reasoning < budget + grace + cut_grace) return null;
        return self.markers.close;
    }

    /// Whether the reasoning tail is at a clean break: sentence punctuation
    /// or a newline after text (and in the second half of the grace window,
    /// clause punctuation as well).
    fn atReasoningBoundary(self: *const Decoder, relaxed: bool) bool {
        const last = self.reasoning_tail[1];
        const prev = self.reasoning_tail[0];
        if (last == '.' or last == '?' or last == '!') return true;
        if (last == '\n') {
            if (self.markers.close_lead == null) return true;
            return self.reasoning_seen == 1 or !isSpace(prev);
        }
        if (relaxed) {
            if (last == ';' or last == ':' or last == ')' or last == ']' or last == '}') return true;
        }
        return false;
    }

    fn noteReasoning(self: *Decoder, bytes: []const u8) void {
        for (bytes) |byte| {
            self.reasoning_tail = .{ self.reasoning_tail[1], byte };
            if (self.reasoning_seen < 2) self.reasoning_seen += 1;
        }
    }

    /// A call still open when the completion stopped. At EOS a channel body
    /// is closed by grammar (a call, or text when it does not parse), and a
    /// bracket call missing only its closing token is still one call when it
    /// parses; anything else is dropped and reported.
    fn endTool(self: *Decoder, eos: bool, sink: anytype) !void {
        self.in_tool = false;
        if (eos and self.markers.channel != null) return self.finishChannelTool(sink);
        defer {
            self.tool_buf.clearRetainingCapacity();
            self.channel_tool_name.clearRetainingCapacity();
        }
        if (eos) {
            if (try self.markers.tool.?.parseBody(self.alloc, self.tool_buf.items)) |call| { // checked: `in_tool` is set without a channel only under `markers.tool`
                defer {
                    self.alloc.free(call.name);
                    self.alloc.free(call.arguments);
                }
                try sink.send(.{ .tool_call = call });
                return;
            }
        }
        self.thinking = false;
        try self.sendCut(sink, !eos);
    }

    /// The end of the body's head sample, moved back to a code point so the
    /// sample stays valid UTF-8.
    fn sampleEnd(body: []const u8) usize {
        var stop = @min(body.len, events.cut_sample);
        while (stop > 0 and stop < body.len and (body[stop] & 0xc0) == 0x80) stop -= 1;
        return stop;
    }

    /// The start of the tail sample (the body's length when the head holds
    /// it all), moved forward to a code point.
    fn sampleStart(body: []const u8) usize {
        if (body.len <= events.cut_sample) return body.len;
        var start = body.len - events.cut_sample;
        while (start < body.len and (body[start] & 0xc0) == 0x80) start += 1;
        return start;
    }

    /// Reports the collected body as dropped: `unclosed` when the completion
    /// stopped inside it, else the profile's diagnosis of why it is no call.
    fn sendCut(self: *Decoder, sink: anytype, unclosed: bool) !void {
        const body = self.tool_buf.items;
        const hint: []const u8 = if (self.markers.tool) |t|
            t.cut_hint
        else if (self.markers.channel) |c|
            c.cut_hint
        else
            "";
        const diagnose_fn: ?Diagnose = if (self.markers.tool) |t|
            t.diagnose
        else if (self.markers.channel) |c|
            c.diagnose
        else
            null;
        var cut: events.ToolCut = .{
            .bytes = body.len,
            .reason = if (unclosed) .unclosed else .malformed,
            .at = if (unclosed) body.len else 0,
            .head = body[0..sampleEnd(body)],
            .tail = body[sampleStart(body)..],
            .hint = hint,
        };
        if (diagnose_fn) |diagnose| {
            const d = try diagnose(self.alloc, body);
            cut.name = d.name;
            if (!unclosed) {
                cut.reason = d.reason;
                cut.at = d.at;
            }
        }
        if (cut.name.len == 0 and self.channel_tool_name.items.len > 0) cut.name = self.channel_tool_name.items;
        try sink.send(.{ .tool_cut = cut });
    }

    /// Appends a body piece and reports the size when it crosses a step.
    fn collectTool(self: *Decoder, piece: []const u8, sink: anytype) !void {
        const before = self.tool_buf.items.len;
        try self.tool_buf.appendSlice(self.alloc, piece);
        const after = self.tool_buf.items.len;
        if (before / progress_step != after / progress_step or (before == 0 and after != 0)) try sink.send(.{ .tool_progress = .{ .bytes = after, .body = self.tool_buf.items } });
    }

    /// `piece` is the decoded bytes of exactly `token`, not accumulated text.
    /// Sink errors propagate immediately; the caller must abandon this decoder.
    pub fn feed(self: *Decoder, token: u32, piece: []const u8, sink: anytype) !void {
        if (self.markers.channel) |channel| return self.feedChannel(channel, token, piece, sink);
        if (self.markers.tool) |tool| {
            if (token == tool.open) {
                // A second open before a close settles the first as cut: a
                // partial call is neither an action nor answer text.
                if (self.in_tool) {
                    self.in_tool = false;
                    try self.sendCut(sink, true);
                }
                try self.finish(sink);
                self.in_tool = true;
                self.tool_buf.clearRetainingCapacity();
                self.tool_open_text.clearRetainingCapacity();
                try self.tool_open_text.appendSlice(self.alloc, piece);
                self.tool_close_text.clearRetainingCapacity();
                return;
            }
            if (self.in_tool and token == tool.close) {
                self.in_tool = false;
                self.tool_close_text.clearRetainingCapacity();
                try self.tool_close_text.appendSlice(self.alloc, piece);
                try self.finishTool(sink);
                return;
            }
        }
        // A call's body is opaque here: it is ordinary text until the closing
        // control token, and the profile parses it as one unit.
        if (self.in_tool) return self.collectTool(piece, sink);
        if (self.thinking and token == self.markers.close) {
            try self.finish(sink);
            self.thinking = false;
            self.trim_answer = true;
            self.initial = false;
            self.header = false;
            self.matched = 0;
            return;
        }
        // A close with no reasoning open (the model ending a thought the
        // engine already closed) is a control token, never answer text.
        if (!self.thinking and token == self.markers.close) {
            self.initial = false;
            return;
        }
        if (self.initial and self.thinking and token == self.markers.open) {
            self.initial = false;
            self.reasoning_seen = 0;
            self.header = self.markers.open_suffix.len != 0;
            return;
        }
        // The channel opened (again) while answering: thinking from here,
        // whatever the effort — a model with thinking off still opens an
        // empty channel after a tool result. The transcript shows a block;
        // the alternative, the marker as answer text, would be re-encoded
        // as a control token next turn.
        if (!self.thinking and token == self.markers.open) {
            try self.finish(sink);
            self.thinking = true;
            self.reasoning_seen = 0;
            self.initial = false;
            self.header = self.markers.open_suffix.len != 0;
            self.matched = 0;
            self.trim_answer = false;
            return;
        }
        // A control token the grammar has no place for here. Inside a channel
        // header it voids the channel: nothing was opened.
        if (self.markers.isHidden(token)) {
            self.initial = false;
            if (self.header) {
                self.header = false;
                self.matched = 0;
                self.thinking = false;
            }
            return;
        }
        self.initial = false;
        var bytes = piece;
        if (self.header) {
            while (bytes.len != 0 and self.matched < self.markers.open_suffix.len) {
                if (bytes[0] != self.markers.open_suffix[self.matched]) {
                    self.header = false;
                    try self.text(self.markers.open_suffix[0..self.matched], sink);
                    self.matched = 0;
                    break;
                }
                self.matched += 1;
                bytes = bytes[1..];
            }
            if (self.matched == self.markers.open_suffix.len) {
                self.header = false;
                self.matched = 0;
            }
            if (self.header) return;
        }
        if (self.trim_answer) {
            bytes = std.mem.trimStart(u8, bytes, "\n");
            if (bytes.len != 0) self.trim_answer = false;
        }
        try self.text(bytes, sink);
    }

    fn feedChannel(self: *Decoder, channel: Channel, token: u32, piece: []const u8, sink: anytype) !void {
        if (token == channel.start) {
            try self.closeMessage(sink);
            self.in_header = true;
            self.header_buf.clearRetainingCapacity();
            return;
        }
        if (self.in_header) {
            if (token == channel.message) {
                self.in_header = false;
                try self.route(channel);
                return;
            }
            const thinks = if (channel.thinking) |t| token == t else false;
            const calls = if (channel.tool) |t| token == t and channel.parse != null else false;
            if (thinks or calls) {
                self.in_header = false;
                self.channel_tool_name.clearRetainingCapacity();
                if (calls) {
                    const header_name = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
                    if (header_name.len > 0) try self.channel_tool_name.appendSlice(self.alloc, header_name);
                }
                self.header_buf.clearRetainingCapacity();
                self.thinking = thinks;
                if (thinks) self.reasoning_seen = 0;
                self.in_tool = calls;
                self.tool_buf.clearRetainingCapacity();
                return;
            }
            if (self.markers.isHidden(token)) return;
            try self.header_buf.appendSlice(self.alloc, piece);
            if (self.header_buf.items.len > header_limit) {
                // Not a header after all: nothing stays hidden.
                self.in_header = false;
                self.thinking = false;
                try self.text(self.header_buf.items, sink);
                self.header_buf.clearRetainingCapacity();
            }
            return;
        }
        if (token == channel.eom) {
            try self.closeMessage(sink);
            self.in_header = true;
            self.header_buf.clearRetainingCapacity();
            return;
        }
        if (self.markers.isHidden(token)) return;
        if (self.in_tool) return self.collectTool(piece, sink);
        try self.text(piece, sink);
    }

    /// The header decides the body's channel: `assistant to=self` is
    /// thinking, `assistant` and `assistant to=user` the answer, any other
    /// recipient a tool body when the profile parses one, else the answer.
    fn route(self: *Decoder, channel: Channel) !void {
        var header = std.mem.trim(u8, self.header_buf.items, " \t\r\n");
        if (std.mem.startsWith(u8, header, "assistant")) header = std.mem.trimStart(u8, header["assistant".len..], " \t\r\n");
        self.thinking = false;
        self.in_tool = false;
        self.channel_tool_name.clearRetainingCapacity();
        if (std.mem.eql(u8, header, "to=self")) {
            self.thinking = true;
            self.reasoning_seen = 0;
        } else if (header.len != 0 and !std.mem.eql(u8, header, "to=user") and std.mem.startsWith(u8, header, "to=") and channel.parse != null) {
            self.in_tool = true;
            self.tool_buf.clearRetainingCapacity();
            const recipient = std.mem.trim(u8, header["to=".len..], " \t\r\n");
            if (recipient.len > 0) try self.channel_tool_name.appendSlice(self.alloc, recipient);
        }
        self.header_buf.clearRetainingCapacity();
    }

    /// A message boundary under the channel grammar: a tool body is one
    /// complete call, other text is flushed with its UTF-8 state.
    fn closeMessage(self: *Decoder, sink: anytype) !void {
        if (self.in_tool) {
            self.in_tool = false;
            try self.finishChannelTool(sink);
            return;
        }
        self.scratch.clearRetainingCapacity();
        try self.utf8.finish(&self.scratch.writer);
        try self.flush(sink);
    }

    /// Parse and emit the collected tool body, or release it as answer text.
    fn finishChannelTool(self: *Decoder, sink: anytype) !void {
        const parse = self.markers.channel.?.parse.?; // checked: `in_tool` is set under the channel grammar only when `channel.parse` is
        const parsed = try parse(self.alloc, self.tool_buf.items);
        if (parsed) |call| {
            defer {
                self.alloc.free(call.name);
                self.alloc.free(call.arguments);
            }
            try sink.send(.{ .tool_call = call });
        } else {
            self.thinking = false;
            try self.text(self.tool_buf.items, sink);
        }
        self.tool_buf.clearRetainingCapacity();
        self.channel_tool_name.clearRetainingCapacity();
    }

    /// One complete call: parse the collected body and emit it; otherwise
    /// release it as answer text or drop it, as `Tool.unparsed` says.
    fn finishTool(self: *Decoder, sink: anytype) !void {
        const tool = self.markers.tool.?; // checked: reached only from the `markers.tool` branch of `feed` and from `endTool` under it
        const parsed = try tool.parseBody(self.alloc, self.tool_buf.items);
        if (parsed) |call| {
            defer {
                self.alloc.free(call.name);
                self.alloc.free(call.arguments);
            }
            try sink.send(.{ .tool_call = call });
        } else if (tool.unparsed == .cut) {
            try self.sendCut(sink, false);
        } else {
            try self.text(self.tool_open_text.items, sink);
            try self.text(self.tool_buf.items, sink);
            try self.text(self.tool_close_text.items, sink);
        }
        self.tool_buf.clearRetainingCapacity();
        self.channel_tool_name.clearRetainingCapacity();
    }

    fn text(self: *Decoder, bytes: []const u8, sink: anytype) !void {
        self.scratch.clearRetainingCapacity();
        try self.utf8.write(bytes, &self.scratch.writer);
        try self.flush(sink);
    }

    fn flush(self: *Decoder, sink: anytype) !void {
        const bytes = self.scratch.written();
        if (bytes.len == 0) return;
        if (self.thinking) {
            self.noteReasoning(bytes);
            try sink.send(.{ .thinking = bytes });
        } else try sink.send(.{ .answer = bytes });
    }

    /// Release incomplete header text and an unfinished UTF-8 scalar at a
    /// stop or a channel boundary. An open call is `end`'s to settle; a
    /// boundary inside a call is not one, so an open call is left untouched.
    pub fn finish(self: *Decoder, sink: anytype) !void {
        if (self.in_tool) return;
        if (self.in_header) {
            self.in_header = false;
            self.thinking = false;
            try self.text(self.header_buf.items, sink);
            self.header_buf.clearRetainingCapacity();
        }
        if (self.header) {
            self.header = false;
            try self.text(self.markers.open_suffix[0..self.matched], sink);
            self.matched = 0;
        }
        self.scratch.clearRetainingCapacity();
        try self.utf8.finish(&self.scratch.writer);
        try self.flush(sink);
    }
};

// A fake token source drives the exact decoder/sink boundary, without a model,
// GPU, clock, or tokenizer. IDs deliberately differ from production IDs.
const Event = @import("../../events.zig").Event;
const Recorder = struct {
    thinking: std.Io.Writer.Allocating,
    answer: std.Io.Writer.Allocating,
    calls: usize = 0,

    fn init(alloc: std.mem.Allocator) Recorder {
        return .{ .thinking = .init(alloc), .answer = .init(alloc) };
    }
    fn deinit(self: *Recorder) void {
        self.thinking.deinit();
        self.answer.deinit();
    }
    pub fn send(self: *Recorder, event: Event) !void {
        self.calls += 1;
        switch (event) {
            .thinking => |text| try self.thinking.writer.writeAll(text),
            .answer => |text| try self.answer.writer.writeAll(text),
            else => return error.UnexpectedEvent,
        }
    }
};

test "a cut's samples end and start on a code point" {
    // `é` spans bytes 511 and 512: the head stops before it, the tail after.
    const body = @as([511]u8, @splat('a')) ++ "é" ++ @as([511]u8, @splat('b'));
    const head = body[0..Decoder.sampleEnd(body)];
    const tail = body[Decoder.sampleStart(body)..];
    try std.testing.expectEqual(@as(usize, 511), head.len);
    try std.testing.expect(std.unicode.utf8ValidateSlice(head) and std.unicode.utf8ValidateSlice(tail));
    try std.testing.expectEqual(@as(usize, 511), tail.len);
    try std.testing.expectEqual(@as(usize, 3), Decoder.sampleStart("abc"));
}

test "only actual control IDs split reasoning; ordinary marker text stays literal" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, true);
    defer d.deinit();
    try d.feed(1, "<think>", &r);
    try d.feed(3, "work", &r);
    try std.testing.expectEqualStrings("work", r.thinking.written()); // no hold-back
    try d.feed(3, "</thi", &r);
    try d.feed(3, "nk>", &r);
    try d.feed(2, "</think>", &r);
    try d.feed(3, "\n", &r);
    try d.feed(3, "\nanswer</think>", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("work</think>", r.thinking.written());
    try std.testing.expectEqualStrings("answer</think>", r.answer.written());
}

test "Gemma's ordinary channel header suffix can split at every byte" {
    const text = "thought\nplan";
    for (0..text.len + 1) |split| {
        var r = Recorder.init(std.testing.allocator);
        defer r.deinit();
        var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
        defer d.deinit();
        try d.feed(1, "<|channel>", &r);
        try d.feed(3, text[0..split], &r);
        try d.feed(3, text[split..], &r);
        try d.feed(2, "<channel|>", &r);
        try d.feed(3, "reply", &r);
        try d.finish(&r);
        try std.testing.expectEqualStrings("plan", r.thinking.written());
        try std.testing.expectEqualStrings("reply", r.answer.written());
    }
}

test "a control token with no place in the grammar is never text" {
    const tokens = [_]Token{
        .{ .text = "<unk>", .kind = .control },             .{ .text = "<|channel>", .kind = .user_defined },
        .{ .text = "<channel|>", .kind = .user_defined },   .{ .text = "a", .kind = .normal },
        .{ .text = "<tool_call|>", .kind = .user_defined },
    };
    const markers: Markers = .{ .open = 1, .close = 2, .open_suffix = "thought\n", .tokens = &tokens };
    // Between answer text, the token is dropped.
    {
        var r = Recorder.init(std.testing.allocator);
        defer r.deinit();
        var d = Decoder.init(std.testing.allocator, markers, false);
        defer d.deinit();
        try d.feed(3, "a", &r);
        try d.feed(4, "<tool_call|>", &r);
        try d.feed(0, "<unk>", &r);
        try d.feed(3, "b", &r);
        try d.finish(&r);
        try std.testing.expectEqualStrings("ab", r.answer.written());
        try std.testing.expectEqualStrings("", r.thinking.written());
    }
    // Inside the channel's header, it voids the channel: what follows is the
    // answer, and neither the header nor the token is reasoning.
    {
        var r = Recorder.init(std.testing.allocator);
        defer r.deinit();
        var d = Decoder.init(std.testing.allocator, markers, false);
        defer d.deinit();
        try d.feed(1, "<|channel>", &r);
        try d.feed(3, "thought", &r);
        try d.feed(4, "<tool_call|>", &r);
        try d.feed(3, "reply", &r);
        try d.finish(&r);
        try std.testing.expectEqualStrings("", r.thinking.written());
        try std.testing.expectEqualStrings("reply", r.answer.written());
    }
}

test "the message-header grammar keeps control tokens out of the header and the body" {
    const tokens = [_]Token{
        .{ .text = "<|start|>", .kind = .control }, .{ .text = "<|message|>", .kind = .control },
        .{ .text = "<|eom|>", .kind = .control },   .{ .text = "x", .kind = .normal },
        .{ .text = "<|stray|>", .kind = .control },
    };
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 0, .close = 2, .channel = .{ .start = 0, .message = 1, .eom = 2 }, .tokens = &tokens }, false);
    defer d.deinit();
    try d.feed(3, "assistant", &r);
    try d.feed(4, "<|stray|>", &r);
    try d.feed(1, "<|message|>", &r);
    try d.feed(3, "reply", &r);
    try d.feed(4, "<|stray|>", &r);
    try d.feed(3, " on", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("reply on", r.answer.written());
    try std.testing.expectEqualStrings("", r.thinking.written());
}

test "UTF-8 split at every byte, cancelled thought, and no cross-channel scalar" {
    const text = "aé中🙂z";
    for (0..text.len + 1) |split| {
        var r = Recorder.init(std.testing.allocator);
        defer r.deinit();
        var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, true);
        defer d.deinit();
        try d.feed(3, text[0..split], &r);
        try d.feed(3, text[split..], &r);
        try d.finish(&r); // budget/cancellation while still thinking
        try std.testing.expectEqualStrings(text, r.thinking.written());
        try std.testing.expectEqualStrings("", r.answer.written());
    }
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, true);
    defer d.deinit();
    try d.feed(3, "\xe2", &r);
    try d.feed(2, "</think>", &r);
    try d.feed(3, "\x82\xac", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("�", r.thinking.written());
    try std.testing.expectEqualStrings("��", r.answer.written());
}

test "a prompt that leaves the channel to the model starts in the answer, wherever thinking is on" {
    const gemma: Markers = .{ .open = 1, .close = 2, .open_suffix = "thought\n" };
    // `<|turn>model\n` after a closed thought, after none, and after tool
    // results (`<|channel>thought\n`); Qwen's `<think>\n`.
    try std.testing.expect(!opensInReasoning(gemma, &.{ 3, 1, 3, 2, 3, 4 }));
    try std.testing.expect(!opensInReasoning(gemma, &.{ 3, 4 }));
    try std.testing.expect(!opensInReasoning(gemma, &.{}));
    try std.testing.expect(opensInReasoning(gemma, &.{ 3, 1, 3 }));
    try std.testing.expect(opensInReasoning(.{ .open = 1, .close = 2 }, &.{ 3, 1, 4 }));

    // The model answers at once: answer text, not a thought.
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, gemma, opensInReasoning(gemma, &.{ 3, 4 }));
    defer d.deinit();
    try d.feed(3, "Teal and ", &r);
    try d.feed(3, "orange.", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("", r.thinking.written());
    try std.testing.expectEqualStrings("Teal and orange.", r.answer.written());

    // The model opens its own channel: a thought, then the answer.
    var s = Recorder.init(std.testing.allocator);
    defer s.deinit();
    var e = Decoder.init(std.testing.allocator, gemma, opensInReasoning(gemma, &.{ 3, 4 }));
    defer e.deinit();
    try e.feed(1, "<|channel>", &s);
    try e.feed(3, "thought\nplan", &s);
    try e.feed(2, "<channel|>", &s);
    try e.feed(3, "\nreply", &s);
    try e.finish(&s);
    try std.testing.expectEqualStrings("plan", s.thinking.written());
    try std.testing.expectEqualStrings("reply", s.answer.written());
}

test "thinking off keeps leading answer newlines and drops a stray close" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, false);
    defer d.deinit();
    try d.feed(3, "\nanswer", &r);
    // A control token, not text: shown, it would be re-encoded as one.
    try d.feed(2, "</think>", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("", r.thinking.written());
    try std.testing.expectEqualStrings("\nanswer", r.answer.written());
}

test "empty completion, partial header, and malformed header release no hidden bytes" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
    defer d.deinit();
    try d.finish(&r);
    try std.testing.expectEqual(@as(usize, 0), r.calls);
    try d.feed(1, "<|channel>", &r);
    try d.feed(3, "thou", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("thou", r.thinking.written());
    var other = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
    defer other.deinit();
    try other.feed(1, "<|channel>", &r);
    try other.feed(3, "th", &r);
    try other.feed(3, "e plan", &r);
    try other.finish(&r);
    try std.testing.expectEqualStrings("thouthe plan", r.thinking.written());
}

/// A tool-syntax test parser and a sink that retains the emitted call, so the
/// decode path can be exercised without a model or a tokenizer.
const ToolFixture = struct {
    fn parse(alloc: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!?ToolCall {
        if (!std.mem.eql(u8, std.mem.trim(u8, body, "\n"), "BODY")) return null;
        const name = try alloc.dupe(u8, "read_file");
        errdefer alloc.free(name);
        return .{ .id = 0, .name = name, .arguments = try alloc.dupe(u8, "{\"path\":\"a\"}") };
    }
};

const ToolSink = struct {
    alloc: std.mem.Allocator,
    answer: std.Io.Writer.Allocating,
    name: std.Io.Writer.Allocating,
    arguments: std.Io.Writer.Allocating,
    calls: usize = 0,
    /// The last `tool_progress` size and the `tool_cut` size, if any.
    progress: usize = 0,
    progress_events: usize = 0,
    cut: ?usize = null,
    cut_name: std.Io.Writer.Allocating,
    cut_reason: ?events.CutReason = null,
    cut_at: usize = 0,
    cut_hint: []const u8 = "",
    stops: usize = 0,

    fn init(alloc: std.mem.Allocator) ToolSink {
        return .{ .alloc = alloc, .answer = .init(alloc), .name = .init(alloc), .arguments = .init(alloc), .cut_name = .init(alloc) };
    }
    fn deinit(self: *ToolSink) void {
        self.answer.deinit();
        self.name.deinit();
        self.arguments.deinit();
        self.cut_name.deinit();
    }
    fn send(self: *ToolSink, event: Event) !void {
        switch (event) {
            .answer => |text| try self.answer.writer.writeAll(text),
            .tool_call => |call| {
                self.calls += 1;
                self.name.clearRetainingCapacity();
                self.arguments.clearRetainingCapacity();
                try self.name.writer.writeAll(call.name);
                try self.arguments.writer.writeAll(call.arguments);
            },
            .tool_progress => |p| {
                self.progress = p.bytes;
                self.progress_events += 1;
            },
            .tool_cut => |c| {
                self.cut = c.bytes;
                self.cut_name.clearRetainingCapacity();
                try self.cut_name.writer.writeAll(c.name);
                self.cut_reason = c.reason;
                self.cut_at = c.at;
                self.cut_hint = c.hint;
            },
            .stop => self.stops += 1,
            else => return error.UnexpectedEvent,
        }
    }
};

fn toolDecoder() Decoder {
    return Decoder.init(std.testing.allocator, .{
        .open = 1,
        .close = 2,
        .tool = .{ .open = 3, .close = 4, .parse = ToolFixture.parse },
    }, false);
}

test "a bracketed call is collected across pieces and emitted once" {
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var d = toolDecoder();
    defer d.deinit();
    try d.feed(10, "before ", &r);
    try d.feed(3, "<tool_call>", &r);
    // The body is ordinary text; a token can split it at any byte.
    for ("BODY") |byte| try d.feed(11, &.{byte}, &r);
    try d.feed(4, "</tool_call>", &r);
    try d.feed(10, " after", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("before  after", r.answer.written());
    try std.testing.expectEqual(@as(usize, 1), r.calls);
    try std.testing.expectEqualStrings("read_file", r.name.written());
    try std.testing.expectEqualStrings("{\"path\":\"a\"}", r.arguments.written());
}

test "a channel opened while answering is thinking again, whatever the effort" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
    defer d.deinit();
    try d.feed(1, "<|channel>", &r);
    try d.feed(3, "thought\nplan", &r);
    try d.feed(2, "<channel|>", &r);
    try d.feed(3, "\nreply", &r);
    try d.feed(1, "<|channel>", &r);
    try d.feed(3, "thought\nmore", &r);
    try d.feed(2, "<channel|>", &r);
    try d.feed(3, "\nend", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("planmore", r.thinking.written());
    try std.testing.expectEqualStrings("replyend", r.answer.written());
    // An empty reopened channel adds nothing anywhere.
    var e = Recorder.init(std.testing.allocator);
    defer e.deinit();
    var empty = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
    defer empty.deinit();
    try empty.feed(2, "<channel|>", &e);
    try empty.feed(3, "a", &e);
    try empty.feed(1, "<|channel>", &e);
    try empty.feed(3, "thought\n", &e);
    try empty.feed(2, "<channel|>", &e);
    try empty.feed(3, "b", &e);
    try empty.finish(&e);
    try std.testing.expectEqualStrings("", e.thinking.written());
    try std.testing.expectEqualStrings("ab", e.answer.written());
    // With reasoning off for the turn an opening token still opens a
    // channel (a close without one stays literal: the test above).
    var o = Recorder.init(std.testing.allocator);
    defer o.deinit();
    var off = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, false);
    defer off.deinit();
    try off.feed(3, "a", &o);
    try off.feed(1, "<|channel>", &o);
    try off.feed(3, "thought\n", &o);
    try off.feed(2, "<channel|>", &o);
    try off.feed(3, "b", &o);
    try off.finish(&o);
    try std.testing.expectEqualStrings("", o.thinking.written());
    try std.testing.expectEqualStrings("ab", o.answer.written());
}

test "the bracket pieces are copied, so a released call shows the marker the model wrote" {
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var d = toolDecoder();
    defer d.deinit();
    // The caller reuses one buffer per token: after the open bracket it
    // holds the body's bytes.
    var buffer: [11]u8 = "<tool_call>".*;
    try d.feed(3, &buffer, &r);
    @memset(&buffer, 0xff);
    try d.feed(11, "BO", &r);
    try d.feed(4, "</tool_call>", &r);
    try d.finish(&r);
    try std.testing.expectEqualStrings("<tool_call>BO</tool_call>", r.answer.written());
}

test "a call open at a stop is cut, not text; at EOS a whole body is a call; a rejected body is text" {
    const engine = @import("../../engine/root.zig");
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    // Cancelled (or out of budget) before the closing control: dropped and
    // reported, never shown as the model's answer.
    var truncated = toolDecoder();
    defer truncated.deinit();
    try truncated.feed(3, "<tool_call>", &r);
    try truncated.feed(11, "BO", &r);
    try truncated.end(.{ .stop = .cancelled, .timing = .{} }, &r);
    try std.testing.expectEqual(@as(usize, 0), r.calls);
    try std.testing.expectEqual(@as(?usize, 2), r.cut);
    try std.testing.expectEqualStrings("", r.answer.written());

    // EOS with a body that parses: the model only left out the close.
    var unclosed = toolDecoder();
    defer unclosed.deinit();
    try unclosed.feed(3, "<tool_call>", &r);
    try unclosed.feed(11, "BODY", &r);
    try unclosed.end(@as(engine.Outcome, .{ .stop = .eos, .timing = .{} }), &r);
    try std.testing.expectEqual(@as(usize, 1), r.calls);

    // Malformed: the body arrives but the parser refuses it.
    r.answer.clearRetainingCapacity();
    r.calls = 0;
    var malformed = toolDecoder();
    defer malformed.deinit();
    try malformed.feed(3, "<tool_call>", &r);
    try malformed.feed(11, "\nNOPE\n", &r);
    try malformed.feed(4, "</tool_call>", &r);
    try malformed.finish(&r);
    try std.testing.expectEqual(@as(usize, 0), r.calls);
    try std.testing.expectEqualStrings("<tool_call>\nNOPE\n</tool_call>", r.answer.written());

    var cut = ToolSink.init(std.testing.allocator);
    defer cut.deinit();
    var dropping = Decoder.init(std.testing.allocator, .{
        .open = 1,
        .close = 2,
        .tool = .{ .open = 3, .close = 4, .parse = ToolFixture.parse, .unparsed = .cut },
    }, false);
    defer dropping.deinit();
    try dropping.feed(11, "Sure. ", &cut);
    try dropping.feed(3, "<tool_call>", &cut);
    try dropping.feed(11, "\nNOPE\n", &cut);
    try dropping.feed(4, "</tool_call>", &cut);
    try dropping.finish(&cut);
    try std.testing.expectEqual(@as(usize, 0), cut.calls);
    try std.testing.expectEqual(@as(?usize, 6), cut.cut);
    try std.testing.expectEqualStrings("Sure. ", cut.answer.written());
}

test "a cut says why: unclosed at a stop, else the profile's diagnosis, with its hint" {
    const engine = @import("../../engine/root.zig");
    const Fixture = struct {
        fn diagnose(_: std.mem.Allocator, body: []const u8) std.mem.Allocator.Error!Diagnosis {
            return .{ .reason = .invalid_escape, .at = body.len - 1, .name = body[0..2] };
        }
    };
    const markers: Markers = .{
        .open = 1,
        .close = 2,
        .tool = .{ .open = 3, .close = 4, .parse = ToolFixture.parse, .unparsed = .cut, .diagnose = Fixture.diagnose, .cut_hint = "HINT" },
    };
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var refused = Decoder.init(std.testing.allocator, markers, false);
    defer refused.deinit();
    try refused.feed(3, "<tool_call>", &r);
    try refused.feed(11, "NOPE", &r);
    try refused.feed(4, "</tool_call>", &r);
    try refused.finish(&r);
    try std.testing.expectEqual(@as(?events.CutReason, .invalid_escape), r.cut_reason);
    try std.testing.expectEqual(@as(usize, 3), r.cut_at);
    try std.testing.expectEqualStrings("HINT", r.cut_hint);

    var stopped = Decoder.init(std.testing.allocator, markers, false);
    defer stopped.deinit();
    try stopped.feed(3, "<tool_call>", &r);
    try stopped.feed(11, "NOPE", &r);
    try stopped.end(.{ .stop = .cancelled, .timing = .{} }, &r);
    try std.testing.expectEqual(@as(?events.CutReason, .unclosed), r.cut_reason);
    try std.testing.expectEqual(@as(usize, 4), r.cut_at);
    _ = engine;
}

test "a channel-grammar cut preserves the header tool name and hint" {
    const engine = @import("../../engine/root.zig");
    const markers: Markers = .{
        .open = 0,
        .close = 2,
        .channel = .{
            .start = 0,
            .message = 1,
            .eom = 2,
            .tool = 5,
            .parse = ToolFixture.parse,
            .cut_hint = "JSON_HINT",
        },
    };
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, markers, false);
    defer d.deinit();
    try d.feed(0, "<|start|>", &r);
    try d.feed(11, "write_file", &r);
    try d.feed(5, "<|call|>", &r);
    try d.feed(11, "{\"name\":\"write_file\",\"args\":{\"content\":\"half", &r);
    try d.end(.{ .stop = .token_budget, .timing = .{} }, &r);
    try std.testing.expectEqual(@as(?events.CutReason, .unclosed), r.cut_reason);
    try std.testing.expectEqualStrings("write_file", r.cut_name.written());
    try std.testing.expectEqualStrings("JSON_HINT", r.cut_hint);
    _ = engine;
}

test "a second open before a close cuts the first call and starts another, under either unparsed rule" {
    // Qwen releases an unparsed body as text, Gemma cuts it; both bracket
    // grammars settle the abandoned call the same way.
    for ([_]Tool.Unparsed{ .text, .cut }) |unparsed| {
        var r = ToolSink.init(std.testing.allocator);
        defer r.deinit();
        var d = Decoder.init(std.testing.allocator, .{
            .open = 1,
            .close = 2,
            .tool = .{ .open = 3, .close = 4, .parse = ToolFixture.parse, .unparsed = unparsed },
        }, false);
        defer d.deinit();
        try d.feed(3, "<tool_call>", &r);
        try d.feed(11, "LOST", &r);
        try d.feed(3, "<tool_call>", &r);
        try std.testing.expectEqual(@as(?usize, 4), r.cut);
        try d.feed(11, "BODY", &r);
        try d.feed(4, "</tool_call>", &r);
        try d.end(.{ .stop = .eos, .timing = .{} }, &r);
        try std.testing.expectEqual(@as(usize, 1), r.calls);
        try std.testing.expectEqualStrings("", r.answer.written());
        try std.testing.expectEqual(@as(usize, 1), r.stops);
    }
}

test "finish inside a call leaves the call open" {
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var d = toolDecoder();
    defer d.deinit();
    try d.feed(3, "<tool_call>", &r);
    try d.feed(11, "BO", &r);
    try d.finish(&r);
    try d.feed(11, "DY", &r);
    try d.feed(4, "</tool_call>", &r);
    try std.testing.expectEqual(@as(usize, 1), r.calls);
    try std.testing.expectEqual(@as(?usize, null), r.cut);
}

test "a growing call body reports its size; a stray close while answering is dropped" {
    var r = ToolSink.init(std.testing.allocator);
    defer r.deinit();
    var d = toolDecoder();
    defer d.deinit();
    try d.feed(10, "plan", &r);
    // The engine closed nothing here: the model's own close is no text.
    try d.feed(2, "</think>", &r);
    try d.feed(10, " done", &r);
    try d.feed(3, "<tool_call>", &r);
    const piece: [100]u8 = @splat('x');
    for (0..6) |_| try d.feed(11, &piece, &r);
    // Every 100-byte piece crosses a multiple of 64.
    try std.testing.expectEqual(@as(usize, 6), r.progress_events);
    try std.testing.expectEqual(@as(usize, 600), r.progress);
    try d.end(.{ .stop = .token_budget, .timing = .{} }, &r);
    try std.testing.expectEqualStrings("plan done", r.answer.written());
    try std.testing.expectEqual(@as(?usize, 600), r.cut);
}

test "past the budget every reopened reasoning block is cut again, after its header" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2, .open_suffix = "thought\n" }, true);
    defer d.deinit();
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(9, 10));
    try d.feed(1, "<|channel>", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(10, 10)); // the header is still due
    try d.feed(3, "thought\nplan", &r);
    try std.testing.expectEqual(@as(?u32, 2), d.cutToken(10, 10));
    try d.feed(2, "<channel|>", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(11, 10)); // answering
    // The model opens its reasoning again: closed again once its header is in.
    try d.feed(1, "<|channel>", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(11, 10));
    try d.feed(3, "thought\n", &r);
    try std.testing.expectEqual(@as(?u32, 2), d.cutToken(11, 10));
    try d.feed(2, "<channel|>", &r);
    try d.feed(3, "answer", &r);
    try std.testing.expectEqualStrings("plan", r.thinking.written());
    try std.testing.expectEqualStrings("answer", r.answer.written());
}

test "with a lead token the cut writes the render's own ending: text, newline, close" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    const markers: Markers = .{ .open = 1, .close = 2, .close_lead = 50, .close_trail = 51 };
    // Empty reasoning: the newline first, then the close.
    var empty = Decoder.init(std.testing.allocator, markers, true);
    defer empty.deinit();
    try std.testing.expectEqual(@as(?u32, 50), empty.cutToken(10, 10));
    try empty.feed(50, "\n", &r);
    try std.testing.expectEqual(@as(?u32, 2), empty.cutToken(11, 10));

    var d = Decoder.init(std.testing.allocator, markers, true);
    defer d.deinit();
    try d.feed(3, "plan", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(9, 10));
    try std.testing.expectEqual(@as(?u32, 50), d.cutToken(10, 10));
    try d.feed(50, "\n", &r);
    try std.testing.expectEqual(@as(?u32, 2), d.cutToken(11, 10));
    // A paragraph break the render would trim: wait for text, a bounded while.
    try d.feed(3, "\n", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(12, 10));
    try std.testing.expectEqual(@as(?u32, 2), d.cutToken(10 + cut_grace, 10));
    try d.feed(3, "more", &r);
    try std.testing.expectEqual(@as(?u32, 50), d.cutToken(13, 10));
    // A reopened block starts its tail afresh.
    try d.feed(2, "</think>", &r);
    try d.feed(1, "<think>", &r);
    try std.testing.expectEqual(@as(?u32, 50), d.cutToken(14, 10));
}

test "a reasoning cut waits within boundary_grace for a sentence or line break" {
    var r = Recorder.init(std.testing.allocator);
    defer r.deinit();
    const markers: Markers = .{ .open = 1, .close = 2, .close_lead = 50, .close_trail = 51 };
    const budget: usize = 256;
    var d = Decoder.init(std.testing.allocator, markers, true);
    defer d.deinit();
    // Mid-sentence at budget: waits inside boundary_grace.
    try d.feed(3, "splitting the file into", &r);
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(budget, budget));
    try std.testing.expectEqual(@as(?u32, null), d.cutToken(budget + 10, budget));
    // Once a sentence ends, emits lead then close immediately.
    try d.feed(3, " modules.", &r);
    try std.testing.expectEqual(@as(?u32, 50), d.cutToken(budget + 11, budget));
    try d.feed(50, "\n", &r);
    try std.testing.expectEqual(@as(?u32, 2), d.cutToken(budget + 12, budget));
    // A reopened empty block past budget closes at once without waiting.
    try d.feed(2, "</think>", &r);
    try d.feed(1, "<think>", &r);
    try std.testing.expectEqual(@as(?u32, 50), d.cutToken(budget + 13, budget));

    // Without punctuation, the cut fires once boundary_grace is exhausted.
    var raw = Decoder.init(std.testing.allocator, .{ .open = 0, .close = 2, .channel = .{ .start = 0, .message = 1, .eom = 2, .thinking = 4 } }, false);
    defer raw.deinit();
    try raw.feed(0, "<|start|>", &r);
    try raw.feed(4, "<|think|>", &r);
    try raw.feed(3, "still thinking", &r);
    try std.testing.expectEqual(@as(?u32, null), raw.cutToken(budget, budget));
    try std.testing.expectEqual(@as(?u32, 2), raw.cutToken(budget + boundary_grace, budget));
}

fn allocationPaths(alloc: std.mem.Allocator) !void {
    // Every writer in this test is allocating: its WriteFailed means OOM.
    allocationCase(alloc) catch |err| return switch (err) {
        error.WriteFailed => error.OutOfMemory,
        else => err,
    };
}

fn allocationCase(alloc: std.mem.Allocator) !void {
    var r = Recorder.init(alloc);
    defer r.deinit();
    var d = Decoder.init(alloc, .{ .open = 1, .close = 2 }, true);
    defer d.deinit();
    try d.feed(3, "plan", &r);
    try d.feed(2, "</think>", &r);
    try d.feed(3, "answer", &r);
    try d.finish(&r);
}

test "decoder and retaining sink clean up every allocation failure" {
    try alloc_check.checkAll(std.testing.allocator, allocationPaths, .{});
}

test "sink failure propagates without further events" {
    const Failed = struct {
        calls: usize = 0,
        pub fn send(self: *@This(), _: Event) !void {
            self.calls += 1;
            return error.SinkFailed;
        }
    };
    var sink: Failed = .{};
    var d = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, false);
    defer d.deinit();
    try std.testing.expectError(error.SinkFailed, d.feed(3, "answer", &sink));
    try std.testing.expectEqual(@as(usize, 1), sink.calls);
}

test "stubbed completions flush text then emit one stop with unchanged metrics" {
    const engine = @import("../../engine/root.zig");
    const Sink = struct {
        text: std.Io.Writer.Allocating,
        stop: ?engine.Outcome = null,
        stops: usize = 0,
        pub fn send(self: *@This(), e: Event) !void {
            try std.testing.expect(self.stop == null);
            switch (e) {
                .answer, .thinking => |bytes| try self.text.writer.writeAll(bytes),
                .stop => |outcome| {
                    self.stop = outcome;
                    self.stops += 1;
                },
                else => return error.UnexpectedEvent,
            }
        }
    };
    for ([_]engine.StopReason{ .eos, .token_budget, .context_limit, .cancelled }) |reason| {
        for ([_]bool{ false, true }) |empty| {
            var sink: Sink = .{ .text = .init(std.testing.allocator) };
            defer sink.text.deinit();
            var decoder = Decoder.init(std.testing.allocator, .{ .open = 1, .close = 2 }, true);
            defer decoder.deinit();
            // An incomplete scalar tests the final flush, including a cancel
            // before any answer. Empty covers cancellation during prefill.
            if (!empty) try decoder.feed(3, "plan\xe2", &sink);
            const outcome: engine.Outcome = .{ .stop = reason, .timing = .{ .prompt_tokens = 4, .generated_tokens = if (empty) 0 else 1 } };
            try decoder.end(outcome, &sink);
            try std.testing.expectEqualStrings(if (empty) "" else "plan�", sink.text.written());
            try std.testing.expectEqualDeep(outcome, sink.stop.?);
            try std.testing.expectEqual(@as(usize, 1), sink.stops);
        }
    }
}

/// Takes every event and reads every byte it carries, so a slice the decoder
/// freed or never filled shows up under the testing allocator.
const FuzzSink = struct {
    seen: usize = 0,

    fn send(self: *FuzzSink, event: Event) !void {
        switch (event) {
            inline .thinking, .answer => |text| for (text) |byte| {
                self.seen +%= byte;
            },
            .tool_call => |call| self.seen +%= call.name.len + call.arguments.len,
            else => self.seen +%= 1,
        }
    }
};

test "fuzz decoder: any token sequence under either grammar decodes without a panic or a leak" {
    const fuzz = @import("../../fuzz.zig");
    const Case = struct {
        /// The first byte picks the grammar (bit 0), thinking (bit 1), the
        /// unparsed rule (bit 2), and the stop (bit 3); then each step is a
        /// byte, its low nibble the token id and its high nibble the piece's
        /// length, followed by the piece.
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [4096]u8 = undefined;
            const input = fuzz.bytes(smith, &buf);
            if (input.len == 0) return;
            const flags = input[0];
            var tokens: [16]Token = @splat(.{ .text = "x", .kind = .normal });
            for ([_]u32{ 0, 1, 2, 3, 4, 9 }) |id| tokens[id].kind = .control;
            tokens[12].kind = .byte;
            const markers: Markers = if (flags & 1 == 0) .{
                .open = 1,
                .close = 2,
                .open_suffix = "thought\n",
                .tool = .{ .open = 3, .close = 4, .parse = ToolFixture.parse, .unparsed = if (flags & 4 == 0) .text else .cut },
                .tokens = &tokens,
            } else .{ .open = 0, .close = 2, .channel = .{ .start = 0, .message = 1, .eom = 2, .parse = ToolFixture.parse }, .tokens = &tokens };
            var d = Decoder.init(std.testing.allocator, markers, flags & 2 != 0);
            defer d.deinit();
            var sink: FuzzSink = .{};
            var rest = input[1..];
            while (rest.len > 0) {
                const step = rest[0];
                const len = @min(step >> 4, rest.len - 1);
                try d.feed(step & 0x0f, rest[1..][0..len], &sink);
                rest = rest[1 + len ..];
            }
            try d.end(.{ .stop = if (flags & 8 == 0) .eos else .token_budget, .timing = .{} }, &sink);
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        "\x00\x8ahello \x03\x4bBODY\x04\x0a",
        "\x00\x03\x4bBODY\x03\x4bBODY\x04",
        "\x04\x03\x2bab\x01\x03",
        "\x02\x01\x8bthought\n\x5bdeep \x02\x3aend",
        "\x01\x9bassistant\x01\x5breply\x09\x02\x00",
        "\x03\x00\x01\x01\x02\x02",
    }) });
}
