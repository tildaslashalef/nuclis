//! Checkpoint prompt conventions are independent of numerical architectures.
//!
//! This root is the profile registry. The conversation types every
//! profile renders (`Role`, `Message`, `Effort`, `Limits`) are shared so
//! the executable's configuration and chat speak one vocabulary; each
//! profile decides what a value means for its template (Qwen3.8 has four
//! reasoning efforts, a profile whose template only switches thinking on
//! or off maps `off` to off and everything else to on). A profile is
//! selected by the SHA-256 of the artifact's `tokenizer.chat_template`,
//! never by architecture: a conversation is never interpreted with a
//! template the profile's fixtures did not verify.
const std = @import("std");
const sampling = @import("../sampling/root.zig");
const gguf = @import("../formats/gguf.zig");
const vocabulary = @import("../tokenizer/vocabulary.zig");
const bpe = @import("../tokenizer/bpe.zig");
pub const stream = @import("stream.zig");

pub const qwen38 = @import("qwen38.zig");
pub const qwen4 = @import("qwen4.zig");
pub const gemma4 = @import("gemma4.zig");
pub const gemma4_e = @import("gemma4_e.zig");
pub const muse_glimmer = @import("muse_glimmer.zig");
pub const inkling2 = @import("inkling2.zig");
/// Laya's input contract and calibration: a decision model, not a chat
/// template, so not in the registry below.
pub const laya = @import("laya.zig");
/// clef-flash's input contract: a decision model beside Laya.
pub const clef = @import("clef.zig");
/// The question shape and JSON text every decision model shares.
pub const decision = @import("decision.zig");

pub const Role = enum { system, developer, user, assistant, tool };
/// The reasoning control shared by every profile. Named after Qwen3.8's
/// levels because it was the first (its template folds `high` into
/// `xhigh`); profiles with fewer levels collapse them, and one without
/// `off` (Muse Glimmer) renders it as `low`.
pub const Effort = enum { off, low, medium, high, xhigh };

/// One assistant request to call a tool. `id` is host correlation data: a
/// model's native wire format need not carry it, so the host assigns it and
/// matches the later result back to the call with it. `arguments` is a
/// complete JSON object, normalized from native syntax at the profile
/// boundary; the agent still validates its fields against the tool it names.
pub const ToolCall = struct {
    id: u32,
    name: []const u8,
    arguments: []const u8,
    /// The profile read the call past a slip of the model's: a close it
    /// went on past without writing (`gemma4.parseTool`). For the logs.
    repaired: bool = false,
};

/// A tool the model may call, supplied to rendering: the name the model
/// emits, a human-readable description, and its parameter schema as a UTF-8
/// JSON object. All slices are borrowed only for the render call. A profile
/// serializes the definitions into its own tools block; the shared shape
/// carries no wire syntax.
pub const ToolDefinition = struct {
    name: []const u8,
    description: []const u8,
    parameters: []const u8,
};

/// An image attached to a user message: its merged token grid, so the
/// profile renders the family's markers with the right placeholder count.
/// The projector's feature rows replace those placeholders at prefill.
pub const ImageRef = struct { width_tokens: u32, height_tokens: u32 };

/// An audio clip attached to a user message: the rows its encoder gives,
/// which replace as many placeholders at prefill.
pub const AudioRef = struct { tokens: u32 };

pub const Message = struct {
    role: Role,
    content: []const u8,
    /// Images on a user message, rendered as marker tokens before the text.
    images: []const ImageRef = &.{},
    /// Clips on a user message, rendered after its images and before the
    /// text; only a profile with an `audio_placeholder` renders them.
    audio: []const AudioRef = &.{},
    /// Assistant reasoning, supplied separately and never extracted from
    /// `content`; profiles that keep no reasoning in history ignore it.
    reasoning_content: []const u8 = "",
    /// Calls the assistant requested, in execution order. Nonempty only on
    /// assistant messages; each is answered by exactly one later `.tool`
    /// message carrying the same `id`.
    tool_calls: []const ToolCall = &.{},
    /// For `role = .tool`, the host ID of the assistant call being answered.
    /// Null on every other role.
    tool_call_id: ?u32 = null,
};
pub const Limits = struct {
    messages: usize = 1024,
    input_bytes: usize = 1024 * 1024,
    output_bytes: usize = 2 * 1024 * 1024,
    /// Maximum tool definitions accepted by `render`.
    tools: usize = 64,
    /// Frame system, user, and tool content in the tokenizer's literal marks,
    /// so no control token can be spelled inside it. Every render that is
    /// encoded sets this (`Engine.render`); the fixtures compare unframed bytes.
    literal_marks: bool = false,
};

const literal_open = @import("../tokenizer/encode.zig").literal_open;
const literal_close = @import("../tokenizer/encode.zig").literal_close;

/// A render under construction, bounded by `Limits.output_bytes`. `add`
/// writes the template's own text; `addLiteral` writes content the
/// conversation supplied, framed when `Limits.literal_marks` asks for it.
pub const Builder = struct {
    alloc: std.mem.Allocator,
    limit: usize,
    literal: bool,
    bytes: std.ArrayList(u8) = .empty,

    pub fn init(alloc: std.mem.Allocator, limits: Limits) Builder {
        return .{ .alloc = alloc, .limit = limits.output_bytes, .literal = limits.literal_marks };
    }

    pub fn deinit(self: *Builder) void {
        self.bytes.deinit(self.alloc);
    }

    pub fn add(self: *Builder, text: []const u8) Error!void {
        if (text.len > self.limit - self.bytes.items.len) return error.LimitExceeded;
        try self.bytes.appendSlice(self.alloc, text);
    }

    /// Content as data. It must be UTF-8, which never holds a literal mark.
    pub fn addLiteral(self: *Builder, text: []const u8) Error!void {
        if (!std.unicode.utf8ValidateSlice(text)) return error.InvalidUtf8;
        if (!self.literal or text.len == 0) return self.add(text);
        if (text.len + 2 > self.limit - self.bytes.items.len) return error.LimitExceeded;
        try self.bytes.ensureUnusedCapacity(self.alloc, text.len + 2);
        self.bytes.appendAssumeCapacity(literal_open);
        self.bytes.appendSliceAssumeCapacity(text);
        self.bytes.appendAssumeCapacity(literal_close);
    }

    /// The finished render; the builder is left empty.
    pub fn toOwnedSlice(self: *Builder) Error![]u8 {
        return self.bytes.toOwnedSlice(self.alloc);
    }
};
pub const Error = std.mem.Allocator.Error || error{
    InvalidConversation,
    InvalidUtf8,
    UnsupportedContent,
    LimitExceeded,
};
/// Sampling overrides a caller states per option (command-line flags); null
/// leaves the profile's value in place.
pub const SamplingOverrides = sampling.Overrides;

/// How a checkpoint delimits its reasoning in the text it generates: the
/// marker that opens it (which the model may emit, or the prompt may have
/// already supplied) and the one that closes it. These describe the template;
/// streaming interpretation uses resolved IDs through `Profile.decoder`.
pub const Reasoning = struct { open: []const u8, close: []const u8 };

/// The template's control texts, as a module declares them: reasoning markers,
/// and — when the template defines native tool calling — the call brackets and
/// the body parser. `Profile.decoder` resolves the texts to token IDs.
pub const StreamMarkers = struct {
    open: []const u8,
    close: []const u8,
    open_suffix: []const u8 = "",
    tool_open: ?[]const u8 = null,
    tool_close: ?[]const u8 = null,
    tool_parse: ?stream.ParseTool = null,
    tool_unparsed: stream.Tool.Unparsed = .text,
    /// Explains a body `tool_parse` refused (`stream.Tool.diagnose`).
    tool_diagnose: ?stream.Diagnose = null,
    /// The one-line syntax reminder a cut call carries (`stream.Tool.cut_hint`).
    tool_cut_hint: []const u8 = "",
    /// The message-header grammar's control texts (`stream.Channel`);
    /// `tool_parse` then reads a tool body. Replaces the bracket grammar.
    channel: ?struct { start: []const u8, message: []const u8, eom: []const u8, thinking: ?[]const u8 = null, tool: ?[]const u8 = null } = null,
    /// The text the history renders between trimmed reasoning and `close`,
    /// and after `close` (`stream.Markers.close_lead`); each must encode to
    /// one token, or a cut forces `close` alone.
    close_lead: []const u8 = "",
    close_trail: []const u8 = "",
};

/// The profiles the tree implements. Each tag names a module with the same
/// surface: `template_sha256`, `template_aliases`, `render`, `prefix`,
/// `samplingDefaults`, `efforts`, `stop_tokens`, `bos_token`, `reasoning`,
/// `stream_markers`, `image_placeholder`, `audio_placeholder` (optional,
/// read with `@hasDecl`), `generation_prompts`, `rewritesTurn`. Add a
/// profile by adding its tag and module here; nothing else in the tree lists
/// them.
pub const Profile = enum {
    qwen38,
    qwen4,
    gemma4,
    gemma4_e,
    muse_glimmer,
    inkling2,

    /// Resolve control tokens against this artifact once per completion.
    /// The profile supplies the non-special header suffix separately. The
    /// completion starts in reasoning only where `prompt`, the tokens about
    /// to be fed, ends inside an open channel (`stream.opensInReasoning`).
    pub fn decoder(self: Profile, alloc: std.mem.Allocator, vocab: *const vocabulary.Vocabulary, effort: Effort, prompt: []const u32) !stream.Decoder {
        return switch (self) {
            inline else => |p| blk: {
                const m = p.module().stream_markers;
                var markers: stream.Markers = .{
                    .open = vocab.tokenId(m.open) orelse return error.MissingReasoningToken,
                    .close = vocab.tokenId(m.close) orelse return error.MissingReasoningToken,
                    .open_suffix = m.open_suffix,
                    .tokens = vocab.tokens,
                    .close_lead = try singleToken(alloc, vocab, m.close_lead),
                    .close_trail = try singleToken(alloc, vocab, m.close_trail),
                };
                if (m.tool_open) |open_text| {
                    markers.tool = .{
                        .open = vocab.tokenId(open_text) orelse return error.MissingToolToken,
                        .close = vocab.tokenId(m.tool_close.?) orelse return error.MissingToolToken,
                        .parse = m.tool_parse.?,
                        .unparsed = m.tool_unparsed,
                        .diagnose = m.tool_diagnose,
                        .cut_hint = m.tool_cut_hint,
                    };
                }
                if (m.channel) |c| {
                    markers.channel = .{
                        .start = vocab.tokenId(c.start) orelse return error.MissingReasoningToken,
                        .message = vocab.tokenId(c.message) orelse return error.MissingReasoningToken,
                        .eom = vocab.tokenId(c.eom) orelse return error.MissingReasoningToken,
                        .parse = m.tool_parse,
                        .diagnose = m.tool_diagnose,
                        .cut_hint = m.tool_cut_hint,
                        .thinking = if (c.thinking) |t| vocab.tokenId(t) orelse return error.MissingReasoningToken else null,
                        .tool = if (c.tool) |t| vocab.tokenId(t) orelse return error.MissingToolToken else null,
                    };
                }
                break :blk stream.Decoder.init(alloc, markers, effort != .off and stream.opensInReasoning(markers, prompt));
            },
        };
    }

    /// The one token `text` encodes to, or null when it is empty or takes
    /// more than one.
    fn singleToken(alloc: std.mem.Allocator, vocab: *const vocabulary.Vocabulary, text: []const u8) !?u32 {
        if (text.len == 0) return null;
        const ids = bpe.encodePiece(alloc, vocab, text, .{}) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return null,
        };
        defer alloc.free(ids);
        return if (ids.len == 1) ids[0] else null;
    }

    /// The module behind a tag, for `inline` dispatch below.
    fn module(comptime self: Profile) type {
        return switch (self) {
            .qwen38 => qwen38,
            .qwen4 => qwen4,
            .gemma4 => gemma4,
            .gemma4_e => gemma4_e,
            .muse_glimmer => muse_glimmer,
            .inkling2 => inkling2,
        };
    }

    /// The lowercase hex SHA-256 of the GGUF template the profile implements.
    pub fn templateSha256(self: Profile) []const u8 {
        return switch (self) {
            inline else => |p| p.module().template_sha256,
        };
    }

    /// Digests of other template revisions the profile accepts; the change
    /// that adds one carries the evidence that it renders the fixtures identically.
    pub fn templateAliases(self: Profile) []const []const u8 {
        return switch (self) {
            inline else => |p| &p.module().template_aliases,
        };
    }

    /// Renders a completion-ready conversation (ending with a user message or
    /// a completed tool-result group) with optional tool definitions. Caller
    /// owns the result.
    pub fn render(self: Profile, alloc: std.mem.Allocator, messages: []const Message, tools: []const ToolDefinition, effort: Effort, limits: Limits) Error![]u8 {
        return switch (self) {
            inline else => |p| p.module().render(alloc, messages, tools, effort, limits),
        };
    }

    /// The bytes every rendering of a conversation that starts with these
    /// system messages (and tools) begins with, without a generation prompt:
    /// what a session primes with before the first user message. Each
    /// profile pins it as a byte prefix of its `render`.
    pub fn prefix(self: Profile, alloc: std.mem.Allocator, messages: []const Message, tools: []const ToolDefinition, effort: Effort, limits: Limits) Error![]u8 {
        return switch (self) {
            inline else => |p| p.module().prefix(alloc, messages, tools, effort, limits),
        };
    }

    /// The checkpoint's official sampler settings for a reasoning mode.
    pub fn samplingDefaults(self: Profile, effort: Effort) sampling.Options {
        return switch (self) {
            inline else => |p| p.module().samplingDefaults(effort),
        };
    }

    /// The efforts that render distinctly, lowest first: what a chooser
    /// offers and Ctrl-T cycles. Any other value still renders (collapsed).
    pub fn efforts(self: Profile) []const Effort {
        return switch (self) {
            inline else => |p| &p.module().efforts,
        };
    }

    /// The supported effort nearest `wanted`: itself, else the next one up,
    /// else the highest.
    pub fn nearestEffort(self: Profile, wanted: Effort) Effort {
        const levels = self.efforts();
        for (levels) |e| if (@backingInt(e) >= @backingInt(wanted)) return e;
        return levels[levels.len - 1];
    }

    /// The mode's defaults with the caller's overrides applied per option.
    pub fn samplingOptions(self: Profile, effort: Effort, overrides: SamplingOverrides) sampling.Options {
        return self.samplingDefaults(effort).override(overrides);
    }

    /// The texts of the tokens that end a turn under this template; the
    /// engine resolves them to ids in the artifact's vocabulary at load.
    pub fn stopTokens(self: Profile) []const []const u8 {
        return switch (self) {
            inline else => |p| &p.module().stop_tokens,
        };
    }

    /// The placeholder token an image span repeats in a rendered prompt
    /// (the engine overwrites those rows with projector features), or null
    /// for a profile that renders no images.
    pub fn imagePlaceholder(self: Profile) ?[]const u8 {
        return switch (self) {
            inline else => |p| p.module().image_placeholder,
        };
    }

    /// The placeholder token an audio span repeats, or null for a profile
    /// that renders no audio (it would drop a message's clips).
    pub fn audioPlaceholder(self: Profile) ?[]const u8 {
        return switch (self) {
            inline else => |p| if (@hasDecl(p.module(), "audio_placeholder")) p.module().audio_placeholder else null,
        };
    }

    /// The token a raw text (no template) starts with, or null: the template's
    /// opening token, which the encoder never adds.
    pub fn bosToken(self: Profile) ?[]const u8 {
        return switch (self) {
            inline else => |p| p.module().bos_token,
        };
    }

    /// The reasoning markers of generated text under this template.
    pub fn reasoning(self: Profile) Reasoning {
        return switch (self) {
            inline else => |p| p.module().reasoning,
        };
    }

    /// Where `full`, a render, stops being conversation and becomes the
    /// generation prompt: the next turn's render starts with `full[0..end]`
    /// whatever the template does to the model's turn. `full.len` when the
    /// render ends with none (a turn left open after tool results). Every
    /// generation prompt begins with a control token, so the two sides of
    /// the cut encode as the whole does.
    pub fn promptEnd(self: Profile, full: []const u8) usize {
        return switch (self) {
            inline else => |p| for (p.module().generation_prompts) |g| {
                if (std.mem.endsWith(u8, full, g)) break full.len - g.len;
            } else full.len,
        };
    }

    /// Whether, at this effort, the history render of a generated answer
    /// differs from the text its generation consumed: then no state saved at
    /// an answer's end is ever a prefix of the next turn's render.
    pub fn rewritesTurn(self: Profile, effort: Effort) bool {
        return switch (self) {
            inline else => |p| p.module().rewritesTurn(effort),
        };
    }
};

/// The profile pinned to a template digest (lowercase hex), or null.
pub fn forTemplate(sha256_hex: []const u8) ?Profile {
    inline for (comptime std.enums.values(Profile)) |p| {
        if (std.mem.eql(u8, sha256_hex, p.templateSha256())) return p;
        for (p.templateAliases()) |alias| if (std.mem.eql(u8, sha256_hex, alias)) return p;
    }
    return null;
}

/// The profile for an artifact's `tokenizer.chat_template`, or null when
/// the key is absent or no profile implements that exact template. Reads
/// the header only, so `nuclis tokenize` can ask without building a model.
pub fn forDocument(document: gguf.Document) ?Profile {
    const template = document.string("tokenizer.chat_template") orelse return null;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(template, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    return forTemplate(&hex);
}

/// The number of leading system/developer messages, which profiles merge or
/// fold into a system turn. `validate` has already rejected a system or
/// developer message after the first non-prefix one.
pub fn leadingSystemCount(messages: []const Message) usize {
    var count: usize = 0;
    for (messages) |message| switch (message.role) {
        .system, .developer => count += 1,
        else => break,
    };
    return count;
}

/// Validates a conversation and its tool definitions without rendering. Every
/// profile calls this before its own template-specific checks, so the shared
/// rules cannot drift: bounds, UTF-8, reasoning placement, the system/developer
/// prefix, and the structure of assistant calls and tool results.
///
/// Tool history is checked as a sequence of *groups*, one per assistant message
/// with calls. Inside a group results must answer the pending calls in
/// execution order, matched by host ID; between groups nothing may interleave.
/// Orphans, duplicates, missing results, and out-of-order matches are rejected.
/// A completion-ready conversation ends with a user message or a fully answered
/// group. The allocator is scratch for JSON validation only; `render` passes
/// its own.
pub fn validate(alloc: std.mem.Allocator, messages: []const Message, tools: []const ToolDefinition, limits: Limits) Error!void {
    if (messages.len == 0) return error.InvalidConversation;
    if (messages.len > limits.messages) return error.LimitExceeded;
    if (tools.len > limits.tools) return error.LimitExceeded;

    var input_bytes: usize = 0;
    for (tools, 0..) |tool, i| {
        input_bytes = try countBytes(input_bytes, limits.input_bytes, &.{ tool.name, tool.description, tool.parameters });
        if (tool.name.len == 0) return error.InvalidConversation;
        for (tools[0..i]) |other| {
            if (std.mem.eql(u8, other.name, tool.name)) return error.InvalidConversation;
        }
        if (!std.unicode.utf8ValidateSlice(tool.name) or !std.unicode.utf8ValidateSlice(tool.description)) return error.InvalidUtf8;
        if (!try isJsonObject(alloc, tool.parameters)) return error.InvalidConversation;
    }

    // The calls of the most recent assistant message, and how many of them a
    // `.tool` message has answered so far.
    var pending: []const ToolCall = &.{};
    var answered: usize = 0;
    var in_prefix = true;
    var last: Role = undefined;
    for (messages) |message| {
        input_bytes = try countBytes(input_bytes, limits.input_bytes, &.{ message.content, message.reasoning_content });
        if (!std.unicode.utf8ValidateSlice(message.content) or !std.unicode.utf8ValidateSlice(message.reasoning_content)) return error.InvalidUtf8;
        if (message.role != .assistant and message.reasoning_content.len != 0) return error.UnsupportedContent;
        // System/developer messages may only lead; `in_prefix` flips on the
        // first other role and never returns.
        if (message.role == .system or message.role == .developer) {
            if (!in_prefix) return error.InvalidConversation;
        } else in_prefix = false;

        switch (message.role) {
            .system, .developer => {
                if (message.tool_calls.len != 0 or message.tool_call_id != null) return error.InvalidConversation;
            },
            .user => {
                if (message.tool_calls.len != 0 or message.tool_call_id != null) return error.InvalidConversation;
                if (pending.len != 0) return error.InvalidConversation; // unanswered calls
            },
            .assistant => {
                if (message.tool_call_id != null) return error.InvalidConversation;
                if (pending.len != 0) return error.InvalidConversation; // previous group unanswered
                for (message.tool_calls, 0..) |call, i| {
                    input_bytes = try countBytes(input_bytes, limits.input_bytes, &.{ call.name, call.arguments });
                    if (call.name.len == 0) return error.InvalidConversation;
                    if (!std.unicode.utf8ValidateSlice(call.name)) return error.InvalidUtf8;
                    if (!try isJsonObject(alloc, call.arguments)) return error.InvalidConversation;
                    for (message.tool_calls[0..i]) |other| {
                        if (other.id == call.id) return error.InvalidConversation; // duplicate call ID
                    }
                }
                pending = message.tool_calls;
                answered = 0;
            },
            .tool => {
                if (message.tool_calls.len != 0) return error.InvalidConversation;
                const id = message.tool_call_id orelse return error.InvalidConversation; // orphan result
                if (pending.len == 0 or answered >= pending.len) return error.InvalidConversation; // orphan or duplicate
                if (pending[answered].id != id) return error.InvalidConversation; // out of order
                answered += 1;
                if (answered == pending.len) {
                    pending = &.{};
                    answered = 0;
                }
            },
        }
        last = message.role;
    }
    if (pending.len != 0) return error.InvalidConversation; // missing results
    if (last != .user and last != .tool) return error.InvalidConversation;
}

fn countBytes(total: usize, limit: usize, parts: []const []const u8) Error!usize {
    var used = total;
    for (parts) |part| {
        if (part.len > limit - used) return error.LimitExceeded;
        used += part.len;
    }
    return used;
}

/// Whether `text` is exactly one JSON object (a schema or a call's arguments).
/// Syntax errors and truncation are a structural failure, not an I/O error;
/// deep nesting can still exhaust the scratch allocator.
fn isJsonObject(alloc: std.mem.Allocator, text: []const u8) Error!bool {
    var scanner = std.json.Scanner.initCompleteInput(alloc, text);
    defer scanner.deinit();
    const first = (try nextJson(&scanner)) orelse return false;
    if (first != .object_begin) return false;
    while (true) {
        const token = (try nextJson(&scanner)) orelse return false;
        if (token == .end_of_document) return true;
    }
}

/// The next JSON token, or null for malformed or truncated input. Only a real
/// end-of-document token marks a complete value.
fn nextJson(scanner: *std.json.Scanner) Error!?std.json.Token {
    return scanner.next() catch |err| switch (err) {
        error.SyntaxError, error.UnexpectedEndOfInput => return null,
        error.OutOfMemory => error.OutOfMemory,
        error.BufferUnderrun => unreachable,
    };
}

test "profiles are selected by template digest" {
    try std.testing.expectEqual(Profile.qwen38, forTemplate(qwen38.template_sha256).?);
    try std.testing.expectEqual(Profile.qwen4, forTemplate(qwen4.template_sha256).?);
    try std.testing.expectEqual(Profile.gemma4, forTemplate(gemma4.template_sha256).?);
    try std.testing.expectEqual(Profile.gemma4_e, forTemplate(gemma4_e.template_sha256).?);
    try std.testing.expectEqual(Profile.muse_glimmer, forTemplate(muse_glimmer.template_sha256).?);
    try std.testing.expect(forTemplate("") == null);
    try std.testing.expect(forTemplate("0000000000000000000000000000000000000000000000000000000000000000") == null);
    try std.testing.expectEqualStrings(qwen38.template_sha256, Profile.qwen38.templateSha256());
    // An alias selects the profile as the pinned digest does.
    for (gemma4.template_aliases) |alias| try std.testing.expectEqual(Profile.gemma4, forTemplate(alias).?);
    try std.testing.expectEqual(@as(usize, 0), Profile.qwen38.templateAliases().len);
}

test "profile dispatch reaches the module's defaults and renderer" {
    try std.testing.expectEqual(qwen38.samplingDefaults(.off), Profile.qwen38.samplingDefaults(.off));
    try std.testing.expectEqual(qwen38.samplingDefaults(.low).override(.{ .top_k = 3 }), Profile.qwen38.samplingOptions(.low, .{ .top_k = 3 }));
    const text = try Profile.qwen38.render(std.testing.allocator, &.{.{ .role = .user, .content = "hi" }}, &.{}, .off, .{});
    defer std.testing.allocator.free(text);
    const direct = try qwen38.render(std.testing.allocator, &.{.{ .role = .user, .content = "hi" }}, &.{}, .off, .{});
    defer std.testing.allocator.free(direct);
    try std.testing.expectEqualStrings(direct, text);
}

test "every profile names at least one stop token and both reasoning markers" {
    for (std.enums.values(Profile)) |p| {
        try std.testing.expect(p.stopTokens().len >= 1);
        try std.testing.expect(p.reasoning().open.len > 0 and p.reasoning().close.len > 0);
    }
    try std.testing.expectEqualStrings("<|im_end|>", Profile.qwen38.stopTokens()[0]);
    try std.testing.expectEqualStrings("<turn|>", Profile.gemma4.stopTokens()[0]);
    try std.testing.expectEqualStrings("<|tool_response>", Profile.gemma4.stopTokens()[2]);
    try std.testing.expectEqualStrings("<|eot|>", Profile.muse_glimmer.stopTokens()[0]);
    try std.testing.expectEqualStrings("<|eom|>", Profile.muse_glimmer.reasoning().close);
    try std.testing.expectEqualStrings("</think>", Profile.qwen38.reasoning().close);
    try std.testing.expectEqualStrings("<channel|>", Profile.gemma4.reasoning().close);
}

test "every profile offers its distinct efforts in order, and the nearest is supported" {
    inline for (@typeInfo(Profile).@"enum".field_values) |value| {
        const p: Profile = @fromBackingInt(@intCast(value));
        const levels = p.efforts();
        try std.testing.expect(levels.len >= 1);
        for (levels[1..], levels[0 .. levels.len - 1]) |later, earlier| try std.testing.expect(@backingInt(later) > @backingInt(earlier));
        inline for (@typeInfo(Effort).@"enum".field_values) |e| {
            const nearest = p.nearestEffort(@fromBackingInt(@intCast(e)));
            try std.testing.expect(std.mem.indexOfScalar(Effort, levels, nearest) != null);
        }
    }
    try std.testing.expectEqual(Effort.xhigh, Profile.qwen38.nearestEffort(.high));
    try std.testing.expectEqual(Effort.high, Profile.qwen4.nearestEffort(.medium));
    try std.testing.expectEqual(Effort.low, Profile.muse_glimmer.nearestEffort(.off));
    try std.testing.expectEqual(Effort.medium, Profile.gemma4.nearestEffort(.xhigh));
}

test "a next turn starts with the prompt end; with the generated text only when the turn is not rewritten" {
    const alloc = std.testing.allocator;
    const system: Message = .{ .role = .system, .content = "Be brief." };
    const user: Message = .{ .role = .user, .content = "Hi" };
    const more: Message = .{ .role = .user, .content = "More" };
    const call_step: Message = .{ .role = .assistant, .content = "", .reasoning_content = "Look.", .tool_calls = &.{read_call} };
    const result: Message = .{ .role = .tool, .content = "contents", .tool_call_id = read_call.id };
    // Text before a call, which Gemma renders after its results.
    const said_step: Message = .{ .role = .assistant, .content = "Let me look.", .tool_calls = &.{read_call} };
    // Each answer as the model writes it after the generation prompt, and
    // the conversation it answers.
    const Case = struct { profile: Profile, effort: Effort, generated: []const u8, reasoning: []const u8 = "", tools: bool = false, said: bool = false };
    const gemma_thought = "<|channel>thought\nPlan.\n<channel|>Done.";
    const cases = [_]Case{
        .{ .profile = .qwen38, .effort = .off, .generated = "Done." },
        .{ .profile = .qwen38, .effort = .low, .generated = "Plan.\n</think>\n\nDone.", .reasoning = "Plan." },
        .{ .profile = .qwen4, .effort = .off, .generated = "Done." },
        .{ .profile = .qwen4, .effort = .high, .generated = "Plan.</think>Done.", .reasoning = "Plan." },
        .{ .profile = .qwen4, .effort = .low, .generated = "Plan.</think>Done.", .reasoning = "Plan.", .tools = true },
        .{ .profile = .gemma4, .effort = .off, .generated = "Done." },
        .{ .profile = .gemma4, .effort = .medium, .generated = gemma_thought, .reasoning = "Plan." },
        .{ .profile = .gemma4, .effort = .medium, .generated = "Plan.\n<channel|>Done.", .reasoning = "Plan.", .tools = true },
        .{ .profile = .gemma4_e, .effort = .off, .generated = "Done." },
        .{ .profile = .gemma4_e, .effort = .off, .generated = "Done.", .tools = true, .said = true },
        .{ .profile = .gemma4, .effort = .off, .generated = "Done.", .tools = true, .said = true },
        .{ .profile = .gemma4_e, .effort = .medium, .generated = gemma_thought, .reasoning = "Plan." },
        .{ .profile = .muse_glimmer, .effort = .low, .generated = " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>Done.", .reasoning = "Plan." },
        .{ .profile = .inkling2, .effort = .off, .generated = "<|message_model|><|content_text|>Done.<|end_message|>" },
        .{ .profile = .inkling2, .effort = .high, .generated = "<|message_model|><|content_thinking|>Plan.<|end_message|><|message_model|><|content_text|>Done.<|end_message|>", .reasoning = "Plan.", .tools = true },
    };
    for (cases) |case| {
        const reply: Message = .{ .role = .assistant, .content = "Done.", .reasoning_content = case.reasoning };
        const step = if (case.said) said_step else call_step;
        const asked: []const Message = if (case.tools) &.{ system, user, step, result } else &.{ system, user };
        const next_messages: []const Message = if (case.tools) &.{ system, user, step, result, reply, more } else &.{ system, user, reply, more };
        const first = try case.profile.render(alloc, asked, &.{}, case.effort, .{});
        defer alloc.free(first);
        const consumed = try std.mem.concat(alloc, u8, &.{ first, case.generated });
        defer alloc.free(consumed);
        const next = try case.profile.render(alloc, next_messages, &.{}, case.effort, .{});
        defer alloc.free(next);
        const end = case.profile.promptEnd(first);
        errdefer std.debug.print("{t} at {t}, tools {}\n", .{ case.profile, case.effort, case.tools });
        // Inkling 2's template has no generation prompt.
        if (case.profile == .inkling2) try std.testing.expectEqual(first.len, end) else try std.testing.expect(end < first.len);
        try std.testing.expect(std.mem.startsWith(u8, next, first[0..end]));
        // Text before a call closes the turn after its results, which
        // history does not: rewritten at any effort, so the next turn
        // continues from the mark.
        const kept = !case.said and !case.profile.rewritesTurn(case.effort);
        try std.testing.expectEqual(kept, std.mem.startsWith(u8, next, consumed));
    }
    // Results that leave the turn open with thinking off end with no prompt.
    const open = try Profile.gemma4.render(alloc, &.{ system, user, call_step, result }, &.{}, .off, .{});
    defer alloc.free(open);
    try std.testing.expectEqual(open.len, Profile.gemma4.promptEnd(open));
}

test "a raw text's BOS is the template's opening token" {
    try std.testing.expect(Profile.qwen38.bosToken() == null);
    try std.testing.expectEqualStrings("<bos>", Profile.gemma4.bosToken().?);
    try std.testing.expectEqualStrings("<|begin_of_text|>", Profile.muse_glimmer.bosToken().?);
    // Each rendering opens with the same token, so text and chat agree.
    for ([_]Profile{ .gemma4, .muse_glimmer }) |p| {
        const rendered = try p.render(std.testing.allocator, &.{.{ .role = .user, .content = "hi" }}, &.{}, .off, .{});
        defer std.testing.allocator.free(rendered);
        try std.testing.expect(std.mem.startsWith(u8, rendered, p.bosToken().?));
    }
}

const user_message: Message = .{ .role = .user, .content = "hi" };
const read_call: ToolCall = .{ .id = 7, .name = "read_file", .arguments = "{\"path\":\"a\"}" };

test "structurally valid tool history validates and both profiles render it natively" {
    const alloc = std.testing.allocator;
    const history = [_]Message{
        .{ .role = .user, .content = "read a" },
        .{ .role = .assistant, .content = "looking", .tool_calls = &.{read_call} },
        .{ .role = .tool, .content = "contents", .tool_call_id = read_call.id },
    };
    try validate(alloc, &history, &.{}, .{});
    const qwen = try qwen38.render(alloc, &history, &.{}, .off, .{});
    defer alloc.free(qwen);
    try std.testing.expect(std.mem.indexOf(u8, qwen, "<function=read_file>") != null);
    const gemma = try gemma4.render(alloc, &history, &.{}, .medium, .{});
    defer alloc.free(gemma);
    try std.testing.expect(std.mem.indexOf(u8, gemma, "<|tool_call>call:read_file{path:<|\"|>a<|\"|>}<tool_call|>") != null);

    const tool = ToolDefinition{ .name = "read_file", .description = "Read a file.", .parameters = "{\"type\":\"object\"}" };
    try validate(alloc, &.{user_message}, &.{tool}, .{});
    const qwen_tools = try qwen38.render(alloc, &.{user_message}, &.{tool}, .off, .{});
    defer alloc.free(qwen_tools);
    try std.testing.expect(std.mem.indexOf(u8, qwen_tools, "<tools>") != null);
    const gemma_tools = try gemma4.render(alloc, &.{user_message}, &.{tool}, .medium, .{});
    defer alloc.free(gemma_tools);
    try std.testing.expect(std.mem.indexOf(u8, gemma_tools, "<|tool>declaration:read_file{") != null);
}

test "tool results answer the pending calls in order and may end a conversation" {
    const alloc = std.testing.allocator;
    const calls = [_]ToolCall{
        .{ .id = 1, .name = "read_file", .arguments = "{}" },
        .{ .id = 2, .name = "glob", .arguments = "{\"pattern\":\"*.zig\"}" },
    };
    const answered = [_]Message{
        .{ .role = .user, .content = "go" },
        .{ .role = .assistant, .content = "thinking", .tool_calls = &calls },
        .{ .role = .tool, .content = "a", .tool_call_id = 1 },
        .{ .role = .tool, .content = "b", .tool_call_id = 2 },
    };
    try validate(alloc, &answered, &.{}, .{});
    const continued = [_]Message{
        .{ .role = .user, .content = "go" },
        .{ .role = .assistant, .content = "thinking", .tool_calls = &calls },
        .{ .role = .tool, .content = "a", .tool_call_id = 1 },
        .{ .role = .tool, .content = "b", .tool_call_id = 2 },
        .{ .role = .user, .content = "next" },
    };
    try validate(alloc, &continued, &.{}, .{});
}

test "invalid tool history is rejected before rendering" {
    const alloc = std.testing.allocator;
    const call = ToolCall{ .id = 1, .name = "read_file", .arguments = "{}" };
    const two = [_]ToolCall{ call, .{ .id = 2, .name = "glob", .arguments = "{}" } };
    const assistant: Message = .{ .role = .assistant, .content = "", .tool_calls = &.{call} };
    const assistant2: Message = .{ .role = .assistant, .content = "", .tool_calls = &two };
    const result: Message = .{ .role = .tool, .content = "x", .tool_call_id = 1 };

    // Orphan result: nothing pending.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, result }, &.{}, .{}));
    // Duplicate result: the group is already complete.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, assistant, result, result }, &.{}, .{}));
    // Missing result: a user message arrives before the group completes.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, assistant, user_message }, &.{}, .{}));
    // Missing result at the end (a conversation may not end on the assistant).
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, assistant }, &.{}, .{}));
    // Out of order: the second pending call is answered first.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, assistant2, .{ .role = .tool, .content = "x", .tool_call_id = 2 } }, &.{}, .{}));
    // A tool result must carry the pending call's ID.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, assistant, .{ .role = .tool, .content = "x" } }, &.{}, .{}));
    // Duplicate call IDs within one assistant message.
    const dup = [_]ToolCall{ call, .{ .id = 1, .name = "glob", .arguments = "{}" } };
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, .{ .role = .assistant, .content = "", .tool_calls = &dup } }, &.{}, .{}));
    // Only a `.tool` message carries a correlation ID.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{.{ .role = .user, .content = "x", .tool_call_id = 1 }}, &.{}, .{}));
    // Calls are only for the assistant.
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{.{ .role = .user, .content = "x", .tool_calls = &.{call} }}, &.{}, .{}));
}

test "tool arguments and schemas must be JSON objects" {
    const alloc = std.testing.allocator;
    const bad_array = Message{ .role = .assistant, .content = "", .tool_calls = &.{.{ .id = 1, .name = "x", .arguments = "[]" }} };
    const bad_truncated = Message{ .role = .assistant, .content = "", .tool_calls = &.{.{ .id = 1, .name = "x", .arguments = "{" }} };
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, bad_array }, &.{}, .{}));
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{ user_message, bad_truncated }, &.{}, .{}));
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{user_message}, &.{.{ .name = "x", .description = "d", .parameters = "\"str\"" }}, .{}));
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{user_message}, &.{.{ .name = "", .description = "d", .parameters = "{}" }}, .{}));
    const a = ToolDefinition{ .name = "dup", .description = "a", .parameters = "{}" };
    const b = ToolDefinition{ .name = "dup", .description = "b", .parameters = "{}" };
    try std.testing.expectError(error.InvalidConversation, validate(alloc, &.{user_message}, &.{ a, b }, .{}));
}

test "tool inputs honor the message, byte, and tool-count limits" {
    const alloc = std.testing.allocator;
    const tool = ToolDefinition{ .name = "x", .description = "d", .parameters = "{}" };
    try std.testing.expectError(error.LimitExceeded, validate(alloc, &.{user_message}, &.{ tool, tool }, .{ .tools = 1 }));
    try std.testing.expectError(error.LimitExceeded, validate(alloc, &.{user_message}, &.{tool}, .{ .input_bytes = 1 }));
    try std.testing.expectError(error.LimitExceeded, validate(alloc, &.{user_message}, &.{}, .{ .messages = 0 }));
    try std.testing.expectError(error.LimitExceeded, validate(alloc, &.{ user_message, .{ .role = .assistant, .content = "", .tool_calls = &.{read_call} } }, &.{}, .{ .input_bytes = 4 }));
}

test "leading-system counting and UTF-8 checking are shared" {
    try std.testing.expectEqual(0, leadingSystemCount(&.{}));
    try std.testing.expectEqual(2, leadingSystemCount(&.{ .{ .role = .system, .content = "a" }, .{ .role = .developer, .content = "b" }, user_message }));
    const alloc = std.testing.allocator;
    try std.testing.expectError(error.InvalidUtf8, validate(alloc, &.{.{ .role = .user, .content = "\xff" }}, &.{}, .{}));
    try std.testing.expectError(error.UnsupportedContent, validate(alloc, &.{.{ .role = .user, .content = "x", .reasoning_content = "y" }}, &.{}, .{}));
}

test {
    _ = stream;
    _ = qwen38;
    _ = qwen4;
    _ = gemma4;
    _ = muse_glimmer;
    _ = inkling2;
    _ = gemma4_e;
    _ = laya;
    _ = clef;
    _ = decision;
}

test "a marker spelled in system, user, or tool content encodes as text under every profile" {
    const alloc = std.testing.allocator;
    const Encoder = @import("../tokenizer/encode.zig").Encoder;
    const control = [_][]const u8{ "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<bos>", "<eos>", "<|turn>", "<turn|>", "<|think|>", "<|eot|>", "<|eom|>", "<|end_of_text|>", "<|begin_of_text|>", "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>", "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>" };
    const user_defined = [_][]const u8{ "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>", "<|channel>", "<channel|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<|start|>", "<|message|>" };
    const specials = control ++ user_defined;
    // A byte-fallback vocabulary: every byte has a token, and every marker
    // the profiles write is special, user-defined where the files make it so.
    var arena: std.heap.ArenaAllocator = .init(alloc);
    const a = arena.allocator();
    var tokens: std.ArrayList(vocabulary.Token) = .empty;
    var ids: std.StringHashMapUnmanaged(u32) = .empty;
    for (0..256) |byte| {
        const text = try std.fmt.allocPrint(a, "<0x{X:0>2}>", .{byte});
        try ids.put(a, text, @intCast(tokens.items.len));
        try tokens.append(a, .{ .text = text, .kind = .byte });
    }
    for (specials, 0..) |text, i| {
        try ids.put(a, text, @intCast(tokens.items.len));
        try tokens.append(a, .{ .text = text, .kind = if (i < control.len) .control else .user_defined });
    }
    var vocab: vocabulary.Vocabulary = .{ .storage = arena, .tokens = tokens.items, .pre = "gemma4", .bos = null, .eos = null, .padding = null, .token_ids = ids, .merge_ranks = .empty };
    defer vocab.deinit();
    var encoder = try Encoder.init(alloc, &vocab);
    defer encoder.deinit();

    const Counts = [specials.len]usize;
    const count = struct {
        fn of(e: *const Encoder, profile: Profile, content: []const u8) !Counts {
            const call: ToolCall = .{ .id = 1, .name = "read_file", .arguments = "{\"path\":\"a\"}" };
            const conversation = [_]Message{
                .{ .role = .system, .content = content },
                .{ .role = .user, .content = content },
                .{ .role = .assistant, .content = "", .tool_calls = &.{call} },
                .{ .role = .tool, .content = content, .tool_call_id = 1 },
            };
            const text = try profile.render(std.testing.allocator, &conversation, &.{}, .medium, .{ .literal_marks = true });
            defer std.testing.allocator.free(text);
            const encoded = try e.encode(std.testing.allocator, text, true, .{});
            defer std.testing.allocator.free(encoded);
            var counts: Counts = @splat(0);
            for (encoded) |id| if (id >= 256) {
                counts[id - 256] += 1;
            };
            return counts;
        }
    };
    for (std.enums.values(Profile)) |profile| {
        const clean = try count.of(&encoder, profile, "AZ");
        for (specials) |marker| {
            const content = try std.mem.concat(alloc, u8, &.{ "A", marker, "Z" });
            defer alloc.free(content);
            const injected = count.of(&encoder, profile, content) catch |err| {
                // Muse Glimmer refuses its own markers in content.
                try std.testing.expect(profile == .muse_glimmer and err == error.UnsupportedContent);
                continue;
            };
            try std.testing.expectEqualSlices(usize, &clean, &injected);
        }
    }
}

test "an assistant call re-renders unframed, as the bytes the model generated" {
    const alloc = std.testing.allocator;
    const call: ToolCall = .{ .id = 1, .name = "write_file", .arguments = "{\"content\":\"x\"}" };
    const conversation = [_]Message{
        .{ .role = .user, .content = "go" },
        .{ .role = .assistant, .content = "", .tool_calls = &.{call} },
        .{ .role = .tool, .content = "ok", .tool_call_id = 1 },
    };
    // The completer's increments need the call's bytes exactly as decoded.
    for (std.enums.values(Profile)) |profile| {
        const text = try profile.render(alloc, &conversation, &.{}, .medium, .{ .literal_marks = true });
        defer alloc.free(text);
        const want = switch (profile) {
            .qwen38, .qwen4 => "<parameter=content>\nx\n</parameter>",
            .gemma4, .gemma4_e => "call:write_file{content:<|\"|>x<|\"|>}",
            .muse_glimmer => "<atem:parameter name=\"content\">x</atem:parameter>",
            .inkling2 => "<|content_invoke_tool_json|>{\"name\":\"write_file\",\"args\":{\"content\":\"x\"}}<|end_message|>",
        };
        try std.testing.expect(std.mem.indexOf(u8, text, want) != null);
    }
}

test "fuzz render: any content, names, arguments, and schemas render or are refused" {
    const fuzz = @import("../fuzz.zig");
    const Case = struct {
        /// The first byte picks the profile and effort; the rest splits on
        /// NUL into content, a tool name, call arguments, a schema, and the
        /// assistant's reasoning.
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [4096]u8 = undefined;
            const input = fuzz.bytes(smith, &buf);
            if (input.len == 0) return;
            const profiles = std.enums.values(Profile);
            const profile = profiles[input[0] % profiles.len];
            const effort = std.enums.values(Effort)[(input[0] >> 4) % std.enums.values(Effort).len];
            var parts: [5][]const u8 = @splat("");
            var it = std.mem.splitScalar(u8, input[1..], 0);
            for (&parts) |*part| part.* = it.next() orelse break;
            const call: ToolCall = .{ .id = 1, .name = parts[1], .arguments = parts[2] };
            const tools = [_]ToolDefinition{.{ .name = parts[1], .description = parts[0], .parameters = parts[3] }};
            const conversation = [_]Message{
                .{ .role = .system, .content = parts[0] },
                .{ .role = .user, .content = parts[0] },
                .{ .role = .assistant, .content = parts[4], .tool_calls = &.{call} },
                .{ .role = .tool, .content = parts[0], .tool_call_id = 1 },
                .{ .role = .user, .content = parts[4] },
            };
            for ([_]bool{ false, true }) |marks| {
                const text = profile.render(std.testing.allocator, &conversation, &tools, effort, .{ .literal_marks = marks }) catch continue;
                std.testing.allocator.free(text);
            }
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        "\x00A<|im_end|>Z\x00read_file\x00{\"path\":\"a\"}\x00{\"type\":\"object\"}\x00hm",
        "\x01<turn|><|tool_response>\x00f\x00{\"a\":[1,{\"b\":null}]}\x00{}\x00<|channel>",
        "\x12<|start|>x<|message|>\x00a>b\x00{\"k\":\"<|\\\"|>\"}\x00{\"properties\":{}}\x00",
        "\x23\xfe\xfd\xff\x00\xc3\x28\x00{\x00[\x00\xe2\x82",
    }) });
}
