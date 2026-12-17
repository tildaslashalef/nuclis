//! `POST /v1/chat/completions` on the wire, without a model: a request read
//! into the profile's shapes (messages, tools, images and clips still encoded, effort,
//! sampling, budget), and a completion's events collected and written back
//! in OpenAI's response shape. Every refusal names the field at fault.
//! What a field means and why some are refused: docs/guide/api-chat.md § Chat Completions.
const std = @import("std");
const inference = @import("inference");
const data_url = @import("../../data_url.zig");
const embedding_request = @import("../../embedding/request.zig");
const errors = @import("../errors.zig");
const web = @import("../../web/root.zig");

const Allocator = std.mem.Allocator;
const Profile = inference.profiles;
const Value = std.json.Value;

/// Output tokens a request may ask for; a larger `max_tokens` is capped, not
/// refused, since clients size it from their own idea of the window.
pub const max_output_tokens = 16384;
/// Images one request may carry, each at most `max_image_bytes` encoded.
pub const max_images = 8;
pub const max_image_bytes = 16 * 1024 * 1024;
/// Clips one request may carry, each at most `max_audio_bytes` encoded and
/// `inference.engine.max_audio_seconds` long (checked once decoded).
pub const max_clips = 8;
pub const max_audio_bytes = 16 * 1024 * 1024;
/// The `input_audio` formats taken, as the embeddings route takes them; the
/// decoder sniffs the bytes, so the name is checked, not trusted.
pub const audio_formats = embedding_request.audio_formats;

/// An image or clip of a user message, still encoded.
pub const Part = struct {
    kind: Kind,
    bytes: []const u8,
    pub const Kind = enum { image, audio };
};

pub const Request = struct {
    model: ?[]const u8 = null,
    /// Media are not yet on the messages: `media_counts[i]` of `media`
    /// belong to message `i`, its images then its clips, in order; the
    /// worker encodes them.
    messages: []Profile.Message,
    media: []const Part,
    media_counts: []const usize,
    tools: []const Profile.ToolDefinition,
    effort: ?Profile.Effort = null,
    /// `reasoning_effort` `minimal`: `low` (`effort`), its reasoning closed
    /// at a share of the budget (`minimal_share`).
    minimal: bool = false,
    sampling: inference.sampling.Overrides = .{},
    seed: ?u64 = null,
    max_tokens: ?usize = null,
    /// Server-sent events instead of one JSON body; with `include_usage`,
    /// a last chunk carries the usage.
    stream: bool = false,
    include_usage: bool = false,
    /// The hosted web tools the request asked for (`{"type": "web_search"}`,
    /// `web_fetch`, `web_context`);
    /// their definitions are in `tools`, and the server runs their calls.
    web: Hosted = .{},
    /// `nuclis_web_text`: each finished hosted call reports what the model
    /// read, for a client debugging an answer.
    web_text: bool = false,
};

/// Whether the server answers a call named `name` itself rather than
/// returning it: a hosted tool the request enabled, or, in a request with
/// hosted tools, another web tool it neither enabled nor defined as a
/// function (one tool's description names the others), which the server
/// refuses as a result so the model goes on.
pub fn holds(request: Request, name: []const u8) bool {
    if (request.web.runs(name)) return true;
    if (!request.web.any() or !web.tools.isWebTool(name)) return false;
    for (request.tools) |tool| if (std.mem.eql(u8, tool.name, name)) return false;
    return true;
}

/// Which hosted web tools a request enabled.
pub const Hosted = struct {
    search: bool = false,
    fetch: bool = false,
    context: bool = false,

    pub fn any(self: Hosted) bool {
        return self.search or self.fetch or self.context;
    }

    /// Whether a call named `name` is the server's to run.
    pub fn runs(self: Hosted, name: []const u8) bool {
        return (self.search and std.mem.eql(u8, name, web.tools.search.name)) or
            (self.fetch and std.mem.eql(u8, name, web.tools.fetch.name)) or
            (self.context and std.mem.eql(u8, name, web.tools.context.name));
    }

    fn enable(self: *Hosted, name: []const u8) void {
        if (std.mem.eql(u8, name, web.tools.search.name)) self.search = true;
        if (std.mem.eql(u8, name, web.tools.fetch.name)) self.fetch = true;
        if (std.mem.eql(u8, name, web.tools.context.name)) self.context = true;
    }
};

/// What the server offers beyond the request itself.
pub const Options = struct {
    /// `serve.web` or `--web-url`: the hosted web tool types are accepted.
    web: bool = false,
};

/// Why a request was refused: a 400 with this code, message, and field.
pub const Problem = struct {
    code: []const u8 = "invalid_request",
    message: []const u8 = "",
    param: ?[]const u8 = null,
};

pub const Error = error{ Refused, OutOfMemory };

const Reader = struct {
    arena: Allocator,
    problem: *Problem,
    /// Host ids for the conversation's call ids, by first appearance (id = index + 1).
    call_ids: std.ArrayList([]const u8) = .empty,
    /// One message's parts as read; `readMessage`'s caller moves them to
    /// `media`, images first, the order the profile renders them in.
    images: std.ArrayList([]const u8) = .empty,
    clips: std.ArrayList([]const u8) = .empty,
    media: std.ArrayList(Part) = .empty,
    image_total: usize = 0,
    clip_total: usize = 0,

    fn refuse(self: *Reader, code: []const u8, param: ?[]const u8, comptime format: []const u8, args: anytype) Error {
        self.problem.* = .{ .code = code, .param = param, .message = try self.arena.print(format, args) };
        return error.Refused;
    }

    fn invalid(self: *Reader, param: []const u8, comptime format: []const u8, args: anytype) Error {
        return self.refuse("invalid_request", param, format, args);
    }

    fn unsupported(self: *Reader, param: []const u8, comptime format: []const u8, args: anytype) Error {
        return self.refuse("unsupported_feature", param, format, args);
    }

    fn callId(self: *Reader, text: []const u8) Error!u32 {
        for (self.call_ids.items, 1..) |known, id| if (std.mem.eql(u8, known, text)) return @intCast(id); // checked: ids are bounded by the request body, far below 2^32
        try self.call_ids.append(self.arena, text);
        return @intCast(self.call_ids.items.len); // checked: ids are bounded by the request body, far below 2^32
    }

    fn knownCallId(self: *Reader, text: []const u8) ?u32 {
        for (self.call_ids.items, 1..) |known, id| if (std.mem.eql(u8, known, text)) return @intCast(id); // checked: ids are bounded by the request body, far below 2^32
        return null;
    }
};

/// Reads `body` on a server with no hosted tools.
pub fn parse(arena: Allocator, body: []const u8, problem: *Problem) Error!Request {
    return parseWith(arena, body, problem, .{});
}

/// Reads `body`. `Refused` sets `problem`; every slice lives in `arena`.
pub fn parseWith(arena: Allocator, body: []const u8, problem: *Problem, options: Options) Error!Request {
    var r: Reader = .{ .arena = arena, .problem = problem };
    const root = std.json.parseFromSliceLeaky(Value, arena, body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return r.refuse("invalid_json", null, "the request body is not valid JSON ({s})", .{@errorName(err)}),
    };
    if (root != .object) return r.invalid("body", "the request body must be a JSON object", .{});
    const o = root.object;
    try refuseUnsupported(&r, o);

    var request: Request = .{ .messages = &.{}, .media = &.{}, .media_counts = &.{}, .tools = &.{} };
    if (o.get("model")) |m| switch (m) {
        .string => |s| request.model = s,
        .null => {},
        else => return r.invalid("model", "\"model\" must be a string", .{}),
    };
    const list = switch (o.get("messages") orelse return r.invalid("messages", "\"messages\" is required", .{})) {
        .array => |a| a.items,
        else => return r.invalid("messages", "\"messages\" must be a list", .{}),
    };
    if (list.len == 0) return r.invalid("messages", "\"messages\" is empty", .{});
    const limits: Profile.Limits = .{};
    if (list.len > limits.messages) return r.invalid("messages", "at most {d} messages; this request has {d}", .{ limits.messages, list.len });
    const messages = try arena.alloc(Profile.Message, list.len);
    const counts = try arena.alloc(usize, list.len);
    for (list, messages, counts, 0..) |item, *message, *count, i| {
        r.images.clearRetainingCapacity();
        r.clips.clearRetainingCapacity();
        message.* = try readMessage(&r, item, i);
        for (r.images.items) |bytes| try r.media.append(arena, .{ .kind = .image, .bytes = bytes });
        for (r.clips.items) |bytes| try r.media.append(arena, .{ .kind = .audio, .bytes = bytes });
        count.* = r.images.items.len + r.clips.items.len;
    }
    request.messages = messages;
    request.media_counts = counts;
    request.media = r.media.items;

    const tool_choice: enum { auto, none } = if (o.get("tool_choice")) |c| switch (c) {
        .null => .auto,
        .string => |s| if (std.mem.eql(u8, s, "auto")) .auto else if (std.mem.eql(u8, s, "none")) .none else if (std.mem.eql(u8, s, "required"))
            return r.unsupported("tool_choice", "\"tool_choice\": \"required\" needs constrained decoding, which nuclis does not have; use \"auto\"", .{})
        else
            return r.invalid("tool_choice", "\"tool_choice\" is \"auto\", \"none\", or \"required\"", .{}),
        .object => return r.unsupported("tool_choice", "a named \"tool_choice\" needs constrained decoding, which nuclis does not have; use \"auto\"", .{}),
        else => return r.invalid("tool_choice", "\"tool_choice\" is \"auto\" or \"none\"", .{}),
    } else .auto;
    if (o.get("tools")) |t| {
        if (tool_choice == .auto) request.tools = try readTools(&r, t, limits.tools, options, &request.web);
    }

    if (o.get("reasoning_effort")) |e| switch (e) {
        .null => {},
        .string => |s| {
            request.effort = effortOf(s) orelse
                return r.invalid("reasoning_effort", "\"reasoning_effort\" is none, minimal, low, medium, high, or xhigh, not \"{s}\"", .{s});
            request.minimal = std.mem.eql(u8, s, "minimal");
        },
        else => return r.invalid("reasoning_effort", "\"reasoning_effort\" must be a string", .{}),
    };
    request.sampling = .{
        .temperature = try float(&r, o, "temperature", 0, 2),
        .top_p = try float(&r, o, "top_p", 0, 1),
        .min_p = try float(&r, o, "min_p", 0, 1),
        .presence_penalty = try float(&r, o, "presence_penalty", -2, 2),
        .repetition_penalty = try float(&r, o, "repetition_penalty", 0, 10),
        .top_k = try integer(&r, o, "top_k", 0, std.math.maxInt(u32)),
    };
    if (request.sampling.top_p) |p| if (p == 0) return r.invalid("top_p", "\"top_p\" must be above 0", .{});
    if (request.sampling.repetition_penalty) |p| if (p == 0) return r.invalid("repetition_penalty", "\"repetition_penalty\" must be above 0", .{});
    if (o.get("seed")) |s| switch (s) {
        .null => {},
        .integer => |n| request.seed = @bitCast(n),
        else => return r.invalid("seed", "\"seed\" must be an integer", .{}),
    };
    const budget = try integer(&r, o, "max_completion_tokens", 1, std.math.maxInt(u32)) orelse
        try integer(&r, o, "max_tokens", 1, std.math.maxInt(u32));
    if (budget) |b| request.max_tokens = @min(b, max_output_tokens);
    if (o.get("stream")) |v| switch (v) {
        .null => {},
        .bool => |b| request.stream = b,
        else => return r.invalid("stream", "\"stream\" must be a boolean", .{}),
    };
    if (o.get("nuclis_web_text")) |v| switch (v) {
        .null => {},
        .bool => |b| request.web_text = b,
        else => return r.invalid("nuclis_web_text", "\"nuclis_web_text\" must be a boolean", .{}),
    };
    if (o.get("stream_options")) |v| if (v == .object) if (v.object.get("include_usage")) |u| {
        request.include_usage = u == .bool and u.bool;
    };
    return request;
}

/// Fields that would change the result and that nuclis cannot honour.
/// Fields that are only advice (`user`, `store`, `metadata`,
/// `prompt_cache_key`, `service_tier`, `parallel_tool_calls`) are accepted
/// and ignored.
fn refuseUnsupported(r: *Reader, o: std.json.ObjectMap) Error!void {
    if (o.get("n")) |n| if (!(n == .null or (n == .integer and n.integer == 1)))
        return r.unsupported("n", "one choice per request (\"n\": 1)", .{});
    if (o.get("logprobs")) |l| if (l == .bool and l.bool)
        return r.unsupported("logprobs", "log probabilities are not returned", .{});
    if (o.get("top_logprobs")) |l| if (!(l == .null or (l == .integer and l.integer == 0)))
        return r.unsupported("top_logprobs", "log probabilities are not returned", .{});
    if (o.get("response_format")) |f| if (f == .object) if (f.object.get("type")) |t| if (t == .string and !std.mem.eql(u8, t.string, "text"))
        return r.unsupported("response_format", "\"response_format\" {s} needs constrained decoding, which nuclis does not have", .{t.string});
    if (o.get("stop")) |s| if (!(s == .null or (s == .array and s.array.items.len == 0)))
        return r.unsupported("stop", "custom stop sequences are not supported; the model's own end of turn stops it", .{});
    if (o.get("logit_bias")) |b| if (b == .object and b.object.count() > 0)
        return r.unsupported("logit_bias", "\"logit_bias\" is not supported", .{});
    if (o.get("frequency_penalty")) |f| if (!(f == .null or (f == .integer and f.integer == 0) or (f == .float and f.float == 0)))
        return r.unsupported("frequency_penalty", "\"frequency_penalty\" is not supported; \"presence_penalty\" and \"repetition_penalty\" are", .{});
    if (o.get("audio") != null or o.get("prediction") != null)
        return r.unsupported(if (o.get("audio") != null) "audio" else "prediction", "audio output and predicted outputs are not supported", .{});
    if (o.get("modalities")) |m| if (m == .array) for (m.array.items) |item| if (item == .string and !std.mem.eql(u8, item.string, "text"))
        return r.unsupported("modalities", "text is the only output modality", .{});
}

fn readMessage(r: *Reader, item: Value, index: usize) Error!Profile.Message {
    const param = try r.arena.print("messages[{d}]", .{index});
    if (item != .object) return r.invalid(param, "{s} must be an object", .{param});
    const o = item.object;
    const role_text = switch (o.get("role") orelse return r.invalid(param, "{s} has no \"role\"", .{param})) {
        .string => |s| s,
        else => return r.invalid(param, "{s}.role must be a string", .{param}),
    };
    const role = std.meta.stringToEnum(Profile.Role, role_text) orelse
        return r.invalid(param, "{s}.role is system, developer, user, assistant, or tool, not \"{s}\"", .{ param, role_text });
    var message: Profile.Message = .{ .role = role, .content = try readContent(r, o.get("content"), role, param) };
    switch (role) {
        .assistant => {
            for ([_][]const u8{ "reasoning_content", "reasoning" }) |field| {
                const v = o.get(field) orelse continue;
                if (v != .string) continue;
                message.reasoning_content = v.string;
                break;
            }
            if (o.get("tool_calls")) |calls| message.tool_calls = try readCalls(r, calls, param);
        },
        .tool => {
            const id = switch (o.get("tool_call_id") orelse return r.invalid(param, "{s} (a tool result) has no \"tool_call_id\"", .{param})) {
                .string => |s| s,
                else => return r.invalid(param, "{s}.tool_call_id must be a string", .{param}),
            };
            message.tool_call_id = r.knownCallId(id) orelse
                return r.invalid(param, "{s}.tool_call_id \"{s}\" answers no earlier assistant call", .{ param, id });
        },
        else => {},
    }
    return message;
}

/// A message's text: a string, null (an assistant turn of calls only), or
/// parts. Image and audio parts are kept, encoded, in `r.images` and
/// `r.clips`; only user messages carry them.
fn readContent(r: *Reader, value: ?Value, role: Profile.Role, param: []const u8) Error![]const u8 {
    const v = value orelse return "";
    switch (v) {
        .null => return "",
        .string => |s| return s,
        .array => |parts| {
            var text: std.ArrayList(u8) = .empty;
            for (parts.items, 0..) |part, j| {
                const part_param = try r.arena.print("{s}.content[{d}]", .{ param, j });
                if (part != .object) return r.invalid(part_param, "{s} must be an object", .{part_param});
                const kind = switch (part.object.get("type") orelse .null) {
                    .string => |s| s,
                    else => return r.invalid(part_param, "{s} has no \"type\"", .{part_param}),
                };
                if (std.mem.eql(u8, kind, "text")) {
                    const t = part.object.get("text") orelse .null;
                    if (t != .string) return r.invalid(part_param, "{s}.text must be a string", .{part_param});
                    if (text.items.len > 0 and t.string.len > 0) try text.append(r.arena, '\n');
                    try text.appendSlice(r.arena, t.string);
                } else if (std.mem.eql(u8, kind, "image_url")) {
                    if (role != .user) return r.invalid(part_param, "images go on user messages", .{});
                    try readImage(r, part.object.get("image_url") orelse .null, part_param);
                } else if (std.mem.eql(u8, kind, "input_audio")) {
                    if (role != .user) return r.invalid(part_param, "audio goes on user messages", .{});
                    try readAudio(r, part.object.get("input_audio") orelse .null, part_param);
                } else {
                    return r.unsupported(part_param, "{s} is a \"{s}\" part; text, image_url, and input_audio parts are supported", .{ part_param, kind });
                }
            }
            return text.items;
        },
        else => return r.invalid(param, "{s}.content must be a string, null, or a list of parts", .{param}),
    }
}

fn readImage(r: *Reader, value: Value, param: []const u8) Error!void {
    const url = switch (value) {
        .string => |s| s,
        .object => |o| if (o.get("url")) |u| if (u == .string) u.string else null else null,
        else => null,
    } orelse return r.invalid(param, "{s}.image_url must hold a \"url\"", .{param});
    if (!std.mem.startsWith(u8, url, "data:"))
        return r.unsupported(param, "{s}: nuclis fetches no URL; send the image as a base64 data URL", .{param});
    if (r.image_total == max_images) return r.invalid(param, "at most {d} images per request", .{max_images});
    const encoded = data_url.payload(url) orelse return r.invalid(param, "{s}: a data URL must be base64 (data:<type>;base64,…)", .{param});
    const bytes = data_url.decode(r.arena, encoded, max_image_bytes) catch |err| switch (err) {
        error.NotBase64 => return r.invalid(param, "{s}: not base64", .{param}),
        error.TooLarge => return r.invalid(param, "{s}: an image is at most {d} bytes", .{ param, max_image_bytes }),
        error.OutOfMemory => return error.OutOfMemory,
    };
    try r.images.append(r.arena, bytes);
    r.image_total += 1;
}

/// OpenAI's `{"data": base64, "format": …}`; the format one the decoder
/// reads (`audio_formats`).
fn readAudio(r: *Reader, value: Value, param: []const u8) Error!void {
    const object = if (value == .object) value.object else return r.invalid(param, "{s}.input_audio must hold \"data\" and \"format\"", .{param});
    const data = if (object.get("data")) |d| if (d == .string) d.string else null else null;
    const format = if (object.get("format")) |f| if (f == .string) f.string else null else null;
    if (data == null or format == null) return r.invalid(param, "{s}.input_audio needs \"data\" (base64) and \"format\"", .{param});
    for (audio_formats) |name| {
        if (std.mem.eql(u8, name, format.?)) break; // checked: both checked non-null above
    } else return r.unsupported(param, "{s}: an audio format is wav, mp3, aiff, flac, or m4a, not \"{s}\"", .{ param, format.? }); // checked: both checked non-null above
    if (r.clip_total == max_clips) return r.invalid(param, "at most {d} clips per request", .{max_clips});
    const encoded = data_url.payload(data.?) orelse return r.invalid(param, "{s}: a data URL must be base64 (data:<type>;base64,…)", .{param}); // checked: both checked non-null above
    const bytes = data_url.decode(r.arena, encoded, max_audio_bytes) catch |err| switch (err) {
        error.NotBase64 => return r.invalid(param, "{s}: not base64", .{param}),
        error.TooLarge => return r.invalid(param, "{s}: a clip is at most {d} bytes", .{ param, max_audio_bytes }),
        error.OutOfMemory => return error.OutOfMemory,
    };
    try r.clips.append(r.arena, bytes);
    r.clip_total += 1;
}

fn readCalls(r: *Reader, value: Value, param: []const u8) Error![]const Profile.ToolCall {
    const items = switch (value) {
        .null => return &.{},
        .array => |a| a.items,
        else => return r.invalid(param, "{s}.tool_calls must be a list", .{param}),
    };
    const calls = try r.arena.alloc(Profile.ToolCall, items.len);
    for (items, calls, 0..) |item, *call, j| {
        const call_param = try r.arena.print("{s}.tool_calls[{d}]", .{ param, j });
        if (item != .object) return r.invalid(call_param, "{s} must be an object", .{call_param});
        const id = switch (item.object.get("id") orelse .null) {
            .string => |s| s,
            else => return r.invalid(call_param, "{s}.id must be a string", .{call_param}),
        };
        const function = switch (item.object.get("function") orelse .null) {
            .object => |f| f,
            else => return r.invalid(call_param, "{s}.function must be an object", .{call_param}),
        };
        const name = switch (function.get("name") orelse .null) {
            .string => |s| s,
            else => return r.invalid(call_param, "{s}.function.name must be a string", .{call_param}),
        };
        call.* = .{ .id = try r.callId(id), .name = name, .arguments = try arguments(r, function.get("arguments") orelse .null, call_param) };
    }
    return calls;
}

/// A call's arguments as a JSON object's text: a string holding one (empty
/// is `{}`), or the object itself.
fn arguments(r: *Reader, value: Value, param: []const u8) Error![]const u8 {
    switch (value) {
        .null => return "{}",
        .object => return std.json.Stringify.valueAlloc(r.arena, value, .{}),
        .string => |s| {
            if (std.mem.trim(u8, s, " \t\r\n").len == 0) return "{}";
            const parsed = std.json.parseFromSliceLeaky(Value, r.arena, s, .{}) catch
                return r.invalid(param, "{s}.function.arguments is not JSON", .{param});
            if (parsed != .object) return r.invalid(param, "{s}.function.arguments must be a JSON object", .{param});
            return s;
        },
        else => return r.invalid(param, "{s}.function.arguments must be a string of JSON", .{param}),
    }
}

fn readTools(r: *Reader, value: Value, limit: usize, options: Options, hosted: *Hosted) Error![]const Profile.ToolDefinition {
    const items = switch (value) {
        .null => return &.{},
        .array => |a| a.items,
        else => return r.invalid("tools", "\"tools\" must be a list", .{}),
    };
    if (items.len > limit) return r.invalid("tools", "at most {d} tools; this request has {d}", .{ limit, items.len });
    const tools = try r.arena.alloc(Profile.ToolDefinition, items.len);
    for (items, tools, 0..) |item, *tool, i| {
        const param = try r.arena.print("tools[{d}]", .{i});
        if (item != .object) return r.invalid(param, "{s} must be an object", .{param});
        const kind = item.object.get("type") orelse .null;
        if (kind == .string) if (hostedDefinition(kind.string)) |definition| {
            if (!options.web)
                return r.unsupported(param, "{s}: the hosted {s} tool is off on this server (serve.web, or serve --web-url)", .{ param, kind.string });
            hosted.enable(definition.name);
            tool.* = .{ .name = definition.name, .description = definition.description, .parameters = definition.parameters };
            continue;
        };
        if (kind != .string or !std.mem.eql(u8, kind.string, "function"))
            return r.unsupported(param, "{s}: only \"function\" tools and the hosted web_search, web_fetch, and web_context are supported", .{param});
        const function = switch (item.object.get("function") orelse .null) {
            .object => |f| f,
            else => return r.invalid(param, "{s}.function must be an object", .{param}),
        };
        const name = switch (function.get("name") orelse .null) {
            .string => |s| s,
            else => return r.invalid(param, "{s}.function.name must be a string", .{param}),
        };
        const description = switch (function.get("description") orelse .null) {
            .string => |s| s,
            .null => "",
            else => return r.invalid(param, "{s}.function.description must be a string", .{param}),
        };
        const parameters = switch (function.get("parameters") orelse .null) {
            .null => "{\"type\":\"object\",\"properties\":{}}",
            .object => try std.json.Stringify.valueAlloc(r.arena, function.get("parameters").?, .{}), // checked: the switch's own operand
            else => return r.invalid(param, "{s}.function.parameters must be a JSON schema object", .{param}),
        };
        tool.* = .{ .name = name, .description = description, .parameters = parameters };
    }
    // A function of the same name would make the server's calls ambiguous.
    for (items, tools, 0..) |item, tool, i| {
        const kind = item.object.get("type").?; // checked: the loop above refuses an item without a string `type`
        if (std.mem.eql(u8, kind.string, "function") and hosted.runs(tool.name))
            return r.invalid(try r.arena.print("tools[{d}]", .{i}), "tools[{d}]: a function named {s} clashes with the hosted tool of that name", .{ i, tool.name });
    }
    return tools;
}

fn hostedDefinition(kind: []const u8) ?web.tools.Definition {
    for (web.tools.all) |definition| if (std.mem.eql(u8, kind, definition.name)) return definition;
    return null;
}

/// The part of `agent.thinking_budget` a `minimal` request reasons for:
/// 1,024 tokens at the default 2,048 (256 lost a third of Gemma's tool
/// calls, docs/guide/api.md § The request).
pub const minimal_share = 2;

/// OpenAI's effort names onto the profile's: `none` is `off`, `minimal` is
/// `low` (its budget cut, `Request.minimal`), `max` is `xhigh`; the
/// profile's own names pass.
pub fn effortOf(text: []const u8) ?Profile.Effort {
    if (std.mem.eql(u8, text, "none")) return .off;
    if (std.mem.eql(u8, text, "minimal")) return .low;
    if (std.mem.eql(u8, text, "max")) return .xhigh;
    return std.meta.stringToEnum(Profile.Effort, text);
}

fn number(value: Value) ?f64 {
    return switch (value) {
        .integer => |n| @floatFromInt(n),
        .float => |f| f,
        else => null,
    };
}

fn float(r: *Reader, o: std.json.ObjectMap, field: []const u8, low: f32, high: f32) Error!?f32 {
    const value = o.get(field) orelse return null;
    if (value == .null) return null;
    const n = number(value) orelse return r.invalid(field, "\"{s}\" must be a number", .{field});
    if (!(n >= low and n <= high)) return r.invalid(field, "\"{s}\" must be from {d} to {d}", .{ field, low, high });
    return @floatCast(n);
}

fn integer(r: *Reader, o: std.json.ObjectMap, field: []const u8, low: i64, high: i64) Error!?usize {
    const value = o.get(field) orelse return null;
    switch (value) {
        .null => return null,
        .integer => |n| {
            if (n < low or n > high) return r.invalid(field, "\"{s}\" must be from {d} to {d}", .{ field, low, high });
            return @intCast(n); // checked: between `low` and `high`, the line above
        },
        else => return r.invalid(field, "\"{s}\" must be an integer", .{field}),
    }
}

// ----- the response -----

/// One completion's events, copied out of the sink as they arrive.
pub const Collector = struct {
    arena: Allocator,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,
    /// The hosted calls the server ran, in order.
    web_calls: std.ArrayList(WebCall) = .empty,

    pub const Call = struct { name: []const u8, arguments: []const u8 };
    /// A hosted call as the response reports it; `summary` is the tool's
    /// one line (`8 results`), or the failure's text. A stream reports each
    /// call twice: `started` as it is about to run (no summary yet), then
    /// `finished`.
    pub const WebCall = struct {
        name: []const u8,
        arguments: []const u8,
        summary: []const u8 = "",
        is_error: bool = false,
        status: Status = .finished,
        /// What the model read, when the request asked (`nuclis_web_text`).
        text: ?[]const u8 = null,

        pub const Status = enum { started, finished };
    };

    pub fn send(self: *Collector, event: inference.events.Event) Allocator.Error!void {
        switch (event) {
            .thinking => |text| try self.reasoning.appendSlice(self.arena, text),
            .answer => |text| try self.content.appendSlice(self.arena, text),
            .tool_call => |call| try self.calls.append(self.arena, .{
                .name = try self.arena.dupe(u8, call.name),
                .arguments = try self.arena.dupe(u8, call.arguments),
            }),
            .tool_progress, .tool_cut, .stop => {},
        }
    }
};

/// OpenAI's reasons, and `no_answer`: hosted calls ran and the model ended
/// its turn without a word, twice.
pub const FinishReason = enum { stop, length, tool_calls, no_answer };

pub fn finishReason(stop: inference.engine.StopReason, calls: usize) FinishReason {
    if (calls > 0) return .tool_calls;
    return switch (stop) {
        .token_budget, .context_limit => .length,
        .eos, .cancelled, .failure => .stop,
    };
}

pub const Usage = struct {
    prompt: usize,
    cached: usize,
    completion: usize,
    reasoning: usize,
};

/// What the response says besides the collected text.
pub const Meta = struct {
    id: []const u8,
    created: i64,
    model: []const u8,
    finish: FinishReason,
    usage: Usage,
    /// One per collected call, in order.
    call_ids: []const []const u8,
};

/// The `chat.completion` object.
pub fn writeResponse(out: *std.Io.Writer, arena: Allocator, collected: *const Collector, meta: Meta) !void {
    std.debug.assert(meta.call_ids.len == collected.calls.items.len); // checked: the service builds both from one call list
    var s: std.json.Stringify = .{ .writer = out, .options = .{ .whitespace = .indent_2 } };
    try s.beginObject();
    try s.objectField("id");
    try s.write(meta.id);
    try s.objectField("object");
    try s.write("chat.completion");
    try s.objectField("created");
    try s.write(meta.created);
    try s.objectField("model");
    try s.write(meta.model);
    try s.objectField("choices");
    try s.beginArray();
    try s.beginObject();
    try s.objectField("index");
    try s.write(0);
    try s.objectField("message");
    try s.beginObject();
    try s.objectField("role");
    try s.write("assistant");
    try s.objectField("content");
    const content = try validUtf8(arena, collected.content.items);
    if (content.len == 0 and collected.calls.items.len > 0) try s.write(null) else try s.write(content);
    if (collected.reasoning.items.len > 0) {
        try s.objectField("reasoning_content");
        try s.write(try validUtf8(arena, collected.reasoning.items));
    }
    if (collected.calls.items.len > 0) {
        try s.objectField("tool_calls");
        try s.beginArray();
        for (collected.calls.items, meta.call_ids) |call, id| {
            try s.beginObject();
            try s.objectField("id");
            try s.write(id);
            try s.objectField("type");
            try s.write("function");
            try s.objectField("function");
            try s.beginObject();
            try s.objectField("name");
            try s.write(try validUtf8(arena, call.name));
            try s.objectField("arguments");
            try s.write(try validUtf8(arena, call.arguments));
            try s.endObject();
            try s.endObject();
        }
        try s.endArray();
    }
    if (collected.web_calls.items.len > 0) {
        try s.objectField("nuclis_web_calls");
        try s.beginArray();
        for (collected.web_calls.items) |call| try writeWebCall(&s, arena, call, null);
        try s.endArray();
    }
    try s.endObject();
    try s.objectField("logprobs");
    try s.write(null);
    try s.objectField("finish_reason");
    try s.write(@tagName(meta.finish));
    try s.endObject();
    try s.endArray();
    try s.objectField("usage");
    try writeUsage(&s, meta.usage);
    try s.endObject();
    try out.writeByte('\n');
}

/// A hosted call in `nuclis_web_calls`; a streamed one carries its index
/// and status, and a started one has no outcome yet.
fn writeWebCall(s: *std.json.Stringify, arena: Allocator, call: Collector.WebCall, index: ?usize) !void {
    try s.beginObject();
    if (index) |i| {
        try s.objectField("index");
        try s.write(i);
        try s.objectField("status");
        try s.write(@tagName(call.status));
    }
    try s.objectField("name");
    try s.write(try validUtf8(arena, call.name));
    try s.objectField("arguments");
    try s.write(try validUtf8(arena, call.arguments));
    if (index != null and call.status == .started) return s.endObject();
    try s.objectField("summary");
    try s.write(try validUtf8(arena, call.summary));
    try s.objectField("is_error");
    try s.write(call.is_error);
    if (call.text) |text| {
        try s.objectField("text");
        try s.write(try validUtf8(arena, text));
    }
    try s.endObject();
}

/// One streamed completion as server-sent events: `chat.completion.chunk`
/// objects on `data:` lines, then `data: [DONE]`. Text arrives token by
/// token, so a code point split across tokens is held back until its last
/// byte arrives.
pub const ChunkWriter = struct {
    id: []const u8,
    created: i64,
    model: []const u8,
    include_usage: bool,
    calls: usize = 0,
    web_calls: usize = 0,
    reasoning: Carry = .{},
    content: Carry = .{},

    const Channel = enum { reasoning_content, content };

    /// The first chunk: the assistant's role, before any text.
    pub fn start(self: *ChunkWriter, out: *std.Io.Writer) !void {
        var s = try self.begin(out);
        try s.objectField("role");
        try s.write("assistant");
        try s.objectField("content");
        try s.write("");
        try end(&s, out, null);
    }

    /// The chunk an engine event becomes, if any. `call_id` names a
    /// `tool_call`; `scratch` holds the text for the call only.
    pub fn event(self: *ChunkWriter, out: *std.Io.Writer, scratch: Allocator, e: inference.events.Event, call_id: []const u8) !void {
        switch (e) {
            .thinking => |piece| try self.channelText(out, scratch, .reasoning_content, piece),
            .answer => |piece| try self.channelText(out, scratch, .content, piece),
            .tool_call => |call| {
                var s = try self.begin(out);
                try s.objectField("tool_calls");
                try s.beginArray();
                try s.beginObject();
                try s.objectField("index");
                try s.write(self.calls);
                try s.objectField("id");
                try s.write(call_id);
                try s.objectField("type");
                try s.write("function");
                try s.objectField("function");
                try s.beginObject();
                try s.objectField("name");
                try s.write(try validUtf8(scratch, call.name));
                try s.objectField("arguments");
                try s.write(try validUtf8(scratch, call.arguments));
                try s.endObject();
                try s.endObject();
                try s.endArray();
                try end(&s, out, null);
                self.calls += 1;
            },
            .tool_progress, .tool_cut, .stop => {},
        }
    }

    /// A hosted call the server ran: a chunk whose delta carries it in
    /// `nuclis_web_calls`, which OpenAI clients ignore.
    pub fn webCall(self: *ChunkWriter, out: *std.Io.Writer, scratch: Allocator, call: Collector.WebCall) !void {
        var s = try self.begin(out);
        try s.objectField("nuclis_web_calls");
        try s.beginArray();
        try writeWebCall(&s, scratch, call, self.web_calls);
        try s.endArray();
        try end(&s, out, null);
        if (call.status == .finished) self.web_calls += 1;
    }

    /// The last chunks: whatever text was held back, the finish reason,
    /// the usage when asked for, and `[DONE]`.
    pub fn finish(self: *ChunkWriter, out: *std.Io.Writer, reason: FinishReason, usage: Usage) !void {
        inline for (.{ Channel.reasoning_content, Channel.content }) |channel| {
            const carry = if (channel == .reasoning_content) &self.reasoning else &self.content;
            if (carry.len > 0) {
                carry.len = 0;
                try self.delta(out, channel, "\u{FFFD}");
            }
        }
        var s = try self.begin(out);
        try end(&s, out, reason);
        if (self.include_usage) {
            var u: std.json.Stringify = .{ .writer = out };
            try out.writeAll("data: ");
            try u.beginObject();
            try self.header(&u);
            try u.objectField("choices");
            try u.beginArray();
            try u.endArray();
            try u.objectField("usage");
            try writeUsage(&u, usage);
            try u.endObject();
            try out.writeAll("\n\n");
        }
        try out.writeAll("data: [DONE]\n\n");
    }

    fn channelText(self: *ChunkWriter, out: *std.Io.Writer, scratch: Allocator, channel: Channel, piece: []const u8) !void {
        const carry = if (channel == .reasoning_content) &self.reasoning else &self.content;
        const complete = try carry.take(scratch, piece);
        if (complete.len > 0) try self.delta(out, channel, complete);
    }

    fn delta(self: *ChunkWriter, out: *std.Io.Writer, channel: Channel, value: []const u8) !void {
        var s = try self.begin(out);
        try s.objectField(@tagName(channel));
        try s.write(value);
        try end(&s, out, null);
    }

    fn header(self: *const ChunkWriter, s: *std.json.Stringify) !void {
        try s.objectField("id");
        try s.write(self.id);
        try s.objectField("object");
        try s.write("chat.completion.chunk");
        try s.objectField("created");
        try s.write(self.created);
        try s.objectField("model");
        try s.write(self.model);
    }

    /// Opens a chunk up to its delta object; `end` closes it.
    fn begin(self: *const ChunkWriter, out: *std.Io.Writer) !std.json.Stringify {
        var s: std.json.Stringify = .{ .writer = out };
        try out.writeAll("data: ");
        try s.beginObject();
        try self.header(&s);
        try s.objectField("choices");
        try s.beginArray();
        try s.beginObject();
        try s.objectField("index");
        try s.write(0);
        try s.objectField("delta");
        try s.beginObject();
        return s;
    }

    fn end(s: *std.json.Stringify, out: *std.Io.Writer, reason: ?FinishReason) !void {
        try s.endObject();
        try s.objectField("logprobs");
        try s.write(null);
        try s.objectField("finish_reason");
        if (reason) |r| try s.write(@tagName(r)) else try s.write(null);
        try s.endObject();
        try s.endArray();
        try s.endObject();
        try out.writeAll("\n\n");
    }
};

/// An error after the stream began: the SDKs raise it from the stream.
pub fn writeStreamError(out: *std.Io.Writer, err: errors.ApiError) !void {
    try out.writeAll("data: ");
    try errors.write(out, err);
    try out.writeByte('\n');
}

/// The bytes of a code point not yet complete, held across pieces.
const Carry = struct {
    bytes: [3]u8 = undefined,
    len: usize = 0,

    /// The held bytes and `piece` up to the last complete code point, in
    /// `scratch`, invalid sequences replaced; the incomplete rest is held.
    fn take(self: *Carry, scratch: Allocator, piece: []const u8) Allocator.Error![]const u8 {
        const joined = try std.mem.concat(scratch, u8, &.{ self.bytes[0..self.len], piece });
        const cut = completeLength(joined);
        self.len = joined.len - cut;
        @memcpy(self.bytes[0..self.len], joined[cut..]);
        return validUtf8(scratch, joined[0..cut]);
    }
};

/// Where `bytes` stops being complete: before a trailing lead byte whose
/// sequence has not all arrived; the whole length otherwise.
fn completeLength(bytes: []const u8) usize {
    var i = bytes.len;
    var back: usize = 0;
    while (i > 0 and back < 4) {
        i -= 1;
        back += 1;
        const byte = bytes[i];
        if (byte & 0xC0 == 0x80) continue;
        const length = std.unicode.utf8ByteSequenceLength(byte) catch return bytes.len;
        return if (back < length) i else bytes.len;
    }
    return bytes.len;
}

fn writeUsage(s: *std.json.Stringify, usage: Usage) !void {
    try s.beginObject();
    try s.objectField("prompt_tokens");
    try s.write(usage.prompt);
    try s.objectField("completion_tokens");
    try s.write(usage.completion);
    try s.objectField("total_tokens");
    try s.write(usage.prompt + usage.completion);
    try s.objectField("prompt_tokens_details");
    try s.beginObject();
    try s.objectField("cached_tokens");
    try s.write(usage.cached);
    try s.endObject();
    try s.objectField("completion_tokens_details");
    try s.beginObject();
    try s.objectField("reasoning_tokens");
    try s.write(usage.reasoning);
    try s.endObject();
    try s.endObject();
}

/// `text` with every invalid UTF-8 sequence replaced by U+FFFD: model text
/// is decoded token by token and is not trusted to be well formed.
pub fn validUtf8(arena: Allocator, text: []const u8) Allocator.Error![]const u8 {
    if (std.unicode.utf8ValidateSlice(text)) return text;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const length = std.unicode.utf8ByteSequenceLength(text[i]) catch 0;
        if (length > 0 and i + length <= text.len and std.unicode.utf8ValidateSlice(text[i .. i + length])) {
            try out.appendSlice(arena, text[i .. i + length]);
            i += length;
        } else {
            // One replacement for a truncated sequence: its lead byte and
            // the continuation bytes that follow it.
            try out.appendSlice(arena, "\u{FFFD}");
            i += 1;
            var left = if (length > 1) length - 1 else 0;
            while (left > 0 and i < text.len and text[i] & 0xC0 == 0x80) : (left -= 1) i += 1;
        }
    }
    return out.items;
}

/// `prefix` followed by 24 random base62 characters.
pub fn newId(arena: Allocator, io: std.Io, prefix: []const u8) Allocator.Error![]const u8 {
    const alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    var raw: [24]u8 = undefined;
    io.randomSecure(&raw) catch io.random(&raw);
    const out = try arena.alloc(u8, prefix.len + raw.len);
    @memcpy(out[0..prefix.len], prefix);
    for (raw, out[prefix.len..]) |byte, *c| c.* = alphabet[byte % alphabet.len];
    return out;
}

// ----- tests -----

const testing = std.testing;

fn parseOk(arena: Allocator, body: []const u8) !Request {
    var problem: Problem = .{};
    return parse(arena, body, &problem) catch |err| {
        std.debug.print("refused: {s} {s} ({?s})\n", .{ problem.code, problem.message, problem.param });
        return err;
    };
}

test "a user message's clips follow its images in the media list, at most eight" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const request = try parseOk(arena,
        \\{"messages": [
        \\  {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": "aGk=", "format": "wav"}},
        \\     {"type": "text", "text": "How does this sound?"},
        \\     {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1n"}},
        \\     {"type": "input_audio", "input_audio": {"data": "data:audio/mpeg;base64,bXAz", "format": "mp3"}}]}]}
    );
    try testing.expectEqualSlices(usize, &.{3}, request.media_counts);
    try testing.expectEqual(Part.Kind.image, request.media[0].kind);
    try testing.expectEqualStrings("img", request.media[0].bytes);
    try testing.expectEqual(Part.Kind.audio, request.media[1].kind);
    try testing.expectEqualStrings("hi", request.media[1].bytes);
    try testing.expectEqualStrings("mp3", request.media[2].bytes);
    try testing.expectEqualStrings("How does this sound?", request.messages[0].content);

    var body: std.ArrayList(u8) = .empty;
    try body.appendSlice(arena, "{\"messages\": [{\"role\": \"user\", \"content\": [");
    for (0..max_clips + 1) |i| try body.print(arena, "{s}{{\"type\": \"input_audio\", \"input_audio\": {{\"data\": \"aGk=\", \"format\": \"wav\"}}}}", .{if (i == 0) "" else ", "});
    try body.appendSlice(arena, "]}]}");
    var problem: Problem = .{};
    try testing.expectError(error.Refused, parse(arena, body.items, &problem));
    try testing.expectEqualStrings("messages[0].content[8]", problem.param.?);
}

test "a conversation as an agent sends it: roles, an image, calls and their result, tools" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const request = try parseOk(arena,
        \\{"model": "qwen3.8-27b", "stream": false, "store": false, "stream_options": {"include_usage": true},
        \\ "messages": [
        \\  {"role": "developer", "content": "You are terse."},
        \\  {"role": "user", "content": [{"type": "text", "text": "What is in"}, {"type": "text", "text": "this?"},
        \\     {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}]},
        \\  {"role": "assistant", "content": null, "reasoning_content": "Look first.",
        \\     "tool_calls": [{"id": "call_a|fc_1", "type": "function", "function": {"name": "read", "arguments": "{\"path\":\"x\"}"}},
        \\                    {"id": "b", "type": "function", "function": {"name": "ls", "arguments": ""}}]},
        \\  {"role": "tool", "tool_call_id": "call_a|fc_1", "content": "hello"},
        \\  {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "(no tool output)"}]}],
        \\ "tools": [{"type": "function", "function": {"name": "read", "description": "Read a file.",
        \\            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
        \\           {"type": "function", "function": {"name": "ls"}}],
        \\ "reasoning_effort": "minimal", "max_completion_tokens": 120000, "temperature": 0.6, "top_k": 20, "seed": 7}
    );
    try testing.expectEqualStrings("qwen3.8-27b", request.model.?);
    try testing.expectEqual(@as(usize, 5), request.messages.len);
    try testing.expectEqual(Profile.Role.developer, request.messages[0].role);
    try testing.expectEqualStrings("What is in\nthis?", request.messages[1].content);
    try testing.expectEqualSlices(usize, &.{ 0, 1, 0, 0, 0 }, request.media_counts);
    try testing.expectEqual(Part.Kind.image, request.media[0].kind);
    try testing.expectEqualStrings("hi", request.media[0].bytes);
    const assistant = request.messages[2];
    try testing.expectEqualStrings("", assistant.content);
    try testing.expectEqualStrings("Look first.", assistant.reasoning_content);
    try testing.expectEqual(@as(u32, 1), assistant.tool_calls[0].id);
    try testing.expectEqual(@as(u32, 2), assistant.tool_calls[1].id);
    try testing.expectEqualStrings("{}", assistant.tool_calls[1].arguments);
    try testing.expectEqual(@as(?u32, 1), request.messages[3].tool_call_id);
    try testing.expectEqual(@as(?u32, 2), request.messages[4].tool_call_id);
    try testing.expectEqualStrings("(no tool output)", request.messages[4].content);
    try testing.expectEqual(@as(usize, 2), request.tools.len);
    try testing.expectEqualStrings("{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\"}}}", request.tools[0].parameters);
    try testing.expectEqualStrings("{\"type\":\"object\",\"properties\":{}}", request.tools[1].parameters);
    try testing.expectEqual(@as(?Profile.Effort, .low), request.effort);
    try testing.expect(request.minimal);
    try testing.expectEqual(@as(?usize, max_output_tokens), request.max_tokens);
    try testing.expectEqual(@as(?f32, 0.6), request.sampling.temperature);
    try testing.expectEqual(@as(?usize, 20), request.sampling.top_k);
    try testing.expectEqual(@as(?u64, 7), request.seed);
    try testing.expect(!request.stream and request.include_usage);
}

test "tool_choice none drops the tools; max_tokens is read when max_completion_tokens is absent" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const request = try parseOk(arena_state.allocator(),
        \\{"messages": [{"role": "user", "content": "hi"}], "tool_choice": "none", "max_tokens": 64,
        \\ "tools": [{"type": "function", "function": {"name": "ls"}}]}
    );
    try testing.expectEqual(@as(usize, 0), request.tools.len);
    try testing.expectEqual(@as(?usize, 64), request.max_tokens);
    try testing.expect(request.model == null and request.effort == null);
}

test "refusals name their code and field" {
    const cases = [_]struct { body: []const u8, code: []const u8, param: ?[]const u8 }{
        .{ .body = "{", .code = "invalid_json", .param = null },
        .{ .body = "[]", .code = "invalid_request", .param = "body" },
        .{ .body = "{\"messages\": []}", .code = "invalid_request", .param = "messages" },
        .{ .body = "{\"messages\": [{\"role\": \"function\", \"content\": \"x\"}]}", .code = "invalid_request", .param = "messages[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"stream\": 1}", .code = "invalid_request", .param = "stream" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"n\": 2}", .code = "unsupported_feature", .param = "n" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"response_format\": {\"type\": \"json_schema\"}}", .code = "unsupported_feature", .param = "response_format" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tool_choice\": \"required\"}", .code = "unsupported_feature", .param = "tool_choice" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tool_choice\": {\"type\": \"function\"}}", .code = "unsupported_feature", .param = "tool_choice" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"stop\": [\"\\n\"]}", .code = "unsupported_feature", .param = "stop" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"reasoning_effort\": \"extreme\"}", .code = "invalid_request", .param = "reasoning_effort" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"temperature\": 3}", .code = "invalid_request", .param = "temperature" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"image_url\", \"image_url\": {\"url\": \"https://x/y.png\"}}]}]}", .code = "unsupported_feature", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"input_audio\"}]}]}", .code = "invalid_request", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"input_audio\", \"input_audio\": {\"data\": \"aGk=\", \"format\": \"ogg\"}}]}]}", .code = "unsupported_feature", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"assistant\", \"content\": [{\"type\": \"input_audio\", \"input_audio\": {\"data\": \"aGk=\", \"format\": \"wav\"}}]}]}", .code = "invalid_request", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"input_audio\", \"input_audio\": {\"data\": \"a!k=\", \"format\": \"wav\"}}]}]}", .code = "invalid_request", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"video_url\"}]}]}", .code = "unsupported_feature", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"assistant\", \"content\": [{\"type\": \"image_url\", \"image_url\": \"data:image/png;base64,aGk=\"}]}]}", .code = "invalid_request", .param = "messages[0].content[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"tool\", \"tool_call_id\": \"nope\", \"content\": \"x\"}]}", .code = "invalid_request", .param = "messages[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"assistant\", \"tool_calls\": [{\"id\": \"a\", \"function\": {\"name\": \"f\", \"arguments\": \"[1]\"}}]}]}", .code = "invalid_request", .param = "messages[0].tool_calls[0]" },
        .{ .body = "{\"messages\": [{\"role\": \"user\", \"content\": \"x\"}], \"tools\": [{\"type\": \"web_search\"}]}", .code = "unsupported_feature", .param = "tools[0]" },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.body});
        var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
        defer arena_state.deinit();
        var problem: Problem = .{};
        try testing.expectError(error.Refused, parse(arena_state.allocator(), case.body, &problem));
        try testing.expectEqualStrings(case.code, problem.code);
        if (case.param) |p| try testing.expectEqualStrings(p, problem.param.?) else try testing.expect(problem.param == null);
        try testing.expect(problem.message.len > 0);
    }
}

test "the hosted web tools: accepted with serve.web, refused without it, and never beside a function of their name" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const body =
        \\{"messages": [{"role": "user", "content": "hi"}],
        \\ "tools": [{"type": "web_search"}, {"type": "web_fetch"}, {"type": "function", "function": {"name": "lookup"}}]}
    ;
    var problem: Problem = .{};
    const request = try parseWith(arena, body, &problem, .{ .web = true });
    try std.testing.expect(request.web.search and request.web.fetch);
    try std.testing.expectEqual(@as(usize, 3), request.tools.len);
    try std.testing.expectEqualStrings("web_search", request.tools[0].name);
    try std.testing.expectEqualStrings(web.tools.fetch.parameters, request.tools[1].parameters);
    try std.testing.expect(request.web.runs("web_fetch"));
    try std.testing.expect(!request.web.runs("lookup"));

    try std.testing.expectError(error.Refused, parse(arena, body, &problem));
    try std.testing.expectEqualStrings("unsupported_feature", problem.code);
    try std.testing.expectEqualStrings("tools[0]", problem.param.?);
    try std.testing.expect(std.mem.indexOf(u8, problem.message, "serve.web") != null);

    try std.testing.expectError(error.Refused, parseWith(arena,
        \\{"messages": [{"role": "user", "content": "hi"}],
        \\ "tools": [{"type": "web_search"}, {"type": "function", "function": {"name": "web_search"}}]}
    , &problem, .{ .web = true }));
    try std.testing.expect(std.mem.indexOf(u8, problem.message, "clashes with the hosted tool") != null);

    // web_context: accepted beside the others with serve.web, refused
    // without it like them.
    const with_context =
        \\{"messages": [{"role": "user", "content": "hi"}],
        \\ "tools": [{"type": "function", "function": {"name": "lookup"}}, {"type": "web_context"}]}
    ;
    const asked = try parseWith(arena, with_context, &problem, .{ .web = true });
    try std.testing.expect(asked.web.context and !asked.web.search and !asked.web.fetch);
    try std.testing.expect(asked.web.runs("web_context"));
    try std.testing.expectEqualStrings(web.tools.context.description, asked.tools[1].description);
    try std.testing.expectError(error.Refused, parse(arena, with_context, &problem));
    try std.testing.expectEqualStrings("unsupported_feature", problem.code);
    try std.testing.expectEqualStrings("tools[1]", problem.param.?);
    try std.testing.expect(std.mem.indexOf(u8, problem.message, "web_context tool is off on this server (serve.web, or serve --web-url)") != null);

    // A web tool the request did not enable is the server's to refuse, unless
    // the request defines a function of that name.
    try std.testing.expect(holds(asked, "web_context"));
    try std.testing.expect(holds(asked, "web_fetch"));
    try std.testing.expect(!holds(asked, "lookup"));
    const own_fetch = try parseWith(arena,
        \\{"messages": [{"role": "user", "content": "hi"}],
        \\ "tools": [{"type": "function", "function": {"name": "web_fetch"}}, {"type": "web_context"}]}
    , &problem, .{ .web = true });
    try std.testing.expect(!holds(own_fetch, "web_fetch"));

    // A function of that name alone is the client's own tool.
    const own = try parseWith(arena,
        \\{"messages": [{"role": "user", "content": "hi"}],
        \\ "tools": [{"type": "function", "function": {"name": "web_search"}}]}
    , &problem, .{ .web = true });
    try std.testing.expect(!own.web.any());
    try std.testing.expect(!holds(own, "web_search"));
    try std.testing.expect(!holds(own, "web_fetch"));
}

test "hosted calls are reported in nuclis_web_calls, whole and streamed" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var collected: Collector = .{ .arena = arena };
    try collected.send(.{ .answer = "Zig 0.17 is current." });
    try collected.web_calls.append(arena, .{ .name = "web_search", .arguments = "{\"query\":\"zig release\"}", .summary = "8 results", .is_error = false });
    var out: std.Io.Writer.Allocating = .init(arena);
    try writeResponse(&out.writer, arena, &collected, .{ .id = "chatcmpl-x", .created = 1, .model = "m", .finish = .stop, .usage = .{ .prompt = 1, .cached = 0, .completion = 1, .reasoning = 0 }, .call_ids = &.{} });
    const parsed = try std.json.parseFromSliceLeaky(Value, arena, out.written(), .{});
    const message = parsed.object.get("choices").?.array.items[0].object.get("message").?.object;
    const call = message.get("nuclis_web_calls").?.array.items[0].object;
    try std.testing.expectEqualStrings("web_search", call.get("name").?.string);
    try std.testing.expectEqualStrings("8 results", call.get("summary").?.string);
    try std.testing.expect(!call.get("is_error").?.bool);
    try std.testing.expect(message.get("tool_calls") == null);

    try std.testing.expect(call.get("status") == null);
    try std.testing.expect(call.get("text") == null);

    var chunks: ChunkWriter = .{ .id = "chatcmpl-x", .created = 1, .model = "m", .include_usage = false };
    const Streamed = struct {
        fn of(a: Allocator, c: *ChunkWriter, report: Collector.WebCall) !std.json.ObjectMap {
            var stream: std.Io.Writer.Allocating = .init(a);
            try c.webCall(&stream.writer, a, report);
            const line = std.mem.trimEnd(u8, stream.written()["data: ".len..], "\n");
            const chunk = try std.json.parseFromSliceLeaky(Value, a, line, .{});
            const delta = chunk.object.get("choices").?.array.items[0].object.get("delta").?.object;
            return delta.get("nuclis_web_calls").?.array.items[0].object;
        }
    };
    // Two calls, each started then finished, share their index.
    for ([_]i64{ 0, 1 }) |index| {
        const started = try Streamed.of(arena, &chunks, .{ .name = "web_fetch", .arguments = "{}", .status = .started });
        try std.testing.expectEqual(index, started.get("index").?.integer);
        try std.testing.expectEqualStrings("started", started.get("status").?.string);
        try std.testing.expectEqualStrings("{}", started.get("arguments").?.string);
        try std.testing.expect(started.get("summary") == null and started.get("is_error") == null);
        const finished = try Streamed.of(arena, &chunks, .{ .name = "web_fetch", .arguments = "{}", .summary = "web_fetch: url is empty", .is_error = true });
        try std.testing.expectEqual(index, finished.get("index").?.integer);
        try std.testing.expectEqualStrings("finished", finished.get("status").?.string);
        try std.testing.expect(finished.get("is_error").?.bool);
    }
    // What the model read, only on a finished call that carries it.
    const read = try Streamed.of(arena, &chunks, .{ .name = "web_search", .arguments = "{}", .summary = "1 result", .text = "1. Title (2026-09-01)" });
    try std.testing.expectEqualStrings("1. Title (2026-09-01)", read.get("text").?.string);
}

test "nuclis_web_text asks for what the model read, and is a boolean" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var problem: Problem = .{};
    const on = try parse(arena, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"nuclis_web_text\":true}", &problem);
    try std.testing.expect(on.web_text);
    const off = try parse(arena, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}", &problem);
    try std.testing.expect(!off.web_text);
    try std.testing.expectError(error.Refused, parse(arena, "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"nuclis_web_text\":1}", &problem));
    try std.testing.expectEqualStrings("nuclis_web_text", problem.param.?);
}

test "efforts by OpenAI's names and the profile's" {
    try testing.expectEqual(@as(?Profile.Effort, .off), effortOf("none"));
    try testing.expectEqual(@as(?Profile.Effort, .low), effortOf("minimal"));
    try testing.expectEqual(@as(?Profile.Effort, .high), effortOf("high"));
    try testing.expectEqual(@as(?Profile.Effort, .xhigh), effortOf("max"));
    try testing.expectEqual(@as(?Profile.Effort, .off), effortOf("off"));
    try testing.expect(effortOf("auto") == null);
}

test "the response: reasoning, calls with their ids, null content beside calls, usage" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var collected: Collector = .{ .arena = arena };
    try collected.send(.{ .thinking = "Need the file." });
    try collected.send(.{ .tool_progress = .{ .bytes = 3 } });
    try collected.send(.{ .tool_call = .{ .id = 1, .name = "read", .arguments = "{\"path\":\"x\"}" } });
    const finish = finishReason(.eos, collected.calls.items.len);
    try testing.expectEqual(FinishReason.tool_calls, finish);
    var out: std.Io.Writer.Allocating = .init(arena);
    try writeResponse(&out.writer, arena, &collected, .{
        .id = "chatcmpl-x",
        .created = 1,
        .model = "m",
        .finish = finish,
        .usage = .{ .prompt = 100, .cached = 80, .completion = 12, .reasoning = 5 },
        .call_ids = &.{"call_1"},
    });
    const parsed = try std.json.parseFromSliceLeaky(Value, arena, out.written(), .{});
    const choice = parsed.object.get("choices").?.array.items[0].object;
    const message = choice.get("message").?.object;
    try testing.expect(message.get("content").? == .null);
    try testing.expectEqualStrings("Need the file.", message.get("reasoning_content").?.string);
    const call = message.get("tool_calls").?.array.items[0].object;
    try testing.expectEqualStrings("call_1", call.get("id").?.string);
    try testing.expectEqualStrings("{\"path\":\"x\"}", call.get("function").?.object.get("arguments").?.string);
    try testing.expectEqualStrings("tool_calls", choice.get("finish_reason").?.string);
    const usage = parsed.object.get("usage").?.object;
    try testing.expectEqual(@as(i64, 112), usage.get("total_tokens").?.integer);
    try testing.expectEqual(@as(i64, 80), usage.get("prompt_tokens_details").?.object.get("cached_tokens").?.integer);
    try testing.expectEqual(@as(i64, 5), usage.get("completion_tokens_details").?.object.get("reasoning_tokens").?.integer);
    try testing.expectEqual(FinishReason.length, finishReason(.token_budget, 0));
    try testing.expectEqual(FinishReason.stop, finishReason(.eos, 0));
}

test "invalid UTF-8 from the model becomes U+FFFD; ids are the prefix and 24 base62 characters" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try testing.expectEqualStrings("ok", try validUtf8(arena, "ok"));
    try testing.expectEqualStrings("a\u{FFFD}b\u{FFFD}", try validUtf8(arena, "a\xffb\xe2\x82"));
    const id = try newId(arena, testing.io, "call_");
    try testing.expectEqual(@as(usize, 29), id.len);
    try testing.expect(std.mem.startsWith(u8, id, "call_"));
}

test "a stream: the role first, deltas per channel, a split code point held whole, a call, the end" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var out: std.Io.Writer.Allocating = .init(arena);
    var w: ChunkWriter = .{ .id = "chatcmpl-x", .created = 1, .model = "m", .include_usage = true };
    try w.start(&out.writer);
    try w.event(&out.writer, arena, .{ .thinking = "Hm" }, "");
    try w.event(&out.writer, arena, .{ .answer = "caf\xc3" }, "");
    try w.event(&out.writer, arena, .{ .answer = "\xa9!" }, "");
    try w.event(&out.writer, arena, .{ .tool_progress = .{ .bytes = 4 } }, "");
    try w.event(&out.writer, arena, .{ .tool_call = .{ .id = 1, .name = "read", .arguments = "{\"path\":\"x\"}" } }, "call_1");
    try w.finish(&out.writer, .tool_calls, .{ .prompt = 10, .cached = 4, .completion = 6, .reasoning = 1 });

    var events: std.ArrayList(Value) = .empty;
    var lines = std.mem.splitSequence(u8, out.written(), "\n\n");
    var done = false;
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        try testing.expect(std.mem.startsWith(u8, line, "data: "));
        try testing.expect(std.mem.indexOfScalar(u8, line, '\n') == null);
        const payload = line["data: ".len..];
        if (std.mem.eql(u8, payload, "[DONE]")) {
            done = true;
            continue;
        }
        try testing.expect(!done);
        try events.append(arena, try std.json.parseFromSliceLeaky(Value, arena, payload, .{}));
    }
    try testing.expect(done);
    try testing.expectEqual(@as(usize, 7), events.items.len);
    const delta = struct {
        fn of(v: Value) std.json.ObjectMap {
            return v.object.get("choices").?.array.items[0].object.get("delta").?.object;
        }
    }.of;
    try testing.expectEqualStrings("chat.completion.chunk", events.items[0].object.get("object").?.string);
    try testing.expectEqualStrings("assistant", delta(events.items[0]).get("role").?.string);
    try testing.expectEqualStrings("Hm", delta(events.items[1]).get("reasoning_content").?.string);
    try testing.expectEqualStrings("caf", delta(events.items[2]).get("content").?.string);
    try testing.expectEqualStrings("\u{e9}!", delta(events.items[3]).get("content").?.string);
    const call = delta(events.items[4]).get("tool_calls").?.array.items[0].object;
    try testing.expectEqual(@as(i64, 0), call.get("index").?.integer);
    try testing.expectEqualStrings("call_1", call.get("id").?.string);
    try testing.expectEqualStrings("{\"path\":\"x\"}", call.get("function").?.object.get("arguments").?.string);
    const last = events.items[5].object.get("choices").?.array.items[0].object;
    try testing.expectEqualStrings("tool_calls", last.get("finish_reason").?.string);
    try testing.expect(events.items[1].object.get("choices").?.array.items[0].object.get("finish_reason").? == .null);
    const usage = events.items[6];
    try testing.expectEqual(@as(usize, 0), usage.object.get("choices").?.array.items.len);
    try testing.expectEqual(@as(i64, 16), usage.object.get("usage").?.object.get("total_tokens").?.integer);
}

test "a code point still incomplete at the end becomes U+FFFD; no usage chunk unless asked" {
    var arena_state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var out: std.Io.Writer.Allocating = .init(arena);
    var w: ChunkWriter = .{ .id = "c", .created = 1, .model = "m", .include_usage = false };
    try w.event(&out.writer, arena, .{ .answer = "a\xe2\x82" }, "");
    try w.finish(&out.writer, .length, .{ .prompt = 1, .cached = 0, .completion = 2, .reasoning = 0 });
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"content\":\"a\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"content\":\"\u{FFFD}\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "\"finish_reason\":\"length\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.written(), "usage") == null);
    try testing.expectEqual(@as(usize, 4), completeLength("ab\xe2\x82\xac"[0..2] ++ "cd"));
    try testing.expectEqual(@as(usize, 1), completeLength("a\xf0\x9f\x98"));
    try testing.expectEqual(@as(usize, 2), completeLength("a\xff"));
}

test "an error inside a stream is one data line" {
    var out: std.Io.Writer.Allocating = .init(testing.allocator);
    defer out.deinit();
    try writeStreamError(&out.writer, .init(.internal_server_error, "model_failed", "x"));
    try testing.expect(std.mem.startsWith(u8, out.written(), "data: {\"error\":{\"code\":\"model_failed\""));
    try testing.expect(std.mem.endsWith(u8, out.written(), "}}\n\n"));
}

test "fuzz chat: any body is a request or a refusal" {
    const fuzz = @import("inference").fuzz;
    const Case = struct {
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [fuzz.max_input]u8 = undefined;
            const body = fuzz.bytes(smith, &buf);
            var arena: std.heap.ArenaAllocator = .init(testing.allocator);
            defer arena.deinit();
            var problem: Problem = .{};
            _ = parseWith(arena.allocator(), body, &problem, .{ .web = body.len % 2 == 0 }) catch |err| switch (err) {
                error.Refused => try testing.expect(problem.code.len > 0),
                error.OutOfMemory => return err,
            };
        }
    };
    try testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        \\{"model":"m","stream":true,"stream_options":{"include_usage":true},"max_completion_tokens":4294967296,"temperature":-1,"top_p":2,"seed":-9223372036854775808,
        \\ "messages":[{"role":"developer","content":"terse"},{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,aGk="}},{"type":"input_audio","input_audio":{"data":"aGk=","format":"wav"}}]},
        \\  {"role":"assistant","content":null,"reasoning_content":"r","tool_calls":[{"id":"c|1","type":"function","function":{"name":"read","arguments":"{\"path\":\"x\"}"}}]},
        \\  {"role":"tool","tool_call_id":"c|1","content":"hello"}],
        \\ "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object"}}},{"type":"web_search"}],"tool_choice":"auto","reasoning_effort":"high"}
        ,
        \\{"messages":[{"role":"tool","tool_call_id":"nope","content":[]}],"n":2,"logprobs":true,"stop":["a","b","c","d","e"]}
        ,
        \\{"messages":[],"tools":[{"type":"function","function":{"name":"","parameters":[]}}],"tool_choice":{"type":"function","function":{"name":"x"}}}
        ,
        "[1,2",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"\\ud800\"}]}",
    }) });
}
