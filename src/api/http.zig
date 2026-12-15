//! The API's transport: one connection's HTTP/1.1 requests (keep-alive, no
//! pipelining) over any reader and writer, each request read whole into the
//! connection's arena, handed to a `Handler`, and answered with
//! `Content-Length` in one flush, or streamed in chunks when the response
//! carries a `Stream`. Knows no route and no model; transport
//! failures answer with the shared error body and close. The arena is reset
//! after every response, so nothing of a request outlives it. Every
//! response is logged when a log is given. A response may instead upgrade
//! the connection to a WebSocket (`Upgrade`, `websocket.zig`): the route
//! then owns the connection until it closes. With a `request_log.Book`,
//! every request but the quiet path's gets an id (`x-request-id`), the
//! client's `x-client-request-id` echoed, and a start and an end line.
const std = @import("std");
const repeat = @import("../text.zig").repeat;
const deadline = @import("deadline.zig");
const errors = @import("errors.zig");
const log_mod = @import("log.zig");
const request_log = @import("request_log.zig");
const websocket = @import("websocket.zig");

/// TypeSafe's "overloaded", which Jev clients retry with backoff; no
/// standard code says "the queue is full, come back" as plainly.
pub const overloaded: std.http.Status = @fromBackingInt(529);
/// nginx's "client closed request", logged only: nothing is sent.
const client_closed: std.http.Status = @fromBackingInt(499);

fn reason(status: std.http.Status) []const u8 {
    return if (status == overloaded) "Overloaded" else status.phrase() orelse "";
}

pub const Limits = struct {
    /// The request line and headers; the connection's read buffer must be at
    /// least this large.
    max_head: usize = 16 * 1024,
    max_body: usize = 4 * 1024 * 1024,
    /// The whole head of a request, idle keep-alive time included.
    head_timeout_ns: i64 = 10 * std.time.ns_per_s,
    /// Between two pieces of a body.
    body_idle_timeout_ns: i64 = 30 * std.time.ns_per_s,
    /// One write's wait for a client that does not read.
    write_timeout_ns: i64 = 30 * std.time.ns_per_s,

    pub fn durations(self: Limits) deadline.Guard.Durations {
        return .{ .head_ns = self.head_timeout_ns, .body_idle_ns = self.body_idle_timeout_ns, .write_ns = self.write_timeout_ns };
    }
};

pub const Request = struct {
    method: std.http.Method,
    /// The target before any `?`.
    path: []const u8,
    /// After the `?`, empty when there is none.
    query: []const u8,
    body: []const u8,
    /// The `content-type` header, if any.
    content_type: ?[]const u8 = null,
    /// A GET's `if-none-match` header, if any.
    if_none_match: ?[]const u8 = null,
    /// The client's socket, when there is one (none in tests).
    peer: ?Peer = null,
    /// Set when a GET's `upgrade` header names `websocket`; the route
    /// checks it (`websocket.refusal`) before answering with an `Upgrade`.
    websocket: ?websocket.Handshake = null,
    /// What the handler records for the request log's end line; a stream or
    /// a session keeps a copy until it ends.
    fields: request_log.Fields = .{},

    /// The value of `name` in the query (`a=1&b`: `b` is ""), or null.
    pub fn param(self: Request, name: []const u8) ?[]const u8 {
        var it = std.mem.splitScalar(u8, self.query, '&');
        while (it.next()) |pair| {
            const eq = std.mem.indexOfScalar(u8, pair, '=') orelse pair.len;
            if (std.mem.eql(u8, pair[0..eq], name)) return if (eq < pair.len) pair[eq + 1 ..] else "";
        }
        return null;
    }
};

pub const Response = struct {
    status: std.http.Status = .ok,
    body: []const u8,
    content_type: []const u8 = "application/json",
    /// Ask the transport to close the connection after this response.
    close: bool = false,
    /// One line for the log: what was done, or the error.
    note: []const u8 = "",
    /// Set for a body written as it is produced; `body` is then unused.
    stream: ?Stream = null,
    /// Set to switch the connection to a WebSocket: the transport answers
    /// `101` and hands the connection over; the rest of the response is unused.
    upgrade: ?Upgrade = null,
    /// One more header (a `426`'s `upgrade` or `sec-websocket-version`).
    extra_header: ?std.http.Header = null,
    /// The error this response reports, for the request log.
    failure: ?errors.ApiError = null,

    pub fn fromError(arena: std.mem.Allocator, err: errors.ApiError) Response {
        return .{ .status = err.status, .body = errors.body(arena, err), .note = noteOf(arena, err), .failure = err };
    }
};

/// The client's end of the connection, for a handler that waits long: it
/// asks whether the client has gone without consuming what it may send.
pub const Peer = struct {
    handle: std.posix.socket_t,
    /// The connection's deadlines, when the watch guards it.
    guard: ?*deadline.Guard = null,

    /// True once the client closed or reset the connection.
    pub fn gone(self: Peer) bool {
        var byte: [1]u8 = undefined;
        const n = std.c.recv(self.handle, &byte, 1, std.c.MSG.PEEK | std.c.MSG.DONTWAIT);
        if (n > 0) return false;
        if (n == 0) return true;
        return switch (std.c.errno(n)) {
            .AGAIN, .INTR => false,
            else => true,
        };
    }
};

/// A response body written after the head, on the connection's task:
/// `transfer-encoding: chunked`, or for an HTTP/1.0 client the body until
/// the connection closes. The head is flushed before `write` runs. `write`
/// runs exactly once, even when the head could not be sent (its sends then
/// fail), so a stream that owns work can always release it. It returns
/// false when the stream failed, which closes the connection; `context`
/// must outlive it.
pub const Stream = struct {
    context: *anyopaque,
    write: *const fn (context: *anyopaque, io: std.Io, body: *Body) bool,
    /// The log's note once `write` returned, when it says more than the
    /// response's own. Called once, also when nothing prints it: a route
    /// fills its request log fields here.
    note: ?*const fn (context: *anyopaque) []const u8 = null,
};

/// A WebSocket session on the connection, after the transport sent `101
/// Switching Protocols`. `run` reads frames from `in` and writes them to
/// `out` until it is done; the connection then closes. It is not called
/// when the `101` could not be sent, so the route may own nothing before
/// it runs; `context` must outlive it.
pub const Upgrade = struct {
    context: *anyopaque,
    run: *const fn (context: *anyopaque, io: std.Io, in: *std.Io.Reader, out: *std.Io.Writer) void,
    /// The log's note once `run` returned.
    note: ?*const fn (context: *anyopaque) []const u8 = null,
};

/// What a `Stream` writes through.
pub const Body = struct {
    /// Null when the head could not be sent: every send fails.
    inner: ?*std.http.BodyWriter,
    /// Bytes sent so far, for the log.
    bytes: usize = 0,

    /// Writes `bytes` and flushes them to the client: one chunk.
    pub fn send(self: *Body, bytes: []const u8) std.Io.Writer.Error!void {
        const inner = self.inner orelse return error.WriteFailed;
        try inner.writer.writeAll(bytes);
        try inner.writer.flush();
        try inner.flush();
        self.bytes += bytes.len;
    }
};

/// What answers a request. `handle` never fails: an expected failure is an
/// error response; `arena` lives until the response is written.
pub const Handler = struct {
    context: *anyopaque,
    handle: *const fn (context: *anyopaque, arena: std.mem.Allocator, io: std.Io, request: Request) Response,
    /// The body limit for `path` when it differs from the transport's;
    /// asked before the body is read.
    body_limit: ?*const fn (context: *anyopaque, path: []const u8) ?usize = null,
};

pub fn noteOf(arena: std.mem.Allocator, err: errors.ApiError) []const u8 {
    return arena.print("{s}: {s}", .{ err.code, err.message }) catch err.code;
}

/// Serves requests from `in` until the client closes, asks to close, or a
/// transport failure ends the connection. `in`'s buffer holds the head, so
/// the head limit is the smaller of `limits.max_head` and that buffer.
pub fn serve(gpa: std.mem.Allocator, io: std.Io, in: *std.Io.Reader, out: *std.Io.Writer, handler: Handler, limits: Limits, log: ?*log_mod.Log, book: ?*request_log.Book, peer: ?Peer) void {
    var server = std.http.Server.init(in, out);
    server.reader.max_head_len = @min(limits.max_head, in.buffer.len);
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    while (true) {
        // A large body's pages are returned; the common small request reuses
        // what the previous one allocated.
        _ = arena_state.reset(.{ .retain_with_limit = 256 * 1024 });
        const arena = arena_state.allocator();
        if (!serveOne(arena, io, &server, handler, limits, log, book, peer)) return;
    }
}

/// One request and its response; false when the connection is done.
fn serveOne(arena: std.mem.Allocator, io: std.Io, server: *std.http.Server, handler: Handler, limits: Limits, log: ?*log_mod.Log, book: ?*request_log.Book, peer: ?Peer) bool {
    const guard = if (peer) |p| p.guard else null;
    if (guard) |g| g.enter(.head);
    var request = server.receiveHead() catch |err| {
        // The socket is shut down: nothing can be sent, the log says why.
        if (guard) |g| if (g.expired.load(.acquire)) {
            if (log) |l| l.request(io, .{ .method = null, .path = "-", .status = .request_timeout, .duration_ns = 0, .bytes_out = 0, .note = "timeout: no complete request head in time" });
            return false;
        };
        const refusal: ?errors.ApiError = switch (err) {
            error.HttpConnectionClosing, error.HttpRequestTruncated, error.ReadFailed => null,
            error.HttpHeadersOversize => .init(.request_header_fields_too_large, "headers_too_large", "the request line and headers exceed the limit"),
            error.HttpHeadersInvalid => .init(.bad_request, "bad_request", "malformed HTTP request"),
        };
        if (refusal) |r| {
            const body = errors.body(arena, r);
            var record: request_log.Record = .init(io);
            if (book) |b| b.begin(io, &record);
            writeClosing(server.out, r.status, body, if (book != null) &record.id else null) catch {};
            if (book) |b| {
                (request_log.Fields{ .record = &record, .book = b, .io = io }).fail(r);
                b.finish(io, &record, .{ .status = r.status, .bytes_out = body.len });
            }
            if (log) |l| l.request(io, .{ .method = null, .path = "-", .status = r.status, .duration_ns = 0, .bytes_out = body.len, .note = noteOf(arena, r) });
        }
        return false;
    };
    if (guard) |g| g.enter(.body);
    var exchange: Exchange = .{ .request = &request, .arena = arena, .io = io, .log = log, .started = std.Io.Clock.awake.now(io), .method = request.head.method, .guard = guard };
    // A connection that ends before the request is read never responds;
    // its record must still leave the book before the arena is reset.
    defer exchange.finish(client_closed, .init(client_closed, "client_closed", "the connection ended before the request was read"), 0);
    // The head's strings die when the body is read: copy what is kept.
    const target = arena.dupe(u8, request.head.target) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory"));
    const question = std.mem.indexOfScalar(u8, target, '?');
    var parsed: Request = .{
        .method = request.head.method,
        .path = target[0 .. question orelse target.len],
        .query = if (question) |q| target[q + 1 ..] else "",
        .body = "",
        .content_type = if (request.head.content_type) |c| arena.dupe(u8, c) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory")) else null,
        .peer = peer,
    };
    exchange.path = parsed.path;
    if (book) |b| if (b.logs(parsed.method, parsed.path)) {
        const record = arena.create(request_log.Record) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory"));
        record.* = .init(io);
        record.method = parsed.method;
        record.path = parsed.path;
        var headers = request.iterateHeaders();
        while (headers.next()) |h| if (std.ascii.eqlIgnoreCase(h.name, "x-client-request-id")) {
            record.setClientId(arena.dupe(u8, h.value) catch "");
        };
        b.begin(io, record);
        exchange.record = record;
        exchange.book = b;
        parsed.fields = .{ .record = record, .book = b, .io = io };
    };
    if (@import("../panic_hook.zig").enabled and std.mem.eql(u8, parsed.path, "/v1/debug/panic")) @import("../panic_hook.zig").at("serve");
    if (request.head.method == .GET or request.head.method == .HEAD) {
        var headers = request.iterateHeaders();
        parsed.websocket = websocket.readHandshake(arena, &headers) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory"));
        if (parsed.websocket) |h| exchange.websocket_key = h.key;
        var conditional = request.iterateHeaders();
        while (conditional.next()) |h| if (std.ascii.eqlIgnoreCase(h.name, "if-none-match")) {
            parsed.if_none_match = arena.dupe(u8, h.value) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory"));
        };
    }
    // Refused before any route: every later response would meet it again.
    if (request.head.expect) |expect| if (!std.mem.eql(u8, expect, "100-continue")) {
        request.head.expect = null;
        return exchange.fail(.init(.expectation_failed, "bad_request", "unsupported Expect header"));
    };
    if (request.head.transfer_compression != .identity)
        return exchange.fail(.init(.unsupported_media_type, "unsupported_encoding", "compressed request bodies are not accepted"));
    if (request.head.method.requestHasBody()) {
        const max_body = (if (handler.body_limit) |limit| limit(handler.context, parsed.path) else null) orelse limits.max_body;
        if (request.head.content_length) |length| if (length > max_body)
            return exchange.fail(.init(.payload_too_large, "payload_too_large", "the request body exceeds the limit"));
        // HTTP/1.1: a request with neither length nor chunking has no body.
        if (request.head.transfer_encoding == .none and request.head.content_length == null) request.head.content_length = 0;
        const body_reader = request.readerExpectContinue(&.{}) catch |err| return switch (err) {
            error.HttpExpectationFailed => blk: {
                request.head.expect = null;
                break :blk exchange.fail(.init(.expectation_failed, "bad_request", "unsupported Expect header"));
            },
            error.WriteFailed => false,
        };
        // A known length is read into one allocation: a growing one would
        // leave its earlier copies in the arena, several times a large body.
        if (request.head.content_length) |length| {
            const body = arena.alloc(u8, @intCast(length)) catch return exchange.fail(.init(.internal_server_error, "internal", "out of memory")); // checked: at most `max_body`, checked above
            body_reader.readSliceAll(body) catch return false;
            parsed.body = body;
        } else parsed.body = body_reader.allocRemaining(arena, .limited(max_body)) catch |err| return switch (err) {
            error.StreamTooLong => exchange.fail(.init(.payload_too_large, "payload_too_large", "the request body exceeds the limit")),
            error.OutOfMemory => exchange.fail(.init(.internal_server_error, "internal", "out of memory")),
            error.ReadFailed => false,
        };
    }
    exchange.bytes_in = parsed.body.len;
    const response = handler.handle(handler.context, arena, io, parsed);
    return exchange.respond(response) and !response.close;
}

/// One request's response, written and logged.
const Exchange = struct {
    request: *std.http.Server.Request,
    arena: std.mem.Allocator,
    io: std.Io,
    log: ?*log_mod.Log,
    started: std.Io.Timestamp,
    method: std.http.Method,
    path: []const u8 = "?",
    /// The handshake's `sec-websocket-key`, for an `Upgrade` response.
    websocket_key: []const u8 = "",
    /// Set when the request is in the book: begun, and finished here.
    record: ?*request_log.Record = null,
    book: ?*request_log.Book = null,
    bytes_in: usize = 0,
    guard: ?*deadline.Guard = null,

    /// `x-request-id` and the client's id echoed, as many as apply.
    fn idHeaders(self: *const Exchange, into: []std.http.Header) usize {
        const record = self.record orelse return 0;
        into[0] = .{ .name = "x-request-id", .value = &record.id };
        if (record.client_id.len == 0) return 1;
        into[1] = .{ .name = "x-client-request-id", .value = record.client_id };
        return 2;
    }

    /// The end line, once the response, its stream, or its session is done.
    fn finish(self: *Exchange, status: std.http.Status, failure: ?errors.ApiError, bytes_out: usize) void {
        const record = self.record orelse return;
        const book = self.book.?; // checked: `record` is set only with a book
        if (failure) |f| (request_log.Fields{ .record = record, .book = book, .io = self.io }).fail(f);
        book.finish(self.io, record, .{ .status = status, .bytes_in = self.bytes_in, .bytes_out = bytes_out });
        self.record = null;
    }

    /// An error response that ends the connection: the request may not
    /// have been read whole.
    fn fail(self: *Exchange, err: errors.ApiError) bool {
        var response: Response = .fromError(self.arena, err);
        response.close = true;
        _ = self.respond(response);
        return false;
    }

    /// Whether the connection stays open.
    fn respond(self: *Exchange, response: Response) bool {
        if (response.upgrade) |upgrade| return self.respondUpgrade(response, upgrade);
        if (response.stream) |stream| return self.respondStream(response, stream);
        const request = self.request;
        var headers: [4]std.http.Header = undefined;
        headers[0] = .{ .name = "content-type", .value = response.content_type };
        var n: usize = 1;
        if (response.extra_header) |h| {
            headers[n] = h;
            n += 1;
        }
        n += self.idHeaders(headers[n..]);
        const sent = if (request.respond(response.body, .{
            // An HTTP/1.0 client keeps the connection only when told so.
            .version = request.head.version,
            .status = response.status,
            .reason = reason(response.status),
            .keep_alive = !response.close,
            .extra_headers = headers[0..n],
        })) |_| true else |_| false;
        self.finish(response.status, response.failure, response.body.len);
        if (self.log) |l| l.request(self.io, .{
            .method = self.method,
            .path = self.path,
            .status = response.status,
            .duration_ns = @intCast(@max(0, self.started.durationTo(std.Io.Clock.awake.now(self.io)).toNanoseconds())), // checked: non-negative, and an exchange lasts less than 584 years
            .bytes_out = response.body.len,
            .note = response.note,
        });
        return sent and request.head.keep_alive and !response.close;
    }

    /// `101` with the accept value (RFC 6455 § 4.2.2), then the session;
    /// the connection never serves another request.
    fn respondUpgrade(self: *Exchange, response: Response, upgrade: Upgrade) bool {
        const out = self.request.server.out;
        const accept = websocket.accept(self.websocket_key);
        var ids: [2]std.http.Header = undefined;
        const n = self.idHeaders(&ids);
        const sent = if (writeUpgrade(out, &accept, ids[0..n])) |_| true else |_| false;
        if (self.guard) |g| g.enter(.session);
        if (sent) upgrade.run(upgrade.context, self.io, self.request.server.reader.in, out);
        self.finish(.switching_protocols, null, 0);
        if (self.log) |l| l.request(self.io, .{
            .method = self.method,
            .path = self.path,
            .status = .switching_protocols,
            .duration_ns = @intCast(@max(0, self.started.durationTo(std.Io.Clock.awake.now(self.io)).toNanoseconds())), // checked: non-negative, and an exchange lasts less than 584 years
            .bytes_out = 0,
            .note = if (!sent) "the 101 could not be sent" else if (upgrade.note) |note| note(upgrade.context) else response.note,
        });
        return false;
    }

    fn respondStream(self: *Exchange, response: Response, stream: Stream) bool {
        const request = self.request;
        // HTTP/1.0 has no chunked encoding: the end of the connection ends the body.
        const http10 = request.head.version == .@"HTTP/1.0";
        const keep_alive = !response.close and !http10 and request.head.keep_alive;
        var buffer: [4096]u8 = undefined;
        var bytes: usize = 0;
        var headers: [5]std.http.Header = undefined;
        headers[0] = .{ .name = "content-type", .value = response.content_type };
        headers[1] = .{ .name = "cache-control", .value = "no-cache" };
        var n: usize = 2;
        if (response.extra_header) |h| {
            headers[n] = h;
            n += 1;
        }
        n += self.idHeaders(headers[n..]);
        const sent = if (request.respondStreaming(&buffer, .{ .respond_options = .{
            .version = request.head.version,
            .status = response.status,
            .reason = reason(response.status),
            .keep_alive = keep_alive,
            .transfer_encoding = if (http10) .none else null,
            .extra_headers = headers[0..n],
        } })) |writer| blk: {
            var inner = writer;
            var body: Body = .{ .inner = &inner };
            defer bytes = body.bytes;
            inner.flush() catch {
                body.inner = null;
                _ = stream.write(stream.context, self.io, &body);
                break :blk false;
            };
            if (!stream.write(stream.context, self.io, &body)) break :blk false;
            inner.end() catch break :blk false;
            break :blk true;
        } else |_| blk: {
            var body: Body = .{ .inner = null };
            _ = stream.write(stream.context, self.io, &body);
            break :blk false;
        };
        // Asked whether or not there is a log: it also fills the request log's fields.
        const note = if (stream.note) |note| note(stream.context) else response.note;
        if (self.log) |l| l.request(self.io, .{
            .method = self.method,
            .path = self.path,
            .status = response.status,
            .duration_ns = @intCast(@max(0, self.started.durationTo(std.Io.Clock.awake.now(self.io)).toNanoseconds())), // checked: non-negative, and an exchange lasts less than 584 years
            .bytes_out = bytes,
            .note = note,
        });
        self.finish(response.status, response.failure, bytes);
        return sent and keep_alive;
    }
};

/// A whole response with `connection: close`, outside any request: the
/// transport's refusals and the accept loop's `busy`.
pub fn writeClosing(out: *std.Io.Writer, status: std.http.Status, body: []const u8, id: ?[]const u8) std.Io.Writer.Error!void {
    try out.print("HTTP/1.1 {d} {s}\r\nconnection: close\r\ncontent-type: application/json\r\ncontent-length: {d}\r\n", .{ @backingInt(status), reason(status), body.len });
    if (id) |v| try out.print("x-request-id: {s}\r\n", .{v});
    try out.print("\r\n{s}", .{body});
    try out.flush();
}

fn writeUpgrade(out: *std.Io.Writer, accept: []const u8, headers: []const std.http.Header) std.Io.Writer.Error!void {
    try out.print("HTTP/1.1 101 Switching Protocols\r\nupgrade: websocket\r\nconnection: Upgrade\r\nsec-websocket-accept: {s}\r\n", .{accept});
    for (headers) |h| try out.print("{s}: {s}\r\n", .{ h.name, h.value });
    try out.writeAll("\r\n");
    try out.flush();
}

// ----- tests: in-memory streams, a handler that echoes -----

const Echo = struct {
    calls: usize = 0,
    fields: request_log.Fields = .{},

    fn handle(context: *anyopaque, arena: std.mem.Allocator, io: std.Io, request: Request) Response {
        _ = io;
        const self: *Echo = @ptrCast(@alignCast(context));
        self.calls += 1;
        self.fields = request.fields;
        if (std.mem.eql(u8, request.path, "/stream"))
            return .{ .body = "", .content_type = "text/event-stream", .stream = .{ .context = self, .write = writeStream, .note = streamNote } };
        if (std.mem.eql(u8, request.path, "/broken"))
            return .{ .body = "", .content_type = "text/event-stream", .stream = .{ .context = self, .write = writeBroken } };
        if (std.mem.eql(u8, request.path, "/ws")) {
            const h = request.websocket orelse {
                var r: Response = .fromError(arena, .init(.upgrade_required, "upgrade_required", "a WebSocket route"));
                r.extra_header = .{ .name = "upgrade", .value = "websocket" };
                return r;
            };
            if (websocket.refusal(h, request.method)) |refused| return .fromError(arena, refused);
            return .{ .body = "", .upgrade = .{ .context = self, .run = runEcho } };
        }
        const text = arena.print("{s} {s} q={s} explain={s} body={s}", .{ @tagName(request.method), request.path, request.query, request.param("explain") orelse "-", request.body }) catch unreachable;
        return .{ .body = text, .content_type = "text/plain" };
    }

    fn bodyLimit(context: *anyopaque, path: []const u8) ?usize {
        _ = context;
        return if (std.mem.eql(u8, path, "/big")) 1000 else null;
    }

    fn writeStream(context: *anyopaque, io: std.Io, body: *Body) bool {
        _ = context;
        _ = io;
        for ([_][]const u8{ "data: a\n\n", "data: bc\n\n", "data: def\n\n" }) |piece| body.send(piece) catch return false;
        return true;
    }

    fn streamNote(context: *anyopaque) []const u8 {
        const self: *Echo = @ptrCast(@alignCast(context));
        self.fields.int("pieces", 3);
        return "three pieces";
    }

    /// Answers the first message with its text, then closes.
    fn runEcho(context: *anyopaque, io: std.Io, in: *std.Io.Reader, out: *std.Io.Writer) void {
        _ = context;
        _ = io;
        var reader: websocket.Reader = .{ .in = in, .max_message = 64 };
        defer reader.deinit(std.testing.allocator);
        const message = reader.next(std.testing.allocator) catch return;
        websocket.writeFrame(out, .text, message.text) catch return;
        websocket.writeClose(out, websocket.Code.normal, "") catch return;
        out.flush() catch return;
    }

    fn writeBroken(context: *anyopaque, io: std.Io, body: *Body) bool {
        _ = context;
        _ = io;
        body.send("data: x\n\n") catch return false;
        return false;
    }
};

/// Serves `input` as a socket would deliver it: through a read buffer of
/// `limits.max_head` bytes, in pieces of at most 7.
fn roundTrip(input: []const u8, limits: Limits, echo: *Echo) ![]u8 {
    const read_buffer = try std.testing.allocator.alloc(u8, limits.max_head);
    defer std.testing.allocator.free(read_buffer);
    var in: std.testing.Reader = .init(read_buffer, &.{.{ .buffer = input }});
    in.artificial_limit = .limited(7);
    var buffer: [64 * 1024]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    serve(std.testing.allocator, std.testing.io, &in.interface, &out, .{ .context = echo, .handle = Echo.handle, .body_limit = Echo.bodyLimit }, limits, null, null, null);
    return std.testing.allocator.dupe(u8, out.buffered());
}

/// `roundTrip` with a book: ids, the echo, and the in-flight list.
fn roundTripBook(input: []const u8, echo: *Echo, book: *request_log.Book) ![]u8 {
    var in: std.Io.Reader = .fixed(input);
    var buffer: [64 * 1024]u8 = undefined;
    var out: std.Io.Writer = .fixed(&buffer);
    serve(std.testing.allocator, std.testing.io, &in, &out, .{ .context = echo, .handle = Echo.handle, .body_limit = Echo.bodyLimit }, .{ .max_head = 1024 }, null, book, null);
    return std.testing.allocator.dupe(u8, out.buffered());
}

fn expectContains(haystack: []const u8, needles: []const []const u8) !void {
    for (needles) |n| if (std.mem.indexOf(u8, haystack, n) == null) {
        std.debug.print("missing {s} in:\n{s}\n", .{ n, haystack });
        return error.TestExpectedContains;
    };
}

test "keep-alive serves every request on the connection, bodies by length and by chunks" {
    var echo: Echo = .{};
    const input = "GET /v1/health?explain=1 HTTP/1.1\r\nhost: x\r\n\r\n" ++
        "POST /v1/decisions HTTP/1.1\r\ncontent-length: 5\r\n\r\nhello" ++
        "POST /a HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n" ++
        "POST /empty HTTP/1.1\r\nconnection: close\r\n\r\n";
    const output = try roundTrip(input, .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 4), echo.calls);
    try expectContains(output, &.{ "GET /v1/health q=explain=1 explain=1 body=", "POST /v1/decisions q= explain=- body=hello", "POST /a q= explain=- body=abcde", "POST /empty q= explain=- body=", "content-type: text/plain", "connection: close" });
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, output, "HTTP/1.1 200 OK"));
}

test "oversized heads and bodies, malformed requests: an error body, then close" {
    const cases = [_]struct { input: []const u8, status: []const u8, code: []const u8 }{
        .{ .input = "GET /" ++ repeat("a", 300) ++ " HTTP/1.1\r\n\r\nGET / HTTP/1.1\r\n\r\n", .status = "431", .code = "headers_too_large" },
        .{ .input = "POST / HTTP/1.1\r\ncontent-length: 101\r\n\r\n" ++ repeat("x", 101) ++ "GET / HTTP/1.1\r\n\r\n", .status = "413", .code = "payload_too_large" },
        .{ .input = "POST / HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n80\r\n" ++ repeat("x", 128) ++ "\r\n0\r\n\r\n", .status = "413", .code = "payload_too_large" },
        .{ .input = "BREW / HTTP/1.1\r\n\r\n", .status = "400", .code = "bad_request" },
        .{ .input = "GET / HTTP/1.1\r\n broken\r\n\r\n", .status = "400", .code = "bad_request" },
        .{ .input = "POST / HTTP/1.1\r\ncontent-encoding: gzip\r\ncontent-length: 1\r\n\r\nx", .status = "415", .code = "unsupported_encoding" },
        .{ .input = "POST / HTTP/1.1\r\nexpect: tea\r\ncontent-length: 1\r\n\r\nx", .status = "417", .code = "bad_request" },
        .{ .input = "GET / HTTP/1.1\r\nexpect: tea\r\n\r\n", .status = "417", .code = "bad_request" },
        .{ .input = "POST / HTTP/1.1\r\nexpect: tea\r\ncontent-length: 99999999\r\n\r\n", .status = "417", .code = "bad_request" },
    };
    for (cases) |case| {
        errdefer std.debug.print("case: {s}\n", .{case.input[0..@min(case.input.len, 60)]});
        var echo: Echo = .{};
        const output = try roundTrip(case.input, .{ .max_head = 256, .max_body = 100 }, &echo);
        defer std.testing.allocator.free(output);
        try std.testing.expectEqual(@as(usize, 0), echo.calls);
        try std.testing.expect(std.mem.startsWith(u8, output, "HTTP/1.1 "));
        try expectContains(output, &.{ case.status, case.code, "connection: close" });
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, output, "HTTP/1.1 "));
    }
}

test "an HTTP/1.0 client is answered in 1.0, kept alive only when it asks" {
    var echo: Echo = .{};
    const output = try roundTrip("GET /a HTTP/1.0\r\nconnection: keep-alive\r\n\r\nGET /b HTTP/1.0\r\n\r\nGET /c HTTP/1.0\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 2), echo.calls);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, output, "HTTP/1.0 200 OK"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, output, "connection: keep-alive"));
}

test "a client that closes mid-head or between requests gets nothing more" {
    var echo: Echo = .{};
    const empty = try roundTrip("", .{ .max_head = 256 }, &echo);
    defer std.testing.allocator.free(empty);
    try std.testing.expectEqualStrings("", empty);
    const truncated = try roundTrip("GET / HTTP/1.1\r\nhost:", .{ .max_head = 256 }, &echo);
    defer std.testing.allocator.free(truncated);
    try std.testing.expectEqualStrings("", truncated);
    try std.testing.expectEqual(@as(usize, 0), echo.calls);
}

test "a streamed response goes out in chunks and the connection serves the next request" {
    var echo: Echo = .{};
    const output = try roundTrip("POST /stream HTTP/1.1\r\ncontent-length: 2\r\n\r\n{}GET /after HTTP/1.1\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 2), echo.calls);
    try expectContains(output, &.{ "transfer-encoding: chunked", "content-type: text/event-stream", "cache-control: no-cache", "data: a\n\n\r\n", "data: bc\n\n\r\n", "data: def\n\n\r\n", "0\r\n\r\n", "GET /after" });
    const head = output[0..std.mem.indexOf(u8, output, "\r\n\r\n").?];
    try std.testing.expect(std.mem.indexOf(u8, head, "content-length") == null);
}

test "a stream that fails midway ends the connection" {
    var echo: Echo = .{};
    const output = try roundTrip("POST /broken HTTP/1.1\r\ncontent-length: 0\r\n\r\nGET /after HTTP/1.1\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 1), echo.calls);
    try expectContains(output, &.{"data: x"});
    try std.testing.expect(std.mem.indexOf(u8, output, "GET /after") == null);
}

test "an HTTP/1.0 client gets a stream without chunks, then the connection closes" {
    var echo: Echo = .{};
    const output = try roundTrip("POST /stream HTTP/1.0\r\nconnection: keep-alive\r\ncontent-length: 0\r\n\r\nGET /after HTTP/1.0\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 1), echo.calls);
    try std.testing.expect(std.mem.indexOf(u8, output, "transfer-encoding") == null);
    try std.testing.expect(std.mem.endsWith(u8, output, "data: a\n\ndata: bc\n\ndata: def\n\n"));
}

test "a route's own body limit replaces the transport's" {
    var echo: Echo = .{};
    const body = repeat("x", 500);
    const output = try roundTrip("POST /big HTTP/1.1\r\ncontent-length: 500\r\n\r\n" ++ body ++ "POST /small HTTP/1.1\r\ncontent-length: 500\r\n\r\n" ++ body, .{ .max_head = 1024, .max_body = 100 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 1), echo.calls);
    try expectContains(output, &.{ "POST /big q= explain=- body=xxx", "413", "payload_too_large" });
}

test "a peer is gone once the other end closes, not while it is open and quiet" {
    var fds: [2]std.c.fd_t = undefined;
    try std.testing.expectEqual(@as(c_int, 0), std.c.socketpair(std.c.AF.UNIX, std.c.SOCK.STREAM, 0, &fds));
    defer _ = std.c.close(fds[0]);
    const peer: Peer = .{ .handle = fds[0] };
    try std.testing.expect(!peer.gone());
    _ = std.c.write(fds[1], "x", 1);
    try std.testing.expect(!peer.gone());
    _ = std.c.close(fds[1]);
    // Bytes the client sent before closing hide the end until they are read.
    var byte: [1]u8 = undefined;
    _ = std.c.read(fds[0], &byte, 1);
    try std.testing.expect(peer.gone());
}

test "an upgrade answers 101 with the accept value and hands the connection over for good" {
    var echo: Echo = .{};
    const handshake = "GET /ws HTTP/1.1\r\nupgrade: websocket\r\nconnection: Upgrade\r\nsec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\nsec-websocket-version: 13\r\n\r\n";
    // "hi" in a text frame masked with 1 2 3 4, then a request that is never served.
    const output = try roundTrip(handshake ++ "\x81\x82\x01\x02\x03\x04\x69\x6b" ++ "GET /after HTTP/1.1\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 1), echo.calls);
    try std.testing.expect(std.mem.endsWith(u8, output, "sec-websocket-accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n\x81\x02hi\x88\x02\x03\xe8"));
    try std.testing.expect(std.mem.startsWith(u8, output, "HTTP/1.1 101 Switching Protocols\r\n"));
}

test "a WebSocket route refuses a plain GET and a bad handshake with the header it needs" {
    var echo: Echo = .{};
    const output = try roundTrip("GET /ws HTTP/1.1\r\n\r\nGET /ws HTTP/1.1\r\nupgrade: websocket\r\nconnection: upgrade\r\nsec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\nsec-websocket-version: 8\r\nconnection: close\r\n\r\n", .{ .max_head = 1024 }, &echo);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 2), echo.calls);
    try expectContains(output, &.{ "426 Upgrade Required", "upgrade: websocket", "upgrade_required", "unsupported_version" });
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, output, "HTTP/1.1 426"));
}

test "with a book every request but health's gets an id, the client's echoed when it is valid" {
    var echo: Echo = .{};
    var book: request_log.Book = .{};
    const input = "GET /v1/health HTTP/1.1\r\nx-client-request-id: poll\r\n\r\n" ++
        "POST /a HTTP/1.1\r\nX-Client-Request-Id: turn-41\r\ncontent-length: 2\r\n\r\nhi" ++
        "POST /stream HTTP/1.1\r\nx-client-request-id: " ++ repeat("b", 129) ++ "\r\ncontent-length: 0\r\n\r\n" ++
        "POST /a HTTP/1.1\r\ncontent-length: 9\r\n\r\ncut";
    const output = try roundTripBook(input, &echo, &book);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 3), echo.calls);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, output, "x-request-id: "));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, output, "x-client-request-id: turn-41"));
    try std.testing.expect(std.mem.indexOf(u8, output, "poll") == null);
    try std.testing.expect(std.mem.indexOf(u8, output, "bbbb") == null);
    // The cut body's request left the book with the others.
    try std.testing.expectEqual(@as(?*request_log.Record, null), book.head);
    const refused = try roundTripBook("BREW / HTTP/1.1\r\n\r\n", &echo, &book);
    defer std.testing.allocator.free(refused);
    try expectContains(refused, &.{ "400", "x-request-id: " });
}

test "a stream's fields reach the request log without a log on stdout" {
    var echo: Echo = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const root = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root);
    try tmp.dir.createDirPath(io, "logs");
    var book: request_log.Book = .{};
    try book.open(std.testing.allocator, io, root);
    defer book.deinit(std.testing.allocator);
    const output = try roundTripBook("POST /stream HTTP/1.1\r\ncontent-length: 0\r\n\r\n", &echo, &book);
    defer std.testing.allocator.free(output);
    var logs = try tmp.dir.openDir(io, "logs", .{ .iterate = true });
    defer logs.close(io);
    var it = logs.iterate();
    const entry = (try it.next(io)).?;
    const written = try logs.readFileAlloc(io, entry.name, std.testing.allocator, .limited(1 << 16));
    defer std.testing.allocator.free(written);
    try expectContains(written, &.{ "\"event\":\"request.end\"", "\"pieces\":3" });
}

test "a path of control bytes is logged as one JSON string, and the server lives" {
    var echo: Echo = .{};
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    const root = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
    defer std.testing.allocator.free(root);
    try tmp.dir.createDirPath(io, "logs");
    var book: request_log.Book = .{};
    try book.open(std.testing.allocator, io, root);
    defer book.deinit(std.testing.allocator);
    // 900 bytes that JSON escapes to six each: past the line's 4,096.
    const input = "GET /" ++ @as([900]u8, @splat(0x01)) ++ " HTTP/1.1\r\n\r\nGET /after HTTP/1.1\r\n\r\n";
    const output = try roundTripBook(input, &echo, &book);
    defer std.testing.allocator.free(output);
    try std.testing.expectEqual(@as(usize, 2), echo.calls);
    try expectContains(output, &.{"GET /after"});
    var logs = try tmp.dir.openDir(io, "logs", .{ .iterate = true });
    defer logs.close(io);
    var it = logs.iterate();
    const entry = (try it.next(io)).?;
    const written = try logs.readFileAlloc(io, entry.name, std.testing.allocator, .limited(1 << 16));
    defer std.testing.allocator.free(written);
    var lines = std.mem.splitScalar(u8, std.mem.trimEnd(u8, written, "\n"), '\n');
    var count: usize = 0;
    while (lines.next()) |line| : (count += 1) {
        const parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line, .{});
        defer parsed.deinit();
        if (parsed.value.object.get("path")) |path| try std.testing.expect(path == .string);
    }
    try std.testing.expectEqual(@as(usize, 4), count);
}

const Served = struct {
    done: std.atomic.Value(bool) = .init(false),

    fn run(self: *Served, guard: *deadline.Guard, echo: *Echo) void {
        defer self.done.store(true, .release);
        const limits: Limits = .{ .max_head = 1024 };
        serve(std.testing.allocator, std.testing.io, &guard.reader.interface, &guard.writer.interface, .{ .context = echo, .handle = Echo.handle, .body_limit = Echo.bodyLimit }, limits, null, null, .{ .handle = guard.stream.socket.handle, .guard = guard });
    }
};

/// Serves one guarded connection whose client sends `input` and then waits;
/// true when the server ended it within the bound.
fn serveStalled(input: []const u8, echo: *Echo) !bool {
    const io = std.testing.io;
    const pair = try deadline.testPair();
    defer pair[0].close(io);
    defer pair[1].close(io);
    var read_buffer: [1024]u8 = undefined;
    var write_buffer: [1024]u8 = undefined;
    var guard: deadline.Guard = undefined;
    guard.init(io, pair[0], &read_buffer, &write_buffer, .{ .head_ns = 100 * std.time.ns_per_ms, .body_idle_ns = 100 * std.time.ns_per_ms, .write_ns = 100 * std.time.ns_per_ms });
    var watch: deadline.Watch(2) = .{};
    _ = watch.add(io, &guard);
    if (input.len > 0) _ = std.c.write(pair[1].socket.handle, input.ptr, input.len);
    var served: Served = .{};
    var task = try io.concurrent(Served.run, .{ &served, &guard, echo });
    const ended = deadline.watchUntil(io, &watch, &served.done, 5000);
    if (!ended) pair[1].shutdown(io, .both) catch {};
    task.await(io);
    return ended and guard.expired.load(.acquire);
}

test "a silent client, a stalled head, and a stalled body are each cut at their deadline" {
    var echo: Echo = .{};
    try std.testing.expect(try serveStalled("", &echo));
    try std.testing.expect(try serveStalled("GET / HTTP/1.1\r\nhost: x", &echo));
    try std.testing.expect(try serveStalled("POST /a HTTP/1.1\r\ncontent-length: 10\r\n\r\nab", &echo));
    // A served request, then an idle keep-alive connection: the head deadline again.
    try std.testing.expect(try serveStalled("GET /a HTTP/1.1\r\n\r\n", &echo));
    try std.testing.expectEqual(@as(usize, 1), echo.calls);
}

test "query parameters" {
    const r: Request = .{ .method = .GET, .path = "/", .query = "a=1&explain&b=", .body = "" };
    try std.testing.expectEqualStrings("1", r.param("a").?);
    try std.testing.expectEqualStrings("", r.param("explain").?);
    try std.testing.expectEqualStrings("", r.param("b").?);
    try std.testing.expect(r.param("c") == null);
}

test {
    _ = websocket;
}

test "fuzz http: any bytes on a connection are answered or end it, and the server lives" {
    const fuzz = @import("inference").fuzz;
    const Case = struct {
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [8192]u8 = undefined;
            var echo: Echo = .{};
            const output = try roundTrip(fuzz.bytes(smith, &buf), .{ .max_head = 256, .max_body = 100 }, &echo);
            defer std.testing.allocator.free(output);
            try std.testing.expect(output.len == 0 or std.mem.startsWith(u8, output, "HTTP/1."));
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{
        "GET /v1/health?explain=1 HTTP/1.1\r\nhost: x\r\n\r\nPOST /a HTTP/1.1\r\ncontent-length: 5\r\n\r\nhello",
        "POST /a HTTP/1.1\r\ntransfer-encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
        "GET /\x01\x02\x7f HTTP/1.1\r\n\r\nGET /after HTTP/1.0\r\nconnection: keep-alive\r\n\r\n",
        "POST / HTTP/1.1\r\nexpect: 100-continue\r\ncontent-length: 3\r\n\r\nabc",
        "GET /ws HTTP/1.1\r\nconnection: upgrade\r\nupgrade: websocket\r\nsec-websocket-version: 13\r\nsec-websocket-key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n\x81\x85\x00\x00\x00\x00hello",
        "GET /stream HTTP/1.1\r\n\r\n",
    }) });
}
