//! The session log: one append-only JSONL file per conversation under
//! `~/.nuclis/agent/sessions/`, and the markdown export derived from it.
//! A file, not a database: a conversation log needs none of a database's
//! properties, and this module states and enforces the ones it does need.
//!
//! - **Append-only.** One `write` per entry at the end of the file, with the
//!   header written lazily before the first one. A session that asks nothing
//!   writes no file — which is how print mode and the tests stay silent.
//! - **A truncated last line is dropped on load**; any other unparseable line
//!   is a typed error naming it. The last line is where a crash lands; earlier
//!   damage a reader should not paper over.
//! - **`version` is the migration key.** A newer file is rejected with
//!   `UnsupportedSessionVersion`, and nothing here rewrites a file it did not
//!   create.
//! - **Every entry carries `id` and `parent`**, though the chain is linear,
//!   so branching and cancel-rewind would need no format migration.
//! - **Entries store what the model saw and produced** — prompt, reasoning,
//!   answer, stop, measurements — never terminal styling. `nuclis agent
//!   export` derives markdown from the same entries; there is no second
//!   transcript format.
//!
//! Serialization lives here rather than on `tui.event`, because an entry is
//! not an event: a turn is hundreds of `answer_delta` events and one
//! `assistant` entry. `Session` owns its path and header strings; `load`
//! returns everything behind a `Loaded` the caller deinits.
const std = @import("std");
const inference = @import("inference");
const paths = @import("../paths.zig");
const model = @import("../model.zig");
const repeat = @import("../text.zig").repeat;

const Profile = inference.profiles;
const Allocator = std.mem.Allocator;

/// Bumped when an existing key changes meaning or disappears, or when a new
/// entry kind appears (an older reader refuses a kind it does not know, and
/// the version says why); adding a key to a kind is backwards compatible.
/// 2 added `cut`, `handoff`, and `system`, and the compaction reasons
/// `reasoning_dropped` and `arguments_stubbed`.
pub const format_version: u32 = 2;

/// A session file is a conversation, not a log of a machine: a bounded read
/// is still wise, and 64 MiB is far past any real one.
pub const max_file_bytes = 64 * 1024 * 1024;
/// Past this the agent warns that the file nears `max_file_bytes`.
pub const warn_bytes = max_file_bytes / 10 * 8;

/// Bytes of the working-directory slug before it is hashed instead.
pub const max_slug_bytes = 200;

pub const Header = struct {
    type: []const u8 = "session",
    version: u32 = format_version,
    /// A random 128-bit identifier in hex; also the name of the file.
    id: []const u8,
    /// RFC 3339 UTC, second resolution.
    time: []const u8,
    cwd: []const u8,
    model: Model,
    effort: []const u8,
    ctx_size: usize,
    /// The sampling and drafting the session started with, so a file read
    /// later says whether its turns were greedy or sampled. Null in files
    /// written before it was kept.
    run: ?Run = null,

    pub const Model = struct { path: []const u8, sha256: ?[]const u8 = null };
    pub const Run = struct {
        temperature: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        speculative: bool,
        draft_length: usize,
    };

    /// Frees a header whose strings were allocated by `parseHeader`. The header
    /// `create` builds points into its own `storage`; that one must not be
    /// passed here.
    pub fn deinit(self: Header, alloc: Allocator) void {
        alloc.free(self.id);
        alloc.free(self.time);
        alloc.free(self.cwd);
        alloc.free(self.model.path);
        if (self.model.sha256) |digest| alloc.free(digest);
        alloc.free(self.effort);
    }
};

/// Per-turn measurements, with `bench`'s definitions.
pub const Stats = struct {
    prompt_tokens: usize = 0,
    generated: usize = 0,
    prefill_seconds: f64 = 0,
    decode_seconds: f64 = 0,
    /// The step's reasoning time; 0 in files written before it was kept.
    thinking_seconds: f64 = 0,
    replayed: bool = false,
    /// Why the step replayed (`loop.Replay.Cause`), empty when it did not or
    /// in older files; `restored_tokens` came from the token cache.
    replay: []const u8 = "",
    restored_tokens: usize = 0,
    /// The engine closed the step's reasoning at `agent.thinking_budget`.
    reasoning_cut: bool = false,
    /// Generated tokens decoded as reasoning; 0 in older files.
    reasoning_tokens: usize = 0,
    /// The prompt tokens the session already held, why it kept no more
    /// (`completer.Reuse`), and those it held but lost; 0 and empty in
    /// older files.
    reused_tokens: usize = 0,
    reuse: []const u8 = "",
    lost_tokens: usize = 0,
    /// The step's wall time from its render to its reply, and to its first
    /// sampled token; 0 in older files.
    run_seconds: f64 = 0,
    first_token_seconds: f64 = 0,
    /// Speculative verify batches and the drafts proposed and accepted.
    verify_batches: usize = 0,
    drafted: usize = 0,
    accepted: usize = 0,
};

/// One line of the file after the header. The tag is the entry's `type`, and
/// the payload's fields are written beside `id`, `parent`, and `time`.
pub const Entry = union(enum) {
    /// `images` and `audio` are the attachments by path, never pixels or
    /// samples: a resumed session decodes them again (absent in older files
    /// and on a turn without them).
    user: struct { text: []const u8, images: []const ImageEntry = &.{}, audio: []const AudioEntry = &.{} },
    assistant: struct {
        thinking: []const u8 = "",
        answer: []const u8 = "",
        /// The native calls the profile decoded, with the host correlation ids
        /// their results answer. Empty on a step that called no tool; the
        /// loader rebuilds the conversation from these and the `tool_result`
        /// entries.
        tool_calls: []const Profile.ToolCall = &.{},
        stop: []const u8,
        stats: Stats = .{},
        /// Where the turn's end was saved to the token cache, on a turn's
        /// last step; absent otherwise and in older files.
        boundary: ?Boundary = null,
    },
    tool_result: struct {
        call: []const u8,
        text: []const u8,
        truncated: bool = false,
        is_error: bool = false,
        /// A call the user's cancel stopped or kept from running; written
        /// only when set, so other lines stay as older readers know them.
        cancelled: bool = false,
        /// The transcript's detail row; absent in files written before it
        /// existed, which load as empty.
        summary: []const u8 = "",
        /// The tool's wall time; written only when measured, 0 in older files.
        seconds: f64 = 0,
        /// A command's exit status, display only; written only when known,
        /// absent in older files.
        exit_code: ?u8 = null,
    },
    effort: struct { effort: []const u8 },
    context: struct { ctx_size: usize },
    /// Speculative decoding turned on or off in the session (Ctrl-S); the
    /// header's `run` is what it opened with.
    drafting: struct { speculative: bool, draft_length: usize },
    /// The conversation continued on another model (`/model`): the name it
    /// was chosen by, its file and verified digest, and what it opened with.
    model: struct { name: []const u8, path: []const u8, sha256: ?[]const u8 = null, ctx_size: usize, effort: []const u8 },
    compaction: struct { first_kept: usize, reason: []const u8 },
    notice: struct { text: []const u8 },
    /// A call the profile dropped, kept to diagnose it: the substitute call
    /// it was answered by, the reason (`inference.events.CutReason`), and
    /// the body's ends. The history replays the substitute, never this.
    cut: struct { call: []const u8, name: []const u8, reason: []const u8, at: usize, bytes: usize, head: []const u8, tail: []const u8 },
    /// The conversation was replaced by one hand-off message
    /// (`loop.Agent.handoff`): a resume starts from it.
    handoff: struct { text: []const u8 },
    /// The system block the conversation is rendered under, written before
    /// its first user message; the latest one is the one a resume renders.
    system: struct { text: []const u8 },
};

/// A saved turn end (`completer/cache.zig`): the rendered text's first `bytes`
/// bytes and their digest.
pub const Boundary = struct { bytes: usize, digest: u64 };

/// One attached clip as the file records it: the SHA-256 of the bytes the
/// model heard (hex), so a resume can tell the file changed since.
pub const AudioEntry = struct {
    path: []const u8,
    sha256: []const u8 = "",
    /// Its length at 16 kHz.
    samples: u64 = 0,
    tokens: u32 = 0,

    pub fn seconds(self: AudioEntry) f64 {
        return @as(f64, @floatFromInt(self.samples)) / 16_000;
    }
};

/// One attached image as the file records it.
pub const ImageEntry = struct {
    path: []const u8,
    width: u32 = 0,
    height: u32 = 0,
    width_tokens: u32 = 0,
    height_tokens: u32 = 0,
};

/// An entry with the chain fields a reader needs.
pub const Record = struct {
    id: u32,
    parent: ?u32,
    time: []const u8,
    entry: Entry,
};

// ----- writing -----

pub const Session = struct {
    alloc: Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    /// Where the file goes, or null for a session that writes nothing (no
    /// user root, print mode, `--no-session`). Owned.
    path: ?[]u8,
    header: Header,
    /// Owned copies of the header's strings, freed together.
    storage: []u8,
    next_id: u32 = 1,
    last_id: ?u32 = null,
    /// Set once the header has been written, or the ids of an existing file read.
    started: bool = false,
    /// Set once the file passed `warn_bytes`; `takeNearFull` reads it once.
    near_full: bool = false,
    warned: bool = false,

    pub fn deinit(self: *Session) void {
        if (self.path) |p| self.alloc.free(p);
        self.alloc.free(self.storage);
        self.* = undefined;
    }

    /// Appends one entry, creating the directory and writing the header on
    /// the first call. A session with no path records nothing and reports
    /// success: the caller should not have to care whether logging is on.
    pub fn append(self: *Session, entry: Entry, now: []const u8) !void {
        const path = self.path orelse return;
        // Only create what is missing: `createDirPath` on a path that already
        // exists is not always a no-op (an absolute path through a symlinked
        // directory, `/tmp` on macOS, reports NotDir).
        if (std.fs.path.dirname(path)) |parent| {
            self.dir.access(self.io, parent, .{}) catch try self.dir.createDirPath(self.io, parent);
        }
        const file = try self.dir.createFile(self.io, path, .{ .truncate = false });
        defer file.close(self.io);
        const end = (try file.stat(self.io)).size;
        // An existing file (print mode's `--session`) continues its own ids.
        if (!self.started and end > 0) {
            const bytes = try self.dir.readFileAlloc(self.io, path, self.alloc, .limited(max_file_bytes));
            defer self.alloc.free(bytes);
            if (lastId(self.alloc, bytes)) |last| {
                self.next_id = last +| 1;
                self.last_id = last;
            }
        }
        const id = self.next_id;
        var line: std.Io.Writer.Allocating = .init(self.alloc);
        defer line.deinit();
        if (end == 0) try writeHeader(&line.writer, self.header);
        try writeEntry(&line.writer, entry, id, self.last_id, now);
        // Loading refuses a file of `max_file_bytes` or more: such a file could
        // not be resumed.
        if (end + line.written().len >= max_file_bytes) return error.SessionFileFull;
        var buffer: [4096]u8 = undefined;
        var writer = file.writerStreaming(self.io, &buffer);
        try writer.seekTo(end);
        try writer.interface.writeAll(line.written());
        // One flush per entry: the file is complete at every turn boundary,
        // which is the whole crash story.
        try writer.interface.flush();
        self.started = true;
        self.next_id += 1;
        self.last_id = id;
        if (!self.warned and end + line.written().len >= warn_bytes) {
            self.warned = true;
            self.near_full = true;
        }
    }

    /// True once, after the file first passed `warn_bytes`.
    pub fn takeNearFull(self: *Session) bool {
        defer self.near_full = false;
        return self.near_full;
    }
};

/// Opens (does not create) a session for the current working directory. The
/// file is named at this point but written only when something is appended.
/// `root_dir` null — no user root — yields a session that writes nothing.
pub fn create(alloc: Allocator, io: std.Io, dir: std.Io.Dir, options: Options) !Session {
    var storage: std.ArrayList(u8) = .empty;
    errdefer storage.deinit(alloc);
    const header: Header = .{
        .id = try keep(alloc, &storage, options.id),
        .time = try keep(alloc, &storage, options.time),
        .cwd = try keep(alloc, &storage, options.cwd),
        .model = .{
            .path = try keep(alloc, &storage, options.model_path),
            .sha256 = if (options.model_sha256) |digest| try keep(alloc, &storage, digest) else null,
        },
        .effort = try keep(alloc, &storage, options.effort),
        .ctx_size = options.ctx_size,
        .run = options.run,
    };
    const owned = try storage.toOwnedSlice(alloc);
    errdefer alloc.free(owned);
    // The strings above point into `storage`'s buffer, which `toOwnedSlice`
    // may have shrunk in place; rebuild them against the final allocation so
    // nothing points at a freed byte.
    var rebuilt = header;
    var at: usize = 0;
    rebuilt.id = slice(owned, &at, options.id.len);
    rebuilt.time = slice(owned, &at, options.time.len);
    rebuilt.cwd = slice(owned, &at, options.cwd.len);
    rebuilt.model.path = slice(owned, &at, options.model_path.len);
    if (options.model_sha256) |digest| rebuilt.model.sha256 = slice(owned, &at, digest.len);
    rebuilt.effort = slice(owned, &at, options.effort.len);
    const path: ?[]u8 = if (options.override_path) |given|
        try alloc.dupe(u8, given)
    else if (options.root_dir) |root|
        try filePath(alloc, root, options.cwd, options.time, options.id)
    else
        null;
    return .{ .alloc = alloc, .io = io, .dir = dir, .path = path, .header = rebuilt, .storage = owned };
}

pub const Options = struct {
    /// The user root (`~/.nuclis`); null writes nothing.
    root_dir: ?[]const u8,
    /// An explicit file, given instead of the computed one (`--session` in
    /// print mode). It wins over `root_dir`.
    override_path: ?[]const u8 = null,
    id: []const u8,
    time: []const u8,
    cwd: []const u8,
    model_path: []const u8,
    model_sha256: ?[]const u8 = null,
    effort: []const u8,
    ctx_size: usize,
    run: ?Header.Run = null,
};

fn keep(alloc: Allocator, storage: *std.ArrayList(u8), bytes: []const u8) ![]const u8 {
    const start = storage.items.len;
    try storage.appendSlice(alloc, bytes);
    return storage.items[start..];
}

fn slice(owned: []const u8, at: *usize, len: usize) []const u8 {
    const start = at.*;
    at.* += len;
    return owned[start..at.*];
}

/// A random 128-bit identifier in lowercase hex; the session's name.
pub fn newId(io: std.Io, buffer: *[32]u8) []const u8 {
    var raw: [16]u8 = undefined;
    io.randomSecure(&raw) catch io.random(&raw);
    return std.fmt.bufPrint(buffer, "{x}", .{&raw}) catch unreachable; // checked: 32 bytes hold 16 bytes in hex
}

/// `<root>/agent/sessions/<cwd-slug>/<stamp>_<id>.jsonl`. The slug keeps
/// sessions of different projects apart without nesting the filesystem's own
/// tree inside the agent's.
pub fn filePath(alloc: Allocator, root_dir: []const u8, cwd: []const u8, time: []const u8, id: []const u8) ![]u8 {
    const slug = try cwdSlug(alloc, cwd);
    defer alloc.free(slug);
    var stamp: [17]u8 = undefined;
    const name = try alloc.print("{s}/{s}/{s}_{s}.jsonl", .{ paths.sessions_dir, slug, compactTime(&stamp, time), id });
    defer alloc.free(name);
    return paths.agentPath(alloc, root_dir, name);
}

/// The working directory as one path component: the leading separator
/// dropped, every other replaced by `-`. A very long path is truncated and
/// given a hash suffix, so two deep directories can never collide.
pub fn cwdSlug(alloc: Allocator, cwd: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, cwd, "/");
    const flat = try alloc.dupe(u8, if (trimmed.len == 0) "root" else trimmed);
    for (flat) |*c| {
        if (c.* == '/' or c.* == '\\') c.* = '-';
    }
    if (flat.len <= max_slug_bytes) return flat;
    defer alloc.free(flat);
    return alloc.print("{s}-{x}", .{ flat[0 .. max_slug_bytes - 17], std.hash.Wyhash.hash(0, cwd) });
}

/// `2026-09-12T10:00:00Z` as `20260912T100000Z`: the same instant, in a name
/// that sorts and needs no quoting.
pub fn compactTime(buffer: *[17]u8, time: []const u8) []const u8 {
    var at: usize = 0;
    for (time) |c| {
        if (c == '-' or c == ':') continue;
        if (at == buffer.len) break;
        buffer[at] = c;
        at += 1;
    }
    return buffer[0..at];
}

/// `<root>/agent/exports/<name>`: where `nuclis agent export` writes
/// without a path.
pub fn exportPath(alloc: Allocator, root_dir: []const u8, id: []const u8, time: []const u8) ![]u8 {
    var stamp: [17]u8 = undefined;
    const name = try alloc.print("{s}/{s}_{s}.md", .{ paths.exports_dir, compactTime(&stamp, time), id });
    defer alloc.free(name);
    return paths.agentPath(alloc, root_dir, name);
}

pub fn writeHeader(out: *std.Io.Writer, header: Header) !void {
    try std.json.Stringify.value(header, .{ .emit_null_optional_fields = false }, out);
    try out.writeByte('\n');
}

/// One entry line: the chain fields, then the payload's own fields flattened
/// beside them.
///
/// Zig note: `inline else` gives the payload with its concrete type, so the
/// reflection loop below is resolved at compile time — adding a field to an
/// entry writes it with no edit here, and adding a *kind* cannot be forgotten.
pub fn writeEntry(out: *std.Io.Writer, entry: Entry, id: u32, parent: ?u32, time: []const u8) !void {
    var s: std.json.Stringify = .{ .writer = out };
    try s.beginObject();
    try s.objectField("type");
    try s.write(@tagName(entry));
    try s.objectField("id");
    try s.write(id);
    try s.objectField("parent");
    if (parent) |value| try s.write(value) else try s.write(null);
    try s.objectField("time");
    try s.write(time);
    switch (entry) {
        inline else => |payload| {
            inline for (@typeInfo(@TypeOf(payload)).@"struct".field_names) |name| {
                const value = @field(payload, name);
                // A turn without images, clips, or a boundary, and a result
                // not cancelled, write the line older readers know.
                const absent = if (comptime (std.mem.eql(u8, name, "images") or std.mem.eql(u8, name, "audio")))
                    value.len == 0
                else if (comptime std.mem.eql(u8, name, "cancelled"))
                    !value
                else if (comptime std.mem.eql(u8, name, "seconds"))
                    value == 0
                else if (comptime @typeInfo(@TypeOf(value)) == .optional)
                    value == null
                else
                    false;
                if (!absent) {
                    try s.objectField(name);
                    try s.write(value);
                }
            }
        },
    }
    try s.endObject();
    try out.writeByte('\n');
}

// ----- reading -----

pub const Loaded = struct {
    arena: *std.heap.ArenaAllocator,
    header: Header,
    records: []const Record,

    pub fn deinit(self: Loaded) void {
        const child = self.arena.child_allocator;
        self.arena.deinit();
        child.destroy(self.arena);
    }
};

/// Which line a load failed on, for the message the caller prints.
pub const Diagnostic = struct { line: usize = 0 };

pub fn load(alloc: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, diagnostic: ?*Diagnostic) !Loaded {
    const arena = try alloc.create(std.heap.ArenaAllocator);
    errdefer alloc.destroy(arena);
    arena.* = .init(alloc);
    errdefer arena.deinit();
    const a = arena.allocator();
    const bytes = try dir.readFileAlloc(io, path, a, .limited(max_file_bytes));
    return parse(a, bytes, diagnostic, arena);
}

/// The same, from bytes: the form the round-trip test drives.
pub fn parseText(alloc: Allocator, source: []const u8, diagnostic: ?*Diagnostic) !Loaded {
    const arena = try alloc.create(std.heap.ArenaAllocator);
    errdefer alloc.destroy(arena);
    arena.* = .init(alloc);
    errdefer arena.deinit();
    const a = arena.allocator();
    return parse(a, try a.dupe(u8, source), diagnostic, arena);
}

/// The header line of a session file, without reading its entries: what a
/// session picker needs. Caller frees the strings with `Header.deinit`.
pub fn parseHeader(alloc: Allocator, source: []const u8) !Header {
    const end = std.mem.indexOfScalar(u8, source, '\n') orelse source.len;
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, source[0..end], .{});
    defer parsed.deinit();
    const object = switch (parsed.value) {
        .object => |object| object,
        else => return error.MalformedSessionLine,
    };
    return readHeader(alloc, object);
}

fn parse(a: Allocator, bytes: []const u8, diagnostic: ?*Diagnostic, arena: *std.heap.ArenaAllocator) !Loaded {
    var records: std.ArrayList(Record) = .empty;
    var header: ?Header = null;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    var line_number: usize = 0;
    while (lines.next()) |line| {
        line_number += 1;
        if (line.len == 0) continue;
        const last = lines.peek() == null;
        const value = std.json.parseFromSliceLeaky(std.json.Value, a, line, .{}) catch {
            // A crash lands in the last line and nowhere else.
            if (last) break;
            if (diagnostic) |d| d.line = line_number;
            return error.MalformedSessionLine;
        };
        const object = switch (value) {
            .object => |object| object,
            else => {
                if (last) break;
                if (diagnostic) |d| d.line = line_number;
                return error.MalformedSessionLine;
            },
        };
        if (header == null) {
            header = readHeader(a, object) catch |err| {
                if (diagnostic) |d| d.line = line_number;
                return err;
            };
            continue;
        }
        const record = readRecord(a, object) catch |err| {
            if (last and err == error.MalformedSessionLine) break;
            if (diagnostic) |d| d.line = line_number;
            return err;
        };
        try records.append(a, record);
    }
    return .{ .arena = arena, .header = header orelse return error.EmptySessionFile, .records = records.items };
}

fn readHeader(a: Allocator, object: std.json.ObjectMap) !Header {
    const kind = string(object.get("type")) orelse return error.MalformedSessionLine;
    if (!std.mem.eql(u8, kind, "session")) return error.MalformedSessionLine;
    const file_version = integer(object.get("version")) orelse return error.MalformedSessionLine;
    if (file_version > format_version) return error.UnsupportedSessionVersion;
    const model_object = switch (object.get("model") orelse .null) {
        .object => |m| m,
        else => return error.MalformedSessionLine,
    };
    return .{
        .version = try cast(u32, file_version),
        .id = try a.dupe(u8, string(object.get("id")) orelse return error.MalformedSessionLine),
        .time = try a.dupe(u8, string(object.get("time")) orelse ""),
        .cwd = try a.dupe(u8, string(object.get("cwd")) orelse ""),
        .model = .{
            .path = try a.dupe(u8, string(model_object.get("path")) orelse ""),
            .sha256 = if (string(model_object.get("sha256"))) |digest| try a.dupe(u8, digest) else null,
        },
        .effort = try a.dupe(u8, string(object.get("effort")) orelse "off"),
        .ctx_size = try cast(usize, integer(object.get("ctx_size")) orelse 0),
        .run = readRun(object.get("run")),
    };
}

/// The header's `run` object, or null when it is absent or malformed: it
/// describes the session, and a resume needs none of it.
fn readRun(value: ?std.json.Value) ?Header.Run {
    const object = switch (value orelse return null) {
        .object => |o| o,
        else => return null,
    };
    const numeric = struct {
        fn of(v: ?std.json.Value) ?f64 {
            return switch (v orelse return null) {
                .integer => |n| @floatFromInt(n),
                .float => |f| f,
                else => null,
            };
        }
    }.of;
    const speculative = switch (object.get("speculative") orelse return null) {
        .bool => |b| b,
        else => return null,
    };
    const top_k = numeric(object.get("top_k")) orelse return null;
    const draft_length = numeric(object.get("draft_length")) orelse return null;
    if (!(top_k >= 0 and top_k <= 1e6 and draft_length >= 0 and draft_length <= 1e3)) return null;
    return .{
        .temperature = @floatCast(numeric(object.get("temperature")) orelse return null),
        .top_k = @intFromFloat(top_k),
        .top_p = @floatCast(numeric(object.get("top_p")) orelse return null),
        .min_p = @floatCast(numeric(object.get("min_p")) orelse return null),
        .speculative = speculative,
        .draft_length = @intFromFloat(draft_length),
    };
}

fn readRecord(a: Allocator, object: std.json.ObjectMap) !Record {
    const kind = string(object.get("type")) orelse return error.MalformedSessionLine;
    const id = integer(object.get("id")) orelse return error.MalformedSessionLine;
    const parent: ?u32 = if (integer(object.get("parent"))) |value| try cast(u32, value) else null;
    const time = try a.dupe(u8, string(object.get("time")) orelse "");
    const entry: Entry = blk: {
        if (std.mem.eql(u8, kind, "user")) break :blk .{ .user = .{ .text = try text(a, object, "text"), .images = try readImages(a, object.get("images")), .audio = try readAudio(a, object.get("audio")) } };
        if (std.mem.eql(u8, kind, "assistant")) break :blk .{ .assistant = .{
            .thinking = try text(a, object, "thinking"),
            .answer = try text(a, object, "answer"),
            .tool_calls = try readCalls(a, object.get("tool_calls")),
            .stop = try text(a, object, "stop"),
            .stats = try readStats(a, object.get("stats")),
            .boundary = readBoundary(object.get("boundary")),
        } };
        if (std.mem.eql(u8, kind, "tool_result")) break :blk .{ .tool_result = .{
            .call = try text(a, object, "call"),
            .text = try text(a, object, "text"),
            .truncated = boolean(object.get("truncated")),
            .is_error = boolean(object.get("is_error")),
            .cancelled = boolean(object.get("cancelled")),
            .summary = try text(a, object, "summary"),
            .seconds = number(object.get("seconds")),
            .exit_code = if (integer(object.get("exit_code"))) |code| try cast(u8, code) else null,
        } };
        if (std.mem.eql(u8, kind, "effort")) break :blk .{ .effort = .{ .effort = try text(a, object, "effort") } };
        if (std.mem.eql(u8, kind, "context")) break :blk .{ .context = .{ .ctx_size = try cast(usize, integer(object.get("ctx_size")) orelse 0) } };
        if (std.mem.eql(u8, kind, "drafting")) break :blk .{ .drafting = .{
            .speculative = boolean(object.get("speculative")),
            .draft_length = try cast(usize, integer(object.get("draft_length")) orelse 0),
        } };
        if (std.mem.eql(u8, kind, "model")) break :blk .{ .model = .{
            .name = try text(a, object, "name"),
            .path = try text(a, object, "path"),
            .sha256 = if (string(object.get("sha256"))) |d| try a.dupe(u8, d) else null,
            .ctx_size = try cast(usize, integer(object.get("ctx_size")) orelse 0),
            .effort = try text(a, object, "effort"),
        } };
        if (std.mem.eql(u8, kind, "compaction")) break :blk .{ .compaction = .{
            .first_kept = try cast(usize, integer(object.get("first_kept")) orelse 0),
            .reason = try text(a, object, "reason"),
        } };
        if (std.mem.eql(u8, kind, "notice")) break :blk .{ .notice = .{ .text = try text(a, object, "text") } };
        if (std.mem.eql(u8, kind, "handoff")) break :blk .{ .handoff = .{ .text = try text(a, object, "text") } };
        if (std.mem.eql(u8, kind, "system")) break :blk .{ .system = .{ .text = try text(a, object, "text") } };
        if (std.mem.eql(u8, kind, "cut")) break :blk .{ .cut = .{
            .call = try text(a, object, "call"),
            .name = try text(a, object, "name"),
            .reason = try text(a, object, "reason"),
            .at = try cast(usize, integer(object.get("at")) orelse 0),
            .bytes = try cast(usize, integer(object.get("bytes")) orelse 0),
            .head = try text(a, object, "head"),
            .tail = try text(a, object, "tail"),
        } };
        return error.MalformedSessionLine;
    };
    return .{ .id = try cast(u32, id), .parent = parent, .time = time, .entry = entry };
}

fn readCalls(a: Allocator, value: ?std.json.Value) ![]const Profile.ToolCall {
    const array = switch (value orelse .null) {
        .array => |array| array,
        .null => return &.{},
        else => return error.MalformedSessionLine,
    };
    const calls = try a.alloc(Profile.ToolCall, array.items.len);
    for (array.items, 0..) |element, i| {
        const object = switch (element) {
            .object => |object| object,
            else => return error.MalformedSessionLine,
        };
        calls[i] = .{
            .id = try cast(u32, integer(object.get("id")) orelse 0),
            .name = try a.dupe(u8, string(object.get("name")) orelse ""),
            .arguments = try a.dupe(u8, string(object.get("arguments")) orelse ""),
        };
    }
    return calls;
}

fn readImages(a: Allocator, value: ?std.json.Value) ![]const ImageEntry {
    const array = switch (value orelse .null) {
        .array => |array| array,
        .null => return &.{},
        else => return error.MalformedSessionLine,
    };
    const images = try a.alloc(ImageEntry, array.items.len);
    for (array.items, 0..) |element, i| {
        const object = switch (element) {
            .object => |object| object,
            else => return error.MalformedSessionLine,
        };
        images[i] = .{
            .path = try a.dupe(u8, string(object.get("path")) orelse ""),
            .width = try cast(u32, integer(object.get("width")) orelse 0),
            .height = try cast(u32, integer(object.get("height")) orelse 0),
            .width_tokens = try cast(u32, integer(object.get("width_tokens")) orelse 0),
            .height_tokens = try cast(u32, integer(object.get("height_tokens")) orelse 0),
        };
    }
    return images;
}

fn readAudio(a: Allocator, value: ?std.json.Value) ![]const AudioEntry {
    const array = switch (value orelse .null) {
        .array => |array| array,
        .null => return &.{},
        else => return error.MalformedSessionLine,
    };
    const clips = try a.alloc(AudioEntry, array.items.len);
    for (array.items, 0..) |element, i| {
        const object = switch (element) {
            .object => |object| object,
            else => return error.MalformedSessionLine,
        };
        clips[i] = .{
            .path = try a.dupe(u8, string(object.get("path")) orelse ""),
            .sha256 = try a.dupe(u8, string(object.get("sha256")) orelse ""),
            .samples = std.math.cast(u64, integer(object.get("samples")) orelse 0) orelse 0,
            .tokens = std.math.cast(u32, integer(object.get("tokens")) orelse 0) orelse 0,
        };
    }
    return clips;
}

/// A malformed boundary is no boundary: it only ever saves a prefill.
fn readBoundary(value: ?std.json.Value) ?Boundary {
    const object = switch (value orelse .null) {
        .object => |object| object,
        else => return null,
    };
    const bytes = integer(object.get("bytes")) orelse return null;
    // A digest above `maxInt(i64)` parses as a number string.
    const digest: u64 = switch (object.get("digest") orelse .null) {
        .integer => |n| @bitCast(n),
        .number_string => |digits| std.fmt.parseInt(u64, digits, 10) catch return null,
        else => return null,
    };
    return .{ .bytes = std.math.cast(usize, bytes) orelse return null, .digest = digest };
}

fn readStats(a: Allocator, value: ?std.json.Value) !Stats {
    const object = switch (value orelse .null) {
        .object => |object| object,
        else => return .{},
    };
    return .{
        .prompt_tokens = try cast(usize, integer(object.get("prompt_tokens")) orelse 0),
        .generated = try cast(usize, integer(object.get("generated")) orelse 0),
        .prefill_seconds = number(object.get("prefill_seconds")),
        .decode_seconds = number(object.get("decode_seconds")),
        .thinking_seconds = number(object.get("thinking_seconds")),
        .replayed = boolean(object.get("replayed")),
        .replay = try text(a, object, "replay"),
        .restored_tokens = try cast(usize, integer(object.get("restored_tokens")) orelse 0),
        .reasoning_cut = boolean(object.get("reasoning_cut")),
        .reasoning_tokens = try cast(usize, integer(object.get("reasoning_tokens")) orelse 0),
        .reused_tokens = try cast(usize, integer(object.get("reused_tokens")) orelse 0),
        .reuse = try text(a, object, "reuse"),
        .lost_tokens = try cast(usize, integer(object.get("lost_tokens")) orelse 0),
        .run_seconds = number(object.get("run_seconds")),
        .first_token_seconds = number(object.get("first_token_seconds")),
        .verify_batches = try cast(usize, integer(object.get("verify_batches")) orelse 0),
        .drafted = try cast(usize, integer(object.get("drafted")) orelse 0),
        .accepted = try cast(usize, integer(object.get("accepted")) orelse 0),
    };
}

/// The id of the last entry that parses in `bytes`, a session file.
fn lastId(alloc: Allocator, bytes: []const u8) ?u32 {
    var lines = std.mem.splitBackwardsScalar(u8, std.mem.trimEnd(u8, bytes, "\n"), '\n');
    while (lines.next()) |line| {
        const parsed = std.json.parseFromSlice(std.json.Value, alloc, line, .{}) catch continue;
        defer parsed.deinit();
        const object = switch (parsed.value) {
            .object => |o| o,
            else => continue,
        };
        const id = integer(object.get("id")) orelse continue;
        if (string(object.get("type"))) |t| if (std.mem.eql(u8, t, "session")) return null;
        return std.math.cast(u32, id);
    }
    return null;
}

/// A number from the file as `T`; out of range is a malformed line, never a panic.
fn cast(comptime T: type, value: i64) error{MalformedSessionLine}!T {
    return std.math.cast(T, value) orelse error.MalformedSessionLine;
}

fn text(a: Allocator, object: std.json.ObjectMap, key: []const u8) ![]const u8 {
    return a.dupe(u8, string(object.get(key)) orelse "");
}

fn string(value: ?std.json.Value) ?[]const u8 {
    return switch (value orelse .null) {
        .string => |s| s,
        else => null,
    };
}

fn integer(value: ?std.json.Value) ?i64 {
    return switch (value orelse .null) {
        .integer => |i| i,
        else => null,
    };
}

fn number(value: ?std.json.Value) f64 {
    return switch (value orelse .null) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => 0,
    };
}

fn boolean(value: ?std.json.Value) bool {
    return switch (value orelse .null) {
        .bool => |b| b,
        else => false,
    };
}

// ----- markdown export -----

/// `nuclis agent export`: the same entries as a document. Nothing is recomputed and nothing
/// is styled — a reader of the file and a reader of the terminal saw the same
/// conversation.
pub fn exportMarkdown(loaded: Loaded, out: *std.Io.Writer) !void {
    const header = loaded.header;
    try out.print("# nuclis session {s}\n\n", .{header.id});
    try out.print("- started: {s}\n- directory: `{s}`\n- model: `{s}`\n", .{ header.time, header.cwd, header.model.path });
    if (header.model.sha256) |digest| try out.print("- sha256: `{s}`\n", .{digest});
    try out.print("- context: {d}, effort: {s}\n\n", .{ header.ctx_size, header.effort });
    for (loaded.records) |record| {
        switch (record.entry) {
            .user => |u| {
                try out.print("---\n\n### You — {s}\n\n", .{record.time});
                try out.print("{s}\n\n", .{u.text});
                for (u.images, 1..) |image, n| try out.print("- image #{d}: `{s}` ({d}×{d} → {d}×{d} tokens)\n", .{ n, image.path, image.width, image.height, image.width_tokens, image.height_tokens });
                for (u.audio, 1..) |clip, n| try out.print("- audio #{d}: `{s}` ({d:.1} s → {d} tokens)\n", .{ n, clip.path, clip.seconds(), clip.tokens });
                if (u.images.len + u.audio.len > 0) try out.writeAll("\n");
            },
            .assistant => |assistant| {
                try out.print("### nuclis — {s}\n\n", .{record.time});
                if (assistant.thinking.len > 0) {
                    // Folded exactly as the transcript folds it.
                    try out.print("<details><summary>Thinking</summary>\n\n{s}\n\n</details>\n\n", .{assistant.thinking});
                }
                try out.print("{s}\n\n", .{assistant.answer});
                for (assistant.tool_calls) |call| {
                    try out.print("_tool call_ `{s}`:\n\n```json\n{s}\n```\n\n", .{ call.name, call.arguments });
                }
                if (!std.mem.eql(u8, assistant.stop, "eos")) try out.print("_stopped: {s}_\n\n", .{assistant.stop});
            },
            .tool_result => |result| {
                if (result.summary.len > 0) try out.print("_tool result {s} — {s}_\n", .{ result.call, result.summary }) else try out.print("_tool result {s}_\n", .{result.call});
                try out.print("```\n{s}\n```\n", .{result.text});
                if (result.truncated) try out.writeAll("_truncated_\n");
                try out.writeByte('\n');
            },
            .effort => |e| try out.print("_effort: {s}_\n\n", .{e.effort}),
            .context => |c| try out.print("_context: {d}_\n\n", .{c.ctx_size}),
            .drafting => |d| if (d.speculative) try out.print("_speculative decoding: on, draft {d}_\n\n", .{d.draft_length}) else try out.writeAll("_speculative decoding: off_\n\n"),
            .model => |m| try out.print("_model: {s} (context {d}, effort {s})_\n\n", .{ m.name, m.ctx_size, m.effort }),
            .compaction => |c| try out.print("_older turns dropped ({s}), from turn {d}_\n\n", .{ c.reason, c.first_kept }),
            .notice => |n| try out.print("_{s}_\n\n", .{n.text}),
            .handoff => |h| try out.print("---\n\n### Hand-off — {s}\n\n{s}\n\n", .{ record.time, h.text }),
            .system => {},
            .cut => |c| try out.print("_tool call {s} dropped ({s}, {d} bytes, at byte {d})_\n\n", .{ c.call, c.reason, c.bytes, c.at }),
        }
    }
}

// ----- tests -----

const testing = std.testing;

test "the header and the entries are the format the specification names" {
    var buffer: std.Io.Writer.Allocating = .init(testing.allocator);
    defer buffer.deinit();
    try writeHeader(&buffer.writer, .{
        .id = "0123456789abcdef0123456789abcdef",
        .time = "2026-09-12T10:12:03Z",
        .cwd = "/Users/x/nuclis",
        .model = .{ .path = "/m.gguf", .sha256 = "90fd44e2" },
        .effort = "low",
        .ctx_size = 8192,
    });
    try testing.expectEqualStrings(
        "{\"type\":\"session\",\"version\":2,\"id\":\"0123456789abcdef0123456789abcdef\",\"time\":\"2026-09-12T10:12:03Z\"," ++
            "\"cwd\":\"/Users/x/nuclis\",\"model\":{\"path\":\"/m.gguf\",\"sha256\":\"90fd44e2\"},\"effort\":\"low\",\"ctx_size\":8192}\n",
        buffer.written(),
    );
    buffer.clearRetainingCapacity();
    try writeEntry(&buffer.writer, .{ .user = .{ .text = "hi" } }, 1, null, "2026-09-12T10:12:03Z");
    try testing.expectEqualStrings("{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"2026-09-12T10:12:03Z\",\"text\":\"hi\"}\n", buffer.written());
    buffer.clearRetainingCapacity();
    try writeEntry(&buffer.writer, .{ .compaction = .{ .first_kept = 2, .reason = "context_full" } }, 6, 5, "t");
    try testing.expectEqualStrings("{\"type\":\"compaction\",\"id\":6,\"parent\":5,\"time\":\"t\",\"first_kept\":2,\"reason\":\"context_full\"}\n", buffer.written());
}

test "a dropped call's entry reads back as written" {
    const alloc = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(alloc);
    defer buffer.deinit();
    try buffer.writer.writeAll("{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"model\":{\"path\":\"/m.gguf\"}}\n");
    try writeEntry(&buffer.writer, .{ .cut = .{ .call = "4", .name = "write_file", .reason = "unclosed", .at = 9, .bytes = 9, .head = "call:w{\"", .tail = "" } }, 1, null, "t");
    const loaded = try parseText(alloc, buffer.written(), null);
    defer loaded.deinit();
    const cut = loaded.records[0].entry.cut;
    try testing.expectEqualStrings("write_file", cut.name);
    try testing.expectEqualStrings("unclosed", cut.reason);
    try testing.expectEqualStrings("call:w{\"", cut.head);
    try testing.expectEqual(@as(usize, 9), cut.bytes);
}

test "a session round trips through the file, chained by id and parent" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const alloc = testing.allocator;
    var s = try create(alloc, testing.io, tmp.dir, .{
        .root_dir = "root",
        .id = "abc",
        .time = "2026-09-12T10:12:03Z",
        .cwd = "/w",
        .model_path = "/m.gguf",
        .model_sha256 = "deadbeef",
        .effort = "low",
        .ctx_size = 8192,
    });
    defer s.deinit();
    // Nothing is written before something is said.
    try testing.expectError(error.FileNotFound, tmp.dir.access(testing.io, s.path.?, .{}));
    try s.append(.{ .user = .{ .text = "why?" } }, "t1");
    try s.append(.{ .assistant = .{
        .thinking = "because",
        .answer = "42",
        .tool_calls = &.{.{ .id = 7, .name = "read_file", .arguments = "{\"path\":\"a.txt\"}" }},
        .stop = "eos",
        .stats = .{ .generated = 3, .decode_seconds = 0.25 },
    } }, "t2");
    try s.append(.{ .tool_result = .{ .call = "7", .text = "hello", .truncated = false, .is_error = false, .summary = "lines 1 to 1 of 1", .exit_code = 0 } }, "t3");
    try s.append(.{ .effort = .{ .effort = "medium" } }, "t4");
    try s.append(.{ .notice = .{ .text = "older turns dropped" } }, "t5");

    const loaded = try load(alloc, testing.io, tmp.dir, s.path.?, null);
    defer loaded.deinit();
    try testing.expectEqualStrings("abc", loaded.header.id);
    try testing.expectEqual(format_version, loaded.header.version);
    try testing.expectEqualStrings("deadbeef", loaded.header.model.sha256.?);
    try testing.expectEqual(@as(usize, 8192), loaded.header.ctx_size);
    try testing.expectEqual(@as(usize, 5), loaded.records.len);
    try testing.expectEqualStrings("why?", loaded.records[0].entry.user.text);
    try testing.expect(loaded.records[0].parent == null);
    try testing.expectEqualStrings("because", loaded.records[1].entry.assistant.thinking);
    try testing.expectEqualStrings("42", loaded.records[1].entry.assistant.answer);
    try testing.expectEqual(@as(usize, 3), loaded.records[1].entry.assistant.stats.generated);
    try testing.expectEqual(@as(f64, 0.25), loaded.records[1].entry.assistant.stats.decode_seconds);
    // The decoded calls round trip with the host ids their results answer.
    try testing.expectEqual(@as(usize, 1), loaded.records[1].entry.assistant.tool_calls.len);
    try testing.expectEqual(@as(u32, 7), loaded.records[1].entry.assistant.tool_calls[0].id);
    try testing.expectEqualStrings("read_file", loaded.records[1].entry.assistant.tool_calls[0].name);
    try testing.expectEqualStrings("{\"path\":\"a.txt\"}", loaded.records[1].entry.assistant.tool_calls[0].arguments);
    try testing.expectEqualStrings("7", loaded.records[2].entry.tool_result.call);
    try testing.expectEqualStrings("hello", loaded.records[2].entry.tool_result.text);
    try testing.expectEqualStrings("lines 1 to 1 of 1", loaded.records[2].entry.tool_result.summary);
    try testing.expectEqual(@as(?u8, 0), loaded.records[2].entry.tool_result.exit_code);
    // Every entry names the one before it, so a branch is representable later.
    for (loaded.records, 1..) |record, expected| {
        try testing.expectEqual(@as(u32, @intCast(expected)), record.id);
        if (expected > 1) try testing.expectEqual(@as(u32, @intCast(expected - 1)), record.parent.?);
    }
}

test "a session appended to an existing file continues its ids" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const alloc = testing.allocator;
    const options: Options = .{ .root_dir = "root", .id = "abc", .time = "t", .cwd = "/w", .model_path = "/m.gguf", .effort = "low", .ctx_size = 8 };
    var first = try create(alloc, testing.io, tmp.dir, options);
    defer first.deinit();
    try first.append(.{ .user = .{ .text = "one" } }, "t1");
    try first.append(.{ .notice = .{ .text = "two" } }, "t2");
    var again = try create(alloc, testing.io, tmp.dir, options);
    defer again.deinit();
    try again.append(.{ .user = .{ .text = "three" } }, "t3");
    const loaded = try load(alloc, testing.io, tmp.dir, again.path.?, null);
    defer loaded.deinit();
    try testing.expectEqual(@as(usize, 3), loaded.records.len);
    try testing.expectEqual(@as(u32, 3), loaded.records[2].id);
    try testing.expectEqual(@as(?u32, 2), loaded.records[2].parent);
}

test "a truncated last line is dropped, a damaged earlier one is an error" {
    const alloc = testing.allocator;
    const good = "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n" ++
        "{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"t\",\"text\":\"one\"}\n";
    const truncated = try parseText(alloc, good ++ "{\"type\":\"user\",\"id\":2,\"par", null);
    defer truncated.deinit();
    try testing.expectEqual(@as(usize, 1), truncated.records.len);

    var diagnostic: Diagnostic = .{};
    try testing.expectError(error.MalformedSessionLine, parseText(alloc, good ++ "not json\n{\"type\":\"user\",\"id\":3,\"parent\":2,\"time\":\"t\",\"text\":\"three\"}\n", &diagnostic));
    try testing.expectEqual(@as(usize, 3), diagnostic.line);
    // An unknown entry kind is damage too: the version is the migration key,
    // so a reader that does not know a type is reading a file it should not.
    try testing.expectError(error.MalformedSessionLine, parseText(alloc, good ++ "{\"type\":\"future\",\"id\":2,\"parent\":1,\"time\":\"t\"}\n{\"type\":\"notice\",\"id\":3,\"parent\":2,\"time\":\"t\",\"text\":\"x\"}\n", null));
}

test "a number out of range is a malformed line, never a panic" {
    const alloc = testing.allocator;
    const header = "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n";
    const bad = [_][]const u8{
        "{\"type\":\"session\",\"version\":-1,\"id\":\"a\",\"model\":{\"path\":\"/m\"},\"ctx_size\":8}\n",
        "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"model\":{\"path\":\"/m\"},\"ctx_size\":-8}\n",
        header ++ "{\"type\":\"user\",\"id\":-1,\"parent\":null,\"time\":\"t\",\"text\":\"x\"}\n{}\n",
        header ++ "{\"type\":\"user\",\"id\":1,\"parent\":4294967296,\"time\":\"t\",\"text\":\"x\"}\n{}\n",
        header ++ "{\"type\":\"context\",\"id\":1,\"parent\":null,\"time\":\"t\",\"ctx_size\":-5}\n{}\n",
        header ++ "{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"t\",\"text\":\"x\",\"images\":[{\"path\":\"p\",\"width\":1099511627776}]}\n{}\n",
        header ++ "{\"type\":\"assistant\",\"id\":1,\"parent\":null,\"time\":\"t\",\"stats\":{\"generated\":-3}}\n{}\n",
    };
    for (bad) |source| {
        errdefer std.debug.print("source: {s}\n", .{source});
        try testing.expectError(error.MalformedSessionLine, parseText(alloc, source, null));
    }
}

test "a newer format is refused rather than guessed at" {
    const alloc = testing.allocator;
    try testing.expectError(error.UnsupportedSessionVersion, parseText(alloc, "{\"type\":\"session\",\"version\":3,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n", null));
    try testing.expectError(error.MalformedSessionLine, parseText(alloc, "{\"type\":\"user\",\"id\":1}\n", null));
    try testing.expectError(error.EmptySessionFile, parseText(alloc, "\n", null));
}

test "the path names the working directory, the instant, and the session" {
    const alloc = testing.allocator;
    const path = try filePath(alloc, "/home/x/.nuclis", "/Users/alef/Code/nuclis", "2026-09-12T10:12:03Z", "abcdef");
    defer alloc.free(path);
    try testing.expectEqualStrings("/home/x/.nuclis/agent/sessions/Users-alef-Code-nuclis/20260912T101203Z_abcdef.jsonl", path);
    // A path too long for one component is truncated with a hash, so two deep
    // directories cannot collide.
    const deep = try alloc.alloc(u8, 400);
    defer alloc.free(deep);
    @memset(deep, 'd');
    deep[0] = '/';
    const slug = try cwdSlug(alloc, deep);
    defer alloc.free(slug);
    try testing.expect(slug.len <= max_slug_bytes);
    try testing.expect(std.mem.indexOfScalar(u8, slug, '/') == null);
    const root_slug = try cwdSlug(alloc, "/");
    defer alloc.free(root_slug);
    try testing.expectEqualStrings("root", root_slug);
    const exported = try exportPath(alloc, "/home/x/.nuclis", "abcdef", "2026-09-12T10:12:03Z");
    defer alloc.free(exported);
    try testing.expectEqualStrings("/home/x/.nuclis/agent/exports/20260912T101203Z_abcdef.md", exported);
}

test "the markdown export is derived from the entries, not from a second format" {
    const alloc = testing.allocator;
    const text_form = "{\"type\":\"session\",\"version\":1,\"id\":\"abc\",\"time\":\"2026-09-12T10:12:03Z\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m.gguf\"},\"effort\":\"low\",\"ctx_size\":8192}\n" ++
        "{\"type\":\"user\",\"id\":1,\"parent\":null,\"time\":\"t1\",\"text\":\"why?\"}\n" ++
        "{\"type\":\"assistant\",\"id\":2,\"parent\":1,\"time\":\"t2\",\"thinking\":\"because\",\"answer\":\"**42**\"," ++
        "\"tool_calls\":[{\"id\":4,\"name\":\"read_file\",\"arguments\":\"{\\\"path\\\":\\\"a.txt\\\"}\"}],\"stop\":\"token_budget\",\"stats\":{\"generated\":3}}\n" ++
        "{\"type\":\"tool_result\",\"id\":3,\"parent\":2,\"time\":\"t3\",\"call\":\"4\",\"text\":\"hello\",\"truncated\":false,\"is_error\":false,\"summary\":\"lines 1 to 1 of 1\"}\n" ++
        "{\"type\":\"notice\",\"id\":4,\"parent\":3,\"time\":\"t4\",\"text\":\"older turns dropped\"}\n";
    const loaded = try parseText(alloc, text_form, null);
    defer loaded.deinit();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try exportMarkdown(loaded, &out.writer);
    const document = out.written();
    try testing.expect(std.mem.indexOf(u8, document, "# nuclis session abc") != null);
    try testing.expect(std.mem.indexOf(u8, document, "### You — t1") != null);
    try testing.expect(std.mem.indexOf(u8, document, "why?") != null);
    try testing.expect(std.mem.indexOf(u8, document, "<details><summary>Thinking</summary>") != null);
    // The answer is the model's markdown, kept as it was written.
    try testing.expect(std.mem.indexOf(u8, document, "**42**") != null);
    try testing.expect(std.mem.indexOf(u8, document, "_stopped: token_budget_") != null);
    // A tool exchange is part of the conversation: the call and its result are
    // both rendered, so the export reads like what the model saw.
    try testing.expect(std.mem.indexOf(u8, document, "_tool call_ `read_file`:") != null);
    try testing.expect(std.mem.indexOf(u8, document, "\"path\":\"a.txt\"") != null);
    try testing.expect(std.mem.indexOf(u8, document, "_tool result 4 — lines 1 to 1 of 1_") != null);
    try testing.expect(std.mem.indexOf(u8, document, "hello") != null);
    try testing.expect(std.mem.indexOf(u8, document, "_older turns dropped_") != null);
    // No escape sequence ever reaches the file.
    try testing.expect(std.mem.indexOfScalar(u8, document, 0x1b) == null);
}

test "an identifier is 128 random bits in hex" {
    var first: [32]u8 = undefined;
    var second: [32]u8 = undefined;
    const a = newId(testing.io, &first);
    const b = newId(testing.io, &second);
    try testing.expectEqual(@as(usize, 32), a.len);
    try testing.expect(!std.mem.eql(u8, a, b));
    for (a) |c| try testing.expect(std.ascii.isHex(c));
}

test {
    _ = model;
}

test "a user entry with images round-trips its paths and grids, and older files load without them" {
    const a = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    const images = [_]ImageEntry{.{ .path = "/tmp/a.png", .width = 640, .height = 480, .width_tokens = 16, .height_tokens = 12 }};
    try writeEntry(&buffer.writer, .{ .user = .{ .text = "look [image #1]", .images = &images } }, 1, null, "t1");
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"images\":[{\"path\":\"/tmp/a.png\",\"width\":640,\"height\":480,\"width_tokens\":16,\"height_tokens\":12}]") != null);
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    try source.appendSlice(a, "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n");
    try source.appendSlice(a, buffer.written());
    try source.appendSlice(a, "{\"type\":\"user\",\"id\":2,\"parent\":1,\"time\":\"t2\",\"text\":\"older\"}\n");
    const loaded = try parseText(a, source.items, null);
    defer loaded.deinit();
    try testing.expectEqual(@as(usize, 1), loaded.records[0].entry.user.images.len);
    try testing.expectEqualStrings("/tmp/a.png", loaded.records[0].entry.user.images[0].path);
    try testing.expectEqual(@as(u32, 12), loaded.records[0].entry.user.images[0].height_tokens);
    try testing.expectEqual(@as(usize, 0), loaded.records[1].entry.user.images.len);
    var document: std.Io.Writer.Allocating = .init(a);
    defer document.deinit();
    try exportMarkdown(loaded, &document.writer);
    try testing.expect(std.mem.indexOf(u8, document.written(), "- image #1: `/tmp/a.png` (640×480 → 16×12 tokens)") != null);
}

test "a user entry's clips round-trip their paths, digests, and lengths" {
    const a = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    const clips = [_]AudioEntry{.{ .path = "/tmp/memo.m4a", .sha256 = repeat("ab", 32), .samples = 198_400, .tokens = 310 }};
    try writeEntry(&buffer.writer, .{ .user = .{ .text = "what does [audio #1] say?", .audio = &clips } }, 1, null, "t1");
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"audio\":[{\"path\":\"/tmp/memo.m4a\",\"sha256\":\"abab") != null);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"samples\":198400,\"tokens\":310}]") != null);
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"images\"") == null);
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    try source.appendSlice(a, "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n");
    try source.appendSlice(a, buffer.written());
    try source.appendSlice(a, "{\"type\":\"user\",\"id\":2,\"parent\":1,\"time\":\"t2\",\"text\":\"older\"}\n");
    const loaded = try parseText(a, source.items, null);
    defer loaded.deinit();
    const clip = loaded.records[0].entry.user.audio[0];
    try testing.expectEqualStrings("/tmp/memo.m4a", clip.path);
    try testing.expectEqualStrings(repeat("ab", 32), clip.sha256);
    try testing.expectEqual(@as(u64, 198_400), clip.samples);
    try testing.expectEqual(@as(u32, 310), clip.tokens);
    try testing.expectEqual(@as(usize, 0), loaded.records[1].entry.user.audio.len);
    var document: std.Io.Writer.Allocating = .init(a);
    defer document.deinit();
    try exportMarkdown(loaded, &document.writer);
    try testing.expect(std.mem.indexOf(u8, document.written(), "- audio #1: `/tmp/memo.m4a` (12.4 s → 310 tokens)") != null);
}

test "an assistant entry's boundary round-trips, any digest, and is absent unless set" {
    const a = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    try writeEntry(&buffer.writer, .{ .assistant = .{ .answer = "done", .stop = "eos", .boundary = .{ .bytes = 5120, .digest = 0xfedc_ba98_7654_3210 } } }, 1, null, "t1");
    try writeEntry(&buffer.writer, .{ .assistant = .{ .answer = "more", .stop = "eos" } }, 2, 1, "t2");
    try testing.expect(std.mem.indexOf(u8, buffer.written(), "\"boundary\":{\"bytes\":5120,\"digest\":18364758544493064720}") != null);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, buffer.written(), "boundary"));
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    try source.appendSlice(a, "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n");
    try source.appendSlice(a, buffer.written());
    const loaded = try parseText(a, source.items, null);
    defer loaded.deinit();
    const b = loaded.records[0].entry.assistant.boundary.?;
    try testing.expectEqual(@as(usize, 5120), b.bytes);
    try testing.expectEqual(@as(u64, 0xfedc_ba98_7654_3210), b.digest);
    try testing.expect(loaded.records[1].entry.assistant.boundary == null);
}

test "a tool result's cancel round-trips, and is absent unless set" {
    const a = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(a);
    defer buffer.deinit();
    try writeEntry(&buffer.writer, .{ .tool_result = .{ .call = "1", .text = "\n[bash: cancelled]", .is_error = true, .cancelled = true } }, 1, null, "t1");
    try writeEntry(&buffer.writer, .{ .tool_result = .{ .call = "2", .text = "ok" } }, 2, 1, "t2");
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, buffer.written(), "\"cancelled\":true"));
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, buffer.written(), "\"cancelled\""));
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(a);
    try source.appendSlice(a, "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":8}\n");
    try source.appendSlice(a, buffer.written());
    const loaded = try parseText(a, source.items, null);
    defer loaded.deinit();
    try testing.expect(loaded.records[0].entry.tool_result.cancelled);
    try testing.expect(!loaded.records[1].entry.tool_result.cancelled);
}

test "a model entry round-trips, with or without a digest, and exports as one line" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const alloc = testing.allocator;
    var s = try create(alloc, testing.io, tmp.dir, .{ .root_dir = "root", .id = "m", .time = "2026-10-04T10:00:00Z", .cwd = "/w", .model_path = "/q.gguf", .effort = "low", .ctx_size = 16384 });
    defer s.deinit();
    try s.append(.{ .user = .{ .text = "hi" } }, "t1");
    try s.append(.{ .model = .{ .name = "gemma-4-12b", .path = "/g.gguf", .sha256 = "beef", .ctx_size = 8192, .effort = "off" } }, "t2");
    try s.append(.{ .model = .{ .name = "mine", .path = "/x.gguf", .ctx_size = 4096, .effort = "medium" } }, "t3");
    const loaded = try load(alloc, testing.io, tmp.dir, s.path.?, null);
    defer loaded.deinit();
    const first = loaded.records[1].entry.model;
    try testing.expectEqualStrings("gemma-4-12b", first.name);
    try testing.expectEqualStrings("/g.gguf", first.path);
    try testing.expectEqualStrings("beef", first.sha256.?);
    try testing.expectEqual(@as(usize, 8192), first.ctx_size);
    try testing.expectEqualStrings("off", first.effort);
    try testing.expect(loaded.records[2].entry.model.sha256 == null);
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try exportMarkdown(loaded, &out.writer);
    try testing.expect(std.mem.indexOf(u8, out.written(), "_model: gemma-4-12b (context 8192, effort off)_") != null);
}

test "a step's breakdown and a tool's time round-trip, and an older line loads without them" {
    const alloc = testing.allocator;
    var buffer: std.Io.Writer.Allocating = .init(alloc);
    defer buffer.deinit();
    try buffer.writer.writeAll("{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/\",\"model\":{\"path\":\"/m\"},\"effort\":\"off\",\"ctx_size\":1}\n");
    try writeEntry(&buffer.writer, .{ .assistant = .{ .stop = "eos", .stats = .{
        .reused_tokens = 900,
        .reuse = "rewound",
        .lost_tokens = 41,
        .run_seconds = 2.5,
        .first_token_seconds = 0.75,
        .verify_batches = 3,
        .drafted = 18,
        .accepted = 11,
        .replay = "rewrite",
        .restored_tokens = 64,
    } } }, 1, null, "t1");
    try writeEntry(&buffer.writer, .{ .tool_result = .{ .call = "1", .text = "ok", .seconds = 0.125 } }, 2, 1, "t2");
    // A line from before the breakdown existed.
    try buffer.writer.writeAll("{\"type\":\"assistant\",\"id\":3,\"parent\":2,\"time\":\"t3\",\"answer\":\"x\",\"stop\":\"eos\",\"stats\":{\"prompt_tokens\":5,\"generated\":2,\"prefill_seconds\":0.1,\"decode_seconds\":0.2}}\n");
    try buffer.writer.writeAll("{\"type\":\"tool_result\",\"id\":4,\"parent\":3,\"time\":\"t4\",\"call\":\"2\",\"text\":\"y\"}\n");

    const loaded = try parseText(alloc, buffer.written(), null);
    defer loaded.deinit();
    const stats = loaded.records[0].entry.assistant.stats;
    try testing.expectEqual(@as(usize, 900), stats.reused_tokens);
    try testing.expectEqualStrings("rewound", stats.reuse);
    try testing.expectEqual(@as(usize, 41), stats.lost_tokens);
    try testing.expectEqual(@as(f64, 2.5), stats.run_seconds);
    try testing.expectEqual(@as(f64, 0.75), stats.first_token_seconds);
    try testing.expectEqual(@as(usize, 3), stats.verify_batches);
    try testing.expectEqual(@as(usize, 18), stats.drafted);
    try testing.expectEqual(@as(usize, 11), stats.accepted);
    try testing.expectEqualStrings("rewrite", stats.replay);
    try testing.expectEqual(@as(usize, 64), stats.restored_tokens);
    try testing.expectEqual(@as(f64, 0.125), loaded.records[1].entry.tool_result.seconds);
    const old = loaded.records[2].entry.assistant.stats;
    try testing.expectEqual(@as(usize, 5), old.prompt_tokens);
    try testing.expectEqualStrings("", old.reuse);
    try testing.expectEqual(@as(f64, 0), old.run_seconds);
    try testing.expectEqual(@as(f64, 0), loaded.records[3].entry.tool_result.seconds);
}

test "the header keeps the run's sampling, and a file without it still reads" {
    const alloc = testing.allocator;
    const with_run = "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"time\":\"t\",\"cwd\":\"/w\",\"model\":{\"path\":\"/m\"},\"effort\":\"low\",\"ctx_size\":8,\"run\":{\"temperature\":0.6,\"top_k\":20,\"top_p\":0.95,\"min_p\":0,\"speculative\":true,\"draft_length\":3}}\n";
    const header = try parseHeader(alloc, with_run);
    defer header.deinit(alloc);
    const run = header.run.?;
    try testing.expectApproxEqAbs(@as(f32, 0.6), run.temperature, 1e-6);
    try testing.expectEqual(@as(usize, 20), run.top_k);
    try testing.expect(run.speculative and run.draft_length == 3);
    const older = try parseHeader(alloc, "{\"type\":\"session\",\"version\":1,\"id\":\"a\",\"model\":{\"path\":\"/m\"},\"ctx_size\":8}\n");
    defer older.deinit(alloc);
    try testing.expect(older.run == null);
}
