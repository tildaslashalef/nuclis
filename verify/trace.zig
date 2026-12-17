//! The `.nutr` trace container: one file holding a trace directory's files
//! losslessly, each with its dtype, shape, and SHA-256.
//!
//! Layout: the magic `NUTR0001`, a little-endian `u32` header length, that
//! many bytes of UTF-8 JSON (`{"version":1,"entries":[...]}`), zero padding to
//! an 8-byte boundary, then the payload. Every entry's `offset` is relative to
//! the payload's start and 8-byte aligned; entries are sorted by name, and
//! their names are plain file names, so unpacking never leaves `out_dir`.
//! `parse` trusts nothing in the bytes: it bounds the header, checks every
//! offset and size against the file, and `verifyAll` re-hashes the payloads.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic = "NUTR0001";
pub const version = 1;
pub const extension = ".nutr";
pub const max_header_bytes = 16 << 20;
pub const max_entries = 1 << 16;
pub const max_name_bytes = 255;
pub const max_rank = 8;
/// One packed file past this is not a trace.
pub const max_entry_bytes = 1 << 30;
pub const max_container_bytes = 4 << 30;
const alignment = 8;
const prefix_bytes = magic.len + 4;

pub const Dtype = enum {
    f32,
    f16,
    i32,
    i64,
    u32,
    u8,
    json,
    text,
    bytes,

    /// Bytes per element; the byte-like dtypes count bytes.
    pub fn size(dtype: Dtype) u64 {
        return switch (dtype) {
            .f32, .i32, .u32 => 4,
            .f16 => 2,
            .i64 => 8,
            .u8, .json, .text, .bytes => 1,
        };
    }

    /// The dtype a trace file's extension names; anything else is `bytes`.
    pub fn fromName(name: []const u8) Dtype {
        const ext = std.fs.path.extension(name);
        const table = [_]struct { []const u8, Dtype }{
            .{ ".f32", .f32 },
            .{ ".f16", .f16 },
            .{ ".i32", .i32 },
            .{ ".i64", .i64 },
            .{ ".u32", .u32 },
            .{ ".json", .json },
            .{ ".txt", .text },
        };
        for (table) |row| {
            if (std.mem.eql(u8, ext, row[0])) return row[1];
        }
        return .bytes;
    }
};

pub const Entry = struct {
    name: []const u8,
    dtype: Dtype,
    shape: []const u64,
    /// From the payload's start; 8-byte aligned.
    offset: u64,
    bytes: u64,
    sha256: [Sha256.digest_length]u8,
};

pub const Error = error{
    Truncated,
    BadMagic,
    HeaderTooLarge,
    InvalidHeader,
    UnsupportedVersion,
    TooManyEntries,
    BadName,
    UnsortedEntries,
    UnknownDtype,
    BadShape,
    MisalignedOffset,
    OutOfBounds,
    OverlappingEntries,
    BadDigest,
    DigestMismatch,
    WrongDtype,
    OutOfMemory,
};

/// The header as JSON; strings and slices live in the container's arena.
const RawHeader = struct {
    version: u32,
    entries: []const RawEntry,
};

const RawEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    offset: u64,
    bytes: u64,
    sha256: []const u8,
};

/// A parsed container. `bytes` is the whole file: borrowed from `parse`'s
/// caller, or owned when `open` read it. `deinit` frees what it owns.
pub const Container = struct {
    arena: std.heap.ArenaAllocator,
    gpa: Allocator,
    bytes: []const u8,
    owned: ?[]u8 = null,
    payload: []const u8,
    entries: []const Entry,

    pub fn deinit(c: *Container) void {
        if (c.owned) |bytes| c.gpa.free(bytes);
        c.arena.deinit();
        c.* = undefined;
    }

    /// The entry named `name`, or null; entries are sorted, so a binary search.
    pub fn find(c: *const Container, name: []const u8) ?*const Entry {
        var low: usize = 0;
        var high = c.entries.len;
        while (low < high) {
            const middle = low + (high - low) / 2;
            switch (std.mem.order(u8, c.entries[middle].name, name)) {
                .lt => low = middle + 1,
                .gt => high = middle,
                .eq => return &c.entries[middle],
            }
        }
        return null;
    }

    /// The entry's payload, borrowed from the container.
    pub fn entryBytes(c: *const Container, entry: *const Entry) []const u8 {
        // `parse` held offset + bytes inside the payload for every entry.
        const start: usize = @intCast(entry.offset); // checked: bounded by payload.len in parse
        const len: usize = @intCast(entry.bytes); // checked: bounded by payload.len in parse
        return c.payload[start..][0..len];
    }

    /// The entry's little-endian F32 values, owned by `gpa`.
    pub fn readF32Alloc(c: *const Container, gpa: Allocator, entry: *const Entry) Error![]f32 {
        if (entry.dtype != .f32) return error.WrongDtype;
        const raw = c.entryBytes(entry);
        const values = try gpa.alloc(f32, raw.len / 4);
        for (values, 0..) |*value, i| {
            value.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        }
        return values;
    }

    /// Re-hashes every payload; `DigestMismatch` names the first bad entry in `bad`.
    pub fn verifyAll(c: *const Container, bad: ?*[]const u8) Error!void {
        for (c.entries) |*entry| {
            var digest: [Sha256.digest_length]u8 = undefined;
            Sha256.hash(c.entryBytes(entry), &digest, .{});
            if (!std.mem.eql(u8, &digest, &entry.sha256)) {
                if (bad) |out| out.* = entry.name;
                return error.DigestMismatch;
            }
        }
    }
};

fn alignUp(value: u64) u64 {
    return (value + (alignment - 1)) & ~@as(u64, alignment - 1);
}

/// A name `unpackToDir` can write without leaving its directory.
pub fn validName(name: []const u8) bool {
    if (name.len == 0 or name.len > max_name_bytes) return false;
    if (std.mem.eql(u8, name, ".") or std.mem.eql(u8, name, "..")) return false;
    for (name) |byte| {
        if (byte == '/' or byte == '\\' or byte == 0 or byte < 0x20) return false;
    }
    return std.unicode.utf8ValidateSlice(name);
}

fn parseHex(text: []const u8) ?[Sha256.digest_length]u8 {
    if (text.len != Sha256.digest_length * 2) return null;
    var out: [Sha256.digest_length]u8 = undefined;
    for (&out, 0..) |*byte, i| {
        const high = hexDigit(text[2 * i]) orelse return null;
        const low = hexDigit(text[2 * i + 1]) orelse return null;
        byte.* = high << 4 | low;
    }
    return out;
}

fn hexDigit(c: u8) ?u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        else => null,
    };
}

/// Parses and validates a container held in `bytes`, which the result
/// borrows and the caller keeps alive until `deinit`.
pub fn parse(gpa: Allocator, bytes: []const u8) Error!Container {
    if (bytes.len < prefix_bytes) return error.Truncated;
    if (!std.mem.eql(u8, bytes[0..magic.len], magic)) return error.BadMagic;
    const header_len = std.mem.readInt(u32, bytes[magic.len..][0..4], .little);
    if (header_len > max_header_bytes) return error.HeaderTooLarge;
    if (bytes.len - prefix_bytes < header_len) return error.Truncated;
    const header_text = bytes[prefix_bytes..][0..header_len];
    const payload_start = alignUp(prefix_bytes + @as(u64, header_len));
    if (payload_start > bytes.len) return error.Truncated;
    const payload_offset: usize = @intCast(payload_start); // checked: payload_start <= bytes.len above
    const payload = bytes[payload_offset..];

    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const raw = std.json.parseFromSliceLeaky(RawHeader, a, header_text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidHeader,
    };
    if (raw.version != version) return error.UnsupportedVersion;
    if (raw.entries.len > max_entries) return error.TooManyEntries;

    const entries = try a.alloc(Entry, raw.entries.len);
    for (raw.entries, entries, 0..) |r, *entry, i| {
        if (!validName(r.name)) return error.BadName;
        if (i > 0 and std.mem.order(u8, raw.entries[i - 1].name, r.name) != .lt) return error.UnsortedEntries;
        const dtype = std.meta.stringToEnum(Dtype, r.dtype) orelse return error.UnknownDtype;
        if (r.shape.len == 0 or r.shape.len > max_rank) return error.BadShape;
        var elements: u64 = 1;
        for (r.shape) |dim| {
            const product = @mulWithOverflow(elements, dim);
            if (product[1] != 0) return error.BadShape;
            elements = product[0];
        }
        const expected = @mulWithOverflow(elements, dtype.size());
        if (expected[1] != 0 or expected[0] != r.bytes) return error.BadShape;
        if (r.offset % alignment != 0) return error.MisalignedOffset;
        if (r.bytes > payload.len or r.offset > payload.len - r.bytes) return error.OutOfBounds;
        entry.* = .{
            .name = r.name,
            .dtype = dtype,
            .shape = r.shape,
            .offset = r.offset,
            .bytes = r.bytes,
            .sha256 = parseHex(r.sha256) orelse return error.BadDigest,
        };
    }
    try checkDisjoint(a, entries);
    return .{ .arena = arena, .gpa = gpa, .bytes = bytes, .payload = payload, .entries = entries };
}

/// No two payloads share a byte; empty payloads take none.
fn checkDisjoint(arena: Allocator, entries: []const Entry) Error!void {
    const spans = try arena.alloc([2]u64, entries.len);
    for (entries, spans) |entry, *span| span.* = .{ entry.offset, entry.offset + entry.bytes };
    std.mem.sort([2]u64, spans, {}, struct {
        fn lessThan(_: void, x: [2]u64, y: [2]u64) bool {
            return x[0] < y[0];
        }
    }.lessThan);
    var end: u64 = 0;
    for (spans) |span| {
        if (span[1] == span[0]) continue;
        if (span[0] < end) return error.OverlappingEntries;
        end = span[1];
    }
}

/// Reads and parses the container at `path`; the result owns the file's bytes.
pub fn open(gpa: Allocator, io: std.Io, path: []const u8) !Container {
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_container_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.ContainerTooLarge,
        else => |e| return e,
    };
    errdefer gpa.free(bytes);
    var container = try parse(gpa, bytes);
    container.owned = bytes;
    return container;
}

pub const PackOptions = struct {
    /// Called with each packed file's name, for progress; may be null.
    on_entry: ?*const fn (name: []const u8) void = null,
};

/// One source file's facts from the first pass.
const Source = struct {
    name: []const u8,
    dtype: Dtype,
    bytes: u64,
    offset: u64,
    sha256: [Sha256.digest_length]u8,
};

/// What `packDir` or `unpackToDir` failed on, for the message; a copy, so it
/// outlives the call.
pub const Diagnostic = struct {
    buffer: [1024]u8 = undefined,
    len: usize = 0,

    pub fn name(d: *const Diagnostic) []const u8 {
        return d.buffer[0..d.len];
    }

    fn set(d: *Diagnostic, text: []const u8) void {
        d.len = @min(text.len, d.buffer.len);
        @memcpy(d.buffer[0..d.len], text[0..d.len]);
    }
};

/// Packs every regular file of `dir_path` into a container at `out_path`,
/// written atomically, then reopens it and checks each entry's digest
/// against its source file's. Subdirectories and links are refused, so
/// nothing is dropped silently.
pub fn packDir(gpa: Allocator, io: std.Io, dir_path: []const u8, out_path: []const u8, options: PackOptions, diag: *Diagnostic) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var names: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) {
            diag.set(entry.name);
            return error.UnsupportedEntry;
        }
        if (!validName(entry.name)) {
            diag.set(entry.name);
            return error.BadName;
        }
        if (names.items.len == max_entries) return error.TooManyEntries;
        try names.append(arena, try arena.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);

    // First pass: each file's size and digest, and the payload's layout.
    const sources = try arena.alloc(Source, names.items.len);
    var payload_len: u64 = 0;
    for (names.items, sources) |name, *source| {
        diag.set(name);
        const data = try readEntry(gpa, io, dir, name);
        defer gpa.free(data);
        const dtype = Dtype.fromName(name);
        const len: u64 = data.len;
        if (len % dtype.size() != 0) return error.BadShape;
        source.* = .{ .name = name, .dtype = dtype, .bytes = len, .offset = payload_len, .sha256 = undefined };
        Sha256.hash(data, &source.sha256, .{});
        payload_len = alignUp(payload_len + len);
        if (payload_len > max_container_bytes) return error.ContainerTooLarge;
    }

    const header = try headerJson(arena, sources);
    if (header.len > max_header_bytes) return error.HeaderTooLarge;
    const zeros: [alignment]u8 = @splat(0);
    {
        var file = try std.Io.Dir.cwd().createFileAtomic(io, out_path, .{ .make_path = true, .replace = true });
        defer file.deinit(io);
        var len_bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &len_bytes, @intCast(header.len), .little); // checked: header.len <= max_header_bytes above
        try file.file.writeStreamingAll(io, magic);
        try file.file.writeStreamingAll(io, &len_bytes);
        try file.file.writeStreamingAll(io, header);
        try file.file.writeStreamingAll(io, zeros[0..padding(prefix_bytes + header.len)]);
        // Second pass: the payloads, each re-hashed so a file that changed
        // since the first pass cannot slip in under its old digest.
        for (sources) |source| {
            diag.set(source.name);
            if (options.on_entry) |report| report(source.name);
            const data = try readEntry(gpa, io, dir, source.name);
            defer gpa.free(data);
            var digest: [Sha256.digest_length]u8 = undefined;
            Sha256.hash(data, &digest, .{});
            if (data.len != source.bytes or !std.mem.eql(u8, &digest, &source.sha256)) return error.SourceChanged;
            try file.file.writeStreamingAll(io, data);
            try file.file.writeStreamingAll(io, zeros[0..padding(data.len)]);
        }
        try file.replace(io);
    }

    // The written file, read back: every entry present with its source's digest.
    diag.set(out_path);
    var written = try open(gpa, io, out_path);
    defer written.deinit();
    var bad: []const u8 = "";
    written.verifyAll(&bad) catch |err| {
        diag.set(bad);
        std.Io.Dir.cwd().deleteFile(io, out_path) catch {};
        return err;
    };
    if (written.entries.len != sources.len) {
        std.Io.Dir.cwd().deleteFile(io, out_path) catch {};
        return error.DigestMismatch;
    }
    for (written.entries, sources) |entry, source| {
        if (!std.mem.eql(u8, entry.name, source.name) or !std.mem.eql(u8, &entry.sha256, &source.sha256)) {
            diag.set(source.name);
            std.Io.Dir.cwd().deleteFile(io, out_path) catch {};
            return error.DigestMismatch;
        }
    }
    diag.set("");
}

/// Zero bytes that bring `len` to the next 8-byte boundary.
fn padding(len: u64) usize {
    return @intCast((alignment - len % alignment) % alignment); // checked: below 8
}

fn readEntry(gpa: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8) ![]u8 {
    return dir.readFileAlloc(io, name, gpa, .limited(max_entry_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.EntryTooLarge,
        else => |e| return e,
    };
}

fn headerJson(arena: Allocator, sources: []const Source) Allocator.Error![]const u8 {
    const raw = try arena.alloc(RawEntry, sources.len);
    for (sources, raw) |source, *entry| {
        const shape = try arena.alloc(u64, 1);
        shape[0] = source.bytes / source.dtype.size();
        const hex = std.fmt.bytesToHex(source.sha256, .lower);
        entry.* = .{
            .name = source.name,
            .dtype = @tagName(source.dtype),
            .shape = shape,
            .offset = source.offset,
            .bytes = source.bytes,
            .sha256 = try arena.dupe(u8, &hex),
        };
    }
    var out: std.Io.Writer.Allocating = .init(arena);
    std.json.Stringify.value(RawHeader{ .version = version, .entries = raw }, .{}, &out.writer) catch return error.OutOfMemory;
    return out.written();
}

/// Verifies every entry of the container at `container_path` and writes each
/// back to `out_dir` (created if absent) byte for byte.
pub fn unpackToDir(gpa: Allocator, io: std.Io, container_path: []const u8, out_dir: []const u8, diag: *Diagnostic) !void {
    var container = try open(gpa, io, container_path);
    defer container.deinit();
    var bad: []const u8 = "";
    container.verifyAll(&bad) catch |err| {
        diag.set(bad);
        return err;
    };
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir);
    const dir = try cwd.openDir(io, out_dir, .{});
    defer dir.close(io);
    for (container.entries) |*entry| {
        // `parse` admitted only plain names, so each lands inside `out_dir`.
        try dir.writeFile(io, .{ .sub_path = entry.name, .data = container.entryBytes(entry) });
    }
}

const testing = std.testing;

const Scratch = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    base: []const u8,

    fn init() !Scratch {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        errdefer arena.deinit();
        const base = try arena.allocator().print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .arena = arena, .base = base };
    }

    fn deinit(s: *Scratch) void {
        s.arena.deinit();
        s.tmp.cleanup();
    }

    fn path(s: *Scratch, sub: []const u8) ![]const u8 {
        return std.fs.path.join(s.arena.allocator(), &.{ s.base, sub });
    }

    fn write(s: *Scratch, sub: []const u8, data: []const u8) !void {
        try s.tmp.dir.writeFile(testing.io, .{ .sub_path = sub, .data = data });
    }

    fn read(s: *Scratch, sub: []const u8) ![]u8 {
        return s.tmp.dir.readFileAlloc(testing.io, sub, s.arena.allocator(), .limited(1 << 20));
    }
};

/// A trace directory `src` with an F32 file, a JSON file, and a text file.
fn sampleTrace(s: *Scratch) !void {
    try s.tmp.dir.createDirPath(testing.io, "src");
    const values = [_]f32{ 1.5, -2.25, 3, 0.125, 7 };
    try s.write("src/token-0-layer-0.f32", std.mem.sliceAsBytes(&values));
    try s.write("src/meta.json", "{\"model\":\"tiny\"}");
    try s.write("src/greedy.txt", "5 7 9\n");
}

test "pack, verify, and unpack round-trip byte for byte" {
    var s: Scratch = try .init();
    defer s.deinit();
    try sampleTrace(&s);
    var diag: Diagnostic = .{};
    try packDir(testing.allocator, testing.io, try s.path("src"), try s.path("t.nutr"), .{}, &diag);

    var c = try open(testing.allocator, testing.io, try s.path("t.nutr"));
    defer c.deinit();
    try c.verifyAll(null);
    try testing.expectEqual(@as(usize, 3), c.entries.len);
    try testing.expectEqualStrings("greedy.txt", c.entries[0].name);
    try testing.expectEqualStrings("meta.json", c.entries[1].name);
    try testing.expectEqualStrings("token-0-layer-0.f32", c.entries[2].name);
    try testing.expectEqual(Dtype.text, c.entries[0].dtype);
    try testing.expectEqual(Dtype.json, c.entries[1].dtype);
    try testing.expectEqual(Dtype.f32, c.entries[2].dtype);
    try testing.expectEqualSlices(u64, &.{5}, c.entries[2].shape);
    for (c.entries) |entry| try testing.expectEqual(@as(u64, 0), entry.offset % 8);

    try unpackToDir(testing.allocator, testing.io, try s.path("t.nutr"), try s.path("out"), &diag);
    for ([_][]const u8{ "token-0-layer-0.f32", "meta.json", "greedy.txt" }) |name| {
        const a = try s.read(try std.fs.path.join(s.arena.allocator(), &.{ "src", name }));
        const b = try s.read(try std.fs.path.join(s.arena.allocator(), &.{ "out", name }));
        try testing.expectEqualSlices(u8, a, b);
    }
}

test "an F32 entry reads back by name" {
    var s: Scratch = try .init();
    defer s.deinit();
    try sampleTrace(&s);
    var diag: Diagnostic = .{};
    try packDir(testing.allocator, testing.io, try s.path("src"), try s.path("t.nutr"), .{}, &diag);
    var c = try open(testing.allocator, testing.io, try s.path("t.nutr"));
    defer c.deinit();
    const entry = c.find("token-0-layer-0.f32") orelse return error.TestUnexpectedResult;
    const values = try c.readF32Alloc(testing.allocator, entry);
    defer testing.allocator.free(values);
    try testing.expectEqualSlices(f32, &.{ 1.5, -2.25, 3, 0.125, 7 }, values);
    try testing.expect(c.find("absent.f32") == null);
    try testing.expectError(error.WrongDtype, c.readF32Alloc(testing.allocator, c.find("meta.json").?));
}

test "a corrupted payload fails its digest" {
    var s: Scratch = try .init();
    defer s.deinit();
    try sampleTrace(&s);
    var diag: Diagnostic = .{};
    try packDir(testing.allocator, testing.io, try s.path("src"), try s.path("t.nutr"), .{}, &diag);
    const bytes = try s.read("t.nutr");
    bytes[bytes.len - 9] ^= 0xff;
    var c = try parse(testing.allocator, bytes);
    defer c.deinit();
    var bad: []const u8 = "";
    try testing.expectError(error.DigestMismatch, c.verifyAll(&bad));
    try testing.expectEqualStrings("token-0-layer-0.f32", bad);
}

test "truncated files and a bad magic are refused" {
    var s: Scratch = try .init();
    defer s.deinit();
    try sampleTrace(&s);
    var diag: Diagnostic = .{};
    try packDir(testing.allocator, testing.io, try s.path("src"), try s.path("t.nutr"), .{}, &diag);
    const bytes = try s.read("t.nutr");
    const header_len = std.mem.readInt(u32, bytes[8..12], .little);

    try testing.expectError(error.Truncated, parse(testing.allocator, bytes[0..5]));
    try testing.expectError(error.Truncated, parse(testing.allocator, bytes[0 .. 12 + header_len / 2]));
    // Header whole, payload cut short: the last entry runs past the end.
    try testing.expectError(error.OutOfBounds, parse(testing.allocator, bytes[0 .. bytes.len - 16]));

    const copy = try s.arena.allocator().dupe(u8, bytes);
    copy[0] = 'X';
    try testing.expectError(error.BadMagic, parse(testing.allocator, copy));

    const huge = try s.arena.allocator().dupe(u8, bytes);
    std.mem.writeInt(u32, huge[8..12], max_header_bytes + 1, .little);
    try testing.expectError(error.HeaderTooLarge, parse(testing.allocator, huge));
}

/// A container with `header` as its JSON and `payload` after the padding.
fn build(arena: Allocator, header: []const u8, payload: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try out.appendSlice(arena, magic);
    var len: [4]u8 = undefined;
    std.mem.writeInt(u32, &len, @intCast(header.len), .little);
    try out.appendSlice(arena, &len);
    try out.appendSlice(arena, header);
    while (out.items.len % 8 != 0) try out.append(arena, 0);
    try out.appendSlice(arena, payload);
    return out.items;
}

const zero_digest = "0000000000000000000000000000000000000000000000000000000000000000";

test "offsets, shapes, names, and digests are validated" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const payload: [16]u8 = @splat(0);
    const cases = [_]struct { anyerror, []const u8 }{
        .{ error.OutOfBounds, "{\"version\":1,\"entries\":[{\"name\":\"a.f32\",\"dtype\":\"f32\",\"shape\":[4],\"offset\":8,\"bytes\":16,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.MisalignedOffset, "{\"version\":1,\"entries\":[{\"name\":\"a.f32\",\"dtype\":\"f32\",\"shape\":[1],\"offset\":4,\"bytes\":4,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.BadShape, "{\"version\":1,\"entries\":[{\"name\":\"a.f32\",\"dtype\":\"f32\",\"shape\":[3],\"offset\":0,\"bytes\":16,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.BadName, "{\"version\":1,\"entries\":[{\"name\":\"../a\",\"dtype\":\"bytes\",\"shape\":[1],\"offset\":0,\"bytes\":1,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.UnknownDtype, "{\"version\":1,\"entries\":[{\"name\":\"a\",\"dtype\":\"bf16\",\"shape\":[1],\"offset\":0,\"bytes\":2,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.BadDigest, "{\"version\":1,\"entries\":[{\"name\":\"a\",\"dtype\":\"bytes\",\"shape\":[1],\"offset\":0,\"bytes\":1,\"sha256\":\"XYZ\"}]}" },
        .{ error.UnsortedEntries, "{\"version\":1,\"entries\":[{\"name\":\"b\",\"dtype\":\"u8\",\"shape\":[1],\"offset\":0,\"bytes\":1,\"sha256\":\"" ++ zero_digest ++ "\"},{\"name\":\"a\",\"dtype\":\"u8\",\"shape\":[1],\"offset\":8,\"bytes\":1,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.OverlappingEntries, "{\"version\":1,\"entries\":[{\"name\":\"a\",\"dtype\":\"u8\",\"shape\":[8],\"offset\":0,\"bytes\":8,\"sha256\":\"" ++ zero_digest ++ "\"},{\"name\":\"b\",\"dtype\":\"u8\",\"shape\":[8],\"offset\":0,\"bytes\":8,\"sha256\":\"" ++ zero_digest ++ "\"}]}" },
        .{ error.UnsupportedVersion, "{\"version\":2,\"entries\":[]}" },
        .{ error.InvalidHeader, "{\"version\":1,\"entries\":" },
    };
    for (cases) |case| {
        const bytes = try build(a, case[1], &payload);
        try testing.expectError(case[0], parse(testing.allocator, bytes));
    }
    // An empty container is valid.
    var empty = try parse(testing.allocator, try build(a, "{\"version\":1,\"entries\":[]}", ""));
    defer empty.deinit();
    try testing.expectEqual(@as(usize, 0), empty.entries.len);
}

test "a subdirectory in a trace is refused, not dropped" {
    var s: Scratch = try .init();
    defer s.deinit();
    try sampleTrace(&s);
    try s.tmp.dir.createDirPath(testing.io, "src/nested");
    var diag: Diagnostic = .{};
    try testing.expectError(error.UnsupportedEntry, packDir(testing.allocator, testing.io, try s.path("src"), try s.path("t.nutr"), .{}, &diag));
    try testing.expectEqualStrings("nested", diag.name());
}

test "dtypes follow the extension" {
    try testing.expectEqual(Dtype.f32, Dtype.fromName("p0-h.f32"));
    try testing.expectEqual(Dtype.f16, Dtype.fromName("x.f16"));
    try testing.expectEqual(Dtype.json, Dtype.fromName("report.json"));
    try testing.expectEqual(Dtype.text, Dtype.fromName("greedy.txt"));
    try testing.expectEqual(Dtype.bytes, Dtype.fromName("README"));
    try testing.expectEqual(Dtype.bytes, Dtype.fromName("audio.wav"));
}
