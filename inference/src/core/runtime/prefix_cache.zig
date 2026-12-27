//! Saved prefixes (`bench --prefix-cache`, the long verify gates): a
//! prefilled model's snapshot on disk, keyed by the model files, the prefix
//! tokens, and the session layout, so a long-context measurement or check
//! restores its prompt in seconds instead of prefilling it for minutes. Not
//! a trace fixture: a numerical change to prefill leaves a saved prefix a
//! valid state to time or compare from, and a layout change misses by
//! digest. Files are private and never committed.
//!
//! File: one `Header`, the snapshot's position spans (an image's rows, four
//! u64 each), its session bytes, then its carried floats (native byte order;
//! the files never leave the machine that wrote them).
const std = @import("std");
const session = @import("session.zig");
const gguf = @import("../formats/gguf.zig");

const Snapshot = session.Snapshot;

pub const Key = struct {
    /// `modelDigest` of the target and draft files.
    model: u64,
    /// `tokenDigest` of the prefix.
    tokens: u64,
    /// The session's `layout_digest` (layouts, precision, and capacity).
    layout: u64,
};

const magic = "NUCLSNAP".*;
/// 2: a windowed layer's region and snapshot hold its window (`margin`).
/// 3: position spans, so a state holding an image saves and restores.
const version: u32 = 3;

const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = version,
    /// The snapshot's `margin`.
    margin: u32 = 0,
    model: u64,
    tokens: u64,
    layout: u64,
    position: u64,
    capacity: u64,
    memory_bytes: u64,
    carried_floats: u64,
    /// Wyhash of the spans, the session bytes, then the carried bytes.
    content: u64,
    span_count: u64 = 0,
};

/// A `PositionSpan` as the file holds it.
const SpanRecord = extern struct { row: u64, count: u64, advance: u64, columns: u64 };

fn spanRecords(snap: *const Snapshot, out: *[session.max_spans]SpanRecord) []const SpanRecord {
    for (snap.spans[0..snap.span_count], out[0..snap.span_count]) |span, *record| {
        record.* = .{ .row = span.row, .count = span.count, .advance = span.advance, .columns = span.columns };
    }
    return out[0..snap.span_count];
}

/// Bytes of each model file hashed with its size: the GGUF header and
/// metadata, which name the tensors and their encodings. The weights
/// themselves are not read (16 GB per run would defeat the cache); the
/// catalogue pins the files by SHA-256 and they are never edited in place.
const head_bytes = 1024 * 1024;

fn hashFileHead(io: std.Io, hasher: *std.hash.Wyhash, path: []const u8, head: *[4096]u8) !void {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    hasher.update(std.mem.asBytes(&size));
    var offset: u64 = 0;
    while (offset < @min(size, head_bytes)) {
        const got = try file.readPositionalAll(io, head, offset);
        if (got == 0) break;
        hasher.update(head[0..got]);
        offset += got;
    }
}

/// Digest of the target file (or shard set) and, when a drafter is loaded, the
/// entry's draft companion: each shard's size and first MiB. A companion that
/// does not exist (a family that loaded its embedded block) hashes as missing.
pub fn modelDigest(io: std.Io, model_path: []const u8, draft_path: ?[]const u8) !u64 {
    return modelDigestWithLora(io, model_path, draft_path, null);
}

/// `modelDigest` extended by the loaded adapter set's `lora.Set.digest`, so a
/// prefix computed with adapters never serves a run without them (or with
/// others). A null digest yields exactly `modelDigest`, keeping existing
/// unadapted caches valid.
pub fn modelDigestWithLora(io: std.Io, model_path: []const u8, draft_path: ?[]const u8, lora_digest: ?[32]u8) !u64 {
    return modelDigestWithExtras(io, model_path, draft_path, lora_digest, null);
}

/// `modelDigestWithLora` extended by an optional `kv_paging.index_overlay`
/// digest so overlaid runs never collide with base prefixes (or a different
/// overlay). Passing `null` yields the exact `modelDigestWithLora` hash.
pub fn modelDigestWithExtras(
    io: std.Io,
    model_path: []const u8,
    draft_path: ?[]const u8,
    lora_digest: ?[32]u8,
    index_overlay_digest: ?[32]u8,
) !u64 {
    var hasher = std.hash.Wyhash.init(0);
    var head: [4096]u8 = undefined;
    const limits: gguf.Limits = .{};
    for ([_]?[]const u8{ model_path, draft_path }, 0..) |maybe, i| {
        const path = maybe orelse {
            hasher.update("none");
            continue;
        };
        hashFileHead(io, &hasher, path, &head) catch |err| switch (err) {
            error.FileNotFound => if (i == 1) {
                hasher.update("missing");
                continue;
            } else return err,
            else => return err,
        };
        if (gguf.parseShardName(path)) |sn| if (sn.index == 1 and sn.total > 1) {
            if (sn.total > limits.shard_count) return error.LimitExceeded;
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            for (2..@as(usize, sn.total) + 1) |k| {
                const sibling = gguf.shardPathBuf(&path_buf, sn, @intCast(k)) catch return error.LimitExceeded; // checked: `k <= sn.total <= limits.shard_count`
                hashFileHead(io, &hasher, sibling, &head) catch |err| switch (err) {
                    error.FileNotFound => return error.ShardMissing,
                    else => return err,
                };
            }
        };
    }
    if (lora_digest) |d| {
        hasher.update("lora");
        hasher.update(&d);
    }
    if (index_overlay_digest) |d| {
        hasher.update("index_overlay");
        hasher.update(&d);
    }
    return hasher.final();
}

pub fn tokenDigest(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(tokens));
}

/// `<model>-<tokens>-<layout>.snap`, 16 hex digits each.
pub fn fileName(buffer: *[64]u8, key: Key) []const u8 {
    return std.fmt.bufPrint(buffer, "{x:0>16}-{x:0>16}-{x:0>16}.snap", .{ key.model, key.tokens, key.layout }) catch unreachable;
}

fn contentDigest(snap: *const Snapshot) u64 {
    var records: [session.max_spans]SpanRecord = undefined;
    var hasher = std.hash.Wyhash.init(0);
    hasher.update(std.mem.sliceAsBytes(spanRecords(snap, &records)));
    hasher.update(snap.memory);
    hasher.update(std.mem.sliceAsBytes(snap.carried));
    return hasher.final();
}

/// Writes `snap` under `dir` by its key, through a temporary file renamed
/// into place, so a reader never sees a partial file.
pub fn save(io: std.Io, dir: std.Io.Dir, key: Key, snap: *const Snapshot) !void {
    if (snap.layout_digest != key.layout) return error.PrefixMismatch;
    var records: [session.max_spans]SpanRecord = undefined;
    const spans = spanRecords(snap, &records);
    const header: Header = .{
        .model = key.model,
        .tokens = key.tokens,
        .layout = key.layout,
        .position = snap.position,
        .capacity = snap.capacity,
        .margin = @intCast(snap.margin),
        .memory_bytes = snap.memory.len,
        .carried_floats = snap.carried.len,
        .content = contentDigest(snap),
        .span_count = spans.len,
    };
    var name: [64]u8 = undefined;
    var atomic = try dir.createFileAtomic(io, fileName(&name, key), .{ .replace = true });
    defer atomic.deinit(io);
    for ([_][]const u8{ std.mem.asBytes(&header), std.mem.sliceAsBytes(spans), snap.memory, std.mem.sliceAsBytes(snap.carried) }) |bytes| {
        var rest = bytes;
        while (rest.len > 0) : (rest = rest[@min(rest.len, io_chunk)..]) {
            try atomic.file.writeStreamingAll(io, rest[0..@min(rest.len, io_chunk)]);
        }
    }
    try atomic.replace(io);
}

/// Largest single read or write: Darwin refuses a transfer above `INT_MAX`
/// bytes, and a 32K Qwen prefix is 2.3 GB.
const io_chunk = 1 << 30;

/// `readPositionalAll` in `io_chunk` pieces; the bytes read.
fn readAt(io: std.Io, file: std.Io.File, buffer: []u8, offset: u64) !usize {
    var done: usize = 0;
    while (done < buffer.len) {
        const piece = buffer[done..][0..@min(buffer.len - done, io_chunk)];
        const got = try file.readPositionalAll(io, piece, offset + done);
        done += got;
        if (got < piece.len) break;
    }
    return done;
}

/// The saved prefix for `key`, or null when none exists. A file whose header
/// does not match the key, whose size does not match the header, or whose
/// spans `Session.addSpan` could not have recorded is `PrefixMismatch`; one
/// whose content digest differs is `PrefixCorrupt`.
/// The caller owns the snapshot (allocated from `gpa`) and restores it into
/// a model whose layout digest is `key.layout`.
pub fn load(gpa: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, key: Key) !?Snapshot {
    var name: [64]u8 = undefined;
    const file = dir.openFile(io, fileName(&name, key), .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer file.close(io);
    const size = (try file.stat(io)).size;
    var header: Header = undefined;
    if (size < @sizeOf(Header) or try file.readPositionalAll(io, std.mem.asBytes(&header), 0) != @sizeOf(Header)) return error.PrefixMismatch;
    if (!std.mem.eql(u8, &header.magic, &magic) or header.version != version) return error.PrefixMismatch;
    if (header.model != key.model or header.tokens != key.tokens or header.layout != key.layout) return error.PrefixMismatch;
    if (header.span_count > session.max_spans) return error.PrefixMismatch;
    const spans_bytes = header.span_count * @sizeOf(SpanRecord);
    const carried_bytes = std.math.mul(u64, header.carried_floats, @sizeOf(f32)) catch return error.PrefixMismatch;
    const payload = std.math.add(u64, spans_bytes, std.math.add(u64, header.memory_bytes, carried_bytes) catch return error.PrefixMismatch) catch return error.PrefixMismatch;
    if (size - @sizeOf(Header) != payload or header.position > header.capacity or header.margin > session.window_margin) return error.PrefixMismatch;
    var records: [session.max_spans]SpanRecord = undefined;
    const span_records = records[0..@intCast(header.span_count)];
    if (try readAt(io, file, std.mem.sliceAsBytes(span_records), @sizeOf(Header)) != spans_bytes) return error.PrefixMismatch;
    var spans: [session.max_spans]session.PositionSpan = undefined;
    for (span_records, spans[0..span_records.len]) |record, *span| {
        span.* = .{
            .row = std.math.cast(usize, record.row) orelse return error.PrefixMismatch,
            .count = std.math.cast(usize, record.count) orelse return error.PrefixMismatch,
            .advance = std.math.cast(usize, record.advance) orelse return error.PrefixMismatch,
            .columns = std.math.cast(usize, record.columns) orelse return error.PrefixMismatch,
        };
    }
    if (!session.validSpans(spans[0..span_records.len], @intCast(header.position))) return error.PrefixMismatch;
    const memory = try gpa.alloc(u8, @intCast(header.memory_bytes));
    errdefer gpa.free(memory);
    const carried = try gpa.alloc(f32, @intCast(header.carried_floats));
    errdefer gpa.free(carried);
    const memory_at = @sizeOf(Header) + spans_bytes;
    if (try readAt(io, file, memory, memory_at) != memory.len) return error.PrefixMismatch;
    if (try readAt(io, file, std.mem.sliceAsBytes(carried), memory_at + header.memory_bytes) != carried_bytes) return error.PrefixMismatch;
    const snap: Snapshot = .{
        .gpa = gpa,
        .memory = memory,
        .position = @intCast(header.position),
        .capacity = @intCast(header.capacity),
        .layout_digest = header.layout,
        .margin = header.margin,
        .spans = spans,
        .span_count = span_records.len,
        .carried = carried,
    };
    if (contentDigest(&snap) != header.content) return error.PrefixCorrupt;
    return snap;
}

test "a saved prefix round-trips into a fresh session" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const Session = session.Session;
    const layouts = [_]session.Layout{ .{ .attention = .{ .key_row = 2, .value_row = 2, .precision = .f16 } }, .{ .recurrent = .{ .history = 2, .matrix = 2 } } };
    var s = try Session.init(a, &layouts, 8, false);
    defer s.deinit();
    try s.beginChunk(3);
    try s.commitChunk(3);
    @memset(s.layers[0].attention.keys.range(0, 3), 0x5a);
    s.layers[1].recurrent.matrix[1] = 7;
    var snap = try s.snapshot(a);
    defer snap.deinit();
    snap.carried = try a.dupe(f32, &.{ 1.5, -2 });
    const key: Key = .{ .model = 1, .tokens = tokenDigest(&.{ 3, 4, 5 }), .layout = s.layout_digest };
    try std.testing.expect(try load(a, io, tmp.dir, key) == null);
    try save(io, tmp.dir, key, &snap);
    var back = (try load(a, io, tmp.dir, key)).?;
    defer back.deinit();
    try std.testing.expectEqualSlices(u8, snap.memory, back.memory);
    try std.testing.expectEqualSlices(f32, snap.carried, back.carried);
    var fresh = try Session.init(a, &layouts, 8, false);
    defer fresh.deinit();
    try fresh.restore(&back);
    try std.testing.expectEqual(@as(usize, 3), fresh.position);
    try std.testing.expectEqual(@as(f32, 7), fresh.layers[1].recurrent.matrix[1]);
    // Another prefix is another file; another layout is refused on save.
    try std.testing.expect(try load(a, io, tmp.dir, .{ .model = 1, .tokens = tokenDigest(&.{ 3, 4 }), .layout = key.layout }) == null);
    try std.testing.expectError(error.PrefixMismatch, save(io, tmp.dir, .{ .model = 1, .tokens = key.tokens, .layout = key.layout + 1 }, &snap));
}

test "a saved prefix whose size or content changed is refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const memory = try a.dupe(u8, &.{ 1, 2, 3, 4, 5, 6, 7, 8 });
    var snap: Snapshot = .{ .gpa = a, .memory = memory, .position = 1, .capacity = 4, .layout_digest = 9 };
    defer snap.deinit();
    const key: Key = .{ .model = 2, .tokens = 3, .layout = 9 };
    try save(io, tmp.dir, key, &snap);
    var name: [64]u8 = undefined;
    const path = fileName(&name, key);
    // One flipped payload byte: same size, different digest.
    {
        const file = try tmp.dir.openFile(io, path, .{ .mode = .read_write });
        defer file.close(io);
        try file.writePositionalAll(io, &.{0xff}, @sizeOf(Header) + 2);
    }
    try std.testing.expectError(error.PrefixCorrupt, load(a, io, tmp.dir, key));
    // One byte more than the header declares.
    {
        const file = try tmp.dir.openFile(io, path, .{ .mode = .read_write });
        defer file.close(io);
        try file.writePositionalAll(io, &.{0}, @sizeOf(Header) + memory.len);
    }
    try std.testing.expectError(error.PrefixMismatch, load(a, io, tmp.dir, key));
}

test "a saved prefix keeps its position spans, and spans a session could not hold are refused" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const Session = session.Session;
    const layouts = [_]session.Layout{.{ .attention = .{ .key_row = 2, .value_row = 2, .precision = .f16 } }};
    var s = try Session.init(a, &layouts, 32, false);
    defer s.deinit();
    // Two text rows, a 3x2 image (six rows advancing three), two more rows.
    try s.beginChunk(2);
    try s.commitChunk(2);
    try s.addSpan(.{ .row = 2, .count = 6, .advance = 3, .columns = 2 });
    try s.beginChunk(8);
    try s.commitChunk(8);
    var snap = try s.snapshot(a);
    defer snap.deinit();
    const key: Key = .{ .model = 5, .tokens = 6, .layout = s.layout_digest };
    try save(io, tmp.dir, key, &snap);
    {
        var back = (try load(a, io, tmp.dir, key)).?;
        defer back.deinit();
        var fresh = try Session.init(a, &layouts, 32, false);
        defer fresh.deinit();
        try fresh.restore(&back);
        try std.testing.expectEqual(@as(usize, 10), fresh.position);
        try std.testing.expectEqualSlices(session.PositionSpan, s.positionSpans(), fresh.positionSpans());
        // The text after the image sits three positions back, as before the save.
        try std.testing.expectEqual(s.ropePosition(9), fresh.ropePosition(9));
        try std.testing.expectEqual(@as(usize, 6), fresh.ropePosition(9));
    }
    // A span rewritten on disk: the digest covers it, and the shape check
    // runs first for one no session could hold.
    var name: [64]u8 = undefined;
    const path = fileName(&name, key);
    const cases = [_]SpanRecord{
        .{ .row = 2, .count = 6, .advance = 3, .columns = 3 }, // well formed, other bytes
        .{ .row = 8, .count = 6, .advance = 3, .columns = 2 }, // past the position
        .{ .row = 2, .count = 0, .advance = 0, .columns = 2 }, // empty
        .{ .row = 2, .count = 6, .advance = 7, .columns = 2 }, // advances past its rows
        .{ .row = 2, .count = 6, .advance = 3, .columns = 0 }, // no grid
    };
    for (cases, [_]anyerror{ error.PrefixCorrupt, error.PrefixMismatch, error.PrefixMismatch, error.PrefixMismatch, error.PrefixMismatch }) |record, expected| {
        const file = try tmp.dir.openFile(io, path, .{ .mode = .read_write });
        defer file.close(io);
        try file.writePositionalAll(io, std.mem.asBytes(&record), @sizeOf(Header));
        try std.testing.expectError(expected, load(a, io, tmp.dir, key));
    }
    // More spans than a session holds.
    {
        const file = try tmp.dir.openFile(io, path, .{ .mode = .read_write });
        defer file.close(io);
        var header: Header = undefined;
        _ = try file.readPositionalAll(io, std.mem.asBytes(&header), 0);
        header.span_count = session.max_spans + 1;
        try file.writePositionalAll(io, std.mem.asBytes(&header), 0);
    }
    try std.testing.expectError(error.PrefixMismatch, load(a, io, tmp.dir, key));
}

test "a version 2 file is a miss" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const memory = try a.dupe(u8, &.{ 1, 2, 3, 4 });
    var snap: Snapshot = .{ .gpa = a, .memory = memory, .position = 1, .capacity = 4, .layout_digest = 9 };
    defer snap.deinit();
    const key: Key = .{ .model = 2, .tokens = 3, .layout = 9 };
    try save(io, tmp.dir, key, &snap);
    var name: [64]u8 = undefined;
    const file = try tmp.dir.openFile(io, fileName(&name, key), .{ .mode = .read_write });
    defer file.close(io);
    const old: u32 = 2;
    try file.writePositionalAll(io, std.mem.asBytes(&old), @offsetOf(Header, "version"));
    try std.testing.expectError(error.PrefixMismatch, load(a, io, tmp.dir, key));
}

test "modelDigest hashes every shard so a change in shard 2 changes the digest" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const p0 = try std.fs.path.join(a, &.{ dir, "m-00001-of-00002.gguf" });
    defer a.free(p0);
    try tmp.dir.writeFile(io, .{ .sub_path = "m-00001-of-00002.gguf", .data = "GGUFshard1" });
    try std.testing.expectError(error.ShardMissing, modelDigest(io, p0, null));

    try tmp.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = "GGUFshard2-v1" });
    const d1 = try modelDigest(io, p0, null);
    try tmp.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = "GGUFshard2-v2" });
    const d2 = try modelDigest(io, p0, null);
    try std.testing.expect(d1 != d2);
}

test "modelDigestWithLora keeps the unadapted digest and separates adapter sets" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const p = try std.fs.path.join(a, &.{ dir, "m.gguf" });
    defer a.free(p);
    try tmp.dir.writeFile(io, .{ .sub_path = "m.gguf", .data = "GGUFmodel" });

    const plain = try modelDigest(io, p, null);
    try std.testing.expectEqual(plain, try modelDigestWithLora(io, p, null, null));
    const one = try modelDigestWithLora(io, p, null, @as([32]u8, @splat(1)));
    const two = try modelDigestWithLora(io, p, null, @as([32]u8, @splat(2)));
    try std.testing.expect(one != plain);
    try std.testing.expect(two != plain);
    try std.testing.expect(one != two);

    try std.testing.expectEqual(plain, try modelDigestWithExtras(io, p, null, null, null));
    try std.testing.expectEqual(one, try modelDigestWithExtras(io, p, null, @as([32]u8, @splat(1)), null));
    const ovl_a = try modelDigestWithExtras(io, p, null, null, @as([32]u8, @splat(3)));
    const ovl_b = try modelDigestWithExtras(io, p, null, null, @as([32]u8, @splat(4)));
    try std.testing.expect(ovl_a != plain);
    try std.testing.expect(ovl_a != one);
    try std.testing.expect(ovl_a != ovl_b);
}
