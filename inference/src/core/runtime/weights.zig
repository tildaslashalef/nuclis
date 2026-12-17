//! Read-only mapped GGUF storage (a single file or a shard set). Tensor views
//! borrow the mappings; mappings and parsed documents must outlive execution.
//! Files must not change while open.
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const cpu = @import("../../backends/cpu/root.zig");
const quant = @import("../quant/decode.zig");
const alloc_check = @import("../../alloc_check.zig");

/// One shard's mapped bytes and tensor-data offset.
pub const Shard = struct {
    file: []const u8,
    data_offset: u64,
};

pub const View = struct {
    file: []const u8,
    data_offset: u64,
    /// When non-empty, per-shard mappings indexed by `tensor.shard`; empty
    /// means a single-file view backed by `file` and `data_offset`.
    shards: []const Shard = &.{},

    fn shardOf(self: View, tensor: *const gguf.Tensor) error{TensorOutOfBounds}!Shard {
        if (self.shards.len == 0) {
            if (tensor.shard != 0) return error.TensorOutOfBounds;
            return .{ .file = self.file, .data_offset = self.data_offset };
        }
        if (tensor.shard >= self.shards.len) return error.TensorOutOfBounds;
        return self.shards[tensor.shard];
    }

    pub fn bytes(self: View, tensor: *const gguf.Tensor) ![]const u8 {
        const s = try self.shardOf(tensor);
        const start = try std.math.add(u64, s.data_offset, tensor.offset);
        if (start > s.file.len or tensor.bytes > s.file.len - start) return error.TensorOutOfBounds;
        return s.file[@intCast(start)..][0..@intCast(tensor.bytes)]; // checked: `start` and `tensor.bytes` are bounded by `s.file.len`, the line above
    }
    /// Hints that `tensor`'s pages are read at random (`MADV_RANDOM`): a
    /// lookup table touched a few rows per token, where read-ahead only
    /// evicts pages that are needed. Best effort; a refused hint changes
    /// nothing.
    pub fn adviseRandom(self: View, tensor: *const gguf.Tensor) void {
        const region = self.bytes(tensor) catch return;
        if (region.len == 0) return;
        const start = std.mem.alignBackward(usize, @intFromPtr(region.ptr), std.heap.pageSize());
        const ptr: [*]align(std.heap.page_size_min) u8 = @ptrFromInt(start);
        std.posix.madvise(ptr, @intFromPtr(region.ptr) + region.len - start, std.posix.MADV.RANDOM) catch {};
    }
    pub fn matrix(self: View, tensor: *const gguf.Tensor) !cpu.Matrix {
        if (tensor.dimensions.len != 2) return error.InvalidShape;
        return .{ .columns = std.math.cast(usize, tensor.dimensions[0]) orelse return error.Overflow, .rows = std.math.cast(usize, tensor.dimensions[1]) orelse return error.Overflow, .encoding = tensor.encoding_id, .bytes = try self.bytes(tensor) };
    }
    /// A 3-D tensor `[experts][rows][columns]` (GGUF dimensions
    /// `[columns, rows, experts]`) as contiguous expert matrices.
    pub fn expertMatrix(self: View, tensor: *const gguf.Tensor) !cpu.ExpertMatrix {
        if (tensor.dimensions.len != 3) return error.InvalidShape;
        return .{
            .columns = std.math.cast(usize, tensor.dimensions[0]) orelse return error.Overflow,
            .rows = std.math.cast(usize, tensor.dimensions[1]) orelse return error.Overflow,
            .experts = std.math.cast(usize, tensor.dimensions[2]) orelse return error.Overflow,
            .encoding = tensor.encoding_id,
            .bytes = try self.bytes(tensor),
        };
    }
    pub fn row(self: View, tensor: *const gguf.Tensor, index: usize, output: []f32) !void {
        const m = try self.matrix(tensor);
        if (index >= m.rows or output.len != m.columns or m.rows == 0 or m.bytes.len % m.rows != 0) return error.InvalidShape;
        const width = m.bytes.len / m.rows;
        try quant.row(m.encoding, m.bytes[index * width ..][0..width], output);
    }
    /// Borrowed F32 storage, read explicitly as little endian to avoid alignment
    /// and host-endian assumptions. Used for small weights, not matrix decode.
    pub fn scalar(self: View, tensor: *const gguf.Tensor, index: usize) !f32 {
        if (tensor.encoding_id != 0 or index >= tensor.elements) return error.InvalidShape;
        const raw = try self.bytes(tensor);
        if (index >= raw.len / 4) return error.TensorOutOfBounds;
        return @bitCast(std.mem.readInt(u32, raw[index * 4 ..][0..4], .little));
    }
    /// Copies an entire F32 tensor into caller-owned memory, so hot loops read
    /// aligned host values instead of re-decoding the mapping per element.
    pub fn vector(self: View, alloc: std.mem.Allocator, tensor: *const gguf.Tensor) ![]f32 {
        if (tensor.encoding_id != 0) return error.InvalidShape;
        const raw = try self.bytes(tensor);
        if (raw.len != tensor.elements * 4) return error.InvalidShape;
        const out = try alloc.alloc(f32, @intCast(tensor.elements)); // checked: `raw.len == tensor.elements * 4`, the line above
        for (out, 0..) |*x, i| x.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        return out;
    }
};

const MappedShard = struct {
    file: std.Io.File,
    mapping: std.Io.File.MemoryMap,
};

const max_shard_bytes: u64 = 128 * @as(u64, 1024 * 1024 * 1024);

fn openOneShard(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !struct { shard: MappedShard, doc: gguf.Document } {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    errdefer file.close(io);
    const stat = try file.stat(io);
    if (stat.kind != .file) return error.NotRegularFile;
    if (stat.size == 0 or stat.size > max_shard_bytes) return error.LimitExceeded;
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.reader(io, &buffer);
    var doc = try gguf.parse(alloc, &reader.interface, stat.size, .{});
    errdefer doc.deinit();
    const map = try file.createMemoryMap(io, .{ .len = std.math.cast(usize, stat.size) orelse return error.LimitExceeded, .protection = .{ .read = true, .write = false }, .populate = false });
    return .{ .shard = .{ .file = file, .mapping = map }, .doc = doc };
}

pub const Mapped = struct {
    alloc: std.mem.Allocator,
    shards: []MappedShard,
    views: []Shard,
    set: gguf.Set,
    /// Merged document view (shard 0 metadata, all shards' tensors with
    /// `Tensor.shard` set). Borrows `set`; never call `document.deinit()`.
    document: gguf.Document,

    pub fn open(alloc: std.mem.Allocator, io: std.Io, path: []const u8) !Mapped {
        return openDiagnosed(alloc, io, path, null);
    }

    /// Opens a single GGUF or a complete shard set from shard 1's path,
    /// mapping every shard and cleaning up partial opens on failure.
    pub fn openDiagnosed(alloc: std.mem.Allocator, io: std.Io, path: []const u8, missing: ?*gguf.Missing) !Mapped {
        const limits: gguf.Limits = .{};
        const shard_name = gguf.parseShardName(path);
        if (shard_name) |sn| if (sn.index > 1) return error.NotFirstShard;

        var first = try openOneShard(alloc, io, path);
        var first_owned = true;
        errdefer if (first_owned) {
            first.shard.mapping.destroy(io);
            first.shard.file.close(io);
            first.doc.deinit();
        };

        const no0 = try gguf.splitField(first.doc, "split.no");
        if (no0) |no| if (no > 0) return error.NotFirstShard;
        const count0 = try gguf.splitField(first.doc, "split.count");
        const count: usize = if (count0) |c| blk: {
            if (c == 0) return error.ShardMismatch;
            if (c > limits.shard_count) return error.LimitExceeded;
            if (shard_name) |sn| if (sn.total != c) return error.ShardMismatch;
            break :blk @intCast(c); // checked: `c <= limits.shard_count`
        } else blk: {
            if (shard_name) |sn| if (sn.total > 1) return error.ShardMismatch;
            break :blk 1;
        };

        if (count > 1 and shard_name == null) return error.ShardMissing;

        const shards = try alloc.alloc(MappedShard, count);
        var mapped_count: usize = 0;
        errdefer {
            for (shards[0..mapped_count]) |*s| {
                s.mapping.destroy(io);
                s.file.close(io);
            }
            alloc.free(shards);
        }
        const views = try alloc.alloc(Shard, count);
        errdefer alloc.free(views);
        const docs = try alloc.alloc(gguf.Document, count);
        var doc_count: usize = 0;
        defer {
            for (docs[0..doc_count]) |*d| d.deinit();
            alloc.free(docs);
        }
        const paths = try alloc.alloc([]const u8, count);
        defer alloc.free(paths);
        const owned_paths = try alloc.alloc([]u8, count - 1);
        var paths_built: usize = 0;
        defer {
            for (owned_paths[0..paths_built]) |p| alloc.free(p);
            alloc.free(owned_paths);
        }

        shards[0] = first.shard;
        views[0] = .{ .file = first.shard.mapping.memory, .data_offset = first.doc.data_offset };
        docs[0] = first.doc;
        paths[0] = path;
        first_owned = false;
        mapped_count = 1;
        doc_count = 1;

        for (1..count) |i| {
            const sibling = try gguf.shardPath(alloc, shard_name.?, @intCast(i + 1)); // checked: `count > 1` checked `shard_name != null` above, and `i + 1 <= count <= limits.shard_count`
            owned_paths[paths_built] = sibling;
            paths_built += 1;
            paths[i] = sibling;
            const part = openOneShard(alloc, io, sibling) catch |err| switch (err) {
                error.FileNotFound => {
                    if (missing) |m| m.note(sibling);
                    return error.ShardMissing;
                },
                else => return err,
            };
            shards[i] = part.shard;
            views[i] = .{ .file = part.shard.mapping.memory, .data_offset = part.doc.data_offset };
            docs[i] = part.doc;
            mapped_count += 1;
            doc_count += 1;
        }

        const set = try gguf.Set.initWithPaths(alloc, docs, paths, limits);
        doc_count = 0;
        return .{ .alloc = alloc, .shards = shards, .views = views, .set = set, .document = set.document };
    }

    pub fn view(self: *const Mapped) View {
        return .{
            .file = self.views[0].file,
            .data_offset = self.views[0].data_offset,
            .shards = self.views,
        };
    }

    /// Shard 0's GGUF directory bytes (for lazy metadata array readers such as vocabulary loading).
    pub fn directory(self: *const Mapped) []const u8 {
        return self.shards[0].mapping.memory[0..@intCast(self.document.directory_bytes)]; // checked: `gguf.parse` holds `directory_bytes <= file_bytes == mapping.memory.len`
    }

    /// Mapped size in bytes of shard `index`.
    pub fn shardBytes(self: *const Mapped, index: usize) u64 {
        return self.shards[index].mapping.memory.len;
    }

    pub fn deinit(self: *Mapped, io: std.Io) void {
        for (self.shards) |*s| {
            s.mapping.destroy(io);
            s.file.close(io);
        }
        self.set.deinit();
        self.alloc.free(self.shards);
        self.alloc.free(self.views);
        self.* = undefined;
    }
};

test "weight views validate offsets and decode selected rows" {
    const raw = "xxxx\x00\x00\x80\x3f\x00\x00\x00\x40";
    const view_: View = .{ .file = raw, .data_offset = 4 };
    var tensor: gguf.Tensor = .{ .name = "test", .dimensions = &.{ 1, 2 }, .encoding_id = 0, .offset = 0, .bytes = 8, .elements = 2 };
    var output: [1]f32 = undefined;
    try view_.row(&tensor, 1, &output);
    try std.testing.expectEqual(@as(f32, 2), output[0]);
    try std.testing.expectEqual(@as(f32, 1), try view_.scalar(&tensor, 0));
    const all = try view_.vector(std.testing.allocator, &tensor);
    defer std.testing.allocator.free(all);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2 }, all);
    try std.testing.expectError(error.InvalidShape, view_.row(&tensor, 2, &output));
    tensor.offset = 1;
    try std.testing.expectError(error.TensorOutOfBounds, view_.bytes(&tensor));
    tensor.offset = std.math.maxInt(u64);
    try std.testing.expectError(error.Overflow, view_.bytes(&tensor));
    tensor.offset = 0;
    tensor.shard = 1;
    try std.testing.expectError(error.TensorOutOfBounds, view_.bytes(&tensor));
}

test "multi-shard View resolves tensors from their owning shard" {
    const raw0 = "xxxx\x00\x00\x80\x3f"; // 1.0f at offset 4
    const raw1 = "yyyyyyyy\x00\x00\x40\x40"; // 3.0f at offset 8
    const shards = [_]Shard{
        .{ .file = raw0, .data_offset = 4 },
        .{ .file = raw1, .data_offset = 8 },
    };
    const v: View = .{ .file = raw0, .data_offset = 4, .shards = &shards };
    const t0: gguf.Tensor = .{ .name = "a", .dimensions = &.{ 1, 1 }, .encoding_id = 0, .offset = 0, .bytes = 4, .elements = 1, .shard = 0 };
    const t1: gguf.Tensor = .{ .name = "b", .dimensions = &.{ 1, 1 }, .encoding_id = 0, .offset = 0, .bytes = 4, .elements = 1, .shard = 1 };
    const bad: gguf.Tensor = .{ .name = "c", .dimensions = &.{ 1, 1 }, .encoding_id = 0, .offset = 0, .bytes = 4, .elements = 1, .shard = 2 };
    var out: [1]f32 = undefined;
    try v.row(&t0, 0, &out);
    try std.testing.expectEqual(@as(f32, 1), out[0]);
    try v.row(&t1, 0, &out);
    try std.testing.expectEqual(@as(f32, 3), out[0]);
    try std.testing.expectError(error.TensorOutOfBounds, v.bytes(&bad));
}

test "Mapped.open maps a shard set, rejects missing/non-first shards, and cleans up partial opens" {
    const gguf_writer = @import("../formats/gguf_writer.zig");
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const fill = struct {
        fn f(_: void, index: usize, out: []u8) void {
            const val: f32 = @floatFromInt(index + 1);
            std.mem.writeInt(u32, out[0..4], @bitCast(val), .little);
        }
    }.f;
    const parts = try gguf_writer.splitAt(a, &.{
        .{ .key = "general.architecture", .value = .{ .string = "test" } },
    }, &.{
        .{ .name = "w0", .dimensions = &.{ 1, 1 }, .encoding = 0 },
        .{ .name = "w1", .dimensions = &.{ 1, 1 }, .encoding = 0 },
    }, 1, {}, fill);
    defer a.free(parts[0]);
    defer a.free(parts[1]);

    try tmp.dir.writeFile(io, .{ .sub_path = "m-00001-of-00002.gguf", .data = parts[0] });
    const p0 = try std.fs.path.join(a, &.{ dir, "m-00001-of-00002.gguf" });
    defer a.free(p0);
    const p1 = try std.fs.path.join(a, &.{ dir, "m-00002-of-00002.gguf" });
    defer a.free(p1);

    // Partial open: shard 1 maps, shard 2 is missing -> shard 1 is unmapped without leak.
    var missing: gguf.Missing = .{};
    try std.testing.expectError(error.ShardMissing, Mapped.openDiagnosed(a, io, p0, &missing));
    try std.testing.expectEqualStrings(p1, missing.path().?);

    // Non-first shard is refused.
    try tmp.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = parts[1] });
    try std.testing.expectError(error.NotFirstShard, Mapped.open(a, io, p1));

    // Full set opens, resolves tensors across both shards, and survives allocation failures.
    try alloc_check.checkAll(a, struct {
        fn check(alloc: std.mem.Allocator, path: []const u8) !void {
            var m = try Mapped.open(alloc, std.testing.io, path);
            defer m.deinit(std.testing.io);
            const v = m.view();
            var out: [1]f32 = undefined;
            try v.row(&m.document.tensors[0], 0, &out);
            try std.testing.expectEqual(@as(f32, 1), out[0]);
            try v.row(&m.document.tensors[1], 0, &out);
            try std.testing.expectEqual(@as(f32, 2), out[0]);
        }
    }.check, .{p0});
}
