//! Read-only mapped GGUF storage (a single file or a shard set). Tensor views
//! borrow the mappings; mappings and parsed documents must outlive execution.
//! Files must not change while open.
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const cpu = @import("../../cpu/root.zig");
const quant = @import("../quant/decode.zig");
const lora = @import("lora.zig");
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
    /// Adapters loaded against these mappings: `matrix`, `expertMatrix`, and
    /// `row` attach or add their deltas. Borrowed; must outlive the view.
    lora: ?*const lora.Set = null,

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
    /// The adapter entries on the tensor whose bytes are `raw`, if any.
    fn loraEntries(self: View, raw: []const u8) ?[]const lora.Entry {
        const set = self.lora orelse return null;
        return set.forPtr(raw.ptr);
    }
    pub fn matrix(self: View, tensor: *const gguf.Tensor) !cpu.Matrix {
        if (tensor.dimensions.len != 2) return error.InvalidShape;
        const raw = try self.bytes(tensor);
        return .{
            .columns = std.math.cast(usize, tensor.dimensions[0]) orelse return error.Overflow,
            .rows = std.math.cast(usize, tensor.dimensions[1]) orelse return error.Overflow,
            .encoding = tensor.encoding_id,
            .bytes = raw,
            .lora = if (self.loraEntries(raw)) |entries| .{ .entries = entries } else null,
        };
    }
    /// A 3-D tensor `[experts][rows][columns]` (GGUF dimensions
    /// `[columns, rows, experts]`) as contiguous expert matrices.
    pub fn expertMatrix(self: View, tensor: *const gguf.Tensor) !cpu.ExpertMatrix {
        if (tensor.dimensions.len != 3) return error.InvalidShape;
        const raw = try self.bytes(tensor);
        return .{
            .columns = std.math.cast(usize, tensor.dimensions[0]) orelse return error.Overflow,
            .rows = std.math.cast(usize, tensor.dimensions[1]) orelse return error.Overflow,
            .experts = std.math.cast(usize, tensor.dimensions[2]) orelse return error.Overflow,
            .encoding = tensor.encoding_id,
            .bytes = raw,
            .lora = self.loraEntries(raw),
        };
    }
    /// Decodes row `index` (a token's embedding, for `token_embd`) and adds
    /// the adapters' delta row; all checks precede writing `output`.
    pub fn row(self: View, tensor: *const gguf.Tensor, index: usize, output: []f32) !void {
        const m = try self.matrix(tensor);
        if (index >= m.rows or output.len != m.columns or m.rows == 0 or m.bytes.len % m.rows != 0) return error.InvalidShape;
        const width = m.bytes.len / m.rows;
        if (m.lora) |ref| try lora.checkRow(ref, index, output.len);
        try quant.row(m.encoding, m.bytes[index * width ..][0..width], output);
        if (m.lora) |ref| lora.addRow(ref, index, output);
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
    /// Adapters every `view` carries; see `setLora`.
    lora: ?*const lora.Set = null,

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
            .lora = self.lora,
        };
    }

    /// Attaches adapters (null detaches) to views taken from now on. `set`
    /// must have been loaded against this mapping and must outlive those
    /// views; the mapping does not own it.
    pub fn setLora(self: *Mapped, set: ?*const lora.Set) void {
        self.lora = set;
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

test "View.row adds an adapter's delta row, exactly the base at scale zero" {
    const gguf_writer = @import("../formats/gguf_writer.zig");
    const a = std.testing.allocator;
    const fill = struct {
        fn f(_: void, index: usize, out: []u8) void {
            for (0..out.len / 4) |i| {
                const step: i32 = @intCast((i * 5 + index * 3) % 7);
                const v: f32 = @as(f32, @floatFromInt(step - 3)) * 0.25;
                std.mem.writeInt(u32, out[i * 4 ..][0..4], @bitCast(v), .little);
            }
        }
    }.f;
    const base_bytes = try gguf_writer.image(a, &.{
        .{ .key = "general.architecture", .value = .{ .string = "test" } },
    }, &.{
        .{ .name = "token_embd.weight", .dimensions = &.{ 4, 5 }, .encoding = 0 }, // hidden 4, vocab 5
        .{ .name = "blk.0.attn_q.weight", .dimensions = &.{ 4, 3 }, .encoding = 0 },
    }, {}, fill);
    defer a.free(base_bytes);
    const adapter_bytes = try gguf_writer.image(a, &.{
        .{ .key = "general.architecture", .value = .{ .string = "test" } },
        .{ .key = "general.type", .value = .{ .string = "adapter" } },
        .{ .key = "adapter.type", .value = .{ .string = "lora" } },
    }, &.{
        .{ .name = "token_embd.weight.lora_a", .dimensions = &.{ 2, 5 }, .encoding = 0 },
        .{ .name = "token_embd.weight.lora_b", .dimensions = &.{ 2, 4 }, .encoding = 0 },
        .{ .name = "blk.0.attn_q.weight.lora_a", .dimensions = &.{ 4, 2 }, .encoding = 0 },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dimensions = &.{ 2, 3 }, .encoding = 0 },
    }, {}, fill);
    defer a.free(adapter_bytes);
    var reader: std.Io.Reader = .fixed(base_bytes);
    var doc = try gguf.parse(a, &reader, base_bytes.len, .{});
    defer doc.deinit();
    const plain: View = .{ .file = base_bytes, .data_offset = doc.data_offset };
    const embd = &doc.tensors[0];
    const q = &doc.tensors[1];

    var set = try lora.Set.loadFromMemory(a, &doc, plain, &.{.{ .bytes = adapter_bytes, .scale = 0.75 }});
    defer set.deinit();
    var adapted = plain;
    adapted.lora = &set;
    try std.testing.expectEqual(@as(usize, 1), (try adapted.matrix(embd)).lora.?.entries.len);
    try std.testing.expect((try plain.matrix(embd)).lora == null);

    // The embedding: E'[v][d] = E[v][d] + s · Σ_r A[v][r] · B[d][r].
    const e = set.forPtr((try plain.bytes(embd)).ptr).?[0];
    var base_row: [4]f32 = undefined;
    var got: [4]f32 = undefined;
    for (0..5) |v| {
        try plain.row(embd, v, &base_row);
        try adapted.row(embd, v, &got);
        for (0..4) |d| {
            var delta: f64 = 0;
            for (0..2) |r| delta += @as(f64, e.a[v * 2 + r]) * @as(f64, e.b[d * 2 + r]);
            const want: f32 = @floatCast(@as(f64, base_row[d]) + 0.75 * delta);
            try std.testing.expectApproxEqAbs(want, got[d], 1e-6);
        }
    }
    // A projection read by row: W'[o][i] = W[o][i] + s · Σ_r B[o][r] · A[r][i].
    const m = set.forPtr((try plain.bytes(q)).ptr).?[0];
    for (0..3) |o| {
        try plain.row(q, o, &base_row);
        try adapted.row(q, o, &got);
        for (0..4) |i| {
            var delta: f64 = 0;
            for (0..2) |r| delta += @as(f64, m.b[o * 2 + r]) * @as(f64, m.a[r * 4 + i]);
            const want: f32 = @floatCast(@as(f64, base_row[i]) + 0.75 * delta);
            try std.testing.expectApproxEqAbs(want, got[i], 1e-6);
        }
    }
    // Some delta is nonzero, so the comparison above saw the adapter.
    try adapted.row(embd, 1, &got);
    try plain.row(embd, 1, &base_row);
    try std.testing.expect(!std.mem.eql(f32, &base_row, &got));

    var zero = try lora.Set.loadFromMemory(a, &doc, plain, &.{.{ .bytes = adapter_bytes, .scale = 0 }});
    defer zero.deinit();
    var unchanged = plain;
    unchanged.lora = &zero;
    for (0..5) |v| {
        try plain.row(embd, v, &base_row);
        try unchanged.row(embd, v, &got);
        try std.testing.expectEqualSlices(u32, @ptrCast(&base_row), @ptrCast(&got));
    }

    // Malformed entries are refused (`row` checks before decoding).
    const wrong_width = [_]lora.Entry{.{ .kind = .embedding, .rank = 2, .in_dim = 3, .out_dim = 5, .experts = 1, .scale = 1, .a = e.a, .b = e.b }};
    try std.testing.expectError(error.InvalidShape, lora.checkRow(.{ .entries = &wrong_width }, 0, 4));
    try std.testing.expectError(error.InvalidShape, lora.checkRow(.{ .entries = set.forPtr((try plain.bytes(embd)).ptr).? }, 5, 4));
    try lora.checkRow(.{ .entries = set.forPtr((try plain.bytes(embd)).ptr).? }, 4, 4);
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
