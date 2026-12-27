//! Optional safetensors overlay loader for Qwen4's QSA `indexer.q_proj`
//! weights (`kv_paging.index_overlay`).
//!
//! Maps and strictly validates a `.safetensors` file (via `core/formats/safetensors.zig`)
//! containing all `paged_layers` QSA `indexer.q_proj` matrices (`L = 3, 7, ...,
//! layers - 1`) in one consistent naming schema (`blk.<L>.indexer.q_proj.weight`
//! or `model.layers.<L>.self_attn.indexer.q_proj.weight`), exact shape
//! `[index_query_width, hidden]` (`[512, 2048]` on full Qwen4), and supported
//! float dtype (`BF16`, `F16`, or `F32`). Any mismatch, missing layer, extra
//! tensor, or malformed container returns a typed error.
const std = @import("std");
const Allocator = std.mem.Allocator;
const model = @import("../model.zig");
const safetensors = @import("../../../core/formats/safetensors.zig");
const cpu = @import("../../../cpu/root.zig");
const config_mod = @import("config.zig");

pub const paged_layers = config_mod.paged_layers;
pub const query_rows = model.indexer_heads * model.indexer_head_size;
pub const query_cols = model.hidden;

pub const Schema = enum {
    /// GGUF tensor naming: `blk.<L>.indexer.q_proj.weight`.
    gguf,
    /// HuggingFace tensor naming: `model.layers.<L>.self_attn.indexer.q_proj.weight`.
    huggingface,
};

pub const Error = safetensors.Error || std.Io.File.OpenError || std.Io.File.StatError || std.Io.File.MemoryMap.CreateError || error{
    NotSafetensors,
    NotRegularFile,
    NoCheckpoint,
    AmbiguousCheckpoint,
    InvalidIndex,
    IndexMismatch,
    MissingOverlayTensor,
    UnexpectedOverlayTensor,
    InvalidOverlayShape,
    UnsupportedOverlayDtype,
};

/// Read-only mapped safetensors overlay owning the backing `Checkpoint` and
/// exposing validated `cpu.Matrix` views for every QSA layer (`0..paged_layers`).
/// Callers that wrap `matrix.bytes` in Metal buffers MUST unwrap them before
/// calling `deinit()`.
pub const Overlay = struct {
    io: std.Io,
    checkpoint: safetensors.Checkpoint,
    schema: Schema,
    matrices: [paged_layers]cpu.Matrix,
    /// Content-addressed SHA-256 over every layer's dtype, shape, and bytes,
    /// folded into prefix-cache digests so overlaid and base runs never mix.
    digest: [32]u8,

    /// Opens, maps, and strictly validates `path` for Qwen4's QSA `indexer.q_proj`
    /// tensors. Caller owns the returned `Overlay` and must call `deinit()`.
    pub fn open(alloc: Allocator, io: std.Io, path: []const u8) !Overlay {
        if (!std.mem.endsWith(u8, path, ".safetensors")) return error.NotSafetensors;
        const st = try std.Io.Dir.cwd().statFile(io, path, .{});
        if (st.kind != .file) return error.NotRegularFile;

        var ckpt = try safetensors.Checkpoint.open(alloc, io, path, .{
            .header_bytes = 4 * 1024 * 1024,
            .tensor_count = 1024,
            .index_bytes = 64 * 1024,
        });
        errdefer ckpt.deinit(io);

        if (ckpt.tensorCount() < paged_layers) return error.MissingOverlayTensor;
        if (ckpt.tensorCount() > paged_layers) return error.UnexpectedOverlayTensor;

        const schema: Schema = blk: {
            var first_name: [64]u8 = undefined;
            const gguf_name = formatName(&first_name, .gguf, 3);
            if (ckpt.get(gguf_name) != null) break :blk .gguf;
            const hf_name = formatName(&first_name, .huggingface, 3);
            if (ckpt.get(hf_name) != null) break :blk .huggingface;
            return error.MissingOverlayTensor;
        };

        var matrices: [paged_layers]cpu.Matrix = undefined;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("nuclis-qwen4-index-overlay-v1");
        var name_buf: [64]u8 = undefined;

        for (0..paged_layers) |g| {
            const il = g * 4 + 3;
            const name = formatName(&name_buf, schema, il);
            const ref = ckpt.get(name) orelse return error.MissingOverlayTensor;
            const t = ref.tensor;
            if (t.shape.len != 2 or t.shape[0] != query_rows or t.shape[1] != query_cols) {
                return error.InvalidOverlayShape;
            }
            const enc: u32 = switch (t.dtype) {
                .f32 => 0,
                .f16 => 1,
                .bf16 => 30,
                else => return error.UnsupportedOverlayDtype,
            };
            const expected_bytes: usize = query_rows * query_cols * @as(usize, t.dtype.size());
            if (ref.bytes.len != expected_bytes) return error.InvalidOverlayShape;

            matrices[g] = .{
                .columns = query_cols,
                .rows = query_rows,
                .encoding = enc,
                .bytes = ref.bytes,
                .lora = null,
            };

            var meta: [24]u8 = undefined;
            std.mem.writeInt(u64, meta[0..8], il, .little);
            std.mem.writeInt(u64, meta[8..16], enc, .little);
            std.mem.writeInt(u64, meta[16..24], expected_bytes, .little);
            hasher.update(&meta);
            hasher.update(ref.bytes);
        }

        return .{
            .io = io,
            .checkpoint = ckpt,
            .schema = schema,
            .matrices = matrices,
            .digest = hasher.finalResult(),
        };
    }

    pub fn deinit(self: *Overlay) void {
        self.checkpoint.deinit(self.io);
        self.* = undefined;
    }

    /// Returns the validated `cpu.Matrix` for QSA layer index `qsa_idx` (`il / 4`).
    pub fn matrix(self: *const Overlay, qsa_idx: usize) cpu.Matrix {
        std.debug.assert(qsa_idx < paged_layers);
        return self.matrices[qsa_idx];
    }
};

fn formatName(buf: *[64]u8, schema: Schema, il: usize) []const u8 {
    return switch (schema) {
        .gguf => std.fmt.bufPrint(buf, "blk.{d}.indexer.q_proj.weight", .{il}) catch unreachable,
        .huggingface => std.fmt.bufPrint(buf, "model.layers.{d}.self_attn.indexer.q_proj.weight", .{il}) catch unreachable,
    };
}

pub const TestEntry = struct { name: []const u8, dtype: []const u8, shape: []const u64, bytes: []const u8 };

/// Builds a synthetic single-file `.safetensors` image in memory for tests.
pub fn buildTestImage(alloc: Allocator, entries: []const TestEntry) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    defer header.deinit(alloc);
    try header.append(alloc, '{');
    var offset: usize = 0;
    for (entries, 0..) |e, idx| {
        if (idx > 0) try header.append(alloc, ',');
        try header.appendSlice(alloc, "\"");
        try header.appendSlice(alloc, e.name);
        try header.appendSlice(alloc, "\":{\"dtype\":\"");
        try header.appendSlice(alloc, e.dtype);
        try header.appendSlice(alloc, "\",\"shape\":[");
        for (e.shape, 0..) |dim, di| {
            if (di > 0) try header.append(alloc, ',');
            var num_buf: [32]u8 = undefined;
            const s = try std.fmt.bufPrint(&num_buf, "{d}", .{dim});
            try header.appendSlice(alloc, s);
        }
        var off_buf: [64]u8 = undefined;
        const off_str = try std.fmt.bufPrint(&off_buf, "],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + e.bytes.len });
        try header.appendSlice(alloc, off_str);
        offset += e.bytes.len;
    }
    try header.append(alloc, '}');

    const total = 8 + header.items.len + offset;
    const out = try alloc.alloc(u8, total);
    std.mem.writeInt(u64, out[0..8], header.items.len, .little);
    @memcpy(out[8..][0..header.items.len], header.items);
    var pos: usize = 8 + header.items.len;
    for (entries) |e| {
        @memcpy(out[pos..][0..e.bytes.len], e.bytes);
        pos += e.bytes.len;
    }
    return out;
}

fn writeTmpFile(alloc: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, name: []const u8, data: []const u8) ![]u8 {
    try dir.writeFile(io, .{ .sub_path = name, .data = data });
    return std.fs.path.join(alloc, &.{ prefix, name });
}

test "IndexOverlay loads valid BF16, F16, and F32 overlays in both naming schemas" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(alloc, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer alloc.free(prefix);

    const Case = struct { schema: Schema, dtype: []const u8, elem: usize, enc: u32, file: []const u8 };
    const cases = [_]Case{
        .{ .schema = .gguf, .dtype = "BF16", .elem = 2, .enc = 30, .file = "bf16-gguf.safetensors" },
        .{ .schema = .huggingface, .dtype = "F16", .elem = 2, .enc = 1, .file = "f16-hf.safetensors" },
        .{ .schema = .gguf, .dtype = "F32", .elem = 4, .enc = 0, .file = "f32-gguf.safetensors" },
    };

    var digests: [cases.len][32]u8 = undefined;
    for (cases, 0..) |c, ci| {
        const bytes_per_tensor = query_rows * query_cols * c.elem;
        const payload = try alloc.alloc(u8, bytes_per_tensor);
        defer alloc.free(payload);
        @memset(payload, @intCast(ci + 1));

        var names: [paged_layers][64]u8 = undefined;
        var entries: [paged_layers]TestEntry = undefined;
        const shape = [_]u64{ query_rows, query_cols };
        for (0..paged_layers) |g| {
            entries[g] = .{
                .name = formatName(&names[g], c.schema, g * 4 + 3),
                .dtype = c.dtype,
                .shape = &shape,
                .bytes = payload,
            };
        }
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, c.file, img);
        defer alloc.free(path);

        var ovl = try Overlay.open(alloc, io, path);
        defer ovl.deinit();
        try std.testing.expectEqual(c.schema, ovl.schema);
        digests[ci] = ovl.digest;
        for (0..paged_layers) |g| {
            const m = ovl.matrix(g);
            try std.testing.expectEqual(@as(usize, query_rows), m.rows);
            try std.testing.expectEqual(@as(usize, query_cols), m.columns);
            try std.testing.expectEqual(c.enc, m.encoding);
            try std.testing.expectEqual(bytes_per_tensor, m.bytes.len);
            try std.testing.expectEqual(@as(u8, @intCast(ci + 1)), m.bytes[0]);
        }
    }
    try std.testing.expect(!std.mem.eql(u8, &digests[0], &digests[1]));
    try std.testing.expect(!std.mem.eql(u8, &digests[0], &digests[2]));
}

test "IndexOverlay refuses missing layers, extra tensors, mixed schemas, bad shapes, and bad dtypes" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const prefix = try std.fs.path.join(alloc, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer alloc.free(prefix);

    const bf16_bytes = try alloc.alloc(u8, query_rows * query_cols * 2);
    defer alloc.free(bf16_bytes);
    @memset(bf16_bytes, 0);
    const shape = [_]u64{ query_rows, query_cols };

    // 1. Missing layer (only paged_layers - 1 tensors).
    {
        var names: [paged_layers - 1][64]u8 = undefined;
        var entries: [paged_layers - 1]TestEntry = undefined;
        for (0..paged_layers - 1) |g| {
            entries[g] = .{ .name = formatName(&names[g], .gguf, g * 4 + 3), .dtype = "BF16", .shape = &shape, .bytes = bf16_bytes };
        }
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "missing.safetensors", img);
        defer alloc.free(path);
        try std.testing.expectError(error.MissingOverlayTensor, Overlay.open(alloc, io, path));
    }

    // 2. Extra unexpected tensor.
    {
        var names: [paged_layers][64]u8 = undefined;
        var entries: [paged_layers + 1]TestEntry = undefined;
        for (0..paged_layers) |g| {
            entries[g] = .{ .name = formatName(&names[g], .gguf, g * 4 + 3), .dtype = "BF16", .shape = &shape, .bytes = bf16_bytes };
        }
        entries[paged_layers] = .{ .name = "blk.3.indexer.k_proj.weight", .dtype = "BF16", .shape = &shape, .bytes = bf16_bytes };
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "extra.safetensors", img);
        defer alloc.free(path);
        try std.testing.expectError(error.UnexpectedOverlayTensor, Overlay.open(alloc, io, path));
    }

    // 3. Mixed schemas (layer 3 GGUF, layer 7 HF).
    {
        var names: [paged_layers][64]u8 = undefined;
        var entries: [paged_layers]TestEntry = undefined;
        for (0..paged_layers) |g| {
            const schema: Schema = if (g == 0) .gguf else .huggingface;
            entries[g] = .{ .name = formatName(&names[g], schema, g * 4 + 3), .dtype = "BF16", .shape = &shape, .bytes = bf16_bytes };
        }
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "mixed.safetensors", img);
        defer alloc.free(path);
        try std.testing.expectError(error.MissingOverlayTensor, Overlay.open(alloc, io, path));
    }

    // 4. Transposed shape `[query_cols, query_rows]`.
    {
        var names: [paged_layers][64]u8 = undefined;
        var entries: [paged_layers]TestEntry = undefined;
        const bad_shape = [_]u64{ query_cols, query_rows };
        for (0..paged_layers) |g| {
            entries[g] = .{ .name = formatName(&names[g], .gguf, g * 4 + 3), .dtype = "BF16", .shape = &bad_shape, .bytes = bf16_bytes };
        }
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "transposed.safetensors", img);
        defer alloc.free(path);
        try std.testing.expectError(error.InvalidOverlayShape, Overlay.open(alloc, io, path));
    }

    // 5. Unsupported dtype (`I32`).
    {
        const i32_bytes = try alloc.alloc(u8, query_rows * query_cols * 4);
        defer alloc.free(i32_bytes);
        @memset(i32_bytes, 0);
        var names: [paged_layers][64]u8 = undefined;
        var entries: [paged_layers]TestEntry = undefined;
        for (0..paged_layers) |g| {
            entries[g] = .{ .name = formatName(&names[g], .gguf, g * 4 + 3), .dtype = "I32", .shape = &shape, .bytes = i32_bytes };
        }
        const img = try buildTestImage(alloc, &entries);
        defer alloc.free(img);
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "i32.safetensors", img);
        defer alloc.free(path);
        try std.testing.expectError(error.UnsupportedOverlayDtype, Overlay.open(alloc, io, path));
    }

    // 6. Truncated/malformed file.
    {
        const path = try writeTmpFile(alloc, io, tmp.dir, prefix, "corrupt.safetensors", "bad");
        defer alloc.free(path);
        try std.testing.expectError(error.EndOfStream, Overlay.open(alloc, io, path));
    }

    // 7. Rejects index JSON files and directories up front.
    {
        const json_path = try writeTmpFile(alloc, io, tmp.dir, prefix, "model.safetensors.index.json", "{}");
        defer alloc.free(json_path);
        try std.testing.expectError(error.NotSafetensors, Overlay.open(alloc, io, json_path));
        try std.testing.expectError(error.NotSafetensors, Overlay.open(alloc, io, prefix));
    }
}
