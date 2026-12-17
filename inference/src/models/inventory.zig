//! Hydrates a directory inventory fixture (`fixtures/*.json`, captured by
//! `scripts/fixtures/gguf-inventory.py` from the real artifact) into a
//! `gguf.Document`, so adapter tests bind the pinned file's exact metadata
//! and tensor list without a model download. No weights exist: tensor
//! offsets are laid out as the file would, and any attempt to read data
//! fails at the view. Shared by every adapter; the JSON is an
//! independent capture, never generated from a binder's expectations.
//!
//! Fixture value forms: JSON integers become unsigned metadata, floats
//! `float32`, booleans `boolean`, strings `string`; an object with `type`
//! and `count` is an array descriptor whose optional `values` are retained
//! (integers of an unsigned element type as `unsigned`, other integers as
//! `signed`, floats as `float`, booleans as `boolean`, strings as `string`,
//! matching what the parser keeps for the same element types); an object
//! with `sha256` describes a long string the fixture omits, and is skipped
//! (no key). Tensors are `[name, dimensions, encoding_id]` (single file) or
//! `[name, dimensions, encoding_id, shard]` (shard set, 0-based shard index).
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const encoding = @import("../core/encoding.zig");

pub fn document(gpa: std.mem.Allocator, json_text: []const u8) !gguf.Document {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const alloc = arena.allocator();
    const json = try std.json.parseFromSliceLeaky(std.json.Value, alloc, json_text, .{ .allocate = .alloc_always });
    var metadata: std.ArrayList(gguf.Metadata) = .empty;
    var entries = json.object.get("metadata").?.object.iterator();
    while (entries.next()) |entry| {
        const value = entry.value_ptr.*;
        const converted: struct { kind: gguf.Type, value: gguf.Value } = switch (value) {
            .integer => |n| .{ .kind = .uint32, .value = .{ .unsigned = @intCast(n) } },
            .float => |n| .{ .kind = .float32, .value = .{ .float = n } },
            .bool => |b| .{ .kind = .boolean, .value = .{ .boolean = b } },
            .string => |s| .{ .kind = .string, .value = .{ .string = s } },
            .object => |object| blk: {
                if (object.get("sha256") != null) continue;
                const element_type: gguf.Type = @fromBackingInt(@intCast(object.get("type").?.integer));
                var array: gguf.Array = .{
                    .element_type = element_type,
                    .count = @intCast(object.get("count").?.integer),
                    .file_offset = 0,
                };
                if (object.get("values")) |values| {
                    const retained = try alloc.alloc(gguf.Value, values.array.items.len);
                    for (retained, values.array.items) |*out, n| out.* = switch (element_type) {
                        .boolean => .{ .boolean = n.integer != 0 },
                        .float32, .float64 => .{ .float = switch (n) {
                            .float => |f| f,
                            .integer => |i| @floatFromInt(i),
                            else => unreachable,
                        } },
                        .uint8, .uint16, .uint32, .uint64 => .{ .unsigned = @intCast(n.integer) },
                        .string => .{ .string = n.string },
                        else => .{ .signed = n.integer },
                    };
                    array.values = retained;
                }
                break :blk .{ .kind = .array, .value = .{ .array = array } };
            },
            else => unreachable,
        };
        try metadata.append(alloc, .{ .key = entry.key_ptr.*, .kind = converted.kind, .value = converted.value });
    }
    const records = json.object.get("tensors").?.array.items;
    const tensors = try alloc.alloc(gguf.Tensor, records.len);
    const max_shards = (gguf.Limits{}).shard_count;
    var shard_offsets: std.ArrayList(u64) = .empty;
    for (tensors, records) |*tensor, record| {
        const fields = record.array.items;
        const dimensions = try alloc.alloc(u64, fields[1].array.items.len);
        var elements: u64 = 1;
        for (dimensions, fields[1].array.items) |*dim, value| {
            dim.* = @intCast(value.integer);
            elements *= dim.*;
        }
        const id: u32 = @intCast(fields[2].integer);
        const shard: u32 = if (fields.len >= 4) blk: {
            const raw = switch (fields[3]) {
                .integer => |n| n,
                else => return error.InvalidShard,
            };
            if (raw < 0 or @as(u64, @intCast(raw)) >= max_shards) return error.InvalidShard;
            break :blk @intCast(raw);
        } else 0;
        while (shard_offsets.items.len <= shard) try shard_offsets.append(alloc, 0);
        const bytes = try encoding.layout(id).?.byteCount(dimensions);
        const offset = shard_offsets.items[shard];
        const end = try std.math.add(u64, offset, bytes);
        if (end > std.math.maxInt(u64) - 31) return error.Overflow;
        tensor.* = .{
            .name = fields[0].string,
            .dimensions = dimensions,
            .encoding_id = id,
            .offset = offset,
            .bytes = bytes,
            .elements = elements,
            .shard = shard,
        };
        shard_offsets.items[shard] = std.mem.alignForward(u64, end, 32);
    }
    var total_bytes: u64 = 0;
    for (shard_offsets.items) |bytes| total_bytes = try std.math.add(u64, total_bytes, bytes);
    return .{
        .storage = arena,
        .version = 3,
        .file_bytes = total_bytes,
        .directory_bytes = 0,
        .data_offset = 0,
        .alignment = 32,
        .metadata = try metadata.toOwnedSlice(alloc),
        .tensors = tensors,
    };
}

test "fixture forms hydrate to the parser's value kinds" {
    var doc = try document(std.testing.allocator,
        \\{"metadata": {"a.count": 3, "a.eps": 0.5, "a.flag": true, "general.architecture": "x",
        \\  "a.kv": {"count": 2, "offset": 9, "type": 5, "values": [8, 1]},
        \\  "a.swa": {"count": 2, "offset": 9, "type": 7, "values": [1, 0]},
        \\  "a.big": {"count": 100, "offset": 9, "type": 8},
        \\  "tokenizer.chat_template": {"length": 5, "offset": 1, "sha256": "ab", "head": "x"}},
        \\ "tensors": [["t.weight", [4], 0], ["m.weight", [256, 2], 12]]}
    );
    defer doc.deinit();
    try std.testing.expectEqual(@as(u64, 3), doc.get("a.count").?.unsigned);
    try std.testing.expectEqual(@as(f64, 0.5), doc.get("a.eps").?.float);
    try std.testing.expect(doc.get("a.flag").?.boolean);
    try std.testing.expectEqualStrings("x", doc.string("general.architecture").?);
    try std.testing.expectEqual(@as(i64, 1), doc.get("a.kv").?.array.values.?[1].signed);
    try std.testing.expect(doc.get("a.swa").?.array.values.?[0].boolean and !doc.get("a.swa").?.array.values.?[1].boolean);
    try std.testing.expect(doc.get("a.big").?.array.values == null);
    try std.testing.expect(doc.get("tokenizer.chat_template") == null);
    try std.testing.expectEqual(@as(usize, 2), doc.tensors.len);
    try std.testing.expectEqual(@as(u32, 0), doc.tensors[0].shard);
    try std.testing.expectEqual(@as(u64, 32), doc.tensors[1].offset);
    try std.testing.expectEqual(@as(u64, 256 * 2 / 256 * 144), doc.tensors[1].bytes);
}

test "shard-set fixture hydrates shard indices and per-shard offsets" {
    var doc = try document(std.testing.allocator,
        \\{"shards": [{"file": "m-00001-of-00002.gguf", "tensors": 1}, {"file": "m-00002-of-00002.gguf", "tensors": 1}],
        \\ "metadata": {"general.architecture": "qwen4exp", "split.count": 2, "split.no": 0, "split.tensors.count": 2},
        \\ "tensors": [["a.weight", [4], 0, 0], ["b.weight", [8], 0, 1]]}
    );
    defer doc.deinit();
    try std.testing.expectEqual(@as(usize, 2), doc.tensors.len);
    try std.testing.expectEqual(@as(u32, 0), doc.tensors[0].shard);
    try std.testing.expectEqual(@as(u64, 0), doc.tensors[0].offset);
    try std.testing.expectEqual(@as(u32, 1), doc.tensors[1].shard);
    try std.testing.expectEqual(@as(u64, 0), doc.tensors[1].offset);
    try std.testing.expectEqual(@as(u64, 64), doc.file_bytes);

    try std.testing.expectError(error.InvalidShard, document(std.testing.allocator,
        \\{"metadata": {}, "tensors": [["a.weight", [4], 0, -1]]}
    ));
    try std.testing.expectError(error.InvalidShard, document(std.testing.allocator,
        \\{"metadata": {}, "tensors": [["a.weight", [4], 0, 64]]}
    ));
}

test "qwen4 shard-set and projector inventory fixtures hydrate" {
    var doc = try document(std.testing.allocator, @embedFile("../families/qwen4/fixtures/qwen4.json"));
    defer doc.deinit();
    try std.testing.expectEqualStrings("qwen4exp", doc.string("general.architecture").?);
    try std.testing.expectEqual(@as(usize, 912), doc.tensors.len);
    var shard1_count: usize = 0;
    for (doc.tensors) |t| {
        if (t.shard == 1) {
            shard1_count += 1;
            try std.testing.expectEqualStrings("per_layer_token_embd.weight", t.name);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), shard1_count);
    for (doc.metadata) |entry| {
        if (std.mem.startsWith(u8, entry.key, "qwen4exp.") and entry.kind == .array) {
            try std.testing.expect(entry.value.array.count <= gguf.retained_array_items);
            try std.testing.expect(entry.value.array.values != null);
        }
    }

    var mmproj = try document(std.testing.allocator, @embedFile("../families/qwen3vl/fixtures/qwen4-mmproj.json"));
    defer mmproj.deinit();
    try std.testing.expectEqualStrings("clip", mmproj.string("general.architecture").?);
    try std.testing.expectEqual(@as(usize, 334), mmproj.tensors.len);
}
