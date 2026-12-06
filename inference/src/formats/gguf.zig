//! Bounded GGUF v3 (little-endian) directory reader.
//!
//! parse() consumes only the header, metadata, and tensor descriptors. The caller
//! supplies a Reader and file size, so tests use bytes and production uses a file.
//! The returned Document owns an arena: names and scalar metadata survive reader
//! reuse. Large metadata arrays retain descriptors, not millions of allocations.
//! No tensor weights are read. Their complete byte ranges are validated instead.
const std = @import("std");
const alloc_check = @import("../alloc_check.zig");
const encoding = @import("../tensor/encoding.zig");
const Allocator = std.mem.Allocator;

pub const Limits = struct {
    directory_bytes: u64 = 64 * 1024 * 1024,
    metadata_count: u64 = 16_384,
    tensor_count: u64 = 100_000,
    string_bytes: u64 = 1024 * 1024,
    array_items: u64 = 32_000_000,
    shard_count: u64 = 64,
};

pub const Type = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

/// Numeric and boolean arrays of at most this many elements keep their
/// values in the Document; larger ones keep a descriptor. Sized for
/// per-layer arrays (Gemma 4's 48-layer patterns) with room for the
/// families to come; vocabulary arrays are millions of elements.
pub const retained_array_items = 64;

/// Arrays under these key prefixes are retained whole, strings included,
/// up to `retained_prefixed_items`: configuration a binding must read
/// (the Hadamard rotation's sign vectors and weight lists), never vocabulary.
pub const retained_key_prefixes = [_][]const u8{"prism.hadamard."};
pub const retained_prefixed_items = 65_536;

pub const Array = struct {
    element_type: Type,
    count: u64,
    file_offset: u64,
    /// Small numeric arrays (up to `retained_array_items`) are retained for
    /// architecture settings such as RoPE sections and per-layer patterns.
    /// Vocabulary-sized arrays remain lazy.
    values: ?[]const Value = null,
};

/// Bounded, allocation-free access to lazy arrays in a borrowed directory image.
/// `directory` starts at file offset zero and excludes tensor data. Returned
/// slices borrow it, not the Document. Supports string, uint8, int32, uint64,
/// and int64 lazy arrays; extending access does not change inspection's lazy storage.
pub const ArrayReader = struct {
    bytes: []const u8,
    remaining: u64,
    kind: Type,
    string_bytes: u64,

    pub fn init(array: Array, directory: []const u8, limits: Limits) Error!ArrayReader {
        if (directory.len > limits.directory_bytes or array.count > limits.array_items)
            return error.LimitExceeded;
        const minimum: u64 = switch (array.element_type) {
            .uint8 => 1,
            .int32 => 4,
            .string, .uint64, .int64 => 8,
            else => return error.InvalidMetadataType,
        };
        if (array.file_offset > directory.len) return error.EndOfStream;
        const bytes = directory[@intCast(array.file_offset)..]; // checked: at most `directory.len`, the line above
        if (array.count > bytes.len / minimum) return error.EndOfStream;
        return .{ .bytes = bytes, .remaining = array.count, .kind = array.element_type, .string_bytes = limits.string_bytes };
    }

    /// Borrows the complete byte payload of a lazy `uint8` array from a
    /// directory image starting at file offset zero, with bounds checking.
    pub fn byteSlice(array: Array, directory: []const u8, limits: Limits) Error![]const u8 {
        if (directory.len > limits.directory_bytes or array.count > limits.array_items)
            return error.LimitExceeded;
        if (array.element_type != .uint8) return error.InvalidMetadataType;
        if (array.file_offset > directory.len) return error.EndOfStream;
        const tail = directory[@intCast(array.file_offset)..]; // checked: at most `directory.len`, the line above
        if (array.count > tail.len) return error.EndOfStream;
        return tail[0..@intCast(array.count)]; // checked: at most `tail.len`, the line above
    }

    pub fn nextString(self: *ArrayReader) Error!?[]const u8 {
        if (self.kind != .string) return error.InvalidMetadataType;
        if (self.remaining == 0) return null;
        if (self.bytes.len < 8) return error.EndOfStream;
        const len = std.mem.readInt(u64, self.bytes[0..8], .little);
        if (len > self.string_bytes) return error.LimitExceeded;
        if (len > self.bytes.len - 8) return error.EndOfStream;
        const end = 8 + @as(usize, @intCast(len)); // checked: at most `bytes.len - 8`, the line above
        const value = self.bytes[8..end];
        self.bytes = self.bytes[end..];
        self.remaining -= 1;
        return value;
    }

    pub fn nextInt32(self: *ArrayReader) Error!?i32 {
        if (self.kind != .int32) return error.InvalidMetadataType;
        if (self.remaining == 0) return null;
        if (self.bytes.len < 4) return error.EndOfStream;
        const value = std.mem.readInt(i32, self.bytes[0..4], .little);
        self.bytes = self.bytes[4..];
        self.remaining -= 1;
        return value;
    }

    pub fn nextUint64(self: *ArrayReader) Error!?u64 {
        if (self.kind != .uint64) return error.InvalidMetadataType;
        if (self.remaining == 0) return null;
        if (self.bytes.len < 8) return error.EndOfStream;
        const value = std.mem.readInt(u64, self.bytes[0..8], .little);
        self.bytes = self.bytes[8..];
        self.remaining -= 1;
        return value;
    }

    pub fn nextInt64(self: *ArrayReader) Error!?i64 {
        if (self.kind != .int64) return error.InvalidMetadataType;
        if (self.remaining == 0) return null;
        if (self.bytes.len < 8) return error.EndOfStream;
        const value = std.mem.readInt(i64, self.bytes[0..8], .little);
        self.bytes = self.bytes[8..];
        self.remaining -= 1;
        return value;
    }
};
pub const Value = union(enum) {
    unsigned: u64,
    signed: i64,
    float: f64,
    boolean: bool,
    string: []const u8,
    array: Array,
};
pub const Metadata = struct { key: []const u8, kind: Type, value: Value };
pub const Tensor = struct {
    name: []const u8,
    dimensions: []const u64,
    encoding_id: u32,
    /// Relative to the owning shard's `data_offset`, not to the file's beginning.
    offset: u64,
    bytes: u64,
    elements: u64,
    /// Zero-based shard index inside a `Set` (0 for a single file).
    shard: u32 = 0,
};

pub const Document = struct {
    storage: std.heap.ArenaAllocator,
    version: u32,
    file_bytes: u64,
    directory_bytes: u64,
    data_offset: u64,
    alignment: u32,
    metadata: []const Metadata,
    tensors: []const Tensor,

    /// Releases all directory storage. Do not copy an owning Document and then
    /// deinit both copies; returned metadata/tensor slices borrow from this owner.
    pub fn deinit(self: *Document) void {
        self.storage.deinit();
        self.* = undefined;
    }

    pub fn get(self: Document, key: []const u8) ?Value {
        for (self.metadata) |entry| {
            if (std.mem.eql(u8, entry.key, key)) return entry.value;
        }
        return null;
    }

    pub fn string(self: Document, key: []const u8) ?[]const u8 {
        return switch (self.get(key) orelse return null) {
            .string => |s| s,
            else => null,
        };
    }
};

pub const Error = Allocator.Error || std.Io.Reader.Error || error{
    InvalidMagic,
    UnsupportedVersion,
    LimitExceeded,
    InvalidMetadataType,
    UnsupportedNestedArray,
    InvalidBoolean,
    InvalidName,
    DuplicateMetadata,
    DuplicateTensor,
    InvalidAlignment,
    InvalidShape,
    Overflow,
    UnsupportedTensorType,
    TensorOutOfBounds,
    OverlappingTensors,
    ShardMismatch,
    ShardMissing,
    NotFirstShard,
};

const Cursor = struct {
    reader: *std.Io.Reader,
    position: u64 = 0,
    file_bytes: u64,
    limits: Limits,

    fn advance(self: *Cursor, n: u64) Error!void {
        // Subtraction after the position check avoids attacker-controlled addition
        // overflowing before we have a chance to reject it.
        if (self.position > self.file_bytes or n > self.file_bytes - self.position)
            return error.EndOfStream;
        if (self.position > self.limits.directory_bytes or n > self.limits.directory_bytes - self.position)
            return error.LimitExceeded;
        self.position += n;
    }

    fn int(self: *Cursor, comptime T: type) Error!T {
        try self.advance(@sizeOf(T));
        return self.reader.takeInt(T, .little);
    }

    fn skip(self: *Cursor, n: u64) Error!void {
        try self.advance(n);
        try self.reader.discardAll64(n);
    }

    fn string(self: *Cursor, alloc: Allocator) Error![]const u8 {
        const len = try self.int(u64);
        if (len > self.limits.string_bytes) return error.LimitExceeded;
        try self.advance(len);
        const bytes = try alloc.alloc(u8, std.math.cast(usize, len) orelse return error.LimitExceeded);
        try self.reader.readSliceAll(bytes);
        return bytes;
    }

    fn kind(self: *Cursor) Error!Type {
        return std.enums.fromInt(Type, try self.int(u32)) orelse error.InvalidMetadataType;
    }

    fn value(self: *Cursor, alloc: Allocator, tag: Type, retain: bool) Error!Value {
        return switch (tag) {
            .uint8 => .{ .unsigned = try self.int(u8) },
            .uint16 => .{ .unsigned = try self.int(u16) },
            .uint32 => .{ .unsigned = try self.int(u32) },
            .uint64 => .{ .unsigned = try self.int(u64) },
            .int8 => .{ .signed = try self.int(i8) },
            .int16 => .{ .signed = try self.int(i16) },
            .int32 => .{ .signed = try self.int(i32) },
            .int64 => .{ .signed = try self.int(i64) },
            .float32 => .{ .float = @as(f32, @bitCast(try self.int(u32))) },
            .float64 => .{ .float = @bitCast(try self.int(u64)) },
            .boolean => .{ .boolean = switch (try self.int(u8)) {
                0 => false,
                1 => true,
                else => return error.InvalidBoolean,
            } },
            .string => .{ .string = try self.string(alloc) },
            .array => blk: {
                const element_type = try self.kind();
                if (element_type == .array) return error.UnsupportedNestedArray;
                const count = try self.int(u64);
                if (count > self.limits.array_items) return error.LimitExceeded;
                var array: Array = .{ .element_type = element_type, .count = count, .file_offset = self.position };
                if (retain and count > retained_prefixed_items) return error.LimitExceeded;
                if (retain or (element_type != .string and count <= retained_array_items)) {
                    const values = try alloc.alloc(Value, @intCast(count)); // checked: at most `retained_array_items` or `retained_prefixed_items`
                    for (values) |*item| item.* = try self.value(alloc, element_type, false);
                    array.values = values;
                } else if (element_type == .string) {
                    for (0..@intCast(count)) |_| { // checked: at most `limits.array_items`
                        const len = try self.int(u64);
                        if (len > self.limits.string_bytes) return error.LimitExceeded;
                        try self.skip(len);
                    }
                } else if (element_type == .boolean) {
                    for (0..@intCast(count)) |_| { // checked: at most `limits.array_items`
                        if (try self.int(u8) > 1) return error.InvalidBoolean;
                    }
                } else {
                    const size: u64 = switch (element_type) {
                        .uint8, .int8 => 1,
                        .uint16, .int16 => 2,
                        .uint32, .int32, .float32 => 4,
                        .uint64, .int64, .float64 => 8,
                        else => unreachable, // checked: string, boolean, and array are handled above
                    };
                    try self.skip(try std.math.mul(u64, count, size));
                }
                break :blk .{ .array = array };
            },
        };
    }
};

fn retainedKey(key: []const u8) bool {
    for (retained_key_prefixes) |prefix| if (std.mem.startsWith(u8, key, prefix)) return true;
    return false;
}

fn validateName(name: []const u8) Error!void {
    if (name.len == 0 or name.len > 65_535 or !std.unicode.utf8ValidateSlice(name))
        return error.InvalidName;
    for (name) |byte| if (byte < 0x20 or byte == 0x7f) return error.InvalidName;
}

/// Names the tensor a rejection concerned, since the errors carry no
/// payload: filled for `UnsupportedTensorType`, `InvalidShape`, and
/// `Overflow` raised while reading or sizing a tensor's shape, so an
/// inspection can report the first offending tensor and encoding instead of
/// a bare error name. The encoding is null for a rank the reader refuses
/// before it reaches the encoding.
/// The name is copied (the directory storage is freed on error) and
/// truncated to the buffer.
pub const Rejection = struct {
    buffer: [128]u8 = undefined,
    len: usize = 0,
    encoding_id: ?u32 = null,

    pub fn tensor(self: *const Rejection) ?[]const u8 {
        return if (self.len == 0) null else self.buffer[0..self.len];
    }

    fn note(self: *Rejection, name: []const u8, encoding_id: ?u32) void {
        self.len = @min(name.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], name[0..self.len]);
        self.encoding_id = encoding_id;
    }
};

/// Reader must start at file offset zero and have at least 8 bytes of buffer
/// capacity. file_bytes is the length of the complete file, including weights.
pub fn parse(gpa: Allocator, reader: *std.Io.Reader, file_bytes: u64, limits: Limits) Error!Document {
    return parseDiagnosed(gpa, reader, file_bytes, limits, null);
}

/// `parse` with an optional `Rejection` that receives the tensor behind a
/// per-tensor rejection (see `Rejection`).
pub fn parseDiagnosed(gpa: Allocator, reader: *std.Io.Reader, file_bytes: u64, limits: Limits, rejection: ?*Rejection) Error!Document {
    var storage = std.heap.ArenaAllocator.init(gpa);
    errdefer storage.deinit();
    const alloc = storage.allocator();
    var cursor: Cursor = .{ .reader = reader, .file_bytes = file_bytes, .limits = limits };
    if (try cursor.int(u32) != 0x46554747) return error.InvalidMagic;
    const version = try cursor.int(u32);
    if (version != 3) return error.UnsupportedVersion;
    const tensor_count = try cursor.int(u64);
    const metadata_count = try cursor.int(u64);
    if (tensor_count > limits.tensor_count or metadata_count > limits.metadata_count)
        return error.LimitExceeded;
    const metadata = try alloc.alloc(Metadata, std.math.cast(usize, metadata_count) orelse return error.LimitExceeded);
    var keys = std.StringHashMap(void).init(alloc);
    var alignment: u32 = 32;
    for (metadata) |*entry| {
        const key = try cursor.string(alloc);
        try validateName(key);
        const inserted = try keys.getOrPut(key);
        if (inserted.found_existing) return error.DuplicateMetadata;
        const tag = try cursor.kind();
        const value = try cursor.value(alloc, tag, retainedKey(key));
        entry.* = .{ .key = key, .kind = tag, .value = value };
        if (std.mem.eql(u8, key, "general.alignment")) {
            if (tag != .uint32) return error.InvalidAlignment;
            alignment = @intCast(value.unsigned); // checked: the tag is `uint32`, the line above
            if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
        }
    }
    const tensors = try alloc.alloc(Tensor, std.math.cast(usize, tensor_count) orelse return error.LimitExceeded);
    var names = std.StringHashMap(void).init(alloc);
    for (tensors) |*tensor| {
        const name = try cursor.string(alloc);
        try validateName(name);
        if ((try names.getOrPut(name)).found_existing) return error.DuplicateTensor;
        const rank = try cursor.int(u32);
        if (rank == 0 or rank > 4) {
            if (rejection) |r| r.note(name, null);
            return error.InvalidShape;
        }
        const dimensions = try alloc.alloc(u64, rank);
        for (dimensions) |*dim| dim.* = try cursor.int(u64);
        const encoding_id = try cursor.int(u32);
        // The shape is judged once the encoding is read, so a rejection names both.
        var elements: u64 = 1;
        for (dimensions) |dim| {
            const shaped = if (dim == 0) error.InvalidShape else std.math.mul(u64, elements, dim);
            elements = shaped catch |err| {
                if (rejection) |r| r.note(name, encoding_id);
                return err;
            };
        }
        const layout = encoding.layout(encoding_id) orelse {
            if (rejection) |r| r.note(name, encoding_id);
            return error.UnsupportedTensorType;
        };
        const bytes = layout.byteCount(dimensions) catch |err| {
            if (rejection) |r| r.note(name, encoding_id);
            return err;
        };
        const offset = try cursor.int(u64);
        if (offset % alignment != 0) return error.InvalidAlignment;
        tensor.* = .{
            .name = name,
            .dimensions = dimensions,
            .encoding_id = encoding_id,
            .offset = offset,
            .bytes = bytes,
            .elements = elements,
        };
    }
    const padding = (alignment - cursor.position % alignment) % alignment;
    const data_offset = try std.math.add(u64, cursor.position, padding);
    if (data_offset > file_bytes) return error.EndOfStream;
    // Tensor descriptors need not be stored in offset order. Sort a copy so
    // callers still see the original directory, while overlap validation is O(n log n).
    const ordered = try alloc.dupe(Tensor, tensors);
    std.mem.sort(Tensor, ordered, {}, struct {
        fn less(_: void, a: Tensor, b: Tensor) bool {
            return a.offset < b.offset;
        }
    }.less);
    var previous_end: u64 = 0;
    for (ordered) |tensor| {
        if (tensor.offset > file_bytes - data_offset or tensor.bytes > file_bytes - data_offset - tensor.offset)
            return error.TensorOutOfBounds;
        if (tensor.offset < previous_end) return error.OverlappingTensors;
        previous_end = tensor.offset + tensor.bytes;
    }
    return .{
        .storage = storage,
        .version = version,
        .file_bytes = file_bytes,
        .directory_bytes = cursor.position,
        .data_offset = data_offset,
        .alignment = alignment,
        .metadata = metadata,
        .tensors = tensors,
    };
}

/// Thin I/O shell: closes the file before returning because the Document owns
/// all of its directory data and contains no borrowed file-reader buffers.
pub fn open(gpa: Allocator, io: std.Io, path: []const u8, limits: Limits) !Document {
    return openDiagnosed(gpa, io, path, limits, null);
}

/// `open` with an optional `Rejection` that receives the first offending tensor.
pub fn openDiagnosed(gpa: Allocator, io: std.Io, path: []const u8, limits: Limits, rejection: ?*Rejection) !Document {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const stat = try file.stat(io);
    if (stat.kind != .file) return error.NotRegularFile;
    var buffer: [64 * 1024]u8 = undefined;
    var reader = file.reader(io, &buffer);
    return parseDiagnosed(gpa, &reader.interface, stat.size, limits, rejection);
}

/// A standard GGUF split filename: `<prefix>-NNNNN-of-MMMMM.gguf`
/// (1-based `index` in `1..total`, 5 ASCII decimal digits each).
pub const ShardName = struct {
    prefix: []const u8,
    index: u32,
    total: u32,
};

/// Parses `<prefix>-NNNNN-of-MMMMM.gguf`; null when `path` does not match.
pub fn parseShardName(path: []const u8) ?ShardName {
    if (!std.mem.endsWith(u8, path, ".gguf")) return null;
    const stem = path[0 .. path.len - ".gguf".len];
    if (stem.len < 15) return null;
    const suffix = stem[stem.len - 15 ..];
    if (suffix[0] != '-' or !std.mem.eql(u8, suffix[6..10], "-of-")) return null;
    for (suffix[1..6]) |b| if (!std.ascii.isDigit(b)) return null;
    for (suffix[10..15]) |b| if (!std.ascii.isDigit(b)) return null;
    const index = std.fmt.parseInt(u32, suffix[1..6], 10) catch return null;
    const total = std.fmt.parseInt(u32, suffix[10..15], 10) catch return null;
    if (total == 0 or index == 0 or index > total) return null;
    return .{ .prefix = stem[0 .. stem.len - 15], .index = index, .total = total };
}

/// Formats sibling shard `index` (1-based) into `buf`.
pub fn shardPathBuf(buf: []u8, name: ShardName, index: u32) error{NoSpaceLeft}![]const u8 {
    return std.fmt.bufPrint(buf, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ name.prefix, index, name.total });
}

/// Formats sibling shard `index` (1-based). Caller owns the returned slice.
pub fn shardPath(gpa: Allocator, name: ShardName, index: u32) Allocator.Error![]u8 {
    return std.fmt.allocPrint(gpa, "{s}-{d:0>5}-of-{d:0>5}.gguf", .{ name.prefix, index, name.total });
}

/// Names the missing shard file when `Set.openDiagnosed` or
/// `weights.Mapped.openDiagnosed` returns `error.ShardMissing`.
pub const Missing = struct {
    buffer: [512]u8 = undefined,
    len: usize = 0,

    pub fn path(self: *const Missing) ?[]const u8 {
        return if (self.len == 0) null else self.buffer[0..self.len];
    }

    pub fn note(self: *Missing, file_path: []const u8) void {
        self.len = @min(file_path.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], file_path[0..self.len]);
    }
};

/// Reads an optional non-negative integer split key (`split.no`, `split.count`,
/// `split.tensors.count`); a wrong type or negative value is `error.ShardMismatch`.
pub fn splitField(doc: Document, key: []const u8) error{ShardMismatch}!?u64 {
    const value = doc.get(key) orelse return null;
    return switch (value) {
        .unsigned => |n| n,
        .signed => |n| if (n >= 0) @intCast(n) else error.ShardMismatch, // checked: `n >= 0`, the same line
        else => error.ShardMismatch,
    };
}

/// Returns the first missing sibling shard path for shard-1 `path` on disk, or
/// null when `path` is not a split name or every sibling exists. Caller owns it.
pub fn firstMissingShard(gpa: Allocator, io: std.Io, path: []const u8, limits: Limits) !?[]u8 {
    const sn = parseShardName(path) orelse return null;
    if (sn.index != 1 or sn.total <= 1 or sn.total > limits.shard_count) return null;
    for (2..@as(usize, sn.total) + 1) |k| {
        const sibling = try shardPath(gpa, sn, @intCast(k)); // checked: `k <= sn.total <= limits.shard_count`
        std.Io.Dir.cwd().access(io, sibling, .{}) catch |err| switch (err) {
            error.FileNotFound => return sibling,
            else => {
                gpa.free(sibling);
                return err;
            },
        };
        gpa.free(sibling);
    }
    return null;
}

/// Per-shard directory metrics inside a `Set`.
pub const ShardInfo = struct {
    path: []const u8 = "",
    file_bytes: u64,
    directory_bytes: u64,
    data_offset: u64,
    alignment: u32,
    tensor_count: usize,
};

/// A validated GGUF shard set (one or more shards). Owns every parsed shard
/// document and exposes a merged `document` view: shard 0 holds the
/// architecture and metadata, and `document.tensors` merges all shards in
/// order with each tensor's `shard` index set. A single file is a set of one.
/// Release with `deinit()`; never call `document.deinit()` directly.
pub const Set = struct {
    storage: std.heap.ArenaAllocator,
    docs: []Document,
    shards: []const ShardInfo,
    document: Document,

    pub fn deinit(self: *Set) void {
        for (self.docs) |*doc| doc.deinit();
        self.storage.deinit();
        self.* = undefined;
    }

    /// Validates `docs` together as one shard set. On success, `Set` takes
    /// ownership of every `Document` in `docs` (the caller still owns the
    /// `docs` slice itself); on error, `docs` is left untouched for the caller
    /// to clean up.
    pub fn init(gpa: Allocator, docs: []const Document, limits: Limits) Error!Set {
        return initWithPaths(gpa, docs, null, limits);
    }

    /// `init` that also records each shard's path in `shards[i].path`.
    pub fn initWithPaths(gpa: Allocator, docs: []const Document, paths: ?[]const []const u8, limits: Limits) Error!Set {
        if (docs.len == 0) return error.ShardMismatch;
        if (docs.len > limits.shard_count) return error.LimitExceeded;
        if (paths) |p| if (p.len != docs.len) return error.ShardMismatch;

        // Validate split metadata and architecture across every shard before
        // taking ownership of the documents.
        const count0 = try splitField(docs[0], "split.count");
        const no0 = try splitField(docs[0], "split.no");
        const tensors0 = try splitField(docs[0], "split.tensors.count");
        const arch0 = docs[0].string("general.architecture");

        if (docs.len == 1) {
            if (no0) |no| if (no > 0) return error.NotFirstShard;
            if (count0) |c| if (c != 1) return error.ShardMismatch;
            if (tensors0) |tc| if (tc != docs[0].tensors.len) return error.ShardMismatch;
        } else {
            const expected_total = tensors0 orelse return error.ShardMismatch;
            for (docs, 0..) |doc, i| {
                const sc = (try splitField(doc, "split.count")) orelse return error.ShardMismatch;
                if (sc != docs.len) return error.ShardMismatch;
                const sn = (try splitField(doc, "split.no")) orelse return error.ShardMismatch;
                if (sn != i) return error.ShardMismatch;
                if (i > 0) {
                    if (try splitField(doc, "split.tensors.count")) |tc| {
                        if (tc != expected_total) return error.ShardMismatch;
                    }
                    if (doc.get("general.architecture")) |arch_val| {
                        const shard_arch = switch (arch_val) {
                            .string => |s| s,
                            else => return error.ShardMismatch,
                        };
                        if (arch0 == null or !std.mem.eql(u8, shard_arch, arch0.?)) return error.ShardMismatch; // checked: `arch0 != null`, the same line
                    }
                }
            }
        }

        var total_tensors: usize = 0;
        var total_file_bytes: u64 = 0;
        for (docs) |doc| {
            total_tensors = try std.math.add(usize, total_tensors, doc.tensors.len);
            total_file_bytes = try std.math.add(u64, total_file_bytes, doc.file_bytes);
        }
        if (docs.len > 1) {
            if (total_tensors != tensors0.?) return error.ShardMismatch; // checked: `tensors0` is unwrapped non-null above for `docs.len > 1`
        }

        var storage = std.heap.ArenaAllocator.init(gpa);
        errdefer storage.deinit();
        const alloc = storage.allocator();

        const shards = try alloc.alloc(ShardInfo, docs.len);
        for (docs, shards, 0..) |doc, *info, i| {
            info.* = .{
                .path = if (paths) |p| try alloc.dupe(u8, p[i]) else "",
                .file_bytes = doc.file_bytes,
                .directory_bytes = doc.directory_bytes,
                .data_offset = doc.data_offset,
                .alignment = doc.alignment,
                .tensor_count = doc.tensors.len,
            };
        }

        const merged_tensors: []const Tensor = if (docs.len == 1)
            docs[0].tensors
        else blk: {
            const list = try alloc.alloc(Tensor, total_tensors);
            var seen = std.StringHashMap(void).init(alloc);
            var at: usize = 0;
            for (docs, 0..) |doc, i| {
                const shard_index: u32 = @intCast(i); // checked: `docs.len <= limits.shard_count`
                for (doc.tensors) |t| {
                    if ((try seen.getOrPut(t.name)).found_existing) return error.DuplicateTensor;
                    var copy = t;
                    copy.shard = shard_index;
                    list[at] = copy;
                    at += 1;
                }
            }
            break :blk list;
        };

        const owned_docs = try alloc.dupe(Document, docs);
        const merged: Document = .{
            .storage = std.heap.ArenaAllocator.init(gpa),
            .version = owned_docs[0].version,
            .file_bytes = total_file_bytes,
            .directory_bytes = owned_docs[0].directory_bytes,
            .data_offset = owned_docs[0].data_offset,
            .alignment = owned_docs[0].alignment,
            .metadata = owned_docs[0].metadata,
            .tensors = merged_tensors,
        };
        return .{
            .storage = storage,
            .docs = owned_docs,
            .shards = shards,
            .document = merged,
        };
    }

    /// Opens a single GGUF or a complete shard set from shard 1's path.
    /// Rejects non-first shards with `error.NotFirstShard` and missing
    /// siblings with `error.ShardMissing`.
    pub fn open(gpa: Allocator, io: std.Io, path: []const u8, limits: Limits) !Set {
        return Set.openDiagnosed(gpa, io, path, limits, null, null);
    }

    /// `open` with optional per-tensor `Rejection` and `Missing` sibling path.
    pub fn openDiagnosed(gpa: Allocator, io: std.Io, path: []const u8, limits: Limits, rejection: ?*Rejection, missing: ?*Missing) !Set {
        const shard_name = parseShardName(path);
        if (shard_name) |sn| if (sn.index > 1) return error.NotFirstShard;

        var doc0 = try openDiagnosedDoc(gpa, io, path, limits, rejection);
        var doc0_owned = true;
        errdefer if (doc0_owned) doc0.deinit();

        const no0 = try splitField(doc0, "split.no");
        if (no0) |no| if (no > 0) return error.NotFirstShard;
        const count0 = try splitField(doc0, "split.count");
        const count: usize = if (count0) |c| blk: {
            if (c == 0) return error.ShardMismatch;
            if (c > limits.shard_count) return error.LimitExceeded;
            if (shard_name) |sn| if (sn.total != c) return error.ShardMismatch;
            break :blk @intCast(c); // checked: `c <= limits.shard_count`
        } else blk: {
            if (shard_name) |sn| if (sn.total > 1) return error.ShardMismatch;
            break :blk 1;
        };

        if (count == 1) {
            const one_doc = [_]Document{doc0};
            const one_path = [_][]const u8{path};
            const set = try initWithPaths(gpa, &one_doc, &one_path, limits);
            doc0_owned = false;
            return set;
        }

        const sn = shard_name orelse return error.ShardMissing;
        const docs = try gpa.alloc(Document, count);
        defer gpa.free(docs);
        const paths = try gpa.alloc([]const u8, count);
        defer gpa.free(paths);
        var owned_paths = try gpa.alloc([]u8, count - 1);
        var paths_built: usize = 0;
        defer {
            for (owned_paths[0..paths_built]) |p| gpa.free(p);
            gpa.free(owned_paths);
        }
        docs[0] = doc0;
        doc0_owned = false;
        paths[0] = path;
        var opened: usize = 1;
        defer for (docs[0..opened]) |*d| d.deinit();

        for (1..count) |i| {
            const sibling = try shardPath(gpa, sn, @intCast(i + 1)); // checked: `i + 1 <= count <= limits.shard_count`
            owned_paths[paths_built] = sibling;
            paths_built += 1;
            paths[i] = sibling;
            docs[i] = openDiagnosedDoc(gpa, io, sibling, limits, rejection) catch |err| switch (err) {
                error.FileNotFound => {
                    if (missing) |m| m.note(sibling);
                    return error.ShardMissing;
                },
                else => return err,
            };
            opened += 1;
        }
        const set = try initWithPaths(gpa, docs, paths, limits);
        opened = 0;
        return set;
    }
};

const openDiagnosedDoc = openDiagnosed;

// Fixtures are generated from the wire format, not from host struct layouts.
// This intentionally exercises little-endian reads and unaligned string lengths.
const FixtureOptions = struct {
    version: u32 = 3,
    alignment: u32 = 32,
    duplicate_metadata: bool = false,
    duplicate_tensor: bool = false,
    second_offset: u64 = 32,
    encoding_id: u32 = 0,
    dimension: u64 = 4,
};

fn fixtureString(writer: *std.Io.Writer, text: []const u8) !void {
    try writer.writeInt(u64, text.len, .little);
    try writer.writeAll(text);
}

fn fixture(options: FixtureOptions) !std.Io.Writer.Allocating {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, options.version, .little);
    try w.writeInt(u64, 2, .little);
    try w.writeInt(u64, 3, .little);
    try fixtureString(w, "general.architecture");
    try w.writeInt(u32, 8, .little);
    try fixtureString(w, "fixture");
    try fixtureString(w, if (options.duplicate_metadata) "general.architecture" else "general.alignment");
    try w.writeInt(u32, 4, .little);
    try w.writeInt(u32, options.alignment, .little);
    try fixtureString(w, "tokenizer.ggml.tokens");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 8, .little);
    try w.writeInt(u64, 2, .little);
    try fixtureString(w, "a");
    try fixtureString(w, "unicode: λ");
    for (0..2) |i| {
        try fixtureString(w, if (i == 0 or options.duplicate_tensor) "first" else "second");
        try w.writeInt(u32, 1, .little);
        try w.writeInt(u64, options.dimension, .little);
        try w.writeInt(u32, options.encoding_id, .little);
        try w.writeInt(u64, if (i == 0) 0 else options.second_offset, .little);
    }
    try w.splatByteAll(0, (32 - out.written().len % 32) % 32);
    try w.splatByteAll(0, 64);
    return out;
}

test "a rejected tensor is named for the caller that asks" {
    var bytes = try fixture(.{ .encoding_id = 999 });
    defer bytes.deinit();
    var reader: std.Io.Reader = .fixed(bytes.written());
    var rejection: Rejection = .{};
    try std.testing.expectError(error.UnsupportedTensorType, parseDiagnosed(std.testing.allocator, &reader, bytes.written().len, .{}, &rejection));
    try std.testing.expectEqualStrings("first", rejection.tensor().?);
    try std.testing.expectEqual(@as(u32, 999), rejection.encoding_id.?);
    // A row that does not hold whole blocks is the same kind of rejection.
    var odd = try fixture(.{ .encoding_id = 12, .dimension = 100 });
    defer odd.deinit();
    reader = .fixed(odd.written());
    rejection = .{};
    try std.testing.expectError(error.InvalidShape, parseDiagnosed(std.testing.allocator, &reader, odd.written().len, .{}, &rejection));
    try std.testing.expectEqualStrings("first", rejection.tensor().?);
    try std.testing.expectEqual(@as(u32, 12), rejection.encoding_id.?);
    // A zero dimension is named with its encoding.
    var empty = try fixture(.{ .encoding_id = 0, .dimension = 0 });
    defer empty.deinit();
    reader = .fixed(empty.written());
    rejection = .{};
    try std.testing.expectError(error.InvalidShape, parseDiagnosed(std.testing.allocator, &reader, empty.written().len, .{}, &rejection));
    try std.testing.expectEqualStrings("first", rejection.tensor().?);
    try std.testing.expectEqual(@as(u32, 0), rejection.encoding_id.?);
    // Without a rejection the behavior is `parse`'s.
    reader = .fixed(bytes.written());
    try std.testing.expectError(error.UnsupportedTensorType, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
    var untouched: Rejection = .{};
    try std.testing.expect(untouched.tensor() == null);
}

fn parseFixture(alloc: Allocator, bytes: []const u8) !void {
    var reader: std.Io.Reader = .fixed(bytes);
    var document = try parse(alloc, &reader, bytes.len, .{});
    defer document.deinit();
    try std.testing.expectEqualStrings("fixture", document.string("general.architecture").?);
    try std.testing.expectEqual(@as(usize, 2), document.tensors.len);
}

test "read metadata and tensor ranges without consuming weights" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    var reader: std.Io.Reader = .fixed(bytes.written());
    var doc = try parse(std.testing.allocator, &reader, bytes.written().len, .{});
    defer doc.deinit();
    try std.testing.expectEqualStrings("fixture", doc.string("general.architecture").?);
    try std.testing.expectEqual(@as(u64, 16), doc.tensors[0].bytes);
    try std.testing.expectEqual(@as(u64, 2), doc.get("tokenizer.ggml.tokens").?.array.count);
    try std.testing.expectEqual(doc.directory_bytes, reader.seek);
    try std.testing.expect(doc.directory_bytes < doc.data_offset);
}

test "lazy array access bounds offsets, counts, strings, and element types" {
    const bytes = "\x01\x00\x00\x00\x00\x00\x00\x00a";
    const descriptor: Array = .{ .element_type = .string, .count = 1, .file_offset = 0 };
    var reader = try ArrayReader.init(descriptor, bytes, .{});
    try std.testing.expectEqualStrings("a", (try reader.nextString()).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try reader.nextString());
    try std.testing.expectError(error.InvalidMetadataType, reader.nextInt32());
    for (0..bytes.len) |len| {
        if (ArrayReader.init(descriptor, bytes[0..len], .{})) |value| {
            var truncated = value;
            try std.testing.expectError(error.EndOfStream, truncated.nextString());
        } else |err| try std.testing.expectEqual(error.EndOfStream, err);
    }
    var limited = try ArrayReader.init(descriptor, bytes, .{ .string_bytes = 0 });
    try std.testing.expectError(error.LimitExceeded, limited.nextString());
    try std.testing.expectError(error.LimitExceeded, ArrayReader.init(descriptor, bytes, .{ .array_items = 0 }));
    try std.testing.expectError(error.LimitExceeded, ArrayReader.init(descriptor, bytes, .{ .directory_bytes = 8 }));
    try std.testing.expectError(error.EndOfStream, ArrayReader.init(.{ .element_type = .string, .count = 0, .file_offset = std.math.maxInt(u64) }, bytes, .{}));
    var signed = try ArrayReader.init(.{ .element_type = .int32, .count = 1, .file_offset = 0 }, "\xff\xff\xff\xff", .{});
    try std.testing.expectEqual(@as(?i32, -1), try signed.nextInt32());
    try std.testing.expectEqual(@as(?i32, null), try signed.nextInt32());
    try std.testing.expectError(error.InvalidMetadataType, signed.nextString());
    try std.testing.expectError(error.InvalidMetadataType, signed.nextUint64());
    try std.testing.expectError(error.InvalidMetadataType, signed.nextInt64());

    var u64_buf: [16]u8 = undefined;
    std.mem.writeInt(u64, u64_buf[0..8], 0, .little);
    std.mem.writeInt(u64, u64_buf[8..16], 11_433_692, .little);
    var u64s = try ArrayReader.init(.{ .element_type = .uint64, .count = 2, .file_offset = 0 }, &u64_buf, .{});
    try std.testing.expectEqual(@as(?u64, 0), try u64s.nextUint64());
    try std.testing.expectEqual(@as(?u64, 11_433_692), try u64s.nextUint64());
    try std.testing.expectEqual(@as(?u64, null), try u64s.nextUint64());
    try std.testing.expectError(error.EndOfStream, ArrayReader.init(.{ .element_type = .uint64, .count = 2, .file_offset = 0 }, u64_buf[0..15], .{}));

    var i64_buf: [16]u8 = undefined;
    std.mem.writeInt(i64, i64_buf[0..8], -42, .little);
    std.mem.writeInt(i64, i64_buf[8..16], 1024, .little);
    var i64s = try ArrayReader.init(.{ .element_type = .int64, .count = 2, .file_offset = 0 }, &i64_buf, .{});
    try std.testing.expectEqual(@as(?i64, -42), try i64s.nextInt64());
    try std.testing.expectEqual(@as(?i64, 1024), try i64s.nextInt64());
    try std.testing.expectEqual(@as(?i64, null), try i64s.nextInt64());
    try std.testing.expectError(error.EndOfStream, ArrayReader.init(.{ .element_type = .int64, .count = 2, .file_offset = 0 }, i64_buf[0..15], .{}));
}

test "lazy uint8 byte slice borrows directory payload with bounds checks" {
    const dir = "HDRpayloadTAIL";
    const desc: Array = .{ .element_type = .uint8, .count = 7, .file_offset = 3 };
    try std.testing.expectEqualStrings("payload", try ArrayReader.byteSlice(desc, dir, .{}));
    try std.testing.expectError(error.InvalidMetadataType, ArrayReader.byteSlice(.{ .element_type = .int32, .count = 1, .file_offset = 0 }, dir, .{}));
    try std.testing.expectError(error.LimitExceeded, ArrayReader.byteSlice(desc, dir, .{ .array_items = 6 }));
    try std.testing.expectError(error.LimitExceeded, ArrayReader.byteSlice(desc, dir, .{ .directory_bytes = 10 }));
    try std.testing.expectError(error.EndOfStream, ArrayReader.byteSlice(.{ .element_type = .uint8, .count = 12, .file_offset = 3 }, dir, .{}));
    try std.testing.expectError(error.EndOfStream, ArrayReader.byteSlice(.{ .element_type = .uint8, .count = 0, .file_offset = dir.len + 1 }, dir, .{}));

    // Large lazy uint8 array parses as a descriptor without materializing values.
    const blob_len: usize = retained_array_items + 128;
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 1, .little);
    try fixtureString(w, "audiocpp.embedded_files.data");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 0, .little);
    try w.writeInt(u64, blob_len, .little);
    for (0..blob_len) |i| try w.writeByte(@truncate(i));
    try w.splatByteAll(0, (32 - out.written().len % 32) % 32);

    var reader: std.Io.Reader = .fixed(out.written());
    var doc = try parse(std.testing.allocator, &reader, out.written().len, .{});
    defer doc.deinit();
    const arr = doc.get("audiocpp.embedded_files.data").?.array;
    try std.testing.expectEqual(Type.uint8, arr.element_type);
    try std.testing.expectEqual(@as(u64, blob_len), arr.count);
    try std.testing.expect(arr.values == null);
    const slice = try ArrayReader.byteSlice(arr, out.written()[0..@intCast(doc.directory_bytes)], .{});
    try std.testing.expectEqual(blob_len, slice.len);
    try std.testing.expectEqual(@as(u8, 0), slice[0]);
    try std.testing.expectEqual(@as(u8, @truncate(blob_len - 1)), slice[blob_len - 1]);
}

test "truncated directory and tensor payloads fail cleanly" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    var full_reader: std.Io.Reader = .fixed(bytes.written());
    var doc = try parse(std.testing.allocator, &full_reader, bytes.written().len, .{});
    defer doc.deinit();
    const required_size: usize = @intCast(doc.data_offset + 48);
    for (0..required_size) |len| {
        var reader: std.Io.Reader = .fixed(bytes.written()[0..len]);
        if (parse(std.testing.allocator, &reader, len, .{})) |parsed| {
            var unexpected = parsed;
            unexpected.deinit();
            return error.UnexpectedParseSuccess;
        } else |err| {
            try std.testing.expect(err == error.EndOfStream or err == error.TensorOutOfBounds);
        }
    }
}

test "reject unsupported containers, duplicate names, invalid layouts and ranges" {
    const Case = struct { options: FixtureOptions, expected: anyerror };
    const cases = [_]Case{
        .{ .options = .{ .version = 2 }, .expected = error.UnsupportedVersion },
        .{ .options = .{ .alignment = 0 }, .expected = error.InvalidAlignment },
        .{ .options = .{ .alignment = 3 }, .expected = error.InvalidAlignment },
        .{ .options = .{ .duplicate_metadata = true }, .expected = error.DuplicateMetadata },
        .{ .options = .{ .duplicate_tensor = true }, .expected = error.DuplicateTensor },
        .{ .options = .{ .dimension = 0 }, .expected = error.InvalidShape },
        .{ .options = .{ .dimension = std.math.maxInt(u64) }, .expected = error.Overflow },
        .{ .options = .{ .encoding_id = 999 }, .expected = error.UnsupportedTensorType },
        .{ .options = .{ .encoding_id = 12 }, .expected = error.InvalidShape },
        .{ .options = .{ .second_offset = 1 }, .expected = error.InvalidAlignment },
        .{ .options = .{ .second_offset = 0 }, .expected = error.OverlappingTensors },
        .{ .options = .{ .second_offset = 1024 }, .expected = error.TensorOutOfBounds },
    };
    for (cases) |case| {
        var bytes = try fixture(case.options);
        defer bytes.deinit();
        var reader: std.Io.Reader = .fixed(bytes.written());
        try std.testing.expectError(case.expected, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
    }
}

test "hostile lengths and counts are rejected before allocating" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    const cases = [_]Limits{
        .{ .tensor_count = 1 }, .{ .metadata_count = 1 }, .{ .directory_bytes = 24 },
        .{ .string_bytes = 4 }, .{ .array_items = 1 },
    };
    for (cases) |limits| {
        var reader: std.Io.Reader = .fixed(bytes.written());
        try std.testing.expectError(error.LimitExceeded, parse(std.testing.allocator, &reader, bytes.written().len, limits));
    }
    // First metadata key length follows the 24-byte fixed header.
    std.mem.writeInt(u64, bytes.written()[24..32], std.math.maxInt(u64), .little);
    var reader: std.Io.Reader = .fixed(bytes.written());
    try std.testing.expectError(error.LimitExceeded, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
}

/// Parses `bytes` as a file of `file_bytes`: a typed error or a document,
/// which is released. A panic, an overflow, or a leak fails the caller.
fn parseAny(bytes: []const u8, file_bytes: u64) void {
    var reader: std.Io.Reader = .fixed(bytes);
    var doc = parse(std.testing.allocator, &reader, file_bytes, .{}) catch return;
    doc.deinit();
}

test "corrupted files return an error or a document, never a panic or a leak" {
    var original = try fixture(.{});
    defer original.deinit();
    const good = original.written();
    const bytes = try std.testing.allocator.dupe(u8, good);
    defer std.testing.allocator.free(bytes);
    // Every truncation, honest about its length or claiming more.
    for (0..good.len) |n| for ([_]u64{ n, good.len, std.math.maxInt(u64) }) |claimed| parseAny(good[0..n], claimed);
    // Small and extreme values at every offset: tags, lengths, counts, offsets.
    for (0..good.len) |at| {
        for ([_]u8{ 0, 1, 0x7f, 0x80, 0xff }) |v| {
            @memcpy(bytes, good);
            bytes[at] = v;
            parseAny(bytes, bytes.len);
        }
        if (at + 4 <= good.len) for ([_]u32{ std.math.maxInt(u32), 1 << 31, 13 }) |v| {
            @memcpy(bytes, good);
            std.mem.writeInt(u32, bytes[at..][0..4], v, .little);
            parseAny(bytes, bytes.len);
        };
        if (at + 8 <= good.len) for ([_]u64{ std.math.maxInt(u64), 1 << 63, 1 << 32, 100_000, 100_001 }) |v| {
            @memcpy(bytes, good);
            std.mem.writeInt(u64, bytes[at..][0..8], v, .little);
            parseAny(bytes, bytes.len);
        };
    }
    var prng: std.Random.DefaultPrng = .init(0x6767_7566);
    const random = prng.random();
    for (0..1000) |_| {
        @memcpy(bytes, good);
        for (0..random.intRangeAtMost(usize, 1, 4)) |_| bytes[random.uintLessThan(usize, bytes.len)] = random.int(u8);
        parseAny(bytes, bytes.len);
    }
}

test "arena cleanup survives every allocation failure" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    try alloc_check.checkAll(std.testing.allocator, parseFixture, .{bytes.written()});
}

test "reject bad magic and unknown metadata tags before interpreting values" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    bytes.written()[0] = 'X';
    var reader: std.Io.Reader = .fixed(bytes.written());
    try std.testing.expectError(error.InvalidMagic, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
    bytes.written()[0] = 'G';
    // Fixed header, key length, then the first key's bytes precede its type tag.
    const tag_offset = 24 + 8 + "general.architecture".len;
    std.mem.writeInt(u32, bytes.written()[tag_offset..][0..4], 99, .little);
    reader = .fixed(bytes.written());
    try std.testing.expectError(error.InvalidMetadataType, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
}

test "invalid boolean values and nested arrays are explicit errors" {
    var bytes = try fixture(.{});
    defer bytes.deinit();
    const tag_offset = 24 + 8 + "general.architecture".len;
    std.mem.writeInt(u32, bytes.written()[tag_offset..][0..4], 7, .little);
    bytes.written()[tag_offset + 4] = 2;
    var reader: std.Io.Reader = .fixed(bytes.written());
    try std.testing.expectError(error.InvalidBoolean, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
    std.mem.writeInt(u32, bytes.written()[tag_offset..][0..4], 9, .little);
    std.mem.writeInt(u32, bytes.written()[tag_offset + 4 ..][0..4], 9, .little);
    reader = .fixed(bytes.written());
    try std.testing.expectError(error.UnsupportedNestedArray, parse(std.testing.allocator, &reader, bytes.written().len, .{}));
}

test "retain small numeric arrays while leaving large arrays as descriptors" {
    var bytes: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer bytes.deinit();
    const w = &bytes.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 2, .little);
    for ([_]u64{ 4, retained_array_items + 1 }) |count| {
        try fixtureString(w, if (count == 4) "sections" else "large");
        try w.writeInt(u32, 9, .little);
        try w.writeInt(u32, 5, .little);
        try w.writeInt(u64, count, .little);
        for (0..@intCast(count)) |i| try w.writeInt(i32, @as(i32, @intCast(i)) - 1, .little);
    }
    try w.splatByteAll(0, (32 - bytes.written().len % 32) % 32);
    var reader: std.Io.Reader = .fixed(bytes.written());
    var doc = try parse(std.testing.allocator, &reader, bytes.written().len, .{});
    defer doc.deinit();
    const sections = doc.get("sections").?.array;
    try std.testing.expectEqual(@as(i64, -1), sections.values.?[0].signed);
    try std.testing.expectEqual(@as(i64, 2), sections.values.?[3].signed);
    try std.testing.expect(doc.get("large").?.array.values == null);
}

test "arrays under a retained key prefix keep every value, strings included" {
    var bytes: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer bytes.deinit();
    const w = &bytes.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 3, .little);
    try fixtureString(w, "prism.hadamard.sign_values");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 5, .little);
    try w.writeInt(u64, retained_array_items + 1, .little);
    for (0..retained_array_items + 1) |i| try w.writeInt(i32, if (i % 2 == 0) 1 else -1, .little);
    try fixtureString(w, "prism.hadamard.weight_names");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 8, .little);
    try w.writeInt(u64, 2, .little);
    try fixtureString(w, "output.weight");
    try fixtureString(w, "blk.0.ffn_up.weight");
    try fixtureString(w, "other.names");
    try w.writeInt(u32, 9, .little);
    try w.writeInt(u32, 8, .little);
    try w.writeInt(u64, 1, .little);
    try fixtureString(w, "skipped");
    try w.splatByteAll(0, (32 - bytes.written().len % 32) % 32);
    var reader: std.Io.Reader = .fixed(bytes.written());
    var doc = try parse(std.testing.allocator, &reader, bytes.written().len, .{});
    defer doc.deinit();
    const signs = doc.get("prism.hadamard.sign_values").?.array.values.?;
    try std.testing.expectEqual(@as(usize, retained_array_items + 1), signs.len);
    try std.testing.expectEqual(@as(i64, -1), signs[1].signed);
    const names = doc.get("prism.hadamard.weight_names").?.array.values.?;
    try std.testing.expectEqualStrings("blk.0.ffn_up.weight", names[1].string);
    try std.testing.expect(doc.get("other.names").?.array.values == null);
}

/// `values` as one little-endian byte string, for a hand-built seed file.
fn seedBytes(comptime values: anytype) []const u8 {
    return comptime blk: {
        var out: []const u8 = "";
        for (values) |v| out = out ++ if (@typeInfo(@TypeOf(v)) == .pointer) v else &std.mem.toBytes(std.mem.nativeToLittle(@TypeOf(v), v));
        break :blk out;
    };
}

test "fuzz gguf: any file is a document or a typed error" {
    const fuzz = @import("../fuzz.zig");
    const header = comptime seedBytes(.{ "GGUF", @as(u32, 3), @as(u64, 1), @as(u64, 1) });
    const kv = comptime seedBytes(.{ @as(u64, 17), "general.alignment", @as(u32, 4), @as(u32, 32) });
    const info = comptime seedBytes(.{ @as(u64, 1), "w", @as(u32, 1), @as(u64, 4), @as(u32, 0), @as(u64, 0) });
    const seed = comptime header ++ kv ++ info ++ &@as([6]u8, @splat(0)) ++ &@as([16]u8, @splat(0x3f));
    const Case = struct {
        fn one(_: void, smith: *fuzz.Smith) !void {
            var buf: [fuzz.max_input]u8 = undefined;
            const bytes = fuzz.bytes(smith, &buf);
            var reader: std.Io.Reader = .fixed(bytes);
            var doc = parse(std.testing.allocator, &reader, bytes.len, .{ .directory_bytes = 1 << 20, .array_items = 1 << 16 }) catch return;
            doc.deinit();
        }
    };
    try std.testing.fuzz({}, Case.one, .{ .corpus = fuzz.corpus(&.{ seed, header, "GGUF" }) });
}

const ShardFixtureOptions = struct {
    arch: ?[]const u8 = "fixture",
    extra_key: ?[]const u8 = null,
    split_no: ?u16 = null,
    split_count: ?u16 = null,
    split_tensors_count: ?i32 = null,
    tensors: []const []const u8 = &.{"t0"},
};

fn shardFixture(options: ShardFixtureOptions) !std.Io.Writer.Allocating {
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    errdefer out.deinit();
    const w = &out.writer;
    var kv_count: u64 = 0;
    if (options.arch != null) kv_count += 1;
    if (options.extra_key != null) kv_count += 1;
    if (options.split_no != null) kv_count += 1;
    if (options.split_count != null) kv_count += 1;
    if (options.split_tensors_count != null) kv_count += 1;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, options.tensors.len, .little);
    try w.writeInt(u64, kv_count, .little);
    if (options.arch) |arch| {
        try fixtureString(w, "general.architecture");
        try w.writeInt(u32, 8, .little);
        try fixtureString(w, arch);
    }
    if (options.extra_key) |k| {
        try fixtureString(w, k);
        try w.writeInt(u32, 8, .little);
        try fixtureString(w, "v");
    }
    if (options.split_no) |no| {
        try fixtureString(w, "split.no");
        try w.writeInt(u32, 2, .little); // uint16
        try w.writeInt(u16, no, .little);
    }
    if (options.split_count) |c| {
        try fixtureString(w, "split.count");
        try w.writeInt(u32, 2, .little); // uint16
        try w.writeInt(u16, c, .little);
    }
    if (options.split_tensors_count) |tc| {
        try fixtureString(w, "split.tensors.count");
        try w.writeInt(u32, 5, .little); // int32
        try w.writeInt(i32, tc, .little);
    }
    for (options.tensors, 0..) |name, i| {
        try fixtureString(w, name);
        try w.writeInt(u32, 1, .little);
        try w.writeInt(u64, 4, .little);
        try w.writeInt(u32, 0, .little);
        try w.writeInt(u64, @as(u64, @intCast(i)) * 32, .little);
    }
    try w.splatByteAll(0, (32 - out.written().len % 32) % 32);
    try w.splatByteAll(0, @max(options.tensors.len, 1) * 32);
    return out;
}

fn parseShardFixture(alloc: Allocator, options: ShardFixtureOptions) !Document {
    var raw = try shardFixture(options);
    defer raw.deinit();
    var reader: std.Io.Reader = .fixed(raw.written());
    return parse(alloc, &reader, raw.written().len, .{});
}

test "parseShardName matches standard split filenames and derives siblings" {
    const a = std.testing.allocator;
    const s = parseShardName("/tmp/dir/Qwen4-UD-Q4_K_XL-00001-of-00002.gguf").?;
    try std.testing.expectEqualStrings("/tmp/dir/Qwen4-UD-Q4_K_XL", s.prefix);
    try std.testing.expectEqual(@as(u32, 1), s.index);
    try std.testing.expectEqual(@as(u32, 2), s.total);
    const second = try shardPath(a, s, 2);
    defer a.free(second);
    try std.testing.expectEqualStrings("/tmp/dir/Qwen4-UD-Q4_K_XL-00002-of-00002.gguf", second);
    try std.testing.expect(parseShardName("model.gguf") == null);
    try std.testing.expect(parseShardName("model-00000-of-00002.gguf") == null);
    try std.testing.expect(parseShardName("model-00003-of-00002.gguf") == null);
    try std.testing.expect(parseShardName("model-00001-of-00002.safetensors") == null);
}

test "Set merges validated shards and rejects every split mismatch" {
    const a = std.testing.allocator;
    // Valid two-shard set; shard 1 repeats metadata keys which are ignored.
    {
        var docs = [_]Document{
            try parseShardFixture(a, .{ .arch = "fixture", .extra_key = "k0", .split_no = 0, .split_count = 2, .split_tensors_count = 3, .tensors = &.{ "a", "b" } }),
            try parseShardFixture(a, .{ .arch = "fixture", .extra_key = "k1", .split_no = 1, .split_count = 2, .split_tensors_count = 3, .tensors = &.{"c"} }),
        };
        var set = try Set.init(a, &docs, .{});
        defer set.deinit();
        try std.testing.expectEqual(@as(usize, 2), set.shards.len);
        try std.testing.expectEqual(@as(usize, 3), set.document.tensors.len);
        try std.testing.expectEqual(@as(u32, 0), set.document.tensors[0].shard);
        try std.testing.expectEqual(@as(u32, 0), set.document.tensors[1].shard);
        try std.testing.expectEqual(@as(u32, 1), set.document.tensors[2].shard);
        try std.testing.expectEqualStrings("c", set.document.tensors[2].name);
        try std.testing.expect(set.document.get("k0") != null);
        try std.testing.expect(set.document.get("k1") == null);
    }
    // Single unsplit file is a set of one.
    {
        var docs = [_]Document{try parseShardFixture(a, .{ .tensors = &.{"only"} })};
        var set = try Set.init(a, &docs, .{});
        defer set.deinit();
        try std.testing.expectEqual(@as(usize, 1), set.shards.len);
        try std.testing.expectEqual(@as(u32, 0), set.document.tensors[0].shard);
    }
    // Typed rejections on Set.init: count mismatch, split.no gap, duplicate
    // tensor across shards, split.tensors.count mismatch, architecture mismatch.
    const Case = struct {
        d0: ShardFixtureOptions,
        d1: ShardFixtureOptions,
        expected: anyerror,
    };
    const cases = [_]Case{
        .{
            .d0 = .{ .split_no = 0, .split_count = 3, .split_tensors_count = 2, .tensors = &.{"a"} },
            .d1 = .{ .split_no = 1, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"b"} },
            .expected = error.ShardMismatch,
        },
        .{
            .d0 = .{ .split_no = 0, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"a"} },
            .d1 = .{ .split_no = 2, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"b"} },
            .expected = error.ShardMismatch,
        },
        .{
            .d0 = .{ .split_no = 0, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"dup"} },
            .d1 = .{ .split_no = 1, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"dup"} },
            .expected = error.DuplicateTensor,
        },
        .{
            .d0 = .{ .split_no = 0, .split_count = 2, .split_tensors_count = 5, .tensors = &.{"a"} },
            .d1 = .{ .split_no = 1, .split_count = 2, .split_tensors_count = 5, .tensors = &.{"b"} },
            .expected = error.ShardMismatch,
        },
        .{
            .d0 = .{ .arch = "qwen4exp", .split_no = 0, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"a"} },
            .d1 = .{ .arch = "other", .split_no = 1, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"b"} },
            .expected = error.ShardMismatch,
        },
    };
    for (cases) |case| {
        var docs = [_]Document{
            try parseShardFixture(a, case.d0),
            try parseShardFixture(a, case.d1),
        };
        defer for (&docs) |*d| d.deinit();
        try std.testing.expectError(case.expected, Set.init(a, &docs, .{}));
    }
}

test "Set.open opens a shard set, rejects missing or non-first shards, and survives allocation failures" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    var raw0 = try shardFixture(.{ .arch = "fixture", .split_no = 0, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"a"} });
    defer raw0.deinit();
    var raw1 = try shardFixture(.{ .arch = "fixture", .split_no = 1, .split_count = 2, .split_tensors_count = 2, .tensors = &.{"b"} });
    defer raw1.deinit();

    const p0 = try std.fs.path.join(a, &.{ dir, "m-00001-of-00002.gguf" });
    defer a.free(p0);
    const p1 = try std.fs.path.join(a, &.{ dir, "m-00002-of-00002.gguf" });
    defer a.free(p1);
    try tmp.dir.writeFile(io, .{ .sub_path = "m-00001-of-00002.gguf", .data = raw0.written() });

    // Missing shard 2 names the missing sibling.
    var missing: Missing = .{};
    try std.testing.expectError(error.ShardMissing, Set.openDiagnosed(a, io, p0, .{}, null, &missing));
    try std.testing.expectEqualStrings(p1, missing.path().?);

    // Non-first shard opened by filename or by header is refused.
    try tmp.dir.writeFile(io, .{ .sub_path = "m-00002-of-00002.gguf", .data = raw1.written() });
    try std.testing.expectError(error.NotFirstShard, Set.open(a, io, p1, .{}));
    const renamed = try std.fs.path.join(a, &.{ dir, "renamed_shard2.gguf" });
    defer a.free(renamed);
    try tmp.dir.writeFile(io, .{ .sub_path = "renamed_shard2.gguf", .data = raw1.written() });
    try std.testing.expectError(error.NotFirstShard, Set.open(a, io, renamed, .{}));

    // Complete set opens cleanly and survives every allocation failure.
    try alloc_check.checkAll(a, struct {
        fn check(alloc: Allocator, path: []const u8) !void {
            var set = try Set.open(alloc, std.testing.io, path, .{});
            defer set.deinit();
            try std.testing.expectEqual(@as(usize, 2), set.shards.len);
            try std.testing.expectEqual(@as(usize, 2), set.document.tensors.len);
            try std.testing.expectEqual(@as(u32, 1), set.document.tensors[1].shard);
        }
    }.check, .{p0});
}
