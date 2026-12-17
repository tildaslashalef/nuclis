//! What binding a speech model's GGUF in transcribe.cpp's layout shares
//! (families/cohere_transcribe/bind.zig, families/nemotron_asr/bind.zig):
//! metadata facts checked against the one configuration nuclis runs, typed
//! metadata reads, and tensors taken by name, shape and encoding. A tensor
//! taken borrows the `Document`.
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const registry = @import("../kinds/chat.zig");
const Tensor = gguf.Tensor;

pub const Error = registry.BindError;

/// Matrix encodings the binding accepts: F32, F16, Q8_0, BF16.
pub fn matrixEncoding(id: u32) bool {
    return switch (id) {
        0, 1, 8, 30 => true,
        else => false,
    };
}

/// A metadata fact the forward pass depends on, and the value nuclis runs.
pub const Fact = struct {
    key: []const u8,
    want: Want,

    pub const Want = union(enum) {
        uint: u64,
        /// Compared within `tolerance` relative to `value` (absolute when `value` is
        /// zero): an F32 key holds the value rounded.
        float: struct { value: f64, tolerance: f64 = 1e-6 },
        boolean: bool,
        string: []const u8,
        ints: []const i64,
    };
};

pub fn check(doc: *const gguf.Document, fact: Fact) Error!void {
    switch (fact.want) {
        .uint => |want| if (try uint(doc, fact.key) != want) return error.UnsupportedConfiguration,
        .float => |want| {
            const got = try float(doc, fact.key);
            // Relative to the value; a zero is compared within the tolerance itself.
            const bound = if (want.value == 0) want.tolerance else want.tolerance * @abs(want.value);
            if (!(@abs(got - want.value) <= bound)) return error.UnsupportedConfiguration;
        },
        .boolean => |want| switch (doc.get(fact.key) orelse return error.MissingMetadata) {
            .boolean => |b| if (b != want) return error.UnsupportedConfiguration,
            else => return error.InvalidMetadata,
        },
        .string => |want| switch (doc.get(fact.key) orelse return error.MissingMetadata) {
            .string => |s| if (!std.mem.eql(u8, s, want)) return error.UnsupportedConfiguration,
            else => return error.InvalidMetadata,
        },
        .ints => |want| {
            const value = doc.get(fact.key) orelse return error.MissingMetadata;
            const array = switch (value) {
                .array => |a| a,
                else => return error.InvalidMetadata,
            };
            const values = array.values orelse return error.InvalidMetadata;
            if (values.len != want.len or array.count != want.len) return error.UnsupportedConfiguration;
            for (values, want) |v, w| switch (v) {
                .signed => |n| if (n != w) return error.UnsupportedConfiguration,
                .unsigned => |n| if (w < 0 or n != @as(u64, @intCast(w))) return error.UnsupportedConfiguration,
                else => return error.InvalidMetadata,
            };
        },
    }
}

pub fn uint(doc: *const gguf.Document, key: []const u8) Error!u64 {
    return switch (doc.get(key) orelse return error.MissingMetadata) {
        .unsigned => |n| n,
        .signed => |n| std.math.cast(u64, n) orelse error.InvalidMetadata,
        else => error.InvalidMetadata,
    };
}

pub fn float(doc: *const gguf.Document, key: []const u8) Error!f64 {
    return switch (doc.get(key) orelse return error.MissingMetadata) {
        .float => |f| f,
        .unsigned => |n| @floatFromInt(n),
        .signed => |n| @floatFromInt(n),
        else => error.InvalidMetadata,
    };
}

pub fn requireArray(doc: *const gguf.Document, key: []const u8, element: gguf.Type) Error!gguf.Array {
    const array = switch (doc.get(key) orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    if (array.element_type != element) return error.InvalidMetadata;
    return array;
}

/// The strings of `key`, exactly `out.len` of them, borrowed from the
/// directory image.
pub fn readStrings(doc: *const gguf.Document, directory: []const u8, limits: gguf.Limits, key: []const u8, out: [][]const u8) (Error || gguf.Error)!void {
    const array = try requireArray(doc, key, .string);
    if (array.count != out.len) return error.UnsupportedConfiguration;
    var reader = try gguf.ArrayReader.init(array, directory, limits);
    for (out) |*s| s.* = (try reader.nextString()) orelse return error.InvalidMetadata;
}

/// The metadata key or tensor that a refused file was refused for, copied so
/// that it outlives the file.
pub const Refusal = struct {
    buffer: [128]u8 = undefined,
    len: usize = 0,

    /// Null when no one key or tensor was at fault.
    pub fn name(self: *const Refusal) ?[]const u8 {
        return if (self.len == 0) null else self.buffer[0..self.len];
    }

    pub fn set(self: *Refusal, value: []const u8) void {
        self.len = @min(value.len, self.buffer.len);
        @memcpy(self.buffer[0..self.len], value[0..self.len]);
    }
};

/// Looks tensors up by name, counting what it takes; `{d}` in a name is `layer`.
pub const Taker = struct {
    lookup: std.StringHashMapUnmanaged(*const Tensor) = .empty,
    /// The tensor asked for last, which an error is about.
    last: []const u8 = "",
    layer: usize = 0,
    count: u32 = 0,
    bytes: u64 = 0,
    name_buf: [96]u8 = undefined,

    /// Every tensor of `doc` by name; borrows it.
    pub fn init(gpa: std.mem.Allocator, doc: *const gguf.Document) Error!Taker {
        var self: Taker = .{};
        errdefer self.deinit(gpa);
        try self.lookup.ensureTotalCapacity(gpa, std.math.cast(u32, doc.tensors.len) orelse return error.Overflow);
        for (doc.tensors) |*t| {
            const slot = self.lookup.getOrPutAssumeCapacity(t.name);
            if (slot.found_existing) return error.DuplicateTensor;
            slot.value_ptr.* = t;
        }
        return self;
    }

    pub fn deinit(self: *Taker, gpa: std.mem.Allocator) void {
        self.lookup.deinit(gpa);
    }

    pub fn find(self: *Taker, comptime pattern: []const u8, shape: []const u64) Error!*const Tensor {
        // `{d}` becomes at most two digits: every layer index is below 100.
        comptime std.debug.assert(pattern.len + 2 <= @typeInfo(@FieldType(Taker, "name_buf")).array.len);
        const name = if (comptime std.mem.indexOf(u8, pattern, "{d}") != null)
            std.fmt.bufPrint(&self.name_buf, pattern, .{self.layer}) catch unreachable
        else
            pattern;
        self.last = name;
        const t = self.lookup.get(name) orelse return error.MissingTensor;
        if (!std.mem.eql(u64, t.dimensions, shape)) return error.InvalidTensorShape;
        self.count += 1;
        self.bytes += t.bytes;
        return t;
    }

    pub fn fp32(self: *Taker, comptime pattern: []const u8, shape: []const u64) Error!*const Tensor {
        const t = try self.find(pattern, shape);
        if (t.encoding_id != 0) return error.UnsupportedTensorEncoding;
        return t;
    }

    /// `matrix` stored as a kernel-1 convolution, `[1, in, out]`.
    pub fn pointwise(self: *Taker, comptime pattern: []const u8, in: u64, out: u64) Error!*const Tensor {
        const t = try self.find(pattern, &.{ 1, in, out });
        if (!matrixEncoding(t.encoding_id)) return error.UnsupportedTensorEncoding;
        return t;
    }

    /// A matrix of `out` rows of `in` columns (GGUF order `[in, out]`).
    pub fn matrix(self: *Taker, comptime pattern: []const u8, in: u64, out: u64) Error!*const Tensor {
        const t = try self.find(pattern, &.{ in, out });
        if (!matrixEncoding(t.encoding_id)) return error.UnsupportedTensorEncoding;
        return t;
    }
};
