//! LoRA adapters over a mapped base model. An adapter is a GGUF with
//! `general.type = adapter` and `adapter.type = lora` whose tensors pair up
//! as `<base>.lora_a` and `<base>.lora_b` (F32, F16, or BF16), with an
//! optional scalar `<base>.alpha`. `Set` decodes every pair to host F32 and
//! indexes it by the base tensor's mapped address, so a set is valid only
//! with the base mapping it was loaded against (`weights.Mapped.setLora`).
//! A pair adds `scale · alpha / rank · B·A` to its base matrix; a tied
//! embedding's delta is `A·Bᵀ` over `[vocab][hidden]`. Adapters on the same
//! base tensor stack in the order given. The base weights are never
//! rewritten: the CPU references add the deltas (`cpu.applyLora`,
//! `weights.View.row`).
const std = @import("std");
const gguf = @import("../formats/gguf.zig");
const quant = @import("../quant/decode.zig");
const weights = @import("weights.zig");
const alloc_check = @import("../../alloc_check.zig");
const Allocator = std.mem.Allocator;

pub const max_lora_rank: u32 = 256;
pub const max_adapters: usize = 8;
/// Decoded F32 bytes a set may hold, over all its adapters.
pub const max_lora_bytes: usize = 2 * 1024 * 1024 * 1024;

/// A file larger than the decoded budget plus a whole directory cannot fit it.
const max_file_bytes: u64 = @as(u64, max_lora_bytes) + @as(gguf.Limits, .{}).directory_bytes;

/// An adapter file and the user's factor on it (zero and negative are valid).
pub const Spec = struct { path: []const u8, scale: f32 = 1.0 };
/// An adapter already in memory; `bytes` is the whole GGUF file.
pub const MemoryAdapter = struct { bytes: []const u8, scale: f32 = 1.0 };

pub const Kind = enum { matrix, expert_matrix, embedding };

/// One adapter pair on one base tensor; `a` and `b` are owned by the `Set`.
/// Row-major: `.matrix` A `[rank][in]`, B `[out][rank]`; `.expert_matrix`
/// the same per expert, expert outermost; `.embedding` (base
/// `[vocab][hidden]`, `in_dim` hidden, `out_dim` vocab) A `[vocab][rank]`,
/// B `[hidden][rank]`.
pub const Entry = struct {
    kind: Kind,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
    experts: u32,
    /// The user's scale times alpha over rank.
    scale: f32,
    a: []const f32,
    b: []const f32,

    /// Whether this entry applies to an `input_len → output_len` product of
    /// expert `expert`: its rank in bounds and its factors the lengths its
    /// shape implies. Callers check this before writing any output.
    pub fn fits(self: Entry, expert: u32, input_len: usize, output_len: usize) bool {
        if (self.rank == 0 or self.rank > max_lora_rank) return false;
        if (self.in_dim != input_len or self.out_dim != output_len) return false;
        const rank: usize = self.rank;
        const in: usize = self.in_dim;
        const out: usize = self.out_dim;
        // A is `[out][rank]` for an embedding and `[rank][in]` otherwise.
        const a_rows: usize = if (self.kind == .embedding) out else in;
        const b_rows: usize = if (self.kind == .embedding) in else out;
        const per_a = product(rank, a_rows) orelse return false;
        const per_b = product(b_rows, rank) orelse return false;
        if (self.kind != .expert_matrix) return self.a.len == per_a and self.b.len == per_b;
        if (expert >= self.experts) return false;
        const a_len = product(self.experts, per_a) orelse return false;
        const b_len = product(self.experts, per_b) orelse return false;
        return self.a.len == a_len and self.b.len == b_len;
    }
};

fn product(x: usize, y: usize) ?usize {
    return std.math.mul(usize, x, y) catch null;
}

/// The entries on one resolved matrix, and the expert it is.
pub const Ref = struct { entries: []const Entry, expert: u32 = 0 };

/// What an adapter's directory says, without its weights. `architecture`
/// borrows the document.
pub const HeaderSummary = struct {
    architecture: []const u8,
    sites: usize,
    min_rank: u32,
    max_rank: u32,
    alpha: ?f32,
};

pub const Error = error{
    NotAnAdapter,
    UnsupportedAdapterType,
    InvalidMetadata,
    AdapterArchitectureMismatch,
    InvalidLoraTensor,
    MissingLoraPair,
    UnsupportedTensorEncoding,
    InvalidLoraShape,
    UnknownLoraTarget,
    UnsupportedLoraTarget,
    LimitExceeded,
    NonFiniteScale,
};

/// Checks an adapter's directory: its type, its architecture (against
/// `expected_arch` when given), its global alpha, and that its tensors are
/// complete pairs of supported encodings and ranks. Reads no tensor data,
/// so a downloaded header alone suffices; `alloc` is scratch only.
pub fn inspectHeader(alloc: Allocator, doc: *const gguf.Document, expected_arch: ?[]const u8) (Allocator.Error || Error)!HeaderSummary {
    const architecture = try checkHeader(doc, expected_arch);
    const alpha = try metadataAlpha(doc);
    var pairs = try pairUp(alloc, doc);
    defer pairs.deinit(alloc);
    var min_rank: u32 = max_lora_rank;
    var max_rank: u32 = 0;
    for (pairs.values()) |pair| {
        const rank = try pairRank(pair.a.?, pair.b.?); // checked: `pairUp` returns complete pairs only
        if (pair.alpha) |t| if (t.elements != 1) return error.InvalidMetadata;
        min_rank = @min(min_rank, rank);
        max_rank = @max(max_rank, rank);
    }
    return .{ .architecture = architecture, .sites = pairs.count(), .min_rank = min_rank, .max_rank = max_rank, .alpha = alpha };
}

fn checkHeader(doc: *const gguf.Document, expected_arch: ?[]const u8) Error![]const u8 {
    const general_type = doc.string("general.type") orelse return error.NotAnAdapter;
    if (!std.mem.eql(u8, general_type, "adapter")) return error.NotAnAdapter;
    const adapter_type = doc.string("adapter.type") orelse return error.UnsupportedAdapterType;
    if (!std.mem.eql(u8, adapter_type, "lora")) return error.UnsupportedAdapterType;
    const architecture = doc.string("general.architecture") orelse return error.InvalidMetadata;
    if (expected_arch) |want| if (!std.mem.eql(u8, architecture, want)) return error.AdapterArchitectureMismatch;
    return architecture;
}

/// `adapter.lora.alpha`, else `adapter.lora_alpha`: any numeric type, finite
/// and positive; null when neither is present.
fn metadataAlpha(doc: *const gguf.Document) Error!?f32 {
    const value = doc.get("adapter.lora.alpha") orelse doc.get("adapter.lora_alpha") orelse return null;
    const wide: f64 = switch (value) {
        .float => |x| x,
        .unsigned => |n| @floatFromInt(n),
        .signed => |n| @floatFromInt(n),
        else => return error.InvalidMetadata,
    };
    if (!std.math.isFinite(wide) or !(wide > 0) or wide > std.math.floatMax(f32)) return error.InvalidMetadata;
    const alpha: f32 = @floatCast(wide);
    if (!(alpha > 0)) return error.InvalidMetadata;
    return alpha;
}

const Pair = struct {
    a: ?*const gguf.Tensor = null,
    b: ?*const gguf.Tensor = null,
    alpha: ?*const gguf.Tensor = null,
};
/// Base tensor name (borrowing the document) to its pair, in directory order.
const Pairs = std.StringArrayHashMapUnmanaged(Pair);

const Role = enum { a, b, alpha };

fn splitName(name: []const u8) ?struct { base: []const u8, role: Role } {
    const suffixes = [_]struct { text: []const u8, role: Role }{
        .{ .text = ".lora_a", .role = .a },
        .{ .text = ".lora_b", .role = .b },
        .{ .text = ".alpha", .role = .alpha },
    };
    for (suffixes) |s| {
        if (name.len > s.text.len and std.mem.endsWith(u8, name, s.text))
            return .{ .base = name[0 .. name.len - s.text.len], .role = s.role };
    }
    return null;
}

/// Groups the adapter's tensors by base name; at least one pair, every pair
/// complete, every tensor one of a pair's roles in a supported encoding.
fn pairUp(alloc: Allocator, doc: *const gguf.Document) (Allocator.Error || Error)!Pairs {
    var pairs: Pairs = .empty;
    errdefer pairs.deinit(alloc);
    for (doc.tensors) |*t| {
        const parts = splitName(t.name) orelse return error.InvalidLoraTensor;
        switch (t.encoding_id) {
            0, 1, 30 => {},
            else => return error.UnsupportedTensorEncoding,
        }
        const slot = try pairs.getOrPutValue(alloc, parts.base, .{});
        const field = switch (parts.role) {
            .a => &slot.value_ptr.a,
            .b => &slot.value_ptr.b,
            .alpha => &slot.value_ptr.alpha,
        };
        if (field.* != null) return error.InvalidLoraTensor;
        field.* = t;
    }
    if (pairs.count() == 0) return error.InvalidLoraTensor;
    for (pairs.values()) |pair| {
        if (pair.a == null and pair.b == null) return error.InvalidLoraTensor;
        if (pair.a == null or pair.b == null) return error.MissingLoraPair;
    }
    return pairs;
}

/// B is `[rank, out(, experts)]` for every kind, so its dimension 0 is the rank.
fn pairRank(a: *const gguf.Tensor, b: *const gguf.Tensor) Error!u32 {
    if (a.dimensions.len != b.dimensions.len or a.dimensions.len < 2 or a.dimensions.len > 3) return error.InvalidLoraShape;
    const rank = b.dimensions[0];
    if (rank < 1 or rank > max_lora_rank) return error.InvalidLoraShape;
    return @intCast(rank); // checked: at most `max_lora_rank`, the line above
}

/// Refuses base tensors that are not projections: anything but 2-D and
/// 3-D, the per-layer embedding, convolutions, clips, biases, norms, scales.
fn checkTarget(name: []const u8, base: *const gguf.Tensor) Error!void {
    if (base.dimensions.len != 2 and base.dimensions.len != 3) return error.UnsupportedLoraTarget;
    if (std.mem.eql(u8, name, "per_layer_token_embd.weight")) return error.UnsupportedLoraTarget;
    const refused = [_][]const u8{
        "_conv.weight",      "ssm_conv1d.weight",     "_clip.weight", "_rel_bias.weight",
        "_res_query.weight", "loop_msg_query.weight", "_norm.weight", ".bias",
        ".scale",
    };
    for (refused) |suffix| if (std.mem.endsWith(u8, name, suffix)) return error.UnsupportedLoraTarget;
}

const Shape = struct { kind: Kind, rank: u32, in_dim: u32, out_dim: u32, experts: u32 };

/// The pair's shape against its base `[in, out(, experts)]` in GGUF order.
fn shapeOf(name: []const u8, base: *const gguf.Tensor, a: *const gguf.Tensor, b: *const gguf.Tensor) Error!Shape {
    const bd = base.dimensions;
    if (a.dimensions.len != bd.len) return error.InvalidLoraShape;
    const rank = try pairRank(a, b);
    const ad = a.dimensions;
    const bbd = b.dimensions;
    const in_dim = std.math.cast(u32, bd[0]) orelse return error.InvalidLoraShape;
    const out_dim = std.math.cast(u32, bd[1]) orelse return error.InvalidLoraShape;
    if (std.mem.eql(u8, name, "token_embd.weight")) {
        if (bd.len != 2) return error.UnsupportedLoraTarget;
        if (ad[0] != rank or ad[1] != bd[1] or bbd[1] != bd[0]) return error.InvalidLoraShape;
        return .{ .kind = .embedding, .rank = rank, .in_dim = in_dim, .out_dim = out_dim, .experts = 1 };
    }
    if (ad[0] != bd[0] or ad[1] != rank or bbd[1] != bd[1]) return error.InvalidLoraShape;
    if (bd.len == 2) return .{ .kind = .matrix, .rank = rank, .in_dim = in_dim, .out_dim = out_dim, .experts = 1 };
    if (ad[2] != bd[2] or bbd[2] != bd[2]) return error.InvalidLoraShape;
    const experts = std.math.cast(u32, bd[2]) orelse return error.InvalidLoraShape;
    return .{ .kind = .expert_matrix, .rank = rank, .in_dim = in_dim, .out_dim = out_dim, .experts = experts };
}

/// A per-tensor alpha: one finite, positive element.
fn tensorAlpha(view: weights.View, tensor: *const gguf.Tensor) !f32 {
    if (tensor.elements != 1) return error.InvalidMetadata;
    var out: [1]f32 = undefined;
    try quant.row(tensor.encoding_id, try view.bytes(tensor), &out);
    if (!std.math.isFinite(out[0]) or !(out[0] > 0)) return error.InvalidMetadata;
    return out[0];
}

/// Over the adapters in order: a domain tag, their count, then each file's
/// length and bytes and its scale's bits (`-0` as `+0`).
fn digestOf(adapters: []const MemoryAdapter) [32]u8 {
    var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
    hash.update("nuclis-lora-v1");
    var word: [8]u8 = undefined;
    std.mem.writeInt(u64, &word, adapters.len, .little);
    hash.update(&word);
    for (adapters) |adapter| {
        std.mem.writeInt(u64, &word, adapter.bytes.len, .little);
        hash.update(&word);
        hash.update(adapter.bytes);
        const canonical: f32 = if (adapter.scale == 0) 0 else adapter.scale;
        var bits: [4]u8 = undefined;
        std.mem.writeInt(u32, &bits, @bitCast(canonical), .little);
        hash.update(&bits);
    }
    return hash.finalResult();
}

/// One decoded pair waiting to be grouped by base tensor, in load order.
const Pending = struct {
    key: usize,
    order: usize,
    entry: Entry,

    fn less(_: void, x: Pending, y: Pending) bool {
        if (x.key != y.key) return x.key < y.key;
        return x.order < y.order;
    }
};

/// The state of one `build`: scratch in `gpa`, decoded factors in `arena`.
const Build = struct {
    gpa: Allocator,
    arena: Allocator,
    base_index: *const std.StringHashMapUnmanaged(*const gguf.Tensor),
    base_view: weights.View,
    base_arch: []const u8,
    pending: std.ArrayList(Pending) = .empty,
    decoded: usize = 0,
    max_rank: u32 = 0,

    fn add(self: *Build, adapter: MemoryAdapter) !void {
        var reader: std.Io.Reader = .fixed(adapter.bytes);
        var doc = try gguf.parse(self.gpa, &reader, adapter.bytes.len, .{});
        defer doc.deinit();
        _ = try checkHeader(&doc, self.base_arch);
        const global_alpha = try metadataAlpha(&doc);
        var pairs = try pairUp(self.gpa, &doc);
        defer pairs.deinit(self.gpa);
        const view: weights.View = .{ .file = adapter.bytes, .data_offset = doc.data_offset };
        for (pairs.keys(), pairs.values()) |name, pair| {
            const base = self.base_index.get(name) orelse return error.UnknownLoraTarget;
            try checkTarget(name, base);
            const lora_a = pair.a.?; // checked: `pairUp` returns complete pairs only
            const lora_b = pair.b.?; // checked: `pairUp` returns complete pairs only
            const shape = try shapeOf(name, base, lora_a, lora_b);
            const rank: f32 = @floatFromInt(shape.rank);
            const alpha = if (pair.alpha) |t| try tensorAlpha(view, t) else (global_alpha orelse rank);
            const scale = adapter.scale * (alpha / rank);
            if (!std.math.isFinite(scale)) return error.NonFiniteScale;
            const a = try self.decode(view, lora_a);
            const b = try self.decode(view, lora_b);
            const key = @intFromPtr((try self.base_view.bytes(base)).ptr);
            try self.pending.append(self.gpa, .{ .key = key, .order = self.pending.items.len, .entry = .{
                .kind = shape.kind,
                .rank = shape.rank,
                .in_dim = shape.in_dim,
                .out_dim = shape.out_dim,
                .experts = shape.experts,
                .scale = scale,
                .a = a,
                .b = b,
            } });
            self.max_rank = @max(self.max_rank, shape.rank);
        }
    }

    /// The whole tensor as F32 in the arena, counted against `max_lora_bytes`.
    fn decode(self: *Build, view: weights.View, tensor: *const gguf.Tensor) ![]f32 {
        const count = std.math.cast(usize, tensor.elements) orelse return error.LimitExceeded;
        const need = std.math.mul(usize, count, @sizeOf(f32)) catch return error.LimitExceeded;
        if (need > max_lora_bytes - self.decoded) return error.LimitExceeded;
        const out = try self.arena.alloc(f32, count);
        // F32, F16, and BF16 blocks are one element, so the tensor is one row.
        try quant.row(tensor.encoding_id, try view.bytes(tensor), out);
        self.decoded += need;
        return out;
    }
};

fn build(gpa: Allocator, base_doc: *const gguf.Document, base_view: weights.View, adapters: []const MemoryAdapter) !Set {
    if (adapters.len > max_adapters) return error.LimitExceeded;
    for (adapters) |adapter| if (!std.math.isFinite(adapter.scale)) return error.NonFiniteScale;
    const base_arch = base_doc.string("general.architecture") orelse return error.InvalidMetadata;
    var base_index: std.StringHashMapUnmanaged(*const gguf.Tensor) = .empty;
    defer base_index.deinit(gpa);
    try base_index.ensureTotalCapacity(gpa, std.math.cast(u32, base_doc.tensors.len) orelse return error.LimitExceeded);
    for (base_doc.tensors) |*t| base_index.putAssumeCapacity(t.name, t);

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    var state: Build = .{ .gpa = gpa, .arena = arena.allocator(), .base_index = &base_index, .base_view = base_view, .base_arch = base_arch };
    defer state.pending.deinit(gpa);
    for (adapters) |adapter| try state.add(adapter);

    // Stable grouping: by base tensor, then load order within it.
    const items = state.pending.items;
    std.mem.sort(Pending, items, {}, Pending.less);
    const entries = try arena.allocator().alloc(Entry, items.len);
    for (entries, items) |*dst, p| dst.* = p.entry;
    var by_ptr: std.AutoHashMapUnmanaged(usize, []const Entry) = .empty;
    var start: usize = 0;
    while (start < items.len) {
        var end = start + 1;
        while (end < items.len and items[end].key == items[start].key) end += 1;
        try by_ptr.put(arena.allocator(), items[start].key, entries[start..end]);
        start = end;
    }
    return .{ .arena = arena, .by_ptr = by_ptr, .max_rank = state.max_rank, .decoded_bytes = state.decoded, .digest = digestOf(adapters) };
}

/// Decoded adapters keyed by their base tensors' mapped addresses. Owns
/// every entry and factor; borrows nothing once loaded, but its keys are
/// addresses in the base mapping it was loaded against.
pub const Set = struct {
    arena: std.heap.ArenaAllocator,
    /// Base tensor address to its entries, in the order the adapters were given.
    by_ptr: std.AutoHashMapUnmanaged(usize, []const Entry),
    max_rank: u32,
    decoded_bytes: usize,
    /// Identifies the adapters, their order, and their scales.
    digest: [32]u8,

    /// Maps each adapter file, decodes it against `base`, and unmaps it
    /// before returning: the set keeps only its decoded F32 factors.
    pub fn load(alloc: Allocator, io: std.Io, base: *const weights.Mapped, specs: []const Spec) !Set {
        if (specs.len > max_adapters) return error.LimitExceeded;
        for (specs) |spec| if (!std.math.isFinite(spec.scale)) return error.NonFiniteScale;
        var files: [max_adapters]std.Io.File = undefined;
        var maps: [max_adapters]std.Io.File.MemoryMap = undefined;
        var adapters: [max_adapters]MemoryAdapter = undefined;
        var opened: usize = 0;
        defer {
            for (maps[0..opened], files[0..opened]) |*map, *file| {
                map.destroy(io);
                file.close(io);
            }
        }
        for (specs, 0..) |spec, i| {
            const file = try std.Io.Dir.cwd().openFile(io, spec.path, .{});
            errdefer file.close(io);
            const stat = try file.stat(io);
            if (stat.kind != .file) return error.NotRegularFile;
            if (stat.size == 0 or stat.size > max_file_bytes) return error.LimitExceeded;
            const map = try file.createMemoryMap(io, .{ .len = std.math.cast(usize, stat.size) orelse return error.LimitExceeded, .protection = .{ .read = true, .write = false }, .populate = false });
            files[i] = file;
            maps[i] = map;
            opened += 1;
            adapters[i] = .{ .bytes = maps[i].memory, .scale = spec.scale };
        }
        return build(alloc, &base.document, base.view(), adapters[0..specs.len]);
    }

    /// `load` over adapter files already in memory, against a base document
    /// and the view its tensors resolve through. Borrows nothing afterwards.
    pub fn loadFromMemory(alloc: Allocator, base_doc: *const gguf.Document, base_view: weights.View, adapters: []const MemoryAdapter) !Set {
        return build(alloc, base_doc, base_view, adapters);
    }

    /// The entries on the base tensor whose bytes start at `ptr`, if any.
    pub fn forPtr(self: *const Set, ptr: [*]const u8) ?[]const Entry {
        return self.by_ptr.get(@intFromPtr(ptr));
    }

    /// Base tensors with at least one entry.
    pub fn sites(self: *const Set) usize {
        return self.by_ptr.count();
    }

    pub fn deinit(self: *Set) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// Validates `ref` for row `index` of a `width`-wide 2-D weight, before
/// `addRow` writes.
pub fn checkRow(ref: Ref, index: usize, width: usize) error{InvalidShape}!void {
    for (ref.entries) |entry| {
        if (entry.kind == .expert_matrix or index >= entry.out_dim or !entry.fits(ref.expert, width, entry.out_dim))
            return error.InvalidShape;
    }
}

/// Adds row `index` of every entry's delta to `output`, the base row, in
/// F64 per element; entries at scale zero leave it bit for bit. `checkRow`
/// must have accepted `ref`, `index`, and `output.len`.
pub fn addRow(ref: Ref, index: usize, output: []f32) void {
    for (ref.entries) |entry| {
        if (entry.scale == 0) continue;
        const rank: usize = entry.rank;
        const scale: f64 = entry.scale;
        switch (entry.kind) {
            .embedding => {
                const a_row = entry.a[index * rank ..][0..rank];
                for (output, 0..) |*y, d| {
                    var sum: f64 = 0;
                    for (a_row, entry.b[d * rank ..][0..rank]) |av, bv| sum += @as(f64, av) * @as(f64, bv);
                    y.* = @floatCast(@as(f64, y.*) + scale * sum);
                }
            },
            .matrix => {
                const b_row = entry.b[index * rank ..][0..rank];
                const width = output.len;
                for (output, 0..) |*y, i| {
                    var sum: f64 = 0;
                    for (b_row, 0..) |bv, r| sum += @as(f64, bv) * @as(f64, entry.a[r * width + i]);
                    y.* = @floatCast(@as(f64, y.*) + scale * sum);
                }
            },
            .expert_matrix => {}, // refused by `checkRow`
        }
    }
}

/// Synthetic GGUF images for the tests: a small base and adapters over it.
const fixture = struct {
    const gguf_writer = @import("../formats/gguf_writer.zig");

    const Tensor = struct { name: []const u8, dims: []const u64, encoding: u32 = 0, values: []const f32 = &.{} };

    /// Multiples of 1/8 in [-1/2, 1/2]: exact in F16 and BF16.
    fn pattern(tensor: usize, i: usize) f32 {
        const step: i32 = @intCast((i * 7 + tensor * 3) % 9);
        return @as(f32, @floatFromInt(step - 4)) * 0.125;
    }

    fn fill(tensors: []const Tensor, index: usize, bytes: []u8) void {
        const t = tensors[index];
        const width: usize = switch (t.encoding) {
            0 => 4,
            1, 30 => 2,
            else => return, // left zero: a refused encoding is never decoded
        };
        for (0..bytes.len / width) |i| {
            const v = if (t.values.len > 0) t.values[i] else pattern(index, i);
            switch (t.encoding) {
                0 => std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little),
                1 => std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                else => std.mem.writeInt(u16, bytes[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            }
        }
    }

    fn image(gpa: Allocator, meta: []const gguf_writer.Entry, tensors: []const Tensor) ![]u8 {
        var descriptors: [16]gguf_writer.Tensor = undefined;
        for (tensors, descriptors[0..tensors.len]) |t, *d| d.* = .{ .name = t.name, .dimensions = t.dims, .encoding = t.encoding };
        return gguf_writer.image(gpa, meta, descriptors[0..tensors.len], tensors, fill);
    }

    const base_meta = [_]gguf_writer.Entry{.{ .key = "general.architecture", .value = .{ .string = "test" } }};
    const base_tensors = [_]Tensor{
        .{ .name = "token_embd.weight", .dims = &.{ 4, 5 } }, // hidden 4, vocab 5
        .{ .name = "blk.0.attn_q.weight", .dims = &.{ 4, 3 } }, // in 4, out 3
        .{ .name = "blk.0.ffn_down_exps.weight", .dims = &.{ 3, 4, 2 } }, // in 3, out 4, 2 experts
        .{ .name = "rope_freqs.weight", .dims = &.{4} },
        .{ .name = "per_layer_token_embd.weight", .dims = &.{ 2, 5 } },
        .{ .name = "blk.0.ssm_conv1d.weight", .dims = &.{ 4, 2 } },
    };

    const lora_meta = [_]gguf_writer.Entry{
        .{ .key = "general.architecture", .value = .{ .string = "test" } },
        .{ .key = "general.type", .value = .{ .string = "adapter" } },
        .{ .key = "adapter.type", .value = .{ .string = "lora" } },
    };

    /// A rank-`rank` pair on each of the matrix, expert, and embedding targets.
    fn standard(comptime encoding: u32, comptime rank: u64) [6]Tensor {
        return .{
            .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, rank }, .encoding = encoding },
            .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ rank, 3 }, .encoding = encoding },
            .{ .name = "blk.0.ffn_down_exps.weight.lora_a", .dims = &.{ 3, rank, 2 }, .encoding = encoding },
            .{ .name = "blk.0.ffn_down_exps.weight.lora_b", .dims = &.{ rank, 4, 2 }, .encoding = encoding },
            .{ .name = "token_embd.weight.lora_a", .dims = &.{ rank, 5 }, .encoding = encoding },
            .{ .name = "token_embd.weight.lora_b", .dims = &.{ rank, 4 }, .encoding = encoding },
        };
    }

    const Base = struct {
        bytes: []u8,
        doc: gguf.Document,

        fn init(gpa: Allocator) !Base {
            const bytes = try image(gpa, &base_meta, &base_tensors);
            errdefer gpa.free(bytes);
            var reader: std.Io.Reader = .fixed(bytes);
            return .{ .bytes = bytes, .doc = try gguf.parse(gpa, &reader, bytes.len, .{}) };
        }

        fn view(self: *const Base) weights.View {
            return .{ .file = self.bytes, .data_offset = self.doc.data_offset };
        }

        fn ptr(self: *const Base, name: []const u8) ![*]const u8 {
            return (try self.view().bytes(tensorNamed(&self.doc, name).?)).ptr;
        }

        fn load(self: *const Base, gpa: Allocator, adapters: []const MemoryAdapter) !Set {
            return Set.loadFromMemory(gpa, &self.doc, self.view(), adapters);
        }

        fn deinit(self: *Base, gpa: Allocator) void {
            self.doc.deinit();
            gpa.free(self.bytes);
        }
    };

    fn tensorNamed(doc: *const gguf.Document, name: []const u8) ?*const gguf.Tensor {
        for (doc.tensors) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    /// The scale of the single entry on `name` after loading one adapter.
    fn scaleOn(base: *const Base, meta: []const gguf_writer.Entry, tensors: []const Tensor, scale: f32, name: []const u8) !f32 {
        const gpa = std.testing.allocator;
        const bytes = try image(gpa, meta, tensors);
        defer gpa.free(bytes);
        var set = try base.load(gpa, &.{.{ .bytes = bytes, .scale = scale }});
        defer set.deinit();
        const entries = set.forPtr(try base.ptr(name)).?;
        try std.testing.expectEqual(@as(usize, 1), entries.len);
        return entries[0].scale;
    }

    fn expectRejected(expected: anyerror, base: *const Base, meta: []const gguf_writer.Entry, tensors: []const Tensor, scale: f32) !void {
        const gpa = std.testing.allocator;
        const bytes = try image(gpa, meta, tensors);
        defer gpa.free(bytes);
        try std.testing.expectError(expected, base.load(gpa, &.{.{ .bytes = bytes, .scale = scale }}));
    }
};

test "F32, F16, and BF16 pairs decode exactly onto matrix, expert, and embedding targets" {
    const gpa = std.testing.allocator;
    var base = try fixture.Base.init(gpa);
    defer base.deinit(gpa);
    inline for ([_]u32{ 0, 1, 30 }) |encoding| {
        const tensors = fixture.standard(encoding, 2);
        const bytes = try fixture.image(gpa, &fixture.lora_meta, &tensors);
        defer gpa.free(bytes);
        var set = try base.load(gpa, &.{.{ .bytes = bytes, .scale = 0.5 }});
        defer set.deinit();
        try std.testing.expectEqual(@as(usize, 3), set.sites());
        try std.testing.expectEqual(@as(u32, 2), set.max_rank);
        try std.testing.expectEqual(@as(usize, (8 + 6 + 12 + 16 + 10 + 8) * 4), set.decoded_bytes);

        const q = set.forPtr(try base.ptr("blk.0.attn_q.weight")).?;
        try std.testing.expectEqual(@as(usize, 1), q.len);
        try std.testing.expectEqual(Kind.matrix, q[0].kind);
        try std.testing.expectEqual(@as(u32, 2), q[0].rank);
        try std.testing.expectEqual(@as(u32, 4), q[0].in_dim);
        try std.testing.expectEqual(@as(u32, 3), q[0].out_dim);
        try std.testing.expectEqual(@as(u32, 1), q[0].experts);
        try std.testing.expectEqual(@as(f32, 0.5), q[0].scale); // no alpha: alpha = rank
        try std.testing.expectEqual(@as(usize, 8), q[0].a.len);
        try std.testing.expectEqual(@as(usize, 6), q[0].b.len);
        for (q[0].a, 0..) |v, i| try std.testing.expectEqual(fixture.pattern(0, i), v);
        for (q[0].b, 0..) |v, i| try std.testing.expectEqual(fixture.pattern(1, i), v);
        try std.testing.expect(q[0].fits(0, 4, 3));

        const d = set.forPtr(try base.ptr("blk.0.ffn_down_exps.weight")).?;
        try std.testing.expectEqual(Kind.expert_matrix, d[0].kind);
        try std.testing.expectEqual(@as(u32, 3), d[0].in_dim);
        try std.testing.expectEqual(@as(u32, 4), d[0].out_dim);
        try std.testing.expectEqual(@as(u32, 2), d[0].experts);
        try std.testing.expectEqual(@as(usize, 12), d[0].a.len);
        try std.testing.expectEqual(@as(usize, 16), d[0].b.len);
        for (d[0].b, 0..) |v, i| try std.testing.expectEqual(fixture.pattern(3, i), v);
        try std.testing.expect(d[0].fits(1, 3, 4));
        try std.testing.expect(!d[0].fits(2, 3, 4));

        const e = set.forPtr(try base.ptr("token_embd.weight")).?;
        try std.testing.expectEqual(Kind.embedding, e[0].kind);
        try std.testing.expectEqual(@as(u32, 4), e[0].in_dim);
        try std.testing.expectEqual(@as(u32, 5), e[0].out_dim);
        try std.testing.expectEqual(@as(usize, 10), e[0].a.len);
        try std.testing.expectEqual(@as(usize, 8), e[0].b.len);
        for (e[0].a, 0..) |v, i| try std.testing.expectEqual(fixture.pattern(4, i), v);

        try std.testing.expect(set.forPtr(try base.ptr("rope_freqs.weight")) == null);
    }
}

test "alpha comes from a per-tensor scalar, then either metadata key, then the rank" {
    const gpa = std.testing.allocator;
    var base = try fixture.Base.init(gpa);
    defer base.deinit(gpa);
    const W = fixture.gguf_writer.Entry;
    const q = "blk.0.attn_q.weight";
    const tensors = fixture.standard(0, 2);
    try std.testing.expectEqual(@as(f32, 0.5), try fixture.scaleOn(&base, &fixture.lora_meta, &tensors, 0.5, q));
    const dotted = fixture.lora_meta ++ [_]W{.{ .key = "adapter.lora.alpha", .value = .{ .float32 = 4 } }};
    try std.testing.expectEqual(@as(f32, 1), try fixture.scaleOn(&base, &dotted, &tensors, 0.5, q));
    const unsigned = fixture.lora_meta ++ [_]W{.{ .key = "adapter.lora_alpha", .value = .{ .uint32 = 8 } }};
    try std.testing.expectEqual(@as(f32, 2), try fixture.scaleOn(&base, &unsigned, &tensors, 0.5, q));
    const signed = fixture.lora_meta ++ [_]W{.{ .key = "adapter.lora_alpha", .value = .{ .int32 = 1 } }};
    try std.testing.expectEqual(@as(f32, -0.25), try fixture.scaleOn(&base, &signed, &tensors, -0.5, q));
    const both = dotted ++ [_]W{.{ .key = "adapter.lora_alpha", .value = .{ .uint32 = 8 } }};
    try std.testing.expectEqual(@as(f32, 1), try fixture.scaleOn(&base, &both, &tensors, 0.5, q));

    // A per-tensor alpha (F16 here) overrides the global one on its tensor only.
    const with_alpha = tensors ++ [_]fixture.Tensor{.{ .name = q ++ ".alpha", .dims = &.{1}, .encoding = 1, .values = &.{6} }};
    try std.testing.expectEqual(@as(f32, 1.5), try fixture.scaleOn(&base, &dotted, &with_alpha, 0.5, q));
    try std.testing.expectEqual(@as(f32, 1), try fixture.scaleOn(&base, &dotted, &with_alpha, 0.5, "token_embd.weight"));
    // Scale zero is valid and stays zero.
    try std.testing.expectEqual(@as(f32, 0), try fixture.scaleOn(&base, &dotted, &with_alpha, 0, q));
}

test "inspectHeader summarizes a directory without its weights" {
    const gpa = std.testing.allocator;
    const W = fixture.gguf_writer.Entry;
    const meta = fixture.lora_meta ++ [_]W{.{ .key = "adapter.lora.alpha", .value = .{ .float32 = 16 } }};
    const tensors = [_]fixture.Tensor{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 8 } },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 8, 3 } },
        .{ .name = "token_embd.weight.lora_a", .dims = &.{ 2, 5 }, .encoding = 30 },
        .{ .name = "token_embd.weight.lora_b", .dims = &.{ 2, 4 }, .encoding = 30 },
        .{ .name = "token_embd.weight.alpha", .dims = &.{1}, .values = &.{1} },
    };
    const bytes = try fixture.image(gpa, &meta, &tensors);
    defer gpa.free(bytes);
    const head = try fixture.gguf_writer.directory(gpa, &meta, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dimensions = &.{ 4, 8 }, .encoding = 0 },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dimensions = &.{ 8, 3 }, .encoding = 0 },
        .{ .name = "token_embd.weight.lora_a", .dimensions = &.{ 2, 5 }, .encoding = 30 },
        .{ .name = "token_embd.weight.lora_b", .dimensions = &.{ 2, 4 }, .encoding = 30 },
        .{ .name = "token_embd.weight.alpha", .dimensions = &.{1}, .encoding = 0 },
    });
    defer gpa.free(head.bytes);
    try std.testing.expectEqual(@as(u64, bytes.len), head.file_bytes);
    var reader: std.Io.Reader = .fixed(head.bytes);
    var doc = try gguf.parse(gpa, &reader, head.file_bytes, .{});
    defer doc.deinit();
    const summary = try inspectHeader(gpa, &doc, "test");
    try std.testing.expectEqualStrings("test", summary.architecture);
    try std.testing.expectEqual(@as(usize, 2), summary.sites);
    try std.testing.expectEqual(@as(u32, 2), summary.min_rank);
    try std.testing.expectEqual(@as(u32, 8), summary.max_rank);
    try std.testing.expectEqual(@as(?f32, 16), summary.alpha);
    _ = try inspectHeader(gpa, &doc, null);
    try std.testing.expectError(error.AdapterArchitectureMismatch, inspectHeader(gpa, &doc, "other"));
}

test "adapters on the same base tensor stack in the order given, without leaks" {
    const gpa = std.testing.allocator;
    var base = try fixture.Base.init(gpa);
    defer base.deinit(gpa);
    const first_tensors = fixture.standard(1, 2);
    const first = try fixture.image(gpa, &fixture.lora_meta, &first_tensors);
    defer gpa.free(first);
    const second = try fixture.image(gpa, &fixture.lora_meta, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 1 } },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 1, 3 } },
    });
    defer gpa.free(second);

    var set = try base.load(gpa, &.{ .{ .bytes = first, .scale = 1 }, .{ .bytes = second, .scale = 0.25 } });
    defer set.deinit();
    const q = set.forPtr(try base.ptr("blk.0.attn_q.weight")).?;
    try std.testing.expectEqual(@as(usize, 2), q.len);
    try std.testing.expectEqual(@as(u32, 2), q[0].rank);
    try std.testing.expectEqual(@as(f32, 1), q[0].scale);
    try std.testing.expectEqual(@as(u32, 1), q[1].rank);
    try std.testing.expectEqual(@as(f32, 0.25), q[1].scale);
    try std.testing.expectEqual(@as(usize, 1), set.forPtr(try base.ptr("token_embd.weight")).?.len);
    try std.testing.expectEqual(@as(usize, 3), set.sites());

    var reversed = try base.load(gpa, &.{ .{ .bytes = second, .scale = 0.25 }, .{ .bytes = first, .scale = 1 } });
    defer reversed.deinit();
    const r = reversed.forPtr(try base.ptr("blk.0.attn_q.weight")).?;
    try std.testing.expectEqual(@as(u32, 1), r[0].rank);
    try std.testing.expectEqual(@as(u32, 2), r[1].rank);

    try alloc_check.checkAll(gpa, struct {
        fn check(alloc: Allocator, b: *const fixture.Base, x: []const u8, y: []const u8) !void {
            var s = try b.load(alloc, &.{ .{ .bytes = x, .scale = 1 }, .{ .bytes = y, .scale = -2 } });
            defer s.deinit();
            try std.testing.expectEqual(@as(usize, 2), s.forPtr(try b.ptr("blk.0.attn_q.weight")).?.len);
        }
    }.check, .{ &base, first, second });
}

test "Set.load maps adapter files, matches the in-memory digest, and cleans up" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const base_bytes = try fixture.image(a, &fixture.base_meta, &fixture.base_tensors);
    defer a.free(base_bytes);
    const tensors = fixture.standard(30, 2);
    const adapter_bytes = try fixture.image(a, &fixture.lora_meta, &tensors);
    defer a.free(adapter_bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "base.gguf", .data = base_bytes });
    try tmp.dir.writeFile(io, .{ .sub_path = "adapter.gguf", .data = adapter_bytes });
    const base_path = try std.fs.path.join(a, &.{ dir, "base.gguf" });
    defer a.free(base_path);
    const adapter_path = try std.fs.path.join(a, &.{ dir, "adapter.gguf" });
    defer a.free(adapter_path);

    try alloc_check.checkAll(a, struct {
        fn check(alloc: Allocator, bp: []const u8, ap: []const u8) !void {
            var m = try weights.Mapped.open(alloc, std.testing.io, bp);
            defer m.deinit(std.testing.io);
            var set = try Set.load(alloc, std.testing.io, &m, &.{ .{ .path = ap, .scale = 1 }, .{ .path = ap, .scale = 0.5 } });
            defer set.deinit();
            m.setLora(&set);
            const v = m.view();
            const q = fixture.tensorNamed(&m.document, "blk.0.attn_q.weight").?;
            const matrix = try v.matrix(q);
            try std.testing.expectEqual(@as(usize, 2), matrix.lora.?.entries.len);
            try std.testing.expectEqual(@as(f32, 0.5), matrix.lora.?.entries[1].scale);
            const down = try v.expertMatrix(fixture.tensorNamed(&m.document, "blk.0.ffn_down_exps.weight").?);
            try std.testing.expectEqual(@as(usize, 2), down.lora.?.len);
            const conv = try v.matrix(fixture.tensorNamed(&m.document, "blk.0.ssm_conv1d.weight").?);
            try std.testing.expect(conv.lora == null);
        }
    }.check, .{ base_path, adapter_path });

    // The digest covers the file bytes and scales, not where they came from.
    var m = try weights.Mapped.open(a, io, base_path);
    defer m.deinit(io);
    var from_file = try Set.load(a, io, &m, &.{.{ .path = adapter_path, .scale = 0.5 }});
    defer from_file.deinit();
    var from_memory = try Set.loadFromMemory(a, &m.document, m.view(), &.{.{ .bytes = adapter_bytes, .scale = 0.5 }});
    defer from_memory.deinit();
    try std.testing.expectEqualSlices(u8, &from_file.digest, &from_memory.digest);

    try std.testing.expectError(error.FileNotFound, Set.load(a, io, &m, &.{.{ .path = "/nonexistent/nuclis-lora.gguf" }}));
    try std.testing.expectError(error.NonFiniteScale, Set.load(a, io, &m, &.{.{ .path = adapter_path, .scale = std.math.nan(f32) }}));
    var nine: [max_adapters + 1]Spec = undefined;
    for (&nine) |*spec| spec.* = .{ .path = adapter_path };
    try std.testing.expectError(error.LimitExceeded, Set.load(a, io, &m, &nine));
}

test "the digest follows bytes, order, and scale, and nothing else" {
    const gpa = std.testing.allocator;
    var base = try fixture.Base.init(gpa);
    defer base.deinit(gpa);
    const t1 = fixture.standard(0, 2);
    const one = try fixture.image(gpa, &fixture.lora_meta, &t1);
    defer gpa.free(one);
    const t2 = fixture.standard(1, 2);
    const two = try fixture.image(gpa, &fixture.lora_meta, &t2);
    defer gpa.free(two);

    const Digest = struct {
        fn of(b: *const fixture.Base, adapters: []const MemoryAdapter) ![32]u8 {
            var s = try b.load(std.testing.allocator, adapters);
            defer s.deinit();
            return s.digest;
        }
    };
    const reference = try Digest.of(&base, &.{ .{ .bytes = one, .scale = 1 }, .{ .bytes = two, .scale = 0.5 } });
    const again = try Digest.of(&base, &.{ .{ .bytes = one, .scale = 1 }, .{ .bytes = two, .scale = 0.5 } });
    try std.testing.expectEqualSlices(u8, &reference, &again);
    const changed = [_][32]u8{
        try Digest.of(&base, &.{ .{ .bytes = one, .scale = 1 }, .{ .bytes = two, .scale = 0.25 } }),
        try Digest.of(&base, &.{ .{ .bytes = two, .scale = 0.5 }, .{ .bytes = one, .scale = 1 } }),
        try Digest.of(&base, &.{ .{ .bytes = one, .scale = 1 }, .{ .bytes = one, .scale = 0.5 } }),
        try Digest.of(&base, &.{.{ .bytes = one, .scale = 1 }}),
    };
    for (changed) |d| try std.testing.expect(!std.mem.eql(u8, &reference, &d));
    const positive_zero = try Digest.of(&base, &.{.{ .bytes = one, .scale = 0 }});
    const negative_zero = try Digest.of(&base, &.{.{ .bytes = one, .scale = -0.0 }});
    try std.testing.expectEqualSlices(u8, &positive_zero, &negative_zero);
}

test "every malformed adapter is refused with its typed error" {
    const gpa = std.testing.allocator;
    var base = try fixture.Base.init(gpa);
    defer base.deinit(gpa);
    const W = fixture.gguf_writer.Entry;
    const T = fixture.Tensor;
    const good = fixture.standard(0, 2);
    const reject = fixture.expectRejected;
    const arch = W{ .key = "general.architecture", .value = .{ .string = "test" } };
    const adapter = W{ .key = "general.type", .value = .{ .string = "adapter" } };
    const lora_type = W{ .key = "adapter.type", .value = .{ .string = "lora" } };

    try reject(error.NotAnAdapter, &base, &.{ arch, lora_type }, &good, 1);
    try reject(error.NotAnAdapter, &base, &.{ arch, .{ .key = "general.type", .value = .{ .string = "model" } }, lora_type }, &good, 1);
    try reject(error.UnsupportedAdapterType, &base, &.{ arch, adapter, .{ .key = "adapter.type", .value = .{ .string = "control_vector" } } }, &good, 1);
    try reject(error.UnsupportedAdapterType, &base, &.{ arch, adapter }, &good, 1);
    try reject(error.AdapterArchitectureMismatch, &base, &.{ .{ .key = "general.architecture", .value = .{ .string = "other" } }, adapter, lora_type }, &good, 1);
    try reject(error.InvalidMetadata, &base, &.{ adapter, lora_type }, &good, 1);

    const m = &fixture.lora_meta;
    try reject(error.UnknownLoraTarget, &base, m, &.{
        .{ .name = "blk.9.attn_q.weight.lora_a", .dims = &.{ 4, 2 } },
        .{ .name = "blk.9.attn_q.weight.lora_b", .dims = &.{ 2, 3 } },
    }, 1);
    try reject(error.MissingLoraPair, &base, m, &.{.{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 2 } }}, 1);
    try reject(error.MissingLoraPair, &base, m, &.{
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 2, 3 } },
        .{ .name = "blk.0.attn_q.weight.alpha", .dims = &.{1}, .values = &.{1} },
    }, 1);
    try reject(error.InvalidLoraTensor, &base, m, &.{.{ .name = "blk.0.attn_q.weight", .dims = &.{ 4, 3 } }}, 1);
    try reject(error.InvalidLoraTensor, &base, m, &(good ++ [_]T{.{ .name = "rope_freqs.weight.alpha", .dims = &.{1}, .values = &.{1} }}), 1);
    try reject(error.InvalidLoraTensor, &base, m, &.{}, 1);
    // Rank disagreement, a wrong output dimension, a rank past the bound, a
    // wrong expert count, an embedding A laid out as a matrix's.
    try reject(error.InvalidLoraShape, &base, m, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 2 } },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 3, 3 } },
    }, 1);
    try reject(error.InvalidLoraShape, &base, m, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 2 } },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 2, 4 } },
    }, 1);
    try reject(error.InvalidLoraShape, &base, m, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 4, 257 } },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 257, 3 } },
    }, 1);
    try reject(error.InvalidLoraShape, &base, m, &.{
        .{ .name = "blk.0.ffn_down_exps.weight.lora_a", .dims = &.{ 3, 2, 1 } },
        .{ .name = "blk.0.ffn_down_exps.weight.lora_b", .dims = &.{ 2, 4, 1 } },
    }, 1);
    try reject(error.InvalidLoraShape, &base, m, &.{
        .{ .name = "token_embd.weight.lora_a", .dims = &.{ 5, 2 } },
        .{ .name = "token_embd.weight.lora_b", .dims = &.{ 2, 4 } },
    }, 1);
    try reject(error.UnsupportedLoraTarget, &base, m, &.{
        .{ .name = "rope_freqs.weight.lora_a", .dims = &.{ 4, 1 } },
        .{ .name = "rope_freqs.weight.lora_b", .dims = &.{ 1, 1 } },
    }, 1);
    try reject(error.UnsupportedLoraTarget, &base, m, &.{
        .{ .name = "per_layer_token_embd.weight.lora_a", .dims = &.{ 2, 1 } },
        .{ .name = "per_layer_token_embd.weight.lora_b", .dims = &.{ 1, 5 } },
    }, 1);
    try reject(error.UnsupportedLoraTarget, &base, m, &.{
        .{ .name = "blk.0.ssm_conv1d.weight.lora_a", .dims = &.{ 4, 1 } },
        .{ .name = "blk.0.ssm_conv1d.weight.lora_b", .dims = &.{ 1, 2 } },
    }, 1);
    try reject(error.UnsupportedTensorEncoding, &base, m, &.{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = &.{ 32, 2 }, .encoding = 8 },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = &.{ 2, 3 } },
    }, 1);

    for ([_]W{
        .{ .key = "adapter.lora.alpha", .value = .{ .float32 = -1 } },
        .{ .key = "adapter.lora.alpha", .value = .{ .float32 = 0 } },
        .{ .key = "adapter.lora.alpha", .value = .{ .float32 = std.math.nan(f32) } },
        .{ .key = "adapter.lora.alpha", .value = .{ .float32 = std.math.inf(f32) } },
        .{ .key = "adapter.lora_alpha", .value = .{ .int32 = -4 } },
        .{ .key = "adapter.lora_alpha", .value = .{ .string = "16" } },
    }) |bad| try reject(error.InvalidMetadata, &base, &(fixture.lora_meta ++ [_]W{bad}), &good, 1);
    try reject(error.InvalidMetadata, &base, m, &(good ++ [_]T{.{ .name = "blk.0.attn_q.weight.alpha", .dims = &.{1}, .values = &.{0} }}), 1);
    try reject(error.InvalidMetadata, &base, m, &(good ++ [_]T{.{ .name = "blk.0.attn_q.weight.alpha", .dims = &.{2}, .values = &.{ 1, 1 } }}), 1);

    try reject(error.NonFiniteScale, &base, m, &good, std.math.inf(f32));
    try reject(error.NonFiniteScale, &base, m, &good, std.math.nan(f32));
    // A finite scale whose effective factor overflows is refused the same way.
    try reject(error.NonFiniteScale, &base, &(fixture.lora_meta ++ [_]W{.{ .key = "adapter.lora.alpha", .value = .{ .float32 = 3e38 } }}), &good, 3e38);

    const bytes = try fixture.image(gpa, m, &good);
    defer gpa.free(bytes);
    var nine: [max_adapters + 1]MemoryAdapter = undefined;
    for (&nine) |*n| n.* = .{ .bytes = bytes };
    try std.testing.expectError(error.LimitExceeded, base.load(gpa, &nine));
    var eight = try base.load(gpa, nine[0..max_adapters]);
    defer eight.deinit();
    try std.testing.expectEqual(max_adapters, eight.forPtr(try base.ptr("blk.0.attn_q.weight")).?.len);

    // The base model's own directory is not an adapter.
    try std.testing.expectError(error.NotAnAdapter, inspectHeader(gpa, &base.doc, null));
}
