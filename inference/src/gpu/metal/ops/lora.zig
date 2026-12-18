//! LoRA adapters on the Metal backend: the host side of `kernels/lora.metal`.
//! `attachLora` uploads a `lora.Set`'s decoded F32 factors once, keyed by
//! the same base-tensor addresses; the matvec, matmul, embedding, and
//! gathered expert encoders then add each entry's delta after their base
//! dispatch, through a rank-wide intermediate in one scratch buffer made at
//! attach, so recording never allocates. With nothing attached every hook
//! is a null check. A fused encoder that cannot add a delta declines an
//! adapted tensor (`false`, `MergeDeclined`, or `InvalidShape`, nothing
//! recorded) and its caller takes the unfused path. Methods of `Backend`,
//! which `root.zig` aliases.
const std = @import("std");
const root = @import("../root.zig");
const cpu = @import("../../../cpu/root.zig");
const lora = @import("../../../core/runtime/lora.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const enabled = root.enabled;

/// One adapter pair's factors on the device, in `lora.Entry`'s layout; an
/// embedding also holds `b_t`, B transposed to `[rank][hidden]`, so a tied
/// head's delta `A·(Bᵀ·x)` runs on the matrix kernels.
pub const GpuEntry = struct {
    kind: lora.Kind,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
    experts: u32,
    scale: f32,
    a: Buffer,
    b: Buffer,
    b_t: ?Buffer,
};

/// What `attachLora` holds: bookkeeping in the backend's allocator and
/// buffers the backend created, all freed by `detachLora`.
pub const LoraGpu = struct {
    /// Base tensor address to its entries, in the set's order.
    by_ptr: std.AutoHashMapUnmanaged(usize, []const GpuEntry),
    /// The set's entry-slice address (what `cpu.Matrix.lora` carries) to
    /// its base address: resolves a row window of an adapted matrix.
    by_entries: std.AutoHashMapUnmanaged(usize, usize),
    entries: []GpuEntry,
    /// The rank-wide intermediate, `scratch_floats` F32; a product longer
    /// than it holds runs in chunks of rows.
    scratch: Buffer,
    scratch_floats: usize,
    max_rank: u32,
};

/// Uploads every entry of `set` and its scratch, replacing what was
/// attached. Idle only. A set with no sites attaches nothing. A failure
/// releases what this call created and leaves nothing attached.
pub fn attachLora(self: *Backend, set: *const lora.Set) !void {
    if (!enabled) return error.MetalNotEnabled;
    if (self.recording) return error.MetalAlreadyRecording;
    self.detachLora();
    if (set.sites() == 0) return;
    const sites = std.math.cast(u32, set.sites()) orelse return error.InvalidShape;
    var total: usize = 0;
    var lists = set.by_ptr.valueIterator();
    while (lists.next()) |list| total += list.len;
    const entries = try self.alloc.alloc(GpuEntry, total);
    errdefer self.alloc.free(entries);
    var by_ptr: std.AutoHashMapUnmanaged(usize, []const GpuEntry) = .empty;
    errdefer by_ptr.deinit(self.alloc);
    var by_entries: std.AutoHashMapUnmanaged(usize, usize) = .empty;
    errdefer by_entries.deinit(self.alloc);
    try by_ptr.ensureTotalCapacity(self.alloc, sites);
    try by_entries.ensureTotalCapacity(self.alloc, sites);
    var uploaded: usize = 0;
    errdefer for (entries[0..uploaded]) |e| releaseEntry(self, e);
    var max_rank: u32 = 0;
    var it = set.by_ptr.iterator();
    while (it.next()) |site| {
        const list = site.value_ptr.*;
        if (list.len == 0) continue;
        const first = uploaded;
        for (list) |entry| {
            entries[uploaded] = try upload(self, entry);
            uploaded += 1;
            max_rank = @max(max_rank, entry.rank);
        }
        by_ptr.putAssumeCapacity(site.key_ptr.*, entries[first..uploaded]);
        by_entries.putAssumeCapacity(@intFromPtr(list.ptr), site.key_ptr.*);
    }
    const scratch_floats = @min(@max(@as(usize, max_rank) * 4096, 65536), 4 * 1024 * 1024);
    const scratch = try self.create(scratch_floats * 4);
    self.lora = .{
        .by_ptr = by_ptr,
        .by_entries = by_entries,
        .entries = entries,
        .scratch = scratch,
        .scratch_floats = scratch_floats,
        .max_rank = max_rank,
    };
}

/// One entry's factors in new buffers, after `fits` accepts its lengths.
fn upload(self: *Backend, entry: lora.Entry) !GpuEntry {
    if (!entry.fits(0, entry.in_dim, entry.out_dim)) return error.InvalidShape;
    const a = try self.create(entry.a.len * 4);
    errdefer self.release(a) catch {};
    @memcpy(a.floats(), entry.a);
    const b = try self.create(entry.b.len * 4);
    errdefer self.release(b) catch {};
    @memcpy(b.floats(), entry.b);
    var b_t: ?Buffer = null;
    if (entry.kind == .embedding) {
        const t = try self.create(entry.b.len * 4);
        const rank: usize = entry.rank;
        const hidden: usize = entry.in_dim;
        const dst = t.floats();
        for (0..hidden) |d| for (0..rank) |r| {
            dst[r * hidden + d] = entry.b[d * rank + r];
        };
        b_t = t;
    }
    return .{ .kind = entry.kind, .rank = entry.rank, .in_dim = entry.in_dim, .out_dim = entry.out_dim, .experts = entry.experts, .scale = entry.scale, .a = a, .b = b, .b_t = b_t };
}

fn releaseEntry(self: *Backend, e: GpuEntry) void {
    self.release(e.a) catch {};
    self.release(e.b) catch {};
    if (e.b_t) |t| self.release(t) catch {};
}

/// Frees what `attachLora` attached; a no-op without it. While recording,
/// the bridge refuses the releases and keeps those buffers until `deinit`.
pub fn detachLora(self: *Backend) void {
    var lg = self.lora orelse return;
    self.lora = null;
    if (enabled and !self.recording) {
        for (lg.entries) |e| releaseEntry(self, e);
        self.release(lg.scratch) catch {};
    }
    lg.by_ptr.deinit(self.alloc);
    lg.by_entries.deinit(self.alloc);
    self.alloc.free(lg.entries);
}

/// Whether the base tensor at `ptr` carries attached entries.
pub inline fn hasLora(self: *const Backend, ptr: [*]const u8) bool {
    const lg = self.lora orelse return false;
    return lg.by_ptr.contains(@intFromPtr(ptr));
}

/// The attached entries on the base tensor at `ptr`.
pub inline fn loraFor(self: *const Backend, ptr: [*]const u8) ?[]const GpuEntry {
    const lg = self.lora orelse return null;
    return lg.by_ptr.get(@intFromPtr(ptr));
}

/// `hasLora` for a 2-D matrix that may be a row window of an adapted
/// tensor (`matrix.lora` set by `weights.View.matrix`).
pub fn hasLoraMatrix(self: *const Backend, matrix: cpu.Matrix) bool {
    const lg = self.lora orelse return false;
    if (lg.by_ptr.contains(@intFromPtr(matrix.bytes.ptr))) return true;
    const ref = matrix.lora orelse return false;
    return lg.by_entries.contains(@intFromPtr(ref.entries.ptr));
}

/// The entries a product over a 2-D matrix adds, the expert it is, and
/// the base row its first row is (non-zero for a row window).
pub const LinearSite = struct { entries: []const GpuEntry, expert: u32 = 0, base_row: usize = 0 };

/// The site of `matrix`: the whole base tensor at its address, or whole
/// rows inside one (`matrix.lora` names it). Null when nothing is attached
/// to it; `InvalidShape`, before anything is recorded, when its entries do
/// not fit the product or the window does not lie on its rows.
pub fn loraLinear(self: *const Backend, matrix: cpu.Matrix) error{InvalidShape}!?LinearSite {
    const lg = self.lora orelse return null;
    const at = @intFromPtr(matrix.bytes.ptr);
    const base = if (lg.by_ptr.contains(at)) at else blk: {
        const ref = matrix.lora orelse return null;
        break :blk lg.by_entries.get(@intFromPtr(ref.entries.ptr)) orelse return null;
    };
    const entries = lg.by_ptr.get(base) orelse return null;
    if (matrix.rows == 0 or matrix.bytes.len % matrix.rows != 0 or at < base) return error.InvalidShape;
    const stride = matrix.bytes.len / matrix.rows;
    if ((at - base) % stride != 0) return error.InvalidShape;
    const row = (at - base) / stride;
    const out_dim: usize = entries[0].out_dim;
    if (out_dim == 0) return error.InvalidShape;
    const expert = std.math.cast(u32, row / out_dim) orelse return error.InvalidShape;
    const site: LinearSite = .{ .entries = entries, .expert = expert, .base_row = row % out_dim };
    if (matrix.lora) |ref| if (entries[0].kind == .expert_matrix and ref.expert != expert) return error.InvalidShape;
    try checkLinear(site, matrix.columns, matrix.rows);
    return site;
}

fn checkLinear(site: LinearSite, in_dim: usize, out_dim: usize) error{InvalidShape}!void {
    for (site.entries) |e| {
        const experts: usize = if (e.kind == .expert_matrix) e.experts else 1;
        if (e.in_dim != in_dim or site.expert >= experts or site.base_row + out_dim > e.out_dim) return error.InvalidShape;
    }
}

const ARowsParams = extern struct { in_dim: u32, rank: u32, rows: u32, in_stride: u32, row_offset: u32 };
const BAddRowsParams = extern struct { out_dim: u32, rank: u32, rows: u32, out_stride: u32, row_offset: u32, scale_bits: u32 };

/// Adds `site`'s deltas to `tokens` output rows of a product over a 2-D
/// matrix of `in_dim` columns and `out_dim` rows: input rows `in_stride`
/// floats apart, output rows `out_stride`. A `.matrix` (or one expert's)
/// entry adds `scale · B·(A·x)`, a tied embedding `scale · A·(Bᵀ·x)`, in
/// entry order; scale zero adds nothing.
pub fn applyLoraLinear(self: *Backend, site: LinearSite, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, tokens: usize, in_dim: usize, out_dim: usize) !void {
    const lg = self.lora orelse return error.InvalidShape;
    if (tokens == 0 or in_dim == 0 or out_dim == 0 or in_stride < in_dim or out_stride < out_dim) return error.InvalidShape;
    if (input.len < ((tokens - 1) * in_stride + in_dim) * 4 or output.len < ((tokens - 1) * out_stride + out_dim) * 4) return error.InvalidShape;
    if (input.offset % 4 != 0 or output.offset % 4 != 0) return error.InvalidShape;
    try checkLinear(site, in_dim, out_dim);
    const in32 = std.math.cast(u32, in_dim) orelse return error.InvalidShape;
    const out32 = std.math.cast(u32, out_dim) orelse return error.InvalidShape;
    const in_stride32 = std.math.cast(u32, in_stride) orelse return error.InvalidShape;
    const out_stride32 = std.math.cast(u32, out_stride) orelse return error.InvalidShape;
    _ = std.math.cast(u32, tokens) orelse return error.InvalidShape;
    for (site.entries) |e| {
        if (e.scale == 0) continue;
        const rank: usize = e.rank;
        const per_a = rank * in_dim * 4;
        const per_b = @as(usize, e.out_dim) * rank * 4;
        // `down` is `[rank][in_dim]`, `up` the window's `[out_dim][rank]`.
        const down = if (e.kind == .embedding) (e.b_t orelse return error.InvalidShape) else e.a.slice(site.expert * per_a, per_a);
        const full_up = if (e.kind == .embedding) e.a else e.b.slice(site.expert * per_b, per_b);
        const up = full_up.slice(site.base_row * rank * 4, out_dim * rank * 4);
        const chunk = @max(1, lg.scratch_floats / rank);
        var first: usize = 0;
        while (first < tokens) : (first += chunk) {
            const n = @min(chunk, tokens - first);
            const ap: ARowsParams = .{ .in_dim = in32, .rank = e.rank, .rows = @intCast(n), .in_stride = in_stride32, .row_offset = @intCast(first) };
            try self.dispatch2(.lora_a_rows, &.{ down, input, lg.scratch }, ap, @intCast(@divCeil(rank, 4)), @intCast(n), 128);
            const bp: BAddRowsParams = .{ .out_dim = out32, .rank = e.rank, .rows = @intCast(n), .out_stride = out_stride32, .row_offset = @intCast(first), .scale_bits = @bitCast(e.scale) };
            try self.dispatch2(.lora_b_add_rows, &.{ up, lg.scratch, output }, bp, @intCast(@divCeil(out_dim, 256)), @intCast(n), 256);
        }
    }
}

const EmbedAddParams = extern struct { hidden: u32, rank: u32, token: u32, scale_bits: u32 };

/// Checks that `entries` can add to row `token` of a `hidden`-wide
/// embedding lookup: tied embeddings only (`lora.addRow`'s other kind is no
/// lookup table's).
pub fn checkLoraEmbed(entries: []const GpuEntry, token: u32, hidden: usize) error{InvalidShape}!void {
    for (entries) |e| {
        if (e.kind != .embedding or e.in_dim != hidden or token >= e.out_dim) return error.InvalidShape;
    }
}

/// Adds every entry's row `token` of `scale · A·Bᵀ` to the looked-up
/// embedding row in `output` (`hidden` floats).
pub fn applyLoraEmbed(self: *Backend, entries: []const GpuEntry, token: u32, output: Buffer, hidden: usize) !void {
    try checkLoraEmbed(entries, token, hidden);
    if (hidden == 0 or output.len < hidden * 4 or output.offset % 4 != 0) return error.InvalidShape;
    const hidden32 = std.math.cast(u32, hidden) orelse return error.InvalidShape;
    for (entries) |e| {
        if (e.scale == 0) continue;
        const p: EmbedAddParams = .{ .hidden = hidden32, .rank = e.rank, .token = token, .scale_bits = @bitCast(e.scale) };
        try self.dispatch(.lora_embed_add, &.{ e.a, e.b, output }, p, Backend.perElement(hidden), 256, .{});
    }
}

/// Where `expertLists` keeps the grouped slot ids and their experts.
pub const ExpertLists = struct { rows_at: u32, pos_experts_at: u32 };

/// One gathered expert projection's operands, as its encoder took them:
/// slot `s` reads input row `slot / in_group` and writes output row `slot`,
/// slot and expert direct (`indices[s]`) or from `lists`.
pub const ExpertsLora = struct {
    indices: Buffer,
    /// One factor per expert on the base product, applied here (`cpu.experts.Ffn`).
    base_scale: ?Buffer = null,
    slots: usize,
    input: Buffer,
    in_stride: usize,
    in_group: usize = 1,
    output: Buffer,
    out_stride: usize,
    experts: usize,
    in_dim: usize,
    out_dim: usize,
    lists: ?ExpertLists = null,
};

/// Checks `entries` and the operands of `spec` before anything is recorded.
pub fn checkLoraExperts(entries: []const GpuEntry, spec: ExpertsLora) error{InvalidShape}!void {
    for (entries) |e| {
        if (e.kind != .expert_matrix or e.in_dim != spec.in_dim or e.out_dim != spec.out_dim or e.experts != spec.experts) return error.InvalidShape;
    }
    if (spec.slots == 0 or spec.in_group == 0 or spec.experts == 0 or spec.in_dim == 0 or spec.out_dim == 0) return error.InvalidShape;
    if (spec.out_stride < spec.out_dim or (spec.in_stride != 0 and spec.in_stride < spec.in_dim)) return error.InvalidShape;
    const words = if (spec.lists) |l| @as(usize, @max(l.rows_at, l.pos_experts_at)) + spec.slots else spec.slots;
    if (spec.indices.len < words * 4 or spec.indices.offset % 4 != 0) return error.InvalidShape;
    if (spec.input.len < ((spec.slots - 1) / spec.in_group * spec.in_stride + spec.in_dim) * 4 or spec.input.offset % 4 != 0) return error.InvalidShape;
    if (spec.output.len < ((spec.slots - 1) * spec.out_stride + spec.out_dim) * 4 or spec.output.offset % 4 != 0) return error.InvalidShape;
    if (spec.base_scale) |sc| if (sc.len < spec.experts * 4 or sc.offset % 4 != 0) return error.InvalidShape;
    for ([_]usize{ spec.slots, spec.in_stride, spec.in_group, spec.out_stride, spec.experts, spec.in_dim, spec.out_dim }) |n| {
        if (n > std.math.maxInt(u32)) return error.InvalidShape;
    }
}

const ExpertsAParams = extern struct { in_dim: u32, rank: u32, slots: u32, in_stride: u32, in_group: u32, slot_offset: u32, rows_at: u32, pos_experts_at: u32, lists: u32, experts: u32 };
const ExpertsBAddParams = extern struct { out_dim: u32, rank: u32, slots: u32, out_stride: u32, slot_offset: u32, rows_at: u32, pos_experts_at: u32, lists: u32, has_base_scale: u32, scale_bits: u32, experts: u32 };

/// Each slot's output of a gathered projection becomes
/// `base_scale[e]·y + Σ scale_k·B_k[e]·(A_k[e]·x)`: the per-expert scale
/// multiplies the base product once (with the first entry, or alone
/// without entries) and never a delta. Entries at scale zero add nothing.
pub fn applyLoraExperts(self: *Backend, entries: []const GpuEntry, spec: ExpertsLora) !void {
    try checkLoraExperts(entries, spec);
    const lists = spec.lists orelse ExpertLists{ .rows_at = 0, .pos_experts_at = 0 };
    var bp: ExpertsBAddParams = .{
        .out_dim = @intCast(spec.out_dim),
        .rank = 0,
        .slots = 0,
        .out_stride = @intCast(spec.out_stride),
        .slot_offset = 0,
        .rows_at = lists.rows_at,
        .pos_experts_at = lists.pos_experts_at,
        .lists = @intFromBool(spec.lists != null),
        .has_base_scale = 0,
        .scale_bits = 0,
        .experts = @intCast(spec.experts),
    };
    const out_groups: u32 = @intCast(@divCeil(spec.out_dim, 256));
    if (entries.len == 0) {
        const scale = spec.base_scale orelse return;
        // Scale zero reads neither factor: the output stands in for both.
        bp.slots = @intCast(spec.slots);
        bp.has_base_scale = 1;
        try self.dispatch2(.lora_experts_b_add, &.{ spec.output, spec.output, spec.output, spec.indices, scale }, bp, out_groups, @intCast(spec.slots), 256);
        return;
    }
    const lg = self.lora orelse return error.InvalidShape;
    for (entries, 0..) |e, i| {
        const apply_scale = i == 0 and spec.base_scale != null;
        if (e.scale == 0 and !apply_scale) continue;
        const rank: usize = e.rank;
        const chunk = if (e.scale == 0) spec.slots else @max(1, lg.scratch_floats / rank);
        var first: usize = 0;
        while (first < spec.slots) : (first += chunk) {
            const n = @min(chunk, spec.slots - first);
            if (e.scale != 0) {
                const ap: ExpertsAParams = .{
                    .in_dim = @intCast(spec.in_dim),
                    .rank = e.rank,
                    .slots = @intCast(n),
                    .in_stride = @intCast(spec.in_stride),
                    .in_group = @intCast(spec.in_group),
                    .slot_offset = @intCast(first),
                    .rows_at = lists.rows_at,
                    .pos_experts_at = lists.pos_experts_at,
                    .lists = @intFromBool(spec.lists != null),
                    .experts = @intCast(spec.experts),
                };
                try self.dispatch2(.lora_experts_a, &.{ e.a, spec.input, lg.scratch, spec.indices }, ap, @intCast(@divCeil(rank, 4)), @intCast(n), 128);
            }
            bp.rank = e.rank;
            bp.slots = @intCast(n);
            bp.slot_offset = @intCast(first);
            bp.has_base_scale = @intFromBool(apply_scale);
            bp.scale_bits = @bitCast(e.scale);
            try self.dispatch2(.lora_experts_b_add, &.{ e.b, lg.scratch, spec.output, spec.indices, spec.base_scale orelse e.b }, bp, out_groups, @intCast(n), 256);
        }
    }
}
