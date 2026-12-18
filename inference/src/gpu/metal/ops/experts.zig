//! Mixture of experts: routing, gathered projections, and combine: the host side of `kernels/experts.metal`. Methods of `Backend`,
//! which `root.zig` aliases so callers write `backend.route(…)`.
const std = @import("std");
const root = @import("../root.zig");
const cpu = @import("../../../cpu/root.zig");
const quant = @import("../../../core/quant/decode.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const Kernel = root.Kernel;
const Precision = root.Precision;
const enabled = root.enabled;
const Shape = @import("../profile.zig").Shape;
const perElement = Backend.perElement;
const simdgroups_per_matvec_group = @import("matvec.zig").simdgroups_per_matvec_group;
const blockAligned = @import("matmul.zig").blockAligned;
const specializedMatvec = Backend.specializedMatvec;

// ----- Mixture of experts: routing, gathered projections, combine. -----

pub const RouteParams = extern struct { experts: u32, k: u32, rows: u32, in_stride: u32 };
/// Bounds of `route`: one logit per thread of the 256-thread group, and
/// the selected-probability scratch (`NU_ROUTE_MAX_K`).
pub const route_max_experts = 256;
pub const route_max_k = 64;
/// For each of `rows` logit rows (`[row][in_stride]`), the `k` experts
/// with the largest logits by (value desc, index asc) into `indices`
/// (`[row][k]` u32) and their softmax probabilities renormalized to sum
/// one into `weights` (`[row][k]` f32): `cpu.experts.route` per row.
pub fn route(self: *Backend, logits: Buffer, experts: usize, k: usize, rows: usize, in_stride: usize, indices: Buffer, weights: Buffer) !void {
    if (experts == 0 or experts > route_max_experts or k == 0 or k > experts or k > route_max_k or rows == 0 or in_stride < experts) return error.InvalidShape;
    if (logits.len < ((rows - 1) * in_stride + experts) * 4 or indices.len < rows * k * 4 or weights.len < rows * k * 4 or indices.offset % 4 != 0 or weights.offset % 4 != 0) return error.InvalidShape;
    const p: RouteParams = .{ .experts = @intCast(experts), .k = @intCast(k), .rows = @intCast(rows), .in_stride = @intCast(in_stride) };
    try self.dispatch(.route, &.{ logits, indices, weights }, p, @intCast(rows), 256, .{});
}

pub const ExpertMatvecParams = extern struct { columns: u32, stride: u32, rows: u32, blocks: u32, encoding: u32, experts: u32, slots: u32, in_stride: u32, out_stride: u32, row_groups: u32, in_group: u32 };
/// Gathered projection: for each slot `s < slots`,
/// `output[s·out_stride + r] = W[indices[s]][r] · input[s·in_stride]`
/// over the expert matrices of `tensor` (`cpu.ExpertMatrix`, experts
/// contiguous). `in_stride` 0 shares one input across the slots.
/// Specialized bodies apply under `matvec`'s alignment rules (the input
/// stride must keep every slot float4-aligned); otherwise the generic
/// decoder. Reads only the selected experts' bytes. An attached adapter's
/// delta of each slot's expert follows the base product.
pub fn matvecExperts(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, indices: Buffer, slots: usize, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize) !void {
    return self.matvecExpertsGroupedScaled(weights, tensor, indices, null, slots, input, in_stride, 1, output, out_stride);
}
/// `matvecExperts` with the base product of each slot multiplied by
/// `base_scale[e]` (one F32 per expert) before an adapter's delta is added:
/// the order `cpu.experts.ffn` gives a per-expert scale and an adapter.
pub fn matvecExpertsScaled(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, indices: Buffer, base_scale: ?Buffer, slots: usize, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize) !void {
    return self.matvecExpertsGroupedScaled(weights, tensor, indices, base_scale, slots, input, in_stride, 1, output, out_stride);
}
/// `matvecExperts` with slot `s` reading input row `s / in_group`: a batch
/// of tokens whose `k` slots each share their token's row (the gate-up
/// projection of a few-row batch, `in_group` = k).
pub fn matvecExpertsGrouped(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, indices: Buffer, slots: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize) !void {
    return self.matvecExpertsGroupedScaled(weights, tensor, indices, null, slots, input, in_stride, in_group, output, out_stride);
}
/// `matvecExpertsGrouped` with `matvecExpertsScaled`'s per-expert scale.
pub fn matvecExpertsGroupedScaled(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, indices: Buffer, base_scale: ?Buffer, slots: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize) !void {
    if (in_group == 0 or in_group > slots) return error.InvalidShape;
    const per_expert = tensor.expertBytes() catch return error.InvalidShape;
    const stride = per_expert / tensor.rows;
    if (tensor.columns % 16 != 0 or tensor.rows > std.math.maxInt(u32) / 4 or tensor.experts > std.math.maxInt(u32)) return error.InvalidShape;
    if (slots == 0 or slots > std.math.maxInt(u16) or out_stride < tensor.rows or (in_stride != 0 and in_stride < tensor.columns) or in_stride % 4 != 0) return error.InvalidShape;
    if (weights.len < tensor.bytes.len or indices.len < slots * 4 or indices.offset % 4 != 0) return error.InvalidShape;
    if (input.len < ((slots - 1) / in_group * in_stride + tensor.columns) * 4 or output.len < ((slots - 1) * out_stride + tensor.rows) * 4 or output.offset % 4 != 0) return error.InvalidShape;
    const specialized = !self.generic_only and specializedMatvec(tensor.encoding, weights.offset, stride, input.offset) != null;
    const kernel = if (specialized) expertMatvecKernel(tensor.encoding, tensor.columns) else Kernel.matvec_experts;
    const row_groups = @divCeil(tensor.rows, expertMatvecRows(kernel));
    const p: ExpertMatvecParams = .{
        .columns = @intCast(tensor.columns),
        .stride = std.math.cast(u32, stride) orelse return error.InvalidShape,
        .rows = @intCast(tensor.rows),
        .blocks = @intCast(tensor.columns / 256),
        .encoding = tensor.encoding | (if (specialized) @as(u32, 0) else 0x80000000),
        .experts = @intCast(tensor.experts),
        .slots = @intCast(slots),
        .in_stride = @intCast(in_stride),
        .out_stride = std.math.cast(u32, out_stride) orelse return error.InvalidShape,
        .row_groups = @intCast(row_groups),
        .in_group = @intCast(in_group),
    };
    // The bytes that bound the dispatch are the selected experts', read once each;
    // the row label saturates rather than refusing work it only describes.
    const shape: Shape = .{ .encoding = tensor.encoding, .rows = std.math.lossyCast(u32, tensor.rows * slots), .columns = @intCast(tensor.columns), .bytes = @as(u64, per_expert) * slots };
    const adapted = self.loraFor(tensor.bytes.ptr);
    const delta: Backend.ExpertsLora = .{ .indices = indices, .base_scale = base_scale, .slots = slots, .input = input, .in_stride = in_stride, .in_group = in_group, .output = output, .out_stride = out_stride, .experts = tensor.experts, .in_dim = tensor.columns, .out_dim = tensor.rows };
    if (adapted != null or base_scale != null) try Backend.checkLoraExperts(adapted orelse &.{}, delta);
    try self.dispatch(kernel, &.{ weights, input, output, indices }, p, @intCast(slots * row_groups), 32 * simdgroups_per_matvec_group, shape);
    if (adapted != null or base_scale != null) try self.applyLoraExperts(adapted orelse &.{}, delta);
}

/// The gathered-matvec kernel for an `encoding` whose specialized body
/// applies: a dedicated kernel where one exists, the narrow geometry on
/// rows where the wide one would idle lanes (NVFP4 and Q8_0 below 2,048
/// columns; the K-quants below four 256-value blocks), else the segment
/// switch of `nu_matvec_experts`.
pub fn expertMatvecKernel(encoding: u32, columns: usize) Kernel {
    return switch (encoding) {
        40 => if (columns < 2048) .matvec_experts_nvfp4_8 else .matvec_experts_nvfp4,
        8 => if (columns < 2048) .matvec_experts_q8_0_16 else .matvec_experts_q8_0,
        12 => if (columns < 1024) .matvec_experts_q4_k_8 else .matvec_experts_q4_k,
        13 => if (columns < 1024) .matvec_experts_q5_k_8 else .matvec_experts_q5_k,
        14 => if (columns < 1024) .matvec_experts_q6_k_8 else .matvec_experts_q6_k,
        else => .matvec_experts,
    };
}
/// Output rows one 128-thread group of `kernel` covers.
fn expertMatvecRows(kernel: Kernel) usize {
    return switch (kernel) {
        .matvec_experts_nvfp4_8, .matvec_experts_q8_0_16 => 32,
        .matvec_experts_q4_k_8, .matvec_experts_q5_k_8, .matvec_experts_q6_k_8 => 64,
        else => 16,
    };
}

pub const ExpertSituParams = extern struct { columns: u32, stride: u32, ff: u32, experts: u32, slots: u32, in_stride: u32, out_stride: u32, row_groups: u32, in_group: u32, flags: u32, beta: f32, linear_beta: f32 };
/// Fused gathered gate-up projection + optional per-expert scale + SITU
/// activation for NVFP4 (40) and Q8_0 (8) expert tensors. Returns `false`
/// (nothing recorded) when `generic_only`, an attached adapter, or
/// alignment/encoding requires the unfused `matvecExperts` + `situMulRows`
/// path.
pub fn matvecExpertsSitu(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, indices: Buffer, scales: ?Buffer, slots: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize, beta: f32, linear_beta: f32) !bool {
    if (self.hasLora(tensor.bytes.ptr)) return false;
    if (self.generic_only or (tensor.encoding != 40 and tensor.encoding != 8)) return false;
    if (in_group == 0 or in_group > slots or tensor.rows == 0 or tensor.rows % 2 != 0) return error.InvalidShape;
    const per_expert = tensor.expertBytes() catch return error.InvalidShape;
    const stride = per_expert / tensor.rows;
    if (specializedMatvec(tensor.encoding, weights.offset, stride, input.offset) == null) return false;
    const ff = tensor.rows / 2;
    if (tensor.columns % 16 != 0 or tensor.rows > std.math.maxInt(u32) / 4 or tensor.experts > std.math.maxInt(u32)) return error.InvalidShape;
    if (slots == 0 or slots > std.math.maxInt(u16) or out_stride < ff or (in_stride != 0 and in_stride < tensor.columns) or in_stride % 4 != 0) return error.InvalidShape;
    if (!std.math.isFinite(beta) or beta <= 0 or !std.math.isFinite(linear_beta) or linear_beta <= 0) return error.InvalidShape;
    if (weights.len < tensor.bytes.len or indices.len < slots * 4 or indices.offset % 4 != 0) return error.InvalidShape;
    if (input.len < ((slots - 1) / in_group * in_stride + tensor.columns) * 4 or output.len < ((slots - 1) * out_stride + ff) * 4 or output.offset % 4 != 0) return error.InvalidShape;
    if (scales) |sc| if (sc.len < tensor.experts * 4 or sc.offset % 4 != 0) return error.InvalidShape;
    const row_groups = @divCeil(ff, 8);
    const p: ExpertSituParams = .{
        .columns = @intCast(tensor.columns),
        .stride = std.math.cast(u32, stride) orelse return error.InvalidShape,
        .ff = @intCast(ff),
        .experts = @intCast(tensor.experts),
        .slots = @intCast(slots),
        .in_stride = @intCast(in_stride),
        .out_stride = std.math.cast(u32, out_stride) orelse return error.InvalidShape,
        .row_groups = @intCast(row_groups),
        .in_group = @intCast(in_group),
        .flags = if (scales != null) 1 else 0,
        .beta = beta,
        .linear_beta = linear_beta,
    };
    const kernel: Kernel = if (tensor.encoding == 40) .matvec_experts_nvfp4_situ else .matvec_experts_q8_0_situ;
    const shape: Shape = .{ .encoding = tensor.encoding, .rows = std.math.lossyCast(u32, tensor.rows * slots), .columns = @intCast(tensor.columns), .bytes = @as(u64, per_expert) * slots };
    try self.dispatch(kernel, &.{ weights, input, output, indices, scales orelse input }, p, @intCast(slots * row_groups), 32 * simdgroups_per_matvec_group, shape);
    return true;
}

pub const ExpertDistinctParams = extern struct {
    columns: u32,
    stride: u32,
    rows: u32,
    experts: u32,
    in_stride: u32,
    out_stride: u32,
    row_groups: u32,
    in_group: u32,
    flags: u32,
    tiles_at: u32,
    rows_at: u32,
    beta: f32,
    linear_beta: f32,
};
/// Per-distinct-expert fused gate-up + optional per-expert scale + SITU over
/// `lists` built by `expertLists` for NVFP4 (40) and Q8_0 (8) expert tensors.
/// Reads each active expert's weights once across all tokens sharing it.
/// Returns `false` (nothing recorded) when `generic_only`, an attached
/// adapter, or encoding/alignment requires the unfused path.
pub fn matvecExpertsDistinctSitu(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, scales: ?Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize, beta: f32, linear_beta: f32) !bool {
    if (self.hasLora(tensor.bytes.ptr)) return false;
    if (self.generic_only or (tensor.encoding != 40 and tensor.encoding != 8)) return false;
    if (rows == 0 or k == 0 or in_group == 0 or tensor.rows == 0 or tensor.rows % 2 != 0) return error.InvalidShape;
    const slots = std.math.mul(usize, rows, k) catch return error.InvalidShape;
    if (in_group > slots) return error.InvalidShape;
    const per_expert = tensor.expertBytes() catch return error.InvalidShape;
    const stride = per_expert / tensor.rows;
    if (specializedMatvec(tensor.encoding, weights.offset, stride, input.offset) == null) return false;
    const ff = tensor.rows / 2;
    if (tensor.columns % 16 != 0 or tensor.rows > std.math.maxInt(u32) / 4 or tensor.experts > route_max_experts) return error.InvalidShape;
    if (out_stride < ff or in_stride < tensor.columns or in_stride % 4 != 0) return error.InvalidShape;
    if (!std.math.isFinite(beta) or beta <= 0 or !std.math.isFinite(linear_beta) or linear_beta <= 0) return error.InvalidShape;
    const layout = expertListsLayout(slots, tensor.experts);
    if (weights.len < tensor.bytes.len or lists.len < layout.words * 4 or lists.offset % 4 != 0) return error.InvalidShape;
    if (input.len < ((slots - 1) / in_group * in_stride + tensor.columns) * 4 or output.len < ((slots - 1) * out_stride + ff) * 4 or output.offset % 4 != 0) return error.InvalidShape;
    if (scales) |sc| if (sc.len < tensor.experts * 4 or sc.offset % 4 != 0) return error.InvalidShape;
    const row_groups = @divCeil(ff, if (tensor.encoding == 40) @as(usize, 8) else 4);
    const max_tiles = @min(slots, expertTileBound(slots, tensor.experts));
    const p: ExpertDistinctParams = .{
        .columns = @intCast(tensor.columns),
        .stride = std.math.cast(u32, stride) orelse return error.InvalidShape,
        .rows = @intCast(ff),
        .experts = @intCast(tensor.experts),
        .in_stride = @intCast(in_stride),
        .out_stride = std.math.cast(u32, out_stride) orelse return error.InvalidShape,
        .row_groups = @intCast(row_groups),
        .in_group = @intCast(in_group),
        .flags = if (scales != null) 1 else 0,
        .tiles_at = @intCast(layout.tiles_at),
        .rows_at = @intCast(layout.rows_at),
        .beta = beta,
        .linear_beta = linear_beta,
    };
    const kernel: Kernel = if (tensor.encoding == 40) .matvec_experts_distinct_nvfp4_situ else .matvec_experts_distinct_q8_0_situ;
    const shape: Shape = .{ .encoding = tensor.encoding, .rows = std.math.lossyCast(u32, tensor.rows * max_tiles), .columns = @intCast(tensor.columns), .bytes = @as(u64, per_expert) * max_tiles };
    try self.dispatch(kernel, &.{ weights, input, output, lists, scales orelse input }, p, @intCast(max_tiles * row_groups), 32 * simdgroups_per_matvec_group, shape);
    return true;
}

/// Per-distinct-expert projection over `lists` built by `expertLists` for NVFP4
/// (40) and Q8_0 (8) expert tensors (8 lanes/row NVFP4, 16 lanes/row Q8_0).
/// Returns `false` when `generic_only`, an attached adapter, or
/// encoding/alignment requires fallback.
pub fn matvecExpertsDistinct(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize) !bool {
    if (self.hasLora(tensor.bytes.ptr)) return false;
    if (self.generic_only or (tensor.encoding != 40 and tensor.encoding != 8)) return false;
    if (rows == 0 or k == 0 or in_group == 0) return error.InvalidShape;
    const slots = std.math.mul(usize, rows, k) catch return error.InvalidShape;
    if (in_group > slots) return error.InvalidShape;
    const per_expert = tensor.expertBytes() catch return error.InvalidShape;
    const stride = per_expert / tensor.rows;
    if (specializedMatvec(tensor.encoding, weights.offset, stride, input.offset) == null) return false;
    if (tensor.columns % 16 != 0 or tensor.rows > std.math.maxInt(u32) / 4 or tensor.experts > route_max_experts) return error.InvalidShape;
    if (out_stride < tensor.rows or in_stride < tensor.columns or in_stride % 4 != 0) return error.InvalidShape;
    const layout = expertListsLayout(slots, tensor.experts);
    if (weights.len < tensor.bytes.len or lists.len < layout.words * 4 or lists.offset % 4 != 0) return error.InvalidShape;
    if (input.len < ((slots - 1) / in_group * in_stride + tensor.columns) * 4 or output.len < ((slots - 1) * out_stride + tensor.rows) * 4 or output.offset % 4 != 0) return error.InvalidShape;
    const rows_per_group: usize = if (tensor.encoding == 40) 32 else 8;
    const row_groups = @divCeil(tensor.rows, rows_per_group);
    const max_tiles = @min(slots, expertTileBound(slots, tensor.experts));
    const p: ExpertDistinctParams = .{
        .columns = @intCast(tensor.columns),
        .stride = std.math.cast(u32, stride) orelse return error.InvalidShape,
        .rows = @intCast(tensor.rows),
        .experts = @intCast(tensor.experts),
        .in_stride = @intCast(in_stride),
        .out_stride = std.math.cast(u32, out_stride) orelse return error.InvalidShape,
        .row_groups = @intCast(row_groups),
        .in_group = @intCast(in_group),
        .flags = 0,
        .tiles_at = @intCast(layout.tiles_at),
        .rows_at = @intCast(layout.rows_at),
        .beta = 1,
        .linear_beta = 1,
    };
    const kernel: Kernel = if (tensor.encoding == 40) .matvec_experts_distinct_nvfp4_8 else .matvec_experts_distinct_q8_0_16;
    const shape: Shape = .{ .encoding = tensor.encoding, .rows = std.math.lossyCast(u32, tensor.rows * max_tiles), .columns = @intCast(tensor.columns), .bytes = @as(u64, per_expert) * max_tiles };
    try self.dispatch(kernel, &.{ weights, input, output, lists }, p, @intCast(max_tiles * row_groups), 32 * simdgroups_per_matvec_group, shape);
    return true;
}

pub const CombineConvAddParams = extern struct { columns: u32, slots: u32, in_stride: u32, experts: u32, taps: u32, flags: u32, root: f32 };
/// Single-token fused FFN tail: `combineExperts` + static `shortConvolution` +
/// in-place history shift + residual `add` into `cur`.
pub fn combineConvAdd(self: *Backend, values: Buffer, weights: Buffer, indices: Buffer, scales: ?Buffer, history: Buffer, conv_weights: Buffer, cur: Buffer, columns: usize, slots: usize, in_stride: usize, experts: usize, taps: usize) !void {
    if (columns == 0 or slots == 0 or experts == 0 or in_stride < columns or taps < 2 or taps > 32) return error.InvalidShape;
    if (values.len < ((slots - 1) * in_stride + columns) * 4 or weights.len < slots * 4 or indices.len < slots * 4 or indices.offset % 4 != 0) return error.InvalidShape;
    if (history.len < columns * (taps - 1) * 4 or conv_weights.len < columns * taps * 4 or cur.len < columns * 4) return error.InvalidShape;
    if (scales) |sc| if (sc.len < experts * 4) return error.InvalidShape;
    const p: CombineConvAddParams = .{
        .columns = @intCast(columns),
        .slots = @intCast(slots),
        .in_stride = @intCast(in_stride),
        .experts = @intCast(experts),
        .taps = @intCast(taps),
        .flags = if (scales != null) 1 else 0,
        .root = @floatCast(@sqrt(@as(f64, @floatFromInt(taps + 1)))),
    };
    try self.dispatch(.combine_conv_add, &.{ values, weights, indices, scales orelse weights, history, conv_weights, cur }, p, perElement(columns), 256, .{});
}

pub const CombineParams = extern struct { columns: u32, slots: u32, rows: u32, in_stride: u32, out_stride: u32, experts: u32, flags: u32 };
pub const CombineShape = struct { columns: usize, slots: usize, rows: usize = 1, experts: usize, in_stride: usize, out_stride: usize };
/// `output[row][c] = Σ_s weights[row][s] · scale[indices[row][s]] · values[row·slots + s][c]`
/// (the scale factor only when `scales` is given): the weighted sum of
/// the slots' down projections into one row per token.
pub fn combineExperts(self: *Backend, values: Buffer, weights: Buffer, indices: Buffer, scales: ?Buffer, output: Buffer, s: CombineShape) !void {
    if (s.columns == 0 or s.slots == 0 or s.rows == 0 or s.experts == 0 or s.in_stride < s.columns or s.out_stride < s.columns) return error.InvalidShape;
    const slot_rows = s.rows * s.slots;
    if (values.len < ((slot_rows - 1) * s.in_stride + s.columns) * 4 or weights.len < slot_rows * 4 or indices.len < slot_rows * 4 or indices.offset % 4 != 0) return error.InvalidShape;
    if (output.len < ((s.rows - 1) * s.out_stride + s.columns) * 4) return error.InvalidShape;
    if (scales) |sc| if (sc.len < s.experts * 4) return error.InvalidShape;
    const vec4 = s.columns % 4 == 0 and s.in_stride % 4 == 0 and s.out_stride % 4 == 0 and values.offset % 16 == 0 and output.offset % 16 == 0;
    const flags: u32 = (if (scales != null) @as(u32, 1) else 0) | (if (vec4) @as(u32, 2) else 0);
    const units = if (vec4) s.columns / 4 else s.columns;
    const p: CombineParams = .{ .columns = @intCast(s.columns), .slots = @intCast(s.slots), .rows = @intCast(s.rows), .in_stride = @intCast(s.in_stride), .out_stride = @intCast(s.out_stride), .experts = @intCast(s.experts), .flags = flags };
    try self.dispatch2(.combine_experts, &.{ values, weights, indices, scales orelse weights, output }, p, perElement(units), @intCast(s.rows), 256);
}

pub const SharedExpertParams = extern struct { width: u32, rows: u32, in_stride: u32, stride: u32 };
/// A gated shared expert's add over `rows` rows of `width`:
/// `x[r] += sigmoid(gate · input[r]) · y[r]`, `gate` a `width`-float
/// vector, `input` rows at `in_stride`, `x` and `y` at `stride`.
pub fn sharedExpertAdd(self: *Backend, x: Buffer, y: Buffer, gate: Buffer, input: Buffer, width: usize, rows: usize, in_stride: usize, stride: usize) !void {
    if (width == 0 or rows == 0 or in_stride < width or stride < width or gate.len < width * 4) return error.InvalidShape;
    const span = ((rows - 1) * stride + width) * 4;
    if (x.len < span or y.len < span or input.len < ((rows - 1) * in_stride + width) * 4 or Buffer.overlaps(x, span, y, span)) return error.InvalidShape;
    const p: SharedExpertParams = .{ .width = @intCast(width), .rows = @intCast(rows), .in_stride = @intCast(in_stride), .stride = @intCast(stride) };
    try self.dispatch(.shared_expert_add, &.{ x, y, gate, input }, p, @intCast(rows), 256, .{});
}

pub const GeluRowsParams = extern struct { width: u32, rows: u32, gate_stride: u32, up_stride: u32, out_stride: u32 };
/// `output[r][i] = gelu(gate[r][i]) · up[r][i]` over `rows` strided rows
/// of `width`; with a fused gate-up row, `up` is the gate buffer sliced
/// at the up half. The output must not overlap the inputs.
pub fn geluMulRows(self: *Backend, gate: Buffer, up: Buffer, output: Buffer, width: usize, rows: usize, gate_stride: usize, up_stride: usize, out_stride: usize) !void {
    if (width == 0 or rows == 0 or gate_stride < width or up_stride < width or out_stride < width) return error.InvalidShape;
    if (gate.len < ((rows - 1) * gate_stride + width) * 4 or up.len < ((rows - 1) * up_stride + width) * 4 or output.len < ((rows - 1) * out_stride + width) * 4) return error.InvalidShape;
    const out_len = ((rows - 1) * out_stride + width) * 4;
    if (Buffer.overlaps(output, out_len, gate, ((rows - 1) * gate_stride + width) * 4) or Buffer.overlaps(output, out_len, up, ((rows - 1) * up_stride + width) * 4)) return error.InvalidShape;
    const p: GeluRowsParams = .{ .width = @intCast(width), .rows = @intCast(rows), .gate_stride = @intCast(gate_stride), .up_stride = @intCast(up_stride), .out_stride = @intCast(out_stride) };
    try self.dispatch(.gelu_mul_rows, &.{ gate, up, output }, p, perElement(width * rows), 256, .{});
}

// Prefill: the chunk's slot rows grouped by expert, then gathered tiles.

pub const ExpertListsParams = extern struct {
    experts: u32,
    n: u32,
    max_tiles: u32,
    rows_at: u32,
    pos_experts_at: u32,
    counts_at: u32,
    tiles64_at: u32,
    max_tiles64: u32,
    tiles32s_at: u32,
    max_tiles32s: u32,
    tiles16s_at: u32,
    max_tiles16s: u32,
};
/// Slot rows per generic gathered tile; the tile bound below counts them.
pub const expert_tile = 32;
/// Tiles the generic 32-row list of `n` slot rows over `experts` can hold at
/// most: Σ ceil(count/32) ≤ n/32 + experts.
pub fn expertTileBound(n: usize, experts: usize) usize {
    return @divCeil(n, expert_tile) + experts;
}
/// Words of the lists buffer: [0] tile32 count, [1] n, [2..2+experts] prefix
/// offsets, [tiles_at..) generic 32-row tiles, [rows_at..) grouped slot ids,
/// [pos_experts_at..) expert id per grouped position, [counts_at..+3) tile
/// counts for the specialized 64 / 32 / 16 buckets, and their tile tables.
pub const ExpertListsLayout = struct {
    tiles_at: usize,
    rows_at: usize,
    pos_experts_at: usize,
    counts_at: usize,
    tiles64_at: usize,
    max_tiles64: usize,
    tiles32s_at: usize,
    max_tiles32s: usize,
    tiles16s_at: usize,
    max_tiles16s: usize,
    words: usize,
};
pub fn expertListsLayout(n: usize, experts: usize) ExpertListsLayout {
    const tiles_at = experts + 3;
    const rows_at = tiles_at + 3 * expertTileBound(n, experts);
    const pos_experts_at = rows_at + n;
    const counts_at = pos_experts_at + n;
    const max_tiles64 = n / 49;
    const max_tiles32s = @min(experts, n / 17);
    const max_tiles16s = @min(experts, n);
    const tiles64_at = counts_at + 3;
    const tiles32s_at = tiles64_at + 3 * max_tiles64;
    const tiles16s_at = tiles32s_at + 3 * max_tiles32s;
    const words = tiles16s_at + 3 * max_tiles16s;
    return .{
        .tiles_at = tiles_at,
        .rows_at = rows_at,
        .pos_experts_at = pos_experts_at,
        .counts_at = counts_at,
        .tiles64_at = tiles64_at,
        .max_tiles64 = max_tiles64,
        .tiles32s_at = tiles32s_at,
        .max_tiles32s = max_tiles32s,
        .tiles16s_at = tiles16s_at,
        .max_tiles16s = max_tiles16s,
        .words = words,
    };
}
/// Groups the `rows · k` slot rows of `indices` (`[row][k]`, as `route`
/// writes them) by expert into `lists` (`expertListsLayout(rows · k,
/// experts).words` u32, layout above) for `matmulExperts`. One
/// threadgroup; at most 256 experts.
pub fn expertLists(self: *Backend, indices: Buffer, rows: usize, k: usize, experts: usize, lists: Buffer) !void {
    if (rows == 0 or k == 0 or experts == 0 or experts > route_max_experts) return error.InvalidShape;
    const n = std.math.mul(usize, rows, k) catch return error.InvalidShape;
    if (n > std.math.maxInt(u32) / 4) return error.InvalidShape;
    const layout = expertListsLayout(n, experts);
    if (indices.len < n * 4 or indices.offset % 4 != 0 or lists.len < layout.words * 4 or lists.offset % 4 != 0) return error.InvalidShape;
    const p: ExpertListsParams = .{
        .experts = @intCast(experts),
        .n = @intCast(n),
        .max_tiles = @intCast(expertTileBound(n, experts)),
        .rows_at = @intCast(layout.rows_at),
        .pos_experts_at = @intCast(layout.pos_experts_at),
        .counts_at = @intCast(layout.counts_at),
        .tiles64_at = @intCast(layout.tiles64_at),
        .max_tiles64 = @intCast(layout.max_tiles64),
        .tiles32s_at = @intCast(layout.tiles32s_at),
        .max_tiles32s = @intCast(layout.max_tiles32s),
        .tiles16s_at = @intCast(layout.tiles16s_at),
        .max_tiles16s = @intCast(layout.max_tiles16s),
    };
    try self.dispatch(.expert_lists, &.{ indices, lists }, p, 1, 256, .{});
}

pub const MatmulExpertsParams = extern struct { columns: u32, encoding: u32, stride: u32, rows: u32, in_stride: u32, out_stride: u32, row_tiles: u32, experts: u32, in_group: u32, count_at: u32, tiles_at: u32, rows_at: u32, flags: u32 };
/// Expert-order layout flags for `matmulExpertsMode`.
pub const ExpertMatmulMode = struct {
    /// Write outputs contiguously in expert-list order (`first + j`) instead of
    /// scattering to `row_list[j]`.
    contiguous_out: bool = false,
    /// Read inputs contiguously in expert-list order (`first + r`) as F16
    /// (`half`) instead of gathering F32 via `row_list[r] / in_group`.
    half_contiguous_in: bool = false,
};
/// Whether `tensor` at `weights` qualifies for the specialized half expert
/// tiles (64×64 / 64×32 / 64×16) and their expert-order modes, which an
/// attached adapter rules out.
pub fn matmulExpertsSpecialized(self: *const Backend, weights: Buffer, tensor: cpu.ExpertMatrix) bool {
    if (self.generic_only or self.hasLora(tensor.bytes.ptr)) return false;
    const per_expert = tensor.expertBytes() catch return false;
    const stride = per_expert / tensor.rows;
    return expertHalfTiles(tensor.encoding) != null and blockAligned(tensor.encoding, weights.offset, stride);
}
/// The 64-, 32-, and 16-row-bucket half tiles of `matmulExpertsMode`.
const ExpertTiles = struct { k64: Kernel, k32: Kernel, k16: Kernel };
fn expertHalfTiles(encoding: u32) ?ExpertTiles {
    return switch (encoding) {
        2 => .{ .k64 = .matmul_experts_q4_0_64, .k32 = .matmul_experts_q4_0, .k16 = .matmul_experts_q4_0_16 },
        8 => .{ .k64 = .matmul_experts_q8_0_64, .k32 = .matmul_experts_q8_0, .k16 = .matmul_experts_q8_0_16 },
        12 => .{ .k64 = .matmul_experts_q4_k_64, .k32 = .matmul_experts_q4_k, .k16 = .matmul_experts_q4_k_16 },
        13 => .{ .k64 = .matmul_experts_q5_k_64, .k32 = .matmul_experts_q5_k, .k16 = .matmul_experts_q5_k_16 },
        14 => .{ .k64 = .matmul_experts_q6_k_64, .k32 = .matmul_experts_q6_k, .k16 = .matmul_experts_q6_k_16 },
        40 => .{ .k64 = .matmul_experts_nvfp4_64, .k32 = .matmul_experts_nvfp4, .k16 = .matmul_experts_nvfp4_16 },
        else => null,
    };
}
/// Gathered projection over the row lists: for each slot row `s` of the
/// chunk (`rows · k` of them, expert `e_s` per the lists),
/// `output[s·out_stride + r] = W[e_s][r] · input[(s / in_group)·in_stride]`.
/// An attached adapter's delta of each slot's expert follows the base product.
pub fn matmulExperts(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize) !void {
    return matmulExpertsModeImpl(self, weights, tensor, lists, null, rows, k, input, in_stride, in_group, output, out_stride, .{});
}
/// `matmulExperts` with `matvecExpertsScaled`'s per-expert scale on the base
/// product, before the delta.
pub fn matmulExpertsScaled(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, base_scale: ?Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize) !void {
    return matmulExpertsModeImpl(self, weights, tensor, lists, base_scale, rows, k, input, in_stride, in_group, output, out_stride, .{});
}
/// `matmulExperts` with optional expert-order contiguous output and/or F16
/// contiguous input (specialized half tiles only, so never on an adapted
/// tensor: `InvalidShape`).
pub fn matmulExpertsMode(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize, mode: ExpertMatmulMode) !void {
    return matmulExpertsModeImpl(self, weights, tensor, lists, null, rows, k, input, in_stride, in_group, output, out_stride, mode);
}
fn matmulExpertsModeImpl(self: *Backend, weights: Buffer, tensor: cpu.ExpertMatrix, lists: Buffer, base_scale: ?Buffer, rows: usize, k: usize, input: Buffer, in_stride: usize, in_group: usize, output: Buffer, out_stride: usize, mode: ExpertMatmulMode) !void {
    const adapted = self.loraFor(tensor.bytes.ptr);
    // The expert-order layouts have no slot rows for a delta to find.
    if ((adapted != null or base_scale != null) and (mode.contiguous_out or mode.half_contiguous_in)) return error.InvalidShape;
    const per_expert = tensor.expertBytes() catch return error.InvalidShape;
    const stride = per_expert / tensor.rows;
    if (tensor.rows % 8 != 0 or tensor.columns % 64 != 0 or tensor.rows > std.math.maxInt(u32) / 4 or tensor.experts > route_max_experts) return error.InvalidShape;
    if (rows == 0 or k == 0 or in_group == 0 or in_stride < tensor.columns or out_stride < tensor.rows) return error.InvalidShape;
    const n = std.math.mul(usize, rows, k) catch return error.InvalidShape;
    if (n > std.math.maxInt(u32) / 4) return error.InvalidShape;
    const layout = expertListsLayout(n, tensor.experts);
    const input_rows = if (mode.half_contiguous_in) n else @divCeil(n, in_group);
    const in_elem: usize = if (mode.half_contiguous_in) 2 else 4;
    const in_align: usize = if (mode.half_contiguous_in) 8 else 16;
    if (weights.len < tensor.bytes.len or lists.len < layout.words * 4 or lists.offset % 4 != 0) return error.InvalidShape;
    if (input.len < ((input_rows - 1) * in_stride + tensor.columns) * in_elem or input.offset % in_align != 0 or in_stride % 4 != 0) return error.InvalidShape;
    if (output.len < ((n - 1) * out_stride + tensor.rows) * 4 or output.offset % 4 != 0) return error.InvalidShape;
    const half_tiles = expertHalfTiles(tensor.encoding);
    const specialized = !self.generic_only and half_tiles != null and blockAligned(tensor.encoding, weights.offset, stride);
    if (!specialized and (mode.contiguous_out or mode.half_contiguous_in)) return error.InvalidShape;
    const out_vec4: u32 = if (output.offset % 16 == 0 and out_stride % 4 == 0) 4 else 0;
    const flags: u32 = (if (mode.contiguous_out) @as(u32, 1) else 0) | (if (mode.half_contiguous_in) @as(u32, 2) else 0) | out_vec4;
    const tile_rows: usize = if (specialized) 64 else 32;
    const row_tiles = @divCeil(tensor.rows, tile_rows);
    var p: MatmulExpertsParams = .{
        .columns = @intCast(tensor.columns),
        .encoding = tensor.encoding,
        .stride = std.math.cast(u32, stride) orelse return error.InvalidShape,
        .rows = @intCast(tensor.rows),
        .in_stride = std.math.cast(u32, in_stride) orelse return error.InvalidShape,
        .out_stride = std.math.cast(u32, out_stride) orelse return error.InvalidShape,
        .row_tiles = @intCast(row_tiles),
        .experts = @intCast(tensor.experts),
        .in_group = std.math.cast(u32, in_group) orelse return error.InvalidShape,
        .count_at = 0,
        .tiles_at = @intCast(layout.tiles_at),
        .rows_at = @intCast(layout.rows_at),
        .flags = flags,
    };
    const shape: Shape = .{ .encoding = tensor.encoding, .rows = @intCast(tensor.rows), .columns = @intCast(tensor.columns) };
    const delta: Backend.ExpertsLora = .{
        .indices = lists,
        .base_scale = base_scale,
        .slots = n,
        .input = input,
        .in_stride = in_stride,
        .in_group = in_group,
        .output = output,
        .out_stride = out_stride,
        .experts = tensor.experts,
        .in_dim = tensor.columns,
        .out_dim = tensor.rows,
        .lists = .{ .rows_at = @intCast(layout.rows_at), .pos_experts_at = @intCast(layout.pos_experts_at) },
    };
    const adds = adapted != null or base_scale != null;
    if (adds) try Backend.checkLoraExperts(adapted orelse &.{}, delta);
    if (!specialized) {
        const groups = std.math.cast(u32, row_tiles * expertTileBound(n, tensor.experts)) orelse return error.InvalidShape;
        try self.dispatch(.matmul_experts, &.{ weights, input, output, lists }, p, groups, 128, shape);
    } else {
        const kt = half_tiles.?;
        if (layout.max_tiles64 > 0) {
            p.count_at = @intCast(layout.counts_at);
            p.tiles_at = @intCast(layout.tiles64_at);
            const groups = std.math.cast(u32, row_tiles * layout.max_tiles64) orelse return error.InvalidShape;
            try self.dispatch(kt.k64, &.{ weights, input, output, lists }, p, groups, 128, shape);
        }
        if (layout.max_tiles32s > 0) {
            p.count_at = @intCast(layout.counts_at + 1);
            p.tiles_at = @intCast(layout.tiles32s_at);
            const groups = std.math.cast(u32, row_tiles * layout.max_tiles32s) orelse return error.InvalidShape;
            try self.dispatch(kt.k32, &.{ weights, input, output, lists }, p, groups, 64, shape);
        }
        if (layout.max_tiles16s > 0) {
            p.count_at = @intCast(layout.counts_at + 2);
            p.tiles_at = @intCast(layout.tiles16s_at);
            const groups = std.math.cast(u32, row_tiles * layout.max_tiles16s) orelse return error.InvalidShape;
            try self.dispatch(kt.k16, &.{ weights, input, output, lists }, p, groups, 64, shape);
        }
    }
    if (adds) try self.applyLoraExperts(adapted orelse &.{}, delta);
}

pub const SituRowsParams = extern struct { width: u32, rows: u32, gate_stride: u32, up_stride: u32, out_stride: u32, beta: f32, linear_beta: f32, experts: u32 = 0 };
/// Each row's expert factor on its gate and up halves: `scales[indices[r]]`
/// (`cpu.experts.Ffn.gate_up_scale`), `experts` F32 values.
pub const RowScales = struct { indices: Buffer, scales: Buffer, experts: usize };
/// `output[r][i] = situ(s·gate[r][i], s·up[r][i])` (`cpu.situ`, β and
/// λ positive) over `rows` strided rows, `s` the row's factor from
/// `scaled` or 1; the layout and overlap rules of `geluMulRows`.
pub fn situMulRows(self: *Backend, gate: Buffer, up: Buffer, output: Buffer, width: usize, rows: usize, gate_stride: usize, up_stride: usize, out_stride: usize, beta: f32, linear_beta: f32, scaled: ?RowScales) !void {
    if (width == 0 or rows == 0 or gate_stride < width or up_stride < width or out_stride < width) return error.InvalidShape;
    if (!std.math.isFinite(beta) or beta <= 0 or !std.math.isFinite(linear_beta) or linear_beta <= 0) return error.InvalidShape;
    if (gate.len < ((rows - 1) * gate_stride + width) * 4 or up.len < ((rows - 1) * up_stride + width) * 4 or output.len < ((rows - 1) * out_stride + width) * 4) return error.InvalidShape;
    const out_len = ((rows - 1) * out_stride + width) * 4;
    if (Buffer.overlaps(output, out_len, gate, ((rows - 1) * gate_stride + width) * 4) or Buffer.overlaps(output, out_len, up, ((rows - 1) * up_stride + width) * 4)) return error.InvalidShape;
    var p: SituRowsParams = .{ .width = @intCast(width), .rows = @intCast(rows), .gate_stride = @intCast(gate_stride), .up_stride = @intCast(up_stride), .out_stride = @intCast(out_stride), .beta = beta, .linear_beta = linear_beta };
    if (scaled) |s| {
        if (s.experts == 0 or s.experts > std.math.maxInt(u32) or s.indices.len < rows * 4 or s.indices.offset % 4 != 0 or s.scales.len < s.experts * 4 or s.scales.offset % 4 != 0) return error.InvalidShape;
        if (Buffer.overlaps(output, out_len, s.indices, rows * 4) or Buffer.overlaps(output, out_len, s.scales, s.experts * 4)) return error.InvalidShape;
        p.experts = @intCast(s.experts);
        try self.dispatch(.situ_mul_rows_scaled, &.{ gate, up, output, s.indices, s.scales }, p, perElement(width * rows), 256, .{});
    } else try self.dispatch(.situ_mul_rows, &.{ gate, up, output }, p, perElement(width * rows), 256, .{});
}
/// Vectorized F32 -> F16 `situMulRows` writing `half` into `output` (width and
/// strides multiples of 4, 16-byte-aligned gate/up, 8-byte-aligned output).
pub fn situMulRowsHalf(self: *Backend, gate: Buffer, up: Buffer, output: Buffer, width: usize, rows: usize, gate_stride: usize, up_stride: usize, out_stride: usize, beta: f32, linear_beta: f32, scaled: ?RowScales) !void {
    if (width == 0 or width % 4 != 0 or rows == 0 or gate_stride < width or up_stride < width or out_stride < width) return error.InvalidShape;
    if (gate_stride % 4 != 0 or up_stride % 4 != 0 or out_stride % 4 != 0) return error.InvalidShape;
    if (gate.offset % 16 != 0 or up.offset % 16 != 0 or output.offset % 8 != 0) return error.InvalidShape;
    if (!std.math.isFinite(beta) or beta <= 0 or !std.math.isFinite(linear_beta) or linear_beta <= 0) return error.InvalidShape;
    if (gate.len < ((rows - 1) * gate_stride + width) * 4 or up.len < ((rows - 1) * up_stride + width) * 4 or output.len < ((rows - 1) * out_stride + width) * 2) return error.InvalidShape;
    const out_len = ((rows - 1) * out_stride + width) * 2;
    if (Buffer.overlaps(output, out_len, gate, ((rows - 1) * gate_stride + width) * 4) or Buffer.overlaps(output, out_len, up, ((rows - 1) * up_stride + width) * 4)) return error.InvalidShape;
    var p: SituRowsParams = .{ .width = @intCast(width), .rows = @intCast(rows), .gate_stride = @intCast(gate_stride), .up_stride = @intCast(up_stride), .out_stride = @intCast(out_stride), .beta = beta, .linear_beta = linear_beta };
    const gx: u32 = @intCast(@divCeil(width / 4, 128));
    if (scaled) |s| {
        if (s.experts == 0 or s.experts > std.math.maxInt(u32) or s.indices.len < rows * 4 or s.indices.offset % 4 != 0 or s.scales.len < s.experts * 4 or s.scales.offset % 4 != 0) return error.InvalidShape;
        if (Buffer.overlaps(output, out_len, s.indices, rows * 4) or Buffer.overlaps(output, out_len, s.scales, s.experts * 4)) return error.InvalidShape;
        p.experts = @intCast(s.experts);
        try self.dispatch2(.situ_mul_rows_h_scaled, &.{ gate, up, output, s.indices, s.scales }, p, gx, @intCast(rows), 128);
    } else try self.dispatch2(.situ_mul_rows_h, &.{ gate, up, output }, p, gx, @intCast(rows), 128);
}

pub const RouteBiasedParams = extern struct { experts: u32, k: u32, rows: u32, in_stride: u32, scale: f32 };
/// `cpu.experts.routeBiased` per row: the `k` experts by (σ(logit) +
/// `bias[e]` desc, index asc) into `indices` (`[row][k]` u32) and their
/// gates over the chosen gates' sum plus 1e-20, times `scale`, into
/// `weights` (`[row][k]` f32). The bounds of `route`.
pub fn routeBiased(self: *Backend, logits: Buffer, bias: Buffer, experts: usize, k: usize, rows: usize, in_stride: usize, scale: f32, indices: Buffer, weights: Buffer) !void {
    if (experts == 0 or experts > route_max_experts or k == 0 or k > experts or k > route_max_k or rows == 0 or in_stride < experts or !std.math.isFinite(scale)) return error.InvalidShape;
    if (logits.len < ((rows - 1) * in_stride + experts) * 4 or bias.len < experts * 4 or indices.len < rows * k * 4 or weights.len < rows * k * 4 or indices.offset % 4 != 0 or weights.offset % 4 != 0) return error.InvalidShape;
    const p: RouteBiasedParams = .{ .experts = @intCast(experts), .k = @intCast(k), .rows = @intCast(rows), .in_stride = @intCast(in_stride), .scale = scale };
    if (!self.generic_only and experts <= 128 and k <= 16) {
        try self.dispatch(.route_biased_128, &.{ logits, bias, indices, weights }, p, @intCast(rows), 32, .{});
        return;
    }
    try self.dispatch(.route_biased, &.{ logits, bias, indices, weights }, p, @intCast(rows), 256, .{});
}
