//! Sampling on the device: penalties, top-k, argmax: the host side of `kernels/sampling.metal`. Methods of `Backend`,
//! which `root.zig` aliases so callers write `backend.topkBuffers(…)`.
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

pub const TopKParams = extern struct { count: u32, partials: u32, k: u32, temperature: f32, row_stride: u32 };
pub const topk_partials = 64;
const topk_hist_groups = 32;
const topk_bins = 1024;
const topk_max_cands = 2048;
/// Scratch words per row in `partial_values` (`cand_values` + `group_max`) and
/// `partial_indices` (`hist[32][1024]` + `cand_indices` + `state[8]`) for k > 1.
pub const topk_pv_stride: usize = topk_max_cands + topk_hist_groups; // 2080
pub const topk_pi_stride: usize = topk_hist_groups * topk_bins + topk_max_cands + 8; // 34824
/// Upper bound on vocabulary size accepted by `topk`.
pub const topk_max_count = topk_partials * 256 * 16;
/// Scratch and result buffers for `topk` / `topkBatch`, sized by `topkBuffers`
/// or `topkBatchBuffers`.
pub const TopKBuffers = struct {
    partial_values: Buffer,
    partial_indices: Buffer,
    values: Buffer, // rows * k floats, sorted (value desc, index asc) per row
    indices: Buffer, // rows * k u32
    sums: Buffer, // rows * partials floats: F32 partial sums of exp((l - max) / T)
    flags: Buffer, // rows * partials u32: nonzero when the partition saw a non-finite logit
};
pub fn topkPartialValuesBytes(k: usize, rows: usize) usize {
    return rows * (if (k == 1) topk_partials else topk_pv_stride) * 4;
}
pub fn topkPartialIndicesBytes(k: usize, rows: usize) usize {
    return rows * (if (k == 1) topk_partials else topk_pi_stride) * 4;
}
pub fn topkBuffers(self: *Backend, k: usize) !TopKBuffers {
    return self.topkBatchBuffers(k, 1);
}
pub fn topkBatchBuffers(self: *Backend, k: usize, rows: usize) !TopKBuffers {
    if (k == 0 or rows == 0) return error.InvalidShape;
    return .{
        .partial_values = try self.create(topkPartialValuesBytes(k, rows)),
        .partial_indices = try self.create(topkPartialIndicesBytes(k, rows)),
        .values = try self.create(rows * k * 4),
        .indices = try self.create(rows * k * 4),
        .sums = try self.create(rows * topk_partials * 4),
        .flags = try self.create(rows * topk_partials * 4),
    };
}
/// The `k` best of `count` logits by (value desc, index asc) into
/// `scratch.values`/`indices`, and Σ exp((l − max) / temperature) as
/// `topk_partials` F32 partial sums with per-partition non-finite flags.
/// The CPU adds the partials in F64 (see `sampling.TopK`).
pub fn topk(self: *Backend, logits: Buffer, count: usize, k: usize, temperature: f32, scratch: TopKBuffers) !void {
    return self.topkBatch(logits, count, count, 1, k, temperature, scratch);
}
/// Batched `topk` over `rows` rows of `count` logits (`row_stride` floats apart)
/// in parallel across grid-Y.
pub fn topkBatch(self: *Backend, logits: Buffer, count: usize, row_stride: usize, rows: usize, k: usize, temperature: f32, scratch: TopKBuffers) !void {
    if (!enabled) return error.MetalNotEnabled;
    if (rows == 0 or count == 0 or count > topk_max_count or row_stride < count or k == 0 or k > 256 or k > count) return error.InvalidShape;
    if (logits.len < ((rows - 1) * row_stride + count) * 4) return error.InvalidShape;
    if (!std.math.isFinite(temperature) or temperature <= 0) return error.InvalidShape;
    if (scratch.partial_values.len < topkPartialValuesBytes(k, rows) or scratch.partial_indices.len < topkPartialIndicesBytes(k, rows) or
        scratch.values.len < rows * k * 4 or scratch.indices.len < rows * k * 4 or
        scratch.sums.len < rows * topk_partials * 4 or scratch.flags.len < rows * topk_partials * 4) return error.InvalidShape;
    const p: TopKParams = .{ .count = @intCast(count), .partials = topk_partials, .k = @intCast(k), .temperature = temperature, .row_stride = @intCast(row_stride) };
    const r: u32 = @intCast(rows);
    if (k == 1) {
        try self.dispatch2(.topk1_partial, &.{ logits, scratch.partial_values, scratch.partial_indices }, p, topk_partials, r, 256);
        try self.dispatch2(.topk1_final, &.{ scratch.partial_values, scratch.partial_indices, scratch.values, scratch.indices }, p, 1, r, 32);
        try self.dispatch2(.expsum_partial, &.{ logits, scratch.values, scratch.sums, scratch.flags }, p, topk_partials, r, 256);
        return;
    }
    try self.dispatch2(.topk_partial, &.{ logits, scratch.partial_values, scratch.partial_indices }, p, topk_hist_groups, r, 256);
    try self.dispatch2(.topk_threshold, &.{ scratch.partial_values, scratch.partial_indices }, p, 1, r, 256);
    try self.dispatch2(.topk_collect_expsum, &.{ logits, scratch.partial_values, scratch.partial_indices, scratch.sums, scratch.flags }, p, topk_partials, r, 256);
    try self.dispatch2(.topk_final, &.{ logits, scratch.partial_values, scratch.partial_indices, scratch.values, scratch.indices }, p, 1, r, 256);
}

pub const PenalizeParams = extern struct { count: u32, history_words: u32, repetition: f32, presence: f32 };
/// Applies the history penalties to `logits[0..count]` in place:
/// `l / r` for positive and `l · r` for negative logits of every token in
/// `history` (bit `id` in word `id / 32`), then `l − presence`. One thread
/// per logit; `repetition` must be positive and both values finite. The
/// readback taken after this is the penalized logits, which is what the
/// CPU sampler sorts (`sampling.Sampler.penalize`).
pub fn penalize(self: *Backend, logits: Buffer, count: usize, history: Buffer, repetition: f32, presence: f32) !void {
    if (count == 0 or count > std.math.maxInt(u32) or logits.len < count * 4) return error.InvalidShape;
    if (!std.math.isFinite(repetition) or repetition <= 0 or !std.math.isFinite(presence)) return error.InvalidShape;
    const words = @divCeil(count, 32);
    if (history.len < words * 4) return error.InvalidShape;
    const p: PenalizeParams = .{ .count = @intCast(count), .history_words = @intCast(words), .repetition = repetition, .presence = presence };
    try self.dispatch(.penalize, &.{ logits, history }, p, perElement(count), 256, .{});
}

pub const ArgmaxParams = extern struct { count: u32, partials: u32 };
pub const argmax_partials = 64;
/// What `argmax` writes when any of the logits is NaN or infinite: an index
/// no vocabulary reaches, which callers report as `error.NonFiniteResult`
/// (the CPU `Sampler.select` contract).
pub const argmax_nonfinite: u32 = std.math.maxInt(u32);
/// Two-pass greedy selection with lowest-index tie breaking. `values` and
/// `indices` hold `argmax_partials` scratch entries; `result` receives one
/// u32, the index or `argmax_nonfinite`. `count` must stay below it.
pub fn argmax(self: *Backend, logits: Buffer, count: usize, values: Buffer, indices: Buffer, result: Buffer) !void {
    if (count == 0 or count >= argmax_nonfinite or logits.len < count * 4 or values.len < argmax_partials * 4 or indices.len < argmax_partials * 4 or result.len < 4) return error.InvalidShape;
    const p: ArgmaxParams = .{ .count = @intCast(count), .partials = argmax_partials };
    try self.dispatch(.argmax_partial, &.{ logits, values, indices }, p, argmax_partials, 256, .{});
    try self.dispatch(.argmax_final, &.{ values, indices, result }, p, 1, 32, .{});
}

pub const DsparkHeadParams = extern struct { vocab: u32, partials: u32, flags: u32, code_index: u32, softcap: f32 };
pub const dspark_head_partials = topk_partials;
/// Fused DSpark Markov head for BF16 `w2` (`vocab × 256`): computes
/// `softcap * tanh((logits + w2_bias + w2 · markov) / softcap)` in one pass,
/// optionally writing `logits`, storing argmax into `codes[code_index]`, and
/// populating `sums`/`flags` (`topk_partials` entries) for `topProbability`.
pub fn dsparkHeadBf16(
    self: *Backend,
    w2: Buffer,
    markov: Buffer,
    logits: Buffer,
    w2_bias: Buffer,
    partials: Buffer,
    codes: Buffer,
    sums: Buffer,
    flags_buf: Buffer,
    vocab: usize,
    code_index: usize,
    softcap: f32,
    write_logits: bool,
    probability: bool,
    forced: bool,
) !void {
    if (vocab == 0 or vocab >= argmax_nonfinite or !std.math.isFinite(softcap) or softcap <= 0) return error.InvalidShape;
    if (w2.offset % 8 != 0 or markov.offset % 16 != 0) return error.InvalidShape;
    if (w2.len < vocab * 512 or markov.len < 256 * 4 or logits.len < vocab * 4 or w2_bias.len < vocab * 4) return error.InvalidShape;
    if (partials.len < dspark_head_partials * 4 * 4 or codes.len < (code_index + 1) * 4) return error.InvalidShape;
    if (probability and (sums.len < dspark_head_partials * 4 or flags_buf.len < dspark_head_partials * 4)) return error.InvalidShape;
    const flags: u32 = (if (write_logits) @as(u32, 1) else 0) | (if (probability) @as(u32, 2) else 0) | (if (forced) @as(u32, 4) else 0);
    const p: DsparkHeadParams = .{
        .vocab = @intCast(vocab),
        .partials = dspark_head_partials,
        .flags = flags,
        .code_index = @intCast(code_index),
        .softcap = softcap,
    };
    const shape: Shape = .{ .encoding = 30, .rows = @intCast(vocab), .columns = 256, .bytes = vocab * 512 };
    try self.dispatch(.dspark_head_bf16, &.{ w2, markov, logits, w2_bias, partials }, p, dspark_head_partials, 256, shape);
    try self.dispatch(.dspark_head_final, &.{ partials, codes, sums, flags_buf }, p, 1, dspark_head_partials, .{});
}
