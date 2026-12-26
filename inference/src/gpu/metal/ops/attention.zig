//! Causal attention: single position, flash-decoding, verify, prefill chunks, and the KV cache's packing: the host side of `kernels/attention.metal`. Methods of `Backend`,
//! which `root.zig` aliases so callers write `backend.attention(…)`.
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
const max_capacity = @import("../../../core/runtime/session.zig").max_capacity;
const perElement = Backend.perElement;

pub const AttentionParams = extern struct { query_heads: u32, kv_heads: u32, key_width: u32, value_width: u32, visible: u32, scale: f32 };
/// A score bias by distance, the contract of `cpu.attention.Bias` per query
/// row: `table` holds F32 `[row][query head][extent]`, and entry `d` adds to
/// the scaled score of the key `d` rows before the row's own; keys `extent`
/// or more rows back take none.
pub const Bias = struct { table: Buffer, extent: usize };
/// Fused distance bias from per-(row, head) relative vectors `relative`
/// (`[row][query head][16]` F32, rows `rel_stride` floats apart) dotted with
/// `weights` (`[extent][16]` F32): avoids materializing `[row][head][extent]`.
pub const RelativeBias = struct { relative: Buffer, weights: Buffer, extent: usize, rel_stride: usize };
/// Index-selected rows for `attentionVerify`: `blocks` holds each query
/// row's `[budget]` chosen blocks of `block` cache rows, ascending
/// (`sparseSelect`). Row r, whose key is cache row n − 1 = `position + r`,
/// reads every row below n while its n / block complete blocks fit the
/// budget, else its listed blocks' rows and then the partial block's.
pub const BlockIndex = struct { blocks: Buffer, block: usize, budget: usize };
/// The materialized body's per-row block mask: `words` holds `[chunk
/// row][stride]` u32 bit sets over blocks of `block` cache rows
/// (`sparseMask`); a key of a block whose bit is clear is hidden.
pub const BlockMask = struct { words: Buffer, stride: usize, block: usize };
/// Optional fused per-head L2 clip (+ log position scale) on queries and/or
/// relative vectors inside `attentionDecode` / `attentionVerify` when `rel_bias`
/// is active. `qr_clip` packs `[query_clip (heads*key_width); relative_clip (heads*16)]`.
pub const FusedClip = struct {
    qr_clip: Buffer,
    q_threshold: f32 = 0,
    rel_threshold: f32 = 0,
    log_scale: ?Backend.LogScale = null,
};
/// `precision` is how `keys`/`values` are stored; queries, scores,
/// and the output are always F32. This three-pass path reads F32 or
/// F16; `attentionDecode` also reads Q8_0. `bias` and `sinks` (F32
/// `[row][query head]`, a logit in each softmax's sum that carries no
/// value) are the CPU reference's modes; this path takes neither. Queries
/// may arrive scaled, with a `scale` of 1.
pub const AttentionShape = struct { query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, visible: usize, scale: f32, precision: Precision = .f32, bias: ?Bias = null, rel_bias: ?RelativeBias = null, clip: ?FusedClip = null, sinks: ?Buffer = null, gate: ?Buffer = null };
/// Three dispatches; `scores` needs query_heads * visible floats.
pub fn attention(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, scores: Buffer, output: Buffer, s: AttentionShape) !void {
    if (s.query_heads == 0 or s.kv_heads == 0 or s.query_heads % s.kv_heads != 0 or s.key_width == 0 or s.value_width == 0 or s.visible == 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (s.precision == .q8_0 or s.precision == .fp8_e4m3 or s.bias != null or s.rel_bias != null or s.clip != null or s.sinks != null or s.gate != null) return error.InvalidShape;
    try checkCache(s.precision, keys, values, s.visible * s.kv_heads, s.key_width, s.value_width);
    if (queries.len < s.query_heads * s.key_width * 4 or scores.len < s.query_heads * s.visible * 4 or output.len < s.query_heads * s.value_width * 4) return error.InvalidShape;
    const p: AttentionParams = .{ .query_heads = @intCast(s.query_heads), .kv_heads = @intCast(s.kv_heads), .key_width = @intCast(s.key_width), .value_width = @intCast(s.value_width), .visible = @intCast(s.visible), .scale = s.scale };
    const half = s.precision == .f16;
    try self.dispatch(if (half) .attention_scores_h else .attention_scores, &.{ keys, queries, scores }, p, @intCast(s.query_heads * s.visible), 32, .{});
    try self.dispatch(.attention_softmax, &.{scores}, p, @intCast(s.query_heads), 32, .{});
    try self.dispatch(if (half) .attention_values_h else .attention_values, &.{ values, scores, output }, p, @intCast(s.query_heads * s.value_width), 32, .{});
}
pub const AttentionDecodeParams = extern struct {
    query_heads: u32,
    kv_heads: u32,
    key_width: u32,
    value_width: u32,
    visible: u32,
    splits: u32,
    scale: f32,
    rows: u32,
    q_stride: u32,
    out_stride: u32,
    window: u32,
    bias_extent: u32 = 0,
    rows_per_tg: u32 = 1,
    rel_stride: u32 = 0,
    q_clip: f32 = 0,
    rel_clip: f32 = 0,
    position: u32 = 0,
    log_floor: u32 = 1,
    log_alpha: f32 = 0,
    index_block: u32 = 0,
    index_budget: u32 = 0,
};
/// Most splits of the visible range one `attentionDecode` uses, and the
/// rows each split holds before another split is added; must match the
/// partial layout the kernels write.
pub const decode_splits_max = 64;
pub const decode_split_rows = 256;
pub fn attentionDecodeSplits(visible: usize) usize {
    return @min(decode_splits_max, @divCeil(visible, decode_split_rows));
}
/// Split count for a decode/verify dispatch: keeps enough threadgroups to
/// saturate 16 GPU cores at short contexts while staying within
/// `decode_splits_max` (the partials buffer's stride).
fn chooseSplits(visible: usize, kv_heads: usize, rows_per_tg: usize) usize {
    const base = attentionDecodeSplits(visible);
    if (visible < 128 or kv_heads == 0) return base;
    const min_keys: usize = if (rows_per_tg > 1) 128 else 64;
    const target_splits = @divCeil(64, kv_heads);
    const max_for_keys = @max(1, visible / min_keys);
    return @min(decode_splits_max, @max(base, @min(target_splits, max_for_keys)));
}
/// Floats the partial buffer must hold: `[query_heads][splits][2 + value_width]`.
pub fn attentionDecodePartials(query_heads: usize, value_width: usize) usize {
    return query_heads * decode_splits_max * (2 + value_width);
}
/// Query heads one threadgroup of the split pass covers: 8 in the
/// instantiation for widths up to 256, 4 in the wide one (widths up to
/// 512); a KV head with more query heads takes several threadgroups
/// per split, each reading the slice once.
pub fn attentionDecodeHeadGroups(query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize) usize {
    const per_group: usize = if (key_width > 256 or value_width > 256) 4 else 8;
    const g = query_heads / kv_heads;
    return @divCeil(g, per_group);
}
/// How the split pass runs a shape: the kernel, its threadgroups
/// per (KV head, split, row_group), rows folded into each threadgroup,
/// and its threads per threadgroup.
const DecodePlan = struct { kernel: Kernel, groups_per_split: usize, rows_per_tg: usize, threads: u32 };
/// The head-split instantiation (`nu_attention_heads_t`) when keys and
/// values share a width of 128, 256, or 512 and the KV head's query
/// heads fit one threadgroup; the general kernel otherwise. `rows > 1`
/// folds up to 8 verify rows into each threadgroup so one KV cache pass
/// serves all rows. `rel_bias` requires `hd = 128` (`nu_attention_heads_*_rel`).
fn decodePlan(precision: Precision, query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, rows: usize, biased: bool, rel_bias: bool, indexed: bool) error{InvalidShape}!DecodePlan {
    if (indexed) return indexedPlan(precision, query_heads, kv_heads, key_width, value_width, rows);
    const general: DecodePlan = .{ .kernel = decodeKernel(precision, key_width, value_width, biased), .groups_per_split = attentionDecodeHeadGroups(query_heads, kv_heads, key_width, value_width), .rows_per_tg = 1, .threads = 128 };
    if (key_width != value_width) {
        if (rel_bias) return error.InvalidShape;
        return general;
    }
    const g = query_heads / kv_heads;
    const use_g3 = key_width == 128 and g % 3 == 0 and g % 4 != 0;
    const Choice = struct { kernel: Kernel, group: usize, lanes: usize, stage_acc: usize, stage_ml: usize };
    const choice: Choice = switch (key_width) {
        128 => if (use_g3) switch (precision) {
            .f32 => .{ .kernel = if (rel_bias) .attention_heads_f32_128_g3_rel else if (biased) .attention_heads_f32_128_g3_biased else .attention_heads_f32_128_g3, .group = 3, .lanes = 4, .stage_acc = 1536, .stage_ml = 32 },
            .f16 => .{ .kernel = if (rel_bias) .attention_heads_f16_128_g3_rel else if (biased) .attention_heads_f16_128_g3_biased else .attention_heads_f16_128_g3, .group = 3, .lanes = 4, .stage_acc = 1536, .stage_ml = 32 },
            .q8_0 => .{ .kernel = if (rel_bias) .attention_heads_q8_128_g3_rel else if (biased) .attention_heads_q8_128_g3_biased else .attention_heads_q8_128_g3, .group = 3, .lanes = 4, .stage_acc = 1536, .stage_ml = 32 },
            .fp8_e4m3 => .{ .kernel = if (rel_bias) .attention_heads_fp8_128_g3_rel else if (biased) .attention_heads_fp8_128_g3_biased else .attention_heads_fp8_128_g3, .group = 3, .lanes = 4, .stage_acc = 1536, .stage_ml = 32 },
        } else switch (precision) {
            .f32 => .{ .kernel = if (rel_bias) .attention_heads_f32_128_rel else if (biased) .attention_heads_f32_128_biased else .attention_heads_f32_128, .group = 4, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
            .f16 => .{ .kernel = if (rel_bias) .attention_heads_f16_128_rel else if (biased) .attention_heads_f16_128_biased else .attention_heads_f16_128, .group = 4, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
            .q8_0 => .{ .kernel = if (rel_bias) .attention_heads_q8_128_rel else if (biased) .attention_heads_q8_128_biased else .attention_heads_q8_128, .group = 4, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
            .fp8_e4m3 => .{ .kernel = if (rel_bias) .attention_heads_fp8_128_rel else if (biased) .attention_heads_fp8_128_biased else .attention_heads_fp8_128, .group = 4, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
        },
        256 => blk: {
            if (rel_bias) return error.InvalidShape;
            break :blk switch (precision) {
                .f32 => .{ .kernel = if (biased) .attention_heads_f32_256_biased else .attention_heads_f32_256, .group = 2, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
                .f16 => .{ .kernel = if (biased) .attention_heads_f16_256_biased else .attention_heads_f16_256, .group = 2, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
                .q8_0 => .{ .kernel = if (biased) .attention_heads_q8_256_biased else .attention_heads_q8_256, .group = 3, .lanes = 4, .stage_acc = 3840, .stage_ml = 128 },
                .fp8_e4m3 => .{ .kernel = if (biased) .attention_heads_fp8_256_biased else .attention_heads_fp8_256, .group = 2, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
            };
        },
        512 => blk: {
            if (rel_bias) return error.InvalidShape;
            break :blk switch (precision) {
                .f32 => .{ .kernel = if (biased) .attention_heads_f32_512_biased else .attention_heads_f32_512, .group = 1, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
                .f16 => .{ .kernel = if (biased) .attention_heads_f16_512_biased else .attention_heads_f16_512, .group = 1, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
                .q8_0 => .{ .kernel = if (biased) .attention_heads_q8_512_biased else .attention_heads_q8_512, .group = 1, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
                .fp8_e4m3 => .{ .kernel = if (biased) .attention_heads_fp8_512_biased else .attention_heads_fp8_512, .group = 1, .lanes = 2, .stage_acc = 3840, .stage_ml = 128 },
            };
        },
        else => {
            if (rel_bias) return error.InvalidShape;
            return general;
        },
    };
    const head_groups = @divCeil(g, choice.group);
    if (head_groups * 32 > 1024) {
        if (rel_bias) return error.InvalidShape;
        return general;
    }
    const max_rpt = @max(1, @min(@min(rows, 8), 1024 / (head_groups * 32)));
    const rows_per_tg = if (rows > 1) max_rpt else 1;
    const rg_slots = rows_per_tg * head_groups;
    const max_threads: usize = if (rg_slots <= 8) 256 else 1024;
    var lanes = choice.lanes;
    while (lanes > 1 and (rg_slots * lanes * 32 > max_threads or rg_slots * choice.group * key_width > choice.stage_acc or rg_slots * choice.group > choice.stage_ml)) lanes /= 2;
    return .{ .kernel = choice.kernel, .groups_per_split = 1, .rows_per_tg = rows_per_tg, .threads = @intCast(rg_slots * lanes * 32) };
}
/// The `INDEXED` instantiations: the head-split one at width 256 (Qwen4),
/// the general one for widths up to 256 otherwise; F32, F16, or FP8 caches.
fn indexedPlan(precision: Precision, query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, rows: usize) error{InvalidShape}!DecodePlan {
    if (precision == .q8_0 or key_width > 256 or value_width > 256) return error.InvalidShape;
    if (key_width == 256 and value_width == 256) {
        var plan = try decodePlan(precision, query_heads, kv_heads, key_width, value_width, rows, false, false, false);
        if (plan.kernel == .attention_heads_f32_256 or plan.kernel == .attention_heads_f16_256 or plan.kernel == .attention_heads_fp8_256) {
            plan.kernel = switch (precision) {
                .f32 => .attention_heads_f32_256_indexed,
                .f16 => .attention_heads_f16_256_indexed,
                .fp8_e4m3 => .attention_heads_fp8_256_indexed,
                .q8_0 => unreachable,
            };
            return plan;
        }
    }
    return .{
        .kernel = switch (precision) {
            .f32 => .attention_decode_indexed,
            .f16 => .attention_decode_h_indexed,
            .fp8_e4m3 => .attention_decode_fp8_indexed,
            .q8_0 => unreachable,
        },
        .groups_per_split = attentionDecodeHeadGroups(query_heads, kv_heads, key_width, value_width),
        .rows_per_tg = 1,
        .threads = 128,
    };
}
/// Flash-decoding attention: two dispatches (split pass, merge)
/// and no score buffer; `partials` needs `attentionDecodePartials`
/// floats. The shape contract of `attention`, plus widths of at most
/// 512 (above 256 through the wide instantiation); the cache may also
/// be `q8_0`, whose widths are multiples of 32 (a block per head row).
/// A `bias` or `rel_bias` takes the split pass's biased instantiation,
/// `sinks` (and optional `gate`) the merge's sink/gate instantiation.
pub fn attentionDecode(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, partials: Buffer, output: Buffer, s: AttentionShape) !void {
    if (s.query_heads == 0 or s.kv_heads == 0 or s.query_heads % s.kv_heads != 0 or s.key_width == 0 or s.key_width > 512 or s.value_width == 0 or s.value_width > 512 or s.visible == 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (s.bias != null and s.rel_bias != null) return error.InvalidShape;
    if (s.clip != null and s.rel_bias == null) return error.InvalidShape;
    if (s.gate != null and s.sinks == null) return error.InvalidShape;
    const plan = try decodePlan(s.precision, s.query_heads, s.kv_heads, s.key_width, s.value_width, 1, s.bias != null, s.rel_bias != null, false);
    const splits = chooseSplits(s.visible, s.kv_heads, plan.rows_per_tg);
    try checkCache(s.precision, keys, values, s.visible * s.kv_heads, s.key_width, s.value_width);
    try checkModes(s.bias, s.sinks, 1, s.query_heads);
    try checkRelAndClip(s.rel_bias, s.clip, s.gate, 1, s.query_heads, s.key_width, s.value_width, s.query_heads * s.value_width);
    if (queries.len < s.query_heads * s.key_width * 4 or partials.len < s.query_heads * splits * (2 + s.value_width) * 4 or output.len < s.query_heads * s.value_width * 4) return error.InvalidShape;
    var p: AttentionDecodeParams = .{
        .query_heads = @intCast(s.query_heads),
        .kv_heads = @intCast(s.kv_heads),
        .key_width = @intCast(s.key_width),
        .value_width = @intCast(s.value_width),
        .visible = @intCast(s.visible),
        .splits = @intCast(splits),
        .scale = s.scale,
        .rows = 1,
        .q_stride = @intCast(s.query_heads * s.key_width),
        .out_stride = @intCast(s.query_heads * s.value_width),
        .window = 0,
        .bias_extent = if (s.rel_bias) |r| @intCast(r.extent) else biasExtent(s.bias),
        .rows_per_tg = @intCast(plan.rows_per_tg),
        .rel_stride = if (s.rel_bias) |r| @intCast(r.rel_stride) else 0,
    };
    fillClipParams(&p, s.clip);
    // Cache traffic per dispatch, for the profile: every row once.
    const bytes: u64 = @intCast(s.visible * s.precision.bytes(s.kv_heads * (s.key_width + s.value_width)));
    try splitAndMerge(self, plan, keys, values, queries, partials, output, p, s.bias, s.rel_bias, s.clip, s.sinks, s.gate, @intCast(s.kv_heads * plan.groups_per_split * splits), @intCast(s.query_heads), bytes);
}
fn fillClipParams(p: *AttentionDecodeParams, clip: ?FusedClip) void {
    const c = clip orelse return;
    p.q_clip = c.q_threshold;
    p.rel_clip = c.rel_threshold;
    if (c.log_scale) |l| {
        p.position = @intCast(l.position);
        p.log_floor = @intCast(l.floor);
        p.log_alpha = l.alpha;
    }
}
fn checkRelAndClip(rel_bias: ?RelativeBias, clip: ?FusedClip, gate: ?Buffer, rows: usize, query_heads: usize, key_width: usize, value_width: usize, out_stride: usize) !void {
    if (rel_bias) |r| {
        if (r.extent == 0 or r.extent > max_capacity or r.rel_stride < query_heads * 16 or r.rel_stride % 4 != 0) return error.InvalidShape;
        if (r.relative.offset % 4 != 0 or r.weights.offset % 16 != 0) return error.InvalidShape;
        if (r.relative.len < ((rows - 1) * r.rel_stride + query_heads * 16) * 4 or r.weights.len < r.extent * 16 * 4) return error.InvalidShape;
    }
    if (clip) |c| {
        if (!std.math.isFinite(c.q_threshold) or c.q_threshold < 0 or !std.math.isFinite(c.rel_threshold) or c.rel_threshold < 0) return error.InvalidShape;
        if (c.qr_clip.offset % 4 != 0 or c.qr_clip.len < (query_heads * key_width + query_heads * 16) * 4) return error.InvalidShape;
        if (c.log_scale) |l| if (l.floor == 0 or l.floor > std.math.maxInt(u32) or !std.math.isFinite(l.alpha) or l.position + rows > std.math.maxInt(u32)) return error.InvalidShape;
    }
    if (gate) |g| {
        if (g.offset % 4 != 0 or g.len < ((rows - 1) * out_stride + query_heads * value_width) * 4) return error.InvalidShape;
    }
}
/// The split pass and the merge of `attentionDecode` and `attentionVerify`.
fn splitAndMerge(self: *Backend, plan: DecodePlan, keys: Buffer, values: Buffer, queries: Buffer, partials: Buffer, output: Buffer, p: AttentionDecodeParams, bias: ?Bias, rel_bias: ?RelativeBias, clip: ?FusedClip, sinks: ?Buffer, gate: ?Buffer, groups: u32, heads: u32, bytes: u64) !void {
    if (rel_bias) |r| {
        const qr = if (clip) |c| c.qr_clip else queries;
        try self.dispatch(plan.kernel, &.{ keys, values, queries, partials, r.relative, r.weights, qr }, p, groups, plan.threads, .{ .bytes = bytes });
    } else if (bias) |x| {
        try self.dispatch(plan.kernel, &.{ keys, values, queries, partials, x.table }, p, groups, plan.threads, .{ .bytes = bytes });
    } else {
        try self.dispatch(plan.kernel, &.{ keys, values, queries, partials }, p, groups, plan.threads, .{ .bytes = bytes });
    }
    const merge_threads: u32 = if (p.value_width <= 128) 128 else 256;
    if (sinks) |x| {
        if (gate) |g|
            try self.dispatch(.attention_merge_sink_gate, &.{ partials, output, x, g }, p, heads, merge_threads, .{})
        else
            try self.dispatch(.attention_merge_sink, &.{ partials, output, x }, p, heads, merge_threads, .{});
    } else {
        try self.dispatch(.attention_merge, &.{ partials, output }, p, heads, merge_threads, .{});
    }
}
/// A bias table of whole `[rows][query_heads][extent]` F32 rows and sinks of
/// `[rows][query_heads]`, when given.
fn checkModes(bias: ?Bias, sinks: ?Buffer, rows: usize, query_heads: usize) !void {
    if (bias) |x| if (x.extent == 0 or x.extent > max_capacity or x.table.offset % 4 != 0 or x.table.len < rows * query_heads * x.extent * 4) return error.InvalidShape;
    if (sinks) |x| if (x.offset % 4 != 0 or x.len < rows * query_heads * 4) return error.InvalidShape;
}
fn biasExtent(bias: ?Bias) u32 {
    return if (bias) |x| @intCast(x.extent) else 0;
}
/// The most rows `attentionVerify` takes: a verify batch or a drafter's
/// commit, never a prefill chunk.
pub const verify_max_rows = 16;
/// Floats `attentionVerify`'s partial buffer must hold for `rows` rows.
pub fn attentionVerifyPartials(rows: usize, query_heads: usize, value_width: usize) usize {
    return rows * attentionDecodePartials(query_heads, value_width);
}
/// Few-query causal attention: the chunk contract of `attentionChunk`
/// (row t sees the cache rows `[0, position + t]`) for at most
/// `verify_max_rows` rows, through the row-folded flash-decoding split pass
/// so one KV cache pass serves up to 8 verify rows together. Queries are F32
/// whatever the cache's `precision`, which may be `q8_0`; `partials` needs
/// `attentionVerifyPartials` floats. With an `index` (F32 or F16, no other
/// mode, no window) each row reads its own selected rows instead.
pub fn attentionVerify(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, partials: Buffer, output: Buffer, s: AttentionChunkShape) !void {
    if (s.count > verify_max_rows or s.span.end != 0 or s.key_width > 512 or s.mask != null) return error.InvalidShape;
    if (s.clip != null and s.rel_bias == null) return error.InvalidShape;
    if (s.gate != null and s.sinks == null) return error.InvalidShape;
    try checkAttentionChunk(s, keys, values, queries, output, 4);
    try checkRelAndClip(s.rel_bias, s.clip, s.gate, s.count, s.query_heads, s.key_width, s.value_width, s.out_stride);
    if (s.index) |x| {
        if (s.bias != null or s.rel_bias != null or s.clip != null or s.sinks != null or s.window != 0) return error.InvalidShape;
        if (x.block == 0 or x.budget == 0 or x.blocks.offset % 4 != 0 or x.blocks.len < s.count * x.budget * 4) return error.InvalidShape;
    }
    // Indexed, the splits cover the longest row's selected rows.
    const visible = if (s.index) |x| indexedVisible(s.position, s.count, x) else s.position + s.count;
    const plan = try decodePlan(s.precision, s.query_heads, s.kv_heads, s.key_width, s.value_width, s.count, s.bias != null, s.rel_bias != null, s.index != null);
    const splits = chooseSplits(visible, s.kv_heads, plan.rows_per_tg);
    if (partials.len < s.count * s.query_heads * splits * (2 + s.value_width) * 4) return error.InvalidShape;
    const row_groups = @divCeil(s.count, plan.rows_per_tg);
    var p: AttentionDecodeParams = .{
        .query_heads = @intCast(s.query_heads),
        .kv_heads = @intCast(s.kv_heads),
        .key_width = @intCast(s.key_width),
        .value_width = @intCast(s.value_width),
        .visible = @intCast(visible),
        .splits = @intCast(splits),
        .scale = s.scale,
        .rows = @intCast(s.count),
        .q_stride = @intCast(s.q_stride),
        .out_stride = @intCast(s.out_stride),
        .window = @intCast(s.window),
        .bias_extent = if (s.rel_bias) |r| @intCast(r.extent) else biasExtent(s.bias),
        .rows_per_tg = @intCast(plan.rows_per_tg),
        .rel_stride = if (s.rel_bias) |r| @intCast(r.rel_stride) else 0,
    };
    fillClipParams(&p, s.clip);
    if (s.index) |x| {
        p.position = @intCast(s.position);
        p.index_block = @intCast(x.block);
        p.index_budget = @intCast(x.budget);
    }
    const bytes: u64 = @intCast(row_groups * visible * s.precision.bytes(s.kv_heads * (s.key_width + s.value_width)));
    // The block lists bind where a bias table would.
    const bias: ?Bias = if (s.index) |x| .{ .table = x.blocks, .extent = 0 } else s.bias;
    try splitAndMerge(self, plan, keys, values, queries, partials, output, p, bias, s.rel_bias, s.clip, s.sinks, s.gate, @intCast(s.kv_heads * plan.groups_per_split * splits * row_groups), @intCast(s.query_heads * s.count), bytes);
}
/// The most rows any of `count` indexed query rows from `position` reads.
fn indexedVisible(position: usize, count: usize, x: BlockIndex) usize {
    var most: usize = 0;
    for (0..count) |r| {
        const n = position + r + 1;
        const complete = n / x.block;
        most = @max(most, if (complete > x.budget) x.budget * x.block + (n - complete * x.block) else n);
    }
    return most;
}
pub const PackParams = extern struct { count0: u32, count1: u32 };
/// One F32 → F16 conversion: `count` floats of `src` into `dst`.
pub const Pack = struct { dst: Buffer, src: Buffer, count: usize };
/// Rounds one or two F32 vectors to F16 in one dispatch (round to
/// nearest even, as `@floatCast`): the attention projections stay F32
/// and this writes the F16 cache slot. Destinations must not overlap
/// their sources.
pub fn packHalf(self: *Backend, pairs: []const Pack) !void {
    if (pairs.len == 0 or pairs.len > 2) return error.InvalidShape;
    var total: usize = 0;
    for (pairs) |pair| {
        if (pair.count == 0 or pair.dst.len < pair.count * 2 or pair.src.len < pair.count * 4 or pair.dst.offset % 2 != 0 or pair.src.offset % 4 != 0) return error.InvalidShape;
        if (Buffer.overlaps(pair.dst, pair.count * 2, pair.src, pair.count * 4)) return error.InvalidShape;
        total += pair.count;
    }
    const second = if (pairs.len == 2) pairs[1] else pairs[0];
    const p: PackParams = .{ .count0 = @intCast(pairs[0].count), .count1 = if (pairs.len == 2) @intCast(pairs[1].count) else 0 };
    try self.dispatch(.pack_half, &.{ pairs[0].dst, pairs[0].src, second.dst, second.src }, p, perElement(total), 256, .{});
}
/// Quantizes one or two F32 vectors to Q8_0 blocks in one dispatch, the
/// arithmetic of `quant_encode.q8_0Row` (bit-identical): the `q8_0`
/// cache slot's write. Counts are multiples of 32; destinations must
/// not overlap their sources.
pub fn packQ8(self: *Backend, pairs: []const Pack) !void {
    try packPairs(self, .pack_q8_0, pairs, .q8_0, .f32);
}
/// Expands one or two Q8_0 vectors (`count` values each) to F16: the
/// prefill chunk's half view of a `q8_0` cache.
pub fn unpackQ8(self: *Backend, pairs: []const Pack) !void {
    try packPairs(self, .unpack_q8_0, pairs, .f16, .q8_0);
}
/// Quantizes one or two F32 vectors to plain OCP `float8_e4m3fn` in one
/// dispatch, bit-identical to `quant_encode.fp8E4m3Row`.
pub fn packFp8(self: *Backend, pairs: []const Pack) !void {
    try packPairs(self, .pack_fp8_e4m3, pairs, .fp8_e4m3, .f32);
}
/// Expands one or two `fp8_e4m3` vectors to F16 (lossless) for the prefill
/// chunk's half view.
pub fn unpackFp8(self: *Backend, pairs: []const Pack) !void {
    try packPairs(self, .unpack_fp8_e4m3, pairs, .f16, .fp8_e4m3);
}
/// Writes F32 rows into a cache region at `precision`: a copy, an F16
/// pack, a Q8_0 pack, or an FP8 E4M3FN pack, so a plan's cache write is one call.
pub fn storeRows(self: *Backend, pairs: []const Pack, precision: Precision) !void {
    switch (precision) {
        .f32 => for (pairs) |pair| try self.copy(pair.dst, pair.src, pair.count),
        .f16 => try self.packHalf(pairs),
        .q8_0 => try self.packQ8(pairs),
        .fp8_e4m3 => try self.packFp8(pairs),
    }
}
fn packPairs(self: *Backend, kernel: Kernel, pairs: []const Pack, dst: Precision, src: Precision) !void {
    if (pairs.len == 0 or pairs.len > 2) return error.InvalidShape;
    var total: usize = 0;
    for (pairs) |pair| {
        if (pair.count == 0 or !dst.fits(pair.count) or !src.fits(pair.count)) return error.InvalidShape;
        const dst_bytes = dst.bytes(pair.count);
        const src_bytes = src.bytes(pair.count);
        if (pair.dst.len < dst_bytes or pair.src.len < src_bytes or pair.dst.offset % cacheAlignment(dst) != 0 or pair.src.offset % cacheAlignment(src) != 0) return error.InvalidShape;
        if (Buffer.overlaps(pair.dst, dst_bytes, pair.src, src_bytes)) return error.InvalidShape;
        total += pair.count;
    }
    const second = if (pairs.len == 2) pairs[1] else pairs[0];
    const p: PackParams = .{ .count0 = @intCast(pairs[0].count), .count1 = if (pairs.len == 2) @intCast(pairs[1].count) else 0 };
    try self.dispatch(kernel, &.{ pairs[0].dst, pairs[0].src, second.dst, second.src }, p, perElement(total), 256, .{});
}
/// Byte alignment a binding of `precision` values needs (Q8_0 blocks
/// are 2-byte aligned, by their F16 scale; FP8 E4M3FN is byte-packed).
fn cacheAlignment(precision: Precision) usize {
    return switch (precision) {
        .f32 => 4,
        .f16, .q8_0 => 2,
        .fp8_e4m3 => 1,
    };
}
/// The split-pass instantiation for a cache precision and widths.
fn decodeKernel(precision: Precision, key_width: usize, value_width: usize, biased: bool) Kernel {
    const wide = key_width > 256 or value_width > 256;
    if (biased) return switch (precision) {
        .f32 => if (wide) .attention_decode_w_biased else .attention_decode_biased,
        .f16 => if (wide) .attention_decode_wh_biased else .attention_decode_h_biased,
        .q8_0 => if (wide) .attention_decode_wq8_biased else .attention_decode_q8_biased,
        .fp8_e4m3 => if (wide) .attention_decode_wfp8_biased else .attention_decode_fp8_biased,
    };
    return switch (precision) {
        .f32 => if (wide) .attention_decode_w else .attention_decode,
        .f16 => if (wide) .attention_decode_wh else .attention_decode_h,
        .q8_0 => if (wide) .attention_decode_wq8 else .attention_decode_q8,
        .fp8_e4m3 => if (wide) .attention_decode_wfp8 else .attention_decode_fp8,
    };
}
/// `rows` rows of keys and values at `precision`: lengths, alignment,
/// and, for `q8_0`, widths of whole blocks.
fn checkCache(precision: Precision, keys: Buffer, values: Buffer, rows: usize, key_width: usize, value_width: usize) !void {
    if (!precision.fits(key_width) or !precision.fits(value_width)) return error.InvalidShape;
    if (keys.len < rows * precision.bytes(key_width) or values.len < rows * precision.bytes(value_width)) return error.InvalidShape;
    if (keys.offset % cacheAlignment(precision) != 0 or values.offset % cacheAlignment(precision) != 0) return error.InvalidShape;
}
pub const AttentionChunkParams = extern struct { query_heads: u32, kv_heads: u32, key_width: u32, value_width: u32, position: u32, count: u32, q_stride: u32, out_stride: u32, scale: f32, window: u32, span_begin: u32, span_end: u32, bias_extent: u32 = 0, sinks: u32 = 0 };
/// Chunk rows `[begin, end)` that attend bidirectionally among
/// themselves: each sees keys up to `position + end` (exclusive) instead
/// of its own row, the window still bounding it from below. Gemma 4's
/// image span on sliding layers; an empty span is plain causal.
pub const Span = struct { begin: usize = 0, end: usize = 0 };
/// `count` query rows at cache positions `position..position + count`,
/// each attending causally over the cache rows `[0, position + t]`, or
/// `[position + t + 1 - window, position + t]` when `window` is nonzero
/// (a sliding window; the caller may slice the cache so that row 0
/// is the earliest key any row of the chunk can see).
/// `queries` holds `[row][q_stride]` with the row's heads at
/// `head * key_width`; `output` is written `[row][out_stride]` likewise.
/// `precision` is how the cache **and the queries** are stored:
/// the `f16` instantiation multiplies half operands into F32
/// accumulators, so the caller packs its queries to half first
/// (`packHalf`); the output is F32 either way. The chunk bodies read
/// no `q8_0` cache: the caller expands it to F16 first (`unpackQ8`).
/// `bias` and `sinks` as in `AttentionShape`, one row per chunk row; the
/// register-reuse body takes neither.
/// `index` (`attentionVerify`) and `mask` (`attentionChunkMaterialized`)
/// restrict each row to its selected blocks; no other body takes them.
pub const AttentionChunkShape = struct { query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, position: usize, count: usize, q_stride: usize, out_stride: usize, scale: f32, precision: Precision = .f32, window: usize = 0, span: Span = .{}, bias: ?Bias = null, rel_bias: ?RelativeBias = null, clip: ?FusedClip = null, sinks: ?Buffer = null, gate: ?Buffer = null, index: ?BlockIndex = null, mask: ?BlockMask = null };
/// The most rows one chunk dispatch covers: a projector's whole patch
/// set (10,080 for Gemma 4's largest image) runs as one span.
pub const max_chunk_rows = 16384;
/// Rows the query and output buffers must hold for `count` rows: the
/// last SIMD-group tile computes and stores on the caller's padding.
pub fn attentionChunkRows(count: usize) usize {
    return (count + 7) / 8 * 8;
}
/// One dispatch per layer for a prefill chunk: threadgroup per
/// (query head, 32-query tile, 256 value columns), no score buffer.
/// Reads at most `position + count` cache rows. Value widths above 256
/// (up to 512) take one threadgroup per 256 columns. Counts at or below
/// `attention_reuse_max_rows` take the register-reuse body instead.
pub fn attentionChunk(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, output: Buffer, s: AttentionChunkShape) !void {
    if (s.precision == .q8_0 or s.precision == .fp8_e4m3 or s.rel_bias != null or s.clip != null or s.gate != null or s.index != null or s.mask != null) return error.InvalidShape;
    try checkAttentionChunk(s, keys, values, queries, output, s.precision.bytes(1));
    const p = attentionChunkParams(s);
    const tiles = @divCeil(s.count, 32);
    const value_splits = (s.value_width + 255) / 256;
    const groups: u32 = @intCast(s.query_heads * tiles * value_splits);
    const half = s.precision == .f16;
    if (s.bias != null or s.sinks != null) {
        // The modes run in the row-split body; an absent table binds a
        // buffer the kernel never reads.
        const bias = if (s.bias) |x| x.table else keys;
        const sinks = s.sinks orelse keys;
        return self.dispatch(if (half) .attention_chunk_h_modes else .attention_chunk_modes, &.{ keys, values, queries, output, bias, sinks }, p, groups, 128, chunkProfile(s));
    }
    // The register-reuse body has no span; a span takes the row-split body.
    const reuse = s.value_width == 256 and s.count <= self.attention_reuse_max_rows and s.span.end == 0;
    const kernel: Kernel = if (reuse) (if (half) .attention_chunk_reuse_h else .attention_chunk_reuse) else if (half) .attention_chunk_h else .attention_chunk;
    try self.dispatch(kernel, &.{ keys, values, queries, output }, p, groups, 128, chunkProfile(s));
}
/// The register-reuse body explicitly: the same contract, but each
/// threadgroup's four SIMD groups split the value columns instead of the
/// query rows, so the published P tile makes a V block serve four
/// multiplies. Measured against `attentionChunk` by `--attention-bench`.
pub fn attentionChunkReuse(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, output: Buffer, s: AttentionChunkShape) !void {
    if (s.precision == .q8_0 or s.precision == .fp8_e4m3) return error.InvalidShape;
    try checkAttentionChunk(s, keys, values, queries, output, s.precision.bytes(1));
    if (s.span.end != 0 or s.bias != null or s.rel_bias != null or s.clip != null or s.sinks != null or s.gate != null or s.index != null or s.mask != null) return error.InvalidShape;
    const p = attentionChunkParams(s);
    const tiles = @divCeil(s.count, 32);
    const value_splits = (s.value_width + 255) / 256;
    try self.dispatch(if (s.precision == .f16) .attention_chunk_reuse_h else .attention_chunk_reuse, &.{ keys, values, queries, output }, p, @intCast(s.query_heads * tiles * value_splits), 128, chunkProfile(s));
}
/// The profile's key for a chunk dispatch: rows and value width keep a
/// family's global and sliding layers apart; bytes are the cache rows the
/// chunk sees, each once.
fn chunkProfile(s: AttentionChunkShape) Shape {
    const seen = if (s.window > 0) @min(s.position + s.count, s.window + s.count) else s.position + s.count;
    return .{ .rows = @intCast(s.count), .columns = @intCast(s.value_width), .bytes = @intCast(seen * s.precision.bytes(s.kv_heads * (s.key_width + s.value_width))) };
}
/// Counts above this take the materialized body where a caller routes to
/// it: at 16 rows it beat the few-row split pass, at 5 it lost
/// (docs/benchmarks/record/metal-backend.md § Gemma 4's global-layer
/// chunk attention, measured).
pub const materialized_min_rows = 16;
pub const ChunkStripParams = extern struct { query_heads: u32, kv_heads: u32, key_width: u32, value_width: u32, position: u32, count: u32, q_stride: u32, out_stride: u32, scale: f32, tile0: u32, tiles: u32, row_stride: u32, window: u32, bias_extent: u32 = 0, rel_stride: u32 = 0, mask_stride: u32 = 0, mask_block: u32 = 0 };
/// Floats of scratch `attentionChunkMaterialized` needs to run `tiles`
/// 32-row tiles at once whose rows see at most `keys` keys: the strips and
/// one (max, 1 / sum) pair per strip row.
pub fn attentionChunkStripFloats(query_heads: usize, tiles: usize, keys: usize) usize {
    return query_heads * tiles * 32 * (std.mem.alignForward(usize, keys, 32) + 2);
}
/// The most scratch a plan gives the materialized body by default: a
/// 512-row chunk at 32,768 keys needs about 1.1 GB in one group, so longer
/// chunks run in groups of tiles that fit (three of 16 heads at 32,768).
pub const strip_scratch_bytes: usize = 256 << 20;
/// Bytes of score scratch a plan allocates for chunks of `chunk` rows over
/// `capacity` cache rows: the whole chunk in one group when that fits
/// `strip_scratch_bytes`, never less than one tile at the capacity.
pub fn attentionStripScratch(query_heads: usize, chunk: usize, capacity: usize) usize {
    const one = attentionChunkStripFloats(query_heads, 1, capacity);
    const whole = attentionChunkStripFloats(query_heads, @divCeil(attentionChunkRows(chunk), 32), capacity);
    return @max(one, @min(strip_scratch_bytes / 4, whole)) * 4;
}
/// Chunk attention through materialized scores: per group of 32-row tiles
/// that fits `scratch`, a scores dispatch writes F32 strips, a statistics
/// dispatch their softmax rows, and a values dispatch P·V, both products
/// as F32 matmul tiles. The chunk contract of `attentionChunk` without a
/// span: causal, or over each row's last `window` keys, where a strip is at
/// most `window` + 96 keys wide whatever the depth. Queries are F32
/// whatever the cache's `precision` (F32 or F16; a Q8_0 cache passes its
/// F16 view). `scratch` must hold at least the widest tile's strips
/// (`attentionChunkStripFloats(query_heads, 1, stripKeys(s, tiles))` floats);
/// the result does not depend on how many tiles a group takes. A `bias`
/// takes the scores' biased instantiation, `sinks` the statistics' sink one,
/// a `mask` (no other mode, no window) the scores' masked one.
pub fn attentionChunkMaterialized(self: *Backend, keys: Buffer, values: Buffer, queries: Buffer, output: Buffer, scratch: Buffer, s: AttentionChunkShape) !void {
    if (s.precision == .q8_0 or s.precision == .fp8_e4m3 or s.span.end != 0 or s.clip != null or s.gate != null or s.index != null) return error.InvalidShape;
    if (s.mask) |m| {
        if (s.bias != null or s.rel_bias != null or s.sinks != null or s.window != 0 or m.block == 0) return error.InvalidShape;
        if (m.stride * 32 * m.block < s.position + s.count or m.words.offset % 4 != 0 or m.words.len < s.count * m.stride * 4) return error.InvalidShape;
    }
    try checkAttentionChunk(s, keys, values, queries, output, 4);
    if (queries.offset % 16 != 0 or output.offset % 16 != 0 or scratch.offset % 16 != 0) return error.InvalidShape;
    const padded = attentionChunkRows(s.count);
    const tile_count = @divCeil(padded, 32);
    const capacity = scratch.len / 4;
    if (attentionChunkStripFloats(s.query_heads, 1, stripKeys(s, tile_count)) > capacity) return error.InvalidShape;
    const half = s.precision == .f16;
    var tile0: usize = 0;
    while (tile0 < tile_count) {
        // The widest strip of a group is its last tile's.
        var tiles: usize = 1;
        while (tile0 + tiles < tile_count and attentionChunkStripFloats(s.query_heads, tiles + 1, stripKeys(s, tile0 + tiles + 1)) <= capacity) tiles += 1;
        const row_stride = std.mem.alignForward(usize, stripKeys(s, tile0 + tiles), 32);
        const p: ChunkStripParams = .{
            .query_heads = @intCast(s.query_heads),
            .kv_heads = @intCast(s.kv_heads),
            .key_width = @intCast(s.key_width),
            .value_width = @intCast(s.value_width),
            .position = @intCast(s.position),
            .count = @intCast(s.count),
            .q_stride = @intCast(s.q_stride),
            .out_stride = @intCast(s.out_stride),
            .scale = s.scale,
            .tile0 = @intCast(tile0),
            .tiles = @intCast(tiles),
            .row_stride = @intCast(row_stride),
            .window = @intCast(s.window),
            .bias_extent = if (s.rel_bias) |r| @intCast(r.extent) else biasExtent(s.bias),
            .rel_stride = if (s.rel_bias) |r| @intCast(r.rel_stride) else 0,
            .mask_stride = if (s.mask) |m| @intCast(m.stride) else 0,
            .mask_block = if (s.mask) |m| @intCast(m.block) else 0,
        };
        const n: u32 = @intCast(tiles);
        const k_tile: usize = if (half and s.rel_bias != null) 128 else 32;
        const blocks: u32 = @intCast(s.query_heads * @divCeil(row_stride, k_tile));
        if (s.mask) |m|
            try self.dispatch2(if (half) .chunk_scores_h_masked else .chunk_scores_masked, &.{ queries, keys, scratch, m.words }, p, n, blocks, 128)
        else if (s.rel_bias) |r|
            try self.dispatch2(if (half) .chunk_scores_h_rel else .chunk_scores_rel, &.{ queries, keys, scratch, r.relative, r.weights }, p, n, blocks, 128)
        else if (s.bias) |x|
            try self.dispatch2(if (half) .chunk_scores_h_biased else .chunk_scores_biased, &.{ queries, keys, scratch, x.table }, p, n, blocks, 128)
        else
            try self.dispatch2(if (half) .chunk_scores_h else .chunk_scores, &.{ queries, keys, scratch }, p, n, blocks, 128);
        if (s.sinks) |x|
            try self.dispatch2(.chunk_stats_sink, &.{ scratch, x }, p, n, @intCast(s.query_heads), 256)
        else
            try self.dispatch2(.chunk_stats, &.{scratch}, p, n, @intCast(s.query_heads), 256);
        const v_fast = half and s.value_width == 128 and !self.generic_only;
        const v_cols: usize = if (v_fast) 128 else 32;
        try self.dispatch2(if (v_fast) .chunk_values_h_128 else if (half) .chunk_values_h else .chunk_values, &.{ scratch, values, output }, p, n, @intCast(s.query_heads * @divCeil(s.value_width, v_cols)), 128);
        tile0 += tiles;
    }
}
/// Keys the rows of tiles `[0, end)` see: up to the last row's own key,
/// never past the chunk.
fn keysSeen(s: AttentionChunkShape, end: usize) usize {
    return @min(s.position + @min(end * 32, attentionChunkRows(s.count)), s.position + s.count);
}
/// The widest strip of tiles `[0, end)`: every key they see, or with a
/// window at most the window and the 32-key alignment either side of it.
pub fn stripKeys(s: AttentionChunkShape, end: usize) usize {
    const seen = keysSeen(s, end);
    return if (s.window == 0) seen else @min(seen, s.window + 96);
}
fn attentionChunkParams(s: AttentionChunkShape) AttentionChunkParams {
    return .{ .query_heads = @intCast(s.query_heads), .kv_heads = @intCast(s.kv_heads), .key_width = @intCast(s.key_width), .value_width = @intCast(s.value_width), .position = @intCast(s.position), .count = @intCast(s.count), .q_stride = @intCast(s.q_stride), .out_stride = @intCast(s.out_stride), .scale = s.scale, .window = @intCast(s.window), .span_begin = @intCast(s.span.begin), .span_end = @intCast(s.span.end), .bias_extent = biasExtent(s.bias), .sinks = @intFromBool(s.sinks != null) };
}
/// `query_elem` is the queries' bytes per value: the cache's for the
/// chunk bodies, 4 for `attentionVerify`.
fn checkAttentionChunk(s: AttentionChunkShape, keys: Buffer, values: Buffer, queries: Buffer, output: Buffer, query_elem: usize) !void {
    if (s.query_heads == 0 or s.kv_heads == 0 or s.query_heads % s.kv_heads != 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (s.key_width == 0 or s.key_width % 8 != 0 or s.value_width == 0 or s.value_width % 8 != 0 or s.value_width > 512) return error.InvalidShape;
    if (s.count == 0 or s.count > max_chunk_rows or s.position > max_capacity - s.count) return error.InvalidShape;
    if (s.span.begin > s.span.end or s.span.end > s.count) return error.InvalidShape;
    if (s.q_stride < s.query_heads * s.key_width or s.out_stride < s.query_heads * s.value_width) return error.InvalidShape;
    if ((s.bias != null or s.rel_bias != null or s.sinks != null) and s.span.end != 0) return error.InvalidShape;
    if (s.bias != null and s.rel_bias != null) return error.InvalidShape;
    try checkModes(s.bias, s.sinks, s.count, s.query_heads);
    if (s.rel_bias) |r| {
        if (r.extent == 0 or r.extent > max_capacity or r.rel_stride < s.query_heads * 16 or r.rel_stride % 4 != 0) return error.InvalidShape;
        if (r.relative.offset % 16 != 0 or r.weights.offset % 16 != 0) return error.InvalidShape;
        if (r.relative.len < ((s.count - 1) * r.rel_stride + s.query_heads * 16) * 4 or r.weights.len < r.extent * 16 * 4) return error.InvalidShape;
    }
    const total = s.position + s.count;
    const rows = attentionChunkRows(s.count);
    try checkCache(s.precision, keys, values, total * s.kv_heads, s.key_width, s.value_width);
    if (queries.len < rows * s.q_stride * query_elem or output.len < rows * s.out_stride * 4) return error.InvalidShape;
    if (queries.offset % query_elem != 0) return error.InvalidShape;
}
