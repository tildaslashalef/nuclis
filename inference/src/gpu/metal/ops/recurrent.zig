//! Recurrent layers: DeltaNet steps and the short convolutions: the host side of `kernels/recurrent.metal`. Methods of `Backend`,
//! which `root.zig` aliases so callers write `backend.delta(…)`.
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

pub const DeltaParams = extern struct { qheads: u32, vheads: u32, keys: u32, values: u32, scale: f32, group: u32 };
/// `grouped`: value head h reads Q/K head h / (vheads / qheads) (Fish's
/// `repeat_interleave`) instead of h % qheads (llama.cpp's tiled order).
pub const DeltaShape = struct { qheads: usize, vheads: usize, keys: usize, values: usize, scale: f32, grouped: bool = false };
/// Nontransactional in-place state update: a failed command buffer leaves
/// partially updated state; the owning session must be reset.
pub fn delta(self: *Backend, state: Buffer, qkv: Buffer, decay_log: Buffer, beta: Buffer, output: Buffer, s: DeltaShape) !void {
    if (s.qheads == 0 or s.vheads == 0 or s.keys == 0 or s.values == 0 or s.vheads % s.qheads != 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (state.len < s.vheads * s.values * s.keys * 4 or qkv.len < (2 * s.qheads * s.keys + s.vheads * s.values) * 4 or decay_log.len < s.vheads * 4 or beta.len < s.vheads * 4 or output.len < s.vheads * s.values * 4) return error.InvalidShape;
    const p: DeltaParams = .{ .qheads = @intCast(s.qheads), .vheads = @intCast(s.vheads), .keys = @intCast(s.keys), .values = @intCast(s.values), .scale = s.scale, .group = if (s.grouped) @intCast(s.vheads / s.qheads) else 0 };
    try self.dispatch(.delta, &.{ state, qkv, decay_log, beta, output }, p, @intCast(s.vheads * s.values), 32, .{});
}
pub const DeltaChunkParams = extern struct { qheads: u32, vheads: u32, keys: u32, values: u32, count: u32, in_stride: u32, gate_stride: u32, out_stride: u32, scale: f32, group: u32 };
/// `count` tokens of one layer: `qkv` rows `[token][in_stride]` laid out
/// as `nu_delta`'s input (q, k, then v per head), `decay_log`/`beta` rows
/// `[token][gate_stride]`, `output` rows `[token][out_stride]` at
/// `head * values`. State `[head][value][key]` is updated in place.
/// `grouped` as in `DeltaShape`. `gram` (`deltaGramFloats` floats the
/// dispatches own) runs the two-dispatch form, the same bits sooner.
pub const DeltaChunkShape = struct { qheads: usize, vheads: usize, keys: usize, values: usize, count: usize, in_stride: usize, gate_stride: usize, out_stride: usize, scale: f32, grouped: bool = false, gram: ?Buffer = null };
/// Rows the `qkv` buffer must hold for `count` tokens (the kernel walks
/// 32-token sub-chunks; rows past `count` are masked, never read).
pub fn deltaChunkRows(count: usize) usize {
    return @divCeil(count, 32) * 32;
}
/// Floats of one (value head, sub-chunk) entry: `NU_DELTA_GRAM`.
const delta_gram_entry = 2144;
/// Floats of scratch `DeltaChunkShape.gram` needs for `count` tokens.
pub fn deltaGramFloats(vheads: usize, count: usize) usize {
    return vheads * @divCeil(count, 32) * delta_gram_entry;
}
/// Chunkwise DeltaNet: one dispatch per layer for a prefill chunk,
/// threadgroup per (value head, 32 value rows), 32-token sub-chunks.
/// Nontransactional like `delta`: a failed command buffer leaves partial
/// state and the session must be reset.
pub fn deltaChunk(self: *Backend, state: Buffer, qkv: Buffer, decay_log: Buffer, beta: Buffer, output: Buffer, s: DeltaChunkShape) !void {
    if (s.qheads == 0 or s.vheads == 0 or s.keys == 0 or s.values == 0 or s.vheads % s.qheads != 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (s.keys % 8 != 0 or s.values % 32 != 0 or s.count == 0 or s.count > 4096) return error.InvalidShape;
    const qkv_row = 2 * s.qheads * s.keys + s.vheads * s.values;
    if (s.in_stride < qkv_row or s.gate_stride < s.vheads or s.out_stride < s.vheads * s.values) return error.InvalidShape;
    const rows = deltaChunkRows(s.count);
    if (state.len < s.vheads * s.values * s.keys * 4) return error.InvalidShape;
    if (qkv.len < rows * s.in_stride * 4 or decay_log.len < s.count * s.gate_stride * 4 or beta.len < s.count * s.gate_stride * 4 or output.len < s.count * s.out_stride * 4) return error.InvalidShape;
    const p: DeltaChunkParams = .{ .qheads = @intCast(s.qheads), .vheads = @intCast(s.vheads), .keys = @intCast(s.keys), .values = @intCast(s.values), .count = @intCast(s.count), .in_stride = @intCast(s.in_stride), .gate_stride = @intCast(s.gate_stride), .out_stride = @intCast(s.out_stride), .scale = s.scale, .group = if (s.grouped) @intCast(s.vheads / s.qheads) else 0 };
    const groups: u32 = @intCast(s.vheads * (s.values / 32));
    if (s.gram) |gram| {
        if (gram.len < deltaGramFloats(s.vheads, s.count) * 4 or gram.offset % 4 != 0) return error.InvalidShape;
        try self.dispatch2(.delta_chunk_gram, &.{ qkv, decay_log, beta, gram }, p, @intCast(s.vheads), @intCast(@divCeil(s.count, 32)), 128);
        return self.dispatch(.delta_chunk_split, &.{ state, qkv, gram, output }, p, groups, 128, .{});
    }
    try self.dispatch(.delta_chunk, &.{ state, qkv, decay_log, beta, output }, p, groups, 128, .{});
}
/// A verify batch's rows for `deltaRows` and the tape `deltaReplay` reads:
/// `count` rows written, `capacity` the rows the tape holds. The other
/// fields are `deltaChunk`'s (`grouped` as in `DeltaShape`; a replay passes
/// the value its rows were written with).
pub const DeltaRowsShape = struct { qheads: usize, vheads: usize, keys: usize, values: usize, count: usize, capacity: usize, in_stride: usize = 0, gate_stride: usize = 0, out_stride: usize = 0, scale: f32 = 1, grouped: bool = false };
pub const DeltaRowsParams = extern struct { qheads: u32, vheads: u32, keys: u32, values: u32, count: u32, in_stride: u32, gate_stride: u32, out_stride: u32, key_stride: u32, corr_offset: u32, scale: f32, group: u32 };
pub const DeltaReplayParams = extern struct { qheads: u32, vheads: u32, keys: u32, values: u32, count: u32, key_stride: u32, corr_offset: u32, group: u32 };
/// Floats a one-layer tape of `capacity` rows takes: per row the
/// normalized keys and the decays, then per row the corrections.
pub fn deltaTapeFloats(s: DeltaRowsShape) usize {
    return s.capacity * (s.qheads * s.keys + s.vheads + s.vheads * s.values);
}
fn deltaTapeShape(s: DeltaRowsShape, tape: Buffer) !struct { key_stride: u32, corr_offset: u32, group: u32 } {
    if (s.qheads == 0 or s.vheads == 0 or s.keys == 0 or s.values == 0 or s.vheads % s.qheads != 0) return error.InvalidShape;
    if (s.keys % 32 != 0 or s.keys > 128 or s.count > s.capacity or tape.len < deltaTapeFloats(s) * 4) return error.InvalidShape;
    const key_stride = s.qheads * s.keys + s.vheads;
    return .{ .key_stride = @intCast(key_stride), .corr_offset = @intCast(s.capacity * key_stride), .group = if (s.grouped) @intCast(s.vheads / s.qheads) else 0 };
}
/// Verify rows token by token without writing `state`: `nu_delta`'s
/// arithmetic per row, outputs as `deltaChunk` lays them out, and the
/// rows' tape for `deltaReplay`. One to `capacity` rows.
pub fn deltaRows(self: *Backend, state: Buffer, qkv: Buffer, decay_log: Buffer, beta: Buffer, output: Buffer, tape: Buffer, s: DeltaRowsShape) !void {
    const t = try deltaTapeShape(s, tape);
    if (s.count == 0 or !std.math.isFinite(s.scale) or s.scale <= 0) return error.InvalidShape;
    if (s.in_stride < 2 * s.qheads * s.keys + s.vheads * s.values or s.gate_stride < s.vheads or s.out_stride < s.vheads * s.values) return error.InvalidShape;
    if (state.len < s.vheads * s.values * s.keys * 4 or qkv.len < s.count * s.in_stride * 4 or decay_log.len < s.count * s.gate_stride * 4 or beta.len < s.count * s.gate_stride * 4 or output.len < s.count * s.out_stride * 4) return error.InvalidShape;
    const p: DeltaRowsParams = .{ .qheads = @intCast(s.qheads), .vheads = @intCast(s.vheads), .keys = @intCast(s.keys), .values = @intCast(s.values), .count = @intCast(s.count), .in_stride = @intCast(s.in_stride), .gate_stride = @intCast(s.gate_stride), .out_stride = @intCast(s.out_stride), .key_stride = t.key_stride, .corr_offset = t.corr_offset, .scale = s.scale, .group = t.group };
    try self.dispatch(.delta_rows, &.{ state, qkv, decay_log, beta, output, tape }, p, @intCast(s.vheads * s.values), 32, .{});
}
/// Applies a `deltaRows` tape's first `count` rows to `state` in place:
/// the state after `count` decode steps. Nontransactional like `delta`.
pub fn deltaReplay(self: *Backend, state: Buffer, tape: Buffer, s: DeltaRowsShape) !void {
    const t = try deltaTapeShape(s, tape);
    if (s.count == 0 or state.len < s.vheads * s.values * s.keys * 4) return error.InvalidShape;
    const p: DeltaReplayParams = .{ .qheads = @intCast(s.qheads), .vheads = @intCast(s.vheads), .keys = @intCast(s.keys), .values = @intCast(s.values), .count = @intCast(s.count), .key_stride = t.key_stride, .corr_offset = t.corr_offset, .group = t.group };
    try self.dispatch(.delta_replay, &.{ state, tape }, p, @intCast(s.vheads * s.values), 32, .{});
}
pub const ConvParams = extern struct { channels: u32, taps: u32, silu: u32 = 0 };
pub fn convolution(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize) !void {
    return convolutionStep(self, history, input, weights, output, channels, taps, false);
}
/// `convolution` and `silu` of its output in one dispatch, the same bits.
pub fn convolutionSilu(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize) !void {
    return convolutionStep(self, history, input, weights, output, channels, taps, true);
}
fn convolutionStep(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize, activate: bool) !void {
    if (channels == 0 or taps < 2 or taps > 32 or history.len < channels * (taps - 1) * 4 or input.len < channels * 4 or weights.len < channels * taps * 4 or output.len < channels * 4) return error.InvalidShape;
    try self.dispatch(.convolution, &.{ history, input, weights, output }, ConvParams{ .channels = @intCast(channels), .taps = @intCast(taps), .silu = @intFromBool(activate) }, perElement(channels), 256, .{});
}
pub const ConvRowsParams = extern struct { channels: u32, taps: u32, rows: u32, stride: u32, silu: u32 = 0 };
/// Causal convolution over `rows` token rows (stride `stride`) reading the
/// pre-chunk inputs from `history`; bit-identical to `rows` sequential
/// `convolution` calls. Does not touch `history`: call
/// `convolutionHistory` afterwards.
pub fn convolutionRows(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize, rows: usize, stride: usize) !void {
    return convolutionChunk(self, history, input, weights, output, channels, taps, rows, stride, false);
}
/// `convolutionRows` and `silu` of its output in one dispatch, the same bits.
pub fn convolutionRowsSilu(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize, rows: usize, stride: usize) !void {
    return convolutionChunk(self, history, input, weights, output, channels, taps, rows, stride, true);
}
fn convolutionChunk(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, output: Buffer, channels: usize, taps: usize, rows: usize, stride: usize, activate: bool) !void {
    if (channels == 0 or taps < 2 or taps > 32 or rows == 0 or stride < channels) return error.InvalidShape;
    if (history.len < channels * (taps - 1) * 4 or input.len < ((rows - 1) * stride + channels) * 4 or weights.len < channels * taps * 4 or output.len < ((rows - 1) * stride + channels) * 4) return error.InvalidShape;
    const p: ConvRowsParams = .{ .channels = @intCast(channels), .taps = @intCast(taps), .rows = @intCast(rows), .stride = @intCast(stride), .silu = @intFromBool(activate) };
    try self.dispatch2(.convolution_rows, &.{ history, input, weights, output }, p, perElement(channels), @intCast(@divCeil(rows, 16)), 256);
}
/// Shifts the last `taps - 1` inputs of the chunk into `history`.
pub fn convolutionHistory(self: *Backend, history: Buffer, input: Buffer, channels: usize, taps: usize, rows: usize, stride: usize) !void {
    if (channels == 0 or taps < 2 or taps > 32 or rows == 0 or stride < channels) return error.InvalidShape;
    if (history.len < channels * (taps - 1) * 4 or input.len < ((rows - 1) * stride + channels) * 4) return error.InvalidShape;
    const p: ConvRowsParams = .{ .channels = @intCast(channels), .taps = @intCast(taps), .rows = @intCast(rows), .stride = @intCast(stride) };
    try self.dispatch(.convolution_history, &.{ history, input }, p, perElement(channels), 256, .{});
}
pub const ConvHistoryBatchParams = extern struct { channels: u32, taps: u32, rows: u32, stride: u32, layers: u32, history_layer_stride: u32, tape_layer_stride: u32 };
/// Shifts `rows` taped inputs into `layers` uniform-stride convolution
/// histories in a single 2-D dispatch.
pub fn convolutionHistoryBatch(self: *Backend, history_base: Buffer, tape_base: Buffer, channels: usize, taps: usize, rows: usize, stride: usize, layers: usize, history_layer_stride: usize, tape_layer_stride: usize) !void {
    if (channels == 0 or taps < 2 or taps > 32 or rows == 0 or stride < channels or layers == 0) return error.InvalidShape;
    const hist_need = channels * (taps - 1);
    const tape_need = (rows - 1) * stride + channels;
    if (history_layer_stride < hist_need or tape_layer_stride < tape_need) return error.InvalidShape;
    if (history_base.len < ((layers - 1) * history_layer_stride + hist_need) * 4) return error.InvalidShape;
    if (tape_base.len < ((layers - 1) * tape_layer_stride + tape_need) * 4) return error.InvalidShape;
    const p: ConvHistoryBatchParams = .{
        .channels = @intCast(channels),
        .taps = @intCast(taps),
        .rows = @intCast(rows),
        .stride = @intCast(stride),
        .layers = @intCast(layers),
        .history_layer_stride = @intCast(history_layer_stride),
        .tape_layer_stride = @intCast(tape_layer_stride),
    };
    try self.dispatch2(.convolution_history_batch, &.{ history_base, tape_base }, p, perElement(channels), @intCast(layers), 256);
}
pub const ShortConvParams = extern struct { channels: u32, taps: u32, rows: u32, stride: u32, out_stride: u32, heads: u32, dyn_stride: u32, root: f32, tape_stride: u32 = 0 };
/// Per-head taps for `shortConvolution`: `taps` holds `[row][heads][taps]`
/// F32 rows `stride` floats apart, lag 0 the current input.
pub const DynamicTaps = struct { taps: Buffer, heads: usize, stride: usize };
/// `cpu.recurrent.shortConvolution` over `rows` token rows (input stride
/// `stride`, output stride `out_stride`): `(x + conv(x) + dyn(x)) / √n`,
/// reading the pre-chunk inputs from `history` as `convolutionRows` does
/// and leaving it: `convolutionHistory` advances it. The output must not
/// overlap the other buffers.
pub fn shortConvolution(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, dynamic: ?DynamicTaps, output: Buffer, channels: usize, taps: usize, rows: usize, stride: usize, out_stride: usize) !void {
    return shortConvolutionImpl(self, history, input, weights, dynamic, output, null, channels, taps, rows, stride, out_stride, 0);
}
/// `shortConvolution` that also writes each input row into `tape` at
/// `tape_stride`, saving a separate copy/gather dispatch on verify batches.
pub fn shortConvolutionTaped(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, dynamic: ?DynamicTaps, output: Buffer, tape: Buffer, channels: usize, taps: usize, rows: usize, stride: usize, out_stride: usize, tape_stride: usize) !void {
    if (tape_stride < channels) return error.InvalidShape;
    return shortConvolutionImpl(self, history, input, weights, dynamic, output, tape, channels, taps, rows, stride, out_stride, tape_stride);
}
fn shortConvolutionImpl(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, dynamic: ?DynamicTaps, output: Buffer, tape: ?Buffer, channels: usize, taps: usize, rows: usize, stride: usize, out_stride: usize, tape_stride: usize) !void {
    if (channels == 0 or taps < 2 or taps > 32 or rows == 0 or stride < channels or out_stride < channels) return error.InvalidShape;
    const in_len = ((rows - 1) * stride + channels) * 4;
    const out_len = ((rows - 1) * out_stride + channels) * 4;
    if (history.len < channels * (taps - 1) * 4 or input.len < in_len or weights.len < channels * taps * 4 or output.len < out_len) return error.InvalidShape;
    if (Buffer.overlaps(output, out_len, input, in_len) or Buffer.overlaps(output, out_len, history, channels * (taps - 1) * 4) or Buffer.overlaps(output, out_len, weights, channels * taps * 4)) return error.InvalidShape;
    if (tape) |tp| {
        const tape_len = ((rows - 1) * tape_stride + channels) * 4;
        if (tp.len < tape_len or Buffer.overlaps(tp, tape_len, input, in_len) or Buffer.overlaps(tp, tape_len, output, out_len)) return error.InvalidShape;
    }
    var p: ShortConvParams = .{ .channels = @intCast(channels), .taps = @intCast(taps), .rows = @intCast(rows), .stride = @intCast(stride), .out_stride = @intCast(out_stride), .heads = 1, .dyn_stride = 0, .root = @floatCast(@sqrt(@as(f64, @floatFromInt(taps + 1)))), .tape_stride = @intCast(tape_stride) };
    const gx = perElement(channels);
    const gy: u32 = @intCast(@divCeil(rows, 16));
    const tape_buf = tape orelse output;
    if (dynamic) |d| {
        const taps_len = ((rows - 1) * d.stride + d.heads * taps) * 4;
        if (d.heads == 0 or channels % d.heads != 0 or d.stride < d.heads * taps or d.taps.len < taps_len or d.taps.offset % 4 != 0 or Buffer.overlaps(output, out_len, d.taps, taps_len)) return error.InvalidShape;
        p.heads = @intCast(d.heads);
        p.dyn_stride = @intCast(d.stride);
        p.root = @floatCast(@sqrt(@as(f64, @floatFromInt(2 * taps + 1))));
        try self.dispatch2(.short_convolution_dynamic, &.{ history, input, weights, output, d.taps, tape_buf }, p, gx, gy, 256);
    } else try self.dispatch2(.short_convolution, &.{ history, input, weights, output, input, tape_buf }, p, gx, gy, 256);
}

pub const KvConvNormParams = extern struct { kv_heads: u32, head_size: u32, taps: u32, root: f32, qk_clip: f32, eps: f32 };
/// Single-token fused K/V post-projection: static (+ optional dynamic) short
/// convolution + history shift + l2Clip(K) / rmsNorm(V) + store to F32 or F16
/// cache slots in one dispatch.
pub fn kvConvNormStore(self: *Backend, history_kv: Buffer, proj_kv: Buffer, conv_w_kv: Buffer, k_slot: Buffer, v_slot: Buffer, dynamic_kv: ?Buffer, kv_heads: usize, head_size: usize, taps: usize, qk_clip: f32, eps: f32, precision: Precision) !void {
    if (kv_heads == 0 or head_size == 0 or head_size > 256 or head_size % 32 != 0 or taps < 2 or taps > 32) return error.InvalidShape;
    if (!std.math.isFinite(qk_clip) or qk_clip <= 0 or !std.math.isFinite(eps) or !(eps > 0)) return error.InvalidShape;
    if (precision != .f32 and precision != .f16) return error.InvalidShape;
    const kw = kv_heads * head_size;
    const elem_bytes: usize = if (precision == .f16) 2 else 4;
    if (history_kv.len < 2 * kw * (taps - 1) * 4 or proj_kv.len < 2 * kw * 4 or conv_w_kv.len < 2 * kw * taps * 4) return error.InvalidShape;
    if (k_slot.len < kw * elem_bytes or v_slot.len < kw * elem_bytes) return error.InvalidShape;
    if (dynamic_kv) |d| if (d.len < 2 * kv_heads * taps * 4) return error.InvalidShape;
    const dyn = dynamic_kv != null;
    const p: KvConvNormParams = .{
        .kv_heads = @intCast(kv_heads),
        .head_size = @intCast(head_size),
        .taps = @intCast(taps),
        .root = @floatCast(@sqrt(@as(f64, @floatFromInt(if (dyn) 2 * taps + 1 else taps + 1)))),
        .qk_clip = qk_clip,
        .eps = eps,
    };
    const kernel: Kernel = switch (precision) {
        .f32 => if (dyn) .kv_conv_norm_store_dyn_f32 else .kv_conv_norm_store_f32,
        .f16 => if (dyn) .kv_conv_norm_store_dyn_f16 else .kv_conv_norm_store_f16,
        else => unreachable,
    };
    try self.dispatch(kernel, &.{ history_kv, proj_kv, conv_w_kv, k_slot, v_slot, dynamic_kv orelse proj_kv }, p, @intCast(2 * kv_heads), 32, .{});
}

pub const ShortConvStepResParams = extern struct { channels: u32, taps: u32, save_state: u32, root: f32 };
/// Single-token static `shortConvolution` + in-place history shift + residual
/// update: when `state_slot` is given, saves `cur` there and sets `cur = out`;
/// otherwise `cur += out`.
pub fn shortConvStepRes(self: *Backend, history: Buffer, input: Buffer, weights: Buffer, cur: Buffer, state_slot: ?Buffer, channels: usize, taps: usize) !void {
    if (channels == 0 or taps < 2 or taps > 32) return error.InvalidShape;
    if (history.len < channels * (taps - 1) * 4 or input.len < channels * 4 or weights.len < channels * taps * 4 or cur.len < channels * 4) return error.InvalidShape;
    if (state_slot) |s| if (s.len < channels * 4 or Buffer.overlaps(s, channels * 4, cur, channels * 4)) return error.InvalidShape;
    const p: ShortConvStepResParams = .{
        .channels = @intCast(channels),
        .taps = @intCast(taps),
        .save_state = if (state_slot != null) 1 else 0,
        .root = @floatCast(@sqrt(@as(f64, @floatFromInt(taps + 1)))),
    };
    try self.dispatch(.short_conv_step_res, &.{ history, input, weights, cur, state_slot orelse cur }, p, perElement(channels), 256, .{});
}
