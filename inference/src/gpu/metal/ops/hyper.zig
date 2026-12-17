//! Hyper-connections and the engram block: the host side of
//! `kernels/hyper.metal`. Methods of `Backend`, which `root.zig` aliases so
//! callers write `backend.hyperNorm(…)`. A row of the residual is `streams`
//! slices of `width`, stream-major; `cpu.hyper` and `cpu.engram` are the
//! references (docs/models/qwen4.md § Forward pass).
const std = @import("std");
const root = @import("../root.zig");
const Backend = root.Backend;
const Buffer = root.Buffer;
const perElement = Backend.perElement;

/// Streams a row may hold: the CPU reference's bound.
pub const max_streams = @import("../../../cpu/root.zig").hyper.max_streams;

fn rowsFit(buffer: Buffer, rows: usize, stride: usize, width: usize) bool {
    return buffer.len >= ((rows - 1) * stride + width) * 4 and buffer.offset % 4 == 0;
}

pub const HyperNormParams = extern struct { width: u32, streams: u32, rows: u32, in_stride: u32, out_stride: u32, eps: f32 };
/// `cpu.hyper.groupedNorm` over `rows` rows: each stream's slice of `width`
/// RMS-normalized on its own, then scaled by `weight` (`streams · width`).
/// `output` may alias `input` exactly.
pub fn hyperNorm(self: *Backend, input: Buffer, weight: Buffer, output: Buffer, streams: usize, width: usize, rows: usize, in_stride: usize, out_stride: usize, eps: f32) !void {
    const n = streams * width;
    if (streams == 0 or streams > max_streams or width == 0 or rows == 0 or in_stride < n or out_stride < n or !(eps > 0)) return error.InvalidShape;
    if (!rowsFit(input, rows, in_stride, n) or !rowsFit(output, rows, out_stride, n) or weight.len < n * 4) return error.InvalidShape;
    const p: HyperNormParams = .{ .width = @intCast(width), .streams = @intCast(streams), .rows = @intCast(rows), .in_stride = @intCast(in_stride), .out_stride = @intCast(out_stride), .eps = eps };
    try self.dispatch2(.hyper_norm, &.{ input, weight, output }, p, @intCast(streams), @intCast(rows), 256);
}

pub const HyperGatesParams = extern struct { rank: u32, streams: u32, rows: u32, stride: u32, inject: u32, inv_streams: f32 };
/// The read's mix-down activations in place over `rows` rows of `stride`:
/// the first `rank` become silu(x / streams); with `alpha` (`rows ·
/// streams` floats), the `streams` inject values after them become
/// alpha = 2 σ(x / streams).
pub fn hyperGates(self: *Backend, down: Buffer, alpha: ?Buffer, rank: usize, streams: usize, rows: usize, stride: usize) !void {
    const per = rank + if (alpha != null) streams else 0;
    if (rank == 0 or streams == 0 or streams > max_streams or rows == 0 or stride < per or !rowsFit(down, rows, stride, per)) return error.InvalidShape;
    if (alpha) |a| if (a.len < rows * streams * 4 or a.offset % 4 != 0 or Buffer.overlaps(a, rows * streams * 4, down, ((rows - 1) * stride + per) * 4)) return error.InvalidShape;
    const p: HyperGatesParams = .{ .rank = @intCast(rank), .streams = @intCast(streams), .rows = @intCast(rows), .stride = @intCast(stride), .inject = @intFromBool(alpha != null), .inv_streams = 1.0 / @as(f32, @floatFromInt(streams)) };
    try self.dispatch(.hyper_gates, &.{ down, alpha orelse down }, p, perElement(per * rows), 256, .{});
}

pub const HyperMixParams = extern struct { width: u32, streams: u32, rows: u32, stride: u32, out_stride: u32, inv_streams: f32 };
/// The read's layer input over `rows` rows: `output[row][i] = Σ_c
/// σ(mix[row][c·width + i]) · normalized[row][c·width + i] / streams`;
/// `mix` and `normalized` share `stride`, and `width` is a multiple of 4.
pub fn hyperMix(self: *Backend, mix: Buffer, normalized: Buffer, output: Buffer, streams: usize, width: usize, rows: usize, stride: usize, out_stride: usize) !void {
    const n = streams * width;
    if (streams == 0 or streams > max_streams or width == 0 or width % 4 != 0 or rows == 0 or stride < n or out_stride < width) return error.InvalidShape;
    if (!rowsFit(mix, rows, stride, n) or !rowsFit(normalized, rows, stride, n) or !rowsFit(output, rows, out_stride, width)) return error.InvalidShape;
    const p: HyperMixParams = .{ .width = @intCast(width), .streams = @intCast(streams), .rows = @intCast(rows), .stride = @intCast(stride), .out_stride = @intCast(out_stride), .inv_streams = 1.0 / @as(f32, @floatFromInt(streams)) };
    try self.dispatch(.hyper_mix, &.{ mix, normalized, output }, p, perElement(width / 4 * rows), 256, .{});
}

pub const HyperWriteParams = extern struct { width: u32, streams: u32, rows: u32, stride: u32, out_stride: u32 };
/// `cpu.hyper.write` over `rows` rows: `residual[row][c·width + i] +=
/// alpha[row·streams + c] · output[row][i]`; `width` is a multiple of 4.
pub fn hyperWrite(self: *Backend, residual: Buffer, output: Buffer, alpha: Buffer, streams: usize, width: usize, rows: usize, stride: usize, out_stride: usize) !void {
    const n = streams * width;
    if (streams == 0 or streams > max_streams or width == 0 or width % 4 != 0 or rows == 0 or stride < n or out_stride < width) return error.InvalidShape;
    if (!rowsFit(residual, rows, stride, n) or !rowsFit(output, rows, out_stride, width) or alpha.len < rows * streams * 4) return error.InvalidShape;
    const p: HyperWriteParams = .{ .width = @intCast(width), .streams = @intCast(streams), .rows = @intCast(rows), .stride = @intCast(stride), .out_stride = @intCast(out_stride) };
    try self.dispatch(.hyper_write, &.{ residual, output, alpha }, p, perElement(width / 4 * rows), 256, .{});
}

pub const HyperExpandParams = extern struct { width: u32, streams: u32, rows: u32, stride: u32, in_stride: u32 };
/// Replicates each of `rows` input rows of `width` into every stream of
/// the residual row.
pub fn hyperExpand(self: *Backend, residual: Buffer, x: Buffer, streams: usize, width: usize, rows: usize, stride: usize, in_stride: usize) !void {
    const n = streams * width;
    if (streams == 0 or streams > max_streams or width == 0 or rows == 0 or stride < n or in_stride < width) return error.InvalidShape;
    if (!rowsFit(residual, rows, stride, n) or !rowsFit(x, rows, in_stride, width)) return error.InvalidShape;
    const p: HyperExpandParams = .{ .width = @intCast(width), .streams = @intCast(streams), .rows = @intCast(rows), .stride = @intCast(stride), .in_stride = @intCast(in_stride) };
    try self.dispatch(.hyper_expand, &.{ residual, x }, p, perElement(width * rows), 256, .{});
}

pub const EngramGateParams = extern struct { width: u32, streams: u32, rows: u32, stride: u32, value_stride: u32, scale: f32 };
/// The engram's per-stream gate over `rows` rows (`cpu.engram.block`):
/// `gated[row][c] = σ(sign(s) √max(|s|, 1e-6)) · value[row]`, s =
/// query[row][c] · key[row][c] / √width. `query`, `key`, and `gated` rows
/// share `stride`; `gated` must not overlap the others.
pub fn engramGate(self: *Backend, query: Buffer, key: Buffer, value: Buffer, gated: Buffer, streams: usize, width: usize, rows: usize, stride: usize, value_stride: usize) !void {
    const n = streams * width;
    if (streams == 0 or streams > max_streams or width == 0 or rows == 0 or stride < n or value_stride < width) return error.InvalidShape;
    if (!rowsFit(query, rows, stride, n) or !rowsFit(key, rows, stride, n) or !rowsFit(gated, rows, stride, n) or !rowsFit(value, rows, value_stride, width)) return error.InvalidShape;
    const span = ((rows - 1) * stride + n) * 4;
    if (Buffer.overlaps(gated, span, query, span) or Buffer.overlaps(gated, span, key, span) or Buffer.overlaps(gated, span, value, ((rows - 1) * value_stride + width) * 4)) return error.InvalidShape;
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(width))));
    const p: EngramGateParams = .{ .width = @intCast(width), .streams = @intCast(streams), .rows = @intCast(rows), .stride = @intCast(stride), .value_stride = @intCast(value_stride), .scale = scale };
    try self.dispatch2(.engram_gate, &.{ query, key, value, gated }, p, @intCast(streams), @intCast(rows), 256);
}

pub const EngramConvParams = extern struct { channels: u32, rows: u32, stride: u32, taps: u32, dilation: u32, history: u32 };
/// The engram's dilated causal conv over `rows` consecutive rows of
/// `channels` (`cpu.engram.block`'s tail): `residual[t] += gated[t] +
/// silu(Σ_j weights[ch][j] · conv_in[t − (taps − 1 − j)·dilation])`, rows
/// before the first read from `history` (`[channel][(taps − 1)·dilation]`,
/// oldest first), which then keeps the newest inputs. `conv_in`, `gated`,
/// and `residual` rows share `stride`.
pub fn engramConv(self: *Backend, conv_in: Buffer, gated: Buffer, residual: Buffer, history: Buffer, weights: Buffer, channels: usize, rows: usize, stride: usize, taps: usize, dilation: usize) !void {
    if (channels == 0 or rows == 0 or taps < 2 or dilation == 0 or stride < channels) return error.InvalidShape;
    const kept = (taps - 1) * dilation;
    if (!rowsFit(conv_in, rows, stride, channels) or !rowsFit(gated, rows, stride, channels) or !rowsFit(residual, rows, stride, channels)) return error.InvalidShape;
    if (history.len < channels * kept * 4 or weights.len < channels * taps * 4) return error.InvalidShape;
    const p: EngramConvParams = .{ .channels = @intCast(channels), .rows = @intCast(rows), .stride = @intCast(stride), .taps = @intCast(taps), .dilation = @intCast(dilation), .history = @intCast(kept) };
    try self.dispatch(.engram_conv, &.{ conv_in, gated, residual, history, weights }, p, perElement(channels), 256, .{});
}
