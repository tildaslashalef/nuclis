//! Cohere Transcribe's boundary head: the host side of
//! `kernels/cohere_heads.metal`. Methods of `Backend`, which `root.zig`
//! aliases. Each checks its buffers against the shape.
const std = @import("std");
const root = @import("../root.zig");
const CohereRowsParams = @import("cohere.zig").CohereRowsParams;
const Backend = root.Backend;
const Buffer = root.Buffer;
const perElement = Backend.perElement;

/// `buffer` holds `floats` values at a float4 boundary.
fn fits(buffer: Buffer, floats: usize) bool {
    return buffer.offset % 16 == 0 and buffer.len >= floats * 4;
}
fn rowShape(width: usize, rows: usize) bool {
    return width > 0 and width % 4 == 0 and rows > 0 and rows <= std.math.maxInt(u32) / width;
}

pub const CohereMomentsParams = extern struct { width: u32, rows: u32, eps: f32 };
/// One-group GroupNorm's statistics over `rows` packed rows of `x`:
/// `stats` gets the mean and 1 / √(variance + `eps`). `moments` is scratch,
/// two values a row.
pub fn cohereMoments(self: *Backend, x: Buffer, moments: Buffer, stats: Buffer, width: usize, rows: usize, eps: f32) !void {
    if (!rowShape(width, rows) or !(eps > 0) or !fits(x, width * rows) or !fits(moments, 2 * rows) or !fits(stats, 2)) return error.InvalidShape;
    const p: CohereMomentsParams = .{ .width = @intCast(width), .rows = @intCast(rows), .eps = eps };
    try self.dispatch(.cohere_row_moments, &.{ x, moments }, p, @intCast(rows), 32, .{});
    try self.dispatch(.cohere_moments, &.{ moments, stats }, p, 1, 32, .{});
}
pub const CohereGatherParams = extern struct { inputs: u32, frames: u32, taps: u32, dilation: u32 };
/// A GroupNorm read by `cohereGather`: `stats` from `cohereMoments`.
pub const CohereGroupNorm = struct { weight: Buffer, bias: Buffer, stats: Buffer };
/// The rows a centred dilated convolution multiplies, `inputs · taps` values
/// a frame (`cohere_heads.gather`), of `x` or of its GroupNorm.
pub fn cohereGather(self: *Backend, x: Buffer, norm: ?CohereGroupNorm, output: Buffer, inputs: usize, frames: usize, taps: usize, dilation: usize) !void {
    if (taps % 2 == 0 or dilation == 0 or !rowShape(inputs, frames) or taps > std.math.maxInt(u32) / (inputs * frames) or dilation > (std.math.maxInt(u32) - frames) / taps) return error.InvalidShape;
    const count = inputs * frames;
    if (!fits(x, count) or !fits(output, count * taps) or Buffer.overlaps(x, count * 4, output, count * taps * 4)) return error.InvalidShape;
    const p: CohereGatherParams = .{ .inputs = @intCast(inputs), .frames = @intCast(frames), .taps = @intCast(taps), .dilation = @intCast(dilation) };
    const n = norm orelse return self.dispatch(.cohere_gather, &.{ x, output }, p, perElement(count), 256, .{});
    if (!fits(n.weight, inputs) or !fits(n.bias, inputs) or !fits(n.stats, 2)) return error.InvalidShape;
    try self.dispatch(.cohere_norm_gather, &.{ x, n.weight, n.bias, n.stats, output }, p, perElement(count), 256, .{});
}
pub const CohereSubframesParams = extern struct { width: u32, frames: u32, factor: u32 };
/// `x[t][i] += x_bias[i] + rows[t / factor][i] + rows_bias[i] +
/// subframes[t % factor][i]` over `frames` packed rows.
pub fn cohereSubframes(self: *Backend, x: Buffer, x_bias: Buffer, rows: Buffer, rows_bias: Buffer, subframes: Buffer, width: usize, frames: usize, factor: usize) !void {
    if (!rowShape(width, frames) or factor == 0 or factor > std.math.maxInt(u32)) return error.InvalidShape;
    if (!fits(x, width * frames) or !fits(x_bias, width) or !fits(rows, @divCeil(frames, factor) * width) or !fits(rows_bias, width) or !fits(subframes, factor * width)) return error.InvalidShape;
    try self.dispatch(.cohere_subframes, &.{ x, x_bias, rows, rows_bias, subframes }, CohereSubframesParams{ .width = @intCast(width), .frames = @intCast(frames), .factor = @intCast(factor) }, perElement(width * frames / 4), 256, .{});
}
/// `x[r][i] = gelu(x[r][i] + bias[i])`, the exact (erf) GELU.
pub fn cohereBiasGelu(self: *Backend, x: Buffer, bias: Buffer, width: usize, rows: usize) !void {
    if (!rowShape(width, rows) or !fits(x, width * rows) or !fits(bias, width)) return error.InvalidShape;
    try self.dispatch(.cohere_bias_gelu, &.{ x, bias }, CohereRowsParams{ .width = @intCast(width), .rows = @intCast(rows), .factor = 1 }, perElement(width * rows), 256, .{});
}
pub const CohereClassifyParams = extern struct { width: u32, rows: u32, outputs: u32 };
/// `output = x · weightᵀ + bias` for a few outputs (`[outputs][width]`).
pub fn cohereClassify(self: *Backend, x: Buffer, weight: Buffer, bias: Buffer, output: Buffer, width: usize, rows: usize, outputs: usize) !void {
    if (!rowShape(width, rows) or outputs == 0 or outputs > 16 or rows > std.math.maxInt(u32) / outputs) return error.InvalidShape;
    if (!fits(x, width * rows) or !fits(weight, outputs * width) or !fits(bias, outputs) or !fits(output, rows * outputs)) return error.InvalidShape;
    try self.dispatch(.cohere_classify, &.{ x, weight, bias, output }, CohereClassifyParams{ .width = @intCast(width), .rows = @intCast(rows), .outputs = @intCast(outputs) }, perElement(rows * outputs), 256, .{});
}
