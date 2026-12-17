//! Hyper-connections (a gated multi-stream residual): the residual is
//! `streams × width` values, stream-major, in place of one row. A layer
//! reads it into one input row (`read`) and adds its output back to every
//! stream with a per-stream gate (`write`). The equations and the GGUF
//! packing are in docs/models/qwen4.md § Forward pass.
const std = @import("std");
const cpu = @import("root.zig");
const vector = @import("vector.zig");

pub const Error = cpu.Error || error{NonFiniteResult};

/// The residual streams this module mixes at most; bounds stack scratch.
pub const max_streams = 8;

/// One read's weights, borrowed. `down` maps the normalized residual
/// (`streams · width` columns) to `rank` mix-down rows, followed by
/// `streams` inject rows when the read feeds a `write`; `up` maps `rank`
/// back to `streams · width` mix weights. `norm` (`streams · width`)
/// scales each stream after its own RMS normalization.
pub const Weights = struct {
    norm: []const f32,
    down: cpu.Matrix,
    up: cpu.Matrix,
    streams: usize,
    rank: usize,
};

/// F32 scratch `read` needs for a residual of `streams · width` values.
pub fn scratchLen(w: Weights) usize {
    const residual = w.norm.len;
    return 2 * residual + w.rank + w.streams + cpu.matvecScratch(@max(residual, w.rank));
}

/// `residual` (`streams · width`) → `input` (`width`):
/// Ĥ = norm(H), d = silu(down · Ĥ / streams), m = σ(up · d),
/// input = Σ_c m[c] ⊙ Ĥ[c] / streams. With `alpha` (`streams` values) the
/// down matrix carries the inject rows and alpha[c] = 2 σ(inject · Ĥ / streams);
/// without it the matrix has exactly `rank` rows (the output head's read).
pub fn read(io: std.Io, w: Weights, residual: []const f32, epsilon: f32, input: []f32, alpha: ?[]f32, scratch: []f32) Error!void {
    const streams = w.streams;
    if (streams == 0 or streams > max_streams or residual.len != w.norm.len or residual.len != streams * input.len) return error.InvalidShape;
    const down_rows = w.rank + if (alpha != null) streams else 0;
    if (w.down.columns != residual.len or w.down.rows != down_rows or w.up.columns != w.rank or w.up.rows != residual.len) return error.InvalidShape;
    if (alpha) |a| if (a.len != streams) return error.InvalidShape;
    if (scratch.len < scratchLen(w)) return error.ScratchTooSmall;
    const width = input.len;
    const normalized = scratch[0..residual.len];
    const mix = scratch[residual.len..][0..residual.len];
    const down = scratch[2 * residual.len ..][0..down_rows];
    const decode = scratch[2 * residual.len + w.rank + streams ..];
    try groupedNorm(residual, normalized, w.norm, streams, epsilon);
    try cpu.matvec(io, w.down, normalized, down, decode);
    const s: f32 = @floatFromInt(streams);
    if (alpha) |a| for (a, down[w.rank..][0..streams]) |*out, x| {
        out.* = 2 * vector.sigmoid(x / s);
    };
    for (down[0..w.rank]) |*x| x.* = vector.silu(x.* / s);
    try cpu.matvec(io, w.up, down[0..w.rank], mix, decode);
    for (input, 0..) |*out, i| {
        var sum: f32 = 0;
        for (0..streams) |c| sum += vector.sigmoid(mix[c * width + i]) * normalized[c * width + i];
        out.* = sum / s;
    }
    for (input) |x| if (!std.math.isFinite(x)) return error.NonFiniteResult;
}

/// H[c] += alpha[c] · output for every stream c, in place.
pub fn write(residual: []f32, output: []const f32, alpha: []const f32) Error!void {
    if (alpha.len == 0 or residual.len != alpha.len * output.len) return error.InvalidShape;
    for (alpha, 0..) |a, c| for (residual[c * output.len ..][0..output.len], output) |*h, y| {
        h.* += a * y;
    };
}

/// RMS-normalizes each of `streams` equal slices of `input` on its own, then
/// scales the whole by `weight` (the GGUF's stored values, as they are).
pub fn groupedNorm(input: []const f32, output: []f32, weight: []const f32, streams: usize, epsilon: f32) Error!void {
    if (streams == 0 or input.len % streams != 0 or output.len != input.len or weight.len != input.len) return error.InvalidShape;
    const width = input.len / streams;
    for (0..streams) |c| try vector.rmsNorm(input[c * width ..][0..width], output[c * width ..][0..width], epsilon);
    for (output, weight) |*x, g| x.* *= g;
}

fn f32Matrix(rows: usize, columns: usize, values: []const f32) cpu.Matrix {
    return .{ .encoding = 0, .rows = rows, .columns = columns, .bytes = std.mem.sliceAsBytes(values) };
}

test "a read with zero mix-down weights averages the normalized streams at gate one half" {
    // Two streams of width 2, rank 1: down and up are all zero, so d = 0,
    // m = σ(0) = ½ everywhere, and input = (½ Ĥ[0] + ½ Ĥ[1]) / 2.
    const residual = [_]f32{ 3, 4, -1, 1 };
    const norm = [_]f32{ 1, 1, 2, 2 };
    const down: [12]f32 = @splat(0);
    const up: [4]f32 = @splat(0);
    const w: Weights = .{ .norm = &norm, .down = f32Matrix(3, 4, &down), .up = f32Matrix(4, 1, &up), .streams = 2, .rank = 1 };
    var scratch: [64]f32 = undefined;
    var input: [2]f32 = undefined;
    var alpha: [2]f32 = undefined;
    try read(std.testing.io, w, &residual, 1e-6, &input, &alpha, &scratch);
    // rms([3, 4]) = √12.5; rms([-1, 1]) = 1, then × 2.
    const a0 = 3.0 / @sqrt(12.5 + 1e-6);
    const b0 = -2.0 / @sqrt(1.0 + 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, @floatCast((a0 + b0) / 4.0)), input[0], 1e-6);
    // α = 2 σ(0) = 1 with zero inject rows.
    try std.testing.expectEqualSlices(f32, &.{ 1, 1 }, &alpha);
}

test "the inject rows set each stream's gate and write adds the output by it" {
    const residual = [_]f32{ 1, 0, 0, 1 };
    const norm = [_]f32{ 1, 1, 1, 1 };
    // Rank 1 (zero), then inject rows reading stream 0's first element.
    const down = [_]f32{ 0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0 };
    const up: [4]f32 = @splat(0);
    const w: Weights = .{ .norm = &norm, .down = f32Matrix(3, 4, &down), .up = f32Matrix(4, 1, &up), .streams = 2, .rank = 1 };
    var scratch: [64]f32 = undefined;
    var input: [2]f32 = undefined;
    var alpha: [2]f32 = undefined;
    try read(std.testing.io, w, &residual, 1e-6, &input, &alpha, &scratch);
    // Ĥ[0][0] = 1/√(½ + ε) ≈ √2, divided by the 2 streams before the sigmoid.
    const x: f32 = @floatCast(1.0 / @sqrt(0.5 + 1e-6) / 2.0);
    try std.testing.expectApproxEqAbs(2 * vector.sigmoid(x), alpha[0], 1e-6);
    try std.testing.expectApproxEqAbs(2 * vector.sigmoid(-x), alpha[1], 1e-6);
    var h = residual;
    try write(&h, &.{ 10, 20 }, &.{ 0.5, 2 });
    try std.testing.expectEqualSlices(f32, &.{ 6, 10, 20, 41 }, &h);
}

test "reads reject mismatched shapes and short scratch" {
    const norm: [4]f32 = @splat(1);
    const zeros: [16]f32 = @splat(0);
    const w: Weights = .{ .norm = &norm, .down = f32Matrix(1, 4, zeros[0..4]), .up = f32Matrix(4, 1, zeros[0..4]), .streams = 2, .rank = 1 };
    var scratch: [64]f32 = undefined;
    var input: [2]f32 = undefined;
    var alpha: [2]f32 = undefined;
    // The head's read has no inject rows: asking for alpha is a shape error.
    try std.testing.expectError(error.InvalidShape, read(std.testing.io, w, zeros[0..4], 1e-6, &input, &alpha, &scratch));
    try read(std.testing.io, w, zeros[0..4], 1e-6, &input, null, &scratch);
    try std.testing.expectError(error.InvalidShape, read(std.testing.io, w, zeros[0..3], 1e-6, &input, null, &scratch));
    try std.testing.expectError(error.ScratchTooSmall, read(std.testing.io, w, zeros[0..4], 1e-6, &input, null, scratch[0..4]));
    var h: [4]f32 = @splat(0);
    try std.testing.expectError(error.InvalidShape, write(&h, &.{ 1, 2, 3 }, &.{ 1, 1 }));
}
