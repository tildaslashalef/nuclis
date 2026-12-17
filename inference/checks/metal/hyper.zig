//! `make test-metal`'s cases for the hyper-connection and engram kernels
//! Qwen4 adds (`kernels/hyper.metal`), composed as the plan composes them
//! and each against the CPU function it stands for at the model's
//! geometry: a read with its 260-row mix-down (padded to 264 for the tile),
//! the head's read without inject rows, the write, the stream expansion,
//! and the engram block over one row and over a chunk that reads its conv
//! history across the chunk's start.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const cpu = inference.cpu;
const Backend = inference.metal.Backend;
const Buffer = inference.metal.Buffer;

const streams = 4;
const width = 2048;
const residual = streams * width;
const rank = 256;
const eps: f32 = 1e-6;

fn upload(b: *Backend, values: []const f32) !Buffer {
    const buffer = try b.create(@max(4, values.len * 4));
    @memcpy(buffer.floats()[0..values.len], values);
    return buffer;
}
fn fill(random: std.Random, values: []f32, scale: f32) void {
    for (values) |*v| v.* = random.floatNorm(f32) * scale;
}
fn f32Matrix(rows: usize, columns: usize, values: []const f32) cpu.Matrix {
    return .{ .encoding = 0, .rows = rows, .columns = columns, .bytes = std.mem.sliceAsBytes(values) };
}

/// Largest |got − want| / max(1, |want|) after checking every element
/// against `bound`.
fn expectNear(name: []const u8, got: []const f32, want: []const f32, bound: f64) !f64 {
    var worst: check_stats.Worst = .{};
    for (got, want, 0..) |g, w, i| {
        const d = @abs(@as(f64, g) - w) / @max(1, @abs(@as(f64, w)));
        worst.observe(d);
        if (!(d <= bound)) {
            std.debug.print("{s}: element {d} got {d} want {d} (bound {e:.1})\n", .{ name, i, g, w, bound });
            return error.MetalMismatch;
        }
    }
    return worst.shown();
}

/// The plan's projection: one row through the matvec, more through the tile.
fn project(b: *Backend, weights: Buffer, matrix: cpu.Matrix, input: Buffer, in_stride: usize, output: Buffer, out_stride: usize, rows: usize) !void {
    if (rows == 1) return b.matvec(weights, matrix, input, output);
    return b.matmul(weights, matrix, input, in_stride, output, out_stride, rows);
}

/// One read over `rows` residual rows, with inject rows when `inject`,
/// against `cpu.hyper.read` row by row; then the write and the expansion.
fn checkRead(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random, rows: usize, inject: bool) !f64 {
    const down_rows: usize = if (inject) rank + streams else rank;
    const down_stride = std.mem.alignForward(usize, down_rows, 8);
    const padded = Backend.matmulPadded(rows);
    const norm = try alloc.alloc(f32, residual);
    defer alloc.free(norm);
    for (norm) |*x| x.* = 1 + 0.2 * random.floatNorm(f32);
    // The padded copy's trailing rows are zero, as the plan's.
    const down = try alloc.alloc(f32, down_stride * residual);
    defer alloc.free(down);
    @memset(down, 0);
    fill(random, down[0 .. down_rows * residual], 0.02);
    const up = try alloc.alloc(f32, residual * rank);
    defer alloc.free(up);
    fill(random, up, 0.1);
    const h = try alloc.alloc(f32, padded * residual);
    defer alloc.free(h);
    @memset(h, 0);
    fill(random, h[0 .. rows * residual], 2);
    const w: cpu.hyper.Weights = .{ .norm = norm, .down = f32Matrix(down_rows, residual, down[0 .. down_rows * residual]), .up = f32Matrix(residual, rank, up), .streams = streams, .rank = rank };
    const want_input = try alloc.alloc(f32, rows * width);
    defer alloc.free(want_input);
    var want_alpha: [16 * streams]f32 = undefined;
    const scratch = try alloc.alloc(f32, cpu.hyper.scratchLen(w));
    defer alloc.free(scratch);
    for (0..rows) |r| try cpu.hyper.read(io, w, h[r * residual ..][0..residual], eps, want_input[r * width ..][0..width], if (inject) want_alpha[r * streams ..][0..streams] else null, scratch);

    const g_norm = try upload(b, norm);
    const g_down = try upload(b, down);
    const g_up = try upload(b, up);
    const g_h = try upload(b, h);
    const normalized = try b.create(padded * residual * 4);
    const d = try b.create(padded * down_stride * 4);
    const mix = try b.create(padded * residual * 4);
    const input = try b.create(padded * width * 4);
    const alpha = try b.create(padded * streams * 4);
    const down_matrix = f32Matrix(down_stride, residual, down);
    try b.begin();
    try b.hyperNorm(g_h, g_norm, normalized, streams, width, rows, residual, residual, eps);
    try project(b, g_down, down_matrix, normalized, residual, d, down_stride, rows);
    try b.hyperGates(d, if (inject) alpha else null, rank, streams, rows, down_stride);
    try project(b, g_up, w.up, d, down_stride, mix, residual, rows);
    try b.hyperMix(mix, normalized, input, streams, width, rows, residual, width);
    try b.commit();
    var worst = try expectNear("hyper read", input.floats()[0 .. rows * width], want_input, 2e-4);
    if (!inject) return worst;
    worst = @max(worst, try expectNear("hyper alpha", alpha.floats()[0 .. rows * streams], want_alpha[0 .. rows * streams], 1e-5));

    // The write adds the read's input back as a layer output would.
    for (0..rows) |r| try cpu.hyper.write(h[r * residual ..][0..residual], want_input[r * width ..][0..width], want_alpha[r * streams ..][0..streams]);
    try b.begin();
    try b.hyperWrite(g_h, input, alpha, streams, width, rows, residual, width);
    try b.commit();
    worst = @max(worst, try expectNear("hyper write", g_h.floats()[0 .. rows * residual], h[0 .. rows * residual], 2e-4));

    try b.begin();
    try b.hyperExpand(g_h, input, streams, width, rows, residual, width);
    try b.commit();
    for (0..rows) |r| for (0..streams) |c| {
        if (!std.mem.eql(f32, g_h.floats()[r * residual + c * width ..][0..width], input.floats()[r * width ..][0..width])) return error.MetalMismatch;
    };
    // A stride shorter than the residual is refused.
    if (b.hyperNorm(g_h, g_norm, normalized, streams, width, rows, residual - 1, residual, eps)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    return worst;
}

/// The engram block over `rows` consecutive rows against
/// `cpu.engram.block` row by row: the residual and the conv history after.
fn checkEngram(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random, rows: usize) !f64 {
    const taps = cpu.engram.conv_taps;
    const kept = cpu.engram.history_rows;
    const input_width = 2048;
    const padded = Backend.matmulPadded(rows);
    const key = try alloc.alloc(f32, residual * input_width);
    defer alloc.free(key);
    fill(random, key, 0.03);
    const value = try alloc.alloc(f32, width * input_width);
    defer alloc.free(value);
    fill(random, value, 0.03);
    var norms: [3][]f32 = undefined;
    for (&norms) |*n| {
        n.* = try alloc.alloc(f32, residual);
        for (n.*) |*x| x.* = 1 + 0.2 * random.floatNorm(f32);
    }
    defer for (norms) |n| alloc.free(n);
    const conv = try alloc.alloc(f32, residual * taps);
    defer alloc.free(conv);
    fill(random, conv, 0.5);
    const history = try alloc.alloc(f32, residual * kept);
    defer alloc.free(history);
    fill(random, history, 1);
    const embedding = try alloc.alloc(f32, padded * input_width);
    defer alloc.free(embedding);
    @memset(embedding, 0);
    fill(random, embedding[0 .. rows * input_width], 1);
    const h = try alloc.alloc(f32, padded * residual);
    defer alloc.free(h);
    @memset(h, 0);
    fill(random, h[0 .. rows * residual], 2);

    const g_key = try upload(b, key);
    const g_value = try upload(b, value);
    var g_norms: [3]Buffer = undefined;
    for (&g_norms, norms) |*g, n| g.* = try upload(b, n);
    const g_conv = try upload(b, conv);
    const g_history = try upload(b, history);
    const g_embedding = try upload(b, embedding);
    const g_h = try upload(b, h);
    const k = try b.create(padded * residual * 4);
    const v = try b.create(padded * width * 4);
    const q = try b.create(padded * residual * 4);
    const gated = try b.create(padded * residual * 4);
    const conv_in = try b.create(padded * residual * 4);
    const key_matrix = f32Matrix(residual, input_width, key);
    const value_matrix = f32Matrix(width, input_width, value);
    try b.begin();
    try project(b, g_key, key_matrix, g_embedding, input_width, k, residual, rows);
    try b.hyperNorm(k, g_norms[0], k, streams, width, rows, residual, residual, eps);
    try project(b, g_value, value_matrix, g_embedding, input_width, v, width, rows);
    try b.hyperNorm(g_h, g_norms[1], q, streams, width, rows, residual, residual, eps);
    try b.engramGate(q, k, v, gated, streams, width, rows, residual, width);
    try b.hyperNorm(gated, g_norms[2], conv_in, streams, width, rows, residual, residual, eps);
    try b.engramConv(conv_in, gated, g_h, g_history, g_conv, residual, rows, residual, taps, cpu.engram.conv_dilation);
    try b.commit();

    const block: cpu.engram.Block = .{ .key = key_matrix, .value = value_matrix, .norm_key = norms[0], .norm_query = norms[1], .norm_conv = norms[2], .conv = conv, .streams = streams };
    const scratch = try alloc.alloc(f32, cpu.engram.scratchLen(block, residual));
    defer alloc.free(scratch);
    for (0..rows) |r| try cpu.engram.block(io, block, embedding[r * input_width ..][0..input_width], h[r * residual ..][0..residual], history, eps, scratch, .{});
    var worst = try expectNear("engram residual", g_h.floats()[0 .. rows * residual], h[0 .. rows * residual], 2e-4);
    worst = @max(worst, try expectNear("engram history", g_history.floats()[0 .. residual * kept], history, 2e-4));
    // The gate's output must not alias its inputs.
    if (b.engramGate(q, k, v, q, streams, width, rows, residual, width)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    return worst;
}

pub fn check(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x9e4);
    const random = prng.random();
    var read: f64 = 0;
    for ([_]usize{ 1, 5 }) |rows| read = @max(read, try checkRead(alloc, io, b, random, rows, true));
    const head = try checkRead(alloc, io, b, random, 1, false);
    var engram: f64 = 0;
    // Twelve rows read the history for the first nine and the chunk after.
    for ([_]usize{ 1, 4, 12 }) |rows| engram = @max(engram, try checkEngram(alloc, io, b, random, rows));
    std.debug.print("hyper-connections at Qwen4's geometry (4 × 2048, rank 256, 260 mix-down rows padded to 264) vs cpu.hyper: read and write within {e:.3} (1 and 5 rows), head read {e:.3}; engram block vs cpu.engram over 1, 4, and 12 rows within {e:.3}, history included\n", .{ read, head, engram });
}
