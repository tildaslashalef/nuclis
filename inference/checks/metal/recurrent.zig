//! Recurrent checks of the Metal fixture check (`ops/recurrent`): the pinned
//! DeltaNet and convolution fixtures, multihead and grouped value heads
//! against the CPU reference, the chunkwise DeltaNet against the F64 chunk
//! reference and sequential steps, the verify rows and tape replay, and the
//! convolution chunk kernels against their single-token forms bit for bit.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const expectClose = common.expectClose;
const upload = common.upload;

const DeltaCase = struct { query: []const f32, key: []const f32, value: []const f32, log_decay: f32, beta: f32, scale: f32, state: []const f32, output: []const f32, next_state: []const f32 };
const ConvCase = struct { input: []const f32, weights: []const f32, history: []const f32, kernel: usize, output: []const f32, next_history: []const f32 };
const RecurrentFixture = struct { revision: []const u8, delta: []const DeltaCase, convolution: []const ConvCase };

/// Pinned recurrent fixtures: carry GPU state through all DeltaNet steps
/// (one head, explicit scale) and all convolution steps (history in place).
pub fn checkPinnedRecurrent(alloc: std.mem.Allocator, b: *Backend) !void {
    const fixture = try std.json.parseFromSlice(RecurrentFixture, alloc, @embedFile("../../src/cpu/fixtures/recurrent.json"), .{});
    defer fixture.deinit();
    const first = fixture.value.delta[0];
    const keys = first.key.len;
    const values = first.value.len;
    const state = try upload(b, first.state);
    const qkv = try b.create((2 * keys + values) * 4);
    const decay = try b.create(4);
    const beta = try b.create(4);
    const out = try b.create(values * 4);
    for (fixture.value.delta) |case| {
        @memcpy(qkv.floats()[0..keys], case.query);
        @memcpy(qkv.floats()[keys..][0..keys], case.key);
        @memcpy(qkv.floats()[2 * keys ..][0..values], case.value);
        decay.floats()[0] = case.log_decay;
        beta.floats()[0] = case.beta;
        try b.begin();
        try b.delta(state, qkv, decay, beta, out, .{ .qheads = 1, .vheads = 1, .keys = keys, .values = values, .scale = case.scale });
        try b.commit();
        for (out.floats()[0..values], case.output) |got, want| try expectClose("delta output", got, want, 1e-5);
        for (state.floats(), case.next_state) |got, want| try expectClose("delta state", got, want, 1e-5);
    }
    const conv_first = fixture.value.convolution[0];
    const history = try upload(b, conv_first.history);
    const weights = try b.create(conv_first.weights.len * 4);
    const input = try b.create(conv_first.input.len * 4);
    const conv_out = try b.create(conv_first.input.len * 4);
    for (fixture.value.convolution) |case| {
        @memcpy(weights.floats(), case.weights);
        @memcpy(input.floats(), case.input);
        try b.begin();
        try b.convolution(history, input, weights, conv_out, case.input.len, case.kernel);
        try b.commit();
        for (conv_out.floats(), case.output) |got, want| try expectClose("convolution output", got, want, 1e-6);
        for (history.floats(), case.next_history) |got, want| try expectClose("convolution history", got, want, 0);
    }
}

/// Two heads sharing Q/K, rectangular state, three recurrent updates
/// against the CPU reference with our own state carried on both sides.
pub fn checkMultihead(b: *Backend) !void {
    var expected_state: [12]f32 = undefined;
    for (&expected_state, 0..) |*cpu, i| cpu.* = @as(f32, @floatFromInt(i)) / 20;
    const state = try upload(b, &expected_state);
    const qkv = try upload(b, &.{ 0.2, -0.3, 0.1, 0.4, 0.2, -0.1, 0.5, -0.2, 0.1, 0.8 });
    const decay = try upload(b, &.{ -0.2, -0.5 });
    const beta = try upload(b, &.{ 0.3, 0.7 });
    const gpu_out = try b.create(4 * 4);
    var cpu_out: [4]f32 = undefined;
    var scratch: [8]f64 = undefined;
    for (0..3) |_| {
        try b.begin();
        try b.delta(state, qkv, decay, beta, gpu_out, .{ .qheads = 1, .vheads = 2, .keys = 3, .values = 2, .scale = 1.0 / @sqrt(@as(f32, 3)) });
        try b.commit();
        const q = qkv.floats();
        for (0..2) |head| {
            const slice = expected_state[head * 6 ..][0..6];
            try inference.cpu.recurrent.delta(.{ .query = q[0..3], .key = q[3..6], .value = q[6 + head * 2 ..][0..2], .log_decay = decay.floats()[head], .beta = beta.floats()[head], .scale = 1.0 / @sqrt(@as(f32, 3)) }, slice, slice, cpu_out[head * 2 ..][0..2], &scratch);
        }
        for (state.floats(), expected_state) |g, c| try expectClose("multihead state", g, c, 1e-6);
        for (gpu_out.floats(), cpu_out) |g, c| try expectClose("multihead output", g, c, 1e-6);
    }
}

/// Grouped value heads (value head h reads Q/K head h / 2): three
/// sequential steps against the CPU, then the same three tokens as one
/// chunk; the gated shared-expert add.
pub fn checkGroupedHeads(b: *Backend) !void {
    const qh = 2;
    const vh = 4;
    const keys = 8;
    const values = 32;
    const width = 2 * qh * keys + vh * values;
    var tokens: [3 * width]f32 = undefined;
    for (&tokens, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.5;
    var decays: [3 * vh]f32 = undefined;
    var betas: [3 * vh]f32 = undefined;
    for (&decays, &betas, 0..) |*d, *bt, i| {
        d.* = -0.1 - 0.05 * @as(f32, @floatFromInt(i % 5));
        bt.* = 0.2 + 0.1 * @as(f32, @floatFromInt(i % 7));
    }
    var expected_state: [vh * values * keys]f32 = @splat(0);
    var expected_out: [3 * vh * values]f32 = undefined;
    var scratch: [values * (keys + 1)]f64 = undefined;
    const scale = 1.0 / @sqrt(@as(f32, keys));
    for (0..3) |t| {
        const row = tokens[t * width ..][0..width];
        for (0..vh) |h| {
            const kh = h / (vh / qh);
            const slice = expected_state[h * values * keys ..][0 .. values * keys];
            try inference.cpu.recurrent.delta(.{ .query = row[kh * keys ..][0..keys], .key = row[qh * keys + kh * keys ..][0..keys], .value = row[2 * qh * keys + h * values ..][0..values], .log_decay = decays[t * vh + h], .beta = betas[t * vh + h], .scale = scale }, slice, slice, expected_out[(t * vh + h) * values ..][0..values], &scratch);
        }
    }
    const state = try b.create(expected_state.len * 4);
    const step_out = try b.create(vh * values * 4);
    for (0..3) |t| {
        const qkv = try upload(b, tokens[t * width ..][0..width]);
        const decay = try upload(b, decays[t * vh ..][0..vh]);
        const beta = try upload(b, betas[t * vh ..][0..vh]);
        try b.begin();
        try b.delta(state, qkv, decay, beta, step_out, .{ .qheads = qh, .vheads = vh, .keys = keys, .values = values, .scale = scale, .grouped = true });
        try b.commit();
        for (step_out.floats(), expected_out[t * vh * values ..][0 .. vh * values]) |g, c| try expectClose("grouped delta output", g, c, 1e-5);
    }
    for (state.floats(), expected_state) |g, c| try expectClose("grouped delta state", g, c, 1e-5);
    var padded: [32 * width]f32 = @splat(0);
    @memcpy(padded[0..tokens.len], &tokens);
    const chunk_state = try b.create(expected_state.len * 4);
    const chunk_out = try b.create(3 * vh * values * 4);
    try b.begin();
    try b.deltaChunk(chunk_state, try upload(b, &padded), try upload(b, &decays), try upload(b, &betas), chunk_out, .{ .qheads = qh, .vheads = vh, .keys = keys, .values = values, .count = 3, .in_stride = width, .gate_stride = vh, .out_stride = vh * values, .scale = scale, .grouped = true });
    try b.commit();
    for (chunk_out.floats(), expected_out) |g, c| try expectClose("grouped delta chunk output", g, c, 1e-5);
    for (chunk_state.floats(), expected_state) |g, c| try expectClose("grouped delta chunk state", g, c, 1e-5);

    const hidden = 300;
    var gate: [hidden]f32 = undefined;
    var input: [2 * hidden]f32 = undefined;
    var x: [2 * hidden]f32 = undefined;
    var y: [2 * hidden]f32 = undefined;
    for (&gate, 0..) |*g, i| g.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.05;
    for (&input, &x, &y, 0..) |*in, *xv, *yv, i| {
        const f: f32 = @floatFromInt(i);
        in.* = @sin(f * 0.07);
        xv.* = @cos(f * 0.03);
        yv.* = @sin(f * 0.05) * 2;
    }
    const x_buffer = try upload(b, &x);
    try b.begin();
    try b.sharedExpertAdd(x_buffer, try upload(b, &y), try upload(b, &gate), try upload(b, &input), hidden, 2, hidden, hidden);
    try b.commit();
    for (0..2) |r| {
        var dot: f64 = 0;
        for (gate, input[r * hidden ..][0..hidden]) |g, in| dot += @as(f64, g) * in;
        const s = 1 / (1 + @exp(-dot));
        for (x_buffer.floats()[r * hidden ..][0..hidden], x[r * hidden ..][0..hidden], y[r * hidden ..][0..hidden]) |got, x0, y0| try expectClose("shared expert add", got, @floatCast(x0 + s * y0), 1e-5);
    }
}

/// Chunkwise DeltaNet: a 70-token layer chunk (sub-chunks of 32, 32, and 6)
/// on the model shape (16 Q/K heads broadcast to 48 value heads by h % 16,
/// 128×128 state per head, L2-normalized q/k) against the CPU chunkwise
/// reference per head (F64) and against 70 sequential CPU steps per head
/// (F32 state between steps). The qkv rows past `count` are NaN: the kernel
/// must never read them. Then the verify rows and their tape replay.
pub fn checkChunkDelta(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xde17a);
    const random = prng.random();
    const count: usize = 70;
    const rows = Backend.deltaChunkRows(count);
    const in_stride: usize = 10240;
    const qkv = try b.create(rows * in_stride * 4);
    const decays = try b.create(count * 48 * 4);
    const betas = try b.create(count * 48 * 4);
    const out = try b.create(count * 6144 * 4);
    const state = try b.create(48 * 128 * 128 * 4);
    for (qkv.floats()[0 .. count * in_stride]) |*x| x.* = random.floatNorm(f32);
    @memset(qkv.floats()[count * in_stride ..], std.math.nan(f32));
    for (0..count) |t| {
        const row = qkv.floats()[t * in_stride ..][0..in_stride];
        for (0..32) |h| { // q heads 0..16, k heads 16..32: L2-normalize each 128-wide head
            const v = row[h * 128 ..][0..128];
            var norm: f64 = 0;
            for (v) |x| norm += @as(f64, x) * x;
            const inv: f32 = @floatCast(1.0 / @sqrt(norm + 1e-6));
            for (v) |*x| x.* *= inv;
        }
    }
    for (decays.floats()) |*d| d.* = -random.float(f32) * 0.5;
    for (betas.floats()) |*x| x.* = random.float(f32);
    for (state.floats()) |*x| x.* = random.floatNorm(f32) * 0.1;
    const start = try alloc.dupe(f32, state.floats());
    defer alloc.free(start);
    const scale: f32 = 1.0 / @sqrt(@as(f32, 128));
    // The two-dispatch form must give the one-dispatch form's bits.
    const split_state = try b.create(state.len);
    @memcpy(split_state.floats(), start);
    const split_out = try b.create(out.len);
    const gram = try b.create(Backend.deltaGramFloats(48, count) * 4);
    try b.begin();
    try b.deltaChunk(split_state, qkv, decays, betas, split_out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = count, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale, .gram = gram });
    try b.commit();
    try b.begin();
    try b.deltaChunk(state, qkv, decays, betas, out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = count, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale });
    try b.commit();
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(out.floats()), std.mem.sliceAsBytes(split_out.floats())) or
        !std.mem.eql(u8, std.mem.sliceAsBytes(state.floats()), std.mem.sliceAsBytes(split_state.floats()))) return error.DeltaChunkSplitMismatch;
    // Per head: gather contiguous rows for the CPU references.
    const q = try alloc.alloc(f32, count * 128);
    defer alloc.free(q);
    const k = try alloc.alloc(f32, count * 128);
    defer alloc.free(k);
    const v = try alloc.alloc(f32, count * 128);
    defer alloc.free(v);
    const ld = try alloc.alloc(f32, count);
    defer alloc.free(ld);
    const bt = try alloc.alloc(f32, count);
    defer alloc.free(bt);
    const chunk_state = try alloc.alloc(f32, 128 * 128);
    defer alloc.free(chunk_state);
    const chunk_out = try alloc.alloc(f32, count * 128);
    defer alloc.free(chunk_out);
    const seq_state = try alloc.alloc(f32, 128 * 128);
    defer alloc.free(seq_state);
    const seq_out = try alloc.alloc(f32, 128);
    defer alloc.free(seq_out);
    const step_scratch = try alloc.alloc(f64, 128 * 128 + 128);
    defer alloc.free(step_scratch);
    var worst_out: check_stats.Worst = .{};
    var worst_state: check_stats.Worst = .{};
    var worst_seq: check_stats.Worst = .{};
    for (0..48) |h| {
        const kh = h % 16;
        for (0..count) |t| {
            const row = qkv.floats()[t * in_stride ..][0..in_stride];
            @memcpy(q[t * 128 ..][0..128], row[kh * 128 ..][0..128]);
            @memcpy(k[t * 128 ..][0..128], row[2048 + kh * 128 ..][0..128]);
            @memcpy(v[t * 128 ..][0..128], row[4096 + h * 128 ..][0..128]);
            ld[t] = decays.floats()[t * 48 + h];
            bt[t] = betas.floats()[t * 48 + h];
        }
        const x: inference.cpu.recurrent.DeltaChunk = .{ .tokens = count, .key_width = 128, .value_width = 128, .queries = q, .keys = k, .values = v, .log_decays = ld, .betas = bt, .scale = scale };
        const scratch = try alloc.alloc(f64, try inference.cpu.recurrent.deltaChunkScratch(x));
        defer alloc.free(scratch);
        @memcpy(chunk_state, start[h * 128 * 128 ..][0 .. 128 * 128]);
        try inference.cpu.recurrent.deltaChunk(x, chunk_state, chunk_state, chunk_out, scratch);
        @memcpy(seq_state, start[h * 128 * 128 ..][0 .. 128 * 128]);
        for (0..count) |t| {
            try inference.cpu.recurrent.delta(.{ .query = q[t * 128 ..][0..128], .key = k[t * 128 ..][0..128], .value = v[t * 128 ..][0..128], .log_decay = ld[t], .beta = bt[t], .scale = scale }, seq_state, seq_state, seq_out, step_scratch);
            for (seq_out, out.floats()[t * 6144 + h * 128 ..][0..128]) |want, got| worst_seq.observe(@abs(got - want));
        }
        for (0..count) |t| for (chunk_out[t * 128 ..][0..128], out.floats()[t * 6144 + h * 128 ..][0..128]) |want, got| {
            worst_out.observe(@abs(got - want));
            try expectClose("delta chunk output", got, want, 1e-5);
        };
        for (chunk_state, state.floats()[h * 128 * 128 ..][0 .. 128 * 128]) |want, got| {
            worst_state.observe(@abs(got - want));
            try expectClose("delta chunk state", got, want, 1e-4);
        }
        for (seq_state, state.floats()[h * 128 * 128 ..][0 .. 128 * 128]) |want, got| worst_seq.observe(@abs(got - want));
    }
    if (!worst_seq.within(1e-4)) return error.DeltaChunkSequentialMismatch;
    std.debug.print("Chunk DeltaNet vs CPU chunkwise F64: output max abs {e:.3} (bound 1e-5), state {e:.3} (bound 1e-4); vs 70 sequential CPU steps: {e:.3} (bound 1e-4)\n", .{ worst_out.shown(), worst_state.shown(), worst_seq.shown() });
    // Verify rows and their replay against `delta` stepped on the GPU, bit
    // for bit: the rows' outputs equal the steps', the state is untouched,
    // and replaying the tape's first a rows equals a steps, for every a;
    // tiled and grouped value heads alike.
    for ([_]bool{ false, true }) |grouped| {
        const tape_rows: usize = 8;
        const shape: Backend.DeltaRowsShape = .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = tape_rows, .capacity = tape_rows, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale, .grouped = grouped };
        const tape = try b.create(Backend.deltaTapeFloats(shape) * 4);
        const stepped = try b.create(tape_rows * 48 * 128 * 128 * 4);
        const step_out = try b.create(tape_rows * 6144 * 4);
        const replayed = try b.create(48 * 128 * 128 * 4);
        @memset(tape.floats(), std.math.nan(f32));
        @memcpy(state.floats(), start);
        @memcpy(replayed.floats(), start);
        try b.begin();
        for (0..tape_rows) |t| {
            const after = stepped.slice(t * 48 * 128 * 128 * 4, 48 * 128 * 128 * 4);
            try b.copy(after, if (t == 0) replayed else stepped.slice((t - 1) * 48 * 128 * 128 * 4, 48 * 128 * 128 * 4), 48 * 128 * 128);
            try b.delta(after, qkv.slice(t * in_stride * 4, in_stride * 4), decays.slice(t * 48 * 4, 48 * 4), betas.slice(t * 48 * 4, 48 * 4), step_out.slice(t * 6144 * 4, 6144 * 4), .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .scale = scale, .grouped = grouped });
        }
        try b.deltaRows(state, qkv, decays, betas, out, tape, shape);
        try b.commit();
        if (!std.mem.eql(f32, state.floats(), start)) return error.DeltaRowsWroteState;
        if (!std.mem.eql(u32, @ptrCast(out.floats()[0 .. tape_rows * 6144]), @ptrCast(step_out.floats()))) return error.DeltaRowsOutputMismatch;
        for (1..tape_rows + 1) |accepted| {
            @memcpy(replayed.floats(), start);
            var replay = shape;
            replay.count = accepted;
            try b.begin();
            try b.deltaReplay(replayed, tape, replay);
            try b.commit();
            const want = stepped.floats()[(accepted - 1) * 48 * 128 * 128 ..][0 .. 48 * 128 * 128];
            if (!std.mem.eql(u32, @ptrCast(replayed.floats()), @ptrCast(want))) return error.DeltaReplayMismatch;
        }
        try b.begin();
        var over = shape;
        over.count = tape_rows + 1;
        if (b.deltaRows(state, qkv, decays, betas, out, tape, over)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        over.count = 0;
        if (b.deltaReplay(state, tape, over)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        try b.commit();
        std.debug.print("DeltaNet verify rows and tape replay ({s} value heads) vs {d} GPU decode steps: outputs and every prefix state bit-identical, state untouched\n", .{ if (grouped) "grouped" else "tiled", tape_rows });
    }
    const small = try b.create(8 * 4);
    try b.begin();
    if (b.deltaChunk(small, small, small, small, small, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 100, .count = 1, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.deltaChunk(state, qkv, decays, betas, out, .{ .qheads = 16, .vheads = 48, .keys = 128, .values = 128, .count = 0, .in_stride = in_stride, .gate_stride = 48, .out_stride = 6144, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    try b.commit();
}

/// The convolution chunk kernels equal their sequential single-token forms
/// bit for bit: the rows plus the history update, the history after every
/// prefix, and the fused SiLU forms past one 16-row group.
pub fn checkConvolutionRows(alloc: std.mem.Allocator, b: *Backend, random: std.Random) !void {
    const rows: usize = 5;
    // Convolution: 6 channels, 4 taps, row stride 9 (channels 6..8 untouched).
    const channels: usize = 6;
    const history_seq = try b.create(channels * 3 * 4);
    const history_chunk = try b.create(channels * 3 * 4);
    const conv_w = try b.create(channels * 4 * 4);
    const conv_in = try b.create(rows * 9 * 4);
    const out_seq = try b.create(rows * 9 * 4);
    const out_chunk = try b.create(rows * 9 * 4);
    for (history_seq.floats(), history_chunk.floats()) |*x, *y| {
        x.* = random.floatNorm(f32);
        y.* = x.*;
    }
    for (conv_w.floats()) |*w| w.* = random.floatNorm(f32);
    for (conv_in.floats()) |*x| x.* = random.floatNorm(f32);
    for (out_seq.floats(), out_chunk.floats()) |*x, *y| {
        x.* = 7;
        y.* = 7;
    }
    const history_init = try alloc.dupe(f32, history_chunk.floats());
    defer alloc.free(history_init);
    try b.begin();
    for (0..rows) |t| try b.convolution(history_seq, conv_in.slice(t * 9 * 4, 9 * 4), conv_w, out_seq.slice(t * 9 * 4, 9 * 4), channels, 4);
    try b.convolutionRows(history_chunk, conv_in, conv_w, out_chunk, channels, 4, rows, 9);
    try b.convolutionHistory(history_chunk, conv_in, channels, 4, rows, 9);
    try b.commit();
    if (!std.mem.eql(f32, out_seq.floats(), out_chunk.floats())) return error.ConvolutionRowsMismatch;
    if (!std.mem.eql(f32, history_seq.floats(), history_chunk.floats())) return error.ConvolutionHistoryMismatch;
    // The history after each prefix of the rows (what a verify tape's
    // replay rebuilds): a pure gather of the initial history and the
    // rows before it, bit-equal to the reference.
    for (1..rows + 1) |kept| {
        @memcpy(history_chunk.floats(), history_init);
        try b.begin();
        try b.convolutionHistory(history_chunk, conv_in, channels, 4, kept, 9);
        try b.commit();
        for (0..channels) |c| for (0..3) |j| {
            const s = @as(isize, @intCast(kept)) - 3 + @as(isize, @intCast(j));
            const want = if (s < 0) history_init[c * 3 + @as(usize, @intCast(3 + s))] else conv_in.floats()[@as(usize, @intCast(s)) * 9 + c];
            if (history_chunk.floats()[c * 3 + j] != want) return error.ConvolutionHistoryPrefixMismatch;
        };
    }
    // Past one 16-row group, at 4 taps and at 3: the rows with and
    // without the fused SiLU against the steps, and `siluMul` over a
    // count with a tail against one value at a time.
    for ([_]usize{ 4, 3 }) |taps| {
        const many: usize = 37;
        const held = channels * (taps - 1);
        const before = try b.create(held * 4);
        const stepped = try b.create(held * 4);
        const stepped_silu = try b.create(held * 4);
        for (before.floats(), stepped.floats(), stepped_silu.floats()) |*x, *y, *z| {
            x.* = random.floatNorm(f32);
            y.* = x.*;
            z.* = x.*;
        }
        const w = try b.create(channels * taps * 4);
        for (w.floats()) |*x| x.* = random.floatNorm(f32);
        const in = try b.create(many * channels * 4);
        for (in.floats()) |*x| x.* = random.floatNorm(f32);
        var out: [5]Buffer = undefined;
        for (&out) |*o| o.* = try b.create(many * channels * 4);
        try b.begin();
        for (0..many) |t| {
            const at = t * channels * 4;
            try b.convolution(stepped, in.slice(at, channels * 4), w, out[0].slice(at, channels * 4), channels, taps);
            try b.convolutionSilu(stepped_silu, in.slice(at, channels * 4), w, out[1].slice(at, channels * 4), channels, taps);
        }
        try b.convolutionRows(before, in, w, out[2], channels, taps, many, channels);
        try b.convolutionRowsSilu(before, in, w, out[3], channels, taps, many, channels);
        try b.copy(out[4], out[0], many * channels);
        try b.silu(out[0], many * channels);
        try b.commit();
        if (!std.mem.eql(f32, out[4].floats(), out[2].floats())) return error.ConvolutionRowsMismatch;
        if (!std.mem.eql(f32, out[0].floats(), out[1].floats()) or !std.mem.eql(f32, out[0].floats(), out[3].floats())) return error.ConvolutionSiluMismatch;
        try b.begin();
        try b.copy(out[1], out[4], many * channels);
        for (0..many * channels) |i| try b.siluMul(out[1].slice(i * 4, 4), in.slice(i * 4, 4), 1);
        try b.siluMul(out[4], in, many * channels);
        try b.commit();
        if (!std.mem.eql(f32, out[1].floats(), out[4].floats())) return error.SiluMulMismatch;
    }
}
