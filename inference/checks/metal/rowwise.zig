//! Row-wise checks of the Metal fixture check (`ops/rowwise`): norms (plain,
//! fused, vision LayerNorm), RoPE in both pairings, activations and their
//! gates, the epilogues, delta gates, and the row forms of rope, L2 norm,
//! gates, and copy against their single-token forms bit for bit.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const expectClose = common.expectClose;
const upload = common.upload;

/// Elementwise, normalization, and rotary kernels against cpu.* references
/// on model-shaped vectors. Tolerances: 1e-5 absolute for norms of unit-scale
/// data, 1e-6 for activations, 2e-6 for rotation with F64-tabulated angles.
pub fn checkElementwise(alloc: std.mem.Allocator, b: *Backend, random: std.Random) !void {
    const width: usize = 5120;
    const x = try b.create(width * 4);
    const w = try b.create(width * 4);
    const y = try b.create(width * 4);
    const z = try b.create(width * 4);
    for (x.floats()) |*v| v.* = random.floatNorm(f32) * 3;
    for (w.floats()) |*v| v.* = random.float(f32) + 0.5;
    for (z.floats()) |*v| v.* = random.floatNorm(f32);
    const expected = try alloc.alloc(f32, width);
    defer alloc.free(expected);
    // Weighted RMSNorm, out of place.
    try inference.cpu.rmsNorm(x.floats(), expected, 1e-6);
    for (expected, w.floats()) |*e, ww| e.* *= ww;
    try b.begin();
    try b.rmsNorm(x, w, y, .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width });
    try b.commit();
    for (y.floats(), expected) |got, want| try expectClose("rmsnorm", got, want, 1e-5);
    // Strided multi-row RMSNorm with silu multiplier, in place: 48 rows of 128.
    const rows_in = try b.create(48 * 128 * 4);
    for (rows_in.floats()) |*v| v.* = random.floatNorm(f32);
    const rows_w = try b.create(128 * 4);
    for (rows_w.floats()) |*v| v.* = random.float(f32) + 0.5;
    const mult = try b.create(48 * 128 * 4);
    for (mult.floats()) |*v| v.* = random.floatNorm(f32);
    const rows_expected = try alloc.alloc(f32, 48 * 128);
    defer alloc.free(rows_expected);
    for (0..48) |r| {
        try inference.cpu.rmsNorm(rows_in.floats()[r * 128 ..][0..128], rows_expected[r * 128 ..][0..128], 1e-6);
        for (rows_expected[r * 128 ..][0..128], rows_w.floats(), mult.floats()[r * 128 ..][0..128]) |*e, ww, m| e.* *= ww * inference.cpu.silu(m);
    }
    try b.begin();
    try b.rmsNorm(rows_in, rows_w, rows_in, .{ .rows = 48, .width = 128, .in_stride = 128, .out_stride = 128, .silu_multiplier = .{ .buffer = mult, .stride = 128 } });
    try b.commit();
    for (rows_in.floats(), rows_expected) |got, want| try expectClose("rmsnorm rows", got, want, 1e-5);
    // Strided input rows (query heads packed with gates): 24 rows, stride 512 -> 256.
    const qg = try b.create(24 * 512 * 4);
    for (qg.floats()) |*v| v.* = random.floatNorm(f32);
    const qnorm = try b.create(256 * 4);
    for (qnorm.floats()) |*v| v.* = random.float(f32) + 0.5;
    const q = try b.create(24 * 256 * 4);
    const q_expected = try alloc.alloc(f32, 24 * 256);
    defer alloc.free(q_expected);
    for (0..24) |h| {
        try inference.cpu.rmsNorm(qg.floats()[h * 512 ..][0..256], q_expected[h * 256 ..][0..256], 1e-6);
        for (q_expected[h * 256 ..][0..256], qnorm.floats()) |*e, ww| e.* *= ww;
    }
    try b.begin();
    try b.rmsNorm(qg, qnorm, q, .{ .rows = 24, .width = 256, .in_stride = 512, .out_stride = 256 });
    try b.commit();
    for (q.floats(), q_expected) |got, want| try expectClose("rmsnorm strided", got, want, 1e-5);
    // RoPE on those heads at a late position, against cpu.rope.apply.
    const positions: usize = 32768;
    const table = try b.create(positions * 32 * 8);
    try Backend.ropeTable(table, positions, 64, 1e7, null);
    for (0..24) |h| try inference.cpu.rope.apply(q_expected[h * 256 ..][0..256], q_expected[h * 256 ..][0..256], .{ .dimensions = 64, .base = 1e7, .position = 32767 });
    try b.begin();
    try b.rope(q, table, 24, 256, 64, 32767, .split_half);
    try b.commit();
    for (q.floats(), q_expected) |got, want| try expectClose("rope", got, want, 2e-6 * @max(1, @abs(want)));
    // RoPE over a whole 512-wide head with per-pair factors (the
    // Gemma global layers' 64 unit factors then 192 of 1e30), 16 heads
    // at position 32767, against cpu.rope.apply with the same factors.
    {
        var factors: [256]f32 = @splat(1e30);
        @memset(factors[0..64], 1);
        const wide_table = try b.create(positions * 256 * 8);
        try Backend.ropeTable(wide_table, positions, 512, 1e6, &factors);
        const wide = try b.create(16 * 512 * 4);
        for (wide.floats()) |*v| v.* = random.floatNorm(f32);
        const wide_expected = try alloc.alloc(f32, 16 * 512);
        defer alloc.free(wide_expected);
        for (0..16) |h| try inference.cpu.rope.apply(wide.floats()[h * 512 ..][0..512], wide_expected[h * 512 ..][0..512], .{ .dimensions = 512, .base = 1e6, .position = 32767, .factors = &factors });
        try b.begin();
        try b.rope(wide, wide_table, 16, 512, 512, 32767, .split_half);
        try b.commit();
        for (wide.floats(), wide_expected, 0..) |got, want, i| {
            try expectClose("rope with factors", got, want, 2e-6 * @max(1, @abs(want)));
            // Pairs 64..255 are unrotated to F32 precision.
            const pair = i % 512 % 256;
            if (pair >= 64 and got != want) return error.RopeFactorsMismatch;
        }
        try std.testing.expectError(error.InvalidShape, Backend.ropeTable(wide_table, positions, 512, 1e6, factors[0..100]));
        factors[3] = 0;
        try std.testing.expectError(error.InvalidShape, Backend.ropeTable(wide_table, positions, 512, 1e6, &factors));
    }
    // Adjacent pairing (Muse Glimmer: the whole 128-wide head at base
    // 5e5), 32 heads at position 32767, against cpu.rope.apply in that
    // mode; the same table serves both pairings.
    {
        const adjacent_table = try b.create(positions * 64 * 8);
        try Backend.ropeTable(adjacent_table, positions, 128, 5e5, null);
        const adjacent = try b.create(32 * 128 * 4);
        for (adjacent.floats()) |*v| v.* = random.floatNorm(f32);
        const adjacent_expected = try alloc.alloc(f32, 32 * 128);
        defer alloc.free(adjacent_expected);
        for (0..32) |h| try inference.cpu.rope.apply(adjacent.floats()[h * 128 ..][0..128], adjacent_expected[h * 128 ..][0..128], .{ .dimensions = 128, .base = 5e5, .position = 32767, .pairing = .adjacent });
        try b.begin();
        try b.rope(adjacent, adjacent_table, 32, 128, 128, 32767, .adjacent);
        try b.commit();
        for (adjacent.floats(), adjacent_expected) |got, want| try expectClose("rope adjacent", got, want, 2e-6 * @max(1, @abs(want)));
    }
    // L2 norm over 32 rows of 128.
    const l2 = try b.create(32 * 128 * 4);
    for (l2.floats()) |*v| v.* = random.floatNorm(f32);
    const l2_expected = try alloc.alloc(f32, 32 * 128);
    defer alloc.free(l2_expected);
    for (0..32) |r| try inference.cpu.l2Norm(l2.floats()[r * 128 ..][0..128], l2_expected[r * 128 ..][0..128], 1e-6);
    try b.begin();
    try b.l2Norm(l2, 32, 128, 128, 1e-6);
    try b.commit();
    for (l2.floats(), l2_expected) |got, want| try expectClose("l2norm", got, want, 1e-6);
    // silu*mul, add, silu in place, delta gates, sigmoid gate.
    const g = try b.create(width * 4);
    const u = try b.create(width * 4);
    for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
    for (u.floats()) |*v| v.* = random.floatNorm(f32);
    for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.silu(gg) * uu;
    try b.begin();
    try b.siluMul(g, u, width);
    try b.commit();
    for (g.floats(), expected) |got, want| try expectClose("silu_mul", got, want, 1e-6 * @max(1, @abs(want)));
    for (expected, x.floats(), z.floats()) |*e, xx, zz| e.* = xx + zz;
    try b.begin();
    try b.add(x, z, width);
    try b.commit();
    for (x.floats(), expected) |got, want| try expectClose("add", got, want, 0);
    for (expected, z.floats()) |*e, zz| e.* = inference.cpu.silu(zz);
    try b.begin();
    try b.silu(z, width);
    try b.commit();
    for (z.floats(), expected) |got, want| try expectClose("silu", got, want, 1e-6 * @max(1, @abs(want)));
    // Epilogues: gelu·mul with values past tanh's F32 overflow (the
    // CPU saturates; the kernel must too), scale, add·scale, softcap.
    for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
    g.floats()[0] = 60;
    g.floats()[1] = -60;
    g.floats()[2] = 200;
    g.floats()[3] = -3e3;
    for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.gelu(gg) * uu;
    try b.begin();
    try b.geluMul(g, u, width);
    try b.commit();
    for (g.floats(), expected) |got, want| try expectClose("gelu_mul", got, want, 2e-6 * @max(1, @abs(want)));
    for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
    g.floats()[0] = 60;
    g.floats()[1] = -60;
    for (expected, g.floats(), u.floats()) |*e, gg, uu| e.* = inference.cpu.geluQuick(gg) * uu;
    try b.begin();
    try b.geluQuickMul(g, u, width);
    try b.commit();
    for (g.floats(), expected) |got, want| try expectClose("gelu_quick_mul", got, want, 2e-6 * @max(1, @abs(want)));
    for (g.floats()) |*v| v.* = random.floatNorm(f32) * 4;
    g.floats()[0] = 60;
    g.floats()[1] = -60;
    g.floats()[2] = 0;
    for (expected, g.floats()) |*e, gg| e.* = inference.cpu.geluErf(gg);
    try b.begin();
    try b.geluErf(g, width);
    try b.commit();
    for (g.floats(), expected) |got, want| try expectClose("gelu_erf", got, want, 1e-6 * @max(1, @abs(want)));
    for (expected, x.floats()) |*e, xx| e.* = xx * 61.967735;
    try b.begin();
    try b.scale(x, width, 61.967735);
    try b.commit();
    for (x.floats(), expected) |got, want| try expectClose("scale", got, want, 0);
    for (expected, x.floats(), z.floats()) |*e, xx, zz| e.* = (xx + zz) * 0.053;
    try b.begin();
    try b.addScale(x, z, width, 0.053);
    try b.commit();
    for (x.floats(), expected) |got, want| try expectClose("add_scale", got, want, 0);
    for (z.floats()) |*v| v.* = random.floatNorm(f32) * 40;
    z.floats()[0] = 3e3;
    z.floats()[1] = -3e3;
    for (expected, z.floats()) |*e, zz| e.* = 30.0 * std.math.tanh(zz / 30.0);
    try b.begin();
    try b.softcap(z, width, 30.0);
    try b.commit();
    for (z.floats(), expected) |got, want| try expectClose("softcap", got, want, 2e-6 * @max(1, @abs(want)));
    if (b.softcap(z, width, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    // The clipped linears' bounds: finite, or infinite on a missing side.
    for (expected, z.floats()) |*e, zz| e.* = std.math.clamp(zz, -12.5, 7.25);
    try b.begin();
    try b.clamp(z, width, -12.5, 7.25);
    try b.commit();
    for (z.floats(), expected) |got, want| try expectClose("clamp", got, want, 0);
    try b.begin();
    try b.clamp(z, width, -std.math.inf(f32), 3.0);
    try b.commit();
    for (z.floats(), expected) |got, want| try expectClose("clamp (open below)", got, @min(want, 3.0), 0);
    if (b.clamp(z, width, 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    const alpha = try b.create(48 * 4);
    const beta = try b.create(48 * 4);
    const a = try b.create(48 * 4);
    const bias = try b.create(48 * 4);
    var alpha_expected: [48]f32 = undefined;
    var beta_expected: [48]f32 = undefined;
    for (0..48) |h| {
        alpha.floats()[h] = random.floatNorm(f32) * 3;
        beta.floats()[h] = random.floatNorm(f32) * 3;
        a.floats()[h] = -random.float(f32);
        bias.floats()[h] = random.floatNorm(f32);
        alpha_expected[h] = a.floats()[h] * inference.cpu.softplus(alpha.floats()[h] + bias.floats()[h]);
        beta_expected[h] = inference.cpu.sigmoid(beta.floats()[h]);
    }
    try b.begin();
    try b.deltaGates(alpha, beta, a, bias, 48);
    try b.commit();
    for (alpha.floats(), alpha_expected) |got, want| try expectClose("delta gate alpha", got, want, 1e-6 * @max(1, @abs(want)));
    for (beta.floats(), beta_expected) |got, want| try expectClose("delta gate beta", got, want, 1e-6);
    const gated = try b.create(24 * 256 * 4);
    for (gated.floats()) |*v| v.* = random.floatNorm(f32);
    const gated_expected = try alloc.alloc(f32, 24 * 256);
    defer alloc.free(gated_expected);
    for (0..24) |h| for (0..256) |i| {
        gated_expected[h * 256 + i] = gated.floats()[h * 256 + i] * inference.cpu.sigmoid(qg.floats()[h * 512 + 256 + i]);
    };
    try b.begin();
    try b.sigmoidGate(gated, qg, 24, 256, 512, 256);
    try b.commit();
    for (gated.floats(), gated_expected) |got, want| try expectClose("sigmoid gate", got, want, 1e-6 * @max(1, @abs(want)));
}

/// `ropeRows` equals `rope` stepped over the rows bit for bit, in both
/// pairings.
pub fn checkRopeRows(b: *Backend, random: std.Random) !void {
    const rows: usize = 5;
    // Rope: 3 heads of 8 dims per row at row stride 32, positions 7..11.
    const table = try b.create(16 * 4 * 8);
    try Backend.ropeTable(table, 16, 8, 1e4, null);
    const seq = try b.create(rows * 32 * 4);
    const chunk = try b.create(rows * 32 * 4);
    for (seq.floats(), chunk.floats()) |*x, *y| {
        x.* = random.floatNorm(f32);
        y.* = x.*;
    }
    try b.begin();
    for (0..rows) |t| try b.rope(seq.slice(t * 32 * 4, 32 * 4), table, 3, 8, 8, 7 + t, .split_half);
    try b.ropeRows(chunk, table, 3, 8, 8, 7, rows, 32, .split_half);
    // The adjacent pairing on top: the composition is still bit-identical.
    for (0..rows) |t| try b.rope(seq.slice(t * 32 * 4, 32 * 4), table, 3, 8, 8, 7 + t, .adjacent);
    try b.ropeRows(chunk, table, 3, 8, 8, 7, rows, 32, .adjacent);
    try b.commit();
    if (!std.mem.eql(f32, seq.floats(), chunk.floats())) return error.RopeRowsMismatch;
}

/// Grouped L2 norm and repeated delta gates over rows equal their
/// single-token forms bit for bit; copy is exact and refuses overlap.
pub fn checkRowForms(b: *Backend, random: std.Random) !void {
    const rows: usize = 5;
    // L2 norm: 2 heads of width 4 at stride 8 within rows of stride 20.
    const l2_seq = try b.create(rows * 20 * 4);
    const l2_chunk = try b.create(rows * 20 * 4);
    for (l2_seq.floats(), l2_chunk.floats()) |*x, *y| {
        x.* = random.floatNorm(f32);
        y.* = x.*;
    }
    try b.begin();
    for (0..rows) |t| try b.l2Norm(l2_seq.slice(t * 20 * 4, 20 * 4), 2, 4, 8, 1e-6);
    try b.l2NormRows(l2_chunk, rows, 2, 4, 8, 20, 1e-6);
    try b.commit();
    if (!std.mem.eql(f32, l2_seq.floats(), l2_chunk.floats())) return error.L2NormRowsMismatch;
    // Delta gates: 3 heads per row.
    const ga = try b.create(3 * 4);
    const gb = try b.create(3 * 4);
    const alpha_seq = try b.create(rows * 3 * 4);
    const alpha_chunk = try b.create(rows * 3 * 4);
    const beta_seq = try b.create(rows * 3 * 4);
    const beta_chunk = try b.create(rows * 3 * 4);
    for (ga.floats(), gb.floats()) |*x, *y| {
        x.* = random.floatNorm(f32);
        y.* = random.floatNorm(f32);
    }
    for (alpha_seq.floats(), alpha_chunk.floats(), beta_seq.floats(), beta_chunk.floats()) |*a1, *a2, *b1, *b2| {
        a1.* = random.floatNorm(f32);
        a2.* = a1.*;
        b1.* = random.floatNorm(f32);
        b2.* = b1.*;
    }
    try b.begin();
    for (0..rows) |t| try b.deltaGates(alpha_seq.slice(t * 12, 12), beta_seq.slice(t * 12, 12), ga, gb, 3);
    try b.deltaGatesRows(alpha_chunk, beta_chunk, ga, gb, 3, rows);
    try b.commit();
    if (!std.mem.eql(f32, alpha_seq.floats(), alpha_chunk.floats()) or !std.mem.eql(f32, beta_seq.floats(), beta_chunk.floats())) return error.DeltaGatesRowsMismatch;
    // Copy: exact, and overlapping ranges are rejected.
    const dst = try b.create(64 * 4);
    try b.begin();
    try b.copy(dst, l2_chunk, 64);
    try b.commit();
    if (!std.mem.eql(f32, dst.floats(), l2_chunk.floats()[0..64])) return error.CopyMismatch;
    if (b.copy(dst, dst.slice(16, 128), 32)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}

/// The exact-GELU gate over the two halves of strided fused rows against
/// `cpu.geluErf(a) · g`, tails included.
pub fn checkGeluErfRows(alloc: std.mem.Allocator, b: *Backend) !void {
    const width: usize = 72;
    const rows: usize = 5;
    const in_stride = 2 * width + 8;
    var prng = std.Random.DefaultPrng.init(0x9e1);
    const random = prng.random();
    const host = try alloc.alloc(f32, rows * in_stride);
    defer alloc.free(host);
    for (host) |*x| x.* = random.floatNorm(f32) * 4;
    host[0] = 60;
    host[1] = -60;
    host[2] = 0;
    const input = try upload(b, host);
    const out = try b.create(rows * width * 4);
    try b.begin();
    try b.geluErfMulRows(input, input.slice(width * 4, input.len - width * 4), out, width, rows, in_stride, in_stride, width);
    try b.commit();
    for (0..rows) |r| for (0..width) |i| {
        const gelu = inference.cpu.geluErf(host[r * in_stride + i]);
        const gate = host[r * in_stride + width + i];
        // gelu_erf's own bound, scaled by the gate it multiplies.
        try expectClose("gelu_erf_mul_rows", out.floats()[r * width + i], gelu * gate, 1e-6 * @max(1, @abs(gelu)) * @max(1, @abs(gate)));
    };
    if (b.geluErfMulRows(input, input, input, width, rows, in_stride, in_stride, in_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    std.debug.print("exact-GELU gate over strided fused rows vs the CPU: within gelu_erf's bound times the gate; an aliased output refused\n", .{});
}

/// The fused norm kernels against the CPU reference and against the unfused
/// pair they replace: `rmsNormAdd` (a post norm folded into the residual add
/// and scale), `addRmsNorm` (an add folded into the norm that consumes the
/// updated residual), and `rmsNormRope` (a q/k norm folded into the rotation).
/// Each case runs both paths on identical inputs; the printed worst absolute
/// differences are the fused-vs-unfused spread and the CPU agreement.
pub fn checkFusedNorms(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x18e4);
    const random = prng.random();
    const saved = b.fused_norms;
    defer b.fused_norms = saved;
    const positions: usize = 32768;
    var worst_fused: check_stats.Worst = .{};
    var worst_cpu: check_stats.Worst = .{};

    // rmsNormAdd: the post-norm pattern `(destination + norm(input)·w) ·
    // scale`, over the 5,120-wide hidden with a scale, then a strided
    // three-row case (destination stride 264 over a 256-wide input).
    {
        const width = 5120;
        const input = try b.create(width * 4);
        const weight = try b.create(width * 4);
        const base = try alloc.alloc(f32, width);
        defer alloc.free(base);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 3;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        for (base) |*v| v.* = random.floatNorm(f32);
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        try inference.cpu.rmsNorm(input.floats(), expected, 1e-6);
        for (expected, weight.floats(), base) |*e, w, d| e.* = (d + e.* * w) * 0.7;
        const fused = try b.create(width * 4);
        const unfused = try b.create(width * 4);
        @memcpy(fused.floats(), base);
        @memcpy(unfused.floats(), base);
        const spec: Backend.Norm = .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormAdd(fused, input, weight, 0.7, spec);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormAdd(unfused, input, weight, 0.7, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused.floats(), unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 3;
        const width = 256;
        const in_stride = 256;
        const out_stride = 264;
        const input = try b.create(rows * in_stride * 4);
        const weight = try b.create(width * 4);
        const base = try alloc.alloc(f32, rows * out_stride);
        defer alloc.free(base);
        for (input.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        for (base) |*v| v.* = random.floatNorm(f32);
        const expected = try alloc.alloc(f32, rows * out_stride);
        defer alloc.free(expected);
        @memcpy(expected, base);
        for (0..rows) |r| {
            const normed = expected[r * out_stride ..][0..width];
            try inference.cpu.rmsNorm(input.floats()[r * in_stride ..][0..width], normed, 1e-6);
            for (normed, weight.floats(), base[r * out_stride ..][0..width]) |*e, w, d| e.* = (d + e.* * w) * 0.5;
        }
        const fused = try b.create(rows * out_stride * 4);
        const unfused = try b.create(rows * out_stride * 4);
        @memcpy(fused.floats(), base);
        @memcpy(unfused.floats(), base);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = in_stride, .out_stride = out_stride };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormAdd(fused, input, weight, 0.5, spec);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormAdd(unfused, input, weight, 0.5, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused.floats(), unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    // addRmsNorm: `residual += input` then `output = norm(residual)·w`, over
    // the 5,120-wide hidden (residual restored between the two runs) and over
    // five 128-rows.
    {
        const width = 5120;
        const residual = try b.create(width * 4);
        const input = try b.create(width * 4);
        const weight = try b.create(width * 4);
        for (residual.floats()) |*v| v.* = random.floatNorm(f32);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        for (expected, residual.floats(), input.floats()) |*e, x, s| e.* = x + s;
        try inference.cpu.rmsNorm(expected, expected, 1e-6);
        for (expected, weight.floats()) |*e, w| e.* *= w;
        const residual0 = try alloc.alloc(f32, width);
        defer alloc.free(residual0);
        @memcpy(residual0, residual.floats());
        const fused_out = try b.create(width * 4);
        const unfused_out = try b.create(width * 4);
        const spec: Backend.Norm = .{ .rows = 1, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, fused_out, spec);
        try b.commit();
        var fused_residual: [5120]f32 = undefined;
        @memcpy(&fused_residual, residual.floats());
        @memcpy(residual.floats(), residual0);
        b.fused_norms = false;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, unfused_out, spec);
        try b.commit();
        b.fused_norms = saved;
        for (fused_residual, residual.floats()) |f, u| worst_fused.observe(@abs(f - u));
        for (fused_out.floats(), unfused_out.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 5;
        const width = 128;
        const residual = try b.create(rows * width * 4);
        const input = try b.create(rows * width * 4);
        const weight = try b.create(width * 4);
        for (residual.floats()) |*v| v.* = random.floatNorm(f32);
        for (input.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |r| {
            const row = expected[r * width ..][0..width];
            for (row, residual.floats()[r * width ..][0..width], input.floats()[r * width ..][0..width]) |*e, x, s| e.* = x + s;
            try inference.cpu.rmsNorm(row, row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
        }
        const out = try b.create(rows * width * 4);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.addRmsNorm(residual, input, weight, out, spec);
        try b.commit();
        b.fused_norms = saved;
        for (out.floats(), expected) |f, e| worst_cpu.observe(@abs(f - e));
    }
    // rmsNormRope: the Qwen query geometry (24 heads packed with gates,
    // stride 512 -> 256, 64 rotated channels) and an in-place adjacent
    // rotation over 8 heads of 128.
    {
        const rows = 24;
        const width = 256;
        const in_stride = 512;
        const input = try b.create(rows * in_stride * 4);
        const weight = try b.create(width * 4);
        for (input.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const table = try b.create(positions * 32 * 8);
        try Backend.ropeTable(table, positions, 64, 1e7, null);
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |h| {
            const row = expected[h * width ..][0..width];
            try inference.cpu.rmsNorm(input.floats()[h * in_stride ..][0..width], row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
            try inference.cpu.rope.apply(row, row, .{ .dimensions = 64, .base = 1e7, .position = 32767 });
        }
        const out_fused = try b.create(rows * width * 4);
        const out_unfused = try b.create(rows * width * 4);
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = in_stride, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormRope(input, weight, table, out_fused, spec, 64, 32767, .split_half);
        try b.commit();
        b.fused_norms = false;
        try b.begin();
        try b.rmsNormRope(input, weight, table, out_unfused, spec, 64, 32767, .split_half);
        try b.commit();
        b.fused_norms = saved;
        // The fused kernel rotates one pair per thread of 256: wider is refused.
        {
            const wide = try b.create(1024 * 4);
            const wide_table = try b.create(257 * 8);
            const wide_spec: Backend.Norm = .{ .rows = 1, .width = 1024, .in_stride = 1024, .out_stride = 1024 };
            try std.testing.expectError(error.InvalidShape, b.rmsNormRope(wide, wide, wide_table, wide, wide_spec, Backend.norm_rope_max_dims + 2, 0, .split_half));
            try b.release(wide);
            try b.release(wide_table);
        }
        for (out_fused.floats(), out_unfused.floats(), expected) |f, u, e| {
            worst_fused.observe(@abs(f - u));
            worst_cpu.observe(@abs(f - e));
        }
    }
    {
        const rows = 8;
        const width = 128;
        const data = try b.create(rows * width * 4);
        const weight = try b.create(width * 4);
        for (data.floats()) |*v| v.* = random.floatNorm(f32);
        for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
        const table = try b.create(positions * 64 * 8);
        try Backend.ropeTable(table, positions, 128, 5e5, null);
        const expected = try alloc.alloc(f32, rows * width);
        defer alloc.free(expected);
        for (0..rows) |h| {
            const row = expected[h * width ..][0..width];
            try inference.cpu.rmsNorm(data.floats()[h * width ..][0..width], row, 1e-6);
            for (row, weight.floats()) |*e, w| e.* *= w;
            try inference.cpu.rope.apply(row, row, .{ .dimensions = 128, .base = 5e5, .position = 100, .pairing = .adjacent });
        }
        const spec: Backend.Norm = .{ .rows = rows, .width = width, .in_stride = width, .out_stride = width };
        b.fused_norms = true;
        try b.begin();
        try b.rmsNormRope(data, weight, table, data, spec, 128, 100, .adjacent);
        try b.commit();
        b.fused_norms = saved;
        for (data.floats(), expected) |f, e| worst_cpu.observe(@abs(f - e));
    }
    // Contract: shapes the fused kernels cannot take are refused.
    const small = try b.create(4096);
    b.fused_norms = true;
    try std.testing.expectError(error.InvalidShape, b.rmsNormRope(small, small, small, small, .{ .rows = 1, .width = 256, .in_stride = 256, .out_stride = 256 }, 300, 0, .split_half));
    try std.testing.expectError(error.InvalidShape, b.rmsNormAdd(small, small, small, std.math.nan(f32), .{ .rows = 1, .width = 256, .in_stride = 256, .out_stride = 256 }));
    b.fused_norms = saved;
    if (!worst_fused.within(2e-5) or !worst_cpu.within(2e-4)) {
        std.debug.print("fused norm bounds missed: fused {e:.3}, cpu {e:.3}\n", .{ worst_fused.shown(), worst_cpu.shown() });
        return error.MetalMismatch;
    }
    std.debug.print("Fused norms vs the unfused pair and the CPU: max abs fused-vs-unfused {e:.3} (bound 2e-5), vs CPU {e:.3} (bound 2e-4)\n", .{ worst_fused.shown(), worst_cpu.shown() });
}

/// The vision towers' LayerNorm (weight and bias, strided rows, in place)
/// and per-row bias against the CPU: `dense.layerNorm` computes its
/// statistics in F64, the kernel in F32, so the bound is relative 1e-5.
pub fn checkVisionNorms(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const random = prng.random();
    const width: usize = 1152;
    const stride: usize = 1160;
    const rows: usize = 5;
    const input = try b.create(rows * stride * 4);
    const weight = try b.create(width * 4);
    const bias = try b.create(width * 4);
    for (input.floats()) |*v| v.* = random.floatNorm(f32) * 4 + 1;
    for (weight.floats()) |*v| v.* = random.float(f32) + 0.5;
    for (bias.floats()) |*v| v.* = random.floatNorm(f32);
    const expected = try alloc.alloc(f32, rows * stride);
    defer alloc.free(expected);
    @memcpy(expected, input.floats());
    for (0..rows) |r| {
        const row = expected[r * stride ..][0..width];
        try inference.cpu.dense.layerNorm(row, weight.floats(), bias.floats(), 1e-6, row);
        for (row, bias.floats(), weight.floats()) |*v, add, s| v.* = (v.* + add) * s;
    }
    try b.begin();
    try b.layerNorm(input, weight, bias, input, .{ .rows = rows, .width = width, .in_stride = stride, .out_stride = stride, .eps = 1e-6 });
    try b.addBiasRows(input, bias, width, rows, stride);
    try b.mulRows(input, weight, width, rows, stride);
    try b.commit();
    if (b.mulRows(input, weight.slice(0, width * 4 - 4), width, rows, stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    var worst: check_stats.Worst = .{};
    for (0..rows) |r| for (0..stride) |c| {
        const i = r * stride + c;
        const got = input.floats()[i];
        if (c >= width) {
            // Past the row's width the stride's padding is never written.
            if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(expected[i]))) return error.MetalMismatch;
            continue;
        }
        worst.observe(@abs(got - expected[i]));
        try expectClose("layerNorm, addBiasRows, mulRows", got, expected[i], 1e-5 * @max(1, @abs(expected[i])));
    };
    std.debug.print("LayerNorm, per-row bias, and per-channel scale vs CPU, {d} strided rows of {d}: max abs {e:.3} (bound 1e-5, relative past 1)\n", .{ rows, width, worst.shown() });
}
