//! Sampling checks of the Metal fixture check (`ops/sampling`): greedy
//! argmax, partial and batched top-k against the CPU sort, and the history
//! penalties against `sampling.Sampler.penalize`, each with its shape
//! refusals.
const std = @import("std");
const inference = @import("inference");
const common = @import("common.zig");
const Backend = common.Backend;

/// Greedy argmax and partial top-k over a vocabulary-sized vector: ties,
/// non-finite logits reported rather than chosen, the exp-sum bound, shape
/// refusals, then batched top-k over four rows and the k = 1 path.
pub fn checkArgmaxTopK(alloc: std.mem.Allocator, b: *Backend, random: std.Random) !void {
    // Greedy argmax over a vocabulary-sized vector, with a tie at two indices.
    const logits = try b.create(248320 * 4);
    for (logits.floats()) |*v| v.* = random.floatNorm(f32);
    logits.floats()[123456] = 50;
    logits.floats()[200000] = 50;
    const values = try b.create(Backend.argmax_partials * 4);
    const indices = try b.create(Backend.argmax_partials * 4);
    const result = try b.create(4);
    try b.begin();
    try b.argmax(logits, 248320, values, indices, result);
    try b.commit();
    const chosen = @as(*const u32, @ptrCast(@alignCast(result.host))).*;
    if (chosen != 123456) {
        std.debug.print("argmax chose {d}\n", .{chosen});
        return error.MetalArgmaxMismatch;
    }
    // A NaN or an infinity anywhere is reported, not chosen: the result is
    // `argmax_nonfinite`, which every caller turns into NonFiniteResult.
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |bad| {
        const kept = logits.floats()[777];
        logits.floats()[777] = bad;
        try b.begin();
        try b.argmax(logits, 248320, values, indices, result);
        try b.commit();
        logits.floats()[777] = kept;
        const got = @as(*const u32, @ptrCast(@alignCast(result.host))).*;
        if (got != Backend.argmax_nonfinite) {
            std.debug.print("argmax over a {d} logit chose {d}\n", .{ bad, got });
            return error.MetalArgmaxMismatch;
        }
    }
    // Partial top-k over the same vocabulary-sized vector, with the
    // two-way tie at the top and a run of equal values further down: the
    // 256 (value, index) pairs must equal the CPU sort's first 256 by
    // (value desc, index asc), and the exp-sum must match F64 within the
    // bound `sampling.total_band` relies on.
    for (0..64) |i| logits.floats()[1000 + 7 * i] = 12.5;
    const k = inference.sampling.TopK.capacity;
    const temperature: f32 = 0.7;
    const scratch = try b.topkBuffers(k);
    try b.begin();
    try b.topk(logits, 248320, k, temperature, scratch);
    try b.commit();
    const sorted = try alloc.alloc(inference.sampling.Candidate, 248320);
    defer alloc.free(sorted);
    for (sorted, logits.floats(), 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .weight = v };
    std.mem.sort(inference.sampling.Candidate, sorted, {}, struct {
        fn less(_: void, lhs: inference.sampling.Candidate, rhs: inference.sampling.Candidate) bool {
            return lhs.weight > rhs.weight or (lhs.weight == rhs.weight and lhs.id < rhs.id);
        }
    }.less);
    const ids = @as([*]const u32, @ptrCast(@alignCast(scratch.indices.host)))[0..k];
    for (ids, scratch.values.floats()[0..k], sorted[0..k], 0..) |id, value, want, i| {
        if (id != want.id or value != @as(f32, @floatCast(want.weight))) {
            std.debug.print("top-k entry {d}: got ({d}, {d}) want ({d}, {d})\n", .{ i, id, value, want.id, want.weight });
            return error.MetalTopKMismatch;
        }
    }
    const flags = @as([*]const u32, @ptrCast(@alignCast(scratch.flags.host)))[0..Backend.topk_partials];
    for (flags) |flag| if (flag != 0) return error.MetalTopKFlagMismatch;
    // The exp-sum bound is measured on a flat vector (no dominating
    // logits, temperature 1.5) where ~10^5 terms contribute; the peaked
    // vector above sums to ~2 and would hide the F32 reduction error.
    for (logits.floats()) |*v| v.* = random.floatNorm(f32) * 2;
    const flat_temperature: f32 = 1.5;
    try b.begin();
    try b.topk(logits, 248320, k, flat_temperature, scratch);
    try b.commit();
    var maximum: f32 = -std.math.inf(f32);
    for (logits.floats()) |v| maximum = @max(maximum, v);
    if (scratch.values.floats()[0] != maximum) return error.MetalTopKMismatch;
    var exact: f64 = 0;
    for (logits.floats()) |v| exact += @exp((@as(f64, v) - maximum) / flat_temperature);
    var total: f64 = 0;
    for (scratch.sums.floats()[0..Backend.topk_partials]) |partial| total += partial;
    const relative = @abs(total - exact) / exact;
    std.debug.print("top-k exp-sum over 248,320 flat logits: gpu {d:.6} exact {d:.6} relative error {e:.2} (bound 2e-6)\n", .{ total, exact, relative });
    if (!(relative <= 2e-6)) return error.MetalTopKSumTolerance;
    // A single NaN raises its partition's flag and never enters the list.
    logits.floats()[77777] = std.math.nan(f32);
    try b.begin();
    try b.topk(logits, 248320, k, temperature, scratch);
    try b.commit();
    var raised = false;
    for (flags) |flag| raised = raised or flag != 0;
    if (!raised) return error.MetalTopKFlagMismatch;
    for (ids) |id| if (id == 77777) return error.MetalTopKMismatch;
    // Shape rejection: too many logits for the register-resident partial pass, k out of range, bad temperature.
    if (b.topk(logits, Backend.topk_max_count + 1, k, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.topk(logits, 248320, 0, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.topk(logits, 248320, k, 0, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.topk(logits, k - 1, k, temperature, scratch)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;

    // Batched top-k over 4 rows (including massive ties > 2048 that exercise
    // the radix fallback, and -0.0 / +0.0 tie-breaking by lowest index) and k=1.
    {
        const batch_rows: usize = 4;
        const batch_n: usize = 16384;
        const batch_logits = try b.create(batch_rows * batch_n * 4);
        const batch_scratch = try b.topkBatchBuffers(k, batch_rows);
        // Row 0: normal random; Row 1: 8000 identical 12.5f + 10 higher (fallback);
        // Row 2: all -0.0f / +0.0f alternating (canonicalized zero tie-breaking);
        // Row 3: tight cluster 10.0 + tiny perturbation (fallback with distinct values).
        const bl = batch_logits.floats();
        for (0..batch_n) |i| bl[i] = random.floatNorm(f32) * 3;
        for (0..batch_n) |i| bl[batch_n + i] = if (i % 2 == 0) 12.5 else -1.0;
        for (0..10) |j| bl[batch_n + 500 + j * 137] = 15.0 + @as(f32, @floatFromInt(j)) * 0.25;
        for (0..batch_n) |i| bl[2 * batch_n + i] = if (i % 2 == 0) -0.0 else 0.0;
        for (0..batch_n) |i| bl[3 * batch_n + i] = 10.0 + @as(f32, @floatFromInt(i % 4096)) * 1e-6;
        try b.begin();
        try b.topkBatch(batch_logits, batch_n, batch_n, batch_rows, k, temperature, batch_scratch);
        try b.commit();
        const row_sorted = try alloc.alloc(inference.sampling.Candidate, batch_n);
        defer alloc.free(row_sorted);
        const batch_ids = @as([*]const u32, @ptrCast(@alignCast(batch_scratch.indices.host)));
        const batch_vals = batch_scratch.values.floats();
        for (0..batch_rows) |r| {
            for (row_sorted, bl[r * batch_n ..][0..batch_n], 0..) |*c, v, i| c.* = .{ .id = @intCast(i), .weight = v };
            std.mem.sort(inference.sampling.Candidate, row_sorted, {}, struct {
                fn less(_: void, lhs: inference.sampling.Candidate, rhs: inference.sampling.Candidate) bool {
                    return lhs.weight > rhs.weight or (lhs.weight == rhs.weight and lhs.id < rhs.id);
                }
            }.less);
            for (0..k) |i| {
                const got_id = batch_ids[r * k + i];
                const got_val = batch_vals[r * k + i];
                if (got_id != row_sorted[i].id or got_val != @as(f32, @floatCast(row_sorted[i].weight))) {
                    std.debug.print("batched top-k row {d} entry {d}: got ({d}, {d}) want ({d}, {d})\n", .{ r, i, got_id, got_val, row_sorted[i].id, row_sorted[i].weight });
                    return error.MetalTopKMismatch;
                }
            }
        }
        // k == 1 path (used by drafters) with a NaN element.
        bl[1234] = std.math.nan(f32);
        const k1_scratch = try b.topkBuffers(1);
        try b.begin();
        try b.topk(batch_logits, batch_n, 1, temperature, k1_scratch);
        try b.commit();
        var k1_max: f32 = -std.math.inf(f32);
        var k1_idx: u32 = 0xffffffff;
        for (bl[0..batch_n], 0..) |v, i| if (!std.math.isNan(v) and (v > k1_max or (v == k1_max and i < k1_idx))) {
            k1_max = v;
            k1_idx = @intCast(i);
        };
        const k1_got_idx = @as(*const u32, @ptrCast(@alignCast(k1_scratch.indices.host))).*;
        if (k1_got_idx != k1_idx or k1_scratch.values.floats()[0] != k1_max) return error.MetalTopKMismatch;
        var k1_flagged = false;
        for (@as([*]const u32, @ptrCast(@alignCast(k1_scratch.flags.host)))[0..Backend.topk_partials]) |f| k1_flagged = k1_flagged or f != 0;
        if (!k1_flagged) return error.MetalTopKFlagMismatch;
    }
}

/// The history penalties on the device: the kernel's vector equals
/// `sampling.Sampler.penalize` for every logit sign (positive, negative,
/// zero, negative zero, subnormal), both penalties alone and together
/// (including a rewarding pair), on a word layout from `writeWords`.
pub fn checkPenalties(alloc: std.mem.Allocator, b: *Backend) !void {
    const count = 4096;
    const logits_buf = try b.create(count * 4);
    const words_buf = try b.create(@divCeil(count, 32) * 4);
    var history = try inference.sampling.History.init(alloc, count);
    defer history.deinit();
    for (0..64) |i| try history.observe(@intCast(i * 61 + 3));
    try history.observe(count - 1);
    _ = history.writeWords(@as([*]u32, @ptrCast(@alignCast(words_buf.host)))[0..@divCeil(count, 32)]);
    const options_list = [_]inference.sampling.Options{
        .{ .presence_penalty = 1.5 },
        .{ .repetition_penalty = 1.1 },
        .{ .repetition_penalty = 4.0, .presence_penalty = 0.5 },
        .{ .repetition_penalty = 0.5, .presence_penalty = -2.0 },
    };
    var prng = std.Random.DefaultPrng.init(0x9e3779b9);
    const random = prng.random();
    var raw: [count]f32 = undefined;
    var expected: [count]f32 = undefined;
    var seen_mismatch = false;
    for (0..8) |vector| {
        for (&raw) |*l| l.* = random.floatNorm(f32) * 4;
        for (0..64) |i| {
            const id = i * 61 + 3;
            raw[id] = switch (i % 5) {
                0 => 2.5,
                1 => -3.5,
                2 => 0,
                3 => -0.0,
                else => std.math.floatMin(f32) * 0.5,
            };
        }
        raw[count - 1] = -1.25;
        for (options_list) |options| {
            // The kernel penalizes in place, so each option set starts from
            // the raw vector again.
            @memcpy(logits_buf.floats(), &raw);
            var sampler = try inference.sampling.Sampler.init(0, options);
            for (&expected, raw, 0..) |*e, value, id| e.* = sampler.penalize(value, id, &history);
            try b.begin();
            try b.penalize(logits_buf, count, words_buf, options.repetition_penalty, options.presence_penalty);
            try b.commit();
            for (logits_buf.floats(), expected, 0..) |got, want, id| {
                if (@as(u32, @bitCast(got)) == @as(u32, @bitCast(want))) continue;
                // Metal's fast math flushes subnormal operands to zero; the
                // residual is below the smallest normal F32, which no
                // softmax can resolve, and the CPU keeps the subnormal.
                if (@abs(want) < std.math.floatMin(f32) and @abs(got) < std.math.floatMin(f32)) continue;
                if (!seen_mismatch) {
                    std.debug.print("penalize logit {d} (vector {d}): got {e} want {e}\n", .{ id, vector, got, want });
                    seen_mismatch = true;
                }
                return error.MetalPenalizeMismatch;
            }
        }
    }
    // Shape rejection: a zero count, an empty history range, a bad rate.
    if (b.penalize(logits_buf, 0, words_buf, 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.penalize(logits_buf, count, words_buf.slice(0, 4), 1, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.penalize(logits_buf, count, words_buf, 0, 0)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.penalize(logits_buf, count, words_buf, 1, std.math.nan(f32))) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}
