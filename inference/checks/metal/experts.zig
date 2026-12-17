//! Mixture-of-experts checks and benchmarks of the Metal fixture check
//! (`ops/experts`): the router, the gathered matvec and tiles on Inkling 2's
//! and the K-quant geometries against `cpu.experts` and the F64 CPU matvec,
//! and the `--experts-bench` measurement aid.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const QuantFixture = common.QuantFixture;
const openBackend = common.openBackend;
const expectClose = common.expectClose;
const uploadBytes = common.uploadBytes;
const tiledMatrix = common.tiledMatrix;
const tiledMatrixRows = common.tiledMatrixRows;
const tameScales = common.tameScales;
const randomBlocks = common.randomBlocks;

/// Inkling 2's expert geometry in `encoding`: 128 experts of seeded random
/// blocks, gate-up 2,304 → 2,304 and down 1,152 → 2,304, eight slots a token,
/// through the gathered matvec (1, 2, and 9 tokens) and the gathered tile (1,
/// 2, 9, and 512), against the CPU matvec of each selected expert. Returns
/// the worst |difference| / Σ|w·x| of the matvec and of the tile.
pub fn checkInklingExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend, encoding: u32, half_tile: bool) ![2]f64 {
    var prng = std.Random.DefaultPrng.init(0x4f4f + encoding);
    const random = prng.random();
    const experts: usize = 128;
    const k: usize = 8;
    const width: usize = 2304;
    const ff: usize = 1152;
    const Projection = struct { tensor: inference.cpu.ExpertMatrix, weights: Buffer };
    var projections: [2]Projection = undefined;
    var regions: [2][]u8 = undefined;
    for ([_][2]usize{ .{ 2 * ff, width }, .{ width, ff } }, 0..) |shape, which| {
        const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
        const region = try alloc.alloc(u8, experts * shape[0] * (shape[1] / layout.elements_per_block) * layout.bytes_per_block);
        randomBlocks(random, region, encoding);
        regions[which] = region;
        projections[which] = .{
            .tensor = .{ .encoding = encoding, .experts = experts, .rows = shape[0], .columns = shape[1], .bytes = region },
            .weights = try uploadBytes(b, region),
        };
    }
    defer for (regions) |region| alloc.free(region);
    const max_tokens: usize = 512;
    const indices = try b.create(max_tokens * k * 4);
    const idx = @as([*]u32, @ptrCast(@alignCast(indices.host)))[0 .. max_tokens * k];
    for (0..max_tokens) |t| {
        var taken: [experts]bool = @splat(false);
        for (idx[t * k ..][0..k]) |*e| {
            var pick = random.uintLessThan(u32, experts);
            while (taken[pick]) pick = random.uintLessThan(u32, experts);
            taken[pick] = true;
            e.* = pick;
        }
    }
    const x = try b.create(max_tokens * k * width * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const out = try b.create(max_tokens * k * width * 4);
    const lists = try b.create(Backend.expertListsLayout(max_tokens * k, experts).words * 4);
    const expected = try alloc.alloc(f32, width);
    defer alloc.free(expected);
    const decoded = try alloc.alloc(f32, width);
    defer alloc.free(decoded);
    var worst: [2]check_stats.Worst = .{ .{}, .{} };
    for (projections, 0..) |proj, which| {
        const t = proj.tensor;
        // Gate-up shares the token's row across its slots; down reads a row per slot.
        const in_group: usize = if (which == 0) k else 1;
        const in_stride = t.columns;
        for ([_]usize{ 1, 2, 9, 512 }) |tokens| for ([_]bool{ false, true }) |tile| {
            if (!tile and tokens > 9) continue;
            const n = tokens * k;
            for (out.floats()[0 .. n * t.rows]) |*v| v.* = std.math.nan(f32);
            try b.begin();
            if (tile) {
                try b.expertLists(indices, tokens, k, experts, lists);
                try b.matmulExperts(proj.weights, t, lists, tokens, k, x, in_stride, in_group, out, t.rows);
            } else try b.matvecExpertsGrouped(proj.weights, t, indices, n, x, in_stride, in_group, out, t.rows);
            try b.commit();
            // Every slot of the small batches; a spread of slots of the large one.
            var slot: usize = 0;
            while (slot < n) : (slot += if (tokens > 9) 37 else 1) {
                const matrix = try t.expert(idx[slot]);
                const row = x.floats()[slot / in_group * in_stride ..][0..t.columns];
                try inference.cpu.matvec(io, matrix, row, expected[0..t.rows], decoded[0..t.columns]);
                for (0..t.rows) |r| {
                    try inference.quant.row(encoding, matrix.bytes[r * (matrix.bytes.len / t.rows) ..][0 .. matrix.bytes.len / t.rows], decoded[0..t.columns]);
                    var mass: f64 = 0;
                    for (decoded[0..t.columns], row) |w, v| mass += @abs(@as(f64, w) * v);
                    const got = out.floats()[slot * t.rows + r];
                    worst[@intFromBool(tile)].observe(@abs(@as(f64, got) - expected[r]) / mass);
                    // A half tile rounds the activations (and NVFP4's weights not at all).
                    expectClose(if (tile) "expert tile" else "gathered matvec", got, expected[r], @floatCast(mass * @as(f64, if (tile and half_tile) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, projection {d}, tokens {d}, slot {d}, row {d}\n", .{ encoding, which, tokens, slot, r });
                        return err;
                    };
                }
            }
        };
    }
    return .{ worst[0].shown(), worst[1].shown() };
}

/// Mixture-of-experts kernels against `cpu.experts`: the router on rows with
/// ties and lanes past the expert count (indices exact), the gathered matvec
/// on both kernel paths with shared and per-slot inputs and NaN in every
/// unselected expert, the strided GELU pair and the weighted combine, the
/// whole decode chain over three tokens against the F64 reference, the
/// prefill lists and gathered tiles over a skewed chunk on both tile
/// kernels against the reference and the decode path, and the contract
/// rejections.
pub fn checkExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xe8e8);
    const random = prng.random();
    // Routing: 128 experts, k 8, six strided rows.
    {
        const experts: usize = 128;
        const k: usize = 8;
        const rows: usize = 6;
        const in_stride: usize = 130;
        const logits = try b.create(rows * in_stride * 4);
        for (logits.floats()) |*v| v.* = random.floatNorm(f32);
        const l = logits.floats();
        // Row 1: ties at the top and at the k boundary; row 2: all equal;
        // row 3: a wide spread so most probabilities underflow to zero.
        l[1 * in_stride + 5] = 3;
        l[1 * in_stride + 9] = 3;
        l[1 * in_stride + 70] = 3;
        for (0..experts) |i| if (l[1 * in_stride + i] < 2.5 and l[1 * in_stride + i] > 0.5) {
            l[1 * in_stride + i] = 1.25;
        };
        @memset(l[2 * in_stride ..][0..experts], 0.75);
        for (l[3 * in_stride ..][0..experts]) |*v| v.* *= 40;
        const indices = try b.create(rows * k * 4);
        const weights = try b.create(rows * k * 4);
        try b.begin();
        try b.route(logits, experts, k, rows, in_stride, indices, weights);
        try b.commit();
        var expected_indices: [8]u32 = undefined;
        var expected_weights: [8]f32 = undefined;
        var worst: check_stats.Worst = .{};
        for (0..rows) |r| {
            try inference.cpu.experts.route(l[r * in_stride ..][0..experts], &expected_indices, &expected_weights);
            const got_indices = @as([*]const u32, @ptrCast(@alignCast(indices.host)))[r * k ..][0..k];
            if (!std.mem.eql(u32, got_indices, &expected_indices)) {
                std.debug.print("route row {d}: got {any} want {any}\n", .{ r, got_indices, expected_indices });
                return error.MetalMismatch;
            }
            for (weights.floats()[r * k ..][0..k], expected_weights) |got, want| {
                worst.observe(@abs(@as(f64, got) - want));
                try expectClose("route weight", got, want, 1e-6);
            }
        }
        // Rows 2: all equal selects 0..7 with weight 1/8.
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[2 * k ..][0..k]);
        // An expert count that is not a multiple of 32, k 5, one row.
        var small_indices: [5]u32 = undefined;
        var small_weights: [5]f32 = undefined;
        try inference.cpu.experts.route(l[0..37], &small_indices, &small_weights);
        try b.begin();
        try b.route(logits, 37, 5, 1, in_stride, indices, weights);
        try b.commit();
        try std.testing.expectEqualSlices(u32, &small_indices, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[0..5]);
        for (weights.floats()[0..5], small_weights) |got, want| try expectClose("route weight (37 experts)", got, want, 1e-6);
        std.debug.print("Router vs CPU F64 on 128 and 37 experts with ties: indices exact, weights max abs {e:.3} (bound 1e-6)\n", .{worst.shown()});
        if (b.route(logits, experts, 129, 1, in_stride, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 257, 8, 1, 257, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 64, 8, rows, 63, indices, weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.route(logits, 128, 8, rows, in_stride, indices.slice(2, rows * k * 4 - 2), weights)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    // Gathered Q4_0 matvec: six experts of 40 × 1,280 (two full 16-row
    // groups plus a partial one), slots [5, 0, 5, 2], shared and per-slot
    // inputs, both kernel paths, then NaN in every unselected expert.
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var q4_0: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 2) {
        q4_0 = sample.bytes;
        break;
    };
    const sample_bytes = q4_0 orelse return error.FixtureMissing;
    {
        const experts: usize = 6;
        const rows: usize = 40;
        const columns: usize = 1280;
        const slots = [_]u32{ 5, 0, 5, 2 };
        const region = try tiledMatrix(alloc, sample_bytes, 2, experts * rows, columns);
        defer alloc.free(region);
        const tensor: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = rows, .columns = columns, .bytes = region };
        const weights = try uploadBytes(b, region);
        const indices = try b.create(slots.len * 4);
        @memcpy(@as([*]u32, @ptrCast(@alignCast(indices.host)))[0..slots.len], &slots);
        const input = try b.create(slots.len * columns * 4);
        for (input.floats()) |*v| v.* = random.float(f32) * 2 - 1;
        const output = try b.create(slots.len * rows * 4);
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        var clean: [slots.len * rows]f32 = undefined;
        // (in_stride, in_group): one shared input, one per slot, and two
        // slots per input row (a two-row batch of k = 2).
        for ([_][2]usize{ .{ 0, 1 }, .{ columns, 1 }, .{ columns, 2 } }) |shape| for ([_]bool{ false, true }) |generic| {
            const in_stride = shape[0];
            const in_group = shape[1];
            b.generic_only = generic;
            for (output.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.matvecExpertsGrouped(weights, tensor, indices, slots.len, input, in_stride, in_group, output, rows);
            try b.commit();
            for (slots, 0..) |e, s| {
                const x = input.floats()[s / in_group * in_stride ..][0..columns];
                const matrix = try tensor.expert(e);
                try inference.cpu.matvec(io, matrix, x, expected, decoded);
                const stride = matrix.bytes.len / rows;
                for (0..rows) |r| {
                    try inference.quant.row(2, matrix.bytes[r * stride ..][0..stride], decoded);
                    var mass: f64 = 0;
                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                    expectClose(if (generic) "gathered matvec (generic)" else "gathered matvec", output.floats()[s * rows + r], expected[r], @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                        std.debug.print("  in_stride {d}, in_group {d}, slot {d} (expert {d}), row {d}\n", .{ in_stride, in_group, s, e, r });
                        return err;
                    };
                }
            }
            if (in_stride == 0 and !generic) @memcpy(&clean, output.floats()[0 .. slots.len * rows]);
        };
        b.generic_only = false;
        // Poison: NaN scales in experts 1, 3, 4; the selected outputs are bit-identical.
        const poisoned = try alloc.dupe(u8, region);
        defer alloc.free(poisoned);
        const per_expert = region.len / experts;
        for ([_]usize{ 1, 3, 4 }) |e| {
            var offset: usize = e * per_expert;
            while (offset < (e + 1) * per_expert) : (offset += 18) std.mem.writeInt(u16, poisoned[offset..][0..2], 0x7e00, .little);
        }
        @memcpy(weights.host[0..poisoned.len], poisoned);
        for (output.floats()) |*v| v.* = std.math.nan(f32);
        try b.begin();
        try b.matvecExperts(weights, tensor, indices, slots.len, input, 0, output, rows);
        try b.commit();
        for (output.floats()[0 .. slots.len * rows], clean) |got, want| if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
            std.debug.print("gathered matvec read an unselected expert: {d} vs {d}\n", .{ got, want });
            return error.MetalMismatch;
        };
        @memcpy(weights.host[0..region.len], region);
        // Contract: slot inputs stay float4-aligned, indices word-aligned, one slot at least.
        if (b.matvecExperts(weights, tensor, indices, slots.len, input, columns + 1, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExperts(weights, tensor, indices.slice(2, 8), 2, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExperts(weights, tensor, indices, 0, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matvecExpertsGrouped(weights, tensor, indices, slots.len, input, columns, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        var bad = tensor;
        bad.experts = 7;
        if (b.matvecExperts(weights, bad, indices, 1, input, 0, output, rows)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        // A dense F32 tensor of 3 experts × 8 rows through the generic branch (rows below one group).
        {
            const f_rows: usize = 8;
            const f_columns: usize = 32;
            const f_region = try alloc.alloc(u8, 3 * f_rows * f_columns * 4);
            defer alloc.free(f_region);
            for (0..3 * f_rows * f_columns) |i| std.mem.writeInt(u32, f_region[i * 4 ..][0..4], @bitCast(random.floatNorm(f32)), .little);
            const f_tensor: inference.cpu.ExpertMatrix = .{ .encoding = 0, .experts = 3, .rows = f_rows, .columns = f_columns, .bytes = f_region };
            const f_weights = try uploadBytes(b, f_region);
            const f_indices = try b.create(8);
            @as([*]u32, @ptrCast(@alignCast(f_indices.host)))[0] = 2;
            @as([*]u32, @ptrCast(@alignCast(f_indices.host)))[1] = 1;
            const f_out = try b.create(2 * f_rows * 4);
            try b.begin();
            try b.matvecExperts(f_weights, f_tensor, f_indices, 2, input, f_columns, f_out, f_rows);
            try b.commit();
            var f_expected: [8]f32 = undefined;
            for ([_]u32{ 2, 1 }, 0..) |e, s| {
                try inference.cpu.matvec(io, try f_tensor.expert(e), input.floats()[s * f_columns ..][0..f_columns], &f_expected, decoded);
                for (f_out.floats()[s * f_rows ..][0..f_rows], f_expected) |got, want| try expectClose("gathered dense matvec", got, want, 1e-5);
            }
        }
    }
    // The decode chain over three tokens: route → gathered gate-up →
    // gelu·up rows → gathered down → combine (with and without the
    // per-expert down scale) against `cpu.experts.ffn` per token. Six
    // experts of width 256 and the model's ff of 704 (the down projection's
    // 22-block rows on the specialized 32-value kernels), k 3.
    {
        const experts: usize = 6;
        const k: usize = 3;
        const tokens: usize = 3;
        const width: usize = 256;
        const ff: usize = 704;
        const gu_region = try tiledMatrix(alloc, sample_bytes, 2, experts * 2 * ff, width);
        defer alloc.free(gu_region);
        const down_region = try tiledMatrix(alloc, sample_bytes, 2, experts * width, ff);
        defer alloc.free(down_region);
        tameScales(gu_region, 2);
        tameScales(down_region, 2);
        const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = 2 * ff, .columns = width, .bytes = gu_region };
        const down: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
        const gu_weights = try uploadBytes(b, gu_region);
        const down_weights = try uploadBytes(b, down_region);
        const scales = try b.create(experts * 4);
        for (scales.floats()) |*v| v.* = random.float(f32) + 0.5;
        const logits = try b.create(tokens * experts * 4);
        for (logits.floats()) |*v| v.* = random.floatNorm(f32);
        const x = try b.create(tokens * width * 4);
        for (x.floats()) |*v| v.* = random.floatNorm(f32) * 0.05;
        const indices = try b.create(tokens * k * 4);
        const weights = try b.create(tokens * k * 4);
        const gu_out = try b.create(tokens * k * 2 * ff * 4);
        const hidden = try b.create(tokens * k * ff * 4);
        const y = try b.create(tokens * k * width * 4);
        const out = try b.create(tokens * width * 4);
        const scratch = try alloc.alloc(f32, (inference.cpu.experts.Ffn{ .gate_up = gate_up, .down = down }).scratchLen());
        defer alloc.free(scratch);
        const acc = try alloc.alloc(f64, width);
        defer alloc.free(acc);
        const expected = try alloc.alloc(f32, width);
        defer alloc.free(expected);
        var worst: check_stats.Worst = .{};
        for ([_]bool{ true, false }) |scaled| {
            try b.begin();
            try b.route(logits, experts, k, tokens, experts, indices, weights);
            for (0..tokens) |t| {
                try b.matvecExperts(gu_weights, gate_up, indices.slice(t * k * 4, k * 4), k, x.slice(t * width * 4, width * 4), 0, gu_out.slice(t * k * 2 * ff * 4, k * 2 * ff * 4), 2 * ff);
            }
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, tokens * k, 2 * ff, 2 * ff, ff);
            for (0..tokens) |t| {
                try b.matvecExperts(down_weights, down, indices.slice(t * k * 4, k * 4), k, hidden.slice(t * k * ff * 4, k * ff * 4), ff, y.slice(t * k * width * 4, k * width * 4), width);
            }
            try b.combineExperts(y, weights, indices, if (scaled) scales else null, out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            var cpu_indices: [3]u32 = undefined;
            var cpu_weights: [3]f32 = undefined;
            for (0..tokens) |t| {
                try inference.cpu.experts.route(logits.floats()[t * experts ..][0..experts], &cpu_indices, &cpu_weights);
                try std.testing.expectEqualSlices(u32, &cpu_indices, @as([*]const u32, @ptrCast(@alignCast(indices.host)))[t * k ..][0..k]);
                try inference.cpu.experts.ffn(io, .{ .gate_up = gate_up, .down = down, .down_scale = if (scaled) scales.floats() else null }, x.floats()[t * width ..][0..width], &cpu_indices, &cpu_weights, expected, scratch, acc);
                var magnitude: f64 = 0;
                for (expected) |v| magnitude = @max(magnitude, @abs(v));
                const tolerance: f64 = 2e-5 * (1 + magnitude);
                for (out.floats()[t * width ..][0..width], expected) |got, want| {
                    worst.observe(@abs(@as(f64, got) - want) / (1 + magnitude));
                    expectClose("expert chain", got, want, @floatCast(tolerance)) catch |err| {
                        std.debug.print("  token {d}, scaled {}\n", .{ t, scaled });
                        return err;
                    };
                }
            }
        }
        std.debug.print("Expert decode chain (route, gathered gate-up, gelu rows, gathered down, combine) vs CPU F64 over 3 tokens: worst |difference| / (1 + max|y|) {e:.3} (bound 2e-5)\n", .{worst.shown()});
        // Contract: the pair output must not alias its inputs; combine needs every slot's weight.
        if (b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), gu_out, ff, tokens * k, 2 * ff, 2 * ff, ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.combineExperts(y, weights.slice(0, 8), indices, null, out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.combineExperts(y, weights, indices, scales.slice(0, 8), out, .{ .columns = width, .slots = k, .rows = tokens, .experts = experts, .in_stride = width, .out_stride = width })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
    // The prefill path: route, expert lists, gathered gate-up tiles, gelu
    // rows, gathered down tiles, combine, over a chunk of 45 tokens (135
    // slot rows: not a multiple of 32), six experts, k 3, expert 0 taking
    // every token (two tiles, one partial) and expert 5 none; both tile
    // kernels against `cpu.experts.ffn` per token and against the decode
    // path row by row; then a chunk of one token; then the contracts.
    {
        const experts: usize = 6;
        const k: usize = 3;
        const width: usize = 256;
        const ff: usize = 704;
        const chunk: usize = 45;
        const n = chunk * k;
        const gu_region = try tiledMatrix(alloc, sample_bytes, 2, experts * 2 * ff, width);
        defer alloc.free(gu_region);
        const down_region = try tiledMatrix(alloc, sample_bytes, 2, experts * width, ff);
        defer alloc.free(down_region);
        tameScales(gu_region, 2);
        tameScales(down_region, 2);
        const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = 2 * ff, .columns = width, .bytes = gu_region };
        const down: inference.cpu.ExpertMatrix = .{ .encoding = 2, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
        const gu_weights = try uploadBytes(b, gu_region);
        const down_weights = try uploadBytes(b, down_region);
        const scales = try b.create(experts * 4);
        for (scales.floats()) |*v| v.* = random.float(f32) + 0.5;
        const logits = try b.create(chunk * experts * 4);
        for (0..chunk) |t| for (0..experts) |e| {
            logits.floats()[t * experts + e] = if (e == 0) 8 else if (e == 5) -50 else random.floatNorm(f32);
        };
        const x = try b.create(chunk * width * 4);
        for (x.floats()) |*v| v.* = random.floatNorm(f32);
        const layout = Backend.expertListsLayout(n, experts);
        const indices = try b.create(n * 4);
        const weights = try b.create(n * 4);
        const lists = try b.create(layout.words * 4);
        const gu_out = try b.create(n * 2 * ff * 4);
        const hidden = try b.create(n * ff * 4);
        const y = try b.create(n * width * 4);
        const out = try b.create(chunk * width * 4);
        const decode_out = try b.create(chunk * width * 4);
        const scratch = try alloc.alloc(f32, (inference.cpu.experts.Ffn{ .gate_up = gate_up, .down = down }).scratchLen());
        defer alloc.free(scratch);
        const acc = try alloc.alloc(f64, width);
        defer alloc.free(acc);
        const expected = try alloc.alloc(f32, chunk * width);
        defer alloc.free(expected);
        // The decode path on the same chunk: the tiles must agree with it row by row.
        try b.begin();
        try b.route(logits, experts, k, chunk, experts, indices, weights);
        for (0..chunk) |t| try b.matvecExperts(gu_weights, gate_up, indices.slice(t * k * 4, k * 4), k, x.slice(t * width * 4, width * 4), 0, gu_out.slice(t * k * 2 * ff * 4, k * 2 * ff * 4), 2 * ff);
        try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, n, 2 * ff, 2 * ff, ff);
        for (0..chunk) |t| try b.matvecExperts(down_weights, down, indices.slice(t * k * 4, k * 4), k, hidden.slice(t * k * ff * 4, k * ff * 4), ff, y.slice(t * k * width * 4, k * width * 4), width);
        try b.combineExperts(y, weights, indices, scales, decode_out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
        try b.commit();
        const idx = @as([*]const u32, @ptrCast(@alignCast(indices.host)))[0..n];
        var chunk_max: f64 = 0;
        {
            var cpu_indices: [3]u32 = undefined;
            var cpu_weights: [3]f32 = undefined;
            for (0..chunk) |t| {
                try inference.cpu.experts.route(logits.floats()[t * experts ..][0..experts], &cpu_indices, &cpu_weights);
                try std.testing.expectEqualSlices(u32, &cpu_indices, idx[t * k ..][0..k]);
                try inference.cpu.experts.ffn(io, .{ .gate_up = gate_up, .down = down, .down_scale = scales.floats() }, x.floats()[t * width ..][0..width], &cpu_indices, &cpu_weights, expected[t * width ..][0..width], scratch, acc);
            }
            for (expected) |v| chunk_max = @max(chunk_max, @abs(v));
        }
        const words = @as([*]u32, @ptrCast(@alignCast(lists.host)))[0..layout.words];
        var worst_cpu: [2]check_stats.Worst = .{ .{}, .{} };
        var worst_decode: [2]check_stats.Worst = .{ .{}, .{} };
        for ([_]bool{ false, true }, 0..) |generic, which| {
            b.generic_only = generic;
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            @memset(words, 0xffffffff);
            try b.begin();
            try b.expertLists(indices, chunk, k, experts, lists);
            try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width, k, gu_out, 2 * ff);
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, n, 2 * ff, 2 * ff, ff);
            try b.matmulExperts(down_weights, down, lists, chunk, k, hidden, ff, 1, y, width);
            try b.combineExperts(y, weights, indices, scales, out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            b.generic_only = false;
            // The lists: the skew, the offsets, every tile's (expert, first,
            // count), and the row list as a permutation grouped by expert.
            var counts: [experts]usize = @splat(0);
            for (idx) |e| counts[e] += 1;
            if (counts[0] != chunk or counts[5] != 0) return error.SkewNotProduced;
            var offset: usize = 0;
            var tiles: usize = 0;
            for (0..experts) |e| {
                if (words[2 + e] != offset) return error.ListsMismatch;
                var t: usize = 0;
                while (t < counts[e]) : (t += 32) {
                    const entry = words[layout.tiles_at + 3 * tiles ..][0..3];
                    if (entry[0] != e or entry[1] != offset + t or entry[2] != @min(32, counts[e] - t)) return error.ListsMismatch;
                    tiles += 1;
                }
                for (words[layout.rows_at + offset ..][0..counts[e]]) |s| if (s >= n or idx[s] != e) return error.ListsMismatch;
                offset += counts[e];
            }
            if (words[0] != tiles or words[1] != n or words[2 + experts] != n) return error.ListsMismatch;
            const seen = try alloc.alloc(bool, n);
            defer alloc.free(seen);
            @memset(seen, false);
            for (words[layout.rows_at..][0..n]) |s| {
                if (seen[s]) return error.ListsMismatch;
                seen[s] = true;
            }
            // Outputs: the F32 tiles differ from the CPU by rounding order;
            // the half tiles round both operands of both projections.
            const bound: f64 = if (generic) 2e-5 else 2e-3;
            for (out.floats(), expected, decode_out.floats(), 0..) |got, want, dec, i| {
                worst_cpu[which].observe(@abs(@as(f64, got) - want) / chunk_max);
                worst_decode[which].observe(@abs(@as(f64, got) - dec) / chunk_max);
                expectClose(if (generic) "expert prefill (generic tile)" else "expert prefill (half tile)", got, want, @floatCast(bound * chunk_max)) catch |err| {
                    std.debug.print("  token {d}, column {d}\n", .{ i / width, i % width });
                    return err;
                };
            }
        }
        std.debug.print("Expert prefill chain (lists, gathered gate-up and down tiles) over 45 tokens vs CPU F64: worst |difference| / max|y| F32 tile {e:.3} (bound 2e-5), half tile {e:.3} (bound 2e-3); vs the decode path {e:.3} and {e:.3}\n", .{ worst_cpu[1].shown(), worst_cpu[0].shown(), worst_decode[1].shown(), worst_decode[0].shown() });
        // A chunk of one token: three slot rows, every tile partial; the
        // same token as row 0 of the chunk above.
        {
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.route(logits, experts, k, 1, experts, indices, weights);
            try b.expertLists(indices, 1, k, experts, lists);
            try b.matmulExperts(gu_weights, gate_up, lists, 1, k, x, width, k, gu_out, 2 * ff);
            try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, k, 2 * ff, 2 * ff, ff);
            try b.matmulExperts(down_weights, down, lists, 1, k, hidden, ff, 1, y, width);
            try b.combineExperts(y, weights, indices, scales, out, .{ .columns = width, .slots = k, .rows = 1, .experts = experts, .in_stride = width, .out_stride = width });
            try b.commit();
            if (words[0] != k) return error.ListsMismatch;
            for (out.floats()[0..width], expected[0..width]) |got, want| try expectClose("expert prefill (one token)", got, want, @floatCast(2e-3 * chunk_max));
        }
        // Contracts: rows not a multiple of 8, a short lists buffer, an
        // unaligned input row stride, a zero input group, too many experts.
        var bad = gate_up;
        bad.rows = 2 * ff - 4;
        bad.bytes = gu_region[0 .. gu_region.len / (2 * ff) * (2 * ff - 4)];
        if (b.matmulExperts(gu_weights, bad, lists, chunk, k, x, width, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists.slice(0, layout.words * 4 - 4), chunk, k, x, width, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width + 2, k, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.matmulExperts(gu_weights, gate_up, lists, chunk, k, x, width, 0, gu_out, 2 * ff)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.expertLists(indices, chunk, k, 257, lists)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
        if (b.expertLists(indices, chunk, k, experts, lists.slice(0, layout.words * 4 - 4))) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    }
}

/// The K-quant (Q4_K, Q5_K, Q6_K) gathered expert kernels on 16 experts of
/// random blocks with tamed scales: the decode matvec on 1,024 × 2,048 and
/// 512 × 2,048 (the wide geometry), 2,048 × 512 and 100 × 768 (the narrow
/// one; a partial row group, three blocks) over 1, 2, and 9 tokens of k 4,
/// and the prefill tiles on 2,048 × 512 and 512 × 2,048
/// over a 96-token chunk routed so every bucket (64, 32, 16) holds tiles,
/// each against the F64 CPU matvec of the selected expert and against the
/// generic kernels (`generic_only`); the tile's expert-order modes bit for
/// bit against the scattered tile. Every written output is checked finite.
pub fn checkKQuantExperts(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    const experts: usize = 16;
    const k: usize = 4;
    const chunk: usize = 96;
    const n = chunk * k;
    const max_columns: usize = 2048;
    // Slot 0: expert 0 on 49 tokens (one 64-row tile, 49 valid), expert 1 on 47
    // (a 32-row and a 16-row tile); slot 1: expert 2 on all 96 (64 + 32);
    // slot 2: expert 3 on 17 (a 32-row tile), 4 on 16 (a 16-row tile), 5 on
    // 63; slot 3: experts 6..14 at random (16-row tiles), expert 15 never.
    var prng = std.Random.DefaultPrng.init(0x4b4b);
    const random = prng.random();
    const indices = try b.create(n * 4);
    const idx = @as([*]u32, @ptrCast(@alignCast(indices.host)))[0..n];
    for (0..chunk) |t| {
        idx[t * k + 0] = if (t < 49) 0 else 1;
        idx[t * k + 1] = 2;
        idx[t * k + 2] = if (t < 17) 3 else if (t < 33) 4 else 5;
        idx[t * k + 3] = 6 + random.uintLessThan(u32, 9);
    }
    const x = try b.create(n * max_columns * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const x_half = try b.create(n * max_columns * 2);
    const out = try b.create(n * max_columns * 4);
    const generic_out = try b.create(n * max_columns * 4);
    const mode_out = try b.create(n * max_columns * 4);
    const layout = Backend.expertListsLayout(n, experts);
    const lists = try b.create(layout.words * 4);
    try b.begin();
    try b.expertLists(indices, chunk, k, experts, lists);
    try b.commit();
    const words = @as([*]const u32, @ptrCast(@alignCast(lists.host)))[0..layout.words];
    for (0..3) |bucket| if (words[layout.counts_at + bucket] == 0) return error.BucketNotExercised;
    const row_list = words[layout.rows_at..][0..n];
    const expected = try alloc.alloc(f32, max_columns);
    defer alloc.free(expected);
    const decoded = try alloc.alloc(f32, max_columns);
    defer alloc.free(decoded);
    const mass = try alloc.alloc(f64, max_columns);
    defer alloc.free(mass);
    const decode_expected = try alloc.alloc(f32, 9 * k * max_columns);
    defer alloc.free(decode_expected);
    const decode_mass = try alloc.alloc(f64, 9 * k * max_columns);
    defer alloc.free(decode_mass);
    // 0 matvec, 1 generic matvec, 2 half tile, 3 generic tile, 4 half tile vs generic tile.
    var worst: [5]check_stats.Worst = @splat(.{});
    for ([_]u32{ 12, 13, 14 }) |encoding| {
        const layout_e = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
        for ([_][2]usize{ .{ 1024, 2048 }, .{ 2048, 512 }, .{ 512, 2048 }, .{ 100, 768 } }) |shape| {
            const rows = shape[0];
            const columns = shape[1];
            const region = try alloc.alloc(u8, experts * rows * (columns / layout_e.elements_per_block) * layout_e.bytes_per_block);
            defer alloc.free(region);
            random.bytes(region);
            tameScales(region, encoding);
            const tensor: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = rows, .columns = columns, .bytes = region };
            const weights = try uploadBytes(b, region);
            const stride = region.len / (experts * rows);
            if (Backend.specializedMatvec(encoding, 0, stride, 0) == null or !b.matmulExpertsSpecialized(weights, tensor)) return error.SpecializedPathNotSelected;
            const narrow: inference.metal.Kernel = switch (encoding) {
                12 => .matvec_experts_q4_k_8,
                13 => .matvec_experts_q5_k_8,
                else => .matvec_experts_q6_k_8,
            };
            if ((Backend.expertMatvecKernel(encoding, columns) == narrow) != (columns < 1024)) return error.SpecializedPathNotSelected;
            // Gate-like shapes share a token's row across its k slots; down reads one per slot.
            const in_group: usize = if (columns == 512) 1 else k;
            // The CPU product and Σ|w·x| of slot `s`'s expert at input row `s / in_group`.
            const Reference = struct {
                fn of(io_: std.Io, t: inference.cpu.ExpertMatrix, expert: u32, row: []const f32, want: []f32, scratch: []f32, sums: []f64) !void {
                    const matrix = try t.expert(expert);
                    try inference.cpu.matvec(io_, matrix, row, want[0..t.rows], scratch[0..t.columns]);
                    const row_bytes = matrix.bytes.len / t.rows;
                    for (0..t.rows) |r| {
                        try inference.quant.row(t.encoding, matrix.bytes[r * row_bytes ..][0..row_bytes], scratch[0..t.columns]);
                        var m: f64 = 0;
                        for (scratch[0..t.columns], row) |w, v| m += @abs(@as(f64, w) * v);
                        sums[r] = m;
                    }
                }
            };
            // Decode: 1, 2, and 9 tokens, both kernels, against the CPU (the
            // smaller batches' slots are the first of the 9-token one's).
            const decode_slots = 9 * k;
            for (0..decode_slots) |s| try Reference.of(io, tensor, idx[s], x.floats()[s / in_group * columns ..][0..columns], decode_expected[s * max_columns ..][0..max_columns], decoded, decode_mass[s * max_columns ..][0..max_columns]);
            for ([_]usize{ 1, 2, 9 }) |tokens| {
                const slots = tokens * k;
                for ([_]bool{ false, true }) |generic| {
                    b.generic_only = generic;
                    defer b.generic_only = false;
                    for (out.floats()[0 .. slots * rows]) |*v| v.* = std.math.nan(f32);
                    try b.begin();
                    try b.matvecExpertsGrouped(weights, tensor, indices, slots, x, columns, in_group, out, rows);
                    try b.commit();
                    for (0..slots) |s| for (0..rows) |r| {
                        const got = out.floats()[s * rows + r];
                        const want = decode_expected[s * max_columns + r];
                        const m = decode_mass[s * max_columns + r];
                        worst[@intFromBool(generic)].observe(@abs(@as(f64, got) - want) / m);
                        expectClose(if (generic) "K-quant gathered matvec (generic)" else "K-quant gathered matvec", got, want, @floatCast(m * 4e-6 + 1e-6)) catch |err| {
                            std.debug.print("  encoding {d}, {d}x{d}, tokens {d}, slot {d}, row {d}\n", .{ encoding, rows, columns, tokens, s, r });
                            return err;
                        };
                    };
                }
            }
            if (rows == 1024 or rows == 100) continue;
            // Prefill: the half tiles and the generic tile over the chunk.
            for (out.floats()[0 .. n * rows], generic_out.floats()[0 .. n * rows]) |*v, *g| {
                v.* = std.math.nan(f32);
                g.* = std.math.nan(f32);
            }
            try b.begin();
            try b.matmulExperts(weights, tensor, lists, chunk, k, x, columns, in_group, out, rows);
            try b.commit();
            b.generic_only = true;
            try b.begin();
            try b.matmulExperts(weights, tensor, lists, chunk, k, x, columns, in_group, generic_out, rows);
            try b.commit();
            b.generic_only = false;
            for (out.floats()[0 .. n * rows], generic_out.floats()[0 .. n * rows]) |v, g| if (!std.math.isFinite(v) or !std.math.isFinite(g)) return error.NonFiniteOutput;
            // Every seventh slot row (coprime to k: every slot position, and
            // rows of every bucket's tiles).
            var s: usize = 0;
            while (s < n) : (s += 7) {
                const row = x.floats()[s / in_group * columns ..][0..columns];
                try Reference.of(io, tensor, idx[s], row, expected, decoded, mass);
                for (0..rows) |r| {
                    const got = out.floats()[s * rows + r];
                    const gen = generic_out.floats()[s * rows + r];
                    worst[2].observe(@abs(@as(f64, got) - expected[r]) / mass[r]);
                    worst[3].observe(@abs(@as(f64, gen) - expected[r]) / mass[r]);
                    worst[4].observe(@abs(@as(f64, got) - gen) / mass[r]);
                    expectClose("K-quant expert tile (generic F32)", gen, expected[r], @floatCast(mass[r] * 4e-6 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                    expectClose("K-quant expert half tile", got, expected[r], @floatCast(mass[r] * 2e-4 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                    expectClose("K-quant expert half tile vs generic F32 tile", got, gen, @floatCast(mass[r] * 2e-4 + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, {d}x{d}, slot {d}, row {d}\n", .{ encoding, rows, columns, s, r });
                        return err;
                    };
                }
            }
            // The expert-order modes: output at list position j instead of
            // `row_list[j]`, and/or F16 input rows in list order; the same
            // products, so bit-identical to the scattered tile.
            const h = @as([*]f16, @ptrCast(@alignCast(x_half.host)))[0 .. n * columns];
            for (0..n) |j| for (0..columns) |c| {
                h[j * columns + c] = @floatCast(x.floats()[row_list[j] / in_group * columns + c]);
            };
            for ([_]Backend.ExpertMatmulMode{ .{ .contiguous_out = true }, .{ .half_contiguous_in = true }, .{ .contiguous_out = true, .half_contiguous_in = true } }) |mode| {
                for (mode_out.floats()[0 .. n * rows]) |*v| v.* = std.math.nan(f32);
                try b.begin();
                try b.matmulExpertsMode(weights, tensor, lists, chunk, k, if (mode.half_contiguous_in) x_half else x, columns, in_group, mode_out, rows, mode);
                try b.commit();
                for (0..n) |j| {
                    const dst = if (mode.contiguous_out) j else row_list[j];
                    const got = mode_out.floats()[dst * rows ..][0..rows];
                    const want = out.floats()[row_list[j] * rows ..][0..rows];
                    for (got, want) |g, w| if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(w))) {
                        std.debug.print("K-quant expert tile mode (contiguous_out {}, half_contiguous_in {}): encoding {d}, {d}x{d}, position {d}: {d} vs {d}\n", .{ mode.contiguous_out, mode.half_contiguous_in, encoding, rows, columns, j, g, w });
                        return error.MetalMismatch;
                    };
                }
            }
        }
    }
    std.debug.print("K-quant gathered experts (Q4_K, Q5_K, Q6_K; 16 experts, k 4; 1024x2048, 2048x512, 512x2048, 100x768), worst |difference| / sum|w*x|: matvec {e:.2}, generic matvec {e:.2} (bound 4e-6); 96-token chunk over the 64/32/16 buckets: half tile {e:.2} (bound 2e-4), generic tile {e:.2} (bound 4e-6), half vs generic {e:.2} (bound 2e-4); expert-order modes bit-identical\n", .{ worst[0].shown(), worst[1].shown(), worst[2].shown(), worst[3].shown(), worst[4].shown() });
}

/// `--experts-bench [CHUNK] [ENCODING]`: achieved bandwidth of the gathered
/// expert kernels on model shapes (128 experts, 8 selected; the 26B-A4B
/// shape is gate-up 1,408 × 2,816 and down 2,816 × 704 per expert, Q4_0):
/// GB/s of the **selected** experts' bytes per dispatch, 64 dispatches per
/// command buffer, best and mean of five, beside a dense matvec over the
/// same byte count (the rate a gathered kernel could at most reach); then
/// the prefill tiles over a chunk of CHUNK tokens (256 by default), the
/// bytes counted once per tile. ENCODING (a name, `Q4_K`) keeps only its
/// geometries.
pub fn expertsBench(alloc: std.mem.Allocator, chunk: usize, only: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    // Gemma 4 26B-A4B's Q4_0 experts, then Inkling 2's NVFP4 ones and its
    // Q8_0 ones (stored blocks 20-23); then the K-quants on a 2,048-wide
    // model with 512-wide experts and separate gate and up projections
    // (gate 512 × 2,048, down 2,048 × 512). Those with the flag also run
    // through the generic kernels.
    inline for (.{
        .{ "simple", 2, 2816, 704, false, true },
        .{ "nvfp4", 40, 2304, 1152, false, true },
        .{ "simple", 8, 2304, 1152, true, true },
        .{ "k-affine", 12, 2048, 512, true, false },
        .{ "k-affine", 13, 2048, 512, true, false },
        .{ "k-signed", 14, 2048, 512, true, false },
    }) |g| if (only == null or std.ascii.eqlIgnoreCase(only.?, inference.encoding.layout(g[1]).?.name)) {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ g[0] ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var sample: ?[]const u8 = null;
        for (fixtures.value.rows) |row| if (row.encoding == g[1]) {
            sample = row.bytes;
            break;
        };
        for ([_]bool{ false, true }) |generic| {
            if (generic and !g[4]) continue;
            backend.generic_only = generic;
            if (generic) std.debug.print("generic kernels:\n", .{});
            try expertsBenchGeometry(alloc, &backend, chunk, sample orelse return error.FixtureMissing, g[1], g[2], g[3], g[5]);
        }
        backend.generic_only = false;
    };
}

/// One geometry of `expertsBench`. `fused`: the gate and up projections are
/// one `2·ff × width` tensor; otherwise each is `ff × width`, the gate-up
/// cases measure one of them, and the chains run it twice (gate, then up).
fn expertsBenchGeometry(alloc: std.mem.Allocator, b: *Backend, chunk: usize, sample_bytes: []const u8, encoding: u32, width: usize, ff: usize, fused: bool) !void {
    const experts: usize = 128;
    const k: usize = 8;
    const gu_rows = if (fused) 2 * ff else ff;
    const gu_region = try tiledMatrixRows(alloc, sample_bytes, encoding, experts * gu_rows, width);
    defer alloc.free(gu_region);
    const down_region = try tiledMatrixRows(alloc, sample_bytes, encoding, experts * width, ff);
    defer alloc.free(down_region);
    const gate_up: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = gu_rows, .columns = width, .bytes = gu_region };
    const down: inference.cpu.ExpertMatrix = .{ .encoding = encoding, .experts = experts, .rows = width, .columns = ff, .bytes = down_region };
    const gu_weights = try uploadBytes(b, gu_region);
    const down_weights = try uploadBytes(b, down_region);
    const indices = try b.create(k * 4);
    @memcpy(@as([*]u32, @ptrCast(@alignCast(indices.host)))[0..k], &[_]u32{ 3, 17, 40, 41, 77, 90, 100, 127 });
    const weights = try b.create(k * 4);
    for (weights.floats()) |*v| v.* = 0.125;
    const x = try b.create(width * 4);
    for (x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const gu_out = try b.create(k * 2 * ff * 4);
    const hidden = try b.create(k * ff * 4);
    const y = try b.create(k * width * 4);
    const out = try b.create(width * 4);
    const gu_bytes = @as(f64, @floatFromInt(gu_region.len / experts * k));
    const down_bytes = @as(f64, @floatFromInt(down_region.len / experts * k));
    // Dense equivalents: one matrix holding the selected experts' bytes.
    const dense_gu: inference.cpu.Matrix = .{ .encoding = encoding, .rows = k * gu_rows, .columns = width, .bytes = gu_region[0 .. gu_region.len / experts * k] };
    const dense_down: inference.cpu.Matrix = .{ .encoding = encoding, .rows = width, .columns = k * ff, .bytes = down_region[0 .. down_region.len / experts * k] };
    const dense_x = try b.create(k * ff * 4);
    for (dense_x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const dense_out = try b.create(k * 2 * ff * 4);
    // Prefill: a chunk routed by the router over random logits (at 256
    // tokens 2,048 slot rows, every expert touched, 16 rows per expert on
    // average), the lists built once; the bytes are what the tiles read,
    // one expert matrix per tile.
    if (chunk == 0 or chunk > 4096) return error.InvalidChunk;
    const n = chunk * k;
    const layout = Backend.expertListsLayout(n, experts);
    const logits = try b.create(chunk * experts * 4);
    var prng = std.Random.DefaultPrng.init(0x26b);
    for (logits.floats()) |*v| v.* = prng.random().floatNorm(f32);
    const chunk_indices = try b.create(n * 4);
    const chunk_weights = try b.create(n * 4);
    const lists = try b.create(layout.words * 4);
    const chunk_x = try b.create(chunk * width * 4);
    for (chunk_x.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const chunk_gu_out = try b.create(n * 2 * ff * 4);
    const chunk_hidden = try b.create(n * ff * 4);
    const chunk_y = try b.create(n * width * 4);
    const chunk_out = try b.create(chunk * width * 4);
    try b.begin();
    try b.route(logits, experts, k, chunk, experts, chunk_indices, chunk_weights);
    try b.expertLists(chunk_indices, chunk, k, experts, lists);
    try b.commit();
    const tiles = @as([*]const u32, @ptrCast(@alignCast(lists.host)))[0];
    const tile_gu_bytes = @as(f64, @floatFromInt(gu_region.len / experts)) * @as(f64, @floatFromInt(tiles));
    const tile_down_bytes = @as(f64, @floatFromInt(down_region.len / experts)) * @as(f64, @floatFromInt(tiles));
    const Case = struct { name: []const u8, bytes: f64, which: enum { gate_up, down, chain, dense_gate_up, dense_down, prefill_gate_up, prefill_down, prefill_chain }, tokens: usize = 0 };
    var names: [5][64]u8 = undefined;
    // An unfused chain reads the gate-up shape twice (gate, then up).
    const gu_reads: f64 = if (fused) 1 else 2;
    const cases = [_]Case{
        .{ .name = try std.fmt.bufPrint(&names[0], "gathered {s} 8 × ({d}×{d})", .{ if (fused) "gate-up" else "gate", gu_rows, width }), .bytes = gu_bytes, .which = .gate_up },
        .{ .name = try std.fmt.bufPrint(&names[1], "gathered down 8 × ({d}×{d})", .{ width, ff }), .bytes = down_bytes, .which = .down },
        .{ .name = if (fused) "expert chain (gate-up, gelu, down, combine)" else "expert chain (gate, up, gelu, down, combine)", .bytes = gu_reads * gu_bytes + down_bytes, .which = .chain },
        .{ .name = try std.fmt.bufPrint(&names[3], "dense {d}×{d} (same bytes as {s})", .{ k * gu_rows, width, if (fused) "gate-up" else "gate" }), .bytes = gu_bytes, .which = .dense_gate_up },
        .{ .name = try std.fmt.bufPrint(&names[4], "dense {d}×{d} (same bytes as down)", .{ width, k * ff }), .bytes = down_bytes, .which = .dense_down },
        .{ .name = if (fused) "prefill gate-up tiles" else "prefill gate tiles", .bytes = tile_gu_bytes, .which = .prefill_gate_up, .tokens = chunk },
        .{ .name = "prefill down tiles", .bytes = tile_down_bytes, .which = .prefill_down, .tokens = chunk },
        .{ .name = "prefill chain (lists, tiles, gelu, combine)", .bytes = gu_reads * tile_gu_bytes + tile_down_bytes, .which = .prefill_chain, .tokens = chunk },
    };
    // The up projection's output: the second half of each fused-layout row.
    const gu_up = gu_out.slice(ff * 4, gu_out.len - ff * 4);
    const chunk_gu_up = chunk_gu_out.slice(ff * 4, chunk_gu_out.len - ff * 4);
    const rounds = 5;
    const repeats = 64;
    std.debug.print("encoding {d}: prefill chunk of {d} tokens: {d} slot rows in {d} tiles of 32 over {d} experts\n", .{ encoding, chunk, n, tiles, experts });
    std.debug.print("decode kernels: gate-up nu_{t}, down nu_{t}; prefill tiles: {s}\n", .{
        if (b.generic_only) .matvec_experts else Backend.expertMatvecKernel(encoding, width),
        if (b.generic_only) .matvec_experts else Backend.expertMatvecKernel(encoding, ff),
        if (b.matmulExpertsSpecialized(gu_weights, gate_up)) "half 64/32/16 buckets" else "generic F32 32x32",
    });
    std.debug.print("{s:<46} {s:>7} {s:>9} {s:>9}  rounds (GB/s of the selected experts' bytes)\n", .{ "case", "MB", "best", "mean" });
    for (cases) |case| {
        var best: f64 = 0;
        var total: f64 = 0;
        var best_seconds: f64 = std.math.inf(f64);
        var samples: [rounds]f64 = undefined;
        for (0..rounds + 2) |i| {
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| switch (case.which) {
                .gate_up => try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_out, 2 * ff),
                .down => try b.matvecExperts(down_weights, down, indices, k, hidden, ff, y, width),
                .chain => {
                    try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_out, 2 * ff);
                    if (!fused) try b.matvecExperts(gu_weights, gate_up, indices, k, x, 0, gu_up, 2 * ff);
                    try b.geluMulRows(gu_out, gu_out.slice(ff * 4, gu_out.len - ff * 4), hidden, ff, k, 2 * ff, 2 * ff, ff);
                    try b.matvecExperts(down_weights, down, indices, k, hidden, ff, y, width);
                    try b.combineExperts(y, weights, indices, null, out, .{ .columns = width, .slots = k, .experts = experts, .in_stride = width, .out_stride = width });
                },
                .dense_gate_up => try b.matvec(gu_weights, dense_gu, x, dense_out),
                .dense_down => try b.matvec(down_weights, dense_down, dense_x, dense_out),
                .prefill_gate_up => try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_out, 2 * ff),
                .prefill_down => try b.matmulExperts(down_weights, down, lists, chunk, k, chunk_hidden, ff, 1, chunk_y, width),
                .prefill_chain => {
                    try b.expertLists(chunk_indices, chunk, k, experts, lists);
                    try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_out, 2 * ff);
                    if (!fused) try b.matmulExperts(gu_weights, gate_up, lists, chunk, k, chunk_x, width, k, chunk_gu_up, 2 * ff);
                    try b.geluMulRows(chunk_gu_out, chunk_gu_out.slice(ff * 4, chunk_gu_out.len - ff * 4), chunk_hidden, ff, n, 2 * ff, 2 * ff, ff);
                    try b.matmulExperts(down_weights, down, lists, chunk, k, chunk_hidden, ff, 1, chunk_y, width);
                    try b.combineExperts(chunk_y, chunk_weights, chunk_indices, null, chunk_out, .{ .columns = width, .slots = k, .rows = chunk, .experts = experts, .in_stride = width, .out_stride = width });
                },
            };
            try b.commit();
            const seconds = (b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats));
            const rate = case.bytes / 1e9 / seconds;
            if (i < 2) continue; // warm-up
            samples[i - 2] = rate;
            best = @max(best, rate);
            best_seconds = @min(best_seconds, seconds);
            total += rate;
        }
        std.debug.print("{s:<46} {d:>7.1} {d:>9.1} {d:>9.1} ", .{ case.name, case.bytes / 1e6, best, total / rounds });
        for (samples) |r| std.debug.print(" {d:.0}", .{r});
        if (case.tokens != 0) std.debug.print("  ({d:.0} us per chunk; {d:.0} tok/s if 30 such layers were the whole cost)", .{ best_seconds * 1e6, @as(f64, @floatFromInt(case.tokens)) / (best_seconds * 30) });
        std.debug.print("\n", .{});
    }
}
