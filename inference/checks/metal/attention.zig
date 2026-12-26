//! Attention checks and benchmarks of the Metal fixture check
//! (`ops/attention`): the pinned fixtures, long, chunk, decode, verify, and
//! windowed attention against the F64 CPU reference in F32, F16, and Q8_0
//! caches; packed, grouped, and vision-span segments; and the
//! `--attention-bench` and `--decode-bench` measurement aids.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const Backend = common.Backend;
const Buffer = common.Buffer;
const openBackend = common.openBackend;
const expectClose = common.expectClose;
const upload = common.upload;
const captureCase = common.captureCase;

const AttentionCase = struct { query_heads: usize, kv_heads: usize, key_width: usize, value_width: usize, tokens: usize, visible_tokens: usize, scale: f32, queries: []const f32, keys: []const f32, values: []const f32, output: []const f32 };
const AttentionFixture = struct { revision: []const u8, cases: []const AttentionCase };

/// Pinned attention fixtures through the three-pass GPU attention.
pub fn checkPinnedAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const fixture = try std.json.parseFromSlice(AttentionFixture, alloc, @embedFile("../../src/cpu/fixtures/attention.json"), .{});
    defer fixture.deinit();
    for (fixture.value.cases) |case| {
        const keys = try upload(b, case.keys);
        const values = try upload(b, case.values);
        const queries = try upload(b, case.queries);
        const scores = try b.create(case.query_heads * case.visible_tokens * 4);
        const out = try b.create(case.output.len * 4);
        try b.begin();
        try b.attention(keys, values, queries, scores, out, .{ .query_heads = case.query_heads, .kv_heads = case.kv_heads, .key_width = case.key_width, .value_width = case.value_width, .visible = case.visible_tokens, .scale = case.scale });
        try b.commit();
        for (out.floats(), case.output) |got, want| try expectClose("attention", got, want, 1e-5);
    }
}

/// Model-shaped attention at a long visible prefix against the CPU
/// reference: 24 query heads, 4 KV heads, width 256, 1,021 visible tokens.
pub fn checkLongAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xa77e);
    const random = prng.random();
    const tokens: usize = 1024;
    const keys = try b.create(tokens * 4 * 256 * 4);
    const values = try b.create(tokens * 4 * 256 * 4);
    for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
    for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
    const queries = try b.create(24 * 256 * 4);
    for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
    const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens - 3, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() };
    var expected: [24 * 256]f32 = undefined;
    const scratch = try alloc.alloc(f64, tokens);
    defer alloc.free(scratch);
    try inference.cpu.attention.apply(input, &expected, scratch);
    const scores = try b.create(24 * tokens * 4);
    const out = try b.create(24 * 256 * 4);
    try b.begin();
    try b.attention(keys, values, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens - 3, .scale = 1.0 / 16.0 });
    try b.commit();
    for (expected, out.floats()) |e, a| try expectClose("long attention", a, e, 2e-5);
}

/// Causal tiled attention for a prefill chunk against the CPU reference per
/// query row: 256 queries at positions 1,792..2,047 over a 2,048-row cache
/// (every row compared, F64 reference, its own visible prefix), 8 queries
/// over a 16,384-row cache, then tails and poison: a chunk whose count and
/// total are not multiples of 8 or 32, with 1e30 in every key/value row
/// after query row 20's horizon — rows 0..20 must match the clean reference
/// and the later rows (which legitimately see the poison) must stay finite —
/// plus the single-token and three-token prompts from an empty cache.
pub fn checkChunkAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xe21);
    const random = prng.random();
    const Case = struct { position: usize, count: usize, poison_after: ?usize };
    const cases = [_]Case{ .{ .position = 1792, .count = 256, .poison_after = null }, .{ .position = 5, .count = 37, .poison_after = 20 }, .{ .position = 0, .count = 1, .poison_after = null }, .{ .position = 0, .count = 3, .poison_after = null }, .{ .position = 16376, .count = 8, .poison_after = null } };
    var worst: check_stats.Worst = .{};
    for (cases) |case| {
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const keys = try b.create(total * 4 * 256 * 4);
        const values = try b.create(total * 4 * 256 * 4);
        const queries = try b.create(rows * 24 * 256 * 4);
        const out = try b.create(rows * 6144 * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const checked_rows = if (case.poison_after) |t| t + 1 else case.count;
        if (case.poison_after) |t| {
            @memset(keys.floats()[(case.position + t + 1) * 1024 ..], 1e30);
            @memset(values.floats()[(case.position + t + 1) * 1024 ..], 1e30);
        }
        try b.begin();
        try b.attentionChunk(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 });
        try b.commit();
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        var expected: [24 * 256]f32 = undefined;
        for (0..checked_rows) |t| {
            const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = queries.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = keys.floats(), .values = values.floats() };
            try inference.cpu.attention.apply(input, &expected, scratch);
            for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                worst.observe(@abs(a - e));
                try expectClose("chunk attention", a, e, 1e-5);
            }
        }
        for (out.floats()[checked_rows * 6144 .. case.count * 6144]) |a| if (!std.math.isFinite(a)) return error.NonFiniteOutput;
    }
    std.debug.print("Chunk attention vs CPU F64 per row, up to 16,384 visible: max abs {e:.3} (bound 1e-5)\n", .{worst.shown()});
    // Contract: padded rows, widths, and cache coverage are validated before dispatch.
    const small = try b.create(8 * 4);
    try b.begin();
    if (b.attentionChunk(small, small, small, small, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = 0, .count = 1, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.attentionChunk(small, small, small, small, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 264, .position = 0, .count = 1, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0 })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    try b.commit();
}

/// F16 KV cache. `nu_pack_half` must round exactly as the CPU's `@floatCast`
/// (nearest even), so a host conversion of the same floats is bit-identical.
/// The half decode attention (1,021 visible, F32 queries) is checked two
/// ways: against the CPU reference over the *rounded* values (the kernel's
/// own error, same bound as the F32 kernel) and against the reference over
/// the original floats (what the rounding costs, printed for the record).
/// The half chunk attention reads half keys, values, and queries and rounds
/// its probability tile to half (matrix operands share one type), so its
/// bound against the rounded reference allows a 2^-11 relative perturbation
/// of every softmax weight over values of magnitude up to about 2: 1e-3
/// absolute, reached only when few keys are visible (the errors average out
/// over long prefixes; the measured worst is printed). Its poison value is
/// 6e4 (finite in half).
pub fn checkHalfCache(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xc13);
    const random = prng.random();
    const tokens: usize = 1024;
    const keys = try b.create(tokens * 1024 * 4);
    const values = try b.create(tokens * 1024 * 4);
    const queries = try b.create(24 * 256 * 4);
    for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
    for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
    for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
    const keys_h = try b.create(tokens * 1024 * 2);
    const values_h = try b.create(tokens * 1024 * 2);
    try b.begin();
    try b.packHalf(&.{ .{ .dst = keys_h, .src = keys, .count = tokens * 1024 }, .{ .dst = values_h, .src = values, .count = tokens * 1024 } });
    try b.commit();
    const rounded_keys = try alloc.alloc(f32, tokens * 1024);
    defer alloc.free(rounded_keys);
    const rounded_values = try alloc.alloc(f32, tokens * 1024);
    defer alloc.free(rounded_values);
    for ([_]struct { h: Buffer, f: Buffer, r: []f32 }{ .{ .h = keys_h, .f = keys, .r = rounded_keys }, .{ .h = values_h, .f = values, .r = rounded_values } }) |pair| {
        const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. tokens * 1024];
        for (halves, pair.f.floats(), pair.r) |got, original, *r| {
            const want: f16 = @floatCast(original);
            if (got != @as(u16, @bitCast(want))) return error.MetalPackMismatch;
            r.* = want;
        }
    }
    const visible = tokens - 3;
    var expected_rounded: [24 * 256]f32 = undefined;
    var expected_exact: [24 * 256]f32 = undefined;
    const scratch = try alloc.alloc(f64, tokens);
    defer alloc.free(scratch);
    try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = visible, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = rounded_keys, .values = rounded_values }, &expected_rounded, scratch);
    try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = visible, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected_exact, scratch);
    const scores = try b.create(24 * tokens * 4);
    const out = try b.create(24 * 256 * 4);
    try b.begin();
    try b.attention(keys_h, values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = visible, .scale = 1.0 / 16.0, .precision = .f16 });
    try b.commit();
    var worst_exact: check_stats.Worst = .{};
    var worst_rounded: check_stats.Worst = .{};
    var sum_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (expected_rounded, expected_exact, out.floats()) |r, e, a| {
        try expectClose("half attention", a, r, 2e-5);
        worst_rounded.observe(@abs(a - r));
        worst_exact.observe(@abs(a - e));
        sum_sq += @as(f64, a - e) * (a - e);
        ref_sq += @as(f64, e) * e;
    }
    std.debug.print("F16 KV decode attention, 1,021 visible: vs CPU over the rounded cache max abs {e:.3} (bound 2e-5); vs CPU over the F32 cache max abs {e:.3}, relative RMS {e:.3}\n", .{ worst_rounded.shown(), worst_exact.shown(), @sqrt(sum_sq / ref_sq) });

    // Half chunk attention on the cases, against the CPU reference over
    // the rounded keys, values, and queries.
    const Case = struct { position: usize, count: usize, poison_after: ?usize };
    const cases = [_]Case{ .{ .position = 1792, .count = 256, .poison_after = null }, .{ .position = 5, .count = 37, .poison_after = 20 }, .{ .position = 0, .count = 1, .poison_after = null }, .{ .position = 0, .count = 3, .poison_after = null }, .{ .position = 16376, .count = 8, .poison_after = null } };
    var worst_chunk: check_stats.Worst = .{};
    for (cases) |case| {
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create(total * 1024 * 4);
        const v32 = try b.create(total * 1024 * 4);
        const q32 = try b.create(rows * 24 * 256 * 4);
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const checked_rows = if (case.poison_after) |t| t + 1 else case.count;
        if (case.poison_after) |t| {
            @memset(k32.floats()[(case.position + t + 1) * 1024 ..], 6e4);
            @memset(v32.floats()[(case.position + t + 1) * 1024 ..], 6e4);
        }
        const k16 = try b.create(total * 1024 * 2);
        const v16 = try b.create(total * 1024 * 2);
        const q16 = try b.create(rows * 24 * 256 * 2);
        const out_c = try b.create(rows * 6144 * 4);
        try b.begin();
        try b.packHalf(&.{ .{ .dst = k16, .src = k32, .count = total * 1024 }, .{ .dst = v16, .src = v32, .count = total * 1024 } });
        try b.packHalf(&.{.{ .dst = q16, .src = q32, .count = rows * 24 * 256 }});
        try b.attentionChunk(k16, v16, q16, out_c, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = .f16 });
        try b.commit();
        // The rounded operands, read back from the packed buffers, are the reference's inputs.
        for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = k16, .f = k32 }, .{ .h = v16, .f = v32 }, .{ .h = q16, .f = q32 } }) |pair| {
            const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
            for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
        }
        const chunk_scratch = try alloc.alloc(f64, total);
        defer alloc.free(chunk_scratch);
        var expected: [24 * 256]f32 = undefined;
        for (0..checked_rows) |t| {
            try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats(), .values = v32.floats() }, &expected, chunk_scratch);
            for (expected, out_c.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                worst_chunk.observe(@abs(a - e));
                try expectClose("half chunk attention", a, e, 1e-3);
            }
        }
        for (out_c.floats()[checked_rows * 6144 .. case.count * 6144]) |a| if (!std.math.isFinite(a)) return error.NonFiniteOutput;
    }
    std.debug.print("F16 KV chunk attention vs CPU over the rounded operands per row: max abs {e:.3} (bound 1e-3)\n", .{worst_chunk.shown()});
    // Contract: pair count, zero count, overlap, and half alignment are refused before dispatch.
    const small = try b.create(64);
    try b.begin();
    try std.testing.expectError(error.InvalidShape, b.packHalf(&.{}));
    try std.testing.expectError(error.InvalidShape, b.packHalf(&.{.{ .dst = small, .src = small, .count = 0 }}));
    try std.testing.expectError(error.InvalidShape, b.packHalf(&.{.{ .dst = small, .src = small, .count = 8 }}));
    try std.testing.expectError(error.InvalidShape, b.packHalf(&.{ .{ .dst = small, .src = keys, .count = 8 }, .{ .dst = small, .src = keys, .count = 8 }, .{ .dst = small, .src = keys, .count = 8 } }));
    try std.testing.expectError(error.InvalidShape, b.attention(keys_h.slice(1, keys_h.len - 1), values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0, .precision = .f16 }));
    try std.testing.expectError(error.InvalidShape, b.attention(keys_h, values_h, queries, scores, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens + 1, .scale = 1.0 / 16.0, .precision = .f16 }));
    try b.commit();
}

/// Flash-decoding attention: the pinned fixtures (tiny widths, one split,
/// mostly empty SIMD groups) at the three-pass tolerance, then the model
/// shape at 257 visible (two splits, the second short), 1,021, 16,385 (64
/// uneven splits), and 32,000 rows against the F64 CPU reference, F32 cache
/// and F16 cache (over the rounded rows: this kernel keeps queries and
/// probabilities F32, so the F16 bound is the F32 one). The bound widens
/// with the row count: F32 online sums over 32,000 terms.
pub fn checkDecodeAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const fixture = try std.json.parseFromSlice(AttentionFixture, alloc, @embedFile("../../src/cpu/fixtures/attention.json"), .{});
    defer fixture.deinit();
    for (fixture.value.cases) |case| {
        const keys = try upload(b, case.keys);
        const values = try upload(b, case.values);
        const queries = try upload(b, case.queries);
        const partials = try b.create(Backend.attentionDecodePartials(case.query_heads, case.value_width) * 4);
        const out = try b.create(case.output.len * 4);
        try b.begin();
        try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = case.query_heads, .kv_heads = case.kv_heads, .key_width = case.key_width, .value_width = case.value_width, .visible = case.visible_tokens, .scale = case.scale });
        try b.commit();
        for (out.floats(), case.output) |got, want| try expectClose("decode attention fixture", got, want, 1e-5);
    }
    var prng = std.Random.DefaultPrng.init(0xc14);
    const random = prng.random();
    const partials = try b.create(Backend.attentionDecodePartials(24, 256) * 4);
    const out = try b.create(24 * 256 * 4);
    const queries = try b.create(24 * 256 * 4);
    for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
    const Case = struct { visible: usize, bound: f32 };
    for ([_]Case{ .{ .visible = 257, .bound = 2e-5 }, .{ .visible = 1021, .bound = 2e-5 }, .{ .visible = 16385, .bound = 1e-4 }, .{ .visible = 32000, .bound = 1e-4 } }) |case| {
        const tokens = case.visible;
        const keys = try b.create(tokens * 1024 * 4);
        const values = try b.create(tokens * 1024 * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        const scratch = try alloc.alloc(f64, tokens);
        defer alloc.free(scratch);
        var expected: [24 * 256]f32 = undefined;
        try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected, scratch);
        try b.begin();
        try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens, .scale = 1.0 / 16.0 });
        try b.commit();
        var worst: check_stats.Worst = .{};
        for (expected, out.floats()) |e, a| {
            worst.observe(@abs(a - e));
            try expectClose("decode attention f32", a, e, case.bound);
        }
        // The same rows rounded to half, the reference over the rounded values.
        const keys_h = try b.create(tokens * 1024 * 2);
        const values_h = try b.create(tokens * 1024 * 2);
        try b.begin();
        try b.packHalf(&.{ .{ .dst = keys_h, .src = keys, .count = tokens * 1024 }, .{ .dst = values_h, .src = values, .count = tokens * 1024 } });
        try b.commit();
        for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys_h, .f = keys }, .{ .h = values_h, .f = values } }) |pair| {
            const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. tokens * 1024];
            for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
        }
        try inference.cpu.attention.apply(.{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = tokens, .visible_tokens = tokens, .scale = 1.0 / 16.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, &expected, scratch);
        try b.begin();
        try b.attentionDecode(keys_h, values_h, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = tokens, .scale = 1.0 / 16.0, .precision = .f16 });
        try b.commit();
        var worst_h: check_stats.Worst = .{};
        for (expected, out.floats()) |e, a| {
            worst_h.observe(@abs(a - e));
            try expectClose("decode attention f16", a, e, case.bound);
        }
        std.debug.print("Flash-decoding attention, {d} visible ({d} splits) vs CPU F64: F32 cache max abs {e:.3}, F16 cache over the rounded rows {e:.3} (bound {e:.0})\n", .{ tokens, Backend.attentionDecodeSplits(tokens), worst.shown(), worst_h.shown(), case.bound });
    }
    // Contract: group size, widths, partial and cache coverage are refused before dispatch.
    const small = try b.create(64);
    try b.begin();
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, out, .{ .query_heads = 36, .kv_heads = 5, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 264, .visible = 1, .scale = 1.0 / 16.0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, queries, small, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = 1, .scale = 1.0 / 16.0 }));
    try b.commit();
}

/// The `q8_0` cache (docs/engine/metal-attention.md § Q8_0 KV cache):
/// `packQ8` bit-identical to `quant_encode.q8_0Row` (zero, tiny, NaN, and
/// infinite blocks included); `unpackQ8` bit-identical to the CPU decoder
/// rounded to half; the Q8_0 split pass (decode, wide, verify rows)
/// against the CPU F64 reference over the dequantized rows at the F32
/// kernel's bounds (its own error: `d * q` is exact in F32), and the
/// rounding's cost against the original floats printed and bounded;
/// shape refusals.
pub fn checkQ8Cache(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x0880);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize, visible: usize, rows: usize };
    // Saluki's full-attention layer at three depths and a verify batch;
    // Gemma 4's global layer (16 heads of 512 over one KV head); Muse
    // Glimmer's 32 heads of 128 over two; a width only the general
    // kernel takes (12 heads of 96 over 4).
    const geometries = [_]Geometry{
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 257, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 1021, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 16385, .rows = 1 },
        .{ .qh = 24, .kvh = 4, .hd = 256, .visible = 4099, .rows = 5 },
        .{ .qh = 16, .kvh = 1, .hd = 512, .visible = 2049, .rows = 1 },
        .{ .qh = 32, .kvh = 2, .hd = 128, .visible = 1021, .rows = 1 },
        .{ .qh = 32, .kvh = 2, .hd = 128, .visible = 2051, .rows = 3 },
        .{ .qh = 12, .kvh = 4, .hd = 96, .visible = 1021, .rows = 1 },
    };
    // Edge blocks: all zero, tiny (a subnormal F16 scale), one NaN, one
    // infinity, and an ordinary one.
    {
        var edge: [160]f32 = undefined;
        for (&edge) |*x| x.* = random.floatNorm(f32) * 0.5;
        @memset(edge[0..32], 0);
        for (edge[32..64]) |*x| x.* *= 1e-6;
        edge[70] = std.math.nan(f32);
        edge[100] = std.math.inf(f32);
        const src = try upload(b, &edge);
        defer b.release(src) catch {};
        const dst = try b.create(5 * 34);
        defer b.release(dst) catch {};
        try b.begin();
        try b.packQ8(&.{.{ .dst = dst, .src = src, .count = 160 }});
        try b.commit();
        var want: [5 * 34]u8 = undefined;
        try inference.quant_encode.q8_0Row(&edge, &want);
        try std.testing.expectEqualSlices(u8, &want, dst.host[0 .. 5 * 34]);
        var back: [160]f32 = undefined;
        try inference.quant.row(8, &want, &back);
        for (back[0..32]) |x| try std.testing.expectEqual(@as(f32, 0), x);
        try std.testing.expect(std.mem.readInt(u16, want[34..36], .little) < 0x0400); // subnormal scale
        try std.testing.expectEqual(@as(f32, 0), back[70]);
        for (want[3 * 34 + 2 .. 4 * 34]) |code| try std.testing.expectEqual(@as(u8, 0), code); // infinite scale: zero codes
    }
    var worst_cost: check_stats.Worst = .{};
    for (geometries) |g| {
        const kvw = g.kvh * g.hd;
        const n = g.visible * kvw;
        const k32 = try b.create(n * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(n * 4);
        defer b.release(v32) catch {};
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        const bytes = n / 32 * 34;
        const k8 = try b.create(bytes);
        defer b.release(k8) catch {};
        const v8 = try b.create(bytes);
        defer b.release(v8) catch {};
        const kh = try b.create(n * 2);
        defer b.release(kh) catch {};
        const vh = try b.create(n * 2);
        defer b.release(vh) catch {};
        try b.begin();
        try b.packQ8(&.{ .{ .dst = k8, .src = k32, .count = n }, .{ .dst = v8, .src = v32, .count = n } });
        try b.unpackQ8(&.{ .{ .dst = kh, .src = k8, .count = n }, .{ .dst = vh, .src = v8, .count = n } });
        try b.commit();
        const want = try alloc.alloc(u8, bytes);
        defer alloc.free(want);
        const dequantized = try alloc.alloc(f32, n);
        defer alloc.free(dequantized);
        // The dequantized rows replace the originals in k32/v32 for the F32
        // kernel; the originals are kept for the cost.
        const originals = try alloc.alloc(f32, 2 * n);
        defer alloc.free(originals);
        @memcpy(originals[0..n], k32.floats());
        @memcpy(originals[n..], v32.floats());
        for ([_]struct { q: Buffer, h: Buffer, f: Buffer }{ .{ .q = k8, .h = kh, .f = k32 }, .{ .q = v8, .h = vh, .f = v32 } }) |pair| {
            try inference.quant_encode.q8_0Row(pair.f.floats(), want);
            if (!std.mem.eql(u8, want, pair.q.host[0..bytes])) {
                const at = std.mem.indexOfDiff(u8, want, pair.q.host[0..bytes]).?;
                std.debug.print("packQ8: byte {d} (block {d}) got {d} want {d}\n", .{ at, at / 34, pair.q.host[at], want[at] });
                return error.MetalMismatch;
            }
            try inference.quant.row(8, want, dequantized);
            const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0..n];
            for (halves, dequantized) |got, d| {
                const h: f16 = @floatCast(d);
                if (got != @as(u16, @bitCast(h))) return error.MetalMismatch;
            }
            @memcpy(pair.f.floats(), dequantized);
        }
        const qw = g.qh * g.hd;
        const padded = Backend.attentionChunkRows(g.rows);
        const queries = try b.create(padded * qw * 4);
        defer b.release(queries) catch {};
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const partials = try b.create(Backend.attentionVerifyPartials(g.rows, g.qh, g.hd) * 4);
        defer b.release(partials) catch {};
        const out8 = try b.create(padded * qw * 4);
        defer b.release(out8) catch {};
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(g.hd)));
        try b.begin();
        if (g.rows == 1) {
            const shape: Backend.AttentionShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .visible = g.visible, .scale = scale };
            var q8 = shape;
            q8.precision = .q8_0;
            try b.attentionDecode(k8, v8, queries, partials, out8, q8);
        } else {
            const shape: Backend.AttentionChunkShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = g.visible - g.rows, .count = g.rows, .q_stride = qw, .out_stride = qw, .scale = scale };
            var q8 = shape;
            q8.precision = .q8_0;
            try b.attentionVerify(k8, v8, queries, partials, out8, q8);
        }
        try b.commit();
        // Its own error: every row against the CPU over the dequantized rows.
        const scratch = try alloc.alloc(f64, g.visible);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        const bound: f32 = if (g.visible <= 1021) 2e-5 else 1e-4;
        var own: check_stats.Worst = .{};
        for (0..g.rows) |r| {
            const seen = g.visible - (g.rows - 1 - r);
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = g.visible, .visible_tokens = seen, .scale = scale, .queries = queries.floats()[r * qw ..][0..qw], .keys = k32.floats(), .values = v32.floats() }, expected, scratch);
            for (expected, out8.floats()[r * qw ..][0..qw]) |e, a| {
                own.observe(@abs(a - e));
                try expectClose("q8_0 split pass vs CPU over the dequantized rows", a, e, bound);
            }
        }
        // The cost: the CPU F64 reference over the original floats, last row.
        const last = g.rows - 1;
        try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = g.visible, .visible_tokens = g.visible, .scale = scale, .queries = queries.floats()[last * qw ..][0..qw], .keys = originals[0..n], .values = originals[n..] }, expected, scratch);
        var worst: check_stats.Worst = .{};
        for (expected, out8.floats()[last * qw ..][0..qw]) |e, a| {
            worst.observe(@abs(a - e));
            try expectClose("q8_0 decode attention vs the original floats", a, e, 2e-3);
        }
        worst_cost.merge(worst);
        std.debug.print("Q8_0 KV split pass, {d}×{d} heads of {d}, {d} visible, {d} row(s): vs CPU F64 over the dequantized rows {e:.3} (bound {e:.0}), over the original floats {e:.3}\n", .{ g.qh, g.kvh, g.hd, g.visible, g.rows, own.shown(), bound, worst.shown() });
    }
    std.debug.print("Q8_0 pack bit-identical to q8_0Row, unpack to the CPU decoder rounded to half; worst cost {e:.3} (bound 2e-3)\n", .{worst_cost.shown()});
    // Contract: block multiples, widths of whole blocks, alignment, overlap,
    // and the chunk bodies' refusal.
    const small = try b.create(256);
    defer b.release(small) catch {};
    const other = try b.create(256);
    defer b.release(other) catch {};
    try b.begin();
    try std.testing.expectError(error.InvalidShape, b.packQ8(&.{.{ .dst = small, .src = other, .count = 48 }}));
    try std.testing.expectError(error.InvalidShape, b.packQ8(&.{.{ .dst = small, .src = small, .count = 32 }}));
    try std.testing.expectError(error.InvalidShape, b.unpackQ8(&.{.{ .dst = other, .src = small.slice(1, 128), .count = 32 }}));
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 40, .value_width = 40, .visible = 1, .scale = 1.0, .precision = .q8_0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionChunk(small, small, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .position = 0, .count = 1, .q_stride = 32, .out_stride = 32, .scale = 1.0, .precision = .q8_0 }));
    try std.testing.expectError(error.InvalidShape, b.attention(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .visible = 1, .scale = 1.0, .precision = .q8_0 }));
    try b.commit();
}

/// The `fp8_e4m3` cache (plain unscaled OCP `float8_e4m3fn`, 1 byte/element):
/// `packFp8` bit-identical to `quant_encode.fp8E4m3Row` (all 256 codes,
/// midpoints, subnormals, saturation, and NaN), lossless `unpackFp8` -> F16,
/// and `attentionDecode` / `attentionVerify` parity against the F64 CPU
/// reference over dequantized rows with NaN-poisoned (`0x7F`) out-of-range
/// rows.
pub fn checkFp8Cache(alloc: std.mem.Allocator, b: *Backend) !void {
    // 1. Edge cases: every code, midpoints, saturation, infinities, NaNs.
    {
        var edge: [1024]f32 = @splat(0);
        var idx: usize = 0;
        for (0..256) |i| {
            edge[idx] = inference.quant.fp8E4m3Decode(@intCast(i));
            idx += 1;
        }
        for (0..0x7e) |i| {
            const b0: u8 = @intCast(i);
            const b1: u8 = @intCast(i + 1);
            const mid = (inference.quant.fp8E4m3Decode(b0) + inference.quant.fp8E4m3Decode(b1)) * 0.5;
            const mb: u32 = @bitCast(mid);
            edge[idx] = mid;
            edge[idx + 1] = @bitCast(mb - 1);
            edge[idx + 2] = @bitCast(mb + 1);
            edge[idx + 3] = -mid;
            idx += 4;
        }
        edge[idx] = 500.0;
        edge[idx + 1] = -1e9;
        edge[idx + 2] = std.math.inf(f32);
        edge[idx + 3] = -std.math.inf(f32);
        edge[idx + 4] = std.math.nan(f32);
        edge[idx + 5] = -std.math.nan(f32);
        edge[idx + 6] = 0x1p-10;
        edge[idx + 7] = @bitCast(@as(u32, @bitCast(@as(f32, 0x1p-10))) + 1);

        const src = try b.create(edge.len * 4);
        defer b.release(src) catch {};
        @memcpy(src.floats(), &edge);
        const dst = try b.create(edge.len);
        defer b.release(dst) catch {};
        const half_dst = try b.create(edge.len * 2);
        defer b.release(half_dst) catch {};
        try b.begin();
        try b.packFp8(&.{.{ .dst = dst, .src = src, .count = edge.len }});
        try b.unpackFp8(&.{.{ .dst = half_dst, .src = dst, .count = edge.len }});
        try b.commit();

        var want: [edge.len]u8 = undefined;
        try inference.quant_encode.fp8E4m3Row(&edge, &want);
        for (want, dst.host[0..edge.len], 0..) |w, g, i| {
            if (w != g) {
                std.debug.print("fp8 pack edge mismatch at {d}: input {d} got 0x{x:0>2} want 0x{x:0>2}\n", .{ i, edge[i], g, w });
                return error.MetalMismatch;
            }
        }
        const unpacked = @as([*]const f16, @ptrCast(@alignCast(half_dst.host)))[0..edge.len];
        for (want, unpacked, 0..) |code, h, i| {
            const dec = inference.quant.fp8E4m3Decode(code);
            if (std.math.isNan(dec)) {
                if (!std.math.isNan(@as(f32, h))) return error.MetalMismatch;
            } else {
                const want_h: f16 = @floatCast(dec);
                if (@as(u16, @bitCast(want_h)) != @as(u16, @bitCast(h))) {
                    std.debug.print("fp8 unpack edge mismatch at {d}: code 0x{x:0>2} got {d} want {d}\n", .{ i, code, @as(f32, h), @as(f32, want_h) });
                    return error.MetalMismatch;
                }
            }
        }
    }

    // 2. Attention parity with NaN-poisoned out-of-range rows across geometries.
    var prng = std.Random.DefaultPrng.init(0xf8e4);
    const random = prng.random();
    const Geometries = [_]struct { qh: usize, kvh: usize, hd: usize, visible: usize, rows: usize }{
        .{ .qh = 16, .kvh = 2, .hd = 256, .visible = 700, .rows = 1 }, // Qwen4 decode
        .{ .qh = 16, .kvh = 2, .hd = 256, .visible = 700, .rows = 5 }, // Qwen4 verify
        .{ .qh = 16, .kvh = 1, .hd = 512, .visible = 400, .rows = 1 }, // Gemma 4 global
        .{ .qh = 12, .kvh = 4, .hd = 128, .visible = 1025, .rows = 4 }, // Inkling 2 (g3)
        .{ .qh = 4, .kvh = 1, .hd = 64, .visible = 300, .rows = 3 }, // general kernel
    };
    const poison_rows: usize = 32;
    for (Geometries) |g| {
        const kvw = g.kvh * g.hd;
        const qw = g.qh * g.hd;
        const total = g.visible + poison_rows;
        const n = g.visible * kvw;
        const total_elems = total * kvw;
        const k32 = try b.create(total_elems * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(total_elems * 4);
        defer b.release(v32) catch {};
        for (k32.floats()[0..n]) |*x| x.* = random.floatNorm(f32) * 1.5;
        for (v32.floats()[0..n]) |*x| x.* = random.floatNorm(f32) * 1.5;
        @memset(k32.floats()[n..], std.math.nan(f32));
        @memset(v32.floats()[n..], std.math.nan(f32));
        const k8 = try b.create(total_elems);
        defer b.release(k8) catch {};
        const v8 = try b.create(total_elems);
        defer b.release(v8) catch {};
        try b.begin();
        try b.packFp8(&.{ .{ .dst = k8, .src = k32, .count = total_elems }, .{ .dst = v8, .src = v32, .count = total_elems } });
        try b.commit();
        // Verify out-of-range rows are poisoned with NaN (0x7F).
        for (k8.host[n..total_elems]) |byte| try std.testing.expectEqual(@as(u8, 0x7f), byte & 0x7f);
        // Decode valid rows on CPU for the F64 oracle.
        const ref_k = try alloc.alloc(f32, n);
        defer alloc.free(ref_k);
        const ref_v = try alloc.alloc(f32, n);
        defer alloc.free(ref_v);
        try inference.quant.fp8E4m3Row(k8.host[0..n], ref_k);
        try inference.quant.fp8E4m3Row(v8.host[0..n], ref_v);

        const padded = Backend.attentionChunkRows(g.rows);
        const queries = try b.create(padded * qw * 4);
        defer b.release(queries) catch {};
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
        const partials = try b.create(Backend.attentionVerifyPartials(g.rows, g.qh, g.hd) * 4);
        defer b.release(partials) catch {};
        const out8 = try b.create(padded * qw * 4);
        defer b.release(out8) catch {};
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(g.hd)));
        try b.begin();
        if (g.rows == 1) {
            try b.attentionDecode(k8, v8, queries, partials, out8, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .visible = g.visible, .scale = scale, .precision = .fp8_e4m3 });
        } else {
            try b.attentionVerify(k8, v8, queries, partials, out8, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = g.visible - g.rows, .count = g.rows, .q_stride = qw, .out_stride = qw, .scale = scale, .precision = .fp8_e4m3 });
        }
        try b.commit();

        const scratch = try alloc.alloc(f64, g.visible);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        const bound: f32 = 2e-5;
        var own: check_stats.Worst = .{};
        for (0..g.rows) |r| {
            const seen = g.visible - (g.rows - 1 - r);
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = g.visible, .visible_tokens = seen, .scale = scale, .queries = queries.floats()[r * qw ..][0..qw], .keys = ref_k, .values = ref_v }, expected, scratch);
            for (expected, out8.floats()[r * qw ..][0..qw]) |e, a| {
                own.observe(@abs(a - e));
                try expectClose("fp8_e4m3 split pass vs CPU over dequantized rows", a, e, bound);
            }
        }
        std.debug.print("FP8 E4M3FN KV split pass, {d}×{d} heads of {d}, {d} visible (+{d} NaN poison), {d} row(s): vs CPU F64 {e:.3} (bound {e:.0})\n", .{ g.qh, g.kvh, g.hd, g.visible, poison_rows, g.rows, own.shown(), bound });
    }
    // 3. Contract refusals (overlap, chunk bodies, three-pass attention).
    const small = try b.create(256);
    defer b.release(small) catch {};
    const other = try b.create(256);
    defer b.release(other) catch {};
    try b.begin();
    try std.testing.expectError(error.InvalidShape, b.packFp8(&.{.{ .dst = small, .src = small, .count = 16 }}));
    try std.testing.expectError(error.InvalidShape, b.attentionChunk(small, small, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .position = 0, .count = 1, .q_stride = 32, .out_stride = 32, .scale = 1.0, .precision = .fp8_e4m3 }));
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .position = 0, .count = 1, .q_stride = 32, .out_stride = 32, .scale = 1.0, .precision = .fp8_e4m3 }));
    try std.testing.expectError(error.InvalidShape, b.attention(small, small, other, other, other, .{ .query_heads = 1, .kv_heads = 1, .key_width = 32, .value_width = 32, .visible = 1, .scale = 1.0, .precision = .fp8_e4m3 }));
    try b.commit();
}

/// The attention geometry Gemma 4 adds — the sliding window on prefill
/// chunks (`window`), 16 query heads of 512 channels over one KV head (the
/// 12B) or two (the 26B-A4B): the wide decode instantiation and the chunk
/// kernel's value-column splits — against the F64 CPU reference per query
/// row, both cache precisions (F16 over the rounded operands, as in
/// `checkHalfCache`).
/// Scores are unscaled as in the model. For the window, the reference sees
/// only the cache rows `[pos + 1 − window, pos]` of each row.
pub fn checkWindowedAndWideAttention(alloc: std.mem.Allocator, b: *Backend, reuse: bool) !void {
    const saved_max_rows = b.attention_reuse_max_rows;
    defer b.attention_reuse_max_rows = saved_max_rows;
    b.attention_reuse_max_rows = 0; // the row-split branch must not route to the reuse body
    var prng = std.Random.DefaultPrng.init(0x6e44a);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const global: Geometry = .{ .qh = 16, .kvh = 1, .hd = 512 };
    const global_two: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const projector: Geometry = .{ .qh = 16, .kvh = 16, .hd = 72 };
    const Case = struct { g: Geometry, position: usize, count: usize, window: usize, half: bool, span: Backend.Span = .{}, sample: usize = 1 };
    // Chunk cases: a window entirely before the chunk, a window opening
    // inside the chunk, a tiny window with fully hidden key tiles (the −∞
    // guard), and the wide geometries without a window (two value splits).
    // Then Gemma's image span (row-split body only): inside a long chunk
    // with poisoned rows after it, longer than a tiny window (keys above a
    // span row are not windowed), in F16, and a whole projector patch set
    // as one span (72-wide heads, no window).
    const cases = [_]Case{
        .{ .g = sliding, .position = 900, .count = 300, .window = 1024, .half = false, .span = .{ .begin = 40, .end = 260 } },
        .{ .g = sliding, .position = 0, .count = 40, .window = 8, .half = false, .span = .{ .begin = 4, .end = 36 } },
        .{ .g = sliding, .position = 33, .count = 70, .window = 8, .half = true, .span = .{ .begin = 10, .end = 64 } },
        .{ .g = projector, .position = 0, .count = 200, .window = 0, .half = false, .span = .{ .begin = 0, .end = 200 } },
        // The largest SigLIP patch set Gemma 4 feeds it, every 97th row compared.
        .{ .g = projector, .position = 0, .count = 9900, .window = 0, .half = false, .span = .{ .begin = 0, .end = 9900 }, .sample = 97 },
        .{ .g = sliding, .position = 1023, .count = 256, .window = 1024, .half = false },
        .{ .g = sliding, .position = 900, .count = 300, .window = 1024, .half = false },
        .{ .g = sliding, .position = 0, .count = 40, .window = 8, .half = false },
        .{ .g = sliding, .position = 33, .count = 70, .window = 8, .half = true },
        .{ .g = sliding, .position = 1023, .count = 64, .window = 1024, .half = true },
        .{ .g = global, .position = 5, .count = 37, .window = 0, .half = false },
        .{ .g = global, .position = 300, .count = 40, .window = 0, .half = true },
        .{ .g = global_two, .position = 7, .count = 41, .window = 0, .half = false },
        .{ .g = global_two, .position = 300, .count = 40, .window = 0, .half = true },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    var span_rows: usize = 0;
    for (cases) |case| {
        if (reuse and case.span.end != 0) continue;
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create(total * kvw * 4);
        const v32 = try b.create(total * kvw * 4);
        const q32 = try b.create(rows * qw * 4);
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        // Rows after the span: keys that would dominate and values far off,
        // so a span row that saw one would miss by far more than the bound.
        if (case.span.end != 0 and !case.half) for (case.position + case.span.end..total) |r| {
            for (k32.floats()[r * kvw ..][0..kvw]) |*k| k.* *= 4;
            for (v32.floats()[r * kvw ..][0..kvw]) |*v| v.* = 20;
        };
        const out = try b.create(rows * qw * 4);
        for (out.floats()) |*o| o.* = std.math.nan(f32);
        var keys = k32;
        var values = v32;
        var queries = q32;
        if (case.half) {
            keys = try b.create(total * kvw * 2);
            values = try b.create(total * kvw * 2);
            queries = try b.create(rows * qw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = total * kvw }, .{ .dst = values, .src = v32, .count = total * kvw } });
            try b.packHalf(&.{.{ .dst = queries, .src = q32, .count = rows * qw }});
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 }, .{ .h = queries, .f = q32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        try b.begin();
        if (reuse) {
            try b.attentionChunkReuse(keys, values, queries, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window });
        } else {
            try b.attentionChunk(keys, values, queries, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window, .span = case.span });
        }
        try b.commit();
        span_rows += case.span.end - case.span.begin;
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        var t: usize = 0;
        while (t < case.count) : (t += case.sample) {
            const pos = case.position + t;
            const lo = if (case.window != 0 and pos + 1 > case.window) pos + 1 - case.window else 0;
            const in_span = t >= case.span.begin and t < case.span.end;
            const visible = (if (in_span) case.position + case.span.end else pos + 1) - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q32.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw ..][0 .. visible * kvw], .values = v32.floats()[lo * kvw ..][0 .. visible * kvw] }, expected, scratch);
            for (expected, out.floats()[t * qw ..][0..qw]) |e, a| {
                const d = @abs(a - e);
                if (case.half) worst_f16.observe(d) else worst_f32.observe(d);
                // Relative past 1: rows after a span average the poisoned values.
                expectClose(if (case.half) "windowed/wide half chunk attention" else "windowed/wide chunk attention", a, e, if (case.half) 2e-3 else 1e-5 * @max(1, @abs(e))) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, window {d}, span {d}..{d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window, case.span.begin, case.span.end, t });
                    return err;
                };
            }
        }
    }
    std.debug.print("Windowed and wide chunk attention ({s} body) vs CPU F64 per row: F32 max abs {e:.3} (bound 1e-5, relative past 1), F16 over the rounded operands {e:.3} (bound 2e-3); {d} rows in bidirectional spans\n", .{ if (reuse) "register-reuse" else "row-split", worst_f32.shown(), worst_f16.shown(), span_rows });
    if (!reuse) {
        // Contract: a span past the chunk, inverted, or on the reuse body is refused.
        const any = try b.create(1 << 20);
        const shape: Backend.AttentionChunkShape = .{ .query_heads = 16, .kv_heads = 8, .key_width = 256, .value_width = 256, .position = 0, .count = 8, .q_stride = 4096, .out_stride = 4096, .scale = 1.0, .span = .{ .begin = 0, .end = 9 } };
        try std.testing.expectError(error.InvalidShape, b.attentionChunk(any, any, any, any, shape));
        var inverted = shape;
        inverted.span = .{ .begin = 5, .end = 4 };
        try std.testing.expectError(error.InvalidShape, b.attentionChunk(any, any, any, any, inverted));
        var fitting = shape;
        fitting.span = .{ .begin = 0, .end = 8 };
        try std.testing.expectError(error.InvalidShape, b.attentionChunkReuse(any, any, any, any, fitting));
        try b.release(any);
    }
    // Decode: 16 heads of 512 over one KV head (one head per SIMD group,
    // one row lane) and over two, the sliding geometry (groups of 2),
    // Muse Glimmer's 32 heads of 128 over two, and a width only the
    // general kernel takes (12 heads of 96 over 4), F32 and F16 (over the
    // rounded rows), at 257 (two splits) and 1,021 visible.
    const muse: Geometry = .{ .qh = 32, .kvh = 2, .hd = 128 };
    const general: Geometry = .{ .qh = 12, .kvh = 4, .hd = 96 };
    const partials = try b.create(Backend.attentionDecodePartials(32, 512) * 4);
    var worst_decode: check_stats.Worst = .{};
    for ([_]Geometry{ global, global_two, sliding, muse, general }) |g| for ([_]usize{ 257, 1021 }) |visible| {
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const keys = try b.create(visible * kvw * 4);
        const values = try b.create(visible * kvw * 4);
        const queries = try b.create(qw * 4);
        for (keys.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (values.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (queries.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        const out = try b.create(qw * 4);
        const scratch = try alloc.alloc(f64, visible);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        for ([_]bool{ false, true }) |half| {
            var k = keys;
            var v = values;
            if (half) {
                k = try b.create(visible * kvw * 2);
                v = try b.create(visible * kvw * 2);
                try b.begin();
                try b.packHalf(&.{ .{ .dst = k, .src = keys, .count = visible * kvw }, .{ .dst = v, .src = values, .count = visible * kvw } });
                try b.commit();
                for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = k, .f = keys }, .{ .h = v, .f = values } }) |pair| {
                    const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                    for (halves, pair.f.floats()) |hv, *f| f.* = @as(f16, @bitCast(hv));
                }
            }
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = queries.floats(), .keys = keys.floats(), .values = values.floats() }, expected, scratch);
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            try b.begin();
            try b.attentionDecode(k, v, queries, partials, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .visible = visible, .scale = 1.0, .precision = if (half) .f16 else .f32 });
            try b.commit();
            for (expected, out.floats()) |e, a| {
                worst_decode.observe(@abs(a - e));
                expectClose("wide decode attention", a, e, 5e-5) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, visible {d}, half {}\n", .{ g.qh, g.kvh, g.hd, visible, half });
                    return err;
                };
            }
        }
    };
    std.debug.print("Wide and grouped decode attention vs CPU F64, 257 and 1,021 visible, both precisions: max abs {e:.3} (bound 5e-5)\n", .{worst_decode.shown()});
    // Contract: widths above 512 are refused in both kernels.
    const small = try b.create(64);
    try std.testing.expectError(error.InvalidShape, b.attentionDecode(small, small, small, partials, small, .{ .query_heads = 16, .kv_heads = 1, .key_width = 520, .value_width = 520, .visible = 1, .scale = 1.0 }));
    try std.testing.expectError(error.InvalidShape, b.attentionChunk(small, small, small, small, .{ .query_heads = 16, .kv_heads = 1, .key_width = 512, .value_width = 520, .position = 0, .count = 1, .q_stride = 8192, .out_stride = 8192, .scale = 1.0 }));
}

/// The materialized chunk body against the CPU F64 reference on Gemma 4's
/// global geometries (16 / 2 / 512, 8 / 2 / 512), its sliding ones with a
/// window (16 / 8 / 256 at 1,024, 8 / 2 / 256 at 512, and odd windows), and
/// a 256-wide one, F32 and F16 caches (F32 queries), with 64 poisoned cache rows after the
/// chunk; each case runs with a scratch of one tile and with one that
/// takes the whole chunk, and the two outputs must be identical. Then the
/// contract's refusals.
pub fn checkChunkAttentionMaterialized(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x64b0);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const big: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const e4b: Geometry = .{ .qh = 8, .kvh = 2, .hd = 512 };
    const narrow: Geometry = .{ .qh = 24, .kvh = 4, .hd = 256 };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const e4b_sliding: Geometry = .{ .qh = 8, .kvh = 2, .hd = 256 };
    const Case = struct { g: Geometry, position: usize, count: usize, half: bool, sample: usize = 1, window: usize = 0 };
    const cases = [_]Case{
        .{ .g = big, .position = 5, .count = 37, .half = false },
        .{ .g = big, .position = 300, .count = 40, .half = true },
        .{ .g = big, .position = 0, .count = 512, .half = false, .sample = 7 },
        .{ .g = big, .position = 31, .count = 17, .half = true },
        .{ .g = big, .position = 64, .count = 33, .half = false },
        .{ .g = big, .position = 1000, .count = 100, .half = true, .sample = 3 },
        .{ .g = e4b, .position = 7, .count = 256, .half = true, .sample = 5 },
        .{ .g = e4b, .position = 2049, .count = 100, .half = false, .sample = 3 },
        .{ .g = narrow, .position = 129, .count = 64, .half = true },
        .{ .g = big, .position = 32256, .count = 512, .half = true, .sample = 61 },
        .{ .g = sliding, .position = 0, .count = 512, .half = true, .sample = 7, .window = 1024 },
        .{ .g = sliding, .position = 700, .count = 512, .half = true, .sample = 5, .window = 1024 },
        .{ .g = sliding, .position = 1500, .count = 512, .half = false, .sample = 9, .window = 1024 },
        .{ .g = sliding, .position = 32256, .count = 512, .half = true, .sample = 31, .window = 1024 },
        .{ .g = e4b_sliding, .position = 1000, .count = 256, .half = true, .sample = 3, .window = 512 },
        .{ .g = e4b_sliding, .position = 37, .count = 90, .half = false, .window = 100 },
        .{ .g = sliding, .position = 64, .count = 200, .half = true, .window = 33 },
        .{ .g = sliding, .position = 0, .count = 40, .half = false, .window = 8 },
    };
    const poison_rows = 64;
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for (cases) |case| {
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create((total + poison_rows) * kvw * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create((total + poison_rows) * kvw * 4);
        defer b.release(v32) catch {};
        const q = try b.create(rows * qw * 4);
        defer b.release(q) catch {};
        for (k32.floats()[0 .. total * kvw]) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()[0 .. total * kvw]) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q.floats()) |*x| x.* = random.floatNorm(f32) * 0.3;
        const poison: f32 = if (case.half) 6e4 else 1e30;
        @memset(k32.floats()[total * kvw ..], poison);
        @memset(v32.floats()[total * kvw ..], poison);
        var keys = k32;
        var values = v32;
        if (case.half) {
            keys = try b.create((total + poison_rows) * kvw * 2);
            values = try b.create((total + poison_rows) * kvw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = (total + poison_rows) * kvw }, .{ .dst = values, .src = v32, .count = (total + poison_rows) * kvw } });
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        defer if (case.half) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        const shape: Backend.AttentionChunkShape = .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window };
        // One tile per group, then every tile in one.
        var outs: [2]Buffer = undefined;
        for (&outs, [_]usize{ 1, @divCeil(rows, 32) }) |*out, tiles| {
            out.* = try b.create(rows * qw * 4);
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            const scratch = try b.create(Backend.attentionChunkStripFloats(g.qh, tiles, Backend.attentionStripKeys(shape, @divCeil(rows, 32))) * 4);
            defer b.release(scratch) catch {};
            try b.begin();
            try b.attentionChunkMaterialized(keys, values, q, out.*, scratch, shape);
            try b.commit();
        }
        defer for (outs) |out| b.release(out) catch {};
        if (!std.mem.eql(f32, outs[0].floats()[0 .. case.count * qw], outs[1].floats()[0 .. case.count * qw])) {
            std.debug.print("materialized chunk: the result depends on the scratch's grouping (geometry {d}/{d}/{d}, position {d}, count {d}, window {d})\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window });
            return error.MetalMismatch;
        }
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        var t: usize = 0;
        while (t < case.count) : (t += case.sample) {
            const end = case.position + t + 1;
            const lo = if (case.window != 0 and end > case.window) end - case.window else 0;
            const visible = end - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw .. end * kvw], .values = v32.floats()[lo * kvw .. end * kvw] }, expected, scratch);
            for (expected, outs[0].floats()[t * qw ..][0..qw]) |e, a| {
                const d = @abs(a - e);
                if (case.half) worst_f16.observe(d) else worst_f32.observe(d);
                const tol: f32 = if (case.half) 2e-3 else 1e-5 * @max(1, @abs(e));
                expectClose("materialized chunk attention", a, e, tol) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, half {}, window {d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.half, case.window, t });
                    return err;
                };
            }
        }
    }
    std.debug.print("Materialized chunk attention vs CPU F64 per row, future rows poisoned: F32 max abs {e:.3} (bound 1e-5, relative past 1), F16 cache (half MMA) {e:.3} (bound 2e-3); one tile per group equals the whole chunk in one, bit for bit\n", .{ worst_f32.shown(), worst_f16.shown() });
    // Contract: a span, a Q8_0 cache, and a scratch smaller than one tile
    // are refused.
    const any = try b.create(1 << 20);
    defer b.release(any) catch {};
    const shape: Backend.AttentionChunkShape = .{ .query_heads = 2, .kv_heads = 1, .key_width = 64, .value_width = 64, .position = 0, .count = 8, .q_stride = 128, .out_stride = 128, .scale = 1.0 };
    var spanned = shape;
    spanned.span = .{ .begin = 0, .end = 8 };
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any, spanned));
    var quantized = shape;
    quantized.precision = .q8_0;
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any, quantized));
    try std.testing.expectError(error.InvalidShape, b.attentionChunkMaterialized(any, any, any, any, any.slice(0, 64), shape));
}

/// Both chunk bodies against the CPU F64 reference on the model geometry,
/// with every cache row after `position + count` poisoned: the poison is
/// outside every compared row's visible prefix, so a kernel that reads a
/// future row cannot match. Covers the partial first and last 32-row tiles
/// (counts that are not multiples of 32, so whole SIMD groups find their
/// rows past the caller's padded count) and both precisions. The poison is
/// 1e30 in F32 and 6e4 (finite in half) in F16.
pub fn checkChunkAttentionReuse(alloc: std.mem.Allocator, b: *Backend) !void {
    const saved_max_rows = b.attention_reuse_max_rows;
    defer b.attention_reuse_max_rows = saved_max_rows;
    b.attention_reuse_max_rows = 0; // the row-split branch must not route to the reuse body
    var prng = std.Random.DefaultPrng.init(0x16a7);
    const random = prng.random();
    const Case = struct { position: usize, count: usize };
    const cases = [_]Case{
        .{ .position = 0, .count = 1 },
        .{ .position = 0, .count = 3 },
        .{ .position = 1, .count = 32 },
        .{ .position = 5, .count = 37 },
        .{ .position = 33, .count = 33 },
        .{ .position = 200, .count = 200 },
        .{ .position = 1792, .count = 256 },
        .{ .position = 16376, .count = 8 },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for ([_]bool{ false, true }) |reuse| {
        for ([_]bool{ false, true }) |half| {
            for (cases) |case| {
                const total = case.position + case.count;
                const capacity = total + 64; // poisoned memory after the visible range
                const rows = Backend.attentionChunkRows(case.count);
                const k32 = try b.create(capacity * 4 * 256 * 4);
                const v32 = try b.create(capacity * 4 * 256 * 4);
                const q32 = try b.create(rows * 6144 * 4);
                for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
                for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
                for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
                const poison: f32 = if (half) 6e4 else 1e30;
                @memset(k32.floats()[total * 1024 ..], poison);
                @memset(v32.floats()[total * 1024 ..], poison);
                var keys = k32;
                var values = v32;
                var queries = q32;
                if (half) {
                    keys = try b.create(capacity * 4 * 256 * 2);
                    values = try b.create(capacity * 4 * 256 * 2);
                    queries = try b.create(rows * 6144 * 2);
                    try b.begin();
                    try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = capacity * 1024 }, .{ .dst = values, .src = v32, .count = capacity * 1024 } });
                    try b.packHalf(&.{.{ .dst = queries, .src = q32, .count = rows * 6144 }});
                    try b.commit();
                    for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 }, .{ .h = queries, .f = q32 } }) |pair| {
                        const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                        for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
                    }
                }
                const out = try b.create(rows * 6144 * 4);
                for (out.floats()) |*o| o.* = std.math.nan(f32);
                try b.begin();
                if (reuse) {
                    try b.attentionChunkReuse(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
                } else {
                    try b.attentionChunk(keys, values, queries, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
                }
                try b.commit();
                const scratch = try alloc.alloc(f64, total);
                defer alloc.free(scratch);
                var expected: [24 * 256]f32 = undefined;
                for (0..case.count) |t| {
                    const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats()[0 .. total * 1024], .values = v32.floats()[0 .. total * 1024] };
                    try inference.cpu.attention.apply(input, &expected, scratch);
                    for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                        const d = @abs(a - e);
                        if (half) worst_f16.observe(d) else worst_f32.observe(d);
                        expectClose(if (half) "poisoned half chunk attention" else "poisoned chunk attention", a, e, if (half) 1e-3 else 1e-5) catch |err| {
                            std.debug.print("  {s} body, half {}, position {d}, count {d}, row {d}\n", .{ if (reuse) "register-reuse" else "row-split", half, case.position, case.count, t });
                            return err;
                        };
                    }
                }
            }
        }
    }
    std.debug.print("Chunk attention over a poisoned future range, both bodies, model geometry, up to 256-row chunks: F32 max abs {e:.3} (bound 1e-5), F16 over the rounded operands {e:.3} (bound 1e-3)\n", .{ worst_f32.shown(), worst_f16.shown() });
}

/// Few-query verify attention against the F64 CPU attention of each row's
/// own causal prefix, on the model geometry, at counts 1–16 and depths up to
/// the 32K cache, with the rows past the batch poisoned: the chunk rows
/// after a row's own are real values, so the per-row limit is what is tested.
pub fn checkAttentionVerify(alloc: std.mem.Allocator, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x21a7);
    const random = prng.random();
    const Case = struct { position: usize, count: usize };
    const cases = [_]Case{
        .{ .position = 0, .count = 1 },
        .{ .position = 0, .count = 8 },
        .{ .position = 3, .count = 4 },
        .{ .position = 255, .count = 2 },
        .{ .position = 509, .count = 5 },
        .{ .position = 4092, .count = 4 },
        .{ .position = 4095, .count = 16 },
        .{ .position = 16380, .count = 8 },
        .{ .position = 32639, .count = 4 },
        .{ .position = 32760, .count = 8 },
    };
    var worst_f32: check_stats.Worst = .{};
    var worst_f16: check_stats.Worst = .{};
    for ([_]bool{ false, true }) |half| {
        for (cases) |case| {
            const total = case.position + case.count;
            const capacity = total + 64; // poisoned memory after the visible range
            const rows = Backend.attentionChunkRows(case.count);
            const k32 = try b.create(capacity * 4 * 256 * 4);
            defer b.release(k32) catch {};
            const v32 = try b.create(capacity * 4 * 256 * 4);
            defer b.release(v32) catch {};
            const q32 = try b.create(rows * 6144 * 4);
            defer b.release(q32) catch {};
            for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.5;
            for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
            for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.5;
            const poison: f32 = if (half) 6e4 else 1e30;
            @memset(k32.floats()[total * 1024 ..], poison);
            @memset(v32.floats()[total * 1024 ..], poison);
            var keys = k32;
            var values = v32;
            if (half) {
                keys = try b.create(capacity * 4 * 256 * 2);
                values = try b.create(capacity * 4 * 256 * 2);
                try b.begin();
                try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = capacity * 1024 }, .{ .dst = values, .src = v32, .count = capacity * 1024 } });
                try b.commit();
                for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                    const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                    for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
                }
            }
            defer if (half) {
                b.release(keys) catch {};
                b.release(values) catch {};
            };
            const partials = try b.create(Backend.attentionVerifyPartials(case.count, 24, 256) * 4);
            defer b.release(partials) catch {};
            const out = try b.create(rows * 6144 * 4);
            defer b.release(out) catch {};
            for (out.floats()) |*o| o.* = std.math.nan(f32);
            try b.begin();
            try b.attentionVerify(keys, values, q32, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = case.position, .count = case.count, .q_stride = 24 * 256, .out_stride = 6144, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 });
            try b.commit();
            const scratch = try alloc.alloc(f64, total);
            defer alloc.free(scratch);
            var expected: [24 * 256]f32 = undefined;
            for (0..case.count) |t| {
                const input: inference.cpu.attention.Input = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .tokens = total, .visible_tokens = case.position + t + 1, .scale = 1.0 / 16.0, .queries = q32.floats()[t * 24 * 256 ..][0 .. 24 * 256], .keys = k32.floats()[0 .. total * 1024], .values = v32.floats()[0 .. total * 1024] };
                try inference.cpu.attention.apply(input, &expected, scratch);
                for (expected, out.floats()[t * 6144 ..][0 .. 24 * 256]) |e, a| {
                    const d = @abs(a - e);
                    if (half) worst_f16.observe(d) else worst_f32.observe(d);
                    expectClose("poisoned verify attention", a, e, 1e-5) catch |err| {
                        std.debug.print("  half {}, position {d}, count {d}, row {d}\n", .{ half, case.position, case.count, t });
                        return err;
                    };
                }
            }
        }
    }
    const any = try b.create(4096);
    defer b.release(any) catch {};
    const shape: Backend.AttentionChunkShape = .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .position = 0, .count = Backend.verify_max_rows + 1, .q_stride = 6144, .out_stride = 6144, .scale = 1.0 / 16.0 };
    try std.testing.expectError(error.InvalidShape, b.attentionVerify(any, any, any, any, any, shape));
    var spanned = shape;
    spanned.count = 4;
    spanned.span = .{ .begin = 0, .end = 2 };
    try std.testing.expectError(error.InvalidShape, b.attentionVerify(any, any, any, any, any, spanned));
    const windowed = try checkAttentionVerifyWindowed(alloc, b);
    std.debug.print("Verify attention over a poisoned future range, model geometry, 1-16 rows to the 32K cache: F32 max abs {e:.3}, F16 cache over the rounded operands {e:.3}; windowed and wide geometries {e:.3} (bound 1e-5, F32 queries)\n", .{ worst_f32.shown(), worst_f16.shown(), windowed.shown() });
}

/// `attentionVerify` on Gemma's and Muse's geometries: sliding windows that
/// open inside the batch or hide most of the cache, and the 512-wide heads
/// through the wide instantiation, each row against the CPU over its own
/// window. Returns the worst absolute difference.
fn checkAttentionVerifyWindowed(alloc: std.mem.Allocator, b: *Backend) !check_stats.Worst {
    var prng = std.Random.DefaultPrng.init(0x21a8);
    const random = prng.random();
    const Geometry = struct { qh: usize, kvh: usize, hd: usize };
    const sliding: Geometry = .{ .qh = 16, .kvh = 8, .hd = 256 };
    const global: Geometry = .{ .qh = 16, .kvh = 1, .hd = 512 };
    const global_two: Geometry = .{ .qh = 16, .kvh = 2, .hd = 512 };
    const Case = struct { g: Geometry, position: usize, count: usize, window: usize, half: bool };
    const cases = [_]Case{
        .{ .g = sliding, .position = 1022, .count = 4, .window = 1024, .half = false },
        .{ .g = sliding, .position = 5000, .count = 16, .window = 1024, .half = true },
        .{ .g = sliding, .position = 0, .count = 8, .window = 3, .half = false },
        .{ .g = sliding, .position = 700, .count = 5, .window = 8, .half = true },
        .{ .g = global, .position = 300, .count = 8, .window = 0, .half = false },
        .{ .g = global, .position = 4000, .count = 4, .window = 0, .half = true },
        .{ .g = global_two, .position = 7, .count = 5, .window = 0, .half = false },
    };
    var worst: check_stats.Worst = .{};
    for (cases) |case| {
        const g = case.g;
        const qw = g.qh * g.hd;
        const kvw = g.kvh * g.hd;
        const total = case.position + case.count;
        const rows = Backend.attentionChunkRows(case.count);
        const k32 = try b.create(total * kvw * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(total * kvw * 4);
        defer b.release(v32) catch {};
        const q32 = try b.create(rows * qw * 4);
        defer b.release(q32) catch {};
        for (k32.floats()) |*k| k.* = random.floatNorm(f32) * 0.3;
        for (v32.floats()) |*v| v.* = random.floatNorm(f32) * 0.5;
        for (q32.floats()) |*q| q.* = random.floatNorm(f32) * 0.3;
        var keys = k32;
        var values = v32;
        if (case.half) {
            keys = try b.create(total * kvw * 2);
            values = try b.create(total * kvw * 2);
            try b.begin();
            try b.packHalf(&.{ .{ .dst = keys, .src = k32, .count = total * kvw }, .{ .dst = values, .src = v32, .count = total * kvw } });
            try b.commit();
            for ([_]struct { h: Buffer, f: Buffer }{ .{ .h = keys, .f = k32 }, .{ .h = values, .f = v32 } }) |pair| {
                const halves = @as([*]const u16, @ptrCast(@alignCast(pair.h.host)))[0 .. pair.h.len / 2];
                for (halves, pair.f.floats()) |h, *f| f.* = @as(f16, @bitCast(h));
            }
        }
        defer if (case.half) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        const partials = try b.create(Backend.attentionVerifyPartials(case.count, g.qh, g.hd) * 4);
        defer b.release(partials) catch {};
        const out = try b.create(rows * qw * 4);
        defer b.release(out) catch {};
        for (out.floats()) |*o| o.* = std.math.nan(f32);
        try b.begin();
        try b.attentionVerify(keys, values, q32, partials, out, .{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .position = case.position, .count = case.count, .q_stride = qw, .out_stride = qw, .scale = 1.0, .precision = if (case.half) .f16 else .f32, .window = case.window });
        try b.commit();
        const scratch = try alloc.alloc(f64, total);
        defer alloc.free(scratch);
        const expected = try alloc.alloc(f32, qw);
        defer alloc.free(expected);
        for (0..case.count) |t| {
            const pos = case.position + t;
            const lo = if (case.window != 0 and pos + 1 > case.window) pos + 1 - case.window else 0;
            const visible = pos + 1 - lo;
            try inference.cpu.attention.apply(.{ .query_heads = g.qh, .kv_heads = g.kvh, .key_width = g.hd, .value_width = g.hd, .tokens = visible, .visible_tokens = visible, .scale = 1.0, .queries = q32.floats()[t * qw ..][0..qw], .keys = k32.floats()[lo * kvw ..][0 .. visible * kvw], .values = v32.floats()[lo * kvw ..][0 .. visible * kvw] }, expected, scratch);
            for (expected, out.floats()[t * qw ..][0..qw]) |e, a| {
                worst.observe(@abs(a - e));
                expectClose("windowed/wide verify attention", a, e, 1e-5 * @max(1, @abs(e))) catch |err| {
                    std.debug.print("  geometry {d}/{d}/{d}, position {d}, count {d}, window {d}, row {d}\n", .{ g.qh, g.kvh, g.hd, case.position, case.count, case.window, t });
                    return err;
                };
            }
        }
    }
    return worst;
}

/// Bidirectional attention over one window's row slice of shared q/k/v
/// buffers whose other rows are NaN, against F64 attention over the window
/// alone, on both kernels an image encoder uses: `attentionFull` (Qwen3-VL)
/// and `attentionChunk` with the window as its span (Muse Glimmer's
/// windows). Output rows outside the window keep their sentinel, except the
/// chunk kernel's padding rows up to the next multiple of 8.
pub fn checkWindowAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const heads: usize = 2;
    const width: usize = 96;
    const stride = heads * width;
    const total: usize = 70;
    const begin: usize = 23;
    const count: usize = 33;
    var prng = std.Random.DefaultPrng.init(0x3a11);
    const random = prng.random();
    var host: [3][]f32 = undefined;
    for (&host) |*h| {
        h.* = try alloc.alloc(f32, total * stride);
        for (h.*, 0..) |*x, i| x.* = if (i / stride >= begin and i / stride < begin + count) random.floatNorm(f32) else std.math.nan(f32);
    }
    defer for (host) |h| alloc.free(h);
    const q = try upload(b, host[0]);
    const k = try upload(b, host[1]);
    const v = try upload(b, host[2]);
    const out = try b.create(total * stride * 4);
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, width)));
    const offset = begin * stride * 4;
    const len = count * stride * 4;
    const padded_len = Backend.attentionChunkRows(count) * stride * 4;
    var scores: [count]f64 = undefined;
    for ([_]bool{ false, true }) |chunk| {
        @memset(out.floats(), -7);
        try b.begin();
        if (chunk)
            try b.attentionChunk(k.slice(offset, len), v.slice(offset, len), q.slice(offset, padded_len), out.slice(offset, padded_len), .{ .query_heads = heads, .kv_heads = heads, .key_width = width, .value_width = width, .position = 0, .count = count, .q_stride = stride, .out_stride = stride, .scale = scale, .span = .{ .begin = 0, .end = count } })
        else
            try b.attentionFull(q.slice(offset, len), k.slice(offset, len), v.slice(offset, len), out.slice(offset, len), .{ .heads = heads, .width = width, .rows = count, .q_stride = stride, .kv_stride = stride, .out_stride = stride, .scale = scale });
        try b.commit();
        const padding_end = begin + if (chunk) Backend.attentionChunkRows(count) else count;
        var worst: check_stats.Worst = .{};
        for (0..total) |row| for (0..heads) |h| {
            const got = out.floats()[row * stride + h * width ..][0..width];
            if (row < begin or row >= padding_end) {
                for (got) |x| if (x != -7) return error.MetalMismatch;
                continue;
            }
            if (row >= begin + count) continue;
            var max: f64 = -std.math.inf(f64);
            for (0..count) |j| {
                var dot: f64 = 0;
                for (0..width) |d| dot += @as(f64, host[0][row * stride + h * width + d]) * host[1][(begin + j) * stride + h * width + d];
                scores[j] = dot * scale;
                max = @max(max, scores[j]);
            }
            var sum: f64 = 0;
            for (&scores) |*x| {
                x.* = @exp(x.* - max);
                sum += x.*;
            }
            for (got, 0..) |x, d| {
                var want: f64 = 0;
                for (0..count) |j| want += scores[j] * host[2][(begin + j) * stride + h * width + d];
                worst.observe(@abs(want / sum - x));
            }
        };
        if (!worst.within(1e-5)) {
            std.debug.print("window attention ({s}): worst |difference| {e:.3}\n", .{ if (chunk) "chunk" else "full", worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("window attention ({s}) on a {d}-row slice of 96-wide heads, NaN outside it, vs F64: worst |difference| {e:.3} (bound 1e-5); rows outside untouched\n", .{ if (chunk) "chunk span" else "full", count, worst.shown() });
    }
}

/// Bidirectional attention over three packed sequences (lengths 1, 37, and
/// 90) of 64-wide heads in one fused q|k|v row, full and within windows 0,
/// 3, and 64, against F64 attention over each row's visible keys. Rows past
/// the batch are NaN (a bounds bug reads them); output rows past it keep
/// their sentinel.
pub fn checkSegmentAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const heads: usize = 3;
    const width: usize = 64;
    const row_floats = heads * width;
    const stride = 3 * row_floats;
    const lengths = [_]usize{ 1, 37, 90 };
    const rows: usize = 1 + 37 + 90;
    const total = rows + 5;
    var prng = std.Random.DefaultPrng.init(0x5e65);
    const random = prng.random();
    const host = try alloc.alloc(f32, total * stride);
    defer alloc.free(host);
    for (host, 0..) |*x, i| x.* = if (i / stride < rows) random.floatNorm(f32) else std.math.nan(f32);
    const qkv = try upload(b, host);
    const out = try b.create(total * row_floats * 4);
    const bounds = try b.create(rows * 8);
    const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * rows];
    var begin: usize = 0;
    for (lengths) |len| {
        for (begin..begin + len) |r| {
            pairs[2 * r] = @intCast(begin);
            pairs[2 * r + 1] = @intCast(begin + len);
        }
        begin += len;
    }
    const scale: f32 = 0.125;
    var scores: [rows]f64 = undefined;
    for ([_]?usize{ null, 0, 3, 64 }) |window| {
        @memset(out.floats(), -7);
        try b.begin();
        try b.attentionSegments(qkv, qkv.slice(row_floats * 4, qkv.len - row_floats * 4), qkv.slice(2 * row_floats * 4, qkv.len - 2 * row_floats * 4), out, bounds, .{ .heads = heads, .width = width, .rows = rows, .q_stride = stride, .kv_stride = stride, .out_stride = row_floats, .scale = scale, .window = window });
        try b.commit();
        var worst: check_stats.Worst = .{};
        for (0..total) |i| for (0..heads) |h| {
            const got = out.floats()[i * row_floats + h * width ..][0..width];
            if (i >= rows) {
                for (got) |x| if (x != -7) return error.MetalMismatch;
                continue;
            }
            const lo = if (window) |w| @max(pairs[2 * i], i -| w) else pairs[2 * i];
            const hi = if (window) |w| @min(pairs[2 * i + 1], i + w + 1) else pairs[2 * i + 1];
            var max: f64 = -std.math.inf(f64);
            for (lo..hi) |j| {
                var dot: f64 = 0;
                for (0..width) |d| dot += @as(f64, host[i * stride + h * width + d]) * host[j * stride + row_floats + h * width + d];
                scores[j] = dot * scale;
                max = @max(max, scores[j]);
            }
            var sum: f64 = 0;
            for (scores[lo..hi]) |*x| {
                x.* = @exp(x.* - max);
                sum += x.*;
            }
            for (got, 0..) |x, d| {
                var want: f64 = 0;
                for (lo..hi) |j| want += scores[j] * host[j * stride + 2 * row_floats + h * width + d];
                worst.observe(@abs(want / sum - x));
            }
        };
        if (!worst.within(1e-5)) {
            std.debug.print("segment attention (window {?d}): worst |difference| {e:.3}\n", .{ window, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("segment attention over packed sequences of 1/37/90 rows, window {?d}, NaN past the batch, vs F64: worst |difference| {e:.3} (bound 1e-5)\n", .{ window, worst.shown() });
    }
    if (b.attentionSegments(qkv, qkv, qkv, out, bounds.slice(0, 8), .{ .heads = heads, .width = width, .rows = rows, .q_stride = stride, .kv_stride = stride, .out_stride = row_floats, .scale = scale })) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}

/// Grouped-query segments attention against F64 attention over each row's
/// visible keys: EmbeddingGemma 2's geometries (4 query heads; 2 KV heads of 256
/// within window 512, or 1 KV head of 512 over everything) at scale 1, from
/// one row to 8192, and packed batches. Key rows past the batch and query
/// rows in the padding are NaN, so an out-of-range read shows in the output.
/// The bound is F32 score rounding: unit-variance 512-wide heads at scale 1
/// give scores of standard deviation about 22.
pub fn checkGroupedSegmentAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const Geometry = struct { kv_heads: usize, width: usize, window: ?usize };
    const sliding: Geometry = .{ .kv_heads = 2, .width = 256, .window = 512 };
    const global: Geometry = .{ .kv_heads = 1, .width = 512, .window = null };
    const Case = struct { geometry: Geometry, lengths: []const usize };
    const cases = [_]Case{
        .{ .geometry = sliding, .lengths = &.{1} },
        .{ .geometry = global, .lengths = &.{1} },
        .{ .geometry = sliding, .lengths = &.{ 1, 37, 300, 513, 1100 } },
        .{ .geometry = global, .lengths = &.{ 5, 256, 256, 1, 700 } },
        .{ .geometry = sliding, .lengths = &.{8192} },
        .{ .geometry = global, .lengths = &.{8192} },
    };
    const heads = 4;
    var prng = std.Random.DefaultPrng.init(0x6a5e);
    const random = prng.random();
    for (cases) |case| {
        const g = case.geometry;
        // Each sequence padded to 8 rows by a segment of its own, as the plan packs them.
        var rows: usize = 0;
        for (case.lengths) |len| rows += std.mem.alignForward(usize, len, 8);
        const padded = Backend.attentionChunkRows(rows);
        const q_floats = heads * g.width;
        const kv_floats = g.kv_heads * g.width;
        const q = try alloc.alloc(f32, padded * q_floats);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, (rows + 8) * kv_floats);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, (rows + 8) * kv_floats);
        defer alloc.free(v);
        for (q, 0..) |*x, i| x.* = if (i / q_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
        for (k, v, 0..) |*x, *y, i| {
            x.* = if (i / kv_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
            y.* = if (i / kv_floats < rows) random.floatNorm(f32) else std.math.nan(f32);
        }
        const qb = try upload(b, q);
        const kb = try upload(b, k);
        const vb = try upload(b, v);
        const out = try b.create(padded * q_floats * 4);
        const bounds = try b.create(rows * 8);
        const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * rows];
        var begin: usize = 0;
        for (case.lengths) |len| {
            const end = begin + std.mem.alignForward(usize, len, 8);
            for (begin..end) |r| {
                pairs[2 * r] = @intCast(if (r < begin + len) begin else begin + len);
                pairs[2 * r + 1] = @intCast(if (r < begin + len) begin + len else end);
            }
            begin = end;
        }
        const tiles = try b.create(rows / 8 * @sizeOf(Backend.AttentionTile));
        const list: []Backend.AttentionTile = @as([*]Backend.AttentionTile, @ptrCast(@alignCast(tiles.host)))[0 .. rows / 8];
        var tile_count: usize = 0;
        begin = 0;
        for (case.lengths) |len| {
            const end = begin + std.mem.alignForward(usize, len, 8);
            try Backend.attentionTiles(pairs, rows, g.window, begin, end - begin, list, &tile_count);
            begin = end;
        }
        // A small score buffer on the long cases, so they run in several chunks.
        const capacity: usize = if (rows > 2048) 4 << 20 else 64 << 20;
        var chunks: [256]Backend.AttentionChunk = undefined;
        const chunk_count = try Backend.chunkTiles(list[0..tile_count], heads, capacity, &chunks);
        const strips = try b.create(capacity * 4);
        try b.begin();
        for (chunks[0..chunk_count]) |chunk| try b.attentionSegmentsGrouped(qb, kb, vb, out, bounds, tiles.slice(chunk.first * @sizeOf(Backend.AttentionTile), chunk.count * @sizeOf(Backend.AttentionTile)), chunk, strips, .{ .query_heads = heads, .kv_heads = g.kv_heads, .width = g.width, .rows = rows, .q_stride = q_floats, .kv_stride = kv_floats, .out_stride = q_floats, .scale = 1, .window = g.window });
        try b.commit();
        // F64 over every row of a short batch, every 61st row of a long one.
        const step: usize = if (rows > 2048) 61 else 1;
        const scores = try alloc.alloc(f64, rows);
        defer alloc.free(scores);
        var worst: check_stats.Worst = .{};
        var seq_begin: usize = 0;
        var seq_end: usize = case.lengths[0];
        var seq: usize = 0;
        var i: usize = 0;
        while (i < rows) : (i += step) {
            while (i >= std.mem.alignForward(usize, seq_end, 8) and seq + 1 < case.lengths.len) {
                seq_begin = std.mem.alignForward(usize, seq_end, 8);
                seq += 1;
                seq_end = seq_begin + case.lengths[seq];
            }
            if (i >= seq_end) continue; // padding rows
            const lo = if (g.window) |w| @max(seq_begin, i -| w) else seq_begin;
            const hi = if (g.window) |w| @min(seq_end, i + w + 1) else seq_end;
            for (0..heads) |h| {
                const kvh = h / (heads / g.kv_heads);
                const qi = q[i * q_floats + h * g.width ..][0..g.width];
                var max: f64 = -std.math.inf(f64);
                for (lo..hi) |j| {
                    var dot: f64 = 0;
                    for (qi, k[j * kv_floats + kvh * g.width ..][0..g.width]) |x, y| dot += @as(f64, x) * y;
                    scores[j] = dot;
                    max = @max(max, dot);
                }
                var sum: f64 = 0;
                for (scores[lo..hi]) |*x| {
                    x.* = @exp(x.* - max);
                    sum += x.*;
                }
                for (out.floats()[i * q_floats + h * g.width ..][0..g.width], 0..) |got, d| {
                    var want: f64 = 0;
                    for (lo..hi) |j| want += scores[j] * v[j * kv_floats + kvh * g.width + d];
                    worst.observe(@abs(want / sum - got));
                }
            }
        }
        if (!worst.within(2e-4)) {
            std.debug.print("grouped segment attention ({d} KV heads of {d}, lengths {any}): worst |difference| {e:.3}\n", .{ g.kv_heads, g.width, case.lengths, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("grouped segment attention, {d} KV heads of {d}, window {?d}, lengths {any}, {d} chunks, vs F64 (every {d}th row): worst |difference| {e:.3} (bound 2e-4)\n", .{ g.kv_heads, g.width, g.window, case.lengths, chunk_count, step, worst.shown() });
        for ([_]Buffer{ qb, kb, vb, out, bounds, tiles, strips }) |buffer| try b.release(buffer);
    }
    // Bad shapes and a tile list whose tiles overlap are refused.
    const small = try b.create(64 * 1024);
    defer b.release(small) catch {};
    var bad_tiles = [_]Backend.AttentionTile{ .{ .first = 0, .rows = 16, .key_lo = 0, .span = 32, .offset = 0 }, .{ .first = 8, .rows = 8, .key_lo = 0, .span = 32, .offset = 512 } };
    const t = try b.create(@sizeOf(@TypeOf(bad_tiles)));
    @memcpy(t.host[0..@sizeOf(@TypeOf(bad_tiles))], std.mem.asBytes(&bad_tiles));
    const qkv = try b.create(16 * 64 * 4);
    const o = try b.create(16 * 64 * 4);
    const chunk: Backend.AttentionChunk = .{ .first = 0, .count = 2, .head_stride = 768, .max_span = 32 };
    const ok: Backend.AttentionSegmentsGroupedShape = .{ .query_heads = 1, .kv_heads = 1, .width = 64, .rows = 16, .q_stride = 64, .kv_stride = 64, .out_stride = 64, .scale = 1 };
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, ok));
    var odd = ok;
    odd.kv_heads = 3;
    odd.query_heads = 4;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, odd));
    var wide = ok;
    wide.width = 576;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, wide));
    var ragged = ok;
    ragged.width = 68;
    try std.testing.expectError(error.InvalidShape, b.attentionSegmentsGrouped(qkv, qkv, qkv, o, small, t, chunk, small, ragged));
}

/// The vision encoders' attention (`vision.attention_metal.Spans`) against
/// F64 attention over each row's window: the E4B's 64-wide heads over its
/// 6,084 patches at scale 1 (several score chunks), Qwen3-VL's 72-wide and
/// Muse Glimmer's 96-wide heads (widths that are not a multiple of 64) over
/// one window and over windows of uneven lengths, rows not a multiple of 8.
/// Key rows past the patches and query rows in the padding are NaN; the
/// padding rows' output must come out zero.
pub fn checkVisionSpanAttention(alloc: std.mem.Allocator, b: *Backend) !void {
    const attention = inference.vision.attention_metal;
    const W = attention.Window;
    const Case = struct { heads: usize, width: usize, rows: usize, scale: f32, windows: []const W, step: usize };
    const cases = [_]Case{
        .{ .heads = 12, .width = 64, .rows = 6084, .scale = 1, .windows = &.{.{ .begin = 0, .count = 6084 }}, .step = 61 },
        .{ .heads = 4, .width = 72, .rows = 1003, .scale = 1.0 / @sqrt(72.0), .windows = &.{.{ .begin = 0, .count = 1003 }}, .step = 1 },
        .{ .heads = 4, .width = 96, .rows = 1003, .scale = 1.0 / @sqrt(96.0), .windows = &.{ .{ .begin = 0, .count = 300 }, .{ .begin = 300, .count = 1 }, .{ .begin = 301, .count = 517 }, .{ .begin = 818, .count = 185 } }, .step = 1 },
        .{ .heads = 4, .width = 72, .rows = 13, .scale = 1.0 / @sqrt(72.0), .windows = &.{ .{ .begin = 0, .count = 5 }, .{ .begin = 5, .count = 8 } }, .step = 1 },
    };
    var created: usize = 0;
    var spans = try attention.Spans.init(alloc, b, 8192, &created);
    defer spans.deinit(alloc);
    const scores_buffer = try b.create(attention.score_capacity * 4);
    defer b.release(scores_buffer) catch {};
    var prng = std.Random.DefaultPrng.init(0x715e);
    const random = prng.random();
    for (cases) |case| {
        const row_floats = case.heads * case.width;
        const padded = Backend.attentionChunkRows(case.rows);
        const q = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(q);
        const k = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(k);
        const v = try alloc.alloc(f32, padded * row_floats);
        defer alloc.free(v);
        for (q, k, v, 0..) |*x, *y, *z, i| {
            const real = i / row_floats < case.rows;
            x.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
            y.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
            z.* = if (real) random.floatNorm(f32) else std.math.nan(f32);
        }
        const qb = try upload(b, q);
        const kb = try upload(b, k);
        const vb = try upload(b, v);
        const out = try b.create(padded * row_floats * 4);
        @memset(out.floats(), std.math.nan(f32));
        try spans.plan(case.windows, case.rows, case.heads);
        try b.begin();
        try spans.attend(b, qb, kb, vb, out, scores_buffer, .{ .width = case.width, .q_stride = row_floats, .kv_stride = row_floats, .out_stride = row_floats, .scale = case.scale });
        try b.commit();
        const got = out.floats();
        for (got[case.rows * row_floats .. padded * row_floats]) |x| if (x != 0) {
            std.debug.print("vision span attention: a padding row holds {d}\n", .{x});
            return error.MetalMismatch;
        };
        const scores = try alloc.alloc(f64, case.rows);
        defer alloc.free(scores);
        var worst: check_stats.Worst = .{};
        var i: usize = 0;
        while (i < case.rows) : (i += case.step) {
            var lo: usize = 0;
            var hi: usize = 0;
            for (case.windows) |w| if (i >= w.begin and i < w.begin + w.count) {
                lo = w.begin;
                hi = w.begin + w.count;
            };
            for (0..case.heads) |h| {
                const qi = q[i * row_floats + h * case.width ..][0..case.width];
                var max: f64 = -std.math.inf(f64);
                for (lo..hi) |j| {
                    var dot: f64 = 0;
                    for (qi, k[j * row_floats + h * case.width ..][0..case.width]) |x, y| dot += @as(f64, x) * y;
                    scores[j] = dot * case.scale;
                    max = @max(max, scores[j]);
                }
                var sum: f64 = 0;
                for (scores[lo..hi]) |*x| {
                    x.* = @exp(x.* - max);
                    sum += x.*;
                }
                for (got[i * row_floats + h * case.width ..][0..case.width], 0..) |x, d| {
                    var want: f64 = 0;
                    for (lo..hi) |j| want += scores[j] * v[j * row_floats + h * case.width + d];
                    worst.observe(@abs(want / sum - x));
                }
            }
        }
        if (!worst.within(2e-4)) {
            std.debug.print("vision span attention ({d} heads of {d}, {d} rows, {d} windows): worst |difference| {e:.3}\n", .{ case.heads, case.width, case.rows, case.windows.len, worst.shown() });
            return error.MetalMismatch;
        }
        std.debug.print("vision span attention, {d} heads of {d}, {d} rows in {d} windows, {d} chunks, vs F64 (every {d}th row): worst |difference| {e:.3} (bound 2e-4), padding rows zero\n", .{ case.heads, case.width, case.rows, case.windows.len, spans.chunk_count, case.step, worst.shown() });
        for ([_]Buffer{ qb, kb, vb, out }) |buffer| try b.release(buffer);
    }
    // Windows that leave a gap or overrun the rows are refused.
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{ .{ .begin = 0, .count = 4 }, .{ .begin = 5, .count = 4 } }, 9, 4));
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{.{ .begin = 0, .count = 10 }}, 9, 4));
    try std.testing.expectError(error.InvalidShape, spans.plan(&[_]W{.{ .begin = 0, .count = 8 }}, 9, 4));
}

/// `--attention-bench gemma [<label substring>]`: the attention dispatches
/// of Gemma 4's shapes on random-normal data, one case at a time, each
/// alone in its command buffers: the global and sliding prefill chunk on
/// both bodies, the few-row verify and the one-row decode at depth, and the
/// attribution shapes (value width, KV heads). Reports GPU ms per dispatch,
/// useful TFLOP/s (each pair once, `2·(key + value width)`), executed
/// TFLOP/s (the score product again per 256 value columns), and logical
/// GB/s (every query head reads its KV head's rows). A measurement aid,
/// not the record.
pub fn gemmaAttentionBench(alloc: std.mem.Allocator, filter: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0; // `split` must stay on the row-split body
    const Precision = inference.session.Precision;
    const Body = enum { split, reuse, verify, decode };
    const Case = struct { label: []const u8, qh: usize, kvh: usize, kw: usize, vw: usize, window: usize = 0, visible: usize, count: usize, body: Body, precision: Precision };
    var cases: std.ArrayList(Case) = .empty;
    defer cases.deinit(alloc);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const Geometry = struct { name: []const u8, qh: usize, kvh: usize, kw: usize, vw: usize, window: usize = 0, count: usize };
    const chunk_geometries = [_]Geometry{
        .{ .name = "26b-global", .qh = 16, .kvh = 2, .kw = 512, .vw = 512, .count = 512 },
        .{ .name = "e4b-global", .qh = 8, .kvh = 2, .kw = 512, .vw = 512, .count = 256 },
        .{ .name = "26b-sliding", .qh = 16, .kvh = 8, .kw = 256, .vw = 256, .window = 1024, .count = 512 },
    };
    const add = struct {
        fn one(list: *std.ArrayList(Case), gpa: std.mem.Allocator, a: std.mem.Allocator, g: Geometry, visible: usize, count: usize, body: Body, precision: Precision) !void {
            const label = try std.fmt.allocPrint(a, "{s}-v{d}-c{d}-{s}-{s}", .{ g.name, visible, count, @tagName(body), @tagName(precision) });
            try list.append(gpa, .{ .label = label, .qh = g.qh, .kvh = g.kvh, .kw = g.kw, .vw = g.vw, .window = g.window, .visible = visible, .count = count, .body = body, .precision = precision });
        }
    }.one;
    // The prefill chunk on its model's shapes.
    for (chunk_geometries) |g| for ([_]usize{ 4096, 16384, 32768 }) |visible| for ([_]Body{ .split, .reuse }) |body| for ([_]Precision{ .f16, .f32 }) |precision| {
        try add(&cases, alloc, arena, g, visible, g.count, body, precision);
    };
    // An agent step's increment on the global shape.
    for ([_]usize{ 32, 128 }) |count| for ([_]Body{ .split, .reuse }) |body| try add(&cases, alloc, arena, chunk_geometries[0], 32768, count, body, .f16);
    // The few-row batch and the one-row decode at depth.
    for ([_]usize{ 16384, 32768 }) |visible| for ([_]usize{ 1, 2, 5, 8, 16 }) |count| for ([_]Precision{ .f16, .q8_0 }) |precision| {
        try add(&cases, alloc, arena, chunk_geometries[0], visible, count, .verify, precision);
    };
    for ([_]usize{ 16384, 32768, 65536 }) |visible| for ([_]Precision{ .f16, .q8_0 }) |precision| try add(&cases, alloc, arena, chunk_geometries[0], visible, 1, .decode, precision);
    // Attribution: (a) value width against the score product; (b) the reuse
    // body by count; (c) eight times the distinct cache bytes, same math.
    for ([_]usize{ 16384, 32768 }) |visible| {
        for ([_]Geometry{
            .{ .name = "attr-k512-v256", .qh = 16, .kvh = 2, .kw = 512, .vw = 256, .count = 512 },
            .{ .name = "attr-k256-v256", .qh = 16, .kvh = 2, .kw = 256, .vw = 256, .count = 512 },
            .{ .name = "attr-kv16", .qh = 16, .kvh = 16, .kw = 512, .vw = 512, .count = 512 },
        }) |g| try add(&cases, alloc, arena, g, visible, 512, .split, .f16);
        for ([_]usize{ 32, 64, 128 }) |count| try add(&cases, alloc, arena, chunk_geometries[0], visible, count, .reuse, .f16);
    }
    // One dispatch per command buffer, small enough to capture whole.
    try add(&cases, alloc, arena, .{ .name = "capture-26b-global", .qh = 16, .kvh = 2, .kw = 512, .vw = 512, .count = 64 }, 4096, 64, .split, .f16);

    var prng = std.Random.DefaultPrng.init(0x64a7);
    const random = prng.random();
    std.debug.print("{s:<40} {s:>9} {s:>8} {s:>8} {s:>8} {s:>5}\n", .{ "case", "ms", "useful", "executed", "GB/s", "reps" });
    for (cases.items) |c| {
        if (filter) |f| {
            if (std.mem.eql(u8, f, "list")) {
                std.debug.print("{s}\n", .{c.label});
                continue;
            }
            if (std.mem.indexOf(u8, c.label, f) == null) continue;
        }
        const rows = c.visible * c.kvh;
        const kv_elems = rows * @max(c.kw, c.vw);
        // Random normals: keys 0.3, values 0.5, queries 0.3, as the checks.
        const k32 = try b.create(kv_elems * 4);
        defer b.release(k32) catch {};
        const v32 = try b.create(kv_elems * 4);
        defer b.release(v32) catch {};
        for (k32.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        for (v32.floats()) |*x| x.* = 0.5 * random.floatNorm(f32);
        const keys, const values = switch (c.precision) {
            .f32 => .{ k32, v32 },
            .f16 => .{ try b.create(kv_elems * 2), try b.create(kv_elems * 2) },
            .q8_0 => .{ try b.create(kv_elems / 32 * 34), try b.create(kv_elems / 32 * 34) },
            .fp8_e4m3 => .{ try b.create(kv_elems), try b.create(kv_elems) },
        };
        defer if (c.precision != .f32) {
            b.release(keys) catch {};
            b.release(values) catch {};
        };
        if (c.precision != .f32) {
            try b.begin();
            const pairs = [_]Backend.Pack{ .{ .dst = keys, .src = k32, .count = kv_elems }, .{ .dst = values, .src = v32, .count = kv_elems } };
            switch (c.precision) {
                .f16 => try b.packHalf(&pairs),
                .q8_0 => try b.packQ8(&pairs),
                .fp8_e4m3 => try b.packFp8(&pairs),
                .f32 => unreachable,
            }
            try b.commit();
        }
        const q_stride = c.qh * c.kw;
        const out_stride = c.qh * c.vw;
        const q_rows = Backend.attentionChunkRows(c.count);
        const q32 = try b.create(q_rows * q_stride * 4);
        defer b.release(q32) catch {};
        for (q32.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        const q16 = try b.create(q_rows * q_stride * 2);
        defer b.release(q16) catch {};
        try b.begin();
        try b.packHalf(&.{.{ .dst = q16, .src = q32, .count = q_rows * q_stride }});
        try b.commit();
        const out = try b.create(q_rows * out_stride * 4);
        defer b.release(out) catch {};
        const partials = try b.create(@max(Backend.attentionVerifyPartials(@min(c.count, Backend.verify_max_rows), c.qh, c.vw), Backend.attentionDecodePartials(c.qh, c.vw)) * 4);
        defer b.release(partials) catch {};

        const position = c.visible - c.count;
        var pairs: usize = 0;
        for (0..c.count) |t| pairs += if (c.window > 0) @min(position + t + 1, c.window) else position + t + 1;
        const splits = (c.vw + 255) / 256;
        const useful = 2.0 * @as(f64, @floatFromInt(c.qh * pairs * (c.kw + c.vw)));
        const executed = switch (c.body) {
            .split, .reuse => 2.0 * @as(f64, @floatFromInt(c.qh * pairs * (c.kw * splits + c.vw))),
            .verify, .decode => useful,
        };
        const bytes = @as(f64, @floatFromInt(c.qh * pairs)) * @as(f64, @floatFromInt(c.precision.bytes(c.kw + c.vw)));
        const capture = std.mem.startsWith(u8, c.label, "capture");
        const repeats: usize = if (capture) 1 else @max(1, @as(usize, @intFromFloat(@ceil(2e10 / executed))));
        const query = if (c.precision == .f16 and (c.body == .split or c.body == .reuse)) q16 else q32;
        const shape: Backend.AttentionChunkShape = .{ .query_heads = c.qh, .kv_heads = c.kvh, .key_width = c.kw, .value_width = c.vw, .position = position, .count = c.count, .q_stride = q_stride, .out_stride = out_stride, .scale = 1.0, .precision = c.precision, .window = c.window };
        var best: f64 = std.math.inf(f64);
        for (0..5) |round| {
            if (round == 1) try captureCase(b, c.label);
            const before = b.gpuSeconds();
            try b.begin();
            var refused = false;
            for (0..repeats) |_| {
                const result = switch (c.body) {
                    .split => b.attentionChunk(keys, values, query, out, shape),
                    .reuse => b.attentionChunkReuse(keys, values, query, out, shape),
                    .verify => b.attentionVerify(keys, values, query, partials, out, shape),
                    .decode => b.attentionDecode(keys, values, query, partials, out, .{ .query_heads = c.qh, .kv_heads = c.kvh, .key_width = c.kw, .value_width = c.vw, .visible = c.visible, .scale = 1.0, .precision = c.precision }),
                };
                result catch |err| switch (err) {
                    error.InvalidShape => {
                        refused = true;
                        break;
                    },
                    else => return err,
                };
            }
            try b.commit();
            if (refused) {
                std.debug.print("{s:<40} refused by the shape check (the build's context ceiling?)\n", .{c.label});
                break;
            }
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (round >= 2) best = @min(best, ms);
        }
        if (best == std.math.inf(f64)) continue;
        const s = best * 1e-3;
        std.debug.print("{s:<40} {d:>9.3} {d:>8.2} {d:>8.2} {d:>8.1} {d:>5}\n", .{ c.label, best, useful / s / 1e12, executed / s / 1e12, bytes / s / 1e9, repeats });
    }
}

/// `--attention-bench materialized`: the three-dispatch materialized body
/// (`attentionSegmentsGrouped`) as the causal chunk of Gemma 4 26B-A4B's
/// global layer (16 / 2 / 512, F32): row r sees keys `[0, r]`, tiles for
/// the chunk's last rows only, beside the row-split body on the same data.
/// Each dispatch's GPU time comes from the profile. A measurement aid.
pub fn materializedAttentionBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0;
    var diagnostic: [512]u8 = @splat(0);
    try b.enableProfiling(4096, &diagnostic);
    const qh = 16;
    const kvh = 2;
    const width = 512;
    const q_stride = qh * width;
    const kv_stride = kvh * width;
    var prng = std.Random.DefaultPrng.init(0x64a8);
    const random = prng.random();
    std.debug.print("{s:<30} {s:>9} {s:>9} {s:>9} {s:>9} {s:>11} {s:>8}\n", .{ "case", "scores", "stats", "values", "total ms", "row-split", "strip MB" });
    for ([_]usize{ 4096, 16384, 32768 }) |visible| for ([_]usize{ 5, 16, 512 }) |count| {
        const keys = try b.create(visible * kv_stride * 4);
        defer b.release(keys) catch {};
        const values = try b.create(visible * kv_stride * 4);
        defer b.release(values) catch {};
        // Eight rows of slack: the row-split body's chunk view of the last
        // rows reaches past `visible` when the count is not a multiple of 8.
        const queries = try b.create((Backend.attentionChunkRows(visible) + 8) * q_stride * 4);
        defer b.release(queries) catch {};
        for (keys.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        for (values.floats()) |*x| x.* = 0.5 * random.floatNorm(f32);
        for (queries.floats()) |*x| x.* = 0.3 * random.floatNorm(f32);
        const out = try b.create(Backend.attentionChunkRows(visible) * q_stride * 4);
        defer b.release(out) catch {};
        const bounds = try b.create(visible * 8);
        defer b.release(bounds) catch {};
        const pairs: []u32 = @as([*]u32, @ptrCast(@alignCast(bounds.host)))[0 .. 2 * visible];
        for (0..visible) |r| {
            pairs[2 * r] = 0;
            pairs[2 * r + 1] = @intCast(r + 1);
        }
        // Tiles start on a multiple of 8: a count of 5 computes 8 rows.
        const first = (visible - count) / 8 * 8;
        const tile_rows = std.mem.alignForward(usize, visible - first, 8);
        const tiles = try b.create(tile_rows / 8 * @sizeOf(Backend.AttentionTile));
        defer b.release(tiles) catch {};
        const list: []Backend.AttentionTile = @as([*]Backend.AttentionTile, @ptrCast(@alignCast(tiles.host)))[0 .. tile_rows / 8];
        var tile_count: usize = 0;
        try Backend.attentionTiles(pairs, visible, null, first, tile_rows, list, &tile_count);
        var strip_floats: usize = 0;
        for (list[0..tile_count]) |t| strip_floats += @as(usize, t.rows) * t.span;
        const capacity = qh * strip_floats + qh * strip_floats / 16; // the strips and their row statistics
        var chunks: [8]Backend.AttentionChunk = undefined;
        const chunk_count = try Backend.chunkTiles(list[0..tile_count], qh, capacity, &chunks);
        const strips = try b.create(capacity * 4);
        defer b.release(strips) catch {};
        const shape: Backend.AttentionSegmentsGroupedShape = .{ .query_heads = qh, .kv_heads = kvh, .width = width, .rows = visible, .q_stride = q_stride, .kv_stride = kv_stride, .out_stride = q_stride, .scale = 1 };
        var best: [3]f64 = @splat(std.math.inf(f64));
        for (0..4) |round| {
            b.profile.?.totals.clearRetainingCapacity();
            try b.begin();
            for (chunks[0..chunk_count]) |chunk| try b.attentionSegmentsGrouped(queries, keys, values, out, bounds, tiles.slice(chunk.first * @sizeOf(Backend.AttentionTile), chunk.count * @sizeOf(Backend.AttentionTile)), chunk, strips, shape);
            try b.commit();
            if (round == 0) continue;
            for ([_]inference.metal.Kernel{ .segments_scores, .segments_stats, .segments_values }, 0..) |kernel, i| {
                const total = b.profile.?.totals.get(.{ .kernel = kernel, .encoding = null, .rows = 0, .columns = 0 }) orelse continue;
                best[i] = @min(best[i], total.seconds * 1e3);
            }
        }
        // The row-split body on the same cache and the same rows.
        const position = visible - count;
        const chunk_queries = queries.slice(position * q_stride * 4, Backend.attentionChunkRows(count) * q_stride * 4);
        const chunk_out = out.slice(0, Backend.attentionChunkRows(count) * q_stride * 4);
        var split_best: f64 = std.math.inf(f64);
        for (0..4) |round| {
            const before = b.gpuSeconds();
            try b.begin();
            try b.attentionChunk(keys, values, chunk_queries, chunk_out, .{ .query_heads = qh, .kv_heads = kvh, .key_width = width, .value_width = width, .position = position, .count = count, .q_stride = q_stride, .out_stride = q_stride, .scale = 1 });
            try b.commit();
            if (round > 0) split_best = @min(split_best, (b.gpuSeconds() - before) * 1e3);
        }
        var label: [32]u8 = undefined;
        std.debug.print("{s:<30} {d:>9.3} {d:>9.3} {d:>9.3} {d:>9.3} {d:>11.3} {d:>8.1}\n", .{ try std.fmt.bufPrint(&label, "v{d}-c{d}", .{ visible, count }), best[0], best[1], best[2], best[0] + best[1] + best[2], split_best, @as(f64, @floatFromInt(strip_floats * qh * 4)) / 1e6 });
    };
}

/// `--decode-bench`: GPU time of one `attentionDecode` (Saluki's layer:
/// 24 query heads over 4 KV heads of 256) per cache precision and depth,
/// and the cache bytes it reads per second.
pub fn decodeBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const rows = 32640;
    const n = rows * 1024;
    const k32 = try b.create(n * 4);
    const v32 = try b.create(n * 4);
    for (k32.floats(), 0..) |*k, i| k.* = @as(f32, @floatFromInt(i % 17)) / 17 - 0.5;
    for (v32.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const k16 = try b.create(n * 2);
    const v16 = try b.create(n * 2);
    const k8 = try b.create(n / 32 * 34);
    const v8 = try b.create(n / 32 * 34);
    const kfp8 = try b.create(n);
    const vfp8 = try b.create(n);
    try b.begin();
    try b.packHalf(&.{ .{ .dst = k16, .src = k32, .count = n }, .{ .dst = v16, .src = v32, .count = n } });
    try b.packQ8(&.{ .{ .dst = k8, .src = k32, .count = n }, .{ .dst = v8, .src = v32, .count = n } });
    try b.packFp8(&.{ .{ .dst = kfp8, .src = k32, .count = n }, .{ .dst = vfp8, .src = v32, .count = n } });
    try b.commit();
    const queries = try b.create(24 * 256 * 4);
    for (queries.floats(), 0..) |*q, i| q.* = @as(f32, @floatFromInt(i % 11)) / 11 - 0.5;
    const partials = try b.create(Backend.attentionDecodePartials(24, 256) * 4);
    const out = try b.create(24 * 256 * 4);
    std.debug.print("{s:>8} {s:>8} {s:>9} {s:>8}\n", .{ "visible", "prec", "best ms", "GB/s" });
    for ([_]usize{ 4096, 16384, 32640 }) |visible| {
        for ([_]inference.session.Precision{ .f32, .f16, .q8_0, .fp8_e4m3 }) |precision| {
            const keys = switch (precision) {
                .f32 => k32,
                .f16 => k16,
                .q8_0 => k8,
                .fp8_e4m3 => kfp8,
            };
            const values = switch (precision) {
                .f32 => v32,
                .f16 => v16,
                .q8_0 => v8,
                .fp8_e4m3 => vfp8,
            };
            const repeats = 16;
            var best: f64 = std.math.inf(f64);
            for (0..5) |round| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..repeats) |_| try b.attentionDecode(keys, values, queries, partials, out, .{ .query_heads = 24, .kv_heads = 4, .key_width = 256, .value_width = 256, .visible = visible, .scale = 1.0 / 16.0, .precision = precision });
                try b.commit();
                const ms = (b.gpuSeconds() - before) * 1e3 / repeats;
                if (round > 0) best = @min(best, ms);
            }
            const bytes: f64 = @floatFromInt(visible * precision.bytes(2048));
            std.debug.print("{d:>8} {s:>5} {d:>9.3} {d:>8.1}\n", .{ visible, @tagName(precision), best, bytes / (best / 1e3) / 1e9 });
        }
    }
}

/// `--attention-bench`: GPU time per dispatch of the causal chunk attention
/// on the model geometry (24 query heads, 4 KV heads, 256-wide), the
/// row-split body against the register-reuse body, F16 and F32
/// caches. One command buffer issues `repeats` dispatches at 4K..32K visible
/// rows (the model's chunk of 256 queries) and at the verify-shaped counts;
/// three measured rounds after two warm-ups; reports GPU ms per dispatch,
/// TFLOP/s of the 8×8 matrix work (each query row's own causal prefix, both
/// products) and the logical cache bandwidth the math implies (every query
/// head reads its KV head's K and V; the reuse body issues a quarter of the
/// V loads for the same logical bytes). The verify body (`attentionVerify`,
/// F32 queries) runs at counts up to its limit. A measurement aid, not the
/// record.
pub fn attentionBench(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    b.attention_reuse_max_rows = 0; // the row-split body must not route to the reuse body
    const qh = 24;
    const kvh = 4;
    const width = 256;
    const q_stride = qh * width;
    const max_rows = 32512 + 256; // the sweep's largest visible prefix
    const Case = struct { visible: usize, count: usize };
    const cases = [_]Case{
        .{ .visible = 512, .count = 256 },
        .{ .visible = 4096, .count = 256 },
        .{ .visible = 8192, .count = 256 },
        .{ .visible = 16384, .count = 256 },
        .{ .visible = 32512, .count = 256 },
        .{ .visible = 512, .count = 64 },
        .{ .visible = 4096, .count = 64 },
        .{ .visible = 16384, .count = 64 },
        .{ .visible = 512, .count = 8 },
        .{ .visible = 2048, .count = 8 },
        .{ .visible = 4096, .count = 8 },
        .{ .visible = 16384, .count = 8 },
        .{ .visible = 16384, .count = 1 },
        .{ .visible = 4096, .count = 4 },
        .{ .visible = 16384, .count = 4 },
        .{ .visible = 32640, .count = 4 },
        .{ .visible = 32640, .count = 8 },
    };
    const key_f32 = try b.create(max_rows * kvh * width * 4);
    const value_f32 = try b.create(max_rows * kvh * width * 4);
    const query_f32 = try b.create(256 * q_stride * 4);
    for (key_f32.floats(), 0..) |*k, i| k.* = @as(f32, @floatFromInt(i % 17)) / 17 - 0.5;
    for (value_f32.floats(), 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    for (query_f32.floats(), 0..) |*q, i| q.* = @as(f32, @floatFromInt(i % 11)) / 11 - 0.5;
    const key_f16 = try b.create(max_rows * kvh * width * 2);
    const value_f16 = try b.create(max_rows * kvh * width * 2);
    const query_f16 = try b.create(256 * q_stride * 2);
    try b.begin();
    try b.packHalf(&.{ .{ .dst = key_f16, .src = key_f32, .count = max_rows * kvh * width }, .{ .dst = value_f16, .src = value_f32, .count = max_rows * kvh * width } });
    try b.packHalf(&.{.{ .dst = query_f16, .src = query_f32, .count = 256 * q_stride }});
    try b.commit();
    const out = try b.create(256 * q_stride * 4);
    const partials = try b.create(Backend.attentionVerifyPartials(Backend.verify_max_rows, qh, width) * 4);
    const rounds = 3;
    std.debug.print("{s:<9} {s:>6} {s:<15} {s:>5} {s:>10} {s:>11} {s:>10} {s:>10}\n", .{ "visible", "count", "body", "prec", "best ms", "GFLOP/s", "logical GB/s", "reps" });
    for (cases) |case| {
        const position = case.visible - case.count;
        // Each query row sees its own causal prefix: sum of position + t + 1.
        const key_rows = case.count * (position + 1) + case.count * (case.count + 1) / 2;
        const flops = 2.0 * @as(f64, @floatFromInt(qh * key_rows * 2 * width));
        const repeats: usize = @max(1, 65536 / case.visible);
        const Body = enum { split, reuse, verify };
        for ([_]Body{ .split, .reuse, .verify }) |body| {
            if (body == .verify and case.count > Backend.verify_max_rows) continue;
            for ([_]bool{ false, true }) |half| {
                const key = if (half) key_f16 else key_f32;
                const value = if (half) value_f16 else value_f32;
                // The verify body takes F32 queries over either cache.
                const query = if (half and body != .verify) query_f16 else query_f32;
                var best: f64 = std.math.inf(f64);
                for (0..rounds + 2) |i| {
                    if (i == 1) {
                        var label: [96]u8 = undefined;
                        try captureCase(b, try std.fmt.bufPrint(&label, "attention-{d}-c{d}-{s}-{s}", .{ case.visible, case.count, @tagName(body), if (half) "f16" else "f32" }));
                    }
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| {
                        const shape: Backend.AttentionChunkShape = .{ .query_heads = qh, .kv_heads = kvh, .key_width = width, .value_width = width, .position = position, .count = case.count, .q_stride = q_stride, .out_stride = q_stride, .scale = 1.0 / 16.0, .precision = if (half) .f16 else .f32 };
                        switch (body) {
                            .split => try b.attentionChunk(key, value, query, out, shape),
                            .reuse => try b.attentionChunkReuse(key, value, query, out, shape),
                            .verify => try b.attentionVerify(key, value, query, partials, out, shape),
                        }
                    }
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i < 2) continue;
                    best = @min(best, ms);
                }
                const bytes = @as(f64, @floatFromInt(qh * key_rows * 2 * width * 2));
                std.debug.print("{d:<9} {d:>6} {s:<15} {s:>5} {d:>10.3} {d:>11.0} {d:>10.0} {d:>10}\n", .{ case.visible, case.count, switch (body) {
                    .split => "row-split",
                    .reuse => "register-reuse",
                    .verify => "verify",
                }, if (half) "f16" else "f32", best, flops / (best * 1e-3) / 1e9, bytes / best / 1e6, repeats });
            }
        }
    }
}
