//! Batched matmul checks and benchmarks of the Metal fixture check
//! (`ops/matmul`): every tile (specialized, generic F32, half, register
//! fragment) for every fixture encoding against the CPU matvec of each token
//! row and against the generic tile; Q8_0's small tile and merged rows bit
//! for bit; and the `--matmul-bench` measurement aid.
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
const tameScales = common.tameScales;
const randomizable = common.randomizable;
const randomCodebookBlocks = common.randomCodebookBlocks;

/// Batched matmul: 40 rows (a full 32-row tile plus a partial one) by 1,280
/// and 5,120 columns, at token counts that select every tile size, every
/// fixture encoding. Each token's output row must match the CPU matvec of
/// that token's input within the matvec tolerance; the padding rows past the
/// count are never read. Then the shape rules.
pub fn checkBatchedTiles(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const mm_rows: usize = 40;
    // 37 tokens select the 64×64 tiles (one full and one partial token
    // tile of 32 under the old geometry; a partial one now), 20 the
    // 32×32 tiles, and 16/9/8/5/1 the 16×8 split-K tiles (8 on one full
    // token tile, 16 and 9 on two, 5 and 1 on a partial one); the buffers
    // hold the larger padding.
    const token_counts = [_]usize{ 37, 20, 16, 9, 8, 5, 1 };
    const padded = Backend.matmulPadded(37);
    const mm_expected = try alloc.alloc(f32, mm_rows);
    defer alloc.free(mm_expected);
    var mm_worst: check_stats.Worst = .{};
    var frag_worst: check_stats.Worst = .{};
    for ([_]usize{ 1280, 5120 }) |columns| {
        const activations = try b.create(padded * columns * 4);
        for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
        const out = try b.create(padded * mm_rows * 4);
        const generic_out = try b.create(padded * mm_rows * 4);
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        inline for (.{ "simple", "k-affine", "k-signed", "iq", "codebook", "nvfp4" }) |name| {
            const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
            defer fixtures.deinit();
            var seen: [256]bool = @splat(false);
            for (fixtures.value.rows) |sample| {
                if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                seen[sample.encoding] = true;
                for (token_counts) |mm_tokens| {
                    const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, mm_rows, columns);
                    defer alloc.free(region);
                    tameScales(region, sample.encoding);
                    const stride = region.len / mm_rows;
                    const matrix: inference.cpu.Matrix = .{ .rows = mm_rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                    const weights = try uploadBytes(b, region);
                    for (out.floats()) |*v| v.* = std.math.nan(f32);
                    try b.begin();
                    try b.matmul(weights, matrix, activations, columns, out, mm_rows, mm_tokens);
                    try b.commit();
                    // The specialized tile (when the encoding has one) is
                    // compared with the generic F32 tile on the same inputs: its
                    // error against that tile is the half rounding of both
                    // operands alone, bounded relative to Σ|w·x| below.
                    const specialized_kernel = Backend.specializedTile(sample.encoding, weights.offset, stride, mm_tokens);
                    if (specialized_kernel != null) {
                        for (generic_out.floats()) |*v| v.* = std.math.nan(f32);
                        b.generic_only = true;
                        try b.begin();
                        try b.matmul(weights, matrix, activations, columns, generic_out, mm_rows, mm_tokens);
                        try b.commit();
                        b.generic_only = false;
                    }
                    const half = if (specialized_kernel) |k| Backend.matmulGeometry(k).half else false;
                    for (0..mm_tokens) |t| {
                        const x = activations.floats()[t * columns ..][0..columns];
                        try inference.cpu.matvec(io, matrix, x, mm_expected, decoded);
                        for (0..mm_rows) |r| {
                            try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                            var mass: f64 = 0;
                            for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                            const got = out.floats()[t * mm_rows + r];
                            // F32 tiles differ from the CPU by rounding order only; half
                            // tiles round both operands to 11 bits (relative 2^-11 each).
                            expectClose("matmul token row", got, mm_expected[r], @floatCast(mass * @as(f64, if (half) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                                std.debug.print("  encoding {d}, token {d}, row {d}\n", .{ sample.encoding, t, r });
                                return err;
                            };
                            if (specialized_kernel != null) {
                                const generic = generic_out.floats()[t * mm_rows + r];
                                if (half) {
                                    if (mass > 0) mm_worst.observe(@abs(@as(f64, got) - generic) / mass);
                                    try expectClose("matmul half tile vs generic F32 tile", got, generic, @floatCast(mass * 2e-4 + 1e-6));
                                } else if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(generic))) {
                                    std.debug.print("matmul specialized tile differs from generic (encoding {d}, token {d}, row {d}): {d} vs {d}\n", .{ sample.encoding, t, r, got, generic });
                                    return error.MetalMismatch;
                                }
                            }
                        }
                    }
                    // The register-fragment tiles: the same rows within
                    // the half-tile bound, every variant of the encoding.
                    if (Backend.specializedMatmulFrag(sample.encoding, weights.offset, stride, mm_tokens)) |frag| {
                        for ([_]inference.metal.Kernel{frag}) |kernel| {
                            for (out.floats()) |*v| v.* = std.math.nan(f32);
                            try b.begin();
                            try b.matmulKernel(kernel, weights, matrix, activations, columns, out, mm_rows, mm_tokens);
                            try b.commit();
                            for (0..mm_tokens) |t| {
                                const x = activations.floats()[t * columns ..][0..columns];
                                for (0..mm_rows) |r| {
                                    try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                                    var mass: f64 = 0;
                                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                                    const got = out.floats()[t * mm_rows + r];
                                    if (mass > 0) frag_worst.observe(@abs(@as(f64, got) - generic_out.floats()[t * mm_rows + r]) / mass);
                                    expectClose("matmul fragment tile vs generic F32 tile", got, generic_out.floats()[t * mm_rows + r], @floatCast(mass * 2e-4 + 1e-6)) catch |err| {
                                        std.debug.print("  {s}, token {d}/{d}, row {d}, columns {d}\n", .{ @tagName(kernel), t, mm_tokens, r, columns });
                                        return err;
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std.debug.print("Matmul half tiles vs the generic F32 tile: worst |difference| / Σ|w·x| {e:.2} (bound 2e-4)\n", .{mm_worst.shown()});
    std.debug.print("Matmul fragment tiles vs the generic F32 tile: worst |difference| / Σ|w·x| {e:.2} (bound 2e-4)\n", .{frag_worst.shown()});
    // Shape rules: rows must be a multiple of 8, columns of 64, and the
    // buffers must hold the padded token rows.
    const small = try b.create(32 * 64 * 4);
    const region = try alloc.alloc(u8, 40 * 64 * 4);
    defer alloc.free(region);
    @memset(region, 0);
    const w = try uploadBytes(b, region);
    const bad_rows: inference.cpu.Matrix = .{ .rows = 36, .columns = 64, .encoding = 0, .bytes = region[0 .. 36 * 64 * 4] };
    if (b.matmul(w, bad_rows, small, 64, small, 64, 1)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    const ok: inference.cpu.Matrix = .{ .rows = 40, .columns = 64, .encoding = 0, .bytes = region };
    if (b.matmul(w, ok, small, 64, small, 64, 33)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}

/// Q8_0's 32×32 half tile is the 64×64 one's bits, at a row count and token
/// counts that are whole numbers of neither; a few rows of merged Q8_0
/// projections are each row's own bits.
pub fn checkQ8SmallTiles(alloc: std.mem.Allocator, b: *Backend, random: std.Random) !void {
    const mm_rows = 264;
    const columns = 512;
    const bytes = try alloc.alloc(u8, mm_rows * columns / 32 * 34);
    defer alloc.free(bytes);
    random.bytes(bytes);
    var at: usize = 0;
    while (at < bytes.len) : (at += 34) std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(@as(f16, 0.01)), .little);
    const weights = try uploadBytes(b, bytes);
    const matrix: inference.cpu.Matrix = .{ .columns = columns, .rows = mm_rows, .encoding = 8, .bytes = bytes };
    const in = try b.create(128 * columns * 4);
    for (in.floats()) |*x| x.* = random.floatNorm(f32);
    const large = try b.create(128 * mm_rows * 4);
    const small = try b.create(128 * mm_rows * 4);
    for ([_]usize{ 37, 64, 101 }) |tokens| {
        try b.begin();
        try b.matmulKernel(.matmul_q8_0, weights, matrix, in, columns, large, mm_rows, tokens);
        try b.matmulKernel(.matmul_q8_0_32, weights, matrix, in, columns, small, mm_rows, tokens);
        try b.commit();
        if (!std.mem.eql(f32, large.floats()[0 .. tokens * mm_rows], small.floats()[0 .. tokens * mm_rows])) return error.SmallTileMismatch;
    }
    // A few rows of merged Q8_0 projections are each row's own bits,
    // plain and as a SiLU pair, over strided rows.
    const row_bytes = columns / 32 * 34;
    const stride = columns + 16;
    const cuts = [_]usize{ 0, 48, 206, 264 };
    for (2..Backend.segment_rows_max + 1) |tokens| {
        const merged = [2]Buffer{ try b.create(tokens * (mm_rows + 8) * 4), try b.create(tokens * 128 * 4) };
        const single = [2]Buffer{ try b.create(tokens * (mm_rows + 8) * 4), try b.create(tokens * 128 * 4) };
        var plain: [3]Backend.RowsSegment = undefined;
        for (&plain, cuts[0..3], cuts[1..4]) |*s, from, to| s.* = .{
            .weights = weights.slice(from * row_bytes, (to - from) * row_bytes),
            .matrix = .{ .columns = columns, .rows = to - from, .encoding = 8, .bytes = bytes[from * row_bytes .. to * row_bytes] },
            .output = merged[0].slice(from * 4, merged[0].len - from * 4),
            .out_stride = mm_rows + 8,
        };
        var pair: [2]Backend.RowsSegment = undefined;
        for (&pair, 0..) |*s, i| s.* = .{
            .weights = weights.slice(i * 128 * row_bytes, 128 * row_bytes),
            .matrix = .{ .columns = columns, .rows = 128, .encoding = 8, .bytes = bytes[i * 128 * row_bytes ..][0 .. 128 * row_bytes] },
            .output = merged[1],
            .out_stride = 128,
        };
        try b.begin();
        try b.matvecSegmentsRows(&plain, in, stride, tokens, .plain);
        try b.matvecSegmentsRows(&pair, in, stride, tokens, .silu_mul_pair);
        for (0..tokens) |t| {
            const x = in.slice(t * stride * 4, columns * 4);
            try b.matvec(weights, matrix, x, single[0].slice(t * (mm_rows + 8) * 4, mm_rows * 4));
            const out = single[1].slice(t * 128 * 4, 128 * 4);
            try b.matvecSegments(&.{ .{ .weights = pair[0].weights, .matrix = pair[0].matrix, .output = out }, .{ .weights = pair[1].weights, .matrix = pair[1].matrix, .output = out } }, x, .silu_mul_pair);
        }
        try b.commit();
        for (merged, single) |got, want| if (!std.mem.eql(f32, got.floats(), want.floats())) return error.SegmentRowsMismatch;
    }
}

/// `--matmul-bench [tokens]`: throughput of the batched prefill matmul on
/// model shapes for a chunk of `tokens` (default 256). One command buffer
/// issues 64 dispatches at t <= 8 and 16 above (the batch keeps the GPU
/// clocked), five measured after two warm-ups; reports GPU ms per dispatch,
/// GFLOP/s of F32 multiply-adds (2 · rows · columns · tokens), and the weight
/// bytes per second the tile streams.
pub fn matmulBench(alloc: std.mem.Allocator, tokens: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120 (ffn_gate)" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (ffn_down)" },
        // Inkling 2's Q8_0 projections.
        .{ .rows = 3072, .columns = 2304, .name = "3072x2304 (inkling attn_q)" },
        .{ .rows = 2304, .columns = 3072, .name = "2304x3072 (inkling attn_out)" },
        .{ .rows = 1024, .columns = 2304, .name = "1024x2304 (inkling attn_k)" },
    };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 18, .fixture = "codebook", .name = "IQ3_XXS" },
        .{ .id = 8, .fixture = "simple", .name = "Q8_0" },
    };
    const rounds = 5;
    // Back-to-back dispatches per command buffer keep the clock where a token
    // keeps it; an isolated short dispatch measures ramp-up, not the kernel
    // (the matvec bench's note). 16 is the floor the slowest shape needs.
    const repeats: usize = if (tokens <= 8) 64 else 16;
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(Backend.matmulPadded(tokens) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(tokens) * 17408 * 4);
    std.debug.print("{s:<8} {s:<24} {s:<11} {s:>8} {s:>9} {s:>10} {s:>8} {s:>8}  rounds (ms), {d} tokens, {d}/round\n", .{ "encoding", "shape", "tile", "MB", "best ms", "GFLOP/s", "tok/s*", "GB/s", tokens, repeats });
    inline for (.{ "k-affine", "k-signed", "iq", "simple", "codebook" }) |fixture_name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ fixture_name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (encodings) |enc| {
            if (!std.mem.eql(u8, enc.fixture, fixture_name)) continue;
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
                sample_bytes = sample.bytes;
                break;
            };
            const bytes = sample_bytes orelse return error.FixtureMissing;
            for (shapes) |shape| for ([_]bool{ true, false }) |generic| {
                const region = try tiledMatrix(alloc, bytes, enc.id, shape.rows, shape.columns);
                defer alloc.free(region);
                if (randomizable(enc.id)) randomCodebookBlocks(region, enc.id);
                @memcpy(weights.host[0..region.len], region);
                const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
                b.generic_only = generic;
                const kernel: inference.metal.Kernel = if (generic) .matmul else (Backend.specializedMatmul(enc.id, 0, region.len / shape.rows, tokens) orelse .matmul);
                const geometry = Backend.matmulGeometry(kernel);
                // A chunk spanning several token tiles reads the weights once
                // per tile, as `matmul`'s profile attribution counts them.
                const token_tiles = @divCeil(tokens, geometry.tokens);
                const weight_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
                var best: f64 = std.math.inf(f64);
                var samples: [rounds]f64 = undefined;
                for (0..rounds + 2) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| try b.matmul(weights, matrix, input, shape.columns, output, shape.rows, tokens);
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i < 2) continue; // warm-up
                    samples[i - 2] = ms;
                    best = @min(best, ms);
                }
                const flops = 2.0 * @as(f64, @floatFromInt(shape.rows * shape.columns * tokens));
                const gflops = flops / (best * 1e-3) / 1e9;
                const tile = if (geometry.rows == 16) "16x8" else switch (geometry.tokens) {
                    8 => "8x8",
                    16 => "8x16",
                    32 => "32x32",
                    64 => "64x64",
                    else => "specialized",
                };
                const gbps = weight_mb * @as(f64, @floatFromInt(token_tiles)) / best;
                std.debug.print("{s:<8} {s:<24} {s:<11} {d:>8.1} {d:>9.2} {d:>10.0} {d:>8.1} {d:>8.1} ", .{ enc.name, shape.name, if (generic) "generic" else tile, weight_mb, best, gflops, gflops / 54.0, gbps });
                for (samples) |ms| std.debug.print(" {d:.1}", .{ms});
                std.debug.print("\n", .{});
            };
        }
    }
    b.generic_only = false;
    std.debug.print("* tok/s if the whole 54 GFLOP/token model ran at this rate: a ceiling, not a prediction.\n", .{});
}

/// `--matmul-bench TOKENS cohere`: Cohere Transcribe's encoder products on
/// the generic F32 tile, the encoding's F32 tile, and Q8_0's half tile.
pub fn cohereMatmulBench(alloc: std.mem.Allocator, tokens: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const shapes = [_][2]usize{ .{ 2304, 768 }, .{ 768, 2304 }, .{ 768, 768 }, .{ 1536, 768 }, .{ 768, 4096 }, .{ 1024, 1024 }, .{ 256, 256 } };
    const weights = try b.create(768 * 4096 * 4);
    var prng = std.Random.DefaultPrng.init(0xc0e);
    const input = try b.create(Backend.matmulPadded(tokens) * 4096 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(tokens) * 2304 * 4);
    const repeats = 64;
    for ([_]struct { id: u32, kernels: []const inference.metal.Kernel }{
        .{ .id = 8, .kernels = &.{ .matmul, .matmul_q8_0_f32, .matmul_q8_0 } },
        .{ .id = 30, .kernels = &.{ .matmul, .tts_matmul_bf16 } },
        .{ .id = 0, .kernels = &.{.matmul} },
    }) |case| for (shapes) |shape| {
        const layout = inference.encoding.layout(case.id) orelse return error.UnknownEncoding;
        const region = weights.host[0 .. shape[0] * (shape[1] / layout.elements_per_block) * layout.bytes_per_block];
        prng.random().bytes(region);
        tameScales(region, case.id);
        const matrix: inference.cpu.Matrix = .{ .rows = shape[0], .columns = shape[1], .encoding = case.id, .bytes = region };
        std.debug.print("encoding {d:>2} {d:>4}x{d:<4} {d} rows:", .{ case.id, shape[0], shape[1], tokens });
        for (case.kernels) |kernel| {
            var best = std.math.inf(f64);
            for (0..6) |_| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..repeats) |_| try b.matmulKernel(kernel, weights, matrix, input, shape[1], output, shape[0], tokens);
                try b.commit();
                best = @min(best, (b.gpuSeconds() - before) / repeats);
            }
            std.debug.print("  {s} {d:.3} ms, {d:.2} TFLOP/s", .{ @tagName(kernel), best * 1e3, 2 * @as(f64, @floatFromInt(shape[0] * shape[1] * tokens)) / best / 1e12 });
        }
        std.debug.print("\n", .{});
    };
}
