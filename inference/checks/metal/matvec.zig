//! Matvec checks and benchmarks of the Metal fixture check (`ops/matvec`):
//! every quant fixture through the single-row, split-K, merged-segment, and
//! multi-row kernels against the CPU decoder and the F64 CPU matvec; the
//! kernel selection rules; the dense, NVFP4, Q8_0, and DSpark paths; the
//! fragment lane layout; the row gather; and the `--matvec-bench`,
//! `--matvec-split`, and `--matvec-rows-bench` measurement aids.
const std = @import("std");
const inference = @import("inference");
const check_stats = @import("../check_stats.zig");
const common = @import("common.zig");
const checkInklingExperts = @import("experts.zig").checkInklingExperts;
const Backend = common.Backend;
const Buffer = common.Buffer;
const QuantFixture = common.QuantFixture;
const openBackend = common.openBackend;
const expectClose = common.expectClose;
const upload = common.upload;
const uploadBytes = common.uploadBytes;
const matvecOnce = common.matvecOnce;
const tiledMatrix = common.tiledMatrix;
const tiledMatrixRows = common.tiledMatrixRows;
const randomizable = common.randomizable;
const randomCodebookBlocks = common.randomCodebookBlocks;
const randomBlocks = common.randomBlocks;
const captureCase = common.captureCase;

/// The row count of the randomized matrices (two full threadgroups plus a
/// SIMD group with only three valid rows).
const random_rows: usize = 35;

/// Every quantized fixture column through the GPU matvec, exact. The
/// backend is recreated per fixture file to exercise object cleanup.
pub fn checkFixtureColumns(alloc: std.mem.Allocator) !void {
    inline for (.{ "simple", "k-affine", "k-signed", "iq", "codebook", "nvfp4" }) |name| {
        var backend = try openBackend(alloc);
        defer backend.deinit();
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (fixtures.value.rows) |sample| {
            const region = try uploadBytes(&backend, sample.bytes);
            const input = try alloc.alloc(f32, sample.values.len);
            defer alloc.free(input);
            @memset(input, 0);
            var output: [1]f32 = undefined;
            const matrix: inference.cpu.Matrix = .{ .columns = sample.values.len, .rows = 1, .encoding = sample.encoding, .bytes = sample.bytes };
            const in = try upload(&backend, input);
            const out = try backend.create(4);
            for (0..sample.values.len) |column| {
                in.floats()[column] = 1;
                try backend.begin();
                try backend.matvec(region, matrix, in, out);
                try backend.commit();
                output[0] = out.floats()[0];
                if ((sample.encoding == 12 or sample.encoding == 21 or sample.encoding == 40) and output[0] != sample.values[column]) return error.MetalDecodeMismatch;
                try expectClose("fixture column", output[0], sample.values[column], 0.00001 * @max(1, @abs(sample.values[column])));
                in.floats()[column] = 0;
            }
            // The embedding kernel decodes the whole row: must be bit-identical to the CPU decoder.
            const decoded = try backend.create(sample.values.len * 4);
            try backend.begin();
            try backend.embed(region, matrix, 0, decoded);
            try backend.commit();
            for (decoded.floats()[0..sample.values.len], sample.values) |got, want| if (got != want) {
                std.debug.print("embed decode mismatch for encoding {d}: {d} vs {d}\n", .{ sample.encoding, got, want });
                return error.MetalDecodeMismatch;
            };
        }
    }
}

/// Split-K matvec: a 6,656-row matrix (the Muse row-poor geometry) through
/// the row-partial path at 2/4/8 splits, for every encoding with a split
/// body, against the F64 CPU reference at the same bound as the single-pass
/// kernel; the partials are summed in split order, so the difference is F32
/// rounding order alone. The merged path gets the same treatment: a
/// four-segment 8,704-row plain merge at 2/4 splits, each segment's rows
/// against the CPU.
pub fn checkSplitK(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const split_rows: usize = 6656;
    const columns: usize = 5120;
    const input = try alloc.alloc(f32, columns);
    defer alloc.free(input);
    for (input) |*x| x.* = random.float(f32) * 2 - 1;
    const split_expected = try alloc.alloc(f32, split_rows);
    defer alloc.free(split_expected);
    const split_decoded = try alloc.alloc(f32, columns);
    defer alloc.free(split_decoded);
    var checked: usize = 0;
    inline for (.{ "k-affine", "k-signed" }) |name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var seen: [256]bool = @splat(false);
        for (fixtures.value.rows) |sample| {
            if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
            seen[sample.encoding] = true;
            const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, split_rows, columns);
            defer alloc.free(region);
            const stride = region.len / split_rows;
            if (Backend.specializedMatvec(sample.encoding, 0, stride, 0) == null) continue;
            const kernel = Backend.specializedMatvec(sample.encoding, 0, stride, 0).?;
            if (Backend.matvecSplitKernel(kernel) == null) continue;
            const matrix: inference.cpu.Matrix = .{ .rows = split_rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
            const weights = try uploadBytes(b, region);
            const in_buf = try uploadBytes(b, std.mem.sliceAsBytes(input));
            const out_buf = try b.create(split_rows * 4);
            try inference.cpu.matvec(io, matrix, input, split_expected, split_decoded);
            for ([_]usize{ 2, 4, 8 }) |splits| {
                try b.begin();
                try b.matvecSplits(weights, matrix, in_buf, out_buf, splits);
                try b.commit();
                for (0..split_rows) |r| {
                    try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], split_decoded);
                    var mass: f64 = 0;
                    for (split_decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                    try expectClose("split-K matvec", out_buf.floats()[r], split_expected[r], @floatCast(mass * 4e-6 + 1e-6));
                }
                checked += 1;
            }
        }
    }
    if (checked == 0) return error.SpecializedPathNotSelected;
    // The merged q/k/v/gate shape: 4 Q4_K segments of 4,096 + 256 +
    // 256 + 4,096 rows.
    {
        const merge_rows = [_]usize{ 4096, 256, 256, 4096 };
        const total: usize = 8704;
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
            sample_bytes = sample.bytes;
            break;
        };
        const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, total, columns);
        defer alloc.free(region);
        const stride = region.len / total;
        const weights = try uploadBytes(b, region);
        const in_buf = try uploadBytes(b, std.mem.sliceAsBytes(input));
        const out = try b.create(total * 4);
        const merge_expected = try alloc.alloc(f32, total);
        defer alloc.free(merge_expected);
        var segs: [4]Backend.Segment = undefined;
        var start: usize = 0;
        for (merge_rows, 0..) |r, i| {
            segs[i] = .{
                .weights = weights.slice(start * stride, r * stride),
                .matrix = .{ .rows = r, .columns = columns, .encoding = 12, .bytes = region[start * stride ..][0 .. r * stride] },
                .output = out.slice(start * 4, r * 4),
            };
            inference.cpu.matvec(io, segs[i].matrix, input, merge_expected[start..][0..r], split_decoded) catch return error.InvalidShape;
            start += r;
        }
        for ([_]usize{ 2, 4 }) |splits| {
            try b.begin();
            try b.matvecSegmentsSplits(&segs, in_buf, .plain, splits);
            try b.commit();
            for (0..total) |r| {
                try inference.quant.row(12, region[r * stride ..][0..stride], split_decoded);
                var mass: f64 = 0;
                for (split_decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                try expectClose("split-K merged segments", out.floats()[r], merge_expected[r], @floatCast(mass * 4e-6 + 1e-6));
            }
        }
    }
}

/// The specialized encodings must actually take the specialized path when
/// aligned, and fall back when the weight range or input is not.
pub fn checkKernelSelection() !void {
    for ([_]u32{ 2, 12, 13, 14, 21, 23 }) |encoding| {
        if (Backend.specializedMatvec(encoding, 0, 2880, 0) == null) return error.SpecializedPathNotSelected;
        if (Backend.specializedMatvec(encoding, 1, 2880, 0) != null) return error.MisalignedWeightsAccepted;
        if (Backend.specializedMatmul(encoding, 0, 2880, 64) == null) return error.SpecializedPathNotSelected;
        if (Backend.specializedMatmul(encoding, 1, 2880, 64) != null) return error.MisalignedWeightsAccepted;
        if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 8).?).tokens != 8) return error.SmallTileNotSelected;
        if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 24).?).tokens != 8) return error.SmallTileNotSelected;
        if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 25).?).tokens != 32) return error.SmallTileNotSelected;
        if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 32).?).tokens != 32) return error.SmallTileNotSelected;
        if (Backend.matmulGeometry(Backend.specializedMatmul(encoding, 0, 2880, 33).?).tokens != 64) return error.LargeTileNotSelected;
        if (Backend.specializedMatvec(encoding, 0, 2880, 4) != null) return error.MisalignedInputAccepted;
    }
    if (Backend.specializedMatvec(21, 2, 110, 0) == null) return error.AlignmentRuleMismatch;
    if (Backend.specializedMatvec(21, 0, 111, 0) != null) return error.MisalignedWeightsAccepted;
    if (Backend.specializedMatvec(12, 8, 2880, 0) != null or Backend.specializedMatvec(23, 8, 2880, 0) == null or Backend.specializedMatvec(14, 2, 2880, 0) == null) return error.AlignmentRuleMismatch;
    // Q4_0: both kernels take any whole-block row (a 42-block row here), at 2-byte alignment.
    if (Backend.specializedMatvec(2, 0, 756, 0) == null or Backend.specializedMatmul(2, 0, 756, 64) == null or Backend.specializedMatvec(2, 2, 2880, 0) == null) return error.AlignmentRuleMismatch;
    // Q8_0: any whole-block row at 2-byte alignment (Inkling's 72-block row), none at an odd offset.
    if (Backend.specializedMatvec(8, 0, 72 * 34, 0) != .matvec_q8_0 or Backend.specializedMatvec(8, 1, 72 * 34, 0) != null) return error.AlignmentRuleMismatch;
    // Its tiles: the fragment tile to `small_chunk_tokens`, the generic one to 32, then 64×64.
    if (Backend.specializedTile(8, 0, 72 * 34, 8) != .matmul_q8_0_f2 or Backend.specializedTile(8, 0, 72 * 34, 32) != null or Backend.specializedTile(8, 0, 72 * 34, 256) != .matmul_q8_0) return error.AlignmentRuleMismatch;
    // F32 (16-byte) and BF16 (8-byte) have specialized matvecs and no specialized matmul tiles.
    if (Backend.specializedMatvec(0, 0, 4096, 0) != .matvec_f32 or Backend.specializedMatvec(0, 8, 4096, 0) != null or Backend.specializedMatmul(0, 0, 4096, 64) != null) return error.AlignmentRuleMismatch;
    if (Backend.specializedMatvec(30, 0, 4096, 0) != .matvec_bf16 or Backend.specializedMatvec(30, 4, 4096, 0) != null or Backend.specializedMatmul(30, 0, 4096, 64) != null) return error.AlignmentRuleMismatch;
    for ([_]u32{ 1, 20 }) |encoding| if (Backend.specializedMatvec(encoding, 0, 4096, 0) != null or Backend.specializedMatmul(encoding, 0, 4096, 64) != null) return error.GenericEncodingSpecialized;
}

/// A misaligned weight slice still computes correctly through the fallback:
/// the same Q4_K matrix copied 8 bytes into a larger buffer.
pub fn checkMisalignedFallback(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const rows = random_rows;
    const expected = try alloc.alloc(f32, rows);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, rows);
    defer alloc.free(actual);
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    var sample_bytes: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
        sample_bytes = sample.bytes;
        break;
    };
    const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, 12, rows, 1280);
    defer alloc.free(region);
    const shifted = try b.create(region.len + 16);
    @memcpy(shifted.host[8..][0..region.len], region);
    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = 1280, .encoding = 12, .bytes = region };
    const input = try alloc.alloc(f32, 1280);
    defer alloc.free(input);
    for (input) |*x| x.* = random.float(f32) * 2 - 1;
    const decoded = try alloc.alloc(f32, 1280);
    defer alloc.free(decoded);
    try inference.cpu.matvec(io, matrix, input, expected, decoded);
    try matvecOnce(b, matrix, shifted.slice(8, region.len), input, actual);
    const stride = region.len / rows;
    for (0..rows) |r| {
        try inference.quant.row(12, region[r * stride ..][0..stride], decoded);
        var mass: f64 = 0;
        for (decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
        try expectClose("misaligned fallback", actual[r], expected[r], @floatCast(mass * 4e-6 + 1e-6));
    }
}

/// Multi-row matvec: 2, 5, and 8 activation rows against the CPU matvec of
/// each row, every fixture encoding, specialized and generic. The multi-row
/// bodies decode weights in F32 exactly as the single-row matvec, so the
/// same relative-to-mass bound applies; the routing is pinned below.
pub fn checkMultiRow(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random) !void {
    const rows = random_rows;
    const expected = try alloc.alloc(f32, rows);
    defer alloc.free(expected);
    var rows_worst: check_stats.Worst = .{};
    for ([_]usize{ 2, 5, 8 }) |row_tokens| {
        for ([_]usize{ 704, 1280, 5120 }) |columns| {
            const activations = try b.create(row_tokens * columns * 4);
            for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
            const decoded = try alloc.alloc(f32, columns);
            defer alloc.free(decoded);
            inline for (.{ "simple", "k-affine", "k-signed", "iq", "codebook", "nvfp4" }) |name| {
                const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
                defer fixtures.deinit();
                var seen: [256]bool = @splat(false);
                for (fixtures.value.rows) |sample| {
                    if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                    if (columns % 256 != 0 and sample.encoding != 2) continue; // 704: Q4_0 alone
                    seen[sample.encoding] = true;
                    const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
                    defer alloc.free(region);
                    const stride = region.len / rows;
                    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                    const weights = try uploadBytes(b, region);
                    const out = try b.create(row_tokens * rows * 4);
                    for ([_]bool{ false, true }) |generic| {
                        b.generic_only = generic;
                        try b.begin();
                        try b.matvecRows(weights, matrix, activations, columns, out, rows, row_tokens);
                        try b.commit();
                        b.generic_only = false;
                        for (0..row_tokens) |t| {
                            const x = activations.floats()[t * columns ..][0..columns];
                            try inference.cpu.matvec(io, matrix, x, expected, decoded);
                            for (0..rows) |r| {
                                try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                                var mass: f64 = 0;
                                for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                                const got = out.floats()[t * rows + r];
                                const bound = @as(f64, mass * 4e-6 + 1e-6);
                                if (mass > 0) rows_worst.observe(@abs(@as(f64, got) - expected[r]) / mass);
                                expectClose(if (generic) "matvec rows (generic)" else "matvec rows", got, expected[r], @floatCast(bound)) catch |err| {
                                    std.debug.print("  encoding {d}, tokens {d}, row {d}\n", .{ sample.encoding, row_tokens, r });
                                    return err;
                                };
                            }
                        }
                    }
                }
            }
        }
    }
    std.debug.print("Multi-row matvec vs CPU (2/5/8 rows): worst |difference| / Σ|w·x| {e:.2} (bound 4e-6)\n", .{rows_worst.shown()});
    // Selection: `matmul` routes 2-row batches to the multi-row matvec,
    // 3-row ones for the K-quants only; one row, more rows, or the
    // end of the instantiated range stay on the tile
    // (`matvec_rows_max` is the kernel range, not the routing one).
    for ([_]u32{ 12, 13, 14, 23 }) |encoding| {
        const three = encoding != 23;
        if (Backend.usesMatvecRows(encoding, 1) or !Backend.usesMatvecRows(encoding, 2) or Backend.usesMatvecRows(encoding, 3) != three or
            Backend.usesMatvecRows(encoding, 4) or Backend.usesMatvecRows(encoding, Backend.matvec_rows_max)) return error.MatvecRowsSelection;
    }
    if (Backend.small_batch_rows != 3 or Backend.matvec_rows_max != 8) return error.MatvecRowsSelection;
    // Each encoding with a multi-row body selects the instantiation
    // of exactly its token count.
    for ([_]struct { u32, []const u8 }{ .{ 12, "q4_k" }, .{ 13, "q5_k" }, .{ 14, "q6_k" }, .{ 23, "iq4_xs" } }) |body| {
        for (2..Backend.matvec_rows_max + 1) |tokens| {
            var want: [32]u8 = undefined;
            const name = try std.fmt.bufPrint(&want, "matvec_rows_{s}_t{d}", .{ body[1], tokens });
            const kernel = Backend.specializedMatvecRows(body[0], tokens, 0, 4096, 0) orelse return error.MatvecRowsSelection;
            if (!std.mem.eql(u8, @tagName(kernel), name)) return error.MatvecRowsSelection;
        }
    }
    // One row is refused by the kernel itself, never silently served.
    const one_fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
    defer one_fixtures.deinit();
    var one_bytes: ?[]const u8 = null;
    for (one_fixtures.value.rows) |sample| if (sample.encoding == 12) {
        one_bytes = sample.bytes;
        break;
    };
    const one_region = try tiledMatrix(alloc, one_bytes orelse return error.FixtureMissing, 12, 8, 1280);
    defer alloc.free(one_region);
    const one_w = try uploadBytes(b, one_region);
    const one_x = try b.create(1280 * 4);
    const one_o = try b.create(8 * 4);
    if (b.matvecRows(one_w, .{ .rows = 8, .columns = 1280, .encoding = 12, .bytes = one_region }, one_x, 1280, one_o, 8, 1)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
}

/// Regression: Q4_K half subnormal scales must decode like the CPU.
pub fn checkSubnormalQ4K(b: *Backend) !void {
    var block: [144]u8 = @splat(0);
    block[0] = 1; // smallest positive half
    @memset(block[4..16], 1); // scale fields
    @memset(block[16..144], 0xff);
    var decoded: [256]f32 = undefined;
    try inference.quant.row(12, &block, &decoded);
    var input: [256]f32 = @splat(1);
    var actual: [1]f32 = undefined;
    try matvecOnce(b, .{ .columns = 256, .rows = 1, .encoding = 12, .bytes = &block }, try uploadBytes(b, &block), &input, &actual);
    var expected: f32 = 0;
    for (decoded) |value| expected += value;
    try expectClose("subnormal Q4_K", actual[0], expected, 1e-9);
}

/// Dense F32/F16 use the same dispatch geometry, including multiple rows.
pub fn checkDenseMatvec(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    for ([_]u32{ 0, 1 }) |encoding| {
        const width: usize = if (encoding == 0) 4 else 2;
        const region = try alloc.alloc(u8, 3 * 32 * width);
        defer alloc.free(region);
        for (0..96) |i| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) / 8;
            if (encoding == 0) std.mem.writeInt(u32, region[i * 4 ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, region[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little);
        }
        var x: [32]f32 = undefined;
        for (&x, 0..) |*value, i| value.* = @as(f32, @floatFromInt(i)) / 32;
        var expected_dense: [3]f32 = undefined;
        var actual_dense: [3]f32 = undefined;
        var row: [32]f32 = undefined;
        const matrix: inference.cpu.Matrix = .{ .rows = 3, .columns = 32, .encoding = encoding, .bytes = region };
        try inference.cpu.matvec(io, matrix, &x, &expected_dense, &row);
        try matvecOnce(b, matrix, try uploadBytes(b, region), &x, &actual_dense);
        for (expected_dense, actual_dense) |e, a| try expectClose("dense", a, e, 1e-6);
    }
}

/// The randomized wide rows (see `main.zig`): fixture blocks tiled into 35-row
/// matrices against the F64 CPU reference through the specialized and the
/// generic kernel. `only` restricts it to one encoding id
/// (`--wide-rows ID`, for kernel work).
pub fn checkWideRows(alloc: std.mem.Allocator, io: std.Io, b: *Backend, random: std.Random, only: ?u32) !void {
    const rows: usize = 35;
    const expected = try alloc.alloc(f32, rows);
    defer alloc.free(expected);
    const actual = try alloc.alloc(f32, rows);
    defer alloc.free(actual);
    var checked: usize = 0;
    for ([_]usize{ 704, 1280, 5120, 17408 }) |columns| {
        const input = try alloc.alloc(f32, columns);
        defer alloc.free(input);
        for (input) |*x| x.* = random.float(f32) * 2 - 1;
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        inline for (.{ "simple", "k-affine", "k-signed", "iq", "codebook", "nvfp4" }) |name| {
            const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
            defer fixtures.deinit();
            var seen: [256]bool = @splat(false);
            for (fixtures.value.rows) |sample| {
                if (sample.encoding >= seen.len or seen[sample.encoding]) continue;
                if (only) |id| if (sample.encoding != id) continue;
                if (columns % 256 != 0 and sample.encoding != 2) continue; // 704: Q4_0 alone
                seen[sample.encoding] = true;
                if (columns % 256 != 0 and Backend.specializedMatvec(sample.encoding, 0, columns / 32 * 18, 0) == null) return error.SpecializedPathNotSelected;
                // Codebook encodings run a second pass on seeded random
                // blocks: two fixture blocks reach few grid entries and
                // sign patterns.
                const passes: usize = if (comptime std.mem.eql(u8, name, "codebook")) 2 else 1;
                for (0..passes) |pass| {
                    const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
                    defer alloc.free(region);
                    if (pass == 1) randomCodebookBlocks(region, sample.encoding);
                    const stride = region.len / rows;
                    const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = region };
                    try inference.cpu.matvec(io, matrix, input, expected, decoded);
                    const weights = try uploadBytes(b, region);
                    for ([_]bool{ false, true }) |generic| {
                        b.generic_only = generic;
                        try matvecOnce(b, matrix, weights, input, actual);
                        for (0..rows) |r| {
                            try inference.quant.row(sample.encoding, region[r * stride ..][0..stride], decoded);
                            var mass: f64 = 0;
                            for (decoded, input) |w, x| mass += @abs(@as(f64, w) * x);
                            try expectClose(if (generic) "wide row (generic)" else "wide row", actual[r], expected[r], @floatCast(mass * 4e-6 + 1e-6));
                            checked += 1;
                        }
                    }
                    b.generic_only = false;
                }
            }
        }
    }
    if (checked == 0) {
        std.debug.print("wide rows: no fixture row has encoding {?d}\n", .{only});
        return error.NothingCompared;
    }
}

/// The dense encodings the quant fixtures lack (F32, F16, BF16: the vision
/// projectors, the 26B-A4B router, Laya) through matvec and every matmul
/// tile size, against the F64 CPU matvec per token row: 40 rows of random
/// weights by 1,280 and 5,120 columns. Bound as the fixture loops:
/// Σ|w·x|·4e-6 for F32 arithmetic, 2e-4 for half tiles.
pub fn checkDenseEncodings(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0xbf16);
    const random = prng.random();
    const rows: usize = 40;
    const token_counts = [_]usize{ 37, 20, 9, 1 };
    const padded = Backend.matmulPadded(37);
    var worst: check_stats.Worst = .{};
    for ([_]u32{ 0, 1, 30 }) |encoding| for ([_]usize{ 1280, 5120 }) |columns| {
        const width: usize = if (encoding == 0) 4 else 2;
        const region = try alloc.alloc(u8, rows * columns * width);
        defer alloc.free(region);
        for (0..rows * columns) |i| {
            const v = random.float(f32) * 2 - 1;
            switch (encoding) {
                0 => std.mem.writeInt(u32, region[i * 4 ..][0..4], @bitCast(v), .little),
                1 => std.mem.writeInt(u16, region[i * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
                else => std.mem.writeInt(u16, region[i * 2 ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little),
            }
        }
        const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = encoding, .bytes = region };
        const weights = try uploadBytes(b, region);
        const activations = try b.create(padded * columns * 4);
        for (activations.floats()) |*x| x.* = random.float(f32) * 2 - 1;
        const out = try b.create(padded * rows * 4);
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        const decoded = try alloc.alloc(f32, columns);
        defer alloc.free(decoded);
        const masses = try alloc.alloc(f64, rows);
        defer alloc.free(masses);
        for (token_counts) |tokens| {
            for (out.floats()) |*v| v.* = std.math.nan(f32);
            try b.begin();
            try b.matmul(weights, matrix, activations, columns, out, rows, tokens);
            try b.commit();
            const half = if (Backend.specializedMatmul(encoding, weights.offset, columns * width, tokens)) |k| Backend.matmulGeometry(k).half else false;
            for (0..tokens) |t| {
                const x = activations.floats()[t * columns ..][0..columns];
                try inference.cpu.matvec(io, matrix, x, expected, decoded);
                for (0..rows) |r| {
                    try inference.quant.row(encoding, region[r * columns * width ..][0 .. columns * width], decoded);
                    var mass: f64 = 0;
                    for (decoded, x) |w, xv| mass += @abs(@as(f64, w) * xv);
                    masses[r] = mass;
                    const got = out.floats()[t * rows + r];
                    if (mass > 0) worst.observe(@abs(@as(f64, got) - expected[r]) / mass);
                    expectClose("dense matmul token row", got, expected[r], @floatCast(mass * @as(f64, if (half) 2e-4 else 4e-6) + 1e-6)) catch |err| {
                        std.debug.print("  encoding {d}, columns {d}, tokens {d}, token {d}, row {d}\n", .{ encoding, columns, tokens, t, r });
                        return err;
                    };
                }
                if (tokens == 1) {
                    try matvecOnce(b, matrix, weights, x, decoded[0..rows]);
                    for (decoded[0..rows], expected, masses) |got, want, mass| {
                        expectClose("dense matvec", got, want, @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                            std.debug.print("  encoding {d}, columns {d}\n", .{ encoding, columns });
                            return err;
                        };
                    }
                }
            }
        }
    };
    std.debug.print("Dense F32/F16/BF16 matvec and matmul tiles vs CPU F64: worst |difference| / Σ|w·x| {e:.2}\n", .{worst.shown()});
}

/// NVFP4 (docs/engine/quantization.md). First every scale byte under every
/// code, 256 blocks: the GPU decoder (`embed`) bit for bit against the CPU,
/// and the specialized and generic matvec on one-hot inputs, exactly. Then
/// Inkling 2's expert projections: 128 experts of seeded random codes under
/// scales 2⁻³–2, gate-up 2,304 → 2,304 and down 1,152 → 2,304, eight slots a
/// token, through the gathered matvec (1, 2, and 9 tokens) and the gathered
/// tile (1, 2, 9, and 512), against the CPU matvec of each selected expert.
pub fn checkNvfp4(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    {
        var table: [256 * 36]u8 = undefined;
        for (0..256) |blk| {
            const block = table[blk * 36 ..][0..36];
            block[0..4].* = @splat(@intCast(blk));
            for (0..4) |s| for (0..8) |j| {
                block[4 + 8 * s + j] = @as(u8, @intCast(j)) | @as(u8, @intCast(j + 8)) << 4;
            };
        }
        const expected = try alloc.alloc(f32, 256 * 64);
        defer alloc.free(expected);
        try inference.quant.row(40, &table, expected);
        const weights = try uploadBytes(b, &table);
        const decoded = try b.create(expected.len * 4);
        try b.begin();
        try b.embed(weights, .{ .rows = 1, .columns = expected.len, .encoding = 40, .bytes = &table }, 0, decoded);
        try b.commit();
        for (decoded.floats()[0..expected.len], expected, 0..) |got, want, i| if (@as(u32, @bitCast(got)) != @as(u32, @bitCast(want))) {
            std.debug.print("NVFP4 decode, scale byte 0x{x:0>2} value {d}: {d} vs {d}\n", .{ i / 64, i % 64, got, want });
            return error.MetalDecodeMismatch;
        };
        const matrix: inference.cpu.Matrix = .{ .rows = 256, .columns = 64, .encoding = 40, .bytes = &table };
        if (Backend.specializedMatvec(40, 0, 36, 0) != .matvec_nvfp4) return error.SpecializedPathNotSelected;
        var input: [64]f32 = @splat(0);
        var output: [256]f32 = undefined;
        for ([_]bool{ false, true }) |generic| {
            b.generic_only = generic;
            for (0..64) |c| {
                input[c] = 1;
                try matvecOnce(b, matrix, weights, &input, &output);
                input[c] = 0;
                for (output, 0..) |got, r| if (got != expected[r * 64 + c]) {
                    std.debug.print("NVFP4 one-hot matvec ({s}), scale byte 0x{x:0>2} value {d}: {d} vs {d}\n", .{ if (generic) "generic" else "specialized", r, c, got, expected[r * 64 + c] });
                    return error.MetalDecodeMismatch;
                };
            }
        }
        b.generic_only = false;
    }

    const worst = try checkInklingExperts(alloc, io, b, 40, true);
    std.debug.print("NVFP4: 256 scale bytes x 16 codes bit-identical (decode) and exact (one-hot matvec); Inkling experts 128 x top 8, worst |difference| / sum|w*x|: matvec {e:.2}, tile {e:.2}\n", .{ worst[0], worst[1] });
}

/// Q8_0 on Inkling 2's shapes: the specialized matvec, the generic one
/// (`generic_only`), and a weight slice at an odd offset (which the generic
/// fallback takes) against the F64 CPU matvec, within 4e-6 · Σ|w·x| + 1e-6;
/// the 201,024-row head on every 97th row. Then the gathered experts, the
/// tile on half operands.
pub fn checkQ8_0(alloc: std.mem.Allocator, io: std.Io, b: *Backend) !void {
    var prng = std.Random.DefaultPrng.init(0x0808);
    const random = prng.random();
    const input = try alloc.alloc(f32, 3072);
    defer alloc.free(input);
    for (input) |*v| v.* = random.float(f32) * 2 - 1;
    const decoded = try alloc.alloc(f32, 3072);
    defer alloc.free(decoded);
    var worst: check_stats.Worst = .{};
    for ([_][2]usize{ .{ 3072, 2304 }, .{ 2304, 3072 }, .{ 1024, 2304 }, .{ 201024, 2304 } }) |shape| {
        const rows = shape[0];
        const columns = shape[1];
        const stride = columns / 32 * 34;
        // One spare byte ahead of the matrix: the slice at offset 1 is misaligned.
        const backing = try b.create(rows * stride + 1);
        randomBlocks(random, backing.host[1..][0 .. rows * stride], 8);
        const region = backing.host[1..][0 .. rows * stride];
        const matrix: inference.cpu.Matrix = .{ .rows = rows, .columns = columns, .encoding = 8, .bytes = region };
        const expected = try alloc.alloc(f32, rows);
        defer alloc.free(expected);
        try inference.cpu.matvec(io, matrix, input[0..columns], expected, decoded[0..columns]);
        const aligned = try uploadBytes(b, region);
        const got = try alloc.alloc(f32, rows);
        defer alloc.free(got);
        const Path = struct { name: []const u8, generic: bool, weights: Buffer };
        for ([_]Path{
            .{ .name = "Q8_0 specialized matvec", .generic = false, .weights = aligned },
            .{ .name = "Q8_0 generic matvec", .generic = true, .weights = aligned },
            .{ .name = "Q8_0 matvec at an odd offset", .generic = false, .weights = backing.slice(1, rows * stride) },
        }) |path| {
            b.generic_only = path.generic;
            defer b.generic_only = false;
            try matvecOnce(b, matrix, path.weights, input[0..columns], got);
            var r: usize = 0;
            while (r < rows) : (r += if (rows > 4096) 97 else 1) {
                try inference.quant.row(8, region[r * stride ..][0..stride], decoded[0..columns]);
                var mass: f64 = 0;
                for (decoded[0..columns], input[0..columns]) |w, x| mass += @abs(@as(f64, w) * x);
                worst.observe(@abs(@as(f64, got[r]) - expected[r]) / mass);
                expectClose(path.name, got[r], expected[r], @floatCast(mass * 4e-6 + 1e-6)) catch |err| {
                    std.debug.print("  {d}x{d}, row {d}\n", .{ rows, columns, r });
                    return err;
                };
            }
        }
    }
    const experts = try checkInklingExperts(alloc, io, b, 8, true);
    std.debug.print("Q8_0 on Inkling's shapes (3072x2304, 2304x3072, 1024x2304, 201024x2304), specialized, generic, odd offset: worst |difference| / sum|w*x| {e:.2}; experts 128 x top 8: matvec {e:.2}, tile {e:.2}\n", .{ worst.shown(), experts[0], experts[1] });
}

/// Records a merge, or checks that the backend declined it exactly when a
/// segment's specialized kernel is one `mergeDeclined` names (nothing is
/// recorded then). Returns whether the merge was recorded.
fn mergeOrDecline(b: *Backend, segments: []const Backend.Segment, input: Buffer, mode: Backend.SegmentMode) !bool {
    var expect_decline = false;
    if (!b.generic_only) for (segments) |s| {
        const kernel = Backend.specializedMatvec(s.matrix.encoding, s.weights.offset, s.matrix.bytes.len / s.matrix.rows, input.offset) orelse continue;
        expect_decline = expect_decline or Backend.mergeDeclined(kernel);
    };
    b.matvecSegments(segments, input, mode) catch |err| switch (err) {
        error.MergeDeclined => return if (expect_decline) false else error.UnexpectedMergeDecline,
        else => return err,
    };
    return if (expect_decline) error.MissingMergeDecline else true;
}

/// Merging must preserve each standalone reduction, including heterogeneous
/// encodings and the generic alignment fallback. Packed outputs also exercise
/// multiple byte offsets into one binding, as used by DeltaNet and KV state.
pub fn checkSegments(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const columns = 1280;
    const rows = 48;
    const input = try b.create(columns * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 23)) / 23 - 0.5;
    const packed_output = try b.create(24 * rows * 4); // one slice per fixture encoding
    var list: std.ArrayList(Backend.Segment) = .empty;
    defer list.deinit(alloc);
    inline for (.{ "simple", "k-affine", "k-signed", "iq", "codebook", "nvfp4" }) |name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        var seen: [256]bool = @splat(false);
        for (fixtures.value.rows) |sample| {
            if (seen[sample.encoding]) continue;
            seen[sample.encoding] = true;
            const region = try tiledMatrix(alloc, sample.bytes, sample.encoding, rows, columns);
            defer alloc.free(region);
            const weights = try uploadBytes(b, region);
            try list.append(alloc, .{ .weights = weights, .matrix = .{ .rows = rows, .columns = columns, .encoding = sample.encoding, .bytes = weights.host[0..region.len] }, .output = packed_output.slice(list.items.len * rows * 4, rows * 4) });
        }
    }
    const expected = try b.create(rows * 4);
    const second = try b.create(rows * 4);
    for ([_]bool{ false, true }) |generic| {
        b.generic_only = generic;
        for (list.items, 0..) |s, i| {
            const next = list.items[(i + 1) % list.items.len];
            const third = list.items[(i + 2) % list.items.len];
            const fourth = list.items[(i + 3) % list.items.len];
            try b.begin();
            try b.matvec(s.weights, s.matrix, input, expected);
            const merged = try mergeOrDecline(b, &.{ s, next, third, fourth }, input, .plain);
            try b.commit();
            if (merged) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedMatvecMismatch;
            var up = next;
            up.output = s.output;
            try b.begin();
            try b.matvec(next.weights, next.matrix, input, second);
            try b.siluMul(expected, second, rows);
            const silu = try mergeOrDecline(b, &.{ s, up }, input, .silu_mul_pair);
            try b.commit();
            if (silu) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedSiluMismatch;
            try b.begin();
            try b.matvec(s.weights, s.matrix, input, expected);
            try b.matvec(next.weights, next.matrix, input, second);
            try b.geluMul(expected, second, rows);
            const gelu = try mergeOrDecline(b, &.{ s, up }, input, .gelu_mul_pair);
            try b.commit();
            if (gelu) for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedGeluMismatch;
        }
    }
    b.generic_only = false;
    // Misaligned specialized weights must use the identical generic arithmetic.
    var s = list.items[0];
    for (list.items) |item| if (item.matrix.encoding == 12) {
        s = item;
        break;
    };
    const unaligned = try b.create(s.matrix.bytes.len + 8);
    @memcpy(unaligned.host[8..][0..s.matrix.bytes.len], s.matrix.bytes);
    s.weights = unaligned.slice(8, s.matrix.bytes.len);
    try b.begin();
    try b.matvec(s.weights, s.matrix, input, expected);
    try b.matvecSegments(&.{s}, input, .plain);
    try b.commit();
    for (s.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedAlignmentMismatch;
    // Plain mode accepts non-16-multiple row counts (e.g. 24-row sink projections).
    {
        var tail = s;
        const row_stride = s.matrix.bytes.len / s.matrix.rows;
        tail.matrix.rows = 24;
        tail.matrix.bytes = s.matrix.bytes[0 .. 24 * row_stride];
        tail.weights = s.weights.slice(0, tail.matrix.bytes.len);
        try b.begin();
        try b.matvec(tail.weights, tail.matrix, input, expected.slice(0, 24 * 4));
        try b.matvecSegments(&.{tail}, input, .plain);
        try b.commit();
        for (tail.output.floats()[0..24], expected.floats()[0..24]) |got, want| if (got != want) return error.MergedMatvecMismatch;
    }
    // Rejections happen before recording work, so no begin/commit is required.
    var bad = s;
    bad.matrix.rows = 40;
    bad.matrix.bytes = s.matrix.bytes[0 .. 40 * (s.matrix.bytes.len / s.matrix.rows)];
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ bad, bad }, input, .silu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, s }, input, .plain));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{s}, input, .silu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{s}, input, .gelu_mul_pair));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{}, input, .plain));
    bad = s;
    bad.output = input;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{bad}, input, .plain));
    bad = s;
    bad.output.len = 4;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{bad}, input, .plain));
    bad = s;
    bad.matrix.columns += 16;
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, bad }, input, .plain));
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&.{ s, s, s, s, s }, input, .plain));
    // Four independent weights and outputs exceed the six non-input bindings.
    var too_many = [4]Backend.Segment{ list.items[0], list.items[1], list.items[2], list.items[3] };
    for (&too_many) |*entry| entry.output = try b.create(rows * 4);
    try std.testing.expectError(error.InvalidShape, b.matvecSegments(&too_many, input, .plain));
    // Three independent outputs use all seven data slots (attention layout).
    var three = [3]Backend.Segment{ list.items[0], list.items[1], list.items[2] };
    for (&three) |*entry| entry.output = try b.create(rows * 4);
    var diagnostic: [8192]u8 = @splat(0);
    try b.enableProfiling(16, &diagnostic);
    try b.begin();
    try b.matvecSegments(&three, input, .plain);
    try b.commit();
    const total = b.profile.?.totals.get(.{ .kernel = .matvec_segments, .encoding = null, .rows = 3 * rows, .columns = columns }) orelse return error.ProfileKeyMissing;
    const expected_bytes = three[0].matrix.bytes.len + three[1].matrix.bytes.len + three[2].matrix.bytes.len;
    if (total.dispatches != 1 or total.bytes != expected_bytes) return error.ProfileTotalsMismatch;
    for (three) |entry| {
        try b.begin();
        try b.matvec(entry.weights, entry.matrix, input, expected);
        try b.commit();
        for (entry.output.floats()[0..rows], expected.floats()[0..rows]) |got, want| if (got != want) return error.MergedMatvecMismatch;
    }
}

/// The row gather on a value-head regrouping (48 heads of 128,
/// tiled `rep * 16 + nk` to grouped `nk * 3 + rep`) over strided rows,
/// exact, plus the overlap and map-size refusals.
pub fn checkGatherRows(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const width: usize = 128;
    const groups: usize = 48;
    const rows: usize = 3;
    const in_stride = groups * width + 64;
    const out_stride = groups * width + 128;
    var map: [48]u32 = undefined;
    for (&map, 0..) |*m, g| m.* = @intCast((g % 3) * 16 + g / 3);
    const src = try alloc.alloc(f32, rows * in_stride);
    defer alloc.free(src);
    for (src, 0..) |*x, i| x.* = @floatFromInt(i);
    const src_buffer = try upload(b, src);
    const dst_buffer = try b.create(rows * out_stride * 4);
    @memset(dst_buffer.floats(), -1);
    const map_buffer = try uploadBytes(b, std.mem.sliceAsBytes(&map));
    try b.begin();
    try b.gatherRows(dst_buffer, src_buffer, map_buffer, width, groups, rows, in_stride, out_stride);
    try b.commit();
    for (0..rows) |r| for (0..out_stride) |c| {
        const got = dst_buffer.floats()[r * out_stride + c];
        const want: f32 = if (c < groups * width) src[r * in_stride + map[c / width] * width + c % width] else -1;
        if (got != want) {
            std.debug.print("gather rows: row {d} column {d} got {d} want {d}\n", .{ r, c, got, want });
            return error.MetalMismatch;
        }
    };
    if (b.gatherRows(src_buffer, src_buffer, map_buffer, width, groups, rows, in_stride, in_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.gatherRows(dst_buffer, src_buffer, map_buffer.slice(0, 47 * 4), width, groups, rows, in_stride, out_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    if (b.gatherRows(dst_buffer, src_buffer, map_buffer, width, groups, rows, groups * width - 1, out_stride)) |_| return error.ExpectedInvalidShape else |err| if (err != error.InvalidShape) return err;
    std.debug.print("row gather on the 48-head regrouping over strided rows: exact; overlap, short map, and short stride refused\n", .{});
}

/// `--matvec-bench [ENCODING [SHAPE]]`: achieved weight bandwidth of the matvec kernels on
/// model-shaped matrices (GPU busy time per dispatch, one dispatch per command
/// buffer with `repeats` dispatches; best and mean over `rounds`), one encoding
/// when named (a full run heats the GPU progressively), and only the shapes
/// whose name contains SHAPE when given. A measurement aid for kernel work, not
/// an acceptance benchmark: it isolates one kernel from the token schedule.
pub fn matvecBench(alloc: std.mem.Allocator, only: ?[]const u8, only_shape: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 69632, .columns = 5120, .name = "69632x5120 (4 ffn_gate)" },
        .{ .rows = 20480, .columns = 17408, .name = "20480x17408 (4 ffn_down)" },
        .{ .rows = 248320, .columns = 5120, .name = "248320x5120 (output)" },
        // Actual down-projection geometry: fewer groups than the tiled cases.
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (ffn_down)" },
        // Muse Glimmer's row-poor shapes; the split sweep is
        // `--matvec-split`.
        .{ .rows = 6656, .columns = 19968, .name = "6656x19968 (muse ffn_down)" },
        .{ .rows = 6656, .columns = 4096, .name = "6656x4096 (muse attn_out)" },
        .{ .rows = 39936, .columns = 6656, .name = "39936x6656 (muse ffn_gate)" },
        .{ .rows = 202048, .columns = 6656, .name = "202048x6656 (muse head)" },
        // Inkling 2's eight selected experts as one dense matrix of the
        // same bytes: gate-up (2,304 columns) and down (1,152).
        .{ .rows = 18432, .columns = 2304, .name = "18432x2304 (inkling 8 gate_up)" },
        .{ .rows = 18432, .columns = 1152, .name = "18432x1152 (inkling 8 down)" },
        // Inkling 2's Q8_0 projections and head.
        .{ .rows = 3072, .columns = 2304, .name = "3072x2304 (inkling attn_q)" },
        .{ .rows = 2304, .columns = 3072, .name = "2304x3072 (inkling attn_out)" },
        .{ .rows = 1024, .columns = 2304, .name = "1024x2304 (inkling attn_k)" },
        .{ .rows = 201024, .columns = 2304, .name = "201024x2304 (inkling head)" },
    };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 18, .fixture = "codebook", .name = "IQ3_XXS" },
        .{ .id = 40, .fixture = "nvfp4", .name = "NVFP4" },
        .{ .id = 8, .fixture = "simple", .name = "Q8_0" },
    };
    const rounds = 5; // measured command buffers
    // One weight buffer for every case: fresh multi-GB buffers made timings swing
    // with driver residency work rather than kernel speed.
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(19968 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(248320 * 4);
    std.debug.print("{s:<8} {s:<26} {s:>9} {s:>8} {s:>9} {s:>9}  rounds (GB/s)\n", .{ "encoding", "shape", "MB", "path", "best", "mean" });
    inline for (.{ "k-affine", "k-signed", "iq", "simple", "codebook", "nvfp4" }) |fixture_name| {
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/" ++ fixture_name ++ ".json"), .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        for (encodings) |enc| {
            if (!std.mem.eql(u8, enc.fixture, fixture_name)) continue;
            if (only) |name| if (!std.mem.eql(u8, name, enc.name)) continue;
            var sample_bytes: ?[]const u8 = null;
            for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
                sample_bytes = sample.bytes;
                break;
            };
            const bytes = sample_bytes orelse return error.FixtureMissing;
            for (shapes) |shape| {
                if (only_shape) |name| if (std.mem.indexOf(u8, shape.name, name) == null) continue;
                // A shape whose columns are not whole blocks of the encoding does not apply to it.
                if (shape.columns % (inference.encoding.layout(enc.id) orelse return error.UnknownEncoding).elements_per_block != 0) continue;
                // Small matrices need longer batches to avoid measuring clock ramp-up.
                const repeats: usize = if (shape.rows < 8192) 64 else 8;
                const region = try tiledMatrixRows(alloc, bytes, enc.id, shape.rows, shape.columns);
                defer alloc.free(region);
                if (randomizable(enc.id)) randomCodebookBlocks(region, enc.id);
                @memcpy(weights.host[0..region.len], region);
                const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
                for ([_]bool{ false, true }) |generic| {
                    b.generic_only = generic;
                    // Back-to-back dispatches in one command buffer keep the GPU
                    // clocked as it is inside a token; isolated dispatches measure
                    // low-power ramp-up instead of the kernel.
                    const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
                    var best: f64 = 0;
                    var total: f64 = 0;
                    var samples: [rounds]f64 = undefined;
                    for (0..rounds + 2) |i| {
                        if (i == 1) {
                            var label: [96]u8 = undefined;
                            try captureCase(b, try std.fmt.bufPrint(&label, "matvec-{s}-{s}-{s}", .{ enc.name, shape.name, if (generic) "generic" else "block" }));
                        }
                        const before = b.gpuSeconds();
                        try b.begin();
                        for (0..repeats) |_| try b.matvec(weights, matrix, input, output);
                        try b.commit();
                        const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                        if (i < 2) continue; // warm-up
                        samples[i - 2] = rate;
                        best = @max(best, rate);
                        total += rate;
                    }
                    std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, shape.name, mb, if (generic) "generic" else "block", best, total / rounds });
                    for (samples) |r| std.debug.print(" {d:.0}", .{r});
                    std.debug.print("\n", .{});
                }
                // The gate shape also runs as the gate+up pair of a decode
                // step: merged (`matvecSegments`, SiLU pair mode) unless the
                // backend declines the merge, and as two standalone matvecs
                // and `siluMul` (the models' fallback), on two 17,408-row
                // halves of the same weights.
                if (shape.rows == 69632) {
                    b.generic_only = false;
                    const half_rows = 17408;
                    const stride = region.len / shape.rows;
                    const half_bytes = half_rows * stride;
                    const out = output.slice(0, half_rows * 4);
                    const up_out = output.slice(half_rows * 4, half_rows * 4);
                    const gate: Backend.Segment = .{ .weights = weights.slice(0, half_bytes), .matrix = .{ .rows = half_rows, .columns = shape.columns, .encoding = enc.id, .bytes = region[0..half_bytes] }, .output = out };
                    const up: Backend.Segment = .{ .weights = weights.slice(half_bytes, half_bytes), .matrix = .{ .rows = half_rows, .columns = shape.columns, .encoding = enc.id, .bytes = region[half_bytes .. 2 * half_bytes] }, .output = out };
                    const mb = @as(f64, @floatFromInt(2 * half_bytes)) / 1e6;
                    for ([_]bool{ true, false }) |merged| {
                        if (merged) {
                            try b.begin();
                            const declined = if (b.matvecSegments(&.{ gate, up }, input, .silu_mul_pair)) |_| false else |err| switch (err) {
                                error.MergeDeclined => true,
                                else => return err,
                            };
                            try b.commit();
                            if (declined) {
                                std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8}  declined\n", .{ enc.name, "34816x5120 (gate+up)", mb, "merged" });
                                continue;
                            }
                        }
                        var best: f64 = 0;
                        var total: f64 = 0;
                        var samples: [rounds]f64 = undefined;
                        for (0..rounds + 2) |i| {
                            if (i == 1) {
                                var label: [96]u8 = undefined;
                                try captureCase(b, try std.fmt.bufPrint(&label, "matvec-{s}-34816x5120 (gate+up)-{s}", .{ enc.name, if (merged) "merged" else "unmerged" }));
                            }
                            const before = b.gpuSeconds();
                            try b.begin();
                            for (0..repeats) |_| if (merged) {
                                try b.matvecSegments(&.{ gate, up }, input, .silu_mul_pair);
                            } else {
                                try b.matvec(gate.weights, gate.matrix, input, out);
                                try b.matvec(up.weights, up.matrix, input, up_out);
                                try b.siluMul(out, up_out, half_rows);
                            };
                            try b.commit();
                            const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                            if (i < 2) continue; // warm-up
                            samples[i - 2] = rate;
                            best = @max(best, rate);
                            total += rate;
                        }
                        std.debug.print("{s:<8} {s:<26} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, "34816x5120 (gate+up)", mb, if (merged) "merged" else "unmerged", best, total / rounds });
                        for (samples) |r| std.debug.print(" {d:.0}", .{r});
                        std.debug.print("\n", .{});
                    }
                }
            }
        }
    }
    b.generic_only = false;
}

/// `--matvec-split [ENCODING]`: the bounded split-K sweep that measured the
/// split path behind the single pass — the two row-poor Muse shapes, the Qwen down-projection geometry,
/// and the four-segment merged projection — at 1 (the single-pass control),
/// 2, 4, and 8 splits, for Q4_K and Q5_K, the encodings with a split body.
/// `--matvec-bench` measures the same kernels whole; this one stays on the
/// shapes the decision needed. Same methodology: back-to-back dispatches in
/// one command buffer, `repeats` per buffer by the clock policy above, best
/// and mean of three measured rounds after two warm-ups.
pub fn matvecSplitBench(alloc: std.mem.Allocator, only: ?[]const u8) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const shapes = [_]Shape{
        .{ .rows = 6656, .columns = 19968, .name = "6656x19968 (muse ffn_down)" },
        .{ .rows = 6656, .columns = 4096, .name = "6656x4096 (muse attn_out)" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408 (qwen ffn_down)" },
    };
    const encodings = [_]struct { id: u32, name: []const u8 }{
        .{ .id = 12, .name = "Q4_K" },
        .{ .id = 13, .name = "Q5_K" },
    };
    if (only) |name| {
        var known = false;
        for (encodings) |enc| known = known or std.mem.eql(u8, name, enc.name);
        if (!known) return error.UnknownEncoding;
    }
    var max_bytes: usize = 0;
    for (encodings) |enc| for (shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    const input = try b.create(19968 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(6656 * 4);
    const rounds = 3; // measured command buffers
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/k-affine.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    std.debug.print("{s:<8} {s:<28} {s:>9} {s:>8} {s:>9} {s:>9}  rounds (GB/s)\n", .{ "encoding", "shape", "MB", "path", "best", "mean" });
    for (encodings) |enc| {
        if (only) |name| if (!std.mem.eql(u8, name, enc.name)) continue;
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == enc.id) {
            sample_bytes = sample.bytes;
            break;
        };
        const bytes = sample_bytes orelse return error.FixtureMissing;
        for (shapes) |shape| {
            const region = try tiledMatrixRows(alloc, bytes, enc.id, shape.rows, shape.columns);
            defer alloc.free(region);
            @memcpy(weights.host[0..region.len], region);
            const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = enc.id, .bytes = region };
            const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
            const repeats: usize = if (shape.rows < 8192) 64 else 8;
            for ([_]usize{ 1, 2, 4, 8 }) |splits| {
                var best: f64 = 0;
                var total: f64 = 0;
                var samples: [rounds]f64 = undefined;
                for (0..rounds + 2) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| try b.matvecSplits(weights, matrix, input, output, splits);
                    try b.commit();
                    const rate = mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(repeats)));
                    if (i < 2) continue; // warm-up
                    samples[i - 2] = rate;
                    best = @max(best, rate);
                    total += rate;
                }
                var label_buf: [8]u8 = undefined;
                const label = std.fmt.bufPrint(&label_buf, "split{d}", .{splits}) catch unreachable;
                std.debug.print("{s:<8} {s:<28} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ enc.name, shape.name, mb, label, best, total / rounds });
                for (samples) |r| std.debug.print(" {d:.0}", .{r});
                std.debug.print("\n", .{});
            }
        }
    }
    // The merged projection (Muse's q/k/v/gate: 4,096 + 256 + 256 + 4,096
    // Q4_K rows over 6,656 columns, plain mode). The split applies to the
    // whole merge; 1 forces the single-pass control through the same entry.
    if (only == null or std.mem.eql(u8, only orelse "", "Q4_K")) {
        const seg_rows = [_]usize{ 4096, 256, 256, 4096 };
        const columns: usize = 6656;
        const total: usize = 8704;
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == 12) {
            sample_bytes = sample.bytes;
            break;
        };
        const region = try tiledMatrixRows(alloc, sample_bytes orelse return error.FixtureMissing, 12, total, columns);
        defer alloc.free(region);
        const stride = region.len / total;
        const seg_weights = try uploadBytes(b, region);
        const seg_out = try b.create(total * 4);
        var segs: [4]Backend.Segment = undefined;
        var start: usize = 0;
        for (seg_rows, 0..) |r, i| {
            segs[i] = .{
                .weights = seg_weights.slice(start * stride, r * stride),
                .matrix = .{ .rows = r, .columns = columns, .encoding = 12, .bytes = region[start * stride ..][0 .. r * stride] },
                .output = seg_out.slice(start * 4, r * 4),
            };
            start += r;
        }
        const seg_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
        for ([_]usize{ 1, 2, 4, 8 }) |splits| {
            var best: f64 = 0;
            var total_rate: f64 = 0;
            var samples: [rounds]f64 = undefined;
            const reps: usize = 8;
            for (0..rounds + 2) |i| {
                const before = b.gpuSeconds();
                try b.begin();
                for (0..reps) |_| try b.matvecSegmentsSplits(&segs, input, .plain, splits);
                try b.commit();
                const rate = seg_mb / 1e3 / ((b.gpuSeconds() - before) / @as(f64, @floatFromInt(reps)));
                if (i < 2) continue; // warm-up
                samples[i - 2] = rate;
                best = @max(best, rate);
                total_rate += rate;
            }
            var label_buf: [8]u8 = undefined;
            const label = std.fmt.bufPrint(&label_buf, "split{d}", .{splits}) catch unreachable;
            std.debug.print("{s:<8} {s:<28} {d:>9.1} {s:>8} {d:>9.1} {d:>9.1} ", .{ "Q4_K", "8704x6656 (muse qkvg seg)", seg_mb, label, best, total_rate / rounds });
            for (samples) |r| std.debug.print(" {d:.0}", .{r});
            std.debug.print("\n", .{});
        }
    }
}

/// `--matvec-rows-bench [max_rows] [head]`: the multi-row matvec against the
/// 16×8 tile on the two FFN shapes at 1..`max_rows` token rows (default 8),
/// the sweep that settles `small_batch_rows` and `usesMatvecRows`. The 248,320-row head shape is
/// added only when a second argument is given, and only for the encodings with
/// a specialized multi-row body. Each path runs in one command buffer of
/// `repeats` dispatches; reports GPU ms per dispatch and GB/s of weight bytes
/// (both paths read the weights once at this size). A measurement aid.
pub fn matvecRowsBench(alloc: std.mem.Allocator, max_rows: usize, with_head: bool) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, name: []const u8 };
    const ffn_shapes = [_]Shape{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408" },
    };
    const head_shape: Shape = .{ .rows = 248320, .columns = 5120, .name = "248320x5120" };
    const encodings = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
    };
    const rounds = 3;
    const repeats: usize = 16;
    var max_bytes: usize = 0;
    for (encodings) |enc| for (ffn_shapes) |shape| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        max_bytes = @max(max_bytes, shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    if (with_head) for (encodings) |enc| {
        const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
        const stride = (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block;
        if (Backend.specializedMatvecRows(enc.id, 2, 0, stride, 0) == null) continue;
        max_bytes = @max(max_bytes, head_shape.rows * (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block);
    };
    const weights = try b.create(max_bytes);
    // `matmul` validates and writes against `matmulPadded` rows, so the shared
    // activation buffers are padded even though `matvecRows` reads only `tokens`.
    const input = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(max_rows) * (if (with_head) head_shape.rows else 17408) * 4);
    std.debug.print("{s:<8} {s:<13} {s:>5} {s:>10} {s:>8} {s:>10} {s:>8} {s:>10} {s:>8}  ms/dispatch, GB/s ({d} rounds, {d}/round)\n", .{ "encoding", "shape", "rows", "16x8 ms", "16x8 GB/s", "frag ms", "frag GB/s", "rows ms", "rows GB/s", rounds, repeats });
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
            const layout = inference.encoding.layout(enc.id) orelse return error.UnknownEncoding;
            const head_stride = (head_shape.columns / layout.elements_per_block) * layout.bytes_per_block;
            const specialized = Backend.specializedMatvecRows(enc.id, 2, 0, head_stride, 0) != null;
            for (ffn_shapes) |shape| try matvecRowsShape(alloc, b, enc.name, enc.id, bytes, shape, max_rows, rounds, repeats, weights, input, output);
            if (with_head and specialized) try matvecRowsShape(alloc, b, enc.name, enc.id, bytes, head_shape, max_rows, rounds, repeats, weights, input, output);
        }
    }
    std.debug.print("The multi-row path reads the weights once for all rows; the tile reads them once per 8-row token tile (one tile here).\n", .{});
}

/// `--matvec-rows-bench <max_rows> gemma|inkling`: Gemma 4's dense
/// projections (Q4_0, both files' shapes, and the 26B-A4B's F32 router) or
/// Inkling 2 Mini's Q8_0 ones (the head included) at 1..`max_rows` rows,
/// three ways: what `matmul` routes today (the fragment
/// tile), R decode matvecs, one per row, and the generic multi-row matvec.
/// GPU ms per projection and GB/s of weight bytes; minimum of three command
/// buffers of 16 after a warm-up. A measurement aid.
pub fn denseRowsBench(alloc: std.mem.Allocator, max_rows: usize, inkling: bool) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Shape = struct { rows: usize, columns: usize, encoding: u32, name: []const u8 };
    const inkling_shapes = [_]Shape{
        .{ .rows = 3072, .columns = 2304, .encoding = 8, .name = "ink 3072x2304" },
        .{ .rows = 2304, .columns = 3072, .encoding = 8, .name = "ink 2304x3072" },
        .{ .rows = 1024, .columns = 2304, .encoding = 8, .name = "ink 1024x2304" },
        .{ .rows = 384, .columns = 2304, .encoding = 8, .name = "ink 384x2304" },
        .{ .rows = 9216, .columns = 2304, .encoding = 8, .name = "ink 9216x2304" },
        .{ .rows = 201024, .columns = 2304, .encoding = 8, .name = "ink head" },
    };
    const gemma_shapes = [_]Shape{
        .{ .rows = 2112, .columns = 2816, .encoding = 2, .name = "26b 2112x2816" },
        .{ .rows = 2816, .columns = 2112, .encoding = 2, .name = "26b 2816x2112" },
        .{ .rows = 4096, .columns = 2816, .encoding = 2, .name = "26b 4096x2816" },
        .{ .rows = 2816, .columns = 4096, .encoding = 2, .name = "26b 2816x4096" },
        .{ .rows = 2048, .columns = 2816, .encoding = 2, .name = "26b 2048x2816" },
        .{ .rows = 8192, .columns = 2816, .encoding = 2, .name = "26b 8192x2816" },
        .{ .rows = 2816, .columns = 8192, .encoding = 2, .name = "26b 2816x8192" },
        .{ .rows = 128, .columns = 2816, .encoding = 0, .name = "26b router F32" },
        .{ .rows = 10240, .columns = 2560, .encoding = 2, .name = "e4b 10240x2560" },
        .{ .rows = 2560, .columns = 10240, .encoding = 2, .name = "e4b 2560x10240" },
        .{ .rows = 2048, .columns = 2560, .encoding = 2, .name = "e4b 2048x2560" },
        .{ .rows = 2560, .columns = 2048, .encoding = 2, .name = "e4b 2560x2048" },
    };
    const shapes: []const Shape = if (inkling) &inkling_shapes else &gemma_shapes;
    const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, @embedFile("../../src/core/quant/fixtures/simple.json"), .{ .ignore_unknown_fields = true });
    defer fixtures.deinit();
    const quant_encoding: u32 = if (inkling) 8 else 2;
    var quant_sample: ?[]const u8 = null;
    for (fixtures.value.rows) |sample| if (sample.encoding == quant_encoding) {
        quant_sample = sample.bytes;
        break;
    };
    const sample = quant_sample orelse return error.FixtureMissing;
    var max_bytes: usize = 0;
    var max_dim: usize = 0;
    for (shapes) |shape| {
        const bytes = if (shape.encoding == 0) shape.rows * shape.columns * 4 else blk: {
            const layout = inference.encoding.layout(shape.encoding) orelse return error.UnknownEncoding;
            break :blk shape.rows * (shape.columns / layout.elements_per_block) * layout.bytes_per_block;
        };
        max_bytes = @max(max_bytes, bytes);
        max_dim = @max(max_dim, shape.rows, shape.columns);
    }
    var prng = std.Random.DefaultPrng.init(0x6e3a);
    const random = prng.random();
    const weights = try b.create(max_bytes);
    const input = try b.create(Backend.matmulPadded(max_rows) * max_dim * 4);
    for (input.floats()) |*x| x.* = random.float(f32) * 2 - 1;
    const output = try b.create(Backend.matmulPadded(max_rows) * max_dim * 4);
    const rounds = 3;
    const repeats: usize = 16;
    std.debug.print("{s:<16} {s:>4} {s:>9} {s:>8} {s:>9} {s:>8} {s:>9} {s:>8}  ms per projection, GB/s of weights ({d} rounds of {d})\n", .{ "shape", "rows", "matmul ms", "GB/s", "R mv ms", "GB/s", "rows ms", "GB/s", rounds, repeats });
    for (shapes) |shape| {
        const region = if (shape.encoding == 0) blk: {
            const raw = try alloc.alloc(u8, shape.rows * shape.columns * 4);
            for (std.mem.bytesAsSlice(f32, raw)) |*v| v.* = (random.float(f32) * 2 - 1) * 0.05;
            break :blk raw;
        } else try tiledMatrix(alloc, sample, shape.encoding, shape.rows, shape.columns);
        defer alloc.free(region);
        @memcpy(weights.host[0..region.len], region);
        const w = weights.slice(0, region.len);
        const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = shape.encoding, .bytes = region };
        const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
        for (1..max_rows + 1) |tokens| {
            var best: [3]f64 = @splat(std.math.nan(f64));
            for (0..3) |path| {
                if (path == 2 and tokens < 2) continue;
                for (0..rounds + 1) |i| {
                    const before = b.gpuSeconds();
                    try b.begin();
                    for (0..repeats) |_| switch (path) {
                        0 => try b.matmul(w, matrix, input, shape.columns, output, shape.rows, tokens),
                        1 => for (0..tokens) |t| try b.matvec(w, matrix, input.slice(t * shape.columns * 4, shape.columns * 4), output.slice(t * shape.rows * 4, shape.rows * 4)),
                        else => try b.matvecRows(w, matrix, input, shape.columns, output, shape.rows, tokens),
                    };
                    try b.commit();
                    const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
                    if (i == 0) continue;
                    best[path] = if (i == 1) ms else @min(best[path], ms);
                }
            }
            std.debug.print("{s:<16} {d:>4}", .{ shape.name, tokens });
            for (best) |ms| {
                if (std.math.isNan(ms)) std.debug.print(" {s:>9} {s:>8}", .{ "—", "—" }) else std.debug.print(" {d:>9.3} {d:>8.1}", .{ ms, mb / ms });
            }
            std.debug.print("\n", .{});
        }
    }
}

/// The DSpark drafter's two kernels against `dspark.mixTaps` and
/// `dspark.markovStep` on random rows, with the bias the op adds.
pub fn checkDspark(alloc: std.mem.Allocator) !void {
    const dspark = inference.models.dspark;
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    var prng = std.Random.DefaultPrng.init(0xd5a7);
    const random = prng.random();
    const width = 96;
    const rows = 5;
    const stride = dspark.taps * width + 8;
    const input = try b.create(rows * stride * 4);
    const mix = try b.create(dspark.taps * 4);
    const output = try b.create(rows * width * 4);
    for (input.floats()) |*v| v.* = random.float(f32) * 4 - 2;
    for (mix.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    try b.begin();
    try b.dsparkMix(input, mix, output, rows, width, dspark.taps, stride, width);
    try b.commit();
    var worst: check_stats.Worst = .{};
    var expected: [width]f32 = undefined;
    for (0..rows) |r| {
        var features: [dspark.taps * width]f32 = undefined;
        @memcpy(&features, input.floats()[r * stride ..][0 .. dspark.taps * width]);
        dspark.mixTaps(&features, mix.floats()[0..dspark.taps], &expected);
        for (output.floats()[r * width ..][0..width], expected) |got, want| worst.observe(@abs(got - want));
    }
    const rank = dspark.markov_rank;
    const joint = try b.create(dspark.joint_output * 4);
    const bias = try b.create(dspark.joint_output * 4);
    const state = try b.create(rank * 4);
    const markov = try b.create(rank * 4);
    for (joint.floats()) |*v| v.* = random.float(f32) * 12 - 6;
    for (bias.floats()) |*v| v.* = random.float(f32) - 0.5;
    for (state.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    var want_state: [rank]f32 = undefined;
    @memcpy(&want_state, state.floats()[0..rank]);
    var want_markov: [rank]f32 = undefined;
    var biased: [dspark.joint_output]f32 = undefined;
    for (&biased, joint.floats()[0..dspark.joint_output], bias.floats()[0..dspark.joint_output]) |*o, j, x| o.* = j + x;
    dspark.markovStep(&biased, &want_state, &want_markov);
    try b.begin();
    try b.dsparkMarkov(joint, bias, state, markov, rank);
    try b.commit();
    if (common.inject_nan) markov.floats()[3] = std.math.nan(f32);
    for (state.floats()[0..rank], want_state) |got, want| worst.observe(@abs(got - want));
    for (markov.floats()[0..rank], want_markov) |got, want| worst.observe(@abs(got - want));
    if (!worst.within(1e-5)) {
        std.debug.print("dspark_mix / dspark_markov: max abs {e} (bound 1e-5)\n", .{worst.shown()});
        return error.MetalMismatch;
    }
    std.debug.print("DSpark tap mix and Markov step vs CPU: max abs {e:.3} (bound 1e-5)\n", .{worst.shown()});
}

/// Q8_0's fragment tile, called by name, against the CPU matvec of each
/// token row, 1-24 tokens; weights are rounded to half in the tile, so the
/// bound is relative to the products' mass.
pub fn checkQ8FragmentTile(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    var prng = std.Random.DefaultPrng.init(0xdf1a5);
    const random = prng.random();
    const rows_q8: usize = 40;
    const columns: usize = 1024;
    const stride = columns / 32 * 34;
    const bytes = try alloc.alloc(u8, rows_q8 * stride);
    defer alloc.free(bytes);
    for (0..rows_q8 * columns / 32) |block| {
        const at = bytes[block * 34 ..][0..34];
        std.mem.writeInt(u16, at[0..2], @bitCast(@as(f16, @floatCast(random.float(f32) * 0.02 + 0.001))), .little);
        for (at[2..]) |*q| q.* = random.int(u8);
    }
    const weights_q8 = try b.create(bytes.len);
    @memcpy(weights_q8.host[0..bytes.len], bytes);
    const matrix: inference.cpu.Matrix = .{ .rows = rows_q8, .columns = columns, .encoding = 8, .bytes = bytes };
    const tokens_max = 24;
    const x = try b.create(Backend.matmulPadded(tokens_max) * columns * 4);
    for (x.floats()) |*v| v.* = random.float(f32) * 2 - 1;
    const y = try b.create(Backend.matmulPadded(tokens_max) * rows_q8 * 4);
    const want = try alloc.alloc(f32, rows_q8);
    defer alloc.free(want);
    const row_scratch = try alloc.alloc(f32, inference.cpu.matvecScratch(columns));
    defer alloc.free(row_scratch);
    const decoded = try alloc.alloc(f32, columns);
    defer alloc.free(decoded);
    var worst_q8: check_stats.Worst = .{};
    for (1..tokens_max + 1) |tokens| {
        try b.begin();
        try b.matmulKernel(.matmul_q8_0_f2, weights_q8, matrix, x, columns, y, rows_q8, tokens);
        try b.commit();
        for (0..tokens) |t| {
            const xt = x.floats()[t * columns ..][0..columns];
            for (0..rows_q8) |r| {
                try inference.quant.row(8, bytes[r * stride ..][0..stride], decoded);
                var sum: f64 = 0;
                var mass: f64 = 0;
                for (decoded, xt) |w, v| {
                    sum += @as(f64, w) * v;
                    mass += @abs(@as(f64, w) * v);
                }
                worst_q8.observe(@abs(y.floats()[t * rows_q8 + r] - sum) / (mass + 1e-6));
            }
        }
    }
    if (!worst_q8.within(2e-4)) return error.MetalMismatch;
    std.debug.print("Q8_0 fragment tile vs CPU on 1-24 tokens: worst |difference| / mass {e:.3} (bound 2e-4, half weights)\n", .{worst_q8.shown()});
}

/// The `simdgroup_matrix` lane layout the register-fragment tiles assume:
/// lane l holds (row, col) and (row, col + 1), row = (l/4 & 4) + (l/2 % 4),
/// col = 2·((l/4 & 2) + l % 2).
pub fn checkFragmentLayout(alloc: std.mem.Allocator) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const out = try b.create(64 * 4);
    for (out.floats()) |*v| v.* = std.math.nan(f32);
    try b.begin();
    try b.fragmentLayout(out);
    try b.commit();
    for (0..32) |lane| {
        const row = ((lane >> 2) & 4) + ((lane >> 1) & 3);
        const col = (((lane >> 2) & 2) + (lane & 1)) * 2;
        for (0..2) |i| {
            const got = out.floats()[8 * row + col + i];
            if (got != @as(f32, @floatFromInt(2 * lane + i))) {
                std.debug.print("fragment layout: lane {d} element {d} expected at ({d}, {d}), found {d}\n", .{ lane, i, row, col + i, got });
                return error.MetalMismatch;
            }
        }
    }
    std.debug.print("simdgroup_matrix lane layout: as the fragment tiles assume\n", .{});
}

/// `--matvec-rows-bench <max_rows> frag`: the register-fragment tiles
/// against the 16×8 tile on the two FFN shapes at 1..`max_rows` token rows,
/// GPU ms per dispatch and GB/s of weight bytes (minimum of three command
/// buffers of 16 dispatches after a warm-up). A measurement aid.
pub fn fragBench(alloc: std.mem.Allocator, max_rows: usize) !void {
    var backend = try openBackend(alloc);
    defer backend.deinit();
    const b = &backend;
    const Kernel = inference.metal.Kernel;
    const shapes = [_]struct { rows: usize, columns: usize, name: []const u8 }{
        .{ .rows = 17408, .columns = 5120, .name = "17408x5120" },
        .{ .rows = 5120, .columns = 17408, .name = "5120x17408" },
    };
    const cases = [_]struct { id: u32, fixture: []const u8, name: []const u8 }{
        .{ .id = 12, .fixture = "k-affine", .name = "Q4_K" },
        .{ .id = 13, .fixture = "k-affine", .name = "Q5_K" },
        .{ .id = 14, .fixture = "k-signed", .name = "Q6_K" },
        .{ .id = 23, .fixture = "iq", .name = "IQ4_XS" },
        .{ .id = 21, .fixture = "iq", .name = "IQ3_S" },
        .{ .id = 2, .fixture = "simple", .name = "Q4_0" },
        .{ .id = 20, .fixture = "simple", .name = "IQ4_NL" },
    };
    const weights = try b.create(17408 * 5120);
    const input = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (input.floats(), 0..) |*x, i| x.* = @as(f32, @floatFromInt(i % 13)) / 13 - 0.5;
    const output = try b.create(Backend.matmulPadded(max_rows) * 17408 * 4);
    for (cases) |case| {
        const json = if (std.mem.eql(u8, case.fixture, "k-affine")) @embedFile("../../src/core/quant/fixtures/k-affine.json") else if (std.mem.eql(u8, case.fixture, "k-signed")) @embedFile("../../src/core/quant/fixtures/k-signed.json") else if (std.mem.eql(u8, case.fixture, "iq")) @embedFile("../../src/core/quant/fixtures/iq.json") else @embedFile("../../src/core/quant/fixtures/simple.json");
        const fixtures = try std.json.parseFromSlice(QuantFixture, alloc, json, .{ .ignore_unknown_fields = true });
        defer fixtures.deinit();
        const frag = Backend.specializedMatmulFrag(case.id, 0, 0, 1) orelse return error.UnknownEncoding;
        const kernels: []const Kernel = &.{frag};
        var sample_bytes: ?[]const u8 = null;
        for (fixtures.value.rows) |sample| if (sample.encoding == case.id) {
            sample_bytes = sample.bytes;
            break;
        };
        for (shapes) |shape| {
            const region = try tiledMatrix(alloc, sample_bytes orelse return error.FixtureMissing, case.id, shape.rows, shape.columns);
            defer alloc.free(region);
            @memcpy(weights.host[0..region.len], region);
            const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = case.id, .bytes = region };
            const mb = @as(f64, @floatFromInt(region.len)) / 1e6;
            for (1..max_rows + 1) |tokens| {
                std.debug.print("{s:<7} {s:<11} {d:>2}", .{ case.name, shape.name, tokens });
                for (0..kernels.len + 1) |v| {
                    var best: f64 = std.math.inf(f64);
                    const label = if (v == 0) "tile" else @tagName(kernels[v - 1])["matmul_".len..];
                    for (0..4) |round| {
                        if (round == 0) {
                            var name: [96]u8 = undefined;
                            try captureCase(b, try std.fmt.bufPrint(&name, "frag-{s}-{s}-t{d}-{s}", .{ case.name, shape.name, tokens, label }));
                        }
                        const before = b.gpuSeconds();
                        try b.begin();
                        for (0..16) |_| if (v == 0)
                            try b.matmulTile(weights, matrix, input, shape.columns, output, shape.rows, tokens)
                        else
                            try b.matmulKernel(kernels[v - 1], weights, matrix, input, shape.columns, output, shape.rows, tokens);
                        try b.commit();
                        if (round > 0) best = @min(best, (b.gpuSeconds() - before) * 1e3 / 16);
                    }
                    std.debug.print("  {s} {d:.3} ms {d:.1}", .{ label, best, mb / best });
                }
                std.debug.print("\n", .{});
            }
        }
    }
}

fn captureRows(b: *Backend, path: []const u8, encoding: []const u8, shape: []const u8, tokens: usize) !void {
    var label: [96]u8 = undefined;
    try captureCase(b, try std.fmt.bufPrint(&label, "rows-{s}-{s}-t{d}-{s}", .{ encoding, shape, tokens, path }));
}

fn matvecRowsShape(alloc: std.mem.Allocator, b: *Backend, name: []const u8, encoding: u32, bytes: []const u8, shape: anytype, max_rows: usize, rounds: usize, repeats: usize, weights: Buffer, input: Buffer, output: Buffer) !void {
    const region = try tiledMatrix(alloc, bytes, encoding, shape.rows, shape.columns);
    defer alloc.free(region);
    @memcpy(weights.host[0..region.len], region);
    const matrix: inference.cpu.Matrix = .{ .rows = shape.rows, .columns = shape.columns, .encoding = encoding, .bytes = region };
    const bytes_mb = @as(f64, @floatFromInt(region.len)) / 1e6;
    for (1..max_rows + 1) |tokens| {
        var tile_ms: f64 = std.math.inf(f64);
        for (0..rounds + 1) |i| {
            if (i == 0) try captureRows(b, "tile", name, shape.name, tokens);
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matmulTile(weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            tile_ms = @min(tile_ms, ms);
        }
        // The fragment tile, what `matmul` runs for a 4–8-row verify batch.
        var frag_ms: f64 = std.math.nan(f64);
        if (Backend.specializedMatmulFrag(encoding, weights.offset, region.len / shape.rows, tokens)) |kernel| for (0..rounds + 1) |i| {
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matmulKernel(kernel, weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            frag_ms = if (i == 1) ms else @min(frag_ms, ms);
        };
        var rows_ms: f64 = std.math.nan(f64);
        if (tokens >= 2) for (0..rounds + 1) |i| {
            if (i == 0) try captureRows(b, "rows", name, shape.name, tokens);
            const before = b.gpuSeconds();
            try b.begin();
            for (0..repeats) |_| try b.matvecRows(weights, matrix, input, shape.columns, output, shape.rows, tokens);
            try b.commit();
            const ms = (b.gpuSeconds() - before) * 1e3 / @as(f64, @floatFromInt(repeats));
            if (i == 0) continue;
            rows_ms = if (i == 1) ms else @min(rows_ms, ms);
        };
        std.debug.print("{s:<8} {s:<13} {d:>5} {d:>10.2} {d:>8.1} ", .{ name, shape.name, tokens, tile_ms, bytes_mb / tile_ms });
        if (std.math.isNan(frag_ms)) std.debug.print("{s:>10} {s:>8} ", .{ "—", "—" }) else std.debug.print("{d:>10.2} {d:>8.1} ", .{ frag_ms, bytes_mb / frag_ms });
        if (tokens >= 2) std.debug.print("{d:>10.2} {d:>8.1}\n", .{ rows_ms, bytes_mb / rows_ms }) else std.debug.print("{s:>10} {s:>8}\n", .{ "—", "—" });
    }
}
