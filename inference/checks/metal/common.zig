//! What the Metal fixture check's op files share: the backend and fixture
//! types, the upload and comparison helpers, the matrices tiled or randomized
//! from the pinned quant fixtures, and the two switches `main.zig` reads from
//! the environment (`capture_match`, `inject_nan`). Every comparison here
//! fails with `error.MetalMismatch`; nothing loosens a caller's bound.
const std = @import("std");
const inference = @import("inference");

pub const Backend = inference.metal.Backend;
pub const Buffer = inference.metal.Buffer;

/// One pinned quant fixture file: encoded rows and the CPU decoder's values.
pub const QuantFixture = struct { rows: []const struct { encoding: u32, bytes: []const u8, values: []const f32 } };

pub fn openBackend(alloc: std.mem.Allocator) !Backend {
    var diagnostic: [8192]u8 = @splat(0);
    return Backend.init(alloc, &diagnostic) catch |err| {
        std.debug.print("{s}\n", .{std.mem.sliceTo(&diagnostic, 0)});
        return err;
    };
}

pub fn expectClose(name: []const u8, got: f32, want: f32, tolerance: f32) !void {
    if (!(@abs(got - want) <= tolerance)) {
        std.debug.print("{s}: got {d} want {d} tolerance {d}\n", .{ name, got, want, tolerance });
        return error.MetalMismatch;
    }
}

pub fn upload(b: *Backend, values: []const f32) !Buffer {
    const buffer = try b.create(values.len * 4);
    @memcpy(buffer.floats(), values);
    return buffer;
}
pub fn uploadBytes(b: *Backend, bytes: []const u8) !Buffer {
    const buffer = try b.create(bytes.len);
    @memcpy(buffer.host[0..bytes.len], bytes);
    return buffer;
}
/// One-shot matvec through the recording API; used by the fixture loops.
pub fn matvecOnce(b: *Backend, matrix: inference.cpu.Matrix, weights: Buffer, input: []const f32, output: []f32) !void {
    const in = try upload(b, input);
    const out = try b.create(output.len * 4);
    try b.begin();
    try b.matvec(weights, matrix, in, out);
    try b.commit();
    @memcpy(output, out.floats()[0..output.len]);
}

/// Tiles fixture blocks of `encoding` into a `rows` x `columns` matrix so the
/// bytes are valid encoded data; caller frees the result.
pub fn tiledMatrix(alloc: std.mem.Allocator, sample_bytes: []const u8, encoding: u32, rows: usize, columns: usize) ![]u8 {
    const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
    const block_bytes = layout.bytes_per_block;
    const blocks_per_fixture = sample_bytes.len / block_bytes;
    if (columns % layout.elements_per_block != 0) return error.FixtureNotTileable;
    const repeats = columns / layout.elements_per_block;
    const stride = block_bytes * repeats;
    const region = try alloc.alloc(u8, stride * rows);
    for (0..rows) |r| for (0..repeats) |t| {
        const block = (r * 3 + t) % blocks_per_fixture;
        @memcpy(region[r * stride + t * block_bytes ..][0..block_bytes], sample_bytes[block * block_bytes ..][0..block_bytes]);
    };
    return region;
}

/// `tiledMatrix` for the bench paths: row 0 carries the fixture blocks in
/// order and every later row copies it, because those paths never compare
/// values. The exact `(r*3+t)` walk above costs one `@memcpy` per block per
/// row — millions of calls and minutes of host time on the multi-GB shapes.
/// Caller frees the result.
pub fn tiledMatrixRows(alloc: std.mem.Allocator, sample_bytes: []const u8, encoding: u32, rows: usize, columns: usize) ![]u8 {
    const layout = inference.encoding.layout(encoding) orelse return error.UnknownEncoding;
    const block_bytes = layout.bytes_per_block;
    const blocks_per_fixture = sample_bytes.len / block_bytes;
    if (columns % layout.elements_per_block != 0) return error.FixtureNotTileable;
    const repeats = columns / layout.elements_per_block;
    const stride = block_bytes * repeats;
    const region = try alloc.alloc(u8, stride * rows);
    errdefer alloc.free(region);
    for (0..repeats) |t| {
        const block = t % blocks_per_fixture;
        @memcpy(region[t * block_bytes ..][0..block_bytes], sample_bytes[block * block_bytes ..][0..block_bytes]);
    }
    for (1..rows) |r| @memcpy(region[r * stride ..][0..stride], region[0..stride]);
    return region;
}

/// Rewrites the F16 block scales of every block in a tiled region to 2^-6 so
/// decoded weights stay O(1..16): the pinned fixtures carry extreme scales
/// (decoded values up to ~1e7) to pin the decoders, which would overflow the
/// half operands of the matmul tiles. The CPU reference reads the same
/// bytes, so the comparison stays exact. Positions are format facts
/// (dequant.metal header): Q4_K/Q5_K d and dmin at 0/2, Q6_K d at 208,
/// IQ3_S, IQ4_XS, Q4_0, IQ4_NL, and Q8_0 d at 0.
pub fn tameScales(region: []u8, encoding: u32) void {
    const layout = inference.encoding.layout(encoding) orelse return;
    const positions: []const usize = switch (encoding) {
        12, 13 => &.{ 0, 2 },
        14 => &.{208},
        2, 8, 20, 21, 23 => &.{0},
        else => return,
    };
    var offset: usize = 0;
    while (offset + layout.bytes_per_block <= region.len) : (offset += layout.bytes_per_block) {
        for (positions) |at| std.mem.writeInt(u16, region[offset + at ..][0..2], 0x2400, .little);
    }
}

/// Whether `randomCodebookBlocks` serves the encoding: the grid encodings
/// (IQ3_XXS, IQ3_S).
pub fn randomizable(encoding: u32) bool {
    return switch (encoding) {
        18, 21 => true,
        else => false,
    };
}
/// Fills a region of codebook-encoded blocks (see `randomizable`) with
/// seeded random bytes and F16 scales of 2^-6: every index is
/// in range, and the codebook reads spread over the table as a real
/// tensor's do, where the two tiled fixture blocks would reuse a few
/// entries and flatter a `constant` table.
pub fn randomCodebookBlocks(region: []u8, encoding: u32) void {
    var prng: std.Random.DefaultPrng = .init(encoding);
    prng.random().bytes(region);
    const layout = inference.encoding.layout(encoding) orelse return;
    var offset: usize = 0;
    while (offset + layout.bytes_per_block <= region.len) : (offset += layout.bytes_per_block) {
        std.mem.writeInt(u16, region[offset..][0..2], 0x2400, .little);
    }
}

/// Random blocks of `encoding` with scales that keep every product inside a
/// half: NVFP4 scale bytes 2⁻³–2, Q8_0 F16 scales 2⁻⁸–2⁻⁵.
pub fn randomBlocks(random: std.Random, region: []u8, encoding: u32) void {
    random.bytes(region);
    const layout = inference.encoding.layout(encoding).?;
    var at: usize = 0;
    while (at + layout.bytes_per_block <= region.len) : (at += layout.bytes_per_block) switch (encoding) {
        40 => for (region[at..][0..4]) |*scale| {
            scale.* = 0x20 + random.uintLessThan(u8, 0x20);
        },
        8 => std.mem.writeInt(u16, region[at..][0..2], @bitCast(@as(f16, @floatCast(std.math.ldexp(@as(f32, 1) + random.float(f32), -8 - @as(i32, random.uintLessThan(u8, 3)))))), .little),
        else => {},
    };
}

/// `NUCLIS_CAPTURE=<substring>`: the benchmarks record the last warm-up
/// command buffer of every case whose label contains it into
/// `.zig-cache/trace/kernels/<label>.gputrace`, for Xcode's counters. The
/// directory must exist and the process needs `MTL_CAPTURE_ENABLED=1`;
/// `make bench-* CAPTURE=…` provides both. Set once by `main` before any check.
pub var capture_match: ?[]const u8 = null;

/// `NUCLIS_CHECK_INJECT_NAN=1`: a self-test of the comparisons, which poisons
/// one element of the DFlash2 convolution's output; the run must then fail.
/// Set once by `main` before any check.
pub var inject_nan = false;

/// Opens a capture for the next command buffer when `label` matches.
pub fn captureCase(b: *Backend, label: []const u8) !void {
    const match = capture_match orelse return;
    if (std.mem.indexOf(u8, label, match) == null) return;
    // File names without spaces or parentheses: "5120x17408 (ffn_down)"
    // becomes "5120x17408-ffn_down".
    var name: [128]u8 = undefined;
    var n: usize = 0;
    for (label) |c| switch (c) {
        '(', ')' => {},
        ' ', '/' => {
            if (n == name.len) return error.NoSpaceLeft;
            name[n] = '-';
            n += 1;
        },
        else => {
            if (n == name.len) return error.NoSpaceLeft;
            name[n] = c;
            n += 1;
        },
    };
    var path_buffer: [256]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&path_buffer, ".zig-cache/trace/kernels/{s}.gputrace", .{name[0..n]}, 0);
    var diagnostic: [512]u8 = @splat(0);
    b.captureNext(path, &diagnostic) catch |err| {
        std.debug.print("capture {s}: {s}\n", .{ path, std.mem.sliceTo(&diagnostic, 0) });
        return err;
    };
    std.debug.print("capturing {s}\n", .{path});
}
