//! Small CPU reference decoders for little-endian GGUF rows.
//!
//! Layout inspection establishes byte ranges; this module reconstructs values.
//! It allocates nothing and retains no references. Decode bounded rows into
//! caller-owned scratch, rather than expanding a whole model to floating point.
//! Block layouts are facts of the GGML storage formats; this implementation is
//! independent and verified against pinned fixtures. The IQ4_NL value table and
//! the IQ3_S codebook are format constants; see THIRD_PARTY_NOTICES.md. Q4_0
//! shares IQ4_NL's 18-byte block and nibble order with a linear code
//! (`q - 8`) in place of the table; Q5_0 and Q5_1 add a fifth bit per value
//! from a 32-bit plane (`d * (q - 16)`, `d * q + m`). IQ3_XXS indexes its
//! codebook in `iq-codebooks.zig`. NVFP4 (id 40) is four UE4M3 scales over
//! 16-value sub-blocks of E2M1 codes (docs/engine/quantization.md). Q2_K has
//! a layout but no decoder: no graph reads it.
const std = @import("std");
const encoding = @import("../tensor/encoding.zig");
const iq3_grid = @import("iq3-grid.zig").values;
const codebooks = @import("iq-codebooks.zig");

pub const Error = error{ UnsupportedTensorEncoding, InvalidRowLength, InvalidByteLength };

/// Decode one nonempty contiguous row. `output.len` is its element count and
/// must contain whole storage blocks; `bytes` must be exactly that row's size.
/// Both slices are borrowed only for this call and must not overlap. Unaligned
/// source bytes are supported. All validation happens before writing output.
/// IEEE infinities/NaNs are preserved or propagated, not silently sanitized;
/// successful decoding validates storage, not the fitness of model weights.
pub fn row(id: u32, bytes: []const u8, output: []f32) Error!void {
    try validateRow(id, bytes.len, output.len);
    const layout = encoding.layout(id).?;
    const elements = layout.elements_per_block;
    const block_bytes = layout.bytes_per_block;

    var offset: usize = 0;
    var out: usize = 0;
    while (offset < bytes.len) : ({
        offset += block_bytes;
        out += elements;
    }) {
        const block = bytes[offset..][0..block_bytes];
        switch (id) {
            0 => output[out] = @bitCast(std.mem.readInt(u32, block[0..4], .little)),
            1 => output[out] = half(block[0..2]),
            2 => {
                const scale = half(block[0..2]);
                // IQ4_NL's byte order (low nibbles first half-row, high nibbles
                // second) with the code itself as the value, biased by eight.
                for (block[2..], 0..) |encoded, j| {
                    output[out + j] = scale * @as(f32, @floatFromInt(@as(i32, encoded & 15) - 8));
                    output[out + j + 16] = scale * @as(f32, @floatFromInt(@as(i32, encoded >> 4) - 8));
                }
            },
            6 => fiveBlock(false, block, output[out..][0..32]),
            7 => fiveBlock(true, block, output[out..][0..32]),
            8 => {
                const scale = half(block[0..2]);
                const codes: @Vector(32, i8) = @bitCast(block[2..34].*);
                output[out..][0..32].* = @as(@Vector(32, f32), @splat(scale)) * @as(@Vector(32, f32), @floatFromInt(codes));
            },
            11 => q3Block(block, output[out..][0..256]),
            12 => kBlock(false, block, output[out..][0..256]),
            13 => kBlock(true, block, output[out..][0..256]),
            14 => q6Block(block, output[out..][0..256]),
            18 => iq3XxsBlock(block, output[out..][0..256]),
            20 => {
                const scale = half(block[0..2]);
                // Low nibbles are the first half-row, high nibbles the second;
                // adjacent nibbles in a byte do not represent adjacent values.
                for (block[2..], 0..) |encoded, j| {
                    output[out + j] = scale * @as(f32, @floatFromInt(iq4_values[encoded & 15]));
                    output[out + j + 16] = scale * @as(f32, @floatFromInt(iq4_values[encoded >> 4]));
                }
            },
            21 => iq3Block(block, output[out..][0..256]),
            23 => iq4XsBlock(block, output[out..][0..256]),
            // BF16 is the high half of an IEEE single: widen, never round.
            30 => output[out] = @bitCast(@as(u32, std.mem.readInt(u16, block[0..2], .little)) << 16),
            40 => nvfp4Block(block, output[out..][0..64]),
            else => unreachable, // The supported IDs were checked above.
        }
    }
}

/// Check storage lengths without reading or writing buffers. Numerical callers
/// can validate a whole matrix before beginning work; supported encoding and
/// block-size rules remain centralized in the quantization module.
pub fn validateRow(id: u32, byte_count: usize, element_count: usize) Error!void {
    switch (id) {
        0, 1, 2, 6, 7, 8, 11, 12, 13, 14, 18, 20, 21, 23, 30, 40 => {},
        else => return error.UnsupportedTensorEncoding,
    }
    const layout = encoding.layout(id).?;
    const elements = layout.elements_per_block;
    const block_bytes = layout.bytes_per_block;
    if (element_count == 0 or element_count % elements != 0) return error.InvalidRowLength;
    // Compare quotients rather than multiplying a caller-controlled length.
    if (byte_count % block_bytes != 0 or byte_count / block_bytes != element_count / elements)
        return error.InvalidByteLength;
}

/// Q5_0 (`offset` false: `d * (q - 16)`) and Q5_1 (`d * q + m`): Q4_0's
/// nibble order, each code completed by its bit of the 32-bit plane `qh`
/// (bit j for value j, so the high nibbles take bits 16..31).
fn fiveBlock(comptime offset: bool, block: []const u8, output: *[32]f32) void {
    const d = half(block[0..2]);
    const m: f32 = if (offset) half(block[2..4]) else 0;
    const plane_at: usize = if (offset) 4 else 2;
    const qh = std.mem.readInt(u32, block[plane_at..][0..4], .little);
    for (block[plane_at + 4 ..][0..16], 0..) |encoded, j| {
        const shift: u5 = @intCast(j);
        const low: i32 = (encoded & 15) | @as(i32, @intCast((qh >> shift) & 1)) << 4;
        const high: i32 = (encoded >> 4) | @as(i32, @intCast((qh >> (shift + 16)) & 1)) << 4;
        if (offset) {
            output[j] = d * @as(f32, @floatFromInt(low)) + m;
            output[j + 16] = d * @as(f32, @floatFromInt(high)) + m;
        } else {
            output[j] = d * @as(f32, @floatFromInt(low - 16));
            output[j + 16] = d * @as(f32, @floatFromInt(high - 16));
        }
    }
}

/// Q4_K and Q5_K share eight affine groups of 32 values. `fifth_bit` is
/// compile-time because storage offsets differ, while their scale math agrees.
/// The caller has already validated the complete block and output sizes.
fn kBlock(comptime fifth_bit: bool, block: []const u8, output: []f32) void {
    const d = half(block[0..2]);
    const dmin = half(block[2..4]);
    const scales = block[4..16];
    const low = block[if (fifth_bit) 48 else 16..];
    for (0..8) |group| {
        // The first four groups use the low six bits of separate bytes.
        // Later groups split each coefficient across a nibble and two high bits.
        const scale = if (group < 4) scales[group] & 63 else (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
        const minimum = if (group < 4) scales[group + 4] & 63 else (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        const multiplier = d * @as(f32, @floatFromInt(scale));
        const offset = dmin * @as(f32, @floatFromInt(minimum));
        for (0..32) |column| {
            const byte = low[group / 2 * 32 + column];
            var value = if (group % 2 == 0) byte & 15 else byte >> 4;
            if (fifth_bit) {
                // Each of the 32 high-bit bytes supplies one bit to each group.
                const shift: u3 = @intCast(group);
                value |= ((block[16 + column] >> shift) & 1) << 4;
            }
            output[group * 32 + column] = multiplier * @as(f32, @floatFromInt(value)) - offset;
        }
    }
}

/// Q3_K stores biased six-bit scales and an inverted sign bit for each code.
/// Index individual bytes rather than aliasing packed data as host-endian words.
fn q3Block(block: []const u8, output: []f32) void {
    const d = half(block[108..110]);
    const scales = block[96..108];
    for (0..16) |group| {
        const nibble = if (group < 8) scales[group] & 15 else scales[group - 8] >> 4;
        const scale_shift: u3 = @intCast(2 * (group / 4));
        const upper = (scales[8 + group % 4] >> scale_shift) & 3;
        const scale = @as(i16, nibble | (upper << 4)) - 32;
        const multiplier = d * @as(f32, @floatFromInt(scale));
        for (0..16) |column| {
            const i = group * 16 + column;
            const low_shift: u3 = @intCast(2 * ((i % 128) / 32));
            const low = (block[32 + (i / 128) * 32 + i % 32] >> low_shift) & 3;
            const sign_shift: u3 = @intCast(i / 32);
            const nonnegative = (block[i % 32] >> sign_shift) & 1;
            // A clear high-mask bit means subtract four, not add a high bit.
            const value = @as(i16, low) - @as(i16, if (nonnegative == 0) 4 else 0);
            output[i] = multiplier * @as(f32, @floatFromInt(value));
        }
    }
}

/// Q6_K uses signed byte scales and six-bit codes biased by 32. Within each
/// 128-value half, low nibbles pair quarters 0/2 and 1/3; high bits pack all four.
fn q6Block(block: []const u8, output: []f32) void {
    const d = half(block[208..210]);
    for (output, 0..) |*result, i| {
        const quarter = (i % 128) / 32;
        const column = i % 32;
        const low_shift: u3 = @intCast((quarter / 2) * 4);
        const high_shift: u3 = @intCast(quarter * 2);
        const low = (block[(i / 128) * 64 + (quarter % 2) * 32 + column] >> low_shift) & 15;
        const high = (block[128 + (i / 128) * 32 + column] >> high_shift) & 3;
        const value = @as(i16, low | (high << 4)) - 32;
        const scale: i8 = @bitCast(block[192 + i / 16]);
        result.* = (d * @as(f32, @floatFromInt(scale))) * @as(f32, @floatFromInt(value));
    }
}

/// IQ4_XS reuses IQ4_NL's nonlinear values, with eight biased six-bit scales.
fn iq4XsBlock(block: []const u8, output: []f32) void {
    const d = half(block[0..2]);
    const high = std.mem.readInt(u16, block[2..4], .little);
    for (0..8) |group| {
        const low_shift: u3 = @intCast(4 * (group % 2));
        const high_shift: u4 = @intCast(2 * group);
        const low = (block[4 + group / 2] >> low_shift) & 15;
        const scale = @as(i32, low | (((high >> high_shift) & 3) << 4)) - 32;
        const multiplier = d * @as(f32, @floatFromInt(scale));
        for (block[8 + group * 16 ..][0..16], 0..) |byte, j| {
            output[group * 32 + j] = multiplier * @as(f32, @floatFromInt(iq4_values[byte & 15]));
            output[group * 32 + j + 16] = multiplier * @as(f32, @floatFromInt(iq4_values[byte >> 4]));
        }
    }
}

/// IQ3_S codes select four positive magnitudes from a 512-entry grid. Signs
/// are separate per-value bits; one odd scale multiplier applies to 32 values.
fn iq3Block(block: []const u8, output: []f32) void {
    const d = half(block[0..2]);
    for (0..8) |group| {
        const scale_shift: u3 = @intCast(4 * (group % 2));
        const scale = (block[106 + group / 2] >> scale_shift) & 15;
        const multiplier = d * @as(f32, @floatFromInt(1 + 2 * scale));
        for (0..8) |entry| {
            const index_shift: u3 = @intCast(entry);
            const index = @as(u16, block[2 + group * 8 + entry]) |
                (@as(u16, (block[66 + group] >> index_shift) & 1) << 8);
            const grid = iq3_grid[index];
            for (0..4) |component| {
                const i = group * 32 + entry * 4 + component;
                // Extract numerical bytes explicitly, independent of host endian.
                const grid_shift: u5 = @intCast(8 * component);
                const magnitude = (grid >> grid_shift) & 255;
                const sign_shift: u3 = @intCast(i % 8);
                const negative = (block[74 + i / 8] >> sign_shift) & 1;
                const value = multiplier * @as(f32, @floatFromInt(magnitude));
                output[i] = if (negative != 0) -value else value;
            }
        }
    }
}

/// IQ3_XXS signs: a 7-bit index whose eighth sign is its parity, so every
/// group of eight carries an even number of negatives.
fn signs7(index: u32) u8 {
    const low: u8 = @intCast(index & 127);
    return low | (@as(u8, @popCount(low) & 1) << 7);
}

/// Eight grid magnitudes times a scale, each negated by its bit in `signs`.
fn signedOctet(grid: u64, signs: u8, multiplier: f32, output: *[8]f32) void {
    for (output, 0..) |*result, j| {
        const shift: u6 = @intCast(8 * j);
        const value = multiplier * @as(f32, @floatFromInt((grid >> shift) & 255));
        const bit: u3 = @intCast(j);
        result.* = if ((signs >> bit) & 1 != 0) -value else value;
    }
}

/// IQ3_XXS: two 4-magnitude grid entries per octet (64 index bytes), then per
/// 32 values a word of four 7-bit sign indices and a scale: `d * (0.5 + s) / 2`.
fn iq3XxsBlock(block: []const u8, output: []f32) void {
    const d = half(block[0..2]);
    for (0..8) |group| {
        const word = std.mem.readInt(u32, block[66 + group * 4 ..][0..4], .little);
        const multiplier = d * ((0.5 + @as(f32, @floatFromInt(word >> 28))) * 0.5);
        for (0..4) |l| {
            const shift: u5 = @intCast(7 * l);
            const first: u64 = codebooks.iq3_xxs[block[2 + group * 8 + 2 * l]];
            const second: u64 = codebooks.iq3_xxs[block[2 + group * 8 + 2 * l + 1]];
            signedOctet(first | (second << 32), signs7(word >> shift), multiplier, output[group * 32 + l * 8 ..][0..8]);
        }
    }
}

/// NVFP4: four UE4M3 scales, one per 16 values, then 32 bytes of codes; in
/// sub-block `s`, byte `j` holds value `j` (low nibble) and `j + 8` (high).
fn nvfp4Block(block: []const u8, output: *[64]f32) void {
    for (0..4) |s| {
        const d = ue4m3(block[s]);
        for (block[4 + 8 * s ..][0..8], 0..) |encoded, j| {
            output[16 * s + j] = e2m1_values[encoded & 15] * d;
            output[16 * s + j + 8] = e2m1_values[encoded >> 4] * d;
        }
    }
}

/// E2M1 codes: bit 3 is the sign. Code 8 is +0, as the format's own decoder
/// computes it, so a decoded row matches it bit for bit.
pub const e2m1_values = [16]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6 };

/// A UE4M3 scale byte, all 256 defined: `0x00` and `0x7F` are 0; otherwise
/// bit 7 is ignored and the low seven bits are a 4-bit exponent (bias 7) over
/// a 3-bit mantissa, subnormal (`man · 2⁻⁹`) at exponent 0.
pub fn ue4m3(byte: u8) f32 {
    if (byte == 0 or byte == 0x7f) return 0;
    const exponent: i32 = (byte >> 3) & 15;
    const mantissa: f32 = @floatFromInt(byte & 7);
    if (exponent == 0) return mantissa * 0x1p-9;
    return std.math.ldexp(1 + mantissa / 8, exponent - 7);
}

fn half(bytes: *const [2]u8) f32 {
    const value: f16 = @bitCast(std.mem.readInt(u16, bytes, .little));
    return @floatCast(value);
}

const iq4_values = [16]i8{ -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

test "F32 and F16 decode unaligned little-endian storage and IEEE edge values" {
    var output: [6]f32 = undefined;
    // Deliberate leading byte: no pointer alignment or host-endian assumptions.
    const single = [_]u8{ 99, 0, 0, 0xc0, 0x3f, 0, 0, 0x10, 0xc0 };
    try row(0, single[1..], output[0..2]);
    try std.testing.expectEqualSlices(f32, &.{ 1.5, -2.25 }, output[0..2]);
    const halves = [_]u8{ 0, 0x80, 1, 0, 0, 0x3e, 0xff, 0x7b, 0, 0x7c, 0, 0x7e };
    try row(1, &halves, &output);
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(output[0])));
    try std.testing.expectEqual(@as(f32, 0x1p-24), output[1]);
    try std.testing.expectEqual(@as(f32, 1.5), output[2]);
    try std.testing.expectEqual(@as(f32, 65504), output[3]);
    try std.testing.expect(std.math.isPositiveInf(output[4]));
    try std.testing.expect(std.math.isNan(output[5]));
}

test "Q8_0 signed extremes and independent block scales" {
    var bytes: [68]u8 = @splat(0);
    bytes[1] = 0x38; // f16 0.5
    bytes[2] = 0x80;
    bytes[3] = 0xff;
    bytes[4] = 0x7f;
    bytes[35] = 0xc0; // f16 -2
    bytes[36] = 3;
    bytes[67] = 0xfe;
    var output: [64]f32 = undefined;
    try row(8, &bytes, &output);
    var expected: [64]f32 = @splat(0);
    expected[0] = -64;
    expected[1] = -0.5;
    expected[2] = 63.5;
    expected[32] = -6;
    expected[63] = 4;
    try std.testing.expectEqualSlices(f32, &expected, &output);
}

/// The closed forms, written apart from the decoder: E2M1 magnitude `c / 2`
/// below 2, else `(1 + (c & 1) / 2) · 2^((c >> 1) − 1)`; UE4M3 `(8 + m) ·
/// 2^(e − 10)`, or `m / 512` at `e = 0`.
fn nvfp4Expected(scale: u8, code: u8) f32 {
    const c = code & 7;
    const magnitude: f32 = if (c < 2) @as(f32, @floatFromInt(c)) / 2 else (1 + @as(f32, @floatFromInt(c & 1)) / 2) * std.math.pow(f32, 2, @as(f32, @floatFromInt(@as(i32, c >> 1) - 1)));
    const low = scale & 0x7f;
    const e: i32 = low >> 3;
    const m: f32 = @floatFromInt(low & 7);
    const d: f32 = if (scale == 0 or scale == 0x7f) 0 else if (e == 0) m / 512 else (8 + m) * std.math.pow(f32, 2, @as(f32, @floatFromInt(e - 10)));
    // Code 8 is +0; any other negative code times a zero scale is −0.
    if (code == 8) return 0;
    return if (code & 8 != 0) -magnitude * d else magnitude * d;
}

test "NVFP4 every code with both signs, the nibble order, and successive sub-blocks" {
    var bytes: [72]u8 = undefined;
    // Sub-blocks 0 and 1 at scale 1 (0x38), 2 at 2 (0x40), 3 at 0.
    bytes[0..4].* = .{ 0x38, 0x38, 0x40, 0x00 };
    for (0..8) |j| {
        const c: u8 = @intCast(j);
        bytes[4 + j] = c | (c + 8) << 4; // value j positive, value j + 8 negative
        bytes[12 + j] = (c + 8) | c << 4; // the reverse
        bytes[20 + j] = c | c << 4;
        bytes[28 + j] = (c + 8) | (c + 8) << 4;
    }
    // A second block: the first, with every scale doubled.
    bytes[36..72].* = bytes[0..36].*;
    bytes[36..40].* = .{ 0x40, 0x40, 0x48, 0x00 };
    var output: [128]f32 = undefined;
    try row(40, &bytes, &output);
    const magnitudes = [8]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (0..8) |j| {
        const m = magnitudes[j];
        try std.testing.expectEqual(m, output[j]);
        try std.testing.expectEqual(-m, output[8 + j]);
        try std.testing.expectEqual(-m, output[16 + j]);
        try std.testing.expectEqual(m, output[24 + j]);
        try std.testing.expectEqual(2 * m, output[32 + j]);
        try std.testing.expectEqual(2 * m, output[40 + j]);
    }
    for (0..64) |k| try std.testing.expectEqual(2 * output[k], output[64 + k]);
    // Code 8 is +0, a negative code under a zero scale −0.
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(output[8])));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(output[57])));
}

test "NVFP4 decodes all 256 scale bytes times all 16 codes exactly" {
    var bytes: [36]u8 = undefined;
    for (0..8) |j| {
        const c: u8 = @intCast(j);
        for (0..4) |s| bytes[4 + 8 * s + j] = c | (c + 8) << 4;
    }
    var output: [64]f32 = undefined;
    for (0..256) |b| {
        const scale: u8 = @intCast(b);
        bytes[0..4].* = @splat(scale);
        try row(40, &bytes, &output);
        for (0..16) |code| {
            // Value j holds code j, value j + 8 code j + 8.
            const expected = nvfp4Expected(scale, @intCast(code));
            try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(output[code])));
        }
    }
    // The edges of the byte space.
    try std.testing.expectEqual(@as(f32, 256), ue4m3(0x78));
    try std.testing.expectEqual(@as(f32, 448), ue4m3(0x7e));
    try std.testing.expectEqual(@as(f32, 0), ue4m3(0x7f));
    try std.testing.expectEqual(@as(f32, 0), ue4m3(0x80));
    try std.testing.expectEqual(@as(f32, 480), ue4m3(0xff));
    try std.testing.expectEqual(@as(f32, 0x1p-9), ue4m3(0x01));
    try std.testing.expectEqual(@as(f32, 0x1p-6), ue4m3(0x08));
}

test "IQ4_NL all codes, half-row ordering, and successive scales" {
    const encoded = [_]u8{ 0, 0x38, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f };
    var bytes = encoded ++ encoded;
    bytes[19] = 0xbc; // second block uses -1 instead of 0.5
    const first = [_]f32{ -63.5, -52, -41.5, -32.5, -24.5, -17.5, -11, -5, 0.5, 6.5, 12.5, 19, 26.5, 34.5, 44.5, 56.5 };
    var output: [64]f32 = undefined;
    try row(20, &bytes, &output);
    try std.testing.expectEqualSlices(f32, &first, output[0..16]);
    for (first, 0..) |value, j| {
        try std.testing.expectEqual(value, output[31 - j]);
        try std.testing.expectEqual(-2 * value, output[32 + j]);
        try std.testing.expectEqual(-2 * value, output[63 - j]);
    }
}

test "Q4_0 all codes, half-row ordering, and successive scales" {
    // The same nibble bytes as the IQ4_NL test: code j in the low nibble of
    // byte j and in the high nibble of byte 15-j, so the first half-row runs
    // 0..15 and the second 15..0.
    const encoded = [_]u8{ 0, 0x38, 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f };
    var bytes = encoded ++ encoded;
    bytes[19] = 0xbc; // second block uses -1 instead of 0.5
    var output: [64]f32 = undefined;
    try row(2, &bytes, &output);
    for (0..16) |j| {
        const code: f32 = @floatFromInt(j);
        try std.testing.expectEqual(0.5 * (code - 8), output[j]);
        try std.testing.expectEqual(0.5 * (code - 8), output[31 - j]);
        try std.testing.expectEqual(-(code - 8), output[32 + j]);
        try std.testing.expectEqual(-(code - 8), output[63 - j]);
    }
}

/// The fifth bit of value `i` of a Q5_0/Q5_1 block whose plane is `qh`.
fn planeBit(qh: u32, i: usize) i32 {
    return @intCast((qh >> @intCast(i)) & 1);
}

test "Q5_0 fifth bits from both halves of the plane, every code, and the bias of 16" {
    // Q4_0's nibble bytes (code j in the low nibble of byte j, 15-j in its
    // high nibble). Plane 0x5555aaaa sets the odd values' bits in the first
    // half-row and the even ones' in the second; the second block inverts
    // it, so the two blocks hold every code 0..31 on each half-row.
    const nibbles = [_]u8{ 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f };
    const planes = [_]u32{ 0x5555aaaa, 0xaaaa5555 };
    const scales = [_]f32{ 0.5, -1 };
    var bytes: [44]u8 = undefined;
    for (0..2) |b| {
        std.mem.writeInt(u16, bytes[22 * b ..][0..2], @bitCast(@as(f16, @floatCast(scales[b]))), .little);
        std.mem.writeInt(u32, bytes[22 * b + 2 ..][0..4], planes[b], .little);
        @memcpy(bytes[22 * b + 6 ..][0..16], &nibbles);
    }
    var output: [64]f32 = undefined;
    try row(6, &bytes, &output);
    var seen: [2][32]bool = @splat(@splat(false));
    for (0..2) |b| for (0..16) |j| {
        const low: i32 = @as(i32, @intCast(j)) | planeBit(planes[b], j) << 4;
        const high: i32 = @as(i32, @intCast(15 - j)) | planeBit(planes[b], j + 16) << 4;
        try std.testing.expectEqual(scales[b] * @as(f32, @floatFromInt(low - 16)), output[32 * b + j]);
        try std.testing.expectEqual(scales[b] * @as(f32, @floatFromInt(high - 16)), output[32 * b + j + 16]);
        seen[0][@intCast(low)] = true;
        seen[1][@intCast(high)] = true;
    };
    for (seen) |half_row| for (half_row) |code| try std.testing.expect(code);
    // The extremes: code 0 is -16·d (value 0), code 31 is +15·d (value 15).
    try std.testing.expectEqual(@as(f32, -8), output[0]);
    try std.testing.expectEqual(@as(f32, 7.5), output[15]);
    try std.testing.expectEqual(@as(f32, 7.5), output[16]);
}

test "Q5_1 offset, scale order, and the same plane layout as Q5_0" {
    // d = 0.25, m = -2, then Q5_0's first block; codes are unsigned.
    const nibbles = [_]u8{ 0xf0, 0xe1, 0xd2, 0xc3, 0xb4, 0xa5, 0x96, 0x87, 0x78, 0x69, 0x5a, 0x4b, 0x3c, 0x2d, 0x1e, 0x0f };
    const qh: u32 = 0x5555aaaa;
    var bytes: [24]u8 = undefined;
    std.mem.writeInt(u16, bytes[0..2], 0x3400, .little);
    std.mem.writeInt(u16, bytes[2..4], 0xc000, .little);
    std.mem.writeInt(u32, bytes[4..8], qh, .little);
    @memcpy(bytes[8..24], &nibbles);
    var output: [32]f32 = undefined;
    try row(7, &bytes, &output);
    for (0..16) |j| {
        const low: i32 = @as(i32, @intCast(j)) | planeBit(qh, j) << 4;
        const high: i32 = @as(i32, @intCast(15 - j)) | planeBit(qh, j + 16) << 4;
        try std.testing.expectEqual(0.25 * @as(f32, @floatFromInt(low)) - 2, output[j]);
        try std.testing.expectEqual(0.25 * @as(f32, @floatFromInt(high)) - 2, output[j + 16]);
    }
    try std.testing.expectEqual(@as(f32, -2), output[0]);
    try std.testing.expectEqual(@as(f32, 5.75), output[15]);
}

test "invalid encodings and row sizes leave caller output untouched" {
    var output: [512]f32 = @splat(123);
    const bytes: [420]u8 = @splat(0);
    for ([_]u32{ 0, 1, 2, 6, 7, 8, 11, 12, 13, 14, 18, 20, 21, 23, 30, 40 }) |id| {
        const layout = encoding.layout(id).?;
        const n = layout.elements_per_block;
        const size = layout.bytes_per_block;
        try std.testing.expectError(error.InvalidRowLength, row(id, &.{}, output[0..0]));
        try std.testing.expectError(error.InvalidByteLength, row(id, bytes[0 .. size - 1], output[0..n]));
        try std.testing.expectError(error.InvalidByteLength, row(id, bytes[0 .. size + 1], output[0..n]));
        try std.testing.expectError(error.InvalidByteLength, row(id, bytes[0..size], output[0 .. n * 2]));
        try std.testing.expectError(error.InvalidByteLength, row(id, bytes[0 .. size * 2], output[0..n]));
        if (n > 1) try std.testing.expectError(error.InvalidRowLength, row(id, bytes[0..size], output[0 .. n - 1]));
    }
    try std.testing.expectError(error.InvalidRowLength, row(8, bytes[0..34], output[0..31]));
    try std.testing.expectError(error.InvalidRowLength, row(20, bytes[0..18], output[0..33]));
    try std.testing.expectError(error.UnsupportedTensorEncoding, row(999, &.{}, &output));
    try std.testing.expectError(error.UnsupportedTensorEncoding, row(34, &.{}, &output)); // mainline TQ1_0: group 256, not stored
    // Q2_K can be sized but not decoded, even at its exact block size.
    try std.testing.expectError(error.UnsupportedTensorEncoding, row(10, bytes[0..84], output[0..256]));
    for (output) |value| try std.testing.expectEqual(@as(f32, 123), value);
}

test "packed rows match pinned llama.cpp CPU decoder fixtures exactly" {
    try checkFixture(@embedFile("fixtures/simple.json"), mainline_revision);
    try checkFixture(@embedFile("fixtures/k-affine.json"), mainline_revision);
    try checkFixture(@embedFile("fixtures/k-signed.json"), mainline_revision);
    try checkFixture(@embedFile("fixtures/iq.json"), mainline_revision);
}

test "codebook rows keep the values the cross-encoding-validated decoders gave" {
    try checkFixture(@embedFile("fixtures/codebook.json"), "nuclis CPU decoders; blocks from ConwayResearch/Underdog-Saluki-27B-1.0 4f60eba0");
}

test "Q5_0 and Q5_1 rows match the values their formats' equations give" {
    try checkFixture(@embedFile("fixtures/five-bit.json"), "nuclis: the formats' equations (scripts/fixtures/five-bit-fixtures.py)");
}

test "an NVFP4 row decodes to the format's equations" {
    try checkFixture(@embedFile("fixtures/nvfp4.json"), "nuclis: the format's equations (scripts/fixtures/nvfp4-fixture.py)");
}

test "BF16 widens the high half of a single without rounding" {
    var output: [5]f32 = undefined;
    // Deliberate leading byte: unaligned little-endian storage.
    const bytes = [_]u8{ 7, 0xc0, 0x3f, 0x00, 0x80, 0x01, 0x00, 0x80, 0x7f, 0xc0, 0x7f };
    try row(30, bytes[1..], &output);
    try std.testing.expectEqual(@as(f32, 1.5), output[0]);
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(output[1])));
    try std.testing.expectEqual(@as(f32, 0x1p-133), output[2]);
    try std.testing.expect(std.math.isPositiveInf(output[3]));
    try std.testing.expect(std.math.isNan(output[4]));
}

const mainline_revision = "7620399f58aebfd2196b74021f9581bcf7218cb9";

test "Q3_K biased scales retain all packed bits" {
    var bytes: [110]u8 = @splat(0xff);
    @memset(bytes[32..96], 0x55); // code +1 everywhere
    @memcpy(bytes[96..108], &[_]u8{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe, 0, 0x55, 0xaa, 0xff });
    @memcpy(bytes[108..110], &[_]u8{ 0, 0x3c }); // d=1
    const expected = [_]f32{ -32, -14, 4, 22, -24, -6, 12, 30, -31, -13, 5, 23, -23, -5, 13, 31 };
    var output: [256]f32 = undefined;
    try row(11, &bytes, &output);
    for (output, 0..) |value, i| try std.testing.expectEqual(expected[i / 16], value);
}

test "Q3_K inverted sign mask and two-bit planes span both halves" {
    var bytes: [110]u8 = @splat(0);
    for (bytes[0..32], 0..) |*byte, i| byte.* = if (i % 2 == 0) 0x55 else 0xaa;
    @memset(bytes[32..96], 0xe4); // successive planes encode 0,1,2,3
    bytes[109] = 0x38; // d=0.5; zero packed scales decode as -32
    var output: [256]f32 = undefined;
    try row(11, &bytes, &output);
    for (output, 0..) |value, i| {
        const low: i16 = @intCast((i / 32) % 4);
        const code = low - @as(i16, if ((i / 32) % 2 == i % 2) 0 else 4);
        try std.testing.expectEqual(@as(f32, -16) * @as(f32, @floatFromInt(code)), value);
    }
}

test "Q6_K signed scale extremes and low/high quarter order" {
    var bytes: [210]u8 = @splat(0xf0);
    @memset(bytes[128..192], 0xe4);
    const scales = [_]i8{ -128, 127, -1, 0, 1, 2, -3, 4, 5, -6, 7, -8, 9, -10, 11, -12 };
    for (scales, 0..) |scale, i| bytes[192 + i] = @bitCast(scale);
    @memcpy(bytes[208..210], &[_]u8{ 0, 0x38 }); // d=0.5
    const codes = [_]f32{ -32, -16, 15, 31 };
    var output: [256]f32 = undefined;
    try row(14, &bytes, &output);
    for (output, 0..) |value, i| {
        try std.testing.expectEqual(0.5 * @as(f32, @floatFromInt(scales[i / 16])) * codes[(i / 32) % 4], value);
    }
}

fn checkFixture(json: []const u8, revision: []const u8) !void {
    const Fixture = struct {
        revision: []const u8,
        rows: []const struct { encoding: u32, bytes: []const u8, values: []const f32 },
    };
    const alloc = std.testing.allocator;
    const fixture = try std.json.parseFromSlice(Fixture, alloc, json, .{ .ignore_unknown_fields = true });
    defer fixture.deinit();
    try std.testing.expectEqualStrings(revision, fixture.value.revision);
    for (fixture.value.rows) |sample| {
        const output = try alloc.alloc(f32, sample.values.len);
        defer alloc.free(output);
        const unaligned = try alloc.alloc(u8, sample.bytes.len + 1);
        defer alloc.free(unaligned);
        @memcpy(unaligned[1..], sample.bytes);
        try row(sample.encoding, unaligned[1..], output);
        try std.testing.expectEqualSlices(f32, sample.values, output);
    }
}

test "IQ4_XS six-bit signed scales and nonlinear half-row order" {
    var bytes: [136]u8 = @splat(0xf0);
    @memcpy(bytes[0..8], &[_]u8{ 0, 0x38, 0xe4, 0xe4, 0x10, 0x32, 0x54, 0xfe });
    const scales = [_]f32{ -32, -15, 2, 19, -28, -11, 14, 31 };
    var output: [256]f32 = undefined;
    try row(23, &bytes, &output);
    for (output, 0..) |value, i| {
        const code: f32 = if (i % 32 < 16) -127 else 113;
        try std.testing.expectEqual(0.5 * scales[i / 32] * code, value);
    }
}

test "IQ3_S grid component order, individual signs, and odd group scales" {
    var bytes: [110]u8 = @splat(0);
    bytes[1] = 0x38; // d=0.5
    @memset(bytes[2..66], 1); // grid entry 1 is {3,1,1,1}
    for (bytes[74..106], 0..) |*byte, i| byte.* = @as(u8, 1) << @as(u3, @intCast(i % 8));
    @memcpy(bytes[106..110], &[_]u8{ 0x10, 0x32, 0x54, 0xf6 });
    const scales = [_]f32{ 1, 3, 5, 7, 9, 11, 13, 31 };
    var output: [256]f32 = undefined;
    try row(21, &bytes, &output);
    for (output, 0..) |value, i| {
        const magnitude: f32 = if (i % 4 == 0) 3 else 1;
        const sign: f32 = if (i % 8 == (i / 8) % 8) -1 else 1;
        try std.testing.expectEqual(0.5 * scales[i / 32] * magnitude * sign, value);
    }
}

test "Q4_K six-bit coefficients and affine offsets for every group" {
    var bytes: [144]u8 = @splat(0xa3);
    @memcpy(bytes[0..4], &[_]u8{ 0, 0x38, 0, 0x34 }); // d=0.5, dmin=0.25
    @memcpy(bytes[4..16], &[_]u8{ 0xc1, 0x82, 0x43, 4, 0x45, 0x86, 0xc7, 8, 0x91, 0xa2, 0xb3, 0xc4 });
    // Independently unpacked coefficients: scales 1,2,3,4,49,34,19,4;
    // minima 5,6,7,8,25,42,59,12. Low/high nibbles encode 3/10.
    const expected = [_]f32{ 0.25, 8.5, 2.75, 18, 67.25, 159.5, 13.75, 17 };
    var output: [256]f32 = undefined;
    try row(12, &bytes, &output);
    for (output, 0..) |value, i| try std.testing.expectEqual(expected[i / 32], value);
}

test "Q5_K high-bit plane selects the correct group and column" {
    var bytes: [176]u8 = @splat(0);
    bytes[1] = 0x3c; // d=1; all eight group scales=1, minima=0
    @memcpy(bytes[4..16], &[_]u8{ 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1 });
    @memset(bytes[48..], 0xa3);
    for (0..32) |column| bytes[16 + column] = @as(u8, 1) << @as(u3, @intCast(column % 8));
    var output: [256]f32 = undefined;
    try row(13, &bytes, &output);
    for (output, 0..) |value, i| {
        const group = i / 32;
        const base: f32 = if (group % 2 == 0) 3 else 10;
        try std.testing.expectEqual(base + @as(f32, if (i % 8 == group) 16 else 0), value);
    }
}

fn putHalf(bytes: []u8, value: f16) void {
    std.mem.writeInt(u16, bytes[0..2], @bitCast(value), .little);
}

test "IQ3_XXS sign indices carry their parity as the eighth sign" {
    try std.testing.expectEqual(@as(u8, 0), signs7(0));
    try std.testing.expectEqual(@as(u8, 129), signs7(1));
    try std.testing.expectEqual(@as(u8, 3), signs7(3));
    try std.testing.expectEqual(@as(u8, 255), signs7(127));
    // Bits above the seventh belong to the next index and are ignored.
    try std.testing.expectEqual(@as(u8, 129), signs7(0x81));
}

test "IQ3_XXS pairs grid entries per octet and halves the scale step" {
    var block: [98]u8 = @splat(0);
    putHalf(block[0..2], 1.0);
    block[2] = 1; // first half of octet 0: entry 1 = 20, 4, 4, 4
    block[3] = 0; // second half: 4, 4, 4, 4
    std.mem.writeInt(u32, block[66..70], (2 << 28) | 1, .little);
    var out: [256]f32 = undefined;
    try row(18, &block, &out);
    try std.testing.expectEqual(@as(f32, -20 * 2.5 * 0.5), out[0]);
    try std.testing.expectEqual(@as(f32, 4 * 2.5 * 0.5), out[4]);
    try std.testing.expectEqual(@as(f32, -4 * 2.5 * 0.5), out[7]);
}
