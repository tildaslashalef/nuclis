//! Reference encoders for the KV cache formats nuclis writes at run time:
//! Q8_0 (`q8_0`) and plain unscaled OCP `float8_e4m3fn` (`fp8_e4m3`)
//! (runtime/session.zig). Metal's `nu_pack_q8_0` and `nu_pack_fp8_e4m3`
//! compute the exact same arithmetic, held bit-identical by `test-metal`;
//! `decode.row` and `decode.fp8E4m3Row` read them back.
const std = @import("std");

pub const Error = error{ InvalidRowLength, InvalidByteLength };

pub const q8_0_block = 32;
pub const q8_0_block_bytes = 34;

/// Quantizes `input` (whole 32-value blocks) into `output`
/// (`input.len / 32 * 34` bytes). Per block `d = f16(max |x| / 127)` and
/// `q = clamp(round(x / d), -127, 127)`, rounding half away from zero; a
/// block whose `d` is zero (or not finite) stores zero codes, and a NaN
/// value codes as zero.
pub fn q8_0Row(input: []const f32, output: []u8) Error!void {
    if (input.len == 0 or input.len % q8_0_block != 0) return error.InvalidRowLength;
    if (output.len != input.len / q8_0_block * q8_0_block_bytes) return error.InvalidByteLength;
    var i: usize = 0;
    while (i < input.len / q8_0_block) : (i += 1) {
        const values = input[i * q8_0_block ..][0..q8_0_block];
        const block = output[i * q8_0_block_bytes ..][0..q8_0_block_bytes];
        var amax: f32 = 0;
        for (values) |x| if (!std.math.isNan(x)) {
            amax = @max(amax, @abs(x));
        };
        const d: f16 = @floatCast(amax / 127.0);
        std.mem.writeInt(u16, block[0..2], @bitCast(d), .little);
        const scale: f32 = d;
        for (values, block[2..]) |x, *code| {
            const q: f32 = if (scale == 0 or !std.math.isFinite(scale) or std.math.isNan(x)) 0 else std.math.clamp(@round(x / scale), -127, 127);
            code.* = @bitCast(@as(i8, @intFromFloat(q)));
        }
    }
}

/// Encodes one F32 value to plain OCP `float8_e4m3fn` (S=1, E=4 bias 7, M=3)
/// using pure `u32` IEEE-754 round-to-nearest-even: NaN maps to `sign | 0x7F`,
/// `|x| >= 448` and infinities saturate to `sign | 0x7E` (`±448.0`), and
/// `|x| <= 2⁻¹⁰` underflows to signed zero. Bit-identical to Metal's
/// `nu_fp8_e4m3_encode`.
pub fn fp8E4m3Encode(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 24) & 0x80);
    const u: u32 = bits & 0x7fff_ffff;
    if (u > 0x7f80_0000) return sign | 0x7f;
    if (u >= 0x43e0_0000) return sign | 0x7e;
    if (u >= 0x3c80_0000) {
        const shifted = u - (120 << 23);
        const code = (shifted + 0x7_ffff + ((shifted >> 20) & 1)) >> 20;
        return sign | @as(u8, @intCast(code));
    }
    if (u <= 0x3a80_0000) return sign;
    const exp: u32 = u >> 23;
    const sig: u32 = 0x80_0000 | (u & 0x7f_ffff);
    const shift: u5 = @intCast(141 - exp);
    const half_bit: u32 = @as(u32, 1) << (shift - 1);
    const lsb: u32 = (sig >> shift) & 1;
    const code = (sig + (half_bit - 1) + lsb) >> shift;
    return sign | @as(u8, @intCast(code));
}

/// Quantizes nonempty `input` to plain OCP `float8_e4m3fn` (`1 byte/element`)
/// in `output`.
pub fn fp8E4m3Row(input: []const f32, output: []u8) Error!void {
    if (input.len == 0) return error.InvalidRowLength;
    if (output.len != input.len) return error.InvalidByteLength;
    for (input, output) |x, *dst| dst.* = fp8E4m3Encode(x);
}

const decode = @import("decode.zig");

test "Q8_0 round trip is within half a step per value" {
    var input: [96]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x38);
    const random = prng.random();
    for (&input, 0..) |*x, j| x.* = (random.float(f32) - 0.5) * @as(f32, if (j < 32) 4 else if (j < 64) 0.002 else 300);
    var bytes: [3 * q8_0_block_bytes]u8 = undefined;
    try q8_0Row(&input, &bytes);
    var output: [96]f32 = undefined;
    try decode.row(8, &bytes, &output);
    for (0..3) |b| {
        const d: f32 = @as(f16, @bitCast(std.mem.readInt(u16, bytes[b * 34 ..][0..2], .little)));
        for (input[b * 32 ..][0..32], output[b * 32 ..][0..32]) |x, y| try std.testing.expect(@abs(x - y) <= d / 2 + @abs(x) * 1e-6);
    }
}

test "Q8_0 extremes, zero blocks, and refusals" {
    var input: [64]f32 = @splat(0);
    input[0] = -2.54;
    input[1] = 2.54;
    input[2] = 0.01;
    input[40] = std.math.nan(f32);
    var bytes: [68]u8 = undefined;
    try q8_0Row(&input, &bytes);
    try std.testing.expectEqual(@as(i8, -127), @as(i8, @bitCast(bytes[2])));
    try std.testing.expectEqual(@as(i8, 127), @as(i8, @bitCast(bytes[3])));
    try std.testing.expectEqual(@as(i8, 0), @as(i8, @bitCast(bytes[4]))); // just under half a step
    // The second block's NaN neither sets the scale nor a code.
    try std.testing.expectEqual(@as(u16, 0), std.mem.readInt(u16, bytes[34..36], .little));
    for (bytes[36..]) |code| try std.testing.expectEqual(@as(u8, 0), code);
    try std.testing.expectError(error.InvalidRowLength, q8_0Row(input[0..48], bytes[0..34]));
    try std.testing.expectError(error.InvalidByteLength, q8_0Row(input[0..32], bytes[0..33]));
}

test "OCP FP8 E4M3FN encode: all 256 round-trips, every midpoint RNE, saturation, NaN, and refusals" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const f = decode.fp8E4m3Decode(b);
        const r = fp8E4m3Encode(f);
        if ((b & 0x7f) == 0x7f) {
            try std.testing.expectEqual(b, r);
        } else {
            try std.testing.expectEqual(b, r);
        }
    }
    for (0..0x7e) |i| {
        const b0: u8 = @intCast(i);
        const b1: u8 = @intCast(i + 1);
        const mid = (decode.fp8E4m3Decode(b0) + decode.fp8E4m3Decode(b1)) * 0.5;
        const mid_bits: u32 = @bitCast(mid);
        const lo: f32 = @bitCast(mid_bits - 1);
        const hi: f32 = @bitCast(mid_bits + 1);
        const want_mid: u8 = if ((b0 & 1) == 0) b0 else b1;
        try std.testing.expectEqual(want_mid, fp8E4m3Encode(mid));
        try std.testing.expectEqual(b0, fp8E4m3Encode(lo));
        try std.testing.expectEqual(b1, fp8E4m3Encode(hi));
        try std.testing.expectEqual(want_mid | 0x80, fp8E4m3Encode(-mid));
        try std.testing.expectEqual(b0 | 0x80, fp8E4m3Encode(-lo));
        try std.testing.expectEqual(b1 | 0x80, fp8E4m3Encode(-hi));
    }
    try std.testing.expectEqual(@as(u8, 0x00), fp8E4m3Encode(0.0));
    try std.testing.expectEqual(@as(u8, 0x80), fp8E4m3Encode(-0.0));
    try std.testing.expectEqual(@as(u8, 0x7e), fp8E4m3Encode(448.0));
    try std.testing.expectEqual(@as(u8, 0x7e), fp8E4m3Encode(500.0));
    try std.testing.expectEqual(@as(u8, 0xfe), fp8E4m3Encode(-1e9));
    try std.testing.expectEqual(@as(u8, 0x7e), fp8E4m3Encode(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u8, 0xfe), fp8E4m3Encode(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(u8, 0x7f), fp8E4m3Encode(std.math.nan(f32)) & 0x7f);
    var out: [4]u8 = undefined;
    try fp8E4m3Row(&.{ 0.0, 1.0, -448.0, 0x1p-9 }, &out);
    try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x38, 0xfe, 0x01 }, &out);
    try std.testing.expectError(error.InvalidRowLength, fp8E4m3Row(&.{}, out[0..0]));
    try std.testing.expectError(error.InvalidByteLength, fp8E4m3Row(&.{ 1.0, 2.0 }, out[0..3]));
}
