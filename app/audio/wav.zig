//! 16-bit mono PCM WAV encoding: the header and the sample conversion that
//! `nuclis speak`, the speech service, and saved voices write audio with.
//! Pure: no I/O, no allocation.
const std = @import("std");

/// A 44-byte RIFF/WAVE header for `samples` 16-bit mono samples at `rate`.
pub fn wavHeader(samples: usize, rate: u32) ![44]u8 {
    const data: u32 = std.math.cast(u32, samples * 2) orelse return error.AudioTooLong;
    if (data > std.math.maxInt(u32) - 36) return error.AudioTooLong;
    var h: [44]u8 = undefined;
    @memcpy(h[0..4], "RIFF");
    std.mem.writeInt(u32, h[4..8], 36 + data, .little);
    @memcpy(h[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little); // PCM
    std.mem.writeInt(u16, h[22..24], 1, .little); // mono
    std.mem.writeInt(u32, h[24..28], rate, .little);
    std.mem.writeInt(u32, h[28..32], rate * 2, .little);
    std.mem.writeInt(u16, h[32..34], 2, .little);
    std.mem.writeInt(u16, h[34..36], 16, .little);
    @memcpy(h[36..40], "data");
    std.mem.writeInt(u32, h[40..44], data, .little);
    return h;
}

/// A sample in [−1, 1] as 16-bit PCM, rounded to nearest.
pub fn pcm16(x: f32) i16 {
    const clamped = std.math.clamp(x, -1, 1);
    return @intFromFloat(@round(clamped * 32767));
}

test "the WAV header and the 16-bit samples" {
    const h = try wavHeader(3, 24000);
    try std.testing.expectEqualStrings("RIFF", h[0..4]);
    try std.testing.expectEqual(@as(u32, 36 + 6), std.mem.readInt(u32, h[4..8], .little));
    try std.testing.expectEqual(@as(u32, 48000), std.mem.readInt(u32, h[28..32], .little));
    try std.testing.expectEqual(@as(u32, 6), std.mem.readInt(u32, h[40..44], .little));
    try std.testing.expectEqual(@as(i16, 32767), pcm16(1.5));
    try std.testing.expectEqual(@as(i16, -32767), pcm16(-1));
    try std.testing.expectEqual(@as(i16, 0), pcm16(0));
}
