//! Test support for the terminal parsers' fuzz tests: a test body draws one
//! byte string from the `Smith` with `bytes`; its seed corpus is plain inputs
//! encoded by `corpus`, which `zig build test` runs as ordinary cases and
//! `make fuzz` hands the fuzzer as a starting point. Same encoding as the
//! engine's own helper, kept here so `term` imports nothing of ours.
//! Never reached from the application.
const std = @import("std");

pub const Smith = std.testing.Smith;

/// One byte string from the fuzzer (or a corpus entry), in `buf`.
pub fn bytes(smith: *Smith, buf: []u8) []u8 {
    const n = smith.sliceWithHash(buf, 0x6e75636c);
    return buf[0..n];
}

/// `inputs` as corpus entries: each a little-endian `u32` length and the
/// bytes, the form `bytes` reads back.
pub fn corpus(comptime inputs: []const []const u8) []const []const u8 {
    return comptime blk: {
        var out: [inputs.len][]const u8 = undefined;
        for (inputs, &out) |input, *entry| {
            entry.* = std.mem.toBytes(std.mem.nativeToLittle(u32, input.len)) ++ input;
        }
        const final = out;
        break :blk &final;
    };
}
