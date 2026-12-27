//! Qwen4 (`qwen4exp`) paged KV configuration binding.
//!
//! Re-exports the shared `core/runtime/kv_paging.zig` contract and pairs it
//! with Qwen4's sparse block geometry (`compress_ratio = 4`, 4 KiB FP8 / 8 KiB
//! F16 blocks across 10 QSA layers).
const std = @import("std");
const shared = @import("../../../core/runtime/kv_paging.zig");
const model = @import("../model.zig");

pub const Config = shared.Config;
pub const Mode = Config.Mode;

/// Tokens per paged KV block in Qwen4 QSA layers (`compress_ratio`).
pub const block_tokens: usize = model.compress_ratio;
/// Number of paged trunk QSA layers (`il mod 4 == 3`).
pub const paged_layers: usize = model.layers / 4;

/// Modes implemented by Qwen4's paged executor; unimplemented modes are
/// refused cleanly at `Engine.openWithOptions` with `UnsupportedConfiguration`.
pub fn supportsMode(mode: Mode) bool {
    return switch (mode) {
        .off => true,
        .memory, .ssd => false,
    };
}

test "qwen4 paged config re-exports shared contract and gates unimplemented modes" {
    try std.testing.expect(supportsMode(.off));
    try std.testing.expect(!supportsMode(.memory));
    try std.testing.expect(!supportsMode(.ssd));
    try std.testing.expectEqual(@as(usize, model.compress_ratio), block_tokens);
    try std.testing.expectEqual(@as(usize, model.layers / 4), paged_layers);
}
