//! Inkling 2 (`inkling2_loop`) paged KV configuration binding.
//!
//! Re-exports the shared `core/runtime/kv_paging.zig` contract and pairs it
//! with Inkling 2's global attention layout (8 global applications at
//! `il mod 6 == 5` across 48 applications, separated by 5 sliding layers).
const std = @import("std");
const shared = @import("../../../core/runtime/kv_paging.zig");
const model = @import("../model.zig");

pub const Config = shared.Config;
pub const Mode = Config.Mode;

/// Number of global attention applications (`il mod 6 == 5`) eligible for
/// paging; the remaining applications are bounded sliding windows.
pub const paged_layers: usize = model.block_count / model.attention_period;

/// Modes implemented by Inkling 2's paged executor; unimplemented modes are
/// refused cleanly at `Engine.openWithOptions` with `UnsupportedConfiguration`.
pub fn supportsMode(mode: Mode) bool {
    return switch (mode) {
        .off => true,
        .memory, .ssd => false,
    };
}

test "inkling2 paged config re-exports shared contract and gates unimplemented modes" {
    try std.testing.expect(supportsMode(.off));
    try std.testing.expect(!supportsMode(.memory));
    try std.testing.expect(!supportsMode(.ssd));
    try std.testing.expectEqual(@as(usize, model.block_count / model.attention_period), paged_layers);
}
