//! Inkling 2 (`inkling2_loop`) paged KV configuration binding and geometry.
//!
//! Re-exports the shared `core/runtime/kv_paging.zig` contract and pairs it
//! with Inkling 2's global attention layout (8 global applications at
//! `il mod 6 == 5` across 48 applications, separated by 5 sliding layers,
//! using no RoPE and a learned relative-position bias of extent `1,024`).
const std = @import("std");
const tiny_models = @import("build_options").tiny_models;
const shared = @import("../../../core/runtime/kv_paging.zig");
const session = @import("../../../core/runtime/session.zig");
const model = @import("../model.zig");

pub const Config = shared.Config;
pub const Mode = Config.Mode;
pub const Stats = shared.Stats;

/// Number of global attention applications (`il mod 6 == 5`) eligible for
/// paging; the remaining applications are bounded sliding windows.
pub const paged_layers: usize = model.block_count / model.attention_period;

/// Tokens packed into one `[K_block | V_block]` page (32 KiB in FP8 for full
/// Inkling 2, 2 KiB for `tiny_models`).
pub const block_tokens: usize = if (tiny_models) 4 else 16;

/// Initial prompt blocks always pinned in the working set (32 tokens full, 4 tiny).
pub const pinned_initial: usize = if (tiny_models) 1 else 2;

/// Trailing complete blocks always pinned so every token within Inkling 2's
/// `relative_extent` (1,024 full, 16 tiny) stays exact with its relative bias.
pub const pinned_recent: usize = model.relative_extent / block_tokens;

/// Active sparse block budget per global layer (`8,192` tokens full, `32` tiny).
pub const budget: usize = if (tiny_models) 8 else 512;

/// Sentinel score assigned to pinned initial/recent blocks so `sparseSelect`
/// always retains them ahead of middle blocks.
pub const pinned_score: f32 = 1.0e30;

/// Blend weight for L-3 early query/sinks vs. token t-1 actual L query/sinks.
pub const prefetch_blend_alpha: f32 = 0.5;

/// Global layer index `0 ..< paged_layers` for a global application `il`.
pub fn globalIdx(il: usize) usize {
    std.debug.assert(model.isGlobal(il));
    return il / model.attention_period;
}

/// True on application `L - 3` (`il % 6 == 2`), leaving 2 full sliding MoE
/// layers (`L - 2`, `L - 1`) to hide NVMe prefetch latency.
pub fn isPrefetchTrigger(il: usize) bool {
    return il % model.attention_period == model.attention_period - 4;
}

/// Bytes per element for a paged KV precision (`.f32`, `.f16`, or `.fp8_e4m3`).
/// `q8_0` is refused cleanly so pages remain power-of-two aligned.
pub fn elemBytes(precision: session.Precision) error{UnsupportedConfiguration}!usize {
    return switch (precision) {
        .f32 => 4,
        .f16 => 2,
        .fp8_e4m3 => 1,
        .q8_0 => error.UnsupportedConfiguration,
    };
}

/// Bytes in one packed `[K_block | V_block]` page (`2 * block_tokens * kv_width * elem`).
pub fn pageBytes(precision: session.Precision) error{UnsupportedConfiguration}!usize {
    return 2 * block_tokens * model.kv_width * try elemBytes(precision);
}

/// Bytes in one `[K_min | K_max]` block-key summary (`2 * kv_width * elem`).
pub fn blockKeyBytes(precision: session.Precision) error{UnsupportedConfiguration}!usize {
    return 2 * model.kv_width * try elemBytes(precision);
}

comptime {
    std.debug.assert(model.relative_extent % block_tokens == 0);
    std.debug.assert(pinned_initial + pinned_recent < budget);
}

/// Modes implemented by Inkling 2's paged executor.
pub fn supportsMode(mode: Mode) bool {
    return switch (mode) {
        .off, .memory, .ssd => true,
    };
}

test "inkling2 paged config supports off, memory, ssd and preserves relative_extent pinning" {
    try std.testing.expect(supportsMode(.off));
    try std.testing.expect(supportsMode(.memory));
    try std.testing.expect(supportsMode(.ssd));
    try std.testing.expectEqual(@as(usize, model.block_count / model.attention_period), paged_layers);
    try std.testing.expectEqual(model.relative_extent, pinned_recent * block_tokens);
    try std.testing.expect(isPrefetchTrigger(2));
    try std.testing.expect(!isPrefetchTrigger(5));
    try std.testing.expectError(error.UnsupportedConfiguration, elemBytes(.q8_0));
}
