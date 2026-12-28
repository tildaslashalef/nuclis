//! Shared paged KV cache configuration contract (`engine.kv_paging.*` and
//! `models.<name>.kv_paging.*`).
//!
//! Family-agnostic settings and host bounds live here so every long-context
//! chat family (Qwen4, Inkling 2, and future architectures) shares one
//! configuration surface while keeping its paging implementation strictly
//! isolated under `families/<name>/paged/`. Default runs (`mode == .off`)
//! allocate no paged state and execute the exact contiguous KV cache path.
const std = @import("std");

pub const store = @import("kv_paging_store.zig");
pub const pool = @import("kv_paging_pool.zig");
pub const residual = @import("kv_paging_residual.zig");

test {
    _ = store;
    _ = pool;
    _ = residual;
}

/// Paged KV cache settings passed through `Engine.OpenOptions`.
pub const Config = struct {
    /// Paging execution mode:
    /// - `off`: disabled (default; exact contiguous KV cache path).
    /// - `memory`: bounded LRU page pool backed by cold host RAM.
    /// - `ssd`: bounded LRU page pool backed by an aligned NVMe direct-I/O file.
    pub const Mode = enum { off, memory, ssd };

    /// Default GPU LRU page pool budget across paged attention layers, in MiB.
    pub const default_cache_mb: usize = 1024;
    /// Minimum pool budget (MiB): holds one full sparse working set across
    /// paged layers in FP8 or F16.
    pub const min_cache_mb: usize = 64;
    /// Maximum pool budget (MiB): matches the session's 16 GiB ceiling.
    pub const max_cache_mb: usize = 16384;

    /// Default target page misses per paged layer per decode step for the
    /// per-layer adaptive cache bonus controller.
    pub const default_read_target: usize = 24;
    pub const min_read_target: usize = 1;
    /// Maximum target misses per layer per step.
    pub const max_read_target: usize = 512;

    mode: Mode = .off,
    cache_mb: usize = default_cache_mb,
    read_target: usize = default_read_target,
    index_overlay: ?[]const u8 = null,
    layer_grouped_prefill: bool = true,

    /// True when paged KV execution is requested (`memory` or `ssd`).
    pub fn isEnabled(self: Config) bool {
        return self.mode != .off;
    }

    /// Validates numeric bounds and optional path emptiness.
    pub fn validate(self: Config) error{InvalidConfiguration}!void {
        if (self.cache_mb < min_cache_mb or self.cache_mb > max_cache_mb) return error.InvalidConfiguration;
        if (self.read_target < min_read_target or self.read_target > max_read_target) return error.InvalidConfiguration;
        if (self.index_overlay) |path| {
            if (path.len == 0) return error.InvalidConfiguration;
        }
    }
};

/// Cumulative paged KV telemetry, aggregated across paged attention layers.
pub const Stats = struct {
    decode_steps: u64 = 0,
    prefill_blocks: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    bytes_read: u64 = 0,
    bytes_written: u64 = 0,
    /// Cumulative host-side prefetch resolution + cold-store fetch time (ns).
    io_ns: u64 = 0,

    pub fn hitRate(self: Stats) f64 {
        const total = self.hits + self.misses;
        if (total == 0) return 1.0;
        return @as(f64, @floatFromInt(self.hits)) / @as(f64, @floatFromInt(total));
    }

    pub fn missesPerStep(self: Stats) f64 {
        if (self.decode_steps == 0) return 0.0;
        return @as(f64, @floatFromInt(self.misses)) / @as(f64, @floatFromInt(self.decode_steps));
    }

    pub fn add(self: *Stats, other: Stats) void {
        self.decode_steps += other.decode_steps;
        self.prefill_blocks += other.prefill_blocks;
        self.hits += other.hits;
        self.misses += other.misses;
        self.evictions += other.evictions;
        self.bytes_read += other.bytes_read;
        self.bytes_written += other.bytes_written;
        self.io_ns += other.io_ns;
    }
};

test "default paged KV config is off and valid" {
    const cfg: Config = .{};
    try std.testing.expectEqual(Config.Mode.off, cfg.mode);
    try std.testing.expect(!cfg.isEnabled());
    try std.testing.expectEqual(Config.default_cache_mb, cfg.cache_mb);
    try std.testing.expectEqual(Config.default_read_target, cfg.read_target);
    try std.testing.expect(cfg.index_overlay == null);
    try std.testing.expect(cfg.layer_grouped_prefill);
    try cfg.validate();
}

test "paged KV config validates bounds and non-empty overlay path" {
    const enabled: Config = .{ .mode = .memory, .cache_mb = 256, .read_target = 32, .index_overlay = "/tmp/index.safetensors" };
    try std.testing.expect(enabled.isEnabled());
    try enabled.validate();

    const low_cache: Config = .{ .cache_mb = Config.min_cache_mb - 1 };
    try std.testing.expectError(error.InvalidConfiguration, low_cache.validate());

    const high_cache: Config = .{ .cache_mb = Config.max_cache_mb + 1 };
    try std.testing.expectError(error.InvalidConfiguration, high_cache.validate());

    const zero_target: Config = .{ .read_target = 0 };
    try std.testing.expectError(error.InvalidConfiguration, zero_target.validate());

    const high_target: Config = .{ .read_target = Config.max_read_target + 1 };
    try std.testing.expectError(error.InvalidConfiguration, high_target.validate());

    const empty_overlay: Config = .{ .index_overlay = "" };
    try std.testing.expectError(error.InvalidConfiguration, empty_overlay.validate());
}
