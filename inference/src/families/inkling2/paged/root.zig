//! Isolated paged KV cache subsystem for Inkling 2 (`inkling2_loop`).
//!
//! Only active when `engine.kv_paging.mode != .off`; default runs never
//! allocate paged state or touch paged Metal kernels.
pub const config = @import("config.zig");
pub const store = @import("../../../core/runtime/kv_paging_store.zig");
pub const pool = @import("../../../core/runtime/kv_paging_pool.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const prefill = @import("prefill.zig");

pub const Config = config.Config;
pub const Mode = config.Mode;
pub const Stats = config.Stats;
pub const supportsMode = config.supportsMode;

test {
    _ = config;
    _ = cpu;
    _ = prefill;
}
