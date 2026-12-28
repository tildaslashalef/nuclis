//! Isolated paged KV cache subsystem for Qwen4 (`qwen4exp`).
//!
//! Only active when `engine.kv_paging.mode != .off`; default runs never
//! allocate paged state or touch paged Metal kernels.
pub const config = @import("config.zig");
pub const store = @import("store.zig");
pub const pool = @import("pool.zig");
pub const index_overlay = @import("index_overlay.zig");
pub const prefill = @import("prefill.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const Config = config.Config;
pub const Mode = config.Mode;
pub const supportsMode = config.supportsMode;

test {
    _ = config;
    _ = store;
    _ = pool;
    _ = index_overlay;
    _ = prefill;
    _ = cpu;
    _ = gpu;
}
