//! Isolated paged KV cache subsystem for Qwen4 (`qwen4exp`).
//!
//! Only active when `engine.kv_paging.mode != .off`; default runs never
//! allocate paged state or touch paged Metal kernels.
pub const config = @import("config.zig");
pub const Config = config.Config;
pub const Mode = config.Mode;
pub const supportsMode = config.supportsMode;

test {
    _ = config;
}
