//! Isolated paged KV cache subsystem for Inkling 2 (`inkling2_loop`).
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
