//! Thin entry point for the `metal-check` artifact; keeps the module root at
//! `inference/` so `checks/metal/` can embed fixtures from `src/`.
pub const main = @import("checks/metal/main.zig").main;
