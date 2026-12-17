//! Thin entry point for the `verify-harness` artifact; keeps the module root
//! at `inference/` so the family checks in `checks/` can embed fixtures from `src/`.
pub const main = @import("checks/harness.zig").main;

test {
    _ = @import("checks/harness.zig");
}
