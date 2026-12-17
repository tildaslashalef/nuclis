//! The terminal toolkit and command-output kit: styling, layout, input, and
//! the renderers that turn result types into human-readable and
//! machine-readable output.
//!
//! It sits at the bottom of the application stack and imports nothing of
//! nuclis's own packages, so `server` and `cli` can both build on it. Wiring
//! lives in the root `build.zig`; a new import here breaks that rule.

const std = @import("std");

test "term compiles as its own unit" {
    try std.testing.expect(@import("builtin").is_test);
}
