//! The headless agent: the loop, its tools, sessions, events, and diffs.
//!
//! It imports `app` and `inference` only, never `term` or `server`: a
//! front end (the chat surface in `cli`, or `server`) renders the events it
//! emits. Wiring lives in the root `build.zig`.

const std = @import("std");
const app = @import("app");
const inference = @import("inference");

test "agent sees app and inference" {
    try std.testing.expect(@typeInfo(app) == .@"struct");
    try std.testing.expect(@typeInfo(inference) == .@"struct");
}
