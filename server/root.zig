//! `nuclis serve`: the HTTP transport, request scheduling, and the services
//! behind its routes.
//!
//! It imports `app`, `inference`, and `term`, never `agent` or `cli`. Wiring
//! lives in the root `build.zig`.

const std = @import("std");
const app = @import("app");
const inference = @import("inference");
const term = @import("term");

test "server sees app, inference, and term" {
    try std.testing.expect(@typeInfo(app) == .@"struct");
    try std.testing.expect(@typeInfo(inference) == .@"struct");
    try std.testing.expect(@typeInfo(term) == .@"struct");
}
