//! Shared application state: configuration, the catalogue and model
//! registry, paths under the data root, the completer, wire formats, and the
//! web tools.
//!
//! It imports `inference` only, through its public root, never a family's
//! internals; `agent`, `server`, and `cli` build on it. Wiring lives in the
//! root `build.zig`.

const std = @import("std");
const inference = @import("inference");

test "app sees the inference package" {
    try std.testing.expect(@typeInfo(inference) == .@"struct");
}
