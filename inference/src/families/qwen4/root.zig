//! Qwen4 35B-A3B (`qwen4exp`): the text adapter, with its embedded
//! prediction block, its two executors, and the prompt profile. Its images
//! go through the Qwen3-VL projector (`families/qwen3vl`). `model.family` is
//! the chat registry entry; docs/models/qwen4.md holds the facts.
pub const model = @import("model.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const profile = @import("profile.zig");
pub const paged = @import("paged/root.zig");

test {
    _ = model;
    _ = cpu;
    _ = gpu;
    _ = profile;
    _ = paged;
}
