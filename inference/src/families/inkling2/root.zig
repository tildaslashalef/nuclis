//! Inkling 2 Mini: the text adapter and its two executors, the DSpark draft
//! companion and its executors, the prompt profile, and the vision encoder
//! of its companion file. `model.family` is the chat registry entry;
//! docs/models/inkling2.md holds the facts.
pub const model = @import("model.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const draft = @import("draft.zig");
pub const draft_cpu = @import("draft_cpu.zig");
pub const draft_gpu = @import("draft_gpu.zig");
pub const profile = @import("profile.zig");
pub const vision = @import("vision.zig");
pub const vision_gpu = @import("vision_gpu.zig");
pub const paged = @import("paged/root.zig");

test {
    _ = model;
    _ = cpu;
    _ = gpu;
    _ = draft;
    _ = draft_cpu;
    _ = draft_gpu;
    _ = profile;
    _ = vision;
    _ = vision_gpu;
    _ = paged;
}
