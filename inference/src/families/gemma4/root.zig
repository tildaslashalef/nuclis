//! Gemma 4 (the E4B, and MedGemma 2 E4B, which shares its shape): the text
//! adapter and its two executors, the assistant draft heads, the prompt
//! profiles, and the vision and audio encoders of its companion file.
//! `model.family` is the chat registry entry; docs/models/gemma4.md holds
//! the facts.
pub const model = @import("model.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");
pub const draft = @import("draft.zig");
pub const profile = @import("profile.zig");
pub const profile_e = @import("profile_e.zig");
pub const vision = @import("vision.zig");
pub const vision_gpu = @import("vision_gpu.zig");
pub const audio = @import("audio.zig");
pub const audio_gpu = @import("audio_gpu.zig");

test {
    _ = model;
    _ = cpu;
    _ = gpu;
    _ = draft;
    _ = profile;
    _ = profile_e;
    _ = vision;
    _ = vision_gpu;
    _ = audio;
    _ = audio_gpu;
}
