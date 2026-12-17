//! Building blocks several families share: pieces of a forward pass or a
//! plan that are not one family's. A block never names a family's layer
//! schedule; the vision projector is the one dispatcher, choosing the
//! family's adapter from the companion file.
/// The output readout the chat Metal plans share.
pub const chat_plan = @import("chat_plan.zig");

/// The vision encoders' shared pieces and the projector dispatcher.
pub const vision = struct {
    pub const attention_metal = @import("vision/attention_metal.zig");
    pub const plan_metal = @import("vision/plan_metal.zig");
    pub const projector = @import("vision/projector.zig");
    pub const rows_cpu = @import("vision/rows_cpu.zig");
};

/// The speech codecs' shared pieces: the windowed attention and its cache
/// on the CPU, and the Metal helper layer (weights, convolutions).
pub const codec = struct {
    pub const attention = @import("codec/attention.zig");
    pub const gpu = @import("codec/gpu.zig");
};

/// What binding a speech model's GGUF in transcribe.cpp's layout shares.
pub const audio_gguf = @import("audio_gguf.zig");

test {
    _ = chat_plan;
    _ = vision.attention_metal;
    _ = vision.plan_metal;
    _ = vision.projector;
    _ = vision.rows_cpu;
    _ = codec.attention;
    _ = codec.gpu;
    _ = audio_gguf;
}
