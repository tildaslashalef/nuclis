//! EmbeddingGemma 2, the embedding family: metadata validation and weight
//! binding (`model`), the F32 CPU reference (`cpu`), and the Metal plan
//! (`gpu`). It decodes nothing; `kinds/embedding.zig` is the contract it
//! implements. Its projector binds through the Gemma 4 vision blocks.
pub const model = @import("model.zig");
pub const cpu = @import("cpu.zig");
pub const gpu = @import("gpu.zig");

test {
    _ = model;
    _ = cpu;
    _ = gpu;
}
