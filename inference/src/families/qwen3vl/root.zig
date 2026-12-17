//! The Qwen3-VL vision projector (Qwen4's companion file): the CPU
//! reference and its Metal plan. Not a chat family; Gemma 4's and Inkling
//! 2's encoders reuse its binder and errors.
pub const model = @import("model.zig");
pub const gpu = @import("gpu.zig");

test {
    _ = model;
    _ = gpu;
}
