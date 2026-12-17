//! Laya, the decision family: a ModernBERT encoder (`encoder`, its CPU
//! forward `encoder_cpu`) under a typed-decision head (`model`, its Metal
//! plan `gpu`), and the input contract and calibration (`profile`). It
//! decodes nothing; `kinds/decision.zig` is the contract it implements.
pub const encoder = @import("encoder.zig");
pub const encoder_cpu = @import("encoder_cpu.zig");
pub const model = @import("model.zig");
pub const gpu = @import("gpu.zig");
pub const profile = @import("profile.zig");
pub const Backend = model.Backend;

test {
    _ = encoder;
    _ = encoder_cpu;
    _ = model;
    _ = gpu;
    _ = profile;
}
