//! Media decoding shared by the vision and audio encoders: images to pixels
//! and resized tensors, clips to 16 kHz samples, and log-mel frames through
//! the FFT. Platform decoders sit behind the Objective-C bridges on macOS.
pub const image = @import("image.zig");
pub const preprocess = @import("preprocess.zig");
pub const audio = @import("audio.zig");
pub const mel = @import("mel.zig");
pub const fft = @import("fft.zig");
/// One image span in a prompt, and the largest image token cap; both are
/// declared beside the projectors (`vision/root.zig`).
pub const Span = @import("../vision/root.zig").Span;
pub const max_image_tokens = @import("../vision/root.zig").max_image_tokens;

test {
    _ = image;
    _ = preprocess;
    _ = audio;
    _ = mel;
    _ = fft;
}
