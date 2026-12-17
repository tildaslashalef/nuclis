//! Media decoding shared by the vision and audio encoders: images to pixels
//! and resized tensors, clips to 16 kHz samples, and log-mel frames through
//! the FFT. Platform decoders sit behind the Objective-C bridges on macOS.
pub const image = @import("image.zig");
pub const preprocess = @import("preprocess.zig");
pub const audio = @import("audio.zig");
pub const mel = @import("mel.zig");
pub const fft = @import("fft.zig");

test {
    _ = image;
    _ = preprocess;
    _ = audio;
    _ = mel;
    _ = fft;
}
