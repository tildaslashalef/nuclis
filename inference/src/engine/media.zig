//! The engine's media companions and what they hand the loop: a loaded
//! vision projector or audio encoder, one prepared image or clip, and the
//! spans and rows a media prompt prefills with. `Engine` loads and runs the
//! companions (`loadVision`, `encodeImage`, `loadAudio`, `encodeAudio`);
//! `runLoop` consumes `ImagePrefill`.
const std = @import("std");
const inference = @import("../root.zig");
const Backend = @import("model.zig").Backend;
const gemma4a = inference.audio.gemma4a;

/// A loaded companion projector on the engine's backend. Heap-allocated so
/// the projector's binding has a stable address for its executor to borrow.
pub const Vision = struct {
    mapped: inference.weights.Mapped,
    projector: inference.vision.Projector,
    pub fn deinit(self: *Vision, alloc: std.mem.Allocator, io: std.Io) void {
        self.projector.deinit();
        self.mapped.deinit(io);
        alloc.destroy(self);
    }
};

/// A companion file's `gemma4a` audio encoder on the engine's backend, with
/// its mel bank. Heap-allocated: the executor borrows `binding`.
pub const Audio = struct {
    mapped: inference.weights.Mapped,
    binding: gemma4a.Binding,
    bank: inference.audio.mel.Bank,
    executor: union(Backend) {
        cpu: gemma4a.Runtime,
        metal: gemma4a.Plan,
    },
    pub fn deinit(self: *Audio, alloc: std.mem.Allocator, io: std.Io) void {
        switch (self.executor) {
            inline else => |*e| e.deinit(),
        }
        self.mapped.deinit(io);
        alloc.destroy(self);
    }
};

/// The longest clip a prompt takes (`gemma4a.max_seconds`). A longer one is
/// `AudioTooLong`, never cut.
pub const max_audio_seconds = gemma4a.max_seconds;

/// One clip after the encoder: its rows (`tokens ×` the model width,
/// caller-owned) and its length at 16 kHz.
pub const PreparedAudio = struct {
    tokens: u32,
    features: []f32,
    samples: u64,
};

/// One image after preprocessing and the projector: its token grid and the
/// feature rows (`width_tokens · height_tokens ×` the model width), caller-owned,
/// with the decoded pixel size for the caller's display.
pub const PreparedImage = struct {
    width_tokens: u32,
    height_tokens: u32,
    features: []f32,
    width: u32 = 0,
    height: u32 = 0,
    pub fn tokens(self: PreparedImage) usize {
        return @as(usize, self.width_tokens) * self.height_tokens;
    }
};

/// Image spans and their projector features for a vision prompt, consumed at
/// prefill. Speculation is off on this path; the decode loop is unchanged.
pub const ImagePrefill = struct { spans: []const inference.vision.Span, features: []const f32 };
/// `Engine.mediaSpans`'s owned result; `value` is what `runLoop` takes.
pub const MediaPrefill = struct {
    spans: []inference.vision.Span,
    features: []f32,
    pub fn value(self: MediaPrefill) ImagePrefill {
        return .{ .spans = self.spans, .features = self.features };
    }
    pub fn deinit(self: *MediaPrefill, alloc: std.mem.Allocator) void {
        alloc.free(self.spans);
        alloc.free(self.features);
        self.* = undefined;
    }
};
