//! What the transcription slot holds: Nemotron ASR, opened from its GGUF or
//! a checkpoint directory, or Cohere Transcribe, from its GGUF. Opened, used,
//! and closed by the GPU worker only. docs/guide/api-transcription.md.
const std = @import("std");
const inference = @import("inference");
const audio_catalog = @import("../../audio/catalog.zig");
const config = @import("../../config.zig");
const slot_mod = @import("../slot.zig");

const asr = inference.audio.nemotron_asr;
const cohere = inference.audio.cohere_transcribe;

pub const Slot = slot_mod.Slot(Model, .transcription);

pub const Model = struct {
    gpa: std.mem.Allocator,
    engine: Engine,

    pub const Engine = union(audio_catalog.Recognizer) {
        nemotron_asr: *asr.Model,
        cohere_transcribe: *cohere.Model,
    };

    /// Device memory it created beside its files.
    pub fn deviceBytes(self: *const Model) u64 {
        return switch (self.engine) {
            .nemotron_asr => |m| m.deviceBytes(),
            .cohere_transcribe => |m| m.deviceBytes(),
        };
    }
};

/// The slot's constructor: the model at `directory`, a directory or a GGUF,
/// on the engine its header names now.
pub fn open(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, options: Slot.Options) anyerror!*Model {
    const model = try gpa.create(Model);
    errdefer gpa.destroy(model);
    var diag: config.Diagnostic = .{};
    model.* = .{ .gpa = gpa, .engine = switch (try audio_catalog.recognizer(gpa, io, directory, &diag)) {
        .nemotron_asr => .{ .nemotron_asr = try openNemotron(gpa, io, directory, options) },
        .cohere_transcribe => .{ .cohere_transcribe = try openCohere(gpa, io, directory, options) },
    } };
    return model;
}

/// The slot's destructor.
pub fn close(model: *Model, io: std.Io) void {
    switch (model.engine) {
        .nemotron_asr => |m| m.close(),
        .cohere_transcribe => |m| m.close(io),
    }
    model.gpa.destroy(model);
}

/// The model, with its Metal plan when the server runs on Metal.
fn openNemotron(gpa: std.mem.Allocator, io: std.Io, directory: []const u8, options: Slot.Options) !*asr.Model {
    const model = try asr.Model.open(gpa, io, directory);
    errdefer model.close();
    if (options.metal) try model.openMetal();
    return model;
}

/// The GGUF, with its Metal plan when the server runs on Metal: room for a
/// whole group, the boundary head, and what each stream keeps for the word
/// times, made here and not by the first file that needs them, so that what
/// the budget counts does not grow later.
fn openCohere(gpa: std.mem.Allocator, io: std.Io, path: []const u8, options: Slot.Options) !*cohere.Model {
    const model = try cohere.Model.open(gpa, io, path);
    errdefer model.close(io);
    if (options.metal) {
        try model.openMetal();
        const plan = model.metal.?; // checked: `openMetal` set it
        try plan.reserve(cohere.max_group);
        try plan.openHeads(&model.binding);
        const heads = &plan.times.?; // checked: `openHeads` set it
        for (0..cohere.max_group) |stream| try heads.reserve(plan.alloc, &plan.backend, stream);
    }
    return model;
}
