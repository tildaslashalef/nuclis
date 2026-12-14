//! Architecture adapters own metadata interpretation and named weight
//! bindings. This root is the adapter registry's table: the explicit
//! list the engine selects from by `general.architecture`. Container code
//! stays unaware of the adapters' equations, layer schedules, and prompt
//! conventions; it only knows that every family in the table exposes the
//! names `registry.zig` documents.
//!
//! Adding an architecture is one line in `table` plus the adapter's own
//! files: the `Adapter` enum and the engine's executor union are both
//! derived from the table, so nothing else in the tree lists the families.
const std = @import("std");
pub const registry_module = @import("registry.zig");

pub const qwen35 = @import("qwen35.zig");
pub const qwen35_runtime = @import("qwen35_runtime.zig");
pub const qwen35_metal = @import("qwen35_metal.zig");
pub const gemma4 = @import("gemma4.zig");
pub const gemma4_runtime = @import("gemma4_runtime.zig");
pub const gemma4_metal = @import("gemma4_metal.zig");
/// The output readout the two chat Metal plans share.
pub const chat_plan = @import("chat_plan.zig");
pub const muse_glimmer = @import("muse_glimmer.zig");
pub const muse_glimmer_runtime = @import("muse_glimmer_runtime.zig");
pub const muse_glimmer_metal = @import("muse_glimmer_metal.zig");
pub const inkling2 = @import("inkling2.zig");
pub const inkling2_runtime = @import("inkling2_runtime.zig");
pub const qwen4 = @import("qwen4.zig");
pub const qwen4_runtime = @import("qwen4_runtime.zig");
pub const qwen4_metal = @import("qwen4_metal.zig");
/// Muse Glimmer's DFlash draft companion (an architecture of its own, not a
/// registry family: the target binds it).
pub const dflash = @import("dflash.zig");
pub const dflash2 = @import("dflash2.zig");
pub const dflash2_runtime = @import("dflash2_runtime.zig");
/// Inkling 2 Mini's DSpark draft companion (bound by `inkling2.attachDraft`).
pub const dspark = @import("dspark.zig");
pub const dspark_runtime = @import("dspark_runtime.zig");
pub const inventory = @import("inventory.zig");
/// Generated random-weight models: test support for the `tiny_models` build.
pub const tiny = @import("tiny.zig");
/// Laya, the decision model: a ModernBERT encoder and a typed-decision head
/// from a safetensors checkpoint. Not a registry family: it decodes nothing.
pub const modernbert = @import("modernbert.zig");
pub const modernbert_runtime = @import("modernbert_runtime.zig");
pub const laya = @import("laya.zig");
pub const laya_metal = @import("laya_metal.zig");
pub const clef = @import("clef.zig");
/// EmbeddingGemma 2, the embedding model. Not a registry family: it decodes nothing.
pub const embeddinggemma = @import("embeddinggemma.zig");
pub const embeddinggemma_runtime = @import("embeddinggemma_runtime.zig");
/// Qwen3-TTS, the speech model: a talker and a code predictor from a
/// safetensors checkpoint. Not a registry family: it decodes into codes.
pub const qwen3_tts = @import("qwen3_tts.zig");
pub const qwen3_tts_runtime = @import("qwen3_tts_runtime.zig");
pub const qwen3_tts_metal = @import("qwen3_tts_metal.zig");
/// Fish Audio Drama 3, the speech model: a hybrid MoE backbone and a
/// codebook tower from one GGUF. Not a registry family: it decodes frames.
pub const drama3 = @import("drama3.zig");
pub const drama3_runtime = @import("drama3_runtime.zig");
pub const drama3_metal = @import("drama3_metal.zig");
pub const drama3_text = @import("drama3_text.zig");
pub const drama3_sampler = @import("drama3_sampler.zig");
pub const drama3_speech = @import("drama3_speech.zig");
/// OmniVoice / VoiceTut-TTS, the masked-diffusion speech model in `audio.cpp`'s
/// single-GGUF container. Not a registry family: it decodes audio codebooks.
pub const omnivoice = @import("omnivoice.zig");
pub const omnivoice_text = @import("omnivoice_text.zig");
pub const omnivoice_runtime = @import("omnivoice_runtime.zig");
pub const omnivoice_metal = @import("omnivoice_metal.zig");
pub const omnivoice_speech = @import("omnivoice_speech.zig");

/// The registered families, in lookup order. Each registers itself through
/// its `family` declaration.
pub const table = [_]type{ qwen35.family, gemma4.family, muse_glimmer.family, inkling2.family, qwen4.family };

pub const Registry = registry_module.Registry;
pub const BindError = registry_module.BindError;
pub const LayerKind = registry_module.LayerKind;
pub const Summary = registry_module.Summary;

pub const registry = Registry(&table);
/// The adapter for a `general.architecture` id: what makes a GGUF
/// *runnable* as opposed to merely parseable.
pub const Adapter = registry.Adapter;
/// The architecture ids the tree has, for diagnostics naming them.
pub const known = registry.known;
pub const adapterFor = registry.adapterFor;
pub const select = registry.select;

/// Refuses image spans a prefill cannot walk: each must hold at least one
/// row, start at or after the previous one's end, and end within `tokens`.
pub fn checkSpans(tokens: usize, spans: []const @import("../vision/root.zig").Span) error{InvalidShape}!void {
    var end: usize = 0;
    for (spans) |sp| {
        if (sp.count == 0 or sp.start < end or sp.start > tokens or sp.count > tokens - sp.start) return error.InvalidShape;
        end = sp.start + sp.count;
    }
}

test "image spans must be ordered, non-empty, and inside the prompt" {
    const S = @import("../vision/root.zig").Span;
    try checkSpans(8, &[_]S{ .{ .start = 1, .count = 3, .width_tokens = 3, .height_tokens = 1 }, .{ .start = 4, .count = 4, .width_tokens = 2, .height_tokens = 2 } });
    try std.testing.expectError(error.InvalidShape, checkSpans(8, &[_]S{.{ .start = 6, .count = 3, .width_tokens = 3, .height_tokens = 1 }}));
    try std.testing.expectError(error.InvalidShape, checkSpans(8, &[_]S{.{ .start = 9, .count = 0, .width_tokens = 0, .height_tokens = 0 }}));
    try std.testing.expectError(error.InvalidShape, checkSpans(8, &[_]S{.{ .start = 2, .count = 0, .width_tokens = 0, .height_tokens = 0 }}));
    try std.testing.expectError(error.InvalidShape, checkSpans(8, &[_]S{ .{ .start = 4, .count = 2, .width_tokens = 2, .height_tokens = 1 }, .{ .start = 1, .count = 2, .width_tokens = 2, .height_tokens = 1 } }));
}

test "adapters are looked up by architecture id" {
    try std.testing.expectEqual(Adapter.qwen35, adapterFor("qwen35").?);
    try std.testing.expect(adapterFor("clip") == null);
    try std.testing.expect(adapterFor("") == null);
    try std.testing.expectEqual(Adapter.gemma4, try select("gemma4"));
    try std.testing.expectError(error.UnknownArchitecture, select("gemma3"));
    try std.testing.expect(registry.executableEncoding(.qwen35, 12) and !registry.executableEncoding(.qwen35, 2));
    try std.testing.expect(registry.executableEncoding(.gemma4, 2) and registry.executableEncoding(.gemma4, 30) and !registry.executableEncoding(.gemma4, 10));
    try std.testing.expectEqual(5, known.len);
    try std.testing.expectEqualStrings("qwen35", known[0]);
    try std.testing.expectEqualStrings("gemma4", known[1]);
    try std.testing.expectEqualStrings("muse-glimmer", known[2]);
    try std.testing.expectEqual(Adapter.@"muse-glimmer", try select("muse-glimmer"));
    try std.testing.expect(registry.executableEncoding(.@"muse-glimmer", 13) and !registry.executableEncoding(.@"muse-glimmer", 30));
    try std.testing.expectEqual(Adapter.inkling2_loop, try select("inkling2_loop"));
    // The first encoding, which the Hub no longer serves, is refused.
    try std.testing.expectError(error.UnknownArchitecture, select("inkling2"));
    try std.testing.expect(registry.executableEncoding(.inkling2_loop, 40) and !registry.executableEncoding(.inkling2_loop, 12));
    try std.testing.expectEqual(Adapter.qwen4exp, try select("qwen4exp"));
    try std.testing.expect(registry.executableEncoding(.qwen4exp, 20) and !registry.executableEncoding(.qwen4exp, 2));
}

test "validate through the registry reaches the third family" {
    var doc = try muse_glimmer.inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const summary = try registry.validate(.@"muse-glimmer", std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 52), summary.decoder_layers);
    try std.testing.expectEqual(@as(u32, 731), summary.text_tensors);
    try std.testing.expectEqualStrings("global_attention", summary.layer_kinds[1].kind);
    try std.testing.expectError(error.UnsupportedArchitecture, registry.validate(.gemma4, std.testing.allocator, &doc));
}

test "validate through the registry is the adapter's binding summary" {
    var doc = try qwen35.inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const summary = try registry.validate(.qwen35, std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 64), summary.decoder_layers);
    try std.testing.expectEqual(@as(u32, 851), summary.text_tensors);
    try std.testing.expectEqualStrings("delta_net", summary.layer_kinds[1].kind);
}

test "validate through the registry reaches the second family" {
    var doc = try gemma4.inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const summary = try registry.validate(.gemma4, std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 48), summary.decoder_layers);
    try std.testing.expectEqualStrings("global_attention", summary.layer_kinds[1].kind);
    try std.testing.expectError(error.UnsupportedArchitecture, registry.validate(.qwen35, std.testing.allocator, &doc));
}

test {
    _ = registry_module;
    _ = inventory;
    _ = tiny;
    _ = qwen35;
    _ = qwen35_runtime;
    _ = gemma4;
    _ = gemma4_runtime;
    _ = gemma4_metal;
    _ = chat_plan;
    _ = muse_glimmer;
    _ = muse_glimmer_runtime;
    _ = inkling2_runtime;
    _ = qwen4;
    _ = qwen4_runtime;
    _ = qwen4_metal;
    _ = muse_glimmer_metal;
    _ = modernbert;
    _ = modernbert_runtime;
    _ = laya;
    _ = laya_metal;
    _ = clef;
    _ = embeddinggemma;
    _ = embeddinggemma_runtime;
    _ = qwen3_tts;
    _ = qwen3_tts_runtime;
    _ = qwen3_tts_metal;
    _ = drama3;
    _ = drama3_runtime;
    _ = drama3_metal;
    _ = drama3_text;
    _ = drama3_sampler;
    _ = drama3_speech;
    _ = omnivoice;
    _ = omnivoice_text;
    _ = omnivoice_runtime;
    _ = omnivoice_metal;
    _ = omnivoice_speech;
    _ = dflash;
    _ = dflash2;
    _ = dflash2_runtime;
    _ = dspark;
    _ = dspark_runtime;
}
