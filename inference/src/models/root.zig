//! Architecture adapters own metadata interpretation and named weight
//! bindings. This root is the adapter registry: the engine selects from
//! `table` by `general.architecture`. Container code stays unaware of the
//! adapters' equations, layer schedules, and prompt conventions; it only
//! knows that every family in the table exposes the names `kinds/chat.zig`
//! documents.
//!
//! The chat families live under `families/` and are listed once, in
//! `families.zig` (`chat`); the names below alias them for existing callers.
//! The `Adapter` enum and the engine's executor union are derived from the
//! table, so nothing else in the tree lists the families.
const std = @import("std");
pub const registry_module = @import("../kinds/chat.zig");
const families = @import("../families.zig");

pub const gemma4 = families.gemma4.model;
pub const gemma4_runtime = families.gemma4.cpu;
pub const gemma4_metal = families.gemma4.gpu;
/// The output readout the two chat Metal plans share.
pub const chat_plan = @import("../blocks/chat_plan.zig");
pub const inkling2 = families.inkling2.model;
pub const inkling2_runtime = families.inkling2.cpu;
pub const qwen4 = families.qwen4.model;
pub const qwen4_runtime = families.qwen4.cpu;
pub const qwen4_metal = families.qwen4.gpu;
/// Inkling 2 Mini's DSpark draft companion (bound by `inkling2.attachDraft`).
pub const dspark = families.inkling2.draft;
pub const dspark_runtime = families.inkling2.draft_cpu;
pub const inventory = @import("inventory.zig");
/// Generated random-weight models: test support for the `tiny_models` build.
pub const tiny = @import("tiny.zig");
/// Laya, the decision model: a ModernBERT encoder and a typed-decision head
/// from a safetensors checkpoint. Not a registry family: it decodes nothing.
pub const modernbert = @import("modernbert.zig");
pub const modernbert_runtime = @import("modernbert_runtime.zig");
pub const laya = @import("laya.zig");
pub const laya_metal = @import("laya_metal.zig");
/// EmbeddingGemma 2, the embedding model. Not a registry family: it decodes nothing.
pub const embeddinggemma = @import("embeddinggemma.zig");
pub const embeddinggemma_runtime = @import("embeddinggemma_runtime.zig");
/// Qwen3-TTS, the speech model: a talker and a code predictor from a
/// safetensors checkpoint. Not a registry family: it decodes into codes.
pub const qwen3_tts = @import("qwen3_tts.zig");
pub const qwen3_tts_runtime = @import("qwen3_tts_runtime.zig");
pub const qwen3_tts_metal = @import("qwen3_tts_metal.zig");

/// The registered families, in lookup order (`families.chat`). Each
/// registers itself through its `family` declaration.
pub const table = families.chat;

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
    try std.testing.expectEqual(Adapter.gemma4, adapterFor("gemma4").?);
    try std.testing.expect(adapterFor("clip") == null);
    try std.testing.expect(adapterFor("") == null);
    try std.testing.expectEqual(Adapter.gemma4, try select("gemma4"));
    try std.testing.expectError(error.UnknownArchitecture, select("gemma3"));
    try std.testing.expect(registry.executableEncoding(.gemma4, 2) and registry.executableEncoding(.gemma4, 30) and !registry.executableEncoding(.gemma4, 10));
    try std.testing.expectEqual(3, known.len);
    try std.testing.expectEqualStrings("gemma4", known[0]);
    try std.testing.expectEqualStrings("inkling2_loop", known[1]);
    try std.testing.expectEqual(Adapter.inkling2_loop, try select("inkling2_loop"));
    // The first encoding, which the Hub no longer serves, is refused.
    try std.testing.expectError(error.UnknownArchitecture, select("inkling2"));
    try std.testing.expect(registry.executableEncoding(.inkling2_loop, 40) and !registry.executableEncoding(.inkling2_loop, 12));
    try std.testing.expectEqual(Adapter.qwen4exp, try select("qwen4exp"));
    try std.testing.expect(registry.executableEncoding(.qwen4exp, 20) and !registry.executableEncoding(.qwen4exp, 2));
}

test "validate through the registry is the adapter's binding summary" {
    var doc = try qwen4.inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const summary = try registry.validate(.qwen4exp, std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 40), summary.decoder_layers);
    try std.testing.expectEqual(@as(u32, 1), summary.auxiliary_prediction_layers);
    try std.testing.expectEqual(@as(u32, 912), summary.text_tensors + summary.auxiliary_tensors);
}

test "validate through the registry reaches the second family" {
    var doc = try gemma4.inventoryDocumentE4b(std.testing.allocator);
    defer doc.deinit();
    const summary = try registry.validate(.gemma4, std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 42), summary.decoder_layers);
    try std.testing.expectEqualStrings("global_attention", summary.layer_kinds[1].kind);
    try std.testing.expectError(error.UnsupportedArchitecture, registry.validate(.qwen4exp, std.testing.allocator, &doc));
}

test {
    _ = registry_module;
    _ = inventory;
    _ = tiny;
    _ = gemma4;
    _ = gemma4_runtime;
    _ = gemma4_metal;
    _ = chat_plan;
    _ = inkling2_runtime;
    _ = qwen4;
    _ = qwen4_runtime;
    _ = qwen4_metal;
    _ = modernbert;
    _ = modernbert_runtime;
    _ = laya;
    _ = laya_metal;
    _ = embeddinggemma;
    _ = embeddinggemma_runtime;
    _ = qwen3_tts;
    _ = qwen3_tts_runtime;
    _ = qwen3_tts_metal;
    _ = dspark;
    _ = dspark_runtime;
}
