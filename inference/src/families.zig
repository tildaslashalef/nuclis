//! The family registry: every model family's folder under `families/`, and
//! the table each kind's registry is built over. Adding a chat family is
//! its folder plus one entry in `chat`; the engine's `Adapter` enum and
//! executor union derive from it (`kinds/chat.zig`).
pub const gemma4 = @import("families/gemma4/root.zig");
pub const inkling2 = @import("families/inkling2/root.zig");
pub const qwen4 = @import("families/qwen4/root.zig");
pub const qwen3vl = @import("families/qwen3vl/root.zig");
pub const laya = @import("families/laya/root.zig");
pub const embeddinggemma = @import("families/embeddinggemma/root.zig");

/// The chat families, in lookup order. Each registers itself through its
/// `family` declaration.
pub const chat = [_]type{ gemma4.model.family, inkling2.model.family, qwen4.model.family };
/// The decision families (`kinds/decision.zig`).
pub const decision = [_]type{laya};
/// The embedding families (`kinds/embedding.zig`).
pub const embedding = [_]type{embeddinggemma};

test {
    _ = gemma4;
    _ = inkling2;
    _ = qwen4;
    _ = qwen3vl;
    _ = laya;
    _ = embeddinggemma;
}
