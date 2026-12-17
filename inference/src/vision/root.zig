//! Vision through the companion projectors: an image becomes feature rows at
//! the language model's width, substituted for an image span's embedding
//! rows at prefill. The contract, each family's projector facts, and the
//! measurements live in docs/engine/vision.md.
/// One image span in a prompt: the placeholder-token run `[start, start +
/// count)` whose embedding rows are a projector's feature rows, with the
/// merged grid that sets its multi-axis RoPE positions.
pub const Span = struct { start: usize, count: usize, width_tokens: u32, height_tokens: u32 };
/// The largest token cap any family accepts (Inkling 2's); a setting
/// above a family's own maximum is clamped to it.
pub const max_image_tokens = 4096;

pub const image = @import("../media/image.zig");
pub const preprocess = @import("../media/preprocess.zig");
pub const qwen3vl = @import("../families/qwen3vl/model.zig");
pub const attention_metal = @import("../blocks/vision/attention_metal.zig");
pub const gemma4 = @import("../families/gemma4/vision.zig");
pub const inkling2v = @import("../families/inkling2/vision.zig");
pub const projector = @import("../blocks/vision/projector.zig");
pub const Projector = projector.Projector;
pub const Grid = projector.Grid;

test {
    _ = image;
    _ = preprocess;
    _ = qwen3vl;
    _ = gemma4;
    _ = inkling2v;
    _ = projector;
}
