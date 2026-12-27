//! The engine core: tensor encodings, quantized block layouts, the model
//! containers (GGUF, safetensors), and the runtime state every family
//! shares (mapped weights, sessions, the prefix cache, drafting, observers).
//! Nothing here knows a family's layer schedule or prompt format.
pub const Backend = @import("backend.zig").Backend;
pub const encoding = @import("encoding.zig");
pub const quant = @import("quant/decode.zig");
pub const quant_encode = @import("quant/encode.zig");
pub const gguf = @import("formats/gguf.zig");
pub const safetensors = @import("formats/safetensors.zig");
pub const weights = @import("runtime/weights.zig");
pub const lora = @import("runtime/lora.zig");
pub const session = @import("runtime/session.zig");
pub const kv_paging = @import("runtime/kv_paging.zig");
pub const prefix_cache = @import("runtime/prefix_cache.zig");
pub const draft = @import("runtime/draft.zig");
pub const observer = @import("runtime/observer.zig");

test {
    _ = encoding;
    _ = quant;
    _ = quant_encode;
    _ = gguf;
    _ = safetensors;
    _ = weights;
    _ = lora;
    _ = session;
    _ = kv_paging;
    _ = prefix_cache;
    _ = draft;
    _ = observer;
    // Reached only through the modules that import them; their tests here.
    _ = @import("formats/gguf_writer.zig");
    _ = @import("quant/sample.zig");
}
