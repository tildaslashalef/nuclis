//! Re-exports the shared cold backing store (`core/runtime/kv_paging_store.zig`)
//! for Qwen4's paged KV subsystem.
const shared = @import("../../../core/runtime/kv_paging_store.zig");

pub const Fetch = shared.Fetch;
pub const Store = shared.Store;
pub const MemoryStore = shared.MemoryStore;
pub const SsdStore = shared.SsdStore;
