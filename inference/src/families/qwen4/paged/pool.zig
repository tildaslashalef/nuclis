//! Re-exports the shared per-layer bounded LRU pool (`core/runtime/kv_paging_pool.zig`)
//! for Qwen4's paged KV subsystem.
const shared = @import("../../../core/runtime/kv_paging_pool.zig");

pub const invalid_slot = shared.invalid_slot;
pub const BonusParams = shared.BonusParams;
pub const Stats = shared.Stats;
pub const LayerPool = shared.LayerPool;
pub const slotsPerLayer = shared.slotsPerLayer;
