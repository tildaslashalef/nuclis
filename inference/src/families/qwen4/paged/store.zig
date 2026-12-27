//! Cold backing store interface (`Store`) and host-RAM simulator (`MemoryStore`)
//! for Qwen4 paged KV blocks.
//!
//! Each block is one packed `[K_block | V_block]` page of `page_bytes`
//! (4 KiB in FP8 E4M3FN, 8 KiB in F16, 16 KiB in F32 for Qwen4's 4-token QSA
//! blocks). `readBlocks` writes directly into destination slots inside a caller
//! pool buffer so both `MemoryStore` and `SsdStore` share a zero-copy contract.
const std = @import("std");
const Allocator = std.mem.Allocator;

/// One cold-store fetch request: load `logical_block` into `dst_slot`.
pub const Fetch = struct {
    logical_block: u32,
    dst_slot: u32,
};

/// Abstract cold backing store for paged KV blocks.
pub const Store = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        writeBlock: *const fn (ptr: *anyopaque, layer: usize, block_id: u32, page: []const u8) anyerror!void,
        readBlocks: *const fn (ptr: *anyopaque, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) anyerror!void,
        reset: *const fn (ptr: *anyopaque) void,
        deinit: *const fn (ptr: *anyopaque) void,
    };

    /// Persists one completed block's packed `[K | V]` bytes.
    pub fn writeBlock(self: Store, layer: usize, block_id: u32, page: []const u8) !void {
        return self.vtable.writeBlock(self.ptr, layer, block_id, page);
    }

    /// Reads `fetches` for `layer` directly into `pool_pages[dst_slot * page_bytes ..]`.
    pub fn readBlocks(self: Store, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) !void {
        if (fetches.len == 0) return;
        return self.vtable.readBlocks(self.ptr, layer, fetches, pool_pages, page_bytes);
    }

    /// Discards all stored blocks (called on session reset).
    pub fn reset(self: Store) void {
        self.vtable.reset(self.ptr);
    }

    /// Releases store storage and any OS resources.
    pub fn deinit(self: Store) void {
        self.vtable.deinit(self.ptr);
    }
};

/// Host-RAM cold backing store for `kv_paging.mode == .memory`.
/// Allocates fixed-size block chunks lazily per layer so short sessions pay
/// only for blocks actually written while preserving O(1) random block access.
pub const MemoryStore = struct {
    const chunk_blocks: usize = 256;

    alloc: Allocator,
    layers: usize,
    max_blocks: usize,
    page_bytes: usize,
    chunks_per_layer: usize,
    /// `[layer * chunks_per_layer + chunk_idx]`, each non-null slice is
    /// `chunk_blocks * page_bytes` bytes (or the tail chunk's exact size).
    chunks: []?[]u8,
    bytes_written: u64 = 0,
    bytes_read: u64 = 0,

    pub fn init(alloc: Allocator, layers: usize, max_blocks: usize, page_bytes: usize) !*MemoryStore {
        if (layers == 0 or page_bytes == 0) return error.InvalidShape;
        const self = try alloc.create(MemoryStore);
        errdefer alloc.destroy(self);
        const chunks_per_layer = if (max_blocks == 0) 0 else @divCeil(max_blocks, chunk_blocks);
        const total_chunks = try std.math.mul(usize, layers, chunks_per_layer);
        const chunks = try alloc.alloc(?[]u8, total_chunks);
        @memset(chunks, null);
        self.* = .{
            .alloc = alloc,
            .layers = layers,
            .max_blocks = max_blocks,
            .page_bytes = page_bytes,
            .chunks_per_layer = chunks_per_layer,
            .chunks = chunks,
        };
        return self;
    }

    pub fn store(self: *MemoryStore) Store {
        return .{ .ptr = self, .vtable = &vtable };
    }

    pub fn writeBlock(self: *MemoryStore, layer: usize, block_id: u32, page: []const u8) !void {
        if (layer >= self.layers or block_id >= self.max_blocks or page.len != self.page_bytes) return error.InvalidShape;
        const chunk_idx = block_id / chunk_blocks;
        const in_chunk = block_id % chunk_blocks;
        const slot_idx = layer * self.chunks_per_layer + chunk_idx;
        const buf = self.chunks[slot_idx] orelse blk: {
            const blocks_here = @min(chunk_blocks, self.max_blocks - chunk_idx * chunk_blocks);
            const bytes = std.math.mul(usize, blocks_here, self.page_bytes) catch return error.InvalidShape;
            const fresh = try self.alloc.alloc(u8, bytes);
            @memset(fresh, 0);
            self.chunks[slot_idx] = fresh;
            break :blk fresh;
        };
        @memcpy(buf[in_chunk * self.page_bytes ..][0..self.page_bytes], page);
        self.bytes_written += self.page_bytes;
    }

    pub fn readBlocks(self: *MemoryStore, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) !void {
        if (layer >= self.layers or page_bytes == 0 or page_bytes != self.page_bytes) return error.InvalidShape;
        const max_slots = pool_pages.len / page_bytes;
        for (fetches) |f| {
            if (f.logical_block >= self.max_blocks or f.dst_slot >= max_slots) return error.InvalidShape;
            const dst_off = @as(usize, f.dst_slot) * page_bytes;
            const chunk_idx = f.logical_block / chunk_blocks;
            const in_chunk = f.logical_block % chunk_blocks;
            const buf = self.chunks[layer * self.chunks_per_layer + chunk_idx] orelse return error.MissingBlock;
            @memcpy(pool_pages[dst_off..][0..page_bytes], buf[in_chunk * page_bytes ..][0..page_bytes]);
            self.bytes_read += page_bytes;
        }
    }

    pub fn reset(self: *MemoryStore) void {
        for (self.chunks) |*entry| {
            if (entry.*) |buf| {
                self.alloc.free(buf);
                entry.* = null;
            }
        }
        self.bytes_written = 0;
        self.bytes_read = 0;
    }

    pub fn deinit(self: *MemoryStore) void {
        self.reset();
        self.alloc.free(self.chunks);
        self.alloc.destroy(self);
    }

    const vtable: Store.VTable = .{
        .writeBlock = writeBlockErased,
        .readBlocks = readBlocksErased,
        .reset = resetErased,
        .deinit = deinitErased,
    };

    fn writeBlockErased(ptr: *anyopaque, layer: usize, block_id: u32, page: []const u8) anyerror!void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.writeBlock(layer, block_id, page);
    }

    fn readBlocksErased(ptr: *anyopaque, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) anyerror!void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.readBlocks(layer, fetches, pool_pages, page_bytes);
    }

    fn resetErased(ptr: *anyopaque) void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        self.reset();
    }

    fn deinitErased(ptr: *anyopaque) void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        self.deinit();
    }
};

test "MemoryStore writes, reads into target slots, resets, and rejects out-of-range blocks" {
    const alloc = std.testing.allocator;
    const ms = try MemoryStore.init(alloc, 2, 300, 64);
    const s = ms.store();
    defer s.deinit();

    var page_a: [64]u8 = undefined;
    var page_b: [64]u8 = undefined;
    @memset(&page_a, 0xA5);
    @memset(&page_b, 0x3C);
    try s.writeBlock(0, 5, &page_a);
    try s.writeBlock(1, 270, &page_b);

    var pool: [4 * 64]u8 = @splat(0);
    try s.readBlocks(0, &.{.{ .logical_block = 5, .dst_slot = 2 }}, &pool, 64);
    try s.readBlocks(1, &.{.{ .logical_block = 270, .dst_slot = 0 }}, &pool, 64);
    try std.testing.expectEqualSlices(u8, &page_b, pool[0..64]);
    try std.testing.expectEqualSlices(u8, &page_a, pool[128..192]);
    try std.testing.expectEqual(@as(u64, 128), ms.bytes_written);
    try std.testing.expectEqual(@as(u64, 128), ms.bytes_read);

    // Unwritten chunk and out-of-range requests are typed errors.
    try std.testing.expectError(error.MissingBlock, s.readBlocks(0, &.{.{ .logical_block = 290, .dst_slot = 0 }}, &pool, 64));
    try std.testing.expectError(error.InvalidShape, s.writeBlock(2, 0, &page_a));
    try std.testing.expectError(error.InvalidShape, s.readBlocks(0, &.{.{ .logical_block = 5, .dst_slot = 4 }}, &pool, 64));

    s.reset();
    try std.testing.expectError(error.MissingBlock, s.readBlocks(0, &.{.{ .logical_block = 5, .dst_slot = 0 }}, &pool, 64));
}
