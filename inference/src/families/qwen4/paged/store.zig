//! Cold backing store interface (`Store`), host-RAM simulator (`MemoryStore`),
//! and direct-I/O NVMe backing store (`SsdStore`) for Qwen4 paged KV blocks.
//!
//! Each block is one packed `[K_block | V_block]` page of `page_bytes`
//! (4 KiB in FP8 E4M3FN, 8 KiB in F16, 16 KiB in F32 for Qwen4's 4-token QSA
//! blocks). `readBlocks` writes directly into destination slots inside a caller
//! pool buffer so both `MemoryStore` and `SsdStore` share a zero-copy contract.
const std = @import("std");
const builtin = @import("builtin");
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
        writeBlocks: *const fn (ptr: *anyopaque, layer: usize, start_block: u32, pages: []const u8) anyerror!void,
        readBlocks: *const fn (ptr: *anyopaque, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) anyerror!void,
        bytesRead: *const fn (ptr: *anyopaque) u64,
        bytesWritten: *const fn (ptr: *anyopaque) u64,
        reset: *const fn (ptr: *anyopaque) void,
        deinit: *const fn (ptr: *anyopaque) void,
    };

    /// Persists one completed block's packed `[K | V]` bytes.
    pub fn writeBlock(self: Store, layer: usize, block_id: u32, page: []const u8) !void {
        return self.vtable.writeBlock(self.ptr, layer, block_id, page);
    }

    /// Persists a contiguous range of completed blocks `[start_block .. start_block + count)`
    /// from `pages` (`count * page_bytes` bytes).
    pub fn writeBlocks(self: Store, layer: usize, start_block: u32, pages: []const u8) !void {
        if (pages.len == 0) return;
        return self.vtable.writeBlocks(self.ptr, layer, start_block, pages);
    }

    /// Reads `fetches` for `layer` directly into `pool_pages[dst_slot * page_bytes ..]`.
    pub fn readBlocks(self: Store, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) !void {
        if (fetches.len == 0) return;
        return self.vtable.readBlocks(self.ptr, layer, fetches, pool_pages, page_bytes);
    }

    /// Cumulative bytes read from the cold backing store since init or reset.
    pub fn bytesRead(self: Store) u64 {
        return self.vtable.bytesRead(self.ptr);
    }

    /// Cumulative bytes written to the cold backing store since init or reset.
    pub fn bytesWritten(self: Store) u64 {
        return self.vtable.bytesWritten(self.ptr);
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

    pub fn writeBlocks(self: *MemoryStore, layer: usize, start_block: u32, pages: []const u8) !void {
        if (pages.len == 0) return;
        if (pages.len % self.page_bytes != 0) return error.InvalidShape;
        const count = pages.len / self.page_bytes;
        if (@as(usize, start_block) > self.max_blocks or count > self.max_blocks - @as(usize, start_block)) return error.InvalidShape;
        for (0..count) |i| {
            try self.writeBlock(layer, @intCast(@as(usize, start_block) + i), pages[i * self.page_bytes ..][0..self.page_bytes]);
        }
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
        .writeBlocks = writeBlocksErased,
        .readBlocks = readBlocksErased,
        .bytesRead = bytesReadErased,
        .bytesWritten = bytesWrittenErased,
        .reset = resetErased,
        .deinit = deinitErased,
    };

    fn writeBlockErased(ptr: *anyopaque, layer: usize, block_id: u32, page: []const u8) anyerror!void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.writeBlock(layer, block_id, page);
    }

    fn writeBlocksErased(ptr: *anyopaque, layer: usize, start_block: u32, pages: []const u8) anyerror!void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.writeBlocks(layer, start_block, pages);
    }

    fn readBlocksErased(ptr: *anyopaque, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) anyerror!void {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.readBlocks(layer, fetches, pool_pages, page_bytes);
    }

    fn bytesReadErased(ptr: *anyopaque) u64 {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.bytes_read;
    }

    fn bytesWrittenErased(ptr: *anyopaque) u64 {
        const self: *MemoryStore = @ptrCast(@alignCast(ptr));
        return self.bytes_written;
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

/// Direct-I/O NVMe backing store for `kv_paging.mode == .ssd`.
///
/// Opens an ephemeral file under `cache_dir` (typically `$NUCLIS_HOME/cache/kv`,
/// falling back to `/tmp`), immediately unlinks its directory entry so even
/// hard termination leaves zero stale multi-GiB files, enables `F_NOCACHE` and
/// disables read-ahead on macOS, and serves multi-page reads through a
/// persistent 8-thread `pread` worker pool writing straight into shared GPU
/// pool memory.
pub const SsdStore = struct {
    pub const worker_count: usize = 8;

    const darwin_f_rdahead: c_int = 45;
    const darwin_f_nocache: c_int = 48;

    const BatchJob = struct {
        layer: usize = 0,
        fetches: []const Fetch = &.{},
        pool_pages: []u8 = &.{},
        page_bytes: usize = 0,
    };

    alloc: Allocator,
    io: std.Io,
    file: std.Io.File,
    layers: usize,
    max_blocks: usize,
    page_bytes: usize,
    /// Bitset over `layers * max_blocks` marking written blocks so reads of
    /// unwritten blocks fail with `error.MissingBlock`.
    written: []u64,
    bytes_written: u64 = 0,
    bytes_read: u64 = 0,
    // Persistent worker pool state (spawned lazily on first multi-page read).
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    job: BatchJob = .{},
    next_index: std.atomic.Value(usize) = .init(0),
    remaining_workers: std.atomic.Value(usize) = .init(0),
    generation: u64 = 0,
    stopping: bool = false,
    batch_err: ?anyerror = null,
    workers: [worker_count]std.Thread = undefined,
    spawned: usize = 0,

    var file_seq: std.atomic.Value(u64) = .init(0);

    pub fn init(alloc: Allocator, io: std.Io, cache_dir: ?[]const u8, layers: usize, max_blocks: usize, page_bytes: usize) !*SsdStore {
        if (layers == 0 or page_bytes == 0) return error.InvalidShape;
        const total_blocks = try std.math.mul(usize, layers, max_blocks);
        const total_bytes = std.math.mul(u64, @intCast(total_blocks), @intCast(page_bytes)) catch return error.InvalidShape;
        if (total_bytes > @as(u64, std.math.maxInt(i64))) return error.InvalidShape;
        const bitset_words = if (total_blocks == 0) 1 else @divCeil(total_blocks, 64);

        const dir_path = cache_dir orelse "/tmp";
        try std.Io.Dir.cwd().createDirPath(io, dir_path);

        var file: std.Io.File = undefined;
        var created = false;
        const stamp: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).nanoseconds)));
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        for (0..64) |_| {
            const seq = file_seq.fetchAdd(1, .monotonic);
            const path = std.fmt.bufPrint(&path_buf, "{s}/nuclis-kv-{x}-{d}.bin", .{ dir_path, stamp, seq }) catch return error.NameTooLong;
            file = std.Io.Dir.cwd().createFile(io, path, .{
                .read = true,
                .truncate = true,
                .exclusive = true,
                .permissions = .fromMode(0o600),
            }) catch |err| switch (err) {
                error.PathAlreadyExists => continue,
                else => return err,
            };
            // Unlink immediately while keeping the open descriptor: the kernel
            // reclaims all blocks automatically on close, reset, or crash.
            std.Io.Dir.cwd().deleteFile(io, path) catch |err| {
                file.close(io);
                return err;
            };
            created = true;
            break;
        }
        if (!created) return error.PathAlreadyExists;
        errdefer file.close(io);

        if (comptime builtin.os.tag == .macos) {
            _ = std.c.fcntl(file.handle, darwin_f_nocache, @as(c_int, 1));
            _ = std.c.fcntl(file.handle, darwin_f_rdahead, @as(c_int, 0));
        }

        const written = try alloc.alloc(u64, bitset_words);
        errdefer alloc.free(written);
        @memset(written, 0);

        const self = try alloc.create(SsdStore);
        self.* = .{
            .alloc = alloc,
            .io = io,
            .file = file,
            .layers = layers,
            .max_blocks = max_blocks,
            .page_bytes = page_bytes,
            .written = written,
        };
        return self;
    }

    pub fn store(self: *SsdStore) Store {
        return .{ .ptr = self, .vtable = &vtable };
    }

    fn blockOffset(self: *const SsdStore, layer: usize, block_id: u32) u64 {
        const linear: u64 = @as(u64, layer) * @as(u64, self.max_blocks) + @as(u64, block_id);
        return linear * @as(u64, self.page_bytes);
    }

    fn isWritten(self: *const SsdStore, layer: usize, block_id: u32) bool {
        const idx = layer * self.max_blocks + block_id;
        return (self.written[idx / 64] & (@as(u64, 1) << @intCast(idx % 64))) != 0;
    }

    fn markWritten(self: *SsdStore, layer: usize, block_id: u32) void {
        const idx = layer * self.max_blocks + block_id;
        self.written[idx / 64] |= (@as(u64, 1) << @intCast(idx % 64));
    }

    fn preadExact(self: *const SsdStore, dst: []u8, offset: u64) !void {
        if (comptime builtin.os.tag == .macos) {
            var done: usize = 0;
            while (done < dst.len) {
                const rc = std.c.pread(self.file.handle, dst.ptr + done, dst.len - done, @intCast(offset + done));
                if (rc > 0) {
                    done += @intCast(rc);
                } else if (rc == 0) {
                    return error.UnexpectedEndOfFile;
                } else {
                    switch (std.posix.errno(rc)) {
                        .INTR => continue,
                        else => return error.InputOutput,
                    }
                }
            }
            return;
        }
        const got = try self.file.readPositionalAll(self.io, dst, offset);
        if (got != dst.len) return error.UnexpectedEndOfFile;
    }

    fn pwriteExact(self: *const SsdStore, src: []const u8, offset: u64) !void {
        if (comptime builtin.os.tag == .macos) {
            var done: usize = 0;
            while (done < src.len) {
                const rc = std.c.pwrite(self.file.handle, src.ptr + done, src.len - done, @intCast(offset + done));
                if (rc > 0) {
                    done += @intCast(rc);
                } else if (rc == 0) {
                    return error.InputOutput;
                } else {
                    switch (std.posix.errno(rc)) {
                        .INTR => continue,
                        .NOSPC => return error.NoSpaceLeft,
                        else => return error.InputOutput,
                    }
                }
            }
            return;
        }
        try self.file.writePositionalAll(self.io, src, offset);
    }

    pub fn writeBlock(self: *SsdStore, layer: usize, block_id: u32, page: []const u8) !void {
        if (layer >= self.layers or block_id >= self.max_blocks or page.len != self.page_bytes) return error.InvalidShape;
        try self.pwriteExact(page, self.blockOffset(layer, block_id));
        self.markWritten(layer, block_id);
        self.bytes_written += self.page_bytes;
    }

    /// Writes a contiguous block range `[start_block .. start_block + count)` in
    /// large sequential chunks (up to 4 MiB per syscall) to minimize APFS extent
    /// fragmentation during layer-grouped prefill.
    pub fn writeBlocks(self: *SsdStore, layer: usize, start_block: u32, pages: []const u8) !void {
        if (pages.len == 0) return;
        if (layer >= self.layers or pages.len % self.page_bytes != 0) return error.InvalidShape;
        const count = pages.len / self.page_bytes;
        if (@as(usize, start_block) > self.max_blocks or count > self.max_blocks - @as(usize, start_block)) return error.InvalidShape;
        const base_off = self.blockOffset(layer, start_block);
        const chunk_bytes: usize = 4 * 1024 * 1024;
        var pos: usize = 0;
        while (pos < pages.len) {
            const n = @min(chunk_bytes, pages.len - pos);
            try self.pwriteExact(pages[pos..][0..n], base_off + @as(u64, pos));
            pos += n;
        }
        for (0..count) |i| {
            self.markWritten(layer, @intCast(@as(usize, start_block) + i));
        }
        self.bytes_written += pages.len;
    }

    fn ensureWorkers(self: *SsdStore) void {
        if (self.spawned > 0) return;
        for (0..worker_count) |i| {
            self.workers[i] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
            self.spawned += 1;
        }
    }

    fn runFetches(self: *SsdStore, job: BatchJob) ?anyerror {
        var local_err: ?anyerror = null;
        while (true) {
            const idx = self.next_index.fetchAdd(1, .monotonic);
            if (idx >= job.fetches.len) break;
            const f = job.fetches[idx];
            const dst = job.pool_pages[@as(usize, f.dst_slot) * job.page_bytes ..][0..job.page_bytes];
            self.preadExact(dst, self.blockOffset(job.layer, f.logical_block)) catch |err| {
                if (local_err == null) local_err = err;
            };
        }
        return local_err;
    }

    fn workerMain(self: *SsdStore) void {
        var seen_gen: u64 = 0;
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (self.generation == seen_gen and !self.stopping) {
                self.cond.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stopping) {
                self.mutex.unlock(self.io);
                return;
            }
            seen_gen = self.generation;
            const job = self.job;
            self.mutex.unlock(self.io);

            if (self.runFetches(job)) |err| {
                self.mutex.lockUncancelable(self.io);
                if (self.batch_err == null) self.batch_err = err;
                self.mutex.unlock(self.io);
            }
            _ = self.remaining_workers.fetchSub(1, .acq_rel);
        }
    }

    pub fn readBlocks(self: *SsdStore, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) !void {
        if (layer >= self.layers or page_bytes == 0 or page_bytes != self.page_bytes) return error.InvalidShape;
        const max_slots = pool_pages.len / page_bytes;
        for (fetches) |f| {
            if (f.logical_block >= self.max_blocks or f.dst_slot >= max_slots) return error.InvalidShape;
            if (!self.isWritten(layer, f.logical_block)) return error.MissingBlock;
        }
        if (fetches.len == 0) return;

        // Single-page fast path avoids thread wake-up overhead.
        if (fetches.len == 1) {
            const f = fetches[0];
            const dst = pool_pages[@as(usize, f.dst_slot) * page_bytes ..][0..page_bytes];
            try self.preadExact(dst, self.blockOffset(layer, f.logical_block));
            self.bytes_read += page_bytes;
            return;
        }

        self.ensureWorkers();
        if (self.spawned == 0) {
            for (fetches) |f| {
                const dst = pool_pages[@as(usize, f.dst_slot) * page_bytes ..][0..page_bytes];
                try self.preadExact(dst, self.blockOffset(layer, f.logical_block));
            }
            self.bytes_read += @as(u64, fetches.len) * @as(u64, page_bytes);
            return;
        }

        const job: BatchJob = .{ .layer = layer, .fetches = fetches, .pool_pages = pool_pages, .page_bytes = page_bytes };
        self.mutex.lockUncancelable(self.io);
        self.job = job;
        self.next_index.store(0, .monotonic);
        self.batch_err = null;
        self.remaining_workers.store(self.spawned, .release);
        self.generation += 1;
        self.cond.broadcast(self.io);
        self.mutex.unlock(self.io);

        // Calling thread participates in parallel preads, then joins lock-free.
        const caller_err = self.runFetches(job);
        while (self.remaining_workers.load(.acquire) != 0) {
            std.Thread.yield() catch {};
        }
        if (caller_err) |e| return e;
        if (self.batch_err) |e| return e;
        self.bytes_read += @as(u64, fetches.len) * @as(u64, page_bytes);
    }

    pub fn reset(self: *SsdStore) void {
        @memset(self.written, 0);
        self.file.setLength(self.io, 0) catch {};
        self.bytes_written = 0;
        self.bytes_read = 0;
    }

    pub fn deinit(self: *SsdStore) void {
        if (self.spawned > 0) {
            self.mutex.lockUncancelable(self.io);
            self.stopping = true;
            self.cond.broadcast(self.io);
            self.mutex.unlock(self.io);
            for (self.workers[0..self.spawned]) |w| w.join();
            self.spawned = 0;
        }
        self.file.close(self.io);
        self.alloc.free(self.written);
        self.alloc.destroy(self);
    }

    const vtable: Store.VTable = .{
        .writeBlock = writeBlockErased,
        .writeBlocks = writeBlocksErased,
        .readBlocks = readBlocksErased,
        .bytesRead = bytesReadErased,
        .bytesWritten = bytesWrittenErased,
        .reset = resetErased,
        .deinit = deinitErased,
    };

    fn writeBlockErased(ptr: *anyopaque, layer: usize, block_id: u32, page: []const u8) anyerror!void {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        return self.writeBlock(layer, block_id, page);
    }

    fn writeBlocksErased(ptr: *anyopaque, layer: usize, start_block: u32, pages: []const u8) anyerror!void {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        return self.writeBlocks(layer, start_block, pages);
    }

    fn readBlocksErased(ptr: *anyopaque, layer: usize, fetches: []const Fetch, pool_pages: []u8, page_bytes: usize) anyerror!void {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        return self.readBlocks(layer, fetches, pool_pages, page_bytes);
    }

    fn bytesReadErased(ptr: *anyopaque) u64 {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        return self.bytes_read;
    }

    fn bytesWrittenErased(ptr: *anyopaque) u64 {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        return self.bytes_written;
    }

    fn resetErased(ptr: *anyopaque) void {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        self.reset();
    }

    fn deinitErased(ptr: *anyopaque) void {
        const self: *SsdStore = @ptrCast(@alignCast(ptr));
        self.deinit();
    }
};

test "SsdStore writes, parallel-reads into target slots, resets, and leaves zero files behind" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const page_bytes: usize = 4096;
    const ssd = try SsdStore.init(alloc, io, dir_path, 3, 64, page_bytes);
    const s = ssd.store();
    defer s.deinit();

    // Ephemeral file was already unlinked from `dir_path`: zero visible files.
    var it_before = tmp.dir.iterate();
    try std.testing.expect((try it_before.next(io)) == null);

    var page: [page_bytes]u8 = undefined;
    for (0..16) |b| {
        @memset(&page, @intCast(0x20 + b));
        page[0] = @intCast(b);
        page[page_bytes - 1] = @intCast(0xFF - b);
        try s.writeBlock(1, @intCast(b * 3), &page);
    }
    try std.testing.expectEqual(@as(u64, 16 * page_bytes), s.bytesWritten());

    // Multi-page parallel read through the 8-thread worker pool.
    var fetches: [16]Fetch = undefined;
    for (0..16) |b| {
        fetches[b] = .{ .logical_block = @intCast(b * 3), .dst_slot = @intCast(15 - b) };
    }
    const pool = try alloc.alloc(u8, 16 * page_bytes);
    defer alloc.free(pool);
    @memset(pool, 0);
    try s.readBlocks(1, &fetches, pool, page_bytes);
    try std.testing.expectEqual(@as(u64, 16 * page_bytes), s.bytesRead());

    for (0..16) |b| {
        const slot = 15 - b;
        const got = pool[slot * page_bytes ..][0..page_bytes];
        try std.testing.expectEqual(@as(u8, @intCast(b)), got[0]);
        try std.testing.expectEqual(@as(u8, @intCast(0x20 + b)), got[1]);
        try std.testing.expectEqual(@as(u8, @intCast(0xFF - b)), got[page_bytes - 1]);
    }

    // Unwritten block and out-of-range fetches return typed errors.
    try std.testing.expectError(error.MissingBlock, s.readBlocks(1, &.{.{ .logical_block = 1, .dst_slot = 0 }}, pool, page_bytes));
    try std.testing.expectError(error.InvalidShape, s.readBlocks(1, &.{.{ .logical_block = 0, .dst_slot = 16 }}, pool, page_bytes));

    // Reset truncates and clears written tracking.
    s.reset();
    try std.testing.expectEqual(@as(u64, 0), s.bytesWritten());
    try std.testing.expectEqual(@as(u64, 0), s.bytesRead());
    try std.testing.expectError(error.MissingBlock, s.readBlocks(1, &.{.{ .logical_block = 0, .dst_slot = 0 }}, pool, page_bytes));

    // Directory stays empty after writes and reset.
    var it_after = tmp.dir.iterate();
    try std.testing.expect((try it_after.next(io)) == null);
}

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
