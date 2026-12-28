//! Layer-grouped prefill helpers for Qwen4 MFlashKV paged KV (`qwen4/paged/`).
//!
//! Splits Qwen4's 40 layers into 10 groups of 4 layers (3 GDN + 1 QSA). During
//! group `g`, the single active QSA layer borrows the entire `pool_storage`
//! (`paged_layers * slot_count` physical slots, e.g. 1 GiB = 1M FP8 tokens) so
//! prefill attends over in-RAM KV with zero SSD read-back and flushes completed
//! blocks sequentially to `Store` once per group. Inter-group 4-stream F32
//! residuals stay in RAM below `ram_threshold_bytes` (256 MiB = 8,192 Qwen4
//! tokens) and spill sequentially to an immediately unlinked `F_NOCACHE` file
//! past that threshold so peak RAM stays flat through 512K–1M tokens.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const store_mod = @import("store.zig");
const paged_gpu = @import("gpu.zig");

pub const paged_layers = paged_gpu.paged_layers;
pub const ratio = paged_gpu.ratio;
pub const budget = paged_gpu.budget;

/// Maximum in-RAM size for inter-group 4-stream residuals (256 MiB: 8,192
/// Qwen4 F32 rows of 8,192 floats). Longer prompts spill sequentially to an
/// unlinked temporary file with `F_NOCACHE` on macOS.
pub const ram_threshold_bytes: usize = 256 * 1024 * 1024;

/// Bounded inter-group 4-stream residual storage (in-RAM below threshold,
/// unlinked sequential scratch file above threshold; deleted on `deinit`).
pub const ResidualStore = struct {
    const darwin_f_nocache: c_int = 48;
    const io_chunk_bytes: usize = 4 * 1024 * 1024;

    alloc: Allocator,
    io: std.Io,
    tokens: usize,
    row_bytes: usize,
    backing: union(enum) {
        ram: []u8,
        file: std.Io.File,
    },

    var file_seq: std.atomic.Value(u64) = .init(0);

    pub fn init(alloc: Allocator, io: std.Io, cache_dir: ?[]const u8, tokens: usize, residual_floats: usize) !ResidualStore {
        return initWithThreshold(alloc, io, cache_dir, tokens, residual_floats, ram_threshold_bytes);
    }

    pub fn initWithThreshold(
        alloc: Allocator,
        io: std.Io,
        cache_dir: ?[]const u8,
        tokens: usize,
        residual_floats: usize,
        threshold_bytes: usize,
    ) !ResidualStore {
        if (tokens == 0 or residual_floats == 0) return error.InvalidShape;
        const row_bytes = try std.math.mul(usize, residual_floats, 4);
        const total_bytes = try std.math.mul(u64, @intCast(tokens), @intCast(row_bytes));
        if (total_bytes > @as(u64, std.math.maxInt(i64))) return error.InvalidShape;

        if (total_bytes <= threshold_bytes) {
            const buf = try alloc.alloc(u8, @intCast(total_bytes));
            return .{
                .alloc = alloc,
                .io = io,
                .tokens = tokens,
                .row_bytes = row_bytes,
                .backing = .{ .ram = buf },
            };
        }

        const dir_path = cache_dir orelse "/tmp";
        try std.Io.Dir.cwd().createDirPath(io, dir_path);
        const stamp: u64 = @truncate(@as(u96, @bitCast(std.Io.Clock.awake.now(io).nanoseconds)));
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var file: std.Io.File = undefined;
        var created = false;
        for (0..64) |_| {
            const seq = file_seq.fetchAdd(1, .monotonic);
            const path = std.fmt.bufPrint(&path_buf, "{s}/nuclis-prefill-res-{x}-{d}.bin", .{ dir_path, stamp, seq }) catch return error.NameTooLong;
            file = std.Io.Dir.cwd().createFile(io, path, .{
                .read = true,
                .truncate = true,
                .exclusive = true,
                .permissions = .fromMode(0o600),
            }) catch |err| switch (err) {
                error.PathAlreadyExists => continue,
                else => return err,
            };
            // Unlink immediately so even crash/cancel reclaims disk space.
            std.Io.Dir.cwd().deleteFile(io, path) catch |err| {
                file.close(io);
                return err;
            };
            created = true;
            break;
        }
        if (!created) return error.PathAlreadyExists;

        if (comptime builtin.os.tag == .macos) {
            _ = std.c.fcntl(file.handle, darwin_f_nocache, @as(c_int, 1));
        }

        return .{
            .alloc = alloc,
            .io = io,
            .tokens = tokens,
            .row_bytes = row_bytes,
            .backing = .{ .file = file },
        };
    }

    pub fn deinit(self: *ResidualStore) void {
        switch (self.backing) {
            .ram => |buf| self.alloc.free(buf),
            .file => |f| f.close(self.io),
        }
        self.* = undefined;
    }

    pub fn isSpilled(self: *const ResidualStore) bool {
        return self.backing == .file;
    }

    pub fn writeChunk(self: *ResidualStore, offset_tokens: usize, floats: []const f32) !void {
        const bytes = std.mem.sliceAsBytes(floats);
        if (bytes.len % self.row_bytes != 0) return error.InvalidShape;
        const count = bytes.len / self.row_bytes;
        if (offset_tokens > self.tokens or count > self.tokens - offset_tokens) return error.InvalidShape;
        const byte_off = @as(u64, offset_tokens) * @as(u64, self.row_bytes);
        switch (self.backing) {
            .ram => |buf| @memcpy(buf[@intCast(byte_off)..][0..bytes.len], bytes),
            .file => |f| try pwriteFile(self.io, f, bytes, byte_off),
        }
    }

    pub fn readChunk(self: *const ResidualStore, offset_tokens: usize, floats: []f32) !void {
        const bytes = std.mem.sliceAsBytes(floats);
        if (bytes.len % self.row_bytes != 0) return error.InvalidShape;
        const count = bytes.len / self.row_bytes;
        if (offset_tokens > self.tokens or count > self.tokens - offset_tokens) return error.InvalidShape;
        const byte_off = @as(u64, offset_tokens) * @as(u64, self.row_bytes);
        switch (self.backing) {
            .ram => |buf| @memcpy(bytes, buf[@intCast(byte_off)..][0..bytes.len]),
            .file => |f| try preadFile(self.io, f, bytes, byte_off),
        }
    }

    fn pwriteFile(io: std.Io, file: std.Io.File, src: []const u8, offset: u64) !void {
        var pos: usize = 0;
        while (pos < src.len) {
            const n = @min(io_chunk_bytes, src.len - pos);
            const slice = src[pos..][0..n];
            if (comptime builtin.os.tag == .macos) {
                var done: usize = 0;
                while (done < slice.len) {
                    const rc = std.c.pwrite(file.handle, slice.ptr + done, slice.len - done, @intCast(offset + pos + done));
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
            } else {
                try file.writePositionalAll(io, slice, offset + pos);
            }
            pos += n;
        }
    }

    fn preadFile(io: std.Io, file: std.Io.File, dst: []u8, offset: u64) !void {
        var pos: usize = 0;
        while (pos < dst.len) {
            const n = @min(io_chunk_bytes, dst.len - pos);
            const slice = dst[pos..][0..n];
            if (comptime builtin.os.tag == .macos) {
                var done: usize = 0;
                while (done < slice.len) {
                    const rc = std.c.pread(file.handle, slice.ptr + done, slice.len - done, @intCast(offset + pos + done));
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
            } else {
                const got = try file.readPositionalAll(io, slice, offset + pos);
                if (got != slice.len) return error.UnexpectedEndOfFile;
            }
            pos += n;
        }
    }
};

/// Returns true when layer-grouped prefill is enabled, beneficial (multi-chunk),
/// and the entire prompt's KV blocks for one QSA layer fit inside `pool_storage`
/// with zero SSD read-back.
pub fn canUseGrouped(p: *const paged_gpu.State, start_pos: usize, tokens_len: usize, chunk: usize) bool {
    if (!p.cfg.layer_grouped_prefill) return false;
    if (tokens_len <= chunk) return false;
    const after_blocks = (start_pos + tokens_len) / ratio;
    return after_blocks <= p.totalPoolSlots();
}

/// Prepares QSA layer `qsa_idx` to borrow the full unified `pool_storage` with
/// identity slot mapping `slot_table[b] = b` for `0 ..< after_blocks`. When
/// `before_blocks > 0` (multi-turn prefill), restores prior completed blocks
/// `[0 ..< before_blocks)` from `Store` once into `pool_storage`.
pub fn prepareLayerGroup(p: *paged_gpu.State, qsa_idx: usize, before_blocks: usize, after_blocks: usize) !void {
    const l = &p.layers[qsa_idx];
    if (after_blocks > p.totalPoolSlots() or after_blocks > p.max_blocks) return error.InvalidShape;
    for (0..after_blocks) |b| {
        l.pool.slot_table[b] = @intCast(b);
    }
    if (before_blocks > 0) {
        p.fetches.clearRetainingCapacity();
        try p.fetches.ensureTotalCapacity(p.alloc, before_blocks);
        for (0..before_blocks) |b| {
            p.fetches.appendAssumeCapacity(.{ .logical_block = @intCast(b), .dst_slot = @intCast(b) });
        }
        try p.store.readBlocks(qsa_idx, p.fetches.items, p.pool_storage.host[0..p.pool_storage.len], p.page_bytes);
    }
}

/// Flushes newly completed blocks `[before_blocks ..< after_blocks)` of QSA
/// layer `qsa_idx` sequentially from `pool_storage` to `Store`, captures the
/// final prompt token's selected blocks (when `after_blocks > budget`), and
/// resets the layer's LRU table so the next group can safely borrow `pool_storage`.
pub fn finishLayerGroup(
    p: *paged_gpu.State,
    qsa_idx: usize,
    before_blocks: usize,
    after_blocks: usize,
    last_row_list: ?[]const u32,
    saved_selected: []u32,
) !bool {
    if (qsa_idx >= paged_layers or before_blocks > after_blocks or after_blocks > p.totalPoolSlots()) return error.InvalidShape;
    const l = &p.layers[qsa_idx];
    const newly_completed = after_blocks - before_blocks;
    if (newly_completed > 0) {
        const start_byte = before_blocks * p.page_bytes;
        const total_bytes = newly_completed * p.page_bytes;
        try p.store.writeBlocks(qsa_idx, @intCast(before_blocks), p.pool_storage.host[start_byte..][0..total_bytes]);
    }
    var captured = false;
    if (after_blocks > budget) {
        if (last_row_list) |list| {
            if (list.len < budget or saved_selected.len < budget) return error.InvalidShape;
            @memcpy(saved_selected[0..budget], list[0..budget]);
            captured = true;
        }
    }
    // Preserve cumulative telemetry and learned cache bonus across the per-layer LRU reset.
    const prior_stats = l.pool.stats;
    const prior_bonus = l.pool.bonus;
    l.pool.reset();
    l.pool.stats = prior_stats;
    l.pool.bonus = prior_bonus;
    l.pool.stats.prefill_blocks += newly_completed;
    return captured;
}

/// Populates every QSA layer's bounded decode LRU slice (`l.pool_buf`,
/// `slot_count` slots) from `Store` once all layer groups finish:
/// - When `after_blocks <= slot_count`: loads all `0 ..< after_blocks` (100% warm).
/// - Otherwise: loads the final prompt token's sparse selection (`saved_selected`)
///   plus trailing recent blocks up to `@min(slot_count, budget * 16)` (up to
///   32K trailing tokens/layer) so decode step 0 starts hot without cold misses.
pub fn seedDecodePools(
    p: *paged_gpu.State,
    after_blocks: usize,
    has_selected: *const [paged_layers]bool,
    saved_selected: []const u32,
) !void {
    if (after_blocks == 0) return;
    const cap = @min(after_blocks, @min(p.slot_count, budget * 16));
    for (0..paged_layers) |g| {
        const l = &p.layers[g];
        p.sub_blocks.clearRetainingCapacity();
        if (after_blocks <= p.slot_count) {
            try p.sub_blocks.ensureTotalCapacity(p.alloc, after_blocks);
            for (0..after_blocks) |b| p.sub_blocks.appendAssumeCapacity(@intCast(b));
        } else {
            p.seen_gen +%= 1;
            if (p.seen_gen == 0) {
                @memset(p.block_seen, 0);
                p.seen_gen = 1;
            }
            const gen = p.seen_gen;
            try p.sub_blocks.ensureTotalCapacity(p.alloc, cap);
            if (has_selected[g]) {
                const row_sel = saved_selected[g * budget ..][0..budget];
                for (row_sel) |b| {
                    if (b < after_blocks and p.block_seen[b] != gen and p.sub_blocks.items.len < cap) {
                        p.block_seen[b] = gen;
                        p.sub_blocks.appendAssumeCapacity(b);
                    }
                }
            }
            var b: usize = after_blocks;
            while (b > 0 and p.sub_blocks.items.len < cap) {
                b -= 1;
                if (p.block_seen[b] != gen) {
                    p.block_seen[b] = gen;
                    p.sub_blocks.appendAssumeCapacity(@intCast(b));
                }
            }
        }
        _ = try l.pool.prepareBatch(p.sub_blocks.items, &p.fetches, p.alloc, false);
        try p.store.readBlocks(g, p.fetches.items, l.pool_buf.host[0..l.pool_buf.len], p.page_bytes);
        if (has_selected[g]) {
            l.pool.touchSelected(saved_selected[g * budget ..][0..budget]);
        }
    }
}

test "ResidualStore round-trips chunks in RAM and via unlinked NVMe spill file with zero leaks" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const dir_path = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(dir_path);

    const tokens: usize = 24;
    const width: usize = 64;
    var src: [tokens * width]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 10.0;
    var dst: [tokens * width]f32 = @splat(0);

    // Threshold 1 MiB -> RAM path; threshold 1024 B -> unlinked scratch file path.
    for ([_]usize{ 1024 * 1024, 1024 }, [_]bool{ false, true }) |thresh, expect_spilled| {
        var rs = try ResidualStore.initWithThreshold(alloc, io, dir_path, tokens, width, thresh);
        defer rs.deinit();
        try std.testing.expectEqual(expect_spilled, rs.isSpilled());

        // Write in two uneven chunks, then overwrite chunk 0 in place (simulating pass g -> g+1).
        try rs.writeChunk(0, src[0 .. 11 * width]);
        try rs.writeChunk(11, src[11 * width ..]);
        try rs.readChunk(0, dst[0 .. 11 * width]);
        try rs.readChunk(11, dst[11 * width ..]);
        try std.testing.expectEqualSlices(f32, &src, &dst);

        for (dst[0 .. 11 * width]) |*v| v.* += 1.5;
        try rs.writeChunk(0, dst[0 .. 11 * width]);
        var check: [11 * width]f32 = @splat(0);
        try rs.readChunk(0, &check);
        try std.testing.expectEqualSlices(f32, dst[0 .. 11 * width], &check);

        // Immediately unlinked: cache directory stays empty even while open.
        var it = tmp.dir.iterate();
        try std.testing.expect((try it.next(io)) == null);
    }
}
