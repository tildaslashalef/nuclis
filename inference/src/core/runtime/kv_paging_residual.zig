//! Bounded inter-group residual storage for layer-grouped paged prefill.
//!
//! Keeps inter-group F32 activation planes in RAM below `ram_threshold_bytes`
//! (256 MiB) and spills sequentially to an immediately unlinked `F_NOCACHE`
//! temporary file above that threshold so peak RAM stays flat through 512K–1M
//! token prompts.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

/// Maximum in-RAM size for one inter-group residual plane (256 MiB). Longer
/// prompts spill sequentially to an unlinked temporary file with `F_NOCACHE`.
pub const ram_threshold_bytes: usize = 256 * 1024 * 1024;

/// Bounded inter-group F32 residual storage (in-RAM below threshold, unlinked
/// sequential scratch file above threshold; deleted on `deinit`).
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

    for ([_]usize{ 1024 * 1024, 1024 }, [_]bool{ false, true }) |thresh, expect_spilled| {
        var rs = try ResidualStore.initWithThreshold(alloc, io, dir_path, tokens, width, thresh);
        defer rs.deinit();
        try std.testing.expectEqual(expect_spilled, rs.isSpilled());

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

        var it = tmp.dir.iterate();
        try std.testing.expect((try it.next(io)) == null);
    }
}
