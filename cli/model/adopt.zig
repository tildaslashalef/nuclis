//! `nuclis model adopt`: a file placed by hand under the models directory
//! (or a GGUF shard set, from shard 1) is hashed, matched against the index
//! by size and SHA-256, and given its sidecar; with no match, a sidecar with
//! the local digest and no commit. `root.zig` re-exports the public surface.
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const catalog = app.catalog;
const kit = @import("term").ui;
const Allocator = std.mem.Allocator;

const model_root = @import("root.zig");
const ls_cmd = @import("ls.zig");
const inspect_cmd = @import("inspect.zig");

const registry_mod = app.registry;
const version = registry_mod.version;
const Role = registry_mod.Role;
const Sidecar = registry_mod.Sidecar;
const sidecarPath = registry_mod.sidecarPath;
const readSidecar = registry_mod.readSidecar;
const writeSidecar = registry_mod.writeSidecar;
const rfc3339 = registry_mod.rfc3339;
const modelsDir = registry_mod.modelsDir;
const companionRoleOfName = registry_mod.companionRoleOfName;
const list = registry_mod.list;
const repoOf = registry_mod.repoOf;

const roleFromHeader = model_root.roleFromHeader;
const roleLabel = ls_cmd.roleLabel;
const inside = ls_cmd.inside;
const plant = ls_cmd.plant;
const remove = ls_cmd.remove;
const writeTestShard = inspect_cmd.writeTestShard;

pub const AdoptShard = struct {
    path: []const u8,
    sidecar: []const u8,
    size: u64,
    sha256: []const u8,
};

pub const AdoptReport = struct {
    schema_version: u32 = 1,
    path: []const u8,
    sidecar: []const u8,
    size: u64,
    sha256: []const u8,
    /// The index artifact and file the digest matched; null for none.
    artifact: ?[]const u8,
    role: Role,
    variant: ?[]const u8,
    /// The pinned origin, when the digest matched.
    repo: []const u8,
    revision: ?[]const u8,
    /// Present when a multi-shard GGUF set was adopted together.
    shards: ?[]const AdoptShard = null,

    pub fn render(self: AdoptReport, arena: Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
        try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(arena, "adopted {s}", .{try kit.text.clean(arena, self.path)}), try std.fmt.allocPrint(arena, "{f} {s} sha256 {s}", .{ kit.values.size(self.size), ui.glyphs.dot, self.sha256[0..12] }));
        try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
            .{ .key = "  Matches", .value = if (self.artifact) |a| try std.fmt.allocPrint(arena, "{s} of {s}, from {s} @ {s}", .{ try roleLabel(arena, self.role, self.variant), a, self.repo, self.revision.?[0..12] }) else "no pinned file: the sidecar keeps the local digest", .role = if (self.artifact != null) .id else .muted },
            .{ .key = "  Sidecar", .value = try kit.text.clean(arena, self.sidecar), .role = .muted },
        } }});
        if (self.shards) |shards| {
            for (shards) |s| {
                try out.print("  {s}{s}{s}  {f} {s} sha256 {s}\n", .{ ui.on(.muted), try kit.text.clean(arena, s.path), ui.off(.muted), kit.values.size(s.size), ui.glyphs.dot, s.sha256[0..12] });
            }
        }
    }
};

/// `model adopt <path>`: hashes a file (or a GGUF shard set from shard 1)
/// under `<root>/models`, finds the index file with that size and SHA-256, and
/// writes its sidecar (role, variant, origin, `adopted_at`); with no match, a
/// sidecar with the local digest and no commit. Non-first shards are refused
/// with `error.NotFirstShard`. A file that already has a valid sidecar is
/// refused unless `force`.
pub fn adopt(gpa: Allocator, io: std.Io, root: []const u8, path: []const u8, force: bool, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const models = try modelsDir(arena, root);
    const absolute = if (std.fs.path.isAbsolute(path)) try std.fs.path.resolve(arena, &.{path}) else try std.fs.path.resolve(arena, &.{ models, path });
    if (!inside(models, absolute)) {
        diag.set("{s} is not under the models directory {s}", .{ path, models });
        return error.OutsideModelsDirectory;
    }
    const relative = absolute[models.len + 1 ..];
    const repo = repoOf(relative) orelse {
        diag.set("{s} is outside the <owner>/<repo>/ layout; move it under a repository directory first", .{relative});
        return error.OutsideModelsDirectory;
    };
    if (hf.format(relative) == null) {
        diag.set("{s} is not a model file (.gguf or .safetensors)", .{relative});
        return error.NotAModelFile;
    }
    if (inference.gguf.parseShardName(relative)) |sn| if (sn.index > 1) {
        diag.set("{s} is shard {d} of {d}; adopt shard 1 instead", .{ relative, sn.index, sn.total });
        return error.NotFirstShard;
    };
    const stat0 = std.Io.Dir.cwd().statFile(io, absolute, .{}) catch |err| switch (err) {
        error.FileNotFound => {
            diag.set("{s}: no such file", .{relative});
            return error.FileNotFound;
        },
        else => return err,
    };

    // Detect whether this is a GGUF shard set (or a non-first shard renamed
    // without the `-NNNNN-of-MMMMM` suffix).
    var shard_paths: []const []const u8 = &.{absolute};
    if (hf.format(relative) == .gguf) {
        var missing: inference.gguf.Missing = .{};
        if (inference.gguf.Set.openDiagnosed(gpa, io, absolute, .{}, null, &missing)) |opened| {
            var set = opened;
            defer set.deinit();
            if (set.shards.len > 1) {
                const shard_list = try arena.alloc([]const u8, set.shards.len);
                for (set.shards, shard_list) |s, *dst| dst.* = try arena.dupe(u8, s.path);
                shard_paths = shard_list;
            }
        } else |err| switch (err) {
            error.NotFirstShard => {
                diag.set("{s} is a non-first shard of a split GGUF; adopt shard 1 instead", .{relative});
                return error.NotFirstShard;
            },
            error.ShardMissing => {
                if (missing.path()) |mp|
                    diag.set("{s}: missing shard {s}", .{ relative, mp })
                else
                    diag.set("{s}: missing a sibling shard", .{relative});
                return error.ShardMissing;
            },
            error.ShardMismatch => {
                diag.set("{s}: shards do not form one valid GGUF set", .{relative});
                return error.ShardMismatch;
            },
            error.OutOfMemory => return err,
            else => {
                // Single-file catalog match check below still allows pinned files
                // even if a format limit differs; non-pinned invalid GGUFs fail below.
            },
        }
    }

    // Refuse if any target shard already has a valid sidecar without `--force`.
    for (shard_paths) |sp| {
        const sc = try sidecarPath(arena, sp);
        if (!force) if (readSidecar(arena, io, .cwd(), sc) catch null) |_| {
            const rel = if (inside(models, sp)) sp[models.len + 1 ..] else sp;
            diag.set("{s} already has a sidecar; pass --force to write it again", .{rel});
            return error.AlreadyAdopted;
        };
    }

    var stamp: [20]u8 = undefined;
    const adopted_at = rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds());

    if (shard_paths.len == 1) {
        const sidecar_path = try sidecarPath(arena, absolute);
        const digest = try fileDigest(arena, io, absolute);
        const match = catalog.findDigest(digest, stat0.size);
        // A file the index pins needs no header; another must at least parse.
        const header = if (match == null and hf.format(relative) == .gguf) roleFromHeader(gpa, io, absolute) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => {
                diag.set("{s}: not a GGUF file nuclis reads ({s}); nothing written", .{ relative, @errorName(err) });
                return error.NotAModelFile;
            },
        } else null;
        const role: Role = if (match) |m| m.file.role else header orelse companionRoleOfName(std.fs.path.basename(relative)) orelse .main;
        const sidecar: Sidecar = if (match) |m| .{
            .repo = m.artifact.origin(m.file),
            .file = catalog.Artifact.hubName(m.file),
            .revision = m.artifact.originRevision(m.file),
            .sha256 = digest,
            .size = stat0.size,
            .role = role,
            .artifact = m.artifact.name,
            .variant = m.file.variant,
            .adopted_at = adopted_at,
            .nuclis_version = version,
        } else .{ .repo = repo, .file = relative[repo.len + 1 ..], .revision = null, .sha256 = digest, .size = stat0.size, .role = role, .adopted_at = adopted_at, .nuclis_version = version };
        try writeSidecar(arena, io, .cwd(), sidecar_path, sidecar);
        return (AdoptReport{ .path = relative, .sidecar = sidecar_path, .size = stat0.size, .sha256 = digest, .artifact = if (match) |m| m.artifact.name else null, .role = role, .variant = sidecar.variant, .repo = sidecar.repo, .revision = sidecar.revision }).render(arena, out, json, ui);
    }

    // Multi-shard GGUF set: hash all shards first, then write all sidecars together.
    const Pending = struct { abs: []const u8, rel: []const u8, sidecar_path: []const u8, size: u64, digest: []const u8, match: ?catalog.FileMatch };
    const pending = try arena.alloc(Pending, shard_paths.len);
    var total_size: u64 = 0;
    for (shard_paths, pending) |sp, *p| {
        const st = try std.Io.Dir.cwd().statFile(io, sp, .{});
        const digest = try fileDigest(arena, io, sp);
        const rel = if (inside(models, sp)) sp[models.len + 1 ..] else sp;
        total_size = try std.math.add(u64, total_size, st.size);
        p.* = .{
            .abs = sp,
            .rel = rel,
            .sidecar_path = try sidecarPath(arena, sp),
            .size = st.size,
            .digest = digest,
            .match = catalog.findDigest(digest, st.size),
        };
    }
    // Every shard must match the same index artifact for the set to count as matched.
    const set_artifact: ?*const catalog.Artifact = blk: {
        const first = pending[0].match orelse break :blk null;
        for (pending[1..]) |p| {
            const m = p.match orelse break :blk null;
            if (m.artifact != first.artifact) break :blk null;
        }
        break :blk first.artifact;
    };
    const shards_report = try arena.alloc(AdoptShard, pending.len);
    for (pending, shards_report) |p, *sr| {
        const sidecar: Sidecar = if (set_artifact != null) blk: {
            const m = p.match.?;
            break :blk .{
                .repo = m.artifact.origin(m.file),
                .file = catalog.Artifact.hubName(m.file),
                .revision = m.artifact.originRevision(m.file),
                .sha256 = p.digest,
                .size = p.size,
                .role = m.file.role,
                .artifact = m.artifact.name,
                .variant = m.file.variant,
                .adopted_at = adopted_at,
                .nuclis_version = version,
            };
        } else .{
            .repo = repo,
            .file = p.rel[repo.len + 1 ..],
            .revision = null,
            .sha256 = p.digest,
            .size = p.size,
            .role = .main,
            .adopted_at = adopted_at,
            .nuclis_version = version,
        };
        try writeSidecar(arena, io, .cwd(), p.sidecar_path, sidecar);
        sr.* = .{ .path = p.rel, .sidecar = p.sidecar_path, .size = p.size, .sha256 = p.digest };
    }
    try (AdoptReport{
        .path = relative,
        .sidecar = pending[0].sidecar_path,
        .size = total_size,
        .sha256 = pending[0].digest,
        .artifact = if (set_artifact) |a| a.name else null,
        .role = .main,
        .variant = null,
        .repo = if (set_artifact) |a| a.repo else repo,
        .revision = if (set_artifact) |a| a.revision else null,
        .shards = shards_report,
    }).render(arena, out, json, ui);
}

/// The SHA-256 of a whole file as 64 lowercase hex digits.
pub fn fileDigest(arena: Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var buffer: [256 * 1024]u8 = undefined;
    var reader = file.reader(io, &buffer);
    var hash: std.crypto.hash.sha2.Sha256 = .init(.{});
    var chunk: [256 * 1024]u8 = undefined;
    while (true) {
        const n = try reader.interface.readSliceShort(&chunk);
        if (n == 0) break;
        hash.update(chunk[0..n]);
    }
    return arena.dupe(u8, &std.fmt.bytesToHex(hash.finalResult(), .lower));
}

test "adopt writes a sidecar for a file placed by hand, once, and only under the models directory" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try plant(arena, io, tmp.dir, "models/acme/encoder/model.safetensors", "acme/encoder", null);
    // A file the index does not pin keeps its local digest and no commit.
    try adopt(alloc, io, root, "acme/encoder/model.safetensors", false, true, &out.writer, .plain, &diag);
    const report = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer report.deinit();
    try std.testing.expect(report.value.object.get("artifact").? == .null);
    try std.testing.expectEqualStrings("84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882", report.value.object.get("sha256").?.string);
    const written = (try readSidecar(arena, io, tmp.dir, "models/acme/encoder/model.safetensors.nuclis.json")).?;
    try std.testing.expect(written.revision == null and written.downloaded_at == null and written.adopted_at != null);
    try std.testing.expectEqualStrings("acme/encoder", written.repo);
    try std.testing.expectEqualStrings("model.safetensors", written.file);
    try std.testing.expectEqual(Role.main, written.role);
    // The listing no longer counts it as unverified.
    try std.testing.expectEqual(@as(usize, 0), (try list(arena, io, root, .{}, null)).without_sidecar.len);
    // Once only, unless forced.
    try std.testing.expectError(error.AlreadyAdopted, adopt(alloc, io, root, "acme/encoder/model.safetensors", false, true, &out.writer, .plain, &diag));
    try adopt(alloc, io, root, "acme/encoder/model.safetensors", true, true, &out.writer, .plain, &diag);
    // Nothing outside the models directory or its layout, nothing that is not a model file.
    try std.testing.expectError(error.OutsideModelsDirectory, adopt(alloc, io, root, "../nuclis.json", false, true, &out.writer, .plain, &diag));
    try plant(arena, io, tmp.dir, "models/loose.gguf", "", null);
    try std.testing.expectError(error.OutsideModelsDirectory, adopt(alloc, io, root, "loose.gguf", false, true, &out.writer, .plain, &diag));
    try plant(arena, io, tmp.dir, "models/acme/encoder/notes.txt", "acme/encoder", null);
    try std.testing.expectError(error.NotAModelFile, adopt(alloc, io, root, "acme/encoder/notes.txt", false, true, &out.writer, .plain, &diag));
    // A GGUF the index does not pin must parse before anything is written.
    try plant(arena, io, tmp.dir, "models/acme/encoder/broken.gguf", "acme/encoder", null);
    try std.testing.expectError(error.NotAModelFile, adopt(alloc, io, root, "acme/encoder/broken.gguf", false, true, &out.writer, .plain, &diag));
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/acme/encoder/broken.gguf.nuclis.json", .{}));
    try std.testing.expectError(error.FileNotFound, adopt(alloc, io, root, "acme/encoder/absent.gguf", false, true, &out.writer, .plain, &diag));
}

test "adopt, list, and rm handle a two-shard GGUF set as one model" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();

    const s0 = try writeTestShard(alloc, "testarch", 0, 2, 2, "w0", 1.0);
    defer alloc.free(s0);
    const s1 = try writeTestShard(alloc, "testarch", 1, 2, 2, "w1", 2.0);
    defer alloc.free(s1);

    try tmp.dir.createDirPath(io, "models/acme/Split-GGUF");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/Split-GGUF/M-Q4-00001-of-00002.gguf", .data = s0 });
    // Missing shard 2 is rejected before any sidecar is written.
    try std.testing.expectError(error.ShardMissing, adopt(alloc, io, root, "acme/Split-GGUF/M-Q4-00001-of-00002.gguf", false, true, &out.writer, .plain, &diag));

    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/Split-GGUF/M-Q4-00002-of-00002.gguf", .data = s1 });
    // Non-first shard is refused.
    try std.testing.expectError(error.NotFirstShard, adopt(alloc, io, root, "acme/Split-GGUF/M-Q4-00002-of-00002.gguf", false, true, &out.writer, .plain, &diag));

    // Adopting shard 1 writes sidecars for both shards and sums their sizes.
    try adopt(alloc, io, root, "acme/Split-GGUF/M-Q4-00001-of-00002.gguf", false, true, &out.writer, .plain, &diag);
    try tmp.dir.access(io, "models/acme/Split-GGUF/M-Q4-00001-of-00002.gguf.nuclis.json", .{});
    try tmp.dir.access(io, "models/acme/Split-GGUF/M-Q4-00002-of-00002.gguf.nuclis.json", .{});

    // `list` groups both shards into one row with summed size and both files under `-l`.
    const listing = try list(arena, io, root, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), listing.installed.len);
    try std.testing.expectEqual(@as(usize, 2), listing.installed[0].files.len);
    try std.testing.expectEqual(@as(u64, s0.len + s1.len), listing.installed[0].size);

    // `rm` on a registry entry pointing at shard 1 deletes both shards and both sidecars.
    const entries = [_]config.NamedModel{.{ .name = "split", .entry = .{ .path = "acme/Split-GGUF/M-Q4-00001-of-00002.gguf" } }};
    const removed = try remove(arena, io, root, .{ .entries = &entries }, "split", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 4), removed.removed.len);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/acme/Split-GGUF/M-Q4-00002-of-00002.gguf", .{}));
}
