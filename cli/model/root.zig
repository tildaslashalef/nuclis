//! `nuclis model`: acquiring artifacts through the `huggingface` package,
//! listing what the models directory holds, removing an entry's files
//! (`rm`), and judging a remote file from its directory alone before any
//! download (`inspect`).
//!
//! Layout: `<root>/models/<owner>/<repo>/<file>`, the package's own
//! (`Client.localPath`), predictable from the repository id alone and
//! mirroring the Hub so files every repository names identically
//! (`mmproj-BF16.gguf`, `MTP/`) never collide.
//!
//! Provenance: beside every verified file sits `<file>.nuclis.json`, a
//! sidecar recording the repository, resolved commit, SHA-256, size, role,
//! download time, and the nuclis version that wrote it. It is written only
//! after the package's atomic publication, or its full-hash verification of
//! a file already in place, succeeded; nothing is written for a hand-copied
//! file until a `pull` verifies it.
//!
//! Each command allocates into one arena freed on return; results go to the
//! caller's writer so `--json` and the text form derive from the same
//! values. `Sidecar` is both the JSON schema and the value, so `std.json`
//! walks its fields to parse and to print.
//!
//! This file holds what the subcommands share (`PullOptions`, the role rule)
//! and is the module's one public face; each subcommand lives in its own
//! file: `pull.zig`, `ls.zig` (with `rm`), `adopt.zig`, and `inspect.zig`.
const std = @import("std");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const catalog = app.catalog;
const Allocator = std.mem.Allocator;

const pull_cmd = @import("pull.zig");
const ls_cmd = @import("ls.zig");
const adopt_cmd = @import("adopt.zig");
const inspect_cmd = @import("inspect.zig");

const registry_mod = app.registry;

// The sidecar and the listing are the registry's (`app.registry`); this
// file is the `model` command around them.
pub const version = registry_mod.version;
pub const Role = registry_mod.Role;
pub const sidecar_suffix = registry_mod.sidecar_suffix;
pub const max_sidecar_bytes = registry_mod.max_sidecar_bytes;
pub const max_listed_files = registry_mod.max_listed_files;
pub const max_depth_below_repo = registry_mod.max_depth_below_repo;
pub const Sidecar = registry_mod.Sidecar;
pub const sidecarPath = registry_mod.sidecarPath;
pub const readSidecar = registry_mod.readSidecar;
pub const writeSidecar = registry_mod.writeSidecar;
pub const rfc3339 = registry_mod.rfc3339;
pub const modelsDir = registry_mod.modelsDir;
pub const Listed = registry_mod.Listed;
pub const RegisteredAs = registry_mod.RegisteredAs;
pub const MissingEntry = registry_mod.MissingEntry;
pub const InstalledFile = registry_mod.InstalledFile;
pub const RunDefaults = registry_mod.RunDefaults;
pub const Installed = registry_mod.Installed;
pub const AvailableFile = registry_mod.AvailableFile;
pub const Available = registry_mod.Available;
pub const LsOptions = registry_mod.LsOptions;
pub const Listing = registry_mod.Listing;
pub const runDefaults = registry_mod.runDefaults;
pub const companionRole = registry_mod.companionRole;
pub const companionRoleOfName = registry_mod.companionRoleOfName;
pub const list = registry_mod.list;

// Each subcommand's public surface, so callers name it `model.<decl>`.
pub const selectFiles = pull_cmd.selectFiles;
pub const pull = pull_cmd.pull;
pub const CatalogueEntry = pull_cmd.CatalogueEntry;
pub const catalogueSelection = pull_cmd.catalogueSelection;
pub const pullCatalogue = pull_cmd.pullCatalogue;
pub const pullFullCatalogue = pull_cmd.pullFullCatalogue;
pub const groupByOrigin = pull_cmd.groupByOrigin;

pub const Runnable = ls_cmd.Runnable;
pub const runnableModels = ls_cmd.runnableModels;
pub const ls = ls_cmd.ls;
pub const Removed = ls_cmd.Removed;
pub const Kept = ls_cmd.Kept;
pub const RmReport = ls_cmd.RmReport;
pub const rm = ls_cmd.rm;

pub const AdoptShard = adopt_cmd.AdoptShard;
pub const AdoptReport = adopt_cmd.AdoptReport;
pub const adopt = adopt_cmd.adopt;
pub const fileDigest = adopt_cmd.fileDigest;

pub const max_inspect_bytes = inspect_cmd.max_inspect_bytes;
pub const Verdict = inspect_cmd.Verdict;
pub const InspectReport = inspect_cmd.InspectReport;
pub const Judged = inspect_cmd.Judged;
pub const pullJudged = inspect_cmd.pullJudged;
pub const inspect = inspect_cmd.inspect;
pub const isHubReference = inspect_cmd.isHubReference;
pub const wantsExtras = inspect_cmd.wantsExtras;
pub const Extras = inspect_cmd.Extras;
pub const extrasFor = inspect_cmd.extrasFor;
pub const Reference = inspect_cmd.Reference;
pub const loadReference = inspect_cmd.loadReference;
pub const localInventory = inspect_cmd.localInventory;

const serializeDirectory = inspect_cmd.serializeDirectory;

pub const PullOptions = struct {
    /// An index name (`qwen4-35b-a3b`) or a repository id (`owner/repo`).
    repo: []const u8 = "",
    /// Companions to add to an index pull, by role; `all` takes each role's
    /// default file, and every draft variant with `variants`. Meaningless
    /// with a repository id.
    with: std.EnumSet(Role) = .empty,
    /// `--with draft=<variant>`: that draft instead of the default.
    draft_variant: ?[]const u8 = null,
    all: bool = false,
    variants: bool = false,
    /// `--catalogue`: every default catalogue entry with `--all`, in place
    /// of a name; only `--extra`, `--force`, and `--json` go with it.
    catalogue: bool = false,
    /// `--catalogue --extra`: every extra that is not archived as well.
    extra: bool = false,
    /// `--full-catalogue`: the entries a person ticks in a checklist of
    /// every one not archived, in place of a name; only `--force` goes
    /// with it, and it needs a terminal.
    full_catalogue: bool = false,
    file: ?[]const u8 = null,
    /// `main`, a tag, a branch, or a commit; the sidecar always records the
    /// commit it resolved to.
    revision: ?[]const u8 = null,
    role: ?Role = null,
    /// Replace a file whose sidecar records different content, or one nuclis
    /// never verified; never set by default.
    force: bool = false,
    /// A registry entry's name, for the report (`fromRegistry` sets it).
    name: ?[]const u8 = null,
    /// Companion files to fetch beside `file` from a repository id, by
    /// exact Hub name; `fromRegistry` fills them from the entry for
    /// `--with`/`--all`.
    mmproj: ?[]const u8 = null,
    draft: ?[]const u8 = null,
    /// `--register <name>`: write the pulled files as a registry entry of
    /// `config_path` once they are verified; `profile` forces the entry's
    /// prompt profile (`--profile`, meaningful only with `--register`).
    register: ?[]const u8 = null,
    profile: ?config.Profile = null,
    config_path: ?[]const u8 = null,
};

/// A name that is neither an index name nor an `owner/repo` id can only
/// be a registry entry: the caller then reads `nuclis.json`, which the
/// other forms never need (a broken file must not block a download).
pub fn isRegistryName(name: []const u8) bool {
    return name.len > 0 and catalog.find(name) == null and std.mem.indexOfScalar(u8, name, '/') == null;
}

/// `pull <entry>`: the entry's repository, file, and pinned revision as a
/// repository-id pull, with `--with`/`--all` mapped to its companion names.
/// The Hub's digests apply (a registry entry pins no digest).
pub fn fromRegistry(options: PullOptions, entry: *const config.ModelEntry, diag: *config.Diagnostic) !PullOptions {
    if (entry.path) |path| {
        diag.set("{s} names a local path ({s}); nothing to pull", .{ options.repo, path });
        return error.NotPullable;
    }
    // Overrides on a catalogue model locate nothing: the name pulls as the
    // catalogue's, unchanged.
    const repo = entry.repo orelse return asCatalogue(options, diag);
    const file = entry.file orelse return asCatalogue(options, diag);
    if (options.file != null or options.revision != null) {
        diag.set("{s} is a registry entry and pins its file and revision; pull by repository id ({s}) to choose another", .{ options.repo, repo });
        return error.ConflictingOptions;
    }
    if (options.draft_variant != null) {
        diag.set("{s} is a registry entry: it names one draft file; --with draft=<variant> needs an index name", .{options.repo});
        return error.ConflictingOptions;
    }
    var wanted = options.with.iterator();
    while (wanted.next()) |role| {
        const companion: ?[]const u8 = switch (role) {
            .mmproj => entry.mmproj,
            .draft => entry.draft,
            else => null,
        };
        if (companion == null) {
            diag.set("{s} has no {s} companion in the registry", .{ options.repo, @tagName(role) });
            return error.NoSuchCompanion;
        }
    }
    var translated = options;
    translated.name = options.repo;
    translated.repo = repo;
    translated.file = file;
    translated.revision = entry.revision;
    translated.with = .empty;
    translated.all = false;
    translated.variants = false;
    if (options.all or options.with.contains(.mmproj)) translated.mmproj = entry.mmproj;
    if (options.all or options.with.contains(.draft)) translated.draft = entry.draft;
    return translated;
}

/// An entry without a location is overrides on the catalogue model of the
/// same name: pulled by that name. Any other is broken (`config` refuses it).
fn asCatalogue(options: PullOptions, diag: *config.Diagnostic) error{NotPullable}!PullOptions {
    if (catalog.find(options.repo) != null) return options;
    diag.set("models.{s} locates no file: give it path, or repo and file", .{options.repo});
    return error.NotPullable;
}

/// The role rule: the header wins when it speaks; a flag that contradicts it
/// is an error rather than a silent override.
pub fn resolveRole(header: ?Role, flag: ?Role) error{RoleMismatch}!Role {
    if (header) |h| {
        if (flag) |f| if (f != h) return error.RoleMismatch;
        return h;
    }
    return flag orelse .main;
}

/// What the GGUF header says about itself, reading the directory only.
/// Null when it says nothing, or when this build cannot read the directory
/// (an encoding it does not store, a shape it rejects): the download is
/// digest-verified either way, so the sidecar is written with the request's
/// role rather than the file left looking unverified.
pub fn roleFromHeader(alloc: Allocator, io: std.Io, path: []const u8) !?Role {
    var doc = inference.gguf.open(alloc, io, path, .{}) catch |err| switch (err) {
        error.UnsupportedTensorType, error.InvalidShape, error.Overflow => return null,
        else => return err,
    };
    defer doc.deinit();
    if (doc.string("general.type")) |kind| {
        if (std.mem.eql(u8, kind, "imatrix")) return .imatrix;
        if (std.mem.eql(u8, kind, "mmproj")) return .mmproj;
    }
    if (doc.string("general.architecture")) |arch| if (std.mem.eql(u8, arch, "clip")) return .mmproj;
    return null;
}

/// Whether the GGUF header names the architecture `nuclis embed` runs.
pub fn isEmbeddingFile(alloc: Allocator, io: std.Io, path: []const u8) !bool {
    var doc = inference.gguf.open(alloc, io, path, .{}) catch |err| switch (err) {
        error.UnsupportedTensorType, error.InvalidShape, error.Overflow => return false,
        else => return err,
    };
    defer doc.deinit();
    return std.mem.eql(u8, doc.string("general.architecture") orelse "", inference.embed.architecture);
}

test {
    _ = pull_cmd;
    _ = ls_cmd;
    _ = adopt_cmd;
    _ = inspect_cmd;
}

test "rfc3339 renders UTC from Unix seconds" {
    var buffer: [20]u8 = undefined;
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", rfc3339(&buffer, 0));
    try std.testing.expectEqualStrings("2026-09-11T08:04:05Z", rfc3339(&buffer, 1789113845));
    try std.testing.expectEqualStrings("2000-02-29T23:59:59Z", rfc3339(&buffer, 951868799));
    try std.testing.expectEqualStrings("1970-01-01T00:00:00Z", rfc3339(&buffer, -5));
}

test "the header wins over the flag, a contradiction is an error, main is the default" {
    try std.testing.expectEqual(Role.main, try resolveRole(null, null));
    try std.testing.expectEqual(Role.draft, try resolveRole(null, .draft));
    try std.testing.expectEqual(Role.imatrix, try resolveRole(.imatrix, null));
    try std.testing.expectEqual(Role.mmproj, try resolveRole(.mmproj, .mmproj));
    try std.testing.expectError(error.RoleMismatch, resolveRole(.imatrix, .main));
}

test "sidecar round trip, absence, and rejection of what nuclis did not write" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const name = try sidecarPath(arena, "model.gguf");
    try std.testing.expectEqualStrings("model.gguf.nuclis.json", name);
    try std.testing.expect(try readSidecar(arena, io, tmp.dir, name) == null);
    const written: Sidecar = .{
        .repo = "unsloth/Inkling-2-Mini-GGUF",
        .file = "model.gguf",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .sha256 = "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
        .size = 16,
        .role = .draft,
        .artifact = "inkling-2-mini",
        .variant = "dspark",
        .downloaded_at = "2026-09-11T00:00:00Z",
        .nuclis_version = version,
    };
    try writeSidecar(arena, io, tmp.dir, name, written);
    const read = (try readSidecar(arena, io, tmp.dir, name)).?;
    try std.testing.expectEqualStrings(written.repo, read.repo);
    try std.testing.expectEqualStrings(written.revision.?, read.revision.?);
    try std.testing.expectEqualStrings(written.sha256, read.sha256);
    try std.testing.expectEqual(written.size, read.size);
    try std.testing.expectEqual(Role.draft, read.role);
    try std.testing.expectEqualStrings("dspark", read.variant.?);
    try std.testing.expectEqualStrings("inkling-2-mini", read.artifact.?);
    try std.testing.expectEqualStrings(written.downloaded_at.?, read.downloaded_at.?);
    try std.testing.expect(read.git_blob == null);
    // A plain git file records its blob id; a sidecar without the field
    // (every one written before it existed) reads as null.
    var plain = written;
    plain.role = .support;
    plain.git_blob = "ef44a803696cdca06508fe711488cdc982eb64d3";
    try writeSidecar(arena, io, tmp.dir, "config.json.nuclis.json", plain);
    const plain_read = (try readSidecar(arena, io, tmp.dir, "config.json.nuclis.json")).?;
    try std.testing.expectEqualStrings(plain.git_blob.?, plain_read.git_blob.?);
    try std.testing.expectEqual(Role.support, plain_read.role);
    // Rewriting replaces the record (a second pull records its own commit).
    var again = written;
    again.revision = "89abcdef0123456789abcdef0123456789abcdef";
    try writeSidecar(arena, io, tmp.dir, name, again);
    try std.testing.expectEqualStrings(again.revision.?, (try readSidecar(arena, io, tmp.dir, name)).?.revision.?);
    // A schema 1 sidecar still reads, its `mtp` role as `draft`.
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"schema_version\":1,\"repo\":\"a/b\",\"file\":\"m\",\"revision\":\"0123456789abcdef0123456789abcdef01234567\",\"sha256\":\"1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529\",\"size\":1,\"role\":\"mtp\",\"downloaded_at\":\"2026-09-11T00:00:00Z\",\"nuclis_version\":\"0.1.0\"}" });
    const old = (try readSidecar(arena, io, tmp.dir, name)).?;
    try std.testing.expectEqual(Role.draft, old.role);
    try std.testing.expect(old.variant == null and old.adopted_at == null);
    // An adopted file nuclis could not match has no commit.
    var adopted = written;
    adopted.revision = null;
    adopted.downloaded_at = null;
    adopted.adopted_at = "2026-11-12T00:00:00Z";
    try writeSidecar(arena, io, tmp.dir, name, adopted);
    const adopted_read = (try readSidecar(arena, io, tmp.dir, name)).?;
    try std.testing.expect(adopted_read.revision == null and adopted_read.downloaded_at == null);
    try std.testing.expectEqualStrings("-", adopted_read.shortRevision());
    // Not ours: a short commit, an unknown key, a truncated file.
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"schema_version\":1,\"repo\":\"a/b\",\"file\":\"m\",\"revision\":\"abc\",\"sha256\":\"\",\"size\":1,\"role\":\"main\",\"downloaded_at\":\"\",\"nuclis_version\":\"\"}" });
    try std.testing.expectError(error.InvalidSidecar, readSidecar(arena, io, tmp.dir, name));
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"schema_version\":1,\"extra\":true}" });
    try std.testing.expectError(error.InvalidSidecar, readSidecar(arena, io, tmp.dir, name));
    try tmp.dir.writeFile(io, .{ .sub_path = name, .data = "{\"schema_version\":1," });
    try std.testing.expectError(error.InvalidSidecar, readSidecar(arena, io, tmp.dir, name));
}

test "a verified file whose encoding this build does not store still gets its role from the request" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var inventory = try inference.chat.test_inventory.inkling2(gpa);
    defer inventory.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const path = try std.fs.path.join(arena, &.{ root, "ternary.gguf" });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = try serializeDirectory(arena, inventory, .{ .encoding = .{ .tensor = "output.weight", .id = 34 } }) });
    try std.testing.expectEqual(@as(?Role, null), try roleFromHeader(gpa, io, path));
    try std.testing.expectEqual(Role.main, try resolveRole(try roleFromHeader(gpa, io, path), null));
    try std.testing.expectEqual(Role.mmproj, try resolveRole(try roleFromHeader(gpa, io, path), .mmproj));
}

test "registry entries translate into repository pulls with their companions" {
    var diag: config.Diagnostic = .{};
    const gemma: config.ModelEntry = .{ .repo = "unsloth/gemma-4-E4B-it-GGUF", .file = "g.gguf", .revision = "fc034cfff751157913579611efad8462ac1be606", .mmproj = "mmproj-F16.gguf" };
    var with: std.EnumSet(Role) = .empty;
    with.insert(.mmproj);
    const pull_options = try fromRegistry(.{ .repo = "gemma", .with = with, .force = true }, &gemma, &diag);
    try std.testing.expectEqualStrings("gemma", pull_options.name.?);
    try std.testing.expectEqualStrings("unsloth/gemma-4-E4B-it-GGUF", pull_options.repo);
    try std.testing.expectEqualStrings("g.gguf", pull_options.file.?);
    try std.testing.expectEqualStrings("fc034cfff751157913579611efad8462ac1be606", pull_options.revision.?);
    try std.testing.expectEqualStrings("mmproj-F16.gguf", pull_options.mmproj.?);
    try std.testing.expect(pull_options.draft == null and pull_options.force and !pull_options.all and pull_options.with.count() == 0);
    const all = try fromRegistry(.{ .repo = "gemma", .all = true }, &gemma, &diag);
    try std.testing.expect(all.mmproj != null and all.draft == null and all.revision != null);
    const plain = try fromRegistry(.{ .repo = "gemma" }, &.{ .repo = "a/b", .file = "f.gguf" }, &diag);
    try std.testing.expect(plain.mmproj == null and plain.revision == null);
    with = .empty;
    with.insert(.draft);
    try std.testing.expectError(error.NoSuchCompanion, fromRegistry(.{ .repo = "gemma", .with = with }, &gemma, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "no draft companion") != null);
    // A draft variant is the index's, never a registry entry's.
    try std.testing.expectError(error.ConflictingOptions, fromRegistry(.{ .repo = "gemma", .with = with, .draft_variant = "dspark" }, &.{ .repo = "a/b", .file = "f.gguf", .draft = "d.gguf" }, &diag));
    try std.testing.expectError(error.NotPullable, fromRegistry(.{ .repo = "local" }, &.{ .path = "/scratch/x.gguf" }, &diag));
    try std.testing.expectError(error.ConflictingOptions, fromRegistry(.{ .repo = "gemma", .file = "other.gguf" }, &gemma, &diag));
    // Overrides on a catalogue model pull as the catalogue name, unchanged.
    const sparse = try fromRegistry(.{ .repo = "inkling-2-mini", .all = true }, &.{ .ctx_size = 4096 }, &diag);
    try std.testing.expectEqualStrings("inkling-2-mini", sparse.repo);
    try std.testing.expect(sparse.all and sparse.name == null and sparse.file == null);
    try std.testing.expectError(error.NotPullable, fromRegistry(.{ .repo = "nowhere" }, &.{ .ctx_size = 4096 }, &diag));
    try std.testing.expect(isRegistryName("gemma") and !isRegistryName("qwen4-35b-a3b") and !isRegistryName("embeddinggemma-2") and !isRegistryName("a/b") and !isRegistryName(""));
}
