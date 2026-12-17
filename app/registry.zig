//! The model registry on disk: the provenance sidecar beside every verified
//! file under `<root>/models/<owner>/<repo>/`, and the listing of what that
//! directory holds (`list`), as data before any rendering.
//!
//! `<file>.nuclis.json` records the repository, resolved commit, SHA-256,
//! size, role, download time, and the nuclis version that wrote it;
//! `Sidecar` is both the JSON schema and the value, so `std.json` walks its
//! fields to parse and to print. Acquisition, removal, and the `model`
//! command's output live with the executable; this file reads and writes
//! the directory only. Results allocate into the caller's arena.
const std = @import("std");
const inference = @import("inference");
const config = @import("config.zig");
const catalog = @import("catalog.zig");
const audio_catalog = @import("audio/catalog.zig");
const Allocator = std.mem.Allocator;

pub const version = @import("build_options").version;

/// What a file is for. The header decides when it says so (`general.type`
/// `imatrix` or `mmproj`, or a `clip` architecture); otherwise the `--role`
/// flag (the catalogue resolves it later), and `main` when nothing says.
/// `support` is a safetensors artifact's configuration, tokenizer, or index;
/// `codec` a speech model's codec weights, pulled with it.
pub const Role = enum {
    main,
    mmproj,
    draft,
    imatrix,
    support,
    codec,

    /// A sidecar written before draft variants says `mtp` for a draft.
    pub fn jsonParse(alloc: Allocator, source: anytype, options: std.json.ParseOptions) !Role {
        const token = try source.nextAllocMax(alloc, .alloc_if_needed, options.max_value_len.?);
        const text = switch (token) {
            inline .string, .allocated_string => |t| t,
            else => return error.UnexpectedToken,
        };
        return parse(text) orelse error.InvalidEnumTag;
    }

    /// A role by name, `mtp` included as the old spelling of `draft`.
    pub fn parse(text: []const u8) ?Role {
        if (std.mem.eql(u8, text, "mtp")) return .draft;
        return std.meta.stringToEnum(Role, text);
    }
};

pub const sidecar_suffix = ".nuclis.json";
/// A sidecar is a few hundred bytes; anything larger is not ours.
pub const max_sidecar_bytes = 64 * 1024;
/// Upper bound on files a listing walks, and on nesting below a repository.
pub const max_listed_files = 10_000;
pub const max_depth_below_repo = 4;

/// The provenance record. `revision` is the 40-character commit and
/// `sha256` the 64-character lowercase digest, both as the Hub reported
/// them; `size` lets `ls` flag a file that changed underneath its sidecar.
/// Schema 2 adds the artifact and variant a file belongs to and `model
/// adopt`'s record: `adopted_at` instead of `downloaded_at`, and no
/// `revision` when the file matched no pinned file (its digest is then the
/// local one, which keeps the file identity-stable). Schema 1 still reads.
pub const Sidecar = struct {
    schema_version: u32 = 2,
    repo: []const u8,
    file: []const u8,
    /// Null for an adopted file that matched no pinned one.
    revision: ?[]const u8 = null,
    sha256: []const u8,
    size: u64,
    role: Role,
    /// The index artifact the file belongs to, and its draft variant.
    artifact: ?[]const u8 = null,
    variant: ?[]const u8 = null,
    /// RFC 3339 UTC, second resolution: one of the two is set.
    downloaded_at: ?[]const u8 = null,
    adopted_at: ?[]const u8 = null,
    /// The Hub's git blob id (40 hex) for a plain git file, which has no
    /// Hub SHA-256: `sha256` is then computed locally after the blob id
    /// verified the bytes. Null for LFS files.
    git_blob: ?[]const u8 = null,
    nuclis_version: []const u8,

    /// The commit's first 12 characters, or a dash for an unmatched adoption.
    pub fn shortRevision(self: Sidecar) []const u8 {
        return if (self.revision) |r| r[0..12] else "-";
    }
};

pub fn sidecarPath(alloc: Allocator, path: []const u8) ![]u8 {
    return std.mem.concat(alloc, u8, &.{ path, sidecar_suffix });
}

/// Null when there is no sidecar; `InvalidSidecar` when there is one nuclis
/// cannot read (a hand edit, a future schema). Strings live in `alloc`.
pub fn readSidecar(alloc: Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8) !?Sidecar {
    const bytes = dir.readFileAlloc(io, sub_path, alloc, .limited(max_sidecar_bytes)) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer alloc.free(bytes);
    const parsed = std.json.parseFromSliceLeaky(Sidecar, alloc, bytes, .{ .allocate = .alloc_always }) catch return error.InvalidSidecar;
    if (parsed.schema_version < 1 or parsed.schema_version > 2 or parsed.sha256.len != 64) return error.InvalidSidecar;
    if (parsed.revision) |r| if (r.len != 40) return error.InvalidSidecar;
    if (parsed.schema_version == 1 and (parsed.revision == null or parsed.downloaded_at == null)) return error.InvalidSidecar;
    return parsed;
}

/// Written whole; a sidecar is small enough that a torn write is a
/// `InvalidSidecar` on the next read, which `pull` treats as absent.
pub fn writeSidecar(alloc: Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, sidecar: Sidecar) !void {
    var buffer: std.Io.Writer.Allocating = .init(alloc);
    defer buffer.deinit();
    try std.json.Stringify.value(sidecar, .{ .whitespace = .indent_2, .emit_null_optional_fields = false }, &buffer.writer);
    try buffer.writer.writeByte('\n');
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = buffer.written() });
}

/// `YYYY-MM-DDThh:mm:ssZ` from Unix seconds; negative times are clamped to
/// the epoch (the clock is only ever read after 1970).
pub fn rfc3339(buffer: *[20]u8, unix_seconds: i64) []const u8 {
    const secs: u64 = if (unix_seconds < 0) 0 else @intCast(unix_seconds);
    const epoch: std.time.epoch.EpochSeconds = .{ .secs = secs };
    const day = epoch.getEpochDay().calculateYearDay();
    const month_day = day.calculateMonthDay();
    const time = epoch.getDaySeconds();
    return std.fmt.bufPrint(buffer, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}Z", .{
        day.year,               month_day.month.numeric(), @as(u32, month_day.day_index) + 1,
        time.getHoursIntoDay(), time.getMinutesIntoHour(), time.getSecondsIntoMinute(),
    }) catch unreachable;
}

pub fn modelsDir(alloc: Allocator, root: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root, "models" });
}

/// A model file found under `<root>/models` in the layout.
pub const Listed = struct {
    /// Relative to the models directory: `<owner>/<repo>/<file>`.
    path: []const u8,
    size: u64,
    sidecar: ?Sidecar,
    /// The registry entry that locates this file, when one does.
    registered: ?RegisteredAs = null,
};

/// How a file is named in `nuclis.json`: the entry and, when the entry
/// forces one, its prompt profile.
pub const RegisteredAs = struct { name: []const u8, profile: ?config.Profile };

/// A registry entry whose file is not on disk.
pub const MissingEntry = struct { name: []const u8, path: []const u8 };

/// One file of an installed model, as its sidecar records it.
pub const InstalledFile = struct {
    role: Role,
    variant: ?[]const u8 = null,
    /// Relative to the models directory.
    path: []const u8,
    size: u64,
    /// Against the index's pin for an index file, else `present` with a
    /// sidecar and `unverified` without one.
    status: catalog.Status,
    revision: ?[]const u8 = null,
    sha256: ?[]const u8 = null,
};

/// The options an index model runs with when nothing overrides them, as
/// `model ls -l` shows them.
pub const RunDefaults = struct {
    profile: ?config.Profile,
    speculative: bool,
    draft: ?[]const u8,
    draft_length: usize,
    think: ?inference.profiles.Effort,
    thinking_budget: ?usize,
};

/// A model on disk: an index artifact whose main file is present, or a
/// main file the index does not know, with the companions beside it.
pub const Installed = struct {
    /// The index name; for another file its registry name, else its
    /// repository path (`owner/repo`, or the file's path when a repository
    /// holds several).
    name: []const u8,
    /// Null when nothing tells what runs it (a safetensors directory of no
    /// known layout, a GGUF whose header does not parse).
    kind: ?catalog.ModelKind,
    /// The index artifact, null for a file not in the index.
    artifact: ?[]const u8 = null,
    /// The index artifact's role and support; null outside the index.
    role: ?catalog.Role = null,
    support: ?catalog.Support = null,
    registered: ?RegisteredAs = null,
    architecture: ?[]const u8 = null,
    quantization: []const u8,
    /// Whether an adapter runs it; an index model always does.
    runnable: bool,
    /// The files present, summed.
    size: u64,
    /// `engine.model` names it (the NOTE word `engine.model`; the
    /// catalogue's `default` is `role`).
    configured: bool = false,
    files: []const InstalledFile,
    defaults: ?RunDefaults = null,
    warnings: []const []const u8 = &.{},
};

/// An index artifact and whether it is installed, for `model ls --available`.
pub const AvailableFile = struct {
    role: Role,
    variant: ?[]const u8,
    /// Where it lands, relative to the models directory.
    local: []const u8,
    repo: []const u8,
    revision: []const u8,
    remote: []const u8,
    size: u64,
    sha256: []const u8,
    used_for: []const u8,
    status: catalog.Status,
};

pub const Available = struct {
    name: []const u8,
    title: []const u8,
    kind: catalog.ModelKind,
    role: catalog.Role,
    support: catalog.Support,
    summary: []const u8,
    /// The Hub repository a fine-tune derives from.
    base: ?[]const u8 = null,
    /// A preview entry's reason and what promotes it.
    reason: ?[]const u8 = null,
    promote_when: ?[]const u8 = null,
    repo: []const u8,
    revision: []const u8,
    architecture: []const u8,
    quantization: []const u8,
    /// The main file and those pulled with it.
    size: u64,
    installed: bool,
    files: []const AvailableFile,
    defaults: ?RunDefaults,
};

/// What `model ls` shows, before rendering.
pub const LsOptions = struct {
    long: bool = false,
    /// The index view instead of the installed one.
    available: bool = false,
    /// With `available`: archived artifacts too.
    all: bool = false,
};

pub const Listing = struct {
    schema_version: u32 = 8,
    models_dir: []const u8,
    /// Every installed model's files, summed.
    total_bytes: u64,
    /// By kind (chat, speech, transcription, decision, embedding, other),
    /// then by name.
    installed: []const Installed,
    /// Model files with no sidecar (`nuclis model adopt <path>` writes one).
    without_sidecar: []const []const u8,
    /// Index artifacts not installed and not archived.
    available: usize,
    /// Model files found above the `<owner>/<repo>/` level; they are not
    /// listed because nothing can say which repository they came from.
    outside_layout: usize,
    /// Registry entries whose file is absent.
    missing: []const MissingEntry = &.{},
    /// The index view, filled for `--available`.
    index: []const Available = &.{},

    pub fn find(self: Listing, name: []const u8) ?*const Installed {
        for (self.installed) |*i| if (std.mem.eql(u8, i.name, name) or (i.artifact != null and std.mem.eql(u8, i.artifact.?, name)) or (i.registered != null and std.mem.eql(u8, i.registered.?.name, name))) return i;
        return null;
    }
};

/// The defaults an index artifact runs with.
pub fn runDefaults(a: *const catalog.Artifact) ?RunDefaults {
    if (a.kind != .generation) return null;
    const v = a.verdict();
    return .{ .profile = a.defaults.profile, .speculative = v.speculative, .draft = if (a.draftCount() > 1) a.defaults.draft else null, .draft_length = v.draft_length, .think = a.defaults.think, .thinking_budget = a.defaults.thinking_budget };
}

/// A companion by its sidecar's role, else by the names the Hub uses
/// (`mmproj-*.gguf`, `mtp-*.gguf`, `dflash*.gguf`, `*imatrix*`); null for
/// a main file.
pub fn companionRole(f: Listed) ?Role {
    if (f.sidecar) |s| if (s.role != .main) return s.role;
    return companionRoleOfName(std.fs.path.basename(f.path));
}

pub fn companionRoleOfName(name: []const u8) ?Role {
    var lower: [256]u8 = undefined;
    const n = @min(name.len, lower.len);
    const l = std.ascii.lowerString(lower[0..n], name[0..n]);
    if (std.mem.indexOf(u8, l, "mmproj") != null) return .mmproj;
    if (std.mem.startsWith(u8, l, "mtp") or std.mem.indexOf(u8, l, "-mtp") != null or std.mem.indexOf(u8, l, "dflash") != null) return .draft;
    if (std.mem.indexOf(u8, l, "imatrix") != null) return .imatrix;
    return null;
}

/// Whether `file` sits in `dir` or one level below it (`MTP/` in the
/// Hub's layouts).
fn besideOrBelow(dir: []const u8, file: []const u8) bool {
    const d = std.fs.path.dirname(file) orelse "";
    if (std.mem.eql(u8, d, dir)) return true;
    const parent = std.fs.path.dirname(d) orelse "";
    return std.mem.eql(u8, parent, dir);
}

fn kindOrder(kind: ?catalog.ModelKind) u8 {
    const k = kind orelse return 5;
    return switch (k) {
        .generation => 0,
        .speech => 1,
        .transcription => 2,
        .decision => 3,
        .embedding => 4,
    };
}

/// What a file outside the index is, from its header (GGUF) or the files
/// beside it (safetensors): its kind, architecture, and whether an adapter
/// runs it, and the quantization its header declares. Only the GGUF
/// directory is read, within `inference.gguf.Limits`.
fn judgeLocal(arena: Allocator, io: std.Io, models: []const u8, path: []const u8) !struct { kind: ?catalog.ModelKind, architecture: ?[]const u8, runnable: bool, quantization: ?[]const u8 = null, warning: ?[]const u8 = null } {
    const absolute = try std.fs.path.join(arena, &.{ models, path });
    if (weightFormat(path) == .safetensors) {
        const dir = std.fs.path.dirname(absolute) orelse ".";
        if (try exists(io, try std.fs.path.join(arena, &.{ dir, "rl_agent_config.json" }))) return .{ .kind = .decision, .architecture = null, .runnable = true };
        if (try exists(io, try std.fs.path.join(arena, &.{ dir, "speech_tokenizer", "model.safetensors" }))) return .{ .kind = .speech, .architecture = null, .runnable = true };
        return .{ .kind = null, .architecture = null, .runnable = false };
    }
    var set = inference.gguf.Set.open(arena, io, absolute, .{}) catch return .{ .kind = null, .architecture = null, .runnable = false };
    defer set.deinit();
    const doc = set.document;
    const arch = try arena.dupe(u8, doc.string("general.architecture") orelse "");
    const file_type: ?u64 = if (doc.get("general.file_type")) |v| switch (v) {
        .unsigned => |n| n,
        .signed => |n| if (n >= 0) @intCast(n) else null,
        else => null,
    } else null;
    if (std.mem.eql(u8, arch, inference.embed.architecture)) return .{ .kind = .embedding, .architecture = arch, .runnable = true };
    if (audio_catalog.ofArchitecture(arch) != null) {
        var diag: config.Diagnostic = .{};
        _ = audio_catalog.ofDocument(arena, &doc, path, &diag) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            // No kind, so that `config sync` does not register it.
            error.NotATranscriptionModel, error.UnsupportedModelFile => return .{ .kind = null, .architecture = arch, .runnable = false, .quantization = if (file_type) |t| fileTypeName(t) else null, .warning = try arena.dupe(u8, diag.message()) },
        };
        return .{ .kind = .transcription, .architecture = arch, .runnable = true, .quantization = if (file_type) |t| fileTypeName(t) else null };
    }
    const adapter = inference.chat.adapterFor(arch);
    return .{
        .kind = if (adapter != null) .generation else null,
        .architecture = if (arch.len > 0) arch else null,
        .runnable = adapter != null,
        .quantization = if (file_type) |t| fileTypeName(t) else null,
    };
}

/// The name of a GGUF `general.file_type` (the file's declared dominant
/// quantization), null for a value not listed here.
pub fn fileTypeName(file_type: u64) ?[]const u8 {
    return switch (file_type) {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        else => null,
    };
}

/// The quantization a file name ends in (`Some-Model-Q4_K_M.gguf` →
/// `Q4_K_M`), for a file the index does not describe and whose header
/// declares no `general.file_type` this reads.
pub fn quantizationOf(path: []const u8) []const u8 {
    if (weightFormat(path) == .safetensors) return "safetensors";
    const base = std.fs.path.basename(path);
    const stem = if (inference.gguf.parseShardName(base)) |sn| sn.prefix else std.fs.path.stem(base);
    return if (std.mem.lastIndexOfScalar(u8, stem, '-')) |i| stem[i + 1 ..] else stem;
}

/// The installed models from a walk of `<root>/models` in the layout only
/// (owner directories, repository directories, then files, with
/// subdirectories such as `MTP/`): index artifacts first by their pinned
/// paths, then every other main file with the companions beside it.
/// Nothing is created; a missing directory lists nothing. `default_model`
/// marks the row `engine.model` names.
pub fn list(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models, default_model: ?[]const u8) !Listing {
    const models = try modelsDir(arena, root);
    var files: std.ArrayList(Listed) = .empty;
    var outside: usize = 0;
    if (std.Io.Dir.cwd().openDir(io, models, .{ .iterate = true })) |dir| {
        var d = dir;
        defer d.close(io);
        try collect(arena, io, d, "", 0, &files, &outside);
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }
    std.mem.sort(Listed, files.items, {}, struct {
        fn less(_: void, a: Listed, b: Listed) bool {
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.less);
    const claimed = try arena.alloc(bool, files.items.len);
    @memset(claimed, false);
    var installed: std.ArrayList(Installed) = .empty;
    var index: std.ArrayList(Available) = .empty;
    var available: usize = 0;
    for (&catalog.artifacts) |*a| {
        var present: std.ArrayList(InstalledFile) = .empty;
        var avail_files: std.ArrayList(AvailableFile) = .empty;
        var warnings: std.ArrayList([]const u8) = .empty;
        const main_expected = a.mainFiles().len;
        var main_found: usize = 0;
        var size: u64 = 0;
        for (a.files) |*f| {
            const local = try std.fs.path.join(arena, &.{ a.repo, f.path });
            var status: catalog.Status = .absent;
            for (files.items, claimed) |listed, *taken| if (std.mem.eql(u8, listed.path, local)) {
                taken.* = true;
                const recorded = listed.sidecar;
                status = if (recorded) |r| if (std.mem.eql(u8, r.sha256, f.sha256) and r.size == f.size) .present else .mismatch else .unverified;
                if (recorded) |r| if (r.size != listed.size) try warnings.append(arena, try arena.print("{s}: the size differs from its sidecar's", .{local}));
                if (status == .mismatch) try warnings.append(arena, try arena.print("{s}: its sidecar records other content than the index pins (`nuclis model pull {s} --force` replaces it)", .{ local, a.name }));
                if (status == .unverified) try warnings.append(arena, try arena.print("{s}: no sidecar (`nuclis model adopt {s}` verifies it)", .{ local, local }));
                if (f.role == .main) main_found += 1;
                size += listed.size;
                try present.append(arena, .{ .role = f.role, .variant = f.variant, .path = local, .size = listed.size, .status = status, .revision = if (recorded) |r| r.revision else null, .sha256 = if (recorded) |r| r.sha256 else null });
                break;
            };
            try avail_files.append(arena, .{ .role = f.role, .variant = f.variant, .local = local, .repo = a.origin(f), .revision = a.originRevision(f), .remote = catalog.Artifact.hubName(f), .size = f.size, .sha256 = f.sha256, .used_for = f.used_for, .status = status });
        }
        const main_present = main_found == main_expected;
        if (main_found == 0 and present.items.len > 0)
            try warnings.append(arena, try arena.print("only companions are present; `nuclis model pull {s}` fetches the model", .{a.name}))
        else if (main_found > 0 and !main_present)
            try warnings.append(arena, try arena.print("{d} of {d} main shards are present; `nuclis model pull {s}` fetches the set", .{ main_found, main_expected, a.name }));
        if (main_present or present.items.len > 0) {
            try installed.append(arena, .{ .name = a.name, .kind = a.kind, .artifact = a.name, .role = a.role, .support = a.support, .architecture = a.architecture, .quantization = a.quantization, .runnable = main_present, .size = size, .files = present.items, .defaults = runDefaults(a), .warnings = warnings.items });
        } else if (a.listed(false)) available += 1;
        try index.append(arena, .{ .name = a.name, .title = a.title, .kind = a.kind, .role = a.role, .support = a.support, .summary = a.summary, .base = a.base, .reason = a.reason, .promote_when = a.promote_when, .repo = a.repo, .revision = a.revision, .architecture = a.architecture, .quantization = a.quantization, .size = a.totalSize(), .installed = main_present, .files = avail_files.items, .defaults = runDefaults(a) });
    }
    // Files outside the index: each main file (or GGUF shard set) a row, its companions with it.
    var without: std.ArrayList([]const u8) = .empty;
    for (files.items) |f| if (f.sidecar == null) try without.append(arena, f.path);
    for (files.items, claimed) |f, *taken| {
        if (taken.* or companionRole(f) != null) continue;
        if (inference.gguf.parseShardName(f.path)) |sn| if (sn.index > 1) continue;
        taken.* = true;
        const dir = std.fs.path.dirname(f.path) orelse "";
        var row_files: std.ArrayList(InstalledFile) = .empty;
        try row_files.append(arena, localFile(f, .main));
        var size: u64 = f.size;
        var warnings: std.ArrayList([]const u8) = .empty;
        if (f.sidecar) |s| if (s.size != f.size) try warnings.append(arena, try arena.print("{s}: the size differs from its sidecar's", .{f.path}));
        if (inference.gguf.parseShardName(f.path)) |sn| if (sn.index == 1 and sn.total > 1) {
            var found_shards: usize = 1;
            for (files.items, claimed) |sib, *sib_taken| {
                if (sib_taken.*) continue;
                const sib_sn = inference.gguf.parseShardName(sib.path) orelse continue;
                if (sib_sn.total == sn.total and sib_sn.index > 1 and std.mem.eql(u8, sib_sn.prefix, sn.prefix)) {
                    sib_taken.* = true;
                    found_shards += 1;
                    size += sib.size;
                    try row_files.append(arena, localFile(sib, .main));
                    if (sib.sidecar) |s| if (s.size != sib.size) try warnings.append(arena, try arena.print("{s}: the size differs from its sidecar's", .{sib.path}));
                }
            }
            if (found_shards < sn.total) try warnings.append(arena, try arena.print("{d} of {d} shards present", .{ found_shards, sn.total }));
        };
        for (files.items, claimed) |c, *c_taken| {
            if (c_taken.* or !besideOrBelow(dir, c.path)) continue;
            const role = companionRole(c) orelse continue;
            c_taken.* = true;
            size += c.size;
            try row_files.append(arena, localFile(c, role));
        }
        const judged = try judgeLocal(arena, io, models, f.path);
        if (judged.warning) |w| try warnings.append(arena, w);
        try installed.append(arena, .{ .name = f.path, .kind = judged.kind, .architecture = judged.architecture, .quantization = judged.quantization orelse quantizationOf(f.path), .runnable = judged.runnable, .size = size, .files = row_files.items, .warnings = warnings.items });
    }
    // A companion or non-first shard with no main file beside it is a row of its own.
    for (files.items, claimed) |f, taken| if (!taken) {
        const orphan_shard = if (inference.gguf.parseShardName(f.path)) |sn| sn.index > 1 else false;
        try installed.append(arena, .{
            .name = f.path,
            .kind = null,
            .quantization = quantizationOf(f.path),
            .runnable = false,
            .size = f.size,
            .files = try arena.dupe(InstalledFile, &.{localFile(f, companionRole(f) orelse .main)}),
            .warnings = try arena.dupe([]const u8, &.{if (orphan_shard) "a non-first shard without shard 1 beside it" else "a companion without its model beside it"}),
        });
    };
    // Rows outside the index are named by repository when it holds one main file.
    for (installed.items) |*row| if (row.artifact == null and row.files[0].role == .main) {
        const repo = repoOf(row.name) orelse continue;
        var mains: usize = 0;
        for (installed.items) |other| if (other.artifact == null and repoOf(other.name) != null and std.mem.eql(u8, repoOf(other.name).?, repo)) {
            mains += 1;
        };
        if (mains == 1) row.name = repo;
    };
    // The registry's view: an entry locating a row's main file names it.
    var missing: std.ArrayList(MissingEntry) = .empty;
    for (registry.entries) |named| {
        const e = named.entry;
        const as: RegisteredAs = .{ .name = named.name, .profile = e.profile };
        const relative: ?[]const u8 = if (e.path) |p| blk: {
            if (!std.fs.path.isAbsolute(p)) break :blk p;
            if (std.mem.startsWith(u8, p, models) and p.len > models.len + 1 and p[models.len] == '/') break :blk p[models.len + 1 ..];
            // Outside the layout: only its existence can be checked.
            std.Io.Dir.cwd().access(io, p, .{}) catch try missing.append(arena, .{ .name = named.name, .path = p });
            continue;
        } else if (e.repo != null and e.file != null) try std.fs.path.join(arena, &.{ e.repo.?, e.file.? }) else null;
        const location = relative orelse continue;
        const found = for (installed.items) |*row| {
            if (!std.mem.eql(u8, row.files[0].path, location) or row.files[0].role != .main) continue;
            row.registered = as;
            if (row.artifact == null) row.name = named.name;
            if (row.kind == null) row.kind = e.kind orelse .generation;
            break true;
        } else false;
        if (!found) try missing.append(arena, .{ .name = named.name, .path = location });
    }
    var total: u64 = 0;
    for (installed.items) |*row| {
        total += row.size;
        if (default_model) |d| row.configured = std.mem.eql(u8, row.name, d) or (row.registered != null and std.mem.eql(u8, row.registered.?.name, d));
    }
    std.mem.sort(Installed, installed.items, {}, struct {
        fn less(_: void, a: Installed, b: Installed) bool {
            const ka = kindOrder(a.kind);
            const kb = kindOrder(b.kind);
            if (ka != kb) return ka < kb;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.less);
    // The index view: by kind as the installed rows, each kind's default
    // first, then by name.
    std.mem.sort(Available, index.items, {}, struct {
        fn less(_: void, a: Available, b: Available) bool {
            const ka = kindOrder(a.kind);
            const kb = kindOrder(b.kind);
            if (ka != kb) return ka < kb;
            if ((a.role == .default) != (b.role == .default)) return a.role == .default;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.less);
    return .{ .models_dir = models, .total_bytes = total, .installed = installed.items, .without_sidecar = without.items, .available = available, .outside_layout = outside, .missing = missing.items, .index = index.items };
}

fn localFile(f: Listed, role: Role) InstalledFile {
    return .{ .role = role, .variant = if (f.sidecar) |s| s.variant else null, .path = f.path, .size = f.size, .status = if (f.sidecar != null) .present else .unverified, .revision = if (f.sidecar) |s| s.revision else null, .sha256 = if (f.sidecar) |s| s.sha256 else null };
}

/// `owner/repo` of a path in the layout.
pub fn repoOf(path: []const u8) ?[]const u8 {
    const first = std.mem.indexOfScalar(u8, path, '/') orelse return null;
    const second = std.mem.indexOfScalarPos(u8, path, first + 1, '/') orelse return null;
    return path[0..second];
}

fn collect(arena: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, depth: u8, files: *std.ArrayList(Listed), outside: *usize) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const is_model = weightFormat(entry.name) != null;
        switch (entry.kind) {
            .directory => {
                if (depth >= 2 + max_depth_below_repo) continue;
                var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
                defer child.close(io);
                const child_prefix = try std.mem.concat(arena, u8, &.{ prefix, entry.name, "/" });
                try collect(arena, io, child, child_prefix, depth + 1, files, outside);
            },
            .file => {
                if (!is_model) continue;
                if (depth < 2) {
                    outside.* += 1;
                    continue;
                }
                if (files.items.len == max_listed_files) return error.TooManyFiles;
                const stat = try dir.statFile(io, entry.name, .{});
                const sidecar_name = try sidecarPath(arena, entry.name);
                const sidecar = readSidecar(arena, io, dir, sidecar_name) catch |err| switch (err) {
                    error.InvalidSidecar => null,
                    else => return err,
                };
                try files.append(arena, .{ .path = try std.mem.concat(arena, u8, &.{ prefix, entry.name }), .size = stat.size, .sidecar = sidecar });
            },
            else => {},
        }
    }
}

/// The weight container a file name names, by extension: the rule
/// `huggingface.format` applies to Hub names, kept here so the registry
/// reads the directory without the downloader.
pub const WeightFormat = enum { gguf, safetensors };

pub fn weightFormat(name: []const u8) ?WeightFormat {
    if (std.mem.endsWith(u8, name, ".gguf")) return .gguf;
    if (std.mem.endsWith(u8, name, ".safetensors")) return .safetensors;
    return null;
}

fn exists(io: std.Io, path: []const u8) !bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

test "weight formats by extension" {
    try std.testing.expectEqual(WeightFormat.gguf, weightFormat("a/b-Q4_K_M.gguf").?);
    try std.testing.expectEqual(WeightFormat.safetensors, weightFormat("model.safetensors").?);
    try std.testing.expectEqual(@as(?WeightFormat, null), weightFormat("config.json"));
}
