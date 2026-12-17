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
//! Each command allocates into one arena freed on return. Progress renders on
//! stderr from the package's sink, where the Ctrl-C flag is polled; results
//! go to the caller's writer so `--json` and the text form derive from the
//! same values. Remote inspection reads the file's head through `readRange`
//! until the GGUF directory parses (bounded by the parser's 64 MiB limit):
//! the adapter binding makes a file runnable, the catalogue pinning the Hub
//! digest makes it supported, and otherwise the first offending tensor or
//! encoding is the verdict. `Sidecar` is both the JSON schema and the value,
//! so `std.json` walks its fields to parse and to print.
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const config = @import("config.zig");
const catalog = @import("catalog.zig");
const audio_catalog = @import("audio/catalog.zig");
const interrupt = @import("interrupt.zig");
const inspection = @import("inspect.zig");
const compare = @import("inventory.zig");
const layouts = @import("layout.zig");
const memories = @import("memory.zig");
const kit = @import("ui.zig");
const errors = @import("errors.zig");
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
    if (options.file != null or options.revision != null) {
        diag.set("{s} is a registry entry and pins its file and revision; pull by repository id ({s}) to choose another", .{ options.repo, entry.repo.? });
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
    translated.repo = entry.repo.?;
    translated.file = entry.file.?;
    translated.revision = entry.revision;
    translated.with = .empty;
    translated.all = false;
    translated.variants = false;
    if (options.all or options.with.contains(.mmproj)) translated.mmproj = entry.mmproj;
    if (options.all or options.with.contains(.draft)) translated.draft = entry.draft;
    return translated;
}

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
fn roleFromHeader(alloc: Allocator, io: std.Io, path: []const u8) !?Role {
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
fn isEmbeddingFile(alloc: Allocator, io: std.Io, path: []const u8) !bool {
    var doc = inference.gguf.open(alloc, io, path, .{}) catch |err| switch (err) {
        error.UnsupportedTensorType, error.InvalidShape, error.Overflow => return false,
        else => return err,
    };
    defer doc.deinit();
    return std.mem.eql(u8, doc.string("general.architecture") orelse "", inference.embed.architecture);
}

pub fn modelsDir(alloc: Allocator, root: []const u8) ![]u8 {
    return std.fs.path.join(alloc, &.{ root, "models" });
}

// ---- pull ------------------------------------------------------------------

const PulledFile = struct {
    path: []const u8,
    size: u64,
    sha256: []const u8,
    transport: []const u8,
    /// Bytes continued from a partial download an earlier pull kept.
    resumed_bytes: u64 = 0,
    role: Role,
    sidecar: []const u8,
};

const PullReport = struct {
    schema_version: u32 = 3,
    /// The catalogue or registry name when one was given, else null.
    name: ?[]const u8,
    repo: []const u8,
    requested_revision: []const u8,
    revision: []const u8,
    files: []const PulledFile,
    /// The registry entry `--register` wrote, the file it lives in, and the
    /// key that makes it the default.
    registered: ?struct { name: []const u8, config: []const u8, key: []const u8 = "engine.model" } = null,
};

const SelectionReport = struct {
    schema_version: u32 = 1,
    repo: []const u8,
    revision: []const u8,
    card: hf.Card = .{},
    selection_required: []const Choice,
    const Choice = struct { name: []const u8, size: u64 };
};

/// One file to fetch: its exact Hub name, the role the caller knows (the
/// index's or `--role`), and the digest it must have (the index's pinned
/// one, or the Hub's own for a raw repository): a SHA-256, or for a plain
/// git file only its blob id. `pinned` marks a digest the index states;
/// `destination` places the file away from its repository's layout.
const Job = struct {
    name: []const u8,
    role: ?Role,
    sha256: ?[]const u8,
    git_blob: ?[]const u8 = null,
    size: u64,
    pinned: bool = false,
    variant: ?[]const u8 = null,
    destination: ?[]const u8 = null,
};

fn hexOrNull(arena: Allocator, bytes: anytype) !?[]const u8 {
    const value = bytes orelse return null;
    return try arena.dupe(u8, &std.fmt.bytesToHex(value, .lower));
}

fn remoteJob(arena: Allocator, f: hf.RemoteFile, role: ?Role) !Job {
    const kind = hf.format(f.name);
    return .{
        .name = try arena.dupe(u8, f.name),
        .role = if (kind == null) .support else role,
        .sha256 = try hexOrNull(arena, f.sha256),
        .git_blob = try hexOrNull(arena, f.git_oid),
        .size = f.size,
    };
}

/// The files of an index artifact that come from one repository at one
/// commit: one listing and one report.
const Plan = struct {
    artifact: *const catalog.Artifact,
    repo: []const u8,
    revision: []const u8,
    files: []const *const catalog.File,
};

/// Which of an artifact's files a pull takes: the main file and those
/// pulled with it, then `--with` roles (a draft by variant or the
/// default), `--all` (each role's default, every variant with
/// `--variants`). Refuses a role or variant the artifact does not have.
pub fn selectFiles(arena: Allocator, a: *const catalog.Artifact, options: PullOptions, diag: *config.Diagnostic) ![]const *const catalog.File {
    var wanted = options.with.iterator();
    while (wanted.next()) |role| if (a.companion(role) == null) {
        diag.set("{s} has no {s} companion in the index", .{ a.name, @tagName(role) });
        return error.NoSuchCompanion;
    };
    if (options.draft_variant) |v| if (a.draft(v) == null) {
        var names: std.ArrayList(u8) = .empty;
        for (a.files) |f| if (f.role == .draft) if (f.variant) |fv| {
            if (names.items.len > 0) try names.appendSlice(arena, ", ");
            try names.appendSlice(arena, fv);
        };
        diag.set("{s} has no draft variant {s} (it has: {s})", .{ a.name, v, if (names.items.len > 0) names.items else "a single unnamed draft" });
        return error.NoSuchCompanion;
    };
    var files: std.ArrayList(*const catalog.File) = .empty;
    for (a.files) |*f| {
        const take = catalog.pulledWith(f.role) or switch (f.role) {
            .draft => if (options.all and options.variants) true else if (options.draft_variant) |v| std.mem.eql(u8, f.variant orelse "", v) else (options.all or options.with.contains(.draft)) and f == a.draft(null).?,
            else => options.all or options.with.contains(f.role),
        };
        if (take) try files.append(arena, f);
    }
    return files.items;
}

/// Resolves the repository (an index name or an `owner/repo` id) and its
/// revision, prints the pinned commit, downloads or verifies each file,
/// and writes the sidecars. An index artifact whose files come from
/// several repositories pulls one repository at a time, each with its own
/// report (under `json`, one array of them). `diag` carries the reason of
/// every typed failure.
pub fn pull(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    const a = catalog.find(options.repo) orelse return pullOne(gpa, io, environ, root, options, null, json, out, ui, diag);
    if (options.file != null or options.revision != null) {
        diag.set("{s} is an index name and pins its files and commit; pull by repository id ({s}) to choose another", .{ a.name, a.repo });
        return error.ConflictingOptions;
    }
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const groups = try groupByOrigin(arena, a, try selectFiles(arena, a, options, diag));
    if (options.register != null and groups.len > 1) {
        diag.set("{s} pulls from {d} repositories; register it with `nuclis config sync` after the pull", .{ a.name, groups.len });
        return error.ConflictingOptions;
    }
    if (!json or groups.len == 1) {
        // The other repositories first, so the artifact's own report is last.
        for (groups[1..]) |g| {
            try pullOne(gpa, io, environ, root, options, g, json, out, ui, diag);
            if (!json) try out.writeByte('\n');
        }
        return pullOne(gpa, io, environ, root, options, groups[0], json, out, ui, diag);
    }
    // Several repositories under --json: one array, one report per
    // repository, written only once every pull succeeded.
    var reports: std.Io.Writer.Allocating = .init(arena);
    try reports.writer.writeAll("[\n");
    for (groups[1..]) |g| {
        try pullOne(gpa, io, environ, root, options, g, json, &reports.writer, ui, diag);
        try reports.writer.writeAll(",\n");
    }
    try pullOne(gpa, io, environ, root, options, groups[0], json, &reports.writer, ui, diag);
    try reports.writer.writeAll("]\n");
    return out.writeAll(reports.written());
}

/// One catalogue entry as `pull --catalogue` takes it: the files `--all`
/// selects, and what of them is already here and verified.
pub const CatalogueEntry = struct {
    artifact: *const catalog.Artifact,
    files: []const *const catalog.File,
    bytes: u64,
    /// Bytes of `files` whose sidecar records the index's digest and size.
    present: u64,
};

/// Every default entry in catalogue order, with `extra` every extra that
/// is not archived too, each with its `--all` files; archived entries
/// never. `models` is the models directory the sidecars are read from
/// (`present` counts zero for a directory that does not exist).
pub fn catalogueSelection(arena: Allocator, io: std.Io, models: []const u8, extra: bool) ![]const CatalogueEntry {
    var entries: std.ArrayList(CatalogueEntry) = .empty;
    var diag: config.Diagnostic = .{};
    for (&catalog.artifacts) |*a| {
        if (a.support == .archived or (a.role == .extra and !extra)) continue;
        const files = try selectFiles(arena, a, .{ .all = true }, &diag);
        var entry: CatalogueEntry = .{ .artifact = a, .files = files, .bytes = 0, .present = 0 };
        for (files) |f| {
            entry.bytes += f.size;
            const local = try catalog.localPath(arena, models, a, f);
            const recorded = readSidecar(arena, io, .cwd(), try sidecarPath(arena, local)) catch |err| switch (err) {
                error.InvalidSidecar, error.FileNotFound, error.NotDir => null,
                else => return err,
            };
            if (recorded) |r| if (std.mem.eql(u8, r.sha256, f.sha256) and r.size == f.size) {
                entry.present += f.size;
            };
        }
        try entries.append(arena, entry);
    }
    return entries.items;
}

/// `pull --catalogue`: every default entry (with `--extra`, every extra
/// not archived too) with its default companions, so one command sets a
/// machine up; archived entries are never pulled. The plan
/// prints first. An entry that fails is reported and the rest continue; an
/// interrupt stops them all. Under `--json`, one array of the per-repository
/// reports, written at the end.
pub fn pullCatalogue(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const entries = try catalogueSelection(arena, io, try modelsDir(arena, root), options.extra);
    if (!json) {
        try renderCataloguePlan(arena, out, entries, ui);
        try out.flush();
    }
    var reports: std.Io.Writer.Allocating = .init(arena);
    var failed: std.ArrayList([]const u8) = .empty;
    var written: usize = 0;
    for (entries) |e| {
        const entry_options: PullOptions = .{ .repo = e.artifact.name, .all = true, .force = options.force };
        diag.len = 0;
        if (!json) try out.writeByte('\n');
        const result = if (json) pullReports(gpa, io, environ, root, entry_options, e, &reports.writer, &written, ui, diag) else pull(gpa, io, environ, root, entry_options, false, out, ui, diag);
        result catch |err| {
            if (err == error.Cancelled) return err;
            try failed.append(arena, try arena.dupe(u8, e.artifact.name));
            if (!json) {
                var words: [64]u8 = undefined;
                const why = if (diag.len > 0) diag.message() else if (errors.describe(err).len > 0) errors.describe(err) else errors.words(&words, @errorName(err));
                try kit.blocks.result(out, ui, .failed, e.artifact.name, try kit.text.clean(arena, why));
                try out.flush();
            }
        };
    }
    diag.len = 0;
    if (json) try out.print("[\n{s}]\n", .{reports.written()});
    if (!json) {
        try out.writeByte('\n');
        try kit.blocks.summary(out, ui, .{ .ok = entries.len - failed.items.len, .failed = failed.items.len });
    }
    if (failed.items.len > 0) {
        diag.set("{d} of {d} entries did not pull: {s}; pull them by name to see why", .{ failed.items.len, entries.len, try std.mem.join(arena, ", ", failed.items) });
        return error.CatalogueIncomplete;
    }
    if (!json) try kit.blocks.hint(out, ui, "next: ", "nuclis config init", " (or `nuclis config sync` beside an existing nuclis.json)");
}

/// One entry's per-repository JSON reports appended to `w`, comma-separated
/// across calls by `written`; nothing is appended for a repository whose
/// pull failed.
fn pullReports(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, options: PullOptions, entry: CatalogueEntry, w: *std.Io.Writer, written: *usize, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    for (try groupByOrigin(arena, entry.artifact, entry.files)) |g| {
        var one: std.Io.Writer.Allocating = .init(arena);
        try pullOne(gpa, io, environ, root, options, g, true, &one.writer, ui, diag);
        if (written.* > 0) try w.writeAll(",\n");
        try w.writeAll(std.mem.trimEnd(u8, one.written(), "\n"));
        written.* += 1;
    }
    try w.writeByte('\n');
}

/// The plan `pull --catalogue` prints before any download: what each
/// entry brings, its size, and whether it is here.
fn renderCataloguePlan(arena: Allocator, out: *std.Io.Writer, entries: []const CatalogueEntry, ui: kit.Ui) !void {
    var total: u64 = 0;
    var present: u64 = 0;
    var files: usize = 0;
    for (entries) |e| {
        total += e.bytes;
        present += e.present;
        files += e.files.len;
    }
    try kit.blocks.header(out, ui, "the catalogue", try std.fmt.allocPrint(arena, "{f}, {f}, {f} · {f} to fetch", .{
        kit.values.countIrregular(entries.len, "entry", "entries"),
        kit.values.count(files, "file"),
        kit.values.size(total),
        kit.values.size(total - present),
    }));
    const columns = [_]kit.table.Column{
        .{ .title = "NAME" },
        .{ .title = "BRINGS", .drop = 1 },
        .{ .title = "SIZE", .alignment = .right },
        .{ .title = "STATUS" },
    };
    const rows = try arena.alloc([]const kit.table.Cell, entries.len);
    for (entries, rows) |e, *row| {
        var names: std.ArrayList(u8) = .empty;
        for (e.files, 0..) |f, i| {
            if (i > 0) try names.append(arena, ' ');
            try names.appendSlice(arena, f.variant orelse @tagName(f.role));
        }
        const status: kit.style.Status, const word = if (e.present == e.bytes) .{ .ok, "here" } else if (e.present == 0) .{ .not_checked, "to fetch" } else .{ .stopped, "partly here" };
        row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = e.artifact.name, .role = .id },
            .{ .text = names.items, .role = .muted },
            .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(e.bytes)}) },
            .{ .text = try kit.blocks.statusText(arena, ui, status, word), .role = status.role() },
        });
    }
    try kit.table.render(out, ui, arena, 0, &columns, rows);
}

/// `files` as one plan per origin (repository and commit), in first-seen
/// order: the main file's comes first.
pub fn groupByOrigin(arena: Allocator, a: *const catalog.Artifact, files: []const *const catalog.File) ![]const Plan {
    var groups: std.ArrayList(Plan) = .empty;
    for (files) |f| {
        const repo = a.origin(f);
        const revision = a.originRevision(f);
        const group = for (groups.items) |*g| {
            if (std.mem.eql(u8, g.repo, repo) and std.mem.eql(u8, g.revision, revision)) break g;
        } else null;
        if (group) |g| {
            g.files = try std.mem.concat(arena, *const catalog.File, &.{ g.files, &.{f} });
        } else try groups.append(arena, .{ .artifact = a, .repo = repo, .revision = revision, .files = try arena.dupe(*const catalog.File, &.{f}) });
    }
    return groups.items;
}

fn pullOne(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, options: PullOptions, plan: ?Plan, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (options.repo.len == 0) return error.MissingRepository;
    const models = try modelsDir(arena, root);

    interrupt.install();
    interrupt.installTerminate();
    // The package's allocator must be thread safe: the concurrent workers
    // share it. `gpa` from `std.process.Init` is.
    var client = hf.Client.init(gpa, io, environ);
    const pull_started: std.Io.Timestamp = .now(io, .awake);
    var display: Display = .{
        .io = io,
        .ui = if (json) .plain else kit.Ui.detect(environ, io, std.Io.File.stderr()),
        .json = json,
        .offset_s = kit.values.utcOffset(std.Io.Timestamp.now(io, .real).toSeconds()),
        .started = pull_started,
    };
    client.progress = .{ .context = &display, .update = Display.update };

    // 1. Resolve. An index plan pins repository, files, commit, and digests
    //    from the table; a repository id resolves them on the Hub.
    var jobs: std.ArrayList(Job) = .empty;
    var request: hf.Request = .{ .repo_id = options.repo, .revision = options.revision orelse "main", .local_dir = models };
    var pinned: [40]u8 = undefined;
    if (plan) |p| {
        const a = p.artifact;
        request.repo_id = p.repo;
        request.revision = p.revision;
        @memcpy(&pinned, p.revision[0..40]);
        // Safetensors weights and a codec bring support files: one listing
        // at the pinned commit names them, and must hold every one the
        // index names.
        var listed: ?hf.Catalog = null;
        defer if (listed) |*l| l.deinit();
        for (p.files) |f| if (f.support.len > 0 or hf.format(f.path) == .safetensors) {
            listed = client.list(request) catch |err| return listFailure(err, arena, client, request, options.repo, diag);
            break;
        };
        for (p.files) |f| {
            const name = catalog.Artifact.hubName(f);
            const destination: ?[]const u8 = if (f.remote != null) try catalog.localPath(arena, models, a, f) else null;
            const first = jobs.items.len;
            if (listed) |*remote| if (f.support.len > 0 or hf.format(f.path) == .safetensors) {
                const selected = (hf.select(arena, remote, name) catch |err| return hubFailure(err, options.repo, diag)).?;
                for (selected) |r| {
                    var job = try remoteJob(arena, r, if (std.mem.eql(u8, r.name, name)) f.role else null);
                    if (std.mem.eql(u8, r.name, name)) {
                        if (!std.mem.eql(u8, job.sha256 orelse "", f.sha256)) {
                            diag.set("{s}: the Hub's digest at commit {s} is not the index's {s}…; the index entry needs updating", .{ name, p.revision[0..12], f.sha256[0..12] });
                            return error.CatalogMismatch;
                        }
                        job.pinned = true;
                    }
                    try jobs.append(arena, job);
                }
                for (f.support) |support| {
                    for (jobs.items[first..]) |job| {
                        if (std.mem.eql(u8, job.name, support)) break;
                    } else {
                        diag.set("{s}: {s} is not beside the weights at commit {s}; the index entry needs updating", .{ a.name, support, p.revision[0..12] });
                        return error.CatalogMismatch;
                    }
                }
                continue;
            };
            try jobs.append(arena, .{ .name = name, .role = f.role, .sha256 = f.sha256, .size = f.size, .pinned = true, .variant = f.variant, .destination = destination });
        }
        if (listed) |l| pinned = l.revision;
    } else {
        if (options.all or options.with.count() != 0 or options.draft_variant != null) {
            diag.set("--with and --all need an index name; {s} is a repository id (pass --file per companion)", .{options.repo});
            return error.ConflictingOptions;
        }
        request.filename = options.file;
        var remote = client.list(request) catch |err| return listFailure(err, arena, client, request, options.repo, diag);
        defer remote.deinit();
        pinned = remote.revision;
        const selected = (hf.select(arena, &remote, request.filename) catch |err| return hubFailure(err, options.repo, diag)) orelse {
            try renderSelection(arena, out, .{ .repo = options.repo, .revision = &pinned, .selection_required = try choices(arena, remote.files) }, json, ui);
            try out.flush();
            diag.set("{s} has {d} model files; pass --file <name>", .{ options.repo, remote.files.len });
            return error.SelectionRequired;
        };
        for (selected) |f| try jobs.append(arena, try remoteJob(arena, f, options.role));
        // A registry entry's companions, by exact name at the same commit.
        for ([_]struct { name: ?[]const u8, role: Role }{ .{ .name = options.mmproj, .role = .mmproj }, .{ .name = options.draft, .role = .draft } }) |companion| {
            const name = companion.name orelse continue;
            const file = for (remote.files) |f| {
                if (std.mem.eql(u8, f.name, name)) break f;
            } else {
                diag.set("{s}: no GGUF named {s} in the repository (the registry entry's {s} companion)", .{ options.repo, name, @tagName(companion.role) });
                return error.FileNotFound;
            };
            try jobs.append(arena, try remoteJob(arena, file, companion.role));
        }
    }
    const revision: []const u8 = &pinned;
    request.revision = revision;
    var model_kind: ?catalog.ModelKind = if (plan) |p| if (p.artifact.kind != .generation) p.artifact.kind else null else null;
    if (options.register) |name| {
        if (options.config_path == null) return error.MissingHome;
        const main_file = for (jobs.items) |job| {
            if (job.role == null or job.role == .main) break job.name;
        } else null;
        if (plan == null) if (main_file) |f| if (hf.format(f) == .safetensors) {
            // Laya's layout registers as a decision model; any other
            // checkpoint only once its downloaded config.json proves it a
            // speech model (`speechCheckpoint`, after the transfer).
            if (besideWeights(f, jobs.items, "rl_agent_config.json")) {
                model_kind = .decision;
            } else if (!besideWeights(f, jobs.items, "config.json")) {
                diag.set("{s} is a safetensors artifact with neither rl_agent_config.json nor config.json beside it; only a Laya decision or Qwen3-TTS checkpoint registers (pull it without --register)", .{f});
                return error.NotRunnable;
            }
        };
        try config.registrable(name, request.repo_id, main_file, diag);
    }
    const pinned_name: ?[]const u8 = if (plan) |p| p.artifact.name else null;
    if (!json) try renderHeader(arena, out, ui, pinned_name orelse options.name, request.repo_id, if (pinned_name != null) null else options.revision orelse "main", revision);
    try out.flush();

    // 2. Destinations: a sidecar recording other content is a conflict
    //    unless `--force`, whose verified download replaces the file (the
    //    old one stays until then) and then its sidecar; a file without one
    //    is left to the package's verification.
    for (jobs.items) |job| {
        var placed = request;
        placed.destination = job.destination;
        // Every job is one named file, support files included.
        placed.exact = true;
        const path = try client.localPath(placed, job.name);
        defer gpa.free(path);
        const sidecar = try sidecarPath(arena, path);
        const recorded = readSidecar(arena, io, .cwd(), sidecar) catch |err| switch (err) {
            error.InvalidSidecar => null,
            else => return err,
        };
        if (recorded) |r| {
            // A plain git file has only its blob id on the Hub.
            const same = if (job.sha256) |sha| std.mem.eql(u8, r.sha256, sha) else std.mem.eql(u8, r.git_blob orelse "", job.git_blob.?);
            if (same and r.size == job.size) continue;
            if (!options.force) {
                const want, const kind = if (job.sha256) |sha| .{ sha, "sha256" } else .{ job.git_blob.?, "git blob" };
                const have = if (job.sha256 != null) r.sha256 else r.git_blob orelse "(none recorded)";
                diag.set("{s}: its sidecar records commit {s} ({s} {s}…), the request resolved to commit {s} ({s} {s}…); pass --force to replace it", .{ path, r.shortRevision(), kind, have[0..@min(12, have.len)], revision[0..12], kind, want[0..12] });
                return error.ExistingFileMismatch;
            }
        }
    }

    // 3. Transfer. Multi-shard main GGUF sets stage downloaded shards to
    //    `<path>.staged`, verify every shard's digest and header before
    //    publishing any shard, and then rename every staged shard into place
    //    with its sidecar. Single files and companions publish directly.
    request.replace = options.force;
    var report: std.ArrayList(PulledFile) = .empty;
    // What `--register` records: filled per verified file by its role.
    var registration: config.Registration = .{ .repo = request.repo_id, .revision = revision, .file = null, .profile = options.profile, .kind = model_kind };
    var main_path: ?[]const u8 = null;
    var stamp: [20]u8 = undefined;
    const downloaded_at = rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds());
    // Every job is one file (shard sets and support files were expanded
    // above), so each download is exact.
    request.exact = true;
    display.count = jobs.items.len;
    for (jobs.items) |job| display.total += job.size;

    var main_gguf_shards: usize = 0;
    for (jobs.items) |job| {
        if ((job.role == null or job.role == .main) and inference.gguf.parseShardName(job.name) != null) main_gguf_shards += 1;
    }
    const stage_shards = main_gguf_shards > 1;
    const StagedShard = struct {
        job: Job,
        staged_path: ?[]const u8,
        final_path: []const u8,
        size: u64,
        digest: []const u8,
        transport: []const u8,
        resumed_bytes: u64,
        role: Role,
        git_blob: ?[]const u8,
    };
    var staged_shards: std.ArrayList(StagedShard) = .empty;
    var keep_staged = false;
    errdefer if (!keep_staged) for (staged_shards.items) |s| {
        if (s.staged_path) |sp| deleteIfPresent(io, sp) catch {};
    };

    for (jobs.items, 0..) |job, index| {
        const is_main_shard = stage_shards and (job.role == null or job.role == .main) and inference.gguf.parseShardName(job.name) != null;
        var final_request = request;
        final_request.destination = job.destination;
        const final_path = try client.localPath(final_request, job.name);
        defer gpa.free(final_path);

        // If a multi-shard set's shard is already verified in place (and not
        // forced), reuse it directly; otherwise stage it until all shards verify.
        var staged_dest: ?[]const u8 = null;
        if (is_main_shard) {
            const already_verified = !options.force and blk: {
                const sidecar = try sidecarPath(arena, final_path);
                const recorded = readSidecar(arena, io, .cwd(), sidecar) catch null;
                if (recorded) |r| {
                    const same = if (job.sha256) |sha| std.mem.eql(u8, r.sha256, sha) else false;
                    if (same and r.size == job.size and (exists(io, final_path) catch false)) break :blk true;
                }
                break :blk false;
            };
            if (!already_verified) {
                staged_dest = try std.mem.concat(arena, u8, &.{ final_path, ".staged" });
            }
        }

        request.filename = job.name;
        request.destination = staged_dest orelse job.destination;
        display.index = index;
        display.file = job.name;
        display.file_size = job.size;
        defer display.done += job.size;
        var result = client.download(request) catch |err| switch (err) {
            error.Canceled => {
                display.fail();
                diag.set("interrupted; the partial download was removed", .{});
                return error.Cancelled;
            },
            error.Paused => {
                keep_staged = true;
                display.fail();
                diag.set("stopped; the partial download of {s} was kept, and pulling again continues it", .{job.name});
                return error.Cancelled;
            },
            error.ResumedChecksumMismatch => {
                display.fail();
                diag.set("{s}: the partial download kept from an earlier pull did not verify and was removed; pull again to download it whole", .{job.name});
                return err;
            },
            error.DownloadInProgress => {
                display.fail();
                diag.set("{s}: another pull is downloading this file", .{job.name});
                return err;
            },
            error.ExistingFileMismatch => {
                display.fail();
                diag.set("{s}: a file nuclis never verified is at the destination and differs from the Hub's; move it away or pass --force", .{job.name});
                return err;
            },
            else => {
                display.fail();
                return hubFailure(err, options.repo, diag);
            },
        };
        defer result.deinit();
        const files = switch (result.outcome) {
            .downloaded => |files| files,
            .selection_required => return error.SelectionRequired,
        };
        for (files) |file| {
            const digest = try arena.dupe(u8, &std.fmt.bytesToHex(file.sha256, .lower));
            const target_path = if (staged_dest != null) try arena.dupe(u8, final_path) else try arena.dupe(u8, file.path);
            const sidecar = try sidecarPath(arena, target_path);
            // The Hub at the pinned commit must agree with the catalogue;
            // otherwise the table is wrong, and the file stays without a
            // sidecar so it is never taken for verified (a replaced file's
            // old sidecar goes too).
            if (job.pinned and !std.mem.eql(u8, digest, job.sha256.?)) {
                if (staged_dest) |sp| deleteIfPresent(io, sp) catch {};
                if (options.force and staged_dest == null) try deleteIfPresent(io, sidecar);
                diag.set("{s}: the Hub's digest at commit {s} is {s}…, the index pins {s}…; the index entry needs updating", .{ target_path, revision[0..12], digest[0..12], job.sha256.?[0..12] });
                return error.CatalogMismatch;
            }
            const header = if (hf.format(target_path) == .gguf) try roleFromHeader(gpa, io, file.path) else null;
            const role = resolveRole(header, job.role) catch |err| {
                if (staged_dest) |sp| deleteIfPresent(io, sp) catch {};
                if (options.force and staged_dest == null) try deleteIfPresent(io, sidecar);
                diag.set("{s}: the header says its role is {s}; --role {s} contradicts it (no sidecar written)", .{ target_path, @tagName(header.?), @tagName(job.role.?) });
                return err;
            };
            if (is_main_shard) {
                try staged_shards.append(arena, .{
                    .job = job,
                    .staged_path = staged_dest,
                    .final_path = target_path,
                    .size = file.size,
                    .digest = digest,
                    .transport = @tagName(file.transport),
                    .resumed_bytes = file.resumed_bytes,
                    .role = role,
                    .git_blob = try hexOrNull(arena, file.remote.git_oid),
                });
                continue;
            }
            // The Hub name of a published file (a shard set returns
            // several): the path below the repository directory, without
            // the separator `join` leaves in front of it.
            const repo_dir = try std.fs.path.join(arena, &.{ models, request.repo_id });
            try writeSidecar(arena, io, .cwd(), sidecar, .{
                .repo = request.repo_id,
                .file = if (job.destination == null and std.mem.startsWith(u8, target_path, repo_dir)) std.mem.trimStart(u8, target_path[repo_dir.len..], "/") else job.name,
                .revision = revision,
                .sha256 = digest,
                .size = file.size,
                .role = role,
                .artifact = if (plan) |p| p.artifact.name else null,
                .variant = job.variant,
                .downloaded_at = downloaded_at,
                .nuclis_version = version,
                .git_blob = try hexOrNull(arena, file.remote.git_oid),
            });
            try report.append(arena, .{ .path = target_path, .size = file.size, .sha256 = digest, .transport = @tagName(file.transport), .resumed_bytes = file.resumed_bytes, .role = role, .sidecar = sidecar });
            // A repository's GGUF registers as what its header says it is.
            if (role == .main and options.register != null and model_kind == null and hf.format(target_path) == .gguf and try isEmbeddingFile(gpa, io, target_path)) registration.kind = .embedding;
            switch (role) {
                .main => {
                    if (registration.file == null) registration.file = job.name;
                    if (main_path == null) main_path = target_path;
                },
                .mmproj => registration.mmproj = job.name,
                .draft => registration.draft = job.name,
                .imatrix, .support, .codec => {},
            }
        }
    }
    // Atomically publish staged multi-shard GGUF files now that every shard
    // has verified against the Hub and catalogue digests.
    if (staged_shards.items.len > 0) {
        const cwd = std.Io.Dir.cwd();
        const repo_dir = try std.fs.path.join(arena, &.{ models, request.repo_id });
        for (staged_shards.items) |*s| {
            if (s.staged_path) |sp| {
                if (options.force)
                    try cwd.rename(sp, cwd, s.final_path, io)
                else
                    try cwd.renamePreserve(sp, cwd, s.final_path, io);
                s.staged_path = null;
            }
        }
        for (staged_shards.items) |s| {
            const sidecar = try sidecarPath(arena, s.final_path);
            try writeSidecar(arena, io, cwd, sidecar, .{
                .repo = request.repo_id,
                .file = if (s.job.destination == null and std.mem.startsWith(u8, s.final_path, repo_dir)) std.mem.trimStart(u8, s.final_path[repo_dir.len..], "/") else s.job.name,
                .revision = revision,
                .sha256 = s.digest,
                .size = s.size,
                .role = s.role,
                .artifact = if (plan) |p| p.artifact.name else null,
                .variant = s.job.variant,
                .downloaded_at = downloaded_at,
                .nuclis_version = version,
                .git_blob = s.git_blob,
            });
            try report.append(arena, .{ .path = s.final_path, .size = s.size, .sha256 = s.digest, .transport = s.transport, .resumed_bytes = s.resumed_bytes, .role = s.role, .sidecar = sidecar });
            if (s.role == .main) {
                if (registration.file == null) registration.file = s.job.name;
                if (main_path == null) {
                    main_path = s.final_path;
                    if (options.register != null and model_kind == null and try isEmbeddingFile(gpa, io, s.final_path)) registration.kind = .embedding;
                }
            }
        }
    }
    display.finish(pull_started);
    if (options.register != null and registration.kind == null) if (main_path) |p| {
        if (hf.format(p) == .safetensors) {
            registration.kind = try speechCheckpoint(gpa, io, p, diag);
        } else if (hf.format(p) == .gguf) {
            if (inference.gguf.open(arena, io, p, .{}) catch null) |doc_val| {
                var doc = doc_val;
                defer doc.deinit();
                registration.kind = try audioFile(gpa, &doc, p, diag);
            }
        }
    };
    // 5. The registry entry, only once every file above is verified, so a
    //    failed pull registers nothing.
    var registered: ?@FieldType(PullReport, "registered") = null;
    if (options.register) |name| {
        const config_path = options.config_path orelse return error.MissingHome;
        const current = try config.readText(gpa, io, .cwd(), config_path, diag);
        defer if (current) |c| gpa.free(c);
        const text = try config.register(gpa, current, config_path, name, registration, diag);
        defer gpa.free(text);
        try config.write(io, .cwd(), config_path, text);
        const key = switch (registration.kind orelse .generation) {
            .generation => "engine.model",
            .decision => "decide.model",
            .embedding => "embed.model",
            .speech => "speech.model",
            .transcription => "transcribe.model",
        };
        registered = .{ .name = name, .config = config_path, .key = key };
    }
    // On one terminal the live lines already showed each file.
    const shown = display.live() and ui.width != null;
    try renderPull(arena, out, .{ .name = pinned_name orelse options.name, .repo = request.repo_id, .requested_revision = options.revision orelse if (plan) |p| p.revision else "main", .revision = revision, .files = report.items, .registered = registered orelse null }, json, ui, models, shown);
}

/// Whether the files pulled hold `name` in the weights' own directory.
fn besideWeights(weights: []const u8, jobs: []const Job, name: []const u8) bool {
    const dir = std.fs.path.dirnamePosix(weights) orelse "";
    for (jobs) |job| {
        const job_dir = std.fs.path.dirnamePosix(job.name) orelse "";
        if (std.mem.eql(u8, job_dir, dir) and std.mem.eql(u8, std.fs.path.basenamePosix(job.name), name)) return true;
    }
    return false;
}

/// The kind of a pulled GGUF when it is an audio model's, else null. One of
/// a transcription architecture that nuclis does not run is `NotRunnable`,
/// with the file kept and nothing registered.
fn audioFile(gpa: Allocator, doc: *const inference.gguf.Document, path: []const u8, diag: *config.Diagnostic) !?catalog.ModelKind {
    const arch = doc.string("general.architecture") orelse "";
    if (audio_catalog.ofArchitecture(arch) == null) return null;
    _ = audio_catalog.ofDocument(gpa, doc, path, diag) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.NotATranscriptionModel, error.UnsupportedModelFile => return error.NotRunnable,
    };
    return .transcription;
}

/// `.speech` when the configuration beside the pulled `weights` is one
/// `nuclis speak` opens (the same parse it runs); otherwise `NotRunnable`,
/// with the files kept and nothing registered.
fn speechCheckpoint(gpa: Allocator, io: std.Io, weights: []const u8, diag: *config.Diagnostic) !catalog.ModelKind {
    const max_config_bytes = 1024 * 1024;
    const dir = std.fs.path.dirname(weights) orelse ".";
    const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(config_path);
    const generation_path = try std.fs.path.join(gpa, &.{ dir, "generation_config.json" });
    defer gpa.free(generation_path);
    const config_json = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(max_config_bytes));
    defer gpa.free(config_json);
    const generation_json = std.Io.Dir.cwd().readFileAlloc(io, generation_path, gpa, .limited(max_config_bytes)) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (generation_json) |g| gpa.free(g);
    var parsed = inference.models.qwen3_tts.parseConfig(gpa, config_json, generation_json) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            diag.set("{s}: {s}; only Laya decision and Qwen3-TTS checkpoints register (the files stay, nothing was registered)", .{ config_path, @errorName(err) });
            return error.NotRunnable;
        },
    };
    parsed.deinit();
    return .speech;
}

/// `◆ <name> · <repo> @ <commit>`: the commit's first 12 digits (the
/// sidecars and `--json` keep all 40), after the requested revision when
/// one was asked for; the name is omitted when absent.
fn renderHeader(arena: Allocator, out: *std.Io.Writer, ui: kit.Ui, name: ?[]const u8, repo: []const u8, requested: ?[]const u8, revision: []const u8) !void {
    const commit = revision[0..@min(12, revision.len)];
    const context = if (requested) |r|
        if (std.mem.startsWith(u8, revision, r)) try std.fmt.allocPrint(arena, "{s} @ {s}", .{ repo, commit }) else try std.fmt.allocPrint(arena, "{s} @ {s} ({s})", .{ repo, r, commit })
    else
        try std.fmt.allocPrint(arena, "{s} @ {s}", .{ repo, commit });
    try kit.blocks.header(out, ui, if (name) |n| try kit.text.clean(arena, n) else null, try kit.text.clean(arena, context));
}

fn choices(arena: Allocator, files: []const hf.RemoteFile) ![]const SelectionReport.Choice {
    const out = try arena.alloc(SelectionReport.Choice, files.len);
    for (files, out) |f, *c| c.* = .{ .name = f.name, .size = f.size };
    return out;
}

fn renderSelection(arena: Allocator, out: *std.Io.Writer, report: SelectionReport, json: bool, ui: kit.Ui) !void {
    if (json) {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    try renderHeader(arena, out, ui, null, report.repo, null, report.revision);
    if (try cardText(arena, report.card)) |card| {
        try kit.blocks.detail(out, ui, &.{.{ .fields = &.{.{ .key = "Hub", .value = card }} }});
        try out.writeByte('\n');
    }
    const columns = [_]kit.table.Column{ .{ .title = "FILE" }, .{ .title = "SIZE", .alignment = .right } };
    const rows = try arena.alloc([]const kit.table.Cell, report.selection_required.len);
    for (report.selection_required, rows) |c, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try kit.text.clean(arena, c.name), .role = .id },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(c.size)}) },
    });
    try kit.table.render(out, ui, arena, 0, &columns, rows);
    try out.writeByte('\n');
}

/// The pulled files as a table (unless the live lines on the same terminal
/// already showed them), then the registry entry `--register` wrote.
/// Paths are shown below the repository's directory in `models`.
fn renderPull(arena: Allocator, out: *std.Io.Writer, report: PullReport, json: bool, ui: kit.Ui, models: []const u8, shown: bool) !void {
    if (json) {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    if (!shown and report.files.len > 0) {
        const columns = [_]kit.table.Column{
            .{ .title = "FILE" },
            .{ .title = "ROLE", .drop = 2 },
            .{ .title = "SIZE", .alignment = .right },
            .{ .title = "SHA256", .drop = 1 },
            .{ .title = "STATUS" },
        };
        const repo_dir = try std.fs.path.join(arena, &.{ models, report.repo });
        const rows = try arena.alloc([]const kit.table.Cell, report.files.len);
        for (report.files, rows) |f, *row| {
            const path = if (std.mem.startsWith(u8, f.path, repo_dir) and f.path.len > repo_dir.len)
                f.path[repo_dir.len + 1 ..]
            else if (std.mem.startsWith(u8, f.path, models) and f.path.len > models.len) f.path[models.len + 1 ..] else f.path;
            const word = if (std.mem.eql(u8, f.transport, "verified_local")) "verified" else if (f.resumed_bytes > 0) "resumed" else "downloaded";
            row.* = try arena.dupe(kit.table.Cell, &.{
                .{ .text = try kit.text.clean(arena, path), .role = .id },
                .{ .text = @tagName(f.role), .role = .muted },
                .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(f.size)}) },
                .{ .text = short(f.sha256), .role = .muted },
                .{ .text = try kit.blocks.statusText(arena, ui, .ok, word), .role = .ok },
            });
        }
        try kit.table.render(out, ui, arena, 0, &columns, rows);
    }
    if (report.registered) |r| {
        try out.writeByte('\n');
        try kit.blocks.result(out, ui, .ok, try std.fmt.allocPrint(arena, "registered {s}", .{r.name}), try std.fmt.allocPrint(arena, "in {s}", .{try kit.text.clean(arena, r.config)}));
        try kit.blocks.hint(out, ui, "", try std.fmt.allocPrint(arena, "nuclis config set {s} {s}", .{ r.key, r.name }), " makes it the default");
    }
}

fn deleteIfPresent(io: std.Io, path: []const u8) !void {
    std.Io.Dir.cwd().deleteFile(io, path) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

/// `hubFailure`, plus the two refusals of `--file` itself, which name the
/// file: a path outside the repository, and a file that is not a weight,
/// where the repository is listed to name the weights it comes with.
fn listFailure(err: anyerror, arena: Allocator, client: hf.Client, request: hf.Request, repo: []const u8, diag: *config.Diagnostic) anyerror {
    const name = request.filename orelse return hubFailure(err, repo, diag);
    switch (err) {
        error.InvalidFilename => diag.set("{s}: --file takes a path inside the repository (no empty, '.' or '..' parts, '\\', ':', or control characters)", .{name}),
        error.NotAWeightFile => {
            var listing = request;
            listing.filename = null;
            var remote = client.list(listing) catch |list_err| return hubFailure(list_err, repo, diag);
            defer remote.deinit();
            for (remote.support) |f| if (std.mem.eql(u8, f.name, name)) {
                const owned = try hf.owners(arena, &remote, name);
                if (owned.len == 0) {
                    diag.set("{s} is not part of any safetensors artifact in {s}; support files come only with their weights", .{ name, repo });
                } else diag.set("{s} is a support file of {s}: it comes with the weights (pass --file {s})", .{ name, try std.mem.join(arena, ", ", owned), owned[0] });
                return err;
            };
            diag.set("{s}: not a weight file (.gguf, .safetensors) nor a support file nuclis pulls from {s}", .{ name, repo });
        },
        else => return hubFailure(err, repo, diag),
    }
    return err;
}

/// Names the fix for the Hub's refusals (the package's typed errors); other
/// errors pass through unchanged.
fn hubFailure(err: anyerror, repo: []const u8, diag: *config.Diagnostic) anyerror {
    switch (err) {
        error.TokenRequired => diag.set("{s} needs authentication: set HF_TOKEN to a Hugging Face user access token", .{repo}),
        error.TokenRejected => diag.set("HF_TOKEN was refused by the Hub: check the token value and that it has not expired or been revoked", .{}),
        error.AccessDenied => diag.set("access to {s} denied: if it is gated, accept its terms on huggingface.co with the account HF_TOKEN belongs to", .{repo}),
        error.NotFound => diag.set("{s}: no such repository, revision, or file on the Hub", .{repo}),
        error.FileNotFound => diag.set("{s}: no model file of that name in the repository (names match in full, subdirectories included)", .{repo}),
        else => {},
    }
    return err;
}

/// Renders the package's progress on stderr as live steps, one per file
/// (docs/app/command-output.md, Progress). On a terminal the running file
/// is one line redrawn in place at most every 100 ms (spinner, name, and
/// the latest detail, cut to the width) that becomes its final line when
/// the file ends: `✓ <file>  16.46 GB in 3m 12s · 85.3 MB/s`. Off a
/// terminal, one timestamped line when a download starts and one when the
/// file ends. With `--json`, one JSON object per line instead (`Progress`;
/// docs/guide/getting-started.md § Model download). Write failures are
/// ignored: progress is advisory. The interrupt flag is polled here
/// because this is the one callback the package makes between chunks.
const Display = struct {
    io: std.Io,
    /// stderr's settings: a width means a terminal, where lines redraw.
    ui: kit.Ui = .plain,
    json: bool = false,
    /// Local time's offset from UTC, for the plain lines' clock.
    offset_s: i64 = 0,
    frame: usize = 0,
    last_line: ?std.Io.Timestamp = null,
    last_phase: ?@FieldType(hf.ProgressEvent, "phase") = null,
    /// When this file's package call started, and its download did.
    started: std.Io.Timestamp,
    download_started: ?std.Io.Timestamp = null,
    download_base: u64 = 0,
    /// A running line is drawn and not ended.
    open_line: bool = false,
    /// This file's final line is out (a verified reuse ends before `.complete`).
    ended: bool = false,
    /// The pull's files, set by `pullOne` before each package call: this
    /// one's Hub name, index, and size, and the bytes of the files before it.
    file: []const u8 = "",
    index: usize = 0,
    count: usize = 0,
    file_size: u64 = 0,
    done: u64 = 0,
    total: u64 = 0,

    fn update(context: ?*anyopaque, event: hf.ProgressEvent) hf.Progress.Error!void {
        const d: *Display = @ptrCast(@alignCast(context.?));
        if (interrupt.requested()) {
            d.render(.{ .phase = .selection_required }) catch {};
            // SIGTERM (an app quitting) keeps the partial; Ctrl-C removes it.
            return if (interrupt.terminated()) error.Paused else error.Canceled;
        }
        d.render(event) catch {};
    }

    /// One `--json` progress line.
    pub const Progress = struct {
        event: []const u8,
        file: []const u8,
        index: usize,
        count: usize,
        /// This file's bytes verified or downloaded, and its size.
        done: u64,
        size: u64,
        /// Every file's of the pull, this one's included.
        pull_done: u64,
        pull_size: u64,
    };

    /// The line for `event` as `--json` prints it; null when none is due (a
    /// download line at most every 250 ms, and at the file's end).
    fn progress(d: *Display, event: hf.ProgressEvent, now: std.Io.Timestamp) ?Progress {
        const phase_changed = d.last_phase == null or d.last_phase.? != event.phase;
        const name: []const u8 = switch (event.phase) {
            .resolving => "resolving",
            .selection_required => "interrupted",
            .verifying => if (event.reused) "reused" else if (event.file_completed == 0) "checking" else "verifying",
            .downloading => if (phase_changed and event.resumed_bytes > 0) "resuming" else "downloading",
            .complete => "complete",
        };
        const done: u64 = switch (event.phase) {
            .resolving, .selection_required => 0,
            .verifying => if (event.reused or event.file_completed > 0) d.file_size else 0,
            .downloading => event.file_completed,
            .complete => d.file_size,
        };
        if (event.phase == .downloading and !phase_changed and event.file_completed < event.file_total) {
            if (d.last_line) |last| if (last.durationTo(now).toMilliseconds() < 250) return null;
        }
        if (event.phase == .downloading) d.last_line = now;
        return .{ .event = name, .file = d.file, .index = d.index, .count = d.count, .done = done, .size = d.file_size, .pull_done = d.done + done, .pull_size = d.total };
    }

    fn live(d: *const Display) bool {
        return d.ui.width != null;
    }

    fn render(d: *Display, event: hf.ProgressEvent) !void {
        var buffer: [1024]u8 = undefined;
        // Streaming, not positional: a positional writer restarts at offset
        // zero on every call and overwrites a redirected log.
        var stderr = std.Io.File.stderr().writerStreaming(d.io, &buffer);
        const w = &stderr.interface;
        defer w.flush() catch {};
        const now: std.Io.Timestamp = .now(d.io, .awake);
        if (d.json) {
            const line = d.progress(event, now);
            d.last_phase = event.phase;
            if (line) |l| {
                try std.json.Stringify.value(l, .{}, w);
                try w.writeByte('\n');
            }
            return;
        }
        const phase_changed = d.last_phase == null or d.last_phase.? != event.phase;
        d.last_phase = event.phase;
        var detail_buffer: [160]u8 = undefined;
        var detail: std.Io.Writer = .fixed(&detail_buffer);
        if (event.file_count > 1) detail.print("part {d} of {d}  ", .{ event.file_index + 1, event.file_count }) catch {};
        switch (event.phase) {
            // Each package call starts here: the file's clock starts too.
            .resolving => {
                d.started = now;
                d.ended = false;
                d.download_started = null;
                d.last_line = null;
                try d.running(w, "resolving");
            },
            // Reused by `update` as the cancel notice: the phase never comes
            // from the package after selection succeeded.
            .selection_required => try d.end(w, .failed, "interrupted"),
            .verifying => if (event.reused) {
                detail.print("{f} · already here, verified", .{kit.values.size(d.file_size)}) catch {};
                try d.end(w, .ok, detail.buffered());
            } else if (event.file_completed == 0) {
                try d.running(w, "checking for a kept file");
            } else {
                detail.writeAll("verifying the digest") catch {};
                if (d.live()) try d.running(w, detail.buffered()) else try d.plain(w, d.ui.glyphs.dot, detail.buffered());
            },
            .downloading => {
                if (phase_changed or event.file_completed == 0) {
                    d.download_started = now;
                    d.download_base = event.file_completed;
                    if (!d.live()) {
                        if (event.resumed_bytes > 0)
                            detail.print("resuming at {f} of {f}", .{ kit.values.size(event.resumed_bytes), kit.values.size(event.file_total) }) catch {}
                        else
                            detail.print("downloading {f}", .{kit.values.size(event.file_total)}) catch {};
                        return d.plain(w, d.ui.glyphs.step, detail.buffered());
                    }
                }
                if (!d.live()) return;
                if (d.last_line) |last| if (event.file_completed < event.file_total and last.durationTo(now).toMilliseconds() < 100) return;
                d.last_line = now;
                const seconds = secondsBetween(d.download_started.?, now);
                const moved = event.file_completed - d.download_base;
                const rate = if (seconds > 0) @as(f64, @floatFromInt(moved)) / seconds else 0;
                const percent = if (event.file_total == 0) 0 else 100 * event.file_completed / event.file_total;
                detail.print("{d}%  {f} / {f}", .{ percent, kit.values.size(event.file_completed), kit.values.size(event.file_total) }) catch {};
                if (rate > 0) detail.print("  {d:.1} MB/s  {f} left", .{ rate / 1e6, kit.values.duration(@as(f64, @floatFromInt(event.file_total - event.file_completed)) / rate) }) catch {};
                try d.running(w, detail.buffered());
            },
            .complete => {
                const seconds = secondsBetween(d.started, now);
                detail.print("{f} in {f}", .{ kit.values.size(event.completed_bytes), kit.values.duration(seconds) }) catch {};
                if (d.download_started != null and seconds > 0)
                    detail.print(" · {d:.1} MB/s", .{@as(f64, @floatFromInt(event.completed_bytes)) / seconds / 1e6}) catch {};
                try d.end(w, .ok, detail.buffered());
            },
        }
    }

    /// Ends this file's step as failed when nothing else ended it, so an
    /// error printed next starts on a line of its own.
    fn fail(d: *Display) void {
        if (d.json or d.ended or d.last_phase == null) return;
        var buffer: [256]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(d.io, &buffer);
        d.end(&stderr.interface, .failed, "failed") catch {};
        stderr.interface.flush() catch {};
    }

    /// The running line, redrawn in place: spinner, file, detail, never
    /// wider than the terminal. Off a terminal, nothing.
    fn running(d: *Display, w: *std.Io.Writer, detail: []const u8) !void {
        const cols = d.ui.width orelse return;
        const g = d.ui.glyphs;
        const glyph = g.spinner[d.frame % g.spinner.len];
        d.frame +%= 1;
        try w.print("\r\x1b[K{s}{s}{s} ", .{ d.ui.on(.id), glyph, d.ui.off(.id) });
        // The last column stays empty: writing it would wrap the line.
        var room = cols -| (kit.text.width(glyph) + 2);
        const name_cells = @min(kit.text.width(d.file), room);
        try kit.text.writeFit(w, d.file, name_cells, .left, g.ellipsis, false);
        room -= name_cells;
        if (detail.len > 0 and room > 6) {
            try w.print("  {s}", .{d.ui.on(.muted)});
            try kit.text.writeFit(w, detail, room - 2, .left, g.ellipsis, false);
            try w.writeAll(d.ui.off(.muted));
        }
        d.open_line = true;
    }

    /// This file's final line, once.
    fn end(d: *Display, w: *std.Io.Writer, s: kit.style.Status, detail: []const u8) !void {
        if (d.ended) return;
        d.ended = true;
        if (!d.live()) return d.plain(w, s.glyph(d.ui.glyphs), detail);
        if (d.open_line) try w.writeAll("\r\x1b[K");
        d.open_line = false;
        try kit.blocks.result(w, d.ui, s, d.file, detail);
    }

    /// `14:32:01 ▸ <file>  <detail>`: a plain progress line.
    fn plain(d: *Display, w: *std.Io.Writer, glyph: []const u8, detail: []const u8) !void {
        const epoch = std.Io.Timestamp.now(d.io, .real).toSeconds();
        try w.print("{f} {s} {s}", .{ kit.values.clock(epoch, d.offset_s), glyph, d.file });
        if (detail.len > 0) try w.print("  {s}", .{detail});
        try w.writeByte('\n');
    }

    /// After a pull of several files: their count, size, and time.
    fn finish(d: *Display, started: std.Io.Timestamp) void {
        if (d.json or d.count < 2) return;
        var buffer: [256]u8 = undefined;
        var stderr = std.Io.File.stderr().writerStreaming(d.io, &buffer);
        const w = &stderr.interface;
        const seconds = secondsBetween(started, .now(d.io, .awake));
        w.print("{s}{f}, {f} in {f}{s}\n", .{ d.ui.on(.muted), kit.values.count(d.count, "file"), kit.values.size(d.total), kit.values.duration(seconds), d.ui.off(.muted) }) catch {};
        w.flush() catch {};
    }

    fn secondsBetween(a: std.Io.Timestamp, b: std.Io.Timestamp) f64 {
        return @as(f64, @floatFromInt(@max(a.durationTo(b).nanoseconds, 0))) / std.time.ns_per_s;
    }
};

// ---- ls --------------------------------------------------------------------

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

    pub fn render(self: Listing, arena: Allocator, out: *std.Io.Writer, options: LsOptions, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
        if (options.available) return self.renderIndex(arena, out, options, ui);
        const g = ui.glyphs;
        try kit.blocks.header(out, ui, null, try std.fmt.allocPrint(arena, "{s} {s} {f} {s} {f}", .{ self.models_dir, g.dot, kit.values.count(self.installed.len, "model"), g.dot, kit.values.size(self.total_bytes) }));
        if (self.installed.len == 0) {
            try kit.blocks.result(out, ui, .not_checked, "nothing installed", "");
            try kit.blocks.hint(out, ui, "the catalogue: ", "nuclis model ls --available", "");
            return;
        }
        if (options.long) {
            for (self.installed, 0..) |i, n| {
                if (n > 0) try out.writeByte('\n');
                try renderInstalledLong(arena, out, i, ui);
            }
        } else {
            const columns = [_]kit.table.Column{
                .{ .title = "NAME", .truncate = false },
                .{ .title = "KIND", .drop = 3 },
                .{ .title = "QUANT", .drop = 4 },
                .{ .title = "SIZE", .alignment = .right, .truncate = false },
                .{ .title = "COMPANIONS", .drop = 2 },
                .{ .title = "STATUS", .truncate = false },
                .{ .title = "NOTE", .drop = 1 },
            };
            const rows = try arena.alloc([]const kit.table.Cell, self.installed.len);
            for (self.installed, rows) |i, *row| {
                const st = installedStatus(i);
                row.* = try arena.dupe(kit.table.Cell, &.{
                    .{ .text = try kit.text.clean(arena, i.name), .role = .id },
                    .{ .text = if (i.kind) |k| catalog.groupName(k) else "other" },
                    .{ .text = try kit.text.clean(arena, i.quantization), .role = .muted },
                    .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(i.size)}) },
                    .{ .text = try companionList(arena, i.files), .role = .muted },
                    .{ .text = try kit.blocks.statusText(arena, ui, st.status, st.word), .role = st.status.role() },
                    .{ .text = try installedNote(arena, i), .role = if (i.configured) .emphasis else .muted },
                });
            }
            try kit.table.render(out, ui, arena, 0, &columns, rows);
        }
        var notes = false;
        for (self.installed) |i| for (i.warnings) |w| {
            if (!notes) try out.writeByte('\n');
            notes = true;
            try kit.blocks.result(out, ui, .warning, try kit.text.clean(arena, i.name), try kit.text.clean(arena, w));
        };
        if (self.missing.len > 0) {
            try out.print("\n{s}Registry entries without a file{s}\n", .{ ui.on(.title), ui.off(.title) });
            const rows = try arena.alloc([]const kit.table.Cell, self.missing.len);
            for (self.missing, rows) |m, *row| row.* = try arena.dupe(kit.table.Cell, &.{ .{ .text = try kit.text.clean(arena, m.name), .role = .id }, .{ .text = try kit.text.clean(arena, m.path), .role = .muted } });
            try kit.table.render(out, ui, arena, 2, &.{ .{ .title = "NAME", .truncate = false }, .{ .title = "PATH" } }, rows);
            try kit.blocks.hint(out, ui, "", "nuclis config sync --prune", " removes them");
        }
        if (self.without_sidecar.len > 0 or self.available > 0 or self.outside_layout > 0) try out.writeByte('\n');
        if (self.without_sidecar.len > 0) {
            try kit.blocks.result(out, ui, .warning, try std.fmt.allocPrint(arena, "{f} without a sidecar", .{kit.values.count(self.without_sidecar.len, "file")}), "");
            try kit.blocks.hint(out, ui, "", "nuclis model adopt <path>", " verifies one and writes it");
        }
        if (self.outside_layout > 0) try kit.blocks.result(out, ui, .warning, try std.fmt.allocPrint(arena, "{f} outside the <owner>/<repo>/ layout, not listed", .{kit.values.count(self.outside_layout, "model file")}), "");
        if (self.available > 0) try kit.blocks.hint(out, ui, try std.fmt.allocPrint(arena, "{d} more in the catalogue: ", .{self.available}), "nuclis model ls --available", "");
    }

    fn renderIndex(self: Listing, arena: Allocator, out: *std.Io.Writer, options: LsOptions, ui: kit.Ui) !void {
        try kit.blocks.header(out, ui, null, try std.fmt.allocPrint(arena, "the catalogue {s} {f}, pinned and verified by name", .{ ui.glyphs.dot, kit.values.countIrregular(self.index.len, "entry", "entries") }));
        if (options.long) {
            for (self.index, 0..) |a, n| {
                if (n > 0) try out.writeByte('\n');
                try renderAvailableLong(arena, out, a, ui);
            }
        } else {
            // SUPPORT only when a row is not verified.
            var support_shown = false;
            for (self.index) |a| support_shown = support_shown or a.support != .verified;
            const columns = [_]kit.table.Column{
                .{ .title = "NAME", .truncate = false },
                .{ .title = "KIND", .drop = 3 },
                .{ .title = "ROLE", .drop = 2 },
                .{ .title = "QUANT", .drop = 4 },
                .{ .title = "SIZE", .alignment = .right, .truncate = false },
                .{ .title = "STATUS", .truncate = false },
                .{ .title = "SUPPORT", .drop = 1 },
            };
            const rows = try arena.alloc([]const kit.table.Cell, self.index.len);
            for (self.index, rows) |a, *row| {
                const st: kit.style.Status = if (a.installed) .ok else .not_checked;
                row.* = try arena.dupe(kit.table.Cell, &.{
                    .{ .text = a.name, .role = .id },
                    .{ .text = catalog.groupName(a.kind) },
                    .{ .text = @tagName(a.role), .role = if (a.role == .default) .emphasis else .muted },
                    .{ .text = a.quantization, .role = .muted },
                    .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(a.size)}) },
                    .{ .text = try kit.blocks.statusText(arena, ui, st, if (a.installed) "installed" else "not pulled"), .role = st.role() },
                    .{ .text = if (a.support == .verified) "" else @tagName(a.support), .role = .muted },
                });
            }
            try kit.table.render(out, ui, arena, 0, columns[0..if (support_shown) columns.len else columns.len - 1], rows);
        }
        if (!options.all) {
            var archived: usize = 0;
            for (&catalog.artifacts) |a| archived += @intFromBool(a.support == .archived);
            if (archived > 0) {
                try out.writeByte('\n');
                try kit.blocks.hint(out, ui, try std.fmt.allocPrint(arena, "{f} hidden: ", .{kit.values.countIrregular(archived, "archived entry", "archived entries")}), "nuclis model ls --available --all", "");
            }
        }
        try kit.blocks.hint(out, ui, "", "nuclis model pull <name> --all", " fetches one with its companions");
    }
};

/// How an installed model reads in the STATUS column: the worst of its
/// files' states, or whether anything runs it.
fn installedStatus(i: Installed) struct { status: kit.style.Status, word: []const u8 } {
    var unverified = false;
    for (i.files) |f| switch (f.status) {
        .mismatch => return .{ .status = .failed, .word = "mismatch" },
        .unverified => unverified = true,
        .present, .absent => {},
    };
    if (i.artifact == null and !i.runnable) return .{ .status = .warning, .word = "not runnable" };
    if (unverified) return .{ .status = .warning, .word = "unverified" };
    return .{ .status = .ok, .word = "verified" };
}

/// The NOTE column: `engine.model` when it names the row, its registry name,
/// its support when not verified, outside the index.
fn installedNote(arena: Allocator, i: Installed) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (i.configured) try parts.append(arena, "engine.model");
    if (i.registered) |r| if (!std.mem.eql(u8, r.name, i.name)) try parts.append(arena, try std.fmt.allocPrint(arena, "registered as {s}", .{try kit.text.clean(arena, r.name)}));
    if (i.support) |s| if (s != .verified) try parts.append(arena, @tagName(s));
    if (i.artifact == null) try parts.append(arena, "not in the catalogue");
    return std.mem.join(arena, ", ", parts.items);
}

/// `mmproj, draft dspark, codec`: the companions beside the main file.
fn companionList(arena: Allocator, files: []const InstalledFile) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    const order = [_]Role{ .mmproj, .draft, .codec, .imatrix };
    for (order) |role| {
        var variants: std.ArrayList([]const u8) = .empty;
        var any = false;
        for (files) |f| if (f.role == role) {
            any = true;
            if (f.variant) |v| try variants.append(arena, v);
        };
        if (!any) continue;
        try parts.append(arena, if (variants.items.len == 0) @tagName(role) else try std.fmt.allocPrint(arena, "{s} {s}", .{ @tagName(role), try std.mem.join(arena, " ", variants.items) }));
    }
    return std.mem.join(arena, ", ", parts.items);
}

/// A role and its variant as one label: `draft dspark`.
fn roleLabel(arena: Allocator, role: Role, variant: ?[]const u8) ![]const u8 {
    return if (variant) |v| std.fmt.allocPrint(arena, "{s} {s}", .{ @tagName(role), v }) else @tagName(role);
}

fn short(hex: ?[]const u8) []const u8 {
    const h = hex orelse return "--";
    return h[0..@min(12, h.len)];
}

/// `model ls -l`: one model's line, its files as a table, and its defaults.
fn renderInstalledLong(arena: Allocator, out: *std.Io.Writer, i: Installed, ui: kit.Ui) !void {
    const st = installedStatus(i);
    try out.print("{s}{s}{s}", .{ ui.on(.title), try kit.text.clean(arena, i.name), ui.off(.title) });
    try out.print(" {s}{s} {s} {s} {s} {f}{s}  ", .{ ui.on(.muted), if (i.kind) |k| catalog.groupName(k) else "other", ui.glyphs.dot, try kit.text.clean(arena, i.quantization), ui.glyphs.dot, kit.values.size(i.size), ui.off(.muted) });
    try kit.blocks.status(out, ui, st.status, st.word);
    const note = try installedNote(arena, i);
    if (note.len > 0) try out.print("  {s}{s}{s}", .{ ui.on(if (i.configured) .emphasis else .muted), note, ui.off(if (i.configured) .emphasis else .muted) });
    try out.writeByte('\n');
    if (i.artifact) |name| if (catalog.find(name)) |a| try renderSummary(out, a.summary, a.base, ui);
    const rows = try arena.alloc([]const kit.table.Cell, i.files.len);
    for (i.files, rows) |f, *row| {
        const fs: kit.style.Status = switch (f.status) {
            .present => .ok,
            .mismatch => .failed,
            .unverified => .warning,
            .absent => .not_checked,
        };
        row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try roleLabel(arena, f.role, f.variant) },
            .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(f.size)}) },
            .{ .text = short(f.revision), .role = .muted },
            .{ .text = short(f.sha256), .role = .muted },
            .{ .text = try kit.blocks.statusText(arena, ui, fs, if (f.status == .present) "verified" else @tagName(f.status)), .role = fs.role() },
            .{ .text = try kit.text.clean(arena, f.path), .role = .muted },
        });
    }
    try kit.table.render(out, ui, arena, 2, &.{
        .{ .title = "ROLE", .truncate = false },
        .{ .title = "SIZE", .alignment = .right, .truncate = false },
        .{ .title = "COMMIT", .drop = 2 },
        .{ .title = "SHA256", .drop = 3 },
        .{ .title = "STATUS", .truncate = false },
        .{ .title = "PATH", .drop = 1 },
    }, rows);
    if (i.defaults) |d| try renderDefaults(arena, out, d, ui);
}

/// `-l`'s line under a catalogue model's: what it is for, and the
/// repository a fine-tune derives from.
fn renderSummary(out: *std.Io.Writer, summary: []const u8, base: ?[]const u8, ui: kit.Ui) !void {
    try out.print("  {s}{s}", .{ ui.on(.muted), summary });
    if (base) |b| try out.print("; fine-tuned from {s}", .{b});
    try out.print("{s}\n", .{ui.off(.muted)});
}

/// `model ls --available -l`: one catalogue entry and the files it pins.
fn renderAvailableLong(arena: Allocator, out: *std.Io.Writer, a: Available, ui: kit.Ui) !void {
    try out.print("{s}{s}{s} {s}{s} {s} {s} {s} {f} {s} {s}@{s}{s}  ", .{ ui.on(.title), a.name, ui.off(.title), ui.on(.muted), catalog.groupName(a.kind), ui.glyphs.dot, a.quantization, ui.glyphs.dot, kit.values.size(a.size), ui.glyphs.dot, a.repo, a.revision[0..12], ui.off(.muted) });
    try kit.blocks.status(out, ui, if (a.installed) .ok else .not_checked, if (a.installed) "installed" else "not pulled");
    try out.print("  {s}{s}{s}", .{ ui.on(if (a.role == .default) .emphasis else .muted), @tagName(a.role), ui.off(if (a.role == .default) .emphasis else .muted) });
    if (a.support != .verified) try out.print(" {s}{s} {s}{s}", .{ ui.on(.muted), ui.glyphs.dot, @tagName(a.support), ui.off(.muted) });
    try out.writeByte('\n');
    try renderSummary(out, a.summary, a.base, ui);
    if (a.reason) |r| try out.print("  {s}{s}; promoted when {s}{s}\n", .{ ui.on(.muted), r, a.promote_when.?, ui.off(.muted) });
    const rows = try arena.alloc([]const kit.table.Cell, a.files.len);
    for (a.files, rows) |f, *row| row.* = try arena.dupe(kit.table.Cell, &.{
        .{ .text = try roleLabel(arena, f.role, f.variant) },
        .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(f.size)}) },
        .{ .text = f.sha256[0..12], .role = .muted },
        .{ .text = if (f.used_for.len > 0) f.used_for else "--", .role = .muted },
        .{ .text = f.local, .role = .muted },
    });
    try kit.table.render(out, ui, arena, 2, &.{
        .{ .title = "ROLE", .truncate = false },
        .{ .title = "SIZE", .alignment = .right, .truncate = false },
        .{ .title = "SHA256", .drop = 3 },
        .{ .title = "FOR", .drop = 2 },
        .{ .title = "PATH", .drop = 1 },
    }, rows);
    if (a.defaults) |d| try renderDefaults(arena, out, d, ui);
}

/// `Runs with  speculative on (length 3), think medium, …`; the draft
/// variant is named when the artifact has several.
fn renderDefaults(arena: Allocator, out: *std.Io.Writer, d: RunDefaults, ui: kit.Ui) !void {
    var w: std.Io.Writer.Allocating = .init(arena);
    try w.writer.print("speculative {s}", .{if (d.speculative) "on" else "off"});
    if (d.draft) |v| try w.writer.print(" (draft {s}, length {d})", .{ v, d.draft_length }) else if (d.speculative) try w.writer.print(" (length {d})", .{d.draft_length});
    if (d.think) |t| try w.writer.print(", think {s}", .{@tagName(t)});
    if (d.thinking_budget) |b| try w.writer.print(", thinking budget {d}", .{b});
    if (d.profile) |p| try w.writer.print(", profile {s}", .{@tagName(p)});
    try out.print("  {s}Runs with{s}  {s}\n", .{ ui.on(.muted), ui.off(.muted), w.written() });
}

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
    if (hf.format(path) == .safetensors) {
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
    const adapter = inference.models.adapterFor(arch);
    return .{
        .kind = if (adapter != null) .generation else null,
        .architecture = if (arch.len > 0) arch else null,
        .runnable = adapter != null,
        .quantization = if (file_type) |t| fileTypeName(t) else null,
    };
}

/// The name of a GGUF `general.file_type` (the file's declared dominant
/// quantization), null for a value not listed here.
fn fileTypeName(file_type: u64) ?[]const u8 {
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
fn quantizationOf(path: []const u8) []const u8 {
    if (hf.format(path) == .safetensors) return "safetensors";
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
fn repoOf(path: []const u8) ?[]const u8 {
    const first = std.mem.indexOfScalar(u8, path, '/') orelse return null;
    const second = std.mem.indexOfScalarPos(u8, path, first + 1, '/') orelse return null;
    return path[0..second];
}

/// A model the agent can switch to (`/model`): a registry entry or an
/// index name, as `--model` would name it.
pub const Runnable = struct {
    name: []const u8,
    /// Architecture, quantization, and size for an index file or a file
    /// whose GGUF header names its architecture; the file's name otherwise.
    detail: []const u8,
};

/// The chat models whose files are present, as `listing` found them:
/// registry entries in the file's order, then index names no entry
/// shadows. Other kinds, absent files, and index files whose digest
/// disagrees with the index are left out.
pub fn runnableModels(arena: Allocator, listing: Listing, registry: config.Models) ![]const Runnable {
    var out: std.ArrayList(Runnable) = .empty;
    entries: for (registry.entries) |named| {
        if ((named.entry.kind orelse .generation) != .generation) continue;
        for (listing.missing) |m| if (std.mem.eql(u8, m.name, named.name)) continue :entries;
        const e = named.entry;
        const location = e.path orelse if (e.repo != null and e.file != null) try std.fs.path.join(arena, &.{ e.repo.?, e.file.? }) else continue;
        const detail = for (listing.installed) |row| {
            if ((row.artifact != null or row.architecture != null) and row.kind == .generation and std.mem.eql(u8, row.files[0].path, location)) break try installedDetail(arena, row);
        } else std.fs.path.basename(location);
        try out.append(arena, .{ .name = named.name, .detail = detail });
    }
    for (listing.installed) |row| {
        const name = row.artifact orelse continue;
        if (row.kind != .generation or registry.find(name) != null) continue;
        if (row.files[0].role != .main or row.files[0].status == .mismatch) continue;
        try out.append(arena, .{ .name = name, .detail = try installedDetail(arena, row) });
    }
    return out.items;
}

fn installedDetail(arena: Allocator, row: Installed) ![]const u8 {
    return arena.print("{s} · {s} · {f}", .{ row.architecture orelse "?", row.quantization, kit.values.size(row.size) });
}

fn collect(arena: Allocator, io: std.Io, dir: std.Io.Dir, prefix: []const u8, depth: u8, files: *std.ArrayList(Listed), outside: *usize) !void {
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        const is_model = hf.format(entry.name) != null;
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

pub fn ls(gpa: Allocator, io: std.Io, root: []const u8, registry: config.Models, default_model: ?[]const u8, options: LsOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    var listing = try list(arena_state.allocator(), io, root, registry, default_model);
    if (options.available) {
        var shown: std.ArrayList(Available) = .empty;
        for (listing.index) |a| if (options.all or a.support != .archived) try shown.append(arena_state.allocator(), a);
        listing.index = shown.items;
        if (json) {
            try std.json.Stringify.value(.{ .schema_version = 2, .models_dir = listing.models_dir, .artifacts = listing.index }, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
    } else listing.index = &.{};
    try listing.render(arena_state.allocator(), out, options, json, ui);
}

// ---- adopt -----------------------------------------------------------------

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

// ---- rm --------------------------------------------------------------------

/// A file `rm` deleted (a model file or a sidecar) and the bytes it held.
pub const Removed = struct { path: []const u8, bytes: u64 };
/// A file `rm` left in place because another present entry uses it.
pub const Kept = struct { path: []const u8, used_by: []const u8 };

pub const RmReport = struct {
    schema_version: u32 = 1,
    name: []const u8,
    models_dir: []const u8,
    removed: []const Removed,
    kept: []const Kept,
    freed_bytes: u64,

    pub fn render(self: RmReport, arena: Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2 }, out);
            return out.writeByte('\n');
        }
        try kit.blocks.header(out, ui, try kit.text.clean(arena, self.name), self.models_dir);
        const rows = try arena.alloc([]const kit.table.Cell, self.removed.len + self.kept.len);
        for (self.removed, rows[0..self.removed.len]) |r, *row| row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try kit.text.clean(arena, self.relative(r.path)) },
            .{ .text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(r.bytes)}) },
            .{ .text = try kit.blocks.statusText(arena, ui, .ok, "removed"), .role = .ok },
            .{ .text = "" },
        });
        for (self.kept, rows[self.removed.len..]) |k, *row| row.* = try arena.dupe(kit.table.Cell, &.{
            .{ .text = try kit.text.clean(arena, self.relative(k.path)) },
            .{ .text = "--" },
            .{ .text = try kit.blocks.statusText(arena, ui, .not_checked, "kept"), .role = .muted },
            .{ .text = try std.fmt.allocPrint(arena, "used by {s}", .{try kit.text.clean(arena, k.used_by)}), .role = .muted },
        });
        try kit.table.render(out, ui, arena, 0, &.{
            .{ .title = "FILE" },
            .{ .title = "SIZE", .alignment = .right, .truncate = false },
            .{ .title = "STATUS", .truncate = false },
            .{ .title = "NOTE", .drop = 1 },
        }, rows);
        try out.print("\n{f} freed\n", .{kit.values.size(self.freed_bytes)});
    }

    fn relative(self: RmReport, path: []const u8) []const u8 {
        return if (inside(self.models_dir, path)) path[self.models_dir.len + 1 ..] else path;
    }
};

/// Which companions a removal takes, as `pull` takes them.
const Selection = struct {
    with: std.EnumSet(Role) = .empty,
    all: bool = false,

    const every: Selection = .{ .all = true };

    fn takes(self: Selection, role: Role) bool {
        return self.all or self.with.contains(role);
    }
};

/// `model rm <name>`: deletes a catalogue or registry entry's files and
/// their sidecars from the models directory, keeping any file another
/// present entry uses, then the directories the removal emptied. The
/// registry is not edited. A same-named registry entry is the catalogue
/// entry's twin (`config init` writes one per catalogue model), not a user.
pub fn rm(gpa: Allocator, io: std.Io, root: []const u8, registry: config.Models, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const report = try remove(arena_state.allocator(), io, root, registry, options.repo, .{ .with = options.with, .all = options.all }, diag);
    try report.render(arena_state.allocator(), out, json, ui);
}

fn remove(arena: Allocator, io: std.Io, root: []const u8, registry: config.Models, name: []const u8, selection: Selection, diag: *config.Diagnostic) !RmReport {
    if (name.len == 0) return error.MissingRepository;
    const models = try modelsDir(arena, root);
    const registered = registry.find(name);
    const targets = (try catalogueFiles(arena, io, models, name, selection, diag)) orelse blk: {
        const entry = registered orelse {
            if (catalog.renamedAudio(name)) |now| {
                diag.set("{s} is now {s}: a speech model's name says CustomVoice or Base", .{ name, now });
                return error.UnknownModel;
            }
            diag.set("{s} is not an index name or an entry of the models registry", .{name});
            return error.UnknownModel;
        };
        break :blk try registryFiles(arena, io, models, name, entry, selection, diag);
    };
    for (targets) |path| if (!inside(models, path)) {
        diag.set("{s}: {s} is outside the models directory; remove it by hand", .{ name, path });
        return error.OutsideModelsDirectory;
    };
    if (!try anyPresent(arena, io, targets)) {
        const whole = (try catalogueFiles(arena, io, models, name, .every, diag)) orelse
            try registryFiles(arena, io, models, name, registered.?, .every, diag);
        if (!selection.all and try anyPresent(arena, io, whole)) {
            diag.set("{s}: only its companions are present; --all removes them", .{name});
        } else diag.set("{s} has nothing pulled in {s}", .{ name, models });
        return error.NotPulled;
    }
    // Every other entry whose main file is present, with all its files.
    var users: std.ArrayList(Kept) = .empty;
    for (try catalogueNames(arena)) |other| {
        if (std.mem.eql(u8, other, name)) continue;
        const files = (try catalogueFiles(arena, io, models, other, .every, diag)).?;
        if (!try exists(io, files[0])) continue;
        for (files) |f| try users.append(arena, .{ .path = f, .used_by = other });
    }
    for (registry.entries) |*named| {
        if (std.mem.eql(u8, named.name, name)) continue;
        const files = try registryFiles(arena, io, models, named.name, &named.entry, .every, diag);
        if (files.len == 0 or !try exists(io, files[0])) continue;
        for (files) |f| try users.append(arena, .{ .path = f, .used_by = named.name });
    }
    var removed: std.ArrayList(Removed) = .empty;
    var kept: std.ArrayList(Kept) = .empty;
    var freed: u64 = 0;
    targets: for (targets) |path| {
        for (users.items) |u| if (std.mem.eql(u8, u.path, path)) {
            if (try exists(io, path)) try kept.append(arena, .{ .path = path, .used_by = u.used_by });
            continue :targets;
        };
        for ([_][]const u8{ path, try sidecarPath(arena, path) }) |file| {
            const bytes = try deleteCounted(io, file) orelse continue;
            try removed.append(arena, .{ .path = file, .bytes = bytes });
            freed += bytes;
        }
    }
    for (removed.items) |r| try tidy(io, models, std.fs.path.dirname(r.path).?);
    return .{ .name = name, .models_dir = models, .removed = removed.items, .kept = kept.items, .freed_bytes = freed };
}

/// Whether `path` lies strictly below `dir` (both normalized and absolute).
fn inside(dir: []const u8, path: []const u8) bool {
    return path.len > dir.len + 1 and std.mem.startsWith(u8, path, dir) and path[dir.len] == '/';
}

fn exists(io: std.Io, path: []const u8) !bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return false,
        else => return err,
    };
    return true;
}

fn anyPresent(arena: Allocator, io: std.Io, files: []const []const u8) !bool {
    for (files) |f| if (try exists(io, f) or try exists(io, try sidecarPath(arena, f))) return true;
    return false;
}

/// The file's size, after deleting it; null when it was not there.
fn deleteCounted(io: std.Io, path: []const u8) !?u64 {
    const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    try std.Io.Dir.cwd().deleteFile(io, path);
    return stat.size;
}

/// Removes `start` and each parent below `models` while it is empty (a
/// Finder `.DS_Store` alone counts as empty).
fn tidy(io: std.Io, models: []const u8, start: []const u8) !void {
    var dir = start;
    while (inside(models, dir)) : (dir = std.fs.path.dirname(dir).?) {
        if (std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true })) |opened| {
            var d = opened;
            defer d.close(io);
            var it = d.iterate();
            while (try it.next(io)) |entry| if (!std.mem.eql(u8, entry.name, ".DS_Store")) return;
            d.deleteFile(io, ".DS_Store") catch |err| switch (err) {
                error.FileNotFound => {},
                else => return err,
            };
        } else |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        }
        std.Io.Dir.cwd().deleteDir(io, dir) catch |err| switch (err) {
            error.FileNotFound => {},
            error.DirNotEmpty => return,
            else => return err,
        };
    }
}

fn catalogueNames(arena: Allocator) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |a| try names.append(arena, a.name);
    return names.items;
}

/// Appends `<models>/<parts...>` normalized (an absolute part wins), once.
fn addFile(arena: Allocator, files: *std.ArrayList([]const u8), models: []const u8, parts: []const []const u8) !void {
    const joined = try std.fs.path.join(arena, parts);
    const path = try std.fs.path.resolveAlloc(arena, &.{ models, joined });
    for (files.items) |f| if (std.mem.eql(u8, f, path)) return;
    try files.append(arena, path);
}

fn noSuchCompanion(name: []const u8, with: std.EnumSet(Role), has: std.EnumSet(Role), diag: *config.Diagnostic) !void {
    var wanted = with.iterator();
    while (wanted.next()) |role| if (!has.contains(role)) {
        diag.set("{s} has no {s} companion", .{ name, @tagName(role) });
        return error.NoSuchCompanion;
    };
}

/// An index artifact's files, main file first: its support files, codec,
/// and backbone always, its companions as `selection` takes them (every
/// draft variant when drafts are taken). Null for a name the index does
/// not hold.
fn catalogueFiles(arena: Allocator, io: std.Io, models: []const u8, name: []const u8, selection: Selection, diag: *config.Diagnostic) !?[]const []const u8 {
    const a = catalog.find(name) orelse return null;
    var has: std.EnumSet(Role) = .empty;
    for (a.files) |f| if (!catalog.pulledWith(f.role)) has.insert(f.role);
    try noSuchCompanion(name, selection.with, has, diag);
    var files: std.ArrayList([]const u8) = .empty;
    for (a.files) |*f| {
        if (!catalog.pulledWith(f.role) and !selection.takes(f.role)) continue;
        const first = files.items.len;
        try addFile(arena, &files, models, &.{ a.repo, f.path });
        for (f.support) |support| try addFile(arena, &files, models, &.{ a.repo, support });
        if (f.support.len > 0 or hf.format(f.path) == .safetensors) try discoverSupport(arena, io, models, files.items[first], a.origin(f), &files);
    }
    return files.items;
}

/// A registry entry's files, located as `model ls` locates them: the main
/// file, its support files when it is safetensors, and the `mmproj`/`mtp`
/// it names (relative to the main file's directory) as `selection` takes
/// them. Empty for an entry that locates no file.
fn registryFiles(arena: Allocator, io: std.Io, models: []const u8, name: []const u8, entry: *const config.ModelEntry, selection: Selection, diag: *config.Diagnostic) ![]const []const u8 {
    var has: std.EnumSet(Role) = .empty;
    if (entry.mmproj != null) has.insert(.mmproj);
    if (entry.draft != null) has.insert(.draft);
    try noSuchCompanion(name, selection.with, has, diag);
    var files: std.ArrayList([]const u8) = .empty;
    if (entry.path) |p| {
        try addFile(arena, &files, models, &.{p});
    } else if (entry.repo != null and entry.file != null) {
        try addFile(arena, &files, models, &.{ entry.repo.?, entry.file.? });
    } else return &.{};
    const main = files.items[0];
    if (inference.gguf.parseShardName(main)) |sn| if (sn.index == 1 and sn.total > 1 and sn.total <= (inference.gguf.Limits{}).shard_count) {
        for (2..@as(usize, sn.total) + 1) |k| {
            const sibling = try inference.gguf.shardPath(arena, sn, @intCast(k)); // checked: `k <= sn.total <= Limits.shard_count`
            try addFile(arena, &files, models, &.{sibling});
        }
    };
    if (hf.format(main) == .safetensors) {
        const recorded = readSidecar(arena, io, .cwd(), try sidecarPath(arena, main)) catch null;
        if (entry.repo orelse if (recorded) |r| r.repo else null) |repo| try discoverSupport(arena, io, models, main, repo, &files);
    }
    const dir = std.fs.path.dirname(main).?;
    for ([_]struct { role: Role, file: ?[]const u8 }{ .{ .role = .mmproj, .file = entry.mmproj }, .{ .role = .draft, .file = entry.draft } }) |c| {
        const file = c.file orelse continue;
        if (selection.takes(c.role)) try addFile(arena, &files, models, &.{ dir, file });
    }
    return files.items;
}

/// Support files pulled with safetensors weights: those beside the weights
/// and in subdirectories that are not another checkpoint's (the package's
/// `select` rule), found by a sidecar recording role `support` from `repo`.
fn discoverSupport(arena: Allocator, io: std.Io, models: []const u8, weights: []const u8, repo: []const u8, files: *std.ArrayList([]const u8)) !void {
    const path = std.fs.path.dirname(weights).?;
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| switch (err) {
        error.FileNotFound, error.NotDir => return,
        else => return err,
    };
    defer dir.close(io);
    // The index's checkpoint directories, which may nest in this one.
    var foreign: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |*a| for (a.files) |*f| if (hf.format(f.path) == .safetensors) {
        try addFile(arena, &foreign, models, &.{ a.repo, std.fs.path.dirnamePosix(f.path) orelse "" });
    };
    try walkSupport(arena, io, dir, path, 0, repo, foreign.items, files);
}

fn walkSupport(arena: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, depth: u8, repo: []const u8, foreign: []const []const u8, files: *std.ArrayList([]const u8)) !void {
    if (depth > 0) {
        for (foreign) |f| if (std.mem.eql(u8, f, path)) return;
        // Weights, or the sidecar left of them, mark another checkpoint.
        var probe = dir.iterate();
        while (try probe.next(io)) |entry| {
            const stem = if (std.mem.endsWith(u8, entry.name, sidecar_suffix)) entry.name[0 .. entry.name.len - sidecar_suffix.len] else entry.name;
            if (hf.format(stem) != null) return;
        }
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| switch (entry.kind) {
        .directory => {
            if (depth >= max_depth_below_repo) continue;
            var child = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
            defer child.close(io);
            try walkSupport(arena, io, child, try std.fs.path.join(arena, &.{ path, entry.name }), depth + 1, repo, foreign, files);
        },
        .file => {
            if (!std.mem.endsWith(u8, entry.name, sidecar_suffix)) continue;
            const recorded = readSidecar(arena, io, dir, entry.name) catch |err| switch (err) {
                error.InvalidSidecar => continue,
                else => return err,
            } orelse continue;
            if (recorded.role != .support or !std.mem.eql(u8, recorded.repo, repo)) continue;
            const file = try std.fs.path.join(arena, &.{ path, entry.name[0 .. entry.name.len - sidecar_suffix.len] });
            for (files.items) |f| {
                if (std.mem.eql(u8, f, file)) break;
            } else try files.append(arena, file);
        },
        else => {},
    };
}

// ---- tests -----------------------------------------------------------------

// ---- inspect ---------------------------------------------------------------

/// The most of a file's head `model inspect` fetches: the parser's own
/// directory bound, so a directory the parser would refuse is never
/// downloaded either.
pub const max_inspect_bytes: u64 = (inference.gguf.Limits{}).directory_bytes;

pub const Verdict = struct {
    status: enum { supported, runnable, not_runnable },
    /// The catalogue entry whose pinned digest the Hub's equals, and the
    /// file's role in it, when any (a companion is never runnable by the
    /// text engine; the verdict still names what it is).
    catalog: ?[]const u8 = null,
    role: ?Role = null,
    /// One sentence, the same in both forms.
    reason: []const u8,
    /// The first offending tensor and its encoding when they are the reason.
    tensor: ?[]const u8 = null,
    encoding: ?[]const u8 = null,
    /// When the adapter binds the file: the configuration it names and the
    /// decoder's layer kinds.
    binding: ?Binding = null,
    pub const Binding = struct { profile: []const u8, layers: []const inference.models.LayerKind };
};

/// "profile inkling2_mini: 40 sliding_attention + 8 global_attention".
fn bindingText(arena: Allocator, b: Verdict.Binding) ![]const u8 {
    var text: std.ArrayList(u8) = .empty;
    try text.print(arena, "profile {s}", .{b.profile});
    for (b.layers, 0..) |l, i| try text.print(arena, "{s}{d} {s}", .{ if (i == 0) ": " else " + ", l.count, l.kind });
    return text.items;
}

/// "; compare with `--against gemma-4-e4b-qat`" naming the index entries of
/// `architecture` (at most three), or "" when there are none.
fn againstHint(arena: Allocator, architecture: []const u8) ![]const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    for (&catalog.artifacts) |*a| if (std.mem.eql(u8, a.architecture, architecture) and a.listed(false) and names.items.len < 3) try names.append(arena, a.name);
    if (names.items.len == 0) return "";
    return arena.print("; compare: `--against {s}`", .{try std.mem.join(arena, "` or `--against ", names.items)});
}

pub const InspectReport = struct {
    schema_version: u32 = 1,
    /// The catalogue name when one was given.
    name: ?[]const u8,
    repo: []const u8,
    file: []const u8,
    requested_revision: []const u8,
    revision: []const u8,
    size: u64,
    sha256: []const u8,
    /// How much of the file's head was fetched to parse the directory, in
    /// how many range requests; no weights are downloaded.
    bytes_read: u64,
    requests: usize,
    /// Null when the directory itself was rejected (the verdict says why).
    directory: ?inspection.Snapshot,
    /// `--tensor <name>`: that tensor and its first values.
    tensor: ?inspection.TensorPeek = null,
    /// What the Hub's model API says the repository is.
    card: hf.Card = .{},
    /// A safetensors file's headers (every shard of its set), read in place
    /// of a GGUF directory.
    safetensors: ?inspection.SafetensorsSnapshot = null,
    /// The scalars of the `config.json` beside a safetensors file, and how
    /// many values were left out; null when there is none.
    config: ?[]const inspection.ConfigRow = null,
    config_omitted: usize = 0,
    verdict: Verdict,
};

/// What identifies the file being inspected, as the Hub listed it.
const Identity = struct {
    name: ?[]const u8,
    repo: []const u8,
    file: []const u8,
    requested_revision: []const u8,
    revision: []const u8,
    size: u64,
    sha256: []const u8,
};

/// `model inspect`: resolves the request like `pull` (a catalogue name
/// pins repository, file, and commit; a repository id resolves them on the
/// Hub and needs `--file` when it holds several GGUFs), then parses the
/// directory from the head of the file and prints what `inspect` prints
/// for a local file, ending with the verdict.
/// What `inspect` judged, for `--pull`: the verdict, and the file and the
/// commit it read, so a pull fetches exactly the bytes judged. Strings
/// are owned by the caller's `gpa` (`deinit`).
pub const Judged = struct {
    status: @FieldType(Verdict, "status"),
    /// The index name when the subject was one (the pull keeps its pins).
    name: ?[]const u8,
    repo: []const u8,
    file: []const u8,
    commit: []const u8,
    reason: []const u8,
    storage: std.heap.ArenaAllocator,
    pub fn deinit(self: *Judged) void {
        self.storage.deinit();
    }
};

fn judgedOf(gpa: Allocator, report: InspectReport) !Judged {
    var storage = std.heap.ArenaAllocator.init(gpa);
    errdefer storage.deinit();
    const a = storage.allocator();
    return .{
        .status = report.verdict.status,
        .name = if (report.name) |n| try a.dupe(u8, n) else null,
        .repo = try a.dupe(u8, report.repo),
        .file = try a.dupe(u8, report.file),
        .commit = try a.dupe(u8, report.revision),
        .reason = try a.dupe(u8, report.verdict.reason),
        .storage = storage,
    };
}

/// `inspect --pull`: the judged files through `pull`, pinned to the commit
/// the inspection read (an index name keeps its own pins and companions);
/// refused, with nothing downloaded, unless the verdict says they run.
/// `given` carries pull's flags (`--register`, `--with`, `--force`); `seen`
/// stays the caller's.
pub fn pullJudged(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, given: PullOptions, config_path: ?[]const u8, seen: Judged, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    if (seen.status == .not_runnable) {
        diag.set("{s}: not pulled, the verdict is not runnable ({s})", .{ seen.file, seen.reason });
        return error.NotRunnable;
    }
    if (hf.format(seen.file) == .safetensors and seen.name == null) {
        diag.set("{s}: not pulled; `--pull` fetches what nuclis runs, and only the index's safetensors entries run", .{seen.file});
        return error.NotRunnable;
    }
    var options = given;
    options.config_path = config_path;
    if (seen.name) |name| {
        options.repo = name;
        options.file = null;
        options.revision = null;
    } else {
        options.repo = seen.repo;
        options.file = seen.file;
        options.revision = seen.commit;
    }
    if (!json) try out.writeByte('\n');
    return pull(gpa, io, environ, root, options, json, out, ui, diag);
}

pub fn inspect(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: ?[]const u8, given: PullOptions, detail: inspection.Detail, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !Judged {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (given.repo.len == 0) return error.MissingRepository;
    const options = try fromReference(arena, given, diag);
    const against: ?Reference = if (detail.against) |text| try loadReference(arena, gpa, io, environ, root, text, diag) else null;
    const client = hf.Client.init(gpa, io, environ);
    var request: hf.Request = .{ .repo_id = options.repo, .revision = options.revision orelse "main", .filename = options.file };
    const entry = catalog.find(options.repo);
    if (entry) |e| {
        if (options.file != null or options.revision != null) {
            diag.set("{s} is an index name and pins its file and commit; inspect by repository id ({s}) to choose another", .{ e.name, e.repo });
            return error.ConflictingOptions;
        }
        request = .{ .repo_id = e.repo, .revision = e.revision, .filename = e.main().path };
    }
    var remote = client.list(request) catch |err| return listFailure(err, arena, client, request, options.repo, diag);
    defer remote.deinit();
    // A safetensors checkpoint has no directory to read remotely: the
    // verdict is the index's digests against the Hub's.
    if (entry) |e| if (hf.format(e.main().path) == .safetensors) {
        if (detail.metadata or detail.tensors or detail.tensor != null) {
            diag.set("{s}: --metadata, --tensors, and --tensor read GGUF directories; pull the checkpoint and `nuclis inspect --model` it", .{e.name});
            return error.UnsupportedFormat;
        }
        const report = try checkpointReport(arena, e, &remote);
        try renderInspect(arena, out, report, json, ui);
        return judgedOf(gpa, report);
    };
    // `--file` naming a non-first GGUF shard (`index > 1`) inspects that
    // shard's own header alone instead of expanding to the whole set.
    const explicit_non_first = if (entry == null) if (options.file) |f| if (inference.gguf.parseShardName(f)) |sn| sn.index > 1 else false else false else false;
    const revision = try arena.dupe(u8, &remote.revision);
    request.revision = revision;
    if (explicit_non_first) {
        const wanted = options.file.?; // checked: `explicit_non_first` requires `options.file != null`
        const file = for (remote.files) |f| {
            if (std.mem.eql(u8, f.name, wanted)) break f;
        } else return hubFailure(error.FileNotFound, options.repo, diag);
        request.filename = file.name;
        var reader: HubRange = .{ .client = client, .request = request };
        const report = try inspectDirectory(arena, gpa, &reader, .{
            .name = null,
            .repo = request.repo_id,
            .file = try arena.dupe(u8, file.name),
            .requested_revision = options.revision orelse "main",
            .revision = revision,
            .size = file.size,
            .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(file.sha256.?, .lower)),
        }, detail, against, diag);
        var shown = report;
        shown.card = try ownCard(arena, remote.card);
        try renderInspect(arena, out, shown, json, ui);
        return judgedOf(gpa, shown);
    }
    const selected = (hf.select(arena, &remote, request.filename) catch |err| return hubFailure(err, options.repo, diag)) orelse {
        try renderSelection(arena, out, .{ .repo = options.repo, .revision = &remote.revision, .card = remote.card, .selection_required = try choices(arena, remote.files) }, json, ui);
        try out.flush();
        diag.set("{s} has {d} model files; pass --file <name>", .{ options.repo, remote.files.len });
        return error.SelectionRequired;
    };
    const file = selected[0];
    request.filename = file.name;
    if (hf.format(file.name) == .safetensors) {
        if (detail.metadata or detail.tensors) {
            diag.set("{s}: --metadata and --tensors read GGUF directories; a safetensors header lists its tensors' dtypes, and --layout its structure", .{file.name});
            return error.UnsupportedFormat;
        }
        var report = try inspectSafetensors(arena, gpa, client, request, selected, against, detail, .{
            .name = null,
            .repo = request.repo_id,
            .file = try arena.dupe(u8, file.name),
            .requested_revision = options.revision orelse "main",
            .revision = revision,
            .size = file.size,
            .sha256 = try hexOrNull(arena, file.sha256) orelse "",
        }, diag);
        report.card = try ownCard(arena, remote.card);
        report.verdict = try safetensorsVerdict(arena, report.card);
        try renderInspect(arena, out, report, json, ui);
        return judgedOf(gpa, report);
    }
    if (selected.len > 1) {
        if (selected.len > max_remote_shards) {
            diag.set("{s}: more than {d} shards; pull the set and `nuclis inspect --model` it", .{ file.name, max_remote_shards });
            return error.TooManyShards;
        }
        var total_size: u64 = 0;
        const shards = try arena.alloc(RemoteShard, selected.len);
        for (selected, shards) |f, *s| {
            total_size = try std.math.add(u64, total_size, f.size);
            s.* = .{
                .file = try arena.dupe(u8, f.name),
                .size = f.size,
                .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(f.sha256.?, .lower)),
            };
        }
        var hub_set: HubShardReaders = .{ .client = client, .request = request };
        var shown = try inspectDirectorySet(arena, gpa, &hub_set, shards, .{
            .name = if (entry) |e| e.name else null,
            .repo = request.repo_id,
            .file = shards[0].file,
            .requested_revision = options.revision orelse (if (entry) |e| e.revision else "main"),
            .revision = revision,
            .size = total_size,
            .sha256 = shards[0].sha256,
        }, detail, against, diag);
        shown.card = try ownCard(arena, remote.card);
        try renderInspect(arena, out, shown, json, ui);
        return judgedOf(gpa, shown);
    }
    var reader: HubRange = .{ .client = client, .request = request };
    const report = try inspectDirectory(arena, gpa, &reader, .{
        .name = if (entry) |e| e.name else null,
        .repo = request.repo_id,
        .file = try arena.dupe(u8, file.name),
        .requested_revision = options.revision orelse (if (entry) |e| e.revision else "main"),
        .revision = revision,
        .size = file.size,
        .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(file.sha256.?, .lower)),
    }, detail, against, diag);
    var shown = report;
    shown.card = try ownCard(arena, remote.card);
    try renderInspect(arena, out, shown, json, ui);
    return judgedOf(gpa, shown);
}

/// Whether `text` names the Hub (a URL `inspect` reads remotely),
/// well-formed or not: a malformed one is reported by `inspect` itself.
pub fn isHubReference(text: []const u8) bool {
    var buffer: [16 * 1024]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&buffer);
    return (hf.parseReference(fixed.allocator(), text) catch return true) != null;
}

/// `given` with a pasted Hub URL resolved into repository, file, and
/// revision; a flag that names another file or revision conflicts.
fn fromReference(arena: Allocator, given: PullOptions, diag: *config.Diagnostic) !PullOptions {
    var options = given;
    const ref = hf.parseReference(arena, given.repo) catch |err| {
        diag.set("{s}: not a Hub model URL ({s}); give https://huggingface.co/<owner>/<repo>/blob/<revision>/<file>, owner/repo with --file, or an index name", .{ given.repo, @errorName(err) });
        return err;
    } orelse return options;
    options.repo = ref.repo;
    inline for (.{ "file", "revision" }) |field| if (@field(ref, field)) |value| {
        if (@field(given, field)) |flag| if (!std.mem.eql(u8, flag, value)) {
            diag.set("{s} names {s} {s}, and --{s} names {s}; give one", .{ given.repo, field, value, field, flag });
            return error.ConflictingOptions;
        };
        @field(options, field) = value;
    };
    return options;
}

/// The card copied out of the listing, which is freed before rendering.
fn ownCard(arena: Allocator, card: hf.Card) !hf.Card {
    const names = try arena.alloc([]const u8, card.architectures.len);
    for (card.architectures, names) |n, *d| d.* = try arena.dupe(u8, n);
    return .{
        .pipeline_tag = if (card.pipeline_tag) |t| try arena.dupe(u8, t) else null,
        .library_name = if (card.library_name) |t| try arena.dupe(u8, t) else null,
        .architectures = names,
        .model_type = if (card.model_type) |t| try arena.dupe(u8, t) else null,
    };
}

/// "text-generation · transformers · Qwen3ForCausalLM (qwen3)", or null
/// when the card says nothing.
fn cardText(arena: Allocator, card: hf.Card) !?[]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    if (card.pipeline_tag) |t| try parts.append(arena, t);
    if (card.library_name) |l| try parts.append(arena, l);
    const names = try std.mem.join(arena, ", ", card.architectures);
    if (card.model_type) |m| {
        try parts.append(arena, if (names.len > 0) try arena.print("{s} ({s})", .{ names, m }) else m);
    } else if (names.len > 0) try parts.append(arena, names);
    if (parts.items.len == 0) return null;
    return try kit.text.clean(arena, try std.mem.join(arena, " · ", parts.items));
}

/// A safetensors file outside the index: what the Hub calls it, and that
/// the text engine runs GGUF.
fn safetensorsVerdict(arena: Allocator, card: hf.Card) !Verdict {
    const listed = if (card.pipeline_tag != null or card.library_name != null)
        try arena.print(", listed by the Hub as {s}{s}{s}", .{ card.pipeline_tag orelse "", if (card.pipeline_tag != null and card.library_name != null) " for " else "", card.library_name orelse "" })
    else
        "";
    const text = if (card.pipeline_tag) |t| std.mem.eql(u8, t, "text-generation") or std.mem.eql(u8, t, "image-text-to-text") else false;
    return .{
        .status = .not_runnable,
        .reason = try arena.print("a safetensors checkpoint{s}; nuclis generates text from GGUF files{s}", .{ listed, if (text) ": look for a GGUF of this model" else " (`decide` and `speak` run the index's safetensors entries)" }),
    };
}

/// The most shards of one safetensors set `model inspect` reads.
const max_remote_shards = 64;
/// The first read of a safetensors file: most headers fit in it.
const safetensors_first_read = 256 * 1024;
/// The largest `config.json` read beside a safetensors file.
const max_remote_config_bytes = 1024 * 1024;

/// Reads every shard's header of a selected safetensors set, and the
/// `config.json` in its folder, through the Hub's range reads.
fn inspectSafetensors(arena: Allocator, gpa: Allocator, client: hf.Client, request: hf.Request, selected: []const hf.RemoteFile, against: ?Reference, detail: inspection.Detail, id: Identity, diag: *config.Diagnostic) !InspectReport {
    const set = try readSafetensorsSet(arena, gpa, client, request, selected, id.file, diag);
    var report = finish(id, set.bytes_read, set.requests, null, .{ .status = .not_runnable, .reason = "" });
    report.safetensors = try inspection.safetensorsHeaders(arena, set.shards, try arena.print("{s}/{s}", .{ id.repo, id.file }), id.file);
    report.config = set.config;
    report.config_omitted = set.config_omitted;
    if (detail.tensor) |name| {
        report.tensor = try remoteSafetensorsPeek(arena, gpa, client, request, set.shards, name, &report, diag);
    }
    if (wantsExtras(detail)) {
        const snapshot = &report.safetensors.?;
        const x = try extrasFor(arena, try set.inventory(arena), snapshot.tensor_bytes, detail, against, diag);
        snapshot.layout = x.layout;
        snapshot.memory = x.memory;
        snapshot.against = x.against;
    }
    return report;
}

/// Every shard's header of a selected safetensors set and the scalars of
/// the `config.json` in its folder, read remotely into `arena`.
const SafetensorsSet = struct {
    shards: []const inspection.ShardHeader,
    config: ?[]const inspection.ConfigRow,
    config_omitted: usize,
    bytes_read: u64,
    requests: usize,

    fn inventory(set: SafetensorsSet, arena: Allocator) !compare.Inventory {
        const docs = try arena.alloc(*const inference.safetensors.Document, set.shards.len);
        for (set.shards, docs) |h, *d| d.* = h.document;
        return compare.fromSafetensors(arena, docs, set.config orelse &.{});
    }
};

fn readSafetensorsSet(arena: Allocator, gpa: Allocator, client: hf.Client, request: hf.Request, selected: []const hf.RemoteFile, first: []const u8, diag: *config.Diagnostic) !SafetensorsSet {
    const id = struct { file: []const u8 }{ .file = first };
    var shards: std.ArrayList(inspection.ShardHeader) = .empty;
    var config_file: ?hf.RemoteFile = null;
    const folder = std.fs.path.dirname(id.file) orelse "";
    var requests: usize = 0;
    for (selected) |f| {
        if (hf.format(f.name) != .safetensors) {
            const dir = std.fs.path.dirname(f.name) orelse "";
            if (std.mem.eql(u8, std.fs.path.basename(f.name), "config.json") and std.mem.eql(u8, dir, folder)) config_file = f;
            continue;
        }
        if (shards.items.len == max_remote_shards) {
            diag.set("{s}: more than {d} shards; pull the set and `nuclis inspect --model` it", .{ id.file, max_remote_shards });
            return error.TooManyShards;
        }
        var shard_request = request;
        shard_request.filename = f.name;
        var reader: HubRange = .{ .client = client, .request = shard_request };
        var counted: Counted(HubRange) = .{ .inner = &reader, .gpa = gpa };
        const doc = try arena.create(inference.safetensors.Document);
        doc.* = try readSafetensorsHeader(arena, &counted, f.name, f.size, diag);
        requests += counted.requests;
        try shards.append(arena, .{ .file = try arena.dupe(u8, f.name), .document = doc });
    }
    var set: SafetensorsSet = .{ .shards = shards.items, .config = null, .config_omitted = 0, .bytes_read = 0, .requests = requests };
    for (shards.items) |h| set.bytes_read += 8 + h.document.header_bytes;
    if (config_file) |c| if (c.size > 0 and c.size <= max_remote_config_bytes) {
        var config_request = request;
        config_request.filename = c.name;
        config_request.exact = true;
        const bytes = try client.readRange(config_request, 0, @intCast(c.size));
        defer gpa.free(bytes);
        set.requests += 1;
        set.bytes_read += bytes.len;
        if (inspection.configRows(arena, try arena.dupe(u8, bytes))) |rows| {
            set.config = rows.rows;
            set.config_omitted = rows.omitted;
        } else |_| {}
    };
    return set;
}

/// `--tensor <name>` of a remote safetensors set: the named tensor's first
/// `max_statistics_values` values (or all of it), read by range.
fn remoteSafetensorsPeek(arena: Allocator, gpa: Allocator, client: hf.Client, request: hf.Request, shards: []const inspection.ShardHeader, name: []const u8, report: *InspectReport, diag: *config.Diagnostic) !inspection.TensorPeek {
    for (shards) |shard| for (shard.document.tensors) |*t| if (std.mem.eql(u8, t.name, name)) {
        const width: u64 = t.dtype.size();
        const count = @min(t.bytes, @as(u64, inspection.max_statistics_values) * width);
        const start = try std.math.add(u64, shard.document.data_offset, t.offset);
        const bytes = try arena.alloc(u8, @intCast(count));
        var shard_request = request;
        shard_request.filename = shard.file;
        var filled: usize = 0;
        while (filled < bytes.len) {
            const chunk = try client.readRange(shard_request, start + filled, @min(bytes.len - filled, hf.max_range_bytes));
            defer gpa.free(chunk);
            if (chunk.len == 0) return error.UnexpectedEndOfFile;
            const n = @min(chunk.len, bytes.len - filled);
            @memcpy(bytes[filled..][0..n], chunk[0..n]);
            filled += n;
            report.requests += 1;
        }
        report.bytes_read += bytes.len;
        return inspection.tensorPeek(arena, .{ .tensor = t, .bytes = bytes });
    };
    diag.set("no tensor named {s} (names match in full, as the header spells them; --layout lists them)", .{name});
    return error.TensorNotFound;
}

/// Whether `detail` asks for a section built from the file's inventory.
pub fn wantsExtras(detail: inspection.Detail) bool {
    return detail.layout or detail.context != null or detail.against != null;
}

pub const Extras = struct { layout: ?layouts.Layout = null, memory: ?memories.Memory = null, against: ?compare.Against = null };

/// `--layout`, `--context`, and `--against` over `here`, the inspected
/// file's inventory; `weights` is its tensors' bytes.
pub fn extrasFor(arena: Allocator, here: compare.Inventory, weights: u64, detail: inspection.Detail, against: ?Reference, diag: *config.Diagnostic) !Extras {
    var x: Extras = .{};
    if (detail.layout) x.layout = try layouts.layout(arena, here);
    if (detail.context) |spec| x.memory = memories.estimate(arena, here, weights, spec, memories.machineMemory()) catch |err| switch (err) {
        error.InvalidContext => {
            diag.set("--context {s}: give token counts or `max` (the declared length), comma-separated, at most {d}", .{ spec, memories.max_contexts });
            return err;
        },
        else => return err,
    };
    if (against) |there| x.against = .{ .label = there.label, .diff = try compare.diff(arena, here, there.inventory) };
    return x;
}

/// What `--against` compares with: its inventory and how it is named.
pub const Reference = struct { label: []const u8, inventory: compare.Inventory };

/// `--against <ref>`: a Hub URL (read remotely), an index name (its main
/// file: the local copy when pulled, else the Hub's at the pinned commit),
/// or a local GGUF or safetensors path. Everything lives in `arena`.
pub fn loadReference(arena: Allocator, gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: ?[]const u8, text: []const u8, diag: *config.Diagnostic) !Reference {
    if (catalog.find(text)) |a| {
        const main_file = a.main();
        if (root) |r| {
            const path = try catalog.localPath(arena, try modelsDir(arena, r), a, main_file);
            if (std.Io.Dir.cwd().access(io, path, .{})) |_| {
                return .{ .label = try arena.print("{s} ({s})", .{ a.name, path }), .inventory = try localInventory(arena, gpa, io, path, diag) };
            } else |_| {}
        }
        return remoteReference(arena, gpa, io, environ, .{ .repo = a.repo, .file = main_file.path, .revision = a.revision }, a.name, diag);
    }
    if (isHubReference(text)) return remoteReference(arena, gpa, io, environ, try fromReference(arena, .{ .repo = text }, diag), text, diag);
    std.Io.Dir.cwd().access(io, text, .{}) catch {
        diag.set("--against {s}: not an index name, a Hub URL, or a file here", .{text});
        return error.UnknownModel;
    };
    return .{ .label = text, .inventory = try localInventory(arena, gpa, io, text, diag) };
}

fn remoteReference(arena: Allocator, gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, options: PullOptions, label: []const u8, diag: *config.Diagnostic) !Reference {
    const client = hf.Client.init(gpa, io, environ);
    const request: hf.Request = .{ .repo_id = options.repo, .revision = options.revision orelse "main", .filename = options.file };
    var remote = client.list(request) catch |err| return listFailure(err, arena, client, request, options.repo, diag);
    defer remote.deinit();
    const selected = (hf.select(arena, &remote, request.filename) catch |err| return hubFailure(err, options.repo, diag)) orelse {
        diag.set("--against {s}: {d} model files; name one (a blob URL)", .{ label, remote.files.len });
        return error.SelectionRequired;
    };
    const file = selected[0];
    var pinned = request;
    pinned.revision = try arena.dupe(u8, &remote.revision);
    pinned.filename = file.name;
    if (hf.format(file.name) == .safetensors) {
        const set = try readSafetensorsSet(arena, gpa, client, pinned, selected, file.name, diag);
        return .{ .label = label, .inventory = try set.inventory(arena) };
    }
    if (selected.len > 1) {
        if (selected.len > max_remote_shards) {
            diag.set("--against {s}: more than {d} shards", .{ label, max_remote_shards });
            return error.TooManyShards;
        }
        const docs = try gpa.alloc(inference.gguf.Document, selected.len);
        var parsed: usize = 0;
        defer {
            for (docs[0..parsed]) |*d| d.deinit();
            gpa.free(docs);
        }
        const shard_names = try arena.alloc([]const u8, selected.len);
        for (selected, 0..) |f, i| {
            var shard_req = pinned;
            shard_req.filename = f.name;
            var reader: HubRange = .{ .client = client, .request = shard_req };
            var head: std.ArrayList(u8) = .empty;
            defer head.deinit(gpa);
            var requests: usize = 0;
            var rejection: inference.gguf.Rejection = .{};
            docs[i] = fetchHead(gpa, &reader, f.name, f.size, &head, &requests, &rejection, diag) catch |err| {
                if (diag.len == 0) diag.set("--against {s}: not a GGUF nuclis reads ({s})", .{ label, @errorName(err) });
                return err;
            };
            parsed += 1;
            shard_names[i] = try arena.dupe(u8, f.name);
        }
        var set = inference.gguf.Set.initWithPaths(gpa, docs, shard_names, .{}) catch |err| {
            if (diag.len == 0) diag.set("--against {s}: invalid GGUF shard set ({s})", .{ label, @errorName(err) });
            return err;
        };
        parsed = 0;
        defer set.deinit();
        return .{ .label = label, .inventory = try compare.fromGguf(arena, set.document) };
    }
    var reader: HubRange = .{ .client = client, .request = pinned };
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    var requests: usize = 0;
    var rejection: inference.gguf.Rejection = .{};
    var doc = fetchHead(gpa, &reader, file.name, file.size, &head, &requests, &rejection, diag) catch |err| {
        if (diag.len == 0) diag.set("--against {s}: not a GGUF nuclis reads ({s})", .{ label, @errorName(err) });
        return err;
    };
    defer doc.deinit();
    return .{ .label = label, .inventory = try compare.fromGguf(arena, doc) };
}

/// A local GGUF file (or shard set), or a safetensors file, index, or directory
/// with the `config.json` beside it.
pub fn localInventory(arena: Allocator, gpa: Allocator, io: std.Io, path: []const u8, diag: *config.Diagnostic) !compare.Inventory {
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (stat.kind == .directory or std.mem.endsWith(u8, path, ".safetensors") or std.mem.endsWith(u8, path, ".safetensors.index.json")) {
        var checkpoint = inference.safetensors.Checkpoint.open(gpa, io, path, .{}) catch |err| {
            diag.set("{s}: not a safetensors checkpoint nuclis reads ({s})", .{ path, @errorName(err) });
            return err;
        };
        defer checkpoint.deinit(io);
        const docs = try arena.alloc(*const inference.safetensors.Document, checkpoint.shards.len);
        for (checkpoint.shards, docs) |*shard, *d| d.* = &shard.document;
        const dir = if (stat.kind == .directory) path else std.fs.path.dirname(path) orelse ".";
        const rows = localConfig(arena, io, dir) catch &.{};
        return compare.fromSafetensors(arena, docs, rows);
    }
    var set = inference.gguf.Set.open(gpa, io, path, .{}) catch |err| switch (err) {
        error.NotFirstShard => {
            var single = inference.gguf.open(gpa, io, path, .{}) catch |inner| {
                diag.set("{s}: not a GGUF nuclis reads ({s})", .{ path, @errorName(inner) });
                return inner;
            };
            defer single.deinit();
            return compare.fromGguf(arena, single);
        },
        else => {
            diag.set("{s}: not a GGUF nuclis reads ({s})", .{ path, @errorName(err) });
            return err;
        },
    };
    defer set.deinit();
    return compare.fromGguf(arena, set.document);
}

fn localConfig(arena: Allocator, io: std.Io, dir: []const u8) ![]const inspection.ConfigRow {
    const path = try std.fs.path.join(arena, &.{ dir, "config.json" });
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(max_remote_config_bytes));
    return (try inspection.configRows(arena, bytes)).rows;
}

/// Counts a range reader's requests and copies each chunk into the caller's
/// arena-friendly form: `read` returns bytes owned by `gpa`, freed by the
/// caller as with any reader here.
fn Counted(comptime Inner: type) type {
    return struct {
        inner: *Inner,
        gpa: Allocator,
        requests: usize = 0,
        fn read(self: *@This(), start: u64, count: usize) ![]u8 {
            self.requests += 1;
            return self.inner.read(start, count);
        }
    };
}

/// One safetensors header from the head of the file: a first read large
/// enough for most headers, then the rest its length prefix names, bounded
/// by `max_inspect_bytes`. `reader` returns bytes owned by `reader.gpa`;
/// the document and its copy of the header live in `arena`.
fn readSafetensorsHeader(arena: Allocator, reader: anytype, file: []const u8, size: u64, diag: *config.Diagnostic) !inference.safetensors.Document {
    if (size < 10) {
        diag.set("{s}: {d} bytes, shorter than any safetensors file", .{ file, size });
        return error.InvalidSafetensors;
    }
    var head: std.ArrayList(u8) = .empty;
    var want: u64 = @min(size, safetensors_first_read);
    var sized = false;
    while (head.items.len < want) {
        const count: usize = @intCast(@min(hf.max_range_bytes, want - head.items.len));
        const chunk = try reader.read(head.items.len, count);
        defer reader.gpa.free(chunk);
        if (chunk.len == 0) return error.UnexpectedEndOfFile;
        try head.appendSlice(arena, chunk[0..@min(chunk.len, count)]);
        if (!sized and head.items.len >= 8) {
            sized = true;
            const length = std.mem.readInt(u64, head.items[0..8], .little);
            if (length > max_inspect_bytes - 8 or length > size - 8) {
                diag.set("{s}: a header of {d} bytes, past the file or the {d}-byte bound", .{ file, length, max_inspect_bytes });
                return error.DirectoryTooLarge;
            }
            want = 8 + length;
        }
    }
    var fixed: std.Io.Reader = .fixed(head.items[0..@intCast(want)]);
    return inference.safetensors.parse(arena, &fixed, size, .{}) catch |err| {
        diag.set("{s}: not a safetensors header nuclis reads ({s})", .{ file, @errorName(err) });
        return error.InvalidSafetensors;
    };
}

test "a remote safetensors header: one read when it fits, two when it does not, bounds refused" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const header = "{\"a.weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"__metadata__\":{\"format\":\"pt\"}}";
    var file: std.ArrayList(u8) = .empty;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.len, .little);
    try file.appendSlice(arena, &len);
    try file.appendSlice(arena, header);
    try file.appendSlice(arena, &@as([8]u8, @splat(0)));
    var small: StubRange = .{ .gpa = std.testing.allocator, .bytes = file.items, .chunk = 1 << 20 };
    var doc = try readSafetensorsHeader(arena, &small, "m.safetensors", file.items.len, &diag);
    try std.testing.expectEqual(@as(usize, 1), small.requests);
    try std.testing.expectEqual(@as(usize, 1), doc.tensors.len);
    try std.testing.expectEqualStrings("pt", doc.metadata[0].value);
    // Served 7 bytes at a time: the length arrives split, then the rest.
    var trickle: StubRange = .{ .gpa = std.testing.allocator, .bytes = file.items, .chunk = 7 };
    doc = try readSafetensorsHeader(arena, &trickle, "m.safetensors", file.items.len, &diag);
    try std.testing.expectEqual(@as(usize, 1), doc.tensors.len);
    // A length past the file is refused before anything else is read.
    std.mem.writeInt(u64, file.items[0..8], 1 << 40, .little);
    var huge: StubRange = .{ .gpa = std.testing.allocator, .bytes = file.items, .chunk = 1 << 20 };
    try std.testing.expectError(error.DirectoryTooLarge, readSafetensorsHeader(arena, &huge, "m.safetensors", file.items.len, &diag));
    try std.testing.expectError(error.InvalidSafetensors, readSafetensorsHeader(arena, &huge, "m.safetensors", 9, &diag));
}

test "a pasted URL fills the repository, file, and revision; a disagreeing flag conflicts" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const url = "https://huggingface.co/o/r/blob/v2/m-Q8_0.gguf";
    const resolved = try fromReference(arena, .{ .repo = url }, &diag);
    try std.testing.expectEqualStrings("o/r", resolved.repo);
    try std.testing.expectEqualStrings("m-Q8_0.gguf", resolved.file.?);
    try std.testing.expectEqualStrings("v2", resolved.revision.?);
    const same = try fromReference(arena, .{ .repo = url, .file = "m-Q8_0.gguf" }, &diag);
    try std.testing.expectEqualStrings("m-Q8_0.gguf", same.file.?);
    try std.testing.expectError(error.ConflictingOptions, fromReference(arena, .{ .repo = url, .revision = "main" }, &diag));
    const name = try fromReference(arena, .{ .repo = "qwen4-35b-a3b" }, &diag);
    try std.testing.expectEqualStrings("qwen4-35b-a3b", name.repo);
    try std.testing.expectError(error.NotAModelRepository, fromReference(arena, .{ .repo = "https://hf.co/spaces/o/r" }, &diag));
}

test "the card line and the safetensors verdict say what the Hub lists" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const card: hf.Card = .{ .pipeline_tag = "text-generation", .library_name = "transformers", .architectures = &.{"Qwen3ForCausalLM"}, .model_type = "qwen3" };
    try std.testing.expectEqualStrings("text-generation · transformers · Qwen3ForCausalLM (qwen3)", (try cardText(arena, card)).?);
    try std.testing.expect(try cardText(arena, .{}) == null);
    const text = try safetensorsVerdict(arena, card);
    try std.testing.expect(std.mem.indexOf(u8, text.reason, "look for a GGUF") != null);
    const video = try safetensorsVerdict(arena, .{ .library_name = "minimax-h3" });
    try std.testing.expect(std.mem.indexOf(u8, video.reason, "listed by the Hub as minimax-h3") != null);
}

/// `inspect` of a safetensors checkpoint, from the Hub's listing at the
/// pinned commit: supported when the weights (and the files of its own
/// repository pulled with them) carry the index's digests.
fn checkpointReport(arena: Allocator, a: *const catalog.Artifact, remote: *const hf.Catalog) !InspectReport {
    const main_file = a.main();
    const weights = for (remote.files) |f| {
        if (std.mem.eql(u8, f.name, main_file.path)) break f;
    } else return error.FileNotFound;
    const digest = try hexOrNull(arena, weights.sha256) orelse "";
    var verdict: Verdict = .{ .status = .supported, .catalog = a.name, .role = .main, .reason = try arena.print("pinned by the index: a {s} checkpoint (safetensors, {s}) that `{s}` runs; `nuclis model pull {s}` fetches it with its support files{s}", .{ catalog.kindName(a.kind), a.quantization, catalog.command(a.kind), a.name, if (a.companion(.codec) != null) " and its codec" else "" }) };
    var mismatch: ?[]const u8 = if (!std.mem.eql(u8, digest, main_file.sha256)) main_file.path else null;
    for (a.files[1..]) |*c| if (c.repo == null) for (remote.files) |f| if (std.mem.eql(u8, f.name, c.path)) {
        if (!std.mem.eql(u8, try hexOrNull(arena, f.sha256) orelse "", c.sha256)) mismatch = c.path;
    };
    if (mismatch) |file| verdict = .{ .status = .not_runnable, .reason = try arena.print("{s}: the Hub's digest at the pinned commit is not the index's; the index entry needs updating", .{file}) };
    return finish(.{
        .name = a.name,
        .repo = a.repo,
        .file = main_file.path,
        .requested_revision = a.revision,
        .revision = try arena.dupe(u8, &remote.revision),
        .size = weights.size,
        .sha256 = digest,
    }, 0, 0, null, verdict);
}

/// The production range reader: one `readRange` per window, bytes owned by
/// the client's allocator (the `gpa` `inspectDirectory` frees with).
const HubRange = struct {
    client: hf.Client,
    request: hf.Request,
    fn read(self: *HubRange, start: u64, count: usize) ![]u8 {
        return self.client.readRange(self.request, start, count);
    }
};

const RemoteShard = struct {
    file: []const u8,
    size: u64,
    sha256: []const u8,
};

const HubShardReaders = struct {
    client: hf.Client,
    request: hf.Request,
    fn readerFor(self: *HubShardReaders, index: usize, file: []const u8) HubRange {
        _ = index;
        var req = self.request;
        req.filename = file;
        return .{ .client = self.client, .request = req };
    }
};

/// Fetches the head of the file in `max_range_bytes` steps until the
/// directory parses or is rejected, then judges it. `reader` has
/// `fn read(self, start: u64, count: usize) ![]u8` returning bytes owned
/// by `gpa` (possibly fewer than `count`, never none); production wraps
/// `readRange`, the tests a byte slice. Every string of the report lives
/// in `arena`.
/// A GGUF directory read from the head of a remote file: the parsed
/// document, the bytes read (owned by `gpa`), and the requests made.
const Head = struct {
    doc: inference.gguf.Document,
    bytes: std.ArrayList(u8),
    requests: usize,
    fn deinit(self: *Head, gpa: Allocator) void {
        self.doc.deinit();
        self.bytes.deinit(gpa);
    }
};

/// Fetches the head of the file in `max_range_bytes` steps until the
/// directory parses. A parse error passes through with `rejection` filled
/// and `head` holding what was read, for the caller to judge.
fn fetchHead(gpa: Allocator, reader: anytype, file: []const u8, size: u64, head: *std.ArrayList(u8), requests: *usize, rejection: *inference.gguf.Rejection, diag: *config.Diagnostic) !inference.gguf.Document {
    const limit: u64 = @min(size, max_inspect_bytes);
    while (true) {
        var fixed: std.Io.Reader = .fixed(head.items);
        rejection.* = .{};
        if (inference.gguf.parseDiagnosed(gpa, &fixed, size, .{}, rejection)) |parsed| return parsed else |err| switch (err) {
            error.EndOfStream => {
                if (head.items.len >= limit) {
                    diag.set("{s}: the directory does not end within the first {d} bytes; not a GGUF nuclis reads", .{ file, limit });
                    return error.DirectoryTooLarge;
                }
                const count: usize = @intCast(@min(hf.max_range_bytes, limit - head.items.len));
                const chunk = try reader.read(head.items.len, count);
                defer gpa.free(chunk);
                if (chunk.len == 0) return error.UnexpectedEndOfFile;
                try head.appendSlice(gpa, chunk);
                requests.* += 1;
            },
            else => return err,
        }
    }
}

fn inspectDirectory(arena: Allocator, gpa: Allocator, reader: anytype, id: Identity, detail: inspection.Detail, against: ?Reference, diag: *config.Diagnostic) !InspectReport {
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    var requests: usize = 0;
    var rejection: inference.gguf.Rejection = .{};
    var doc = fetchHead(gpa, reader, id.file, id.size, &head, &requests, &rejection, diag) catch |err| switch (err) {
        error.UnsupportedTensorType, error.InvalidShape, error.Overflow => {
            const tensor = rejection.tensor() orelse {
                diag.set("{s}: not a GGUF nuclis reads ({s})", .{ id.file, @errorName(err) });
                return error.InvalidGguf;
            };
            const encoding = try encodingLabel(arena, rejection.encoding_id.?);
            const reason = if (err == error.UnsupportedTensorType)
                try arena.print("tensor {s} uses encoding {s}, which nuclis does not store", .{ tensor, encoding })
            else
                try arena.print("tensor {s} has a shape encoding {s} cannot store", .{ tensor, encoding });
            return finish(id, head.items.len, requests, null, .{ .status = .not_runnable, .reason = reason, .tensor = try arena.dupe(u8, tensor), .encoding = encoding });
        },
        error.DirectoryTooLarge, error.UnexpectedEndOfFile, error.OutOfMemory => return err,
        else => {
            if (diag.len == 0) diag.set("{s}: not a GGUF nuclis reads ({s})", .{ id.file, @errorName(err) });
            return error.InvalidGguf;
        },
    };
    defer doc.deinit();
    // The snapshot borrows the document's strings; the report outlives it.
    var snapshot = try inspection.snapshot(doc, try arena.print("{s}/{s}", .{ id.repo, id.file }), try arena.alloc(inspection.EncodingCount, 32));
    if (snapshot.architecture) |a| snapshot.architecture = try arena.dupe(u8, a);
    if (snapshot.name) |n| snapshot.name = try arena.dupe(u8, n);
    if (detail.metadata) snapshot.metadata = try inspection.metadataRows(arena, doc, head.items);
    if (detail.tensors) snapshot.tensors = try inspection.tensorRows(arena, doc);
    if (wantsExtras(detail)) {
        const x = try extrasFor(arena, try compare.fromGguf(arena, doc), snapshot.tensor_bytes, detail, against, diag);
        snapshot.layout = x.layout;
        snapshot.memory = x.memory;
        snapshot.against = x.against;
    }
    var report = finish(id, head.items.len, requests, snapshot, try judge(arena, gpa, &doc, id));
    if (detail.tensor) |name| {
        const tensor = inspection.findTensor(doc, name) orelse {
            diag.set("{s}: no tensor named {s} (names match in full; --tensors lists them)", .{ id.file, name });
            return error.TensorNotFound;
        };
        // The first row only, read past the directory in range requests.
        const start = try std.math.add(u64, doc.data_offset, tensor.offset);
        const count: usize = @intCast(inspection.firstRowBytes(tensor));
        if (start > id.size or count > id.size - start) return error.UnexpectedEndOfFile;
        const row = try arena.alloc(u8, count);
        var filled: usize = 0;
        while (filled < count) {
            const chunk = try reader.read(start + filled, @min(count - filled, hf.max_range_bytes));
            defer gpa.free(chunk);
            if (chunk.len == 0) return error.UnexpectedEndOfFile;
            const n = @min(chunk.len, count - filled);
            @memcpy(row[filled..][0..n], chunk[0..n]);
            filled += n;
            requests += 1;
        }
        report.requests = requests;
        report.tensor = try inspection.ggufPeek(arena, doc, tensor, row);
    }
    return report;
}

/// Inspects a multi-shard GGUF set remotely (header-only per shard), validates
/// the set through `gguf.Set`, renders the `SHARDS` table and `SHARD` column,
/// and judges the merged set.
fn inspectDirectorySet(
    arena: Allocator,
    gpa: Allocator,
    readers: anytype,
    shards: []const RemoteShard,
    id: Identity,
    detail: inspection.Detail,
    against: ?Reference,
    diag: *config.Diagnostic,
) !InspectReport {
    const docs = try gpa.alloc(inference.gguf.Document, shards.len);
    var parsed: usize = 0;
    defer {
        for (docs[0..parsed]) |*d| d.deinit();
        gpa.free(docs);
    }
    const paths = try arena.alloc([]const u8, shards.len);
    var head0: std.ArrayList(u8) = .empty;
    defer head0.deinit(gpa);
    var bytes_read: u64 = 0;
    var requests: usize = 0;

    for (shards, 0..) |shard, i| {
        var r = readers.readerFor(i, shard.file);
        var head: std.ArrayList(u8) = .empty;
        defer head.deinit(gpa);
        var rejection: inference.gguf.Rejection = .{};
        const doc = fetchHead(gpa, &r, shard.file, shard.size, &head, &requests, &rejection, diag) catch |err| switch (err) {
            error.UnsupportedTensorType, error.InvalidShape, error.Overflow => {
                bytes_read += head.items.len;
                const tensor = rejection.tensor() orelse {
                    diag.set("{s}: not a GGUF nuclis reads ({s})", .{ shard.file, @errorName(err) });
                    return error.InvalidGguf;
                };
                const encoding = try encodingLabel(arena, rejection.encoding_id.?);
                const reason = if (err == error.UnsupportedTensorType)
                    try arena.print("tensor {s} uses encoding {s}, which nuclis does not store", .{ tensor, encoding })
                else
                    try arena.print("tensor {s} has a shape encoding {s} cannot store", .{ tensor, encoding });
                return finish(id, bytes_read, requests, null, .{ .status = .not_runnable, .reason = reason, .tensor = try arena.dupe(u8, tensor), .encoding = encoding });
            },
            error.DirectoryTooLarge, error.UnexpectedEndOfFile, error.OutOfMemory => return err,
            else => {
                if (diag.len == 0) diag.set("{s}: not a GGUF nuclis reads ({s})", .{ shard.file, @errorName(err) });
                return error.InvalidGguf;
            },
        };
        bytes_read += head.items.len;
        if (i == 0) try head0.appendSlice(gpa, head.items);
        docs[i] = doc;
        parsed += 1;
        paths[i] = shard.file;
    }

    var set = inference.gguf.Set.initWithPaths(gpa, docs, paths, .{}) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            diag.set("{s}: shards do not form one valid GGUF set ({s})", .{ id.file, @errorName(err) });
            return error.InvalidGguf;
        },
    };
    parsed = 0;
    defer set.deinit();

    var snapshot = try inspection.snapshotSet(arena, &set, try arena.print("{s}/{s}", .{ id.repo, id.file }), try arena.alloc(inspection.EncodingCount, 32));
    if (snapshot.architecture) |a| snapshot.architecture = try arena.dupe(u8, a);
    if (snapshot.name) |n| snapshot.name = try arena.dupe(u8, n);
    if (detail.metadata) snapshot.metadata = try inspection.metadataRows(arena, set.document, head0.items);
    if (detail.tensors) snapshot.tensors = try inspection.tensorRowsSet(arena, &set);
    if (wantsExtras(detail)) {
        const x = try extrasFor(arena, try compare.fromGguf(arena, set.document), snapshot.tensor_bytes, detail, against, diag);
        snapshot.layout = x.layout;
        snapshot.memory = x.memory;
        if (snapshot.memory) |*m| m.shards = @intCast(set.shards.len); // checked: `set.shards.len <= max_remote_shards`
        snapshot.against = x.against;
    }
    var report = finish(id, bytes_read, requests, snapshot, try judgeSet(arena, gpa, &set, id, shards));
    if (detail.tensor) |name| {
        const tensor = inspection.findTensor(set.document, name) orelse {
            diag.set("{s}: no tensor named {s} (names match in full; --tensors lists them)", .{ id.file, name });
            return error.TensorNotFound;
        };
        const shard = shards[tensor.shard];
        const data_offset = set.shards[tensor.shard].data_offset;
        const start = try std.math.add(u64, data_offset, tensor.offset);
        const count: usize = @intCast(inspection.firstRowBytes(tensor)); // checked: bounded by `peek_row_bytes` (1 MiB)
        if (start > shard.size or count > shard.size - start) return error.UnexpectedEndOfFile;
        const row = try arena.alloc(u8, count);
        var r = readers.readerFor(tensor.shard, shard.file);
        var filled: usize = 0;
        while (filled < count) {
            const chunk = try r.read(start + filled, @min(count - filled, hf.max_range_bytes));
            defer gpa.free(chunk);
            if (chunk.len == 0) return error.UnexpectedEndOfFile;
            const n = @min(chunk.len, count - filled);
            @memcpy(row[filled..][0..n], chunk[0..n]);
            filled += n;
            requests += 1;
        }
        report.bytes_read += count;
        report.requests = requests;
        report.tensor = try inspection.ggufPeekAt(arena, data_offset, tensor, row);
    }
    return report;
}

/// Judges a merged shard set: checks that every shard's digest matches the
/// catalogue's pinned main shards when the first shard matches an index entry.
fn judgeSet(arena: Allocator, gpa: Allocator, set: *const inference.gguf.Set, id: Identity, shards: []const RemoteShard) !Verdict {
    var set_id = id;
    if (catalog.findFile(id.repo, id.file)) |pinned| {
        const mains = pinned.artifact.mainFiles();
        var all_match = mains.len == shards.len;
        if (all_match) {
            for (mains, shards) |mf, sf| {
                if (!std.mem.eql(u8, catalog.Artifact.hubName(&mf), sf.file) or !std.mem.eql(u8, mf.sha256, sf.sha256)) {
                    all_match = false;
                    break;
                }
            }
        }
        if (!all_match) set_id.sha256 = "";
    }
    return judge(arena, gpa, &set.document, set_id);
}

fn finish(id: Identity, bytes_read: u64, requests: usize, directory: ?inspection.Snapshot, verdict: Verdict) InspectReport {
    return .{ .name = id.name, .repo = id.repo, .file = id.file, .requested_revision = id.requested_revision, .revision = id.revision, .size = id.size, .sha256 = id.sha256, .bytes_read = bytes_read, .requests = requests, .directory = directory, .verdict = verdict };
}

/// "Q4_K (id 12)", or "id 999" for a layout nuclis does not know.
fn encodingLabel(arena: Allocator, encoding_id: u32) ![]const u8 {
    if (inference.encoding.layout(encoding_id)) |layout| return arena.print("{s} (id {d})", .{ layout.name, encoding_id });
    return arena.print("id {d}", .{encoding_id});
}

/// The verdict on a parsed directory. Runnable needs an adapter for the
/// architecture, every tensor in its executable set, the adapter's
/// binding, and an executor for the family; supported adds the catalogue pinning the Hub's digest.
fn judge(arena: Allocator, gpa: Allocator, doc: *const inference.gguf.Document, id: Identity) !Verdict {
    const pinned = catalog.findFile(id.repo, id.file);
    const in_catalog = pinned != null and std.mem.eql(u8, pinned.?.file.sha256, id.sha256);
    const architecture = doc.string("general.architecture") orelse "";
    // A decision, embedding, or speech model's GGUF has no text adapter;
    // its own command opens it, and the pinned digest is the check.
    if (in_catalog and pinned.?.file.role == .main and pinned.?.artifact.kind != .generation) {
        const a = pinned.?.artifact;
        return .{ .status = .supported, .catalog = a.name, .role = .main, .reason = try arena.print("index entry {s}, run by `{s}` (architecture \"{s}\"); the Hub's digest at this commit equals the pinned one", .{ a.name, catalog.command(a.kind), architecture }) };
    }
    if (audio_catalog.isCohereTranscribe(doc)) {
        _ = inference.audio.cohere.bind(gpa, doc) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return .{ .status = .not_runnable, .reason = try arena.print("transcription model (architecture \"{s}\"); its binding rejects the file: {s}", .{ architecture, @errorName(err) }) },
        };
        return .{ .status = .runnable, .reason = try arena.print("transcription model (architecture \"{s}\"), run by `nuclis transcribe` on the CPU", .{architecture}) };
    }
    if (std.mem.eql(u8, architecture, inference.audio.parakeet.architecture)) {
        var refusal: inference.audio.parakeet.Refusal = .{};
        _ = inference.audio.parakeet.bindDiagnosed(gpa, doc, &refusal) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return .{ .status = .not_runnable, .reason = try arena.print("transcription model (architecture \"{s}\"); its binding rejects the file: {s}{s}{s}", .{ architecture, @errorName(err), if (refusal.name() != null) " at " else "", refusal.name() orelse "" }) },
        };
        return .{ .status = .runnable, .reason = try arena.print("transcription model (architecture \"{s}\", Nemotron 3.5 ASR), run by `nuclis transcribe`", .{architecture}) };
    }
    const adapter = inference.models.adapterFor(architecture) orelse {
        if (in_catalog and pinned.?.file.role != .main) return .{
            .status = .not_runnable,
            .catalog = pinned.?.artifact.name,
            .role = pinned.?.file.role,
            .reason = try arena.print("the {s} companion of index entry {s} (loaded for {s}, not by the text engine); architecture \"{s}\" has no adapter", .{ @tagName(pinned.?.file.role), pinned.?.artifact.name, pinned.?.file.used_for, architecture }),
        };
        return .{
            .status = .not_runnable,
            .reason = if (architecture.len == 0) "the file declares no general.architecture" else try arena.print("no adapter for architecture \"{s}\"; `--against <index name>` shows how it differs from a family nuclis runs", .{architecture}),
        };
    };
    for (doc.tensors) |tensor| if (!inference.models.registry.executableEncoding(adapter, tensor.encoding_id) and
        !inference.models.registry.unusedTensor(adapter, doc, tensor.name))
    {
        const encoding = try encodingLabel(arena, tensor.encoding_id);
        return .{
            .status = .not_runnable,
            .reason = try arena.print("tensor {s} uses encoding {s}, outside the {s} adapter's executable set", .{ tensor.name, encoding, @tagName(adapter) }),
            .tensor = try arena.dupe(u8, tensor.name),
            .encoding = encoding,
        };
    };
    const summary = inference.models.registry.validate(adapter, gpa, doc) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return .{ .status = .not_runnable, .reason = try arena.print("the {s} adapter rejects the file: {s}{s}", .{ @tagName(adapter), @errorName(err), try againstHint(arena, architecture) }) },
    };
    const layers = try arena.dupe(inference.models.LayerKind, summary.layer_kinds);
    for (layers) |*l| l.kind = try arena.dupe(u8, l.kind);
    const binding: Verdict.Binding = .{ .profile = try arena.dupe(u8, summary.profile), .layers = layers };
    const bound = try bindingText(arena, binding);
    if (!summary.inference_available) return .{
        .status = .not_runnable,
        .reason = try arena.print("the {s} adapter binds it, but no executor runs the architecture", .{@tagName(adapter)}),
    };
    if (in_catalog and pinned.?.file.role == .main) return .{
        .status = .supported,
        .catalog = pinned.?.artifact.name,
        .role = .main,
        .binding = binding,
        .reason = try arena.print("index entry {s}: the Hub's digest at this commit equals the pinned one, and the {s} adapter binds it ({s})", .{ pinned.?.artifact.name, @tagName(adapter), bound }),
    };
    return .{
        .status = .runnable,
        .binding = binding,
        .reason = if (pinned != null)
            try arena.print("the {s} adapter binds it ({s}); the index pins another digest for this file (entry {s})", .{ @tagName(adapter), bound, pinned.?.artifact.name })
        else
            try arena.print("the {s} adapter binds it ({s}); not in the index", .{ @tagName(adapter), bound }),
    };
}

fn renderInspect(arena: Allocator, out: *std.Io.Writer, report: InspectReport, json: bool, ui: kit.Ui) !void {
    if (json) {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2 }, out);
        return out.writeByte('\n');
    }
    try renderHeader(arena, out, ui, report.name, report.repo, if (std.mem.eql(u8, report.requested_revision, report.revision)) null else report.requested_revision, report.revision);
    var lead: std.ArrayList(kit.blocks.Field) = .empty;
    try lead.append(arena, .{ .key = "File", .value = try kit.text.clean(arena, report.file), .role = .id });
    try lead.append(arena, .{ .key = "SHA256", .value = report.sha256, .role = .muted });
    if (try cardText(arena, report.card)) |card| try lead.append(arena, .{ .key = "Hub", .value = card });
    if (report.directory) |directory| {
        try directory.renderText(arena, out, ui, lead.items);
    } else if (report.safetensors) |headers| {
        try headers.renderText(arena, out, ui, lead.items);
    } else {
        try lead.append(arena, .{ .key = "Size", .value = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(report.size)}) });
        try kit.blocks.detail(out, ui, &.{.{ .fields = lead.items }});
    }
    if (report.config) |rows| {
        var fields: std.ArrayList(kit.blocks.Field) = .empty;
        for (rows) |r| try fields.append(arena, .{ .key = try kit.text.clean(arena, r.key), .value = try kit.text.clean(arena, r.value) });
        if (report.config_omitted > 0) try fields.append(arena, .{ .key = "…", .value = try arena.print("{d} more values (nested deeper, or past {d})", .{ report.config_omitted, inspection.max_config_rows }), .role = .muted });
        try out.print("\n{s}config.json{s}\n", .{ ui.on(.muted), ui.off(.muted) });
        try kit.blocks.detail(out, ui, &.{.{ .fields = fields.items }});
    }
    if (report.tensor) |peek| {
        try out.writeByte('\n');
        try peek.render(arena, out, false, ui);
    }
    try out.writeByte('\n');
    const status: kit.style.Status, const word: []const u8 = switch (report.verdict.status) {
        .supported => .{ .ok, "supported" },
        .runnable => .{ .ok, "runnable" },
        .not_runnable => .{ .failed, "not runnable" },
    };
    try out.print("{s}{s} {s}{s}  {s}\n", .{ ui.on(status.role()), status.glyph(ui.glyphs), word, ui.off(status.role()), try kit.text.clean(arena, report.verdict.reason) });
    const read = if (report.safetensors != null)
        (if (report.tensor != null) "headers and one tensor's values read" else "headers read")
    else if (report.tensor != null) "directory and one tensor row read" else "directory read";
    const weights = if (report.tensor != null) "" else "; no weights downloaded";
    try out.print("{s}{s}: {f} in {f}{s}{s}\n", .{ ui.on(.muted), read, kit.values.size(report.bytes_read), kit.values.count(report.requests, "request"), weights, ui.off(.muted) });
}

test "--json progress: a line per phase, downloads at most every 250 ms and at the file's end" {
    const io = std.testing.io;
    const t0: std.Io.Timestamp = .now(io, .awake);
    var d: Display = .{ .io = io, .started = t0, .json = true, .file = "model.safetensors", .index = 1, .count = 3, .file_size = 100, .done = 40, .total = 200 };
    const resolving = d.progress(.{ .phase = .resolving }, t0).?;
    try std.testing.expectEqualStrings("resolving", resolving.event);
    d.last_phase = .resolving;
    const first = d.progress(.{ .phase = .downloading, .file_completed = 10, .file_total = 100 }, t0).?;
    try std.testing.expectEqual(@as(u64, 10), first.done);
    try std.testing.expectEqual(@as(u64, 50), first.pull_done);
    try std.testing.expectEqual(@as(u64, 200), first.pull_size);
    d.last_phase = .downloading;
    // Within 250 ms of the last line: nothing, unless the file is done.
    const soon = t0.addDuration(.fromMilliseconds(100));
    try std.testing.expect(d.progress(.{ .phase = .downloading, .file_completed = 20, .file_total = 100 }, soon) == null);
    try std.testing.expectEqual(@as(u64, 100), d.progress(.{ .phase = .downloading, .file_completed = 100, .file_total = 100 }, soon).?.done);
    const later = t0.addDuration(.fromMilliseconds(400));
    try std.testing.expect(d.progress(.{ .phase = .downloading, .file_completed = 60, .file_total = 100 }, later) != null);
    const reused = d.progress(.{ .phase = .verifying, .reused = true }, later).?;
    try std.testing.expectEqualStrings("reused", reused.event);
    try std.testing.expectEqual(@as(u64, 100), reused.done);
    // A file continued from a kept partial starts with its bytes as done.
    d.last_phase = .verifying;
    const resumed = d.progress(.{ .phase = .downloading, .file_completed = 30, .resumed_bytes = 30, .file_total = 100 }, later).?;
    try std.testing.expectEqualStrings("resuming", resumed.event);
    try std.testing.expectEqual(@as(u64, 30), resumed.done);
    d.last_phase = .downloading;
    const after = later.addDuration(.fromMilliseconds(400));
    try std.testing.expectEqualStrings("downloading", d.progress(.{ .phase = .downloading, .file_completed = 40, .resumed_bytes = 30, .file_total = 100 }, after).?.event);
    // One line of JSON each.
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try std.json.Stringify.value(reused, .{}, &out.writer);
    try std.testing.expectEqualStrings("{\"event\":\"reused\",\"file\":\"model.safetensors\",\"index\":1,\"count\":3,\"done\":100,\"size\":100,\"pull_done\":140,\"pull_size\":200}", out.written());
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

test "selection and pull reports render the same values in both forms" {
    const alloc = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    const selection: SelectionReport = .{ .repo = "a/b", .revision = "0123456789abcdef0123456789abcdef01234567", .selection_required = &.{ .{ .name = "Q4.gguf", .size = 4 }, .{ .name = "MTP/mtp.gguf", .size = 2 } } };
    try renderSelection(arena, &out.writer, selection, false, .plain);
    try std.testing.expectEqualStrings(
        \\◆ a/b @ 0123456789ab
        \\
        \\FILE          SIZE
        \\Q4.gguf        4 B
        \\MTP/mtp.gguf   2 B
        \\
        \\
    , out.written());
    out.clearRetainingCapacity();
    try renderSelection(arena, &out.writer, selection, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 2), parsed.value.object.get("selection_required").?.array.items.len);
    try std.testing.expectEqualStrings(selection.revision, parsed.value.object.get("revision").?.string);
    out.clearRetainingCapacity();
    const pulled: PullReport = .{ .name = null, .repo = "a/b", .requested_revision = "main", .revision = selection.revision, .files = &.{.{ .path = "/m/a/b/Q4.gguf", .size = 4, .sha256 = "ab", .transport = "verified_local", .role = .main, .sidecar = "/m/a/b/Q4.gguf.nuclis.json" }} };
    try renderPull(arena, &out.writer, pulled, false, .plain, "/m", false);
    try std.testing.expectEqualStrings(
        \\FILE     ROLE  SIZE  SHA256  STATUS
        \\Q4.gguf  main   4 B  ab      ✓ verified
        \\
    , out.written());
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "registered") == null);
    out.clearRetainingCapacity();
    var named = pulled;
    named.registered = .{ .name = "q", .config = "/r/nuclis.json" };
    try renderPull(arena, &out.writer, named, false, .plain, "/m", false);
    try std.testing.expect(std.mem.endsWith(u8, out.written(), "\n✓ registered q  in /r/nuclis.json\n→ nuclis config set engine.model q makes it the default\n"));
    // The live lines on the same terminal showed the files: only the entry follows.
    out.clearRetainingCapacity();
    try renderPull(arena, &out.writer, named, false, .plain, "/m", true);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "\n✓ registered q"));
    out.clearRetainingCapacity();
    try renderPull(arena, &out.writer, pulled, true, .plain, "/m", false);
    const parsed_pull = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed_pull.deinit();
    try std.testing.expectEqualStrings("main", parsed_pull.value.object.get("files").?.array.items[0].object.get("role").?.string);
}

test "a registry entry outside the index shows its GGUF header's family and quantization" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // A header with no tensors: the architecture and `general.file_type` (2, Q4_0).
    var header: std.Io.Writer.Allocating = .init(arena);
    const w = &header.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little);
    try w.writeInt(u64, 2, .little);
    try writeGgufString(w, "general.architecture");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, "gemma4");
    try writeGgufString(w, "general.file_type");
    try w.writeInt(u32, 4, .little);
    try w.writeInt(u32, 2, .little);
    try w.splatByteAll(0, 64);
    const dir = "models/acme/Gemma-GGUF/";
    try tmp.dir.createDirPath(io, dir);
    // Its name says Q4_K_M; the header says Q4_0, and the header wins.
    try tmp.dir.writeFile(io, .{ .sub_path = dir ++ "Gemma-Custom-Q4_K_M.gguf", .data = header.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = dir ++ "Broken-Q8_0.gguf", .data = "GGUFxxxx" });
    const entries = [_]config.NamedModel{
        .{ .name = "custom", .entry = .{ .repo = "acme/Gemma-GGUF", .file = "Gemma-Custom-Q4_K_M.gguf" } },
        .{ .name = "broken", .entry = .{ .repo = "acme/Gemma-GGUF", .file = "Broken-Q8_0.gguf", .profile = .gemma4 } },
    };
    const listing = try list(arena, io, root, .{ .entries = &entries }, null);
    const offered = try runnableModels(arena, listing, .{ .entries = &entries });
    try std.testing.expectEqual(@as(usize, 2), offered.len);
    try std.testing.expectEqualStrings("custom", offered[0].name);
    const expected = try arena.print("gemma4 · Q4_0 · {f}", .{kit.values.size(header.written().len)});
    try std.testing.expectEqualStrings(expected, offered[0].detail);
    // A header that does not parse leaves the file's name.
    try std.testing.expectEqualStrings("broken", offered[1].name);
    try std.testing.expectEqualStrings("Broken-Q8_0.gguf", offered[1].detail);
    try std.testing.expectEqualStrings("Q4_0", fileTypeName(2).?);
    try std.testing.expect(fileTypeName(141) == null);
}

test "ls lists a Nemotron ASR checkpoint directory as not runnable" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const repo = "me/ears";
    const base = "models/" ++ repo ++ "/";
    try plant(arena, io, tmp.dir, base ++ "model.safetensors", repo, .main);
    try plant(arena, io, tmp.dir, base ++ "config.json", repo, .support);
    try tmp.dir.writeFile(io, .{ .sub_path = base ++ "config.json", .data = "{\"model_type\":\"nemotron3_5_asr\"}" });
    const listing = try list(arena, io, root, .{}, null);
    try std.testing.expectEqual(@as(usize, 1), listing.installed.len);
    try std.testing.expect(listing.installed[0].kind == null and !listing.installed[0].runnable);
}

test "another parakeet file is listed as not runnable and not registered, its refused key named" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    try tmp.dir.createDirPath(io, "models/me/ears");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/me/ears/ears.gguf", .data = try audio_catalog.testHeader(arena, "parakeet", &.{}) });
    const row = (try list(arena, io, root, .{}, null)).installed[0];
    try std.testing.expect(row.kind == null and !row.runnable);
    const named = for (row.warnings) |w| {
        if (std.mem.indexOf(u8, w, "MissingMetadata at stt.") != null) break true;
    } else false;
    try std.testing.expect(named);

    var doc = try inference.audio.parakeet.inventoryDocument(gpa);
    defer doc.deinit();
    var diag: config.Diagnostic = .{};
    try std.testing.expectEqual(catalog.ModelKind.transcription, (try audioFile(gpa, &doc, "ears.gguf", &diag)).?);
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, "stt.parakeet.head_kind")) {
        entry.value = .{ .string = "tdt" };
    };
    try std.testing.expectError(error.NotRunnable, audioFile(gpa, &doc, "ears.gguf", &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "stt.parakeet.head_kind") != null);
}

test "ls lists what is installed, grouped by kind, with the index one flag away" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Absent directory: nothing installed, the whole index available, nothing created.
    const empty = try list(arena, io, root, .{}, null);
    try std.testing.expectEqual(@as(usize, 0), empty.installed.len);
    try std.testing.expectEqual(catalog.artifacts.len, empty.index.len);
    var listed: usize = 0;
    for (&catalog.artifacts) |*a| listed += @intFromBool(a.listed(false));
    try std.testing.expectEqual(listed, empty.available);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models", .{}));
    const inkling = catalog.find("inkling-2-mini").?;
    const i = "models/unsloth/Inkling-2-Mini-GGUF/";
    try tmp.dir.createDirPath(io, i);
    try tmp.dir.createDirPath(io, "models/unsloth/Repo-GGUF/MTP");
    try tmp.dir.createDirPath(io, "models/other/Loose-GGUF");
    try tmp.dir.createDirPath(io, "models/qwen");
    // The pinned main file with a matching sidecar, the projector with a
    // wrong one, the DSpark drafter placed by hand (no sidecar).
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "Inkling-2-Mini-UD-Q4_K_XL.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, i ++ "Inkling-2-Mini-UD-Q4_K_XL.gguf.nuclis.json", .{ .repo = inkling.repo, .file = inkling.main().path, .revision = inkling.revision, .sha256 = inkling.main().sha256, .size = inkling.main().size, .role = .main, .artifact = inkling.name, .downloaded_at = "2026-09-11T00:00:00Z", .nuclis_version = version });
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "mmproj-F16.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, i ++ "mmproj-F16.gguf.nuclis.json", .{ .repo = inkling.repo, .file = "mmproj-F16.gguf", .revision = inkling.revision, .sha256 = "0000000000000000000000000000000000000000000000000000000000000000", .size = 4, .role = .mmproj, .downloaded_at = "2026-09-11T00:00:00Z", .nuclis_version = version });
    try tmp.dir.writeFile(io, .{ .sub_path = i ++ "dspark-Inkling-2-Mini-Q8_0.gguf", .data = "GGUF" });
    // Outside the index: a main file with a sidecar and its drafter beside
    // it, a loose file, a safetensors set of no known layout, two above the layout.
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/Repo-Q4.gguf", .data = "GGUFxxxx" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/README.md", .data = "not listed" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/unsloth/Repo-GGUF/MTP/mtp-Repo.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/other/Loose-GGUF/Loose-Q8_0.gguf", .data = "GGUF" });
    try tmp.dir.createDirPath(io, "models/acme/encoder/tokenizer");
    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/encoder/model.safetensors", .data = "\x02\x00\x00\x00\x00\x00\x00\x00{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/acme/encoder/tokenizer/tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/qwen/old-layout.gguf", .data = "GGUF" });
    try tmp.dir.writeFile(io, .{ .sub_path = "models/stray.gguf", .data = "GGUF" });
    try writeSidecar(arena, io, tmp.dir, "models/unsloth/Repo-GGUF/Repo-Q4.gguf.nuclis.json", .{
        .repo = "unsloth/Repo-GGUF",
        .file = "Repo-Q4.gguf",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .sha256 = "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529",
        .size = 8,
        .role = .main,
        .downloaded_at = "2026-09-11T00:00:00Z",
        .nuclis_version = version,
    });
    // The registry: an entry naming the other repository's file with a
    // forced profile, the index's own name, a second name for the index
    // file, one whose file is absent, and a path.
    const entries = [_]config.NamedModel{
        .{ .name = "repo", .entry = .{ .repo = "unsloth/Repo-GGUF", .file = "Repo-Q4.gguf", .profile = .gemma4 } },
        .{ .name = "inkling-2-mini", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } },
        .{ .name = "big", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } },
        .{ .name = "gone", .entry = .{ .repo = "unsloth/Gone-GGUF", .file = "gone.gguf" } },
        .{ .name = "local", .entry = .{ .path = "other/Loose-GGUF/Loose-Q8_0.gguf" } },
    };
    const listing = try list(arena, io, root, .{ .entries = &entries }, "inkling-2-mini");
    // Chat first, in name order (the registry names the files outside the
    // index), then what nothing says runs.
    try std.testing.expectEqual(@as(usize, 4), listing.installed.len);
    const names = [_][]const u8{ "inkling-2-mini", "local", "repo", "acme/encoder" };
    for (names, listing.installed) |name, row| try std.testing.expectEqualStrings(name, row.name);
    const row = listing.find("inkling-2-mini").?;
    try std.testing.expect(row.configured and row.kind == .generation and row.artifact != null);
    try std.testing.expectEqualStrings("big", row.registered.?.name);
    try std.testing.expectEqual(@as(usize, 3), row.files.len);
    try std.testing.expectEqual(catalog.Status.present, row.files[0].status);
    try std.testing.expectEqual(Role.mmproj, row.files[1].role);
    try std.testing.expectEqual(catalog.Status.mismatch, row.files[1].status);
    try std.testing.expectEqualStrings("dspark", row.files[2].variant.?);
    try std.testing.expectEqualStrings("unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf", row.files[2].path);
    try std.testing.expectEqual(catalog.Status.unverified, row.files[2].status);
    try std.testing.expectEqual(@as(u64, 12), row.size);
    const repo = listing.find("repo").?;
    try std.testing.expect(repo.artifact == null and repo.kind == .generation);
    try std.testing.expectEqual(.gemma4, repo.registered.?.profile.?);
    // A drafter beside a main file outside the index is its companion.
    try std.testing.expectEqual(@as(usize, 2), repo.files.len);
    try std.testing.expectEqual(Role.draft, repo.files[1].role);
    try std.testing.expectEqualStrings("0123456789abcdef0123456789abcdef01234567", repo.files[0].revision.?);
    const other = listing.find("acme/encoder").?;
    try std.testing.expect(other.kind == null and !other.runnable);
    try std.testing.expectEqual(@as(usize, 1), listing.missing.len);
    try std.testing.expectEqualStrings("gone", listing.missing[0].name);
    try std.testing.expectEqualStrings("unsloth/Gone-GGUF/gone.gguf", listing.missing[0].path);
    try std.testing.expectEqual(@as(usize, 2), listing.outside_layout);
    // Every model file without a sidecar, the index's hand-placed drafter included.
    try std.testing.expectEqual(@as(usize, 4), listing.without_sidecar.len);
    try std.testing.expectEqual(listed - 1, listing.available);
    // What `/model` offers: the entries whose file is present, in the file's
    // order, then index names no entry shadows (none here: the one present
    // index model is registered under its own name too).
    const offered = try runnableModels(arena, listing, .{ .entries = &entries });
    try std.testing.expectEqual(@as(usize, 4), offered.len);
    try std.testing.expectEqualStrings("repo", offered[0].name);
    try std.testing.expectEqualStrings("Repo-Q4.gguf", offered[0].detail);
    try std.testing.expectEqualStrings("inkling-2-mini", offered[1].name);
    try std.testing.expectEqualStrings("inkling2_loop · UD-Q4_K_XL · 12 B", offered[1].detail);
    try std.testing.expectEqualStrings("big", offered[2].name);
    try std.testing.expectEqualStrings("local", offered[3].name);
    // Without the registry, the present index model is offered by name.
    const bare = try runnableModels(arena, try list(arena, io, root, .{}, null), .{});
    try std.testing.expectEqual(@as(usize, 1), bare.len);
    try std.testing.expectEqualStrings("inkling-2-mini", bare[0].name);
    // An embedding entry is never offered to the text engine.
    const embedding_only = [_]config.NamedModel{.{ .name = "vectors", .entry = .{ .kind = .embedding, .path = "unsloth/Repo-GGUF/Repo-Q4.gguf" } }};
    const without = try runnableModels(arena, try list(arena, io, root, .{ .entries = &embedding_only }, null), .{ .entries = &embedding_only });
    try std.testing.expectEqual(@as(usize, 1), without.len);
    try std.testing.expectEqualStrings("inkling-2-mini", without[0].name);

    var out: std.Io.Writer.Allocating = .init(alloc);
    defer out.deinit();
    try listing.render(arena, &out.writer, .{}, false, .plain);
    const text = out.written();
    try std.testing.expect(std.mem.startsWith(u8, text, "◆ "));
    try std.testing.expect(std.mem.indexOf(u8, text, "/models · 4 models · 38 B\n\nNAME            KIND   QUANT        SIZE  COMPANIONS            STATUS          NOTE\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\ninkling-2-mini  chat   UD-Q4_K_XL   12 B  mmproj, draft dspark  ✗ mismatch      engine.model, registered as big\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nrepo            chat   Q4           12 B  draft                 ▲ not runnable  not in the catalogue\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nacme/encoder    other  safetensors  10 B                        ▲ not runnable  not in the catalogue\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "mmproj-F16.gguf: its sidecar records other content than the index pins") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\nRegistry entries without a file\n  NAME  PATH\n  gone  unsloth/Gone-GGUF/gone.gguf\n→ nuclis config sync --prune removes them\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\n▲ 4 files without a sidecar\n→ nuclis model adopt <path> verifies one and writes it\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\n▲ 2 model files outside the <owner>/<repo>/ layout, not listed\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, text, "\n→ 8 more in the catalogue: nuclis model ls --available\n"));
    // No digest without -l; with it, 12 characters of each and the defaults.
    try std.testing.expect(std.mem.indexOf(u8, text, "e64276656f07") == null);
    out.clearRetainingCapacity();
    try listing.render(arena, &out.writer, .{ .long = true }, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\ninkling-2-mini chat · UD-Q4_K_XL · 12 B  ✗ mismatch  engine.model, registered as big\n  the flagship: a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter\n  ROLE          SIZE  COMMIT        SHA256        STATUS        PATH\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  main           4 B  8078d149286e  e64276656f07  ✓ verified    unsloth/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-Q4_K_XL.gguf\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  draft dspark   4 B  --            --            ▲ unverified  unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n  Runs with  speculative on (length 3), think medium, thinking budget 2048, profile inkling2\n") != null);
    out.clearRetainingCapacity();
    try listing.render(arena, &out.writer, .{}, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 8), parsed.value.object.get("schema_version").?.integer);
    const rows = parsed.value.object.get("installed").?.array.items;
    try std.testing.expectEqualStrings("inkling-2-mini", rows[0].object.get("name").?.string);
    try std.testing.expectEqualStrings("default", rows[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("verified", rows[0].object.get("support").?.string);
    try std.testing.expect(rows[0].object.get("legacy") == null);
    // `configured` is engine.model naming it; `role` is the catalogue's.
    try std.testing.expect(rows[0].object.get("configured").?.bool and rows[0].object.get("default") == null);
    // The JSON keeps whole digests.
    try std.testing.expectEqualStrings(inkling.main().sha256, rows[0].object.get("files").?.array.items[0].object.get("sha256").?.string);
    try std.testing.expectEqualStrings("gone", parsed.value.object.get("missing").?.array.items[0].object.get("name").?.string);

    // The index view: grouped by kind, each kind's default first, installed
    // ones marked, archived ones behind --all; SUPPORT marks a preview.
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true }, false, &out.writer, .plain);
    const view = out.written();
    try std.testing.expect(std.mem.startsWith(u8, view, "◆ the catalogue · 9 entries, pinned and verified by name\n\nNAME   "));
    try std.testing.expect(std.mem.indexOf(u8, view, "\ninkling-2-mini              chat           default  UD-Q4_K_XL  17.63 GB  ✓ installed\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, view, "\nlaya                        decision       default  F16         842.6 MB  – not pulled\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, view, "\ncohere-transcribe-2.0-nano  transcription  extra    Q8_0        527.8 MB  – not pulled\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, view, "laya-multilingual") == null);
    const order = [_][]const u8{ "\ninkling-2-mini ", "\ngemma-4-e4b-qat ", "\nqwen4-35b-a3b ", "\nqwen3-tts-1.7b-customvoice ", "\nnemotron-asr-0.6b ", "\nlaya ", "\nembeddinggemma-2 " };
    for (order[0 .. order.len - 1], order[1..]) |before, after| try std.testing.expect(std.mem.indexOf(u8, view, before).? < std.mem.indexOf(u8, view, after).?);
    try std.testing.expect(std.mem.indexOf(u8, view, "\n→ 5 archived entries hidden: nuclis model ls --available --all\n") != null);
    // With --all the archived rows join their kind after its default, marked.
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true, .all = true }, false, &out.writer, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "SUPPORT\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nlaya-multilingual           decision       extra    F16         643.8 MB  – not pulled  archived\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nlaya ").? < std.mem.indexOf(u8, out.written(), "\nlaya-multilingual ").?);
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true, .all = true, .long = true }, false, &out.writer, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "laya-multilingual") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "unsloth/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "  ✓ installed  default\n  the flagship: a looped mixture of experts, 24 blocks run as 48, with a DSpark drafter\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "  – not pulled  extra · archived\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "; fine-tuned from google/medgemma-2-E4B-it\n") != null);
    out.clearRetainingCapacity();
    try ls(alloc, io, root, .{}, null, .{ .available = true }, true, &out.writer, .plain);
    const index = try std.json.parseFromSlice(std.json.Value, alloc, out.written(), .{});
    defer index.deinit();
    try std.testing.expectEqual(@as(i64, 2), index.value.object.get("schema_version").?.integer);
    const artifacts = index.value.object.get("artifacts").?.array.items;
    try std.testing.expectEqual(listed, artifacts.len);
    try std.testing.expectEqualStrings("default", artifacts[0].object.get("role").?.string);
    try std.testing.expectEqualStrings("verified", artifacts[0].object.get("support").?.string);
    try std.testing.expect(artifacts[0].object.get("status") == null);
}

/// Test double for `readRange`: serves a directory image in `chunk`-sized
/// pieces so the assembly loop is exercised, and nothing past it (the
/// weights a real file would have).
const StubRange = struct {
    gpa: Allocator,
    bytes: []const u8,
    chunk: usize,
    requests: usize = 0,
    fn read(self: *StubRange, start: u64, count: usize) ![]u8 {
        self.requests += 1;
        const from: usize = @intCast(start);
        if (from >= self.bytes.len) return error.InvalidRange;
        const n = @min(count, @min(self.chunk, self.bytes.len - from));
        return self.gpa.dupe(u8, self.bytes[from .. from + n]);
    }
};

const Mutation = struct {
    architecture: ?[]const u8 = null,
    encoding: ?struct { tensor: []const u8, id: u32 } = null,
    rename: ?struct { tensor: []const u8, to: []const u8 } = null,
};

fn writeGgufString(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeInt(u64, text.len, .little);
    try w.writeAll(text);
}

/// Serializes a hydrated directory (the adapter's inventory fixture) back
/// into GGUF wire format, with an optional edit, so the inspection path is
/// tested on the real tensor set without a model download. The tokenizer's
/// arrays, whose values the fixture omits, keep their counts with empty
/// strings and zeros (the binding checks the vocabulary's count).
fn serializeDirectory(alloc: Allocator, doc: inference.gguf.Document, mutation: Mutation) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, doc.tensors.len, .little);
    try w.writeInt(u64, doc.metadata.len, .little);
    for (doc.metadata) |m| {
        try writeGgufString(w, m.key);
        try w.writeInt(u32, @backingInt(m.kind), .little);
        switch (m.value) {
            .unsigned => |n| try w.writeInt(u32, @intCast(n), .little),
            .signed => |n| try w.writeInt(i32, @intCast(n), .little),
            .float => |f| try w.writeInt(u32, @bitCast(@as(f32, @floatCast(f))), .little),
            .boolean => |b| try w.writeInt(u8, @intFromBool(b), .little),
            .string => |text| try writeGgufString(w, if (mutation.architecture != null and std.mem.eql(u8, m.key, "general.architecture")) mutation.architecture.? else text),
            .array => |array| {
                try w.writeInt(u32, @backingInt(array.element_type), .little);
                try w.writeInt(u64, array.count, .little);
                if (array.values) |values| {
                    for (values) |value| switch (array.element_type) {
                        .int32 => try w.writeInt(i32, @intCast(value.signed), .little),
                        .uint32 => try w.writeInt(u32, @intCast(value.unsigned), .little),
                        .boolean => try w.writeInt(u8, @intFromBool(value.boolean), .little),
                        else => return error.UnsupportedFixtureValue,
                    };
                } else switch (array.element_type) {
                    .string => for (0..@intCast(array.count)) |_| try w.writeInt(u64, 0, .little),
                    .int32 => for (0..@intCast(array.count)) |_| try w.writeInt(i32, 0, .little),
                    else => return error.UnsupportedFixtureValue,
                }
            },
        }
    }
    for (doc.tensors) |tensor| {
        try writeGgufString(w, if (mutation.rename != null and std.mem.eql(u8, tensor.name, mutation.rename.?.tensor)) mutation.rename.?.to else tensor.name);
        try w.writeInt(u32, @intCast(tensor.dimensions.len), .little);
        for (tensor.dimensions) |dim| try w.writeInt(u64, dim, .little);
        const id = if (mutation.encoding != null and std.mem.eql(u8, tensor.name, mutation.encoding.?.tensor)) mutation.encoding.?.id else tensor.encoding_id;
        try w.writeInt(u32, id, .little);
        try w.writeInt(u64, tensor.offset, .little);
    }
    return out.toOwnedSlice();
}

test "inspect knows Cohere Transcribe from its header and reports its binding" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var doc = try inference.audio.cohere.inventoryDocument(gpa);
    defer doc.deinit();
    const id: Identity = .{ .name = null, .repo = "handy-computer/cohere-transcribe-2.0-nano-gguf", .file = "other.gguf", .requested_revision = "main", .revision = "main", .size = doc.file_bytes, .sha256 = "" };
    const accepted = try judge(arena, gpa, &doc, id);
    try std.testing.expectEqual(.runnable, accepted.status);
    try std.testing.expect(std.mem.indexOf(u8, accepted.reason, "run by `nuclis transcribe`") != null);
    const tensor = @constCast(&doc.tensors[0]);
    tensor.name = "enc.pre_encode.conv.0.renamed";
    const rejected = try judge(arena, gpa, &doc, id);
    try std.testing.expectEqual(.not_runnable, rejected.status);
    try std.testing.expect(std.mem.indexOf(u8, rejected.reason, "MissingTensor") != null);
}

test "inspect knows Nemotron ASR's GGUF from its header and names the key its binding refuses" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var doc = try inference.audio.parakeet.inventoryDocument(gpa);
    defer doc.deinit();
    const id: Identity = .{ .name = null, .repo = "someone/other-gguf", .file = "other.gguf", .requested_revision = "main", .revision = "main", .size = doc.file_bytes, .sha256 = "" };
    const accepted = try judge(arena, gpa, &doc, id);
    try std.testing.expectEqual(.runnable, accepted.status);
    try std.testing.expect(std.mem.indexOf(u8, accepted.reason, "run by `nuclis transcribe`") != null);
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, "stt.parakeet.head_kind")) {
        entry.value = .{ .string = "tdt" };
    };
    const rejected = try judge(arena, gpa, &doc, id);
    try std.testing.expectEqual(.not_runnable, rejected.status);
    try std.testing.expect(std.mem.indexOf(u8, rejected.reason, "UnsupportedConfiguration at stt.parakeet.head_kind") != null);
}

fn inspectFixture(arena: Allocator, gpa: Allocator, mutation: Mutation, sha256: []const u8, chunk: usize) !InspectReport {
    var inventory = try inference.models.inkling2.inventoryDocument(gpa);
    defer inventory.deinit();
    const directory = try serializeDirectory(arena, inventory, mutation);
    var stub: StubRange = .{ .gpa = gpa, .bytes = directory, .chunk = chunk };
    var diag: config.Diagnostic = .{};
    const entry = catalog.find("inkling-2-mini").?;
    return inspectDirectory(arena, gpa, &stub, .{
        .name = null,
        .repo = entry.repo,
        .file = entry.main().path,
        .requested_revision = "main",
        .revision = entry.revision,
        // The weights would follow the aligned directory.
        .size = std.mem.alignForward(u64, directory.len, 32) + inventory.file_bytes,
        .sha256 = sha256,
    }, .{}, null, &diag);
}

test "--register knows a speech checkpoint from its config.json and refuses another" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const weights = try std.fs.path.join(arena, &.{ root, "model.safetensors" });
    const config_path = try std.fs.path.join(arena, &.{ root, "config.json" });
    const generation_path = try std.fs.path.join(arena, &.{ root, "generation_config.json" });
    const tts_json = try inference.models.qwen3_tts.testConfigJson(gpa, "1b7", 16, "custom_voice");
    defer gpa.free(tts_json);
    var diag: config.Diagnostic = .{};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = tts_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    // A greedy generation config is one `speak` runs, so it registers too.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = generation_path, .data = "{\"do_sample\":false,\"max_new_tokens\":256}" });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    // A Base and a VoiceDesign register as speech; another type does not.
    const base_json = try inference.models.qwen3_tts.testConfigJson(gpa, "1b7", 16, "base");
    defer gpa.free(base_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = base_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    const design_json = try inference.models.qwen3_tts.testConfigJson(gpa, "1b7", 16, "voice_design");
    defer gpa.free(design_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = design_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    const other_json = try inference.models.qwen3_tts.testConfigJson(gpa, "1b7", 16, "voice_clone");
    defer gpa.free(other_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = other_json });
    try std.testing.expectError(error.NotRunnable, speechCheckpoint(gpa, io, weights, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "UnsupportedModelType") != null);
    for ([_][]const u8{ "{\"model_type\":\"bert\"}", "{\"model_type\":\"nemotron3_5_asr\"}" }) |json| {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = json });
        try std.testing.expectError(error.NotRunnable, speechCheckpoint(gpa, io, weights, &diag));
    }

    const jobs = [_]Job{
        .{ .name = "model.safetensors", .role = .main, .sha256 = null, .size = 1 },
        .{ .name = "config.json", .role = .support, .sha256 = null, .size = 1 },
        .{ .name = "speech_tokenizer/config.json", .role = .support, .sha256 = null, .size = 1 },
    };
    try std.testing.expect(besideWeights("model.safetensors", &jobs, "config.json"));
    try std.testing.expect(!besideWeights("model.safetensors", &jobs, "rl_agent_config.json"));
    try std.testing.expect(besideWeights("speech_tokenizer/model.safetensors", &jobs, "config.json"));
}

test "a verified file whose encoding this build does not store still gets its role from the request" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const io = std.testing.io;
    var inventory = try inference.models.inkling2.inventoryDocument(gpa);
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

test "inspect judges the pinned directory supported, runnable, or not, from the head of the file" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const entry = catalog.find("inkling-2-mini").?;
    // The real inventory with the pinned digest: supported, assembled from
    // several windows, nothing read past the directory.
    const supported = try inspectFixture(arena, gpa, .{}, entry.main().sha256, 256 * 1024);
    if (supported.verdict.status != .supported) std.debug.print("verdict: {s}\n", .{supported.verdict.reason});
    try std.testing.expectEqual(.supported, supported.verdict.status);
    try std.testing.expectEqualStrings("inkling-2-mini", supported.verdict.catalog.?);
    try std.testing.expectEqual(Role.main, supported.verdict.role.?);
    try std.testing.expect(supported.requests > 1);
    try std.testing.expect(supported.bytes_read >= supported.directory.?.directory_bytes and supported.bytes_read < supported.directory.?.directory_bytes + 256 * 1024);
    try std.testing.expectEqualStrings("inkling2_loop", supported.directory.?.architecture.?);
    try std.testing.expectEqual(@as(usize, 744), supported.directory.?.tensor_count);
    // The fixture's size is what its offsets imply, not the artifact's.
    try std.testing.expectEqual(supported.directory.?.data_offset + supported.directory.?.tensor_bytes, supported.size);
    // Another digest of the same file: runnable, not supported.
    const runnable = try inspectFixture(arena, gpa, .{}, "0000", 1 << 20);
    try std.testing.expectEqual(.runnable, runnable.verdict.status);
    try std.testing.expect(runnable.verdict.catalog == null);
    try std.testing.expect(std.mem.indexOf(u8, runnable.verdict.reason, "pins another digest") != null);
    try std.testing.expect(runnable.requests < supported.requests);
    // A storable encoding outside the adapter's executable set (F16, the
    // same two bytes per element as BF16, so the offsets still hold).
    const stored = try inspectFixture(arena, gpa, .{ .encoding = .{ .tensor = "blk.0.attn_sink_proj.weight", .id = 1 } }, entry.main().sha256, 1 << 20);
    try std.testing.expectEqual(.not_runnable, stored.verdict.status);
    try std.testing.expectEqualStrings("blk.0.attn_sink_proj.weight", stored.verdict.tensor.?);
    try std.testing.expectEqualStrings("F16 (id 1)", stored.verdict.encoding.?);
    try std.testing.expect(std.mem.indexOf(u8, stored.verdict.reason, "outside the inkling2_loop adapter's executable set") != null);
    try std.testing.expect(stored.directory != null);
    // An encoding nuclis does not store: rejected by the parser, named anyway.
    const unknown = try inspectFixture(arena, gpa, .{ .encoding = .{ .tensor = "blk.0.attn_q.weight", .id = 24 } }, entry.main().sha256, 1 << 20);
    try std.testing.expectEqual(.not_runnable, unknown.verdict.status);
    try std.testing.expectEqualStrings("blk.0.attn_q.weight", unknown.verdict.tensor.?);
    try std.testing.expectEqualStrings("id 24", unknown.verdict.encoding.?);
    try std.testing.expect(std.mem.indexOf(u8, unknown.verdict.reason, "does not store") != null);
    try std.testing.expect(unknown.directory == null);
    // An architecture without an adapter.
    const foreign = try inspectFixture(arena, gpa, .{ .architecture = "gemma3" }, entry.main().sha256, 1 << 20);
    try std.testing.expectEqual(.not_runnable, foreign.verdict.status);
    try std.testing.expect(std.mem.startsWith(u8, foreign.verdict.reason, "no adapter for architecture \"gemma3\"; `--against"));
    try std.testing.expect(foreign.verdict.tensor == null);
    // An architecture with an adapter that rejects this directory (a
    // tensor its binding needs, under another name).
    const rejected = try inspectFixture(arena, gpa, .{ .rename = .{ .tensor = "blk.0.ffn_norm.weight", .to = "blk.0.ffn_renamed.weight" } }, entry.main().sha256, 1 << 20);
    try std.testing.expectEqual(.not_runnable, rejected.verdict.status);
    try std.testing.expect(std.mem.startsWith(u8, rejected.verdict.reason, "the inkling2_loop adapter rejects the file: "));
    // Both renderings carry the verdict.
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try renderInspect(arena, &out.writer, supported, false, .plain);
    try std.testing.expect(std.mem.startsWith(u8, out.written(), "◆ unsloth/Inkling-2-Mini-GGUF @ main (8078d149286e)\n\nFile          Inkling-2-Mini-UD-Q4_K_XL.gguf\nSHA256        e6427665"));
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nArchitecture  inkling2_loop\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nNVFP4          40  11.47 GB\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n✓ supported  index entry inkling-2-mini") != null);
    try std.testing.expect(std.mem.endsWith(u8, out.written(), try arena.print("\ndirectory read: {f} in 23 requests; no weights downloaded\n", .{kit.values.size(supported.bytes_read)})));
    out.clearRetainingCapacity();
    try renderInspect(arena, &out.writer, stored, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\n✗ not runnable  tensor blk.0.attn_sink_proj.weight uses encoding F16 (id 1)") != null);
    out.clearRetainingCapacity();
    try renderInspect(arena, &out.writer, unknown, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, out.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("not_runnable", parsed.value.object.get("verdict").?.object.get("status").?.string);
    try std.testing.expectEqualStrings("blk.0.attn_q.weight", parsed.value.object.get("verdict").?.object.get("tensor").?.string);
    try std.testing.expect(parsed.value.object.get("directory").? == .null);
    try std.testing.expect(parsed.value.object.get("requests").?.integer >= 1);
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
    try std.testing.expect(isRegistryName("gemma") and !isRegistryName("qwen4-35b-a3b") and !isRegistryName("embeddinggemma-2") and !isRegistryName("a/b") and !isRegistryName(""));
}

/// A file and, unless `role` is null, its sidecar, for the `rm` tests.
fn plant(arena: Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, repo: []const u8, role: ?Role) !void {
    if (std.fs.path.dirname(sub_path)) |parent| try dir.createDirPath(io, parent);
    try dir.writeFile(io, .{ .sub_path = sub_path, .data = "0123456789" });
    const r = role orelse return;
    try writeSidecar(arena, io, dir, try sidecarPath(arena, sub_path), .{ .repo = repo, .file = sub_path, .revision = "0123456789abcdef0123456789abcdef01234567", .sha256 = "84d89877f0d4041efb6bf91a16f0248f2fd573e6af05c19f96bedb9f882f7882", .size = 10, .role = r, .downloaded_at = "2026-10-28T00:00:00Z", .nuclis_version = version });
}

test "rm removes an entry's files, sidecars, and support files, then the directories it emptied" {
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
    const laya = catalog.findKind("laya-multilingual", .decision).?;
    const base = "models/convaiinnovations/laya/";
    try plant(arena, io, tmp.dir, base ++ "multilingual/model.safetensors", laya.repo, .main);
    for (laya.main().support) |s| try plant(arena, io, tmp.dir, try std.mem.concat(arena, u8, &.{ "models/", laya.repo, "/", s }), laya.repo, .support);
    // A support file the catalogue does not name, found by its sidecar.
    try plant(arena, io, tmp.dir, base ++ "multilingual/eval/results.json", laya.repo, .support);
    // The English checkpoint's support file, its weights absent: a partly
    // present entry of its own, which the first removal leaves alone.
    try plant(arena, io, tmp.dir, base ++ "rl_agent_config.json", laya.repo, .support);
    try std.testing.expectError(error.NoSuchCompanion, remove(arena, io, root, .{}, "laya-multilingual", .{ .with = .initOne(.draft) }, &diag));

    const first = try remove(arena, io, root, .{}, "laya-multilingual", .{}, &diag);
    try std.testing.expectEqual(2 * (1 + laya.main().support.len + 1), first.removed.len);
    try std.testing.expectEqual(@as(usize, 0), first.kept.len);
    var freed: u64 = 0;
    for (first.removed) |r| freed += r.bytes;
    try std.testing.expectEqual(freed, first.freed_bytes);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, base ++ "multilingual", .{}));
    try tmp.dir.access(io, base ++ "rl_agent_config.json.nuclis.json", .{});

    const second = try remove(arena, io, root, .{}, "laya", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 2), second.removed.len);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/convaiinnovations", .{}));
    try tmp.dir.access(io, "models", .{});
    // Nothing left: an error naming the entry.
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, .{}, "laya", .{}, &diag));
    try std.testing.expect(std.mem.startsWith(u8, diag.message(), "laya has nothing pulled"));
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, .{}, "qwen4-35b-a3b", .{}, &diag));
    try std.testing.expectError(error.UnknownModel, remove(arena, io, root, .{}, "nothing-by-this-name", .{}, &diag));
}

test "rm keeps a file another entry uses, takes companions only when asked, and is not blocked by its registry twin" {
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
    const inkling = catalog.find("inkling-2-mini").?;
    const main = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.main().path });
    const mmproj = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.companion(.mmproj).?.path });
    const draft = try std.mem.concat(arena, u8, &.{ "models/", inkling.repo, "/", inkling.draft(null).?.path });
    try plant(arena, io, tmp.dir, main, inkling.repo, .main);
    try plant(arena, io, tmp.dir, mmproj, inkling.repo, .mmproj);
    try plant(arena, io, tmp.dir, draft, inkling.repo, .draft);
    const twin: config.NamedModel = .{ .name = "inkling-2-mini", .entry = config.registryEntry(inkling) };

    // Another name for the same file keeps it; the twin does not.
    const shared = [_]config.NamedModel{ twin, .{ .name = "big", .entry = .{ .repo = inkling.repo, .file = inkling.main().path } } };
    const blocked = try remove(arena, io, root, .{ .entries = &shared }, "inkling-2-mini", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 0), blocked.removed.len);
    try std.testing.expectEqual(@as(usize, 1), blocked.kept.len);
    try std.testing.expectEqualStrings("big", blocked.kept[0].used_by);
    try tmp.dir.access(io, main, .{});

    // The default leaves the companions; --with takes the one named.
    const registry: config.Models = .{ .entries = &.{twin} };
    const bare = try remove(arena, io, root, registry, "inkling-2-mini", .{}, &diag);
    try std.testing.expectEqual(@as(usize, 2), bare.removed.len);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, main, .{}));
    try tmp.dir.access(io, mmproj, .{});
    try std.testing.expectError(error.NotPulled, remove(arena, io, root, registry, "inkling-2-mini", .{}, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--all") != null);
    const projector = try remove(arena, io, root, registry, "inkling-2-mini", .{ .with = .initOne(.mmproj) }, &diag);
    try std.testing.expectEqual(@as(usize, 2), projector.removed.len);
    try tmp.dir.access(io, draft, .{});
    _ = try remove(arena, io, root, registry, "inkling-2-mini", .{ .all = true }, &diag);
    try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, "models/unsloth", .{}));
    try tmp.dir.access(io, "models", .{});
}

test "rm by registry name: its file and named companions, never outside the models directory" {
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
    try plant(arena, io, tmp.dir, "models/acme/thing/x.gguf", "acme/thing", null);
    try plant(arena, io, tmp.dir, "models/acme/thing/mmproj.gguf", "acme/thing", .mmproj);
    try plant(arena, io, tmp.dir, "models/acme/thing/README.md", "acme/thing", null);
    const entries = [_]config.NamedModel{
        .{ .name = "local", .entry = .{ .path = "acme/thing/x.gguf", .mmproj = "mmproj.gguf" } },
        .{ .name = "away", .entry = .{ .path = "/elsewhere/x.gguf" } },
    };
    const registry: config.Models = .{ .entries = &entries };
    try std.testing.expectError(error.NoSuchCompanion, remove(arena, io, root, registry, "local", .{ .with = .initOne(.draft) }, &diag));
    const report = try remove(arena, io, root, registry, "local", .{ .with = .initOne(.mmproj) }, &diag);
    try std.testing.expectEqual(@as(usize, 3), report.removed.len);
    try std.testing.expectEqual(10 + 10 + report.removed[2].bytes, report.freed_bytes);
    // A file the removal did not name keeps the directory.
    try tmp.dir.access(io, "models/acme/thing/README.md", .{});
    try std.testing.expectError(error.OutsideModelsDirectory, remove(arena, io, root, registry, "away", .{}, &diag));
    // Both forms come from the same report.
    var text: std.Io.Writer.Allocating = .init(alloc);
    defer text.deinit();
    try report.render(arena, &text.writer, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, text.written(), "\nacme/thing/x.gguf                    10 B  ✓ removed\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, text.written(), try std.fmt.allocPrint(arena, "\n\n{f} freed\n", .{kit.values.size(report.freed_bytes)})));
    var json: std.Io.Writer.Allocating = .init(alloc);
    defer json.deinit();
    try report.render(arena, &json.writer, true, .plain);
    const parsed = try std.json.parseFromSlice(std.json.Value, alloc, json.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, @intCast(report.freed_bytes)), parsed.value.object.get("freed_bytes").?.integer);
    try std.testing.expectEqual(@as(usize, 3), parsed.value.object.get("removed").?.array.items.len);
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

test "pull --catalogue takes the defaults, --extra the extras not archived, and counts what is here" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const models = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const defaults = try catalogueSelection(arena, io, models, false);
    try std.testing.expectEqual(std.enums.values(catalog.ModelKind).len, defaults.len);
    for (defaults) |e| try std.testing.expect(e.artifact.role == .default and e.present == 0);
    const empty = try catalogueSelection(arena, io, models, true);
    try std.testing.expectEqual(@as(usize, 9), empty.len);
    for (empty) |e| {
        try std.testing.expect(e.artifact.support != .archived);
        try std.testing.expectEqual(@as(u64, 0), e.present);
    }
    const e4b = empty[0];
    try std.testing.expectEqualStrings("gemma-4-e4b-qat", e4b.artifact.name);
    try std.testing.expectEqual(@as(usize, 3), e4b.files.len);
    const inkling = for (empty) |e| {
        if (std.mem.eql(u8, e.artifact.name, "inkling-2-mini")) break e;
    } else unreachable;
    try std.testing.expectEqual(@as(usize, 3), inkling.files.len);
    try std.testing.expectEqualStrings("dspark", inkling.files[2].variant.?);
    // A matching sidecar counts the file as here; a stale one does not.
    const files = [_]*const catalog.File{ e4b.files[0], e4b.files[1] };
    for (files, [_][]const u8{ files[0].sha256, &@as([64]u8, @splat('0')) }) |f, sha| {
        const local = try catalog.localPath(arena, models, e4b.artifact, f);
        try tmp.dir.createDirPath(io, std.fs.path.dirname(local[models.len + 1 ..]).?);
        try writeSidecar(arena, io, .cwd(), try sidecarPath(arena, local), .{ .repo = e4b.artifact.repo, .file = f.path, .revision = e4b.artifact.revision, .sha256 = sha, .size = f.size, .role = f.role, .downloaded_at = "2026-11-20T00:00:00Z", .nuclis_version = "test" });
    }
    const after = try catalogueSelection(arena, io, models, true);
    try std.testing.expectEqual(files[0].size, after[0].present);
    var out: std.Io.Writer.Allocating = .init(arena);
    try renderCataloguePlan(arena, &out.writer, after, .plain);
    try std.testing.expectStringStartsWith(out.written(), "◆ the catalogue · 9 entries, 18 files, 75.23 GB · ");
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\ngemma-4-e4b-qat             main mmproj draft    5.27 GB  ○ partly here\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nlaya                        main                842.6 MB  – to fetch\n") != null);
}

test "a pull takes each role's default draft, a named variant, or every one, grouped by origin" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const verdict: catalog.Verdict = .{ .speculative = true, .draft_length = 4 };
    const two: catalog.Artifact = .{
        .name = "two-drafters",
        .title = "Two Drafters",
        .kind = .generation,
        .summary = "a model with a drafter of its own and another repository's",
        .repo = "o/r",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .architecture = "test",
        .quantization = "Q8_0",
        .defaults = .{ .draft = "other" },
        .files = &.{
            .{ .role = .main, .path = "M.gguf", .size = 9, .sha256 = "" },
            .{ .role = .mmproj, .path = "mmproj.gguf", .size = 3, .sha256 = "" },
            .{ .role = .draft, .variant = "own", .path = "D/own.gguf", .size = 1, .sha256 = "", .verdict = verdict },
            .{ .role = .draft, .variant = "other", .path = "D/other.gguf", .repo = "p/drafters", .revision = "89abcdef0123456789abcdef0123456789abcdef", .remote = "M-drafter.gguf", .size = 2, .sha256 = "", .verdict = verdict },
        },
    };
    const Paths = struct {
        fn of(a: Allocator, files: []const *const catalog.File) ![]const u8 {
            var out: std.ArrayList(u8) = .empty;
            for (files) |f| {
                if (out.items.len > 0) try out.append(a, ' ');
                try out.appendSlice(a, if (f.variant) |v| v else @tagName(f.role));
            }
            return out.items;
        }
    };
    try std.testing.expectEqualStrings("main", try Paths.of(arena, try selectFiles(arena, &two, .{}, &diag)));
    try std.testing.expectEqualStrings("main other", try Paths.of(arena, try selectFiles(arena, &two, .{ .with = .initOne(.draft) }, &diag)));
    try std.testing.expectEqualStrings("main own", try Paths.of(arena, try selectFiles(arena, &two, .{ .with = .initOne(.draft), .draft_variant = "own" }, &diag)));
    try std.testing.expectEqualStrings("main mmproj other", try Paths.of(arena, try selectFiles(arena, &two, .{ .all = true }, &diag)));
    const every = try selectFiles(arena, &two, .{ .all = true, .variants = true }, &diag);
    try std.testing.expectEqualStrings("main mmproj own other", try Paths.of(arena, every));
    try std.testing.expectError(error.NoSuchCompanion, selectFiles(arena, &two, .{ .with = .initOne(.draft), .draft_variant = "eagle" }, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "it has: own, other") != null);
    try std.testing.expectError(error.NoSuchCompanion, selectFiles(arena, catalog.find("laya").?, .{ .with = .initOne(.draft) }, &diag));
    // The drafter from another repository is its own plan, after the model's own.
    const groups = try groupByOrigin(arena, &two, every);
    try std.testing.expectEqual(@as(usize, 2), groups.len);
    try std.testing.expectEqualStrings("o/r", groups[0].repo);
    try std.testing.expectEqual(@as(usize, 3), groups[0].files.len);
    try std.testing.expectEqualStrings("p/drafters", groups[1].repo);
    try std.testing.expectEqualStrings("89abcdef0123456789abcdef0123456789abcdef", groups[1].revision);
    // It lands beside the model it drafts for.
    const local = try catalog.localPath(arena, "/m", &two, groups[1].files[0]);
    try std.testing.expectEqualStrings("/m/o/r/D/other.gguf", local);
    try std.testing.expectEqualStrings("M-drafter.gguf", catalog.Artifact.hubName(groups[1].files[0]));
}

test "inspect --pull refuses what does not run, before any request" {
    var diag: config.Diagnostic = .{};
    var discard: std.Io.Writer.Discarding = .init(&.{});
    var environ: std.process.Environ.Map = .init(std.testing.allocator);
    defer environ.deinit();
    const verdicts = [_]struct { status: @FieldType(Verdict, "status"), file: []const u8, name: ?[]const u8 }{
        .{ .status = .not_runnable, .file = "m.gguf", .name = null },
        // A runnable verdict on a safetensors file outside the index is never one nuclis runs.
        .{ .status = .runnable, .file = "model.safetensors", .name = null },
    };
    for (verdicts) |v| {
        var seen: Judged = .{ .status = v.status, .name = v.name, .repo = "o/r", .file = v.file, .commit = "0123456789012345678901234567890123456789", .reason = "no adapter", .storage = .init(std.testing.allocator) };
        defer seen.deinit();
        try std.testing.expectError(error.NotRunnable, pullJudged(std.testing.allocator, std.testing.io, &environ, "/nonexistent", .{}, null, seen, false, &discard.writer, .plain, &diag));
    }
}

fn writeTestShard(alloc: Allocator, arch: []const u8, split_no: u16, split_count: u16, total_tensors: i32, tensor_name: []const u8, fill_f32: f32) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 1, .little);
    try w.writeInt(u64, 4, .little);
    try writeGgufString(w, "general.architecture");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, arch);
    try writeGgufString(w, "split.no");
    try w.writeInt(u32, 2, .little);
    try w.writeInt(u16, split_no, .little);
    try writeGgufString(w, "split.count");
    try w.writeInt(u32, 2, .little);
    try w.writeInt(u16, split_count, .little);
    try writeGgufString(w, "split.tensors.count");
    try w.writeInt(u32, 5, .little);
    try w.writeInt(i32, total_tensors, .little);
    try writeGgufString(w, tensor_name);
    try w.writeInt(u32, 1, .little);
    try w.writeInt(u64, 4, .little);
    try w.writeInt(u32, 0, .little);
    try w.writeInt(u64, 0, .little);
    try w.splatByteAll(0, (32 - out.written().len % 32) % 32);
    for (0..4) |_| try w.writeInt(u32, @bitCast(fill_f32), .little);
    try w.splatByteAll(0, 16);
    return out.toOwnedSlice();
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

test "remote GGUF shard-set inspect renders SHARDS table, SHARD column, and peeks shard 2" {
    const alloc = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};

    const s0 = try writeTestShard(alloc, "testarch", 0, 2, 2, "w0", 1.5);
    defer alloc.free(s0);
    const s1 = try writeTestShard(alloc, "testarch", 1, 2, 2, "engram.weight", 3.25);
    defer alloc.free(s1);

    const StubSet = struct {
        gpa: Allocator,
        buffers: [2][]const u8,
        fn readerFor(self: *@This(), index: usize, _: []const u8) StubRange {
            return .{ .gpa = self.gpa, .bytes = self.buffers[index], .chunk = 64 };
        }
    };
    var stub: StubSet = .{ .gpa = alloc, .buffers = .{ s0, s1 } };
    const shards = [_]RemoteShard{
        .{ .file = "Q/M-00001-of-00002.gguf", .size = s0.len, .sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" },
        .{ .file = "Q/M-00002-of-00002.gguf", .size = s1.len, .sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" },
    };
    const report = try inspectDirectorySet(arena, alloc, &stub, &shards, .{
        .name = null,
        .repo = "o/r",
        .file = shards[0].file,
        .requested_revision = "main",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .size = s0.len + s1.len,
        .sha256 = shards[0].sha256,
    }, .{ .tensors = true, .tensor = "engram.weight", .context = "512" }, null, &diag);

    const dir = report.directory.?;
    try std.testing.expectEqual(@as(usize, 2), dir.shards.?.len);
    try std.testing.expectEqual(@as(usize, 2), dir.tensor_count);
    try std.testing.expectEqual(@as(u32, 1), dir.tensors.?[0].shard.?);
    try std.testing.expectEqual(@as(u32, 2), dir.tensors.?[1].shard.?);
    try std.testing.expectEqual(@as(f32, 3.25), report.tensor.?.first.?[0]);
    try std.testing.expectEqual(@as(u32, 2), dir.memory.?.shards);

    var rendered: std.Io.Writer.Allocating = .init(alloc);
    defer rendered.deinit();
    try renderInspect(arena, &rendered.writer, report, false, .plain);
    try std.testing.expect(std.mem.indexOf(u8, rendered.written(), "SHARDS") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.written(), "SHARD") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered.written(), "sum of all 2 shards") != null);
}
