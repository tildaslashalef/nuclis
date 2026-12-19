//! `nuclis model pull`: resolves an index name or an `owner/repo` id to its
//! files and commit, downloads or verifies each through the `huggingface`
//! package, writes their sidecars, and with `--register` the registry entry.
//! `pull --catalogue` runs it over every default entry, `pull
//! --full-catalogue` over the entries a person ticks in a checklist.
//!
//! Progress renders on stderr from the package's sink (`Display`), where the
//! Ctrl-C flag is polled. A multi-shard GGUF set is staged and published only
//! once every shard verified. `root.zig` re-exports the public surface.
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const catalog = app.catalog;
const audio_catalog = app.audio.catalog;
const interrupt = app.interrupt;
const kit = @import("term").ui;
const checklist = @import("term").checklist;
const catalogue_pick = app.catalogue_pick;
const errors = app.errors;
const Allocator = std.mem.Allocator;

const model_root = @import("root.zig");
const ls_cmd = @import("ls.zig");
const inspect_cmd = @import("inspect.zig");

const registry_mod = app.registry;
const version = registry_mod.version;
const Role = registry_mod.Role;
const sidecarPath = registry_mod.sidecarPath;
const readSidecar = registry_mod.readSidecar;
const writeSidecar = registry_mod.writeSidecar;
const rfc3339 = registry_mod.rfc3339;
const modelsDir = registry_mod.modelsDir;

const PullOptions = model_root.PullOptions;
const resolveRole = model_root.resolveRole;
const roleFromHeader = model_root.roleFromHeader;
const isEmbeddingFile = model_root.isEmbeddingFile;
const exists = ls_cmd.exists;
const short = ls_cmd.short;
const cardText = inspect_cmd.cardText;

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

pub fn hexOrNull(arena: Allocator, bytes: anytype) !?[]const u8 {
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
        diag.set("{s} pulls from {d} repositories, which one entry cannot record; it runs by its catalogue name with no entry", .{ a.name, groups.len });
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
    return pullEntries(gpa, io, environ, root, entries, options, json, out, ui, diag);
}

/// `pull --full-catalogue`: a checklist of every entry not archived,
/// grouped by kind with each kind's default ticked; the ticked entries pull
/// as `--catalogue` pulls its own. Needs a terminal on stdin and stdout
/// (`PickerRequiresTerminal`, said in `diag`); a cancel or an empty
/// choice fetches nothing and is not an error.
pub fn pullFullCatalogue(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    const interactive = (std.Io.File.stdin().isTty(io) catch false) and (std.Io.File.stdout().isTty(io) catch false);
    try refuseWithoutTerminal(json, interactive, diag);
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const models_dir = try modelsDir(arena, root);
    const entries = try groupByKind(arena, try catalogueSelection(arena, io, models_dir, true));
    const items = try checklistItems(arena, entries, options.force);
    var state: checklist.State = .{
        .title = "pull from the catalogue",
        .items = items,
        .free_bytes = catalogue_pick.freeSpaceBytes(io, models_dir),
    };
    const outcome = try checklist.run(gpa, io, &state, ui);
    if (outcome == .cancelled) {
        try kit.blocks.result(out, ui, .stopped, "cancelled", "nothing fetched");
        return;
    }
    var chosen: std.ArrayList(CatalogueEntry) = .empty;
    for (entries, items) |e, item| if (item.ticked) try chosen.append(arena, e);
    if (chosen.items.len == 0) {
        try kit.blocks.result(out, ui, .stopped, "nothing selected", "nothing fetched");
        return;
    }
    return pullEntries(gpa, io, environ, root, chosen.items, options, false, out, ui, diag);
}

/// The picker runs only where a person can answer it.
fn refuseWithoutTerminal(json: bool, interactive: bool, diag: *config.Diagnostic) error{PickerRequiresTerminal}!void {
    if (!json and interactive) return;
    diag.set("--full-catalogue needs an interactive terminal (use `nuclis model pull --catalogue` for non-interactive pulls)", .{});
    return error.PickerRequiresTerminal;
}

/// `entries` reordered into the picker's kind groups, catalogue order kept
/// within a kind.
fn groupByKind(arena: Allocator, entries: []const CatalogueEntry) ![]const CatalogueEntry {
    var grouped: std.ArrayList(CatalogueEntry) = .empty;
    for (catalogue_pick.kind_order) |kind| {
        for (entries) |e| if (e.artifact.kind == kind) try grouped.append(arena, e);
    }
    return grouped.items;
}

/// One checklist row per entry, in the same order, in `arena`.
fn checklistItems(arena: Allocator, entries: []const CatalogueEntry, force: bool) ![]checklist.Item {
    const items = try arena.alloc(checklist.Item, entries.len);
    for (entries, items) |e, *item| item.* = .{
        .group = catalog.groupName(e.artifact.kind),
        .name = e.artifact.name,
        .summary = e.artifact.summary,
        .size_text = try std.fmt.allocPrint(arena, "{f}", .{kit.values.size(e.bytes)}),
        .status_text = if (e.present == e.bytes) "here" else if (e.present == 0) "to fetch" else "partly here",
        .present = e.present == e.bytes,
        .bytes_to_fetch = if (force) e.bytes else e.bytes -| e.present,
        .ticked = catalogue_pick.defaultTicked(e.artifact),
    };
    return items;
}

/// Refuses, before the first byte, a pull of `entries` the filesystem
/// holding `models_dir` cannot take (`InsufficientSpace`, said in `diag`);
/// an unknown free space lets it go ahead.
fn checkFetchSpace(entries: []const CatalogueEntry, force: bool, models_dir: []const u8, free_bytes: ?u64, diag: *config.Diagnostic) error{InsufficientSpace}!void {
    var to_fetch: u64 = 0;
    for (entries) |e| to_fetch +|= if (force) e.bytes else e.bytes -| e.present;
    catalogue_pick.checkSpace(to_fetch, free_bytes) catch |err| {
        diag.set("the pull needs {f} but {s} has {f} free; free some space or choose fewer entries", .{ kit.values.size(to_fetch), models_dir, kit.values.size(free_bytes.?) });
        return err;
    };
}

/// Pulls `entries` one after another with their `--all` files, the plan
/// first (not under `json`) and the free-space check before any download.
/// An entry that fails is reported and the rest continue; an interrupt
/// stops them all. Under `json`, one array of the per-repository reports,
/// written at the end.
fn pullEntries(gpa: Allocator, io: std.Io, environ: *const std.process.Environ.Map, root: []const u8, entries: []const CatalogueEntry, options: PullOptions, json: bool, out: *std.Io.Writer, ui: kit.Ui, diag: *config.Diagnostic) !void {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (!json) {
        try renderCataloguePlan(arena, out, entries, ui);
        try out.flush();
    }
    const models_dir = try modelsDir(arena, root);
    try checkFetchSpace(entries, options.force, models_dir, catalogue_pick.freeSpaceBytes(io, models_dir), diag);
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
    // A catalogue model runs by its name: there is nothing to register.
    if (!json) try kit.blocks.hint(out, ui, "ready: ", "nuclis agent", " runs the default; `nuclis config show` prints the settings");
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
pub fn audioFile(gpa: Allocator, doc: *const inference.gguf.Document, path: []const u8, diag: *config.Diagnostic) !?catalog.ModelKind {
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
    var parsed = inference.speech.parseConfig(gpa, config_json, generation_json) catch |err| switch (err) {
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
pub fn renderHeader(arena: Allocator, out: *std.Io.Writer, ui: kit.Ui, name: ?[]const u8, repo: []const u8, requested: ?[]const u8, revision: []const u8) !void {
    const commit = revision[0..@min(12, revision.len)];
    const context = if (requested) |r|
        if (std.mem.startsWith(u8, revision, r)) try std.fmt.allocPrint(arena, "{s} @ {s}", .{ repo, commit }) else try std.fmt.allocPrint(arena, "{s} @ {s} ({s})", .{ repo, r, commit })
    else
        try std.fmt.allocPrint(arena, "{s} @ {s}", .{ repo, commit });
    try kit.blocks.header(out, ui, if (name) |n| try kit.text.clean(arena, n) else null, try kit.text.clean(arena, context));
}

pub fn choices(arena: Allocator, files: []const hf.RemoteFile) ![]const SelectionReport.Choice {
    const out = try arena.alloc(SelectionReport.Choice, files.len);
    for (files, out) |f, *c| c.* = .{ .name = f.name, .size = f.size };
    return out;
}

pub fn renderSelection(arena: Allocator, out: *std.Io.Writer, report: SelectionReport, json: bool, ui: kit.Ui) !void {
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
pub fn listFailure(err: anyerror, arena: Allocator, client: hf.Client, request: hf.Request, repo: []const u8, diag: *config.Diagnostic) anyerror {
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
pub fn hubFailure(err: anyerror, repo: []const u8, diag: *config.Diagnostic) anyerror {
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
/// `cli/lora.zig` shows an adapter's download through it too.
pub const Display = struct {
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

    pub fn update(context: ?*anyopaque, event: hf.ProgressEvent) hf.Progress.Error!void {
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
    pub fn fail(d: *Display) void {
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
    const tts_json = try inference.speech.testConfigJson(gpa, "1b7", 16, "custom_voice");
    defer gpa.free(tts_json);
    var diag: config.Diagnostic = .{};
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = tts_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    // A greedy generation config is one `speak` runs, so it registers too.
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = generation_path, .data = "{\"do_sample\":false,\"max_new_tokens\":256}" });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    // A Base and a VoiceDesign register as speech; another type does not.
    const base_json = try inference.speech.testConfigJson(gpa, "1b7", 16, "base");
    defer gpa.free(base_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = base_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    const design_json = try inference.speech.testConfigJson(gpa, "1b7", 16, "voice_design");
    defer gpa.free(design_json);
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = config_path, .data = design_json });
    try std.testing.expectEqual(catalog.ModelKind.speech, try speechCheckpoint(gpa, io, weights, &diag));
    const other_json = try inference.speech.testConfigJson(gpa, "1b7", 16, "voice_clone");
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
    const e4b = for (empty) |e| {
        if (std.mem.eql(u8, e.artifact.name, "gemma-4-e4b-qat")) break e;
    } else unreachable;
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
    const e4b_after = for (after) |e| {
        if (e.artifact == e4b.artifact) break e;
    } else unreachable;
    try std.testing.expectEqual(files[0].size, e4b_after.present);
    var out: std.Io.Writer.Allocating = .init(arena);
    try renderCataloguePlan(arena, &out.writer, after, .plain);
    try std.testing.expectStringStartsWith(out.written(), "◆ the catalogue · 9 entries, 18 files, 75.23 GB · ");
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\ngemma-4-e4b-qat             main mmproj draft    5.27 GB  ○ partly here\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "\nlaya                        main                842.6 MB  – to fetch\n") != null);
}

test "pull --full-catalogue needs a terminal and writes no JSON" {
    var diag: config.Diagnostic = .{};
    try refuseWithoutTerminal(false, true, &diag);
    try std.testing.expectEqual(@as(usize, 0), diag.len);
    for ([_][2]bool{ .{ true, true }, .{ false, false }, .{ true, false } }) |case| {
        diag.len = 0;
        try std.testing.expectError(error.PickerRequiresTerminal, refuseWithoutTerminal(case[0], case[1], &diag));
        try std.testing.expect(std.mem.indexOf(u8, diag.message(), "use `nuclis model pull --catalogue`") != null);
    }
    // Through the command itself, --json refuses before anything is read.
    var environ: std.process.Environ.Map = .init(std.testing.allocator);
    defer environ.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    diag.len = 0;
    try std.testing.expectError(error.PickerRequiresTerminal, pullFullCatalogue(std.testing.allocator, std.testing.io, &environ, "/nonexistent-nuclis-root", .{ .full_catalogue = true }, true, &out.writer, .plain, &diag));
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
}

test "the picker lists every entry not archived, grouped by kind, each kind's default ticked" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const models = try tmp.dir.realPathFileAlloc(io, ".", arena);
    const entries = try groupByKind(arena, try catalogueSelection(arena, io, models, true));
    try std.testing.expectEqual(@as(usize, 9), entries.len);
    const items = try checklistItems(arena, entries, false);
    var ticked: usize = 0;
    var rank: usize = 0;
    for (entries, items) |e, item| {
        while (catalogue_pick.kind_order[rank] != e.artifact.kind) rank += 1;
        try std.testing.expectEqualStrings(catalog.groupName(e.artifact.kind), item.group);
        try std.testing.expectEqualStrings(e.artifact.name, item.name);
        try std.testing.expectEqualStrings("to fetch", item.status_text);
        try std.testing.expect(!item.present);
        try std.testing.expectEqual(e.bytes, item.bytes_to_fetch);
        ticked += @intFromBool(item.ticked);
        try std.testing.expectEqual(e.artifact.role == .default, item.ticked);
    }
    try std.testing.expectEqual(@as(usize, 5), ticked);
    try std.testing.expectEqualStrings("chat", items[0].group);
    try std.testing.expectEqualStrings("transcription", items[items.len - 1].group);
}

test "a catalogue pull larger than the free space is refused before the first byte" {
    const a = &catalog.artifacts[0];
    const entries = [_]CatalogueEntry{
        .{ .artifact = a, .files = &.{}, .bytes = 300, .present = 100 },
        .{ .artifact = a, .files = &.{}, .bytes = 50, .present = 50 },
    };
    var diag: config.Diagnostic = .{};
    // 200 to fetch: what is here and verified does not count, unless forced.
    try checkFetchSpace(&entries, false, "/m", 200, &diag);
    try checkFetchSpace(&entries, true, "/m", null, &diag);
    try std.testing.expectError(error.InsufficientSpace, checkFetchSpace(&entries, false, "/m", 199, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "the pull needs 200 B but /m has 199 B free") != null);
    try std.testing.expectError(error.InsufficientSpace, checkFetchSpace(&entries, true, "/m", 349, &diag));

    // The pull itself stops there: no plan of a download that cannot fit
    // reaches the network.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", arena_state.allocator());
    // Where the free space is unknown the pull would go ahead to the network.
    if (catalogue_pick.freeSpaceBytes(std.testing.io, root) == null) return error.SkipZigTest;
    const huge = [_]CatalogueEntry{.{ .artifact = a, .files = &.{}, .bytes = 1 << 62, .present = 0 }};
    var environ: std.process.Environ.Map = .init(std.testing.allocator);
    defer environ.deinit();
    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    diag.len = 0;
    try std.testing.expectError(error.InsufficientSpace, pullEntries(std.testing.allocator, std.testing.io, &environ, root, &huge, .{ .catalogue = true }, true, &out.writer, .plain, &diag));
    try std.testing.expectEqual(@as(usize, 0), out.written().len);
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "free; free some space or choose fewer entries") != null);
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
