//! `nuclis model inspect`: judges a Hub file from its directory alone, before
//! any download, and `inspect --pull` fetches exactly what it judged.
//!
//! Remote inspection reads the file's head through `readRange` until the
//! GGUF directory parses (bounded by the parser's 64 MiB limit): the adapter
//! binding makes a file runnable, the catalogue pinning the Hub digest makes
//! it supported, and otherwise the first offending tensor or encoding is the
//! verdict. A safetensors set is read header by header; `--against`,
//! `--layout`, and `--context` build on the inventory either way.
//! `root.zig` re-exports the public surface.
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const catalog = app.catalog;
const audio_catalog = app.audio.catalog;
const inspection = @import("../inspect.zig");
const compare = app.inventory;
const layouts = app.layout;
const memories = app.memory;
const kit = @import("term").ui;
const Allocator = std.mem.Allocator;

const model_root = @import("root.zig");
const pull_cmd = @import("pull.zig");

const registry_mod = app.registry;
const Role = registry_mod.Role;
const modelsDir = registry_mod.modelsDir;

const PullOptions = model_root.PullOptions;
const pull = pull_cmd.pull;
const hexOrNull = pull_cmd.hexOrNull;
const renderHeader = pull_cmd.renderHeader;
const choices = pull_cmd.choices;
const renderSelection = pull_cmd.renderSelection;
const listFailure = pull_cmd.listFailure;
const hubFailure = pull_cmd.hubFailure;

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
    pub const Binding = struct { profile: []const u8, layers: []const inference.chat.LayerKind };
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
pub fn cardText(arena: Allocator, card: hf.Card) !?[]const u8 {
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
pub const HubRange = struct {
    client: hf.Client,
    request: hf.Request,
    pub fn read(self: *HubRange, start: u64, count: usize) ![]u8 {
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
/// and `head` holding what was read, for the caller to judge. The caller
/// keeps `head` until the document is freed.
pub fn fetchHead(gpa: Allocator, reader: anytype, file: []const u8, size: u64, head: *std.ArrayList(u8), requests: *usize, rejection: *inference.gguf.Rejection, diag: *config.Diagnostic) !inference.gguf.Document {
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
    // A LoRA adapter is no model of its own: it runs over a base with `--lora`.
    if (doc.string("general.type")) |general_type| if (std.mem.eql(u8, general_type, "adapter")) return loraVerdict(arena, gpa, doc);
    // A decision, embedding, or speech model's GGUF has no text adapter;
    // its own command opens it, and the pinned digest is the check.
    if (in_catalog and pinned.?.file.role == .main and pinned.?.artifact.kind != .generation) {
        const a = pinned.?.artifact;
        return .{ .status = .supported, .catalog = a.name, .role = .main, .reason = try arena.print("index entry {s}, run by `{s}` (architecture \"{s}\"); the Hub's digest at this commit equals the pinned one", .{ a.name, catalog.command(a.kind), architecture }) };
    }
    if (audio_catalog.isCohereTranscribe(doc)) {
        _ = inference.transcription.file.bind(gpa, doc) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return .{ .status = .not_runnable, .reason = try arena.print("transcription model (architecture \"{s}\"); its binding rejects the file: {s}", .{ architecture, @errorName(err) }) },
        };
        return .{ .status = .runnable, .reason = try arena.print("transcription model (architecture \"{s}\"), run by `nuclis transcribe` on the CPU", .{architecture}) };
    }
    if (std.mem.eql(u8, architecture, inference.transcription.stream.architecture)) {
        var refusal: inference.transcription.stream.Refusal = .{};
        _ = inference.transcription.stream.bindDiagnosed(gpa, doc, &refusal) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return .{ .status = .not_runnable, .reason = try arena.print("transcription model (architecture \"{s}\"); its binding rejects the file: {s}{s}{s}", .{ architecture, @errorName(err), if (refusal.name() != null) " at " else "", refusal.name() orelse "" }) },
        };
        return .{ .status = .runnable, .reason = try arena.print("transcription model (architecture \"{s}\", Nemotron 3.5 ASR), run by `nuclis transcribe`", .{architecture}) };
    }
    const adapter = inference.chat.adapterFor(architecture) orelse {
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
    for (doc.tensors) |tensor| if (!inference.chat.registry.executableEncoding(adapter, tensor.encoding_id) and
        !inference.chat.registry.unusedTensor(adapter, doc, tensor.name))
    {
        const encoding = try encodingLabel(arena, tensor.encoding_id);
        return .{
            .status = .not_runnable,
            .reason = try arena.print("tensor {s} uses encoding {s}, outside the {s} adapter's executable set", .{ tensor.name, encoding, @tagName(adapter) }),
            .tensor = try arena.dupe(u8, tensor.name),
            .encoding = encoding,
        };
    };
    const summary = inference.chat.registry.validate(adapter, gpa, doc) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return .{ .status = .not_runnable, .reason = try arena.print("the {s} adapter rejects the file: {s}{s}", .{ @tagName(adapter), @errorName(err), try againstHint(arena, architecture) }) },
    };
    const layers = try arena.dupe(inference.chat.LayerKind, summary.layer_kinds);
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

/// The verdict on a `general.type = adapter` directory: runnable over a base
/// of its architecture when `inference.lora.inspectHeader` accepts it.
fn loraVerdict(arena: Allocator, gpa: Allocator, doc: *const inference.gguf.Document) !Verdict {
    const s = inference.lora.inspectHeader(gpa, doc, null) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => return .{ .status = .not_runnable, .reason = try arena.print("LoRA adapter rejected: {s}", .{@errorName(err)}) },
    };
    const alpha = if (s.alpha) |a| try arena.print("{d}", .{a}) else "rank";
    const rank = if (s.min_rank == s.max_rank) try arena.print("rank {d}", .{s.max_rank}) else try arena.print("rank {d}–{d}", .{ s.min_rank, s.max_rank });
    return .{ .status = .runnable, .reason = try arena.print("adapter (lora, {s}, {d} sites, {s}, alpha {s}); load with --lora on a {s} model", .{ s.architecture, s.sites, rank, alpha, s.architecture }) };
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

pub fn writeGgufString(w: *std.Io.Writer, text: []const u8) !void {
    try w.writeInt(u64, text.len, .little);
    try w.writeAll(text);
}

/// Serializes a hydrated directory (the adapter's inventory fixture) back
/// into GGUF wire format, with an optional edit, so the inspection path is
/// tested on the real tensor set without a model download. The tokenizer's
/// arrays, whose values the fixture omits, keep their counts with empty
/// strings and zeros (the binding checks the vocabulary's count).
pub fn serializeDirectory(alloc: Allocator, doc: inference.gguf.Document, mutation: Mutation) ![]u8 {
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
    var doc = try inference.transcription.file.inventoryDocument(gpa);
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
    var doc = try inference.transcription.stream.inventoryDocument(gpa);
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
    var inventory = try inference.chat.test_inventory.inkling2(gpa);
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

pub fn writeTestShard(alloc: Allocator, arch: []const u8, split_no: u16, split_count: u16, total_tensors: i32, tensor_name: []const u8, fill_f32: f32) ![]u8 {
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

/// A small LoRA adapter GGUF over `arch`: one rank-2 F32 pair on
/// `blk.0.attn_q.weight` (in 4, out 3), with `adapter.lora.alpha` 4; without
/// its `lora_b` when `broken`. Data follows the 32-byte-aligned directory.
pub fn writeTestLora(alloc: Allocator, arch: []const u8, broken: bool) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(alloc);
    errdefer out.deinit();
    const w = &out.writer;
    const Pair = struct { name: []const u8, dims: [2]u64, offset: u64 };
    const all = [_]Pair{
        .{ .name = "blk.0.attn_q.weight.lora_a", .dims = .{ 4, 2 }, .offset = 0 },
        .{ .name = "blk.0.attn_q.weight.lora_b", .dims = .{ 2, 3 }, .offset = 32 },
    };
    const tensors = if (broken) all[0..1] else all[0..];
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, tensors.len, .little);
    try w.writeInt(u64, 4, .little);
    try writeGgufString(w, "general.architecture");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, arch);
    try writeGgufString(w, "general.type");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, "adapter");
    try writeGgufString(w, "adapter.type");
    try w.writeInt(u32, 8, .little);
    try writeGgufString(w, "lora");
    try writeGgufString(w, "adapter.lora.alpha");
    try w.writeInt(u32, 6, .little);
    try w.writeInt(u32, @bitCast(@as(f32, 4)), .little);
    for (tensors) |t| {
        try writeGgufString(w, t.name);
        try w.writeInt(u32, 2, .little);
        for (t.dims) |d| try w.writeInt(u64, d, .little);
        try w.writeInt(u32, 0, .little);
        try w.writeInt(u64, t.offset, .little);
    }
    try w.splatByteAll(0, (32 - out.written().len % 32) % 32);
    for (0..8 + 6) |i| try w.writeInt(u32, @bitCast(@as(f32, @floatFromInt(i)) * 0.125), .little);
    try w.splatByteAll(0, 8);
    return out.toOwnedSlice();
}

test "inspect judges a LoRA adapter by its directory, and names why one is refused" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const id: Identity = .{ .name = null, .repo = "someone/style-lora", .file = "style.gguf", .requested_revision = "main", .revision = "main", .size = 0, .sha256 = "" };
    for ([_]bool{ false, true }) |broken| {
        const bytes = try writeTestLora(gpa, "qwen4exp", broken);
        defer gpa.free(bytes);
        var reader: std.Io.Reader = .fixed(bytes);
        var doc = try inference.gguf.parse(gpa, &reader, bytes.len, .{});
        defer doc.deinit();
        const verdict = try judge(arena, gpa, &doc, id);
        if (broken) {
            try std.testing.expectEqual(.not_runnable, verdict.status);
            try std.testing.expectEqualStrings("LoRA adapter rejected: MissingLoraPair", verdict.reason);
        } else {
            try std.testing.expectEqual(.runnable, verdict.status);
            try std.testing.expectEqualStrings("adapter (lora, qwen4exp, 1 sites, rank 2, alpha 4); load with --lora on a qwen4exp model", verdict.reason);
        }
    }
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
