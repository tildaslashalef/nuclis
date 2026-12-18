//! `--lora` and `models.<name>.loras`: each adapter reference resolved to a
//! file before the engine opens. A path or a name under `<root>/loras`
//! resolves through `paths.loraPath`; a Hub URL naming a GGUF is fetched
//! once into `<root>/loras/<owner>/<repo>/<file>` with its provenance
//! sidecar, and only after its remote directory proved it an adapter for
//! the base model's architecture (`inference.lora.inspectHeader`), so a
//! wrong file costs one header read, never a download. A file already there
//! whose sidecar names the same repository and file is reused without a
//! request. Every adapter's header is checked against the base before the
//! open, so a refusal names the file and the reason (docs/engine/lora.md).
const std = @import("std");
const hf = @import("huggingface");
const inference = @import("inference");
const app = @import("app");
const config = app.config;
const paths = app.paths;
const registry = app.registry;
const interrupt = app.interrupt;
const kit = @import("term").ui;
const inspect_cmd = @import("model/inspect.zig");
const pull_cmd = @import("model/pull.zig");
const Allocator = std.mem.Allocator;

/// One `--lora` value: the reference and the factor on its delta.
pub const ParsedArg = struct { ref: []const u8, scale: f32 = 1.0 };

/// Splits `raw` at its `:<scale>` (`config.splitLoraScale`), unless `raw`
/// is itself an existing file, whose name may hold a colon.
/// `InvalidLoraSpec` for an empty value, an empty reference, or a scale
/// that is not a finite number.
pub fn parseArg(io: std.Io, raw: []const u8) !ParsedArg {
    return parseArgIn(io, .cwd(), raw);
}

fn parseArgIn(io: std.Io, base: std.Io.Dir, raw: []const u8) !ParsedArg {
    if (raw.len == 0) return error.InvalidLoraSpec;
    if (base.access(io, raw, .{})) |_| return .{ .ref = raw } else |_| {}
    const split = config.splitLoraScale(raw) orelse return error.InvalidLoraSpec;
    return .{ .ref = split.path, .scale = split.scale };
}

/// Whether `ref` names the Hub (fetched) rather than a local file.
pub fn isHubUrl(ref: []const u8) bool {
    const prefixes = [_][]const u8{ "https://huggingface.co/", "http://huggingface.co/", "https://www.huggingface.co/", "https://hf.co/", "http://hf.co/", "huggingface.co/", "hf.co/" };
    for (prefixes) |p| if (std.ascii.startsWithIgnoreCase(ref, p)) return true;
    return false;
}

/// The adapters to open with, as files. Owns every path in `specs`.
pub const Resolved = struct {
    arena: std.heap.ArenaAllocator,
    specs: []const inference.lora.Spec = &.{},

    pub fn init(alloc: Allocator) Resolved {
        return .{ .arena = .init(alloc) };
    }
    pub fn deinit(self: *Resolved) void {
        self.arena.deinit();
    }
};

/// `raw_args` (the `--lora` values) when any were given, else `configured`
/// (the model entry's `loras`), resolved to files for the model at
/// `model_path`. Nothing is read without an adapter. A Hub URL not yet
/// under `<root>/loras` is checked by its remote header and downloaded
/// (progress on stderr; Ctrl-C removes the partial, SIGTERM keeps it). On
/// failure `diag` names the adapter and the reason. `alloc` must be
/// thread safe (the download's workers share it).
pub fn resolve(alloc: Allocator, io: std.Io, env: *const std.process.Environ.Map, raw_args: []const []const u8, configured: []const config.LoraEntry, root_dir: ?[]const u8, model_path: []const u8, diag: *config.Diagnostic) !Resolved {
    return resolveWith(alloc, io, .{ .network = env }, raw_args, configured, root_dir, model_path, diag);
}

/// `resolve` for `configured` without the network: a Hub adapter not yet
/// downloaded is `LoraNotDownloaded`. The agent's `/model` switch uses it,
/// where a download's progress would cut through the screen.
pub fn resolveCached(alloc: Allocator, io: std.Io, configured: []const config.LoraEntry, root_dir: ?[]const u8, model_path: []const u8, diag: *config.Diagnostic) !Resolved {
    return resolveWith(alloc, io, .cached, &.{}, configured, root_dir, model_path, diag);
}

const Reach = union(enum) { cached, network: *const std.process.Environ.Map };

fn resolveWith(alloc: Allocator, io: std.Io, reach: Reach, raw_args: []const []const u8, configured: []const config.LoraEntry, root_dir: ?[]const u8, model_path: []const u8, diag: *config.Diagnostic) !Resolved {
    var out: Resolved = .init(alloc);
    errdefer out.deinit();
    const count = if (raw_args.len > 0) raw_args.len else configured.len;
    if (count == 0) return out;
    if (count > inference.lora.max_adapters) {
        diag.set("{d} LoRA adapters given; at most {d} load at once", .{ count, inference.lora.max_adapters });
        return error.LimitExceeded;
    }
    const arena = out.arena.allocator();
    const base_arch = try baseArchitecture(arena, io, model_path, diag);
    const specs = try arena.alloc(inference.lora.Spec, count);
    for (specs, 0..) |*spec, i| {
        var item: ParsedArg = .{ .ref = "", .scale = 1.0 };
        if (raw_args.len > 0) {
            item = parseArg(io, raw_args[i]) catch |err| {
                diag.set("--lora {s}: give a path, a name under ~/.nuclis/loras, or a Hub URL, optionally followed by :<scale> (a finite number)", .{raw_args[i]});
                return err;
            };
        } else item = .{ .ref = configured[i].path, .scale = configured[i].scale };
        const path = if (isHubUrl(item.ref))
            try fromHub(arena, alloc, io, reach, item.ref, root_dir, base_arch, diag)
        else
            try fromDisk(arena, io, item.ref, root_dir, diag);
        try checkLocal(arena, alloc, io, path, item.ref, base_arch, diag);
        spec.* = .{ .path = path, .scale = item.scale };
    }
    out.specs = specs;
    return out;
}

/// `general.architecture` of the base model's first file; the directory
/// alone is read.
fn baseArchitecture(arena: Allocator, io: std.Io, model_path: []const u8, diag: *config.Diagnostic) ![]const u8 {
    var doc = inference.gguf.open(arena, io, model_path, .{}) catch |err| {
        diag.set("{s}: cannot read the base model's header to match its adapters ({s})", .{ model_path, @errorName(err) });
        return err;
    };
    defer doc.deinit();
    const arch = doc.string("general.architecture") orelse {
        diag.set("{s}: the base model declares no general.architecture, so no adapter can be matched to it", .{model_path});
        return error.InvalidMetadata;
    };
    return arena.dupe(u8, arch);
}

fn fromDisk(arena: Allocator, io: std.Io, ref: []const u8, root_dir: ?[]const u8, diag: *config.Diagnostic) ![]const u8 {
    const path = paths.loraPath(arena, io, ref, root_dir) catch |err| {
        switch (err) {
            error.InvalidLoraPath => diag.set("LoRA {s}: a name under ~/.nuclis/loras may not contain '..'", .{ref}),
            error.AmbiguousLoraName => diag.set("LoRA {s}: several files under ~/.nuclis/loras have that name; give its path below loras/ (`nuclis agent --lora <Tab>` lists them)", .{ref}),
            error.MissingHome => diag.set("LoRA {s}: not a file here, and no home directory to look under (set HOME or NUCLIS_HOME)", .{ref}),
            else => {},
        }
        return err;
    };
    std.Io.Dir.cwd().access(io, path, .{}) catch |err| {
        diag.set("LoRA {s}: no file at {s} (a path, a name under ~/.nuclis/loras, or a Hub URL)", .{ ref, path });
        return err;
    };
    return path;
}

/// Refuses an adapter whose header does not fit the base, naming why,
/// before the engine maps anything.
fn checkLocal(arena: Allocator, gpa: Allocator, io: std.Io, path: []const u8, ref: []const u8, base_arch: []const u8, diag: *config.Diagnostic) !void {
    var doc = inference.gguf.open(arena, io, path, .{}) catch |err| {
        diag.set("LoRA {s}: {s} is not a GGUF nuclis reads ({s})", .{ ref, path, @errorName(err) });
        return err;
    };
    defer doc.deinit();
    _ = inference.lora.inspectHeader(gpa, &doc, base_arch) catch |err| {
        explainRefusal(diag, ref, doc.string("general.architecture"), base_arch, err, "");
        return err;
    };
}

/// The reason an adapter's directory was refused, in one sentence.
fn explainRefusal(diag: *config.Diagnostic, ref: []const u8, arch: ?[]const u8, base_arch: []const u8, err: anyerror, tail: []const u8) void {
    switch (err) {
        error.NotAnAdapter => diag.set("LoRA {s}: not an adapter (its general.type is not \"adapter\"){s}", .{ ref, tail }),
        error.UnsupportedAdapterType => diag.set("LoRA {s}: an adapter, but not a LoRA (adapter.type is not \"lora\"){s}", .{ ref, tail }),
        error.AdapterArchitectureMismatch => diag.set("LoRA {s}: made for {s}, and the model is {s}{s}", .{ ref, arch orelse "?", base_arch, tail }),
        error.UnsupportedTensorEncoding => diag.set("LoRA {s}: its tensors must be F32, F16, or BF16{s}", .{ ref, tail }),
        error.MissingLoraPair => diag.set("LoRA {s}: a lora_a tensor without its lora_b, or the reverse{s}", .{ ref, tail }),
        error.InvalidLoraShape => diag.set("LoRA {s}: a pair whose shapes do not agree, or a rank above {d}{s}", .{ ref, inference.lora.max_lora_rank, tail }),
        else => diag.set("LoRA {s}: refused ({s}){s}", .{ ref, @errorName(err), tail }),
    }
}

/// A relative path that stays below the directory it is joined to.
fn safeRelative(path: []const u8) bool {
    if (path.len == 0 or std.fs.path.isAbsolute(path) or std.mem.indexOfScalar(u8, path, '\\') != null) return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |part| if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
    return true;
}

/// Where a Hub adapter lives under `<root>/loras`, from its URL.
const HubTarget = struct {
    repo: []const u8,
    file: []const u8,
    revision: ?[]const u8,
    dest: []const u8,
    sidecar: []const u8,
};

fn hubTarget(arena: Allocator, ref: []const u8, root_dir: ?[]const u8, diag: *config.Diagnostic) !HubTarget {
    const parsed = (hf.parseReference(arena, ref) catch |err| {
        diag.set("LoRA {s}: not a Hub file URL ({s}); give https://huggingface.co/<owner>/<repo>/blob/<revision>/<file>.gguf", .{ ref, @errorName(err) });
        return error.InvalidLoraSpec;
    }) orelse {
        diag.set("LoRA {s}: not a Hub file URL; give https://huggingface.co/<owner>/<repo>/blob/<revision>/<file>.gguf", .{ref});
        return error.InvalidLoraSpec;
    };
    const file = parsed.file orelse {
        diag.set("LoRA {s}: names a repository, not a file; give …/blob/<revision>/<file>.gguf", .{ref});
        return error.InvalidLoraSpec;
    };
    if (!safeRelative(parsed.repo) or std.mem.count(u8, parsed.repo, "/") != 1 or !safeRelative(file)) {
        diag.set("LoRA {s}: the repository or file would leave ~/.nuclis/loras", .{ref});
        return error.InvalidLoraPath;
    }
    if (hf.format(file) != .gguf) {
        diag.set("LoRA {s}: an adapter is a .gguf file", .{ref});
        return error.InvalidLoraSpec;
    }
    const root = root_dir orelse {
        diag.set("LoRA {s}: no home directory to download into (set HOME or NUCLIS_HOME)", .{ref});
        return error.MissingHome;
    };
    const dest = try std.fs.path.join(arena, &.{ try paths.lorasPath(arena, root), parsed.repo, file });
    return .{ .repo = parsed.repo, .file = file, .revision = parsed.revision, .dest = dest, .sidecar = try registry.sidecarPath(arena, dest) };
}

/// Whether `t.dest` is a finished download of the file the URL names: its
/// sidecar records the same repository and file, its size, and the commit
/// when the URL pins one (any commit for `main` or no revision). Reads the
/// filesystem only.
fn isCached(arena: Allocator, io: std.Io, t: HubTarget) bool {
    const stat = std.Io.Dir.cwd().statFile(io, t.dest, .{}) catch return false;
    const sidecar = (registry.readSidecar(arena, io, .cwd(), t.sidecar) catch return false) orelse return false;
    if (!std.mem.eql(u8, sidecar.repo, t.repo) or !std.mem.eql(u8, sidecar.file, t.file) or sidecar.size != stat.size) return false;
    const wanted = t.revision orelse return true;
    if (std.mem.eql(u8, wanted, "main")) return true;
    const have = sidecar.revision orelse return false;
    if (std.mem.eql(u8, have, wanted)) return true;
    // An abbreviated commit names the recorded one when it prefixes it.
    return wanted.len >= 7 and wanted.len < have.len and isHex(wanted) and std.mem.startsWith(u8, have, wanted);
}

fn isHex(text: []const u8) bool {
    for (text) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

fn fromHub(arena: Allocator, gpa: Allocator, io: std.Io, reach: Reach, ref: []const u8, root_dir: ?[]const u8, base_arch: []const u8, diag: *config.Diagnostic) ![]const u8 {
    const t = try hubTarget(arena, ref, root_dir, diag);
    if (isCached(arena, io, t)) return t.dest;
    const env = switch (reach) {
        .cached => {
            diag.set("LoRA {s} is not downloaded yet; start with `--lora {s}` once to fetch it", .{ ref, ref });
            return error.LoraNotDownloaded;
        },
        .network => |e| e,
    };
    try download(arena, gpa, io, env, ref, t, base_arch, diag);
    return t.dest;
}

/// Pins the commit, reads the remote directory and refuses a file that is
/// not an adapter for `base_arch` before any weight byte moves, then
/// downloads it verified to `t.dest` (through `<dest>.partial`) and writes
/// its sidecar.
fn download(arena: Allocator, gpa: Allocator, io: std.Io, env: *const std.process.Environ.Map, ref: []const u8, t: HubTarget, base_arch: []const u8, diag: *config.Diagnostic) !void {
    var client = hf.Client.init(gpa, io, env);
    var request: hf.Request = .{ .repo_id = t.repo, .revision = t.revision orelse "main", .filename = t.file, .exact = true, .destination = t.dest };
    var remote = client.list(request) catch |err| return pull_cmd.listFailure(err, arena, client, request, t.repo, diag);
    defer remote.deinit();
    const listed = for (remote.files) |f| {
        if (std.mem.eql(u8, f.name, t.file)) break f;
    } else {
        diag.set("LoRA {s}: no GGUF named {s} in {s} at that revision", .{ ref, t.file, t.repo });
        return error.FileNotFound;
    };
    // The bytes judged are the bytes downloaded: both at this commit.
    const commit = try arena.dupe(u8, &remote.revision);
    request.revision = commit;
    {
        var reader: inspect_cmd.HubRange = .{ .client = client, .request = request };
        var head: std.ArrayList(u8) = .empty;
        defer head.deinit(gpa);
        var requests: usize = 0;
        var rejection: inference.gguf.Rejection = .{};
        var doc = inspect_cmd.fetchHead(gpa, &reader, t.file, listed.size, &head, &requests, &rejection, diag) catch |err| {
            if (diag.len == 0) diag.set("LoRA {s}: its directory is not a GGUF nuclis reads ({s}); nothing downloaded", .{ ref, @errorName(err) });
            return err;
        };
        defer doc.deinit();
        _ = inference.lora.inspectHeader(gpa, &doc, base_arch) catch |err| {
            explainRefusal(diag, ref, doc.string("general.architecture"), base_arch, err, "; nothing downloaded");
            return err;
        };
    }

    interrupt.install();
    interrupt.installTerminate();
    const started: std.Io.Timestamp = .now(io, .awake);
    var display: pull_cmd.Display = .{
        .io = io,
        .ui = kit.Ui.detect(env, io, std.Io.File.stderr()),
        .offset_s = kit.values.utcOffset(std.Io.Timestamp.now(io, .real).toSeconds()),
        .started = started,
        .file = t.file,
        .count = 1,
        .file_size = listed.size,
        .total = listed.size,
    };
    client.progress = .{ .context = &display, .update = pull_cmd.Display.update };
    var result = client.download(request) catch |err| switch (err) {
        error.Canceled => {
            display.fail();
            diag.set("interrupted; the partial download of {s} was removed", .{t.file});
            return error.Cancelled;
        },
        error.Paused => {
            display.fail();
            diag.set("stopped; the partial download of {s} was kept, and running again continues it", .{t.file});
            return error.Cancelled;
        },
        error.DownloadInProgress => {
            display.fail();
            diag.set("{s}: another nuclis is downloading this file", .{t.dest});
            return err;
        },
        error.ExistingFileMismatch => {
            display.fail();
            diag.set("{s}: a file nuclis never verified is there and differs from the Hub's; move it away", .{t.dest});
            return err;
        },
        else => {
            display.fail();
            return pull_cmd.hubFailure(err, t.repo, diag);
        },
    };
    defer result.deinit();
    const files = switch (result.outcome) {
        .downloaded => |files| files,
        .selection_required => return error.SelectionRequired,
    };
    if (files.len != 1) return error.SelectionRequired;
    const got = files[0];
    var stamp: [20]u8 = undefined;
    try registry.writeSidecar(arena, io, .cwd(), t.sidecar, .{
        .repo = t.repo,
        .file = t.file,
        .revision = commit,
        .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(got.sha256, .lower)),
        .size = got.size,
        // The adapter is its repository's main file; the registry has no
        // role of its own for one.
        .role = .main,
        .downloaded_at = registry.rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds()),
        .nuclis_version = registry.version,
        .git_blob = try pull_cmd.hexOrNull(arena, got.remote.git_oid),
    });
}

// ----- tests -----

test "a --lora value: a scale after the last colon past the last slash, or a file as named" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "odd:2", .data = "GGUF" });
    const Case = struct { raw: []const u8, ref: []const u8, scale: f32 };
    const cases = [_]Case{
        .{ .raw = "style.gguf", .ref = "style.gguf", .scale = 1 },
        .{ .raw = "style.gguf:1.8", .ref = "style.gguf", .scale = 1.8 },
        .{ .raw = "style:-0.5", .ref = "style", .scale = -0.5 },
        .{ .raw = "style:0", .ref = "style", .scale = 0 },
        .{ .raw = "./a/b.gguf:2", .ref = "./a/b.gguf", .scale = 2 },
        .{ .raw = "/abs/b.gguf", .ref = "/abs/b.gguf", .scale = 1 },
        .{ .raw = "https://huggingface.co/o/r/blob/main/a.gguf", .ref = "https://huggingface.co/o/r/blob/main/a.gguf", .scale = 1 },
        .{ .raw = "https://hf.co/o/r/resolve/main/a.gguf:0.75", .ref = "https://hf.co/o/r/resolve/main/a.gguf", .scale = 0.75 },
        // An existing file keeps its colon.
        .{ .raw = "odd:2", .ref = "odd:2", .scale = 1 },
    };
    for (cases) |case| {
        const got = try parseArgIn(io, tmp.dir, case.raw);
        try std.testing.expectEqualStrings(case.ref, got.ref);
        try std.testing.expectEqual(case.scale, got.scale);
    }
    for ([_][]const u8{ "", ":2", "a.gguf:", "a.gguf:x", "a.gguf:inf", "a.gguf:nan", "https://hf.co/o/r/blob/main/a.gguf:" }) |raw| {
        try std.testing.expectError(error.InvalidLoraSpec, parseArgIn(io, tmp.dir, raw));
    }
    try std.testing.expect(isHubUrl("https://huggingface.co/o/r/blob/main/a.gguf"));
    try std.testing.expect(isHubUrl("HF.co/o/r/blob/main/a.gguf"));
    try std.testing.expect(!isHubUrl("owner/repo/a.gguf"));
    try std.testing.expect(!isHubUrl("./huggingface.co/a.gguf"));
}

test "no adapters resolves to none without reading anything" {
    var diag: config.Diagnostic = .{};
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    var none = try resolve(std.testing.allocator, std.testing.io, &env, &.{}, &.{}, null, "/nonexistent/model.gguf", &diag);
    defer none.deinit();
    try std.testing.expectEqual(@as(usize, 0), none.specs.len);
    const many = [_][]const u8{ "a", "b", "c", "d", "e", "f", "g", "h", "i" };
    try std.testing.expectError(error.LimitExceeded, resolve(std.testing.allocator, std.testing.io, &env, &many, &.{}, null, "/nonexistent/model.gguf", &diag));
}

test "a downloaded Hub adapter is reused from its sidecar with no request" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);
    const base = try inspect_cmd.writeTestLora(gpa, "qwen4exp", false);
    defer gpa.free(base);
    // A base model only needs its architecture here: an adapter's header
    // carries one too.
    try tmp.dir.writeFile(io, .{ .sub_path = "base.gguf", .data = base });
    const model_path = try std.fs.path.join(gpa, &.{ root, "base.gguf" });
    defer gpa.free(model_path);
    const adapter = try inspect_cmd.writeTestLora(gpa, "qwen4exp", false);
    defer gpa.free(adapter);
    try tmp.dir.createDirPath(io, "loras/someone/style-lora/sub");
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/someone/style-lora/sub/style.gguf", .data = adapter });
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    try registry.writeSidecar(arena_state.allocator(), io, tmp.dir, "loras/someone/style-lora/sub/style.gguf.nuclis.json", .{
        .repo = "someone/style-lora",
        .file = "sub/style.gguf",
        .revision = "0123456789abcdef0123456789abcdef01234567",
        .sha256 = &@as([64]u8, @splat('a')),
        .size = adapter.len,
        .role = .main,
        .downloaded_at = "2026-12-18T00:00:00Z",
        .nuclis_version = "test",
    });

    // An environment with no network reach would fail any request: the
    // `cached` reach proves none is made.
    var diag: config.Diagnostic = .{};
    const urls = [_]config.LoraEntry{
        .{ .path = "https://huggingface.co/someone/style-lora/blob/main/sub/style.gguf", .scale = 0.5 },
        .{ .path = "https://hf.co/someone/style-lora/resolve/0123456789abcdef0123456789abcdef01234567/sub/style.gguf" },
        .{ .path = "hf.co/someone/style-lora/blob/0123456/sub/style.gguf" },
    };
    var cached = try resolveCached(gpa, io, &urls, root, model_path, &diag);
    defer cached.deinit();
    const want = try std.fs.path.join(gpa, &.{ root, "loras", "someone/style-lora", "sub/style.gguf" });
    defer gpa.free(want);
    try std.testing.expectEqual(@as(usize, 3), cached.specs.len);
    for (cached.specs) |spec| try std.testing.expectEqualStrings(want, spec.path);
    try std.testing.expectEqual(@as(f32, 0.5), cached.specs[0].scale);
    try std.testing.expectEqual(@as(f32, 1), cached.specs[1].scale);

    // Another commit, or a file the sidecar does not record, is not here.
    const other = [_]config.LoraEntry{.{ .path = "https://huggingface.co/someone/style-lora/blob/fedcba9876543210fedcba9876543210fedcba98/sub/style.gguf" }};
    try std.testing.expectError(error.LoraNotDownloaded, resolveCached(gpa, io, &other, root, model_path, &diag));
    const missing = [_]config.LoraEntry{.{ .path = "https://huggingface.co/someone/style-lora/blob/main/other.gguf" }};
    try std.testing.expectError(error.LoraNotDownloaded, resolveCached(gpa, io, &missing, root, model_path, &diag));

    // An adapter for another architecture is refused by its header.
    const foreign = try inspect_cmd.writeTestLora(gpa, "gemma4", false);
    defer gpa.free(foreign);
    try tmp.dir.writeFile(io, .{ .sub_path = "loras/foreign.gguf", .data = foreign });
    const by_name = [_]config.LoraEntry{.{ .path = "foreign" }};
    try std.testing.expectError(error.AdapterArchitectureMismatch, resolveCached(gpa, io, &by_name, root, model_path, &diag));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "made for gemma4, and the model is qwen4exp") != null);
}

test "a Hub URL or a name that would leave ~/.nuclis/loras is refused" {
    const gpa = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    // `parseReference` refuses traversal itself; either way nothing escapes.
    for ([_][]const u8{
        "https://huggingface.co/o/r/blob/main/../../etc/x.gguf",
        "https://huggingface.co/o/r/blob/main/a/%2E%2E/x.gguf",
        "https://huggingface.co/o/r/blob/main/README.md",
        "https://huggingface.co/o/r",
    }) |url| {
        if (hubTarget(arena, url, "/root", &diag)) |_| return error.TestUnexpectedResult else |_| {}
    }
    const ok = try hubTarget(arena, "https://huggingface.co/o/r/blob/main/d/a.gguf", "/root", &diag);
    try std.testing.expectEqualStrings("/root/loras/o/r/d/a.gguf", ok.dest);
    try std.testing.expectEqualStrings("/root/loras/o/r/d/a.gguf.nuclis.json", ok.sidecar);
    try std.testing.expect(!safeRelative("../x"));
    try std.testing.expect(!safeRelative("/x"));
    try std.testing.expect(!safeRelative("a//b"));
    try std.testing.expect(safeRelative("a/b.gguf"));
    // A `../` path is the user's own, but `..` inside a name under loras/ is not.
    try std.testing.expectError(error.InvalidLoraPath, fromDisk(arena, std.testing.io, "owner/../../x.gguf", "/root", &diag));
}
