//! Decision models by name: resolve a name to a checkpoint directory (the
//! registry first, then the decision catalogue, then a path), find what is
//! pulled, and list every decision model with its budget. Shared by `nuclis
//! decide` and the API; the text catalogue's names are refused.
const std = @import("std");
const inference = @import("inference");
const config = @import("../config.zig");
const catalog = @import("../catalog.zig");
const registry_mod = @import("../registry.zig");
const response = @import("response.zig");

const profile = inference.profiles.laya;

/// The checkpoint directory `name` names, in order: a registry entry (which
/// must be of kind `decision`), a decision catalogue name, else a directory
/// (as given when absolute or `./`, else under `<root>/models`). A text
/// model's name is refused. With `paths` false (the server), a name the
/// registry and the catalogue do not know is `ModelNotFound`, never a path.
pub fn resolve(arena: std.mem.Allocator, root: ?[]const u8, registry: config.Models, name: []const u8, paths: bool, diag: *config.Diagnostic) ![]const u8 {
    // An entry of overrides on a catalogue name locates nothing: the catalogue's files apply.
    if (registry.locator(name)) |entry| {
        if (entry.kind != .decision) {
            diag.set("{s} is a registry entry of a {s} model; `nuclis decide` opens a decision checkpoint (an entry with \"kind\": \"decision\")", .{ name, catalog.kindName(entry.kind orelse .generation) });
            return error.NotADecisionModel;
        }
        const located = if (entry.path) |p| p else if (entry.repo != null and entry.file != null) try std.fs.path.join(arena, &.{ entry.repo.?, entry.file.? }) else {
            diag.set("models.{s} locates nothing: give it path, or repo and file", .{name});
            return error.InvalidRegistryEntry;
        };
        const full = try catalog.underModels(arena, root, located, diag);
        // A path to the weights names their directory.
        return if (std.mem.endsWith(u8, full, ".safetensors")) std.fs.path.dirname(full) orelse full else full;
    }
    if (catalog.find(name)) |entry| {
        if (entry.kind == .decision) return catalog.checkpointDirectory(arena, try catalog.underModels(arena, root, "", diag), entry);
        diag.set("{s} is a {s} model of the catalogue; `nuclis decide` opens a decision checkpoint (laya)", .{ name, catalog.kindName(entry.kind) });
        return error.NotADecisionModel;
    }
    if (!paths) {
        diag.set("{s} is not a decision model of the registry or the catalogue (`GET /v1/models` lists them)", .{name});
        return error.ModelNotFound;
    }
    return catalog.underModels(arena, root, name, diag);
}

pub const Located = struct {
    /// The checkpoint directory.
    path: []const u8,
    identity: response.Identity,
};

/// `resolve`, then the weights' presence (`ModelFileNotFound` names the
/// pull that fetches them) and their provenance from the pull's sidecar.
pub fn locate(arena: std.mem.Allocator, io: std.Io, root: ?[]const u8, registry: config.Models, name: []const u8, paths: bool, diag: *config.Diagnostic) !Located {
    const path = try resolve(arena, root, registry, name, paths, diag);
    const entry = if (registry.locator(name) == null) catalog.findKind(name, .decision) else null;
    const weights = try std.fs.path.join(arena, &.{ path, if (entry) |e| std.fs.path.basename(e.main().path) else "model.safetensors" });
    std.Io.Dir.cwd().access(io, weights, .{}) catch {
        if (entry) |e|
            diag.set("{s}: not pulled yet (`nuclis model pull {s}` fetches it, {d} MB)", .{ name, e.name, e.totalSize() / 1_000_000 })
        else
            diag.set("{s}: no model.safetensors (a Laya checkpoint directory, a decision registry entry, or a decision catalogue name)", .{path});
        return error.ModelFileNotFound;
    };
    var identity: response.Identity = .{ .name = name };
    if (registry_mod.readSidecar(arena, io, .cwd(), try registry_mod.sidecarPath(arena, weights)) catch null) |sidecar| {
        identity.repo = sidecar.repo;
        identity.revision = sidecar.revision;
    }
    return .{ .path = path, .identity = identity };
}

/// A decision model of the catalogue or the registry, as it stands on disk.
pub const Listed = struct {
    name: []const u8,
    /// The catalogue's or the registry's, else the pull's.
    repo: ?[]const u8,
    revision: ?[]const u8,
    /// Null when the name resolves to nothing (no root, a bad entry).
    directory: ?[]const u8,
    present: bool,
    /// From `rl_agent_config.json` when it is present and valid.
    budget: ?profile.Budget,
};

/// Every decision model: the catalogue's, then the registry's decision
/// entries; a registry entry shadows the catalogue name it reuses, as in
/// `resolve`. `arena` owns everything.
pub fn list(arena: std.mem.Allocator, io: std.Io, root: ?[]const u8, registry: config.Models) ![]Listed {
    var out: std.ArrayList(Listed) = .empty;
    for (&catalog.artifacts) |*entry| {
        if (entry.kind != .decision or registry.locator(entry.name) != null) continue;
        try out.append(arena, try describe(arena, io, root, registry, entry.name, entry.repo, entry.revision));
    }
    for (registry.entries) |named| {
        // An entry of overrides is the catalogue's row above.
        if (named.entry.kind != .decision or !named.entry.locates()) continue;
        try out.append(arena, try describe(arena, io, root, registry, named.name, named.entry.repo, named.entry.revision));
    }
    return out.items;
}

fn describe(arena: std.mem.Allocator, io: std.Io, root: ?[]const u8, registry: config.Models, name: []const u8, repo: ?[]const u8, revision: ?[]const u8) !Listed {
    var listed: Listed = .{ .name = name, .repo = repo, .revision = revision, .directory = null, .present = false, .budget = null };
    var diag: config.Diagnostic = .{};
    const located = locate(arena, io, root, registry, name, false, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        error.ModelFileNotFound => {
            listed.directory = resolve(arena, root, registry, name, false, &diag) catch null;
            return listed;
        },
        else => return listed,
    };
    listed.directory = located.path;
    listed.present = true;
    if (located.identity.repo) |r| listed.repo = r;
    if (located.identity.revision) |r| listed.revision = r;
    const agent_path = try std.fs.path.join(arena, &.{ located.path, "rl_agent_config.json" });
    if (std.Io.Dir.cwd().readFileAlloc(io, agent_path, arena, .limited(1024 * 1024))) |bytes| {
        if (profile.parseAgentConfig(arena, bytes)) |agent| listed.budget = agent.budget else |_| {}
    } else |_| {}
    return listed;
}

test "model names resolve: decision entries, the catalogue, paths; text models refused" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var diag: config.Diagnostic = .{};
    const registry: config.Models = .{ .entries = &.{
        .{ .name = "nested", .entry = .{ .kind = .decision, .repo = "me/decisions", .file = "sub/model.safetensors" } },
        .{ .name = "local", .entry = .{ .kind = .decision, .path = "/data/laya" } },
        .{ .name = "qwen", .entry = .{ .repo = "unsloth/Qwen4-35B-A3B-GGUF", .file = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf" } },
    } };
    try std.testing.expectEqualStrings("/r/models/convaiinnovations/laya", try resolve(arena, "/r", registry, "laya", true, &diag));
    try std.testing.expectEqualStrings("/r/models/me/decisions/sub", try resolve(arena, "/r", registry, "nested", true, &diag));
    try std.testing.expectEqualStrings("/data/laya", try resolve(arena, "/r", registry, "local", true, &diag));
    try std.testing.expectEqualStrings("/r/models/me/finetune", try resolve(arena, "/r", registry, "me/finetune", true, &diag));
    try std.testing.expectEqualStrings("./here", try resolve(arena, null, registry, "./here", true, &diag));
    try std.testing.expectError(error.NotADecisionModel, resolve(arena, "/r", registry, "qwen", true, &diag));
    try std.testing.expectError(error.NotADecisionModel, resolve(arena, "/r", registry, "qwen4-35b-a3b", true, &diag));
    try std.testing.expectError(error.NotADecisionModel, resolve(arena, "/r", registry, "embeddinggemma-2", true, &diag));
    try std.testing.expectError(error.MissingHome, resolve(arena, null, registry, "laya", true, &diag));
    // The server names no path: an absolute, a dotted, or a climbing name is unknown.
    for ([_][]const u8{ "/etc", "./here", "../up", "me/finetune" }) |path|
        try std.testing.expectError(error.ModelNotFound, resolve(arena, "/r", registry, path, false, &diag));
    try std.testing.expectEqualStrings("/data/laya", try resolve(arena, "/r", registry, "local", false, &diag));
    try std.testing.expectError(error.PathEscapesModels, resolve(arena, "/r", registry, "me/../../etc", true, &diag));
}

test "the listing: catalogue then registry, nothing pulled under an empty root" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(std.testing.io, ".", arena);
    const tuned: config.NamedModel = .{ .name = "tuned", .entry = .{ .kind = .decision, .path = "/nowhere/tuned" } };
    const listed = try list(arena, std.testing.io, root, .{ .entries = &.{
        tuned,
        .{ .name = "qwen", .entry = .{ .repo = "unsloth/Qwen4-35B-A3B-GGUF", .file = "q.gguf" } },
    } });
    try std.testing.expectEqual(@as(usize, 2), listed.len);
    try std.testing.expectEqualStrings("laya", listed[0].name);
    try std.testing.expectEqualStrings("convaiinnovations/laya", listed[0].repo.?);
    try std.testing.expectEqualStrings("tuned", listed[1].name);
    for (listed) |l| try std.testing.expect(!l.present and l.budget == null);
    // A registry entry of the catalogue's name takes its place.
    const shadowed = try list(arena, std.testing.io, root, .{ .entries = &.{
        tuned,
        .{ .name = "laya", .entry = .{ .kind = .decision, .path = "/nowhere/laya" } },
    } });
    try std.testing.expectEqual(@as(usize, 2), shadowed.len);
    try std.testing.expectEqualStrings("tuned", shadowed[0].name);
    try std.testing.expectEqualStrings("/nowhere/laya", shadowed[1].directory.?);
    // An entry of overrides on the catalogue's name keeps its one catalogue row.
    const sparse: config.Models = .{ .entries = &.{.{ .name = "laya", .entry = .{ .kind = .decision, .ctx_size = 4096 } }} };
    const overridden = try list(arena, std.testing.io, root, sparse);
    try std.testing.expectEqual(@as(usize, 1), overridden.len);
    try std.testing.expectEqualStrings("convaiinnovations/laya", overridden[0].repo.?);
    var diag: config.Diagnostic = .{};
    try std.testing.expectEqualStrings(try resolve(arena, root, .{}, "laya", false, &diag), overridden[0].directory.?);
}
