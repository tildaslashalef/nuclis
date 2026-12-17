//! Which gates a change needs, from the paths it touches:
//!
//! - a file under `inference/src/families/<name>/` selects that family's fast
//!   gates, its CPU ones only when a CPU reference file changed (the family's
//!   `cpu.zig`, `inference/src/cpu/`, or `inference/src/core/`);
//! - a file of the shared engine asks for `make check-gpu` and selects every
//!   family's representative gate, and every fast CPU gate when the CPU
//!   reference itself changed;
//! - a file under `server/` or `app/` selects the server's fast gates.
//!
//! Anything else (documents, `cli/`, scripts) selects nothing here.
const std = @import("std");
const manifest = @import("manifest.zig");
const Allocator = std.mem.Allocator;
const Gate = manifest.Gate;

const families_prefix = manifest.families_dir ++ "/";

/// The engine code every family runs through.
pub const shared_engine = [_][]const u8{
    "inference/src/core/",
    "inference/src/text/",
    "inference/src/media/",
    "inference/src/cpu/",
    "inference/src/gpu/",
    "inference/src/blocks/",
    "inference/src/kinds/",
    "inference/src/engine/",
    "inference/src/root.zig",
    "inference/src/families.zig",
};

/// The shared code the CPU reference computes with.
pub const cpu_reference = [_][]const u8{
    "inference/src/cpu/",
    "inference/src/core/",
};

pub const application = [_][]const u8{ "server/", "app/" };

pub const server_family = "server";

fn under(path: []const u8, prefixes: []const []const u8) bool {
    for (prefixes) |prefix| {
        if (std.mem.endsWith(u8, prefix, "/")) {
            if (std.mem.startsWith(u8, path, prefix)) return true;
        } else if (std.mem.eql(u8, path, prefix)) {
            return true;
        }
    }
    return false;
}

/// The family directory `path` is under, or null.
pub fn familyOf(path: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, path, families_prefix)) return null;
    const rest = path[families_prefix.len..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse return null;
    if (slash == 0) return null;
    return rest[0..slash];
}

pub const Selection = struct {
    /// In manifest order, each once.
    gates: []const *const Gate,
    /// The shared engine changed: `make check-gpu` applies too.
    needs_check_gpu: bool,
};

/// The facts of a change the rules read.
const Impact = struct {
    /// Each touched family, true when its own CPU reference changed.
    families: std.array_hash_map.String(bool) = .empty,
    shared: bool = false,
    cpu_reference: bool = false,
    application: bool = false,
};

fn impactOf(arena: Allocator, changed: []const []const u8) Allocator.Error!Impact {
    var impact: Impact = .{};
    for (changed) |path| {
        if (familyOf(path)) |family| {
            const cpu = std.mem.eql(u8, std.fs.path.basename(path), "cpu.zig");
            const before = impact.families.get(family) orelse false;
            try impact.families.put(arena, family, before or cpu);
        }
        if (under(path, &shared_engine)) impact.shared = true;
        if (under(path, &cpu_reference)) impact.cpu_reference = true;
        if (under(path, &application)) impact.application = true;
    }
    return impact;
}

/// The gates `changed` (repository-relative paths) selects from `gates`.
pub fn select(arena: Allocator, gates: []const Gate, changed: []const []const u8) Allocator.Error!Selection {
    const impact = try impactOf(arena, changed);
    const chosen = try arena.alloc(bool, gates.len);
    @memset(chosen, false);

    for (gates, 0..) |*gate, i| {
        if (gate.spec.tier != .fast) continue;
        if (impact.families.get(gate.family)) |family_cpu| {
            if (gate.spec.executor != .cpu or family_cpu or impact.cpu_reference) chosen[i] = true;
        }
        if (impact.application and std.mem.eql(u8, gate.family, server_family)) chosen[i] = true;
        if (impact.shared and impact.cpu_reference and gate.spec.executor == .cpu) chosen[i] = true;
    }
    if (impact.shared) {
        for (gates, 0..) |*gate, i| {
            const representative = representativeOf(gates, gate.family) orelse continue;
            if (representative == gate) chosen[i] = true;
        }
    }

    var out: std.ArrayList(*const Gate) = .empty;
    for (gates, chosen) |*gate, yes| {
        if (yes) try out.append(arena, gate);
    }
    return .{ .gates = out.items, .needs_check_gpu = impact.shared };
}

/// The family's gate marked representative, or else its first fast trace gate.
pub fn representativeOf(gates: []const Gate, family: []const u8) ?*const Gate {
    var first_trace: ?*const Gate = null;
    for (gates) |*gate| {
        if (!std.mem.eql(u8, gate.family, family)) continue;
        if (gate.spec.representative) return gate;
        if (first_trace == null and gate.spec.tier == .fast and gate.spec.template == .trace) first_trace = gate;
    }
    return first_trace;
}

const testing = std.testing;

const specs = [_]manifest.GateSpec{
    .{ .template = .trace, .model = "m" },
    .{ .template = .trace, .executor = .cpu, .model = "m" },
    .{ .template = .generation, .model = "m" },
    .{ .template = .perplexity, .tier = .full, .model = "m" },
    .{ .template = .generation, .model = "m" },
    .{ .template = .stages, .representative = true, .model = "m" },
    .{ .template = .trace, .executor = .cpu, .model = "m" },
    .{ .template = .exact, .executor = .none, .command = &.{"true"} },
};

/// Two families and the server: gemma4 with no gate marked representative,
/// qwen4 with one.
fn sampleGates() [specs.len]Gate {
    const families = [_][]const u8{ "gemma4", "gemma4", "gemma4", "gemma4", "qwen4", "qwen4", "qwen4", "server" };
    const names = [_][]const u8{ "g-trace", "g-trace-cpu", "g-gen", "g-ppl", "q-gen", "q-stages", "q-trace-cpu", "s-exact" };
    var out: [specs.len]Gate = undefined;
    for (&out, 0..) |*gate, i| gate.* = .{ .name = names[i], .family = families[i], .manifest = "", .spec = &specs[i] };
    return out;
}

fn selectedNames(arena: Allocator, selection: Selection) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (selection.gates, 0..) |gate, i| {
        if (i > 0) try out.append(arena, ' ');
        try out.appendSlice(arena, gate.name);
    }
    return out.items;
}

fn expectSelection(changed: []const []const u8, names: []const u8, check_gpu: bool) !void {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const gates = sampleGates();
    const selection = try select(a, &gates, changed);
    try testing.expectEqualStrings(names, try selectedNames(a, selection));
    try testing.expectEqual(check_gpu, selection.needs_check_gpu);
}

test "a family's own change selects its fast gates without the CPU ones" {
    try expectSelection(&.{"inference/src/families/gemma4/metal.zig"}, "g-trace g-gen", false);
    try expectSelection(&.{"inference/src/families/qwen4/model.zig"}, "q-gen q-stages", false);
}

test "a family's CPU reference brings its CPU gates" {
    try expectSelection(&.{"inference/src/families/gemma4/cpu.zig"}, "g-trace g-trace-cpu g-gen", false);
}

test "a shared-engine change takes each family's representative and asks for check-gpu" {
    try expectSelection(&.{"inference/src/gpu/attention.metal"}, "g-trace q-stages", true);
    try expectSelection(&.{"inference/src/root.zig"}, "g-trace q-stages", true);
    try expectSelection(&.{"inference/src/core/tensor.zig"}, "g-trace g-trace-cpu q-stages q-trace-cpu", true);
}

test "a server or app change selects the server's gates" {
    try expectSelection(&.{"server/http.zig"}, "s-exact", false);
    try expectSelection(&.{"app/config.zig"}, "s-exact", false);
}

test "documents, the CLI, and other paths select nothing" {
    try expectSelection(&.{ "docs/spec.md", "cli/main.zig", "scripts/lib/serve.py", "inference/src/rootless.zig" }, "", false);
    try expectSelection(&.{}, "", false);
}

test "the family of a path" {
    try testing.expectEqualStrings("gemma4", familyOf("inference/src/families/gemma4/cpu.zig").?);
    try testing.expect(familyOf("inference/src/families/README.md") == null);
    try testing.expect(familyOf("inference/src/core/x.zig") == null);
}
