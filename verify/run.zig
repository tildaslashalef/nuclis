//! Runs selected gates: each one's command, unless a remembered pass under
//! the same key covers it, with its seconds recorded under the main
//! checkout's `.zig-cache/gates/`. A template with no command is skipped and
//! said so; `--strict` makes a skip fail. A fast gate over a minute is named,
//! because it belongs in `verify-all`.
const std = @import("std");
const manifest = @import("manifest.zig");
const cache = @import("cache.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Gate = manifest.Gate;

pub const Options = struct {
    dry_run: bool = false,
    no_cache: bool = false,
    strict: bool = false,
};

/// A `fast` gate past this belongs in the `full` tier.
pub const fast_budget_seconds = 60.0;
/// The binary `{nuclis}` names, relative to the repository root.
pub const nuclis_binary = "zig-out/bin/nuclis";

/// `planned` is a gate `--dry-run` would have run.
pub const Outcome = enum { passed, cached, skipped, failed, planned };

/// One run's counts, for the summary and the exit status.
pub const Tally = struct {
    passed: usize = 0,
    cached: usize = 0,
    skipped: usize = 0,
    failed: usize = 0,
    planned: usize = 0,

    fn add(t: *Tally, outcome: Outcome) void {
        switch (outcome) {
            .passed => t.passed += 1,
            .cached => t.cached += 1,
            .skipped => t.skipped += 1,
            .failed => t.failed += 1,
            .planned => t.planned += 1,
        }
    }

    /// 1 when a gate failed, or under `strict` when one was skipped.
    pub fn status(t: Tally, strict: bool) u8 {
        return if (t.failed > 0 or (strict and t.skipped > 0)) 1 else 0;
    }
};

/// `{name}` placeholders a command may use, replaced by `expand`.
fn placeholderValue(arena: Allocator, gate: *const Gate, env: *const std.process.Environ.Map, name: []const u8) Allocator.Error!?[]const u8 {
    if (std.mem.eql(u8, name, "nuclis")) return nuclis_binary;
    if (std.mem.eql(u8, name, "fixture")) return gate.spec.fixture;
    if (std.mem.eql(u8, name, "family")) return gate.family;
    if (std.mem.eql(u8, name, "gate")) return gate.name;
    const model = if (std.mem.eql(u8, name, "model"))
        gate.model
    else if (std.mem.eql(u8, name, "draft_model"))
        gate.draft_model
    else if (std.mem.eql(u8, name, "mmproj"))
        gate.mmproj
    else
        return null;
    const ref = model orelse return null;
    if (ref.path) |path| return try cache.expandUser(arena, path, env);
    return ref.catalog;
}

/// The gate's command with every known `{placeholder}` replaced; an unknown
/// one stays as written, so the command fails visibly rather than silently.
pub fn expand(arena: Allocator, gate: *const Gate, env: *const std.process.Environ.Map) Allocator.Error![]const []const u8 {
    const argv = try arena.alloc([]const u8, gate.spec.command.len);
    for (gate.spec.command, argv) |arg, *out| {
        var text: std.ArrayList(u8) = .empty;
        var i: usize = 0;
        while (i < arg.len) {
            if (arg[i] == '{') {
                if (std.mem.indexOfScalarPos(u8, arg, i + 1, '}')) |close| {
                    if (try placeholderValue(arena, gate, env, arg[i + 1 .. close])) |value| {
                        try text.appendSlice(arena, value);
                        i = close + 1;
                        continue;
                    }
                }
            }
            try text.append(arena, arg[i]);
            i += 1;
        }
        out.* = text.items;
    }
    return argv;
}

pub const Session = struct {
    arena: Allocator,
    gpa: Allocator,
    io: Io,
    env: *std.process.Environ.Map,
    /// The repository root the gates run in.
    root: []const u8,
    /// The store's directory, `cache.directory` of the main checkout.
    store: []const u8,
    toolchain: []const u8,
    optimize: []const u8 = "ReleaseSafe",
    revision: []const u8,
    options: Options,
    out: *Io.Writer,
    err: *Io.Writer,

    /// Runs `gates` in order, then prints the tally; the exit status.
    pub fn runAll(s: *Session, gates: []const *const Gate) !u8 {
        var passes = try cache.Passes.load(s.arena, s.io, s.store);
        const times = try cache.TimesFile.load(s.arena, s.io, s.store);
        var tally: Tally = .{};
        for (gates) |gate| tally.add(try s.runOne(gate, &passes, &times));
        try s.out.print("verify: {d} passed, {d} cached, {d} skipped, {d} failed", .{ tally.passed, tally.cached, tally.skipped, tally.failed });
        if (s.options.dry_run) try s.out.print(", {d} would run", .{tally.planned});
        try s.out.writeAll("\n");
        if (tally.skipped > 0 and !s.options.strict) try s.out.writeAll("note: skipped gates did not run; --strict fails on them\n");
        try s.out.flush();
        return tally.status(s.options.strict);
    }

    fn runOne(s: *Session, gate: *const Gate, passes: *cache.Passes, times: *const cache.TimesFile) !Outcome {
        if (gate.spec.command.len == 0) {
            try s.out.print("{s}: skipped (no command, and the {s} template has no runner)\n", .{ gate.name, @tagName(gate.spec.template) });
            return .skipped;
        }
        const argv = try expand(s.arena, gate, s.env);
        const identity = try cache.modelIdentity(s.arena, s.io, gate, s.env);
        const key = try cache.computeKey(s.arena, s.gpa, s.io, s.root, gate, s.toolchain, s.optimize, identity);
        if (!s.options.no_cache) {
            if (passes.get(&key)) |pass| {
                try s.out.print("{s}: cached (passed at {s} in {d:.1} s)\n", .{ gate.name, pass.revision, pass.seconds });
                return .cached;
            }
        }
        const command = try std.mem.join(s.arena, " ", argv);
        if (s.options.dry_run) {
            const last = if (times.times.get(gate.name)) |t| try s.arena.print(", last {d:.1} s", .{t}) else "";
            try s.out.print("{s}: would run `{s}`{s}\n", .{ gate.name, command, last });
            return .planned;
        }
        try s.out.print("{s}: {s}\n", .{ gate.name, command });
        try s.out.flush();
        const started = Io.Clock.awake.now(s.io);
        const passed = s.spawn(argv) catch |e| {
            try s.err.print("{s}: could not run: {s}\n", .{ gate.name, @errorName(e) });
            try s.err.flush();
            return .failed;
        };
        const seconds = secondsSince(s.io, started);
        try times.save(s.arena, s.io, &.{.{ gate.name, seconds }});
        if (gate.spec.tier == .fast and seconds > fast_budget_seconds) {
            try s.err.print("note: {s} took {d:.1}s (> 60s budget; belongs in verify-all)\n", .{ gate.name, seconds });
        }
        if (!passed) {
            try s.out.print("{s}: FAILED ({d:.1} s)\n", .{ gate.name, seconds });
            return .failed;
        }
        try s.out.print("{s}: passed ({d:.1} s)\n", .{ gate.name, seconds });
        try passes.put(s.arena, &key, .{ .gate = gate.name, .revision = s.revision, .seconds = seconds });
        try passes.save(s.arena, s.io);
        return .passed;
    }

    /// True when `argv` exits 0.
    fn spawn(s: *Session, argv: []const []const u8) !bool {
        var child = try std.process.spawn(s.io, .{ .argv = argv, .environ_map = s.env });
        defer child.kill(s.io);
        const term = try child.wait(s.io);
        return switch (term) {
            .exited => |code| code == 0,
            else => false,
        };
    }
};

fn secondsSince(io: Io, started: Io.Timestamp) f64 {
    const elapsed = started.durationTo(Io.Clock.awake.now(io)).toNanoseconds();
    return @as(f64, @floatFromInt(elapsed)) / std.time.ns_per_s;
}

const testing = std.testing;

test "placeholders expand to the gate's fixture and models; unknown ones stay" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var env: std.process.Environ.Map = .init(a);
    try env.put("HOME", "/h");
    const model: manifest.ModelRef = .{ .alias = "m", .path = "~/models/m.gguf" };
    const draft: manifest.ModelRef = .{ .alias = "d", .catalog = "tiny-draft" };
    const spec: manifest.GateSpec = .{
        .template = .exact,
        .fixture = "fx/a",
        .command = &.{ "{nuclis}", "check", "--model={model}", "{draft_model}", "{fixture}/x", "{bogus}", "{", "{mmproj}" },
    };
    const gate: Gate = .{ .name = "t-exact-metal", .family = "t", .manifest = "", .spec = &spec, .model = &model, .draft_model = &draft };
    const argv = try expand(a, &gate, &env);
    const expected = [_][]const u8{ "zig-out/bin/nuclis", "check", "--model=/h/models/m.gguf", "tiny-draft", "fx/a/x", "{bogus}", "{", "{mmproj}" };
    try testing.expectEqual(expected.len, argv.len);
    for (expected, argv) |want, got| try testing.expectEqualStrings(want, got);
}

test "a skip fails only under strict, a failure always" {
    try testing.expectEqual(@as(u8, 0), (Tally{ .passed = 2, .cached = 1 }).status(false));
    try testing.expectEqual(@as(u8, 0), (Tally{ .skipped = 1 }).status(false));
    try testing.expectEqual(@as(u8, 1), (Tally{ .skipped = 1 }).status(true));
    try testing.expectEqual(@as(u8, 1), (Tally{ .failed = 1 }).status(false));
}
