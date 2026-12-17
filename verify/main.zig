//! `nuclis-verify`: the gate runner over the `verify.zon` manifests, and the
//! `.nutr` trace tools. Parses the command line and dispatches; it imports
//! nothing of ours, and it is never run inside a `zig build` step.
const std = @import("std");
const cache = @import("cache.zig");
const catalog = @import("catalog.zig");
const compare = @import("compare.zig");
const git = @import("git.zig");
const glob = @import("glob.zig");
const manifest = @import("manifest.zig");
const run = @import("run.zig");
const select = @import("select.zig");
const trace = @import("trace.zig");
const Allocator = std.mem.Allocator;

const usage =
    \\usage: nuclis-verify [selection] [options]
    \\       nuclis-verify --validate | --list [--manifest PATH]...
    \\       nuclis-verify pack-trace DIR OUT.nutr
    \\       nuclis-verify unpack-trace IN.nutr OUT_DIR
    \\       nuclis-verify verify-trace IN.nutr
    \\       nuclis-verify inspect-trace IN.nutr
    \\       nuclis-verify compare-trace NATIVE REFERENCE [compare options]
    \\
    \\selection (none: every fast gate):
    \\  --all               every gate, the full tier included
    \\  --changed [BASE]    the gates the working tree's change from BASE
    \\                      selects (default HEAD; untracked files count)
    \\  --family NAME       only this family's gates (repeatable)
    \\  --gate PATTERN      only gates whose name matches, in either tier;
    \\                      * and ? (repeatable)
    \\
    \\modes:
    \\  --validate          discover and validate every verify.zon (no model)
    \\  --list              every gate with its tier, executor, and model
    \\
    \\options:
    \\  --manifest PATH     read this manifest instead of discovering them
    \\                      (repeatable)
    \\  --dry-run           print the commands instead of running them
    \\  --no-cache          run gates even with a remembered pass
    \\  --strict            a skipped gate fails the run
    \\  --help              this text
    \\
    \\models: an index entry resolves through app/catalog.json, and a path
    \\  spelled ~/.nuclis/... under the data root ($NUCLIS_HOME when absolute,
    \\  else ~/.nuclis); a gate whose model is not on disk is skipped. Gates
    \\  run zig-out/bin/verify-harness (zig build verify-harness) or
    \\  zig-out/bin/nuclis; WikiText-2 and the speech corpus are fetched into
    \\  the main checkout's .zig-cache/data/ when a selected gate needs them.
    \\
    \\compare options (NATIVE and REFERENCE: a trace directory or a .nutr):
    \\  --positions N --embedding E, then --layers L --vocab V (layer mode,
    \\  the default) or --draft; or --stages alone
    \\  [--max-abs X] [--rel-rms Y]
    \\
;

const Mode = enum { help, validate, list, run };

const Command = struct {
    mode: Mode = .run,
    all: bool = false,
    changed: ?[]const u8 = null,
    families: []const []const u8 = &.{},
    patterns: []const []const u8 = &.{},
    manifests: []const []const u8 = &.{},
    options: run.Options = .{},
};

/// Why a command line is refused; the caller exits 2.
const Diagnostic = struct {
    message: []const u8 = "",
};

fn fail(diag: *Diagnostic, message: []const u8) error{Usage} {
    diag.message = message;
    return error.Usage;
}

const UsageError = error{Usage} || Allocator.Error;

fn parse(arena: Allocator, args: []const []const u8, diag: *Diagnostic) UsageError!Command {
    var command: Command = .{};
    var families: std.ArrayList([]const u8) = .empty;
    var patterns: std.ArrayList([]const u8) = .empty;
    var manifests: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            command.mode = .help;
            return command;
        } else if (std.mem.eql(u8, arg, "--validate")) {
            command.mode = .validate;
        } else if (std.mem.eql(u8, arg, "--list")) {
            command.mode = .list;
        } else if (std.mem.eql(u8, arg, "--all")) {
            command.all = true;
        } else if (std.mem.eql(u8, arg, "--changed")) {
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) {
                i += 1;
                command.changed = args[i];
            } else {
                command.changed = "HEAD";
            }
        } else if (std.mem.eql(u8, arg, "--family")) {
            try families.append(arena, try value(args, &i, diag, "--family needs a name"));
        } else if (std.mem.eql(u8, arg, "--gate")) {
            try patterns.append(arena, try value(args, &i, diag, "--gate needs a pattern"));
        } else if (std.mem.eql(u8, arg, "--manifest")) {
            try manifests.append(arena, try value(args, &i, diag, "--manifest needs a path"));
        } else if (std.mem.eql(u8, arg, "--dry-run")) {
            command.options.dry_run = true;
        } else if (std.mem.eql(u8, arg, "--no-cache")) {
            command.options.no_cache = true;
        } else if (std.mem.eql(u8, arg, "--strict")) {
            command.options.strict = true;
        } else {
            diag.message = try arena.print("unknown argument {s}", .{arg});
            return error.Usage;
        }
    }
    if (command.all and command.changed != null) return fail(diag, "--all and --changed select differently; give one");
    command.families = families.items;
    command.patterns = patterns.items;
    command.manifests = manifests.items;
    return command;
}

fn value(args: []const []const u8, i: *usize, diag: *Diagnostic, message: []const u8) error{Usage}![]const u8 {
    if (i.* + 1 >= args.len) return fail(diag, message);
    i.* += 1;
    return args[i.*];
}

const CompareCommand = struct {
    native: []const u8,
    reference: []const u8,
    options: compare.Options,
};

fn parseCompare(args: []const []const u8, diag: *Diagnostic) error{Usage}!CompareCommand {
    var options: compare.Options = .{};
    var paths: [2][]const u8 = undefined;
    var count: usize = 0;
    var draft = false;
    var stages = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--draft")) {
            draft = true;
            continue;
        }
        if (std.mem.eql(u8, arg, "--stages")) {
            stages = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            if (count == 2) return fail(diag, "compare-trace takes NATIVE and REFERENCE");
            paths[count] = arg;
            count += 1;
            continue;
        }
        const text = try value(args, &i, diag, "compare-trace: a flag needs a value");
        const bad = "compare-trace: a flag's value does not parse";
        if (std.mem.eql(u8, arg, "--positions")) {
            options.positions = std.fmt.parseInt(u32, text, 10) catch return fail(diag, bad);
        } else if (std.mem.eql(u8, arg, "--embedding")) {
            options.embedding = std.fmt.parseInt(u32, text, 10) catch return fail(diag, bad);
        } else if (std.mem.eql(u8, arg, "--layers")) {
            options.layers = std.fmt.parseInt(u32, text, 10) catch return fail(diag, bad);
        } else if (std.mem.eql(u8, arg, "--vocab")) {
            options.vocab = std.fmt.parseInt(u32, text, 10) catch return fail(diag, bad);
        } else if (std.mem.eql(u8, arg, "--max-abs")) {
            options.max_absolute = std.fmt.parseFloat(f64, text) catch return fail(diag, bad);
        } else if (std.mem.eql(u8, arg, "--rel-rms")) {
            options.max_relative_rms = std.fmt.parseFloat(f64, text) catch return fail(diag, bad);
        } else {
            return fail(diag, "compare-trace: unknown flag");
        }
    }
    if (count != 2) return fail(diag, "compare-trace takes NATIVE and REFERENCE");
    if (draft and stages) return fail(diag, "compare-trace: --draft and --stages exclude each other");
    options.mode = if (draft) .draft else if (stages) .stages else .layers;
    if (!(options.max_absolute >= 0) or !(options.max_relative_rms >= 0)) return fail(diag, "compare-trace: bounds must be non-negative");
    if (options.mode != .stages) {
        if (options.positions < 1 or options.positions > compare.max_positions) return fail(diag, "compare-trace: --positions must be between 1 and 32768");
        if (options.embedding == 0) return fail(diag, "compare-trace: --embedding is required");
    }
    if (options.mode == .layers and (options.layers == 0 or options.vocab < 2)) {
        return fail(diag, "compare-trace: --layers and --vocab are required without --draft or --stages");
    }
    return .{ .native = paths[0], .reference = paths[1], .options = options };
}

/// The trace subcommands; null when `args[0]` is not one.
fn traceCommand(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !?u8 {
    if (args.len == 0) return null;
    const name = args[0];
    const rest = args[1..];
    const arena = init.arena.allocator();
    const gpa = init.gpa;
    const io = init.io;
    if (std.mem.eql(u8, name, "compare-trace")) {
        var diag: Diagnostic = .{};
        const command = parseCompare(rest, &diag) catch {
            try err.print("error: {s}\n{s}", .{ diag.message, usage });
            return 2;
        };
        var where: compare.Diagnostic = .{};
        const report = compare.compare(arena, gpa, io, command.native, command.reference, command.options, &where) catch |e| {
            try err.print("error: {s}: {s}\n", .{ @errorName(e), where.path });
            return 1;
        };
        try report.write(out);
        return if (report.passed) 0 else 1;
    }
    const arity: usize = if (std.mem.eql(u8, name, "pack-trace") or std.mem.eql(u8, name, "unpack-trace"))
        2
    else if (std.mem.eql(u8, name, "verify-trace") or std.mem.eql(u8, name, "inspect-trace"))
        1
    else
        return null;
    if (rest.len != arity) {
        try err.print("error: {s} takes {d} argument{s}\n{s}", .{ name, arity, if (arity == 1) "" else "s", usage });
        return 2;
    }
    var diag: trace.Diagnostic = .{};
    if (std.mem.eql(u8, name, "pack-trace")) {
        trace.packDir(gpa, io, rest[0], rest[1], .{}, &diag) catch |e| {
            try err.print("error: pack-trace: {s}: {s}\n", .{ @errorName(e), diag.name() });
            return 1;
        };
        try out.print("{s}: packed {s}, every entry's digest checked\n", .{ rest[1], rest[0] });
        return 0;
    }
    if (std.mem.eql(u8, name, "unpack-trace")) {
        trace.unpackToDir(gpa, io, rest[0], rest[1], &diag) catch |e| {
            try err.print("error: unpack-trace: {s}: {s}\n", .{ @errorName(e), diag.name() });
            return 1;
        };
        try out.print("{s}: unpacked into {s}\n", .{ rest[0], rest[1] });
        return 0;
    }
    var container = trace.open(gpa, io, rest[0]) catch |e| {
        try err.print("error: {s}: {s}\n", .{ rest[0], @errorName(e) });
        return 1;
    };
    defer container.deinit();
    var bad: []const u8 = "";
    const intact = if (container.verifyAll(&bad)) |_| true else |_| false;
    if (std.mem.eql(u8, name, "inspect-trace")) {
        try out.print("{s}: version {d}, {d} entries\n", .{ rest[0], trace.version, container.entries.len });
        for (container.entries) |entry| {
            try out.print("  {s:<40} {s:<6} [", .{ entry.name, @tagName(entry.dtype) });
            for (entry.shape, 0..) |dim, i| try out.print("{s}{d}", .{ if (i == 0) "" else ",", dim });
            const hex = std.fmt.bytesToHex(entry.sha256, .lower);
            try out.print("] {d} bytes at {d}, sha256 {s}\n", .{ entry.bytes, entry.offset, hex[0..16] });
        }
    }
    if (!intact) {
        try err.print("error: {s}: entry {s} does not match its sha256\n", .{ rest[0], bad });
        return 1;
    }
    if (std.mem.eql(u8, name, "verify-trace")) try out.print("{s}: {d} entries, every digest matches\n", .{ rest[0], container.entries.len });
    return 0;
}

/// The nearest directory upward holding `verify/main.zig`; the process moves
/// there. False when there is none.
fn enterRoot(arena: Allocator, io: std.Io) !bool {
    var path: []const u8 = try std.process.currentPathAlloc(io, arena);
    while (true) {
        const candidate = try std.fs.path.join(arena, &.{ path, "verify", "main.zig" });
        if (std.Io.Dir.cwd().access(io, candidate, .{})) |_| {
            try std.process.setCurrentPath(io, path);
            return true;
        } else |_| {}
        path = std.fs.path.dirname(path) orelse return false;
    }
}

fn dispatch(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    if (try traceCommand(init, args, out, err)) |status| return status;
    const arena = init.arena.allocator();
    const io = init.io;
    var diag: Diagnostic = .{};
    const command = parse(arena, args, &diag) catch |e| switch (e) {
        error.Usage => {
            try err.print("error: {s}\n{s}", .{ diag.message, usage });
            return 2;
        },
        else => |other| return other,
    };
    if (command.mode == .help) {
        try out.writeAll(usage);
        return 0;
    }

    // Manifests named on the command line are read from where the user stands.
    const cwd = try std.process.currentPathAlloc(io, arena);
    const explicit = try arena.alloc([]const u8, command.manifests.len);
    for (command.manifests, explicit) |path, *absolute| absolute.* = try std.fs.path.resolve(arena, &.{ cwd, path });
    if (!try enterRoot(arena, io) and explicit.len == 0) {
        try err.writeAll("error: no nuclis checkout here (no verify/main.zig above this directory)\n");
        return 2;
    }
    const paths = if (explicit.len > 0) explicit else try manifest.discover(arena, io, ".");
    var loaded: std.ArrayList(manifest.Loaded) = .empty;
    var unreadable = false;
    for (paths) |path| {
        const one = manifest.load(init.gpa, arena, io, ".", path) catch |e| {
            try err.print("{s}: {s}\n", .{ path, @errorName(e) });
            unreadable = true;
            continue;
        };
        try loaded.append(arena, one);
    }
    if (unreadable) return 1;
    const checked = try manifest.check(arena, io, ".", loaded.items);
    if (checked.problems.len > 0) {
        for (checked.problems) |problem| try err.print("{s}\n", .{problem});
        try err.print("verify: {d} problem{s} in the manifests\n", .{ checked.problems.len, if (checked.problems.len == 1) "" else "s" });
        return 1;
    }

    switch (command.mode) {
        .help => unreachable,
        .validate => {
            if (loaded.items.len == 0) {
                try out.writeAll("verify: no verify.zon manifests yet; nothing to validate\n");
            } else {
                try out.print("verify: {d} manifest{s}, {d} gates, valid\n", .{ loaded.items.len, if (loaded.items.len == 1) "" else "s", checked.gates.len });
            }
            return 0;
        },
        .list => {
            for (loaded.items) |one| try out.print("# {s} ({s})\n", .{ one.manifest.family, one.path });
            for (checked.gates) |gate| {
                const model = if (gate.model) |m| m.alias else "-";
                try out.print("{s:<40} {s:<5} {s:<6} {s:<12} {s}\n", .{ gate.name, @tagName(gate.spec.tier), @tagName(gate.spec.executor), @tagName(gate.spec.template), model });
            }
            return 0;
        },
        .run => return runGates(init, command, checked.gates, out, err),
    }
}

fn runGates(init: std.process.Init, command: Command, gates: []const manifest.Gate, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    for (command.families) |family| {
        for (gates) |gate| {
            if (std.mem.eql(u8, gate.family, family)) break;
        } else {
            try err.print("error: no family {s}; --list shows them\n", .{family});
            return 2;
        }
    }
    for (command.patterns) |pattern| {
        for (gates) |gate| {
            if (glob.matches(pattern, gate.name)) break;
        } else {
            try err.print("error: no gate matches '{s}'; --list shows them\n", .{pattern});
            return 2;
        }
    }

    var candidates: std.ArrayList(*const manifest.Gate) = .empty;
    if (command.changed) |base| {
        const changed = try git.changedFiles(arena, io, base) orelse {
            try err.print("error: git does not know the revision {s}\n", .{base});
            return 2;
        };
        const selection = try select.select(arena, gates, changed);
        try candidates.appendSlice(arena, selection.gates);
        if (selection.needs_check_gpu) try out.writeAll("note: the shared engine changed; make check-gpu applies too\n");
    } else {
        // A gate named by pattern is wanted whatever its tier.
        const every_tier = command.all or command.patterns.len > 0;
        for (gates) |*gate| {
            if (every_tier or gate.spec.tier == .fast) try candidates.append(arena, gate);
        }
    }
    var selected: std.ArrayList(*const manifest.Gate) = .empty;
    for (candidates.items) |gate| {
        if (command.families.len > 0 and !contains(command.families, gate.family)) continue;
        if (command.patterns.len > 0 and !glob.matchesAny(command.patterns, gate.name)) continue;
        try selected.append(arena, gate);
    }
    if (selected.items.len == 0) {
        try out.writeAll("verify: no gates selected\n");
        return 0;
    }

    // A check's own `make` must not inherit this run's `ARGS=...`.
    for ([_][]const u8{ "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "ARGS", "BASE", "NAME" }) |name| _ = init.environ_map.swapRemove(name);
    const main_root = try git.mainRoot(arena, io, null) orelse ".";
    var session: run.Session = .{
        .arena = arena,
        .gpa = init.gpa,
        .io = io,
        .env = init.environ_map,
        .root = ".",
        .main_root = main_root,
        .store = try cache.directory(arena, main_root),
        .toolchain = try git.zigVersion(arena, io),
        .revision = try git.revision(arena, io),
        .options = command.options,
        .out = out,
        .err = err,
    };
    return session.runAll(selected.items);
}

fn contains(list: []const []const u8, item: []const u8) bool {
    for (list) |entry| {
        if (std.mem.eql(u8, entry, item)) return true;
    }
    return false;
}

pub fn main(init: std.process.Init) void {
    var out_buffer: [4096]u8 = undefined;
    var err_buffer: [1024]u8 = undefined;
    var out_writer = std.Io.File.stdout().writerStreaming(init.io, &out_buffer);
    var err_writer = std.Io.File.stderr().writerStreaming(init.io, &err_buffer);
    const out = &out_writer.interface;
    const err = &err_writer.interface;
    const status = status: {
        const args = init.minimal.args.toSlice(init.arena.allocator()) catch break :status 1;
        const rest = if (args.len > 0) args[1..] else args;
        break :status dispatch(init, rest, out, err) catch |e| {
            err.print("error: {s}\n", .{@errorName(e)}) catch {};
            break :status 1;
        };
    };
    out.flush() catch {};
    err.flush() catch {};
    std.process.exit(status);
}

test {
    _ = cache;
    _ = catalog;
    _ = compare;
    _ = git;
    _ = glob;
    _ = manifest;
    _ = run;
    _ = select;
    _ = trace;
}

const testing = std.testing;

fn parsed(arena: Allocator, args: []const []const u8) !Command {
    var diag: Diagnostic = .{};
    return parse(arena, args, &diag);
}

test "selection flags, repeatable filters, and an optional base" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const plain = try parsed(a, &.{});
    try testing.expectEqual(Mode.run, plain.mode);
    try testing.expect(!plain.all and plain.changed == null);
    try testing.expectEqualStrings("HEAD", (try parsed(a, &.{"--changed"})).changed.?);
    try testing.expectEqualStrings("HEAD", (try parsed(a, &.{ "--changed", "--dry-run" })).changed.?);
    try testing.expectEqualStrings("main", (try parsed(a, &.{ "--changed", "main" })).changed.?);
    const filtered = try parsed(a, &.{ "--family", "gemma4", "--family", "qwen4", "--gate", "*-cpu", "--manifest", "x.zon", "--strict", "--no-cache" });
    try testing.expectEqual(@as(usize, 2), filtered.families.len);
    try testing.expectEqualStrings("*-cpu", filtered.patterns[0]);
    try testing.expectEqualStrings("x.zon", filtered.manifests[0]);
    try testing.expect(filtered.options.strict and filtered.options.no_cache and !filtered.options.dry_run);
    try testing.expectEqual(Mode.validate, (try parsed(a, &.{"--validate"})).mode);
    try testing.expectEqual(Mode.list, (try parsed(a, &.{"--list"})).mode);
    try testing.expectEqual(Mode.help, (try parsed(a, &.{ "--list", "--help" })).mode);
    try testing.expectError(error.Usage, parsed(a, &.{"--bogus"}));
    try testing.expectError(error.Usage, parsed(a, &.{"--gate"}));
    try testing.expectError(error.Usage, parsed(a, &.{ "--all", "--changed" }));
}

test "compare-trace parses each mode and refuses what it cannot run" {
    var diag: Diagnostic = .{};
    const layers = try parseCompare(&.{ "n", "r.nutr", "--positions", "2", "--embedding", "4", "--layers", "3", "--vocab", "7", "--max-abs", "0.5" }, &diag);
    try testing.expectEqualStrings("n", layers.native);
    try testing.expectEqualStrings("r.nutr", layers.reference);
    try testing.expectEqual(compare.Mode.layers, layers.options.mode);
    try testing.expectEqual(@as(f64, 0.5), layers.options.max_absolute);
    const draft = try parseCompare(&.{ "n", "r", "--draft", "--positions", "2", "--embedding", "4", "--rel-rms", "0.01" }, &diag);
    try testing.expectEqual(compare.Mode.draft, draft.options.mode);
    try testing.expectEqual(@as(f64, 0.01), draft.options.max_relative_rms);
    try testing.expectEqual(compare.Mode.stages, (try parseCompare(&.{ "n", "r", "--stages" }, &diag)).options.mode);
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "--positions", "1" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r", "--positions", "40000", "--embedding", "4", "--draft" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r", "--positions", "1", "--draft" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r", "--positions", "1", "--embedding", "4", "--vocab", "7" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r", "--draft", "--stages" }, &diag));
    try testing.expectError(error.Usage, parseCompare(&.{ "n", "r", "--stages", "--max-abs", "x" }, &diag));
}
