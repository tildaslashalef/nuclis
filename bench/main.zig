//! `nuclis-bench`: the benchmark driver over `bench/workloads.zon`, the A/B
//! speed loop, the kernel benchmarks, and the page of accepted records
//! (`docs/benchmarks.md`, rendered from `bench/results/*.json`). Parses the
//! command line and dispatches; it imports nothing of ours, and it is never
//! run inside a `zig build` step (it calls `zig build` itself).
const std = @import("std");
const ab = @import("ab.zig");
const manifest = @import("manifest.zig");
const results = @import("results.zig");
const Allocator = std.mem.Allocator;

const usage =
    \\usage: nuclis-bench --validate
    \\       nuclis-bench list
    \\       nuclis-bench run [PATTERN...] [--dry-run] [--save]
    \\       nuclis-bench ab [--save-base | ab flags]   (nuclis-bench ab --help)
    \\       nuclis-bench kernels KIND [--capture SUBSTRING] [ARGS...]
    \\       nuclis-bench report [--check]
    \\
    \\  --validate   hold bench/workloads.zon to the index and the tree, check
    \\               bench/results/*.json, and check docs/benchmarks.md is
    \\               their rendering (no model; part of make check)
    \\  list         every workload with its kind, model, and summary
    \\  run          the workloads whose names match (* and ?; every one
    \\               without a pattern) with ./zig-out/bin/nuclis; a workload
    \\               whose model is not on disk is skipped. --dry-run prints
    \\               the commands; --save keeps each bench report under
    \\               .zig-cache/bench/<workload>/
    \\  ab           interleaved A/B of the tree's binary against a saved base
    \\  kernels      zig build bench-<KIND> -Dmetal=true -Doptimize=ReleaseSafe,
    \\               ARGS passed through; KIND is matvec, split, matmul, rows,
    \\               experts, or attention. --capture records each matching
    \\               case into .zig-cache/trace/kernels/
    \\  report       write docs/benchmarks.md from bench/results/*.json;
    \\               --check only compares
    \\
    \\models: app/catalog.json entry names, under $NUCLIS_HOME/models when that
    \\  is absolute, else ~/.nuclis/models.
    \\
;

/// The kernel benchmarks: the name `kernels` takes and its `zig build` step.
const kernel_steps = [_]struct { []const u8, []const u8 }{
    .{ "matvec", "bench-kernels" },
    .{ "split", "bench-matvec-split" },
    .{ "matmul", "bench-matmul" },
    .{ "rows", "bench-matvec-rows" },
    .{ "experts", "bench-experts" },
    .{ "attention", "bench-attention" },
};

pub fn kernelStep(kind: []const u8) ?[]const u8 {
    for (kernel_steps) |k| {
        if (std.mem.eql(u8, k[0], kind)) return k[1];
    }
    return null;
}

const capture_dir = ".zig-cache/trace/kernels";

pub const KernelCommand = struct {
    argv: []const []const u8,
    capture: ?[]const u8 = null,
};

/// `kernels KIND [--capture S] [ARGS...]` as the `zig build` command it runs.
pub fn kernelCommand(arena: Allocator, args: []const []const u8) error{ Usage, OutOfMemory }!KernelCommand {
    if (args.len == 0) return error.Usage;
    const step = kernelStep(args[0]) orelse return error.Usage;
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(arena, &.{ "zig", "build", step, "-Dmetal=true", "-Doptimize=ReleaseSafe" });
    var capture: ?[]const u8 = null;
    var passed: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--capture")) {
            if (i + 1 >= args.len) return error.Usage;
            i += 1;
            capture = args[i];
        } else {
            try passed.append(arena, args[i]);
        }
    }
    if (passed.items.len > 0) {
        try argv.append(arena, "--");
        try argv.appendSlice(arena, passed.items);
    }
    return .{ .argv = argv.items, .capture = capture };
}

pub const RunCommand = struct {
    patterns: []const []const u8 = &.{},
    dry_run: bool = false,
    save: bool = false,
};

pub fn parseRun(arena: Allocator, args: []const []const u8) error{ Usage, OutOfMemory }!RunCommand {
    var command: RunCommand = .{};
    var patterns: std.ArrayList([]const u8) = .empty;
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--dry-run")) {
            command.dry_run = true;
        } else if (std.mem.eql(u8, arg, "--save")) {
            command.save = true;
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.Usage;
        } else {
            try patterns.append(arena, arg);
        }
    }
    command.patterns = patterns.items;
    return command;
}

/// The workloads `patterns` select, in manifest order; every one without a
/// pattern. Null (after naming it) when a pattern matches nothing.
pub fn select(arena: Allocator, workloads: []const manifest.Workload, patterns: []const []const u8, unmatched: *[]const u8) Allocator.Error!?[]const *const manifest.Workload {
    for (patterns) |pattern| {
        for (workloads) |w| {
            if (manifest.matches(pattern, w.name)) break;
        } else {
            unmatched.* = pattern;
            return null;
        }
    }
    var out: std.ArrayList(*const manifest.Workload) = .empty;
    for (workloads) |*w| {
        if (patterns.len == 0 or anyMatch(patterns, w.name)) try out.append(arena, w);
    }
    return out.items;
}

fn anyMatch(patterns: []const []const u8, name: []const u8) bool {
    for (patterns) |p| {
        if (manifest.matches(p, name)) return true;
    }
    return false;
}

/// The nearest directory upward holding `bench/main.zig`; the process moves
/// there. False when there is none.
fn enterRoot(arena: Allocator, io: std.Io) !bool {
    var path: []const u8 = try std.process.currentPathAlloc(io, arena);
    while (true) {
        const candidate = try std.fs.path.join(arena, &.{ path, "bench", "main.zig" });
        if (std.Io.Dir.cwd().access(io, candidate, .{})) |_| {
            try std.process.setCurrentPath(io, path);
            return true;
        } else |_| {}
        path = std.fs.path.dirname(path) orelse return false;
    }
}

const Loaded = struct {
    workloads: manifest.Manifest,
    catalog: ?manifest.Catalog,
};

/// The manifest and the index, or null after printing why they cannot be read.
fn loadManifest(init: std.process.Init, err: *std.Io.Writer) !?Loaded {
    const arena = init.arena.allocator();
    const io = init.io;
    const m = manifest.load(init.gpa, arena, io, ".") catch |e| {
        try err.print("{s}: {s}\n", .{ manifest.path, @errorName(e) });
        return null;
    };
    const catalog = manifest.Catalog.read(arena, io, ".") catch |e| {
        try err.print("{s}: {s}\n", .{ manifest.catalog_path, @errorName(e) });
        return null;
    };
    return .{ .workloads = m, .catalog = catalog };
}

fn dispatch(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    if (args.len == 0) {
        try out.writeAll(usage);
        return 0;
    }
    const name = args[0];
    const rest = args[1..];
    if (std.mem.eql(u8, name, "--help") or std.mem.eql(u8, name, "-h") or std.mem.eql(u8, name, "help")) {
        try out.writeAll(usage);
        return 0;
    }
    const known = [_][]const u8{ "--validate", "list", "run", "ab", "kernels", "report" };
    for (known) |k| {
        if (std.mem.eql(u8, k, name)) break;
    } else {
        try err.print("error: unknown command {s}\n{s}", .{ name, usage });
        return 2;
    }
    if (!try enterRoot(arena, io)) {
        try err.writeAll("error: no nuclis checkout here (no bench/main.zig above this directory)\n");
        return 2;
    }

    if (std.mem.eql(u8, name, "ab")) return ab.main(init, rest, out, err);
    if (std.mem.eql(u8, name, "kernels")) return kernels(init, rest, out, err);
    if (std.mem.eql(u8, name, "report")) return report(init, rest, out, err);
    if (std.mem.eql(u8, name, "--validate")) {
        if (rest.len > 0) {
            try err.print("error: --validate takes no argument\n{s}", .{usage});
            return 2;
        }
        return validate(init, out, err);
    }

    const loaded = try loadManifest(init, err) orelse return 1;
    const problems = try manifest.check(arena, io, ".", loaded.workloads, loaded.catalog);
    if (problems.len > 0) {
        for (problems) |problem| try err.print("{s}\n", .{problem});
        try err.print("bench: {d} problem{s} in {s}\n", .{ problems.len, if (problems.len == 1) "" else "s", manifest.path });
        return 1;
    }
    if (std.mem.eql(u8, name, "list")) {
        if (rest.len > 0) {
            try err.print("error: list takes no argument\n{s}", .{usage});
            return 2;
        }
        for (loaded.workloads.workloads) |w| {
            try out.print("{s:<30} {s:<12} {s:<28} {s}\n", .{ w.name, @tagName(w.kind), w.model orelse "-", w.summary });
        }
        return 0;
    }
    const command = parseRun(arena, rest) catch |e| switch (e) {
        error.Usage => {
            try err.print("error: run takes patterns, --dry-run, and --save\n{s}", .{usage});
            return 2;
        },
        else => |other| return other,
    };
    var unmatched: []const u8 = "";
    const selected = try select(arena, loaded.workloads.workloads, command.patterns, &unmatched) orelse {
        try err.print("error: no workload matches '{s}'; nuclis-bench list shows them\n", .{unmatched});
        return 2;
    };
    return runWorkloads(init, loaded.catalog, selected, command, out, err);
}

fn validate(init: std.process.Init, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    var problems: std.ArrayList([]const u8) = .empty;
    var workload_count: usize = 0;
    if (try loadManifest(init, err)) |loaded| {
        workload_count = loaded.workloads.workloads.len;
        try problems.appendSlice(arena, try manifest.check(arena, io, ".", loaded.workloads, loaded.catalog));
    } else {
        try problems.append(arena, try arena.print("{s}: unreadable", .{manifest.path}));
    }
    const set = try results.loadAll(arena, io, ".");
    try problems.appendSlice(arena, set.problems);
    if (set.problems.len == 0 and !try results.checkReport(arena, io, ".", set.records)) {
        try problems.append(arena, try arena.print("{s} is not the rendering of {s}/*.json: run nuclis-bench report (make bench ARGS=report)", .{ results.report_path, results.dir }));
    }
    if (problems.items.len > 0) {
        for (problems.items) |problem| try err.print("{s}\n", .{problem});
        try err.print("bench: {d} problem{s}\n", .{ problems.items.len, if (problems.items.len == 1) "" else "s" });
        return 1;
    }
    try out.print("bench: {d} workloads, {d} records, {s} current\n", .{ workload_count, set.records.len, results.report_path });
    return 0;
}

fn report(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    const check_only = args.len == 1 and std.mem.eql(u8, args[0], "--check");
    if (args.len > 0 and !check_only) {
        try err.print("error: report takes only --check\n{s}", .{usage});
        return 2;
    }
    const set = try results.loadAll(arena, io, ".");
    if (set.problems.len > 0) {
        for (set.problems) |problem| try err.print("{s}\n", .{problem});
        try err.print("bench: {d} problem{s} in the records; the page is left as it is\n", .{ set.problems.len, if (set.problems.len == 1) "" else "s" });
        return 1;
    }
    if (check_only) {
        if (try results.checkReport(arena, io, ".", set.records)) {
            try out.print("bench: {s} is current ({d} records)\n", .{ results.report_path, set.records.len });
            return 0;
        }
        try err.print("bench: {s} is stale: run nuclis-bench report\n", .{results.report_path});
        return 1;
    }
    try results.writeReport(arena, io, ".", set.records);
    try out.print("bench: wrote {s} from {d} records\n", .{ results.report_path, set.records.len });
    return 0;
}

fn kernels(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    const command = kernelCommand(arena, args) catch |e| switch (e) {
        error.Usage => {
            try err.print("error: kernels takes KIND (matvec, split, matmul, rows, experts, attention), then [--capture SUBSTRING] [ARGS...]\n{s}", .{usage});
            return 2;
        },
        else => |other| return other,
    };
    if (command.capture) |substring| {
        const cwd = std.Io.Dir.cwd();
        try cwd.deleteTree(io, capture_dir);
        try cwd.createDirPath(io, capture_dir);
        try init.environ_map.put("MTL_CAPTURE_ENABLED", "1");
        try init.environ_map.put("NUCLIS_CAPTURE", substring);
    }
    try out.print("bench: {s}\n", .{try std.mem.join(arena, " ", command.argv)});
    try out.flush();
    return if (try spawn(init, command.argv)) 0 else 1;
}

/// True when `argv` exits 0; its output goes to ours.
fn spawn(init: std.process.Init, argv: []const []const u8) !bool {
    var child = try std.process.spawn(init.io, .{ .argv = argv, .environ_map = init.environ_map });
    defer child.kill(init.io);
    const term = try child.wait(init.io);
    return switch (term) {
        .exited => |code| code == 0,
        else => false,
    };
}

fn runWorkloads(
    init: std.process.Init,
    catalog: ?manifest.Catalog,
    selected: []const *const manifest.Workload,
    command: RunCommand,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    // A workload's own `make` must not inherit this run's `ARGS=...`.
    for ([_][]const u8{ "MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES", "ARGS" }) |variable| _ = init.environ_map.swapRemove(variable);
    const revision = try ab.revision(arena, io);
    var passed: usize = 0;
    var failed: usize = 0;
    var skipped: usize = 0;
    var planned: usize = 0;
    for (selected) |w| {
        var sub: manifest.Substitutions = .{ .entry = w.model };
        if (w.model) |entry| {
            const model_path = manifest.resolveEntry(arena, catalog, init.environ_map, entry) catch |e| {
                try out.print("{s}: skipped (model {s}: {s})\n", .{ w.name, entry, @errorName(e) });
                skipped += 1;
                continue;
            };
            sub.model = model_path;
            if (!command.dry_run and !manifest.exists(io, model_path)) {
                try out.print("{s}: skipped (model {s} is not on disk at {s})\n", .{ w.name, entry, model_path });
                skipped += 1;
                continue;
            }
        }
        const runs = try manifest.plan(arena, w, sub);
        if (command.dry_run) {
            for (runs) |argv| try out.print("{s}: would run `{s}`\n", .{ w.name, try std.mem.join(arena, " ", argv) });
            planned += 1;
            continue;
        }
        const ok = try runOne(init, w, runs, command.save, revision, out, err);
        if (ok) passed += 1 else failed += 1;
    }
    try out.print("bench: {d} passed, {d} skipped, {d} failed", .{ passed, skipped, failed });
    if (command.dry_run) try out.print(", {d} would run", .{planned});
    try out.writeAll("\n");
    return if (failed > 0) 1 else 0;
}

/// Runs one workload's commands in order, stopping at the first failure;
/// true when all pass. With `save`, a bench run's report is captured and
/// written to `.zig-cache/bench/<workload>/<revision>-<n>.json` as well as
/// printed.
fn runOne(
    init: std.process.Init,
    w: *const manifest.Workload,
    runs: []const []const []const u8,
    save: bool,
    revision: []const u8,
    out: *std.Io.Writer,
    err: *std.Io.Writer,
) !bool {
    const arena = init.arena.allocator();
    const io = init.io;
    const keep = save and manifest.isBench(w);
    for (runs, 0..) |argv, n| {
        try out.print("{s}: {s}\n", .{ w.name, try std.mem.join(arena, " ", argv) });
        try out.flush();
        if (!keep) {
            const ok = spawn(init, argv) catch |e| {
                try err.print("{s}: could not run: {s}\n", .{ w.name, @errorName(e) });
                return false;
            };
            if (!ok) {
                try out.print("{s}: FAILED\n", .{w.name});
                return false;
            }
            continue;
        }
        const report_text = try ab.output(arena, io, argv) orelse {
            try out.print("{s}: FAILED\n", .{w.name});
            return false;
        };
        try out.writeAll(report_text);
        const directory = try std.fs.path.join(arena, &.{ ".zig-cache", "bench", w.name });
        try std.Io.Dir.cwd().createDirPath(io, directory);
        const file = try std.fs.path.join(arena, &.{ directory, try arena.print("{s}-{d}.json", .{ revision, n + 1 }) });
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = file, .data = report_text });
        try out.print("{s}: saved {s}\n", .{ w.name, file });
    }
    try out.print("{s}: passed\n", .{w.name});
    return true;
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
    _ = ab;
    _ = manifest;
    _ = results;
}

const testing = std.testing;

test "kernels map each kind to its build step and pass the rest through" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const steps = [_][2][]const u8{
        .{ "matvec", "bench-kernels" },
        .{ "split", "bench-matvec-split" },
        .{ "matmul", "bench-matmul" },
        .{ "rows", "bench-matvec-rows" },
        .{ "experts", "bench-experts" },
        .{ "attention", "bench-attention" },
    };
    for (steps) |s| try testing.expectEqualStrings(s[1], kernelStep(s[0]).?);
    const plain = try kernelCommand(a, &.{"matmul"});
    const expected_plain = [_][]const u8{ "zig", "build", "bench-matmul", "-Dmetal=true", "-Doptimize=ReleaseSafe" };
    try testing.expectEqual(expected_plain.len, plain.argv.len);
    for (expected_plain, plain.argv) |want, got| try testing.expectEqualStrings(want, got);
    try testing.expect(plain.capture == null);
    const passed = try kernelCommand(a, &.{ "rows", "--capture", "q4_k", "8", "head" });
    try testing.expectEqualStrings("q4_k", passed.capture.?);
    const tail = passed.argv[passed.argv.len - 3 ..];
    try testing.expectEqualStrings("--", tail[0]);
    try testing.expectEqualStrings("8", tail[1]);
    try testing.expectEqualStrings("head", tail[2]);
    try testing.expectError(error.Usage, kernelCommand(a, &.{}));
    try testing.expectError(error.Usage, kernelCommand(a, &.{"gemm"}));
    try testing.expectError(error.Usage, kernelCommand(a, &.{ "rows", "--capture" }));
}

test "run takes patterns and two flags, and a pattern must match" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const command = try parseRun(a, &.{ "qwen4/*", "--dry-run", "*/speed", "--save" });
    try testing.expect(command.dry_run and command.save);
    try testing.expectEqual(@as(usize, 2), command.patterns.len);
    try testing.expectError(error.Usage, parseRun(a, &.{"--bogus"}));

    const workloads = [_]manifest.Workload{
        .{ .name = "qwen4/prose512", .kind = .speed },
        .{ .name = "qwen4/speed", .kind = .speed },
        .{ .name = "inkling2/speed", .kind = .speed },
        .{ .name = "kernels/matvec", .kind = .kernels },
    };
    var unmatched: []const u8 = "";
    const all = (try select(a, &workloads, &.{}, &unmatched)).?;
    try testing.expectEqual(@as(usize, 4), all.len);
    const some = (try select(a, &workloads, &.{ "*/speed", "kernels/matvec" }, &unmatched)).?;
    try testing.expectEqual(@as(usize, 3), some.len);
    try testing.expectEqualStrings("qwen4/speed", some[0].name);
    try testing.expectEqualStrings("inkling2/speed", some[1].name);
    try testing.expectEqualStrings("kernels/matvec", some[2].name);
    try testing.expect(try select(a, &workloads, &.{ "qwen4/*", "gemma4*" }, &unmatched) == null);
    try testing.expectEqualStrings("gemma4*", unmatched);
}

test "the manifest in the tree is valid and names every workload of the plan" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const m = try manifest.load(testing.allocator, a, testing.io, ".");
    const catalog = try manifest.Catalog.read(a, testing.io, ".");
    const problems = try manifest.check(a, testing.io, ".", m, catalog);
    for (problems) |problem| std.debug.print("{s}\n", .{problem});
    try testing.expectEqual(@as(usize, 0), problems.len);
    const names = [_][]const u8{
        "gemma4-e4b/prose512",
        "gemma4-e4b/speed",
        "gemma4-e4b/speed-64k",
        "inkling2/prose512",
        "inkling2/prose4096",
        "inkling2/code",
        "inkling2/speed",
        "inkling2/speed-64k",
        "qwen4/prose512",
        "qwen4/prose4096",
        "qwen4/code",
        "qwen4/speed",
        "qwen4/speed-64k",
        "inkling2/prose512-draft",
        "inkling2/code-draft",
        "qwen4/prose512-draft",
        "qwen4/code-draft",
        "qwen4/draft-stats",
        "nemotron-asr/wer",
        "cohere-transcribe/wer",
        "cohere-transcribe/wer-arabic",
        "gemma4-e4b/audio-asr",
        "qwen3-tts/roundtrip",
        "nemotron-asr/long",
        "cohere-transcribe/long",
        "agent/eval",
        "kernels/matvec",
        "kernels/split",
        "kernels/matmul",
        "kernels/rows",
        "kernels/experts",
        "kernels/attention",
    };
    try testing.expectEqual(names.len, m.workloads.len);
    for (names) |name| {
        for (m.workloads) |w| {
            if (std.mem.eql(u8, w.name, name)) break;
        } else {
            std.debug.print("no workload {s}\n", .{name});
            return error.TestMissingWorkload;
        }
    }
}

test "the records in the tree are valid and the page is their rendering" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const set = try results.loadAll(a, testing.io, ".");
    for (set.problems) |problem| std.debug.print("{s}\n", .{problem});
    try testing.expectEqual(@as(usize, 0), set.problems.len);
    try testing.expect(try results.checkReport(a, testing.io, ".", set.records));
}
