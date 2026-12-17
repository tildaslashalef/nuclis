//! The trace comparator: a run's F32 trace against a reference, within
//! absolute and relative-RMS bounds. Either side is a trace directory or a
//! `.nutr` container (`trace.zig`). Layer mode reads each position's layer
//! residuals and `logits.f32`; draft mode the prediction-block rows and
//! `greedy.txt`; stage mode every `.f32` the reference holds.
const std = @import("std");
const trace = @import("trace.zig");
const Allocator = std.mem.Allocator;

pub const Mode = enum { layers, draft, stages };

pub const Options = struct {
    mode: Mode = .layers,
    /// Positions traced; required in layer and draft mode.
    positions: u32 = 0,
    max_absolute: f64 = 0.002,
    max_relative_rms: f64 = 0.0001,
    /// Residual width per layer or draft row; required in layer and draft mode.
    embedding: u32 = 0,
    /// Decoder layers traced; required in layer mode.
    layers: u32 = 0,
    /// Logit count; required in layer mode.
    vocab: u32 = 0,
};

pub const max_positions = 32768;
const max_greedy_bytes = 1 << 20;
/// A stage file past this many values is not a trace.
const max_stage_values = 1 << 28;
const max_stage_files = 1 << 16;

pub const Row = struct {
    file: []const u8,
    max_absolute: f64,
    rms: f64,
    relative_rms: f64,
    native_top5: ?[]const u32 = null,
    reference_top5: ?[]const u32 = null,
    reference_greedy_margin: ?f64 = null,
};

/// Field order is the report's JSON order; absent draft fields are omitted.
pub const Report = struct {
    passed: bool,
    max_absolute_tolerance: f64,
    relative_rms_tolerance: f64,
    native_greedy: ?[]const i64 = null,
    reference_greedy: ?[]const i64 = null,
    comparisons: []const Row,

    pub fn maxAbsolute(report: Report) f64 {
        var worst: f64 = 0;
        for (report.comparisons) |row| worst = @max(worst, row.max_absolute);
        return worst;
    }

    pub fn maxRelativeRms(report: Report) f64 {
        var worst: f64 = 0;
        for (report.comparisons) |row| worst = @max(worst, row.relative_rms);
        return worst;
    }

    pub fn write(report: Report, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try std.json.Stringify.value(report, .{ .whitespace = .indent_2, .emit_null_optional_fields = false }, w);
        try w.writeByte('\n');
    }
};

pub const Error = error{
    InvalidOptions,
    MissingFile,
    UnexpectedSize,
    Nonfinite,
    NoDraftRows,
    NoStages,
    BadGreedy,
    ReadFailed,
    InvalidContainer,
    CorruptEntry,
    OutOfMemory,
};

/// What `Error` was about: the side and the file, for the report.
pub const Diagnostic = struct {
    path: []const u8 = "",
};

/// One side of a comparison: a trace directory, or a container held in memory.
pub const Source = union(enum) {
    dir: []const u8,
    container: struct { path: []const u8, value: trace.Container },

    /// A directory stays a path; anything else is opened as a container,
    /// whose every digest is checked once here.
    pub fn open(arena: Allocator, gpa: Allocator, io: std.Io, path: []const u8, diag: *Diagnostic) Error!Source {
        diag.path = path;
        const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound => return error.MissingFile,
            else => return error.ReadFailed,
        };
        if (stat.kind == .directory) return .{ .dir = path };
        var value = trace.open(gpa, io, path) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.FileNotFound => return error.MissingFile,
            else => return error.InvalidContainer,
        };
        errdefer value.deinit();
        var bad: []const u8 = "";
        value.verifyAll(&bad) catch {
            diag.path = try arena.print("{s}:{s}", .{ path, bad });
            return error.CorruptEntry;
        };
        return .{ .container = .{ .path = path, .value = value } };
    }

    pub fn deinit(source: *Source) void {
        switch (source.*) {
            .dir => {},
            .container => |*c| c.value.deinit(),
        }
    }

    fn label(source: *const Source, arena: Allocator, name: []const u8) Allocator.Error![]const u8 {
        return switch (source.*) {
            .dir => |dir| std.fs.path.join(arena, &.{ dir, name }),
            .container => |c| arena.print("{s}:{s}", .{ c.path, name }),
        };
    }

    /// The bytes of `name`, at most `limit`; owned by `gpa`.
    fn readAlloc(source: *const Source, arena: Allocator, gpa: Allocator, io: std.Io, name: []const u8, limit: usize, diag: *Diagnostic) Error![]u8 {
        diag.path = try source.label(arena, name);
        switch (source.*) {
            .dir => |dir| {
                const path = try std.fs.path.join(arena, &.{ dir, name });
                return std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(limit)) catch |err| switch (err) {
                    error.FileNotFound => return error.MissingFile,
                    error.StreamTooLong => return error.UnexpectedSize,
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.ReadFailed,
                };
            },
            .container => |*c| {
                const entry = c.value.find(name) orelse return error.MissingFile;
                const bytes = c.value.entryBytes(entry);
                if (bytes.len > limit) return error.UnexpectedSize;
                return gpa.dupe(u8, bytes);
            },
        }
    }

    /// The `.f32` names the source holds, sorted.
    fn f32Names(source: *const Source, arena: Allocator, io: std.Io, diag: *Diagnostic) Error![]const []const u8 {
        var names: std.ArrayList([]const u8) = .empty;
        switch (source.*) {
            .dir => |path| {
                diag.path = path;
                var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return error.ReadFailed;
                defer dir.close(io);
                var it = dir.iterate();
                while (it.next(io) catch return error.ReadFailed) |entry| {
                    if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".f32")) continue;
                    if (names.items.len == max_stage_files) return error.UnexpectedSize;
                    try names.append(arena, try arena.dupe(u8, entry.name));
                }
                std.mem.sort([]const u8, names.items, {}, struct {
                    fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lessThan);
            },
            .container => |c| {
                for (c.value.entries) |entry| {
                    if (entry.dtype == .f32 or std.mem.endsWith(u8, entry.name, ".f32")) try names.append(arena, entry.name);
                }
            },
        }
        return names.items;
    }
};

/// Compares `native` against `reference`, each a directory or a container.
/// The report and its strings live in `arena`; samples go through `gpa`.
pub fn compare(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    native: []const u8,
    reference: []const u8,
    options: Options,
    diag: *Diagnostic,
) Error!Report {
    try checkOptions(options);
    var a = try Source.open(arena, gpa, io, native, diag);
    defer a.deinit();
    var b = try Source.open(arena, gpa, io, reference, diag);
    defer b.deinit();
    return compareSources(arena, gpa, io, &a, &b, options, diag);
}

fn checkOptions(options: Options) Error!void {
    switch (options.mode) {
        .stages => {},
        .layers, .draft => {
            if (options.positions < 1 or options.positions > max_positions) return error.InvalidOptions;
            if (options.embedding == 0) return error.InvalidOptions;
        },
    }
    if (options.mode == .layers and (options.layers == 0 or options.vocab < 2)) return error.InvalidOptions;
    if (!(options.max_absolute >= 0) or !(options.max_relative_rms >= 0)) return error.InvalidOptions;
}

/// `compare` over sources already open.
pub fn compareSources(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    native: *const Source,
    reference: *const Source,
    options: Options,
    diag: *Diagnostic,
) Error!Report {
    try checkOptions(options);
    var rows: std.ArrayList(Row) = .empty;
    switch (options.mode) {
        .draft => {
            for (0..options.positions) |p| {
                const name = try arena.print("p{d}-h.f32", .{p});
                try appendOptional(arena, gpa, io, &rows, native, reference, name, options.embedding, diag);
            }
            try appendOptional(arena, gpa, io, &rows, native, reference, "p1-hprev.f32", options.embedding, diag);
            if (rows.items.len == 0) return error.NoDraftRows;
            const native_greedy = try readGreedy(arena, gpa, io, native, diag);
            const reference_greedy = try readGreedy(arena, gpa, io, reference, diag);
            return .{
                .passed = within(rows.items, options) and std.mem.eql(i64, native_greedy, reference_greedy),
                .max_absolute_tolerance = options.max_absolute,
                .relative_rms_tolerance = options.max_relative_rms,
                .native_greedy = native_greedy,
                .reference_greedy = reference_greedy,
                .comparisons = rows.items,
            };
        },
        .stages => {
            const names = try reference.f32Names(arena, io, diag);
            if (names.len == 0) return error.NoStages;
            for (names) |name| {
                const b = try readSamples(arena, gpa, io, reference, name, null, diag);
                defer gpa.free(b);
                const size: u32 = @intCast(b.len); // checked: readSamples bounds a stage at max_stage_values
                const a = try readSamples(arena, gpa, io, native, name, size, diag);
                defer gpa.free(a);
                try rows.append(arena, metric(name, a, b));
            }
        },
        .layers => {
            for (0..options.positions) |p| {
                for (0..options.layers) |layer| {
                    const name = try arena.print("token-{d}-layer-{d}.f32", .{ p, layer });
                    const a = try readSamples(arena, gpa, io, native, name, options.embedding, diag);
                    defer gpa.free(a);
                    const b = try readSamples(arena, gpa, io, reference, name, options.embedding, diag);
                    defer gpa.free(b);
                    try rows.append(arena, metric(name, a, b));
                }
            }
            const a = try readSamples(arena, gpa, io, native, "logits.f32", options.vocab, diag);
            defer gpa.free(a);
            const b = try readSamples(arena, gpa, io, reference, "logits.f32", options.vocab, diag);
            defer gpa.free(b);
            var logits = metric("logits.f32", a, b);
            const native_top = top5(a);
            const reference_top = top5(b);
            logits.native_top5 = try arena.dupe(u32, native_top.slice());
            logits.reference_top5 = try arena.dupe(u32, reference_top.slice());
            // `vocab >= 2`, so the reference's top five hold at least two.
            logits.reference_greedy_margin = b[reference_top.indices[0]] - b[reference_top.indices[1]];
            try rows.append(arena, logits);
        },
    }
    return .{
        .passed = within(rows.items, options),
        .max_absolute_tolerance = options.max_absolute,
        .relative_rms_tolerance = options.max_relative_rms,
        .comparisons = rows.items,
    };
}

fn within(rows: []const Row, options: Options) bool {
    for (rows) |row| {
        if (!(row.max_absolute <= options.max_absolute and row.relative_rms <= options.max_relative_rms)) return false;
    }
    return true;
}

fn appendOptional(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    rows: *std.ArrayList(Row),
    native: *const Source,
    reference: *const Source,
    name: []const u8,
    size: u32,
    diag: *Diagnostic,
) Error!void {
    // Optional means the reference may lack the row (`dflash2` has no
    // `p1-hprev`); a row the reference has must exist in the run.
    const b = readSamples(arena, gpa, io, reference, name, size, diag) catch |err| switch (err) {
        error.MissingFile => return,
        else => |e| return e,
    };
    defer gpa.free(b);
    const a = try readSamples(arena, gpa, io, native, name, size, diag);
    defer gpa.free(a);
    try rows.append(arena, metric(name, a, b));
}

/// One entry's little-endian F32 samples, owned by `gpa`: exactly `size` of
/// them, or any whole count up to `max_stage_values` when `size` is null.
/// Refuses the wrong length and any non-finite value.
fn readSamples(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    source: *const Source,
    name: []const u8,
    size: ?u32,
    diag: *Diagnostic,
) Error![]f32 {
    const limit: usize = if (size) |n| @as(usize, n) * 4 + 1 else max_stage_values * 4 + 1;
    const bytes = try source.readAlloc(arena, gpa, io, name, limit, diag);
    defer gpa.free(bytes);
    if (size) |n| {
        if (bytes.len != @as(usize, n) * 4) return error.UnexpectedSize;
    } else if (bytes.len % 4 != 0 or bytes.len == 0 or bytes.len > max_stage_values * 4) {
        return error.UnexpectedSize;
    }
    const samples = try gpa.alloc(f32, bytes.len / 4);
    errdefer gpa.free(samples);
    for (samples, 0..) |*sample, i| {
        sample.* = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(sample.*)) return error.Nonfinite;
    }
    return samples;
}

fn metric(name: []const u8, a: []const f32, b: []const f32) Row {
    var sum: f64 = 0;
    var baseline: f64 = 0;
    var worst: f64 = 0;
    for (a, b) |x, y| {
        const delta = @as(f64, x) - @as(f64, y);
        sum += delta * delta;
        baseline += @as(f64, y) * @as(f64, y);
        worst = @max(worst, @abs(delta));
    }
    const size: f64 = @floatFromInt(a.len);
    const rms = @sqrt(sum / size);
    return .{
        .file = name,
        .max_absolute = worst,
        .rms = rms,
        .relative_rms = rms / @max(@sqrt(baseline / size), 1e-30),
    };
}

const Top = struct {
    indices: [5]u32 = undefined,
    len: usize = 0,

    fn slice(top: *const Top) []const u32 {
        return top.indices[0..top.len];
    }
};

/// The five largest values' indices, largest first; ties keep the lower index.
fn top5(values: []const f32) Top {
    var top: Top = .{};
    for (values, 0..) |value, i| {
        var slot = top.len;
        while (slot > 0 and values[top.indices[slot - 1]] < value) slot -= 1;
        if (slot == top.indices.len) continue;
        if (top.len < top.indices.len) top.len += 1;
        std.mem.copyBackwards(u32, top.indices[slot + 1 .. top.len], top.indices[slot .. top.len - 1]);
        top.indices[slot] = @intCast(i); // checked: vocab is a u32
    }
    return top;
}

fn readGreedy(arena: Allocator, gpa: Allocator, io: std.Io, source: *const Source, diag: *Diagnostic) Error![]const i64 {
    const bytes = try source.readAlloc(arena, gpa, io, "greedy.txt", max_greedy_bytes, diag);
    defer gpa.free(bytes);
    var values: std.ArrayList(i64) = .empty;
    var words = std.mem.tokenizeAny(u8, bytes, " \t\r\n");
    while (words.next()) |word| {
        try values.append(arena, std.fmt.parseInt(i64, word, 10) catch return error.BadGreedy);
    }
    return values.items;
}

const testing = std.testing;

const Fixture = struct {
    tmp: testing.TmpDir,
    arena: std.heap.ArenaAllocator,
    base: []const u8,

    fn init() !Fixture {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var arena: std.heap.ArenaAllocator = .init(testing.allocator);
        errdefer arena.deinit();
        try tmp.dir.createDirPath(testing.io, "n");
        try tmp.dir.createDirPath(testing.io, "r");
        const base = try arena.allocator().print(".zig-cache/tmp/{s}", .{tmp.sub_path});
        return .{ .tmp = tmp, .arena = arena, .base = base };
    }

    fn deinit(f: *Fixture) void {
        f.arena.deinit();
        f.tmp.cleanup();
    }

    fn path(f: *Fixture, sub: []const u8) ![]const u8 {
        return std.fs.path.join(f.arena.allocator(), &.{ f.base, sub });
    }

    fn write(f: *Fixture, sub: []const u8, name: []const u8, values: []const f32) !void {
        const p = try std.fs.path.join(f.arena.allocator(), &.{ sub, name });
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = p, .data = std.mem.sliceAsBytes(values) });
    }

    fn writeText(f: *Fixture, sub: []const u8, name: []const u8, text: []const u8) !void {
        const p = try std.fs.path.join(f.arena.allocator(), &.{ sub, name });
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = p, .data = text });
    }

    /// Packs directory `sub` into `<sub>.nutr` and returns its path.
    fn pack(f: *Fixture, sub: []const u8) ![]const u8 {
        const out = try f.path(try f.arena.allocator().print("{s}.nutr", .{sub}));
        var diag: trace.Diagnostic = .{};
        try trace.packDir(testing.allocator, testing.io, try f.path(sub), out, .{}, &diag);
        return out;
    }

    fn layerTrace(f: *Fixture) !void {
        for ([_][]const u8{ "n", "r" }) |sub| {
            try f.write(sub, "token-0-layer-0.f32", &.{ 1, 2 });
            try f.write(sub, "token-0-layer-1.f32", &.{ 3, 4 });
        }
        try f.write("n", "logits.f32", &.{ 0.5, 3, 2, 2, 1, -1 });
        try f.write("r", "logits.f32", &.{ 0.5, 3, 2.5, 2, 1, -1 });
    }
};

const layer_options: Options = .{ .positions = 1, .embedding = 2, .layers = 2, .vocab = 6, .max_absolute = 0.6, .max_relative_rms = 1 };

fn expectLayerReport(report: Report) !void {
    try testing.expect(report.passed);
    try testing.expectEqual(@as(usize, 3), report.comparisons.len);
    const logits = report.comparisons[2];
    try testing.expectEqualStrings("logits.f32", logits.file);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 0 }, logits.native_top5.?);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4, 0 }, logits.reference_top5.?);
    try testing.expectApproxEqAbs(@as(f64, 0.5), logits.reference_greedy_margin.?, 1e-9);
    try testing.expectApproxEqAbs(@as(f64, 0.5), logits.max_absolute, 1e-9);
    try testing.expectApproxEqAbs(@sqrt(0.25 / 6.0), logits.rms, 1e-9);
}

test "directory against directory: the logits' top five and the reference margin" {
    var f: Fixture = try .init();
    defer f.deinit();
    try f.layerTrace();
    var diag: Diagnostic = .{};
    const report = try compare(f.arena.allocator(), testing.allocator, testing.io, try f.path("n"), try f.path("r"), layer_options, &diag);
    try expectLayerReport(report);
}

test "a container compares as its directory did, on either side" {
    var f: Fixture = try .init();
    defer f.deinit();
    try f.layerTrace();
    const a = f.arena.allocator();
    const native = try f.pack("n");
    const reference = try f.pack("r");
    var diag: Diagnostic = .{};
    try expectLayerReport(try compare(a, testing.allocator, testing.io, native, try f.path("r"), layer_options, &diag));
    try expectLayerReport(try compare(a, testing.allocator, testing.io, try f.path("n"), reference, layer_options, &diag));
    try expectLayerReport(try compare(a, testing.allocator, testing.io, native, reference, layer_options, &diag));
}

test "a value past either bound fails the report, from a container too" {
    var f: Fixture = try .init();
    defer f.deinit();
    const a = f.arena.allocator();
    try f.write("n", "token-0-layer-0.f32", &.{ 1, 2 });
    try f.write("r", "token-0-layer-0.f32", &.{ 1, 2.5 });
    try f.write("n", "logits.f32", &.{ 1, 0 });
    try f.write("r", "logits.f32", &.{ 1, 0 });
    var diag: Diagnostic = .{};
    const options: Options = .{ .positions = 1, .embedding = 2, .layers = 1, .vocab = 2 };
    const report = try compare(a, testing.allocator, testing.io, try f.path("n"), try f.path("r"), options, &diag);
    try testing.expect(!report.passed);
    try testing.expectApproxEqAbs(@as(f64, 0.5), report.maxAbsolute(), 1e-9);

    // Within the absolute bound, past the relative one.
    var loose = options;
    loose.max_absolute = 1;
    const packed_report = try compare(a, testing.allocator, testing.io, try f.pack("n"), try f.pack("r"), loose, &diag);
    try testing.expect(!packed_report.passed);
    try testing.expect(packed_report.maxRelativeRms() > loose.max_relative_rms);
}

test "draft mode skips rows the reference lacks and compares the greedy tokens" {
    var f: Fixture = try .init();
    defer f.deinit();
    const a = f.arena.allocator();
    for ([_][]const u8{ "n", "r" }) |sub| {
        try f.write(sub, "p0-h.f32", &.{ 1, 2 });
        try f.writeText(sub, "greedy.txt", "5 7\n9\n");
    }
    var diag: Diagnostic = .{};
    const options: Options = .{ .mode = .draft, .positions = 2, .embedding = 2 };
    var report = try compare(a, testing.allocator, testing.io, try f.path("n"), try f.pack("r"), options, &diag);
    try testing.expect(report.passed);
    try testing.expectEqual(@as(usize, 1), report.comparisons.len);
    try testing.expectEqualSlices(i64, &.{ 5, 7, 9 }, report.native_greedy.?);

    try f.writeText("n", "greedy.txt", "5 7 8\n");
    report = try compare(a, testing.allocator, testing.io, try f.path("n"), try f.path("r"), options, &diag);
    try testing.expect(!report.passed);

    // A row only the reference has is a run that stopped writing it.
    try f.write("r", "p1-h.f32", &.{ 3, 4 });
    try testing.expectError(error.MissingFile, compare(a, testing.allocator, testing.io, try f.path("n"), try f.path("r"), options, &diag));
    try testing.expect(std.mem.endsWith(u8, diag.path, "n/p1-h.f32"));
    try testing.expectError(error.MissingFile, compare(a, testing.allocator, testing.io, try f.pack("n"), try f.path("r"), options, &diag));
    try testing.expect(std.mem.endsWith(u8, diag.path, "n.nutr:p1-h.f32"));
}

test "stage mode compares every F32 entry of the reference" {
    var f: Fixture = try .init();
    defer f.deinit();
    const a = f.arena.allocator();
    for ([_][]const u8{ "n", "r" }) |sub| {
        try f.write(sub, "embed.f32", &.{ 1, 2, 3 });
        try f.write(sub, "norm.f32", &.{4});
        try f.writeText(sub, "notes.txt", "ignored");
    }
    var diag: Diagnostic = .{};
    const options: Options = .{ .mode = .stages };
    const report = try compare(a, testing.allocator, testing.io, try f.pack("n"), try f.path("r"), options, &diag);
    try testing.expect(report.passed);
    try testing.expectEqual(@as(usize, 2), report.comparisons.len);
    try testing.expectEqualStrings("embed.f32", report.comparisons[0].file);

    try f.write("n", "norm.f32", &.{ 4, 5 });
    try testing.expectError(error.UnexpectedSize, compare(a, testing.allocator, testing.io, try f.path("n"), try f.path("r"), options, &diag));
    try f.write("r", "extra.f32", &.{1});
    try testing.expectError(error.MissingFile, compare(a, testing.allocator, testing.io, try f.path("n"), try f.path("r"), options, &diag));
}

test "wrong sizes, non-finite values, and missing entries are typed" {
    var f: Fixture = try .init();
    defer f.deinit();
    const a = f.arena.allocator();
    var diag: Diagnostic = .{};
    const options: Options = .{ .positions = 1, .embedding = 2, .layers = 1, .vocab = 2 };
    const n = try f.path("n");
    const r = try f.path("r");
    try testing.expectError(error.MissingFile, compare(a, testing.allocator, testing.io, n, r, options, &diag));
    try testing.expectError(error.MissingFile, compare(a, testing.allocator, testing.io, try f.path("absent"), r, options, &diag));
    try f.write("n", "token-0-layer-0.f32", &.{ 1, 2, 3 });
    try testing.expectError(error.UnexpectedSize, compare(a, testing.allocator, testing.io, n, r, options, &diag));
    try f.write("n", "token-0-layer-0.f32", &.{ 1, std.math.inf(f32) });
    try testing.expectError(error.Nonfinite, compare(a, testing.allocator, testing.io, n, r, options, &diag));
    try testing.expectError(error.Nonfinite, compare(a, testing.allocator, testing.io, try f.pack("n"), r, options, &diag));
    try f.write("n", "token-0-layer-0.f32", &.{ 1, std.math.nan(f32) });
    try testing.expectError(error.Nonfinite, compare(a, testing.allocator, testing.io, n, r, options, &diag));
    try testing.expectError(error.InvalidOptions, compare(a, testing.allocator, testing.io, n, r, .{ .positions = 0 }, &diag));
    try testing.expectError(error.NoDraftRows, compare(a, testing.allocator, testing.io, n, r, .{ .mode = .draft, .positions = 1, .embedding = 2 }, &diag));
    try testing.expectError(error.InvalidOptions, compare(a, testing.allocator, testing.io, n, r, .{ .mode = .draft, .positions = 1 }, &diag));
    try testing.expectError(error.InvalidOptions, compare(a, testing.allocator, testing.io, n, r, .{ .positions = 1, .embedding = 2, .vocab = 2 }, &diag));
}

test "a container whose payload was altered is refused before comparing" {
    var f: Fixture = try .init();
    defer f.deinit();
    try f.layerTrace();
    const native = try f.pack("n");
    const a = f.arena.allocator();
    const sub = std.fs.path.basename(native);
    const bytes = try f.tmp.dir.readFileAlloc(testing.io, sub, a, .limited(1 << 20));
    bytes[bytes.len - 9] ^= 0x40;
    try f.tmp.dir.writeFile(testing.io, .{ .sub_path = sub, .data = bytes });
    var diag: Diagnostic = .{};
    try testing.expectError(error.CorruptEntry, compare(a, testing.allocator, testing.io, native, try f.path("r"), layer_options, &diag));
    try testing.expectError(error.InvalidContainer, compare(a, testing.allocator, testing.io, try f.path("n/logits.f32"), try f.path("r"), layer_options, &diag));
}

test "top five keeps the lower index on a tie and the report's JSON omits absent fields" {
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, top5(&.{ 1, 1, 1, 1, 1, 1 }).slice());
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, top5(&.{ 1, 2 }).slice());
    var buffer: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buffer);
    const report: Report = .{ .passed = true, .max_absolute_tolerance = 0.5, .relative_rms_tolerance = 0.25, .comparisons = &.{} };
    try report.write(&w);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "native_greedy") == null);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "\"passed\": true") != null);
}
