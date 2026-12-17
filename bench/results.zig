//! The accepted benchmark records, `bench/results/<workload>--<model>.json`,
//! and the page rendered from them, `docs/benchmarks.md`. A record is one
//! workload's rows on one model (schema 1); the page is never edited by
//! hand: `report` writes it and `--validate` holds it to the records byte for
//! byte. Every number on the page is rounded in integer arithmetic here, so
//! the rendering does not depend on float formatting.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const dir = "bench/results";
pub const report_path = "docs/benchmarks.md";
/// The record schema this reader knows; any other is refused.
pub const schema_version = 1;

const max_record_bytes = 1 << 20;
const max_report_bytes = 1 << 20;
const max_records = 4096;
const mebibyte = 1 << 20;

/// One prompt length's means over its measured samples.
pub const Row = struct {
    prompt_tokens: u64,
    samples: u64,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    ttft_ms: f64,
    session_bytes: u64,
    peak_rss_bytes: u64,
};

pub const Record = struct {
    schema_version: u32 = 0,
    workload: []const u8 = "",
    /// An `app/catalog.json` entry name.
    model: []const u8 = "",
    model_sha256: []const u8 = "",
    date: []const u8 = "",
    git_revision: []const u8 = "",
    nuclis_version: []const u8 = "",
    build_mode: []const u8 = "",
    zig_version: []const u8 = "",
    hardware: []const u8 = "",
    backend: []const u8 = "",
    kv_precision: []const u8 = "",
    context: u64 = 0,
    output_tokens: u64 = 0,
    method: []const u8 = "",
    rows: []const Row = &.{},
};

/// A record with the file name it came from.
pub const Loaded = struct {
    file: []const u8,
    record: Record,
};

pub const ParseError = error{InvalidRecord} || Allocator.Error;

/// Parses one record's text; strings live in `arena`.
pub fn parse(arena: Allocator, text: []const u8) ParseError!Record {
    return std.json.parseFromSliceLeaky(Record, arena, text, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidRecord,
    };
}

/// What is wrong with `record`, read from the file `file`; empty when it holds.
pub fn problems(arena: Allocator, file: []const u8, record: Record) Allocator.Error![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    const where = try std.fs.path.join(arena, &.{ dir, file });
    if (record.schema_version != schema_version) {
        try out.append(arena, try arena.print("{s}: schema_version {d}, expected {d}", .{ where, record.schema_version, schema_version }));
    }
    const required = [_]struct { []const u8, []const u8 }{
        .{ "workload", record.workload },
        .{ "model", record.model },
        .{ "date", record.date },
        .{ "git_revision", record.git_revision },
        .{ "hardware", record.hardware },
        .{ "backend", record.backend },
        .{ "kv_precision", record.kv_precision },
    };
    for (required) |f| {
        if (f[1].len == 0) try out.append(arena, try arena.print("{s}: {s} is missing or empty", .{ where, f[0] }));
    }
    if (record.workload.len > 0 and record.model.len > 0) {
        const expected = try arena.print("{s}--{s}.json", .{ record.workload, record.model });
        if (!std.mem.eql(u8, expected, file)) try out.append(arena, try arena.print("{s}: a {s} record of {s} belongs in {s}", .{ where, record.workload, record.model, expected }));
    }
    if (record.context == 0) try out.append(arena, try arena.print("{s}: context must be positive", .{where}));
    if (record.rows.len == 0) try out.append(arena, try arena.print("{s}: no rows", .{where}));
    for (record.rows, 0..) |row, i| {
        if (row.prompt_tokens == 0 or row.samples == 0) try out.append(arena, try arena.print("{s}: row {d}: prompt_tokens and samples must be positive", .{ where, i }));
        if (record.context > 0 and row.prompt_tokens >= record.context) try out.append(arena, try arena.print("{s}: row {d}: {d} prompt tokens do not fit context {d}", .{ where, i, row.prompt_tokens, record.context }));
        const rates = [_]struct { []const u8, f64 }{
            .{ "prefill_tok_s", row.prefill_tok_s },
            .{ "decode_tok_s", row.decode_tok_s },
            .{ "ttft_ms", row.ttft_ms },
        };
        for (rates) |r| {
            if (!representable(r[1]) or !(r[1] > 0)) try out.append(arena, try arena.print("{s}: row {d}: {s} must be a positive finite number", .{ where, i, r[0] }));
        }
    }
    return out.items;
}

/// Every record under `root/bench/results/`, sorted by file name, and what
/// is wrong with them (an unreadable file is a problem, not an error).
pub const Set = struct {
    records: []const Loaded,
    problems: []const []const u8,
};

pub fn loadAll(arena: Allocator, io: std.Io, root: []const u8) !Set {
    const cwd = std.Io.Dir.cwd();
    const full = try std.fs.path.join(arena, &.{ root, dir });
    var names: std.ArrayList([]const u8) = .empty;
    var found: std.ArrayList([]const u8) = .empty;
    if (cwd.openDir(io, full, .{ .iterate = true })) |opened| {
        var d = opened;
        defer d.close(io);
        var it = d.iterate();
        while (try it.next(io)) |entry| {
            if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".json")) continue;
            if (names.items.len == max_records) {
                try found.append(arena, try arena.print("{s}: more than {d} records", .{ dir, max_records }));
                break;
            }
            try names.append(arena, try arena.dupe(u8, entry.name));
        }
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => |e| return e,
    }
    std.mem.sort([]const u8, names.items, {}, lessThan);
    var records: std.ArrayList(Loaded) = .empty;
    for (names.items) |name| {
        const where = try std.fs.path.join(arena, &.{ dir, name });
        const bytes = cwd.readFileAlloc(io, try std.fs.path.join(arena, &.{ full, name }), arena, .limited(max_record_bytes)) catch |e| {
            try found.append(arena, try arena.print("{s}: unreadable ({s})", .{ where, @errorName(e) }));
            continue;
        };
        const record = parse(arena, bytes) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.InvalidRecord => {
                try found.append(arena, try arena.print("{s}: not a schema-{d} record (a field is missing or has the wrong type)", .{ where, schema_version }));
                continue;
            },
        };
        try found.appendSlice(arena, try problems(arena, name, record));
        try records.append(arena, .{ .file = name, .record = record });
    }
    if (records.items.len == 0 and found.items.len == 0) try found.append(arena, try arena.print("{s}: no records", .{dir}));
    return .{ .records = records.items, .problems = found.items };
}

fn lessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.lessThan(u8, a, b);
}

/// Finite and small enough to round in integer arithmetic.
fn representable(x: f64) bool {
    return std.math.isFinite(x) and x >= 0 and x < 1e15;
}

const header =
    \\<!-- kind: reference -->
    \\# Benchmarks
    \\
    \\The accepted speed records of nuclis, one table per model, rendered by
    \\`nuclis-bench report` from `bench/results/*.json`. Change a record, then
    \\run `make bench ARGS=report`; `make check` fails while this page and the
    \\records differ.
    \\
    \\## Method
    \\
    \\
;

const legend =
    \\
    \\Prefill and decode are tokens per second and TTFT the milliseconds to the
    \\first token, each the mean over the row's measured samples. Session is the
    \\session block (KV cache and recurrent state); Peak RSS is the whole bench
    \\process's peak resident memory. Sizes are in mebibytes, rounded to the
    \\nearest whole one.
    \\
;

/// The page for `records`, in their order.
pub fn render(arena: Allocator, records: []const Loaded) Allocator.Error![]const u8 {
    var out: std.Io.Writer.Allocating = .init(arena);
    renderTo(arena, &out.writer, records) catch |err| switch (err) {
        error.OutOfMemory, error.WriteFailed => return error.OutOfMemory,
    };
    return out.written();
}

fn renderTo(arena: Allocator, w: *std.Io.Writer, records: []const Loaded) (std.Io.Writer.Error || Allocator.Error)!void {
    try w.writeAll(header);
    try w.print("- Hardware: {s}\n", .{try distinct(arena, records, "hardware")});
    try w.print("- Build: `{s}`, Zig {s}\n", .{ try distinct(arena, records, "build_mode"), try distinct(arena, records, "zig_version") });
    try w.print("- Backend: `{s}`, KV cache `{s}`, {s} output tokens per sample\n", .{
        try distinct(arena, records, "backend"),
        try distinct(arena, records, "kv_precision"),
        try distinct(arena, records, "output_tokens"),
    });
    try w.writeAll("- Method: ");
    try cell(w, try distinct(arena, records, "method"));
    try w.writeAll("\n");
    try w.writeAll(legend);

    var models: std.ArrayList([]const u8) = .empty;
    for (records) |r| {
        for (models.items) |m| {
            if (std.mem.eql(u8, m, r.record.model)) break;
        } else try models.append(arena, r.record.model);
    }
    std.mem.sort([]const u8, models.items, {}, lessThan);

    for (models.items) |model| {
        try w.print("\n## {s}\n\n", .{model});
        try w.writeAll("| Context | Prompt tokens | Samples | Prefill tok/s | Decode tok/s | TTFT ms | Session MiB | Peak RSS MiB |\n");
        try w.writeAll("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for (records) |r| {
            if (!std.mem.eql(u8, r.record.model, model)) continue;
            for (r.record.rows) |row| {
                try w.print("| {d} | {d} | {d} | ", .{ r.record.context, row.prompt_tokens, row.samples });
                try hundredths(w, row.prefill_tok_s);
                try w.writeAll(" | ");
                try hundredths(w, row.decode_tok_s);
                try w.writeAll(" | ");
                try whole(w, row.ttft_ms);
                try w.print(" | {d} | {d} |\n", .{ mebibytes(row.session_bytes), mebibytes(row.peak_rss_bytes) });
            }
        }
        try w.writeAll("\n| Record | Workload | Revision | Date | Version |\n");
        try w.writeAll("| --- | --- | --- | --- | --- |\n");
        for (records) |r| {
            if (!std.mem.eql(u8, r.record.model, model)) continue;
            try w.print("| `{s}` | `{s}` | `{s}` | ", .{ r.file, r.record.workload, r.record.git_revision });
            try cell(w, r.record.date);
            try w.writeAll(" | ");
            try cell(w, r.record.nuclis_version);
            try w.writeAll(" |\n");
        }
    }
}

/// The distinct values of `field` across `records`, in first-seen order,
/// joined by ", "; numbers in decimal.
fn distinct(arena: Allocator, records: []const Loaded, comptime field: []const u8) Allocator.Error![]const u8 {
    var seen: std.ArrayList([]const u8) = .empty;
    for (records) |r| {
        const raw = @field(r.record, field);
        const text: []const u8 = if (@TypeOf(raw) == []const u8) raw else try arena.print("{d}", .{raw});
        for (seen.items) |s| {
            if (std.mem.eql(u8, s, text)) break;
        } else try seen.append(arena, text);
    }
    return std.mem.join(arena, ", ", seen.items);
}

/// A table cell's text: `|` escaped, line breaks as spaces.
fn cell(w: *std.Io.Writer, text: []const u8) std.Io.Writer.Error!void {
    for (text) |c| switch (c) {
        '|' => try w.writeAll("\\|"),
        '\n', '\r' => try w.writeByte(' '),
        else => try w.writeByte(c),
    };
}

/// `x` rounded to two decimals; `-` when it cannot be rounded.
fn hundredths(w: *std.Io.Writer, x: f64) std.Io.Writer.Error!void {
    if (!representable(x)) return w.writeAll("-");
    const h: u64 = @intFromFloat(@round(x * 100));
    try w.print("{d}.{d:0>2}", .{ h / 100, h % 100 });
}

/// `x` rounded to a whole number; `-` when it cannot be rounded.
fn whole(w: *std.Io.Writer, x: f64) std.Io.Writer.Error!void {
    if (!representable(x)) return w.writeAll("-");
    const n: u64 = @intFromFloat(@round(x));
    try w.print("{d}", .{n});
}

/// Bytes in mebibytes, rounded half up.
fn mebibytes(bytes: u64) u64 {
    return bytes / mebibyte + @intFromBool(bytes % mebibyte >= mebibyte / 2);
}

/// Renders the page from the records under `root` and writes it.
pub fn writeReport(arena: Allocator, io: std.Io, root: []const u8, records: []const Loaded) !void {
    const text = try render(arena, records);
    const full = try std.fs.path.join(arena, &.{ root, report_path });
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = full, .data = text });
}

/// True when the page on disk is exactly the rendering of `records`; a
/// missing page is stale.
pub fn checkReport(arena: Allocator, io: std.Io, root: []const u8, records: []const Loaded) !bool {
    const text = try render(arena, records);
    const full = try std.fs.path.join(arena, &.{ root, report_path });
    const on_disk = std.Io.Dir.cwd().readFileAlloc(io, full, arena, .limited(max_report_bytes)) catch |err| switch (err) {
        error.FileNotFound, error.StreamTooLong => return false,
        else => |e| return e,
    };
    return std.mem.eql(u8, text, on_disk);
}

const testing = std.testing;

const sample =
    \\{
    \\  "schema_version": 1,
    \\  "workload": "speed",
    \\  "model": "tiny-1b",
    \\  "model_sha256": "abc",
    \\  "date": "2026-12-01",
    \\  "git_revision": "0123456789ab",
    \\  "nuclis_version": "nuclis 0.1.0-dev+0123456",
    \\  "build_mode": "safe",
    \\  "zig_version": "0.17.1",
    \\  "hardware": "Test Machine",
    \\  "backend": "metal",
    \\  "kv_precision": "f16",
    \\  "context": 32768,
    \\  "output_tokens": 128,
    \\  "method": "greedy | fixed budget",
    \\  "unknown_field": {"ignored": [1, 2]},
    \\  "rows": [
    \\    {"prompt_tokens": 512, "samples": 3, "prefill_tok_s": 298.9, "decode_tok_s": 44.95, "ttft_ms": 1156.5, "session_bytes": 2464677888, "peak_rss_bytes": 1048575},
    \\    {"prompt_tokens": 4096, "samples": 3, "prefill_tok_s": 459, "decode_tok_s": 43.07, "ttft_ms": 8915.49, "session_bytes": 1879048192, "peak_rss_bytes": 524287}
    \\  ]
    \\}
;

test "a record parses, ignores unknown fields, and holds" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const record = try parse(a, sample);
    try testing.expectEqualStrings("tiny-1b", record.model);
    try testing.expectEqual(@as(usize, 2), record.rows.len);
    try testing.expectEqual(@as(f64, 459), record.rows[1].prefill_tok_s);
    try testing.expectEqual(@as(usize, 0), (try problems(a, "speed--tiny-1b.json", record)).len);
}

test "the schema, empty fields, the file name, and bad rows are refused" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectError(error.InvalidRecord, parse(a, "{not json"));
    try testing.expectError(error.InvalidRecord, parse(a, "{\"rows\": [{\"prompt_tokens\": 1}]}"));
    try testing.expectError(error.InvalidRecord, parse(a, "{\"context\": \"big\"}"));
    var record = try parse(a, sample);
    record.schema_version = 2;
    record.hardware = "";
    const rows = [_]Row{
        .{ .prompt_tokens = 40000, .samples = 1, .prefill_tok_s = 1, .decode_tok_s = 1, .ttft_ms = 1, .session_bytes = 0, .peak_rss_bytes = 0 },
        .{ .prompt_tokens = 0, .samples = 1, .prefill_tok_s = std.math.inf(f64), .decode_tok_s = -1, .ttft_ms = 1, .session_bytes = 0, .peak_rss_bytes = 0 },
    };
    record.rows = &rows;
    const found = try problems(a, "other.json", record);
    const needles = [_][]const u8{
        "bench/results/other.json: schema_version 2, expected 1",
        "hardware is missing or empty",
        "belongs in speed--tiny-1b.json",
        "row 0: 40000 prompt tokens do not fit context 32768",
        "row 1: prompt_tokens and samples must be positive",
        "row 1: prefill_tok_s must be a positive finite number",
        "row 1: decode_tok_s must be a positive finite number",
    };
    for (needles) |needle| {
        for (found) |line| {
            if (std.mem.indexOf(u8, line, needle) != null) break;
        } else {
            std.debug.print("missing '{s}'\n", .{needle});
            return error.TestExpectedProblem;
        }
    }
    record.rows = &.{};
    const empty = try problems(a, "speed--tiny-1b.json", record);
    try testing.expectEqualStrings("bench/results/speed--tiny-1b.json: no rows", empty[empty.len - 1]);
}

test "the page renders deterministically, rounding in integers" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const record = try parse(a, sample);
    const loaded = [_]Loaded{.{ .file = "speed--tiny-1b.json", .record = record }};
    const page = try render(a, &loaded);
    try testing.expect(std.mem.startsWith(u8, page, "<!-- kind: reference -->\n# Benchmarks\n"));
    try testing.expect(std.mem.indexOf(u8, page, "- Hardware: Test Machine\n") != null);
    try testing.expect(std.mem.indexOf(u8, page, "- Build: `safe`, Zig 0.17.1\n") != null);
    try testing.expect(std.mem.indexOf(u8, page, "- Backend: `metal`, KV cache `f16`, 128 output tokens per sample\n") != null);
    try testing.expect(std.mem.indexOf(u8, page, "- Method: greedy \\| fixed budget\n") != null);
    // 1156.5 rounds away from zero; 2464677888 bytes is exactly 2350.5 MiB.
    try testing.expect(std.mem.indexOf(u8, page, "| 32768 | 512 | 3 | 298.90 | 44.95 | 1157 | 2351 | 1 |\n") != null);
    try testing.expect(std.mem.indexOf(u8, page, "| 32768 | 4096 | 3 | 459.00 | 43.07 | 8915 | 1792 | 0 |\n") != null);
    try testing.expect(std.mem.endsWith(u8, page, "| `speed--tiny-1b.json` | `speed` | `0123456789ab` | 2026-12-01 | nuclis 0.1.0-dev+0123456 |\n"));
    try testing.expectEqualStrings(page, try render(a, &loaded));
}

test "records group by model in name order, and distinct values join" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    var zeta = try parse(a, sample);
    zeta.model = "zeta";
    zeta.hardware = "Other Machine";
    var alpha = try parse(a, sample);
    alpha.model = "alpha";
    var alpha_long = alpha;
    alpha_long.workload = "speed-64k";
    const loaded = [_]Loaded{
        .{ .file = "speed--zeta.json", .record = zeta },
        .{ .file = "speed--alpha.json", .record = alpha },
        .{ .file = "speed-64k--alpha.json", .record = alpha_long },
    };
    const page = try render(a, &loaded);
    try testing.expect(std.mem.indexOf(u8, page, "- Hardware: Other Machine, Test Machine\n") != null);
    const first = std.mem.indexOf(u8, page, "\n## alpha\n").?;
    const second = std.mem.indexOf(u8, page, "\n## zeta\n").?;
    try testing.expect(first < second);
    const short = std.mem.indexOf(u8, page, "| `speed--alpha.json` |").?;
    const long = std.mem.indexOf(u8, page, "| `speed-64k--alpha.json` |").?;
    try testing.expect(short < long and long < second);
}

test "the records load sorted, and the page round-trips through disk" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const root = try a.print(".zig-cache/tmp/{s}", .{tmp.sub_path});
    const none = try loadAll(a, testing.io, root);
    try testing.expectEqualStrings("bench/results: no records", none.problems[0]);

    try tmp.dir.createDirPath(testing.io, "bench/results");
    try tmp.dir.createDirPath(testing.io, "docs");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bench/results/speed--tiny-1b.json", .data = sample });
    const other = try std.mem.replaceOwned(u8, a, sample, "\"speed\"", "\"long\"");
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bench/results/long--tiny-1b.json", .data = other });
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bench/results/notes.txt", .data = "ignored" });
    const set = try loadAll(a, testing.io, root);
    try testing.expectEqual(@as(usize, 0), set.problems.len);
    try testing.expectEqual(@as(usize, 2), set.records.len);
    try testing.expectEqualStrings("long--tiny-1b.json", set.records[0].file);
    try testing.expectEqualStrings("speed--tiny-1b.json", set.records[1].file);

    try testing.expect(!try checkReport(a, testing.io, root, set.records));
    try writeReport(a, testing.io, root, set.records);
    try testing.expect(try checkReport(a, testing.io, root, set.records));
    try tmp.dir.writeFile(testing.io, .{ .sub_path = report_path, .data = "edited by hand\n" });
    try testing.expect(!try checkReport(a, testing.io, root, set.records));

    try tmp.dir.writeFile(testing.io, .{ .sub_path = "bench/results/broken--tiny-1b.json", .data = "{\"rows\": 3}" });
    const broken = try loadAll(a, testing.io, root);
    try testing.expectEqual(@as(usize, 2), broken.records.len);
    try testing.expect(std.mem.indexOf(u8, broken.problems[0], "broken--tiny-1b.json: not a schema-1 record") != null);
}
