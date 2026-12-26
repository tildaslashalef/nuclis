//! `nuclis-bench ab`: the speed loop's A/B driver. `--save-base` copies
//! `./zig-out/bin/nuclis` to the main checkout's `.zig-cache/speed/base/`
//! with its revision, so every worktree compares against one base binary. A
//! comparison runs the base and the tree's binary in interleaved pairs per
//! context, the first mover swapped each pair so thermal drift cancels, and
//! reports both means and medians, the change, and a verdict per metric. Each
//! run is its own `nuclis bench --json` process with one warm-up and one
//! measured run.
const std = @import("std");
const manifest = @import("manifest.zig");
const Allocator = std.mem.Allocator;

pub const candidate = manifest.nuclis_binary;
const base_dir = ".zig-cache/speed/base";
const max_output_bytes = 64 << 20;
/// Every context runs in a session of this size.
pub const ctx_size = 32768;
pub const contexts_known = [_]u32{ 512, 4096, 16384, 32639 };
const max_pairs = 100;

/// Below this change in percent a metric is noise, whatever its spread.
pub const noise_percent = 1.5;

pub const Model = struct {
    /// The `app/catalog.json` entry.
    entry: []const u8,
    /// Its short alias, also the directory of its token arrays under
    /// `fixtures/runs/`.
    alias: []const u8,
};

pub const models = [_]Model{
    .{ .entry = "inkling-2-mini", .alias = "inkling2" },
    .{ .entry = "gemma-4-e4b-qat", .alias = "gemma4-e4b" },
    .{ .entry = "qwen4-35b-a3b", .alias = "qwen4" },
};

pub fn findModel(name: []const u8) ?Model {
    for (models) |m| {
        if (std.mem.eql(u8, m.entry, name) or std.mem.eql(u8, m.alias, name)) return m;
    }
    return null;
}

pub const Kv = manifest.Kv;

pub const Options = struct {
    save_base: bool = false,
    model: Model = models[0],
    contexts: []const u32 = &.{512},
    pairs: u32 = 3,
    max_tokens: u32 = 128,
    kv: Kv = .f16,
    dry_run: bool = false,
    help: bool = false,
};

pub const usage =
    \\usage: nuclis-bench ab --save-base
    \\       nuclis-bench ab [--model NAME] [--contexts N,N] [--pairs N]
    \\                       [--max-tokens N] [--kv f16|f32|q8_0|fp8_e4m3] [--dry-run]
    \\
    \\  --save-base       copy ./zig-out/bin/nuclis to the main checkout's
    \\                    .zig-cache/speed/base/ with its revision
    \\  --model NAME      inkling-2-mini (inkling2, the default),
    \\                    gemma-4-e4b-qat (gemma4-e4b), qwen4-35b-a3b (qwen4)
    \\  --contexts N,N    prompt lengths from 512, 4096, 16384, 32639 (512)
    \\  --pairs N         interleaved base/tree pairs per context (3)
    \\  --max-tokens N    decode tokens per run (128)
    \\  --kv P            attention cache precision (f16)
    \\  --dry-run         print the commands instead of running them
    \\
    \\A metric's verdict is NOISE when its change is under 1.5 % or within
    \\twice the standard error of the pairs' differences, else FASTER or
    \\SLOWER. Build the tree first (make build); the base stays until the
    \\next --save-base.
    \\
;

pub const Diagnostic = struct {
    message: []const u8 = "",
};

fn fail(diag: *Diagnostic, message: []const u8) error{Usage} {
    diag.message = message;
    return error.Usage;
}

pub const UsageError = error{Usage} || Allocator.Error;

pub fn parseArgs(arena: Allocator, args: []const []const u8, diag: *Diagnostic) UsageError!Options {
    var options: Options = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            options.help = true;
            return options;
        } else if (std.mem.eql(u8, arg, "--save-base")) {
            options.save_base = true;
        } else if (std.mem.eql(u8, arg, "--dry-run")) {
            options.dry_run = true;
        } else if (std.mem.eql(u8, arg, "--model")) {
            const name = try value(args, &i, diag, "--model needs a name");
            options.model = findModel(name) orelse {
                diag.message = try arena.print("--model {s}: not one of inkling-2-mini, gemma-4-e4b-qat, qwen4-35b-a3b (or inkling2, gemma4-e4b, qwen4)", .{name});
                return error.Usage;
            };
        } else if (std.mem.eql(u8, arg, "--contexts")) {
            options.contexts = try parseContexts(arena, try value(args, &i, diag, "--contexts needs a list"), diag);
        } else if (std.mem.eql(u8, arg, "--pairs")) {
            options.pairs = try positive(try value(args, &i, diag, "--pairs needs a count"), diag, "--pairs must be a whole number from 1 to 100");
            if (options.pairs > max_pairs) return fail(diag, "--pairs must be a whole number from 1 to 100");
        } else if (std.mem.eql(u8, arg, "--max-tokens")) {
            options.max_tokens = try positive(try value(args, &i, diag, "--max-tokens needs a count"), diag, "--max-tokens must be a positive whole number");
        } else if (std.mem.eql(u8, arg, "--kv")) {
            const text = try value(args, &i, diag, "--kv needs a precision");
            options.kv = std.meta.stringToEnum(Kv, text) orelse return fail(diag, "--kv must be f16, f32, q8_0, or fp8_e4m3");
        } else {
            diag.message = try arena.print("ab: unknown argument {s}", .{arg});
            return error.Usage;
        }
    }
    if (options.save_base and (options.dry_run or args.len > 1)) return fail(diag, "--save-base takes no other flag");
    for (options.contexts) |c| {
        if (@as(u64, c) + options.max_tokens > ctx_size) {
            diag.message = try arena.print("--max-tokens {d} does not fit a {d}-token prompt in the {d}-token session", .{ options.max_tokens, c, ctx_size });
            return error.Usage;
        }
    }
    return options;
}

fn value(args: []const []const u8, i: *usize, diag: *Diagnostic, message: []const u8) error{Usage}![]const u8 {
    if (i.* + 1 >= args.len) return fail(diag, message);
    i.* += 1;
    return args[i.*];
}

fn positive(text: []const u8, diag: *Diagnostic, message: []const u8) error{Usage}!u32 {
    const n = std.fmt.parseInt(u32, text, 10) catch return fail(diag, message);
    if (n == 0) return fail(diag, message);
    return n;
}

/// `512,4096` into its lengths: each a known one, none twice.
pub fn parseContexts(arena: Allocator, text: []const u8, diag: *Diagnostic) UsageError![]const u32 {
    var list: std.ArrayList(u32) = .empty;
    var it = std.mem.tokenizeScalar(u8, text, ',');
    while (it.next()) |raw| {
        const item = std.mem.trim(u8, raw, " ");
        const n = std.fmt.parseInt(u32, item, 10) catch return fail(diag, "--contexts takes 512, 4096, 16384, or 32639, comma-separated");
        if (std.mem.indexOfScalar(u32, &contexts_known, n) == null) return fail(diag, "--contexts takes 512, 4096, 16384, or 32639, comma-separated");
        if (std.mem.indexOfScalar(u32, list.items, n) != null) return fail(diag, "--contexts names a length twice");
        try list.append(arena, n);
    }
    if (list.items.len == 0) return fail(diag, "--contexts needs at least one length");
    return list.items;
}

/// The token array of `context` for `model`.
pub fn promptPath(arena: Allocator, model: Model, context: u32) Allocator.Error![]const u8 {
    return arena.print("fixtures/runs/{s}/prompt-{d}.json", .{ model.alias, context });
}

/// One `nuclis bench` process: one warm-up, one measured run.
pub fn benchArgv(arena: Allocator, binary: []const u8, model_path: []const u8, prompt: []const u8, options: Options) Allocator.Error![]const []const u8 {
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.appendSlice(arena, &.{ binary, "bench", "--backend", "metal", "--model", model_path, "--prompt-tokens", prompt });
    try argv.appendSlice(arena, &.{ "--max-tokens", try arena.print("{d}", .{options.max_tokens}) });
    try argv.appendSlice(arena, &.{ "--ctx-size", try arena.print("{d}", .{ctx_size}) });
    try argv.appendSlice(arena, &.{ "--kv", @tagName(options.kv), "--warmup", "1", "--repeat", "1", "--json" });
    return argv.items;
}

/// The two rates of one run.
pub const Rates = struct {
    prefill: f64,
    decode: f64,
};

/// The rates in `nuclis bench --json`'s report: the means over its measured
/// runs. Null when the text holds no report or the report measured nothing.
pub fn parseRates(arena: Allocator, text: []const u8) Allocator.Error!?Rates {
    const Report = struct {
        mean_prefill_tokens_per_second: ?f64 = null,
        mean_decode_tokens_per_second: ?f64 = null,
    };
    // The report is the one JSON object on standard output.
    const start = std.mem.indexOfScalar(u8, text, '{') orelse return null;
    const end = std.mem.lastIndexOfScalar(u8, text, '}') orelse return null;
    if (end < start) return null;
    const report = std.json.parseFromSliceLeaky(Report, arena, text[start .. end + 1], .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    const prefill = report.mean_prefill_tokens_per_second orelse return null;
    const decode = report.mean_decode_tokens_per_second orelse return null;
    if (!std.math.isFinite(prefill) or !std.math.isFinite(decode) or !(prefill > 0) or !(decode > 0)) return null;
    return .{ .prefill = prefill, .decode = decode };
}

pub const Verdict = enum { NOISE, FASTER, SLOWER };

/// One metric over the pairs: the base's and the tree's means and medians,
/// the change of the means in percent, the standard error of the pairs'
/// differences, and the verdict.
pub const Summary = struct {
    base_mean: f64,
    head_mean: f64,
    base_median: f64,
    head_median: f64,
    delta_percent: f64,
    standard_error: f64,
    verdict: Verdict,
};

pub fn mean(values: []const f64) f64 {
    if (values.len == 0) return 0;
    var sum: f64 = 0;
    for (values) |v| sum += v;
    return sum / @as(f64, @floatFromInt(values.len));
}

/// The median of `values`; sorts a copy in `arena`.
pub fn median(arena: Allocator, values: []const f64) Allocator.Error!f64 {
    if (values.len == 0) return 0;
    const sorted = try arena.dupe(f64, values);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    const mid = sorted.len / 2;
    return if (sorted.len % 2 == 1) sorted[mid] else (sorted[mid - 1] + sorted[mid]) / 2;
}

/// NOISE under `noise_percent` or within twice the standard error of the
/// pairs' differences; otherwise the sign decides.
pub fn verdict(delta_percent: f64, mean_difference: f64, standard_error: f64) Verdict {
    if (@abs(delta_percent) < noise_percent) return .NOISE;
    if (@abs(mean_difference) <= 2 * standard_error) return .NOISE;
    return if (delta_percent > 0) .FASTER else .SLOWER;
}

/// `base` and `head` are the pairs' values in pair order, of equal length.
pub fn summarize(arena: Allocator, base: []const f64, head: []const f64) Allocator.Error!Summary {
    const n = @min(base.len, head.len);
    const base_mean = mean(base[0..n]);
    const head_mean = mean(head[0..n]);
    var difference_sum: f64 = 0;
    for (base[0..n], head[0..n]) |b, h| difference_sum += h - b;
    const count: f64 = @floatFromInt(@max(n, 1));
    const mean_difference = difference_sum / count;
    // The paired standard error; one pair has no spread to measure.
    var standard_error: f64 = 0;
    if (n > 1) {
        var squares: f64 = 0;
        for (base[0..n], head[0..n]) |b, h| {
            const d = (h - b) - mean_difference;
            squares += d * d;
        }
        standard_error = @sqrt(squares / (count - 1)) / @sqrt(count);
    }
    const delta_percent = if (base_mean > 0) (head_mean - base_mean) / base_mean * 100 else 0;
    return .{
        .base_mean = base_mean,
        .head_mean = head_mean,
        .base_median = try median(arena, base[0..n]),
        .head_median = try median(arena, head[0..n]),
        .delta_percent = delta_percent,
        .standard_error = standard_error,
        .verdict = verdict(delta_percent, mean_difference, standard_error),
    };
}

/// `x` with two decimals, rounded in integers; `-` when it cannot be.
pub fn fixed2(arena: Allocator, x: f64) Allocator.Error![]const u8 {
    const magnitude = @abs(x);
    if (!std.math.isFinite(x) or magnitude >= 1e15) return "-";
    const h: u64 = @intFromFloat(@round(magnitude * 100));
    const sign: []const u8 = if (x < 0 and h > 0) "-" else "";
    return arena.print("{s}{d}.{d:0>2}", .{ sign, h / 100, h % 100 });
}

/// A change in percent with its sign: `+1.70%`, `-0.11%`.
pub fn percent(arena: Allocator, x: f64) Allocator.Error![]const u8 {
    const text = try fixed2(arena, x);
    if (text.len > 0 and (text[0] == '-' or text[0] == '+')) return arena.print("{s}%", .{text});
    return arena.print("+{s}%", .{text});
}

/// One table line: the context, the metric, both means and medians, the
/// change, and the verdict.
pub fn writeRow(arena: Allocator, out: *std.Io.Writer, context: u32, metric: []const u8, s: Summary) !void {
    try out.print("{d:>7}  {s:<8} {s:>10} {s:>10} {s:>12} {s:>12} {s:>9}  {s}\n", .{
        context,
        metric,
        try fixed2(arena, s.base_mean),
        try fixed2(arena, s.head_mean),
        try fixed2(arena, s.base_median),
        try fixed2(arena, s.head_median),
        try percent(arena, s.delta_percent),
        @tagName(s.verdict),
    });
}

pub const table_header = "context  metric    base mean  head mean  base median  head median    change  verdict\n";

// ---- effects -----------------------------------------------------------------

/// Standard output of `argv`, or null when it exits non-zero.
pub fn output(arena: Allocator, io: std.Io, argv: []const []const u8) !?[]const u8 {
    const result = try std.process.run(arena, io, .{
        .argv = argv,
        .cwd = .inherit,
        .stdout_limit = .limited(max_output_bytes),
        .stderr_limit = .limited(1 << 20),
    });
    return switch (result.term) {
        .exited => |code| if (code == 0) result.stdout else null,
        else => null,
    };
}

/// The main checkout's root, which its linked worktrees share; null outside
/// a repository.
pub fn mainRoot(arena: Allocator, io: std.Io) !?[]const u8 {
    const text = try output(arena, io, &.{ "git", "rev-parse", "--path-format=absolute", "--git-common-dir" }) orelse return null;
    return std.fs.path.dirname(std.mem.trim(u8, text, " \r\n"));
}

/// `git rev-parse --short HEAD`, or "unknown".
pub fn revision(arena: Allocator, io: std.Io) ![]const u8 {
    const text = try output(arena, io, &.{ "git", "rev-parse", "--short", "HEAD" }) orelse return "unknown";
    return std.mem.trim(u8, text, " \r\n");
}

/// True when the working tree differs from HEAD (untracked files count).
pub fn dirty(arena: Allocator, io: std.Io) !bool {
    const text = try output(arena, io, &.{ "git", "status", "--porcelain" }) orelse return true;
    return std.mem.trim(u8, text, " \r\n").len > 0;
}

pub const BaseInfo = struct {
    revision: []const u8 = "unknown",
    dirty: bool = false,
};

/// Runs `ab` with `args`; the exit status.
pub fn main(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    const arena = init.arena.allocator();
    const io = init.io;
    var diag: Diagnostic = .{};
    const options = parseArgs(arena, args, &diag) catch |e| switch (e) {
        error.Usage => {
            try err.print("error: {s}\n{s}", .{ diag.message, usage });
            return 2;
        },
        else => |other| return other,
    };
    if (options.help) {
        try out.writeAll(usage);
        return 0;
    }
    const main_root = try mainRoot(arena, io) orelse ".";
    const base = try std.fs.path.join(arena, &.{ main_root, base_dir });
    const base_binary = try std.fs.path.join(arena, &.{ base, "nuclis" });
    const base_json = try std.fs.path.join(arena, &.{ base, "base.json" });
    const cwd = std.Io.Dir.cwd();

    if (options.save_base) {
        if (!manifest.exists(io, candidate)) {
            try err.print("error: {s} is missing: build first (make build)\n", .{candidate});
            return 1;
        }
        try cwd.createDirPath(io, base);
        // Removed, never overwritten: macOS keeps the old file's code
        // signature cached and kills a binary rewritten under it.
        cwd.deleteFile(io, base_binary) catch |e| switch (e) {
            error.FileNotFound => {},
            else => |other| return other,
        };
        if (try output(arena, io, &.{ "cp", "-p", candidate, base_binary }) == null) {
            try err.print("error: could not copy {s} to {s}\n", .{ candidate, base_binary });
            return 1;
        }
        const saved: BaseInfo = .{ .revision = try revision(arena, io), .dirty = try dirty(arena, io) };
        var text: std.Io.Writer.Allocating = .init(arena);
        try std.json.Stringify.value(saved, .{}, &text.writer);
        try text.writer.writeAll("\n");
        try cwd.writeFile(io, .{ .sub_path = base_json, .data = text.written() });
        try out.print("ab: base saved: {s} at {s}{s}\n", .{ base_binary, saved.revision, if (saved.dirty) " (dirty tree)" else "" });
        return 0;
    }

    if (!manifest.exists(io, base_binary)) {
        try err.print("error: no base binary at {s}: run `nuclis-bench ab --save-base` at the revision to compare against\n", .{base_binary});
        return 1;
    }
    if (!manifest.exists(io, candidate)) {
        try err.print("error: {s} is missing: build first (make build)\n", .{candidate});
        return 1;
    }
    const info: BaseInfo = blk: {
        const bytes = cwd.readFileAlloc(io, base_json, arena, .limited(1 << 16)) catch break :blk .{};
        break :blk std.json.parseFromSliceLeaky(BaseInfo, arena, bytes, .{ .ignore_unknown_fields = true }) catch .{};
    };
    const head: BaseInfo = .{ .revision = try revision(arena, io), .dirty = try dirty(arena, io) };
    const catalog = manifest.Catalog.read(arena, io, ".") catch |e| {
        try err.print("error: {s} is unreadable ({s})\n", .{ manifest.catalog_path, @errorName(e) });
        return 1;
    };
    const model_path = manifest.resolveEntry(arena, catalog, init.environ_map, options.model.entry) catch |e| {
        try err.print("error: model {s}: {s}\n", .{ options.model.entry, @errorName(e) });
        return 1;
    };
    if (!options.dry_run and !manifest.exists(io, model_path)) {
        try err.print("error: model {s} is not on disk at {s}\n", .{ options.model.entry, model_path });
        return 1;
    }
    for (options.contexts) |context| {
        const prompt = try promptPath(arena, options.model, context);
        if (!manifest.exists(io, prompt)) {
            try err.print("error: no token array {s}\n", .{prompt});
            return 1;
        }
    }

    try out.print("ab: base {s}{s} against HEAD {s}{s}; {s}, {d} pair{s}, {d} tokens, kv {s}\n", .{
        info.revision,
        if (info.dirty) " (dirty)" else "",
        head.revision,
        if (head.dirty) " (dirty)" else "",
        options.model.entry,
        options.pairs,
        if (options.pairs == 1) "" else "s",
        options.max_tokens,
        @tagName(options.kv),
    });
    if (options.dry_run) {
        for (options.contexts) |context| {
            const prompt = try promptPath(arena, options.model, context);
            for ([_][]const u8{ base_binary, candidate }) |binary| {
                const argv = try benchArgv(arena, binary, model_path, prompt, options);
                try out.print("would run {d}x: {s}\n", .{ options.pairs, try std.mem.join(arena, " ", argv) });
            }
        }
        return 0;
    }

    const Measured = struct { context: u32, prefill: Summary, decode: Summary };
    var rows: std.ArrayList(Measured) = .empty;
    for (options.contexts) |context| {
        const prompt = try promptPath(arena, options.model, context);
        const base_argv = try benchArgv(arena, base_binary, model_path, prompt, options);
        const head_argv = try benchArgv(arena, candidate, model_path, prompt, options);
        const n = options.pairs;
        const base_prefill = try arena.alloc(f64, n);
        const base_decode = try arena.alloc(f64, n);
        const head_prefill = try arena.alloc(f64, n);
        const head_decode = try arena.alloc(f64, n);
        for (0..n) |pair| {
            // The first mover alternates, so drift falls on both sides.
            const base_first = pair % 2 == 0;
            for (0..2) |turn| {
                const is_base = (turn == 0) == base_first;
                const argv = if (is_base) base_argv else head_argv;
                const rates = try measure(arena, io, argv, err) orelse return 1;
                if (is_base) {
                    base_prefill[pair] = rates.prefill;
                    base_decode[pair] = rates.decode;
                } else {
                    head_prefill[pair] = rates.prefill;
                    head_decode[pair] = rates.decode;
                }
            }
            try out.print("ab: {d} pair {d}/{d}: base {s} / {s}, head {s} / {s} tok/s (prefill / decode)\n", .{
                context,
                pair + 1,
                n,
                try fixed2(arena, base_prefill[pair]),
                try fixed2(arena, base_decode[pair]),
                try fixed2(arena, head_prefill[pair]),
                try fixed2(arena, head_decode[pair]),
            });
            try out.flush();
        }
        try rows.append(arena, .{
            .context = context,
            .prefill = try summarize(arena, base_prefill, head_prefill),
            .decode = try summarize(arena, base_decode, head_decode),
        });
    }
    try out.print("\nbase {s}{s} vs HEAD {s}{s} ({s}, tok/s, positive change is faster)\n", .{
        info.revision,
        if (info.dirty) " (dirty)" else "",
        head.revision,
        if (head.dirty) " (dirty)" else "",
        options.model.entry,
    });
    try out.writeAll(table_header);
    for (rows.items) |row| {
        try writeRow(arena, out, row.context, "prefill", row.prefill);
        try writeRow(arena, out, row.context, "decode", row.decode);
    }
    return 0;
}

/// Runs one `nuclis bench` and reads its rates; null (after saying why)
/// when it fails or measures nothing.
fn measure(arena: Allocator, io: std.Io, argv: []const []const u8, err: *std.Io.Writer) !?Rates {
    const result = try std.process.run(arena, io, .{
        .argv = argv,
        .cwd = .inherit,
        .stdout_limit = .limited(max_output_bytes),
        .stderr_limit = .limited(1 << 20),
    });
    const command = try std.mem.join(arena, " ", argv);
    const ok = switch (result.term) {
        .exited => |code| code == 0,
        else => false,
    };
    if (!ok) {
        const tail = result.stderr[result.stderr.len -| 2000..];
        try err.print("error: {s} failed:\n{s}\n", .{ command, tail });
        return null;
    }
    return try parseRates(arena, result.stdout) orelse {
        try err.print("error: {s} measured nothing\n", .{command});
        return null;
    };
}

const testing = std.testing;

fn parsed(arena: Allocator, args: []const []const u8) UsageError!Options {
    var diag: Diagnostic = .{};
    return parseArgs(arena, args, &diag);
}

test "defaults, catalogue names and aliases, and every flag" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const plain = try parsed(a, &.{});
    try testing.expectEqualStrings("inkling-2-mini", plain.model.entry);
    try testing.expectEqual(@as(usize, 1), plain.contexts.len);
    try testing.expectEqual(@as(u32, 512), plain.contexts[0]);
    try testing.expectEqual(@as(u32, 3), plain.pairs);
    try testing.expectEqual(@as(u32, 128), plain.max_tokens);
    try testing.expectEqual(Kv.f16, plain.kv);
    try testing.expect(!plain.dry_run and !plain.save_base);

    try testing.expectEqualStrings("qwen4-35b-a3b", (try parsed(a, &.{ "--model", "qwen4" })).model.entry);
    try testing.expectEqualStrings("gemma4-e4b", (try parsed(a, &.{ "--model", "gemma-4-e4b-qat" })).model.alias);
    const full = try parsed(a, &.{ "--contexts", "512,4096,32639", "--pairs", "5", "--max-tokens", "64", "--kv", "q8_0", "--dry-run" });
    try testing.expectEqualSlices(u32, &.{ 512, 4096, 32639 }, full.contexts);
    try testing.expectEqual(@as(u32, 5), full.pairs);
    try testing.expectEqual(@as(u32, 64), full.max_tokens);
    try testing.expectEqual(Kv.q8_0, full.kv);
    try testing.expect(full.dry_run);
    try testing.expect((try parsed(a, &.{"--save-base"})).save_base);
    try testing.expect((try parsed(a, &.{ "--pairs", "2", "--help" })).help);
}

test "bad flags, lengths, and counts are refused" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const bad = [_][]const []const u8{
        &.{"--bogus"},
        &.{ "--model", "llama" },
        &.{"--model"},
        &.{ "--contexts", "1000" },
        &.{ "--contexts", "512,512" },
        &.{ "--contexts", "," },
        &.{ "--contexts", "x" },
        &.{ "--pairs", "0" },
        &.{ "--pairs", "101" },
        &.{ "--pairs", "-1" },
        &.{ "--max-tokens", "0" },
        &.{ "--kv", "bf16" },
        &.{ "--save-base", "--dry-run" },
        // 32,639 prompt tokens and 130 more do not fit 32,768.
        &.{ "--contexts", "32639", "--max-tokens", "130" },
    };
    for (bad) |args| try testing.expectError(error.Usage, parsed(a, args));
    _ = try parsed(a, &.{ "--contexts", "32639", "--max-tokens", "129" });
}

test "the bench command and its token array" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const options = try parsed(a, &.{ "--model", "qwen4", "--max-tokens", "32", "--kv", "f32" });
    const prompt = try promptPath(a, options.model, 4096);
    try testing.expectEqualStrings("fixtures/runs/qwen4/prompt-4096.json", prompt);
    const argv = try benchArgv(a, "base/nuclis", "/m/q.gguf", prompt, options);
    const expected = [_][]const u8{ "base/nuclis", "bench", "--backend", "metal", "--model", "/m/q.gguf", "--prompt-tokens", "fixtures/runs/qwen4/prompt-4096.json", "--max-tokens", "32", "--ctx-size", "32768", "--kv", "f32", "--warmup", "1", "--repeat", "1", "--json" };
    try testing.expectEqual(expected.len, argv.len);
    for (expected, argv) |want, got| try testing.expectEqualStrings(want, got);
}

test "the rates come from the report's means" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    const report =
        \\{
        \\  "schema_version": 1,
        \\  "backend": "metal",
        \\  "model_path": "/m/q.gguf",
        \\  "context": 32768,
        \\  "sampling_options": {"temperature": 0},
        \\  "samples": [{"warmup": true, "prefill_tokens_per_second": 1.0}, {"warmup": false, "prefill_tokens_per_second": 442.57}],
        \\  "mean_prefill_tokens_per_second": 442.57,
        \\  "mean_decode_tokens_per_second": 44.95,
        \\  "mean_first_token_milliseconds": 1156.88
        \\}
    ;
    const rates = (try parseRates(a, report)).?;
    try testing.expectEqual(@as(f64, 442.57), rates.prefill);
    try testing.expectEqual(@as(f64, 44.95), rates.decode);
    // A progress line before the report does not hide it.
    try testing.expect(try parseRates(a, "loading\n" ++ report ++ "\n") != null);
    try testing.expect(try parseRates(a, "{\"mean_decode_tokens_per_second\": 44.95}") == null);
    try testing.expect(try parseRates(a, "{\"mean_prefill_tokens_per_second\": 0, \"mean_decode_tokens_per_second\": 1}") == null);
    try testing.expect(try parseRates(a, "no report") == null);
    try testing.expect(try parseRates(a, "} {") == null);
}

test "means, medians, the paired error, and the verdict" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectEqual(@as(f64, 2), mean(&.{ 1, 2, 3 }));
    try testing.expectEqual(@as(f64, 2), try median(a, &.{ 3, 1, 2 }));
    try testing.expectEqual(@as(f64, 2.5), try median(a, &.{ 4, 1, 3, 2 }));

    // A steady 10 % gain: every pair agrees, so the error is zero.
    const faster = try summarize(a, &.{ 100, 100, 100 }, &.{ 110, 110, 110 });
    try testing.expectEqual(Verdict.FASTER, faster.verdict);
    try testing.expectApproxEqAbs(@as(f64, 10), faster.delta_percent, 1e-9);
    try testing.expectEqual(@as(f64, 0), faster.standard_error);
    try testing.expectEqual(Verdict.SLOWER, (try summarize(a, &.{ 100, 100 }, &.{ 95, 95 })).verdict);
    // Under 1.5 % is noise however tight.
    try testing.expectEqual(Verdict.NOISE, (try summarize(a, &.{ 100, 100 }, &.{ 101, 101 })).verdict);
    // A 5 % mean change that the pairs disagree on is noise: differences
    // +25, -15 have a mean of 5 and a standard error of 20.
    const spread = try summarize(a, &.{ 100, 100 }, &.{ 125, 85 });
    try testing.expectApproxEqAbs(@as(f64, 20), spread.standard_error, 1e-9);
    try testing.expectEqual(Verdict.NOISE, spread.verdict);
    // One pair: no spread, so the threshold alone decides.
    try testing.expectEqual(Verdict.FASTER, (try summarize(a, &.{100}, &.{102})).verdict);
    try testing.expectEqual(Verdict.NOISE, verdict(-1.4, -1.4, 0));
}

test "numbers print with two decimals and a signed change" {
    var state: std.heap.ArenaAllocator = .init(testing.allocator);
    defer state.deinit();
    const a = state.allocator();
    try testing.expectEqualStrings("298.90", try fixed2(a, 298.9));
    try testing.expectEqualStrings("0.05", try fixed2(a, 0.049999));
    try testing.expectEqualStrings("-1.25", try fixed2(a, -1.25));
    try testing.expectEqualStrings("0.00", try fixed2(a, -0.001));
    try testing.expectEqualStrings("-", try fixed2(a, std.math.nan(f64)));
    try testing.expectEqualStrings("+1.70%", try percent(a, 1.7));
    try testing.expectEqualStrings("-0.11%", try percent(a, -0.11));
    var buffer: std.Io.Writer.Allocating = .init(a);
    try writeRow(a, &buffer.writer, 512, "decode", try summarize(a, &.{ 44, 46 }, &.{ 45, 47 }));
    try testing.expectEqualStrings("    512  decode        45.00      46.00        45.00        46.00    +2.22%  FASTER\n", buffer.written());
}
