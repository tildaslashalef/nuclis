//! `verify-harness`: the engine side of the chat gate templates, run by
//! `nuclis-verify` (verify/run.zig) without the nuclis CLI. `trace` steps a
//! pinned token array through `inference.engine` and writes each position's
//! layer outputs and the last position's logits in the layout `nuclis
//! generate --trace-dir` writes, for `compare.zig` to hold against a fixture.
//! `perplexity` runs `nuclis eval`'s method over a text and holds the result
//! to a pinned reference. The family checks (`generation`, `laya`, ...) are
//! the full-model checks, one module each beside this one, run as
//! subcommands. It reaches the engine only through its public root.
//! Exit status: 0 passed, 1 failed, 2 a command line it cannot run.
const std = @import("std");
const inference = @import("inference");
const engine = inference.engine;
const Allocator = std.mem.Allocator;

const usage =
    \\usage: verify-harness trace --model PATH --backend cpu|metal [--kv f32|f16|q8_0|fp8_e4m3]
    \\                            --prompt-tokens FILE|DIR --out-dir DIR [--capacity N]
    \\       verify-harness perplexity --model PATH --backend cpu|metal [--kv f32|f16|q8_0|fp8_e4m3]
    \\                            --text PATH --reference JSON [--windows N] [--ctx-size N]
    \\                            [--max-delta F]
    \\       verify-harness generation MODEL [--metal] [--draft-model F] [--vision-check MMPROJ] ...
    \\       verify-harness vocabulary MODEL|LAYA_DIR
    \\       verify-harness laya LAYA_DIR [--backend cpu|metal [--profile]]
    \\       verify-harness embeddinggemma MODEL traces|vectors|google|images|audio|bench
    \\                            [--backend cpu|metal] [--mmproj MMPROJ] [--only CASE] [FIXTURES_DIR]
    \\       verify-harness qwen3-tts MODEL_DIR codec|codec-metal|talker|talker-metal|clone ...
    \\       verify-harness nemotron-asr MODEL [FIXTURES] [--metal] [--bench] [--clip FILE]...
    \\                            [--agree] [--pin]
    \\       verify-harness cohere-transcribe MODEL [FIXTURES] [--metal] [--part encoder|decoder|times]
    \\                            [--bench] [--compare] [--batch] [--pin]
    \\       verify-harness qwen4-modules MODEL_SHARD_1 [FIXTURES_DIR]
    \\       verify-harness cross-encoding NEW VALIDATED [--rows N] [--min-mean ENC=X]...
    \\       verify-harness help
    \\
    \\trace       steps the token array (a JSON file, or a trace directory holding
    \\            prompt-tokens.json) and writes token-<p>-layer-<l>.f32 for every
    \\            position and layer, and logits.f32 for the last position, to DIR
    \\perplexity  sliding-window perplexity over the text, as nuclis eval computes
    \\            it, against the reference: within F absolute with --max-delta,
    \\            else within the reference's relative tolerance (default 0.5 %)
    \\
    \\The family checks hold one model's forward, sessions, or tokenizer against
    \\its pinned fixtures; each module's doc comment gives its full arguments.
    \\
    \\--kv defaults to f32 on the CPU and f16 on Metal, as the configuration does.
    \\
;

/// The largest token array read, as `nuclis generate --prompt-tokens` bounds it.
pub const max_prompt_bytes = 16 * 1024 * 1024;
/// The largest text read; a corpus is never truncated, a larger one refused.
pub const max_text_bytes = 16 * 1024 * 1024;
/// The largest reference file read.
const max_reference_bytes = 64 * 1024;
/// The bound on |ppl − reference| / reference, unless the reference states its own.
pub const default_tolerance = 0.005;
/// A trace session's smallest capacity.
const min_trace_capacity = 32;
const prompt_tokens_name = "prompt-tokens.json";

const UsageError = error{Usage} || Allocator.Error;

/// Why a command line was refused.
const Diagnostic = struct {
    message: []const u8 = "",

    fn fail(d: *Diagnostic, message: []const u8) error{Usage} {
        d.message = message;
        return error.Usage;
    }
};

pub const TraceOptions = struct {
    model: []const u8,
    backend: engine.Backend,
    kv: ?engine.KvPrecision = null,
    prompt_tokens: []const u8,
    out_dir: []const u8,
    capacity: ?usize = null,
};

pub const PerplexityOptions = struct {
    model: []const u8,
    backend: engine.Backend,
    kv: ?engine.KvPrecision = null,
    text: []const u8,
    reference: []const u8,
    windows: ?usize = null,
    ctx: ?usize = null,
    max_delta: ?f64 = null,
};

/// The cache precision a run uses: the requested one, else the
/// configuration's default for the backend.
pub fn kvFor(backend: engine.Backend, kv: ?engine.KvPrecision) engine.KvPrecision {
    return kv orelse switch (backend) {
        .cpu => .f32,
        .metal => .f16,
    };
}

/// Flag values shared by both subcommands, parsed in one pass.
const Flags = struct {
    model: ?[]const u8 = null,
    backend: ?engine.Backend = null,
    kv: ?engine.KvPrecision = null,
    prompt_tokens: ?[]const u8 = null,
    out_dir: ?[]const u8 = null,
    capacity: ?usize = null,
    text: ?[]const u8 = null,
    reference: ?[]const u8 = null,
    windows: ?usize = null,
    ctx: ?usize = null,
    max_delta: ?f64 = null,
};

fn parseFlags(args: []const []const u8, allowed: []const []const u8, diag: *Diagnostic) error{Usage}!Flags {
    var flags: Flags = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        const known = for (allowed) |name| {
            if (std.mem.eql(u8, name, flag)) break true;
        } else false;
        if (!known) return diag.fail("unknown flag for this subcommand");
        if (i + 1 >= args.len) return diag.fail("a flag needs a value");
        i += 1;
        const text = args[i];
        if (std.mem.eql(u8, flag, "--model")) {
            flags.model = text;
        } else if (std.mem.eql(u8, flag, "--backend")) {
            flags.backend = std.meta.stringToEnum(engine.Backend, text) orelse return diag.fail("--backend is cpu or metal");
        } else if (std.mem.eql(u8, flag, "--kv")) {
            flags.kv = std.meta.stringToEnum(engine.KvPrecision, text) orelse return diag.fail("--kv is f32, f16, q8_0, or fp8_e4m3");
        } else if (std.mem.eql(u8, flag, "--prompt-tokens")) {
            flags.prompt_tokens = text;
        } else if (std.mem.eql(u8, flag, "--out-dir")) {
            flags.out_dir = text;
        } else if (std.mem.eql(u8, flag, "--text")) {
            flags.text = text;
        } else if (std.mem.eql(u8, flag, "--reference")) {
            flags.reference = text;
        } else if (std.mem.eql(u8, flag, "--capacity")) {
            flags.capacity = try positive(text, diag, "--capacity");
        } else if (std.mem.eql(u8, flag, "--windows")) {
            flags.windows = try positive(text, diag, "--windows");
        } else if (std.mem.eql(u8, flag, "--ctx-size")) {
            flags.ctx = try positive(text, diag, "--ctx-size");
        } else if (std.mem.eql(u8, flag, "--max-delta")) {
            const value = std.fmt.parseFloat(f64, text) catch return diag.fail("--max-delta is a number");
            if (!std.math.isFinite(value) or !(value > 0)) return diag.fail("--max-delta must be positive and finite");
            flags.max_delta = value;
        } else unreachable;
    }
    return flags;
}

fn positive(text: []const u8, diag: *Diagnostic, comptime flag: []const u8) error{Usage}!usize {
    const value = std.fmt.parseInt(usize, text, 10) catch return diag.fail(flag ++ " is a positive integer");
    if (value == 0 or value > inference.max_capacity) return diag.fail(flag ++ " is a positive integer within the session ceiling");
    return value;
}

pub fn parseTrace(args: []const []const u8, diag: *Diagnostic) error{Usage}!TraceOptions {
    const f = try parseFlags(args, &.{ "--model", "--backend", "--kv", "--prompt-tokens", "--out-dir", "--capacity" }, diag);
    return .{
        .model = f.model orelse return diag.fail("trace needs --model"),
        .backend = f.backend orelse return diag.fail("trace needs --backend"),
        .kv = f.kv,
        .prompt_tokens = f.prompt_tokens orelse return diag.fail("trace needs --prompt-tokens"),
        .out_dir = f.out_dir orelse return diag.fail("trace needs --out-dir"),
        .capacity = f.capacity,
    };
}

pub fn parsePerplexity(args: []const []const u8, diag: *Diagnostic) error{Usage}!PerplexityOptions {
    const f = try parseFlags(args, &.{ "--model", "--backend", "--kv", "--text", "--reference", "--windows", "--ctx-size", "--max-delta" }, diag);
    const ctx = f.ctx;
    if (ctx) |n| if (n < 2) return diag.fail("--ctx-size must be at least 2");
    return .{
        .model = f.model orelse return diag.fail("perplexity needs --model"),
        .backend = f.backend orelse return diag.fail("perplexity needs --backend"),
        .kv = f.kv,
        .text = f.text orelse return diag.fail("perplexity needs --text"),
        .reference = f.reference orelse return diag.fail("perplexity needs --reference"),
        .windows = f.windows,
        .ctx = ctx,
        .max_delta = f.max_delta,
    };
}

/// A JSON array of at least one token id, owned by `gpa`.
pub fn parsePromptTokens(gpa: Allocator, text: []const u8) ![]u32 {
    const parsed = std.json.parseFromSlice([]u32, gpa, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidPromptTokens,
    };
    defer parsed.deinit();
    if (parsed.value.len == 0) return error.EmptyPrompt;
    return gpa.dupe(u32, parsed.value);
}

/// `path` itself, or `path/prompt-tokens.json` when `path` is a directory.
fn promptTokensFile(arena: Allocator, io: std.Io, path: []const u8) ![]const u8 {
    const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (stat.kind == .directory) return std.fs.path.join(arena, &.{ path, prompt_tokens_name });
    return path;
}

/// Room for the prompt and the one token `generate` would add, at least
/// `min_trace_capacity`, rounded up to a power of two.
pub fn traceCapacity(tokens: usize) usize {
    return std.math.ceilPowerOfTwoAssert(usize, @max(min_trace_capacity, tokens + 1));
}

/// Writes each position's layer outputs as `nuclis generate --trace-dir`
/// does: `<dir>/token-<position>-layer-<layer>.f32`, little-endian F32.
const LayerWriter = struct {
    io: std.Io,
    dir: []const u8,
    position: usize = 0,
    /// The most layers one position reported.
    layers: usize = 0,

    fn check(context: *anyopaque) !void {
        const self: *LayerWriter = @ptrCast(@alignCast(context));
        try self.io.checkCancel();
    }

    fn layer(context: *anyopaque, index: usize, values: []const f32) !void {
        const self: *LayerWriter = @ptrCast(@alignCast(context));
        var buffer: [4096]u8 = undefined;
        const name = try std.fmt.bufPrint(&buffer, "{s}/token-{d}-layer-{d}.f32", .{ self.dir, self.position, index });
        try writeFloats(self.io, name, values);
        self.layers = @max(self.layers, index + 1);
    }

    fn observer(self: *LayerWriter) engine.Observer {
        return .{ .context = self, .check = check, .layer = layer };
    }
};

fn writeFloats(io: std.Io, path: []const u8, values: []const f32) !void {
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    var buffer: [4096]u8 = undefined;
    var writer = file.writer(io, &buffer);
    for (values) |value| try writer.interface.writeInt(u32, @bitCast(value), .little);
    try writer.interface.flush();
}

fn argmax(values: []const f32) usize {
    var best: usize = 0;
    for (values, 0..) |v, i| {
        if (v > values[best]) best = i;
    }
    return best;
}

/// Steps the prompt token by token, as `nuclis generate` does with a layer
/// observer (the CPU reference always; Metal while the observer is set), and
/// writes the trace.
pub fn runTrace(gpa: Allocator, io: std.Io, o: TraceOptions, out: *std.Io.Writer) !void {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const tokens_path = try promptTokensFile(arena, io, o.prompt_tokens);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, tokens_path, arena, .limited(max_prompt_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.LimitExceeded,
        else => |e| return e,
    };
    const ids = try parsePromptTokens(gpa, bytes);
    defer gpa.free(ids);
    const capacity = o.capacity orelse traceCapacity(ids.len);
    if (ids.len > capacity) return error.ContextFull;

    const kv = kvFor(o.backend, o.kv);
    var eng = try engine.Engine.open(gpa, io, o.model, o.backend, capacity, kv, null, .none);
    defer eng.deinit();
    const vocabulary = eng.vocab.tokens.len;
    for (ids) |id| if (id >= vocabulary) return error.InvalidPromptTokens;
    try std.Io.Dir.cwd().createDirPath(io, o.out_dir);

    const logits = try gpa.alloc(f32, vocabulary);
    defer gpa.free(logits);
    var writer: LayerWriter = .{ .io = io, .dir = o.out_dir };
    const observer = writer.observer();
    for (ids, 0..) |id, i| {
        writer.position = eng.model.session().position;
        try eng.model.step(id, if (i + 1 == ids.len) logits else null, null, null, null, observer);
    }
    for (logits) |v| if (!std.math.isFinite(v)) return error.NonfiniteLogits;
    try writeFloats(io, try std.fs.path.join(arena, &.{ o.out_dir, "logits.f32" }), logits);
    try out.print("trace: {s} on {s}, KV {s}: {d} positions x {d} layers and {d} logits written to {s}; greedy {d}\n", .{
        eng.name, @tagName(o.backend), @tagName(eng.kv_precision), ids.len, writer.layers, vocabulary, o.out_dir, argmax(logits),
    });
}

/// A pinned perplexity run, as `nuclis eval --reference` reads it; fields
/// it does not name are ignored.
pub const Reference = struct {
    text_sha256: []const u8,
    ctx: usize,
    chunks: usize,
    ppl: f64,
    /// The running perplexity after each window, so fewer windows compare.
    chunk_ppl: ?[]const f64 = null,
    tolerance: ?f64 = null,

    /// Its perplexity after the first `chunks` windows.
    pub fn after(self: Reference, chunks: usize) error{ReferenceMismatch}!f64 {
        if (chunks == self.chunks) return self.ppl;
        const running = self.chunk_ppl orelse return error.ReferenceMismatch;
        if (chunks == 0 or chunks > self.chunks or running.len != self.chunks) return error.ReferenceMismatch;
        return running[chunks - 1];
    }
};

/// −log softmax(`logits`)[`target`]: the maximum subtracted in F32 and the
/// exponentials summed in F64, as `nuclis eval` and its reference do.
pub fn rowNll(logits: []const f32, target: u32) f64 {
    var max = logits[0];
    for (logits[1..]) |v| max = @max(max, v);
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(v - max);
    return -(@as(f64, logits[target] - max) - @log(sum));
}

/// The running negative log-likelihood and its perplexity.
pub const Accumulator = struct {
    nll: f64 = 0,
    count: usize = 0,

    pub fn add(self: *Accumulator, v: f64) void {
        self.nll += v;
        self.count += 1;
    }
    pub fn ppl(self: Accumulator) f64 {
        return @exp(self.nll / @as(f64, @floatFromInt(self.count)));
    }
};

/// Row `first` of a window is the first whose next token is scored.
pub fn firstScored(ctx: usize) usize {
    return ctx / 2;
}

/// The windows a text of `tokens` yields at `ctx`, capped by `chunks`.
pub fn windowCount(tokens: usize, ctx: usize, chunks: ?usize) error{TextTooShort}!usize {
    const whole = tokens / ctx;
    if (whole == 0) return error.TextTooShort;
    const wanted = chunks orelse return whole;
    if (wanted == 0 or wanted > whole) return error.TextTooShort;
    return wanted;
}

/// Copies window `index` of `tokens` into `out` and writes `bos` over its
/// first token, which is context only and never scored.
pub fn window(tokens: []const u32, index: usize, out: []u32, bos: ?u32) void {
    @memcpy(out, tokens[index * out.len ..][0..out.len]);
    if (bos) |id| out[0] = id;
}

/// The verdict on a measured perplexity: within `max_delta` absolute when
/// given, else within `tolerance` of the reference, relatively.
pub const Verdict = struct {
    measured: f64,
    expected: f64,
    absolute: f64,
    relative: f64,
    passed: bool,

    pub fn judge(measured: f64, expected: f64, max_delta: ?f64, tolerance: f64) Verdict {
        const absolute = @abs(measured - expected);
        const relative = absolute / expected;
        const within = if (max_delta) |d| absolute <= d else relative <= tolerance;
        const passed = std.math.isFinite(measured) and within;
        return .{ .measured = measured, .expected = expected, .absolute = absolute, .relative = relative, .passed = passed };
    }
};

/// `nuclis eval`'s method over `o.text` against `o.reference`; true when the
/// perplexity holds.
pub fn runPerplexity(gpa: Allocator, io: std.Io, o: PerplexityOptions, out: *std.Io.Writer) !bool {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const reference_bytes = std.Io.Dir.cwd().readFileAlloc(io, o.reference, arena, .limited(max_reference_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.LimitExceeded,
        else => |e| return e,
    };
    const reference = std.json.parseFromSliceLeaky(Reference, arena, reference_bytes, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReference,
    };
    const ctx = o.ctx orelse reference.ctx;
    if (ctx != reference.ctx) {
        try out.print("perplexity: the reference ran windows of {d} tokens, not {d}\n", .{ reference.ctx, ctx });
        return error.ReferenceMismatch;
    }
    const chunks_wanted = o.windows orelse reference.chunks;
    const expected = reference.after(chunks_wanted) catch |err| {
        try out.print("perplexity: the reference ran {d} windows and records no running value for {d}\n", .{ reference.chunks, chunks_wanted });
        return err;
    };

    const text = std.Io.Dir.cwd().readFileAlloc(io, o.text, gpa, .limited(max_text_bytes)) catch |err| switch (err) {
        error.StreamTooLong => return error.LimitExceeded,
        else => |e| return e,
    };
    defer gpa.free(text);
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    const text_sha256 = std.fmt.bytesToHex(digest, .lower);
    if (!std.mem.eql(u8, reference.text_sha256, &text_sha256)) {
        try out.print("perplexity: {s} (sha256 {s}) is not the text the reference ran (sha256 {s})\n", .{ o.text, text_sha256[0..16], reference.text_sha256[0..@min(reference.text_sha256.len, 16)] });
        return error.ReferenceMismatch;
    }

    const kv = kvFor(o.backend, o.kv);
    var eng = try engine.Engine.open(gpa, io, o.model, o.backend, ctx, kv, null, .none);
    defer eng.deinit();
    // The reference tokenizes without parsing special markers; the merge
    // work is linear in the text, which is itself bounded.
    const encoded = try eng.encoder.encode(gpa, text, false, .{ .input_bytes = text.len, .output_tokens = text.len + 1, .bpe_work = @max(64 * 1024 * 1024, 64 * text.len) });
    defer gpa.free(encoded);
    const bos = eng.textBos();
    // The text starts with BOS, and each window again over its first token.
    const tokens = try gpa.alloc(u32, encoded.len + @intFromBool(bos != null));
    defer gpa.free(tokens);
    if (bos) |id| tokens[0] = id;
    @memcpy(tokens[tokens.len - encoded.len ..], encoded);
    const chunks = try windowCount(tokens.len, ctx, chunks_wanted);

    const vocabulary = eng.vocab.tokens.len;
    const first = firstScored(ctx);
    // The scored half is read back in pieces of one prefill chunk, bounding
    // the host rows.
    const piece = @min(ctx - first, engine.prefill_chunk);
    const rows = try gpa.alloc(f32, piece * vocabulary);
    defer gpa.free(rows);
    const ids = try gpa.alloc(u32, ctx);
    defer gpa.free(ids);
    var watch: LayerWriter = .{ .io = io, .dir = "" };
    const observer: engine.Observer = .{ .context = &watch, .check = LayerWriter.check };
    var sums: Accumulator = .{};
    for (0..chunks) |c| {
        window(tokens, c, ids, bos);
        eng.model.reset();
        if (first > 0) try eng.model.prefill(ids[0..first], null, null, null, null, null, observer);
        var at = first;
        while (at < ctx) {
            const count = @min(piece, ctx - at);
            try eng.model.prefillRows(ids[at..][0..count], vocabulary, rows[0 .. count * vocabulary], observer);
            // Row `at + j` predicts token `at + j + 1`; the last has no next.
            for (0..count) |j| {
                if (at + j + 1 >= ctx) break;
                sums.add(rowNll(rows[j * vocabulary ..][0..vocabulary], ids[at + j + 1]));
            }
            at += count;
        }
        try out.print("perplexity: window {d} of {d}, running {d:.4}\n", .{ c + 1, chunks, sums.ppl() });
        try out.flush();
    }
    const verdict = Verdict.judge(sums.ppl(), expected, o.max_delta, reference.tolerance orelse default_tolerance);
    const bound = if (o.max_delta) |d|
        try arena.print("|delta| <= {d}", .{d})
    else
        try arena.print("relative <= {d:.2}%", .{(reference.tolerance orelse default_tolerance) * 100});
    try out.print("perplexity: {s} on {s}, KV {s}: {d:.4} over {d} windows of {d}; reference {d:.4}; delta {d:.4} ({d:.3}%), bound {s}: {s}\n", .{
        eng.name,         @tagName(o.backend),    @tagName(eng.kv_precision), verdict.measured,                       chunks, ctx, verdict.expected,
        verdict.absolute, verdict.relative * 100, bound,                      if (verdict.passed) "ok" else "FAILED",
    });
    return verdict.passed;
}

fn dispatch(init: std.process.Init, args: []const []const u8, out: *std.Io.Writer, err: *std.Io.Writer) !u8 {
    if (args.len == 0) {
        try err.writeAll(usage);
        return 2;
    }
    const name = args[0];
    const rest = args[1..];
    if (std.mem.eql(u8, name, "help") or std.mem.eql(u8, name, "--help") or std.mem.eql(u8, name, "-h")) {
        try out.writeAll(usage);
        return 0;
    }
    var diag: Diagnostic = .{};
    if (std.mem.eql(u8, name, "trace")) {
        const options = parseTrace(rest, &diag) catch {
            try err.print("error: {s}\n{s}", .{ diag.message, usage });
            return 2;
        };
        runTrace(init.gpa, init.io, options, out) catch |e| {
            try err.print("error: trace: {s}\n", .{@errorName(e)});
            return 1;
        };
        return 0;
    }
    if (std.mem.eql(u8, name, "perplexity")) {
        const options = parsePerplexity(rest, &diag) catch {
            try err.print("error: {s}\n{s}", .{ diag.message, usage });
            return 2;
        };
        const passed = runPerplexity(init.gpa, init.io, options, out) catch |e| {
            try err.print("error: perplexity: {s}\n", .{@errorName(e)});
            return 1;
        };
        return if (passed) 0 else 1;
    }
    inline for (family_checks) |entry| {
        if (std.mem.eql(u8, name, entry.name)) {
            // A check writes through its own handles; what is buffered here goes first.
            try out.flush();
            try err.flush();
            entry.module.execute(init, args) catch |e| {
                try err.print("error: {s}: {s}\n", .{ entry.name, @errorName(e) });
                return 1;
            };
            return 0;
        }
    }
    try err.print("error: unknown subcommand {s}\n{s}", .{ name, usage });
    return 2;
}

/// The family checks by subcommand. Each module's `execute` takes the
/// command line from the subcommand's name on, as its standalone `main` read
/// `argv`, so `args[1..]` are its arguments.
const family_checks = .{
    .{ .name = "generation", .module = @import("generation.zig") },
    .{ .name = "vocabulary", .module = @import("vocabulary.zig") },
    .{ .name = "laya", .module = @import("laya.zig") },
    .{ .name = "embeddinggemma", .module = @import("embeddinggemma.zig") },
    .{ .name = "qwen3-tts", .module = @import("qwen3_tts.zig") },
    .{ .name = "nemotron-asr", .module = @import("nemotron_asr.zig") },
    .{ .name = "cohere-transcribe", .module = @import("cohere_transcribe.zig") },
    .{ .name = "qwen4-modules", .module = @import("qwen4_modules.zig") },
    .{ .name = "cross-encoding", .module = @import("cross_encoding.zig") },
};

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

const testing = std.testing;

test {
    // Analyse every subcommand, the family checks included, without a model.
    _ = &dispatch;
}

test "trace flags parse, and what trace cannot run is refused" {
    var diag: Diagnostic = .{};
    const o = try parseTrace(&.{ "--model", "m.gguf", "--backend", "cpu", "--kv", "q8_0", "--prompt-tokens", "fx", "--out-dir", "out", "--capacity", "16" }, &diag);
    try testing.expectEqualStrings("m.gguf", o.model);
    try testing.expectEqual(engine.Backend.cpu, o.backend);
    try testing.expectEqual(engine.KvPrecision.q8_0, o.kv.?);
    try testing.expectEqual(@as(usize, 16), o.capacity.?);
    try testing.expectError(error.Usage, parseTrace(&.{ "--model", "m", "--backend", "gpu", "--prompt-tokens", "fx", "--out-dir", "o" }, &diag));
    try testing.expectError(error.Usage, parseTrace(&.{ "--model", "m", "--backend", "cpu", "--prompt-tokens", "fx" }, &diag));
    try testing.expectError(error.Usage, parseTrace(&.{ "--model", "m", "--backend", "cpu", "--prompt-tokens", "fx", "--out-dir", "o", "--capacity", "0" }, &diag));
    try testing.expectError(error.Usage, parseTrace(&.{ "--model", "m", "--text", "t" }, &diag));
    try testing.expectError(error.Usage, parseTrace(&.{"--model"}, &diag));
}

test "perplexity flags parse, and a bad bound or window is refused" {
    var diag: Diagnostic = .{};
    const o = try parsePerplexity(&.{ "--model", "m", "--backend", "metal", "--text", "wiki.raw", "--reference", "r.json", "--windows", "2", "--ctx-size", "512", "--max-delta", "0.05" }, &diag);
    try testing.expectEqual(@as(usize, 2), o.windows.?);
    try testing.expectEqual(@as(usize, 512), o.ctx.?);
    try testing.expectEqual(@as(f64, 0.05), o.max_delta.?);
    try testing.expect(o.kv == null);
    try testing.expectError(error.Usage, parsePerplexity(&.{ "--model", "m", "--backend", "metal", "--text", "t", "--reference", "r", "--max-delta", "-1" }, &diag));
    try testing.expectError(error.Usage, parsePerplexity(&.{ "--model", "m", "--backend", "metal", "--text", "t", "--reference", "r", "--ctx-size", "1" }, &diag));
    try testing.expectError(error.Usage, parsePerplexity(&.{ "--model", "m", "--backend", "metal", "--text", "t" }, &diag));
    try testing.expectError(error.Usage, parsePerplexity(&.{ "--model", "m", "--backend", "metal", "--text", "t", "--reference", "r", "--out-dir", "o" }, &diag));
}

test "the cache defaults follow the configuration: F32 on the CPU, F16 on Metal" {
    try testing.expectEqual(engine.KvPrecision.f32, kvFor(.cpu, null));
    try testing.expectEqual(engine.KvPrecision.f16, kvFor(.metal, null));
    try testing.expectEqual(engine.KvPrecision.q8_0, kvFor(.cpu, .q8_0));
}

test "prompt tokens are a non-empty array of ids" {
    const ids = try parsePromptTokens(testing.allocator, "[2, 9259, 236764]");
    defer testing.allocator.free(ids);
    try testing.expectEqualSlices(u32, &.{ 2, 9259, 236764 }, ids);
    try testing.expectError(error.EmptyPrompt, parsePromptTokens(testing.allocator, "[]"));
    try testing.expectError(error.InvalidPromptTokens, parsePromptTokens(testing.allocator, "[-1]"));
    try testing.expectError(error.InvalidPromptTokens, parsePromptTokens(testing.allocator, "{\"tokens\": [1]}"));
}

test "a trace session holds the prompt and one more, at least 32" {
    try testing.expectEqual(@as(usize, 32), traceCapacity(3));
    try testing.expectEqual(@as(usize, 32), traceCapacity(31));
    try testing.expectEqual(@as(usize, 64), traceCapacity(32));
    try testing.expectEqual(@as(usize, 4096), traceCapacity(2648));
}

test "the layer writer names files as nuclis generate --trace-dir does" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var buffer: [256]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buffer, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    var writer: LayerWriter = .{ .io = testing.io, .dir = dir, .position = 2 };
    const observer = writer.observer();
    try observer.layer.?(observer.context, 5, &.{ 1.0, -2.5 });
    try observer.check.?(observer.context);
    try testing.expectEqual(@as(usize, 6), writer.layers);
    const bytes = try tmp.dir.readFileAlloc(testing.io, "token-2-layer-5.f32", testing.allocator, .limited(64));
    defer testing.allocator.free(bytes);
    try testing.expectEqual(@as(usize, 8), bytes.len);
    try testing.expectEqual(@as(f32, -2.5), @as(f32, @bitCast(std.mem.readInt(u32, bytes[4..8], .little))));
}

test "windows, scored rows, and the negative log-likelihood" {
    try testing.expectEqual(@as(usize, 256), firstScored(512));
    try testing.expectEqual(@as(usize, 3), try windowCount(1600, 512, null));
    try testing.expectEqual(@as(usize, 2), try windowCount(1600, 512, 2));
    try testing.expectError(error.TextTooShort, windowCount(1600, 512, 4));
    try testing.expectError(error.TextTooShort, windowCount(100, 512, null));
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var out: [3]u32 = undefined;
    window(&tokens, 1, &out, 99);
    try testing.expectEqualSlices(u32, &.{ 99, 5, 6 }, &out);
    window(&tokens, 0, &out, null);
    try testing.expectEqualSlices(u32, &.{ 1, 2, 3 }, &out);
    // Uniform logits over four ids: log 4 each.
    try testing.expectApproxEqAbs(@log(4.0), rowNll(&.{ 0, 0, 0, 0 }, 2), 1e-12);
    var sums: Accumulator = .{};
    sums.add(@log(4.0));
    sums.add(@log(4.0));
    try testing.expectApproxEqAbs(@as(f64, 4), sums.ppl(), 1e-9);
}

test "a reference compares at its window count, or a running value" {
    const reference: Reference = .{ .text_sha256 = "x", .ctx = 512, .chunks = 4, .ppl = 9.5, .chunk_ppl = &.{ 11.0, 10.0, 9.8, 9.5 } };
    try testing.expectEqual(@as(f64, 9.5), try reference.after(4));
    try testing.expectEqual(@as(f64, 10.0), try reference.after(2));
    try testing.expectError(error.ReferenceMismatch, reference.after(5));
    try testing.expectError(error.ReferenceMismatch, reference.after(0));
    const bare: Reference = .{ .text_sha256 = "x", .ctx = 512, .chunks = 4, .ppl = 9.5 };
    try testing.expectError(error.ReferenceMismatch, bare.after(2));
}

test "the verdict: absolute with a delta, relative without" {
    try testing.expect(Verdict.judge(10.04, 10.0, null, default_tolerance).passed);
    try testing.expect(!Verdict.judge(10.06, 10.0, null, default_tolerance).passed);
    try testing.expect(Verdict.judge(10.06, 10.0, 0.1, default_tolerance).passed);
    try testing.expect(!Verdict.judge(10.2, 10.0, 0.1, default_tolerance).passed);
    try testing.expect(!Verdict.judge(std.math.nan(f64), 10.0, 0.1, default_tolerance).passed);
    try testing.expect(Verdict.judge(10.2, 10.0, null, 0.05).passed);
}
