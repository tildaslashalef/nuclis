//! `nuclis eval`: teacher-forced perplexity over a text file. The text is
//! tokenized raw, cut into windows of `ctx` tokens, and each window runs from
//! an empty session with its first token replaced by the model's BOS (when
//! it has one); the negative log-likelihood of every actual next token in the
//! window's second half is summed in F64: `llama-perplexity`'s method, so a
//! reference from either tool compares. `--reference` reads a pinned run on
//! the same file and `--write-reference` writes one (docs/guide/eval.md
//! § The reference file).
const std = @import("std");
const inference = @import("inference");
const engine = @import("app").engine;
const config = @import("app").config;
const interrupt = @import("app").interrupt;
const kit = @import("term").ui;
const model = @import("model/root.zig");
const build_options = @import("build_options");

/// What only this command reads from the command line; the model, backend,
/// cache precision, and forced profile arrive resolved (`config.Resolved`).
pub const Options = struct {
    /// The LoRA adapters to open the model with, resolved to files
    /// (`lora.zig`); borrowed.
    loras: []const inference.lora.Spec = &.{},
    /// Directory for ephemeral SSD-paged KV files (`<root>/cache/kv`); borrowed.
    kv_cache_dir: ?[]const u8 = null,
    file: ?[]const u8 = null,
    /// Tokens per window; the reference's when one is given, else `default_ctx`.
    ctx: ?usize = null,
    /// Windows evaluated from the start of the text; the reference's when one
    /// is given, else every whole window.
    chunks: ?usize = null,
    reference: ?[]const u8 = null,
    /// Where to write this run as a reference; an existing file is refused.
    write_reference: ?[]const u8 = null,
};

pub const default_ctx = 512;
/// The largest text read; a corpus is never truncated, a larger one refused.
pub const max_text_bytes = 16 * 1024 * 1024;
/// The bound on |ppl − reference| / reference, unless the reference states
/// its own.
pub const tolerance = 0.005;

/// A pinned reference run: what `--write-reference` writes (`Written`), or a
/// `llama-perplexity` run pinned before nuclis was its own reference. Fields
/// it does not name are ignored.
pub const Reference = struct {
    tool: []const u8,
    revision: []const u8,
    text_sha256: []const u8,
    ctx: usize,
    chunks: usize,
    ppl: f64,
    ppl_error: f64,
    /// The running perplexity after each window (4 decimals), so a run of
    /// fewer windows compares against the same file.
    chunk_ppl: ?[]const f64 = null,
    /// A wider bound for a model whose reference disagrees with itself by
    /// more than the default (the mixture-of-experts file's routing ties).
    tolerance: ?f64 = null,

    /// Its perplexity after the first `chunks` windows: the final value for
    /// all of them, else the running one, whose error it does not state.
    pub fn after(self: Reference, chunks: usize) error{ReferenceMismatch}!struct { ppl: f64, ppl_error: ?f64 } {
        if (chunks == self.chunks) return .{ .ppl = self.ppl, .ppl_error = self.ppl_error };
        const running = self.chunk_ppl orelse return error.ReferenceMismatch;
        if (chunks == 0 or chunks > self.chunks or running.len != self.chunks) return error.ReferenceMismatch;
        return .{ .ppl = running[chunks - 1], .ppl_error = null };
    }
};

/// What `--write-reference` writes: `Reference`'s fields and the provenance
/// a pinned fixture carries. `cross_check` and `note` are added by hand.
pub const Written = struct {
    schema_version: u32 = 1,
    tool: []const u8 = "nuclis eval",
    executor: []const u8,
    kv: []const u8,
    revision: []const u8,
    model_file: []const u8,
    model_bytes: u64,
    model_sha256: []const u8,
    text_file: []const u8,
    text_sha256: []const u8,
    ctx: usize,
    chunks: usize,
    flags: []const []const u8,
    ppl: f64,
    ppl_error: f64,
    chunk_ppl: []const f64,
    date: []const u8,
};

/// `x` rounded to `places` decimals, as the pinned files print them.
fn rounded(x: f64, comptime places: comptime_int) f64 {
    const scale = std.math.pow(f64, 10, places);
    return @round(x * scale) / scale;
}

const identity_head_bytes: u64 = 1024 * 1024;
const ModelIdentity = struct { bytes: u64, sha256: []const u8 };

fn singleFileIdentity(arena: std.mem.Allocator, io: std.Io, path: []const u8) !ModelIdentity {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    if (model.readSidecar(arena, io, .cwd(), try model.sidecarPath(arena, path)) catch null) |sidecar| {
        if (sidecar.size == size) return .{ .bytes = size, .sha256 = sidecar.sha256 };
    }
    var hasher: std.crypto.hash.sha2.Sha256 = .init(.{});
    var buffer: [1024 * 1024]u8 = undefined;
    var reader = file.reader(io, &buffer);
    while (true) {
        const chunk = reader.interface.peekGreedy(1) catch |err| switch (err) {
            error.EndOfStream => break,
            else => return err,
        };
        hasher.update(chunk);
        reader.interface.toss(chunk.len);
    }
    const digest = hasher.finalResult();
    return .{ .bytes = size, .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(digest, .lower)) };
}

/// The model's size and SHA-256: for a single file, its sidecar's when the
/// sidecar records this size (a pull verified it), else hashed here; for a
/// GGUF shard set, the summed size and a combined SHA-256 over every shard's
/// size, digest, and first MiB header so any change in shard 2 changes it.
fn modelIdentity(arena: std.mem.Allocator, io: std.Io, path: []const u8) !ModelIdentity {
    const sn = inference.gguf.parseShardName(path) orelse return singleFileIdentity(arena, io, path);
    if (sn.index != 1 or sn.total <= 1) return singleFileIdentity(arena, io, path);
    const limits: inference.gguf.Limits = .{};
    if (sn.total > limits.shard_count) return error.LimitExceeded;

    var combined: std.crypto.hash.sha2.Sha256 = .init(.{});
    var total_bytes: u64 = 0;
    var head: [4096]u8 = undefined;
    for (1..@as(usize, sn.total) + 1) |k| {
        const shard_path = if (k == 1) path else try inference.gguf.shardPath(arena, sn, @intCast(k)); // checked: `k <= sn.total <= limits.shard_count`
        const part = singleFileIdentity(arena, io, shard_path) catch |err| switch (err) {
            error.FileNotFound => return error.ShardMissing,
            else => return err,
        };
        total_bytes = try std.math.add(u64, total_bytes, part.bytes);
        var size_le: [8]u8 = undefined;
        std.mem.writeInt(u64, &size_le, part.bytes, .little);
        combined.update(&size_le);
        combined.update(part.sha256);
        const file = try std.Io.Dir.cwd().openFile(io, shard_path, .{});
        defer file.close(io);
        var offset: u64 = 0;
        while (offset < @min(part.bytes, identity_head_bytes)) {
            const got = try file.readPositionalAll(io, &head, offset);
            if (got == 0) break;
            combined.update(head[0..got]);
            offset += got;
        }
    }
    const digest = combined.finalResult();
    return .{ .bytes = total_bytes, .sha256 = try arena.dupe(u8, &std.fmt.bytesToHex(digest, .lower)) };
}

fn writeReference(arena: std.mem.Allocator, io: std.Io, target: []const u8, report: Report, text_path: []const u8) !void {
    const identity = try modelIdentity(arena, io, report.model_path);
    const chunk_ppl = try arena.alloc(f64, report.chunk_ppl.len);
    for (chunk_ppl, report.chunk_ppl) |*r, p| r.* = rounded(p, 4);
    var stamp: [20]u8 = undefined;
    const written: Written = .{
        .executor = report.backend,
        .kv = report.kv_precision,
        .revision = if (build_options.dirty) try std.mem.concat(arena, u8, &.{ build_options.revision, "-dirty" }) else build_options.revision,
        .model_file = std.fs.path.basename(report.model_path),
        .model_bytes = identity.bytes,
        .model_sha256 = identity.sha256,
        .text_file = std.fs.path.basename(text_path),
        .text_sha256 = report.text_sha256,
        .ctx = report.ctx,
        .chunks = report.chunks,
        .flags = &.{ "--backend", report.backend, "--kv", report.kv_precision, "--ctx-size", try std.fmt.allocPrint(arena, "{d}", .{report.ctx}), "--chunks", try std.fmt.allocPrint(arena, "{d}", .{report.chunks}) },
        .ppl = rounded(report.ppl, 4),
        .ppl_error = rounded(report.ppl_error, 5),
        .chunk_ppl = chunk_ppl,
        .date = model.rfc3339(&stamp, std.Io.Timestamp.now(io, .real).toSeconds())[0..10],
    };
    var text: std.Io.Writer.Allocating = .init(arena);
    try std.json.Stringify.value(written, .{ .whitespace = .indent_1 }, &text.writer);
    try text.writer.writeByte('\n');
    const file = try std.Io.Dir.cwd().createFile(io, target, .{ .exclusive = true });
    defer file.close(io);
    try file.writeStreamingAll(io, text.written());
}

pub const Comparison = struct {
    tool: []const u8,
    revision: []const u8,
    /// The windows compared: the reference's, or its first `chunks`.
    chunks: usize,
    ppl: f64,
    ppl_error: ?f64,
    /// (ours − reference) / reference.
    relative_difference: f64,
    tolerance: f64,
    passed: bool,
};

pub const Report = struct {
    schema_version: u32 = 1,
    model: []const u8,
    model_path: []const u8,
    backend: []const u8,
    kv_precision: []const u8,
    text_bytes: usize,
    text_sha256: []const u8,
    text_tokens: usize,
    ctx: usize,
    chunks: usize,
    /// The id written over each window's first token; absent when none.
    bos: ?u32,
    scored_tokens: usize,
    nll: f64,
    ppl: f64,
    /// The perplexity's standard error, from the NLL's sample variance.
    ppl_error: f64,
    /// The running perplexity after each window, as the reference prints it.
    chunk_ppl: []const f64,
    eval_milliseconds: f64,
    /// Tokens fed (scored or not) per second of evaluation.
    tokens_per_second: f64,
    reference: ?Comparison = null,

    /// The result; the setup (model, text, windows) is printed before the
    /// run, so a long evaluation says what it is doing.
    pub fn render(self: Report, arena: std.mem.Allocator, out: *std.Io.Writer, json: bool, ui: kit.Ui) !void {
        if (json) {
            try std.json.Stringify.value(self, .{ .whitespace = .indent_2, .emit_null_optional_fields = false }, out);
            return out.writeByte('\n');
        }
        try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
            .{ .key = "Perplexity", .value = try std.fmt.allocPrint(arena, "{d:.4} ± {d:.5}", .{ self.ppl, self.ppl_error }), .role = .emphasis },
            .{ .key = "NLL", .value = try std.fmt.allocPrint(arena, "{d:.6} per token", .{self.nll}) },
            .{ .key = "Scored", .value = try std.fmt.allocPrint(arena, "{f} in {f} · {d:.1} tok/s fed", .{ kit.values.count(self.scored_tokens, "token"), kit.values.duration(self.eval_milliseconds / 1000), self.tokens_per_second }) },
        } }});
        if (self.reference) |r| {
            try out.writeByte('\n');
            const spread = if (r.ppl_error) |e| try std.fmt.allocPrint(arena, " ± {d:.5}", .{e}) else try std.fmt.allocPrint(arena, " after {d} windows", .{r.chunks});
            const detail = try std.fmt.allocPrint(arena, "{d:.4}{s} ({s} {s}), {d:.3} % apart, bound {d:.1} %", .{ r.ppl, spread, r.tool, r.revision[0..@min(r.revision.len, 9)], r.relative_difference * 100, r.tolerance * 100 });
            if (r.passed)
                try kit.blocks.result(out, ui, .ok, "matches the reference", detail)
            else
                try kit.blocks.result(out, ui, .failed, "differs from the reference", detail);
        }
    }
};

/// −log softmax(`logits`)[`target`], accumulated in F64: the maximum is
/// subtracted in F32 and the exponentials summed in F64, as the reference does.
pub fn rowNll(logits: []const f32, target: u32) f64 {
    var max = logits[0];
    for (logits[1..]) |v| max = @max(max, v);
    var sum: f64 = 0;
    for (logits) |v| sum += @exp(v - max);
    return -(@as(f64, logits[target] - max) - @log(sum));
}

/// The running NLL sums and the perplexity with its standard error.
pub const Accumulator = struct {
    nll: f64 = 0,
    nll2: f64 = 0,
    count: usize = 0,

    pub fn add(self: *Accumulator, v: f64) void {
        self.nll += v;
        self.nll2 += v * v;
        self.count += 1;
    }
    pub fn mean(self: Accumulator) f64 {
        return self.nll / @as(f64, @floatFromInt(self.count));
    }
    pub fn ppl(self: Accumulator) f64 {
        return @exp(self.mean());
    }
    /// The perplexity's standard error: the NLL's sample standard error
    /// scaled by the perplexity (first-order), 0 below two samples.
    pub fn pplError(self: Accumulator) f64 {
        if (self.count < 2) return 0;
        const n: f64 = @floatFromInt(self.count);
        const m = self.mean();
        const variance = self.nll2 / n - m * m;
        if (variance <= 0) return 0;
        return @sqrt(variance / (n - 1)) * self.ppl();
    }
};

/// Row `first` of a window is the first whose next token is scored.
pub fn firstScored(ctx: usize) usize {
    return ctx / 2;
}

/// The windows a text of `tokens` yields at `ctx`, capped by `chunks`; an
/// error when not one whole window fits or more are asked for than exist.
pub fn windowCount(tokens: usize, ctx: usize, chunks: ?usize) !usize {
    const whole = tokens / ctx;
    if (whole == 0) return error.TextTooShort;
    const wanted = chunks orelse return whole;
    if (wanted == 0 or wanted > whole) return error.TextTooShort;
    return wanted;
}

/// Copies window `index` of `tokens` into `out` (`ctx` ids) and writes `bos`
/// over its first token, which is context only and never scored.
pub fn window(tokens: []const u32, index: usize, out: []u32, bos: ?u32) void {
    @memcpy(out, tokens[index * out.len ..][0..out.len]);
    if (bos) |id| out[0] = id;
}

/// Cancellation only: Ctrl-C and Io cancellation at every layer boundary. A
/// run's length is bounded by its window count, not a clock.
const Watch = struct {
    io: std.Io,
    fn check(context: *anyopaque) !void {
        const self: *Watch = @ptrCast(@alignCast(context));
        try self.io.checkCancel();
        try interrupt.check();
    }
    fn observer(self: *Watch) inference.engine.Observer {
        return .{ .context = self, .check = check };
    }
};

pub fn run(alloc: std.mem.Allocator, io: std.Io, model_path: []const u8, settings: config.Resolved, options: Options, json: bool, out: *std.Io.Writer, ui: kit.Ui, step: *kit.Step, diag: *config.Diagnostic) !void {
    const path = options.file orelse return error.MissingTextFile;
    var parsed_reference: ?std.json.Parsed(Reference) = null;
    defer if (parsed_reference) |*p| p.deinit();
    if (options.reference) |reference_path| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, reference_path, alloc, .limited(64 * 1024)) catch |err| {
            diag.set("could not read the reference {s}", .{reference_path});
            return err;
        };
        defer alloc.free(bytes);
        parsed_reference = std.json.parseFromSlice(Reference, alloc, bytes, .{ .ignore_unknown_fields = true, .allocate = .alloc_always }) catch |err| {
            diag.set("{s} is not a perplexity reference (docs/guide/eval.md § The reference file)", .{reference_path});
            return err;
        };
    }
    const reference: ?Reference = if (parsed_reference) |p| p.value else null;
    // Refused before the run, which can take hours, rather than after it.
    if (options.write_reference) |target| if (std.Io.Dir.cwd().statFile(io, target, .{})) |_| {
        diag.set("{s} exists; a reference is never overwritten", .{target});
        return error.PathAlreadyExists;
    } else |_| {};
    const ctx = options.ctx orelse if (reference) |r| r.ctx else default_ctx;
    if (ctx < 2 or ctx > config.max_context) return error.InvalidGenerationBudget;
    if (reference) |r| {
        errdefer diag.set("the reference ran {d} windows of {d} tokens; drop --ctx-size, and give --chunks at most its count", .{ r.chunks, r.ctx });
        if (r.ctx != ctx) return error.ReferenceMismatch;
        _ = try r.after(options.chunks orelse r.chunks);
    }
    const text = std.Io.Dir.cwd().readFileAlloc(io, path, alloc, .limited(max_text_bytes)) catch |err| {
        if (err == error.StreamTooLong) diag.set("{s} is larger than {d} bytes", .{ path, max_text_bytes });
        return err;
    };
    defer alloc.free(text);
    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
    const text_sha256 = std.fmt.bytesToHex(digest, .lower);
    if (reference) |r| if (!std.mem.eql(u8, r.text_sha256, &text_sha256)) {
        diag.set("{s} (sha256 {s}) is not the text the reference ran (sha256 {s})", .{ path, text_sha256[0..16], r.text_sha256[0..@min(r.text_sha256.len, 16)] });
        return error.ReferenceMismatch;
    };

    var eng = try engine.Engine.openWithOptions(alloc, io, model_path, settings.backend, ctx, settings.kv_precision, settings.forced_profile, .none, .{ .loras = options.loras, .kv_paging = settings.kv_paging, .kv_cache_dir = options.kv_cache_dir });
    defer eng.deinit();
    interrupt.install();
    // The reference tokenizes without parsing special markers. The merge
    // work is linear in the text, so its bound scales with it (the text is
    // itself bounded).
    const encoded = try eng.encoder.encode(alloc, text, false, .{ .input_bytes = text.len, .output_tokens = text.len + 1, .bpe_work = @max(64 * 1024 * 1024, 64 * text.len) });
    defer alloc.free(encoded);
    const bos = eng.textBos();
    // The text starts with BOS as a whole, and each window again over its
    // first token: window `i` is ids `[i·ctx, (i+1)·ctx)` of this array.
    const tokens = try alloc.alloc(u32, encoded.len + @intFromBool(bos != null));
    defer alloc.free(tokens);
    if (bos) |id| tokens[0] = id;
    @memcpy(tokens[tokens.len - encoded.len ..], encoded);
    const chunks = windowCount(tokens.len, ctx, options.chunks orelse if (reference) |r| r.chunks else null) catch |err| {
        diag.set("{s} is {d} tokens: {d} windows of {d} need {d}", .{ path, tokens.len, options.chunks orelse 1, ctx, (options.chunks orelse 1) * ctx });
        return err;
    };
    const vocabulary = eng.vocab.tokens.len;
    const first = firstScored(ctx);
    // The unscored half is a plain prefill; the scored half is read back in
    // pieces of one prefill chunk, bounding the host rows (~250 MB at 248K).
    const piece = @min(ctx - first, inference.engine.prefill_chunk);
    const rows = try alloc.alloc(f32, piece * vocabulary);
    defer alloc.free(rows);
    const ids = try alloc.alloc(u32, ctx);
    defer alloc.free(ids);
    const chunk_ppl = try alloc.alloc(f64, chunks);
    defer alloc.free(chunk_ppl);

    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    if (!json) {
        try kit.blocks.header(out, ui, try kit.text.clean(arena, eng.name), try std.fmt.allocPrint(arena, "{s} · KV {s}", .{ @tagName(settings.backend), @tagName(eng.kv_precision) }));
        try kit.blocks.detail(out, ui, &.{.{ .fields = &.{
            .{ .key = "Model", .value = try kit.text.clean(arena, model_path), .role = .id },
            .{ .key = "Text", .value = try std.fmt.allocPrint(arena, "{s} · {f} · {f} · sha256 {s}", .{ try kit.text.clean(arena, path), kit.values.size(text.len), kit.values.count(tokens.len, "token"), text_sha256[0..16] }) },
            .{ .key = "Windows", .value = try std.fmt.allocPrint(arena, "{d} × {d} tokens, the last {d} of each scored · BOS {s}", .{ chunks, ctx, ctx - first - 1, if (bos != null) "written over the first" else "none" }) },
        } }});
        try out.writeByte('\n');
        try out.flush();
    }
    var watch: Watch = .{ .io = io };
    const observer = watch.observer();
    var sums: Accumulator = .{};
    const started = std.Io.Clock.awake.now(io);
    for (0..chunks) |c| {
        // A cancelled run ends the running line, so the error starts its own.
        var label_buffer: [64]u8 = undefined;
        const label = std.fmt.bufPrint(&label_buffer, "window {d} of {d}", .{ c + 1, chunks }) catch "window";
        errdefer step.done(.failed, label, "stopped");
        if (step.live()) step.update("window {d} of {d}{s}", .{ c + 1, chunks, if (c > 0) try std.fmt.allocPrint(arena, "  running perplexity {d:.4}", .{chunk_ppl[c - 1]}) else "" });
        window(tokens, c, ids, bos);
        eng.model.reset();
        if (first > 0) try eng.model.prefill(ids[0..first], null, null, null, null, null, observer);
        var at = first;
        while (at < ctx) {
            const count = @min(piece, ctx - at);
            try eng.model.prefillRows(ids[at..][0..count], vocabulary, rows[0 .. count * vocabulary], observer);
            // Row `at + j` predicts token `at + j + 1`; the window's last row
            // has no next token.
            for (0..count) |j| {
                if (at + j + 1 >= ctx) break;
                sums.add(rowNll(rows[j * vocabulary ..][0..vocabulary], ids[at + j + 1]));
            }
            at += count;
        }
        chunk_ppl[c] = sums.ppl();
        if (!step.live()) step.update("window {d} of {d}  running perplexity {d:.4}", .{ c + 1, chunks, chunk_ppl[c] });
    }
    const elapsed = started.durationTo(std.Io.Clock.awake.now(io));
    const seconds = @as(f64, @floatFromInt(elapsed.toNanoseconds())) / 1e9;
    var report: Report = .{
        .model = eng.name,
        .model_path = model_path,
        .backend = @tagName(settings.backend),
        .kv_precision = @tagName(eng.kv_precision),
        .text_bytes = text.len,
        .text_sha256 = &text_sha256,
        .text_tokens = tokens.len,
        .ctx = ctx,
        .chunks = chunks,
        .bos = bos,
        .scored_tokens = sums.count,
        .nll = sums.mean(),
        .ppl = sums.ppl(),
        .ppl_error = sums.pplError(),
        .chunk_ppl = chunk_ppl,
        .eval_milliseconds = seconds * 1000,
        .tokens_per_second = @as(f64, @floatFromInt(chunks * ctx)) / seconds,
    };
    if (reference) |r| {
        const expected = try r.after(chunks);
        const difference = (report.ppl - expected.ppl) / expected.ppl;
        const bound = r.tolerance orelse tolerance;
        report.reference = .{ .tool = r.tool, .revision = r.revision, .chunks = chunks, .ppl = expected.ppl, .ppl_error = expected.ppl_error, .relative_difference = difference, .tolerance = bound, .passed = @abs(difference) <= bound };
    }
    step.clear();
    try report.render(arena, out, json, ui);
    if (options.write_reference) |target| {
        writeReference(arena, io, target, report, path) catch |err| {
            diag.set("could not write the reference {s}: {s}", .{ target, @errorName(err) });
            return err;
        };
        if (!json) {
            try out.writeByte('\n');
            try kit.blocks.result(out, ui, .ok, "wrote the reference", try kit.text.clean(arena, target));
        }
    }
    if (report.reference) |r| if (!r.passed) {
        diag.set("perplexity {d:.4} is {d:.3} % from the reference's {d:.4} (bound {d:.1} %)", .{ report.ppl, r.relative_difference * 100, r.ppl, r.tolerance * 100 });
        return error.ReferenceMismatch;
    };
}

test "a row's NLL is the negative log-softmax of its target" {
    // Uniform over four: −log(1/4).
    try std.testing.expectApproxEqAbs(@log(4.0), rowNll(&.{ 1, 1, 1, 1 }, 2), 1e-12);
    // Shift invariance: adding a constant to every logit changes nothing.
    const a = rowNll(&.{ 0.5, -2, 3, 1 }, 2);
    const b = rowNll(&.{ 100.5, 98, 103, 101 }, 2);
    try std.testing.expectApproxEqAbs(a, b, 1e-6);
    // Against a direct evaluation.
    const direct = -(3.0 - @log(@exp(0.5) + @exp(-2.0) + @exp(3.0) + @exp(1.0)));
    try std.testing.expectApproxEqAbs(direct, a, 1e-6);
    // A large logit gap does not overflow.
    try std.testing.expect(std.math.isFinite(rowNll(&.{ 1e4, 0, -1e4 }, 2)));
}

test "the accumulator's perplexity and error follow the reference's formulas" {
    var sums: Accumulator = .{};
    for ([_]f64{ 1, 2, 3, 4 }) |v| sums.add(v);
    try std.testing.expectEqual(@as(usize, 4), sums.count);
    try std.testing.expectApproxEqAbs(@exp(2.5), sums.ppl(), 1e-12);
    // Population variance 1.25 over n − 1 = 3, times the perplexity.
    try std.testing.expectApproxEqAbs(@sqrt(1.25 / 3.0) * @exp(2.5), sums.pplError(), 1e-9);
    var one: Accumulator = .{};
    one.add(0.7);
    try std.testing.expectEqual(@as(f64, 0), one.pplError());
}

test "windows cut whole ctx-token spans with BOS over the first token" {
    try std.testing.expectEqual(@as(usize, 3), try windowCount(1600, 512, null));
    try std.testing.expectEqual(@as(usize, 2), try windowCount(1600, 512, 2));
    try std.testing.expectError(error.TextTooShort, windowCount(511, 512, null));
    try std.testing.expectError(error.TextTooShort, windowCount(1600, 512, 4));
    try std.testing.expectError(error.TextTooShort, windowCount(1600, 512, 0));
    try std.testing.expectEqual(@as(usize, 256), firstScored(512));
    const tokens = [_]u32{ 10, 11, 12, 13, 14, 15, 16 };
    var out: [3]u32 = undefined;
    window(&tokens, 1, &out, 2);
    try std.testing.expectEqualSlices(u32, &.{ 2, 14, 15 }, &out);
    window(&tokens, 0, &out, null);
    try std.testing.expectEqualSlices(u32, &.{ 10, 11, 12 }, &out);
}

test "a reference compares after all its windows or a prefix of them" {
    const running = [_]f64{ 4.3472, 6.1657, 5.9379 };
    const r: Reference = .{ .tool = "t", .revision = "r", .text_sha256 = "s", .ctx = 512, .chunks = 3, .ppl = 5.93791, .ppl_error = 0.4, .chunk_ppl = &running };
    const all = try r.after(3);
    try std.testing.expectEqual(@as(f64, 5.93791), all.ppl);
    try std.testing.expectEqual(@as(?f64, 0.4), all.ppl_error);
    const two = try r.after(2);
    try std.testing.expectEqual(@as(f64, 6.1657), two.ppl);
    try std.testing.expectEqual(@as(?f64, null), two.ppl_error);
    try std.testing.expectError(error.ReferenceMismatch, r.after(4));
    try std.testing.expectError(error.ReferenceMismatch, r.after(0));
    // Without the running values only the whole run compares.
    var bare = r;
    bare.chunk_ppl = null;
    try std.testing.expectError(error.ReferenceMismatch, bare.after(2));
    _ = try bare.after(3);
}

test "what --write-reference writes, --reference reads back" {
    const alloc = std.testing.allocator;
    const running = [_]f64{ 4.2978, 6.1007 };
    const written: Written = .{ .executor = "metal", .kv = "f16", .revision = "abc1234", .model_file = "m.gguf", .model_bytes = 7, .model_sha256 = "d", .text_file = "wiki.test.raw", .text_sha256 = "173c", .ctx = 512, .chunks = 2, .flags = &.{ "--ctx-size", "512" }, .ppl = rounded(6.10071234, 4), .ppl_error = rounded(0.359544, 5), .chunk_ppl = &running, .date = "2026-11-12" };
    var text: std.Io.Writer.Allocating = .init(alloc);
    defer text.deinit();
    try std.json.Stringify.value(written, .{ .whitespace = .indent_1 }, &text.writer);
    const parsed = try std.json.parseFromSlice(Reference, alloc, text.written(), .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    try std.testing.expectEqualStrings("nuclis eval", parsed.value.tool);
    try std.testing.expectEqual(@as(usize, 512), parsed.value.ctx);
    try std.testing.expectEqual(@as(f64, 6.1007), parsed.value.ppl);
    try std.testing.expectEqual(@as(f64, 0.35954), parsed.value.ppl_error);
    try std.testing.expectEqual(@as(f64, 6.1007), (try parsed.value.after(2)).ppl);
}
