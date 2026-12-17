//! Cohere Transcribe's two timestamp heads on the CPU reference, and the word
//! times they give a chunk's text. The CTC head reads encoder block 8's rows
//! (80 ms), the boundary head block 18's rows and the mel frames (10 ms);
//! cohere_align.zig turns their scores into times.
//!
//! `Timing` is what a transcriber holds: it keeps the two blocks' rows and
//! the features of the chunk being encoded, so the words can be timed once
//! the text is decoded. docs/models/cohere-transcribe.md § Word times.
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const weights = @import("../core/runtime/weights.zig");
const cpu = @import("../backends/cpu/root.zig");
const mel = @import("../media/mel.zig");
const cohere = @import("cohere.zig");
const alignment = @import("cohere_align.zig");
const encoder_mod = @import("cohere_encoder.zig");

const Tensor = gguf.Tensor;
const dense = cpu.dense;
const hidden = cohere.boundary_width;
const taps = cohere.boundary_kernel;
const classes = cohere.ctc_classes;

pub const Error = encoder_mod.Error || alignment.LabelError || alignment.ScoreError;

/// What the heads read of one chunk: `rowsFor(frames)` rows of the encoder's
/// width after blocks 8 and 18, before the final norm, and the chunk's
/// `frames × mel.filters` normalized features.
pub const Inputs = struct {
    block8: []const f32,
    block18: []const f32,
    features: []const f32,
    frames: usize,

    fn rows(self: Inputs) Error!usize {
        const n = encoder_mod.rowsFor(self.frames);
        if (self.frames == 0 or self.features.len != self.frames * mel.filters or
            self.block8.len != n * cohere.encoder_width or self.block18.len != n * cohere.encoder_width) return error.InvalidShape;
        return n;
    }
};

/// What Metal keeps of one chunk (cohere_heads_metal.zig): the device's own
/// memory, valid until its stream is timed again.
pub const Scored = struct {
    /// Block 8's rows, which the CTC head has yet to read.
    block8: []const f32,
    /// The boundary head's logits, two a frame.
    boundary: []const f32,
};

/// A chunk the heads can time.
pub const Chunk = union(enum) { rows: Inputs, scored: Scored };

/// An F32 tensor's values, borrowed from the mapping.
pub fn floats(view: weights.View, tensor: *const Tensor) error{ InvalidShape, TensorMisaligned }![]const f32 {
    const bytes = view.bytes(tensor) catch return error.InvalidShape;
    if (tensor.encoding_id != 0 or bytes.len % 4 != 0) return error.InvalidShape;
    if (@intFromPtr(bytes.ptr) % 16 != 0) return error.TensorMisaligned;
    return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
}

/// Borrows `view` and `binding`.
pub const Heads = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    view: weights.View,
    binding: *const cohere.Binding,

    /// The CTC head's logits for `block8`'s rows, `rows × ctc_classes`.
    pub fn ctcLogits(self: *const Heads, block8: []const f32, out: []f32) Error!void {
        const n = block8.len / cohere.encoder_width;
        try dense.matmul(self.io, .{ .rows = n, .inner = cohere.encoder_width, .outputs = classes, .x = block8, .w = try floats(self.view, self.binding.ctc), .bias = try floats(self.view, self.binding.ctc_bias) }, out);
    }

    /// The scores `alignment.viterbi` reads, `rows × (labels + 1)`: the CTC
    /// head's logits of `labels` and, last, of the blank, less the largest of
    /// them in the row. The row's log Σ exp over all classes is left out: it
    /// adds the same to every path. Caller owns the slice.
    pub fn labelScores(self: *const Heads, gpa: std.mem.Allocator, block8: []const f32, labels: []const u32) Error![]f32 {
        const width = cohere.encoder_width;
        const n = block8.len / width;
        const columns = labels.len + 1;
        const all = try floats(self.view, self.binding.ctc);
        const all_bias = try floats(self.view, self.binding.ctc_bias);
        const w = try self.gpa.alloc(f32, columns * width);
        defer self.gpa.free(w);
        const bias = try self.gpa.alloc(f32, columns);
        defer self.gpa.free(bias);
        for (bias, 0..) |*b, c| {
            const label = if (c == labels.len) cohere.ctc_blank else labels[c];
            if (label >= classes) return error.InvalidShape;
            @memcpy(w[c * width ..][0..width], all[label * width ..][0..width]);
            b.* = all_bias[label];
        }
        const out = try gpa.alloc(f32, n * columns);
        errdefer gpa.free(out);
        try dense.matmul(self.io, .{ .rows = n, .inner = width, .outputs = columns, .x = block8, .w = w, .bias = bias }, out);
        for (0..n) |r| {
            const row = out[r * columns ..][0..columns];
            var top = row[0];
            for (row) |v| {
                // `@max` drops a NaN.
                if (!std.math.isFinite(v)) return error.NonFiniteScores;
                top = @max(top, v);
            }
            for (row) |*v| v.* -= top;
        }
        return out;
    }

    /// The boundary head's word-start and word-end logits, two a frame.
    pub fn boundaryLogits(self: *const Heads, block18: []const f32, features: []const f32, frames: usize, out: []f32) Error!void {
        const b = &self.binding.boundary;
        const n = encoder_mod.rowsFor(frames);
        if (frames == 0 or block18.len != n * cohere.encoder_width or features.len != frames * mel.filters or out.len != frames * 2) return error.InvalidShape;
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        const projected = try arena.alloc(f32, n * hidden);
        try dense.matmul(self.io, .{ .rows = n, .inner = cohere.encoder_width, .outputs = hidden, .x = block18, .w = try floats(self.view, b.encoder_projection), .bias = try floats(self.view, b.encoder_projection_bias) }, projected);
        const gathered = try arena.alloc(f32, frames * taps * @max(hidden, mel.filters));
        const x = try arena.alloc(f32, frames * hidden);
        try self.convolve(features, mel.filters, frames, 1, b.mel_projection, b.mel_projection_bias, gathered, x);
        const subframes = try floats(self.view, b.subframes);
        for (0..frames) |t| {
            const row = projected[t / cohere.subsampling_factor * hidden ..][0..hidden];
            const sub = subframes[t % cohere.subsampling_factor * hidden ..][0..hidden];
            for (x[t * hidden ..][0..hidden], row, sub) |*v, p, s| v.* += p + s;
        }

        const y = try arena.alloc(f32, frames * hidden);
        const z = try arena.alloc(f32, frames * hidden);
        for (&b.blocks, cohere.boundary_dilations) |*block, dilation| {
            groupNorm(x, try floats(self.view, block.norm_weight), try floats(self.view, block.norm_bias), y);
            try self.convolve(y, hidden, frames, dilation, block.conv, block.conv_bias, gathered, z);
            try self.activate(z);
            try dense.matmul(self.io, .{ .rows = frames, .inner = hidden, .outputs = hidden, .x = z, .w = try floats(self.view, block.pointwise), .bias = try floats(self.view, block.pointwise_bias) }, y);
            for (x, y) |*a, d| a.* += d;
        }
        try dense.matmul(self.io, .{ .rows = frames, .inner = hidden, .outputs = 2, .x = x, .w = try floats(self.view, b.classifier), .bias = try floats(self.view, b.classifier_bias) }, out);
    }

    /// Times `words` (a `Labeler`'s) over `chunk`, and says where the times
    /// come from: null when no word has a label, and `chunk` is then not read.
    /// Words without labels, and every word when the rows cannot hold the
    /// labels, keep no time.
    pub fn time(self: *const Heads, chunk: Chunk, words: []alignment.Word) Error!?alignment.Source {
        var arena_state: std.heap.ArenaAllocator = .init(self.gpa);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        var labels: std.ArrayList(u32) = .empty;
        for (words) |w| try labels.appendSlice(arena, w.labels);
        if (labels.items.len == 0) return null;
        const n, const frames, const block8 = switch (chunk) {
            .rows => |in| .{ try in.rows(), in.frames, in.block8 },
            .scored => |s| .{ s.block8.len / cohere.encoder_width, s.boundary.len / 2, s.block8 },
        };
        const steps = alignment.stepsPerRow(n, labels.items) orelse return .none;
        const path = try alignment.viterbi(arena, try self.labelScores(arena, block8, labels.items), n, steps, labels.items);
        const anchors = try alignment.wordSpans(arena, words, path, @intCast(cohere.subsampling_factor / steps));

        const logits = switch (chunk) {
            .rows => |in| blk: {
                const out = try arena.alloc(f32, frames * 2);
                try self.boundaryLogits(in.block18, in.features, frames, out);
                break :blk out;
            },
            .scored => |s| s.boundary,
        };
        const scores = try arena.alloc([2]f64, frames + 1);
        for (scores[0..frames], 0..) |*s, t| s.* = .{ alignment.logSigmoid(logits[2 * t]), alignment.logSigmoid(logits[2 * t + 1]) };
        scores[frames] = scores[frames - 1];
        const placed = try alignment.place(arena, scores, anchors);
        var i: usize = 0;
        for (words) |*w| {
            if (w.labels.len == 0) continue;
            w.time = if (placed) |p| p[i] else anchors[i].within(@intCast(frames));
            i += 1;
        }
        return if (placed == null) .ctc else .boundary;
    }

    /// A centred `taps`-tap convolution over the frames, zeros past either
    /// end: the taps of each frame gathered as one row and multiplied by the
    /// `[outputs][inputs][taps]` weight. `gathered` is scratch.
    fn convolve(self: *const Heads, x: []const f32, inputs: usize, frames: usize, dilation: usize, weight: *const Tensor, bias: *const Tensor, gathered: []f32, out: []f32) Error!void {
        const rows = gathered[0 .. frames * inputs * taps];
        gather(x, inputs, frames, dilation, rows);
        try dense.matmul(self.io, .{ .rows = frames, .inner = inputs * taps, .outputs = hidden, .x = rows, .w = try floats(self.view, weight), .bias = try floats(self.view, bias) }, out);
    }

    /// The exact GELU in place, split across tasks.
    fn activate(self: *const Heads, x: []f32) Error!void {
        const part = 32 * hidden;
        var group: std.Io.Group = .init;
        var at: usize = 0;
        while (at < x.len) : (at += part) group.async(self.io, geluAll, .{x[at..@min(x.len, at + part)]});
        try group.await(self.io);
    }

    fn geluAll(x: []f32) void {
        for (x) |*v| v.* = cpu.geluErf(v.*);
    }
};

/// Row `t` of `out` is, input by input, the values of frames
/// `t + (j − taps/2) · dilation`.
pub fn gather(x: []const f32, inputs: usize, frames: usize, dilation: usize, out: []f32) void {
    for (0..frames) |t| {
        const row = out[t * inputs * taps ..][0 .. inputs * taps];
        for (0..taps) |j| {
            const y = (t + j * dilation) -% (taps / 2) * dilation;
            if (y < frames) {
                for (x[y * inputs ..][0..inputs], 0..) |v, c| row[c * taps + j] = v;
            } else for (0..inputs) |c| {
                row[c * taps + j] = 0;
            }
        }
    }
}

/// One-group GroupNorm: every value of every frame under one mean and
/// (biased) variance, then each channel's weight and bias.
pub fn groupNorm(x: []const f32, weight: []const f32, bias: []const f32, out: []f32) void {
    var sum: f64 = 0;
    for (x) |v| sum += v;
    const count: f64 = @floatFromInt(x.len);
    const mean = sum / count;
    var squares: f64 = 0;
    for (x) |v| squares += (v - mean) * (v - mean);
    const scale = 1 / @sqrt(squares / count + cohere.batch_norm_eps);
    for (0..x.len / weight.len) |t| for (out[t * weight.len ..][0..weight.len], x[t * weight.len ..][0..weight.len], weight, bias) |*o, v, w, b| {
        o.* = @floatCast((v - mean) * scale * w + b);
    };
}

/// One transcriber's word timing: the heads, the labels, and the chunk now
/// being transcribed. Borrows the model's document, mapping and binding.
pub const Timing = struct {
    heads: Heads,
    labeler: alignment.Labeler,
    features: std.ArrayList(f32) = .empty,
    block8: std.ArrayList(f32) = .empty,
    block18: std.ArrayList(f32) = .empty,
    frames: usize = 0,
    /// The chunk's scores when it ran on Metal, borrowed from the plan;
    /// the rows above are then not its own.
    scored: ?Scored = null,

    /// `directory`: the file's bytes `[0..doc.directory_bytes]`.
    pub fn init(gpa: std.mem.Allocator, io: std.Io, doc: *const gguf.Document, directory: []const u8, view: weights.View, binding: *const cohere.Binding) Error!Timing {
        return .{ .heads = .{ .gpa = gpa, .io = io, .view = view, .binding = binding }, .labeler = try .init(gpa, doc, directory) };
    }

    pub fn deinit(self: *Timing) void {
        const gpa = self.heads.gpa;
        self.features.deinit(gpa);
        self.block8.deinit(gpa);
        self.block18.deinit(gpa);
        self.labeler.deinit();
        self.* = undefined;
    }

    /// Starts a chunk: copies its features and returns the observer that
    /// copies blocks 8 and 18 as the encoder runs.
    pub fn watch(self: *Timing, features: []const f32, frames: usize) error{OutOfMemory}!encoder_mod.Observer {
        const gpa = self.heads.gpa;
        const len = encoder_mod.rowsFor(frames) * cohere.encoder_width;
        try self.block8.resize(gpa, len);
        try self.block18.resize(gpa, len);
        try self.features.resize(gpa, features.len);
        @memcpy(self.features.items, features);
        self.frames = frames;
        self.scored = null;
        return .{ .context = self, .record = record };
    }

    /// Takes a chunk's scores from Metal in place of `watch`.
    pub fn take(self: *Timing, scored: Scored) void {
        self.frames = scored.boundary.len / 2;
        self.scored = scored;
    }

    fn record(context: *anyopaque, stage: []const u8, rows: []const f32) void {
        const self: *Timing = @ptrCast(@alignCast(context));
        const kept = if (std.mem.eql(u8, stage, block8_stage)) self.block8.items else if (std.mem.eql(u8, stage, block18_stage)) self.block18.items else return;
        @memcpy(kept, rows);
    }

    const block8_stage = std.fmt.comptimePrint("block-{d}", .{cohere.ctc_layer});
    const block18_stage = std.fmt.comptimePrint("block-{d}", .{cohere.boundary_layer});

    /// The words of `text`, the transcript of the chunk last encoded, with
    /// their times. `spaced`: not Chinese or Japanese. Slices in `arena` or
    /// `text`.
    pub fn alignText(self: *Timing, arena: std.mem.Allocator, text: []const u8, spaced: bool) Error!alignment.Aligned {
        const words = try self.labeler.words(arena, text, spaced);
        const chunk: Chunk = if (self.scored) |s| .{ .scored = s } else .{ .rows = .{ .block8 = self.block8.items, .block18 = self.block18.items, .features = self.features.items, .frames = self.frames } };
        return .{ .words = words, .source = try self.heads.time(chunk, words) };
    }
};

test "gather: dilated taps around each frame, zeros past the ends" {
    // Two inputs over four frames: input 0 is t + 1, input 1 is 10 (t + 1).
    const x = [_]f32{ 1, 10, 2, 20, 3, 30, 4, 40 };
    var out: [4 * 2 * taps]f32 = undefined;
    gather(&x, 2, 4, 1, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 1, 2, 3, 0, 0, 10, 20, 30 }, out[0..10]);
    try std.testing.expectEqualSlices(f32, &.{ 2, 3, 4, 0, 0, 20, 30, 40, 0, 0 }, out[30..40]);
    gather(&x, 2, 4, 2, &out);
    try std.testing.expectEqualSlices(f32, &.{ 0, 0, 2, 4, 0, 0, 0, 20, 40, 0 }, out[10..20]);
}

test "groupNorm: one mean and biased variance over every channel and frame" {
    const x = [_]f32{ 1, 3, 5, 7 };
    var out: [4]f32 = undefined;
    groupNorm(&x, &.{ 1, 2 }, &.{ 0, 1 }, &out);
    const s = 1 / @sqrt(@as(f64, 5) + cohere.batch_norm_eps);
    for (out, [_]f64{ -3 * s, -1 * s * 2 + 1, 1 * s, 3 * s * 2 + 1 }) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-6);
}

test "a text's label scores are the whole head's columns, the row's largest at zero; no labels, no source" {
    const gpa = std.testing.allocator;
    const width = cohere.encoder_width;
    const matrix = classes * width * 4;
    // Zeros but for a few inputs of each class.
    const file = try std.heap.page_allocator.alignedAlloc(u8, .@"16", matrix + classes * 4);
    defer std.heap.page_allocator.free(file);
    @memset(file, 0);
    const values: []f32 = @ptrCast(file);
    for (0..classes) |c| {
        for (0..3) |i| values[c * width + (c * 7 + i * 101) % width] = @as(f32, @floatFromInt((c * 31 + i) % 23)) / 8 - 1;
        values[classes * width + c] = @as(f32, @floatFromInt(c % 13)) / 16;
    }
    var binding: cohere.Binding = undefined;
    binding.ctc = &.{ .name = "", .dimensions = &.{}, .encoding_id = 0, .offset = 0, .bytes = matrix, .elements = classes * width };
    binding.ctc_bias = &.{ .name = "", .dimensions = &.{}, .encoding_id = 0, .offset = matrix, .bytes = classes * 4, .elements = classes };
    const heads: Heads = .{ .gpa = gpa, .io = std.testing.io, .view = .{ .file = file, .data_offset = 0 }, .binding = &binding };
    const rows = 2;
    var block8: [rows * width]f32 = undefined;
    for (&block8, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 29)) / 7 - 2;
    const logits = try gpa.alloc(f32, rows * classes);
    defer gpa.free(logits);
    try heads.ctcLogits(&block8, logits);
    const labels = [_]u32{ 5, classes - 2, 5 };
    const got = try heads.labelScores(gpa, &block8, &labels);
    defer gpa.free(got);
    try std.testing.expectEqual(rows * 4, got.len);
    for (0..rows) |r| {
        const all = logits[r * classes ..][0..classes];
        const top = @max(all[5], all[classes - 2], all[cohere.ctc_blank]);
        for ([_]usize{ 5, classes - 2, 5, cohere.ctc_blank }, got[r * 4 ..][0..4]) |c, s| try std.testing.expectApproxEqAbs(all[c] - top, s, 2e-6);
    }
    try std.testing.expectError(error.InvalidShape, heads.labelScores(gpa, &block8, &.{classes}));
    block8[width + 5 * 7] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteScores, heads.labelScores(gpa, &block8, &labels));

    // A chunk too short to encode has no rows to read.
    var words = [_]alignment.Word{.{ .text = "…", .space = false, .labels = &.{}, .time = null }};
    try std.testing.expectEqual(null, try heads.time(.{ .scored = .{ .block8 = &.{}, .boundary = &.{} } }, &words));
}
