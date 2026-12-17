//! Cohere Transcribe on Metal: a chunk's mel frames through the encoder, the
//! projector and the decoder's cross-attention keys and values in one
//! command buffer (`encode`), then greedy decoding of up to `max_streams`
//! chunks in step, several tokens a command buffer (`generate`). Each stage
//! computes what cohere_encoder.zig and cohere_decoder.zig compute, in F32:
//! every product reads the mapped matrix in its own encoding through a tile
//! or matvec with F32 operands.
//!
//! A `Plan` owns its `Backend`, the folded BatchNorm weights, the caches and
//! the scratch, so one group of chunks runs at a time; the model's mapping
//! and binding must outlive it. docs/benchmarks/record/cohere-transcribe.md.
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const weights = @import("../core/runtime/weights.zig");
const metal = @import("../backends/metal/root.zig");
const cpu = @import("../backends/cpu/root.zig");
const spans = @import("../vision/attention_metal.zig");
const mel = @import("../media/mel.zig");
const cohere = @import("cohere.zig");
const encoder = @import("cohere_encoder.zig");
const transcribe = @import("cohere_transcribe.zig");
const heads_metal = @import("cohere_heads_metal.zig");

const Tensor = gguf.Tensor;
const Backend = metal.Backend;
const Buffer = metal.Buffer;
const width = cohere.encoder_width;
const heads = cohere.encoder_heads;
const head_dim = cohere.encoder_head_dim;
const ff = cohere.encoder_ff;
const channels = cohere.subsampling_channels;
const taps = cohere.conv_kernel;
const wide = cohere.decoder_width;
const eps = cohere.rms_norm_eps;
const prompt_length = transcribe.prompt_length;
const StepObserver = transcribe.StepObserver;

/// Decoder steps one command buffer may hold.
pub const max_steps = 16;
/// Chunks decoded together: what the multi-row matvecs serve.
pub const max_streams = Backend.cohere_streams_max;
/// Output rows of the first depthwise convolution computed at once, so the
/// stem's 64 × 256 floats a row never exist for the whole chunk.
const band_rows = 128;

pub const Error = error{
    InvalidShape,
    InvalidToken,
    NonFiniteResult,
    UnsupportedConfiguration,
    MetalNotEnabled,
    MetalInitializationFailed,
    MetalBufferFailed,
    MetalAlreadyRecording,
    MetalNotRecording,
    MetalExecutionFailed,
    MergeDeclined,
} || encoder.Error;

/// A matrix in the mapping and the F32-operand tile its encoding takes.
const Weight = struct { buffer: Buffer, matrix: cpu.Matrix, tile: metal.Kernel };
const FeedForward = struct { norm: Buffer, gate: Weight, gate_bias: Buffer, up: Weight, up_bias: Buffer, down: Weight, down_bias: Buffer };
const Block = struct {
    ff1: FeedForward,
    attn_norm: Buffer,
    q: Weight,
    k: Weight,
    v: Weight,
    out: Weight,
    out_bias: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    conv_norm: Buffer,
    pointwise1: Weight,
    pointwise1_bias: Buffer,
    /// `[taps][width]`, then `[width]`: `foldNorm`.
    depthwise: Buffer,
    depthwise_bias: Buffer,
    pointwise2: Weight,
    pointwise2_bias: Buffer,
    ff2: FeedForward,
};
const Layer = struct {
    self_norm: Buffer,
    self_q: Weight,
    self_k: Weight,
    self_v: Weight,
    self_out: Weight,
    /// The query norm's weight, then the key norm's.
    self_norms: Buffer,
    cross_norm: Buffer,
    cross_q: Weight,
    cross_k: Weight,
    cross_v: Weight,
    cross_out: Weight,
    cross_q_norm: Buffer,
    cross_k_norm: Buffer,
    ff_norm: Buffer,
    gate: Weight,
    up: Weight,
    down: Weight,
};
const Conv = struct { weight: Buffer, bias: Buffer };

/// One chunk `generate` decodes.
pub const Stream = struct {
    /// Takes the generated ids, `<|endoftext|>` excluded.
    tokens: *std.ArrayList(u32),
    observer: ?StepObserver = null,
    /// Set when it stopped at the limit instead of the end token.
    truncated: bool = false,
};

/// What each of `count` streams decodes with, stream s's part of a buffer
/// after stream s − 1's.
const Streams = struct {
    count: usize,
    /// `ids[s · ids_stride + p]`: the token fed at position p, the prompt's by
    /// the host, the rest by the step before.
    ids: Buffer,
    /// A command buffer's steps, each a row for every stream.
    logits: Buffer,
    x: Buffer,
    n: Buffer,
    /// `raw_stride` a stream: the query's product, then self-attention's key's.
    raw: Buffer,
    attended: Buffer,
    o: Buffer,
    hidden: Buffer,
    up: Buffer,
    self_k: [cohere.decoder_layers]Buffer,
    self_v: [cohere.decoder_layers]Buffer,
    cross_k: [cohere.decoder_layers]Buffer,
    cross_v: [cohere.decoder_layers]Buffer,
};
const ids_stride = cohere.max_tokens + 1;
const raw_stride = wide + kv_width;
const self_stride = cohere.max_tokens * kv_width;
const kv_width = cohere.decoder_kv_heads * cohere.decoder_head_dim;

/// Wall and GPU time of the parts since the caller last cleared it.
pub const Stats = struct {
    encoder_ns: u64 = 0,
    encoder_gpu: f64 = 0,
    /// Zero unless `Plan.split_cross`: then the cross-attention's keys and
    /// values run in a command buffer of their own.
    cross_ns: u64 = 0,
    cross_gpu: f64 = 0,
    decoder_ns: u64 = 0,
    decoder_gpu: f64 = 0,
    /// Decoder steps run, the prompt's and those discarded past the end
    /// token included, each once for all its streams, and the command
    /// buffers they took.
    steps: usize = 0,
    batches: usize = 0,
};

pub const Plan = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    backend: Backend,
    view: weights.View,
    max_rows: usize,
    /// A token that ends a stream as `<|endoftext|>` does; only a check sets one.
    also_end: ?u32 = null,
    /// Decoder steps per command buffer, at most `max_steps`.
    steps_per_batch: usize = 8,
    /// A measurement's: the encoder's Q8_0 products on the half tile.
    half_products: bool = false,
    /// A measurement's: see `Stats.cross_ns`.
    split_cross: bool = false,
    stats: Stats = .{},
    /// Whether `encode` also records what the word times read, into `times`,
    /// which `openHeads` built.
    timed: bool = false,
    times: ?heads_metal.Heads = null,

    conv0: Conv,
    depthwise: [2]Conv,
    pointwise: [2]Weight,
    pointwise_bias: [2]Buffer,
    linear: Weight,
    linear_bias: Buffer,
    blocks: [cohere.encoder_layers]Block,
    encoder_norm: Buffer,
    projector: Weight,
    embedding: Weight,
    layers: [cohere.decoder_layers]Layer,
    decoder_norm: Buffer,
    /// (cos, sin) per row and pair, the encoder's and the decoder's.
    encoder_turns: Buffer,
    decoder_turns: Buffer,
    attention: spans.Spans,

    // The encoder's scratch, `matmulPadded(max_rows)` rows each.
    features: Buffer,
    stem: Buffer,
    dw: Buffer,
    pw: Buffer,
    flat: Buffer,
    x: Buffer,
    n: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    y: Buffer,
    gate: Buffer,
    up: Buffer,
    scores: Buffer,
    /// The projector's rows, `rows × decoder_width`, after `encode`.
    projected: Buffer,
    /// Copies of each stage's rows for an observer: the subsampling's, each
    /// block's, the final norm's.
    stages: ?Buffer = null,

    /// Encoder rows of the chunk each stream holds; 0 for none.
    rows: [max_streams]usize = @splat(0),
    streams: Streams,
    /// A zero bias: `cohereGateUp` without one.
    no_bias: Buffer,

    /// Builds the plan on a new Metal backend for chunks of up to
    /// `max_rows` encoder rows.
    pub fn create(alloc: std.mem.Allocator, io: std.Io, view: weights.View, binding: *const cohere.Binding, max_rows: usize) Error!*Plan {
        if (max_rows == 0 or max_rows > std.math.maxInt(u16)) return error.InvalidShape;
        const self = try alloc.create(Plan);
        errdefer alloc.destroy(self);
        var diagnostic: [512]u8 = @splat(0);
        self.* = .{
            .alloc = alloc,
            .io = io,
            .backend = try Backend.init(alloc, &diagnostic),
            .view = view,
            .max_rows = max_rows,
            .conv0 = undefined,
            .depthwise = undefined,
            .pointwise = undefined,
            .pointwise_bias = undefined,
            .linear = undefined,
            .linear_bias = undefined,
            .blocks = undefined,
            .encoder_norm = undefined,
            .projector = undefined,
            .embedding = undefined,
            .layers = undefined,
            .decoder_norm = undefined,
            .encoder_turns = undefined,
            .decoder_turns = undefined,
            .attention = undefined,
            .features = undefined,
            .stem = undefined,
            .dw = undefined,
            .pw = undefined,
            .flat = undefined,
            .x = undefined,
            .n = undefined,
            .q = undefined,
            .k = undefined,
            .v = undefined,
            .y = undefined,
            .gate = undefined,
            .up = undefined,
            .scores = undefined,
            .projected = undefined,
            .streams = undefined,
            .no_bias = undefined,
        };
        errdefer self.backend.deinit();
        try self.bindWeights(binding);

        const rows = Backend.matmulPadded(max_rows);
        self.encoder_turns = try self.created(max_rows * head_dim);
        try Backend.ropeTable(self.encoder_turns, max_rows, head_dim, cohere.rope_theta, null);
        self.decoder_turns = try self.created(cohere.max_tokens * cohere.decoder_head_dim);
        try Backend.ropeTable(self.decoder_turns, cohere.max_tokens, cohere.decoder_head_dim, cohere.rope_theta, null);

        const bins = mel.filters;
        self.features = try self.created(max_rows * cohere.subsampling_factor * bins);
        self.stem = try self.created((2 * band_rows + 1) * (bins / 2) * channels);
        const second = Backend.matmulPadded(2 * max_rows * (bins / 4));
        self.dw = try self.created(second * channels);
        self.pw = try self.created(second * channels);
        self.flat = try self.created(rows * cohere.subsampled_width);
        for ([_]*Buffer{ &self.x, &self.n, &self.q, &self.k, &self.v, &self.y }) |out| out.* = try self.created(rows * width);
        self.gate = try self.created(rows * @max(ff, 2 * width));
        self.up = try self.created(rows * ff);
        self.projected = try self.created(rows * wide);
        const strips = Backend.attentionChunkRows(max_rows) * std.mem.alignForward(usize, max_rows, 32);
        self.scores = try self.created(heads * strips + heads * strips / 16);
        self.streams = try self.createStreams(1);
        self.no_bias = try self.created(cohere.decoder_ff);
        var bytes: usize = 0;
        self.attention = try .init(alloc, &self.backend, max_rows, &bytes);
        return self;
    }

    /// Floats of one stream's cross-attention keys, or values.
    fn crossStride(self: *const Plan) usize {
        return Backend.matmulPadded(self.max_rows) * wide;
    }

    fn createStreams(self: *Plan, count: usize) Error!Streams {
        var made: std.ArrayList(Buffer) = .empty;
        defer made.deinit(self.alloc);
        errdefer for (made.items) |buffer| self.backend.release(buffer) catch {};
        var out: Streams = undefined;
        out.count = count;
        const sizes = .{
            .ids = ids_stride,
            .logits = max_steps * cohere.vocab_size,
            .x = wide,
            .n = wide,
            .raw = raw_stride,
            .attended = wide,
            .o = wide,
            .hidden = cohere.decoder_ff,
            .up = cohere.decoder_ff,
            .self_k = self_stride,
            .self_v = self_stride,
            .cross_k = self.crossStride(),
            .cross_v = self.crossStride(),
        };
        inline for (@typeInfo(@TypeOf(sizes)).@"struct".field_names) |name| {
            const target = &@field(out, name);
            const each: []Buffer = if (@TypeOf(target) == *Buffer) target[0..1] else target;
            for (each) |*buffer| {
                try made.ensureUnusedCapacity(self.alloc, 1);
                buffer.* = try self.created(count * @field(sizes, name));
                made.appendAssumeCapacity(buffer.*);
            }
        }
        return out;
    }

    /// Makes room for `count` streams, keeping the chunks already encoded.
    /// What a larger group allocated stays.
    pub fn reserve(self: *Plan, count: usize) Error!void {
        if (count == 0 or count > max_streams) return error.InvalidShape;
        if (count <= self.streams.count) return;
        const grown = try self.createStreams(count);
        const old = self.streams;
        for (grown.cross_k ++ grown.cross_v, old.cross_k ++ old.cross_v) |to, from| @memcpy(to.host[0..from.len], from.host[0..from.len]);
        self.streams = grown;
        for ([_]Buffer{ old.ids, old.logits, old.x, old.n, old.raw, old.attended, old.o, old.hidden, old.up } ++ old.self_k ++ old.self_v ++ old.cross_k ++ old.cross_v) |buffer| try self.backend.release(buffer);
    }

    /// Builds `times`, once; nothing of theirs exists before.
    pub fn openHeads(self: *Plan, binding: *const cohere.Binding) Error!void {
        if (self.times == null) self.times = try .init(self.alloc, &self.backend, self.view, binding, self.max_rows);
    }

    pub fn destroy(self: *Plan) void {
        const alloc = self.alloc;
        self.attention.deinit(alloc);
        // Device buffers belong to the backend and go with it.
        self.backend.deinit();
        alloc.destroy(self);
    }

    fn bindWeights(self: *Plan, b: *const cohere.Binding) Error!void {
        const s = &b.subsampling;
        self.conv0 = .{ .weight = try self.vector(s.conv0), .bias = try self.vector(s.conv0_bias) };
        for (0..2) |i| {
            self.depthwise[i] = .{ .weight = try self.vector(s.depthwise[i]), .bias = try self.vector(s.depthwise_bias[i]) };
            // F32 `[out][in][1][1]`: the matrix of a 1×1 convolution.
            const bytes = try self.view.bytes(s.pointwise[i]);
            if (s.pointwise[i].encoding_id != 0 or bytes.len != channels * channels * 4) return error.InvalidShape;
            self.pointwise[i] = .{ .buffer = try self.vector(s.pointwise[i]), .matrix = .{ .encoding = 0, .rows = channels, .columns = channels, .bytes = bytes }, .tile = .matmul };
            self.pointwise_bias[i] = try self.vector(s.pointwise_bias[i]);
        }
        self.linear = try self.matrix(s.out);
        self.linear_bias = try self.vector(s.out_bias);
        for (&self.blocks, &b.blocks) |*out, *blk| {
            out.* = .{
                .ff1 = try self.feedForward(&blk.ff1),
                .attn_norm = try self.vector(blk.attn_norm),
                .q = try self.matrix(blk.q),
                .k = try self.matrix(blk.k),
                .v = try self.matrix(blk.v),
                .out = try self.matrix(blk.out),
                .out_bias = try self.vector(blk.out_bias),
                .q_norm = try self.vector(blk.q_norm),
                .k_norm = try self.vector(blk.k_norm),
                .conv_norm = try self.vector(blk.conv_norm),
                .pointwise1 = try self.matrix(blk.pointwise1),
                .pointwise1_bias = try self.vector(blk.pointwise1_bias),
                .depthwise = try self.created(taps * width),
                .depthwise_bias = try self.created(width),
                .pointwise2 = try self.matrix(blk.pointwise2),
                .pointwise2_bias = try self.vector(blk.pointwise2_bias),
                .ff2 = try self.feedForward(&blk.ff2),
            };
            try foldNorm(.{
                .weight = try self.floats(blk.depthwise),
                .bias = try self.floats(blk.depthwise_bias),
                .bn_weight = try self.floats(blk.bn_weight),
                .bn_bias = try self.floats(blk.bn_bias),
                .bn_mean = try self.floats(blk.bn_mean),
                .bn_var = try self.floats(blk.bn_var),
            }, out.depthwise.floats(), out.depthwise_bias.floats());
        }
        self.encoder_norm = try self.vector(b.encoder_norm);
        self.projector = try self.matrix(b.projector);
        self.embedding = try self.matrix(b.embedding);
        for (&self.layers, &b.layers) |*out, *l| out.* = .{
            .self_norm = try self.vector(l.self_norm),
            .self_q = try self.matrix(l.self_q),
            .self_k = try self.matrix(l.self_k),
            .self_v = try self.matrix(l.self_v),
            .self_out = try self.matrix(l.self_out),
            .self_norms = try self.joined(l.self_q_norm, l.self_k_norm),
            .cross_norm = try self.vector(l.cross_norm),
            .cross_q = try self.matrix(l.cross_q),
            .cross_k = try self.matrix(l.cross_k),
            .cross_v = try self.matrix(l.cross_v),
            .cross_out = try self.matrix(l.cross_out),
            .cross_q_norm = try self.vector(l.cross_q_norm),
            .cross_k_norm = try self.vector(l.cross_k_norm),
            .ff_norm = try self.vector(l.ff_norm),
            .gate = try self.matrix(l.gate),
            .up = try self.matrix(l.up),
            .down = try self.matrix(l.down),
        };
        self.decoder_norm = try self.vector(b.decoder_norm);
    }

    fn feedForward(self: *Plan, f: *const cohere.FeedForward) Error!FeedForward {
        return .{
            .norm = try self.vector(f.norm),
            .gate = try self.matrix(f.gate),
            .gate_bias = try self.vector(f.gate_bias),
            .up = try self.matrix(f.up),
            .up_bias = try self.vector(f.up_bias),
            .down = try self.matrix(f.down),
            .down_bias = try self.vector(f.down_bias),
        };
    }
    /// A zeroed F32 buffer of `count` values.
    fn created(self: *Plan, count: usize) Error!Buffer {
        return self.backend.create(count * 4);
    }
    /// An F32 tensor in the mapping.
    fn floats(self: *const Plan, tensor: *const Tensor) Error![]const f32 {
        const bytes = try self.view.bytes(tensor);
        if (tensor.encoding_id != 0 or bytes.len % 4 != 0) return error.InvalidShape;
        if (@intFromPtr(bytes.ptr) % 16 != 0) return error.TensorMisaligned;
        return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
    }
    fn vector(self: *Plan, tensor: *const Tensor) Error!Buffer {
        return self.backend.wrap(std.mem.sliceAsBytes(try self.floats(tensor)));
    }
    /// Two F32 tensors' values in one buffer, `a`'s first.
    fn joined(self: *Plan, a: *const Tensor, b: *const Tensor) Error!Buffer {
        const first = try self.floats(a);
        const second = try self.floats(b);
        const out = try self.created(first.len + second.len);
        @memcpy(out.floats()[0..first.len], first);
        @memcpy(out.floats()[first.len..][0..second.len], second);
        return out;
    }
    fn matrix(self: *Plan, tensor: *const Tensor) Error!Weight {
        const m = try self.view.matrix(tensor);
        if (m.rows % 16 != 0 or m.columns % 256 != 0) return error.UnsupportedConfiguration;
        return .{ .buffer = try self.backend.wrap(m.bytes), .matrix = m, .tile = tileOf(m.encoding) };
    }

    /// `output = input · Wᵀ` over `n` rows through the F32 tile.
    fn product(self: *Plan, w: Weight, input: Buffer, output: Buffer, n: usize) Error!void {
        const tile = if (self.half_products and w.matrix.encoding == 8) .matmul_q8_0 else w.tile;
        try self.backend.matmulKernel(tile, w.buffer, w.matrix, input, w.matrix.columns, output, w.matrix.rows, n);
    }
    fn norm(self: *Plan, input: Buffer, weight: Buffer, output: Buffer, n: usize) Error!void {
        try self.backend.rmsNorm(input, weight, output, .{ .rows = n, .width = width, .in_stride = width, .out_stride = width, .eps = eps, .vec4 = true });
    }

    /// `frames` normalized mel rows to `rowsFor(frames)` projected rows in
    /// `projected`, until the next `encode`, and the cross-attention keys and
    /// values of `stream` (below what `reserve` made room for).
    pub fn encode(self: *Plan, stream: usize, features: []const f32, frames: usize, observer: ?encoder.Observer) Error!void {
        const n = encoder.rowsFor(frames);
        if (stream >= self.streams.count or frames == 0 or n > self.max_rows or features.len != frames * mel.filters) return error.InvalidShape;
        if (observer != null and self.stages == null) self.stages = try self.created((cohere.encoder_layers + 2) * self.stageFloats());
        const b = &self.backend;
        @memcpy(self.features.floats()[0..features.len], features);
        try self.attention.plan(&[_]spans.Window{.{ .begin = 0, .count = @intCast(n) }}, n, heads);
        self.rows[stream] = 0;
        if (self.timed) try self.times.?.reserve(self.alloc, b, stream);

        const started = std.Io.Clock.awake.now(self.io);
        const gpu = b.gpuSeconds();
        try b.begin();
        errdefer b.discard();
        try self.recordSubsampling(frames);
        try self.keep(observer, 0, n);
        for (&self.blocks, 0..) |*blk, i| {
            try self.recordBlock(blk, n);
            // `x` holds the block's rows until the next one overwrites it.
            if (self.timed) try self.times.?.record(b, stream, i, self.x, self.features, frames);
            try self.keep(observer, 1 + i, n);
        }
        try self.norm(self.x, self.encoder_norm, self.n, n);
        if (observer != null) try b.copy(self.stage(1 + cohere.encoder_layers), self.n, n * width);
        try self.product(self.projector, self.n, self.projected, n);
        if (self.split_cross) {
            try b.commit();
            self.stats.encoder_ns += lapse(self.io, started);
            self.stats.encoder_gpu += b.gpuSeconds() - gpu;
            const then = std.Io.Clock.awake.now(self.io);
            const gpu_then = b.gpuSeconds();
            try b.begin();
            try self.recordCross(stream, n);
            try b.commit();
            self.stats.cross_ns += lapse(self.io, then);
            self.stats.cross_gpu += b.gpuSeconds() - gpu_then;
        } else {
            try self.recordCross(stream, n);
            try b.commit();
            self.stats.encoder_ns += lapse(self.io, started);
            self.stats.encoder_gpu += b.gpuSeconds() - gpu;
        }
        self.rows[stream] = n;
        if (observer) |o| {
            o.record(o.context, "subsampling", self.stage(0).floats()[0 .. n * width]);
            for (0..cohere.encoder_layers) |i| {
                var name: [16]u8 = undefined;
                o.record(o.context, std.fmt.bufPrint(&name, "block-{d}", .{i}) catch unreachable, self.stage(1 + i).floats()[0 .. n * width]);
            }
            o.record(o.context, "final", self.stage(1 + cohere.encoder_layers).floats()[0 .. n * width]);
            o.record(o.context, "projector", self.projected.floats()[0 .. n * wide]);
        }
    }

    fn stageFloats(self: *const Plan) usize {
        return self.max_rows * width;
    }
    fn stage(self: *const Plan, i: usize) Buffer {
        return self.stages.?.slice(i * self.stageFloats() * 4, self.stageFloats() * 4);
    }
    /// Records a copy of `x` as stage `i` for an observer.
    fn keep(self: *Plan, observer: ?encoder.Observer, i: usize, n: usize) Error!void {
        if (observer != null) try self.backend.copy(self.stage(i), self.x, n * width);
    }

    /// `cohere_encoder.subsample` and its linear, into `x`.
    fn recordSubsampling(self: *Plan, frames: usize) Error!void {
        const b = &self.backend;
        const t1 = (frames + 1) / 2;
        const t2 = (t1 + 1) / 2;
        const t3 = (t2 + 1) / 2;
        const f1 = mel.filters / 2;
        const f2 = f1 / 2;
        const f3 = f2 / 2;
        // The stem and the first depthwise convolution by bands of the
        // latter's rows; row t reads the stem's 2t − 1 … 2t + 1.
        var at: usize = 0;
        while (at < t2) {
            const n = @min(band_rows, t2 - at);
            const first = (2 * at) -| 1;
            const end = @min(t1, 2 * (at + n));
            try b.asrConv2d(self.features, self.conv0.weight, self.conv0.bias, self.stem, .{ .rows = end - first, .next = first, .first = 0, .count = frames, .width_in = mel.filters, .width_out = f1, .channels = channels, .in_channels = 1, .relu = false, .silu = true, .pad = 1 });
            const out = at * f2 * channels * 4;
            try b.asrConv2d(self.stem, self.depthwise[0].weight, self.depthwise[0].bias, self.dw.slice(out, self.dw.len - out), .{ .rows = n, .next = at, .first = first, .count = end, .width_in = f1, .width_out = f2, .channels = channels, .in_channels = channels, .relu = false, .pad = 1 });
            at += n;
        }
        try self.product(self.pointwise[0], self.dw, self.pw, t2 * f2);
        try b.cohereBiasSilu(self.pw, self.pointwise_bias[0], channels, t2 * f2);
        try b.asrConv2d(self.pw, self.depthwise[1].weight, self.depthwise[1].bias, self.dw, .{ .rows = t3, .next = 0, .first = 0, .count = t2, .width_in = f2, .width_out = f3, .channels = channels, .in_channels = channels, .relu = false, .pad = 1 });
        try self.product(self.pointwise[1], self.dw, self.pw, t3 * f3);
        try b.cohereFlatten(self.pw, self.pointwise_bias[1], self.flat, t3, f3, channels);
        try self.product(self.linear, self.flat, self.x, t3);
        try b.addBiasRows(self.x, self.linear_bias, width, t3, width);
    }

    fn recordBlock(self: *Plan, blk: *const Block, n: usize) Error!void {
        const b = &self.backend;
        try self.recordFeedForward(&blk.ff1, n);

        try self.norm(self.x, blk.attn_norm, self.n, n);
        try self.product(blk.q, self.n, self.q, n);
        try self.product(blk.k, self.n, self.k, n);
        try self.product(blk.v, self.n, self.v, n);
        try b.cohereHeads(self.q, self.k, blk.q_norm, blk.k_norm, self.encoder_turns, n, heads, head_dim, width, eps);
        const scale: f32 = @floatCast(1 / @sqrt(@as(f64, head_dim)));
        try self.attention.attend(b, self.q, self.k, self.v, self.n, self.scores, .{ .width = head_dim, .q_stride = width, .kv_stride = width, .out_stride = width, .scale = scale });
        try self.product(blk.out, self.n, self.y, n);
        try b.cohereResidual(self.x, self.y, blk.out_bias, width, n, 1);

        try self.norm(self.x, blk.conv_norm, self.n, n);
        try self.product(blk.pointwise1, self.n, self.gate, n);
        try b.cohereConv(self.gate, blk.pointwise1_bias, blk.depthwise, blk.depthwise_bias, self.n, width, n, taps);
        try self.product(blk.pointwise2, self.n, self.y, n);
        try b.cohereResidual(self.x, self.y, blk.pointwise2_bias, width, n, 1);

        try self.recordFeedForward(&blk.ff2, n);
    }

    /// x += ½ · down(silu(gate(norm(x))) · up(norm(x))).
    fn recordFeedForward(self: *Plan, f: *const FeedForward, n: usize) Error!void {
        const b = &self.backend;
        try self.norm(self.x, f.norm, self.n, n);
        try self.product(f.gate, self.n, self.gate, n);
        try self.product(f.up, self.n, self.up, n);
        try b.cohereGateUp(self.gate, self.up, f.gate_bias, f.up_bias, ff, n);
        try self.product(f.down, self.gate, self.y, n);
        try b.cohereResidual(self.x, self.y, f.down_bias, width, n, 0.5);
    }

    /// Each decoder layer's normed cross-attention keys, and values, of
    /// `stream` from `projected`.
    fn recordCross(self: *Plan, stream: usize, n: usize) Error!void {
        const bytes = self.crossStride() * 4;
        for (&self.layers, self.streams.cross_k, self.streams.cross_v) |*l, all_k, all_v| {
            const k = all_k.slice(stream * bytes, bytes);
            const v = all_v.slice(stream * bytes, bytes);
            try self.product(l.cross_k, self.projected, k, n);
            try self.backend.rmsNorm(k, l.cross_k_norm, k, headNorm(n * cohere.decoder_heads));
            try self.product(l.cross_v, self.projected, v, n);
        }
    }

    /// Greedy decoding of the chunks `encode` put in streams 0 … n − 1, in
    /// step: each from `prompt` to `<|endoftext|>` or `limit` tokens. A step
    /// reads the ids the step before chose on the device, so a command buffer
    /// holds `steps_per_batch` of them; those past a stream's end token are
    /// discarded. A stream that has ended keeps its row in every product, so
    /// the others' arithmetic does not change; only its attention is skipped.
    pub fn generate(self: *Plan, gpa: std.mem.Allocator, prompt: [prompt_length]u32, limit: usize, streams: []Stream) Error!void {
        const n = streams.len;
        if (n == 0 or n > self.streams.count or limit == 0 or prompt_length + limit > cohere.max_tokens) return error.InvalidShape;
        if (self.steps_per_batch == 0 or self.steps_per_batch > max_steps) return error.InvalidShape;
        for (prompt) |id| if (id >= cohere.vocab_size) return error.InvalidToken;
        for (self.rows[0..n]) |rows| if (rows == 0) return error.InvalidShape;
        const b = &self.backend;
        const ids: []u32 = @as([*]u32, @ptrCast(@alignCast(self.streams.ids.host)))[0 .. self.streams.ids.len / 4];
        for (0..n) |s| @memcpy(ids[s * ids_stride ..][0..prompt.len], &prompt);
        const started = std.Io.Clock.awake.now(self.io);
        const gpu = b.gpuSeconds();
        defer {
            self.stats.decoder_ns += lapse(self.io, started);
            self.stats.decoder_gpu += b.gpuSeconds() - gpu;
        }
        // The encoder rows each stream attends to, 0 once it has ended.
        var visible: [max_streams]usize = self.rows;
        var left = n;
        var position: usize = 0;
        var done: usize = 0;
        while (done < limit) {
            const count = @min(self.steps_per_batch, limit - done);
            const before = position;
            {
                try b.begin();
                errdefer b.discard();
                while (position + 1 < prompt.len) : (position += 1) try self.recordStep(visible[0..n], position, null);
                for (0..count) |step| {
                    try self.recordStep(visible[0..n], position, step);
                    position += 1;
                }
                try b.commit();
            }
            self.stats.batches += 1;
            self.stats.steps += position - before;
            for (streams, visible[0..n], 0..) |*stream, *rows, s| {
                if (rows.* == 0) continue;
                for (0..count) |step| {
                    const id = ids[s * ids_stride + prompt.len + done + step];
                    if (id == Backend.argmax_nonfinite) return error.NonFiniteResult;
                    if (stream.observer) |o| o.step(o.context, done + step, self.streams.logits.floats()[(step * n + s) * cohere.vocab_size ..][0..cohere.vocab_size]);
                    if (id == cohere.eos_token or id == self.also_end) {
                        rows.* = 0;
                        left -= 1;
                        break;
                    }
                    try stream.tokens.append(gpa, id);
                }
            }
            if (left == 0) return;
            done += count;
        }
        for (streams, visible[0..n]) |*stream, rows| stream.truncated = rows != 0;
    }

    /// One token a stream at position `p`: `Decoder.feed`. `visible` holds
    /// each stream's encoder rows, 0 for one that has ended. With `slot`, the
    /// next tokens' logits go to that step's rows of `logits` and their
    /// argmaxes to each stream's `ids[p + 1]`.
    fn recordStep(self: *Plan, visible: []const usize, p: usize, slot: ?usize) Error!void {
        const b = &self.backend;
        const s = &self.streams;
        const n = visible.len;
        const row: Backend.Norm = .{ .rows = n, .width = wide, .in_stride = wide, .out_stride = wide, .eps = eps, .vec4 = true };
        const scale: f32 = @floatCast(1 / @sqrt(@as(f64, cohere.decoder_head_dim)));
        var held: [max_streams]usize = undefined;
        for (held[0..n], visible) |*h, v| h.* = if (v == 0) 0 else p + 1;
        const self_attend: Backend.CohereAttend = .{ .heads = cohere.decoder_heads, .kv_heads = cohere.decoder_kv_heads, .visible = held[0..n], .raw_stride = raw_stride, .cache_stride = self_stride, .scale = scale, .eps = eps, .turns = .{ .table = self.decoder_turns, .position = p } };
        const cross_attend: Backend.CohereAttend = .{ .heads = cohere.decoder_heads, .kv_heads = cohere.decoder_heads, .visible = visible, .raw_stride = raw_stride, .cache_stride = self.crossStride(), .scale = scale, .eps = eps };
        try b.cohereEmbed(self.embedding.buffer, self.embedding.matrix, .{ .buffer = s.ids, .slot = p, .stride = ids_stride, .streams = n }, s.x);
        try b.rmsNorm(s.x, self.layers[0].self_norm, s.n, row);
        for (&self.layers, 0..) |*l, i| {
            const at = p * kv_width * 4;
            const values = s.self_v[i].slice(at, s.self_v[i].len - at);
            const key = s.raw.slice(wide * 4, s.raw.len - wide * 4);
            if (n == 1) {
                try b.matvecSegments(&.{ segment(l.self_q, s.raw), segment(l.self_k, key), segment(l.self_v, values) }, s.n, .plain);
            } else {
                try self.rowsOf(l.self_q, s.n, s.raw, raw_stride, n);
                try self.rowsOf(l.self_k, s.n, key, raw_stride, n);
                try self.rowsOf(l.self_v, s.n, values, self_stride, n);
            }
            try b.cohereAttend(s.raw, l.self_norms, s.self_k[i], s.self_v[i], s.attended, self_attend);
            try self.rowsOf(l.self_out, s.attended, s.o, wide, n);
            try b.addRmsNorm(s.x, s.o, l.cross_norm, s.n, row);

            try self.rowsOf(l.cross_q, s.n, s.raw, raw_stride, n);
            try b.cohereAttend(s.raw, l.cross_q_norm, s.cross_k[i], s.cross_v[i], s.attended, cross_attend);
            try self.rowsOf(l.cross_out, s.attended, s.o, wide, n);
            try b.addRmsNorm(s.x, s.o, l.ff_norm, s.n, row);

            if (n == 1) {
                try b.matvecSegments(&.{ segment(l.gate, s.hidden), segment(l.up, s.hidden) }, s.n, .silu_mul_pair);
            } else {
                try self.rowsOf(l.gate, s.n, s.hidden, cohere.decoder_ff, n);
                try self.rowsOf(l.up, s.n, s.up, cohere.decoder_ff, n);
                try b.cohereGateUp(s.hidden, s.up, self.no_bias, self.no_bias, cohere.decoder_ff, n);
            }
            try self.rowsOf(l.down, s.hidden, s.o, wide, n);
            const last = i + 1 == self.layers.len;
            try b.addRmsNorm(s.x, s.o, if (last) self.decoder_norm else self.layers[i + 1].self_norm, s.n, row);
        }
        const bytes = n * cohere.vocab_size * 4;
        const logits = s.logits.slice((slot orelse return) * bytes, bytes);
        try self.rowsOf(self.embedding, s.n, logits, cohere.vocab_size, n);
        try b.cohereArgmax(logits, cohere.vocab_size, .{ .buffer = s.ids, .slot = p + 1, .stride = ids_stride, .streams = n });
    }

    /// One matrix's product with a packed row a stream, each weight read once.
    fn rowsOf(self: *Plan, w: Weight, input: Buffer, output: Buffer, out_stride: usize, n: usize) Error!void {
        if (n == 1) return self.backend.matvec(w.buffer, w.matrix, input, output);
        try self.backend.cohereRows(w.buffer, w.matrix, input, w.matrix.columns, output, out_stride, n);
    }
};

fn segment(w: Weight, output: Buffer) Backend.Segment {
    return .{ .weights = w.buffer, .matrix = w.matrix, .output = output };
}

/// The per-head RMS norm of `count` packed decoder heads.
fn headNorm(count: usize) Backend.Norm {
    return .{ .rows = count, .width = cohere.decoder_head_dim, .in_stride = cohere.decoder_head_dim, .out_stride = cohere.decoder_head_dim, .eps = eps };
}

/// The matmul tile with F32 operands for an encoding the binding accepts:
/// the half tiles round the weights and the rows, which 24 blocks compound.
fn tileOf(encoding: u32) metal.Kernel {
    return switch (encoding) {
        8 => .matmul_q8_0_f32,
        else => .matmul,
    };
}

/// A depthwise convolution and the BatchNorm after it
/// (`cohere_encoder.DepthwiseNorm`) as one convolution, in F64:
/// `weight` is `[taps][width]`, `bias` `[width]`.
pub fn foldNorm(p: encoder.DepthwiseNorm, weight: []f32, bias: []f32) error{InvalidShape}!void {
    if (weight.len != taps * width or bias.len != width or p.weight.len != weight.len or p.bias.len != width or
        p.bn_weight.len != width or p.bn_bias.len != width or p.bn_mean.len != width or p.bn_var.len != width) return error.InvalidShape;
    for (0..width) |c| {
        const gain = @as(f64, p.bn_weight[c]) / @sqrt(@as(f64, p.bn_var[c]) + cohere.batch_norm_eps);
        for (0..taps) |j| weight[j * width + c] = @floatCast(p.weight[c * taps + j] * gain);
        bias[c] = @floatCast((@as(f64, p.bias[c]) - p.bn_mean[c]) * gain + p.bn_bias[c]);
    }
}

fn lapse(io: std.Io, since: std.Io.Timestamp) u64 {
    return @intCast(since.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
}

test "foldNorm: the convolution and BatchNorm as one, against depthwiseNorm" {
    const gpa = std.testing.allocator;
    const rows = 5;
    var prng = std.Random.DefaultPrng.init(0xc0);
    const random = prng.random();
    const all = try gpa.alloc(f32, taps * width + 5 * width + 2 * rows * width + taps * width + width);
    defer gpa.free(all);
    for (all) |*v| v.* = random.floatNorm(f32);
    var rest = all;
    const take = struct {
        fn next(from: *[]f32, n: usize) []f32 {
            defer from.* = from.*[n..];
            return from.*[0..n];
        }
    }.next;
    const p: encoder.DepthwiseNorm = .{ .weight = take(&rest, taps * width), .bias = take(&rest, width), .bn_weight = take(&rest, width), .bn_bias = take(&rest, width), .bn_mean = take(&rest, width), .bn_var = blk: {
        const v = take(&rest, width);
        for (v) |*x| x.* = @abs(x.*) + 0.1;
        break :blk v;
    } };
    const x = take(&rest, rows * width);
    const want = take(&rest, rows * width);
    const weight = take(&rest, taps * width);
    const bias = take(&rest, width);
    try encoder.depthwiseNorm(x, rows, p, want);
    try foldNorm(p, weight, bias);
    for (0..rows) |t| for (0..width) |c| {
        var sum: f64 = bias[c];
        for (0..taps) |j| {
            const y = (t + j) -% taps / 2;
            if (y < rows) sum += @as(f64, weight[j * width + c]) * x[y * width + c];
        }
        try std.testing.expectApproxEqAbs(want[t * width + c], @as(f32, @floatCast(sum)), 2e-5);
    };
    try std.testing.expectError(error.InvalidShape, foldNorm(p, weight[1..], bias));
}
