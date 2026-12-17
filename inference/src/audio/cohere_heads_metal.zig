//! What a timed chunk needs of Metal, recorded into the encoder's command
//! buffer (`cohere_metal.Plan.encode` while `timed`): a copy of block 8's
//! rows, and the boundary head right after block 18, from the plan's own rows
//! and mel frames. The boundary head computes what cohere_heads.zig computes,
//! in F32, every product on the F32 tile.
//!
//! The CTC head does not run here. The text is known only after decoding, and
//! a group's chunks are all encoded before the first text is, so each stream
//! keeps its rows until `cohere_heads.Heads` computes the text's labels from
//! them on the CPU (`scored`). Buffers belong to the plan's backend.
const std = @import("std");
const weights = @import("../core/runtime/weights.zig");
const metal = @import("../backends/metal/root.zig");
const cpu = @import("../backends/cpu/root.zig");
const gguf = @import("../core/formats/gguf.zig");
const mel = @import("../media/mel.zig");
const cohere = @import("cohere.zig");
const encoder = @import("cohere_encoder.zig");
const reference = @import("cohere_heads.zig");

const Tensor = gguf.Tensor;
const Backend = metal.Backend;
const Buffer = metal.Buffer;
const Error = @import("cohere_metal.zig").Error;
const width = cohere.encoder_width;
const hidden = cohere.boundary_width;
const taps = cohere.boundary_kernel;
const factor = cohere.subsampling_factor;

/// An F32 matrix, `[outputs][inputs]`.
const Matrix = struct { buffer: Buffer, matrix: cpu.Matrix };
const Block = struct { norm_weight: Buffer, norm_bias: Buffer, conv: Matrix, conv_bias: Buffer, pointwise: Matrix, pointwise_bias: Buffer };

/// What one stream keeps of its chunk.
const Output = struct {
    /// Block 8's rows.
    block8: Buffer,
    /// Start and end logits, two a frame.
    boundary: Buffer,
};

pub const Heads = struct {
    projection: Matrix,
    projection_bias: Buffer,
    mel_projection: Matrix,
    mel_bias: Buffer,
    subframes: Buffer,
    blocks: [cohere.boundary_dilations.len]Block,
    classifier: Buffer,
    classifier_bias: Buffer,

    max_rows: usize,
    /// Each stream's, made when one is first timed.
    outputs: [metal.Backend.cohere_streams_max]?Output = @splat(null),

    // Scratch, one chunk's after another.
    projected: Buffer,
    gathered: Buffer,
    x: Buffer,
    y: Buffer,
    z: Buffer,
    moments: Buffer,
    stats: Buffer,

    /// For chunks of up to `max_rows` encoder rows; the mapping behind
    /// `view` must outlive the backend. On failure the buffers created here
    /// are released.
    pub fn init(alloc: std.mem.Allocator, backend: *Backend, view: weights.View, binding: *const cohere.Binding, max_rows: usize) Error!Heads {
        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();
        const w: Weights = .{ .backend = backend, .view = view };
        const rows = Backend.matmulPadded(max_rows);
        const frames = max_rows * factor;
        const padded = Backend.matmulPadded(frames);
        const b = &binding.boundary;

        var blocks: [cohere.boundary_dilations.len]Block = undefined;
        for (&blocks, &b.blocks) |*out, *block| out.* = .{
            .norm_weight = try w.vector(block.norm_weight, hidden),
            .norm_bias = try w.vector(block.norm_bias, hidden),
            .conv = try w.matrix(block.conv, hidden, hidden * taps),
            .conv_bias = try w.vector(block.conv_bias, hidden),
            .pointwise = try w.matrix(block.pointwise, hidden, hidden),
            .pointwise_bias = try w.vector(block.pointwise_bias, hidden),
        };
        return .{
            .projection = try w.matrix(b.encoder_projection, hidden, width),
            .projection_bias = try w.vector(b.encoder_projection_bias, hidden),
            .mel_projection = try w.matrix(b.mel_projection, hidden, mel.filters * taps),
            .mel_bias = try w.vector(b.mel_projection_bias, hidden),
            .subframes = try w.vector(b.subframes, factor * hidden),
            .blocks = blocks,
            .classifier = try w.vector(b.classifier, 2 * hidden),
            .classifier_bias = try w.vector(b.classifier_bias, 2),
            .max_rows = max_rows,
            .projected = try created.create(rows * hidden * 4),
            .gathered = try created.create(padded * taps * @max(hidden, mel.filters) * 4),
            .x = try created.create(padded * hidden * 4),
            .y = try created.create(padded * hidden * 4),
            .z = try created.create(padded * hidden * 4),
            .moments = try created.create(frames * 2 * 4),
            .stats = try created.create(2 * 4),
        };
    }

    /// Makes stream `stream`'s buffers unless it has them; nothing may be
    /// recording.
    pub fn reserve(self: *Heads, alloc: std.mem.Allocator, backend: *Backend, stream: usize) Error!void {
        if (self.outputs[stream] != null) return;
        var created: metal.Created = .init(alloc, backend);
        defer created.deinit();
        errdefer created.releaseAll();
        // Assigned whole: a literal with a `try` in it would leave the
        // optional set when the `try` fails.
        const made: Output = .{
            .block8 = try created.create(self.max_rows * width * 4),
            .boundary = try created.create(self.max_rows * factor * 2 * 4),
        };
        self.outputs[stream] = made;
    }

    /// Records what reads encoder block `block`, if anything does. `x`
    /// holds the block's rows, `matmulPadded` of them, and `features` the
    /// chunk's `frames` normalized mel frames.
    pub fn record(self: *const Heads, b: *Backend, stream: usize, block: usize, x: Buffer, features: Buffer, frames: usize) Error!void {
        const out = self.outputs[stream].?;
        if (block == cohere.ctc_layer) try b.copy(out.block8, x, encoder.rowsFor(frames) * width);
        if (block == cohere.boundary_layer) try self.recordBoundary(b, out.boundary, x, features, frames);
    }

    fn recordBoundary(self: *const Heads, b: *Backend, out: Buffer, rows: Buffer, features: Buffer, frames: usize) Error!void {
        try product(b, self.projection, rows, self.projected, hidden, encoder.rowsFor(frames));
        try b.cohereGather(features, null, self.gathered, mel.filters, frames, taps, 1);
        try product(b, self.mel_projection, self.gathered, self.x, hidden, frames);
        try b.cohereSubframes(self.x, self.mel_bias, self.projected, self.projection_bias, self.subframes, hidden, frames, factor);
        for (&self.blocks, cohere.boundary_dilations) |*block, dilation| {
            try b.cohereMoments(self.x, self.moments, self.stats, hidden, frames, cohere.batch_norm_eps);
            try b.cohereGather(self.x, .{ .weight = block.norm_weight, .bias = block.norm_bias, .stats = self.stats }, self.gathered, hidden, frames, taps, dilation);
            try product(b, block.conv, self.gathered, self.y, hidden, frames);
            try b.cohereBiasGelu(self.y, block.conv_bias, hidden, frames);
            try product(b, block.pointwise, self.y, self.z, hidden, frames);
            try b.cohereResidual(self.x, self.z, block.pointwise_bias, hidden, frames, 1);
        }
        try b.cohereClassify(self.x, self.classifier, self.classifier_bias, out, hidden, frames, 2);
    }

    /// What was kept of the chunk of `frames` that `stream` holds,
    /// once its command buffer has run: device memory, overwritten by the
    /// stream's next chunk.
    pub fn scored(self: *const Heads, stream: usize, frames: usize) reference.Scored {
        const out = self.outputs[stream].?;
        return .{ .block8 = out.block8.floats()[0 .. encoder.rowsFor(frames) * width], .boundary = out.boundary.floats()[0 .. frames * 2] };
    }
};

/// The tile over an F32 matrix: `output = input · Wᵀ`, rows `out_stride` apart.
fn product(b: *Backend, w: Matrix, input: Buffer, output: Buffer, out_stride: usize, n: usize) Error!void {
    try b.matmulKernel(.matmul, w.buffer, w.matrix, input, w.matrix.columns, output, out_stride, n);
}

fn matrixOf(buffer: Buffer, rows: usize, columns: usize) Matrix {
    return .{ .buffer = buffer, .matrix = .{ .encoding = 0, .rows = rows, .columns = columns, .bytes = buffer.host[0..buffer.len] } };
}

/// The F32 tensors of the mapping, wrapped in place.
const Weights = struct {
    backend: *Backend,
    view: weights.View,

    fn vector(self: Weights, tensor: *const Tensor, count: usize) Error!Buffer {
        const values = try reference.floats(self.view, tensor);
        if (values.len != count) return error.InvalidShape;
        return self.backend.wrap(std.mem.sliceAsBytes(values));
    }
    fn matrix(self: Weights, tensor: *const Tensor, rows: usize, columns: usize) Error!Matrix {
        return matrixOf(try self.vector(tensor, rows * columns), rows, columns);
    }
};
