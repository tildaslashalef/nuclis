//! Nemotron 3.5 ASR's GGUF (`general.architecture = "parakeet"`,
//! transcribe.cpp's layout, which NVIDIA's other Parakeet models share): the
//! metadata checked against the one configuration nuclis runs, its 653
//! tensors bound by name, shape and encoding, and the `Weights` of
//! nemotron_encoder.zig and nemotron_rnnt.zig filled from them.
//!
//! `bind` reads only the parsed directory. The pieces and the language
//! prompts are arrays the parser keeps lazy, so `readTable` and
//! `readPrompts` take the directory image. The file holds no symbols-per-row
//! cap and no mel bank: both are the published model's, as `Config.nemotron` and
//! `mel.Spec.nemotron` have them. Facts: docs/models/nemotron-asr.md.
const std = @import("std");
const gguf = @import("../core/formats/gguf.zig");
const binding = @import("gguf_binding.zig");
const inventory = @import("../models/inventory.zig");
const runtime = @import("../core/runtime/weights.zig");
const pieces = @import("../text/tokenizer/pieces.zig");
const mel = @import("../media/mel.zig");
const encoder = @import("nemotron_encoder.zig");
const rnnt = @import("nemotron_rnnt.zig");
const cpu = @import("../backends/cpu/root.zig");
const Tensor = gguf.Tensor;
const Taker = binding.Taker;
pub const Refusal = binding.Refusal;
const Fact = binding.Fact;
const Allocator = std.mem.Allocator;

pub const architecture = "parakeet";

pub const Error = binding.Error;

const enc: encoder.Config = .nemotron;
const dec: rnnt.Config = .nemotron;

/// Every `stt.parakeet.*` and `stt.frontend.*` key but the language prompts
/// (`readPrompts`), and the tokenizer keys decoding depends on.
pub const facts = [_]Fact{
    .{ .key = "stt.parakeet.head_kind", .want = .{ .string = "rnnt" } },
    .{ .key = "stt.parakeet.encoder.n_layers", .want = .{ .uint = enc.blocks } },
    .{ .key = "stt.parakeet.encoder.d_model", .want = .{ .uint = enc.hidden } },
    .{ .key = "stt.parakeet.encoder.n_heads", .want = .{ .uint = enc.heads } },
    .{ .key = "stt.parakeet.encoder.d_ff", .want = .{ .uint = enc.ffn } },
    .{ .key = "stt.parakeet.encoder.conv_kernel", .want = .{ .uint = enc.kernel } },
    .{ .key = "stt.parakeet.encoder.subsampling_factor", .want = .{ .uint = 8 } },
    .{ .key = "stt.parakeet.encoder.subsampling_channels", .want = .{ .uint = enc.channels } },
    .{ .key = "stt.parakeet.encoder.pos_emb_max_len", .want = .{ .uint = 5000 } },
    .{ .key = "stt.parakeet.encoder.use_bias", .want = .{ .boolean = false } },
    .{ .key = "stt.parakeet.encoder.xscaling", .want = .{ .boolean = false } },
    .{ .key = "stt.parakeet.encoder.att_context_left", .want = .{ .uint = enc.left } },
    .{ .key = "stt.parakeet.encoder.att_context_right", .want = .{ .uint = encoder.max_lookahead } },
    .{ .key = "stt.parakeet.encoder.att_context_style", .want = .{ .string = "chunked_limited" } },
    .{ .key = "stt.parakeet.encoder.att_context_size_choices", .want = .{ .ints = &.{ 56, 13, 56, 6, 56, 3, 56, 0 } } },
    .{ .key = "stt.parakeet.encoder.conv_context_left", .want = .{ .uint = enc.kernel - 1 } },
    .{ .key = "stt.parakeet.encoder.conv_context_right", .want = .{ .uint = 0 } },
    .{ .key = "stt.parakeet.encoder.conv_norm_type", .want = .{ .string = "layer_norm" } },
    .{ .key = "stt.parakeet.encoder.streaming.pre_encode_cache_size", .want = .{ .uint = 9 } },
    .{ .key = "stt.parakeet.encoder.streaming.drop_extra_pre_encoded", .want = .{ .uint = 2 } },
    .{ .key = "stt.parakeet.encoder.streaming.sampling_frames_first", .want = .{ .uint = 1 } },

    .{ .key = "stt.parakeet.predictor.hidden", .want = .{ .uint = dec.hidden } },
    .{ .key = "stt.parakeet.predictor.n_layers", .want = .{ .uint = dec.layers } },
    .{ .key = "stt.parakeet.predictor.vocab", .want = .{ .uint = dec.vocab } },
    .{ .key = "stt.parakeet.joint.hidden", .want = .{ .uint = dec.hidden } },
    .{ .key = "stt.parakeet.joint.num_extra_outputs", .want = .{ .uint = 0 } },
    .{ .key = "stt.parakeet.joint.activation", .want = .{ .string = "relu" } },
    .{ .key = "stt.parakeet.prompt.num_prompts", .want = .{ .uint = enc.prompts } },
    .{ .key = "stt.parakeet.prompt.hidden", .want = .{ .uint = enc.prompt_hidden } },
    .{ .key = "stt.parakeet.prompt.field", .want = .{ .string = "target_lang" } },
    .{ .key = "stt.parakeet.prompt.activation", .want = .{ .string = "relu" } },

    .{ .key = "stt.frontend.type", .want = .{ .string = "mel" } },
    .{ .key = "stt.frontend.num_mels", .want = .{ .uint = enc.mels } },
    .{ .key = "stt.frontend.sample_rate", .want = .{ .uint = mel.sample_rate } },
    .{ .key = "stt.frontend.n_fft", .want = .{ .uint = 512 } },
    .{ .key = "stt.frontend.win_length", .want = .{ .uint = 400 } },
    .{ .key = "stt.frontend.hop_length", .want = .{ .uint = mel.hop } },
    .{ .key = "stt.frontend.window", .want = .{ .string = "hann" } },
    .{ .key = "stt.frontend.normalize", .want = .{ .string = "none" } },
    // A training aid: checked as the file's, never added to a signal.
    .{ .key = "stt.frontend.dither", .want = .{ .float = .{ .value = 1e-5 } } },
    .{ .key = "stt.frontend.pre_emphasis", .want = .{ .float = .{ .value = 0.97 } } },
    .{ .key = "stt.frontend.f_min", .want = .{ .float = .{ .value = 0 } } },
    .{ .key = "stt.frontend.f_max", .want = .{ .float = .{ .value = 8000 } } },

    .{ .key = "tokenizer.ggml.model", .want = .{ .string = "bpe" } },
    .{ .key = "tokenizer.ggml.blank_token_id", .want = .{ .uint = dec.blank } },
};

pub const locales_key = "stt.parakeet.prompt.dictionary.locales";
const indices_key = "stt.parakeet.prompt.dictionary.indices";
const auto_key = "stt.parakeet.prompt.auto_id";
/// Entries a prompt dictionary may hold.
const max_prompts = 4096;

const Linear = struct { weight: *const Tensor, bias: *const Tensor };

pub const Block = struct {
    norm_ff1: Linear,
    ff1: [2]*const Tensor,
    norm_attention: Linear,
    q: *const Tensor,
    k: *const Tensor,
    v: *const Tensor,
    o: *const Tensor,
    relative: *const Tensor,
    bias_u: *const Tensor,
    bias_v: *const Tensor,
    norm_conv: Linear,
    pointwise1: *const Tensor,
    depthwise: *const Tensor,
    /// `conv.bn`, a layer norm (`conv_norm_type`) despite its name.
    conv_norm: Linear,
    pointwise2: *const Tensor,
    norm_ff2: Linear,
    ff2: [2]*const Tensor,
    norm_out: Linear,
};

pub const LstmLayer = struct {
    input: *const Tensor,
    recurrent: *const Tensor,
    /// The two biases of `nn.LSTM`, summed.
    bias: *const Tensor,
};

/// Every tensor pointer borrows the Document; keep it alive for the binding.
pub const Binding = struct {
    conv_in: Linear,
    depthwise: [2]Linear,
    pointwise: [2]Linear,
    linear: Linear,
    blocks: [enc.blocks]Block,
    prompt_in: Linear,
    prompt_out: Linear,
    projector: Linear,
    embedding: *const Tensor,
    lstm: [dec.layers]LstmLayer,
    output: Linear,
    head: Linear,
    /// `auto`: the prompt under which the model names the language itself.
    default_prompt: u32,
    tensors: u32,
    bytes: u64,
};

/// Checks every fact and binds the 653 tensors, none left over.
pub fn bind(gpa: Allocator, doc: *const gguf.Document) Error!Binding {
    var refusal: Refusal = .{};
    return bindDiagnosed(gpa, doc, &refusal);
}

/// `bind`, naming in `refusal` the metadata key or the tensor whose absence,
/// value, shape or encoding refused the file.
pub fn bindDiagnosed(gpa: Allocator, doc: *const gguf.Document, refusal: *Refusal) Error!Binding {
    refusal.set("general.architecture");
    const arch = doc.string("general.architecture") orelse return error.MissingMetadata;
    if (!std.mem.eql(u8, arch, architecture)) return error.UnsupportedArchitecture;
    for (facts) |fact| {
        refusal.set(fact.key);
        try binding.check(doc, fact);
    }
    for ([_]struct { []const u8, gguf.Type }{ .{ "tokenizer.ggml.tokens", .string }, .{ "tokenizer.ggml.token_type", .int32 } }) |array| {
        refusal.set(array[0]);
        if ((try binding.requireArray(doc, array[0], array[1])).count != dec.vocab) return error.UnsupportedConfiguration;
    }
    refusal.set(locales_key);
    const locales = try binding.requireArray(doc, locales_key, .string);
    if (locales.count == 0 or locales.count > max_prompts) return error.UnsupportedConfiguration;
    refusal.set(indices_key);
    if ((try binding.requireArray(doc, indices_key, .int32)).count != locales.count) return error.UnsupportedConfiguration;
    refusal.set(auto_key);
    const default_prompt = try binding.uint(doc, auto_key);
    if (default_prompt >= enc.prompts) return error.UnsupportedConfiguration;
    refusal.set("");

    const h = enc.hidden;
    const ch = enc.channels;
    var take: Taker = try .init(gpa, doc);
    defer take.deinit(gpa);
    errdefer refusal.set(take.last);
    const conv_in = try convolution(&take, "enc.pre_encode.conv.0");
    const depthwise: [2]Linear = .{ try convolution(&take, "enc.pre_encode.conv.2"), try convolution(&take, "enc.pre_encode.conv.5") };
    const pointwise: [2]Linear = .{
        .{ .weight = try take.fp32("enc.pre_encode.conv.3.weight", &.{ 1, 1, ch, ch }), .bias = try take.fp32("enc.pre_encode.conv.3.bias", &.{ch}) },
        .{ .weight = try take.fp32("enc.pre_encode.conv.6.weight", &.{ 1, 1, ch, ch }), .bias = try take.fp32("enc.pre_encode.conv.6.bias", &.{ch}) },
    };
    const linear = try projection(&take, "enc.pre_encode.out", enc.subWidth(), h);

    var blocks: [enc.blocks]Block = undefined;
    for (&blocks, 0..) |*b, i| {
        take.layer = i;
        const p = "enc.blocks.{d}.";
        b.* = .{
            .norm_ff1 = try norm(&take, p ++ "norm_ff1"),
            .ff1 = .{ try take.matrix(p ++ "ff1.linear1.weight", h, enc.ffn), try take.matrix(p ++ "ff1.linear2.weight", enc.ffn, h) },
            .norm_attention = try norm(&take, p ++ "norm_attn"),
            .q = try take.matrix(p ++ "attn.linear_q.weight", h, h),
            .k = try take.matrix(p ++ "attn.linear_k.weight", h, h),
            .v = try take.matrix(p ++ "attn.linear_v.weight", h, h),
            .o = try take.matrix(p ++ "attn.linear_out.weight", h, h),
            .relative = try take.matrix(p ++ "attn.linear_pos.weight", h, h),
            .bias_u = try take.fp32(p ++ "attn.pos_bias_u", &.{ enc.headDim(), enc.heads }),
            .bias_v = try take.fp32(p ++ "attn.pos_bias_v", &.{ enc.headDim(), enc.heads }),
            .norm_conv = try norm(&take, p ++ "norm_conv"),
            .pointwise1 = try take.pointwise(p ++ "conv.pointwise1.weight", h, 2 * h),
            .depthwise = try take.fp32(p ++ "conv.depthwise.weight", &.{ enc.kernel, 1, h }),
            .conv_norm = try norm(&take, p ++ "conv.bn"),
            .pointwise2 = try take.pointwise(p ++ "conv.pointwise2.weight", h, h),
            .norm_ff2 = try norm(&take, p ++ "norm_ff2"),
            .ff2 = .{ try take.matrix(p ++ "ff2.linear1.weight", h, enc.ffn), try take.matrix(p ++ "ff2.linear2.weight", enc.ffn, h) },
            .norm_out = try norm(&take, p ++ "norm_out"),
        };
    }
    const prompt_in = try projection(&take, "prompt.mlp.0", h + enc.prompts, enc.prompt_hidden);
    const prompt_out = try projection(&take, "prompt.mlp.2", enc.prompt_hidden, h);

    const projector = try projection(&take, "joint.enc", dec.encoder, dec.hidden);
    const embedding = try take.matrix("pred.embed.weight", dec.hidden, dec.vocab);
    var lstm: [dec.layers]LstmLayer = undefined;
    for (&lstm, 0..) |*l, i| {
        take.layer = i;
        l.* = .{
            .input = try take.matrix("pred.lstm.{d}.Wx", dec.hidden, 4 * dec.hidden),
            .recurrent = try take.matrix("pred.lstm.{d}.Wh", dec.hidden, 4 * dec.hidden),
            .bias = try take.fp32("pred.lstm.{d}.bias", &.{4 * dec.hidden}),
        };
    }
    const output = try projection(&take, "joint.pred", dec.hidden, dec.hidden);
    const head = try projection(&take, "joint.out", dec.hidden, dec.vocab);

    // No tensor asked for is at fault past here.
    take.last = "";
    if (take.count != doc.tensors.len) return error.UnexpectedTensor;
    return .{
        .conv_in = conv_in,
        .depthwise = depthwise,
        .pointwise = pointwise,
        .linear = linear,
        .blocks = blocks,
        .prompt_in = prompt_in,
        .prompt_out = prompt_out,
        .projector = projector,
        .embedding = embedding,
        .lstm = lstm,
        .output = output,
        .head = head,
        .default_prompt = @intCast(default_prompt),
        .tensors = take.count,
        .bytes = take.bytes,
    };
}

fn convolution(take: *Taker, comptime name: []const u8) Error!Linear {
    return .{ .weight = try take.fp32(name ++ ".weight", &.{ 3, 3, 1, enc.channels }), .bias = try take.fp32(name ++ ".bias", &.{enc.channels}) };
}

fn norm(take: *Taker, comptime name: []const u8) Error!Linear {
    return .{ .weight = try take.fp32(name ++ ".weight", &.{enc.hidden}), .bias = try take.fp32(name ++ ".bias", &.{enc.hidden}) };
}

fn projection(take: *Taker, comptime name: []const u8, in: u64, out: u64) Error!Linear {
    return .{ .weight = try take.matrix(name ++ ".weight", in, out), .bias = try take.fp32(name ++ ".bias", &.{out}) };
}

pub const FillError = error{ TensorOutOfBounds, Overflow, InvalidShape, OutOfMemory };

/// The encoder's weights over the mapped file: matrices in their own
/// encoding, the rest F32. Borrows the mapping, which must outlive it.
pub fn encoderWeights(gpa: Allocator, view: runtime.View, b: *const Binding) FillError!encoder.Binding {
    var out: encoder.Binding = .{ .arena = .init(gpa), .weights = undefined };
    errdefer out.arena.deinit();
    const f: Filler = .{ .view = view, .arena = out.arena.allocator() };
    const blocks = try f.arena.alloc(encoder.Block, enc.blocks);
    for (blocks, &b.blocks) |*to, *from| to.* = .{
        .norm_ff1 = try f.norm(from.norm_ff1),
        .ff1_in = try f.matrix(from.ff1[0]),
        .ff1_out = try f.matrix(from.ff1[1]),
        .norm_attention = try f.norm(from.norm_attention),
        .q = try f.matrix(from.q),
        .k = try f.matrix(from.k),
        .v = try f.matrix(from.v),
        .o = try f.matrix(from.o),
        .relative = try f.matrix(from.relative),
        .bias_u = try f.floats(from.bias_u),
        .bias_v = try f.floats(from.bias_v),
        .norm_conv = try f.norm(from.norm_conv),
        .pointwise1 = try f.matrix(from.pointwise1),
        .depthwise = try f.floats(from.depthwise),
        .conv_norm = try f.norm(from.conv_norm),
        .pointwise2 = try f.matrix(from.pointwise2),
        .norm_ff2 = try f.norm(from.norm_ff2),
        .ff2_in = try f.matrix(from.ff2[0]),
        .ff2_out = try f.matrix(from.ff2[1]),
        .norm_out = try f.norm(from.norm_out),
    };
    out.weights = .{
        .config = enc,
        .conv_in = try f.filter(b.conv_in),
        .depthwise = .{ try f.filter(b.depthwise[0]), try f.filter(b.depthwise[1]) },
        .pointwise = .{ try f.linear(b.pointwise[0]), try f.linear(b.pointwise[1]) },
        .linear = try f.linear(b.linear),
        .blocks = blocks,
        .prompt_in = try f.linear(b.prompt_in),
        .prompt_out = try f.linear(b.prompt_out),
    };
    return out;
}

/// The transducer's weights, as `encoderWeights`; `word_start` is the
/// tokenizer's to fill.
pub fn transducerWeights(gpa: Allocator, view: runtime.View, b: *const Binding) FillError!rnnt.Binding {
    var out: rnnt.Binding = .{ .arena = .init(gpa), .weights = undefined };
    errdefer out.arena.deinit();
    const f: Filler = .{ .view = view, .arena = out.arena.allocator() };
    const layers = try f.arena.alloc(rnnt.Layer, dec.layers);
    for (layers, &b.lstm) |*to, from| to.* = .{
        .input = .{ .weight = try f.matrix(from.input), .bias = try f.floats(from.bias) },
        .recurrent = try f.matrix(from.recurrent),
    };
    out.weights = .{
        .config = dec,
        .projector = try f.linear(b.projector),
        .embedding = try f.matrix(b.embedding),
        .layers = layers,
        .output = try f.linear(b.output),
        .head = try f.linear(b.head),
    };
    return out;
}

const Filler = struct {
    view: runtime.View,
    arena: Allocator,

    /// The last two dimensions as columns and rows; those before are 1.
    fn matrix(self: Filler, t: *const Tensor) FillError!cpu.Matrix {
        const d = t.dimensions;
        if (d.len < 2) return error.InvalidShape;
        for (d[0 .. d.len - 2]) |one| if (one != 1) return error.InvalidShape;
        return .{
            .encoding = t.encoding_id,
            .rows = std.math.cast(usize, d[d.len - 1]) orelse return error.Overflow,
            .columns = std.math.cast(usize, d[d.len - 2]) orelse return error.Overflow,
            .bytes = try self.view.bytes(t),
        };
    }

    /// An F32 tensor's values, borrowed where they are aligned.
    fn floats(self: Filler, t: *const Tensor) FillError![]const f32 {
        const bytes = try self.view.bytes(t);
        if (t.encoding_id != 0 or bytes.len != t.elements * 4) return error.InvalidShape;
        if (@intFromPtr(bytes.ptr) % @alignOf(f32) != 0) return self.view.vector(self.arena, t);
        return @as([*]const f32, @ptrCast(@alignCast(bytes.ptr)))[0 .. bytes.len / 4];
    }

    fn linear(self: Filler, l: Linear) FillError!encoder.Linear {
        return .{ .weight = try self.matrix(l.weight), .bias = try self.floats(l.bias) };
    }
    fn filter(self: Filler, l: Linear) FillError!encoder.Filter {
        return .{ .weight = try self.floats(l.weight), .bias = try self.floats(l.bias) };
    }
    fn norm(self: Filler, l: Linear) FillError!encoder.Norm {
        return .{ .weight = try self.floats(l.weight), .bias = try self.floats(l.bias) };
    }
};

/// A language prompt: a locale and its one-hot column.
pub const Prompt = struct { locale: []const u8, id: usize };

/// The prompt dictionary in file order, copied into `arena`: locales of
/// letters, digits, `-` and `_`, each once, ids below the prompt count.
pub fn readPrompts(arena: Allocator, doc: *const gguf.Document, directory: []const u8, limits: gguf.Limits) (Error || gguf.Error)![]Prompt {
    const locales = try binding.requireArray(doc, locales_key, .string);
    const indices = try binding.requireArray(doc, indices_key, .int32);
    if (locales.count == 0 or locales.count > max_prompts or indices.count != locales.count) return error.UnsupportedConfiguration;
    var names = try gguf.ArrayReader.init(locales, directory, limits);
    var ids = try gguf.ArrayReader.init(indices, directory, limits);
    const out = try arena.alloc(Prompt, @intCast(locales.count));
    for (out, 0..) |*p, i| {
        const name = (try names.nextString()) orelse return error.InvalidMetadata;
        const id = (try ids.nextInt32()) orelse return error.InvalidMetadata;
        if (name.len == 0 or name.len > 16 or id < 0 or id >= enc.prompts) return error.UnsupportedConfiguration;
        // Printed as they are, in JSON and to a terminal.
        for (name) |ch| if (!std.ascii.isAlphanumeric(ch) and ch != '-' and ch != '_') return error.UnsupportedConfiguration;
        for (out[0..i]) |other| if (std.mem.eql(u8, other.locale, name)) return error.UnsupportedConfiguration;
        p.* = .{ .locale = try arena.dupe(u8, name), .id = @intCast(id) };
    }
    return out;
}

/// The piece table from `tokenizer.ggml.tokens` and `token_type`: control
/// and unknown pieces (the blank, the language tags) are skipped in text.
pub fn readTable(gpa: Allocator, doc: *const gguf.Document, directory: []const u8, limits: gguf.Limits) (Error || gguf.Error || pieces.Error)!pieces.Table {
    const tokens = try binding.requireArray(doc, "tokenizer.ggml.tokens", .string);
    const types = try binding.requireArray(doc, "tokenizer.ggml.token_type", .int32);
    if (tokens.count != dec.vocab or types.count != dec.vocab) return error.UnsupportedConfiguration;
    const words = try gpa.alloc([]const u8, dec.vocab);
    defer gpa.free(words);
    const kinds = try gpa.alloc(pieces.Kind, dec.vocab);
    defer gpa.free(kinds);
    var word_reader = try gguf.ArrayReader.init(tokens, directory, limits);
    var type_reader = try gguf.ArrayReader.init(types, directory, limits);
    for (words, kinds) |*w, *k| {
        w.* = (try word_reader.nextString()) orelse return error.InvalidMetadata;
        k.* = switch ((try type_reader.nextInt32()) orelse return error.InvalidMetadata) {
            1 => .normal,
            2, 3 => .special,
            else => return error.UnsupportedConfiguration,
        };
    }
    return pieces.fromList(gpa, words, kinds, "\u{2581}", .{});
}

// ---- tests -----------------------------------------------------------------

/// The Q8_0 file's directory, without weights.
pub fn inventoryDocument(gpa: Allocator) !gguf.Document {
    return inventory.document(gpa, @embedFile("fixtures/nemotron-asr-q8_0.json"));
}

/// Writes a file that `bind` takes at `sub_path` of `dir`: the Q8_0 file's
/// metadata and tensor directory, its weights a hole, every piece empty (so
/// `readTable` refuses it), and `locales` as prompts 0, 1, ….
pub fn writeInventory(gpa: Allocator, io: std.Io, dir: std.Io.Dir, sub_path: []const u8, locales: []const []const u8) !void {
    const writer = @import("../core/formats/gguf_writer.zig");
    var doc = try inventoryDocument(gpa);
    defer doc.deinit();
    const arena = doc.storage.allocator();
    var entries: std.ArrayList(writer.Entry) = .empty;
    for (doc.metadata) |m| try entries.append(arena, .{ .key = m.key, .value = switch (m.value) {
        .unsigned => |n| .{ .uint32 = @intCast(n) },
        .float => |x| .{ .float32 = @floatCast(x) },
        .boolean => |b| .{ .boolean = b },
        .string => |s| .{ .string = s },
        .array => |a| switch (a.element_type) {
            .string => strings: {
                if (std.mem.eql(u8, m.key, locales_key)) break :strings .{ .strings = locales };
                const empty = try arena.alloc([]const u8, @intCast(a.count));
                @memset(empty, "");
                break :strings .{ .strings = empty };
            },
            .int32 => ints: {
                const prompts = std.mem.eql(u8, m.key, indices_key);
                const ints = try arena.alloc(i32, if (prompts) locales.len else @intCast(a.count));
                for (ints, 0..) |*n, i| n.* = if (a.values) |values| @intCast(values[i].signed) else if (prompts) @intCast(i) else 1;
                break :ints .{ .int32s = ints };
            },
            else => continue,
        },
        else => continue,
    } });
    const tensors = try arena.alloc(writer.Tensor, doc.tensors.len);
    for (tensors, doc.tensors) |*to, from| to.* = .{ .name = from.name, .dimensions = from.dimensions, .encoding = from.encoding_id };
    const head = try writer.directory(arena, entries.items, tensors);
    const file = try dir.createFile(io, sub_path, .{});
    defer file.close(io);
    try file.writePositionalAll(io, head.bytes, 0);
    try file.setLength(io, head.file_bytes);
}

test "the weights view the file's tensors at the configuration's shapes, in its encodings" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try writeInventory(gpa, io, tmp.dir, "m.gguf", &.{"auto"});
    const path = try tmp.dir.realPathFileAlloc(io, "m.gguf", gpa);
    defer gpa.free(path);
    var file = try runtime.Mapped.open(gpa, io, path);
    defer file.deinit(io);
    const b = try bind(gpa, &file.document);

    var e = try encoderWeights(gpa, file.view(), &b);
    defer e.deinit();
    const w = e.weights;
    try std.testing.expectEqual(enc.blocks, w.blocks.len);
    try std.testing.expectEqual(enc.channels * 9, w.conv_in.weight.len);
    for ([_]struct { cpu.Matrix, u32, usize, usize }{
        .{ w.pointwise[1].weight, 0, enc.channels, enc.channels },
        .{ w.linear.weight, 8, enc.hidden, enc.subWidth() },
        .{ w.blocks[0].ff1_in, 8, enc.ffn, enc.hidden },
        .{ w.blocks[1].ff2_out, 8, enc.hidden, enc.ffn },
        .{ w.blocks[23].relative, 8, enc.hidden, enc.hidden },
        .{ w.blocks[23].pointwise1, 1, 2 * enc.hidden, enc.hidden },
        .{ w.prompt_in.weight, 8, enc.prompt_hidden, enc.hidden + enc.prompts },
    }) |want| {
        try std.testing.expectEqual(want[1], want[0].encoding);
        try std.testing.expectEqual(want[2], want[0].rows);
        try std.testing.expectEqual(want[3], want[0].columns);
    }
    try std.testing.expectEqual(enc.hidden * enc.kernel, w.blocks[1].depthwise.len);
    try std.testing.expectEqual(enc.hidden, w.blocks[1].bias_u.len);
    // Borrowed, not copied.
    const at = @intFromPtr(w.blocks[1].depthwise.ptr) - @intFromPtr(file.directory().ptr);
    try std.testing.expectEqual(file.document.data_offset + b.blocks[1].depthwise.offset, at);

    var t = try transducerWeights(gpa, file.view(), &b);
    defer t.deinit();
    try std.testing.expectEqual(dec.layers, t.weights.layers.len);
    try std.testing.expectEqual(4 * dec.hidden, t.weights.layers[1].recurrent.rows);
    try std.testing.expectEqual(4 * dec.hidden, t.weights.layers[1].input.bias.?.len);
    try std.testing.expectEqual(dec.vocab, t.weights.embedding.rows);
    try std.testing.expectEqual(dec.vocab, t.weights.head.weight.rows);

    try @import("../alloc_check.zig").checkAll(gpa, struct {
        fn run(alloc: Allocator, view: runtime.View, bound: *const Binding) !void {
            var one = try encoderWeights(alloc, view, bound);
            defer one.deinit();
            var two = try transducerWeights(alloc, view, bound);
            defer two.deinit();
        }
    }.run, .{ file.view(), &b });
}

test "the binding frees its lookup on every allocation failure" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    try @import("../alloc_check.zig").checkAll(std.testing.allocator, struct {
        fn run(alloc: Allocator, d: *const gguf.Document) !void {
            _ = try bind(alloc, d);
        }
    }.run, .{&doc});
}

fn metadataEntry(doc: *gguf.Document, key: []const u8) *gguf.Metadata {
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, key)) return entry;
    unreachable;
}

fn tensorEntry(doc: *gguf.Document, name: []const u8) *Tensor {
    for (@constCast(doc.tensors)) |*t| if (std.mem.eql(u8, t.name, name)) return t;
    unreachable;
}

test "bind the Q8_0 file's inventory; every speech key is checked or read" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const b = try bind(std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 653), b.tensors);
    try std.testing.expectEqual(@as(u32, 8), b.blocks[0].q.encoding_id);
    try std.testing.expectEqual(@as(u32, 1), b.blocks[23].pointwise1.encoding_id);
    try std.testing.expectEqual(@as(u32, 0), b.blocks[23].depthwise.encoding_id);
    try std.testing.expectEqual(@as(u32, 8), b.embedding.encoding_id);
    try std.testing.expectEqual(@as(u32, 101), b.default_prompt);
    try std.testing.expect(b.bytes > 750_000_000 and b.bytes <= doc.file_bytes);
    for (doc.metadata) |entry| {
        if (!std.mem.startsWith(u8, entry.key, "stt.parakeet.") and !std.mem.startsWith(u8, entry.key, "stt.frontend.")) continue;
        for (facts) |fact| {
            if (std.mem.eql(u8, fact.key, entry.key)) break;
        } else if (!std.mem.eql(u8, entry.key, locales_key) and !std.mem.eql(u8, entry.key, indices_key) and !std.mem.eql(u8, entry.key, auto_key)) {
            std.debug.print("{s} is neither checked nor read\n", .{entry.key});
            return error.TestUnexpectedResult;
        }
    }
}

test "every fact refuses another value, by name" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const arena = doc.storage.allocator();
    for (facts) |fact| {
        const entry = metadataEntry(&doc, fact.key);
        const saved = entry.value;
        entry.value = switch (fact.want) {
            .uint => |n| .{ .unsigned = n + 1 },
            .float => |f| .{ .float = f.value * 2 + 1 },
            .boolean => |b| .{ .boolean = !b },
            .string => .{ .string = "other" },
            .ints => blk: {
                var array = saved.array;
                const values = try arena.dupe(gguf.Value, array.values.?);
                values[0] = .{ .signed = 99 };
                array.values = values;
                break :blk .{ .array = array };
            },
        };
        var refusal: Refusal = .{};
        try std.testing.expectError(error.UnsupportedConfiguration, bindDiagnosed(std.testing.allocator, &doc, &refusal));
        try std.testing.expectEqualStrings(fact.key, refusal.name().?);
        entry.value = saved;
    }
    const arch = metadataEntry(&doc, "general.architecture");
    arch.value = .{ .string = "cohere_v2" };
    try std.testing.expectError(error.UnsupportedArchitecture, bind(std.testing.allocator, &doc));
    arch.value = .{ .string = architecture };
    const auto = metadataEntry(&doc, auto_key);
    auto.value = .{ .unsigned = enc.prompts };
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    auto.value = .{ .unsigned = 101 };
    const tokens = metadataEntry(&doc, "tokenizer.ggml.tokens");
    tokens.value.array.count -= 1;
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    tokens.value.array.count += 1;
    _ = try bind(std.testing.allocator, &doc);
}

test "tensors: missing, misshapen, another encoding, extra, duplicated" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const gpa = std.testing.allocator;
    const q = tensorEntry(&doc, "enc.blocks.3.attn.linear_q.weight");
    const saved = q.*;
    q.name = "enc.blocks.3.attn.linear_query.weight";
    var refusal: Refusal = .{};
    try std.testing.expectError(error.MissingTensor, bindDiagnosed(gpa, &doc, &refusal));
    try std.testing.expectEqualStrings("enc.blocks.3.attn.linear_q.weight", refusal.name().?);
    q.* = saved;
    q.dimensions = &.{ enc.hidden, enc.ffn };
    try std.testing.expectError(error.InvalidTensorShape, bind(gpa, &doc));
    q.* = saved;
    q.encoding_id = 12; // Q4_K: no file of this repository's is validated in it
    try std.testing.expectError(error.UnsupportedTensorEncoding, bind(gpa, &doc));
    q.* = saved;
    const bias = tensorEntry(&doc, "pred.lstm.1.bias");
    bias.encoding_id = 1;
    try std.testing.expectError(error.UnsupportedTensorEncoding, bind(gpa, &doc));
    bias.encoding_id = 0;

    const old = doc.tensors;
    const extended = try doc.storage.allocator().alloc(Tensor, old.len + 1);
    @memcpy(extended[0..old.len], old);
    extended[old.len] = saved;
    extended[old.len].name = "enc.blocks.3.conv.bn.running_mean";
    doc.tensors = extended;
    try std.testing.expectError(error.UnexpectedTensor, bindDiagnosed(gpa, &doc, &refusal));
    try std.testing.expectEqual(null, refusal.name());
    extended[old.len].name = saved.name;
    try std.testing.expectError(error.DuplicateTensor, bind(gpa, &doc));
}

test "prompts: copied in file order; a repeated, unprintable or out-of-range one refused" {
    const writer = @import("../core/formats/gguf_writer.zig");
    const gpa = std.testing.allocator;
    const Case = struct { locales: []const []const u8, ids: []const i32, want: ?anyerror };
    for ([_]Case{
        .{ .locales = &.{ "en-US", "en", "auto" }, .ids = &.{ 0, 0, 101 }, .want = null },
        .{ .locales = &.{ "en", "en" }, .ids = &.{ 0, 1 }, .want = error.UnsupportedConfiguration },
        .{ .locales = &.{"e\x1b[0m"}, .ids = &.{0}, .want = error.UnsupportedConfiguration },
        .{ .locales = &.{"en"}, .ids = &.{128}, .want = error.UnsupportedConfiguration },
        .{ .locales = &.{"en"}, .ids = &.{-1}, .want = error.UnsupportedConfiguration },
        .{ .locales = &.{ "en", "de" }, .ids = &.{0}, .want = error.UnsupportedConfiguration },
    }) |case| {
        const image = try writer.directory(gpa, &.{
            .{ .key = locales_key, .value = .{ .strings = case.locales } },
            .{ .key = indices_key, .value = .{ .int32s = case.ids } },
        }, &.{});
        defer gpa.free(image.bytes);
        var reader: std.Io.Reader = .fixed(image.bytes);
        var doc = try gguf.parse(gpa, &reader, image.file_bytes, .{});
        defer doc.deinit();
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const got = readPrompts(arena.allocator(), &doc, image.bytes, .{});
        if (case.want) |err| {
            try std.testing.expectError(err, got);
            continue;
        }
        const prompts = try got;
        try std.testing.expectEqual(case.locales.len, prompts.len);
        try std.testing.expectEqualStrings("en", prompts[1].locale);
        try std.testing.expectEqual(@as(usize, 101), prompts[2].id);
    }
}
