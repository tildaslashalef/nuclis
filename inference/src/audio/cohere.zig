//! Cohere Transcribe 2.0 Nano's GGUF (`general.architecture = "cohere_v2"`,
//! transcribe.cpp's layout): the metadata checked against the one
//! configuration nuclis runs, and its 915 tensors bound by name, shape and
//! encoding. A Conformer encoder, a decoder that cross-attends to it, and
//! two timestamp heads; not a registry family, since it decodes text from
//! audio rather than continuing a prompt.
//!
//! `bind` reads only the parsed directory. The language and style
//! names are string arrays the parser keeps lazy, so `Names.read` takes
//! the directory image. Facts: docs/models/cohere-transcribe.md.
const std = @import("std");
const alloc_check = @import("../alloc_check.zig");
const gguf = @import("../formats/gguf.zig");
const registry = @import("../models/registry.zig");
const inventory = @import("../models/inventory.zig");
const Tensor = gguf.Tensor;
const Allocator = std.mem.Allocator;

pub const architecture = "cohere_v2";

pub const sample_rate = 16_000;
pub const mel_bins = 128;
pub const fft = 512;
pub const window = 400;
pub const hop = 160;

pub const encoder_layers = 24;
pub const encoder_width = 768;
pub const encoder_heads = 8;
pub const encoder_head_dim = 96;
pub const encoder_ff = 2304;
pub const conv_kernel = 9;
pub const subsampling_factor = 8;
pub const subsampling_channels = 256;
/// Mel bins left after three stride-2 halvings: 128 / 8.
pub const subsampled_bins = mel_bins / subsampling_factor;
/// The flattened subsampling row, channel-major: 256 × 16.
pub const subsampled_width = subsampling_channels * subsampled_bins;

pub const decoder_layers = 4;
pub const decoder_width = 1024;
pub const decoder_heads = 8;
pub const decoder_kv_heads = 4;
pub const decoder_head_dim = 128;
pub const decoder_ff = 3072;
pub const vocab_size = 16_384;

pub const rms_norm_eps: f32 = 2.44140625e-10;
pub const batch_norm_eps: f32 = 1e-5;
pub const rope_theta: f32 = 10_000;

/// The word timestamp (CTC) head reads this block's output, before the final norm.
pub const ctc_layer = 8;
pub const ctc_classes = 14_965;
pub const ctc_blank = ctc_classes - 1;
/// The word boundary head reads this block's output, with the mel frames.
pub const boundary_layer = 18;
pub const boundary_width = 256;
pub const boundary_kernel = 5;
pub const boundary_dilations = [_]u32{ 1, 2, 4, 8 };

pub const languages = 14;
pub const styles = 2;
pub const eos_token = 3;
/// Decoder tokens per chunk, the prompt's included.
pub const max_tokens = 512;
pub const prompt_prefix = [_]u32{ 13764, 7, 4, 5 };

pub const Error = registry.BindError;

/// The prompt's token ids, from the file.
pub const Prompt = struct {
    /// `stt.cohere_v2.prompt.language_token_ids`, in `Names.languages` order.
    language_ids: [languages]u32,
    /// `<|unklang|>`: the model detects the language.
    auto_language: u32,
    /// Verbatim then clean, in `Names.styles` order.
    style_ids: [styles]u32,
};

pub const FeedForward = struct {
    norm: *const Tensor,
    gate: *const Tensor,
    gate_bias: *const Tensor,
    up: *const Tensor,
    up_bias: *const Tensor,
    down: *const Tensor,
    down_bias: *const Tensor,
};

pub const EncoderBlock = struct {
    ff1: FeedForward,
    attn_norm: *const Tensor,
    q: *const Tensor,
    k: *const Tensor,
    v: *const Tensor,
    out: *const Tensor,
    out_bias: *const Tensor,
    q_norm: *const Tensor,
    k_norm: *const Tensor,
    conv_norm: *const Tensor,
    pointwise1: *const Tensor,
    pointwise1_bias: *const Tensor,
    depthwise: *const Tensor,
    depthwise_bias: *const Tensor,
    bn_weight: *const Tensor,
    bn_bias: *const Tensor,
    bn_mean: *const Tensor,
    bn_var: *const Tensor,
    pointwise2: *const Tensor,
    pointwise2_bias: *const Tensor,
    ff2: FeedForward,
};

/// The dw-striding subsampling: a full 3×3 convolution, then twice a
/// depthwise 3×3 and a pointwise convolution, all stride 2 but the pointwise.
pub const Subsampling = struct {
    conv0: *const Tensor,
    conv0_bias: *const Tensor,
    depthwise: [2]*const Tensor,
    depthwise_bias: [2]*const Tensor,
    pointwise: [2]*const Tensor,
    pointwise_bias: [2]*const Tensor,
    out: *const Tensor,
    out_bias: *const Tensor,
};

pub const DecoderLayer = struct {
    self_norm: *const Tensor,
    self_q: *const Tensor,
    self_k: *const Tensor,
    self_v: *const Tensor,
    self_out: *const Tensor,
    self_q_norm: *const Tensor,
    self_k_norm: *const Tensor,
    cross_norm: *const Tensor,
    cross_q: *const Tensor,
    cross_k: *const Tensor,
    cross_v: *const Tensor,
    cross_out: *const Tensor,
    cross_q_norm: *const Tensor,
    cross_k_norm: *const Tensor,
    ff_norm: *const Tensor,
    gate: *const Tensor,
    up: *const Tensor,
    down: *const Tensor,
};

pub const BoundaryBlock = struct {
    norm_weight: *const Tensor,
    norm_bias: *const Tensor,
    conv: *const Tensor,
    conv_bias: *const Tensor,
    pointwise: *const Tensor,
    pointwise_bias: *const Tensor,
};

pub const Boundary = struct {
    encoder_projection: *const Tensor,
    encoder_projection_bias: *const Tensor,
    subframes: *const Tensor,
    mel_projection: *const Tensor,
    mel_projection_bias: *const Tensor,
    blocks: [boundary_dilations.len]BoundaryBlock,
    classifier: *const Tensor,
    classifier_bias: *const Tensor,
};

/// Every tensor pointer borrows the Document; keep it alive for the binding.
pub const Binding = struct {
    subsampling: Subsampling,
    blocks: [encoder_layers]EncoderBlock,
    encoder_norm: *const Tensor,
    /// 768 → 1024, no bias: the encoder rows the cross-attention reads.
    projector: *const Tensor,
    /// The token embedding and the tied output head.
    embedding: *const Tensor,
    layers: [decoder_layers]DecoderLayer,
    decoder_norm: *const Tensor,
    ctc: *const Tensor,
    ctc_bias: *const Tensor,
    boundary: Boundary,
    /// The file's own filter bank and window: never an input, only bound.
    mel_filterbank: *const Tensor,
    window: *const Tensor,
    prompt: Prompt,
    tensors: u32,
    bytes: u64,
};

/// Matrix encodings the binding accepts: F32, F16, Q8_0, BF16.
pub fn matrixEncoding(id: u32) bool {
    return switch (id) {
        0, 1, 8, 30 => true,
        else => false,
    };
}

/// A metadata fact the forward pass depends on, and the value nuclis runs.
pub const Fact = struct {
    key: []const u8,
    want: Want,

    pub const Want = union(enum) {
        uint: u64,
        /// Compared within `tolerance` relative to `value` (absolute when `value` is
        /// zero): an F32 key holds the value rounded.
        float: struct { value: f64, tolerance: f64 = 1e-6 },
        boolean: bool,
        string: []const u8,
        ints: []const i64,
    };
};

pub const facts = [_]Fact{
    .{ .key = "stt.frontend.type", .want = .{ .string = "mel" } },
    .{ .key = "stt.frontend.num_mels", .want = .{ .uint = mel_bins } },
    .{ .key = "stt.frontend.sample_rate", .want = .{ .uint = sample_rate } },
    .{ .key = "stt.frontend.n_fft", .want = .{ .uint = fft } },
    .{ .key = "stt.frontend.win_length", .want = .{ .uint = window } },
    .{ .key = "stt.frontend.hop_length", .want = .{ .uint = hop } },
    .{ .key = "stt.frontend.window", .want = .{ .string = "hann" } },
    .{ .key = "stt.frontend.normalize", .want = .{ .string = "per_feature" } },
    .{ .key = "stt.frontend.pre_emphasis", .want = .{ .float = .{ .value = 0.97 } } },
    .{ .key = "stt.frontend.dither", .want = .{ .float = .{ .value = 0 } } },
    .{ .key = "stt.frontend.f_min", .want = .{ .float = .{ .value = 0 } } },
    .{ .key = "stt.frontend.f_max", .want = .{ .float = .{ .value = 8000 } } },
    .{ .key = "stt.frontend.pad_mode", .want = .{ .string = "constant" } },
    .{ .key = "stt.cohere_v2.frontend.log_zero_guard", .want = .{ .float = .{ .value = 0x1p-24 } } },
    .{ .key = "stt.cohere_v2.frontend.normalize_eps_f64", .want = .{ .float = .{ .value = 1e-5, .tolerance = 1e-12 } } },
    .{ .key = "stt.cohere_v2.frontend.mel_scale", .want = .{ .string = "slaney" } },
    .{ .key = "stt.cohere_v2.frontend.mel_norm", .want = .{ .string = "slaney" } },

    .{ .key = "stt.cohere_v2.encoder.n_layers", .want = .{ .uint = encoder_layers } },
    .{ .key = "stt.cohere_v2.encoder.d_model", .want = .{ .uint = encoder_width } },
    .{ .key = "stt.cohere_v2.encoder.n_heads", .want = .{ .uint = encoder_heads } },
    .{ .key = "stt.cohere_v2.encoder.head_dim", .want = .{ .uint = encoder_head_dim } },
    .{ .key = "stt.cohere_v2.encoder.d_ff", .want = .{ .uint = encoder_ff } },
    .{ .key = "stt.cohere_v2.encoder.ffn_act", .want = .{ .string = "swiglu_silu" } },
    .{ .key = "stt.cohere_v2.encoder.mlp_bias", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.encoder.ffn_residual_scale", .want = .{ .float = .{ .value = 0.5 } } },
    .{ .key = "stt.cohere_v2.encoder.norm", .want = .{ .string = "rms_norm" } },
    .{ .key = "stt.cohere_v2.encoder.rms_norm_eps_f64", .want = .{ .float = .{ .value = 2.44140625e-10, .tolerance = 1e-12 } } },
    .{ .key = "stt.cohere_v2.encoder.attention_bias", .want = .{ .boolean = false } },
    .{ .key = "stt.cohere_v2.encoder.attention_output_bias", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.encoder.qk_norm", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.encoder.rope_theta", .want = .{ .float = .{ .value = rope_theta } } },
    .{ .key = "stt.cohere_v2.encoder.rope_style", .want = .{ .string = "neox" } },
    .{ .key = "stt.cohere_v2.encoder.conv_kernel", .want = .{ .uint = conv_kernel } },
    .{ .key = "stt.cohere_v2.encoder.conv_bias", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.encoder.conv_act", .want = .{ .string = "silu" } },
    .{ .key = "stt.cohere_v2.encoder.conv_bn_eps_f64", .want = .{ .float = .{ .value = 1e-5, .tolerance = 1e-12 } } },
    .{ .key = "stt.cohere_v2.encoder.subsampling_factor", .want = .{ .uint = subsampling_factor } },
    .{ .key = "stt.cohere_v2.encoder.subsampling_channels", .want = .{ .uint = subsampling_channels } },
    .{ .key = "stt.cohere_v2.encoder.subsampling_kernel", .want = .{ .uint = 3 } },
    .{ .key = "stt.cohere_v2.encoder.subsampling_stride", .want = .{ .uint = 2 } },
    .{ .key = "stt.cohere_v2.encoder.subsampling_act", .want = .{ .string = "silu" } },
    .{ .key = "stt.cohere_v2.encoder.num_mel_bins", .want = .{ .uint = mel_bins } },

    .{ .key = "stt.cohere_v2.decoder.n_layers", .want = .{ .uint = decoder_layers } },
    .{ .key = "stt.cohere_v2.decoder.d_model", .want = .{ .uint = decoder_width } },
    .{ .key = "stt.cohere_v2.decoder.n_heads", .want = .{ .uint = decoder_heads } },
    .{ .key = "stt.cohere_v2.decoder.n_kv_heads", .want = .{ .uint = decoder_kv_heads } },
    .{ .key = "stt.cohere_v2.decoder.head_dim", .want = .{ .uint = decoder_head_dim } },
    .{ .key = "stt.cohere_v2.decoder.cross_n_heads", .want = .{ .uint = decoder_heads } },
    .{ .key = "stt.cohere_v2.decoder.d_ff", .want = .{ .uint = decoder_ff } },
    .{ .key = "stt.cohere_v2.decoder.ffn_act", .want = .{ .string = "swiglu_silu" } },
    .{ .key = "stt.cohere_v2.decoder.mlp_bias", .want = .{ .boolean = false } },
    .{ .key = "stt.cohere_v2.decoder.attention_bias", .want = .{ .boolean = false } },
    .{ .key = "stt.cohere_v2.decoder.qk_norm", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.decoder.rms_norm_eps_f64", .want = .{ .float = .{ .value = 2.44140625e-10, .tolerance = 1e-12 } } },
    .{ .key = "stt.cohere_v2.decoder.rope_theta", .want = .{ .float = .{ .value = rope_theta } } },
    .{ .key = "stt.cohere_v2.decoder.rope_style", .want = .{ .string = "neox" } },
    .{ .key = "stt.cohere_v2.decoder.encoder_d_model", .want = .{ .uint = encoder_width } },
    .{ .key = "stt.cohere_v2.decoder.tied_head", .want = .{ .boolean = true } },
    .{ .key = "stt.cohere_v2.decoder.vocab_size", .want = .{ .uint = vocab_size } },
    .{ .key = "stt.cohere_v2.decoder_start_token_id", .want = .{ .uint = prompt_prefix[0] } },
    .{ .key = "stt.cohere_v2.generation.max_length", .want = .{ .uint = max_tokens } },
    .{ .key = "stt.cohere_v2.generation.strategy", .want = .{ .string = "greedy" } },
    .{ .key = "stt.cohere_v2.prompt.prefix_token_ids", .want = .{ .ints = &.{ 13764, 7, 4, 5 } } },
    .{ .key = "stt.cohere_v2.prompt.default_transcript_style", .want = .{ .string = "verbatim" } },
    .{ .key = "tokenizer.ggml.eos_token_id", .want = .{ .uint = eos_token } },

    .{ .key = "stt.cohere_v2.chunk.max_audio_clip_s", .want = .{ .float = .{ .value = 35 } } },
    .{ .key = "stt.cohere_v2.chunk.overlap_s", .want = .{ .float = .{ .value = 5 } } },
    .{ .key = "stt.cohere_v2.chunk.energy_window_samples", .want = .{ .uint = 1600 } },

    .{ .key = "stt.cohere_v2.ts.ctc.layer", .want = .{ .uint = ctc_layer } },
    .{ .key = "stt.cohere_v2.ts.ctc.n_classes", .want = .{ .uint = ctc_classes } },
    .{ .key = "stt.cohere_v2.ctc.blank_id", .want = .{ .uint = ctc_blank } },
    .{ .key = "stt.cohere_v2.ctc.vocab_size", .want = .{ .uint = ctc_blank } },
    .{ .key = "stt.cohere_v2.ts.boundary.layer", .want = .{ .uint = boundary_layer } },
    .{ .key = "stt.cohere_v2.ts.boundary.hidden_size", .want = .{ .uint = boundary_width } },
    .{ .key = "stt.cohere_v2.ts.boundary.kernel_size", .want = .{ .uint = boundary_kernel } },
    .{ .key = "stt.cohere_v2.ts.boundary.dilations", .want = .{ .ints = &.{ 1, 2, 4, 8 } } },
    .{ .key = "stt.cohere_v2.ts.boundary.mel_proj_kernel", .want = .{ .uint = boundary_kernel } },
    .{ .key = "stt.cohere_v2.ts.boundary.group_norm_groups", .want = .{ .uint = 1 } },
    .{ .key = "stt.cohere_v2.ts.boundary.group_norm_eps_f64", .want = .{ .float = .{ .value = 1e-5, .tolerance = 1e-12 } } },
    .{ .key = "stt.cohere_v2.ts.boundary.act", .want = .{ .string = "gelu_erf" } },
    .{ .key = "stt.cohere_v2.ts.subsampling_factor", .want = .{ .uint = subsampling_factor } },
    .{ .key = "stt.cohere_v2.ts.window_frames", .want = .{ .uint = 48 } },
    .{ .key = "stt.cohere_v2.ts.penalty", .want = .{ .float = .{ .value = 0.05 } } },
    .{ .key = "stt.cohere_v2.ts.min_duration_frames", .want = .{ .uint = 6 } },
};

/// Lazy arrays whose element type and length the binding checks; their
/// contents are read from the directory image when the model opens.
const ArrayFact = struct { key: []const u8, element: gguf.Type, count: u64 };

const array_facts = [_]ArrayFact{
    .{ .key = "stt.cohere_v2.prompt.languages", .element = .string, .count = languages },
    .{ .key = "stt.cohere_v2.prompt.transcript_styles", .element = .string, .count = styles },
    .{ .key = "tokenizer.ggml.tokens", .element = .string, .count = vocab_size },
    .{ .key = "tokenizer.ggml.token_type", .element = .int32, .count = vocab_size },
    .{ .key = "stt.cohere_v2.ctc.vocab", .element = .string, .count = ctc_blank },
    .{ .key = "stt.cohere_v2.ctc.token_to_label", .element = .int32, .count = vocab_size },
};

/// Checks every fact and binds the 915 tensors.
pub fn bind(gpa: Allocator, doc: *const gguf.Document) Error!Binding {
    const arch = doc.string("general.architecture") orelse return error.MissingMetadata;
    if (!std.mem.eql(u8, arch, architecture)) return error.UnsupportedArchitecture;
    for (facts) |fact| try check(doc, fact);
    for (array_facts) |fact| {
        const array = try requireArray(doc, fact.key, fact.element);
        if (array.count != fact.count) return error.UnsupportedConfiguration;
    }
    const no_space = try requireArray(doc, "stt.cohere_v2.no_space_languages", .string);
    if (no_space.count > languages) return error.UnsupportedConfiguration;
    const prompt = try readPrompt(doc);

    var lookup: std.StringHashMapUnmanaged(*const Tensor) = .empty;
    defer lookup.deinit(gpa);
    try lookup.ensureTotalCapacity(gpa, std.math.cast(u32, doc.tensors.len) orelse return error.Overflow);
    for (doc.tensors) |*t| {
        const slot = lookup.getOrPutAssumeCapacity(t.name);
        if (slot.found_existing) return error.DuplicateTensor;
        slot.value_ptr.* = t;
    }
    var take: Taker = .{ .lookup = &lookup };

    const subsampling: Subsampling = .{
        .conv0 = try take.fp32("enc.pre_encode.conv.0.weight", &.{ 3, 3, 1, subsampling_channels }),
        .conv0_bias = try take.fp32("enc.pre_encode.conv.0.bias", &.{subsampling_channels}),
        .depthwise = .{
            try take.fp32("enc.pre_encode.conv.2.weight", &.{ 3, 3, 1, subsampling_channels }),
            try take.fp32("enc.pre_encode.conv.5.weight", &.{ 3, 3, 1, subsampling_channels }),
        },
        .depthwise_bias = .{
            try take.fp32("enc.pre_encode.conv.2.bias", &.{subsampling_channels}),
            try take.fp32("enc.pre_encode.conv.5.bias", &.{subsampling_channels}),
        },
        .pointwise = .{
            try take.fp32("enc.pre_encode.conv.3.weight", &.{ 1, 1, subsampling_channels, subsampling_channels }),
            try take.fp32("enc.pre_encode.conv.6.weight", &.{ 1, 1, subsampling_channels, subsampling_channels }),
        },
        .pointwise_bias = .{
            try take.fp32("enc.pre_encode.conv.3.bias", &.{subsampling_channels}),
            try take.fp32("enc.pre_encode.conv.6.bias", &.{subsampling_channels}),
        },
        .out = try take.matrix("enc.pre_encode.out.weight", subsampled_width, encoder_width),
        .out_bias = try take.fp32("enc.pre_encode.out.bias", &.{encoder_width}),
    };

    var blocks: [encoder_layers]EncoderBlock = undefined;
    for (&blocks, 0..) |*b, i| {
        take.layer = i;
        b.* = .{
            .ff1 = try take.feedForward("ff1", "norm_ff1"),
            .attn_norm = try take.fp32("enc.blocks.{d}.norm_attn.weight", &.{encoder_width}),
            .q = try take.matrix("enc.blocks.{d}.attn.linear_q.weight", encoder_width, encoder_width),
            .k = try take.matrix("enc.blocks.{d}.attn.linear_k.weight", encoder_width, encoder_width),
            .v = try take.matrix("enc.blocks.{d}.attn.linear_v.weight", encoder_width, encoder_width),
            .out = try take.matrix("enc.blocks.{d}.attn.linear_out.weight", encoder_width, encoder_width),
            .out_bias = try take.fp32("enc.blocks.{d}.attn.linear_out.bias", &.{encoder_width}),
            .q_norm = try take.fp32("enc.blocks.{d}.attn.q_norm.weight", &.{encoder_head_dim}),
            .k_norm = try take.fp32("enc.blocks.{d}.attn.k_norm.weight", &.{encoder_head_dim}),
            .conv_norm = try take.fp32("enc.blocks.{d}.norm_conv.weight", &.{encoder_width}),
            .pointwise1 = try take.matrix("enc.blocks.{d}.conv.pointwise1.weight", encoder_width, 2 * encoder_width),
            .pointwise1_bias = try take.fp32("enc.blocks.{d}.conv.pointwise1.bias", &.{2 * encoder_width}),
            .depthwise = try take.fp32("enc.blocks.{d}.conv.depthwise.weight", &.{ conv_kernel, 1, encoder_width }),
            .depthwise_bias = try take.fp32("enc.blocks.{d}.conv.depthwise.bias", &.{encoder_width}),
            .bn_weight = try take.fp32("enc.blocks.{d}.conv.bn.weight", &.{encoder_width}),
            .bn_bias = try take.fp32("enc.blocks.{d}.conv.bn.bias", &.{encoder_width}),
            .bn_mean = try take.fp32("enc.blocks.{d}.conv.bn.running_mean", &.{encoder_width}),
            .bn_var = try take.fp32("enc.blocks.{d}.conv.bn.running_var", &.{encoder_width}),
            .pointwise2 = try take.matrix("enc.blocks.{d}.conv.pointwise2.weight", encoder_width, encoder_width),
            .pointwise2_bias = try take.fp32("enc.blocks.{d}.conv.pointwise2.bias", &.{encoder_width}),
            .ff2 = try take.feedForward("ff2", "norm_ff2"),
        };
    }
    const encoder_norm = try take.fp32("enc.final_norm.weight", &.{encoder_width});
    const projector = try take.matrix("enc_dec_proj.weight", encoder_width, decoder_width);
    const embedding = try take.matrix("dec.embed.token.weight", decoder_width, vocab_size);

    const kv_width = decoder_kv_heads * decoder_head_dim;
    var layers: [decoder_layers]DecoderLayer = undefined;
    for (&layers, 0..) |*l, i| {
        take.layer = i;
        l.* = .{
            .self_norm = try take.fp32("dec.blocks.{d}.norm_self.weight", &.{decoder_width}),
            .self_q = try take.matrix("dec.blocks.{d}.self_attn.q.weight", decoder_width, decoder_width),
            .self_k = try take.matrix("dec.blocks.{d}.self_attn.k.weight", decoder_width, kv_width),
            .self_v = try take.matrix("dec.blocks.{d}.self_attn.v.weight", decoder_width, kv_width),
            .self_out = try take.matrix("dec.blocks.{d}.self_attn.out.weight", decoder_width, decoder_width),
            .self_q_norm = try take.fp32("dec.blocks.{d}.self_attn.q_norm.weight", &.{decoder_head_dim}),
            .self_k_norm = try take.fp32("dec.blocks.{d}.self_attn.k_norm.weight", &.{decoder_head_dim}),
            .cross_norm = try take.fp32("dec.blocks.{d}.norm_cross.weight", &.{decoder_width}),
            .cross_q = try take.matrix("dec.blocks.{d}.cross_attn.q.weight", decoder_width, decoder_width),
            .cross_k = try take.matrix("dec.blocks.{d}.cross_attn.k.weight", decoder_width, decoder_width),
            .cross_v = try take.matrix("dec.blocks.{d}.cross_attn.v.weight", decoder_width, decoder_width),
            .cross_out = try take.matrix("dec.blocks.{d}.cross_attn.out.weight", decoder_width, decoder_width),
            .cross_q_norm = try take.fp32("dec.blocks.{d}.cross_attn.q_norm.weight", &.{decoder_head_dim}),
            .cross_k_norm = try take.fp32("dec.blocks.{d}.cross_attn.k_norm.weight", &.{decoder_head_dim}),
            .ff_norm = try take.fp32("dec.blocks.{d}.norm_ff.weight", &.{decoder_width}),
            .gate = try take.matrix("dec.blocks.{d}.ffn.gate_proj.weight", decoder_width, decoder_ff),
            .up = try take.matrix("dec.blocks.{d}.ffn.up_proj.weight", decoder_width, decoder_ff),
            .down = try take.matrix("dec.blocks.{d}.ffn.down_proj.weight", decoder_ff, decoder_width),
        };
    }
    const decoder_norm = try take.fp32("dec.final_norm.weight", &.{decoder_width});

    const ctc = try take.fp32("ts.ctc.weight", &.{ encoder_width, ctc_classes });
    const ctc_bias = try take.fp32("ts.ctc.bias", &.{ctc_classes});
    var boundary_blocks: [boundary_dilations.len]BoundaryBlock = undefined;
    for (&boundary_blocks, 0..) |*b, i| {
        take.layer = i;
        b.* = .{
            .norm_weight = try take.fp32("ts.boundary.blocks.{d}.norm.weight", &.{boundary_width}),
            .norm_bias = try take.fp32("ts.boundary.blocks.{d}.norm.bias", &.{boundary_width}),
            .conv = try take.fp32("ts.boundary.blocks.{d}.conv.weight", &.{ boundary_kernel, boundary_width, boundary_width }),
            .conv_bias = try take.fp32("ts.boundary.blocks.{d}.conv.bias", &.{boundary_width}),
            .pointwise = try take.fp32("ts.boundary.blocks.{d}.pw.weight", &.{ boundary_width, boundary_width }),
            .pointwise_bias = try take.fp32("ts.boundary.blocks.{d}.pw.bias", &.{boundary_width}),
        };
    }
    const boundary: Boundary = .{
        .encoder_projection = try take.fp32("ts.boundary.enc_proj.weight", &.{ encoder_width, boundary_width }),
        .encoder_projection_bias = try take.fp32("ts.boundary.enc_proj.bias", &.{boundary_width}),
        .subframes = try take.fp32("ts.boundary.subframe_emb", &.{ boundary_width, subsampling_factor }),
        .mel_projection = try take.fp32("ts.boundary.mel_proj.weight", &.{ boundary_kernel, mel_bins, boundary_width }),
        .mel_projection_bias = try take.fp32("ts.boundary.mel_proj.bias", &.{boundary_width}),
        .blocks = boundary_blocks,
        .classifier = try take.fp32("ts.boundary.classifier.weight", &.{ boundary_width, 2 }),
        .classifier_bias = try take.fp32("ts.boundary.classifier.bias", &.{2}),
    };
    const mel_filterbank = try take.fp32("frontend.mel_filterbank", &.{ fft / 2 + 1, mel_bins });
    const window_tensor = try take.fp32("frontend.window", &.{window});

    if (take.count != doc.tensors.len) return error.UnexpectedTensor;
    return .{
        .subsampling = subsampling,
        .blocks = blocks,
        .encoder_norm = encoder_norm,
        .projector = projector,
        .embedding = embedding,
        .layers = layers,
        .decoder_norm = decoder_norm,
        .ctc = ctc,
        .ctc_bias = ctc_bias,
        .boundary = boundary,
        .mel_filterbank = mel_filterbank,
        .window = window_tensor,
        .prompt = prompt,
        .tensors = take.count,
        .bytes = take.bytes,
    };
}

/// The names behind the prompt's ids, borrowed from the directory image
/// (file offset zero, tensor data excluded).
pub const Names = struct {
    /// Language codes (`en`, `ja`), in `Prompt.language_ids` order.
    languages: [languages][]const u8,
    /// `verbatim`, `clean`: `Prompt.style_ids` order.
    styles: [styles][]const u8,
    /// Languages whose chunks join without a space; at most `languages`.
    no_space: [languages][]const u8,
    no_space_count: usize,

    pub fn read(doc: *const gguf.Document, directory: []const u8, limits: gguf.Limits) (Error || gguf.Error)!Names {
        var names: Names = undefined;
        try readStrings(doc, directory, limits, "stt.cohere_v2.prompt.languages", &names.languages);
        try readStrings(doc, directory, limits, "stt.cohere_v2.prompt.transcript_styles", &names.styles);
        if (!std.mem.eql(u8, names.styles[0], "verbatim") or !std.mem.eql(u8, names.styles[1], "clean"))
            return error.UnsupportedConfiguration;
        const no_space = try requireArray(doc, "stt.cohere_v2.no_space_languages", .string);
        if (no_space.count > languages) return error.UnsupportedConfiguration;
        names.no_space_count = @intCast(no_space.count);
        try readStrings(doc, directory, limits, "stt.cohere_v2.no_space_languages", names.no_space[0..names.no_space_count]);
        for (names.languages, 0..) |a, i| {
            if (a.len == 0 or a.len > 8) return error.UnsupportedConfiguration;
            // Printed as they are, in JSON and to a terminal.
            for (a) |c| if (!std.ascii.isAlphabetic(c)) return error.UnsupportedConfiguration;
            for (names.languages[i + 1 ..]) |b| if (std.mem.eql(u8, a, b)) return error.UnsupportedConfiguration;
        }
        for (names.no_space[0..names.no_space_count]) |code| {
            if (names.language(code) == null) return error.UnsupportedConfiguration;
        }
        return names;
    }

    /// The index of a language code in `languages`, if the model has it.
    pub fn language(self: *const Names, code: []const u8) ?usize {
        for (self.languages, 0..) |l, i| if (std.mem.eql(u8, l, code)) return i;
        return null;
    }

    pub fn spaced(self: *const Names, code: []const u8) bool {
        for (self.no_space[0..self.no_space_count]) |l| if (std.mem.eql(u8, l, code)) return false;
        return true;
    }
};

fn readStrings(doc: *const gguf.Document, directory: []const u8, limits: gguf.Limits, key: []const u8, out: [][]const u8) (Error || gguf.Error)!void {
    const array = try requireArray(doc, key, .string);
    if (array.count != out.len) return error.UnsupportedConfiguration;
    var reader = try gguf.ArrayReader.init(array, directory, limits);
    for (out) |*s| s.* = (try reader.nextString()) orelse return error.InvalidMetadata;
}

fn readPrompt(doc: *const gguf.Document) Error!Prompt {
    var prompt: Prompt = undefined;
    try readIds(doc, "stt.cohere_v2.prompt.language_token_ids", &prompt.language_ids);
    try readIds(doc, "stt.cohere_v2.prompt.transcript_style_token_ids", &prompt.style_ids);
    const auto = try uint(doc, "stt.cohere_v2.prompt.auto_language_token_id");
    if (auto >= vocab_size) return error.UnsupportedConfiguration;
    prompt.auto_language = @intCast(auto);
    for (prompt.language_ids, 0..) |id, i| {
        if (id == prompt.auto_language) return error.UnsupportedConfiguration;
        for (prompt.language_ids[i + 1 ..]) |other| if (id == other) return error.UnsupportedConfiguration;
    }
    if (prompt.style_ids[0] == prompt.style_ids[1]) return error.UnsupportedConfiguration;
    return prompt;
}

fn readIds(doc: *const gguf.Document, key: []const u8, out: []u32) Error!void {
    const array = try requireArray(doc, key, .int32);
    const values = array.values orelse return error.InvalidMetadata;
    if (array.count != out.len or values.len != out.len) return error.UnsupportedConfiguration;
    for (out, values) |*id, v| {
        const n = switch (v) {
            .signed => |n| n,
            .unsigned => |n| std.math.cast(i64, n) orelse return error.InvalidMetadata,
            else => return error.InvalidMetadata,
        };
        if (n < 0 or n >= vocab_size) return error.UnsupportedConfiguration;
        id.* = @intCast(n);
    }
}

fn check(doc: *const gguf.Document, fact: Fact) Error!void {
    switch (fact.want) {
        .uint => |want| if (try uint(doc, fact.key) != want) return error.UnsupportedConfiguration,
        .float => |want| {
            const got = try float(doc, fact.key);
            // Relative to the value; a zero is compared within the tolerance itself.
            const bound = if (want.value == 0) want.tolerance else want.tolerance * @abs(want.value);
            if (!(@abs(got - want.value) <= bound)) return error.UnsupportedConfiguration;
        },
        .boolean => |want| switch (doc.get(fact.key) orelse return error.MissingMetadata) {
            .boolean => |b| if (b != want) return error.UnsupportedConfiguration,
            else => return error.InvalidMetadata,
        },
        .string => |want| switch (doc.get(fact.key) orelse return error.MissingMetadata) {
            .string => |s| if (!std.mem.eql(u8, s, want)) return error.UnsupportedConfiguration,
            else => return error.InvalidMetadata,
        },
        .ints => |want| {
            const value = doc.get(fact.key) orelse return error.MissingMetadata;
            const array = switch (value) {
                .array => |a| a,
                else => return error.InvalidMetadata,
            };
            const values = array.values orelse return error.InvalidMetadata;
            if (values.len != want.len or array.count != want.len) return error.UnsupportedConfiguration;
            for (values, want) |v, w| switch (v) {
                .signed => |n| if (n != w) return error.UnsupportedConfiguration,
                .unsigned => |n| if (w < 0 or n != @as(u64, @intCast(w))) return error.UnsupportedConfiguration,
                else => return error.InvalidMetadata,
            };
        },
    }
}

fn uint(doc: *const gguf.Document, key: []const u8) Error!u64 {
    return switch (doc.get(key) orelse return error.MissingMetadata) {
        .unsigned => |n| n,
        .signed => |n| std.math.cast(u64, n) orelse error.InvalidMetadata,
        else => error.InvalidMetadata,
    };
}

fn float(doc: *const gguf.Document, key: []const u8) Error!f64 {
    return switch (doc.get(key) orelse return error.MissingMetadata) {
        .float => |f| f,
        .unsigned => |n| @floatFromInt(n),
        .signed => |n| @floatFromInt(n),
        else => error.InvalidMetadata,
    };
}

fn requireArray(doc: *const gguf.Document, key: []const u8, element: gguf.Type) Error!gguf.Array {
    const array = switch (doc.get(key) orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    if (array.element_type != element) return error.InvalidMetadata;
    return array;
}

/// Looks tensors up by name, counting what it takes; `{d}` in a name is `layer`.
const Taker = struct {
    lookup: *const std.StringHashMapUnmanaged(*const Tensor),
    layer: usize = 0,
    count: u32 = 0,
    bytes: u64 = 0,
    name_buf: [96]u8 = undefined,

    fn find(self: *Taker, comptime pattern: []const u8, shape: []const u64) Error!*const Tensor {
        // `{d}` becomes at most two digits: every layer index is below 100.
        comptime std.debug.assert(pattern.len + 2 <= @typeInfo(@FieldType(Taker, "name_buf")).array.len);
        const name = if (comptime std.mem.indexOf(u8, pattern, "{d}") != null)
            std.fmt.bufPrint(&self.name_buf, pattern, .{self.layer}) catch unreachable
        else
            pattern;
        const t = self.lookup.get(name) orelse return error.MissingTensor;
        if (!std.mem.eql(u64, t.dimensions, shape)) return error.InvalidTensorShape;
        self.count += 1;
        self.bytes += t.bytes;
        return t;
    }

    fn fp32(self: *Taker, comptime pattern: []const u8, shape: []const u64) Error!*const Tensor {
        const t = try self.find(pattern, shape);
        if (t.encoding_id != 0) return error.UnsupportedTensorEncoding;
        return t;
    }

    /// A matrix of `out` rows of `in` columns (GGUF order `[in, out]`).
    fn matrix(self: *Taker, comptime pattern: []const u8, in: u64, out: u64) Error!*const Tensor {
        const t = try self.find(pattern, &.{ in, out });
        if (!matrixEncoding(t.encoding_id)) return error.UnsupportedTensorEncoding;
        return t;
    }

    fn feedForward(self: *Taker, comptime ff: []const u8, comptime norm: []const u8) Error!FeedForward {
        const prefix = "enc.blocks.{d}.";
        return .{
            .norm = try self.fp32(prefix ++ norm ++ ".weight", &.{encoder_width}),
            .gate = try self.matrix(prefix ++ ff ++ ".gate_proj.weight", encoder_width, encoder_ff),
            .gate_bias = try self.fp32(prefix ++ ff ++ ".gate_proj.bias", &.{encoder_ff}),
            .up = try self.matrix(prefix ++ ff ++ ".up_proj.weight", encoder_width, encoder_ff),
            .up_bias = try self.fp32(prefix ++ ff ++ ".up_proj.bias", &.{encoder_ff}),
            .down = try self.matrix(prefix ++ ff ++ ".down_proj.weight", encoder_ff, encoder_width),
            .down_bias = try self.fp32(prefix ++ ff ++ ".down_proj.bias", &.{encoder_width}),
        };
    }
};

// ---- tests -----------------------------------------------------------------

/// The Q8_0 file's directory, without weights.
pub fn inventoryDocument(gpa: Allocator) !gguf.Document {
    return inventory.document(gpa, @embedFile("fixtures/cohere-transcribe-q8_0.json"));
}

fn metadataEntry(doc: *gguf.Document, key: []const u8) *gguf.Metadata {
    for (@constCast(doc.metadata)) |*entry| if (std.mem.eql(u8, entry.key, key)) return entry;
    unreachable;
}

fn tensorEntry(doc: *gguf.Document, name: []const u8) *Tensor {
    for (@constCast(doc.tensors)) |*t| if (std.mem.eql(u8, t.name, name)) return t;
    unreachable;
}

test "bind the Q8_0 file's inventory" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const b = try bind(std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 915), b.tensors);
    try std.testing.expectEqual(@as(u32, 8), b.blocks[0].q.encoding_id);
    try std.testing.expectEqual(@as(u32, 8), b.embedding.encoding_id);
    try std.testing.expectEqual(@as(u32, 0), b.blocks[23].depthwise.encoding_id);
    try std.testing.expectEqual(@as(u32, 0), b.ctc.encoding_id);
    try std.testing.expectEqualSlices(u32, &.{ 28, 76, 77, 62, 169, 69, 97, 98, 110, 60, 148, 149, 194, 50 }, &b.prompt.language_ids);
    try std.testing.expectEqual(@as(u32, 21), b.prompt.auto_language);
    try std.testing.expectEqualSlices(u32, &.{ 221, 222 }, &b.prompt.style_ids);
    // The matrices are 526.5 MB of the file's 527.8 MB with the heads and norms.
    try std.testing.expect(b.bytes > 520_000_000 and b.bytes < doc.file_bytes);
}

test "every fact rejects another value" {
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
        _ = bind(std.testing.allocator, &doc) catch |err| {
            std.testing.expectEqual(error.UnsupportedConfiguration, err) catch |e| {
                std.debug.print("fact {s}\n", .{fact.key});
                return e;
            };
            entry.value = saved;
            continue;
        };
        std.debug.print("fact {s} accepted another value\n", .{fact.key});
        return error.TestUnexpectedResult;
    }
    _ = try bind(std.testing.allocator, &doc);
}

test "a float fact rejects a near value and a zero" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    for (facts) |fact| {
        const want = switch (fact.want) {
            .float => |f| f,
            else => continue,
        };
        const entry = metadataEntry(&doc, fact.key);
        const saved = entry.value;
        const near = if (want.value == 0) 1e-3 else want.value * (1 + 1e-3);
        for ([_]f64{ near, if (want.value == 0) -1e-3 else 0 }) |bad| {
            entry.value = .{ .float = bad };
            std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc)) catch |e| {
                std.debug.print("fact {s} accepted {d}\n", .{ fact.key, bad });
                return e;
            };
        }
        entry.value = saved;
    }
    _ = try bind(std.testing.allocator, &doc);
}

test "metadata of the wrong kind, a missing key, another architecture, the arrays" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();

    const arch = metadataEntry(&doc, "general.architecture");
    arch.value = .{ .string = "cohere_v1" };
    try std.testing.expectError(error.UnsupportedArchitecture, bind(std.testing.allocator, &doc));
    arch.value = .{ .string = architecture };

    const layers_entry = metadataEntry(&doc, "stt.cohere_v2.encoder.n_layers");
    layers_entry.value = .{ .string = "24" };
    try std.testing.expectError(error.InvalidMetadata, bind(std.testing.allocator, &doc));
    layers_entry.value = .{ .unsigned = encoder_layers };
    layers_entry.key = "stt.cohere_v2.encoder.layers";
    try std.testing.expectError(error.MissingMetadata, bind(std.testing.allocator, &doc));
    layers_entry.key = "stt.cohere_v2.encoder.n_layers";

    const tokens = metadataEntry(&doc, "tokenizer.ggml.tokens");
    tokens.value.array.count = vocab_size + 1;
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    tokens.value.array.count = vocab_size;
    tokens.value.array.element_type = .int32;
    try std.testing.expectError(error.InvalidMetadata, bind(std.testing.allocator, &doc));
    tokens.value.array.element_type = .string;

    const ids = metadataEntry(&doc, "stt.cohere_v2.prompt.language_token_ids");
    const saved_ids = ids.value;
    const doubled = try doc.storage.allocator().dupe(gguf.Value, saved_ids.array.values.?);
    doubled[1] = doubled[0];
    ids.value.array.values = doubled;
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    doubled[1] = .{ .signed = vocab_size };
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    ids.value = saved_ids;

    const auto = metadataEntry(&doc, "stt.cohere_v2.prompt.auto_language_token_id");
    auto.value = .{ .unsigned = 28 };
    try std.testing.expectError(error.UnsupportedConfiguration, bind(std.testing.allocator, &doc));
    auto.value = .{ .unsigned = 21 };

    _ = try bind(std.testing.allocator, &doc);
}

test "tensors: missing, misshapen, another encoding, extra, duplicated" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();

    const q = tensorEntry(&doc, "enc.blocks.3.attn.linear_q.weight");
    const saved = q.*;
    q.name = "enc.blocks.3.attn.linear_query.weight";
    try std.testing.expectError(error.MissingTensor, bind(std.testing.allocator, &doc));
    q.* = saved;
    q.dimensions = &.{ encoder_width, encoder_ff };
    try std.testing.expectError(error.InvalidTensorShape, bind(std.testing.allocator, &doc));
    q.* = saved;
    q.encoding_id = 12; // Q4_K: no file of this repository's is validated in it
    try std.testing.expectError(error.UnsupportedTensorEncoding, bind(std.testing.allocator, &doc));
    q.encoding_id = 30;
    _ = try bind(std.testing.allocator, &doc);
    q.* = saved;

    const norm = tensorEntry(&doc, "enc.blocks.3.norm_attn.weight");
    norm.encoding_id = 1;
    try std.testing.expectError(error.UnsupportedTensorEncoding, bind(std.testing.allocator, &doc));
    norm.encoding_id = 0;

    const old = doc.tensors;
    const extended = try doc.storage.allocator().alloc(Tensor, old.len + 1);
    @memcpy(extended[0..old.len], old);
    extended[old.len] = saved;
    extended[old.len].name = "enc.blocks.3.attn.extra.weight";
    doc.tensors = extended;
    try std.testing.expectError(error.UnexpectedTensor, bind(std.testing.allocator, &doc));
    extended[old.len].name = saved.name;
    try std.testing.expectError(error.DuplicateTensor, bind(std.testing.allocator, &doc));
}

fn namesFrom(langs: []const []const u8, style_names: []const []const u8, no_space: []const []const u8) !void {
    const writer = @import("../formats/gguf_writer.zig");
    const dir = try writer.directory(std.testing.allocator, &.{
        .{ .key = "stt.cohere_v2.prompt.languages", .value = .{ .strings = langs } },
        .{ .key = "stt.cohere_v2.prompt.transcript_styles", .value = .{ .strings = style_names } },
        .{ .key = "stt.cohere_v2.no_space_languages", .value = .{ .strings = no_space } },
    }, &.{});
    defer std.testing.allocator.free(dir.bytes);
    var reader: std.Io.Reader = .fixed(dir.bytes);
    var doc = try gguf.parse(std.testing.allocator, &reader, dir.file_bytes, .{});
    defer doc.deinit();
    const names = try Names.read(&doc, dir.bytes, .{});
    // The names borrow the image, so they are checked here, before it is freed.
    try std.testing.expectEqual(@as(?usize, 7), names.language("ja"));
    try std.testing.expect(!names.spaced("zh") and names.spaced("en"));
}

test "the language and style names come from the directory image" {
    const langs = [_][]const u8{ "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh" };
    const no_space = [_][]const u8{ "ja", "zh" };
    try namesFrom(&langs, &.{ "verbatim", "clean" }, &no_space);
    try std.testing.expectError(error.UnsupportedConfiguration, namesFrom(&langs, &.{ "clean", "verbatim" }, &no_space));
    try std.testing.expectError(error.UnsupportedConfiguration, namesFrom(&langs, &.{ "verbatim", "clean" }, &.{ "ja", "xx" }));
    var doubled = langs;
    doubled[1] = "ar";
    try std.testing.expectError(error.UnsupportedConfiguration, namesFrom(&doubled, &.{ "verbatim", "clean" }, &no_space));
    for ([_][]const u8{ "", "e\x1b", "e\"", "\xff\xfe", "en-US", "abcdefghi" }) |bad| {
        doubled[1] = bad;
        try std.testing.expectError(error.UnsupportedConfiguration, namesFrom(&doubled, &.{ "verbatim", "clean" }, &no_space));
    }
    try std.testing.expectError(error.UnsupportedConfiguration, namesFrom(langs[0..13], &.{ "verbatim", "clean" }, &no_space));
}

fn bindWith(alloc: Allocator, doc: *const gguf.Document) !void {
    _ = try bind(alloc, doc);
}

test "the binding frees its lookup on every allocation failure" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    try alloc_check.checkAll(std.testing.allocator, bindWith, .{&doc});
}
