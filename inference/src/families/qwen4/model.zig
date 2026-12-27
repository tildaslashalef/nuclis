//! The `qwen4exp` adapter: Qwen4 35B-A3B's metadata and its 912 named
//! tensors across a two-shard set. Forty text layers (Gated DeltaNet, and
//! Qwen Sparse Attention where `i mod 4 = 3`), each with two
//! hyper-connection reads over four residual streams and a 256-expert
//! mixture; the engram (a hashed n-gram table, alone in shard 2) at block
//! 1; block 40 is the MTP head. The forward pass and the file are in
//! docs/models/qwen4.md. The binding borrows the merged shard-set
//! document; the runtime reads every tensor through the set's `View`.
const std = @import("std");
const alloc_check = @import("../../alloc_check.zig");
const gguf = @import("../../core/formats/gguf.zig");
const models = @import("../../models/root.zig");
const cpu = @import("../../cpu/root.zig");
const session = @import("../../core/runtime/session.zig");
const Tensor = gguf.Tensor;
pub const VisionSpan = @import("../../vision/root.zig").Span;
const tiny_models = @import("build_options").tiny_models;

pub const architecture = "qwen4exp";
pub const profile = "qwen4_35b_a3b";

// The pinned configuration: the only one this adapter binds. `tiny_models`
// is the test-only build (docs/models/README.md § Tiny models): it swaps in
// the generated file's small shape, which keeps every relation below.
pub const layers = if (tiny_models) 8 else 40;
pub const blocks = layers + 1;
pub const mtp_block = layers;
/// The longest chain the prediction block proposes.
pub const max_draft_proposals = 7;
pub const hidden = if (tiny_models) 256 else 2048;
pub const streams = 4;
pub const residual = streams * hidden;
pub const hc_rank = if (tiny_models) 32 else 256;
pub const heads = if (tiny_models) 4 else 16;
pub const kv_heads = if (tiny_models) 1 else 2;
pub const head_size = if (tiny_models) 64 else 256;
pub const query_width = heads * head_size;
pub const kv_width = kv_heads * head_size;
pub const rope_dimensions = if (tiny_models) 16 else 64;
pub const rope_base: f32 = 1e7;
/// The three-axis sections, in rotated pairs: they cover `rope_dimensions`.
pub const rope_sections: [3]usize = if (tiny_models) .{ 3, 3, 2 } else .{ 11, 11, 10 };
pub const indexer_heads = if (tiny_models) 2 else 4;
pub const indexer_head_size = if (tiny_models) 32 else 128;
/// The selection budget in tokens: `top_k / compress_ratio` blocks.
pub const top_k = if (tiny_models) 16 else 2048;
pub const compress_ratio = 4;
pub const experts = if (tiny_models) 16 else 256;
pub const experts_used = if (tiny_models) 4 else 8;
pub const expert_feed_forward = if (tiny_models) 256 else 512;
pub const shared_feed_forward = expert_feed_forward;
pub const ssm_state = if (tiny_models) 32 else 128;
pub const ssm_groups = if (tiny_models) 4 else 16;
pub const ssm_value_heads = if (tiny_models) 8 else 32;
pub const ssm_inner = ssm_value_heads * ssm_state;
pub const ssm_conv = 4;
/// `attn_qkv_gate` rows: q | k | v | z.
pub const qkv_width = 2 * ssm_groups * ssm_state + ssm_inner;
pub const qkv_gate_width = qkv_width + ssm_inner;
pub const engram_layer = 1;
pub const engram_heads = cpu.engram.heads;
/// One gathered table row per engram head; `ple_key` and `ple_value` read
/// the heads' rows together (`engram_input`), the model width in the release.
pub const engram_width = if (tiny_models) 32 else 128;
pub const engram_input = engram_heads * engram_width;
/// The engram table's rows are a multiple of this, past the heads' sum.
pub const engram_row_alignment = 512;
pub const vocabulary = if (tiny_models) 1024 else 248320;
pub const context_length = 1048576;
pub const rms_epsilon: f32 = 1e-6;
/// `<|endoftext|>`, in the tiny build the generated tokenizer's.
pub const eos_segment = if (tiny_models) 270 else 248044;
pub const image_token = if (tiny_models) 282 else 248056;

comptime {
    std.debug.assert(rope_sections[0] + rope_sections[1] + rope_sections[2] == rope_dimensions / 2);
    std.debug.assert(ssm_value_heads % ssm_groups == 0 and top_k % compress_ratio == 0);
}

/// Whether text layer `il` is Qwen Sparse Attention rather than DeltaNet.
pub fn isAttention(il: usize) bool {
    return il % 4 == 3;
}

/// F32 (norms, router), F16 (the engram conv), Q8_0, Q4_K, Q5_K, Q6_K,
/// IQ4_NL (the two lookup tables), and BF16: the encodings the pinned set
/// stores.
pub fn executableEncoding(encoding_id: u32) bool {
    return switch (encoding_id) {
        0, 1, 8, 12, 13, 14, 20, 30 => true,
        else => false,
    };
}

pub const Summary = models.Summary;
const layer_kinds = [_]models.LayerKind{
    .{ .kind = "delta_net", .count = layers - layers / 4 },
    .{ .kind = "sparse_attention", .count = layers / 4 },
};

/// One hyper-connection read: `down` is `[residual → rank (+ streams)]`.
pub const Hyper = struct { norm: *const Tensor, down: *const Tensor, up: *const Tensor };
pub const DeltaNet = struct {
    qkv_gate: *const Tensor,
    beta_alpha: *const Tensor,
    a: *const Tensor,
    dt_bias: *const Tensor,
    conv: *const Tensor,
    norm: *const Tensor,
    output: *const Tensor,
};
pub const Indexer = struct { query: *const Tensor, key: *const Tensor, query_norm: *const Tensor, key_norm: *const Tensor };
pub const Attention = struct {
    /// Per head `[q (256) | gate (256)]`.
    query_gate: *const Tensor,
    key: *const Tensor,
    value: *const Tensor,
    output: *const Tensor,
    query_norm: *const Tensor,
    key_norm: *const Tensor,
    indexer: Indexer,
};
pub const Experts = struct {
    router: *const Tensor,
    shared_router: *const Tensor,
    gate: *const Tensor,
    up: *const Tensor,
    down: *const Tensor,
    shared_gate: *const Tensor,
    shared_up: *const Tensor,
    shared_down: *const Tensor,
};
pub const Layer = struct {
    attention_hc: Hyper,
    ffn_hc: Hyper,
    mixer: union(enum) { delta_net: DeltaNet, sparse_attention: Attention },
    experts: Experts,
};
pub const Engram = struct {
    key: *const Tensor,
    value: *const Tensor,
    norm_key: *const Tensor,
    norm_query: *const Tensor,
    norm_conv: *const Tensor,
    conv: *const Tensor,
};
pub const Mtp = struct {
    layer: Layer,
    eh_proj: *const Tensor,
    enorm: *const Tensor,
    hnorm: *const Tensor,
    head: Hyper,
};

/// All tensor pointers borrow the document; keep it alive as long.
pub const Binding = struct {
    token_embedding: *const Tensor,
    output: *const Tensor,
    output_hc: Hyper,
    layer_slots: [layers]Layer,
    engram: Engram,
    /// `per_layer_token_embd`, the second shard's only tensor.
    engram_table: *const Tensor,
    hash: cpu.engram.Hash,
    /// The prediction block, which the pinned file always carries.
    draft: ?Mtp,
    summary: Summary,

    pub fn layersOf(self: *const Binding) []const Layer {
        return &self.layer_slots;
    }
    /// A text layer, or the prediction block's at `mtp_block`.
    pub fn layerAt(self: *const Binding, il: usize) *const Layer {
        return if (il == mtp_block) &self.draft.?.layer else &self.layer_slots[il];
    }
};

pub const Error = models.BindError;

/// The registry entry (`models.table`).
pub const family = struct {
    pub const architecture = @import("model.zig").architecture;
    pub const executableEncoding = @import("model.zig").executableEncoding;
    pub const Binding = @import("model.zig").Binding;
    pub const bind = @import("model.zig").bind;
    pub const embedded_draft = true;
    pub const paged = @import("paged/root.zig");
    pub const Runtime = @import("cpu.zig").Runtime;
    pub const Plan = @import("gpu.zig").Plan;
};

const IntegerSetting = struct { key: []const u8, value: u64 };
const integer_settings = [_]IntegerSetting{
    .{ .key = "qwen4exp.block_count", .value = blocks },
    .{ .key = "qwen4exp.context_length", .value = context_length },
    .{ .key = "qwen4exp.embedding_length", .value = hidden },
    .{ .key = "qwen4exp.attention.head_count", .value = heads },
    .{ .key = "qwen4exp.attention.head_count_kv", .value = kv_heads },
    .{ .key = "qwen4exp.attention.key_length", .value = head_size },
    .{ .key = "qwen4exp.attention.value_length", .value = head_size },
    .{ .key = "qwen4exp.expert_count", .value = experts },
    .{ .key = "qwen4exp.expert_used_count", .value = experts_used },
    .{ .key = "qwen4exp.expert_feed_forward_length", .value = expert_feed_forward },
    .{ .key = "qwen4exp.expert_shared_feed_forward_length", .value = shared_feed_forward },
    .{ .key = "qwen4exp.nextn_predict_layers", .value = 1 },
    .{ .key = "qwen4exp.ssm.conv_kernel", .value = ssm_conv },
    .{ .key = "qwen4exp.ssm.state_size", .value = ssm_state },
    .{ .key = "qwen4exp.ssm.group_count", .value = ssm_groups },
    .{ .key = "qwen4exp.ssm.time_step_rank", .value = ssm_value_heads },
    .{ .key = "qwen4exp.ssm.inner_size", .value = ssm_inner },
    .{ .key = "qwen4exp.full_attention_interval", .value = 4 },
    .{ .key = "qwen4exp.rope.dimension_count", .value = rope_dimensions },
    .{ .key = "qwen4exp.hyper_connection.count", .value = streams },
    .{ .key = "qwen4exp.hyper_connection.low_rank", .value = hc_rank },
    .{ .key = "qwen4exp.attention.indexer.head_count", .value = indexer_heads },
    .{ .key = "qwen4exp.attention.indexer.key_length", .value = indexer_head_size },
    .{ .key = "qwen4exp.attention.indexer.top_k", .value = top_k },
    .{ .key = "qwen4exp.ple.ngram_size", .value = 3 },
    .{ .key = "qwen4exp.ple.heads_per_ngram", .value = cpu.engram.heads_per_ngram },
    .{ .key = "qwen4exp.ple.conv_kernel", .value = cpu.engram.conv_taps },
    .{ .key = "qwen4exp.ple.eos_token_id", .value = eos_segment },
    .{ .key = "qwen4exp.ple.image_token_id", .value = image_token },
    .{ .key = "qwen4exp.embedding_length_per_layer_input", .value = engram_width },
    .{ .key = "general.quantization_version", .value = 2 },
};
const FloatSetting = struct { key: []const u8, value: f32 };
const float_settings = [_]FloatSetting{
    .{ .key = "qwen4exp.rope.freq_base", .value = rope_base },
    .{ .key = "qwen4exp.attention.layer_norm_rms_epsilon", .value = rms_epsilon },
};
/// The array keys `validateMetadata` reads one by one.
const array_keys = [_][]const u8{
    "qwen4exp.rope.dimension_sections",
    "qwen4exp.attention.recurrent_layers",
    "qwen4exp.attention.compress_ratios",
    "qwen4exp.ple.layers",
    "qwen4exp.ple.layer_multipliers",
    "qwen4exp.ple.head_offsets",
    "qwen4exp.ple.head_vocab_sizes",
};

fn integer(value: gguf.Value) Error!u64 {
    return switch (value) {
        .unsigned => |n| n,
        .signed => |n| if (n < 0) error.InvalidMetadata else @intCast(n),
        .boolean => |b| @intFromBool(b),
        else => error.InvalidMetadata,
    };
}
/// A retained array's values, which must number `count`.
fn arrayOf(doc: *const gguf.Document, key: []const u8, count: usize) Error![]const gguf.Value {
    const array = switch (doc.get(key) orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    if (array.count != count) return error.UnsupportedConfiguration;
    return array.values orelse error.InvalidMetadata;
}

/// Validates every `qwen4exp.*` key and returns the engram hash's
/// constants, the only values the forward reads from metadata.
fn validateMetadata(doc: *const gguf.Document) Error!cpu.engram.Hash {
    const arch = doc.string("general.architecture") orelse return error.MissingMetadata;
    if (!std.mem.eql(u8, arch, architecture)) return error.UnsupportedArchitecture;
    for (integer_settings) |setting| {
        if (try integer(doc.get(setting.key) orelse return error.MissingMetadata) != setting.value) return error.UnsupportedConfiguration;
    }
    for (float_settings) |setting| switch (doc.get(setting.key) orelse return error.MissingMetadata) {
        .float => |value| if (@as(f32, @floatCast(value)) != setting.value) return error.UnsupportedConfiguration,
        else => return error.InvalidMetadata,
    };
    for (try arrayOf(doc, array_keys[0], 4), rope_sections ++ [1]usize{0}) |v, expected| {
        if (try integer(v) != expected) return error.UnsupportedConfiguration;
    }
    // Block 40, the MTP head, is sparse attention like the text layers'
    // every fourth.
    for (try arrayOf(doc, array_keys[1], blocks), 0..) |v, i| {
        const attention = i == mtp_block or isAttention(i);
        if (try integer(v) != @intFromBool(!attention)) return error.UnsupportedConfiguration;
    }
    for (try arrayOf(doc, array_keys[2], blocks), 0..) |v, i| {
        const attention = i == mtp_block or isAttention(i);
        if (try integer(v) != @as(u64, if (attention) compress_ratio else 0)) return error.UnsupportedConfiguration;
    }
    const ple_layers = try arrayOf(doc, array_keys[3], 1);
    if (try integer(ple_layers[0]) != engram_layer) return error.UnsupportedConfiguration;
    var hash: cpu.engram.Hash = .{ .multipliers = undefined, .offsets = undefined, .sizes = undefined, .eos = eos_segment };
    // A product of a token id and a multiplier must stay below 2^63.
    const max_multiplier = std.math.maxInt(i64) / vocabulary;
    for (&hash.multipliers, try arrayOf(doc, array_keys[4], 3)) |*m, v| {
        m.* = try integer(v);
        if (m.* == 0 or m.* > max_multiplier) return error.UnsupportedConfiguration;
    }
    var total: u64 = 0;
    for (&hash.offsets, &hash.sizes, try arrayOf(doc, array_keys[5], engram_heads), try arrayOf(doc, array_keys[6], engram_heads)) |*o, *s, offset, size| {
        o.* = try integer(offset);
        s.* = try integer(size);
        if (s.* == 0 or o.* != total) return error.UnsupportedConfiguration;
        total = std.math.add(u64, total, s.*) catch return error.UnsupportedConfiguration;
    }
    // The table's rows are `total` rounded up to the alignment, which must fit.
    if (total > std.math.maxInt(u64) - (engram_row_alignment - 1)) return error.UnsupportedConfiguration;
    const tokens = switch (doc.get("tokenizer.ggml.tokens") orelse return error.MissingMetadata) {
        .array => |a| a,
        else => return error.InvalidMetadata,
    };
    if (tokens.element_type != .string or tokens.count != vocabulary) return error.UnsupportedConfiguration;
    for (doc.metadata) |entry| {
        if (std.mem.startsWith(u8, entry.key, architecture ++ ".") and !knownKey(entry.key)) return error.UnsupportedConfiguration;
    }
    return hash;
}
fn knownKey(key: []const u8) bool {
    for (integer_settings) |s| if (std.mem.eql(u8, key, s.key)) return true;
    for (float_settings) |s| if (std.mem.eql(u8, key, s.key)) return true;
    for (array_keys) |k| if (std.mem.eql(u8, key, k)) return true;
    return false;
}

/// `f32`: F32 storage; `conv`: the engram's F16 taps; `matrix`: a matvec
/// encoding; `lookup`: a row-decoded table (the matrix encodings and IQ4_NL).
const Storage = enum { f32, conv, matrix, lookup };

const Binder = struct {
    remaining: std.StringHashMap(*const Tensor),
    tensors: u32 = 0,
    bytes: u64 = 0,

    fn take(self: *Binder, name: []const u8, dimensions: []const u64, storage: Storage) Error!*const Tensor {
        const entry = self.remaining.fetchRemove(name) orelse return error.MissingTensor;
        const tensor = entry.value;
        if (!std.mem.eql(u64, tensor.dimensions, dimensions)) return error.InvalidTensorShape;
        const supported = switch (storage) {
            .f32 => tensor.encoding_id == 0,
            .conv => tensor.encoding_id == 0 or tensor.encoding_id == 1,
            .matrix => executableEncoding(tensor.encoding_id) and tensor.encoding_id != 1 and tensor.encoding_id != 20,
            .lookup => executableEncoding(tensor.encoding_id) and tensor.encoding_id != 1,
        };
        if (!supported) return error.UnsupportedTensorEncoding;
        self.tensors += 1;
        self.bytes = try std.math.add(u64, self.bytes, tensor.bytes);
        return tensor;
    }
    fn weight(self: *Binder, index: usize, suffix: []const u8, dimensions: []const u64, storage: Storage) Error!*const Tensor {
        var name: [64]u8 = undefined;
        return self.take(std.fmt.bufPrint(&name, "blk.{d}.{s}", .{ index, suffix }) catch unreachable, dimensions, storage);
    }
    fn hyper(self: *Binder, index: usize, comptime part: []const u8) Error!Hyper {
        return .{
            .norm = try self.weight(index, "hc_" ++ part ++ "_norm.weight", &.{residual}, .f32),
            .down = try self.weight(index, "hc_" ++ part ++ "_down_inject.weight", &.{ residual, hc_rank + streams }, .matrix),
            .up = try self.weight(index, "hc_" ++ part ++ "_up.weight", &.{ hc_rank, residual }, .matrix),
        };
    }
    fn layer(self: *Binder, index: usize, attention: bool) Error!Layer {
        const d = hidden;
        return .{
            .attention_hc = try self.hyper(index, "attn"),
            .ffn_hc = try self.hyper(index, "ffn"),
            .mixer = if (attention) .{ .sparse_attention = .{
                .query_gate = try self.weight(index, "attn_q.weight", &.{ d, 2 * query_width }, .matrix),
                .key = try self.weight(index, "attn_k.weight", &.{ d, kv_width }, .matrix),
                .value = try self.weight(index, "attn_v.weight", &.{ d, kv_width }, .matrix),
                .output = try self.weight(index, "attn_output.weight", &.{ query_width, d }, .matrix),
                .query_norm = try self.weight(index, "attn_q_norm.weight", &.{head_size}, .f32),
                .key_norm = try self.weight(index, "attn_k_norm.weight", &.{head_size}, .f32),
                .indexer = .{
                    .query = try self.weight(index, "indexer.q_proj.weight", &.{ d, indexer_heads * indexer_head_size }, .matrix),
                    .key = try self.weight(index, "indexer.k_proj.weight", &.{ d, indexer_head_size }, .matrix),
                    .query_norm = try self.weight(index, "indexer.q_norm.weight", &.{indexer_head_size}, .f32),
                    .key_norm = try self.weight(index, "indexer.k_norm.weight", &.{indexer_head_size}, .f32),
                },
            } } else .{ .delta_net = .{
                .qkv_gate = try self.weight(index, "attn_qkv_gate.weight", &.{ d, qkv_gate_width }, .matrix),
                .beta_alpha = try self.weight(index, "ssm_beta_alpha.weight", &.{ d, 2 * ssm_value_heads }, .matrix),
                .a = try self.weight(index, "ssm_a", &.{ssm_value_heads}, .f32),
                .dt_bias = try self.weight(index, "ssm_dt.bias", &.{ssm_value_heads}, .f32),
                .conv = try self.weight(index, "ssm_conv1d.weight", &.{ ssm_conv, qkv_width }, .f32),
                .norm = try self.weight(index, "ssm_norm.weight", &.{ssm_state}, .f32),
                .output = try self.weight(index, "ssm_out.weight", &.{ ssm_inner, d }, .matrix),
            } },
            .experts = .{
                .router = try self.weight(index, "ffn_gate_inp.weight", &.{ d, experts }, .f32),
                .shared_router = try self.weight(index, "ffn_gate_inp_shexp.weight", &.{d}, .f32),
                .gate = try self.weight(index, "ffn_gate_exps.weight", &.{ d, expert_feed_forward, experts }, .matrix),
                .up = try self.weight(index, "ffn_up_exps.weight", &.{ d, expert_feed_forward, experts }, .matrix),
                .down = try self.weight(index, "ffn_down_exps.weight", &.{ expert_feed_forward, d, experts }, .matrix),
                .shared_gate = try self.weight(index, "ffn_gate_shexp.weight", &.{ d, shared_feed_forward }, .matrix),
                .shared_up = try self.weight(index, "ffn_up_shexp.weight", &.{ d, shared_feed_forward }, .matrix),
                .shared_down = try self.weight(index, "ffn_down_shexp.weight", &.{ shared_feed_forward, d }, .matrix),
            },
        };
    }
};

/// Validates the metadata and binds every tensor of the set by name, shape,
/// and encoding; an unclaimed tensor is `UnexpectedTensor`. Allocations are
/// temporary and freed before return; the result borrows `doc`.
pub fn bind(alloc: std.mem.Allocator, doc: *const gguf.Document) Error!Binding {
    const hash = try validateMetadata(doc);
    var binder: Binder = .{ .remaining = .init(alloc) };
    defer binder.remaining.deinit();
    for (doc.tensors) |*tensor| {
        if (try binder.remaining.fetchPut(tensor.name, tensor) != null) return error.DuplicateTensor;
    }
    var result: Binding = undefined;
    result.hash = hash;
    result.token_embedding = try binder.take("token_embd.weight", &.{ hidden, vocabulary }, .lookup);
    result.output = try binder.take("output.weight", &.{ hidden, vocabulary }, .matrix);
    result.output_hc = .{
        .norm = try binder.take("output_hc_norm.weight", &.{residual}, .f32),
        .down = try binder.take("output_hc_down.weight", &.{ residual, hc_rank }, .matrix),
        .up = try binder.take("output_hc_up.weight", &.{ hc_rank, residual }, .matrix),
    };
    const engram_rows = std.mem.alignForward(u64, hash.offsets[engram_heads - 1] + hash.sizes[engram_heads - 1], engram_row_alignment);
    result.engram_table = binder.take("per_layer_token_embd.weight", &.{ engram_width, engram_rows }, .lookup) catch |err| switch (err) {
        // A table of another row count disagrees with the hash's heads.
        error.InvalidTensorShape => return error.UnsupportedConfiguration,
        else => return err,
    };
    for (&result.layer_slots, 0..) |*slot, il| slot.* = try binder.layer(il, isAttention(il));
    const e = engram_layer;
    result.engram = .{
        .key = try binder.weight(e, "ple_key.weight", &.{ engram_input, residual }, .matrix),
        .value = try binder.weight(e, "ple_value.weight", &.{ engram_input, hidden }, .matrix),
        .norm_key = try binder.weight(e, "ple_norm_key.weight", &.{residual}, .f32),
        .norm_query = try binder.weight(e, "ple_norm_query.weight", &.{residual}, .f32),
        .norm_conv = try binder.weight(e, "ple_norm_conv.weight", &.{residual}, .f32),
        .conv = try binder.weight(e, "ple_conv1d.weight", &.{ cpu.engram.conv_taps, residual }, .conv),
    };
    const text_tensors = binder.tensors;
    const text_bytes = binder.bytes;
    const m = mtp_block;
    result.draft = .{
        .layer = try binder.layer(m, true),
        .eh_proj = try binder.weight(m, "nextn.eh_proj.weight", &.{ 2 * hidden, hidden }, .matrix),
        .enorm = try binder.weight(m, "nextn.enorm.weight", &.{hidden}, .f32),
        .hnorm = try binder.weight(m, "nextn.hnorm.weight", &.{residual}, .f32),
        .head = .{
            .norm = try binder.weight(m, "nextn.hc_head_norm.weight", &.{residual}, .f32),
            .down = try binder.weight(m, "nextn.hc_head_down.weight", &.{ residual, hc_rank }, .matrix),
            .up = try binder.weight(m, "nextn.hc_head_up.weight", &.{ hc_rank, residual }, .matrix),
        },
    };
    if (binder.remaining.count() != 0) return error.UnexpectedTensor;
    result.summary = .{
        .profile = profile,
        .decoder_layers = layers,
        .layer_kinds = &layer_kinds,
        .auxiliary_prediction_layers = 1,
        .text_tensors = text_tensors,
        .auxiliary_tensors = binder.tensors - text_tensors,
        .text_tensor_bytes = text_bytes,
        .auxiliary_tensor_bytes = binder.bytes - text_bytes,
        .inference_available = true,
        .metal_available = false,
    };
    return result;
}

/// The pinned set's directory inventory (`fixtures/qwen4.json`) hydrated to
/// a merged Document with no weights.
pub fn inventoryDocument(gpa: std.mem.Allocator) !gguf.Document {
    return @import("../../models/inventory.zig").document(gpa, @embedFile("fixtures/qwen4.json"));
}

/// The feature floats a prompt of `tokens` rows with `spans` takes: the
/// model width for every image row.
pub fn spanFloats(tokens: usize, spans: []const VisionSpan) error{InvalidShape}!usize {
    try models.checkSpans(tokens, spans);
    var rows: usize = 0;
    for (spans) |sp| {
        if (sp.width_tokens == 0 or sp.width_tokens * sp.height_tokens != sp.count) return error.InvalidShape;
        rows += sp.count;
    }
    return rows * hidden;
}

/// The feature row of prompt row `row`, or null for a text row. `features`
/// holds the spans' rows in order (`spanFloats` of them).
pub fn featureRow(spans: []const VisionSpan, features: []const f32, row: usize) ?[]const f32 {
    var first: usize = 0;
    for (spans) |sp| {
        if (row < sp.start) return null;
        if (row < sp.start + sp.count) return features[(first + row - sp.start) * hidden ..][0..hidden];
        first += sp.count;
    }
    return null;
}

/// Registers a prompt's image spans at the session's position, before any
/// of its rows; on an error the session holds the spans it held.
pub fn addSpans(state: *session.Session, spans: []const VisionSpan) !void {
    if (state.status != .ready) return error.SessionNotReady;
    const held = state.span_count;
    errdefer state.span_count = held;
    for (spans) |sp| try state.addSpan(.{ .row = state.position + sp.start, .count = sp.count, .advance = @max(sp.width_tokens, sp.height_tokens), .columns = sp.width_tokens });
}

test "image rows take the projector's rows in order, and a bad span is refused" {
    const spans = [_]VisionSpan{ .{ .start = 1, .count = 4, .width_tokens = 2, .height_tokens = 2 }, .{ .start = 6, .count = 2, .width_tokens = 2, .height_tokens = 1 } };
    try std.testing.expectEqual(6 * hidden, try spanFloats(9, &spans));
    const features = try std.testing.allocator.alloc(f32, 6 * hidden);
    defer std.testing.allocator.free(features);
    for (features, 0..) |*x, i| x.* = @floatFromInt(i / hidden);
    const expected = [_]?f32{ null, 0, 1, 2, 3, null, 4, 5, null };
    for (expected, 0..) |want, row| {
        const got = featureRow(&spans, features, row);
        if (want) |w| try std.testing.expectEqual(w, got.?[0]) else try std.testing.expect(got == null);
    }
    try std.testing.expectError(error.InvalidShape, spanFloats(7, &spans));
    try std.testing.expectError(error.InvalidShape, spanFloats(9, &.{.{ .start = 1, .count = 4, .width_tokens = 3, .height_tokens = 2 }}));
}

test "the pinned set binds: 912 tensors over two shards, 40 layers and the MTP block" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    const binding = try bind(std.testing.allocator, &doc);
    try std.testing.expectEqual(@as(u32, 912), binding.summary.text_tensors + binding.summary.auxiliary_tensors);
    try std.testing.expectEqual(@as(u32, 40), binding.summary.decoder_layers);
    try std.testing.expectEqual(@as(u32, 1), binding.summary.auxiliary_prediction_layers);
    try std.testing.expect(binding.summary.inference_available and !binding.summary.metal_available);
    try std.testing.expectEqual(@as(u32, 1), binding.engram_table.shard);
    try std.testing.expectEqual(@as(u64, 160003584), binding.engram_table.dimensions[1]);
    try std.testing.expectEqual(@as(u64, 23703573157769), binding.hash.multipliers[0]);
    try std.testing.expectEqual(@as(u64, 150002747), binding.hash.offsets[15]);
    for (binding.layersOf(), 0..) |layer, il| {
        try std.testing.expectEqual(isAttention(il), layer.mixer == .sparse_attention);
    }
    try std.testing.expectEqual(@as(u32, 1), binding.engram.conv.encoding_id);
    try std.testing.expectEqualStrings("blk.40.nextn.hc_head_up.weight", binding.draft.?.head.up.name);
}

const Mutation = union(enum) {
    drop_tensor: []const u8,
    reshape: struct { name: []const u8, dimensions: []const u64 },
    encode: struct { name: []const u8, id: u32 },
    set_unsigned: struct { key: []const u8, value: u64 },
    set_element: struct { key: []const u8, index: usize, value: gguf.Value },
    add_key: []const u8,
};

fn mutated(mutation: Mutation) !gguf.Document {
    var doc = try inventoryDocument(std.testing.allocator);
    errdefer doc.deinit();
    const a = doc.storage.allocator();
    // The Document's slices are const views; mutate owned copies in its arena.
    const tensors = try a.dupe(Tensor, doc.tensors);
    doc.tensors = tensors;
    const metadata = try a.dupe(gguf.Metadata, doc.metadata);
    doc.metadata = metadata;
    switch (mutation) {
        .drop_tensor => |name| {
            var kept: std.ArrayList(Tensor) = .empty;
            for (doc.tensors) |t| if (!std.mem.eql(u8, t.name, name)) try kept.append(a, t);
            doc.tensors = try kept.toOwnedSlice(a);
        },
        .reshape => |r| for (tensors) |*t| if (std.mem.eql(u8, t.name, r.name)) {
            t.dimensions = try a.dupe(u64, r.dimensions);
        },
        .encode => |e| for (tensors) |*t| if (std.mem.eql(u8, t.name, e.name)) {
            t.encoding_id = e.id;
        },
        .set_unsigned => |s| for (metadata) |*m| if (std.mem.eql(u8, m.key, s.key)) {
            m.value = .{ .unsigned = s.value };
        },
        .set_element => |s| for (metadata) |*m| if (std.mem.eql(u8, m.key, s.key)) {
            const values = try a.dupe(gguf.Value, m.value.array.values.?);
            values[s.index] = s.value;
            m.value.array.values = values;
        },
        .add_key => |key| {
            const more = try a.alloc(gguf.Metadata, metadata.len + 1);
            @memcpy(more[0..metadata.len], metadata);
            more[metadata.len] = .{ .key = key, .kind = .uint32, .value = .{ .unsigned = 1 } };
            doc.metadata = more;
        },
    }
    return doc;
}

test "every pinned fact that departs from the set is a typed rejection" {
    const Case = struct { mutation: Mutation, expected: Error };
    const cases = [_]Case{
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.block_count", .value = 40 } }, .expected = error.UnsupportedConfiguration },
        // The layer pattern: layer 2 marked attention, layer 3 recurrent.
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.attention.recurrent_layers", .index = 2, .value = .{ .boolean = false } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.attention.recurrent_layers", .index = 3, .value = .{ .boolean = true } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.hyper_connection.count", .value = 2 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.hyper_connection.low_rank", .value = 128 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.attention.indexer.head_count", .value = 8 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.attention.indexer.key_length", .value = 64 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.attention.indexer.top_k", .value = 1024 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.attention.compress_ratios", .index = 3, .value = .{ .signed = 8 } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.attention.compress_ratios", .index = 0, .value = .{ .signed = 4 } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.ple.layers", .index = 0, .value = .{ .signed = 2 } } }, .expected = error.UnsupportedConfiguration },
        // An offset that is not the running sum of the sizes before it.
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.ple.head_offsets", .index = 5, .value = .{ .unsigned = 50000462 } } }, .expected = error.UnsupportedConfiguration },
        // Sizes whose sum cannot be rounded up to the table's alignment.
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.ple.head_vocab_sizes", .index = 15, .value = .{ .unsigned = std.math.maxInt(u64) - 150002747 - 100 } } }, .expected = error.UnsupportedConfiguration },
        // A larger last head no longer fits the table's padded rows.
        .{ .mutation = .{ .set_element = .{ .key = "qwen4exp.ple.head_vocab_sizes", .index = 15, .value = .{ .unsigned = 10001000 } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .reshape = .{ .name = "per_layer_token_embd.weight", .dimensions = &.{ 64, 160003584 } } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.expert_count", .value = 128 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.expert_used_count", .value = 4 } }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .drop_tensor = "per_layer_token_embd.weight" }, .expected = error.MissingTensor },
        .{ .mutation = .{ .encode = .{ .name = "blk.7.ffn_down_exps.weight", .id = 2 } }, .expected = error.UnsupportedTensorEncoding },
        .{ .mutation = .{ .encode = .{ .name = "output.weight", .id = 20 } }, .expected = error.UnsupportedTensorEncoding },
        .{ .mutation = .{ .encode = .{ .name = "blk.0.hc_attn_norm.weight", .id = 1 } }, .expected = error.UnsupportedTensorEncoding },
        .{ .mutation = .{ .reshape = .{ .name = "blk.0.hc_attn_down_inject.weight", .dimensions = &.{ 8192, 256 } } }, .expected = error.InvalidTensorShape },
        .{ .mutation = .{ .drop_tensor = "blk.40.nextn.hnorm.weight" }, .expected = error.MissingTensor },
        .{ .mutation = .{ .add_key = "qwen4exp.attention.sliding_window" }, .expected = error.UnsupportedConfiguration },
        .{ .mutation = .{ .set_unsigned = .{ .key = "qwen4exp.ple.eos_token_id", .value = 248046 } }, .expected = error.UnsupportedConfiguration },
    };
    for (cases) |case| {
        var doc = try mutated(case.mutation);
        defer doc.deinit();
        std.testing.expectError(case.expected, bind(std.testing.allocator, &doc)) catch |err| {
            std.debug.print("mutation {any}\n", .{case.mutation});
            return err;
        };
    }
}

fn bindFreeing(alloc: std.mem.Allocator, doc: *const gguf.Document) !void {
    _ = try bind(alloc, doc);
}

test "binding lookup allocations are freed on every allocation failure" {
    var doc = try inventoryDocument(std.testing.allocator);
    defer doc.deinit();
    try alloc_check.checkAll(std.testing.allocator, bindFreeing, .{&doc});
}
