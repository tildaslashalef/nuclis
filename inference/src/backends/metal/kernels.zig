//! The Metal library's source and its kernel table: the codebooks as MSL
//! constants, `dequant.metal`, and the `kernels/` files joined in order, and
//! `Kernel`, whose tags name the entry points.
const std = @import("std");

/// The IQ codebooks are emitted into the shader source at compile time from
/// their single Zig definitions, so the CPU and GPU decoders share one table.
fn codebookSource(comptime msl_type: []const u8, comptime suffix: []const u8, comptime name: []const u8, comptime values: anytype) []const u8 {
    @setEvalBranchQuota(20_000_000);
    var text: []const u8 = std.fmt.comptimePrint("constant {s} {s}[{d}] = {{\n", .{ msl_type, name, values.len });
    for (values, 0..) |value, i| {
        text = text ++ std.fmt.comptimePrint("0x{x}{s},", .{ value, suffix });
        if (i % 16 == 15) text = text ++ "\n";
    }
    return text ++ "};\n";
}
/// An IQ2 grid as 2-bit codes: magnitude 8, 25, 43 of component j as 0, 1, 2 at bits 2j.
fn iq2Codes(comptime grid: anytype) [grid.len]u16 {
    @setEvalBranchQuota(20_000_000);
    var codes: [grid.len]u16 = undefined;
    for (&codes, grid) |*code, entry| {
        code.* = 0;
        for (0..8) |j| {
            const magnitude: u8 = @truncate(entry >> @intCast(8 * j));
            const c: u16 = switch (magnitude) {
                8 => 0,
                25 => 1,
                43 => 2,
                else => @compileError("IQ2 magnitude outside {8, 25, 43}"),
            };
            code.* |= c << @intCast(2 * j);
        }
    }
    return codes;
}
/// The IQ1 grid as 2-bit codes: component j + 1 (0, 1, 2) at bits 2j.
fn iq1Codes() [2048]u16 {
    @setEvalBranchQuota(20_000_000);
    var codes: [2048]u16 = undefined;
    for (&codes, codebooks.iq1_s) |*code, entry| {
        code.* = 0;
        for (0..8) |j| {
            const component: i8 = @bitCast(@as(u8, @truncate(entry >> @intCast(8 * j))));
            code.* |= @as(u16, @intCast(component + 1)) << @intCast(2 * j);
        }
    }
    return codes;
}
const codebooks = @import("../../quant/iq-codebooks.zig");
const codebook_source = codebookSource("uint", "u", "nu_iq3_grid", @import("../../quant/iq3-grid.zig").values) ++
    codebookSource("ulong", "ul", "nu_iq2_xxs_grid", codebooks.iq2_xxs) ++
    codebookSource("ulong", "ul", "nu_iq2_xs_grid", codebooks.iq2_xs) ++
    codebookSource("ulong", "ul", "nu_iq2_s_grid", codebooks.iq2_s) ++
    codebookSource("uint", "u", "nu_iq3_xxs_grid", codebooks.iq3_xxs) ++
    codebookSource("ulong", "ul", "nu_iq1_s_grid", codebooks.iq1_s) ++
    codebookSource("ushort", "", "nu_iq1_codes", iq1Codes()) ++
    codebookSource("ushort", "", "nu_iq2_s_codes", iq2Codes(codebooks.iq2_s));
/// The kernels, one file per kind of operation, joined in this order into one
/// library: later files call helpers defined in earlier ones (`common.metal`
/// first), so the order is part of the source.
const kernel_files = [_][]const u8{
    "kernels/common.metal",       "kernels/matvec.metal",          "kernels/matvec_codebook.metal",
    "kernels/matvec_split.metal", "kernels/matvec_rows.metal",     "kernels/experts.metal",
    "kernels/matmul.metal",       "kernels/rowwise.metal",         "kernels/recurrent.metal",
    "kernels/attention.metal",    "kernels/recurrent_chunk.metal", "kernels/sampling.metal",
    "kernels/encoders.metal",     "kernels/audio.metal",           "kernels/asr.metal",
    "kernels/tts.metal",          "kernels/depth.metal",           "kernels/cohere.metal",
    "kernels/cohere_heads.metal",
};
/// Benchmark-only kernels (the split-K matvecs, the fragment layout pin):
/// joined after `kernel_files` and given the `bench_tags` only in the module
/// instance `metal-check` imports, so the application neither embeds nor
/// compiles them.
pub const bench_kernels = @import("build_options").bench_kernels;
const bench_files = [_][]const u8{"kernels/matvec_split_k.metal"};
const kernels_source = blk: {
    var joined: []const u8 = "";
    for (kernel_files) |file| joined = joined ++ @embedFile(file);
    if (bench_kernels) for (bench_files) |file| {
        joined = joined ++ @embedFile(file);
    };
    break :blk joined;
};
pub const source = "#include <metal_stdlib>\nusing namespace metal;\n" ++ codebook_source ++ @embedFile("dequant.metal") ++ "\n" ++ kernels_source;

pub const kernel_names = blk: {
    const info = @typeInfo(Kernel).@"enum";
    var names: [info.field_names.len][:0]const u8 = undefined;
    for (info.field_names, info.field_values, &names, 0..) |tag, value, *name, i| {
        if (value != i) @compileError("Kernel values must be 0..n-1 in declaration order");
        name.* = "nu_" ++ tag;
    }
    break :blk names;
};
/// The kernels every build compiles.
const shipped = enum(u32) {
    matvec,
    matvec_q4_k,
    matvec_q5_k,
    matvec_q6_k,
    matvec_iq4_xs,
    embed,
    rmsnorm,
    rmsnorm_unweighted,
    rmsnorm3,
    clip_relative_bias,
    l2norm,
    rope,
    add,
    silu_mul,
    dflash_conv,
    dspark_mix,
    dspark_markov,
    silu_inplace,
    delta_gates,
    sigmoid_gate,
    delta,
    convolution,
    attention_scores,
    attention_softmax,
    attention_values,
    penalize,
    argmax_partial,
    argmax_final,
    matvec_q3_k,
    matvec_iq3_s,
    matvec_segments,
    topk_partial,
    topk_threshold,
    topk_collect_expsum,
    topk_final,
    topk1_partial,
    topk1_final,
    expsum_partial,
    matmul,
    rope_rows,
    copy,
    convolution_rows,
    convolution_history,
    attention_chunk,
    delta_chunk,
    matmul_q3_k,
    matmul_q4_k,
    matmul_q5_k,
    matmul_q6_k,
    matmul_iq3_s,
    matmul_iq4_xs,
    matmul_q3_k_32,
    matmul_q4_k_32,
    matmul_q5_k_32,
    matmul_q6_k_32,
    matmul_iq3_s_32,
    matmul_iq4_xs_32,
    attention_scores_h,
    attention_values_h,
    attention_chunk_h,
    pack_half,
    attention_decode,
    attention_decode_h,
    attention_merge,
    gelu_mul,
    scale,
    add_scale,
    softcap,
    attention_decode_w,
    attention_decode_wh,
    matvec_q4_0,
    matmul_q4_0,
    matmul_q4_0_32,
    matmul_q8_0,
    matvec_experts,
    matvec_experts_nvfp4,
    matvec_experts_nvfp4_8,
    matvec_experts_q8_0,
    matvec_experts_q8_0_16,
    matvec_experts_nvfp4_situ,
    matvec_experts_q8_0_situ,
    matvec_experts_distinct_nvfp4_situ,
    matvec_experts_distinct_q8_0_situ,
    matvec_experts_distinct_nvfp4_8,
    matvec_experts_distinct_q8_0_16,
    matvec_multi,
    matvec_multi_rows,
    matvec_rows_f32,
    matvec_rows_bf16,
    matvec_rows_q8_0,
    combine_conv_add,
    route,
    combine_experts,
    gelu_mul_rows,
    expert_lists,
    matmul_experts,
    matmul_experts_q4_0,
    matvec_pq2_0,
    matvec_ptq1_0,
    matvec_nvfp4,
    matvec_q8_0,
    matvec_f32,
    matvec_f32_r1,
    matvec_bf16,
    matvec_bf16_r1,
    matmul_pq2_0,
    matmul_ptq1_0,
    matmul_pq2_0_32,
    matmul_ptq1_0_32,
    hadamard,
    gather_rows,
    matmul_q3_k_8,
    matmul_q4_k_8,
    matmul_q5_k_8,
    matmul_q6_k_8,
    matmul_iq3_s_8,
    matmul_iq4_xs_8,
    matmul_q4_0_8,
    matmul_q8_0_8,
    matmul_pq2_0_8,
    matmul_ptq1_0_8,
    matvec_rows,
    matvec_rows_q4_k_t2,
    matvec_rows_q4_k_t3,
    matvec_rows_q4_k_t4,
    matvec_rows_q4_k_t5,
    matvec_rows_q4_k_t6,
    matvec_rows_q4_k_t7,
    matvec_rows_q4_k_t8,
    matvec_rows_q5_k_t2,
    matvec_rows_q5_k_t3,
    matvec_rows_q5_k_t4,
    matvec_rows_q5_k_t5,
    matvec_rows_q5_k_t6,
    matvec_rows_q5_k_t7,
    matvec_rows_q5_k_t8,
    matvec_rows_q6_k_t2,
    matvec_rows_q6_k_t3,
    matvec_rows_q6_k_t4,
    matvec_rows_q6_k_t5,
    matvec_rows_q6_k_t6,
    matvec_rows_q6_k_t7,
    matvec_rows_q6_k_t8,
    matvec_rows_iq4_xs_t2,
    matvec_rows_iq4_xs_t3,
    matvec_rows_iq4_xs_t4,
    matvec_rows_iq4_xs_t5,
    matvec_rows_iq4_xs_t6,
    matvec_rows_iq4_xs_t7,
    matvec_rows_iq4_xs_t8,
    matvec_rows_iq2_xxs_t2,
    matvec_rows_iq2_xxs_t3,
    matvec_rows_iq2_xxs_t4,
    matvec_rows_iq2_xxs_t5,
    matvec_rows_iq2_xxs_t6,
    matvec_rows_iq2_xxs_t7,
    matvec_rows_iq2_xxs_t8,
    attention_chunk_reuse,
    attention_chunk_reuse_h,
    rmsnorm_add,
    add_rmsnorm,
    rmsnorm_rope,
    layernorm,
    add_bias_rows,
    gelu_inplace,
    attention_full,
    gelu_quick_mul,
    gelu_erf_inplace,
    clamp,
    attention_segments,
    gelu_erf_mul_rows,
    matmul_q4_k_f2,
    matmul_q5_k_f2,
    matmul_q6_k_f2,
    matmul_iq4_xs_f2,
    matmul_q3_k_f2,
    matmul_iq3_s_f2,
    matmul_q4_0_f2,
    matmul_q8_0_f2,
    matmul_pq2_0_f2,
    matmul_ptq1_0_f2,
    matmul_iq4_nl_f2,
    delta_rows,
    delta_replay,
    segments_scores,
    segments_stats,
    segments_values,
    audio_attention,
    glu_conv,
    matvec_iq2_xxs,
    matvec_iq2_xs,
    matvec_iq2_s,
    matvec_iq3_xxs,
    matvec_q2_k,
    matvec_iq1_s,
    matvec_iq1_m,
    matmul_q2_k,
    matmul_q2_k_32,
    matmul_q2_k_8,
    matmul_q2_k_f2,
    matmul_iq2_xxs,
    matmul_iq2_xxs_32,
    matmul_iq2_xxs_8,
    matmul_iq2_xxs_f2,
    matmul_iq2_xs,
    matmul_iq2_xs_32,
    matmul_iq2_xs_8,
    matmul_iq2_xs_f2,
    matmul_iq3_xxs,
    matmul_iq3_xxs_32,
    matmul_iq3_xxs_8,
    matmul_iq3_xxs_f2,
    matmul_iq1_s,
    matmul_iq1_s_32,
    matmul_iq1_s_8,
    matmul_iq1_s_f2,
    matmul_iq2_s,
    matmul_iq2_s_32,
    matmul_iq2_s_8,
    matmul_iq2_s_f2,
    matmul_iq1_m,
    matmul_iq1_m_32,
    matmul_iq1_m_8,
    matmul_iq1_m_f2,
    pack_q8_0,
    unpack_q8_0,
    attention_decode_q8,
    attention_decode_wq8,
    attention_heads_f32_128,
    attention_heads_f32_256,
    attention_heads_f32_512,
    attention_heads_f16_128,
    attention_heads_f16_256,
    attention_heads_f16_512,
    attention_heads_q8_128,
    attention_heads_q8_256,
    attention_heads_q8_512,
    asr_conv2d,
    asr_bias_relu,
    asr_shift,
    asr_attention,
    asr_glu,
    asr_depthwise,
    asr_joint,
    asr_add_scaled,
    asr_matmul_rows_t1,
    asr_matmul_rows_t2,
    asr_matmul_rows_t4,
    asr_matmul_rows_t8,
    asr_matmul_rows_f16_t1,
    asr_matmul_rows_f16_t2,
    asr_matmul_rows_f16_t4,
    asr_matmul_rows_f16_t8,
    asr_matmul_rows_q8_0_t1,
    asr_matmul_rows_q8_0_t2,
    asr_matmul_rows_q8_0_t4,
    asr_matmul_rows_q8_0_t8,
    asr_flatten,
    tts_codebook_sum,
    tts_gather,
    tts_depthwise,
    tts_snake,
    tts_scaled_add,
    tts_window_attention,
    tts_conv_out,
    tts_matvec_bf16,
    tts_matvec_bf16_r1,
    tts_matvec_bf16_r4,
    tts_matmul_bf16,
    tts_embed_row,
    tts_sample,
    tts_matvec3_bf16,
    tts_gate_up_bf16,
    matvec_q5_0,
    matvec_q5_1,
    matmul_q5_0,
    matmul_q5_1,
    matmul_q5_0_32,
    matmul_q5_1_32,
    matmul_q5_0_8,
    matmul_q5_1_8,
    matmul_q5_0_f2,
    matmul_q5_1_f2,
    matmul_experts_q5_0,
    matmul_experts_q5_1,
    matmul_experts_nvfp4,
    matmul_experts_q4_0_64,
    matmul_experts_q5_0_64,
    matmul_experts_q5_1_64,
    matmul_experts_nvfp4_64,
    matmul_experts_q8_0_64,
    matmul_experts_q4_0_16,
    matmul_experts_q5_0_16,
    matmul_experts_q5_1_16,
    matmul_experts_nvfp4_16,
    matmul_experts_q8_0_16,
    shared_expert_add,
    chunk_scores,
    chunk_scores_h,
    chunk_stats,
    chunk_values,
    chunk_values_h,
    chunk_values_h_128,
    attention_decode_biased,
    attention_decode_h_biased,
    attention_decode_w_biased,
    attention_decode_wh_biased,
    attention_decode_q8_biased,
    attention_decode_wq8_biased,
    attention_heads_f32_128_biased,
    attention_heads_f32_256_biased,
    attention_heads_f32_512_biased,
    attention_heads_f16_128_biased,
    attention_heads_f16_256_biased,
    attention_heads_f16_512_biased,
    attention_heads_q8_128_biased,
    attention_heads_q8_256_biased,
    attention_heads_q8_512_biased,
    attention_heads_f32_128_g3,
    attention_heads_f32_128_g3_biased,
    attention_heads_f32_128_g3_rel,
    attention_heads_f16_128_g3,
    attention_heads_f16_128_g3_biased,
    attention_heads_f16_128_g3_rel,
    attention_heads_q8_128_g3,
    attention_heads_q8_128_g3_biased,
    attention_heads_q8_128_g3_rel,
    attention_heads_f32_128_rel,
    attention_heads_f16_128_rel,
    attention_heads_q8_128_rel,
    attention_merge_sink,
    attention_merge_sink_gate,
    attention_chunk_modes,
    attention_chunk_h_modes,
    chunk_scores_biased,
    chunk_scores_h_biased,
    chunk_scores_rel,
    chunk_scores_h_rel,
    chunk_stats_sink,
    short_convolution,
    short_convolution_dynamic,
    kv_conv_norm_store_f32,
    kv_conv_norm_store_f16,
    kv_conv_norm_store_dyn_f32,
    kv_conv_norm_store_dyn_f16,
    short_conv_step_res,
    convolution_history_batch,
    dspark_head_bf16,
    dspark_head_final,
    l2_clip_rows,
    situ_mul_rows,
    situ_mul_rows_h,
    situ_mul_rows_h_scaled,
    route_biased,
    route_biased_128,
    depth_mix,
    depth_mix_cur,
    depth_mix_cur_norm,
    depth_mix_cur_join,
    control_join,
    control_blend,
    control_apply,
    control_join3,
    control_down3,
    control_apply3,
    situ_mul_rows_scaled,
    relative_bias,
    matmul_experts_q8_0,
    mul_rows,
    matmul_q8_0_f32,
    cohere_bias_silu,
    cohere_flatten,
    cohere_gate_up,
    cohere_residual,
    cohere_conv,
    cohere_heads,
    cohere_attend_self,
    cohere_attend_cross,
    cohere_embed,
    cohere_argmax,
    cohere_rows_q8_0,
    cohere_row_moments,
    cohere_moments,
    cohere_gather,
    cohere_norm_gather,
    cohere_subframes,
    cohere_bias_gelu,
    cohere_classify,
};

/// The tags of `bench_files`, after the shipped ones so every value stays its
/// declaration index.
const bench_tags = [_][]const u8{ "matvec_q4_k_split", "matvec_q5_k_split", "reduce_splits", "matvec_segments_split", "segment_reduce_splits", "fragment_layout" };
/// Each `Kernel` names its MSL entry point as `nu_` plus the tag; pipelines
/// are indexed by the tag's value, so the two cannot drift apart.
pub const Kernel = if (!bench_kernels) shipped else blk: {
    const base = @typeInfo(shipped).@"enum".field_names;
    var tags: [base.len + bench_tags.len][]const u8 = undefined;
    for (base, 0..) |tag, i| tags[i] = tag;
    for (bench_tags, base.len..) |tag, i| tags[i] = tag;
    const all = tags;
    break :blk @Enum(u32, .exhaustive, &all, &std.simd.iota(u32, all.len));
};
