// Merged projections and the specialized matvec instantiations:
// `nu_matvec_segments` runs up to four projections of one input in one
// dispatch (plain, or a SiLU / GELU gate pair), each segment through its
// encoding's decode body (`nu_segment_sums`). The forced split-K forms of the
// matvec and of the merge live in matvec_split_k.metal, compiled only into
// benchmark builds; `nu_segment_sums` keeps the K-range bounds they pass.

// A segment owns whole 16-row threadgroups, so encoding and binding switches
// are uniform within a SIMD group. Bit 31 requests generic arithmetic when
// alignment prevents specialized vector loads (or for a generic-only run).
struct MatvecSegment { uint rows, weight_slot, weight_offset, encoding, stride, output_slot, output_offset; };
// `splits` > 1 selects the benchmark-only split path, which needs
// `partials_slot` to name a free binding slot for its row-partial buffer and
// `total_rows` its row count; `nu_matvec_segments` ignores all four.
struct MatvecSegments { uint columns, blocks, count, mode, splits, split_blocks, total_rows, partials_slot; MatvecSegment segments[4]; };
inline device uchar * nu_segment_buffer(uint slot, device uchar * b1, device uchar * b2, device uchar * b3, device uchar * b4, device uchar * b5, device uchar * b6) {
    switch (slot) { case 1: return b1; case 2: return b2; case 3: return b3; case 4: return b4; case 5: return b5; default: return b6; }
}
inline void nu_segment_sums(device const uchar * w, device const float * x, MatvecBlockParams p, uint encoding, uint group, uint sg, uint lane, thread float * acc, uint first, uint last, threadgroup const float * iq4) {
    // Bodies produce the same lane partials as their standalone kernels.
    // The generic branch retains one lane's original 16-value segment order.
    // `first`/`last` carry the split's K-range bounds into the two encodings
    // that have a split body; the others have no K-range support (the host
    // refuses to force a split for them).
    switch (encoding) {
        case 0: nu_matvec_f32_body<4>(w, x, p, group, sg, lane, acc); return;
        case 2: nu_matvec_q4_0_body<4>(w, x, p, group, sg, lane, acc); return;
        case 8: nu_matvec_q8_0_body<4>(w, x, p, group, sg, lane, acc); return;
        case 6: nu_matvec_five_body<4, false>(w, x, p, group, sg, lane, acc); return;
        case 7: nu_matvec_five_body<4, true>(w, x, p, group, sg, lane, acc); return;
        case 11: nu_matvec_three_body<4>(w, x, p, group, sg, lane, acc); return;
        case 12: nu_matvec_k_body<4, false>(w, x, p, group, sg, lane, acc, first, last); return;
        case 13: nu_matvec_k_body<4, true>(w, x, p, group, sg, lane, acc, first, last); return;
        case 14: nu_matvec_q6_k_body<4>(w, x, p, group, sg, lane, acc); return;
        case 21: nu_matvec_iq3_s_body<4>(w, x, p, group, sg, lane, acc); return;
        case 23: nu_matvec_iq4_xs_body<4>(w, x, p, group, sg, lane, acc, iq4); return;
        // IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q2_K, IQ1_S, and IQ1_M never
        // arrive specialized: the host declines their merges (`mergeDeclined`
        // in ops/matvec.zig), so their segments take the generic branch.
        case 30: nu_matvec_bf16_body<4>(w, x, p, group, sg, lane, acc); return;
        case 142: nu_matvec_pq2_0_body<4>(w, x, p, group, sg, lane, acc); return;
        case 143: nu_matvec_ptq1_0_body<4>(w, x, p, group, sg, lane, acc); return;
        case 40: nu_matvec_nvfp4_body<4>(w, x, p, group, sg, lane, acc); return;
        default:
            uint row0 = (group * NU_MATVEC_SIMDGROUPS + sg) * 4;
            for (uint r = 0; r < 4; ++r) {
                float sum = 0, values[16];
                for (uint segment = lane; segment < p.columns / 16; segment += 32) {
                    nu_segment(w + ulong(min(row0 + r, p.rows - 1)) * p.stride, encoding & 0x7fffffffu, segment, values);
                    for (uint j = 0; j < 16; ++j) sum += values[j] * x[segment * 16 + j];
                }
                acc[r] = sum;
            }
    }
}
kernel void nu_matvec_segments(device const float * input [[buffer(0)]],
    device uchar * b1 [[buffer(1)]], device uchar * b2 [[buffer(2)]], device uchar * b3 [[buffer(3)]],
    device uchar * b4 [[buffer(4)]], device uchar * b5 [[buffer(5)]], device uchar * b6 [[buffer(6)]],
    constant MatvecSegments & p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    uint index = 0, local = group;
    if (p.mode == 0) {
        while (index + 1 < p.count && local >= (p.segments[index].rows + 15u) / 16u) {
            local -= (p.segments[index].rows + 15u) / 16u;
            ++index;
        }
    }
    // Pair modes (1: silu, 2: gelu) give two SIMD groups to gate and two to
    // up. Each group computes eight output rows, retaining only one
    // projection's lane partials. The virtual group/sg pair preserves each
    // body's original row arithmetic.
    threadgroup float pair_values[16];
    const bool pair = p.mode != 0;
    if (pair) { index = sg / 2; local = group / 2; }
    uint body_sg = pair ? (group % 2) * 2 + sg % 2 : sg;
    MatvecSegment s = p.segments[index];
    MatvecBlockParams shape = { p.columns, s.stride, s.rows, p.blocks };
    device const uchar * w = nu_segment_buffer(s.weight_slot, b1,b2,b3,b4,b5,b6) + s.weight_offset;
    device float * out = (device float *)(nu_segment_buffer(s.output_slot, b1,b2,b3,b4,b5,b6) + s.output_offset);
    threadgroup float iq4[16];
    if (pair ? (p.segments[0].encoding == 23u || p.segments[1].encoding == 23u) : (s.encoding == 23u))
        nu_iq4_table(iq4, sg, lane);
    float a[4];
    nu_segment_sums(w, input, shape, s.encoding, local, body_sg, lane, a, 0u, p.blocks, iq4);
    uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4;
    if (pair) {
        for (uint r = 0; r < 4; ++r) {
            float value = simd_sum(a[r]);
            if (lane == 0) pair_values[(sg / 2) * 8 + (sg % 2) * 4 + r] = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0 && sg < 2) for (uint r = 0; r < 4; ++r) {
            uint i = sg * 4 + r;
            const float gate = p.mode == 1 ? nu_silu(pair_values[i]) : nu_gelu(pair_values[i]);
            out[group * 8 + i] = gate * pair_values[8 + i];
        }
    } else if (row0 < s.rows) nu_store_rows<4>(a, out, row0, s.rows, lane);
}

// Host-visible instantiations. ROWS must match `rows_per_simdgroup` (4) or
// `matvecRowsPerSimdgroup` (2) in ops/matvec.zig.
#define NU_MATVEC_ARGS device const uchar *, device const float *, device float *, constant MatvecBlockParams &, uint, uint, uint
template [[host_name("nu_matvec_q3_k")]] kernel void nu_matvec_three<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq3_s")]] kernel void nu_matvec_iq3_s<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q4_k")]] kernel void nu_matvec_q4_k<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q5_k")]] kernel void nu_matvec_q5_k<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q6_k")]] kernel void nu_matvec_q6_k<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq4_xs")]] kernel void nu_matvec_iq4_xs<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq2_xxs")]] kernel void nu_matvec_iq2_xxs<2>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq2_xs")]] kernel void nu_matvec_iq2_xs<2>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq2_s")]] kernel void nu_matvec_iq2_s<2>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq3_xxs")]] kernel void nu_matvec_iq3_xxs<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q2_k")]] kernel void nu_matvec_q2_k<2>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq1_s")]] kernel void nu_matvec_iq1_s<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_iq1_m")]] kernel void nu_matvec_iq1_m<2>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q4_0")]] kernel void nu_matvec_q4_0<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q5_0")]] kernel void nu_matvec_five<4, false>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q5_1")]] kernel void nu_matvec_five<4, true>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_pq2_0")]] kernel void nu_matvec_pq2_0<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_ptq1_0")]] kernel void nu_matvec_ptq1_0<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_nvfp4")]] kernel void nu_matvec_nvfp4<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_q8_0")]] kernel void nu_matvec_q8_0<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_f32")]] kernel void nu_matvec_f32<4>(NU_MATVEC_ARGS);
template [[host_name("nu_matvec_bf16")]] kernel void nu_matvec_bf16<4>(NU_MATVEC_ARGS);

// Multi-segment Q8_0/BF16 matvec over one wrapped weight span and one input
// buffer (with per-segment input float offsets) into up to two output buffers:
// merges Inkling 2's 6 or 8 attention-input projections into one dispatch with
// zero threadgroup memory and zero barriers.
struct MultiMatvecSeg { uint rows, weight_off, encoding, stride, in_off, out_buf, out_off; };
struct MultiMatvecParams { uint columns, count; MultiMatvecSeg segs[8]; };
kernel void nu_matvec_multi(device const uchar * weights [[buffer(0)]],
                            device const float * input [[buffer(1)]],
                            device float * out0 [[buffer(2)]],
                            device float * out1 [[buffer(3)]],
                            constant MultiMatvecParams & p [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint index = 0u, local = group;
    while (index + 1u < p.count && local >= (p.segs[index].rows + 15u) / 16u) {
        local -= (p.segs[index].rows + 15u) / 16u;
        ++index;
    }
    const MultiMatvecSeg s = p.segs[index];
    MatvecBlockParams shape = { p.columns, s.stride, s.rows, p.columns / 256u };
    device const uchar * w = weights + s.weight_off;
    device const float * x = input + s.in_off;
    device float * out = (s.out_buf == 0u ? out0 : out1) + s.out_off;
    float a[4];
    if (s.encoding == 8u) nu_matvec_q8_0_body<4>(w, x, shape, local, sg, lane, a);
    else nu_matvec_bf16_body<4>(w, x, shape, local, sg, lane, a);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4u;
    if (row0 < s.rows) nu_store_rows<4>(a, out, row0, s.rows, lane);
}

// Multi-row sibling of `nu_matvec_multi` for 2..4 verify tokens: 2 rows per
// SIMD group (8 rows/TG), reading each Q8_0 or BF16 weight block once across
// compile-time `TOKENS` (2..4) and reusing input loads across the 2 rows.
struct MultiMatvecRowsParams { uint columns, count, tokens; MultiMatvecSeg segs[8]; };
// The lane partials of two Q8_0 rows times TOKENS inputs `in_stride` apart,
// added to `a0` and `a1` in `nu_matvec_q8_0_body`'s order.
template <uint TOKENS>
inline void nu_q8_0_rows_sums(device const uchar * wrow0, device const uchar * wrow1, device const float * x,
                              uint columns, uint in_stride, uint lane, thread float * a0, thread float * a1) {
    const uint units = columns / 8u;
    for (uint u = lane; u < units; u += 32u) {
        const uint boff = (u >> 2) * 34u, qoff = 2u + 8u * (u & 3u);
        device const uchar * b0 = wrow0 + boff;
        const float d0 = float(as_type<half>(*(device const ushort *)b0));
        const packed_ushort4 l0 = *(device const packed_ushort4 *)(b0 + qoff);
        const float4 w00 = nu_signed_bytes(nu_word(l0, 0)), w01 = nu_signed_bytes(nu_word(l0, 1));
        device const uchar * b1 = wrow1 + boff;
        const float d1 = float(as_type<half>(*(device const ushort *)b1));
        const packed_ushort4 l1 = *(device const packed_ushort4 *)(b1 + qoff);
        const float4 w10 = nu_signed_bytes(nu_word(l1, 0)), w11 = nu_signed_bytes(nu_word(l1, 1));
#pragma unroll
        for (uint t = 0; t < TOKENS; ++t) {
            device const float4 * xv = (device const float4 *)(x + ulong(t) * in_stride + u * 8u);
            const float4 x0 = xv[0], x1 = xv[1];
            a0[t] = fma(d0, nu_dot(w00, x0, nu_dot(w01, x1, 0.0f)), a0[t]);
            a1[t] = fma(d1, nu_dot(w10, x0, nu_dot(w11, x1, 0.0f)), a1[t]);
        }
    }
}
template <uint TOKENS>
inline void nu_matvec_multi_rows_t(device const uchar * w, device const float * x, device float * out,
                                   uint columns, uint stride, uint rows, uint encoding, uint row0, uint lane) {
    const uint r0 = row0, r1 = min(row0 + 1u, rows - 1u);
    device const uchar * wrow0 = w + ulong(r0) * stride;
    device const uchar * wrow1 = w + ulong(r1) * stride;
    float a0[TOKENS], a1[TOKENS];
#pragma unroll
    for (uint t = 0; t < TOKENS; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    if (encoding == 8u) {
        nu_q8_0_rows_sums<TOKENS>(wrow0, wrow1, x, columns, columns, lane, a0, a1);
    } else {
        for (uint c = lane * 4u; c < columns; c += 128u) {
            const float4 wv0 = nu_bf16_f32x4(*(device const ushort4 *)(wrow0 + c * 2u));
            const float4 wv1 = nu_bf16_f32x4(*(device const ushort4 *)(wrow1 + c * 2u));
#pragma unroll
            for (uint t = 0; t < TOKENS; ++t) {
                const float4 xv = *(device const float4 *)(x + ulong(t) * columns + c);
                a0[t] = nu_dot(wv0, xv, a0[t]);
                a1[t] = nu_dot(wv1, xv, a1[t]);
            }
        }
    }
#pragma unroll
    for (uint t = 0; t < TOKENS; ++t) {
        const float s0 = simd_sum(a0[t]);
        const float s1 = simd_sum(a1[t]);
        if (lane == 0u) {
            out[ulong(t) * rows + r0] = s0;
            if (row0 + 1u < rows) out[ulong(t) * rows + row0 + 1u] = s1;
        }
    }
}
kernel void nu_matvec_multi_rows(device const uchar * weights [[buffer(0)]],
                                 device const float * input [[buffer(1)]],
                                 device float * out0 [[buffer(2)]],
                                 device float * out1 [[buffer(3)]],
                                 constant MultiMatvecRowsParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint index = 0u, local = group;
    while (index + 1u < p.count && local >= (p.segs[index].rows + 7u) / 8u) {
        local -= (p.segs[index].rows + 7u) / 8u;
        ++index;
    }
    const MultiMatvecSeg s = p.segs[index];
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 2u;
    if (row0 >= s.rows) return;
    device const uchar * w = weights + s.weight_off;
    device const float * x = input + s.in_off;
    device float * out = (s.out_buf == 0u ? out0 : out1) + s.out_off;
    switch (p.tokens) {
        case 2u: nu_matvec_multi_rows_t<2u>(w, x, out, p.columns, s.stride, s.rows, s.encoding, row0, lane); return;
        case 3u: nu_matvec_multi_rows_t<3u>(w, x, out, p.columns, s.stride, s.rows, s.encoding, row0, lane); return;
        case 4u: nu_matvec_multi_rows_t<4u>(w, x, out, p.columns, s.stride, s.rows, s.encoding, row0, lane); return;
        default: nu_matvec_multi_rows_t<5u>(w, x, out, p.columns, s.stride, s.rows, s.encoding, row0, lane); return;
    }
}

// `nu_matvec_segments` for TOKENS rows of one input, Q8_0 only: each weight
// block is read once, and every row gets the single-row kernel's bits. The
// gate pair (mode 1: silu) gives two SIMD groups to gate and two to up.
struct MatvecRowsSegment { uint rows, weight_slot, weight_offset, stride, output_slot, output_offset, out_stride; };
struct MatvecRowsSegments { uint columns, in_stride, count, mode; MatvecRowsSegment segments[4]; };
template <uint TOKENS>
kernel void nu_matvec_segments_rows_t(device const float * input [[buffer(0)]],
    device uchar * b1 [[buffer(1)]], device uchar * b2 [[buffer(2)]], device uchar * b3 [[buffer(3)]],
    device uchar * b4 [[buffer(4)]], device uchar * b5 [[buffer(5)]], device uchar * b6 [[buffer(6)]],
    constant MatvecRowsSegments & p [[buffer(7)]], uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float pair_values[2][4 * TOKENS];
    const bool pair = p.mode != 0u;
    uint index = pair ? sg / 2u : 0u, local = group;
    if (!pair) while (index + 1u < p.count && local >= (p.segments[index].rows + 7u) / 8u) {
        local -= (p.segments[index].rows + 7u) / 8u;
        ++index;
    }
    const MatvecRowsSegment s = p.segments[index];
    const uint row0 = pair ? local * 4u + (sg & 1u) * 2u : (local * 4u + sg) * 2u;
    if (row0 >= s.rows) return;
    device const uchar * w = nu_segment_buffer(s.weight_slot, b1, b2, b3, b4, b5, b6) + s.weight_offset;
    device float * out = (device float *)(nu_segment_buffer(s.output_slot, b1, b2, b3, b4, b5, b6) + s.output_offset);
    float a0[TOKENS], a1[TOKENS];
#pragma unroll
    for (uint t = 0; t < TOKENS; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
    nu_q8_0_rows_sums<TOKENS>(w + ulong(row0) * s.stride, w + ulong(min(row0 + 1u, s.rows - 1u)) * s.stride, input, p.columns, p.in_stride, lane, a0, a1);
#pragma unroll
    for (uint t = 0; t < TOKENS; ++t) {
        const float s0 = simd_sum(a0[t]), s1 = simd_sum(a1[t]);
        if (lane != 0u) continue;
        if (pair) {
            pair_values[index][t * 4u + (sg & 1u) * 2u] = s0;
            pair_values[index][t * 4u + (sg & 1u) * 2u + 1u] = s1;
        } else {
            out[ulong(t) * s.out_stride + row0] = s0;
            if (row0 + 1u < s.rows) out[ulong(t) * s.out_stride + row0 + 1u] = s1;
        }
    }
    if (!pair) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) for (uint i = sg; i < 4u * TOKENS; i += 4u)
        out[ulong(i / 4u) * s.out_stride + local * 4u + i % 4u] = nu_silu(pair_values[0][i]) * pair_values[1][i];
}
#define NU_SEGMENTS_ROWS_ARGS device const float *, device uchar *, device uchar *, device uchar *, device uchar *, device uchar *, device uchar *, constant MatvecRowsSegments &, uint, uint, uint
template [[host_name("nu_matvec_segments_rows_2")]] kernel void nu_matvec_segments_rows_t<2>(NU_SEGMENTS_ROWS_ARGS);
template [[host_name("nu_matvec_segments_rows_3")]] kernel void nu_matvec_segments_rows_t<3>(NU_SEGMENTS_ROWS_ARGS);
template [[host_name("nu_matvec_segments_rows_4")]] kernel void nu_matvec_segments_rows_t<4>(NU_SEGMENTS_ROWS_ARGS);
