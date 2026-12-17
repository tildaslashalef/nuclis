// ---------------------------------------------------------------------------
// Mixture of experts. A 3-D tensor holds `experts` contiguous row-major
// matrices; a token reads only the `slots` experts its router selected.
//
// Gathered matvec: threadgroup `group` serves slot `group / row_groups` and
// the 16-row block `group % row_groups` of that slot's expert, whose bytes
// start at expert · rows · stride. The lane arithmetic is the segment
// kernel's (`nu_segment_sums`: the specialized body of the encoding, or the
// generic decoder when bit 31 asks for it), so a selected expert costs the
// bytes of a dense matrix of its size. `in_stride` 0 shares one input
// vector across the slots (the gate-up projection); the down projection
// gives each slot its own hidden row, and `in_group` k lets a batch's k
// slots per token share that token's row. Expert indices are clamped so a
// corrupt routing buffer can never read past the tensor.
struct ExpertMatvecParams { uint columns, stride, rows, blocks, encoding, experts, slots, in_stride, out_stride, row_groups, in_group; };
kernel void nu_matvec_experts(device const uchar * weights [[buffer(0)]],
                              device const float * input [[buffer(1)]],
                              device float * output [[buffer(2)]],
                              device const uint * indices [[buffer(3)]],
                              constant ExpertMatvecParams & p [[buffer(7)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint slot = group / p.row_groups, local = group % p.row_groups;
    uint expert = min(indices[slot], p.experts - 1);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    MatvecBlockParams shape = { p.columns, p.stride, p.rows, p.blocks };
    threadgroup float iq4[16];
    nu_iq4_table(iq4, sg, lane);
    float a[4];
    nu_segment_sums(w, x, shape, p.encoding, local, sg, lane, a, 0u, p.blocks, iq4);
    uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4;
    if (row0 < p.rows) nu_store_rows<4>(a, out, row0, p.rows, lane);
}

// Dedicated NVFP4 gathered expert decode: no 14-way switch, no iq4 TG array
// or barrier. Two lane geometries:
// - `nu_matvec_experts_nvfp4` (32 lanes/row, 4 rows/SG = 16 rows/TG): used on
//   wider rows (e.g. gate_up 2304) for 4x register reuse of the input vector.
// - `nu_matvec_experts_nvfp4_8` (8 lanes/row, 2 rows/sub-group = 32 rows/TG):
//   used on narrower rows (e.g. down 1152 = 72 sub-blocks = 9x8) where 32
//   lanes/row wastes 25% of lanes on the tail iteration (+26% on M4 Pro).
inline float nu_nvfp4_subblock_fma(device const uchar * b, uint s, float4 x0, float4 x1, float4 x2, float4 x3, float acc) {
    float d = nu_ue4m3_scaled(b[s]);
    device const uint * w = (device const uint *)(b + 4 + 8 * s);
    uint2 q = uint2(w[0], w[1]);
    float sum = nu_dot(nu_e2m1_bits(q.x), x0, nu_dot(nu_e2m1_bits(q.y), x1, nu_dot(nu_e2m1_bits(q.x >> 4), x2, nu_dot(nu_e2m1_bits(q.y >> 4), x3, 0.0f))));
    return fma(d, sum, acc);
}
kernel void nu_matvec_experts_nvfp4(device const uchar * weights [[buffer(0)]],
                                    device const float * input [[buffer(1)]],
                                    device float * output [[buffer(2)]],
                                    device const uint * indices [[buffer(3)]],
                                    constant ExpertMatvecParams & p [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    MatvecBlockParams shape = { p.columns, p.stride, p.rows, p.blocks };
    float a[4];
    nu_matvec_nvfp4_body<4>(w, x, shape, local, sg, lane, a);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4u;
    if (row0 < p.rows) nu_store_rows<4>(a, out, row0, p.rows, lane);
}
kernel void nu_matvec_experts_nvfp4_8(device const uchar * weights [[buffer(0)]],
                                      device const float * input [[buffer(1)]],
                                      device float * output [[buffer(2)]],
                                      device const uint * indices [[buffer(3)]],
                                      constant ExpertMatvecParams & p [[buffer(7)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    // 8 lanes per row, 2 rows per 8-lane sub-group -> 8 rows/SG, 32 rows/TG.
    const uint sg_row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 8u;
    if (sg_row0 >= p.rows) return;
    const uint sub = lane >> 3, slane = lane & 7u;
    const uint row0 = sg_row0 + sub * 2u;
    const uint r0 = min(row0, p.rows - 1u), r1 = min(row0 + 1u, p.rows - 1u);
    device const uchar * w0 = w + ulong(r0) * p.stride;
    device const uchar * w1 = w + ulong(r1) * p.stride;
    float a0 = 0.0f, a1 = 0.0f;
    const uint units = p.columns / 16u;
    for (uint u = slane; u < units; u += 8u) {
        const uint block_off = (u >> 2) * 36u, s = u & 3u;
        device const float4 * xv = (device const float4 *)(x + u * 16u);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        a0 = nu_nvfp4_subblock_fma(w0 + block_off, s, x0, x1, x2, x3, a0);
        a1 = nu_nvfp4_subblock_fma(w1 + block_off, s, x0, x1, x2, x3, a1);
    }
    a0 += simd_shuffle_xor(a0, 4u); a0 += simd_shuffle_xor(a0, 2u); a0 += simd_shuffle_xor(a0, 1u);
    a1 += simd_shuffle_xor(a1, 4u); a1 += simd_shuffle_xor(a1, 2u); a1 += simd_shuffle_xor(a1, 1u);
    if (slane == 0u && row0 < p.rows) {
        out[r0] = a0;
        if (row0 + 1u < p.rows) out[row0 + 1u] = a1;
    }
}

// Dedicated Q8_0 gathered expert decode: no 14-way switch, no iq4 TG array
// or barrier.
kernel void nu_matvec_experts_q8_0(device const uchar * weights [[buffer(0)]],
                                   device const float * input [[buffer(1)]],
                                   device float * output [[buffer(2)]],
                                   device const uint * indices [[buffer(3)]],
                                   constant ExpertMatvecParams & p [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    MatvecBlockParams shape = { p.columns, p.stride, p.rows, p.blocks };
    float a[4];
    nu_matvec_q8_0_body<4>(w, x, shape, local, sg, lane, a);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4u;
    if (row0 < p.rows) nu_store_rows<4>(a, out, row0, p.rows, lane);
}
// 16 lanes/row, 4 rows per 16-lane half-SG -> 8 rows/SG, 32 rows/TG: avoids
// half-idle tail iterations on narrower Q8_0 rows (e.g. down 1152 = 144 units = 9x16).
kernel void nu_matvec_experts_q8_0_16(device const uchar * weights [[buffer(0)]],
                                      device const float * input [[buffer(1)]],
                                      device float * output [[buffer(2)]],
                                      device const uint * indices [[buffer(3)]],
                                      constant ExpertMatvecParams & p [[buffer(7)]],
                                      uint group [[threadgroup_position_in_grid]],
                                      uint sg [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    const uint sg_row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 8u;
    if (sg_row0 >= p.rows) return;
    const uint sub = lane >> 4, slane = lane & 15u;
    const uint row0 = sg_row0 + sub * 4u;
    device const uchar * rows_ptr[4];
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint r = 0; r < 4u; ++r) rows_ptr[r] = w + ulong(min(row0 + r, p.rows - 1u)) * p.stride;
    const uint units = p.columns / 8u;
    for (uint u = slane; u < units; u += 16u) {
        device const float4 * xv = (device const float4 *)(x + u * 8u);
        const float4 x0 = xv[0], x1 = xv[1];
        const uint boff = (u >> 2) * 34u, qoff = 2u + 8u * (u & 3u);
        for (uint r = 0; r < 4u; ++r) {
            device const uchar * b = rows_ptr[r] + boff;
            const float d = float(as_type<half>(*(device const ushort *)b));
            const packed_ushort4 l = *(device const packed_ushort4 *)(b + qoff);
            a[r] = fma(d, nu_dot(nu_signed_bytes(nu_word(l, 0)), x0, nu_dot(nu_signed_bytes(nu_word(l, 1)), x1, 0.0f)), a[r]);
        }
    }
    for (uint r = 0; r < 4u; ++r) {
        a[r] += simd_shuffle_xor(a[r], 8u);
        a[r] += simd_shuffle_xor(a[r], 4u);
        a[r] += simd_shuffle_xor(a[r], 2u);
        a[r] += simd_shuffle_xor(a[r], 1u);
    }
    if (slane == 0u) {
        for (uint r = 0; r < 4u; ++r) if (row0 + r < p.rows) out[row0 + r] = a[r];
    }
}

// Dedicated K-quant (Q4_K, Q5_K, Q6_K) gathered expert decode: no 14-way
// switch, no iq4 TG array or barrier. Two lane geometries:
// - `nu_matvec_experts_q{4,5,6}_k` (the dense bodies: 8 lanes per 256-value
//   block, four blocks at a time, 4 rows/SG = 16 rows/TG) on rows of 4+ blocks;
// - `_8` on rows of fewer than four blocks (columns < 1024), where the dense
//   bodies leave lanes 8·blocks..31 idle: each 8-lane sub-group owns 4 rows
//   and walks every block of them (16 rows/SG, 64 rows/TG), so all 32 lanes
//   work for any block count. A lane's slice of a block and its arithmetic
//   are the dense bodies' (`nu_matvec_k_body`, `nu_matvec_q6_k_body`).
template <bool FIFTH_BIT>
kernel void nu_matvec_experts_k_t(device const uchar * weights [[buffer(0)]],
                                  device const float * input [[buffer(1)]],
                                  device float * output [[buffer(2)]],
                                  device const uint * indices [[buffer(3)]],
                                  constant ExpertMatvecParams & p [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    MatvecBlockParams shape = { p.columns, p.stride, p.rows, p.blocks };
    float a[4];
    nu_matvec_k_body<4, FIFTH_BIT>(w, x, shape, local, sg, lane, a, 0u, p.blocks);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4u;
    if (row0 < p.rows) nu_store_rows<4>(a, out, row0, p.rows, lane);
}
kernel void nu_matvec_experts_q6_k(device const uchar * weights [[buffer(0)]],
                                   device const float * input [[buffer(1)]],
                                   device float * output [[buffer(2)]],
                                   device const uint * indices [[buffer(3)]],
                                   constant ExpertMatvecParams & p [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint sg [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    MatvecBlockParams shape = { p.columns, p.stride, p.rows, p.blocks };
    float a[4];
    nu_matvec_q6_k_body<4>(w, x, shape, local, sg, lane, a);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 4u;
    if (row0 < p.rows) nu_store_rows<4>(a, out, row0, p.rows, lane);
}
// Sums the four rows' partials over the 8 lanes of a sub-group; lane 0 of
// the sub-group writes the rows inside the matrix.
inline void nu_store_rows_8(thread float * a, device float * out, uint row0, uint rows, uint slane) {
    for (uint r = 0; r < 4u; ++r) {
        a[r] += simd_shuffle_xor(a[r], 4u);
        a[r] += simd_shuffle_xor(a[r], 2u);
        a[r] += simd_shuffle_xor(a[r], 1u);
    }
    if (slane == 0u) {
        for (uint r = 0; r < 4u; ++r) if (row0 + r < rows) out[row0 + r] = a[r];
    }
}
template <bool FIFTH_BIT>
kernel void nu_matvec_experts_k_8_t(device const uchar * weights [[buffer(0)]],
                                    device const float * input [[buffer(1)]],
                                    device float * output [[buffer(2)]],
                                    device const uint * indices [[buffer(3)]],
                                    constant ExpertMatvecParams & p [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const uint block_bytes = FIFTH_BIT ? 176 : 144;
    const uint nibble_offset = FIFTH_BIT ? 48 : 16;
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * input_row = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    const uint sg_row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 16u;
    if (sg_row0 >= p.rows) return;
    const uint slane = lane & 7u, row0 = sg_row0 + (lane >> 3) * 4u;
    const uint pair = slane >> 1, half_index = slane & 1u;
    device const uchar * rows_ptr[4];
    for (uint r = 0; r < 4u; ++r) rows_ptr[r] = w + ulong(min(row0 + r, p.rows - 1u)) * p.stride;
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint kb = 0; kb < p.blocks; ++kb) {
        device const float * x = input_row + kb * 256u + pair * 64u + half_index * 16u;
        NuInputs16 xa = nu_inputs16(x), xb = nu_inputs16(x + 32);
        const uint slice = kb * block_bytes + nibble_offset + pair * 32u + half_index * 16u;
        const uint plane = kb * block_bytes + 16u + half_index * 16u;
        for (uint r = 0; r < 4u; ++r) {
            device const uchar * row = rows_ptr[r];
            uint dd = *(device const uint *)(row + kb * block_bytes);
            packed_uint3 s = *(device const packed_uint3 *)(row + kb * block_bytes + 4);
            uint4 v = *(device const uint4 *)(row + slice);
            float sqa = 0.0f, sqb = 0.0f;
            if (FIFTH_BIT) {
                uint4 h = *(device const uint4 *)(row + plane);
                uint bit_a = 2 * pair, bit_b = bit_a + 1;
                nu_magic_fives(v.x, h.x, bit_a, bit_b, xa.v[0], xb.v[0], sqa, sqb);
                nu_magic_fives(v.y, h.y, bit_a, bit_b, xa.v[1], xb.v[1], sqa, sqb);
                nu_magic_fives(v.z, h.z, bit_a, bit_b, xa.v[2], xb.v[2], sqa, sqb);
                nu_magic_fives(v.w, h.w, bit_a, bit_b, xa.v[3], xb.v[3], sqa, sqb);
            } else {
                nu_magic_nibbles(v.x, xa.v[0], xb.v[0], sqa, sqb);
                nu_magic_nibbles(v.y, xa.v[1], xb.v[1], sqa, sqb);
                nu_magic_nibbles(v.z, xa.v[2], xb.v[2], sqa, sqb);
                nu_magic_nibbles(v.w, xa.v[3], xb.v[3], sqa, sqb);
            }
            sqb *= 0.0625f;
            float d = nu_half_low(dd), dmin = nu_half_high(dd);
            float sa, ma, sb, mb;
            nu_k_scales_pair(s, pair, sa, ma, sb, mb);
            a[r] += ((d * sa) * sqa - (dmin * ma) * xa.sum) + ((d * sb) * sqb - (dmin * mb) * xb.sum);
        }
    }
    nu_store_rows_8(a, out, row0, p.rows, slane);
}
kernel void nu_matvec_experts_q6_k_8(device const uchar * weights [[buffer(0)]],
                                     device const float * input [[buffer(1)]],
                                     device float * output [[buffer(2)]],
                                     device const uint * indices [[buffer(3)]],
                                     constant ExpertMatvecParams & p [[buffer(7)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const float * input_row = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    const uint sg_row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 16u;
    if (sg_row0 >= p.rows) return;
    const uint slane = lane & 7u, row0 = sg_row0 + (lane >> 3) * 4u;
    const uint h = slane >> 2, c8 = slane & 3u, scale_byte = c8 >> 1;
    device const uchar * rows_ptr[4];
    for (uint r = 0; r < 4u; ++r) rows_ptr[r] = w + ulong(min(row0 + r, p.rows - 1u)) * p.stride;
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint kb = 0; kb < p.blocks; ++kb) {
        device const float4 * x = (device const float4 *)(input_row + kb * 256u + h * 128u + c8 * 8u);
        float4 x0a = x[0], x0b = x[1], x1a = x[8], x1b = x[9], x2a = x[16], x2b = x[17], x3a = x[24], x3b = x[25];
        float sx0 = nu_sum4(x0a + x0b), sx1 = nu_sum4(x1a + x1b), sx2 = nu_sum4(x2a + x2b), sx3 = nu_sum4(x3a + x3b);
        const uint base = kb * 210u;
        for (uint r = 0; r < 4u; ++r) {
            device const uchar * b = rows_ptr[r] + base;
            packed_ushort4 l0 = *(device const packed_ushort4 *)(b + h * 64 + c8 * 8);
            packed_ushort4 l1 = *(device const packed_ushort4 *)(b + h * 64 + 32 + c8 * 8);
            packed_ushort4 hb = *(device const packed_ushort4 *)(b + 128 + h * 32 + c8 * 8);
            packed_ushort4 sc = *(device const packed_ushort4 *)(b + 192 + h * 8);
            float d = float(as_type<half>(*(device const ushort *)(b + 208)));
            uint l0a = nu_word(l0, 0), l0b = nu_word(l0, 1), l1a = nu_word(l1, 0), l1b = nu_word(l1, 1), hba = nu_word(hb, 0), hbb = nu_word(hb, 1);
            float s0 = nu_dot(nu_low_sixes(l0b, hbb, 0), x0b, nu_dot(nu_low_sixes(l0a, hba, 0), x0a, 0.0f));
            float s1 = nu_dot(nu_low_sixes(l1b, hbb, 2), x1b, nu_dot(nu_low_sixes(l1a, hba, 2), x1a, 0.0f));
            float s2 = nu_dot(nu_high_sixes(l0b, hbb, 4), x2b, nu_dot(nu_high_sixes(l0a, hba, 4), x2a, 0.0f));
            float s3 = nu_dot(nu_high_sixes(l1b, hbb, 6), x3b, nu_dot(nu_high_sixes(l1a, hba, 6), x3a, 0.0f));
            float c0 = nu_signed_byte(uint(sc.x), scale_byte), c1 = nu_signed_byte(uint(sc.y), scale_byte);
            float c2 = nu_signed_byte(uint(sc.z), scale_byte), c3 = nu_signed_byte(uint(sc.w), scale_byte);
            a[r] += (d * c0) * fma(-32.0f, sx0, s0) + (d * c1) * fma(-32.0f, sx1, s1) + (d * c2) * fma(-32.0f, sx2, s2) + (d * c3) * fma(-32.0f, sx3, s3);
        }
    }
    nu_store_rows_8(a, out, row0, p.rows, slane);
}
template [[host_name("nu_matvec_experts_q4_k")]] kernel void nu_matvec_experts_k_t<false>(device const uchar *, device const float *, device float *, device const uint *, constant ExpertMatvecParams &, uint, uint, uint);
template [[host_name("nu_matvec_experts_q5_k")]] kernel void nu_matvec_experts_k_t<true>(device const uchar *, device const float *, device float *, device const uint *, constant ExpertMatvecParams &, uint, uint, uint);
template [[host_name("nu_matvec_experts_q4_k_8")]] kernel void nu_matvec_experts_k_8_t<false>(device const uchar *, device const float *, device float *, device const uint *, constant ExpertMatvecParams &, uint, uint, uint);
template [[host_name("nu_matvec_experts_q5_k_8")]] kernel void nu_matvec_experts_k_8_t<true>(device const uchar *, device const float *, device float *, device const uint *, constant ExpertMatvecParams &, uint, uint, uint);


// Fused gate_up + optional per-expert scale + SITU activation for NVFP4 and
// Q8_0 gathered experts: `ff = rows / 2`. Each SIMD group computes 2 (gate, up)
// pairs (4 rows total, matching the 4-row input reuse of `nu_matvec_experts_*`)
// and writes `situ(s*g, s*u)` directly into `hidden`, skipping the intermediate
// `gate_up` buffer and `nu_situ_mul_rows*` dispatch.
struct ExpertSituParams { uint columns, stride, ff, experts, slots, in_stride, out_stride, row_groups, in_group, flags; float beta, linear_beta; };
inline float nu_situ_eval(float g, float u, float beta, float linear_beta) {
    return beta * nu_tanh(g / beta) * nu_sigmoid(g) * (linear_beta * nu_tanh(u / linear_beta));
}
kernel void nu_matvec_experts_nvfp4_situ(device const uchar * weights [[buffer(0)]],
                                         device const float * input [[buffer(1)]],
                                         device float * output [[buffer(2)]],
                                         device const uint * indices [[buffer(3)]],
                                         device const float * scales [[buffer(4)]],
                                         constant ExpertSituParams & p [[buffer(7)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint sg [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 2u;
    if (row0 >= p.ff) return;
    device const uchar * w = weights + ulong(expert) * ulong(2u * p.ff) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    const uint g0 = row0, g1 = min(row0 + 1u, p.ff - 1u);
    const uint u0 = g0 + p.ff, u1 = g1 + p.ff;
    device const uchar * wg0 = w + ulong(g0) * p.stride;
    device const uchar * wu0 = w + ulong(u0) * p.stride;
    device const uchar * wg1 = w + ulong(g1) * p.stride;
    device const uchar * wu1 = w + ulong(u1) * p.stride;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    const uint units = p.columns / 16u;
    for (uint u = lane; u < units; u += 32u) {
        const uint block_off = (u >> 2) * 36u, s = u & 3u;
        device const float4 * xv = (device const float4 *)(x + u * 16u);
        float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
        ag0 = nu_nvfp4_subblock_fma(wg0 + block_off, s, x0, x1, x2, x3, ag0);
        au0 = nu_nvfp4_subblock_fma(wu0 + block_off, s, x0, x1, x2, x3, au0);
        ag1 = nu_nvfp4_subblock_fma(wg1 + block_off, s, x0, x1, x2, x3, ag1);
        au1 = nu_nvfp4_subblock_fma(wu1 + block_off, s, x0, x1, x2, x3, au1);
    }
    ag0 = simd_sum(ag0); au0 = simd_sum(au0);
    ag1 = simd_sum(ag1); au1 = simd_sum(au1);
    if (lane == 0u) {
        const float sc = (p.flags & 1u) ? scales[expert] : 1.0f;
        out[g0] = nu_situ_eval(ag0 * sc, au0 * sc, p.beta, p.linear_beta);
        if (row0 + 1u < p.ff) out[row0 + 1u] = nu_situ_eval(ag1 * sc, au1 * sc, p.beta, p.linear_beta);
    }
}
kernel void nu_matvec_experts_q8_0_situ(device const uchar * weights [[buffer(0)]],
                                        device const float * input [[buffer(1)]],
                                        device float * output [[buffer(2)]],
                                        device const uint * indices [[buffer(3)]],
                                        device const float * scales [[buffer(4)]],
                                        constant ExpertSituParams & p [[buffer(7)]],
                                        uint group [[threadgroup_position_in_grid]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint slot = group / p.row_groups, local = group % p.row_groups;
    const uint expert = min(indices[slot], p.experts - 1u);
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 2u;
    if (row0 >= p.ff) return;
    device const uchar * w = weights + ulong(expert) * ulong(2u * p.ff) * ulong(p.stride);
    device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
    device float * out = output + ulong(slot) * p.out_stride;
    const uint g0 = row0, g1 = min(row0 + 1u, p.ff - 1u);
    const uint u0 = g0 + p.ff, u1 = g1 + p.ff;
    device const uchar * rows_ptr[4] = { w + ulong(g0) * p.stride, w + ulong(u0) * p.stride, w + ulong(g1) * p.stride, w + ulong(u1) * p.stride };
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint u = lane; u < p.columns / 8u; u += 32u) {
        device const float4 * xv = (device const float4 *)(x + u * 8u);
        float4 x0 = xv[0], x1 = xv[1];
        const uint boff = (u >> 2) * 34u, qoff = 2u + 8u * (u & 3u);
        for (uint r = 0; r < 4u; ++r) {
            device const uchar * b = rows_ptr[r] + boff;
            float d = float(as_type<half>(*(device const ushort *)b));
            packed_ushort4 l = *(device const packed_ushort4 *)(b + qoff);
            a[r] = fma(d, nu_dot(nu_signed_bytes(nu_word(l, 0)), x0, nu_dot(nu_signed_bytes(nu_word(l, 1)), x1, 0.0f)), a[r]);
        }
    }
    for (uint r = 0; r < 4u; ++r) a[r] = simd_sum(a[r]);
    if (lane == 0u) {
        const float sc = (p.flags & 1u) ? scales[expert] : 1.0f;
        out[g0] = nu_situ_eval(a[0] * sc, a[1] * sc, p.beta, p.linear_beta);
        if (row0 + 1u < p.ff) out[row0 + 1u] = nu_situ_eval(a[2] * sc, a[3] * sc, p.beta, p.linear_beta);
    }
}

// Per-distinct-expert verify matvec reading `nu_expert_lists` 32-row tiles:
// each active expert's weight matrix is read once per chunk of up to 4 tokens
// sharing it, with compile-time chunk size `C` branched outside the K-loop and
// one `float4` decoded at a time so accumulators stay in registers without spilling.
struct ExpertDistinctParams {
    uint columns, stride, rows, experts, in_stride, out_stride, row_groups, in_group, flags;
    uint tiles_at, rows_at;
    float beta, linear_beta;
};
template <uint C>
inline void nu_distinct_nvfp4_situ_pair(device const uchar * wg, device const uchar * wu,
                                        device const float * input, device float * output,
                                        device const uint * row_list, uint first, float sc,
                                        uint row, uint lane, ExpertDistinctParams p) {
    device const float * xp[C];
    float ag[C], au[C];
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        xp[j] = input + ulong(row_list[first + j] / p.in_group) * p.in_stride;
        ag[j] = 0.0f;
        au[j] = 0.0f;
    }
    const uint units = p.columns / 16u;
    for (uint u = lane; u < units; u += 32u) {
        const uint block_off = (u >> 2) * 36u, s = u & 3u, u16 = u * 16u;
        {
            device const uchar * b = wg + block_off;
            const float d = nu_ue4m3_scaled(b[s]);
            device const uint * w = (device const uint *)(b + 4u + 8u * s);
            const uint2 q = uint2(w[0], w[1]);
            const float4 w0 = d * nu_e2m1_bits(q.x);
#pragma unroll
            for (uint j = 0; j < C; ++j) ag[j] = nu_dot(w0, *(device const float4 *)(xp[j] + u16), ag[j]);
            const float4 w1 = d * nu_e2m1_bits(q.y);
#pragma unroll
            for (uint j = 0; j < C; ++j) ag[j] = nu_dot(w1, *(device const float4 *)(xp[j] + u16 + 4u), ag[j]);
            const float4 w2 = d * nu_e2m1_bits(q.x >> 4);
#pragma unroll
            for (uint j = 0; j < C; ++j) ag[j] = nu_dot(w2, *(device const float4 *)(xp[j] + u16 + 8u), ag[j]);
            const float4 w3 = d * nu_e2m1_bits(q.y >> 4);
#pragma unroll
            for (uint j = 0; j < C; ++j) ag[j] = nu_dot(w3, *(device const float4 *)(xp[j] + u16 + 12u), ag[j]);
        }
        {
            device const uchar * b = wu + block_off;
            const float d = nu_ue4m3_scaled(b[s]);
            device const uint * w = (device const uint *)(b + 4u + 8u * s);
            const uint2 q = uint2(w[0], w[1]);
            const float4 w0 = d * nu_e2m1_bits(q.x);
#pragma unroll
            for (uint j = 0; j < C; ++j) au[j] = nu_dot(w0, *(device const float4 *)(xp[j] + u16), au[j]);
            const float4 w1 = d * nu_e2m1_bits(q.y);
#pragma unroll
            for (uint j = 0; j < C; ++j) au[j] = nu_dot(w1, *(device const float4 *)(xp[j] + u16 + 4u), au[j]);
            const float4 w2 = d * nu_e2m1_bits(q.x >> 4);
#pragma unroll
            for (uint j = 0; j < C; ++j) au[j] = nu_dot(w2, *(device const float4 *)(xp[j] + u16 + 8u), au[j]);
            const float4 w3 = d * nu_e2m1_bits(q.y >> 4);
#pragma unroll
            for (uint j = 0; j < C; ++j) au[j] = nu_dot(w3, *(device const float4 *)(xp[j] + u16 + 12u), au[j]);
        }
    }
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        const float g = simd_sum(ag[j]);
        const float u = simd_sum(au[j]);
        if (lane == 0u) output[ulong(row_list[first + j]) * p.out_stride + row] = nu_situ_eval(g * sc, u * sc, p.beta, p.linear_beta);
    }
}
kernel void nu_matvec_experts_distinct_nvfp4_situ(device const uchar * weights [[buffer(0)]],
                                                  device const float * input [[buffer(1)]],
                                                  device float * output [[buffer(2)]],
                                                  device const uint * lists [[buffer(3)]],
                                                  device const float * scales [[buffer(4)]],
                                                  constant ExpertDistinctParams & p [[buffer(7)]],
                                                  uint group [[threadgroup_position_in_grid]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_idx = group / p.row_groups;
    if (tile_idx >= lists[0]) return;
    const uint local = group % p.row_groups;
    // 2 (gate, up) pairs per SG (8 pairs/TG), matching decode's 4-row input
    // reuse on single-token experts while staying spill-free for C = 2..4.
    const uint row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 2u;
    if (row0 >= p.rows) return;
    device const uint * tile = lists + p.tiles_at + 3u * tile_idx;
    const uint expert = min(tile[0], p.experts - 1u);
    const uint first = tile[1], count = tile[2];
    device const uchar * w = weights + ulong(expert) * ulong(2u * p.rows) * ulong(p.stride);
    const uint g0 = row0, g1 = min(row0 + 1u, p.rows - 1u);
    device const uchar * wg0 = w + ulong(g0) * p.stride;
    device const uchar * wu0 = w + ulong(g0 + p.rows) * p.stride;
    device const uchar * wg1 = w + ulong(g1) * p.stride;
    device const uchar * wu1 = w + ulong(g1 + p.rows) * p.stride;
    device const uint * row_list = lists + p.rows_at;
    const float sc = (p.flags & 1u) ? scales[expert] : 1.0f;
    for (uint off = 0u; off < count; off += 4u) {
        const uint take = min(4u, count - off);
        if (take == 1u) {
            const uint slot = row_list[first + off];
            device const float * x = input + ulong(slot / p.in_group) * p.in_stride;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            const uint units = p.columns / 16u;
            for (uint u = lane; u < units; u += 32u) {
                const uint block_off = (u >> 2) * 36u, s = u & 3u;
                device const float4 * xv = (device const float4 *)(x + u * 16u);
                const float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
                ag0 = nu_nvfp4_subblock_fma(wg0 + block_off, s, x0, x1, x2, x3, ag0);
                au0 = nu_nvfp4_subblock_fma(wu0 + block_off, s, x0, x1, x2, x3, au0);
                ag1 = nu_nvfp4_subblock_fma(wg1 + block_off, s, x0, x1, x2, x3, ag1);
                au1 = nu_nvfp4_subblock_fma(wu1 + block_off, s, x0, x1, x2, x3, au1);
            }
            ag0 = simd_sum(ag0); au0 = simd_sum(au0);
            ag1 = simd_sum(ag1); au1 = simd_sum(au1);
            if (lane == 0u) {
                device float * out = output + ulong(slot) * p.out_stride;
                out[g0] = nu_situ_eval(ag0 * sc, au0 * sc, p.beta, p.linear_beta);
                if (row0 + 1u < p.rows) out[row0 + 1u] = nu_situ_eval(ag1 * sc, au1 * sc, p.beta, p.linear_beta);
            }
        } else {
            switch (take) {
                case 2u:
                    nu_distinct_nvfp4_situ_pair<2u>(wg0, wu0, input, output, row_list, first + off, sc, g0, lane, p);
                    if (row0 + 1u < p.rows) nu_distinct_nvfp4_situ_pair<2u>(wg1, wu1, input, output, row_list, first + off, sc, row0 + 1u, lane, p);
                    break;
                case 3u:
                    nu_distinct_nvfp4_situ_pair<3u>(wg0, wu0, input, output, row_list, first + off, sc, g0, lane, p);
                    if (row0 + 1u < p.rows) nu_distinct_nvfp4_situ_pair<3u>(wg1, wu1, input, output, row_list, first + off, sc, row0 + 1u, lane, p);
                    break;
                default:
                    nu_distinct_nvfp4_situ_pair<4u>(wg0, wu0, input, output, row_list, first + off, sc, g0, lane, p);
                    if (row0 + 1u < p.rows) nu_distinct_nvfp4_situ_pair<4u>(wg1, wu1, input, output, row_list, first + off, sc, row0 + 1u, lane, p);
                    break;
            }
        }
    }
}

template <uint C>
inline void nu_distinct_q8_0_situ_chunk(device const uchar * wg, device const uchar * wu,
                                        device const float * input, device float * output,
                                        device const uint * row_list, uint first, float sc,
                                        uint row, uint lane, ExpertDistinctParams p) {
    uint in_rows[C];
    float ag[C], au[C];
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        in_rows[j] = row_list[first + j] / p.in_group;
        ag[j] = 0.0f;
        au[j] = 0.0f;
    }
    const uint units = p.columns / 8u;
    for (uint u = lane; u < units; u += 32u) {
        const uint boff = (u >> 2) * 34u, qoff = 2u + 8u * (u & 3u);
        device const uchar * bg = wg + boff;
        const float dg = float(as_type<half>(*(device const ushort *)bg));
        const packed_ushort4 lg = *(device const packed_ushort4 *)(bg + qoff);
        const float4 wg0 = nu_signed_bytes(nu_word(lg, 0)), wg1 = nu_signed_bytes(nu_word(lg, 1));
        device const uchar * bu = wu + boff;
        const float du = float(as_type<half>(*(device const ushort *)bu));
        const packed_ushort4 lu = *(device const packed_ushort4 *)(bu + qoff);
        const float4 wu0 = nu_signed_bytes(nu_word(lu, 0)), wu1 = nu_signed_bytes(nu_word(lu, 1));
#pragma unroll
        for (uint j = 0; j < C; ++j) {
            device const float4 * xv = (device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u * 8u);
            const float4 x0 = xv[0], x1 = xv[1];
            ag[j] = fma(dg, nu_dot(wg0, x0, nu_dot(wg1, x1, 0.0f)), ag[j]);
            au[j] = fma(du, nu_dot(wu0, x0, nu_dot(wu1, x1, 0.0f)), au[j]);
        }
    }
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        const float g = simd_sum(ag[j]);
        const float u = simd_sum(au[j]);
        if (lane == 0u) output[ulong(row_list[first + j]) * p.out_stride + row] = nu_situ_eval(g * sc, u * sc, p.beta, p.linear_beta);
    }
}
kernel void nu_matvec_experts_distinct_q8_0_situ(device const uchar * weights [[buffer(0)]],
                                                 device const float * input [[buffer(1)]],
                                                 device float * output [[buffer(2)]],
                                                 device const uint * lists [[buffer(3)]],
                                                 device const float * scales [[buffer(4)]],
                                                 constant ExpertDistinctParams & p [[buffer(7)]],
                                                 uint group [[threadgroup_position_in_grid]],
                                                 uint sg [[simdgroup_index_in_threadgroup]],
                                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_idx = group / p.row_groups;
    if (tile_idx >= lists[0]) return;
    const uint local = group % p.row_groups;
    const uint row = local * NU_MATVEC_SIMDGROUPS + sg;
    if (row >= p.rows) return;
    device const uint * tile = lists + p.tiles_at + 3u * tile_idx;
    const uint expert = min(tile[0], p.experts - 1u);
    const uint first = tile[1], count = tile[2];
    device const uchar * w = weights + ulong(expert) * ulong(2u * p.rows) * ulong(p.stride);
    device const uchar * wg = w + ulong(row) * p.stride;
    device const uchar * wu = w + ulong(row + p.rows) * p.stride;
    device const uint * row_list = lists + p.rows_at;
    const float sc = (p.flags & 1u) ? scales[expert] : 1.0f;
    for (uint off = 0u; off < count; off += 4u) {
        const uint take = min(4u, count - off);
        switch (take) {
            case 1u: nu_distinct_q8_0_situ_chunk<1u>(wg, wu, input, output, row_list, first + off, sc, row, lane, p); break;
            case 2u: nu_distinct_q8_0_situ_chunk<2u>(wg, wu, input, output, row_list, first + off, sc, row, lane, p); break;
            case 3u: nu_distinct_q8_0_situ_chunk<3u>(wg, wu, input, output, row_list, first + off, sc, row, lane, p); break;
            default: nu_distinct_q8_0_situ_chunk<4u>(wg, wu, input, output, row_list, first + off, sc, row, lane, p); break;
        }
    }
}

template <uint C>
inline void nu_distinct_nvfp4_8_chunk(device const uchar * w0_ptr, device const uchar * w1_ptr,
                                      device const float * input, device float * output,
                                      device const uint * row_list, uint first, uint row0, uint slane, ExpertDistinctParams p) {
    uint in_rows[C];
    float a0[C], a1[C];
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        in_rows[j] = row_list[first + j] / p.in_group;
        a0[j] = 0.0f;
        a1[j] = 0.0f;
    }
    const uint units = p.columns / 16u;
    if constexpr (C == 1u) {
        device const float * x = input + ulong(in_rows[0]) * p.in_stride;
        for (uint u = slane; u < units; u += 8u) {
            const uint block_off = (u >> 2) * 36u, s = u & 3u;
            device const float4 * xv = (device const float4 *)(x + u * 16u);
            const float4 x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
            a0[0] = nu_nvfp4_subblock_fma(w0_ptr + block_off, s, x0, x1, x2, x3, a0[0]);
            a1[0] = nu_nvfp4_subblock_fma(w1_ptr + block_off, s, x0, x1, x2, x3, a1[0]);
        }
    } else {
        for (uint u = slane; u < units; u += 8u) {
            const uint block_off = (u >> 2) * 36u, s = u & 3u, u16 = u * 16u;
            {
                device const uchar * b = w0_ptr + block_off;
                const float d = nu_ue4m3_scaled(b[s]);
                device const uint * w = (device const uint *)(b + 4u + 8u * s);
                const uint2 q = uint2(w[0], w[1]);
                const float4 w0 = d * nu_e2m1_bits(q.x);
#pragma unroll
                for (uint j = 0; j < C; ++j) a0[j] = nu_dot(w0, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16), a0[j]);
                const float4 w1 = d * nu_e2m1_bits(q.y);
#pragma unroll
                for (uint j = 0; j < C; ++j) a0[j] = nu_dot(w1, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 4u), a0[j]);
                const float4 w2 = d * nu_e2m1_bits(q.x >> 4);
#pragma unroll
                for (uint j = 0; j < C; ++j) a0[j] = nu_dot(w2, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 8u), a0[j]);
                const float4 w3 = d * nu_e2m1_bits(q.y >> 4);
#pragma unroll
                for (uint j = 0; j < C; ++j) a0[j] = nu_dot(w3, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 12u), a0[j]);
            }
            {
                device const uchar * b = w1_ptr + block_off;
                const float d = nu_ue4m3_scaled(b[s]);
                device const uint * w = (device const uint *)(b + 4u + 8u * s);
                const uint2 q = uint2(w[0], w[1]);
                const float4 w0 = d * nu_e2m1_bits(q.x);
#pragma unroll
                for (uint j = 0; j < C; ++j) a1[j] = nu_dot(w0, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16), a1[j]);
                const float4 w1 = d * nu_e2m1_bits(q.y);
#pragma unroll
                for (uint j = 0; j < C; ++j) a1[j] = nu_dot(w1, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 4u), a1[j]);
                const float4 w2 = d * nu_e2m1_bits(q.x >> 4);
#pragma unroll
                for (uint j = 0; j < C; ++j) a1[j] = nu_dot(w2, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 8u), a1[j]);
                const float4 w3 = d * nu_e2m1_bits(q.y >> 4);
#pragma unroll
                for (uint j = 0; j < C; ++j) a1[j] = nu_dot(w3, *(device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u16 + 12u), a1[j]);
            }
        }
    }
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        float v0 = a0[j], v1 = a1[j];
        v0 += simd_shuffle_xor(v0, 4u); v0 += simd_shuffle_xor(v0, 2u); v0 += simd_shuffle_xor(v0, 1u);
        v1 += simd_shuffle_xor(v1, 4u); v1 += simd_shuffle_xor(v1, 2u); v1 += simd_shuffle_xor(v1, 1u);
        if (slane == 0u && row0 < p.rows) {
            device float * dst = output + ulong(row_list[first + j]) * p.out_stride;
            dst[row0] = v0;
            if (row0 + 1u < p.rows) dst[row0 + 1u] = v1;
        }
    }
}
kernel void nu_matvec_experts_distinct_nvfp4_8(device const uchar * weights [[buffer(0)]],
                                               device const float * input [[buffer(1)]],
                                               device float * output [[buffer(2)]],
                                               device const uint * lists [[buffer(3)]],
                                               constant ExpertDistinctParams & p [[buffer(7)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_idx = group / p.row_groups;
    if (tile_idx >= lists[0]) return;
    const uint local = group % p.row_groups;
    const uint sg_row0 = (local * NU_MATVEC_SIMDGROUPS + sg) * 8u;
    if (sg_row0 >= p.rows) return;
    const uint row0 = sg_row0 + (lane >> 3) * 2u;
    const uint r0 = min(row0, p.rows - 1u), r1 = min(row0 + 1u, p.rows - 1u);
    const uint slane = lane & 7u;
    device const uint * tile = lists + p.tiles_at + 3u * tile_idx;
    const uint expert = min(tile[0], p.experts - 1u);
    const uint first = tile[1], count = tile[2];
    device const uchar * w = weights + ulong(expert) * ulong(p.rows) * ulong(p.stride);
    device const uchar * w0_ptr = w + ulong(r0) * p.stride;
    device const uchar * w1_ptr = w + ulong(r1) * p.stride;
    device const uint * row_list = lists + p.rows_at;
    for (uint off = 0u; off < count; off += 4u) {
        const uint take = min(4u, count - off);
        switch (take) {
            case 1u: nu_distinct_nvfp4_8_chunk<1u>(w0_ptr, w1_ptr, input, output, row_list, first + off, row0, slane, p); break;
            case 2u: nu_distinct_nvfp4_8_chunk<2u>(w0_ptr, w1_ptr, input, output, row_list, first + off, row0, slane, p); break;
            case 3u: nu_distinct_nvfp4_8_chunk<3u>(w0_ptr, w1_ptr, input, output, row_list, first + off, row0, slane, p); break;
            default: nu_distinct_nvfp4_8_chunk<4u>(w0_ptr, w1_ptr, input, output, row_list, first + off, row0, slane, p); break;
        }
    }
}

template <uint C>
inline void nu_distinct_q8_0_16_chunk(device const uchar * wr, device const float * input, device float * output,
                                      device const uint * row_list, uint first, uint row, uint slane, ExpertDistinctParams p) {
    uint in_rows[C];
    float a[C];
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        in_rows[j] = row_list[first + j] / p.in_group;
        a[j] = 0.0f;
    }
    const uint units = p.columns / 8u;
    for (uint u = slane; u < units; u += 16u) {
        device const uchar * b = wr + (u >> 2) * 34u;
        const float d = float(as_type<half>(*(device const ushort *)b));
        const packed_ushort4 l = *(device const packed_ushort4 *)(b + 2u + 8u * (u & 3u));
        const float4 w0 = nu_signed_bytes(nu_word(l, 0)), w1 = nu_signed_bytes(nu_word(l, 1));
#pragma unroll
        for (uint j = 0; j < C; ++j) {
            device const float4 * xv = (device const float4 *)(input + ulong(in_rows[j]) * p.in_stride + u * 8u);
            a[j] = fma(d, nu_dot(w0, xv[0], nu_dot(w1, xv[1], 0.0f)), a[j]);
        }
    }
#pragma unroll
    for (uint j = 0; j < C; ++j) {
        float v = a[j];
        v += simd_shuffle_xor(v, 8u);
        v += simd_shuffle_xor(v, 4u);
        v += simd_shuffle_xor(v, 2u);
        v += simd_shuffle_xor(v, 1u);
        if (slane == 0u) output[ulong(row_list[first + j]) * p.out_stride + row] = v;
    }
}
kernel void nu_matvec_experts_distinct_q8_0_16(device const uchar * weights [[buffer(0)]],
                                               device const float * input [[buffer(1)]],
                                               device float * output [[buffer(2)]],
                                               device const uint * lists [[buffer(3)]],
                                               constant ExpertDistinctParams & p [[buffer(7)]],
                                               uint group [[threadgroup_position_in_grid]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_idx = group / p.row_groups;
    if (tile_idx >= lists[0]) return;
    const uint local = group % p.row_groups;
    const uint row = (local * NU_MATVEC_SIMDGROUPS + sg) * 2u + (lane >> 4);
    if (row >= p.rows) return;
    const uint slane = lane & 15u;
    device const uint * tile = lists + p.tiles_at + 3u * tile_idx;
    const uint expert = min(tile[0], p.experts - 1u);
    const uint first = tile[1], count = tile[2];
    device const uchar * wr = weights + (ulong(expert) * ulong(p.rows) + ulong(row)) * ulong(p.stride);
    device const uint * row_list = lists + p.rows_at;
    for (uint off = 0u; off < count; off += 4u) {
        const uint take = min(4u, count - off);
        switch (take) {
            case 1u: nu_distinct_q8_0_16_chunk<1u>(wr, input, output, row_list, first + off, row, slane, p); break;
            case 2u: nu_distinct_q8_0_16_chunk<2u>(wr, input, output, row_list, first + off, row, slane, p); break;
            case 3u: nu_distinct_q8_0_16_chunk<3u>(wr, input, output, row_list, first + off, row, slane, p); break;
            default: nu_distinct_q8_0_16_chunk<4u>(wr, input, output, row_list, first + off, row, slane, p); break;
        }
    }
}

// Fused decode FFN tail: combineExperts + static shortConvolution + history
// shift + residual add (`cur[c] += (x + conv(x)) / root`). Single token only.
struct CombineConvAddParams { uint columns, slots, in_stride, experts, taps, flags; float root; };
kernel void nu_combine_conv_add(device const float * values [[buffer(0)]],
                                device const float * weights [[buffer(1)]],
                                device const uint * indices [[buffer(2)]],
                                device const float * scales [[buffer(3)]],
                                device float * history [[buffer(4)]],
                                device const float * conv_w [[buffer(5)]],
                                device float * cur [[buffer(6)]],
                                constant CombineConvAddParams & p [[buffer(7)]],
                                uint c [[thread_position_in_grid]]) {
    if (c >= p.columns) return;
    float x = 0.0f;
    for (uint s = 0; s < p.slots; ++s) {
        float w = weights[s];
        if (p.flags & 1u) w *= scales[min(indices[s], p.experts - 1u)];
        x = fma(w, values[ulong(s) * p.in_stride + c], x);
    }
    const uint taps = p.taps, n = taps - 1u;
    float conv = x * conv_w[c * taps + taps - 1u];
    for (uint tap = 0; tap < n; ++tap) conv += history[c * n + tap] * conv_w[c * taps + tap];
    for (uint tap = 0; tap + 1u < n; ++tap) history[c * n + tap] = history[c * n + tap + 1u];
    if (n > 0u) history[c * n + n - 1u] = x;
    cur[c] += (x + conv) / p.root;
}

// Router: one 256-thread group per row of logits selects `k` experts by
// (logit desc, index asc) — the comparison is on the logits, not the
// probabilities, so rounding in `exp` cannot reorder near-ties — and writes
// their softmax probabilities renormalized to sum one, the sum clamped
// below at the smallest F16 normal as the CPU reference does. `experts`
// is at most 256 (one logit per thread) and `k` at most NU_ROUTE_MAX_K.
#define NU_ROUTE_MAX_K 64
struct RouteParams { uint experts, k, rows, in_stride; };
kernel void nu_route(device const float * logits [[buffer(0)]],
                     device uint * indices [[buffer(1)]],
                     device float * weights [[buffer(2)]],
                     constant RouteParams & p [[buffer(7)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_position_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    threadgroup uint partial_index[8];
    threadgroup float selected[NU_ROUTE_MAX_K];
    const bool live = tid < p.experts;
    device const float * x = logits + ulong(row) * p.in_stride;
    float logit = live ? x[tid] : -INFINITY;
    float m = simd_max(logit);
    if (lane == 0) partial[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < 8; ++i) m = max(m, partial[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float e = live ? exp(logit - m) : 0.0f;
    float total = simd_sum(e);
    if (lane == 0) partial[sg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    const float probability = e / total;
    bool taken = !live;
    float sum = 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // partials free for reuse
        float v = taken ? -INFINITY : logit; uint idx = taken ? 0xffffffffu : tid;
        for (uint offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset); uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { partial[sg] = v; partial_index[sg] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = partial[0]; idx = partial_index[0];
        for (uint i = 1; i < 8; ++i) if (partial[i] > v || (partial[i] == v && partial_index[i] < idx)) { v = partial[i]; idx = partial_index[i]; }
        if (tid == idx) { taken = true; selected[r] = probability; indices[ulong(row) * p.k + r] = idx; }
        sum += (tid == idx) ? probability : 0.0f;
    }
    // Every thread adds the same winners in the same order once summed
    // across the group: reduce the per-thread contributions (at most one
    // nonzero per selected expert) so the total matches a serial sum.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float group_sum = simd_sum(sum);
    if (lane == 0) partial[sg] = group_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    group_sum = 0.0f;
    for (uint i = 0; i < 8; ++i) group_sum += partial[i];
    if (tid < p.k) weights[ulong(row) * p.k + tid] = selected[tid] / max(group_sum, 6.103515625e-5f);
}

// Weighted sum of the slots' projections: out[row][c] = Σ_s w[row][s] ·
// scale[e_s] · y[row·slots + s][c], the per-expert scale only with flag 1.
// 2-D grid `(ceil(units / 256), rows)`; flag 2 selects `float4` loads/stores.
struct CombineParams { uint columns, slots, rows, in_stride, out_stride, experts, flags; };
kernel void nu_combine_experts(device const float * values [[buffer(0)]],
                               device const float * weights [[buffer(1)]],
                               device const uint * indices [[buffer(2)]],
                               device const float * scales [[buffer(3)]],
                               device float * output [[buffer(4)]],
                               constant CombineParams & p [[buffer(7)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint row = gid.y;
    if (row >= p.rows) return;
    const uint col = gid.x * 256u + tid;
    if ((p.flags & 2u) != 0u) {
        if (col >= (p.columns >> 2)) return;
        float4 acc = float4(0.0f);
        for (uint s = 0; s < p.slots; ++s) {
            const uint slot = row * p.slots + s;
            float w = weights[slot];
            if ((p.flags & 1u) != 0u) w *= scales[min(indices[slot], p.experts - 1u)];
            const float4 v = ((device const float4 *)(values + ulong(slot) * p.in_stride))[col];
            acc = fma(w, v, acc);
        }
        ((device float4 *)(output + ulong(row) * p.out_stride))[col] = acc;
        return;
    }
    if (col >= p.columns) return;
    float acc = 0.0f;
    for (uint s = 0; s < p.slots; ++s) {
        const uint slot = row * p.slots + s;
        float w = weights[slot];
        if ((p.flags & 1u) != 0u) w *= scales[min(indices[slot], p.experts - 1u)];
        acc = fma(w, values[ulong(slot) * p.in_stride + col], acc);
    }
    output[ulong(row) * p.out_stride + col] = acc;
}

// A gated shared expert's add, one 256-thread group per row:
// x[row][c] += sigmoid(gate · input[row]) · y[row][c], the gate a vector
// of `width` (Qwen3.5-MoE's `ffn_gate_inp_shexp`).
struct SharedExpertParams { uint width, rows, in_stride, stride; };
kernel void nu_shared_expert_add(device float * x [[buffer(0)]],
                                 device const float * y [[buffer(1)]],
                                 device const float * gate [[buffer(2)]],
                                 device const float * input [[buffer(3)]],
                                 constant SharedExpertParams & p [[buffer(7)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[8];
    device const float * in = input + ulong(row) * p.in_stride;
    float sum = 0.0f;
    for (uint c = tid; c < p.width; c += 256) sum = fma(gate[c], in[c], sum);
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    const float g = nu_sigmoid(total);
    device float * out = x + ulong(row) * p.stride;
    device const float * add = y + ulong(row) * p.stride;
    for (uint c = tid; c < p.width; c += 256) out[c] = fma(g, add[c], out[c]);
}

// Gated GELU over `rows` strided rows: out[r][i] = gelu(gate[r][i]) · up[r][i]
// (the up half of a fused gate-up row is `up` bound at its offset).
struct GeluRowsParams { uint width, rows, gate_stride, up_stride, out_stride; };
kernel void nu_gelu_mul_rows(device const float * gate [[buffer(0)]],
                             device const float * up [[buffer(1)]],
                             device float * output [[buffer(2)]],
                             constant GeluRowsParams & p [[buffer(7)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    uint row = id / p.width, i = id % p.width;
    output[ulong(row) * p.out_stride + i] = nu_gelu(gate[ulong(row) * p.gate_stride + i]) * up[ulong(row) * p.up_stride + i];
}

// Row lists for the prefill path: one 256-thread group turns the routing of
// a chunk (`n` = tokens · k slot rows, `indices[i]` the expert of slot row
// i) into the `lists` buffer of u32 words the gathered matmul reads:
//   [0] tile32 count, [1] n,
//   [2 .. 2 + experts] exclusive prefix sum of the per-expert counts,
//   [experts + 3 ..) `max_tiles` tiles of (expert, first, count): the 32-row
//       tiles of each expert's rows (used by the generic F32 fallback),
//   [rows_at ..) `n` slot indices grouped by expert,
//   [pos_experts_at ..) `n` expert ids in the same expert-grouped order,
//   [counts_at .. counts_at + 3) tile counts for the specialized 64 / 32 / 16
//       buckets (rem >= 49 -> 64, 17..48 -> 32 + optional 16, 1..16 -> 16),
//       followed by their (expert, first, count) tile tables.
// Indices are clamped so a corrupt routing buffer stays in bounds.
#define NU_LISTS_MAX_EXPERTS 256
struct ExpertListsParams { uint experts, n, max_tiles, rows_at, pos_experts_at, counts_at, tiles64_at, max_tiles64, tiles32s_at, max_tiles32s, tiles16s_at, max_tiles16s; };
kernel void nu_expert_lists(device const uint * indices [[buffer(0)]],
                            device uint * lists [[buffer(1)]],
                            constant ExpertListsParams & p [[buffer(7)]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint cursor[NU_LISTS_MAX_EXPERTS];
    threadgroup uint offset[NU_LISTS_MAX_EXPERTS];
    threadgroup uint sg_tot[5][8];
    if (tid < p.experts) atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.n; i += 256u) atomic_fetch_add_explicit(&cursor[min(indices[i], p.experts - 1u)], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool live = tid < p.experts;
    const uint count = live ? atomic_load_explicit(&cursor[tid], memory_order_relaxed) : 0u;
    const uint nt = (count + 31u) >> 5;
    uint c64 = 0u, c32 = 0u, c16 = 0u;
    {
        uint rem = count;
        while (rem >= 49u) { ++c64; rem -= min(64u, rem); }
        if (rem >= 17u) { ++c32; rem -= min(32u, rem); }
        if (rem > 0u) { ++c16; }
    }
    const uint ex_c = simd_prefix_exclusive_sum(count);
    const uint ex_t = simd_prefix_exclusive_sum(nt);
    const uint ex_64 = simd_prefix_exclusive_sum(c64);
    const uint ex_32 = simd_prefix_exclusive_sum(c32);
    const uint ex_16 = simd_prefix_exclusive_sum(c16);
    if (lane == 31u) {
        sg_tot[0][sg] = ex_c + count;
        sg_tot[1][sg] = ex_t + nt;
        sg_tot[2][sg] = ex_64 + c64;
        sg_tot[3][sg] = ex_32 + c32;
        sg_tot[4][sg] = ex_16 + c16;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_c = 0u, base_t = 0u, base_64 = 0u, base_32 = 0u, base_16 = 0u;
    for (uint s = 0u; s < sg; ++s) {
        base_c += sg_tot[0][s];
        base_t += sg_tot[1][s];
        base_64 += sg_tot[2][s];
        base_32 += sg_tot[3][s];
        base_16 += sg_tot[4][s];
    }
    if (live) {
        const uint start = base_c + ex_c;
        offset[tid] = start;
        lists[2u + tid] = start;
        atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
        if (count > 0u) {
            device uint * tile = lists + p.experts + 3u;
            uint ti = base_t + ex_t;
            for (uint t = 0u; t < count && ti < p.max_tiles; t += 32u, ++ti) {
                tile[3u * ti] = tid; tile[3u * ti + 1u] = start + t; tile[3u * ti + 2u] = min(32u, count - t);
            }
            device uint * t64 = lists + p.tiles64_at;
            device uint * t32 = lists + p.tiles32s_at;
            device uint * t16 = lists + p.tiles16s_at;
            uint rem = count, off = start;
            uint i64 = base_64 + ex_64;
            while (rem >= 49u && i64 < p.max_tiles64) {
                const uint take = min(64u, rem);
                t64[3u * i64] = tid; t64[3u * i64 + 1u] = off; t64[3u * i64 + 2u] = take;
                ++i64; off += take; rem -= take;
            }
            uint i32 = base_32 + ex_32;
            if (rem >= 17u && i32 < p.max_tiles32s) {
                const uint take = min(32u, rem);
                t32[3u * i32] = tid; t32[3u * i32 + 1u] = off; t32[3u * i32 + 2u] = take;
                off += take; rem -= take;
            }
            uint i16 = base_16 + ex_16;
            if (rem > 0u && i16 < p.max_tiles16s) {
                t16[3u * i16] = tid; t16[3u * i16 + 1u] = off; t16[3u * i16 + 2u] = rem;
            }
        }
    }
    if (tid == 0u) {
        uint tot_c = 0u, tot_t = 0u, tot_64 = 0u, tot_32 = 0u, tot_16 = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            tot_c += sg_tot[0][s];
            tot_t += sg_tot[1][s];
            tot_64 += sg_tot[2][s];
            tot_32 += sg_tot[3][s];
            tot_16 += sg_tot[4][s];
        }
        lists[2u + p.experts] = tot_c;
        lists[0] = min(tot_t, p.max_tiles);
        lists[1] = tot_c;
        lists[p.counts_at] = min(tot_64, p.max_tiles64);
        lists[p.counts_at + 1u] = min(tot_32, p.max_tiles32s);
        lists[p.counts_at + 2u] = min(tot_16, p.max_tiles16s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint * rows = lists + p.rows_at;
    device uint * pos_experts = lists + p.pos_experts_at;
    for (uint i = tid; i < p.n; i += 256u) {
        const uint e = min(indices[i], p.experts - 1u);
        const uint pos = offset[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
        rows[pos] = i;
        pos_experts[pos] = e;
    }
}


// SITU over strided rows (`cpu.situ`): out = β·tanh(g/β)·σ(g) ·
// λ·tanh(u/λ) for gate g and up u. SCALED multiplies both of row r by
// `scales[indices[r]]` first (an expert's gate-up factor; the index
// clamped to `experts − 1`).
struct SituRowsParams { uint width; uint rows; uint gate_stride; uint up_stride; uint out_stride; float beta; float linear_beta; uint experts; };
template <bool SCALED>
kernel void nu_situ_mul_rows_t(device const float * gate [[buffer(0)]],
                               device const float * up [[buffer(1)]],
                               device float * output [[buffer(2)]],
                               device const uint * indices [[buffer(3)]],
                               device const float * scales [[buffer(4)]],
                               constant SituRowsParams & p [[buffer(7)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    const uint row = id / p.width, i = id % p.width;
    float g = gate[ulong(row) * p.gate_stride + i], u = up[ulong(row) * p.up_stride + i];
    if (SCALED) {
        const float s = scales[min(indices[row], p.experts - 1)];
        g *= s;
        u *= s;
    }
    output[ulong(row) * p.out_stride + i] = p.beta * nu_tanh(g / p.beta) * nu_sigmoid(g) * (p.linear_beta * nu_tanh(u / p.linear_beta));
}
template [[host_name("nu_situ_mul_rows")]] kernel void nu_situ_mul_rows_t<false>(device const float *, device const float *, device float *, device const uint *, device const float *, constant SituRowsParams &, uint);
template [[host_name("nu_situ_mul_rows_scaled")]] kernel void nu_situ_mul_rows_t<true>(device const float *, device const float *, device float *, device const uint *, device const float *, constant SituRowsParams &, uint);

// Vectorized F32 -> F16 SITU over strided rows (width, strides multiples of 4,
// 16-byte-aligned gate/up, 8-byte-aligned half output): 2-D grid (col4, row)
// avoids integer div/mod and halves `hidden` memory traffic for expert down.
template <bool SCALED>
kernel void nu_situ_mul_rows_h_t(device const float * gate [[buffer(0)]],
                                 device const float * up [[buffer(1)]],
                                 device half * output [[buffer(2)]],
                                 device const uint * indices [[buffer(3)]],
                                 device const float * scales [[buffer(4)]],
                                 constant SituRowsParams & p [[buffer(7)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const uint c4 = gid.x, row = gid.y;
    if (c4 * 4u >= p.width || row >= p.rows) return;
    float4 g = ((device const float4 *)(gate + ulong(row) * p.gate_stride))[c4];
    float4 u = ((device const float4 *)(up + ulong(row) * p.up_stride))[c4];
    if (SCALED) {
        const float s = scales[min(indices[row], p.experts - 1u)];
        g *= s;
        u *= s;
    }
    const float4 res = float4(
        nu_situ_eval(g.x, u.x, p.beta, p.linear_beta),
        nu_situ_eval(g.y, u.y, p.beta, p.linear_beta),
        nu_situ_eval(g.z, u.z, p.beta, p.linear_beta),
        nu_situ_eval(g.w, u.w, p.beta, p.linear_beta));
    ((device half4 *)(output + ulong(row) * p.out_stride))[c4] = half4(res);
}
template [[host_name("nu_situ_mul_rows_h")]] kernel void nu_situ_mul_rows_h_t<false>(device const float *, device const float *, device half *, device const uint *, device const float *, constant SituRowsParams &, uint2);
template [[host_name("nu_situ_mul_rows_h_scaled")]] kernel void nu_situ_mul_rows_h_t<true>(device const float *, device const float *, device half *, device const uint *, device const float *, constant SituRowsParams &, uint2);

// The biased sigmoid router (`cpu.experts.routeBiased`): one 256-thread
// group per row selects `k` experts by (σ(logit) + bias desc, index asc);
// the bias steers the choice only. A chosen expert's weight is its gate
// σ(logit) over the chosen gates' sum (in selection order) plus 1e-20,
// times `scale`. Bounds as `nu_route`. The F32 sigmoid can rank two
// experts within an ulp of a tie apart from the CPU's; a NaN logit ranks
// last, so every slot is written.
struct RouteBiasedParams { uint experts, k, rows, in_stride; float scale; };
kernel void nu_route_biased(device const float * logits [[buffer(0)]],
                            device const float * bias [[buffer(1)]],
                            device uint * indices [[buffer(2)]],
                            device float * weights [[buffer(3)]],
                            constant RouteBiasedParams & p [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    threadgroup uint partial_index[8];
    threadgroup float selected[NU_ROUTE_MAX_K];
    const bool live = tid < p.experts;
    const float gate = live ? nu_sigmoid(logits[ulong(row) * p.in_stride + tid]) : 0.0f;
    const float biased = live ? gate + bias[tid] : -INFINITY;
    const float value = isnan(biased) ? -INFINITY : biased;
    bool taken = !live;
    for (uint r = 0; r < p.k; ++r) {
        threadgroup_barrier(mem_flags::mem_threadgroup); // partials free for reuse
        float v = taken ? -INFINITY : value; uint idx = taken ? 0xffffffffu : tid;
        for (uint offset = 16; offset > 0; offset >>= 1) {
            float ov = simd_shuffle_down(v, offset); uint oi = simd_shuffle_down(idx, offset);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { partial[sg] = v; partial_index[sg] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = partial[0]; idx = partial_index[0];
        for (uint i = 1; i < 8; ++i) if (partial[i] > v || (partial[i] == v && partial_index[i] < idx)) { v = partial[i]; idx = partial_index[i]; }
        if (tid == idx) { taken = true; selected[r] = gate; indices[ulong(row) * p.k + r] = idx; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < p.k) {
        float total = 0.0f;
        for (uint r = 0; r < p.k; ++r) total += selected[r];
        weights[ulong(row) * p.k + tid] = selected[tid] / (total + 1e-20f) * p.scale;
    }
}

// Single-SIMD-group `nu_route_biased` for `experts <= 128` and `k <= 16`:
// 4 experts per lane in registers, zero threadgroup memory and zero barriers.
kernel void nu_route_biased_128(device const float * logits [[buffer(0)]],
                                device const float * bias [[buffer(1)]],
                                device uint * indices [[buffer(2)]],
                                device float * weights [[buffer(3)]],
                                constant RouteBiasedParams & p [[buffer(7)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    float gate[4], val[4];
    bool taken[4];
    device const float * x = logits + ulong(row) * p.in_stride;
    for (uint j = 0; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        const bool live = e < p.experts;
        const float g = live ? nu_sigmoid(x[e]) : 0.0f;
        const float b = live ? g + bias[e] : -INFINITY;
        gate[j] = g;
        val[j] = isnan(b) ? -INFINITY : b;
        taken[j] = !live;
    }
    float sel[16];
    uint sel_idx[16];
    float total = 0.0f;
    for (uint r = 0; r < p.k; ++r) {
        float v = -INFINITY;
        uint idx = 0xffffffffu;
        float g = 0.0f;
        for (uint j = 0; j < 4u; ++j) {
            if (!taken[j]) {
                const uint e = lane + 32u * j;
                if (val[j] > v || (val[j] == v && e < idx)) { v = val[j]; idx = e; g = gate[j]; }
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_down(v, off);
            const uint oi = simd_shuffle_down(idx, off);
            const float og = simd_shuffle_down(g, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; g = og; }
        }
        const uint win = simd_broadcast_first(idx);
        const float wg = simd_broadcast_first(g);
        if (lane == (win & 31u)) taken[win >> 5] = true;
        if (lane == 0u) {
            sel[r] = wg;
            sel_idx[r] = win;
            total += wg;
        }
    }
    if (lane == 0u) {
        const float denom = total + 1e-20f;
        for (uint r = 0; r < p.k; ++r) {
            indices[ulong(row) * p.k + r] = sel_idx[r];
            weights[ulong(row) * p.k + r] = sel[r] / denom * p.scale;
        }
    }
}
