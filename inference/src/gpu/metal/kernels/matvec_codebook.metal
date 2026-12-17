// ---------------------------------------------------------------------------
// The codebook encodings (IQ3_XXS, IQ3_S; block layouts in
// dequant.metal). A grid entry holds eight magnitudes below 64, one per byte.
// Two bytes masked into the low bits of a half pair are the F16 subnormals
// q·2^-24, exact, and the signs are XOR'd into the half sign bits; the 2^24
// joins the block scale. No integer-to-float conversion or integer multiply
// per value: those share the integer and complex pipe, the one that bounds
// these kernels (docs/engine/apple-gpu.md). An octet's values pair as (0,2),
// (1,3) from its low word and (4,6), (5,7) from its high word;
// `nu_octet_dot` pairs the inputs the same way. With a one-hot input the sum
// is ±q·2^-24 exactly, so the result is the CPU decoder's multiplier · q.
struct NuOctet { half2 v02, v13, v46, v57; };
inline half2 nu_signed_pair(uint bits, uint mask) { return as_type<half2>(bits ^ (mask & 0x80008000u)); }
// Bit j of `signs` negates value j. `u` holds bits j and j+2 sixteen apart,
// so one shift puts a pair's two signs on bits 15 and 31.
inline NuOctet nu_signed_octet(ulong entry, uint signs) {
    uint lo = uint(entry), hi = uint(entry >> 32), u = signs | (signs << 14);
    NuOctet o;
    o.v02 = nu_signed_pair(lo & 0x00ff00ffu, u << 15);
    o.v13 = nu_signed_pair((lo >> 8) & 0x00ff00ffu, u << 14);
    o.v46 = nu_signed_pair(hi & 0x00ff00ffu, u << 11);
    o.v57 = nu_signed_pair((hi >> 8) & 0x00ff00ffu, u << 10);
    return o;
}
// The octet dotted with eight consecutive inputs `xa`, `xb`.
inline float nu_octet_dot(NuOctet o, float4 xa, float4 xb, float sum) {
    sum = fma(float(o.v02.x), xa.x, fma(float(o.v13.x), xa.y, fma(float(o.v02.y), xa.z, fma(float(o.v13.y), xa.w, sum))));
    return fma(float(o.v46.x), xb.x, fma(float(o.v57.x), xb.y, fma(float(o.v46.y), xb.z, fma(float(o.v57.y), xb.w, sum))));
}

// IQ3_XXS. Lane slice: group `g`: eight index bytes at 2 + 8g, two
// four-magnitude entries per octet, and the word at 66 + 4g of four 7-bit
// sign indices under the scale: d·(0.5 + s)/2. 98-byte blocks.
template <uint ROWS>
inline void nu_matvec_iq3_xxs_body(device const uchar * weights, device const float * input, MatvecBlockParams p, uint group_index, uint sg, uint lane, thread float * acc) {
    uint row0 = (group_index * NU_MATVEC_SIMDGROUPS + sg) * ROWS;
    if (row0 >= p.rows) return;
    uint g = lane & 7;
    for (uint r = 0; r < ROWS; ++r) acc[r] = 0;
    for (uint kb = lane >> 3; kb < p.blocks; kb += 4) {
        device const float4 * x = (device const float4 *)(input + kb * 256 + g * 32);
        float4 xv[8] = { x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7] };
        for (uint r = 0; r < ROWS; ++r) {
            device const uchar * b = weights + ulong(min(row0 + r, p.rows - 1)) * p.stride + kb * 98;
            packed_ushort4 q = *(device const packed_ushort4 *)(b + 2 + g * 8);
            packed_ushort2 w = *(device const packed_ushort2 *)(b + 66 + g * 4);
            uint word = uint(w.x) | (uint(w.y) << 16);
            float sum = 0.0f;
            for (uint l = 0; l < 4; ++l) {
                uint pair = uint(q[l]);
                ulong entry = ulong(nu_iq3_xxs_grid[pair & 255u]) | (ulong(nu_iq3_xxs_grid[pair >> 8]) << 32);
                sum = nu_octet_dot(nu_signed_octet(entry, nu_signs7(word >> (7 * l))), xv[2 * l], xv[2 * l + 1], sum);
            }
            float d = float(as_type<half>(*(device const ushort *)b));
            acc[r] += ((d * ((0.5f + float(word >> 28)) * 0.5f)) * 16777216.0f) * sum;
        }
    }
}

// IQ3_S. Lane slice: group `g`: eight index bytes at 2 + 8g completed by a
// ninth bit each from byte 66 + g, two four-magnitude entries per octet, a
// full sign byte per octet at 74 + 4g, and the odd scale 1 + 2s from the
// nibble of byte 106 + g/2. 110-byte blocks.
template <uint ROWS>
inline void nu_matvec_iq3_s_body(device const uchar * weights, device const float * input, MatvecBlockParams p, uint group_index, uint sg, uint lane, thread float * acc) {
    uint row0 = (group_index * NU_MATVEC_SIMDGROUPS + sg) * ROWS;
    if (row0 >= p.rows) return;
    uint g = lane & 7;
    for (uint r = 0; r < ROWS; ++r) acc[r] = 0;
    for (uint kb = lane >> 3; kb < p.blocks; kb += 4) {
        device const float4 * x = (device const float4 *)(input + kb * 256 + g * 32);
        float4 xv[8] = { x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7] };
        for (uint r = 0; r < ROWS; ++r) {
            device const uchar * b = weights + ulong(min(row0 + r, p.rows - 1)) * p.stride + kb * 110;
            packed_ushort4 q = *(device const packed_ushort4 *)(b + 2 + g * 8);
            packed_ushort2 sw = *(device const packed_ushort2 *)(b + 74 + g * 4);
            uint signs = uint(sw.x) | (uint(sw.y) << 16), high = b[66 + g];
            float sum = 0.0f;
            for (uint l = 0; l < 4; ++l) {
                uint pair = uint(q[l]), h = high >> (2 * l);
                ulong entry = ulong(nu_iq3_grid[(pair & 255u) | ((h & 1u) << 8)]) | (ulong(nu_iq3_grid[(pair >> 8) | ((h & 2u) << 7)]) << 32);
                sum = nu_octet_dot(nu_signed_octet(entry, (signs >> (8 * l)) & 255u), xv[2 * l], xv[2 * l + 1], sum);
            }
            float d = float(as_type<half>(*(device const ushort *)b));
            acc[r] += ((d * float(1 + 2 * ((b[106 + g / 2] >> (4 * (g & 1))) & 15u))) * 16777216.0f) * sum;
        }
    }
}

// The standalone kernels of the bodies above.
#define NU_MATVEC_KERNEL(NAME) \
template <uint ROWS> \
kernel void nu_matvec_##NAME(device const uchar * weights [[buffer(0)]], device const float * input [[buffer(1)]], device float * output [[buffer(2)]], \
                             constant MatvecBlockParams & p [[buffer(7)]], uint group_index [[threadgroup_position_in_grid]], \
                             uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    float acc[ROWS]; \
    nu_matvec_##NAME##_body<ROWS>(weights, input, p, group_index, sg, lane, acc); \
    if ((group_index * NU_MATVEC_SIMDGROUPS + sg) * ROWS < p.rows) \
        nu_store_rows<ROWS>(acc, output, (group_index * NU_MATVEC_SIMDGROUPS + sg) * ROWS, p.rows, lane); \
}
NU_MATVEC_KERNEL(iq3_xxs)
NU_MATVEC_KERNEL(iq3_s)

