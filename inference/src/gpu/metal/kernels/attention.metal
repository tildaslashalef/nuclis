// ---------------------------------------------------------------------------
// Single-position grouped-query attention in three passes over a scores buffer
// of [query_head][visible] floats. Keys/values are [token][kv_head][channel],
// stored as F32 or F16 (`KV` is the cache element type; queries, scores,
// and the output stay F32, so an F16 cache changes only what is read).
struct AttentionParams { uint query_heads; uint kv_heads; uint key_width; uint value_width; uint visible; float scale; };
template <typename KV>
kernel void nu_attention_scores_t(device const KV * keys [[buffer(0)]],
                                  device const float * query [[buffer(1)]],
                                  device float * scores [[buffer(2)]],
                                  constant AttentionParams & p [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / p.visible, token = row % p.visible, kv = head / (p.query_heads / p.kv_heads);
    float dot = 0;
    for (uint k = lane; k < p.key_width; k += 32) dot += query[head*p.key_width + k] * float(keys[(ulong(token)*p.kv_heads + kv)*p.key_width + k]);
    dot = simd_sum(dot) * p.scale;
    if (lane == 0) scores[row] = dot;
}
kernel void nu_attention_softmax(device float * scores [[buffer(0)]],
                                 constant AttentionParams & p [[buffer(7)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    device float * s = scores + ulong(head) * p.visible;
    float maximum = -INFINITY;
    for (uint t = lane; t < p.visible; t += 32) maximum = max(maximum, s[t]);
    maximum = simd_max(maximum);
    float total = 0;
    for (uint t = lane; t < p.visible; t += 32) total += exp(s[t] - maximum);
    total = simd_sum(total);
    for (uint t = lane; t < p.visible; t += 32) s[t] = exp(s[t] - maximum) / total;
}
template <typename KV>
kernel void nu_attention_values_t(device const KV * values [[buffer(0)]],
                                  device const float * scores [[buffer(1)]],
                                  device float * output [[buffer(2)]],
                                  constant AttentionParams & p [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / p.value_width, channel = row % p.value_width, kv = head / (p.query_heads / p.kv_heads);
    float sum = 0;
    for (uint t = lane; t < p.visible; t += 32) sum += scores[ulong(head)*p.visible + t] * float(values[(ulong(t)*p.kv_heads + kv)*p.value_width + channel]);
    sum = simd_sum(sum);
    if (lane == 0) output[row] = sum;
}
#define NU_ATTN_SCORES_ARGS device const float *, device float *, constant AttentionParams &, uint, uint
template [[host_name("nu_attention_scores")]] kernel void nu_attention_scores_t<float>(device const float *, NU_ATTN_SCORES_ARGS);
template [[host_name("nu_attention_scores_h")]] kernel void nu_attention_scores_t<half>(device const half *, NU_ATTN_SCORES_ARGS);
template [[host_name("nu_attention_values")]] kernel void nu_attention_values_t<float>(device const float *, NU_ATTN_SCORES_ARGS);
template [[host_name("nu_attention_values_h")]] kernel void nu_attention_values_t<half>(device const half *, NU_ATTN_SCORES_ARGS);

// Rounds two F32 vectors to F16: the attention projections compute
// keys and values in F32 and this writes the cache slot. `count0` elements
// of pair 0 then `count1` of pair 1, one thread per element; a single
// vector passes `count1 = 0`. Round-to-nearest-even, as the CPU's
// `@floatCast`, so a host conversion of the same floats is bit-identical.
struct PackParams { uint count0; uint count1; };
kernel void nu_pack_half(device half * dst0 [[buffer(0)]], device const float * src0 [[buffer(1)]],
                         device half * dst1 [[buffer(2)]], device const float * src1 [[buffer(3)]],
                         constant PackParams & p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count0) dst0[i] = half(src0[i]);
    else if (i - p.count0 < p.count1) dst1[i - p.count0] = half(src1[i - p.count0]);
}

// GGML's Q8_0 block: an F16 scale, then 32 signed codes; value = d * q.
// 34 bytes, 2-byte aligned, the `q8_0` attention cache's storage.
struct nu_q8_0 { half d; char qs[32]; };
// Quantizes two F32 vectors to Q8_0 (the `PackParams` contract; both
// counts are multiples of 32), one SIMD group per block: d = half(amax /
// 127), q = clamp(round(x / d), -127, 127), zero codes when d is zero or
// not finite, NaN coded as zero. The arithmetic of quant/encode.zig
// `q8_0Row`, bit-identical with it (precise division, half conversion to
// nearest even, rounding half away from zero).
kernel void nu_pack_q8_0(device nu_q8_0 * dst0 [[buffer(0)]], device const float * src0 [[buffer(1)]],
                         device nu_q8_0 * dst1 [[buffer(2)]], device const float * src1 [[buffer(3)]],
                         constant PackParams & p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    // Block boundaries are multiples of 32, so a SIMD group returns or stays whole.
    const bool first = i < p.count0;
    const uint e = first ? i : i - p.count0;
    if (!first && e >= p.count1) return;
    const float x = first ? src0[e] : src1[e];
    const float amax = simd_max(isnan(x) ? 0.0f : abs(x));
    const half d = half(precise::divide(amax, 127.0f));
    const float scale = float(d);
    const bool zero = scale == 0.0f || !isfinite(scale) || isnan(x);
    const float q = zero ? 0.0f : clamp(round(precise::divide(x, scale)), -127.0f, 127.0f);
    device nu_q8_0 & block = (first ? dst0 : dst1)[e / 32];
    block.qs[e % 32] = char(q);
    if (e % 32 == 0) block.d = d;
}
// Expands two Q8_0 vectors to F16, one thread per value (the `PackParams`
// contract): the prefill chunk's half view of a `q8_0` cache. `d * q` is
// exact in F32 and rounds once to half.
kernel void nu_unpack_q8_0(device half * dst0 [[buffer(0)]], device const nu_q8_0 * src0 [[buffer(1)]],
                           device half * dst1 [[buffer(2)]], device const nu_q8_0 * src1 [[buffer(3)]],
                           constant PackParams & p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count0) dst0[i] = half(float(src0[i / 32].d) * float(src0[i / 32].qs[i % 32]));
    else if (i - p.count0 < p.count1) { const uint e = i - p.count0; dst1[e] = half(float(src1[e / 32].d) * float(src1[e / 32].qs[e % 32])); }
}
// Plain unscaled OCP `float8_e4m3fn` (`fp8_e4m3` KV cache): pure `uint`
// IEEE-754 RNE encode, bit-identical to `quant/encode.zig` `fp8E4m3Encode`,
// and constant-table decode sharing `decode.fp8_e4m3_bits`.
inline uchar nu_fp8_e4m3_encode(float x) {
    const uint bits = as_type<uint>(x);
    const uchar sign = uchar((bits >> 24) & 0x80u);
    const uint u = bits & 0x7FFFFFFFu;
    if (u > 0x7F800000u) return sign | 0x7Fu;
    if (u >= 0x43E00000u) return sign | 0x7Eu;
    if (u >= 0x3C800000u) {
        const uint shifted = u - (120u << 23);
        const uint code = (shifted + 0x7FFFFu + ((shifted >> 20) & 1u)) >> 20;
        return sign | uchar(code);
    }
    if (u <= 0x3A800000u) return sign;
    const uint exp = u >> 23;
    const uint sig = 0x800000u | (u & 0x7FFFFFu);
    const uint shift = 141u - exp;
    const uint half_bit = 1u << (shift - 1u);
    const uint lsb = (sig >> shift) & 1u;
    const uint code = (sig + (half_bit - 1u) + lsb) >> shift;
    return sign | uchar(code);
}
inline float nu_fp8_e4m3_decode(uchar b) {
    const uint sign = uint(b & 0x80u) << 24;
    const uint code = uint(b & 0x7Fu);
    const uint normal = (code + 0x3C0u) << 20;
    const uint sub = as_type<uint>(float(code) * (1.0f / 512.0f));
    const uint mag = select(select(normal, sub, code < 8u), 0x7FC00000u, code == 0x7Fu);
    return as_type<float>(sign | mag);
}
// Packs one or two F32 vectors to `fp8_e4m3` (the `PackParams` contract).
kernel void nu_pack_fp8_e4m3(device uchar * dst0 [[buffer(0)]], device const float * src0 [[buffer(1)]],
                             device uchar * dst1 [[buffer(2)]], device const float * src1 [[buffer(3)]],
                             constant PackParams & p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count0) dst0[i] = nu_fp8_e4m3_encode(src0[i]);
    else if (i - p.count0 < p.count1) dst1[i - p.count0] = nu_fp8_e4m3_encode(src1[i - p.count0]);
}
// Expands one or two `fp8_e4m3` vectors to F16 (lossless: every finite
// E4M3FN value is an exact F16 normal or signed zero) for chunk attention.
kernel void nu_unpack_fp8_e4m3(device half * dst0 [[buffer(0)]], device const uchar * src0 [[buffer(1)]],
                               device half * dst1 [[buffer(2)]], device const uchar * src1 [[buffer(3)]],
                               constant PackParams & p [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i < p.count0) dst0[i] = half(nu_fp8_e4m3_decode(src0[i]));
    else if (i - p.count0 < p.count1) dst1[i - p.count0] = half(nu_fp8_e4m3_decode(src1[i - p.count0]));
}
// A cache row of F32, F16, Q8_0, or FP8 E4M3FN: `nu_kv_row` finds the row
// starting at element `offset` (a block boundary for Q8_0) once, outside
// the per-channel loop. `nu_kv_channel` is the channel lane `lane` owns in
// slot `i` of its CH: `lane + 32 i` for F32, F16, and FP8 (one element per
// load), four consecutive channels per 128-wide stripe for Q8_0, so a lane
// reads one 4-byte code word and one scale per stripe. `nu_kv_load` fills
// a lane's CH slots (zero past `width`; CH a multiple of 4).
inline device const float * nu_kv_row(device const float * p, ulong offset) { return p + offset; }
inline device const half * nu_kv_row(device const half * p, ulong offset) { return p + offset; }
inline device const uchar * nu_kv_row(device const uchar * p, ulong offset) { return p + offset; }
inline device const nu_q8_0 * nu_kv_row(device const nu_q8_0 * p, ulong offset) { return p + offset / 32; }
inline uint nu_kv_channel(device const float *, uint lane, uint i) { return lane + 32 * i; }
inline uint nu_kv_channel(device const half *, uint lane, uint i) { return lane + 32 * i; }
inline uint nu_kv_channel(device const uchar *, uint lane, uint i) { return lane + 32 * i; }
inline uint nu_kv_channel(device const nu_q8_0 *, uint lane, uint i) { return 4 * lane + 128 * (i >> 2) + (i & 3); }
template <uint CH>
inline void nu_kv_load(device const float * row, uint lane, uint width, thread float * out) {
    for (uint i = 0; i < CH; ++i) { const uint c = lane + 32 * i; out[i] = c < width ? row[c] : 0.0f; }
}
template <uint CH>
inline void nu_kv_load(device const half * row, uint lane, uint width, thread float * out) {
    for (uint i = 0; i < CH; ++i) { const uint c = lane + 32 * i; out[i] = c < width ? float(row[c]) : 0.0f; }
}
template <uint CH>
inline void nu_kv_load(device const uchar * row, uint lane, uint width, thread float * out) {
    for (uint i = 0; i < CH; ++i) { const uint c = lane + 32 * i; out[i] = c < width ? nu_fp8_e4m3_decode(row[c]) : 0.0f; }
}
template <uint CH>
inline void nu_kv_load(device const nu_q8_0 * row, uint lane, uint width, thread float * out) {
    for (uint j = 0; j < CH / 4; ++j) {
        const uint c = 4 * lane + 128 * j;
        if (c < width) {
            device const nu_q8_0 & b = row[c >> 5];
            const float d = float(b.d);
            // Codes sit 2 bytes into a 34-byte block: two aligned half-words.
            device const ushort * w = (device const ushort *)(b.qs + (c & 31));
            const char2 lo = as_type<char2>(w[0]), hi = as_type<char2>(w[1]);
            out[4 * j] = d * float(lo.x);
            out[4 * j + 1] = d * float(lo.y);
            out[4 * j + 2] = d * float(hi.x);
            out[4 * j + 3] = d * float(hi.y);
        } else {
            for (uint r = 0; r < 4; ++r) out[4 * j + r] = 0.0f;
        }
    }
}

// The score bias of the key `d` rows before a query row's own key (`d` = 0):
// `table[row][head][extent]`, none at `extent` or more rows back (an extent
// of 0 adds nothing). The kernels' `BIAS`/`MODES` instantiations add it to
// the scaled score.
inline float nu_distance_bias(device const float * table, uint extent, uint heads, uint row, uint head, uint d) {
    return d < extent ? table[(ulong(row) * heads + head) * extent + d] : 0.0f;
}

// Index-selected rows (the `INDEXED` instantiations): a query row whose key
// is cache row n − 1 has n / block complete blocks. While they fit `budget`
// it reads every row below n; past it, the `budget` blocks of its list
// (`[row][budget]`, ascending) row by row, then the partial block's rows.
inline uint nu_indexed_length(uint n, uint block, uint budget) {
    const uint complete = n / block;
    return complete > budget ? budget * block + (n - complete * block) : n;
}
inline uint nu_indexed_row(device const uint * list, uint n, uint block, uint budget, uint t) {
    const uint complete = n / block, chosen = budget * block;
    if (complete <= budget) return t;
    return t < chosen ? list[t / block] * block + t % block : complete * block + (t - chosen);
}

// ---------------------------------------------------------------------------
// Flash-decoding attention: one query position over `visible` cache
// rows in one pass, no score buffer. Grid = (kv_head, split): a threadgroup
// owns the query heads that share one KV head (GQA, at most NU_DECODE_GROUP)
// over one slice of the visible range, so every cache row is read once for
// the whole group instead of once per query head. Each of its four SIMD
// groups walks every fourth row of the slice (the four rows a threadgroup
// touches per step are adjacent in memory); lane l owns channels l, l+32, …
// of the key and value rows and keeps, per head, a running max `m`, sum `l`,
// and accumulator over its channels (online softmax, all F32; F16 and Q8_0
// rows are converted on load through `nu_kv_load`, queries stay F32; a
// Q8_0 lane owns four consecutive channels per stripe, `nu_kv_channel`). The four SIMD groups merge into the
// first through threadgroup memory with the log-sum-exp rescale, and the
// threadgroup writes one partial (m, l, acc[value_width]) per head;
// `nu_attention_merge` combines the splits per head the same way. An empty
// slice or SIMD group leaves m = -inf and l = 0, which both merges skip.
// `rows` consecutive query positions (a verify batch) add a grid dimension:
// row r sees the first `visible - (rows - 1 - r)` cache rows, the split
// boundaries are the last row's, and a split past a row's end stays empty.
// A nonzero `window` also bounds each row from below (its last `window`
// rows). Queries and outputs are `[row][q_stride | out_stride]`; decode is
// rows = 1, window = 0 (its callers slice the window off the cache).
// Keys and values of one width 128, 256, or 512 run in
// `nu_attention_heads_t` below; this kernel takes every other shape.
// `BIAS` adds `nu_distance_bias` (`bias`, `[row][query head][bias_extent]`)
// to each score; the sinks join in `nu_attention_merge_t`. `INDEXED` reads
// the block lists from `bias` instead: row r's key is cache row `position +
// r`, its rows are `nu_indexed_row`'s, and `visible` is the longest row's
// count (no window).
struct AttentionDecodeParams { uint query_heads; uint kv_heads; uint key_width; uint value_width; uint visible; uint splits; float scale; uint rows; uint q_stride; uint out_stride; uint window; uint bias_extent; uint rows_per_tg; uint rel_stride; float q_clip; float rel_clip; uint position; uint log_floor; float log_alpha; uint index_block; uint index_budget; };
// GROUP query heads per threadgroup and CH channels per lane (widths up to
// 32 * CH); the register budget is GROUP * CH * 2 floats per lane in both
// instantiation pairs (8 × 8 for widths up to 256, 4 × 16 up to 512). A KV
// head with more query heads than GROUP is covered by several threadgroups
// per split (`head_groups`), each reading the slice once (Gemma's
// global layers put 16 query heads of 512 channels over one KV head).
template <typename KV, uint GROUP, uint CH, bool BIAS, bool INDEXED>
kernel void nu_attention_decode_t(device const KV * keys [[buffer(0)]],
                                  device const KV * values [[buffer(1)]],
                                  device const float * queries [[buffer(2)]],
                                  device float * partials [[buffer(3)]],
                                  device const float * bias [[buffer(4)]],
                                  constant AttentionDecodeParams & p [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage_acc[GROUP * CH * 32];
    threadgroup float stage_m[GROUP];
    threadgroup float stage_l[GROUP];
    const uint g = p.query_heads / p.kv_heads;
    const uint head_groups = (g + GROUP - 1) / GROUP;
    const uint kv = group % p.kv_heads, rest = group / p.kv_heads;
    const uint hg = rest % head_groups, split = (rest / head_groups) % p.splits, row = rest / head_groups / p.splits;
    const uint h0 = hg * GROUP, hn = min(GROUP, g - h0); // this threadgroup's query heads: kv * g + h0 .. + hn
    const uint per = (p.visible + p.splits - 1) / p.splits;
    const uint n = INDEXED ? p.position + row + 1 : 0;
    const uint seen = INDEXED ? nu_indexed_length(n, p.index_block, p.index_budget) : p.visible - (p.rows - 1 - row);
    const uint low = (p.window != 0 && seen > p.window) ? seen - p.window : 0;
    const uint start = max(split * per, low), end = min(seen, split * per + per);
    device const uint * list = (device const uint *)bias + ulong(row) * p.index_budget;
    queries += ulong(row) * p.q_stride;
    float q[GROUP][CH];
    for (uint h = 0; h < GROUP; ++h) for (uint i = 0; i < CH; ++i) {
        const uint c = nu_kv_channel(keys, lane, i);
        q[h][i] = (h < hn && c < p.key_width) ? queries[(kv * g + h0 + h) * p.key_width + c] * p.scale : 0.0f;
    }
    float m[GROUP], l[GROUP], acc[GROUP][CH];
    for (uint h = 0; h < GROUP; ++h) { m[h] = -INFINITY; l[h] = 0.0f; for (uint i = 0; i < CH; ++i) acc[h][i] = 0.0f; }
    const ulong krow = ulong(p.kv_heads) * p.key_width, vrow = ulong(p.kv_heads) * p.value_width;
    for (uint t = start + sg; t < end; t += 4) {
        const uint at = INDEXED ? nu_indexed_row(list, n, p.index_block, p.index_budget, t) : t;
        device const KV * k = nu_kv_row(keys, ulong(at) * krow + ulong(kv) * p.key_width);
        device const KV * v = nu_kv_row(values, ulong(at) * vrow + ulong(kv) * p.value_width);
        float kr[CH], vr[CH];
        nu_kv_load<CH>(k, lane, p.key_width, kr);
        nu_kv_load<CH>(v, lane, p.value_width, vr);
        for (uint h = 0; h < GROUP; ++h) {
            if (h < hn) {
                float partial = 0.0f;
                for (uint i = 0; i < CH; ++i) partial += q[h][i] * kr[i];
                float sc = simd_sum(partial);
                if constexpr (BIAS) sc += nu_distance_bias(bias, p.bias_extent, p.query_heads, row, kv * g + h0 + h, seen - 1 - t);
                const float m_new = max(m[h], sc);
                const float alpha = exp(m[h] - m_new), pr = exp(sc - m_new);
                l[h] = l[h] * alpha + pr;
                m[h] = m_new;
                for (uint i = 0; i < CH; ++i) acc[h][i] = acc[h][i] * alpha + pr * vr[i];
            }
        }
    }
    // Merge SIMD groups 1..3 into group 0, one at a time through the stage.
    for (uint r = 1; r < 4; ++r) {
        if (sg == r) {
            for (uint h = 0; h < GROUP; ++h) {
                if (lane == 0) { stage_m[h] = m[h]; stage_l[h] = l[h]; }
                for (uint i = 0; i < CH; ++i) stage_acc[(h * CH + i) * 32 + lane] = acc[h][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint h = 0; h < GROUP; ++h) {
                const float mr = stage_m[h];
                if (mr != -INFINITY) {
                    const float m_new = max(m[h], mr);
                    const float a0 = exp(m[h] - m_new), ar = exp(mr - m_new);
                    l[h] = l[h] * a0 + stage_l[h] * ar;
                    m[h] = m_new;
                    for (uint i = 0; i < CH; ++i) acc[h][i] = acc[h][i] * a0 + stage_acc[(h * CH + i) * 32 + lane] * ar;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0) return;
    const uint stride = 2 + p.value_width;
    for (uint h = 0; h < GROUP; ++h) {
        if (h >= hn) break;
        device float * out = partials + ((ulong(row) * p.query_heads + kv * g + h0 + h) * p.splits + split) * stride;
        if (lane == 0) { out[0] = m[h]; out[1] = l[h]; }
        for (uint i = 0; i < CH; ++i) { const uint c = nu_kv_channel(values, lane, i); if (c < p.value_width) out[2 + c] = acc[h][i]; }
    }
}
#define NU_ATTN_DECODE_ARGS device const float *, device float *, device const float *, constant AttentionDecodeParams &, uint, uint, uint
#define NU_ATTN_DECODE(NAME, KV, GROUP, CH) \
    template [[host_name("nu_attention_decode" NAME)]] kernel void nu_attention_decode_t<KV, GROUP, CH, false, false>(device const KV *, device const KV *, NU_ATTN_DECODE_ARGS); \
    template [[host_name("nu_attention_decode" NAME "_biased")]] kernel void nu_attention_decode_t<KV, GROUP, CH, true, false>(device const KV *, device const KV *, NU_ATTN_DECODE_ARGS);
#define NU_ATTN_DECODE_INDEXED(NAME, KV, GROUP, CH) \
    template [[host_name("nu_attention_decode" NAME "_indexed")]] kernel void nu_attention_decode_t<KV, GROUP, CH, false, true>(device const KV *, device const KV *, NU_ATTN_DECODE_ARGS);
NU_ATTN_DECODE("", float, 8, 8) NU_ATTN_DECODE("_h", half, 8, 8) NU_ATTN_DECODE("_w", float, 4, 16)
NU_ATTN_DECODE("_wh", half, 4, 16) NU_ATTN_DECODE("_q8", nu_q8_0, 8, 8) NU_ATTN_DECODE("_wq8", nu_q8_0, 4, 16)
NU_ATTN_DECODE("_fp8", uchar, 8, 8) NU_ATTN_DECODE("_wfp8", uchar, 4, 16)
NU_ATTN_DECODE_INDEXED("", float, 8, 8) NU_ATTN_DECODE_INDEXED("_h", half, 8, 8) NU_ATTN_DECODE_INDEXED("_fp8", uchar, 8, 8)
// The split pass for one head width known at compile time, 32 × CH for
// keys and values alike (CH 4, 8, or 16): `nu_attention_decode_t`'s
// contract and partial layout, built for occupancy, since registers and
// not bytes or ALU bound the general kernel. A threadgroup is (KV head,
// split, row) and holds HG × RL SIMD groups: SIMD group s owns GROUP
// query heads from GROUP × (s % HG) and walks rows start + s / HG, step
// RL, so the head groups read each row together (once from memory, the
// copies from cache). Lane l owns channels CH·l … CH·l + CH − 1, read
// without guards. The RL row lanes merge through `stage` as in the
// general kernel; the host keeps HG × GROUP × 32 × CH within it when
// RL > 1. Design and measurements: docs/engine/metal-backend.md
// § The split pass at the memory roof. `INDEXED` (with no bias) as in
// `nu_attention_decode_t`: each row lane reads its own row's listed rows.
template <uint CH>
inline void nu_heads_load(device const float * row, uint lane, thread float * out) {
    device const packed_float4 * r = (device const packed_float4 *)(row + CH * lane);
    for (uint j = 0; j < CH / 4; ++j) { const float4 x = float4(r[j]); out[4 * j] = x.x; out[4 * j + 1] = x.y; out[4 * j + 2] = x.z; out[4 * j + 3] = x.w; }
}
template <uint CH>
inline void nu_heads_load(device const half * row, uint lane, thread float * out) {
    device const packed_half4 * r = (device const packed_half4 *)(row + CH * lane);
    for (uint j = 0; j < CH / 4; ++j) { const float4 x = float4(half4(r[j])); out[4 * j] = x.x; out[4 * j + 1] = x.y; out[4 * j + 2] = x.z; out[4 * j + 3] = x.w; }
}
template <uint CH>
inline void nu_heads_load(device const uchar * row, uint lane, thread float * out) {
    device const packed_uchar4 * r = (device const packed_uchar4 *)(row + CH * lane);
    for (uint j = 0; j < CH / 4; ++j) {
        const uchar4 x = uchar4(r[j]);
        out[4 * j] = nu_fp8_e4m3_decode(x.x);
        out[4 * j + 1] = nu_fp8_e4m3_decode(x.y);
        out[4 * j + 2] = nu_fp8_e4m3_decode(x.z);
        out[4 * j + 3] = nu_fp8_e4m3_decode(x.w);
    }
}
// One cache row for a SIMD group's GROUP heads: the dot, the online
// softmax, and the accumulation, per head; `BIAS` adds `extra[h]` to head
// h's score.
template <uint CH, uint GROUP, bool BIAS, typename T>
inline void nu_heads_row(device const T * k, device const T * v, uint lane, thread const float (&q)[GROUP][CH],
                         thread const float * extra, thread float * m, thread float * l, thread float (&acc)[GROUP][CH]) {
    float kr[CH], vr[CH];
    nu_heads_load<CH>(k, lane, kr);
    nu_heads_load<CH>(v, lane, vr);
    for (uint h = 0; h < GROUP; ++h) {
        float partial = 0.0f;
        for (uint i = 0; i < CH; ++i) partial = fma(q[h][i], kr[i], partial);
        float sc = simd_sum(partial);
        if constexpr (BIAS) sc += extra[h];
        const float m_new = max(m[h], sc);
        const float alpha = exp(m[h] - m_new), pr = exp(sc - m_new);
        l[h] = fma(l[h], alpha, pr);
        m[h] = m_new;
        for (uint i = 0; i < CH; ++i) acc[h][i] = fma(acc[h][i], alpha, pr * vr[i]);
    }
}
// Fused `r · B[d]` relative-bias row: lanes 0..15 hold `r_val[h]` and `b_val`
// (`0.0f` for lanes >= 16 or out-of-extent), folded into the score `simd_sum`.
template <uint CH, uint GROUP, typename T>
inline void nu_heads_row_rel(device const T * k, device const T * v, uint lane, thread const float (&q)[GROUP][CH],
                             thread const float (&r_val)[GROUP], float b_val, thread float * m, thread float * l, thread float (&acc)[GROUP][CH]) {
    float kr[CH], vr[CH];
    nu_heads_load<CH>(k, lane, kr);
    nu_heads_load<CH>(v, lane, vr);
    for (uint h = 0; h < GROUP; ++h) {
        float partial = r_val[h] * b_val;
        for (uint i = 0; i < CH; ++i) partial = fma(q[h][i], kr[i], partial);
        const float sc = simd_sum(partial);
        const float m_new = max(m[h], sc);
        const float alpha = exp(m[h] - m_new), pr = exp(sc - m_new);
        l[h] = fma(l[h], alpha, pr);
        m[h] = m_new;
        for (uint i = 0; i < CH; ++i) acc[h][i] = fma(acc[h][i], alpha, pr * vr[i]);
    }
}
// U consecutive codes of one Q8_0 block from code `at`: the codes sit 2
// bytes into a 34-byte block, so they are read as aligned half-words.
template <uint U>
inline void nu_heads_codes(device const nu_q8_0 & b, uint at, thread float * x) {
    device const ushort * w = (device const ushort *)(b.qs + at);
    for (uint u = 0; u < U / 2; ++u) { const char2 e = as_type<char2>(w[u]); x[2 * u] = e.x; x[2 * u + 1] = e.y; }
}
// A Q8_0 row in three phases (every head's dot, the softmax, the V
// accumulation) so K and V codes are never live together, with each
// block's scale outside the per-code products: dot = d · Σ q·code,
// acc += (p · d) · code.
template <uint CH, uint GROUP, bool BIAS>
inline void nu_heads_row(device const nu_q8_0 * k, device const nu_q8_0 * v, uint lane, thread const float (&q)[GROUP][CH],
                         thread const float * extra, thread float * m, thread float * l, thread float (&acc)[GROUP][CH]) {
    constexpr uint U = CH < 8 ? CH : 8;
    float partial[GROUP], pr[GROUP], alpha[GROUP];
    for (uint h = 0; h < GROUP; ++h) partial[h] = 0.0f;
    for (uint j = 0; j < CH / U; ++j) {
        const uint c = CH * lane + U * j;
        const float d = float(k[c >> 5].d);
        float x[U];
        nu_heads_codes<U>(k[c >> 5], c & 31, x);
        for (uint h = 0; h < GROUP; ++h) {
            float s = 0.0f;
            for (uint u = 0; u < U; ++u) s += q[h][U * j + u] * x[u];
            partial[h] += d * s;
        }
    }
    for (uint h = 0; h < GROUP; ++h) {
        float sc = simd_sum(partial[h]);
        if constexpr (BIAS) sc += extra[h];
        const float m_new = max(m[h], sc);
        alpha[h] = exp(m[h] - m_new);
        pr[h] = exp(sc - m_new);
        l[h] = l[h] * alpha[h] + pr[h];
        m[h] = m_new;
    }
    for (uint j = 0; j < CH / U; ++j) {
        const uint c = CH * lane + U * j;
        const float d = float(v[c >> 5].d);
        float x[U];
        nu_heads_codes<U>(v[c >> 5], c & 31, x);
        for (uint h = 0; h < GROUP; ++h) {
            const float pd = pr[h] * d;
            for (uint u = 0; u < U; ++u) acc[h][U * j + u] = acc[h][U * j + u] * alpha[h] + pd * x[u];
        }
    }
}
template <uint CH, uint GROUP>
inline void nu_heads_row_rel(device const nu_q8_0 * k, device const nu_q8_0 * v, uint lane, thread const float (&q)[GROUP][CH],
                             thread const float (&r_val)[GROUP], float b_val, thread float * m, thread float * l, thread float (&acc)[GROUP][CH]) {
    constexpr uint U = CH < 8 ? CH : 8;
    float partial[GROUP], pr[GROUP], alpha[GROUP];
    for (uint h = 0; h < GROUP; ++h) partial[h] = 0.0f;
    for (uint j = 0; j < CH / U; ++j) {
        const uint c = CH * lane + U * j;
        const float d = float(k[c >> 5].d);
        float x[U];
        nu_heads_codes<U>(k[c >> 5], c & 31, x);
        for (uint h = 0; h < GROUP; ++h) {
            float s = 0.0f;
            for (uint u = 0; u < U; ++u) s += q[h][U * j + u] * x[u];
            partial[h] += d * s;
        }
    }
    for (uint h = 0; h < GROUP; ++h) {
        const float sc = simd_sum(partial[h]) + simd_sum(r_val[h] * b_val);
        const float m_new = max(m[h], sc);
        alpha[h] = exp(m[h] - m_new);
        pr[h] = exp(sc - m_new);
        l[h] = l[h] * alpha[h] + pr[h];
        m[h] = m_new;
    }
    for (uint j = 0; j < CH / U; ++j) {
        const uint c = CH * lane + U * j;
        const float d = float(v[c >> 5].d);
        float x[U];
        nu_heads_codes<U>(v[c >> 5], c & 31, x);
        for (uint h = 0; h < GROUP; ++h) {
            const float pd = pr[h] * d;
            for (uint u = 0; u < U; ++u) acc[h][U * j + u] = acc[h][U * j + u] * alpha[h] + pd * x[u];
        }
    }
}
template <typename KV, uint GROUP, uint CH, uint BIAS_MODE, bool INDEXED>
kernel void nu_attention_heads_t(device const KV * keys [[buffer(0)]],
                                 device const KV * values [[buffer(1)]],
                                 device const float * queries [[buffer(2)]],
                                 device float * partials [[buffer(3)]],
                                 device const float * bias [[buffer(4)]],
                                 device const float * bias_w [[buffer(5)]],
                                 device const float * qr_clip [[buffer(6)]],
                                 constant AttentionDecodeParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint simdgroups [[simdgroups_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    // Keep TG memory <= 6.4 KB for GROUP=3,CH=4 (5 TGs/core) and <= 16 KB
    // for all other shapes (2 TGs/core instead of 1).
    constexpr uint STAGE_ACC = (GROUP == 3u && CH == 4u) ? 1536u : 3840u;
    constexpr uint STAGE_ML = (GROUP == 3u && CH == 4u) ? 32u : 128u;
    threadgroup float stage_acc[STAGE_ACC];
    threadgroup float stage_m[STAGE_ML];
    threadgroup float stage_l[STAGE_ML];
    constexpr uint W = 32u * CH;
    const uint g = p.query_heads / p.kv_heads;
    const uint head_groups = (g + GROUP - 1u) / GROUP;
    const uint rpt = p.rows_per_tg;
    const uint rg_slots = rpt * head_groups;
    const uint lanes = simdgroups / rg_slots;
    const uint kv = group % p.kv_heads, rest = group / p.kv_heads;
    const uint split = rest % p.splits, rg = rest / p.splits;
    const uint slot = sg % rg_slots, rl = sg / rg_slots;
    const uint local_row = slot / head_groups, hg = slot % head_groups;
    const uint row = rg * rpt + local_row;
    const bool row_ok = row < p.rows;
    const uint h0 = hg * GROUP, hn = min(GROUP, g - h0);
    const uint per = (p.visible + p.splits - 1u) / p.splits;
    const uint n = INDEXED && row_ok ? p.position + row + 1u : 0u;
    const uint seen = !row_ok ? 0u : INDEXED ? nu_indexed_length(n, p.index_block, p.index_budget) : (p.visible - (p.rows - 1u - row));
    device const uint * list = (device const uint *)bias + ulong(row_ok ? row : 0u) * p.index_budget;
    const uint low = (row_ok && p.window != 0u && seen > p.window) ? (seen - p.window) : 0u;
    const uint start = row_ok ? max(split * per, low) : 0u;
    const uint end = row_ok ? min(seen, split * per + per) : 0u;
    device const float * qrow = queries + ulong(row_ok ? row : 0u) * p.q_stride;
    float q[GROUP][CH];
    float r_val[GROUP];
    if constexpr (BIAS_MODE == 2u) {
        const float ls = (row_ok && p.log_alpha != 0.0f) ? (1.0f + p.log_alpha * log(max(1.0f, float(p.position + row + 1u) / float(p.log_floor)))) : 1.0f;
        for (uint h = 0; h < GROUP; ++h) {
            if (row_ok && h < hn) {
                const uint qh = kv * g + h0 + h;
                device const float * qsrc = qrow + ulong(qh) * W;
                if (p.q_clip > 0.0f) {
                    device const float * qc = qr_clip + ulong(qh) * W;
                    float sq = 0.0f;
                    for (uint i = 0; i < CH; ++i) {
                        const uint c = lane + 32u * i;
                        const float t = qsrc[c] * qc[c];
                        sq += t * t;
                    }
                    const float factor = min(1.0f, p.q_clip / (sqrt(simd_sum(sq)) + 1e-6f)) * ls;
                    for (uint i = 0; i < CH; ++i) {
                        const uint c = CH * lane + i;
                        q[h][i] = (qsrc[c] * qc[c] * factor) * p.scale;
                    }
                } else {
                    for (uint i = 0; i < CH; ++i) q[h][i] = qsrc[CH * lane + i] * p.scale;
                }
            } else {
                for (uint i = 0; i < CH; ++i) q[h][i] = 0.0f;
            }
        }
        device const float * r_clip_base = qr_clip + ulong(p.query_heads) * W;
        device const float * r_row = bias + ulong(row_ok ? row : 0u) * p.rel_stride;
        for (uint h = 0; h < GROUP; ++h) {
            float rv = 0.0f;
            if (row_ok && h < hn && lane < 16u) {
                const uint qh = kv * g + h0 + h;
                rv = r_row[qh * 16u + lane];
                if (p.rel_clip > 0.0f) rv *= r_clip_base[qh * 16u + lane];
            }
            if (p.rel_clip > 0.0f) {
                const float ss = simd_sum(rv * rv);
                const float factor = min(1.0f, p.rel_clip / (sqrt(ss) + 1e-6f)) * ls;
                rv *= factor;
            }
            r_val[h] = rv;
        }
    } else {
        for (uint h = 0; h < GROUP; ++h) {
            r_val[h] = 0.0f;
            for (uint i = 0; i < CH; ++i)
                q[h][i] = (row_ok && h < hn) ? qrow[(kv * g + h0 + h) * W + CH * lane + i] * p.scale : 0.0f;
        }
    }
    float m[GROUP], l[GROUP], acc[GROUP][CH];
    for (uint h = 0; h < GROUP; ++h) { m[h] = -INFINITY; l[h] = 0.0f; for (uint i = 0; i < CH; ++i) acc[h][i] = 0.0f; }
    const ulong stride_row = ulong(p.kv_heads) * W;
    // Every key in [start, end) has distance >= seen - end; skip bias work when out of extent.
    const bool split_has_bias = (BIAS_MODE != 0u) && (end > start) && (seen - end < p.bias_extent);
    if (!split_has_bias) {
        for (uint t = start + rl; t < end; t += lanes) {
            float extra[GROUP];
            const uint at = INDEXED ? nu_indexed_row(list, n, p.index_block, p.index_budget, t) : t;
            nu_heads_row<CH, GROUP, false>(nu_kv_row(keys, ulong(at) * stride_row + ulong(kv) * W), nu_kv_row(values, ulong(at) * stride_row + ulong(kv) * W), lane, q, extra, m, l, acc);
        }
    } else if constexpr (BIAS_MODE == 1u) {
        for (uint t = start + rl; t < end; t += lanes) {
            float extra[GROUP];
            for (uint h = 0; h < GROUP; ++h) extra[h] = h < hn ? nu_distance_bias(bias, p.bias_extent, p.query_heads, row, kv * g + h0 + h, seen - 1u - t) : 0.0f;
            nu_heads_row<CH, GROUP, true>(nu_kv_row(keys, ulong(t) * stride_row + ulong(kv) * W), nu_kv_row(values, ulong(t) * stride_row + ulong(kv) * W), lane, q, extra, m, l, acc);
        }
    } else if constexpr (BIAS_MODE == 2u) {
        for (uint t = start + rl; t < end; t += lanes) {
            const uint d = seen - 1u - t;
            const float b_val = (d < p.bias_extent && lane < 16u) ? bias_w[ulong(d) * 16u + lane] : 0.0f;
            nu_heads_row_rel<CH, GROUP>(nu_kv_row(keys, ulong(t) * stride_row + ulong(kv) * W), nu_kv_row(values, ulong(t) * stride_row + ulong(kv) * W), lane, q, r_val, b_val, m, l, acc);
        }
    }
    // Merge row lanes 1.. into lane 0: 1-barrier parallel merge when all
    // non-zero lanes fit TG memory simultaneously, serial fallback otherwise.
    if (lanes > 1u) {
        if ((lanes - 1u) * rg_slots * GROUP * W <= STAGE_ACC && (lanes - 1u) * rg_slots * GROUP <= STAGE_ML) {
            if (rl > 0u) {
                const uint s_off = ((rl - 1u) * rg_slots + slot) * GROUP;
                for (uint h = 0; h < GROUP; ++h) {
                    if (lane == 0u) { stage_m[s_off + h] = m[h]; stage_l[s_off + h] = l[h]; }
                    for (uint i = 0; i < CH; ++i) stage_acc[((s_off + h) * CH + i) * 32u + lane] = acc[h][i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (rl == 0u) {
                for (uint r = 1u; r < lanes; ++r) {
                    const uint r_off = ((r - 1u) * rg_slots + slot) * GROUP;
                    for (uint h = 0; h < GROUP; ++h) {
                        const float mr = stage_m[r_off + h];
                        if (mr != -INFINITY) {
                            const float m_new = max(m[h], mr);
                            const float a0 = exp(m[h] - m_new), ar = exp(mr - m_new);
                            l[h] = fma(l[h], a0, stage_l[r_off + h] * ar);
                            m[h] = m_new;
                            for (uint i = 0; i < CH; ++i) acc[h][i] = fma(acc[h][i], a0, stage_acc[((r_off + h) * CH + i) * 32u + lane] * ar);
                        }
                    }
                }
            }
        } else {
            const uint slot_h = slot * GROUP;
            for (uint r = 1u; r < lanes; ++r) {
                if (rl == r) {
                    for (uint h = 0; h < GROUP; ++h) {
                        if (lane == 0u) { stage_m[slot_h + h] = m[h]; stage_l[slot_h + h] = l[h]; }
                        for (uint i = 0; i < CH; ++i) stage_acc[((slot_h + h) * CH + i) * 32u + lane] = acc[h][i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (rl == 0u) {
                    for (uint h = 0; h < GROUP; ++h) {
                        const float mr = stage_m[slot_h + h];
                        if (mr != -INFINITY) {
                            const float m_new = max(m[h], mr);
                            const float a0 = exp(m[h] - m_new), ar = exp(mr - m_new);
                            l[h] = fma(l[h], a0, stage_l[slot_h + h] * ar);
                            m[h] = m_new;
                            for (uint i = 0; i < CH; ++i) acc[h][i] = fma(acc[h][i], a0, stage_acc[((slot_h + h) * CH + i) * 32u + lane] * ar);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (rl != 0u || !row_ok) return;
    for (uint h = 0; h < GROUP; ++h) {
        if (h >= hn) break;
        device float * out = partials + ((ulong(row) * p.query_heads + kv * g + h0 + h) * p.splits + split) * (2u + W);
        if (lane == 0u) { out[0] = m[h]; out[1] = l[h]; }
        for (uint i = 0; i < CH; ++i) out[2u + CH * lane + i] = acc[h][i];
    }
}
// GROUP per (precision, width) must match `decodePlan`'s `Choice.group` in
// ops/attention.zig.
#define NU_ATTN_HEADS_ARGS device const float *, device float *, device const float *, device const float *, device const float *, constant AttentionDecodeParams &, uint, uint, uint, uint
#define NU_ATTN_HEADS(NAME, KV, GROUP, CH) \
    template [[host_name("nu_attention_heads_" NAME)]] kernel void nu_attention_heads_t<KV, GROUP, CH, 0u, false>(device const KV *, device const KV *, NU_ATTN_HEADS_ARGS); \
    template [[host_name("nu_attention_heads_" NAME "_biased")]] kernel void nu_attention_heads_t<KV, GROUP, CH, 1u, false>(device const KV *, device const KV *, NU_ATTN_HEADS_ARGS);
#define NU_ATTN_HEADS_REL(NAME, KV, GROUP, CH) \
    template [[host_name("nu_attention_heads_" NAME "_rel")]] kernel void nu_attention_heads_t<KV, GROUP, CH, 2u, false>(device const KV *, device const KV *, NU_ATTN_HEADS_ARGS);
#define NU_ATTN_HEADS_INDEXED(NAME, KV, GROUP, CH) \
    template [[host_name("nu_attention_heads_" NAME "_indexed")]] kernel void nu_attention_heads_t<KV, GROUP, CH, 0u, true>(device const KV *, device const KV *, NU_ATTN_HEADS_ARGS);
NU_ATTN_HEADS("f32_128", float, 4, 4) NU_ATTN_HEADS("f32_256", float, 2, 8) NU_ATTN_HEADS("f32_512", float, 1, 16)
NU_ATTN_HEADS("f16_128", half, 4, 4) NU_ATTN_HEADS("f16_256", half, 2, 8) NU_ATTN_HEADS("f16_512", half, 1, 16)
NU_ATTN_HEADS("q8_128", nu_q8_0, 4, 4) NU_ATTN_HEADS("q8_256", nu_q8_0, 3, 8) NU_ATTN_HEADS("q8_512", nu_q8_0, 1, 16)
NU_ATTN_HEADS("fp8_128", uchar, 4, 4) NU_ATTN_HEADS("fp8_256", uchar, 2, 8) NU_ATTN_HEADS("fp8_512", uchar, 1, 16)
NU_ATTN_HEADS("f32_128_g3", float, 3, 4) NU_ATTN_HEADS("f16_128_g3", half, 3, 4) NU_ATTN_HEADS("q8_128_g3", nu_q8_0, 3, 4) NU_ATTN_HEADS("fp8_128_g3", uchar, 3, 4)
NU_ATTN_HEADS_REL("f32_128_g3", float, 3, 4) NU_ATTN_HEADS_REL("f16_128_g3", half, 3, 4) NU_ATTN_HEADS_REL("q8_128_g3", nu_q8_0, 3, 4) NU_ATTN_HEADS_REL("fp8_128_g3", uchar, 3, 4)
NU_ATTN_HEADS_REL("f32_128", float, 4, 4) NU_ATTN_HEADS_REL("f16_128", half, 4, 4) NU_ATTN_HEADS_REL("q8_128", nu_q8_0, 4, 4) NU_ATTN_HEADS_REL("fp8_128", uchar, 4, 4)
NU_ATTN_HEADS_INDEXED("f32_256", float, 2, 8) NU_ATTN_HEADS_INDEXED("f16_256", half, 2, 8) NU_ATTN_HEADS_INDEXED("fp8_256", uchar, 2, 8)
// One threadgroup per (row, query head), `tg_size` threads (128 for width<=128,
// else 256) striding value channels: rescale every split's partial to the global
// max, divide by the merged sum. `SINK` adds `exp(sinks[row][head])` to the sum;
// `GATE` multiplies the output by `sigmoid(gates[row][head][c])` in place.
template <bool SINK, bool GATE>
kernel void nu_attention_merge_t(device const float * partials [[buffer(0)]],
                                 device float * output [[buffer(1)]],
                                 device const float * sinks [[buffer(2)]],
                                 device const float * gates [[buffer(3)]],
                                 constant AttentionDecodeParams & p [[buffer(7)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 uint channel [[thread_position_in_threadgroup]],
                                 uint tg_size [[threads_per_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint stride = 2u + p.value_width;
    device const float * part = partials + ulong(head) * p.splits * stride;
    const ulong out_base = ulong(head / p.query_heads) * p.out_stride + (head % p.query_heads) * p.value_width;
    if (p.splits <= 4u) {
        float global_max = -INFINITY;
        for (uint s = 0; s < p.splits; ++s) global_max = max(global_max, part[s * stride]);
        float sink = 0.0f;
        if constexpr (SINK) { sink = sinks[head]; global_max = max(global_max, sink); }
        float a[4];
        float total = SINK ? exp(sink - global_max) : 0.0f;
        for (uint s = 0; s < p.splits; ++s) {
            const float ms = part[s * stride];
            if (ms == -INFINITY) { a[s] = 0.0f; continue; }
            a[s] = exp(ms - global_max);
            total += part[s * stride + 1u] * a[s];
        }
        for (uint c = channel; c < p.value_width; c += tg_size) {
            float sum = 0.0f;
            for (uint s = 0; s < p.splits; ++s) if (a[s] != 0.0f) sum = fma(part[s * stride + 2u + c], a[s], sum);
            float res = sum / total;
            if constexpr (GATE) res *= nu_sigmoid(gates[out_base + c]);
            output[out_base + c] = res;
        }
        return;
    }
    threadgroup float sw[64];
    threadgroup float sm[2];
    threadgroup float sl[2];
    const float local_m = (channel < p.splits) ? part[channel * stride] : -INFINITY;
    const float sg_m = simd_max(local_m);
    if (lane == 0u && sg < 2u) sm[sg] = sg_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float global_max = max(sm[0], p.splits > 32u ? sm[1] : -INFINITY);
    float sink = 0.0f;
    if constexpr (SINK) { sink = sinks[head]; global_max = max(global_max, sink); }
    float local_l = 0.0f;
    if (channel < p.splits) {
        const float w = (local_m == -INFINITY) ? 0.0f : exp(local_m - global_max);
        sw[channel] = w;
        local_l = (local_m == -INFINITY) ? 0.0f : part[channel * stride + 1u] * w;
    }
    const float sg_l = simd_sum(local_l);
    if (lane == 0u && sg < 2u) sl[sg] = sg_l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (SINK ? exp(sink - global_max) : 0.0f) + sl[0] + (p.splits > 32u ? sl[1] : 0.0f);
    for (uint c = channel; c < p.value_width; c += tg_size) {
        float sum = 0.0f;
        for (uint s = 0; s < p.splits; ++s) {
            const float w = sw[s];
            if (w != 0.0f) sum = fma(part[s * stride + 2u + c], w, sum);
        }
        float res = sum / total;
        if constexpr (GATE) res *= nu_sigmoid(gates[out_base + c]);
        output[out_base + c] = res;
    }
}
#define NU_ATTN_MERGE_ARGS device const float *, device float *, device const float *, device const float *, constant AttentionDecodeParams &, uint, uint, uint, uint, uint
template [[host_name("nu_attention_merge")]] kernel void nu_attention_merge_t<false, false>(NU_ATTN_MERGE_ARGS);
template [[host_name("nu_attention_merge_sink")]] kernel void nu_attention_merge_t<true, false>(NU_ATTN_MERGE_ARGS);
template [[host_name("nu_attention_merge_sink_gate")]] kernel void nu_attention_merge_t<true, true>(NU_ATTN_MERGE_ARGS);

// ---------------------------------------------------------------------------
// Causal tiled attention for a prefill chunk: `count` query rows at
// positions `position..position+count` attend over the cache rows
// `[0, position + t]` in one dispatch, without a query × visible score
// buffer. Flash-attention forward: one threadgroup per (query head, 32-query
// tile); each of its four SIMD groups owns 8 query rows and walks the key
// tiles of 32 positions up to its own causal limit with an online softmax
// (running max `m` and sum `l` per row), using simdgroup 8×8 matrices for
// both Q·Kᵀ and P·V. The 8×32 score tile round-trips through threadgroup
// memory so the row-wise max/exp/sum can run on plain threads (lane l owns
// row l>>2, eight columns); the rescale of the running output by exp(m_old −
// m_new) is a multiply by a diagonal matrix, applied only when some row's
// max moved. Key sub-blocks that would cross the end of the visible range
// are staged through threadgroup memory with rows past the end zeroed, so
// the kernel never reads a cache row beyond `position + count`; masked
// keys get score −∞ (weight exactly 0), so a finite value in a masked row
// cannot leak. Query rows past `count` in the last tile are computed on the
// caller's padding (the encoder requires a multiple of 8 rows). Widths are
// multiples of 8; a `value_width` above 256 (32 accumulators per SIMD group)
// is covered by several threadgroups per (head, tile), each recomputing the
// scores and owning 256 value columns (Gemma's 512-wide global heads).
// A nonzero `window` (sliding layers) hides keys at positions below
// `query − window + 1`: the key loop starts at the tile holding the SIMD
// group's first visible key, and a row whose keys are all hidden in a tile
// keeps its running max at −∞ (its weights are exactly 0) until one shows.
// A nonempty span `[span_begin, span_end)` of chunk rows (the row-split body
// only) lifts those rows' upper bound to the span's last row: they attend
// to each other bidirectionally, and the SIMD group's key loop runs to the
// span's end when any of its rows is inside.
//
// `T` is the operand type: `float` reads an F32 cache with F32
// queries; `half` reads an F16 cache with a half copy of the queries and
// rounds the probability tile to half before P·V, because the matrix unit
// multiplies operands of one type into F32 accumulators (the matmul's
// contract). Scores, the online softmax, the accumulators, and the output
// stay F32 in both instantiations.
//
// `MODES` (the row-split body only) adds `nu_distance_bias` (`bias`,
// `[chunk row][query head][bias_extent]`) to each visible score and, when
// `sinks` is nonzero, starts each row's softmax at `sinks[chunk row][head]`
// with a sum of 1: a key that carries no value.
struct AttentionChunkParams { uint query_heads; uint kv_heads; uint key_width; uint value_width; uint position; uint count; uint q_stride; uint out_stride; float scale; uint window; uint span_begin; uint span_end; uint bias_extent; uint sinks; };
#define NU_ATTN_KEYS 32 // keys per tile; the score tile is 8 × NU_ATTN_KEYS per SIMD group
template <typename T>
inline void nu_load_rows_masked(thread simdgroup_matrix<T, 8, 8> & m, device const T * src, ulong stride, uint valid_rows, threadgroup T * stage, uint lane, bool transpose) {
    for (uint i = lane; i < 64; i += 32) { uint r = i >> 3, c = i & 7; stage[i] = r < valid_rows ? src[r * stride + c] : T(0.0f); }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(m, stage, 8, ulong2(0, 0), transpose);
    simdgroup_barrier(mem_flags::mem_threadgroup);
}
template <typename T, bool MODES>
kernel void nu_attention_chunk_t(device const T * keys [[buffer(0)]],
                                 device const T * values [[buffer(1)]],
                                 device const T * queries [[buffer(2)]],
                                 device float * output [[buffer(3)]],
                                 device const float * bias [[buffer(4)]],
                                 device const float * sinks [[buffer(5)]],
                                 constant AttentionChunkParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    // Per SIMD group: the F32 score tile and the diagonal, then the T-typed
    // masked-load staging and (half only) the probability tile; in F32 the
    // probabilities overwrite the score tile in place.
    constexpr uint TSTAGE = 64 + (sizeof(T) == 2 ? 8 * NU_ATTN_KEYS : 0);
    threadgroup float scratch[4][8 * NU_ATTN_KEYS + 64];
    threadgroup T tscratch[4][TSTAGE];
    threadgroup float * s = scratch[sg];            // score tile [8][NU_ATTN_KEYS]
    threadgroup float * diag = s + 8 * NU_ATTN_KEYS; // diagonal rescale matrix [8][8]
    threadgroup T * stage = tscratch[sg];           // masked-load staging [8][8]
    threadgroup T * pt = sizeof(T) == 2 ? stage + 64 : (threadgroup T *)s; // probability tile [8][NU_ATTN_KEYS]
    const uint vsplits = (p.value_width + 255) / 256;
    const uint head = group % p.query_heads, rest = group / p.query_heads;
    const uint vs = rest % vsplits, tile = rest / vsplits;
    const uint q0 = tile * 32 + sg * 8;
    if (q0 >= p.count) return; // whole SIMD group past the chunk; no threadgroup barriers follow
    const uint kv = head / (p.query_heads / p.kv_heads);
    const uint total = p.position + p.count;
    const bool group_in_span = q0 < p.span_end && q0 + 8 > p.span_begin;
    const uint limit = max(min(total, p.position + q0 + 8), group_in_span ? p.position + p.span_end : 0u); // exclusive key bound of this SIMD group's rows
    const ulong krow = ulong(p.kv_heads) * p.key_width, vrow = ulong(p.kv_heads) * p.value_width;
    const uint v0 = vs * 256; // this threadgroup's value columns: v0 .. v0 + 8 * vblocks
    device const T * q = queries + ulong(q0) * p.q_stride + ulong(head) * p.key_width;
    device const T * k = keys + ulong(kv) * p.key_width;
    device const T * v = values + ulong(kv) * p.value_width + v0;
    const uint row = lane >> 2, col0 = (lane & 3) * 8;
    const bool row_in_span = q0 + row >= p.span_begin && q0 + row < p.span_end;
    const uint row_limit = row_in_span ? p.position + p.span_end : min(limit, p.position + q0 + row + 1); // exclusive, this lane's query row
    // Sliding window: the first visible key of this lane's row, and of the
    // SIMD group's first row rounded down to a key tile (0 without a window).
    const uint row_lo = (p.window != 0 && p.position + q0 + row + 1 > p.window) ? p.position + q0 + row + 1 - p.window : 0;
    const uint k_begin = (p.window != 0 && p.position + q0 + 1 > p.window) ? (p.position + q0 + 1 - p.window) / NU_ATTN_KEYS * NU_ATTN_KEYS : 0;
    float m = -INFINITY, l = 0.0f;
    const bool row_real = q0 + row < p.count;
    if constexpr (MODES) if (p.sinks != 0 && row_real) { m = sinks[ulong(q0 + row) * p.query_heads + head]; l = 1.0f; }
    simdgroup_float8x8 o[32];
    const uint vblocks = min(p.value_width - v0, 256u) / 8;
    for (uint j = 0; j < 32; ++j) o[j] = simdgroup_float8x8(0.0f);
    for (uint k0 = k_begin; k0 < limit; k0 += NU_ATTN_KEYS) {
        // Scores: S[8][32] = Q[8][key_width] · K[k0..k0+32][key_width]ᵀ, sub-block b covers keys k0+8b.
        simdgroup_float8x8 acc[4];
        for (uint b = 0; b < 4; ++b) acc[b] = simdgroup_float8x8(0.0f);
        for (uint d = 0; d < p.key_width; d += 8) {
            simdgroup_matrix<T, 8, 8> a, kb;
            simdgroup_load(a, q + d, p.q_stride);
            for (uint b = 0; b < 4; ++b) {
                const uint key = k0 + b * 8;
                if (key >= limit) continue;
                if (key + 8 <= limit) simdgroup_load(kb, k + key * krow + d, krow, ulong2(0, 0), true);
                else nu_load_rows_masked(kb, k + key * krow + d, krow, limit - key, stage, lane, true);
                simdgroup_multiply_accumulate(acc[b], a, kb, acc[b]);
            }
        }
        for (uint b = 0; b < 4; ++b) if (k0 + b * 8 < limit) simdgroup_store(acc[b], s + b * 8, NU_ATTN_KEYS);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Online softmax on plain threads: row = lane>>2, eight columns per lane.
        float local[8];
        float tile_max = -INFINITY;
        for (uint c = 0; c < 8; ++c) {
            const uint key = k0 + col0 + c;
            const bool visible = key < row_limit && key >= row_lo;
            float x = s[row * NU_ATTN_KEYS + col0 + c] * p.scale;
            if constexpr (MODES) if (visible && row_real) x += nu_distance_bias(bias, p.bias_extent, p.query_heads, q0 + row, head, p.position + q0 + row - key);
            local[c] = visible ? x : -INFINITY;
            tile_max = max(tile_max, local[c]);
        }
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
        // −∞ only while a windowed row has seen no visible key yet (every row
        // sees its own key by its last tile): then nothing to rescale or add.
        const float m_new = max(m, tile_max);
        const bool empty = m_new == -INFINITY;
        const float alpha = empty ? 1.0f : exp(m - m_new);
        float sum = 0.0f;
        // The sum is taken over the stored (possibly half-rounded) weights, so
        // the normalization matches what P·V multiplies: a perturbed convex
        // combination rather than a mismatched denominator.
        for (uint c = 0; c < 8; ++c) { const T e = T(empty ? 0.0f : exp(local[c] - m_new)); pt[row * NU_ATTN_KEYS + col0 + c] = e; sum += float(e); }
        sum += simd_shuffle_xor(sum, 1);
        sum += simd_shuffle_xor(sum, 2);
        l = l * alpha + sum;
        m = m_new;
        if (simd_any(alpha != 1.0f)) {
            for (uint i = lane; i < 64; i += 32) diag[i] = ((i >> 3) == (i & 7)) ? simd_shuffle(alpha, (i >> 3) * 4) : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 dm;
            simdgroup_load(dm, diag, 8);
            for (uint j = 0; j < 32; ++j) if (j < vblocks) { simdgroup_float8x8 t; simdgroup_multiply(t, dm, o[j]); o[j] = t; }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Output: O[8][value_width] += P[8][32] · V[k0..k0+32][value_width].
        for (uint b = 0; b < 4; ++b) {
            const uint key = k0 + b * 8;
            if (key >= limit) continue;
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, pt + b * 8, NU_ATTN_KEYS);
            for (uint j = 0; j < 32; ++j) {
                if (j >= vblocks) continue;
                simdgroup_matrix<T, 8, 8> vb;
                if (key + 8 <= limit) simdgroup_load(vb, v + key * vrow + j * 8, vrow);
                else nu_load_rows_masked(vb, v + key * vrow + j * 8, vrow, limit - key, stage, lane, false);
                simdgroup_multiply_accumulate(o[j], pm, vb, o[j]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup); // s / pt are rewritten by the next tile
    }
    // Normalize each row by its softmax sum and store.
    for (uint i = lane; i < 64; i += 32) diag[i] = ((i >> 3) == (i & 7)) ? simd_shuffle(1.0f / l, (i >> 3) * 4) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 dm;
    simdgroup_load(dm, diag, 8);
    device float * out = output + ulong(q0) * p.out_stride + ulong(head) * p.value_width + v0;
    for (uint j = 0; j < 32; ++j) {
        if (j >= vblocks) continue;
        simdgroup_float8x8 t;
        simdgroup_multiply(t, dm, o[j]);
        simdgroup_store(t, out + j * 8, p.out_stride);
    }
}
#define NU_ATTN_CHUNK_ARGS device float *, constant AttentionChunkParams &, uint, uint, uint
#define NU_ATTN_CHUNK_MODE_ARGS device float *, device const float *, device const float *, constant AttentionChunkParams &, uint, uint, uint
template [[host_name("nu_attention_chunk")]] kernel void nu_attention_chunk_t<float, false>(device const float *, device const float *, device const float *, NU_ATTN_CHUNK_MODE_ARGS);
template [[host_name("nu_attention_chunk_h")]] kernel void nu_attention_chunk_t<half, false>(device const half *, device const half *, device const half *, NU_ATTN_CHUNK_MODE_ARGS);
template [[host_name("nu_attention_chunk_modes")]] kernel void nu_attention_chunk_t<float, true>(device const float *, device const float *, device const float *, NU_ATTN_CHUNK_MODE_ARGS);
template [[host_name("nu_attention_chunk_h_modes")]] kernel void nu_attention_chunk_t<half, true>(device const half *, device const half *, device const half *, NU_ATTN_CHUNK_MODE_ARGS);

// Register-reuse causal chunk attention: the same contract, tiling, and
// masking as `nu_attention_chunk_t`, with the four SIMD groups of a (head,
// 32-query) tile splitting the 256 value columns (64 each, every group
// covering all 32 query rows) instead of the query rows. Scores keep the row
// split — a group scores its own 8 rows — and the probabilities plus the
// per-row softmax rescale are published through threadgroup memory, so a V
// block serves four row-block multiplies and a published P block eight
// column-block multiplies instead of one each. Probabilities and rescales
// are double-buffered: a group publishing tile t+1 writes the other buffer
// while a slower group still multiplies tile t's, so the tile loop needs one
// threadgroup barrier per 32-key tile. A group whose 8 rows are past the
// caller's padded row count stays out of the score and softmax phases (it
// would read past the query buffer) but still publishes a zero row and joins
// the barriers.
//
// Live registers per lane at F16: 32 F32 output accumulators (64), the score
// tile (8), the Q and K blocks (2), the softmax row (8), four P blocks and
// one V block (5), the rescale diagonal (2), and the index arithmetic (~10)
// — about 48 live 8×8 matrices, inside the 128-register budget; F32 operands
// double the block costs.
#define NU_ATTN_P 32 // query rows per threadgroup, and the published P tile's row count
template <typename T>
kernel void nu_attention_chunk_reuse_t(device const T * keys [[buffer(0)]],
                                       device const T * values [[buffer(1)]],
                                       device const T * queries [[buffer(2)]],
                                       device float * output [[buffer(3)]],
                                       constant AttentionChunkParams & p [[buffer(7)]],
                                       uint group [[threadgroup_position_in_grid]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[4][8 * NU_ATTN_KEYS + 64];
    threadgroup T probabilities[2][NU_ATTN_P * NU_ATTN_KEYS];
    threadgroup float rescale[2][NU_ATTN_P];
    threadgroup float inverse_sum[NU_ATTN_P];
    threadgroup T stage[4][64];
    threadgroup float * s = scores[sg];                // this group's score tile [8][32]
    threadgroup float * diag = s + 8 * NU_ATTN_KEYS;   // rescale diagonal [8][8]
    const uint vsplits = (p.value_width + 255) / 256;
    const uint head = group % p.query_heads, rest = group / p.query_heads;
    const uint vs = rest % vsplits, tile = rest / vsplits;
    const uint q0 = tile * NU_ATTN_P;                  // first query row of the tile
    const uint kv = head / (p.query_heads / p.kv_heads);
    const uint total = p.position + p.count;
    const uint limit = min(total, p.position + q0 + NU_ATTN_P); // exclusive key bound of the tile
    const uint padded_rows = (p.count + 7) / 8 * 8;    // rows the caller allocated
    const ulong krow = ulong(p.kv_heads) * p.key_width, vrow = ulong(p.kv_heads) * p.value_width;
    const uint v0 = vs * 256;
    const uint vblocks = min(p.value_width - v0, 256u) / 8;
    const uint cb_begin = min(sg * 8, vblocks), cb_end = min(cb_begin + 8, vblocks), cb_cols = cb_end - cb_begin;
    const uint row = lane >> 2, col0 = (lane & 3) * 8;
    const uint grow = sg * 8 + row;                    // this lane's row within the 32-row tile
    const uint row_limit = min(limit, p.position + q0 + grow + 1);
    const uint row_lo = (p.window != 0 && p.position + q0 + grow + 1 > p.window) ? p.position + q0 + grow + 1 - p.window : 0;
    const uint k_begin = (p.window != 0 && p.position + q0 + 1 > p.window) ? (p.position + q0 + 1 - p.window) / NU_ATTN_KEYS * NU_ATTN_KEYS : 0;
    const bool active = q0 + sg * 8 < padded_rows;     // this group's rows exist in the caller's buffers
    device const T * q = queries + ulong(q0 + sg * 8) * p.q_stride + ulong(head) * p.key_width;
    device const T * k = keys + ulong(kv) * p.key_width;
    device const T * v = values + ulong(kv) * p.value_width + v0 + cb_begin * 8;
    float m = -INFINITY, l = 0.0f;
    simdgroup_float8x8 o[32];
    for (uint j = 0; j < 32; ++j) o[j] = simdgroup_float8x8(0.0f);
    uint tile_index = 0;
    for (uint k0 = k_begin; k0 < limit; k0 += NU_ATTN_KEYS, ++tile_index) {
        const uint buf = tile_index & 1u;
        if (active) {
            // Scores: S[8][32] = Q[8][key_width] · K[k0..k0+32][key_width]ᵀ.
            simdgroup_float8x8 acc[4];
            for (uint b = 0; b < 4; ++b) acc[b] = simdgroup_float8x8(0.0f);
            for (uint d = 0; d < p.key_width; d += 8) {
                simdgroup_matrix<T, 8, 8> a, kb;
                simdgroup_load(a, q + d, p.q_stride);
                for (uint b = 0; b < 4; ++b) {
                    const uint key = k0 + b * 8;
                    if (key >= limit) continue;
                    if (key + 8 <= limit) simdgroup_load(kb, k + key * krow + d, krow, ulong2(0, 0), true);
                    else nu_load_rows_masked(kb, k + key * krow + d, krow, limit - key, stage[sg], lane, true);
                    simdgroup_multiply_accumulate(acc[b], a, kb, acc[b]);
                }
            }
            for (uint b = 0; b < 4; ++b) if (k0 + b * 8 < limit) simdgroup_store(acc[b], s + b * 8, NU_ATTN_KEYS);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            // Online softmax on plain threads; publish P and this row's rescale.
            float local[8];
            float tile_max = -INFINITY;
            for (uint c = 0; c < 8; ++c) {
                const uint key = k0 + col0 + c;
                local[c] = (key < row_limit && key >= row_lo) ? s[row * NU_ATTN_KEYS + col0 + c] * p.scale : -INFINITY;
                tile_max = max(tile_max, local[c]);
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 2));
            const float m_new = max(m, tile_max);
            const bool empty = m_new == -INFINITY;
            const float alpha = empty ? 1.0f : exp(m - m_new);
            float sum = 0.0f;
            for (uint c = 0; c < 8; ++c) { const T e = T(empty ? 0.0f : exp(local[c] - m_new)); probabilities[buf][grow * NU_ATTN_KEYS + col0 + c] = e; sum += float(e); }
            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 2);
            l = l * alpha + sum;
            m = m_new;
            if ((lane & 3) == 0) rescale[buf][grow] = alpha;
        } else {
            for (uint c = 0; c < 8; ++c) probabilities[buf][grow * NU_ATTN_KEYS + col0 + c] = T(0.0f);
            if ((lane & 3) == 0) rescale[buf][grow] = 1.0f;
        }
        // The published probabilities and rescales are read by every group;
        // the other buffer of the double buffer is still being multiplied, so
        // this one barrier also orders the previous tile's readers.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_any(rescale[buf][lane] != 1.0f)) {
            for (uint rb = 0; rb < 4; ++rb) {
                for (uint i = lane; i < 64; i += 32) diag[i] = ((i >> 3) == (i & 7)) ? rescale[buf][rb * 8 + (i >> 3)] : 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 dm;
                simdgroup_load(dm, diag, 8);
                for (uint j = 0; j < cb_cols; ++j) { simdgroup_float8x8 t; simdgroup_multiply(t, dm, o[rb * 8 + j]); o[rb * 8 + j] = t; }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        // O += P[32][32] · V[k0..k0+32][64], this group's eight column blocks.
        for (uint b = 0; b < 4; ++b) {
            const uint key = k0 + b * 8;
            if (key >= limit) continue;
            simdgroup_matrix<T, 8, 8> pm[4];
            for (uint rb = 0; rb < 4; ++rb) simdgroup_load(pm[rb], probabilities[buf] + rb * 8 * NU_ATTN_KEYS + b * 8, NU_ATTN_KEYS);
            for (uint j = 0; j < cb_cols; ++j) {
                simdgroup_matrix<T, 8, 8> vb;
                if (key + 8 <= limit) simdgroup_load(vb, v + key * vrow + j * 8, vrow);
                else nu_load_rows_masked(vb, v + key * vrow + j * 8, vrow, limit - key, stage[sg], lane, false);
                for (uint rb = 0; rb < 4; ++rb) simdgroup_multiply_accumulate(o[rb * 8 + j], pm[rb], vb, o[rb * 8 + j]);
            }
        }
    }
    if (active) if ((lane & 3) == 0) inverse_sum[grow] = 1.0f / l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Normalize each row by its softmax sum and store this group's columns.
    device float * out = output + ulong(q0) * p.out_stride + ulong(head) * p.value_width + v0 + cb_begin * 8;
    for (uint rb = 0; rb < 4; ++rb) {
        if (q0 + rb * 8 >= padded_rows) continue;
        for (uint i = lane; i < 64; i += 32) diag[i] = ((i >> 3) == (i & 7)) ? inverse_sum[rb * 8 + (i >> 3)] : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, diag, 8);
        for (uint j = 0; j < cb_cols; ++j) {
            simdgroup_float8x8 t;
            simdgroup_multiply(t, dm, o[rb * 8 + j]);
            simdgroup_store(t, out + rb * 8 * p.out_stride + j * 8, p.out_stride);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
template [[host_name("nu_attention_chunk_reuse")]] kernel void nu_attention_chunk_reuse_t<float>(device const float *, device const float *, device const float *, NU_ATTN_CHUNK_ARGS);
template [[host_name("nu_attention_chunk_reuse_h")]] kernel void nu_attention_chunk_reuse_t<half>(device const half *, device const half *, device const half *, NU_ATTN_CHUNK_ARGS);


// The materialized chunk body: the structure of `nu_segments_*` (scores to
// an F32 strip, exact two-pass softmax statistics, then P·V; both products
// as F32 matmul tiles with operands staged in threadgroup memory) reading a
// cache instead of a sequence. No span: chunk row r sees cache rows
// [0, position + r], or with a nonzero `window` its last `window` of them.
// A tile's strip starts at its `base` key (0 causal; with a window, the
// 32-aligned key below its first row's earliest), so a windowed strip is
// at most `window` + 96 wide. A dispatch covers `tiles` 32-row tiles
// from `tile0`; tile i's strip rows are `row_stride` floats apart, head h's
// strips start at h · tiles · 32 · row_stride, and the (max, 1 / sum) pairs
// follow all heads' strips, one per strip row. `T` is the cache's type;
// queries and output are F32, and the staging converts to F32, so an F16
// cache multiplies in F32 like an F32 one. Rows past `count` up to the
// caller's padding are computed over keys clamped to the chunk's end.
// `BIAS` scores add `nu_distance_bias` (`[chunk row][query head][bias_extent]`)
// to each visible key; `SINK` statistics add `exp(sinks[chunk row][head])`
// to each row's sum, a key that carries no value. Mode 3 (`_masked`) hides
// the keys of every block of `mask_block` rows whose bit is clear in the
// chunk row's mask (`bias` as `[chunk row][mask_stride]` words,
// `nu_sparse_mask`); padding rows take no mask.
struct ChunkStripParams { uint query_heads; uint kv_heads; uint key_width; uint value_width; uint position; uint count; uint q_stride; uint out_stride; float scale; uint tile0; uint tiles; uint row_stride; uint window; uint bias_extent; uint rel_stride; uint mask_stride; uint mask_block; };
struct ChunkTile { uint first; uint rows; uint base; uint span; uint total; };
inline ChunkTile nu_chunk_tile(constant ChunkStripParams & p, uint index) {
    ChunkTile t;
    t.total = p.position + p.count;
    t.first = (p.tile0 + index) * 32;
    t.rows = min(32u, (p.count + 7) / 8 * 8 - t.first);
    t.span = (min(p.position + t.first + t.rows, t.total) + 31) / 32 * 32;
    const uint low = p.position + t.first + 1; // the first row's keys end here
    t.base = p.window != 0 && low > p.window ? (low - p.window) / 32 * 32 : 0;
    return t;
}
template <typename T>
inline float4 nu_load4(device const T * x) { return float4(*(device const vec<T, 4> *)x); }
inline float4 nu_load4_t(device const float * x) { return float4(*(device const packed_float4 *)x); }
inline half4 nu_load4_t(device const half * x) { return half4(*(device const packed_half4 *)x); }

// Scores (32×32 F32 MMA by default; F16 cache + fused relative bias
// `nu_chunk_scores_h_rel` uses 32×128 half-MMA tiles with DK=32):
// one threadgroup per (tile, head × KTILE-key block).
// `nu_chunk_scores_h_rel` (`KTILE = 128`) stages `qs[32][32]` (2 KB) +
// row-major `ks[128][32]` (8 KB, coalesced half4 stores + hardware transpose)
// = 10 KB (3 TGs/core), with each of the 4 SIMD groups accumulating 32×32
// (`acc[4][4]` = 2.0 MMAs/load). Fully visible, unbiased tiles (94%+ of 32K
// global tiles) fold `p.scale` into `qs` and `simdgroup_store` straight to
// `scores`, skipping TG staging and masking; diagonal/windowed/biased tiles
// reuse the same 10 KB in four 32×32 passes (`result[32][32]` 4 KB +
// `s_rel[32][16]` 2 KB + `s_B[64][16]` 4 KB).
template <typename T, uint BIAS_MODE>
kernel void nu_chunk_scores_t(device const float * queries [[buffer(0)]],
                              device const T * keys [[buffer(1)]],
                              device float * scores [[buffer(2)]],
                              device const float * bias [[buffer(3)]],
                              device const float * bias_w [[buffer(4)]],
                              constant ChunkStripParams & p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 local [[thread_position_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint tid = local.x;
    const ChunkTile t = nu_chunk_tile(p, group.x);
    const uint head = group.y % p.query_heads, block = group.y / p.query_heads;
    const uint kv = head / (p.query_heads / p.kv_heads);
    const ulong kstride = ulong(p.kv_heads) * p.key_width;
    device const T * kbase = keys + ulong(kv) * p.key_width;

    if constexpr (sizeof(T) == 2 && BIAS_MODE == 2u) {
        constexpr uint KTILE = 128u;
        const uint key0 = t.base + block * KTILE;
        if (key0 >= t.span) return;
        const uint strip_cols = min(KTILE, p.row_stride - block * KTILE);
        const uint q_first_hi = min(p.position + t.first + 1u, t.total);
        const uint q_last_hi = min(p.position + t.first + t.rows, t.total);
        const uint max_lo = (p.window != 0u && q_last_hi > p.window) ? (q_last_hi - p.window) : 0u;
        const bool all_visible = (t.rows == 32u) && (strip_cols == KTILE) && (key0 + KTILE <= q_first_hi) && (key0 >= max_lo);
        const uint real_rows = min(t.rows, p.count - t.first);
        const uint d_min_all = (p.position + t.first > key0 + KTILE - 1u) ? (p.position + t.first - (key0 + KTILE - 1u)) : 0u;
        const bool has_bias_any = (BIAS_MODE == 1u) || ((BIAS_MODE == 2u) && (p.position + t.first + real_rows > key0) && (d_min_all < p.bias_extent));
        const bool fast_path = all_visible && !has_bias_any;
        const float q_scale = fast_path ? p.scale : 1.0f;
        threadgroup float4 smem[640u]; // 10,240 B: qs[32][32] (2 KB) + ks[128][32] (8 KB)
        threadgroup half * qs = (threadgroup half *)smem;
        threadgroup half * ks = qs + 32u * 32u;
        const uint r = tid >> 2, col = (tid & 3u) * 8u;
        const bool q_ok = r < t.rows;
        device const float * qrow = queries + ulong(t.first + r) * p.q_stride + ulong(head) * p.key_width;
        const uint sub_key = sg * 32u;
        simdgroup_float8x8 acc[4][4];
        for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
        for (uint d0 = 0; d0 < p.key_width; d0 += 32u) {
            const uint dn = min(32u, p.key_width - d0);
            for (uint c = 0; c < 2u; ++c) {
                const bool d_ok = col + 4u * c < dn;
                ((threadgroup half4 *)(qs + r * 32u + col))[c] = q_ok && d_ok ? half4(((device const float4 *)(qrow + d0 + col))[c] * q_scale) : half4(0.0h);
            }
            for (uint kb = 0; kb < KTILE; kb += 32u) {
                const uint kr = kb + r;
                const bool k_ok = key0 + kr < t.total;
                device const half * krow = kbase + ulong(key0 + kr) * kstride + d0 + col;
                threadgroup half4 * dst = (threadgroup half4 *)(ks + kr * 32u + col);
                for (uint c = 0; c < 2u; ++c) {
                    const bool d_ok = col + 4u * c < dn;
                    dst[c] = k_ok && d_ok ? half4(*(device const packed_half4 *)(krow + 4u * c)) : half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint k8 = 0; k8 < 32u; k8 += 8u) {
                simdgroup_matrix<half, 8, 8> a[4];
                for (uint i = 0; i < 4u; ++i) simdgroup_load(a[i], qs + (8u * i) * 32u + k8, 32u);
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_matrix<half, 8, 8> b;
                    simdgroup_load(b, ks + (sub_key + 8u * j) * 32u + k8, 32u, ulong2(0, 0), true);
                    for (uint i = 0; i < 4u; ++i) simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float * strip = scores + ulong(head) * p.tiles * 32u * p.row_stride + ulong(group.x) * 32u * p.row_stride + block * KTILE;
        if (fast_path) {
            for (uint i = 0; i < 4u; ++i)
                for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], strip + ulong(8u * i) * p.row_stride + sub_key + 8u * j, p.row_stride);
            return;
        }
        threadgroup float * result = (threadgroup float *)smem; // [32][32], 4 KB (256 float4s)
        threadgroup float4 * s_rel = smem + 256u;             // [32][4], 2 KB (128 float4s)
        threadgroup float4 * s_B = smem + 384u;               // [64][4], 4 KB (256 float4s)
        if constexpr (BIAS_MODE == 2u) {
            if (has_bias_any) {
                const uint rr = tid >> 2, c4 = tid & 3u;
                if (rr < real_rows)
                    s_rel[tid] = ((device const float4 *)(bias + ulong(t.first + rr) * p.rel_stride + ulong(head) * 16u))[c4];
            }
        }
        for (uint pass = 0; pass < 4u; ++pass) {
            const uint pcol0 = pass * 32u;
            if (pcol0 >= strip_cols) break;
            const uint pkey0 = key0 + pcol0;
            if (sg == pass) {
                for (uint i = 0; i < 4u; ++i) for (uint j = 0; j < 4u; ++j)
                    simdgroup_store(acc[i][j], result + (8u * i) * 32u + 8u * j, 32u);
            }
            uint pd_min = 0;
            bool pass_bias = false;
            if constexpr (BIAS_MODE == 2u) {
                if (has_bias_any) {
                    pd_min = (p.position + t.first > pkey0 + 31u) ? (p.position + t.first - (pkey0 + 31u)) : 0u;
                    pass_bias = (p.position + t.first + real_rows > pkey0) && (pd_min < p.bias_extent);
                    if (pass_bias) {
                        const uint pd_hi = min(p.position + t.first + real_rows - 1u - pkey0, p.bias_extent - 1u);
                        const uint b_rows = pd_hi - pd_min + 1u;
                        for (uint i = tid; i < b_rows * 4u; i += 128u) {
                            const uint br = i >> 2, bc = i & 3u;
                            s_B[i] = ((device const float4 *)(bias_w + ulong(pd_min + br) * 16u))[bc];
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint pcols = min(32u, strip_cols - pcol0);
            for (uint e = tid; e < t.rows * 32u; e += 128u) {
                const uint row = e >> 5, col = e & 31u;
                if (col >= pcols) continue;
                const uint hi = min(p.position + t.first + row + 1u, t.total);
                const uint lo = p.window != 0u && hi > p.window ? hi - p.window : 0u;
                const uint key = pkey0 + col;
                const bool visible = key < hi && key >= lo;
                float x = result[e] * p.scale;
                if constexpr (BIAS_MODE == 1u) {
                    if (visible && t.first + row < p.count) x += nu_distance_bias(bias, p.bias_extent, p.query_heads, t.first + row, head, hi - 1u - key);
                } else if constexpr (BIAS_MODE == 2u) {
                    if (pass_bias && visible && row < real_rows) {
                        const uint d = hi - 1u - key;
                        if (d < p.bias_extent) {
                            const uint bidx = d - pd_min;
                            x += nu_dot(s_rel[row * 4u + 0u], s_B[bidx * 4u + 0u],
                                 nu_dot(s_rel[row * 4u + 1u], s_B[bidx * 4u + 1u],
                                 nu_dot(s_rel[row * 4u + 2u], s_B[bidx * 4u + 2u],
                                 nu_dot(s_rel[row * 4u + 3u], s_B[bidx * 4u + 3u], 0.0f))));
                        }
                    }
                }
                strip[ulong(row) * p.row_stride + pcol0 + col] = visible ? x : -INFINITY;
            }
            if (pass < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    constexpr uint KTILE = 32u;
    const uint key0 = t.base + block * KTILE;
    if (key0 >= t.span) return; // uniform over the threadgroup
    threadgroup float4 smem[1024u];
    threadgroup float * qs = (threadgroup float *)smem; // [32][64]
    threadgroup float * kt = qs + 32u * 64u;            // [64][32]
    const uint r = tid >> 2, seg = tid & 3u;
    const bool q_ok = r < t.rows;
    device const float * qrow = queries + ulong(t.first + r) * p.q_stride + ulong(head) * p.key_width;
    const uint sub_row = (sg & 1u) * 16u, sub_key = (sg >> 1) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d0 = 0; d0 < p.key_width; d0 += 64u) {
        const uint dn = min(64u, p.key_width - d0); // a multiple of 8, uniform
        for (uint c = 0; c < 4u; ++c) {
            const bool d_ok = seg * 16u + 4u * c < dn;
            const float4 x = q_ok && d_ok ? ((device const float4 *)(qrow + d0 + seg * 16u))[c] : float4(0.0f);
            ((threadgroup float4 *)(qs + r * 64u + seg * 16u))[c] = x;
        }
        const bool k_ok = key0 + r < t.total;
        device const T * krow = kbase + ulong(key0 + r) * kstride + d0 + seg * 16u;
        for (uint c = 0; c < 4u; ++c) {
            const bool d_ok = seg * 16u + 4u * c < dn;
            const float4 y = k_ok && d_ok ? nu_load4(krow + 4u * c) : float4(0.0f);
            threadgroup float * column = kt + (seg * 16u + 4u * c) * KTILE + r;
            column[0] = y.x; column[KTILE] = y.y; column[2u * KTILE] = y.z; column[3u * KTILE] = y.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < dn; k8 += 8u) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2u; ++i) simdgroup_load(a[i], qs + (sub_row + 8u * i) * 64u + k8, 64u);
            for (uint j = 0; j < 2u; ++j) simdgroup_load(b[j], kt + k8 * KTILE + sub_key + 8u * j, KTILE);
            for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float * result = (threadgroup float *)smem; // [32][32]
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j)
        simdgroup_store(acc[i][j], result + (sub_row + 8u * i) * KTILE + sub_key + 8u * j, KTILE);
    threadgroup float4 * s_rel = smem + 256u; // [32][4], 2 KB
    threadgroup float4 * s_B = smem + 384u;   // [64][4], 4 KB
    uint real_rows = 0, d_min = 0;
    bool has_bias = false;
    if constexpr (BIAS_MODE == 2u) {
        real_rows = min(t.rows, p.count - t.first);
        d_min = (p.position + t.first > key0 + KTILE - 1u) ? (p.position + t.first - (key0 + KTILE - 1u)) : 0u;
        has_bias = (p.position + t.first + real_rows > key0) && (d_min < p.bias_extent);
        if (has_bias) {
            const uint rr = tid >> 2, c4 = tid & 3u;
            if (rr < real_rows)
                s_rel[tid] = ((device const float4 *)(bias + ulong(t.first + rr) * p.rel_stride + ulong(head) * 16u))[c4];
            const uint d_hi = min(p.position + t.first + real_rows - 1u - key0, p.bias_extent - 1u);
            const uint b_rows = d_hi - d_min + 1u;
            for (uint i = tid; i < b_rows * 4u; i += 128u) {
                const uint br = i >> 2, bc = i & 3u;
                s_B[i] = ((device const float4 *)(bias_w + ulong(d_min + br) * 16u))[bc];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint strip_cols = min(KTILE, p.row_stride - block * KTILE);
    device float * strip = scores + ulong(head) * p.tiles * 32 * p.row_stride + ulong(group.x) * 32 * p.row_stride + block * KTILE;
    for (uint e = tid; e < t.rows * KTILE; e += 128u) {
        const uint row = e / KTILE, col = e % KTILE;
        if (col >= strip_cols) continue;
        const uint hi = min(p.position + t.first + row + 1, t.total); // exclusive
        const uint lo = p.window != 0 && hi > p.window ? hi - p.window : 0;
        const uint key = key0 + col;
        bool visible = key < hi && key >= lo;
        if constexpr (BIAS_MODE == 3u) {
            if (visible && t.first + row < p.count) {
                const uint kb = key / p.mask_block;
                visible = ((((device const uint *)bias)[ulong(t.first + row) * p.mask_stride + kb / 32u] >> (kb % 32u)) & 1u) != 0u;
            }
        }
        float x = result[e] * p.scale;
        if constexpr (BIAS_MODE == 1u) {
            if (visible && t.first + row < p.count) x += nu_distance_bias(bias, p.bias_extent, p.query_heads, t.first + row, head, hi - 1 - key);
        } else if constexpr (BIAS_MODE == 2u) {
            if (has_bias && visible && row < real_rows) {
                const uint d = hi - 1u - key;
                if (d < p.bias_extent) {
                    const uint bidx = d - d_min;
                    x += nu_dot(s_rel[row * 4u + 0u], s_B[bidx * 4u + 0u],
                         nu_dot(s_rel[row * 4u + 1u], s_B[bidx * 4u + 1u],
                         nu_dot(s_rel[row * 4u + 2u], s_B[bidx * 4u + 2u],
                         nu_dot(s_rel[row * 4u + 3u], s_B[bidx * 4u + 3u], 0.0f))));
                }
            }
        }
        strip[ulong(row) * p.row_stride + col] = visible ? x : -INFINITY;
    }
}
#define NU_CHUNK_SCORES(NAME, T, MODE) \
    template [[host_name("nu_chunk_scores" NAME)]] kernel void nu_chunk_scores_t<T, MODE>(device const float *, device const T *, device float *, device const float *, device const float *, constant ChunkStripParams &, uint2, uint2, uint);
NU_CHUNK_SCORES("", float, 0u) NU_CHUNK_SCORES("_h", half, 0u)
NU_CHUNK_SCORES("_biased", float, 1u) NU_CHUNK_SCORES("_h_biased", half, 1u)
NU_CHUNK_SCORES("_rel", float, 2u) NU_CHUNK_SCORES("_h_rel", half, 2u)
NU_CHUNK_SCORES("_masked", float, 3u) NU_CHUNK_SCORES("_h_masked", half, 3u)

// Statistics: one threadgroup per (tile, head), one SIMD group per strip
// row, as `nu_segments_stats`. A row that sees no key gets (0, 0), so its
// values come out zero.
template <bool SINK>
kernel void nu_chunk_stats_t(device float * scores [[buffer(0)]],
                             device const float * sinks [[buffer(1)]],
                             constant ChunkStripParams & p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const ChunkTile t = nu_chunk_tile(p, group.x);
    const ulong head_stride = ulong(p.tiles) * 32 * p.row_stride;
    device const float * strip = scores + group.y * head_stride + ulong(group.x) * 32 * p.row_stride;
    device float2 * stats = (device float2 *)(scores + p.query_heads * head_stride) + group.y * p.tiles * 32 + group.x * 32;
    const uint len = t.span - t.base;
    const uint len4 = len >> 2;
    for (uint row = sg; row < t.rows; row += 8) {
        float m = -INFINITY, sum = 0.0f;
        if (len >= 256u) {
            device const float4 * x4 = (device const float4 *)(strip + ulong(row) * p.row_stride);
            for (uint i = lane; i < len4; i += 32u) {
                const float4 v = x4[i];
                const float bmax = max(max(v.x, v.y), max(v.z, v.w));
                if (bmax == -INFINITY) continue;
                if (bmax > m) {
                    sum = (m == -INFINITY) ? 0.0f : (sum * exp(m - bmax));
                    m = bmax;
                }
                sum += exp(v.x - m) + exp(v.y - m) + exp(v.z - m) + exp(v.w - m);
            }
        } else {
            device const float * x = strip + ulong(row) * p.row_stride;
            for (uint i = lane; i < len; i += 32u) {
                const float v = x[i];
                if (v == -INFINITY) continue;
                if (v > m) { sum = sum * exp(m - v) + 1.0f; m = v; }
                else sum += exp(v - m);
            }
        }
        float mx = simd_max(m), sink = -INFINITY;
        if constexpr (SINK) if (t.first + row < p.count) { sink = sinks[ulong(t.first + row) * p.query_heads + group.y]; mx = max(mx, sink); }
        float total = simd_sum(m == -INFINITY ? 0.0f : sum * exp(m - mx));
        if constexpr (SINK) if (sink != -INFINITY) total += exp(sink - mx);
        if (lane == 0) stats[row] = mx == -INFINITY ? float2(0.0f) : float2(mx, 1.0f / total);
    }
}
template [[host_name("nu_chunk_stats")]] kernel void nu_chunk_stats_t<false>(device float *, device const float *, constant ChunkStripParams &, uint2, uint, uint);
template [[host_name("nu_chunk_stats_sink")]] kernel void nu_chunk_stats_t<true>(device float *, device const float *, constant ChunkStripParams &, uint2, uint, uint);

// Values (F32/F16 cache, F32 MMA): one threadgroup per (tile, head × 32 value
// columns), as `nu_segments_values`; key rows past the chunk's end stage as zeros.
template <typename T>
kernel void nu_chunk_values_t(device const float * scores [[buffer(0)]],
                              device const T * values [[buffer(1)]],
                              device float * output [[buffer(2)]],
                              constant ChunkStripParams & p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 local [[thread_position_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint tid = local.x;
    threadgroup float ps[32 * 32]; // [row][key]
    threadgroup float vs[32 * 32]; // [key][column]
    const ChunkTile t = nu_chunk_tile(p, group.x);
    const uint head = group.y % p.query_heads, cb = group.y / p.query_heads;
    const uint kv = head / (p.query_heads / p.kv_heads);
    const uint c0 = cb * 32;
    const uint cn = min(32u, p.value_width - c0); // a multiple of 8, uniform
    const uint r = tid >> 2, part = (tid & 3) * 8;
    const bool c_ok = part < cn;
    const bool p_ok = r < t.rows;
    const ulong head_stride = ulong(p.tiles) * 32 * p.row_stride;
    device const float * prow = scores + head * head_stride + (ulong(group.x) * 32 + r) * p.row_stride + part;
    device const float2 * stats = (device const float2 *)(scores + p.query_heads * head_stride) + head * p.tiles * 32 + group.x * 32;
    const float2 st = p_ok ? stats[r] : float2(0.0f);
    const ulong vrow = ulong(p.kv_heads) * p.value_width;
    device const T * vbase = values + ulong(kv) * p.value_width + c0 + part;
    const uint sub_row = (sg & 1) * 16, sub_col = (sg >> 1) * 16;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < t.span - t.base; k0 += 32) {
        const uint key = t.base + k0 + r;
        for (uint c = 0; c < 2; ++c) {
            ((threadgroup float4 *)(ps + r * 32 + part))[c] = p_ok ? exp(((device const float4 *)(prow + k0))[c] - st.x) * st.y : float4(0.0f);
            ((threadgroup float4 *)(vs + r * 32 + part))[c] = key < t.total && c_ok ? nu_load4(vbase + ulong(key) * vrow + 4 * c) : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < 32; k8 += 8) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], ps + (sub_row + 8 * i) * 32 + k8, 32);
            for (uint j = 0; j < 2; ++j) simdgroup_load(b[j], vs + k8 * 32 + sub_col + 8 * j, 32);
            for (uint i = 0; i < 2; ++i) for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float * out = output + ulong(t.first) * p.out_stride + ulong(head) * p.value_width + c0;
    for (uint i = 0; i < 2; ++i) {
        if (sub_row + 8 * i >= t.rows) continue;
        for (uint j = 0; j < 2; ++j)
            if (sub_col + 8 * j < cn) simdgroup_store(acc[i][j], out + ulong(sub_row + 8 * i) * p.out_stride + sub_col + 8 * j, p.out_stride);
    }
}
template [[host_name("nu_chunk_values")]] kernel void nu_chunk_values_t<float>(device const float *, device const float *, device float *, constant ChunkStripParams &, uint2, uint2, uint);
template [[host_name("nu_chunk_values_h")]] kernel void nu_chunk_values_t<half>(device const float *, device const half *, device float *, constant ChunkStripParams &, uint2, uint2, uint);

// Values (F16 cache, 128-col half MMA): one threadgroup covers 32 query rows ×
// 128 value columns (4 SIMD groups × 32 cols, `acc[4][4]` = 2.0 MMAs/load,
// 10 KB TG memory). Reads `scores` and evaluates `exp()` once per 128 value
// columns instead of 4×.
kernel void nu_chunk_values_h_128(device const float * scores [[buffer(0)]],
                              device const half * values [[buffer(1)]],
                              device float * output [[buffer(2)]],
                              constant ChunkStripParams & p [[buffer(7)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint2 local [[thread_position_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint tid = local.x;
    threadgroup half ps[32 * 32];  // [row][key], 2 KB
    threadgroup half vs[32 * 128]; // [key][col], 8 KB
    const ChunkTile t = nu_chunk_tile(p, group.x);
    const uint head = group.y % p.query_heads, cb = group.y / p.query_heads;
    const uint kv = head / (p.query_heads / p.kv_heads);
    const uint c0 = cb * 128u;
    const uint cn = min(128u, p.value_width - c0); // multiple of 8, uniform
    const uint r = tid >> 2, part = (tid & 3u) * 8u;
    const bool p_ok = r < t.rows;
    const ulong head_stride = ulong(p.tiles) * 32 * p.row_stride;
    device const float * prow = scores + head * head_stride + (ulong(group.x) * 32 + r) * p.row_stride + part;
    device const float2 * stats = (device const float2 *)(scores + p.query_heads * head_stride) + head * p.tiles * 32 + group.x * 32;
    const float2 st = p_ok ? stats[r] : float2(0.0f);
    const ulong vrow = ulong(p.kv_heads) * p.value_width;
    device const half * vbase = values + ulong(kv) * p.value_width + c0;
    const uint vr0 = tid >> 4, vc = (tid & 15u) * 8u;
    const bool vc_ok = vc < cn;
    const uint sub_col = sg * 32u;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint k0 = 0; k0 < t.span - t.base; k0 += 32u) {
        for (uint c = 0; c < 2u; ++c) {
            ((threadgroup half4 *)(ps + r * 32u + part))[c] = p_ok ? half4(exp(((device const float4 *)(prow + k0))[c] - st.x) * st.y) : half4(0.0h);
        }
        for (uint sr = 0; sr < 32u; sr += 8u) {
            const uint kr = vr0 + sr;
            const uint key = t.base + k0 + kr;
            threadgroup half4 * dst = (threadgroup half4 *)(vs + kr * 128u + vc);
            if (key < t.total && vc_ok) {
                device const half * vp = vbase + ulong(key) * vrow + vc;
                dst[0] = half4(*(device const packed_half4 *)vp);
                dst[1] = half4(*(device const packed_half4 *)(vp + 4u));
            } else {
                dst[0] = half4(0.0h);
                dst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < 32u; k8 += 8u) {
            simdgroup_matrix<half, 8, 8> a[4], b[4];
            for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], ps + (8u * i) * 32u + k8, 32u);
            for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], vs + k8 * 128u + sub_col + 8u * j, 128u);
            for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float * out = output + ulong(t.first) * p.out_stride + ulong(head) * p.value_width + c0;
    for (uint i = 0; i < 4; ++i) {
        if (8u * i >= t.rows) continue;
        for (uint j = 0; j < 4; ++j)
            if (sub_col + 8u * j < cn) simdgroup_store(acc[i][j], out + ulong(8u * i) * p.out_stride + sub_col + 8u * j, p.out_stride);
    }
}
