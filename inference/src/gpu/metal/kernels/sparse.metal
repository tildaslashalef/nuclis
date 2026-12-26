// Index-selected sparse attention's pieces (Qwen4's lightning indexer): the
// pooled block keys, the block scores, the top-budget selection, and the
// block mask the materialized chunk body reads. The host side is
// ops/sparse.zig; the references are `cpu.sparse` and the CPU runtime's
// `blockKey` (docs/models/qwen4.md § Forward pass).

// Copies `keep` consecutive raw index rows from `src[src_first ..]` into
// `ring[(dst_first + t) % ring_rows]` (one SIMD group per row).
struct SparseRingParams { uint width, src_first, dst_first, ring_rows, raw_stride; };
kernel void nu_sparse_ring_write(device const float * src [[buffer(0)]],
                                 device float * ring [[buffer(1)]],
                                 constant SparseRingParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    const uint dst_slot = (p.dst_first + group) % p.ring_rows;
    device const float * s = src + ulong(p.src_first + group) * p.raw_stride;
    device float * d = ring + ulong(dst_slot) * p.width;
    for (uint i = lane; i < p.width; i += 32u) d[i] = s[i];
}

// Block keys `first .. first + count`: the F32 mean of each block's `ratio`
// raw rows (summed in row order, as `cpu.sparse.pool`), RMS-normalized and
// scaled by `weight`, then its leading `dims` channels rotated split-half at
// the block's first row (`table` as `ropeTable`), stored as `OUT` (`float`,
// `half`, or `uchar` OCP FP8 E4M3FN). When `ring_rows > 0`, rows `< position`
// come from `ring[row % ring_rows]` and rows `>= position` from
// `raw[row - position]`; when `ring_rows == 0`, all rows come from `raw[row]`.
// One SIMD group per block; `width` is at most 1,024.
struct SparseKeysParams { uint width, ratio, first, raw_stride, out_stride, dims, position, ring_rows; float eps; };
inline void nu_sparse_store_val(float v, device float * dst) { *dst = v; }
inline void nu_sparse_store_val(float v, device half * dst) { *dst = half(v); }
inline void nu_sparse_store_val(float v, device uchar * dst) { *dst = nu_fp8_e4m3_encode(v); }

template <typename OUT>
kernel void nu_sparse_block_keys_t(device const float * raw [[buffer(0)]],
                                   device const float * weight [[buffer(1)]],
                                   device const float2 * table [[buffer(2)]],
                                   device OUT * out [[buffer(3)]],
                                   device const float * ring [[buffer(4)]],
                                   constant SparseKeysParams & p [[buffer(7)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float x[1024];
    const uint b = p.first + group;
    const uint row0 = b * p.ratio;
    device OUT * y = out + ulong(b) * p.out_stride;
    float sum = 0.0f;
    for (uint i = lane; i < p.width; i += 32u) {
        float s = 0.0f;
        for (uint k = 0; k < p.ratio; ++k) {
            const uint row = row0 + k;
            if (p.ring_rows != 0u && row < p.position) {
                s += ring[ulong(row % p.ring_rows) * p.width + i];
            } else {
                const uint src_row = p.ring_rows != 0u ? (row - p.position) : row;
                s += raw[ulong(src_row) * p.raw_stride + i];
            }
        }
        s = s / float(p.ratio);
        x[i] = s;
        sum = fma(s, s, sum);
    }
    const float scale = rsqrt(simd_sum(sum) / float(p.width) + p.eps);
    for (uint i = lane; i < p.width; i += 32u) x[i] = x[i] * scale * weight[i];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint half_dims = p.dims / 2u;
    device const float2 * cs = table + ulong(b) * p.ratio * half_dims;
    for (uint i = lane; i < p.width; i += 32u) {
        float v = x[i];
        if (i < half_dims) v = x[i] * cs[i].x - x[i + half_dims] * cs[i].y;
        else if (i < p.dims) v = x[i - half_dims] * cs[i - half_dims].y + x[i] * cs[i - half_dims].x;
        nu_sparse_store_val(v, y + i);
    }
}
#define NU_SPARSE_KEYS_ARGS device const float *, device const float *, device const float2 *
template [[host_name("nu_sparse_block_keys")]] kernel void nu_sparse_block_keys_t<float>(NU_SPARSE_KEYS_ARGS, device float *, device const float *, constant SparseKeysParams &, uint, uint);
template [[host_name("nu_sparse_block_keys_h")]] kernel void nu_sparse_block_keys_t<half>(NU_SPARSE_KEYS_ARGS, device half *, device const float *, constant SparseKeysParams &, uint, uint);
template [[host_name("nu_sparse_block_keys_fp8")]] kernel void nu_sparse_block_keys_t<uchar>(NU_SPARSE_KEYS_ARGS, device uchar *, device const float *, constant SparseKeysParams &, uint, uint);

inline float nu_sparse_load_key(device const float * p, uint i) { return p[i]; }
inline float nu_sparse_load_key(device const half * p, uint i) { return float(p[i]); }
inline float nu_sparse_load_key(device const uchar * p, uint i) { return nu_fp8_e4m3_decode(p[i]); }

// Block scores: out[row][b] = scale · Σ_h max(0, q[row][h] · k[b]) for
// `rows` query rows of `heads` heads (`[row][q_stride]`, head h at h ·
// width) against `blocks` keys (`[b][k_stride]`, stored as F32, F16, or
// OCP FP8 E4M3FN), as `cpu.sparse.scores` but in F32.
struct SparseScoresParams { uint heads, width, rows, blocks, q_stride, k_stride, out_stride; float scale; };
template <typename K>
kernel void nu_sparse_scores_t(device const float * queries [[buffer(0)]],
                               device const K * keys [[buffer(1)]],
                               device float * out [[buffer(2)]],
                               constant SparseScoresParams & p [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 smem[1024u];
    threadgroup float * qs = (threadgroup float *)smem; // [32][64]
    threadgroup float * kt = qs + 32u * 64u;            // [64][32]
    const uint block0 = group.x * 32u, m0 = group.y * 32u;
    const uint r = tid >> 2, seg = tid & 3u;
    const uint m = m0 + r, qrow = m / p.heads, qhead = m % p.heads;
    const bool q_ok = qrow < p.rows;
    const bool k_ok = block0 + r < p.blocks;
    device const float * qsrc = queries + ulong(q_ok ? qrow : 0u) * p.q_stride + ulong(qhead) * p.width;
    device const K * ksrc = keys + ulong(k_ok ? block0 + r : 0u) * p.k_stride;
    const uint sub_row = (sg & 1u) * 16u, sub_key = (sg >> 1) * 16u;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d0 = 0; d0 < p.width; d0 += 64u) {
        const uint dn = min(64u, p.width - d0); // a multiple of 8, uniform
        for (uint c = 0; c < 16u; ++c) {
            const uint d = seg * 16u + c;
            const bool d_ok = d < dn;
            qs[r * 64u + d] = q_ok && d_ok ? qsrc[d0 + d] : 0.0f;
            kt[d * 32u + r] = k_ok && d_ok ? nu_sparse_load_key(ksrc, d0 + d) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k8 = 0; k8 < dn; k8 += 8u) {
            simdgroup_float8x8 a[2], b[2];
            for (uint i = 0; i < 2u; ++i) simdgroup_load(a[i], qs + (sub_row + 8u * i) * 64u + k8, 64u);
            for (uint j = 0; j < 2u; ++j) simdgroup_load(b[j], kt + k8 * 32u + sub_key + 8u * j, 32u);
            for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float * result = (threadgroup float *)smem; // [32][32]
    for (uint i = 0; i < 2u; ++i) for (uint j = 0; j < 2u; ++j)
        simdgroup_store(acc[i][j], result + (sub_row + 8u * i) * 32u + sub_key + 8u * j, 32u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint qrows = 32u / p.heads;
    for (uint e = tid; e < qrows * 32u; e += 128u) {
        const uint rr = e / 32u, col = e % 32u;
        const uint row = m0 / p.heads + rr, b = block0 + col;
        if (row >= p.rows || b >= p.blocks) continue;
        float total = 0.0f;
        for (uint h = 0; h < p.heads; ++h) total += max(result[(rr * p.heads + h) * 32u + col], 0.0f);
        out[ulong(row) * p.out_stride + b] = total * p.scale;
    }
}
template [[host_name("nu_sparse_scores")]] kernel void nu_sparse_scores_t<float>(device const float *, device const float *, device float *, constant SparseScoresParams &, uint2, uint, uint);
template [[host_name("nu_sparse_scores_h")]] kernel void nu_sparse_scores_t<half>(device const float *, device const half *, device float *, constant SparseScoresParams &, uint2, uint, uint);
template [[host_name("nu_sparse_scores_fp8")]] kernel void nu_sparse_scores_t<uchar>(device const float *, device const uchar *, device float *, constant SparseScoresParams &, uint2, uint, uint);

// A score as an unsigned key in the same order: -0 as +0, NaN lowest.
inline uint nu_order_key(float x) {
    if (isnan(x)) return 0u;
    uint u = as_type<uint>(x);
    if (u == 0x80000000u) u = 0u;
    return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u);
}
// The exclusive prefix sum of `x` over the threadgroup's threads in order,
// and the total into `total`; `sums` holds one entry per SIMD group.
inline uint nu_group_scan(uint x, uint lane, uint sg, uint simdgroups, threadgroup uint * sums, thread uint & total) {
    const uint inclusive = simd_prefix_inclusive_sum(x);
    if (lane == 31u) sums[sg] = inclusive;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0u;
    total = 0u;
    for (uint j = 0; j < simdgroups; ++j) {
        const uint s = sums[j];
        if (j < sg) before += s;
        total += s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return before + inclusive - x;
}

// Selection, one threadgroup of 1,024 threads per query row: row r at
// cache position `position + r` has c = (position + r + 1) / ratio complete
// blocks; when c fits `budget` its list is 0 .. c − 1, else the `budget`
// best of `scores[r][0 .. c)` ascending, an equal score going to the lower
// block, as `cpu.sparse.select`. Four 8-bit histogram passes over the
// order keys find the budget's last key T and how many keys equal to it
// are taken; a compaction pass with contiguous blocks per thread takes the
// keys above T and the first of those equal to it, in block order. A NaN
// score ranks lowest (the CPU refuses it). At least 256 threads.
struct SparseSelectParams { uint position, ratio, budget, score_stride, list_stride; };
kernel void nu_sparse_select(device const float * scores [[buffer(0)]],
                             device uint * lists [[buffer(1)]],
                             constant SparseSelectParams & p [[buffer(7)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup uint found[2];
    threadgroup uint sums[32];
    const uint n = (p.position + row + 1u) / p.ratio;
    device uint * out = lists + ulong(row) * p.list_stride;
    if (n <= p.budget) {
        for (uint i = tid; i < n; i += threads) out[i] = i;
        return;
    }
    device const float * s = scores + ulong(row) * p.score_stride;
    uint prefix = 0u, mask = 0u, need = p.budget;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256u) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += threads) {
            const uint k = nu_order_key(s[i]);
            if ((k & mask) == prefix) atomic_fetch_add_explicit(&hist[(k >> uint(shift)) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            // Lane l holds bins 255 − 8l down to 248 − 8l: the counts above
            // a bin are the lanes before it and the bins before it in lane.
            uint c[8], local = 0u;
            for (uint j = 0; j < 8u; ++j) { c[j] = atomic_load_explicit(&hist[255u - 8u * lane - j], memory_order_relaxed); local += c[j]; }
            uint above = simd_prefix_exclusive_sum(local);
            if (above < need && need <= above + local) {
                for (uint j = 0; j < 8u; ++j) {
                    if (above + c[j] >= need) { found[0] = 255u - 8u * lane - j; found[1] = need - above; break; }
                    above += c[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= found[0] << uint(shift);
        mask |= 255u << uint(shift);
        need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // `prefix` is now the key T itself; `need` keys equal to it are taken.
    constexpr uint E = 16u;
    uint carry_equal = 0u, carry_out = 0u;
    for (uint base = 0; base < n; base += threads * E) {
        // Blocks in (SIMD group, lane) order, the order the scans sum in.
        const uint first = base + (sg * 32u + lane) * E;
        uint keys[E], equal = 0u, above = 0u;
        for (uint e = 0; e < E; ++e) {
            keys[e] = first + e < n ? nu_order_key(s[first + e]) : 0u;
            if (first + e < n) { equal += keys[e] == prefix; above += keys[e] > prefix; }
        }
        uint equal_total, out_total;
        const uint equal_before = carry_equal + nu_group_scan(equal, lane, sg, simdgroups, sums, equal_total);
        const uint taken_equal = need > equal_before ? min(equal, need - equal_before) : 0u;
        uint at = carry_out + nu_group_scan(above + taken_equal, lane, sg, simdgroups, sums, out_total);
        uint seen_equal = 0u;
        for (uint e = 0; e < E; ++e) {
            if (first + e >= n) break;
            if (keys[e] > prefix) out[at++] = first + e;
            else if (keys[e] == prefix) {
                if (seen_equal < taken_equal) out[at++] = first + e;
                ++seen_equal;
            }
        }
        carry_equal += equal_total;
        carry_out += out_total;
    }
}

// Each row's visible blocks as bits, `[row][words]`: every block up to the
// row's own when its complete blocks fit `budget`; else its listed blocks
// and the partial block holding its key, if any. One threadgroup per row.
struct SparseMaskParams { uint position, ratio, budget, list_stride, words; };
kernel void nu_sparse_mask(device const uint * lists [[buffer(0)]],
                           device atomic_uint * mask [[buffer(1)]],
                           constant SparseMaskParams & p [[buffer(7)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint threads [[threads_per_threadgroup]]) {
    const uint n = p.position + row + 1u;
    const uint complete = n / p.ratio;
    device atomic_uint * m = mask + ulong(row) * p.words;
    if (complete <= p.budget) {
        const uint visible = (n + p.ratio - 1u) / p.ratio; // blocks holding a key the row sees
        for (uint w = tid; w < p.words; w += threads) {
            const uint lo = w * 32u;
            const uint bits = visible >= lo + 32u ? 0xffffffffu : (visible > lo ? (1u << (visible - lo)) - 1u : 0u);
            atomic_store_explicit(&m[w], bits, memory_order_relaxed);
        }
        return;
    }
    for (uint w = tid; w < p.words; w += threads) atomic_store_explicit(&m[w], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    device const uint * list = lists + ulong(row) * p.list_stride;
    for (uint i = tid; i < p.budget; i += threads) atomic_fetch_or_explicit(&m[list[i] / 32u], 1u << (list[i] % 32u), memory_order_relaxed);
    if (tid == 0u && n % p.ratio != 0u) atomic_fetch_or_explicit(&m[complete / 32u], 1u << (complete % 32u), memory_order_relaxed);
}
