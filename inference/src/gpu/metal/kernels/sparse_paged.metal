// Isolated MFlashKV paged sparse attention kernels for Qwen4:
// - `nu_sparse_blend_query`: blends L-3 early query with token t-1 actual L query
// - `nu_sparse_scores_cached_{f32,h,fp8}`: cache-aware block scoring with additive
//   bonus for resident blocks (L-3 prefetch) or strict resident-only masking (L reselect)
// - `nu_paged_tail_promote_{f32,h,fp8}` & `nu_paged_kv_write_{f32,h,fp8}`: packs
//   new K/V rows into `[K_block | V_block]` pool pages and trailing partial page
// - `nu_attention_paged_{f32,h,fp8}`: flash-decoding split pass reading selected
//   blocks via `slot_table[block_id]` inside the bounded GPU LRU pool (reuses
//   `nu_attention_merge` for the split reduction).
//
// Zero edits to existing `sparse.metal` or `attention.metal`.

inline float nu_paged_decode_kv(device const float * p, ulong i) { return p[i]; }
inline float nu_paged_decode_kv(device const half * p, ulong i) { return float(p[i]); }
inline float nu_paged_decode_kv(device const uchar * p, ulong i) { return nu_fp8_e4m3_decode(p[i]); }

inline void nu_paged_encode_kv(float v, device float * dst) { *dst = v; }
inline void nu_paged_encode_kv(float v, device half * dst) { *dst = half(v); }
inline void nu_paged_encode_kv(float v, device uchar * dst) { *dst = nu_fp8_e4m3_encode(v); }

// Blends two F32 query vectors: dst[i] = alpha * a[i] + (1 - alpha) * b[i].
struct SparseBlendParams { uint count; float alpha; };
kernel void nu_sparse_blend_query(device const float * a [[buffer(0)]],
                                  device const float * b [[buffer(1)]],
                                  device float * dst [[buffer(2)]],
                                  constant SparseBlendParams & p [[buffer(7)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (gid < p.count) {
        dst[gid] = fma(p.alpha, a[gid], (1.0f - p.alpha) * b[gid]);
    }
}

// Cache-aware block scoring: identical dot-product / ReLU sum to
// `nu_sparse_scores_t`, with per-block residency lookup in `slot_table`:
// - `resident_only == 0`: adds `bonus` when `slot_table[b] != 0xffffffffu` (L-3 prefetch).
// - `resident_only != 0`: writes `-INFINITY` when `slot_table[b] == 0xffffffffu` (L reselect).
struct SparseScoresCachedParams {
    uint heads, width, rows, blocks, q_stride, k_stride, out_stride;
    float scale;
    float bonus;
    uint resident_only;
};
template <typename K>
kernel void nu_sparse_scores_cached_t(device const float * queries [[buffer(0)]],
                                      device const K * keys [[buffer(1)]],
                                      device float * out [[buffer(2)]],
                                      device const uint * slot_table [[buffer(3)]],
                                      constant SparseScoresCachedParams & p [[buffer(7)]],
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
        const uint dn = min(64u, p.width - d0);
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
        const bool resident = (slot_table[b] != 0xffffffffu);
        if (p.resident_only != 0u && !resident) {
            out[ulong(row) * p.out_stride + b] = -INFINITY;
            continue;
        }
        float total = 0.0f;
        for (uint h = 0; h < p.heads; ++h) total += max(result[(rr * p.heads + h) * 32u + col], 0.0f);
        float score = total * p.scale;
        if (p.resident_only == 0u && resident) score += p.bonus;
        out[ulong(row) * p.out_stride + b] = score;
    }
}
template [[host_name("nu_sparse_scores_cached")]] kernel void nu_sparse_scores_cached_t<float>(device const float *, device const float *, device float *, device const uint *, constant SparseScoresCachedParams &, uint2, uint, uint);
template [[host_name("nu_sparse_scores_cached_h")]] kernel void nu_sparse_scores_cached_t<half>(device const float *, device const half *, device float *, device const uint *, constant SparseScoresCachedParams &, uint2, uint, uint);
template [[host_name("nu_sparse_scores_cached_fp8")]] kernel void nu_sparse_scores_cached_t<uchar>(device const float *, device const uchar *, device float *, device const uint *, constant SparseScoresCachedParams &, uint2, uint, uint);

// Copies the `tail_rows` already-packed K and V rows from `tail_page` into
// `pool_pages[slot_table[block_id]]` before a step/chunk completes that block.
struct PagedTailPromoteParams { uint tail_rows, kv_width, ratio, block_id, page_elems; };
template <typename KV>
kernel void nu_paged_tail_promote_t(device const KV * tail_page [[buffer(0)]],
                                    device KV * pool_pages [[buffer(1)]],
                                    device const uint * slot_table [[buffer(2)]],
                                    constant PagedTailPromoteParams & p [[buffer(7)]],
                                    uint gid [[thread_position_in_grid]]) {
    const uint n = p.tail_rows * p.kv_width;
    if (gid >= n) return;
    const uint slot = slot_table[p.block_id];
    if (slot == 0xffffffffu) return;
    const ulong slot_base = ulong(slot) * p.page_elems;
    const ulong v_off = ulong(p.ratio) * p.kv_width;
    pool_pages[slot_base + gid] = tail_page[gid];
    pool_pages[slot_base + v_off + gid] = tail_page[v_off + gid];
}
template [[host_name("nu_paged_tail_promote")]] kernel void nu_paged_tail_promote_t<float>(device const float *, device float *, device const uint *, constant PagedTailPromoteParams &, uint);
template [[host_name("nu_paged_tail_promote_h")]] kernel void nu_paged_tail_promote_t<half>(device const half *, device half *, device const uint *, constant PagedTailPromoteParams &, uint);
template [[host_name("nu_paged_tail_promote_fp8")]] kernel void nu_paged_tail_promote_t<uchar>(device const uchar *, device uchar *, device const uint *, constant PagedTailPromoteParams &, uint);

// Packs `count` F32 K/V rows (`position .. position + count`) into the paged
// pool (`slot_table[b]` for blocks `< complete_after`) or `tail_page` (for
// the trailing incomplete block `b == complete_after`). One threadgroup per row.
struct PagedKvWriteParams { uint position, count, kv_width, ratio, complete_after, page_elems; };
template <typename KV>
kernel void nu_paged_kv_write_t(device const float * k_src [[buffer(0)]],
                                device const float * v_src [[buffer(1)]],
                                device KV * pool_pages [[buffer(2)]],
                                device KV * tail_page [[buffer(3)]],
                                device const uint * slot_table [[buffer(4)]],
                                constant PagedKvWriteParams & p [[buffer(7)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint threads [[threads_per_threadgroup]]) {
    if (row >= p.count) return;
    const uint pos = p.position + row;
    const uint b = pos / p.ratio;
    const uint in_blk = pos % p.ratio;
    const ulong src_off = ulong(row) * p.kv_width;
    const ulong k_in_page = ulong(in_blk) * p.kv_width;
    const ulong v_in_page = ulong(p.ratio + in_blk) * p.kv_width;
    device KV * dst;
    if (b < p.complete_after) {
        const uint slot = slot_table[b];
        if (slot == 0xffffffffu) return;
        dst = pool_pages + ulong(slot) * p.page_elems;
    } else {
        dst = tail_page;
    }
    for (uint i = tid; i < p.kv_width; i += threads) {
        nu_paged_encode_kv(k_src[src_off + i], dst + k_in_page + i);
        nu_paged_encode_kv(v_src[src_off + i], dst + v_in_page + i);
    }
}
template [[host_name("nu_paged_kv_write")]] kernel void nu_paged_kv_write_t<float>(device const float *, device const float *, device float *, device float *, device const uint *, constant PagedKvWriteParams &, uint, uint, uint);
template [[host_name("nu_paged_kv_write_h")]] kernel void nu_paged_kv_write_t<half>(device const float *, device const float *, device half *, device half *, device const uint *, constant PagedKvWriteParams &, uint, uint, uint);
template [[host_name("nu_paged_kv_write_fp8")]] kernel void nu_paged_kv_write_t<uchar>(device const float *, device const float *, device uchar *, device uchar *, device const uint *, constant PagedKvWriteParams &, uint, uint, uint);

// Flash-decoding split pass over a paged LRU pool (`pool_pages` indexed by
// `slot_table[block_id]`, plus `tail_page` for the trailing incomplete block).
// Writes the exact same partial layout `(m, l, acc[head_size])` per
// `(row, query_head, split)` as `nu_attention_decode_t`, so `nu_attention_merge`
// combines splits unchanged. Supports up to `GROUP = 8` query heads per KV head
// and `CH = 8` channels per lane (head_size <= 256: covers both Qwen4 16/2x256
// and tiny_models 4/1x64).
struct AttentionPagedParams {
    uint query_heads, kv_heads, head_size, visible, splits;
    float scale;
    uint rows, q_stride, position, block_size, budget, complete_total, page_elems;
};
template <typename KV, uint GROUP, uint CH>
kernel void nu_attention_paged_t(device const KV * pool_pages [[buffer(0)]],
                                 device const KV * tail_page [[buffer(1)]],
                                 device const float * queries [[buffer(2)]],
                                 device float * partials [[buffer(3)]],
                                 device const uint * lists [[buffer(4)]],
                                 device const uint * slot_table [[buffer(5)]],
                                 constant AttentionPagedParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stage_acc[GROUP * CH * 32];
    threadgroup float stage_m[GROUP];
    threadgroup float stage_l[GROUP];
    const uint g = p.query_heads / p.kv_heads;
    const uint head_groups = (g + GROUP - 1u) / GROUP;
    const uint kv = group % p.kv_heads, rest = group / p.kv_heads;
    const uint hg = rest % head_groups, split = (rest / head_groups) % p.splits, row = rest / head_groups / p.splits;
    const uint h0 = hg * GROUP, hn = min(GROUP, g - h0);
    const uint per = (p.visible + p.splits - 1u) / p.splits;
    const uint n = p.position + row + 1u;
    const uint complete = n / p.block_size;
    const uint chosen_blocks = min(complete, p.budget);
    const uint chosen_rows = chosen_blocks * p.block_size;
    const uint seen = chosen_rows + (n - complete * p.block_size);
    const uint start = split * per, end = min(seen, start + per);
    device const uint * list = lists + ulong(row) * p.budget;
    queries += ulong(row) * p.q_stride;

    float q[GROUP][CH];
    for (uint h = 0; h < GROUP; ++h) for (uint i = 0; i < CH; ++i) {
        const uint c = lane + i * 32u;
        q[h][i] = (h < hn && c < p.head_size) ? queries[(kv * g + h0 + h) * p.head_size + c] * p.scale : 0.0f;
    }
    float m[GROUP], l[GROUP], acc[GROUP][CH];
    for (uint h = 0; h < GROUP; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
        for (uint i = 0; i < CH; ++i) acc[h][i] = 0.0f;
    }
    const ulong kv_row = ulong(p.kv_heads) * p.head_size;
    const ulong v_block_off = ulong(p.block_size) * kv_row;
    const ulong head_off = ulong(kv) * p.head_size;

    for (uint t = start + sg; t < end; t += 4u) {
        device const KV * page;
        uint in_blk;
        if (t < chosen_rows) {
            const uint logical_b = (complete <= p.budget) ? (t / p.block_size) : list[t / p.block_size];
            in_blk = t % p.block_size;
            const uint slot = slot_table[logical_b];
            if (slot == 0xffffffffu) continue;
            page = pool_pages + ulong(slot) * p.page_elems;
        } else {
            in_blk = t - chosen_rows;
            if (complete < p.complete_total) {
                const uint slot = slot_table[complete];
                if (slot == 0xffffffffu) continue;
                page = pool_pages + ulong(slot) * p.page_elems;
            } else {
                page = tail_page;
            }
        }
        const ulong k_off = ulong(in_blk) * kv_row + head_off;
        const ulong v_off = v_block_off + k_off;
        float kr[CH], vr[CH];
        for (uint i = 0; i < CH; ++i) {
            const uint c = lane + i * 32u;
            kr[i] = c < p.head_size ? nu_paged_decode_kv(page, k_off + c) : 0.0f;
            vr[i] = c < p.head_size ? nu_paged_decode_kv(page, v_off + c) : 0.0f;
        }
        for (uint h = 0; h < GROUP; ++h) {
            if (h < hn) {
                float partial = 0.0f;
                for (uint i = 0; i < CH; ++i) partial += q[h][i] * kr[i];
                const float sc = simd_sum(partial);
                const float m_new = max(m[h], sc);
                const float alpha = exp(m[h] - m_new), pr = exp(sc - m_new);
                l[h] = l[h] * alpha + pr;
                m[h] = m_new;
                for (uint i = 0; i < CH; ++i) acc[h][i] = acc[h][i] * alpha + pr * vr[i];
            }
        }
    }
    for (uint r = 1u; r < 4u; ++r) {
        if (sg == r) {
            for (uint h = 0; h < GROUP; ++h) {
                if (lane == 0u) { stage_m[h] = m[h]; stage_l[h] = l[h]; }
                for (uint i = 0; i < CH; ++i) stage_acc[(h * CH + i) * 32u + lane] = acc[h][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            for (uint h = 0; h < GROUP; ++h) {
                const float mr = stage_m[h];
                if (mr != -INFINITY) {
                    const float m_new = max(m[h], mr);
                    const float a0 = exp(m[h] - m_new), ar = exp(mr - m_new);
                    l[h] = l[h] * a0 + stage_l[h] * ar;
                    m[h] = m_new;
                    for (uint i = 0; i < CH; ++i) acc[h][i] = acc[h][i] * a0 + stage_acc[(h * CH + i) * 32u + lane] * ar;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg != 0u) return;
    const uint stride = 2u + p.head_size;
    for (uint h = 0; h < GROUP; ++h) {
        if (h >= hn) break;
        device float * out = partials + ((ulong(row) * p.query_heads + kv * g + h0 + h) * p.splits + split) * stride;
        if (lane == 0u) { out[0] = m[h]; out[1] = l[h]; }
        for (uint i = 0; i < CH; ++i) {
            const uint c = lane + i * 32u;
            if (c < p.head_size) out[2u + c] = acc[h][i];
        }
    }
}
template [[host_name("nu_attention_paged")]] kernel void nu_attention_paged_t<float, 8u, 8u>(device const float *, device const float *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint);
template [[host_name("nu_attention_paged_h")]] kernel void nu_attention_paged_t<half, 8u, 8u>(device const half *, device const half *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint);
template [[host_name("nu_attention_paged_fp8")]] kernel void nu_attention_paged_t<uchar, 8u, 8u>(device const uchar *, device const uchar *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint);

// Vectorized 8-channel contiguous loads for `head_size == 256` (`lane * 8 .. +8`).
inline void nu_paged_load8(device const float * row, uint lane, thread float * out) {
    device const packed_float4 * r = (device const packed_float4 *)(row + 8u * lane);
    const float4 a = float4(r[0]), b = float4(r[1]);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
inline void nu_paged_load8(device const half * row, uint lane, thread float * out) {
    device const packed_half4 * r = (device const packed_half4 *)(row + 8u * lane);
    const float4 a = float4(half4(r[0])), b = float4(half4(r[1]));
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}
inline void nu_paged_load8(device const uchar * row, uint lane, thread float * out) {
    device const packed_uchar4 * r = (device const packed_uchar4 *)(row + 8u * lane);
    const uchar4 a = uchar4(r[0]), b = uchar4(r[1]);
    out[0] = nu_fp8_e4m3_decode(a.x); out[1] = nu_fp8_e4m3_decode(a.y);
    out[2] = nu_fp8_e4m3_decode(a.z); out[3] = nu_fp8_e4m3_decode(a.w);
    out[4] = nu_fp8_e4m3_decode(b.x); out[5] = nu_fp8_e4m3_decode(b.y);
    out[6] = nu_fp8_e4m3_decode(b.z); out[7] = nu_fp8_e4m3_decode(b.w);
}

// High-occupancy head-split paged attention for `head_size == 256` (Qwen4):
// each SIMD group holds GROUP=2 query heads (cut register footprint ~3x vs
// GROUP=8), and HG head groups share each K/V row from L1 while RL=2 row lanes
// reduce via threadgroup memory.
template <typename KV, uint GROUP>
kernel void nu_attention_paged_256_t(device const KV * pool_pages [[buffer(0)]],
                                     device const KV * tail_page [[buffer(1)]],
                                     device const float * queries [[buffer(2)]],
                                     device float * partials [[buffer(3)]],
                                     device const uint * lists [[buffer(4)]],
                                     device const uint * slot_table [[buffer(5)]],
                                     constant AttentionPagedParams & p [[buffer(7)]],
                                     uint group [[threadgroup_position_in_grid]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float stage_acc[8u * 256u];
    threadgroup float stage_m[8u];
    threadgroup float stage_l[8u];
    const uint g = p.query_heads / p.kv_heads;
    const uint hg_count = (g + GROUP - 1u) / GROUP;
    const uint rl_count = sgs / hg_count;
    const uint hg = sg % hg_count;
    const uint rl = sg / hg_count;
    const uint kv = group % p.kv_heads, rest = group / p.kv_heads;
    const uint split = rest % p.splits, row = rest / p.splits;
    const uint h0 = hg * GROUP, hn = min(GROUP, g - h0);
    const uint per = (p.visible + p.splits - 1u) / p.splits;
    const uint n = p.position + row + 1u;
    const uint complete = n / p.block_size;
    const uint chosen_blocks = min(complete, p.budget);
    const uint chosen_rows = chosen_blocks * p.block_size;
    const uint seen = chosen_rows + (n - complete * p.block_size);
    const uint start = split * per, end = min(seen, start + per);
    device const uint * list = lists + ulong(row) * p.budget;
    queries += ulong(row) * p.q_stride;

    float q[GROUP][8];
    for (uint h = 0; h < GROUP; ++h) {
        if (h < hn) {
            device const float * qp = queries + ulong(kv * g + h0 + h) * 256u + lane * 8u;
            for (uint i = 0; i < 8u; ++i) q[h][i] = qp[i] * p.scale;
        } else {
            for (uint i = 0; i < 8u; ++i) q[h][i] = 0.0f;
        }
    }
    float m[GROUP], l[GROUP], acc[GROUP][8];
    for (uint h = 0; h < GROUP; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
        for (uint i = 0; i < 8u; ++i) acc[h][i] = 0.0f;
    }
    const ulong kv_row = ulong(p.kv_heads) * 256u;
    const ulong v_block_off = ulong(p.block_size) * kv_row;
    const ulong head_off = ulong(kv) * 256u;

    for (uint t = start + rl; t < end; t += rl_count) {
        device const KV * page;
        uint in_blk;
        if (t < chosen_rows) {
            const uint logical_b = (complete <= p.budget) ? (t / p.block_size) : list[t / p.block_size];
            in_blk = t % p.block_size;
            const uint slot = slot_table[logical_b];
            if (slot == 0xffffffffu) continue;
            page = pool_pages + ulong(slot) * p.page_elems;
        } else {
            in_blk = t - chosen_rows;
            if (complete < p.complete_total) {
                const uint slot = slot_table[complete];
                if (slot == 0xffffffffu) continue;
                page = pool_pages + ulong(slot) * p.page_elems;
            } else {
                page = tail_page;
            }
        }
        const ulong k_off = ulong(in_blk) * kv_row + head_off;
        float kr[8], vr[8];
        nu_paged_load8(page + k_off, lane, kr);
        nu_paged_load8(page + v_block_off + k_off, lane, vr);
        for (uint h = 0; h < GROUP; ++h) {
            float partial = 0.0f;
            for (uint i = 0; i < 8u; ++i) partial = fma(q[h][i], kr[i], partial);
            const float sc = simd_sum(partial);
            const float m_new = max(m[h], sc);
            const float alpha = exp(m[h] - m_new), pr = exp(sc - m_new);
            l[h] = fma(l[h], alpha, pr);
            m[h] = m_new;
            for (uint i = 0; i < 8u; ++i) acc[h][i] = fma(acc[h][i], alpha, pr * vr[i]);
        }
    }
    for (uint r = 1u; r < rl_count; ++r) {
        if (rl == r) {
            for (uint h = 0; h < GROUP; ++h) {
                if (h >= hn) break;
                const uint sh = h0 + h;
                if (lane == 0u) { stage_m[sh] = m[h]; stage_l[sh] = l[h]; }
                for (uint i = 0; i < 8u; ++i) stage_acc[sh * 256u + lane * 8u + i] = acc[h][i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rl == 0u) {
            for (uint h = 0; h < GROUP; ++h) {
                if (h >= hn) break;
                const uint sh = h0 + h;
                const float mr = stage_m[sh];
                if (mr != -INFINITY) {
                    const float m_new = max(m[h], mr);
                    const float a0 = exp(m[h] - m_new), ar = exp(mr - m_new);
                    l[h] = l[h] * a0 + stage_l[sh] * ar;
                    m[h] = m_new;
                    for (uint i = 0; i < 8u; ++i) acc[h][i] = acc[h][i] * a0 + stage_acc[sh * 256u + lane * 8u + i] * ar;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (rl != 0u) return;
    const uint stride = 2u + 256u;
    for (uint h = 0; h < GROUP; ++h) {
        if (h >= hn) break;
        device float * out = partials + ((ulong(row) * p.query_heads + kv * g + h0 + h) * p.splits + split) * stride;
        if (lane == 0u) { out[0] = m[h]; out[1] = l[h]; }
        for (uint i = 0; i < 8u; ++i) out[2u + lane * 8u + i] = acc[h][i];
    }
}
template [[host_name("nu_attention_paged_256")]] kernel void nu_attention_paged_256_t<float, 2u>(device const float *, device const float *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint, uint);
template [[host_name("nu_attention_paged_256_h")]] kernel void nu_attention_paged_256_t<half, 2u>(device const half *, device const half *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint, uint);
template [[host_name("nu_attention_paged_256_fp8")]] kernel void nu_attention_paged_256_t<uchar, 2u>(device const uchar *, device const uchar *, device const float *, device float *, device const uint *, device const uint *, constant AttentionPagedParams &, uint, uint, uint, uint);
