// History penalties in place, one thread per logit: repetition first (divide
// positive logits, multiply negative ones), then presence, for every token in
// the history bit set. Bit `id` lives in word `id / 32`, bit `id % 32`; the
// host uploads the words when the history changed. Matches the CPU sampler's
// `penalize` operation for operation.
struct PenalizeParams { uint count; uint history_words; float repetition; float presence; };
kernel void nu_penalize(device float * logits [[buffer(0)]],
                        device const uint * history [[buffer(1)]],
                        constant PenalizeParams & p [[buffer(7)]],
                        uint tid [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    if (!(history[tid >> 5] & (1u << (tid & 31u)))) return;
    float x = logits[tid];
    float scaled = x > 0.0f ? x / p.repetition : x * p.repetition;
    logits[tid] = scaled - p.presence;
}

// Greedy selection: one threadgroup reduces a strided slice to (value, index);
// a second pass with one group merges partials. Ties select the lowest index.
// A partition that read a NaN or an infinity stores NaN as its value, and the
// final pass then writes index 0xffffffff, which no vocabulary reaches.
struct ArgmaxParams { uint count; uint partials; };
kernel void nu_argmax_partial(device const float * logits [[buffer(0)]],
                              device float * best_value [[buffer(1)]],
                              device uint * best_index [[buffer(2)]],
                              constant ArgmaxParams & p [[buffer(7)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float values[8];
    threadgroup uint indices[8];
    threadgroup bool nonfinite[8];
    float v = -INFINITY; uint idx = 0xffffffffu;
    bool bad = false;
    for (uint i = group * 256 + tid; i < p.count; i += p.partials * 256) {
        float x = logits[i];
        bad = bad || !isfinite(x);
        if (x > v || (x == v && i < idx)) { v = x; idx = i; }
    }
    bad = simd_any(bad);
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(v, offset); uint oi = simd_shuffle_down(idx, offset);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { values[sg] = v; indices[sg] = idx; nonfinite[sg] = bad; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 1; i < 8; ++i) {
            bad = bad || nonfinite[i];
            if (values[i] > v || (values[i] == v && indices[i] < idx)) { v = values[i]; idx = indices[i]; }
        }
        best_value[group] = bad ? NAN : v; best_index[group] = idx;
    }
}
// Order-preserving IEEE-754 float -> uint32 key (caller excludes NaN first):
// -0.0f canonicalizes to +0.0f so both share one key and tie-break by id asc.
inline uint nu_float_key(float x) {
    uint u = as_type<uint>(x == 0.0f ? 0.0f : x);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Fast batched partial top-k for sampled decoding: the k best logits per row
// by (value desc, index asc) — the CPU sampler's sort order — and
// Σ exp((l − max) / T) as `partials` F32 partial sums with non-finite flags.
//
// For k == 1 (draft top-probability): `nu_topk1_partial` -> `nu_topk1_final`
// -> `nu_expsum_partial` (one max reduction, no histogram).
//
// For k > 1 (2..256): 10-bit radix histogram threshold select in 4 passes,
// grid-Y = rows:
//   1. `nu_topk_partial` (32 groups x rows): per-group 1024-bin histogram on
//      top 10 bits of `nu_float_key(x)` plus per-group non-NaN max.
//   2. `nu_topk_threshold` (1 group x rows): reduces the 32 histograms and
//      maxima, finds `threshold_bin` containing rank k, resets `cand_cursor`.
//   3. `nu_topk_collect_expsum` (64 groups x rows): fused exp-sum + non-finite
//      flags and (when strict_above + bin_count <= 2048) SIMD-compacted
//      collection of all survivors with bin >= threshold_bin.
//   4. `nu_topk_final` (1 group x rows): bitonic sort of the <= 2048 survivors
//      by (value desc, index asc); if > 2048 elements fell in the threshold
//      bin (e.g. massive ties or flat logits), narrows the remaining 22 bits
//      in 3 in-TG radix passes and collects strict + earliest-index ties.
struct TopKParams { uint count; uint partials; uint k; float temperature; uint row_stride; };
#define NU_TOPK_HIST_GROUPS 32u
#define NU_TOPK_BINS 1024u
#define NU_TOPK_MAX_CANDS 2048u
#define NU_TOPK_PV_STRIDE (NU_TOPK_MAX_CANDS + NU_TOPK_HIST_GROUPS) // 2080
#define NU_TOPK_HIST_WORDS (NU_TOPK_HIST_GROUPS * NU_TOPK_BINS)     // 32768
#define NU_TOPK_STATE_OFF (NU_TOPK_HIST_WORDS + NU_TOPK_MAX_CANDS)  // 34816
#define NU_TOPK_PI_STRIDE (NU_TOPK_STATE_OFF + 8u)                  // 34824
inline bool nu_topk_better(float v, uint i, float best_v, uint best_i) { return v > best_v || (v == best_v && i < best_i); }

kernel void nu_topk1_partial(device const float * logits [[buffer(0)]],
                             device float * partial_values [[buffer(1)]],
                             device uint * partial_indices [[buffer(2)]],
                             constant TopKParams & p [[buffer(7)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float best_v[8];
    threadgroup uint best_i[8];
    const uint group = gid.x, row = gid.y;
    device const float * row_logits = logits + ulong(row) * p.row_stride;
    float v = -INFINITY; uint idx = 0xffffffffu;
    for (uint i = group * 256u + tid; i < p.count; i += p.partials * 256u) {
        float x = row_logits[i];
        if (nu_topk_better(x, i, v, idx)) { v = x; idx = i; }
    }
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(v, offset); uint oi = simd_shuffle_down(idx, offset);
        if (nu_topk_better(ov, oi, v, idx)) { v = ov; idx = oi; }
    }
    if (lane == 0) { best_v[sg] = v; best_i[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 1; i < 8; ++i) if (nu_topk_better(best_v[i], best_i[i], v, idx)) { v = best_v[i]; idx = best_i[i]; }
        partial_values[ulong(row) * p.partials + group] = v;
        partial_indices[ulong(row) * p.partials + group] = idx;
    }
}

kernel void nu_topk1_final(device const float * partial_values [[buffer(0)]],
                           device const uint * partial_indices [[buffer(1)]],
                           device float * out_values [[buffer(2)]],
                           device uint * out_indices [[buffer(3)]],
                           constant TopKParams & p [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    const uint row = gid.y;
    device const float * pv = partial_values + ulong(row) * p.partials;
    device const uint * pi = partial_indices + ulong(row) * p.partials;
    float v = -INFINITY; uint idx = 0xffffffffu;
    for (uint i = 0; i < p.partials; ++i) {
        if (nu_topk_better(pv[i], pi[i], v, idx)) { v = pv[i]; idx = pi[i]; }
    }
    out_values[row] = v;
    out_indices[row] = idx;
}

kernel void nu_topk_partial(device const float * logits [[buffer(0)]],
                            device float * partial_values [[buffer(1)]],
                            device uint * partial_indices [[buffer(2)]],
                            constant TopKParams & p [[buffer(7)]],
                            uint2 gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint local_hist[NU_TOPK_BINS];
    threadgroup float sg_max[8];
    const uint group = gid.x, row = gid.y;
    for (uint b = tid; b < NU_TOPK_BINS; b += 256u) atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float * row_logits = logits + ulong(row) * p.row_stride;
    float vmax = -INFINITY;
    for (uint i = group * 256u + tid; i < p.count; i += NU_TOPK_HIST_GROUPS * 256u) {
        float x = row_logits[i];
        if (!isnan(x)) {
            vmax = max(vmax, x);
            atomic_fetch_add_explicit(&local_hist[nu_float_key(x) >> 22], 1u, memory_order_relaxed);
        }
    }
    vmax = simd_max(vmax);
    if (lane == 0) sg_max[sg] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uint * dst_hist = partial_indices + ulong(row) * NU_TOPK_PI_STRIDE + ulong(group) * NU_TOPK_BINS;
    for (uint b = tid; b < NU_TOPK_BINS; b += 256u) dst_hist[b] = atomic_load_explicit(&local_hist[b], memory_order_relaxed);
    if (tid == 0) {
        float m = sg_max[0];
        for (uint s = 1; s < 8; ++s) m = max(m, sg_max[s]);
        partial_values[ulong(row) * NU_TOPK_PV_STRIDE + NU_TOPK_MAX_CANDS + group] = m;
    }
}

kernel void nu_topk_threshold(device const float * partial_values [[buffer(0)]],
                              device uint * partial_indices [[buffer(1)]],
                              constant TopKParams & p [[buffer(7)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint bin_sum[NU_TOPK_BINS];
    threadgroup uint sg_totals[8];
    threadgroup uint found_bin;
    threadgroup uint found_strict;
    threadgroup uint found_total;
    const uint row = gid.y;
    device const float * pv = partial_values + ulong(row) * NU_TOPK_PV_STRIDE;
    device uint * pi = partial_indices + ulong(row) * NU_TOPK_PI_STRIDE;
    if (tid == 0) { found_bin = 0u; found_strict = 0u; found_total = 0u; }
    for (uint j = 0; j < 4u; ++j) {
        uint b = j * 256u + tid;
        uint s = 0u;
        for (uint g = 0; g < NU_TOPK_HIST_GROUPS; ++g) s += pi[g * NU_TOPK_BINS + b];
        bin_sum[NU_TOPK_BINS - 1u - b] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint c0 = bin_sum[tid * 4u + 0u], c1 = bin_sum[tid * 4u + 1u], c2 = bin_sum[tid * 4u + 2u], c3 = bin_sum[tid * 4u + 3u];
    uint tsum = c0 + c1 + c2 + c3;
    uint sg_excl = simd_prefix_exclusive_sum(tsum);
    if (lane == 31u) sg_totals[sg] = sg_excl + tsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint group_offset = 0u;
    for (uint s = 0; s < sg; ++s) group_offset += sg_totals[s];
    uint excl = group_offset + sg_excl;
    uint cs[4] = { c0, c1, c2, c3 };
    for (uint j = 0; j < 4u; ++j) {
        if (excl < p.k && excl + cs[j] >= p.k) {
            found_bin = NU_TOPK_BINS - 1u - (tid * 4u + j);
            found_strict = excl;
            found_total = excl + cs[j];
        }
        excl += cs[j];
    }
    float gm = -INFINITY;
    if (sg == 0u) gm = simd_max(pv[NU_TOPK_MAX_CANDS + lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint all_non_nan = 0u;
        for (uint s = 0; s < 8u; ++s) all_non_nan += sg_totals[s];
        if (all_non_nan < p.k) {
            found_bin = 0u;
            found_strict = 0u;
            found_total = all_non_nan;
        }
        device uint * st = pi + NU_TOPK_STATE_OFF;
        st[0] = as_type<uint>(gm);
        st[1] = found_bin;
        st[2] = found_strict;
        st[3] = found_total;
        st[4] = 0u; // cand_cursor
    }
}

kernel void nu_topk_collect_expsum(device const float * logits [[buffer(0)]],
                                   device float * partial_values [[buffer(1)]],
                                   device uint * partial_indices [[buffer(2)]],
                                   device float * sums [[buffer(3)]],
                                   device uint * flags [[buffer(4)]],
                                   constant TopKParams & p [[buffer(7)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    threadgroup uint bad[8];
    const uint group = gid.x, row = gid.y;
    device const float * row_logits = logits + ulong(row) * p.row_stride;
    device float * cand_v = partial_values + ulong(row) * NU_TOPK_PV_STRIDE;
    device uint * pi = partial_indices + ulong(row) * NU_TOPK_PI_STRIDE;
    device uint * cand_i = pi + NU_TOPK_HIST_WORDS;
    device uint * st = pi + NU_TOPK_STATE_OFF;
    const float maximum = as_type<float>(st[0]);
    const uint threshold_bin = st[1];
    const bool fast = st[3] <= NU_TOPK_MAX_CANDS;
    device atomic_uint * cursor = (device atomic_uint *)(st + 4);
    float sum = 0.0f; uint nonfinite = 0u;
    for (uint base = group * 256u; base < p.count; base += p.partials * 256u) {
        uint i = base + tid;
        bool keep = false;
        float x = 0.0f;
        if (i < p.count) {
            x = row_logits[i];
            if (!isfinite(x)) nonfinite = 1u;
            sum += exp((x - maximum) / p.temperature);
            if (fast && !isnan(x) && ((nu_float_key(x) >> 22) >= threshold_bin)) keep = true;
        }
        if (fast) {
            uint keep_u = keep ? 1u : 0u;
            uint count_sg = simd_sum(keep_u);
            if (count_sg != 0u) {
                uint off = simd_prefix_exclusive_sum(keep_u);
                uint dst_base = 0u;
                if (lane == 0u) dst_base = atomic_fetch_add_explicit(cursor, count_sg, memory_order_relaxed);
                dst_base = simd_broadcast_first(dst_base);
                if (keep) {
                    uint dst = dst_base + off;
                    if (dst < NU_TOPK_MAX_CANDS) { cand_v[dst] = x; cand_i[dst] = i; }
                }
            }
        }
    }
    sum = simd_sum(sum); nonfinite = simd_max(nonfinite);
    if (lane == 0u) { part[sg] = sum; bad[sg] = nonfinite; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f; uint flag = 0u;
        for (uint i = 0; i < 8u; ++i) { total += part[i]; flag |= bad[i]; }
        sums[ulong(row) * p.partials + group] = total;
        flags[ulong(row) * p.partials + group] = flag;
    }
}

kernel void nu_topk_final(device const float * logits [[buffer(0)]],
                          device const float * partial_values [[buffer(1)]],
                          device const uint * partial_indices [[buffer(2)]],
                          device float * out_values [[buffer(3)]],
                          device uint * out_indices [[buffer(4)]],
                          constant TopKParams & p [[buffer(7)]],
                          uint2 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tv[NU_TOPK_MAX_CANDS];
    threadgroup uint ti[NU_TOPK_MAX_CANDS];
    threadgroup atomic_uint fhist[256];
    threadgroup uint gt_sg[8];
    threadgroup uint eq_sg[8];
    threadgroup uint shared_prefix;
    threadgroup uint shared_strict;
    threadgroup uint gt_total;
    threadgroup uint eq_total;
    const uint row = gid.y;
    device const float * row_logits = logits + ulong(row) * p.row_stride;
    device const float * cand_v = partial_values + ulong(row) * NU_TOPK_PV_STRIDE;
    device const uint * pi = partial_indices + ulong(row) * NU_TOPK_PI_STRIDE;
    device const uint * cand_i = pi + NU_TOPK_HIST_WORDS;
    device const uint * st = pi + NU_TOPK_STATE_OFF;
    const uint threshold_bin = st[1];
    const uint total_cands = st[3];
    uint P = 256u;
    if (total_cands <= NU_TOPK_MAX_CANDS) {
        const uint n = min(st[4], NU_TOPK_MAX_CANDS);
        while (P < n) P <<= 1;
        for (uint i = tid; i < P; i += 256u) {
            if (i < n) { tv[i] = cand_v[i]; ti[i] = cand_i[i]; }
            else { tv[i] = -INFINITY; ti[i] = 0xffffffffu; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        // Rare tie/flat fallback: narrow remaining 22 bits (8 + 7 + 7) to the
        // exact 32-bit threshold key, then collect strict + earliest ties.
        if (tid == 0u) { shared_prefix = threshold_bin << 22; shared_strict = st[2]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint shifts[3] = { 14u, 7u, 0u };
        const uint bins_n[3] = { 256u, 128u, 128u };
        const uint pmasks[3] = { 0xffc00000u, 0xffffc000u, 0xffffff80u };
        for (uint pass = 0; pass < 3u; ++pass) {
            const uint shift = shifts[pass], nb = bins_n[pass], mask = nb - 1u, pmask = pmasks[pass];
            const uint prefix = shared_prefix;
            atomic_store_explicit(&fhist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = tid; i < p.count; i += 256u) {
                float x = row_logits[i];
                if (!isnan(x)) {
                    uint key = nu_float_key(x);
                    if ((key & pmask) == prefix) atomic_fetch_add_explicit(&fhist[(key >> shift) & mask], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint acc = shared_strict;
                for (int b = int(nb) - 1; b >= 0; --b) {
                    uint c = atomic_load_explicit(&fhist[uint(b)], memory_order_relaxed);
                    if (acc + c >= p.k) {
                        shared_prefix = prefix | (uint(b) << shift);
                        shared_strict = acc;
                        break;
                    }
                    acc += c;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint exact_key = shared_prefix;
        const uint strict = shared_strict;
        const uint need = p.k - strict;
        tv[tid] = -INFINITY; ti[tid] = 0xffffffffu;
        if (tid == 0u) { gt_total = 0u; eq_total = 0u; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint base = 0; base < p.count; base += 256u) {
            if (gt_total == strict && eq_total >= need) break;
            uint i = base + tid;
            bool is_gt = false, is_eq = false;
            float x = -INFINITY;
            if (i < p.count) {
                x = row_logits[i];
                if (!isnan(x)) {
                    uint key = nu_float_key(x);
                    is_gt = (key > exact_key);
                    is_eq = (key == exact_key);
                }
            }
            uint g_u = is_gt ? 1u : 0u, e_u = is_eq ? 1u : 0u;
            uint g_ex = simd_prefix_exclusive_sum(g_u), e_ex = simd_prefix_exclusive_sum(e_u);
            if (lane == 31u) { gt_sg[sg] = g_ex + g_u; eq_sg[sg] = e_ex + e_u; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint g_off = gt_total, e_off = eq_total;
            for (uint s = 0; s < sg; ++s) { g_off += gt_sg[s]; e_off += eq_sg[s]; }
            if (is_gt) {
                uint pos = g_off + g_ex;
                if (pos < p.k) { tv[pos] = x; ti[pos] = i; }
            } else if (is_eq) {
                uint pos = e_off + e_ex;
                if (pos < need) { tv[strict + pos] = x; ti[strict + pos] = i; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint gs = 0u, es = 0u;
                for (uint s = 0; s < 8u; ++s) { gs += gt_sg[s]; es += eq_sg[s]; }
                gt_total += gs;
                eq_total += es;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // Bitonic sort P entries (256..2048) descending by (value desc, id asc).
    for (uint size = 2u; size <= P; size <<= 1) {
        for (uint stride = size >> 1; stride > 0u; stride >>= 1) {
            for (uint pair = tid; pair < (P >> 1); pair += 256u) {
                uint lo = (pair / stride) * (2u * stride) + (pair % stride);
                uint hi = lo + stride;
                bool asc = (lo & size) != 0u;
                float vlo = tv[lo], vhi = tv[hi];
                uint ilo = ti[lo], ihi = ti[hi];
                if (asc == nu_topk_better(vlo, ilo, vhi, ihi)) {
                    tv[lo] = vhi; ti[lo] = ihi;
                    tv[hi] = vlo; ti[hi] = ilo;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (tid < p.k) {
        out_values[ulong(row) * p.k + tid] = tv[tid];
        out_indices[ulong(row) * p.k + tid] = ti[tid];
    }
}

kernel void nu_expsum_partial(device const float * logits [[buffer(0)]],
                              device const float * top_values [[buffer(1)]],
                              device float * sums [[buffer(2)]],
                              device uint * flags [[buffer(3)]],
                              constant TopKParams & p [[buffer(7)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    threadgroup uint bad[8];
    const uint group = gid.x, row = gid.y;
    device const float * row_logits = logits + ulong(row) * p.row_stride;
    const float maximum = top_values[ulong(row) * p.k];
    float sum = 0.0f; uint nonfinite = 0u;
    for (uint i = group * 256u + tid; i < p.count; i += p.partials * 256u) {
        float x = row_logits[i];
        if (!isfinite(x)) nonfinite = 1u;
        sum += exp((x - maximum) / p.temperature);
    }
    sum = simd_sum(sum); nonfinite = simd_max(nonfinite);
    if (lane == 0u) { part[sg] = sum; bad[sg] = nonfinite; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f; uint flag = 0u;
        for (uint i = 0; i < 8u; ++i) { total += part[i]; flag |= bad[i]; }
        sums[ulong(row) * p.partials + group] = total;
        flags[ulong(row) * p.partials + group] = flag;
    }
}

kernel void nu_argmax_final(device const float * values [[buffer(0)]],
                            device const uint * indices [[buffer(1)]],
                            device uint * result [[buffer(2)]],
                            constant ArgmaxParams & p [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    float v = -INFINITY; uint idx = 0xffffffffu;
    for (uint i = 0; i < p.partials; ++i) {
        if (isnan(values[i])) { result[0] = 0xffffffffu; return; }
        if (values[i] > v || (values[i] == v && indices[i] < idx)) { v = values[i]; idx = indices[i]; }
    }
    result[0] = idx;
}

// Fused DSpark Markov head (`rank == 256`, BF16 `w2`): computes
//   x[r] = softcap * tanh((logits[r] + w2_bias[r] + w2[r] · markov) / softcap)
// in one pass over `w2`, optionally writing `logits[r]` (flag 1), tracking
// argmax, and maintaining online `Σ exp(x - max)` per threadgroup (flag 2).
// 64 threadgroups x 8 SIMD groups (256 threads): each lane holds its 8 floats
// of `markov` in registers and reads 16 coalesced bytes (8 BF16) per row.
struct DsparkHeadParams { uint vocab; uint partials; uint flags; uint code_index; float softcap; };
kernel void nu_dspark_head_bf16(device const uchar * w2 [[buffer(0)]],
                                device const float * markov [[buffer(1)]],
                                device float * logits [[buffer(2)]],
                                device const float * w2_bias [[buffer(3)]],
                                device uint * partials [[buffer(4)]],
                                constant DsparkHeadParams & p [[buffer(7)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sg_v[8];
    threadgroup uint sg_i[8];
    threadgroup float sg_s[8];
    threadgroup uint sg_nf[8];
    const float4 m0 = *(device const float4 *)(markov + lane * 8u);
    const float4 m1 = *(device const float4 *)(markov + lane * 8u + 4u);
    const bool write_logits = (p.flags & 1u) != 0u;
    const bool want_prob = (p.flags & 2u) != 0u;
    float best_v = -INFINITY;
    uint best_i = 0xffffffffu;
    float run_s = 0.0f;
    uint nf = 0u;
    const uint step = p.partials * 8u;
    for (uint r = group * 8u + sg; r < p.vocab; r += step) {
        device const ushort4 * wp = (device const ushort4 *)(w2 + ulong(r) * 512u + lane * 16u);
        const float dot = nu_dot(nu_bf16_f32x4(wp[0]), m0, nu_dot(nu_bf16_f32x4(wp[1]), m1, 0.0f));
        const float b = simd_sum(dot);
        if (lane == 0u) {
            const float x = p.softcap * nu_tanh((logits[r] + w2_bias[r] + b) / p.softcap);
            if (write_logits) logits[r] = x;
            if (!isfinite(x)) {
                nf = 1u;
            } else {
                const bool gt = x > best_v;
                if (want_prob) {
                    if (run_s == 0.0f) run_s = 1.0f;
                    else if (gt) run_s = run_s * exp(best_v - x) + 1.0f;
                    else run_s += exp(x - best_v);
                }
                if (gt || (x == best_v && r < best_i)) { best_v = x; best_i = r; }
            }
        }
    }
    if (lane == 0u) {
        sg_v[sg] = best_v;
        sg_i[sg] = best_i;
        sg_s[sg] = run_s;
        sg_nf[sg] = nf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tv = -INFINITY;
        uint ti = 0xffffffffu;
        uint tnf = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            tnf |= sg_nf[k];
            if (sg_v[k] > tv || (sg_v[k] == tv && sg_i[k] < ti)) { tv = sg_v[k]; ti = sg_i[k]; }
        }
        float ts = 0.0f;
        if (want_prob) {
            for (uint k = 0u; k < 8u; ++k) {
                if (sg_s[k] > 0.0f) ts += sg_s[k] * exp(sg_v[k] - tv);
            }
        }
        partials[group * 4u + 0u] = as_type<uint>(tv);
        partials[group * 4u + 1u] = ti;
        partials[group * 4u + 2u] = as_type<uint>(ts);
        partials[group * 4u + 3u] = tnf;
    }
}

kernel void nu_dspark_head_final(device const uint * partials [[buffer(0)]],
                                 device uint * codes [[buffer(1)]],
                                 device float * sums [[buffer(2)]],
                                 device uint * flags [[buffer(3)]],
                                 constant DsparkHeadParams & p [[buffer(7)]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float pv[64];
    threadgroup uint pi[64];
    threadgroup float ps[64];
    threadgroup uint pnf[64];
    threadgroup float g_max;
    if (tid < p.partials) {
        pv[tid] = as_type<float>(partials[tid * 4u + 0u]);
        pi[tid] = partials[tid * 4u + 1u];
        ps[tid] = as_type<float>(partials[tid * 4u + 2u]);
        pnf[tid] = partials[tid * 4u + 3u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = -INFINITY;
        uint gi = 0xffffffffu;
        uint gnf = 0u;
        for (uint k = 0u; k < p.partials; ++k) {
            gnf |= pnf[k];
            if (pv[k] > gv || (pv[k] == gv && pi[k] < gi)) { gv = pv[k]; gi = pi[k]; }
        }
        g_max = gv;
        if ((p.flags & 4u) == 0u) codes[p.code_index] = (gnf != 0u) ? 0xffffffffu : gi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((p.flags & 2u) != 0u && tid < p.partials) {
        const float s = ps[tid];
        sums[tid] = (s > 0.0f) ? (s * exp(pv[tid] - g_max)) : 0.0f;
        flags[tid] = pnf[tid];
    }
}

