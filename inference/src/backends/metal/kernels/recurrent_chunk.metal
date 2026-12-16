// ---------------------------------------------------------------------------
// Chunkwise DeltaNet: `count` tokens of one layer through the WY form
// of the recurrence, one threadgroup per (value head, block of 32 value
// rows), looping over sub-chunks of 32 tokens with the state carried in the
// session buffer between them. Per sub-chunk of n ≤ 32 tokens (γ_t =
// Π a_r as cumulative log decays, r(t,s) = exp(L_t − L_s)):
//   KK = K·Kᵀ, KQ = Q·Kᵀ                      (simdgroup products, tokens × tokens)
//   A[t][s] = β_t r(t,s) KK[t][s] for s < t   (strictly lower)
//   SK = S₀·Kᵀ, SQ = S₀·Qᵀ                    (this group's 32 state rows × tokens)
//   B[t][j] = β_t (v_t[j] − γ_t SK[j][t]);  U = (I + A)⁻¹ B by forward
//   substitution, one thread per value column;
//   O[t][j] = scale (γ_t SQ[j][t] + Σ_{s≤t} r(t,s) KQ[t][s] U[s][j]);
//   S_new = γ_n S₀ + Wᵀ K with W[s][j] = r(n−1, s) U[s][j].
// Value rows are independent given the shared tokens, which is what lets
// four threadgroups split a head and loop over sub-chunks without any
// cross-group synchronization: each reads and writes only its own state
// rows (device-coherent within the group after a mem_device barrier).
// Token rows past `count` in the last sub-chunk are loaded through the
// zero-filling masked loader (never read from the caller's padding) and
// their U rows are zero, so they cannot reach the outputs or the carry.
// Mirrors cpu.recurrent.deltaChunk; the Q/K head of value head h is
// h % qheads, or h / group when group is nonzero, as in nu_delta.
struct DeltaChunkParams { uint qheads; uint vheads; uint keys; uint values; uint count; uint in_stride; uint gate_stride; uint out_stride; float scale; uint group; };
#define NU_DELTA_SUB 32   // tokens per state carry
#define NU_DELTA_ROWS 32  // value rows per threadgroup
kernel void nu_delta_chunk(device float * state [[buffer(0)]],
                           device const float * input [[buffer(1)]],
                           device const float * decay_log [[buffer(2)]],
                           device const float * beta_gate [[buffer(3)]],
                           device float * output [[buffer(4)]],
                           constant DeltaChunkParams & p [[buffer(7)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint tid [[thread_position_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kk[NU_DELTA_SUB * NU_DELTA_SUB];   // K·Kᵀ, then A
    threadgroup float kq[NU_DELTA_SUB * NU_DELTA_SUB];   // Q·Kᵀ, then r·KQ
    threadgroup float sk[NU_DELTA_ROWS * NU_DELTA_SUB];  // [j][t]; reused for the output product
    threadgroup float sq[NU_DELTA_ROWS * NU_DELTA_SUB];  // [j][t]
    threadgroup float u[NU_DELTA_SUB * NU_DELTA_ROWS];   // [t][j]: B, then U
    threadgroup float w[NU_DELTA_SUB * NU_DELTA_ROWS];   // [s][j]: r(n−1,s) U
    threadgroup float cum[NU_DELTA_SUB], beta[NU_DELTA_SUB], diag[64];
    threadgroup float stage[4][64];
    const uint blocks_per_head = p.values / NU_DELTA_ROWS;
    const uint head = group / blocks_per_head, r0 = (group % blocks_per_head) * NU_DELTA_ROWS;
    const uint kh = p.group ? head / p.group : head % p.qheads, qsize = p.qheads * p.keys;
    device const float * q_base = input + kh * p.keys;
    device const float * k_base = input + qsize + kh * p.keys;
    device const float * v_base = input + 2 * qsize + head * p.values + r0;
    device float * s_base = state + (ulong(head) * p.values + r0) * p.keys;
    const uint kblocks = p.keys / 8;
    for (uint t0 = 0; t0 < p.count; t0 += NU_DELTA_SUB) {
        const uint n = min(uint(NU_DELTA_SUB), p.count - t0);
        device const float * q_rows = q_base + ulong(t0) * p.in_stride;
        device const float * k_rows = k_base + ulong(t0) * p.in_stride;
        device const float * v_rows = v_base + ulong(t0) * p.in_stride;
        // Phase 1: cumulative log decays and betas of this sub-chunk.
        if (tid == 0) {
            float running = 0;
            for (uint t = 0; t < NU_DELTA_SUB; ++t) {
                if (t < n) running += decay_log[(t0 + t) * p.gate_stride + head];
                cum[t] = running;
                beta[t] = t < n ? beta_gate[(t0 + t) * p.gate_stride + head] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 2: KK[t][s] = k_t·k_s and KQ[t][s] = q_t·k_s; SIMD group sg owns token block t = 8·sg.
        for (uint sb = 0; sb < 4; ++sb) {
            simdgroup_float8x8 akk = simdgroup_float8x8(0.0f), akq = simdgroup_float8x8(0.0f);
            const uint valid_t = min(8u, n - min(n, 8u * sg)), valid_s = min(8u, n - min(n, 8u * sb));
            for (uint d = 0; d < p.keys; d += 8) {
                simdgroup_float8x8 kt, qt, ks;
                if (valid_t == 8) { simdgroup_load(kt, k_rows + 8 * sg * p.in_stride + d, p.in_stride); simdgroup_load(qt, q_rows + 8 * sg * p.in_stride + d, p.in_stride); }
                else { nu_load_rows_masked(kt, k_rows + 8 * sg * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, false); nu_load_rows_masked(qt, q_rows + 8 * sg * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, false); }
                if (valid_s == 8) simdgroup_load(ks, k_rows + 8 * sb * p.in_stride + d, p.in_stride, ulong2(0, 0), true);
                else nu_load_rows_masked(ks, k_rows + 8 * sb * p.in_stride + d, p.in_stride, valid_s, stage[sg], lane, true);
                simdgroup_multiply_accumulate(akk, kt, ks, akk);
                simdgroup_multiply_accumulate(akq, qt, ks, akq);
            }
            simdgroup_store(akk, kk + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
            simdgroup_store(akq, kq + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
        }
        // Phase 3: SK[j][t] = Σ_i S₀[r0+j][i] k_t[i], SQ likewise; SIMD group sg owns value-row block j = 8·sg.
        for (uint tb = 0; tb < 4; ++tb) {
            simdgroup_float8x8 ask = simdgroup_float8x8(0.0f), asq = simdgroup_float8x8(0.0f);
            const uint valid_t = min(8u, n - min(n, 8u * tb));
            for (uint d = 0; d < p.keys; d += 8) {
                simdgroup_float8x8 s0, kt, qt;
                simdgroup_load(s0, s_base + 8 * sg * p.keys + d, p.keys);
                if (valid_t == 8) { simdgroup_load(kt, k_rows + 8 * tb * p.in_stride + d, p.in_stride, ulong2(0, 0), true); simdgroup_load(qt, q_rows + 8 * tb * p.in_stride + d, p.in_stride, ulong2(0, 0), true); }
                else { nu_load_rows_masked(kt, k_rows + 8 * tb * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, true); nu_load_rows_masked(qt, q_rows + 8 * tb * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, true); }
                simdgroup_multiply_accumulate(ask, s0, kt, ask);
                simdgroup_multiply_accumulate(asq, s0, qt, asq);
            }
            simdgroup_store(ask, sk + 8 * sg * NU_DELTA_SUB + 8 * tb, NU_DELTA_SUB);
            simdgroup_store(asq, sq + 8 * sg * NU_DELTA_SUB + 8 * tb, NU_DELTA_SUB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 4: decay ratios into A and KQ; B into u. 1,024 entries each, 8 per thread.
        for (uint i = tid; i < NU_DELTA_SUB * NU_DELTA_SUB; i += 128) {
            const uint t = i / NU_DELTA_SUB, s = i % NU_DELTA_SUB;
            const float ratio = (t < n && s <= t) ? exp(cum[t] - cum[s]) : 0.0f;
            kk[i] = (s < t) ? beta[t] * ratio * kk[i] : 0.0f;
            kq[i] = ratio * kq[i];
            const uint j = s; // reuse the same index space for u[t][j]
            u[i] = (t < n) ? beta[t] * (v_rows[t * p.in_stride + j] - exp(cum[t]) * sk[j * NU_DELTA_SUB + t]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 5: forward substitution, thread j owns value column j (rows read only after they are final).
        if (tid < NU_DELTA_ROWS) {
            for (uint t = 1; t < n; ++t) {
                float acc = u[t * NU_DELTA_ROWS + tid];
                for (uint s = 0; s < t; ++s) acc -= kk[t * NU_DELTA_SUB + s] * u[s * NU_DELTA_ROWS + tid];
                u[t * NU_DELTA_ROWS + tid] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 6: O = KQ·U into sk (reused), then scale and add the S₀ term; SIMD group sg owns token block 8·sg.
        for (uint jb = 0; jb < 4; ++jb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint sb = 0; sb < 4; ++sb) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, kq + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
                simdgroup_load(b, u + 8 * sb * NU_DELTA_ROWS + 8 * jb, NU_DELTA_ROWS);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, sk + 8 * sg * NU_DELTA_ROWS + 8 * jb, NU_DELTA_ROWS); // sk now [t][j]
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < NU_DELTA_SUB * NU_DELTA_ROWS; i += 128) {
            const uint t = i / NU_DELTA_ROWS, j = i % NU_DELTA_ROWS;
            if (t < n) output[ulong(t0 + t) * p.out_stride + head * p.values + r0 + j] = p.scale * (exp(cum[t]) * sq[j * NU_DELTA_SUB + t] + sk[i]);
            w[i] = (t < n) ? exp(cum[n - 1] - cum[t]) * u[i] : 0.0f;
        }
        for (uint i = tid; i < 64; i += 128) diag[i] = ((i >> 3) == (i & 7)) ? exp(cum[n - 1]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Phase 7: S_new = γ_n S₀ + Wᵀ K over this group's rows; SIMD group sg owns value-row block 8·sg.
        {
            simdgroup_float8x8 dg, wt[4];
            simdgroup_load(dg, diag, 8);
            for (uint sb = 0; sb < 4; ++sb) simdgroup_load(wt[sb], w + 8 * sb * NU_DELTA_ROWS + 8 * sg, NU_DELTA_ROWS, ulong2(0, 0), true);
            for (uint ib = 0; ib < kblocks; ++ib) {
                simdgroup_float8x8 s0, acc;
                simdgroup_load(s0, s_base + 8 * sg * p.keys + 8 * ib, p.keys);
                simdgroup_multiply(acc, dg, s0);
                for (uint sb = 0; sb < 4; ++sb) {
                    const uint valid_s = min(8u, n - min(n, 8u * sb));
                    if (valid_s == 0) break;
                    simdgroup_float8x8 kb;
                    if (valid_s == 8) simdgroup_load(kb, k_rows + 8 * sb * p.in_stride + 8 * ib, p.in_stride);
                    else nu_load_rows_masked(kb, k_rows + 8 * sb * p.in_stride + 8 * ib, p.in_stride, valid_s, stage[sg], lane, false);
                    simdgroup_multiply_accumulate(acc, wt[sb], kb, acc);
                }
                simdgroup_store(acc, s_base + 8 * sg * p.keys + 8 * ib, p.keys);
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// The same recurrence in two dispatches. nu_delta_chunk computes the token
// products (KK, KQ) in every group that shares a Q/K head and needs 28 KB of
// threadgroup memory; here nu_delta_chunk_gram computes them once per (value
// head, sub-chunk) into `gram`, and nu_delta_chunk_split, again one group
// per (value head, 32 value rows), reads them. It folds each sub-chunk's
// SK and SQ into the pass that writes the state before it, so the state is
// read once. Every sum runs in nu_delta_chunk's order: the outputs and the
// carry are its bits. A gram entry is Aᵀ [32][32], r·KQ [32][32], then β_t,
// γ_t, and r(n−1, t), 32 each.
#define NU_DELTA_GRAM 2144
kernel void nu_delta_chunk_gram(device const float * input [[buffer(0)]],
                                device const float * decay_log [[buffer(1)]],
                                device const float * beta_gate [[buffer(2)]],
                                device float * gram [[buffer(3)]],
                                constant DeltaChunkParams & p [[buffer(7)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint2 local [[thread_position_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float kk[NU_DELTA_SUB * NU_DELTA_SUB], kq[NU_DELTA_SUB * NU_DELTA_SUB];
    threadgroup float cum[NU_DELTA_SUB], beta[NU_DELTA_SUB], stage[4][64];
    const uint tid = local.x, head = group.x, t0 = group.y * NU_DELTA_SUB;
    if (t0 >= p.count) return;
    const uint n = min(uint(NU_DELTA_SUB), p.count - t0);
    const uint kh = p.group ? head / p.group : head % p.qheads;
    device const float * q_rows = input + ulong(t0) * p.in_stride + kh * p.keys;
    device const float * k_rows = q_rows + p.qheads * p.keys;
    device float * out = gram + (ulong(group.y) * p.vheads + head) * NU_DELTA_GRAM;
    if (tid == 0) {
        float running = 0;
        for (uint t = 0; t < NU_DELTA_SUB; ++t) {
            if (t < n) running += decay_log[(t0 + t) * p.gate_stride + head];
            cum[t] = running;
            beta[t] = t < n ? beta_gate[(t0 + t) * p.gate_stride + head] : 0.0f;
        }
    }
    for (uint sb = 0; sb < 4; ++sb) {
        simdgroup_float8x8 akk = simdgroup_float8x8(0.0f), akq = simdgroup_float8x8(0.0f);
        const uint valid_t = min(8u, n - min(n, 8u * sg)), valid_s = min(8u, n - min(n, 8u * sb));
        for (uint d = 0; d < p.keys; d += 8) {
            simdgroup_float8x8 kt, qt, ks;
            if (valid_t == 8) { simdgroup_load(kt, k_rows + 8 * sg * p.in_stride + d, p.in_stride); simdgroup_load(qt, q_rows + 8 * sg * p.in_stride + d, p.in_stride); }
            else { nu_load_rows_masked(kt, k_rows + 8 * sg * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, false); nu_load_rows_masked(qt, q_rows + 8 * sg * p.in_stride + d, p.in_stride, valid_t, stage[sg], lane, false); }
            if (valid_s == 8) simdgroup_load(ks, k_rows + 8 * sb * p.in_stride + d, p.in_stride, ulong2(0, 0), true);
            else nu_load_rows_masked(ks, k_rows + 8 * sb * p.in_stride + d, p.in_stride, valid_s, stage[sg], lane, true);
            simdgroup_multiply_accumulate(akk, kt, ks, akk);
            simdgroup_multiply_accumulate(akq, qt, ks, akq);
        }
        simdgroup_store(akk, kk + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
        simdgroup_store(akq, kq + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < NU_DELTA_SUB * NU_DELTA_SUB; i += 128) {
        const uint t = i / NU_DELTA_SUB, s = i % NU_DELTA_SUB;
        const float ratio = (t < n && s <= t) ? exp(cum[t] - cum[s]) : 0.0f;
        out[s * NU_DELTA_SUB + t] = (s < t) ? beta[t] * ratio * kk[i] : 0.0f;
        out[1024u + i] = ratio * kq[i];
    }
    if (tid < NU_DELTA_SUB) {
        out[2048u + tid] = beta[tid];
        out[2080u + tid] = exp(cum[tid]);
        out[2112u + tid] = tid < n ? exp(cum[n - 1] - cum[tid]) : 0.0f;
    }
}

// SK and SQ of one 8-key column block: state rows `s0` times the keys and
// queries of a sub-chunk's four token blocks.
struct DeltaHeadRows { device const float * q; device const float * k; uint stride; uint n; };
inline void nu_delta_project(thread simdgroup_float8x8 * ask, thread simdgroup_float8x8 * asq, simdgroup_float8x8 s0, DeltaHeadRows r, uint d, threadgroup float * stage, uint lane) {
    for (uint tb = 0; tb < 4; ++tb) {
        const uint valid_t = min(8u, r.n - min(r.n, 8u * tb));
        if (valid_t == 0) break;
        simdgroup_float8x8 kt, qt;
        if (valid_t == 8) { simdgroup_load(kt, r.k + 8 * tb * r.stride + d, r.stride, ulong2(0, 0), true); simdgroup_load(qt, r.q + 8 * tb * r.stride + d, r.stride, ulong2(0, 0), true); }
        else { nu_load_rows_masked(kt, r.k + 8 * tb * r.stride + d, r.stride, valid_t, stage, lane, true); nu_load_rows_masked(qt, r.q + 8 * tb * r.stride + d, r.stride, valid_t, stage, lane, true); }
        simdgroup_multiply_accumulate(ask[tb], s0, kt, ask[tb]);
        simdgroup_multiply_accumulate(asq[tb], s0, qt, asq[tb]);
    }
}
kernel void nu_delta_chunk_split(device float * state [[buffer(0)]],
                                 device const float * input [[buffer(1)]],
                                 device const float * gram [[buffer(2)]],
                                 device float * output [[buffer(3)]],
                                 constant DeltaChunkParams & p [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float sk[NU_DELTA_ROWS * NU_DELTA_SUB];  // [j][t]; then the output product [t][j]
    threadgroup float sq[NU_DELTA_ROWS * NU_DELTA_SUB];  // [j][t]
    threadgroup float u[NU_DELTA_SUB * NU_DELTA_ROWS];   // [t][j]: B, U, then r(n−1, t) U
    threadgroup float diag[64], stage[4][64];
    const uint blocks_per_head = p.values / NU_DELTA_ROWS;
    const uint head = group / blocks_per_head, r0 = (group % blocks_per_head) * NU_DELTA_ROWS;
    const uint kh = p.group ? head / p.group : head % p.qheads, qsize = p.qheads * p.keys;
    device const float * q_base = input + kh * p.keys;
    device const float * k_base = input + qsize + kh * p.keys;
    device const float * v_base = input + 2 * qsize + head * p.values + r0;
    device float * rows = state + (ulong(head) * p.values + r0 + 8 * sg) * p.keys; // this SIMD group's 8 state rows
    simdgroup_float8x8 ask[4], asq[4];
    for (uint tb = 0; tb < 4; ++tb) { ask[tb] = simdgroup_float8x8(0.0f); asq[tb] = simdgroup_float8x8(0.0f); }
    {
        const DeltaHeadRows first = { q_base, k_base, p.in_stride, min(uint(NU_DELTA_SUB), p.count) };
        for (uint d = 0; d < p.keys; d += 8) {
            simdgroup_float8x8 s0;
            simdgroup_load(s0, rows + d, p.keys);
            nu_delta_project(ask, asq, s0, first, d, stage[sg], lane);
        }
    }
    for (uint t0 = 0; t0 < p.count; t0 += NU_DELTA_SUB) {
        const uint n = min(uint(NU_DELTA_SUB), p.count - t0);
        device const float * k_rows = k_base + ulong(t0) * p.in_stride;
        device const float * v_rows = v_base + ulong(t0) * p.in_stride;
        device const float * a = gram + (ulong(t0 / NU_DELTA_SUB) * p.vheads + head) * NU_DELTA_GRAM;
        device const float * r_kq = a + 1024, * beta = a + 2048, * decay = a + 2080, * last = a + 2112;
        for (uint tb = 0; tb < 4; ++tb) {
            simdgroup_store(ask[tb], sk + 8 * sg * NU_DELTA_SUB + 8 * tb, NU_DELTA_SUB);
            simdgroup_store(asq[tb], sq + 8 * sg * NU_DELTA_SUB + 8 * tb, NU_DELTA_SUB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Forward substitution: a SIMD group owns 8 value columns, a lane 8
        // tokens of one. Each solved row leaves every later one at once, so
        // a row subtracts its terms in the order s = 0, 1, …
        {
            const uint column = lane & 7u, j = 8u * sg + column, first = lane & 24u;
            float4 y[2];
            for (uint e = 0; e < 8u; ++e) {
                const uint t = first + e;
                y[e >> 2][e & 3u] = (t < n) ? beta[t] * (v_rows[t * p.in_stride + j] - decay[t] * sk[j * NU_DELTA_SUB + t]) : 0.0f;
            }
            for (uint s = 0; s + 1u < n; ++s) {
                const float solved = simd_shuffle(y[(s >> 2) & 1u][s & 3u], (s & 24u) + column);
                device const float4 * below = (device const float4 *)(a + s * NU_DELTA_SUB + first);
                y[0] -= below[0] * solved;
                y[1] -= below[1] * solved;
            }
            for (uint e = 0; e < 8u; ++e) u[(first + e) * NU_DELTA_ROWS + j] = y[e >> 2][e & 3u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint jb = 0; jb < 4; ++jb) {
            simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);
            for (uint sb = 0; sb < 4; ++sb) {
                simdgroup_float8x8 x, y;
                simdgroup_load(x, r_kq + 8 * sg * NU_DELTA_SUB + 8 * sb, NU_DELTA_SUB);
                simdgroup_load(y, u + 8 * sb * NU_DELTA_ROWS + 8 * jb, NU_DELTA_ROWS);
                simdgroup_multiply_accumulate(acc, x, y, acc);
            }
            simdgroup_store(acc, sk + 8 * sg * NU_DELTA_ROWS + 8 * jb, NU_DELTA_ROWS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < NU_DELTA_SUB * NU_DELTA_ROWS; i += 128) {
            const uint t = i / NU_DELTA_ROWS, j = i % NU_DELTA_ROWS;
            if (t < n) output[ulong(t0 + t) * p.out_stride + head * p.values + r0 + j] = p.scale * (decay[t] * sq[j * NU_DELTA_SUB + t] + sk[i]);
            u[i] = last[t] * u[i];
        }
        if (tid < 64) diag[tid] = ((tid >> 3) == (tid & 7)) ? decay[n - 1] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // S_new = γ_n S₀ + Wᵀ K over this SIMD group's rows, and the next
        // sub-chunk's SK and SQ from it.
        const uint after = t0 + n;
        const DeltaHeadRows next = { q_base + ulong(after) * p.in_stride, k_base + ulong(after) * p.in_stride, p.in_stride, min(uint(NU_DELTA_SUB), p.count - after) };
        for (uint tb = 0; tb < 4; ++tb) { ask[tb] = simdgroup_float8x8(0.0f); asq[tb] = simdgroup_float8x8(0.0f); }
        simdgroup_float8x8 dg, wt[4];
        simdgroup_load(dg, diag, 8);
        for (uint sb = 0; sb < 4; ++sb) simdgroup_load(wt[sb], u + 8 * sb * NU_DELTA_ROWS + 8 * sg, NU_DELTA_ROWS, ulong2(0, 0), true);
        for (uint d = 0; d < p.keys; d += 8) {
            simdgroup_float8x8 s0, acc;
            simdgroup_load(s0, rows + d, p.keys);
            simdgroup_multiply(acc, dg, s0);
            for (uint sb = 0; sb < 4; ++sb) {
                const uint valid_s = min(8u, n - min(n, 8u * sb));
                if (valid_s == 0) break;
                simdgroup_float8x8 kb;
                if (valid_s == 8) simdgroup_load(kb, k_rows + 8 * sb * p.in_stride + d, p.in_stride);
                else nu_load_rows_masked(kb, k_rows + 8 * sb * p.in_stride + d, p.in_stride, valid_s, stage[sg], lane, false);
                simdgroup_multiply_accumulate(acc, wt[sb], kb, acc);
            }
            simdgroup_store(acc, rows + d, p.keys);
            nu_delta_project(ask, asq, acc, next, d, stage[sg], lane);
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}
