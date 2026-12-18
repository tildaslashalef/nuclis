// LoRA deltas over a base product (ops/lora.zig): the rank-wide product
// h = A·x per row, its expansion y += scale · B·h, a tied embedding's row,
// and the gathered forms over expert tensors. F32 factors, F32 sums with
// fma. Parameters arrive as a uint array (a float by its bits), so this
// file declares kernels only.

// h[row][r] = A[r] · x[row_offset + row] (rows `in_stride` floats apart).
// p: in_dim, rank, rows, in_stride, row_offset. Grid (ceil(rank / 4), rows),
// 128 threads: one SIMD group per rank row.
kernel void nu_lora_a_rows(device const float * a [[buffer(0)]],
                           device const float * x [[buffer(1)]],
                           device float * h [[buffer(2)]],
                           constant uint * p [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint in_dim = p[0], rank = p[1], rows = p[2], in_stride = p[3], row_offset = p[4];
    const uint r = gid.x * 4u + sg, row = gid.y;
    if (r >= rank || row >= rows) return;
    device const float * w = a + ulong(r) * in_dim;
    device const float * v = x + ulong(row_offset + row) * in_stride;
    float sum = 0.0f;
    for (uint c = lane; c < in_dim; c += 32u) sum = fma(w[c], v[c], sum);
    sum = simd_sum(sum);
    if (lane == 0u) h[ulong(row) * rank + r] = sum;
}

// y[row_offset + row][o] += scale · B[o] · h[row] (rows `out_stride` floats
// apart). p: out_dim, rank, rows, out_stride, row_offset, scale bits.
// Grid (ceil(out_dim / 256), rows), 256 threads: one per output.
kernel void nu_lora_b_add_rows(device const float * b [[buffer(0)]],
                               device const float * h [[buffer(1)]],
                               device float * y [[buffer(2)]],
                               constant uint * p [[buffer(7)]],
                               uint2 gid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const uint out_dim = p[0], rank = p[1], rows = p[2], out_stride = p[3], row_offset = p[4];
    const float scale = as_type<float>(p[5]);
    const uint o = gid.x * 256u + tid, row = gid.y;
    if (o >= out_dim || row >= rows) return;
    device const float * w = b + ulong(o) * rank;
    device const float * v = h + ulong(row) * rank;
    float sum = 0.0f;
    for (uint r = 0u; r < rank; r++) sum = fma(w[r], v[r], sum);
    device float * out = y + ulong(row_offset + row) * out_stride + o;
    *out = fma(scale, sum, *out);
}

// y[d] += scale · A[token] · B[d]: a tied embedding's delta row, A
// `[vocab][rank]`, B `[hidden][rank]`. p: hidden, rank, token, scale bits.
// Grid ceil(hidden / 256), 256 threads.
kernel void nu_lora_embed_add(device const float * a [[buffer(0)]],
                              device const float * b [[buffer(1)]],
                              device float * y [[buffer(2)]],
                              constant uint * p [[buffer(7)]],
                              uint d [[thread_position_in_grid]]) {
    const uint hidden = p[0], rank = p[1], token = p[2];
    const float scale = as_type<float>(p[3]);
    if (d >= hidden) return;
    device const float * ar = a + ulong(token) * rank;
    device const float * br = b + ulong(d) * rank;
    float sum = 0.0f;
    for (uint r = 0u; r < rank; r++) sum = fma(ar[r], br[r], sum);
    y[d] = fma(scale, sum, y[d]);
}

// h[s][r] = A[e][r] · x[slot / in_group] for the slots s of a gathered
// projection, `at` = slot_offset + s: direct (slot `at`, expert idx[at]) or
// over `expertLists` lists (slot idx[rows_at + at], expert
// idx[pos_experts_at + at]). p: in_dim, rank, slots, in_stride, in_group,
// slot_offset, rows_at, pos_experts_at, lists, experts. Grid
// (ceil(rank / 4), slots), 128 threads.
kernel void nu_lora_experts_a(device const float * a [[buffer(0)]],
                              device const float * x [[buffer(1)]],
                              device float * h [[buffer(2)]],
                              device const uint * idx [[buffer(3)]],
                              constant uint * p [[buffer(7)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint in_dim = p[0], rank = p[1], slots = p[2], in_stride = p[3], in_group = p[4], slot_offset = p[5];
    const uint rows_at = p[6], pos_experts_at = p[7], lists = p[8], experts = p[9];
    const uint r = gid.x * 4u + sg, s = gid.y;
    if (r >= rank || s >= slots) return;
    const uint at = slot_offset + s;
    const uint slot = lists != 0u ? idx[rows_at + at] : at;
    const uint expert = lists != 0u ? idx[pos_experts_at + at] : idx[at];
    if (expert >= experts) return;
    device const float * w = a + (ulong(expert) * rank + r) * in_dim;
    device const float * v = x + ulong(slot / in_group) * in_stride;
    float sum = 0.0f;
    for (uint c = lane; c < in_dim; c += 32u) sum = fma(w[c], v[c], sum);
    sum = simd_sum(sum);
    if (lane == 0u) h[ulong(s) * rank + r] = sum;
}

// y[slot][o] = base · scale + B[e][o] · h[s] over the slots of
// `nu_lora_experts_a`, with base the slot's output, first multiplied by
// base_scale[e] when has_base_scale is set (the per-expert scale belongs to
// the base product only). Scale zero reads no h. p: out_dim, rank, slots,
// out_stride, slot_offset, rows_at, pos_experts_at, lists, has_base_scale,
// scale bits, experts. Grid (ceil(out_dim / 256), slots), 256 threads.
kernel void nu_lora_experts_b_add(device const float * b [[buffer(0)]],
                                  device const float * h [[buffer(1)]],
                                  device float * y [[buffer(2)]],
                                  device const uint * idx [[buffer(3)]],
                                  device const float * base_scale [[buffer(4)]],
                                  constant uint * p [[buffer(7)]],
                                  uint2 gid [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const uint out_dim = p[0], rank = p[1], slots = p[2], out_stride = p[3], slot_offset = p[4];
    const uint rows_at = p[5], pos_experts_at = p[6], lists = p[7], has_base_scale = p[8];
    const float scale = as_type<float>(p[9]);
    const uint experts = p[10];
    const uint o = gid.x * 256u + tid, s = gid.y;
    if (o >= out_dim || s >= slots) return;
    const uint at = slot_offset + s;
    const uint slot = lists != 0u ? idx[rows_at + at] : at;
    const uint expert = lists != 0u ? idx[pos_experts_at + at] : idx[at];
    if (expert >= experts) return;
    device float * out = y + ulong(slot) * out_stride + o;
    float base = *out;
    if (has_base_scale != 0u) base *= base_scale[expert];
    float sum = 0.0f;
    if (scale != 0.0f) {
        device const float * w = b + (ulong(expert) * out_dim + o) * rank;
        device const float * v = h + ulong(s) * rank;
        for (uint r = 0u; r < rank; r++) sum = fma(w[r], v[r], sum);
    }
    *out = fma(scale, sum, base);
}
