
// ---------------------------------------------------------------------------
// Attention over the depth (`cpu.depth`): the mix of a token's block states
// by learned queries, and the message controller's norms and blend.

// `out[token][j] = Σ_s softmax_s(q_j · K_s / √width) · K_s` with K_s state
// s over its unweighted RMS (`eps` inside the root): each token's `count`
// states are rows of `width` from `states + token · state_stride`, the
// `queries` query rows of `width` are shared, and the output rows of
// `width` start at `output + token · out_stride`. One 256-thread group per
// (token, query); `count` is at most NU_DEPTH_MAX.
#define NU_DEPTH_MAX 32
struct DepthMixParams { uint width; uint count; uint queries; uint state_stride; uint out_stride; float eps; uint flags; };
kernel void nu_depth_mix(device const float * states [[buffer(0)]],
                         device const float * queries [[buffer(1)]],
                         device float * output [[buffer(2)]],
                         constant DepthMixParams & p [[buffer(7)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_position_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[8][NU_DEPTH_MAX];
    threadgroup float dots[8][NU_DEPTH_MAX];
    const uint token = group / p.queries, j = group % p.queries;
    device const float * st = states + ulong(token) * p.state_stride;
    device const float * q = queries + ulong(j) * p.width;
    const bool vec4 = (p.flags & 1u) != 0u;
    const uint w4 = p.width >> 2;
    for (uint s = 0; s < p.count; ++s) {
        float a = 0.0f, b = 0.0f;
        if (vec4) {
            device const float4 * s4 = (device const float4 *)(st + s * p.width);
            device const float4 * q4 = (device const float4 *)q;
            for (uint c4 = tid; c4 < w4; c4 += 256u) { const float4 v = s4[c4]; a += dot(v, v); b += dot(q4[c4], v); }
        } else {
            for (uint c = tid; c < p.width; c += 256u) { const float v = st[s * p.width + c]; a += v * v; b += q[c] * v; }
        }
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0u) { squares[sg][s] = a; dots[sg][s] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every thread forms the same weights: p_s / (norm_s · Σ p).
    float weight[NU_DEPTH_MAX], inverse_norm[NU_DEPTH_MAX];
    float m = -INFINITY;
    const float scale = rsqrt(float(p.width));
    for (uint s = 0; s < p.count; ++s) {
        float a = 0.0f, b = 0.0f;
        for (uint i = 0; i < 8u; ++i) { a += squares[i][s]; b += dots[i][s]; }
        inverse_norm[s] = 1.0f / sqrt(a / float(p.width) + p.eps);
        weight[s] = b * inverse_norm[s] * scale;
        m = max(m, weight[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < p.count; ++s) { weight[s] = exp(weight[s] - m); total += weight[s]; }
    for (uint s = 0; s < p.count; ++s) weight[s] *= inverse_norm[s] / total;
    device float * out = output + ulong(token) * p.out_stride + ulong(j) * p.width;
    if (vec4) {
        device float4 * out4 = (device float4 *)out;
        for (uint c4 = tid; c4 < w4; c4 += 256u) {
            float4 sum = float4(0.0f);
            for (uint s = 0; s < p.count; ++s) sum = fma(float4(weight[s]), ((device const float4 *)(st + s * p.width))[c4], sum);
            out4[c4] = sum;
        }
    } else {
        for (uint c = tid; c < p.width; c += 256u) {
            float sum = 0.0f;
            for (uint s = 0; s < p.count; ++s) sum += weight[s] * st[s * p.width + c];
            out[c] = sum;
        }
    }
}

// `nu_depth_mix` reading `cur` directly as state `closed` (`count = closed + 1`),
// removing the pre-mix copy of `cur` into `states[closed]`. `flags & 1` selects
// float4 vector loads/stores when offsets and strides are 16-byte aligned.
struct DepthMixCurParams { uint width; uint closed; uint queries; uint state_stride; uint cur_stride; uint out_stride; float eps; uint flags; };
kernel void nu_depth_mix_cur(device const float * states [[buffer(0)]],
                             device const float * cur [[buffer(1)]],
                             device const float * queries [[buffer(2)]],
                             device float * output [[buffer(3)]],
                             constant DepthMixCurParams & p [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[8][NU_DEPTH_MAX];
    threadgroup float dots[8][NU_DEPTH_MAX];
    const uint token = group / p.queries, j = group % p.queries;
    const uint total_states = p.closed + 1u;
    device const float * st = states + ulong(token) * p.state_stride;
    device const float * cr = cur + ulong(token) * p.cur_stride;
    device const float * q = queries + ulong(j) * p.width;
    const bool vec4 = (p.flags & 1u) != 0u;
    const uint w4 = p.width >> 2;
    for (uint s = 0; s < total_states; ++s) {
        device const float * src = (s < p.closed) ? (st + s * p.width) : cr;
        float a = 0.0f, b = 0.0f;
        if (vec4) {
            device const float4 * s4 = (device const float4 *)src;
            device const float4 * q4 = (device const float4 *)q;
            for (uint c4 = tid; c4 < w4; c4 += 256u) { const float4 v = s4[c4]; a += dot(v, v); b += dot(q4[c4], v); }
        } else {
            for (uint c = tid; c < p.width; c += 256u) { const float v = src[c]; a += v * v; b += q[c] * v; }
        }
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0u) { squares[sg][s] = a; dots[sg][s] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float weight[NU_DEPTH_MAX], inverse_norm[NU_DEPTH_MAX];
    float m = -INFINITY;
    const float scale = rsqrt(float(p.width));
    for (uint s = 0; s < total_states; ++s) {
        float a = 0.0f, b = 0.0f;
        for (uint i = 0; i < 8u; ++i) { a += squares[i][s]; b += dots[i][s]; }
        inverse_norm[s] = 1.0f / sqrt(a / float(p.width) + p.eps);
        weight[s] = b * inverse_norm[s] * scale;
        m = max(m, weight[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < total_states; ++s) { weight[s] = exp(weight[s] - m); total += weight[s]; }
    for (uint s = 0; s < total_states; ++s) weight[s] *= inverse_norm[s] / total;
    device float * out = output + ulong(token) * p.out_stride + ulong(j) * p.width;
    if (vec4) {
        device float4 * out4 = (device float4 *)out;
        device const float4 * cr4 = (device const float4 *)cr;
        for (uint c4 = tid; c4 < w4; c4 += 256u) {
            float4 sum = weight[p.closed] * cr4[c4];
            for (uint s = 0; s < p.closed; ++s) sum = fma(float4(weight[s]), ((device const float4 *)(st + s * p.width))[c4], sum);
            out4[c4] = sum;
        }
    } else {
        for (uint c = tid; c < p.width; c += 256u) {
            float sum = 0.0f;
            for (uint s = 0; s < p.closed; ++s) sum += weight[s] * st[s * p.width + c];
            sum += weight[p.closed] * cr[c];
            out[c] = sum;
        }
    }
}

// Fused `nu_depth_mix_cur` + weighted `rmsNorm` (`width <= 4096`, float4-aligned):
// writes directly to `output + token * out_row_stride + j * out_query_stride`,
// normalizing query `j` with `norm_weights + j * norm_query_stride`.
struct DepthMixCurNormParams { uint width; uint closed; uint queries; uint state_stride; uint cur_stride; uint out_row_stride; uint out_query_stride; uint norm_query_stride; float eps; };
kernel void nu_depth_mix_cur_norm(device const float * states [[buffer(0)]],
                                  device const float * cur [[buffer(1)]],
                                  device const float * queries [[buffer(2)]],
                                  device const float * norm_weights [[buffer(3)]],
                                  device float * output [[buffer(4)]],
                                  constant DepthMixCurNormParams & p [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[8][NU_DEPTH_MAX];
    threadgroup float dots[8][NU_DEPTH_MAX];
    const uint token = group / p.queries, j = group % p.queries;
    const uint total_states = p.closed + 1u;
    const uint w4 = p.width >> 2;
    device const float * st = states + ulong(token) * p.state_stride;
    device const float * cr = cur + ulong(token) * p.cur_stride;
    device const float4 * q4 = (device const float4 *)(queries + ulong(j) * p.width);
    for (uint s = 0; s < total_states; ++s) {
        device const float4 * s4 = (device const float4 *)((s < p.closed) ? (st + s * p.width) : cr);
        float a = 0.0f, b = 0.0f;
        for (uint c4 = tid; c4 < w4; c4 += 256u) { const float4 v = s4[c4]; a += dot(v, v); b += dot(q4[c4], v); }
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0u) { squares[sg][s] = a; dots[sg][s] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float weight[NU_DEPTH_MAX], inverse_norm[NU_DEPTH_MAX];
    float m = -INFINITY;
    const float scale = rsqrt(float(p.width));
    for (uint s = 0; s < total_states; ++s) {
        float a = 0.0f, b = 0.0f;
        for (uint i = 0; i < 8u; ++i) { a += squares[i][s]; b += dots[i][s]; }
        inverse_norm[s] = 1.0f / sqrt(a / float(p.width) + p.eps);
        weight[s] = b * inverse_norm[s] * scale;
        m = max(m, weight[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < total_states; ++s) { weight[s] = exp(weight[s] - m); total += weight[s]; }
    for (uint s = 0; s < total_states; ++s) weight[s] *= inverse_norm[s] / total;
    device const float4 * cr4 = (device const float4 *)cr;
    float4 acc[4];
    float ss = 0.0f;
    uint k = 0;
    for (uint c4 = tid; c4 < w4; c4 += 256u) {
        float4 sum = weight[p.closed] * cr4[c4];
        for (uint s = 0; s < p.closed; ++s) sum = fma(float4(weight[s]), ((device const float4 *)(st + s * p.width))[c4], sum);
        acc[k++] = sum;
        ss += dot(sum, sum);
    }
    ss = simd_sum(ss);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) squares[sg][0] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_ss = 0.0f;
    for (uint i = 0; i < 8u; ++i) total_ss += squares[i][0];
    const float nscale = rsqrt(total_ss / float(p.width) + p.eps);
    device const float4 * nw4 = (device const float4 *)(norm_weights + ulong(j) * p.norm_query_stride);
    device float4 * out4 = (device float4 *)(output + ulong(token) * p.out_row_stride + ulong(j) * p.out_query_stride);
    k = 0;
    for (uint c4 = tid; c4 < w4; c4 += 256u) out4[c4] = acc[k++] * nscale * nw4[c4];
}

// Fused `nu_depth_mix_cur` + `nu_control_join` / `nu_control_join3` (`width <=
// 4096`, float4-aligned): computes the mixed vector per `(token, module)`,
// stores it into `mixed_out` (deduplicated when `out_mod_stride == 0`), and
// writes `[rms(mixed); rms(message)]` directly into `joined[(m*rows+token)*joined_stride]`.
struct DepthMixCurJoinParams { uint width, closed, queries, modules, rows, state_stride, cur_stride, out_stride, out_mod_stride, msg_stride, joined_stride; float eps; };
kernel void nu_depth_mix_cur_join(device const float * states [[buffer(0)]],
                                  device const float * cur [[buffer(1)]],
                                  device const float * queries [[buffer(2)]],
                                  device const float * message [[buffer(3)]],
                                  device float * mixed_out [[buffer(4)]],
                                  device float * joined [[buffer(5)]],
                                  constant DepthMixCurJoinParams & p [[buffer(7)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float squares[8][NU_DEPTH_MAX];
    threadgroup float dots[8][NU_DEPTH_MAX];
    const uint token = group / p.modules, m = group % p.modules;
    const uint j = (p.queries == 1u) ? 0u : m;
    const uint total_states = p.closed + 1u;
    const uint w4 = p.width >> 2;
    device const float * st = states + ulong(token) * p.state_stride;
    device const float * cr = cur + ulong(token) * p.cur_stride;
    device const float4 * q4 = (device const float4 *)(queries + ulong(j) * p.width);
    for (uint s = 0; s < total_states; ++s) {
        device const float4 * s4 = (device const float4 *)((s < p.closed) ? (st + s * p.width) : cr);
        float a = 0.0f, b = 0.0f;
        for (uint c4 = tid; c4 < w4; c4 += 256u) { const float4 v = s4[c4]; a += dot(v, v); b += dot(q4[c4], v); }
        a = simd_sum(a);
        b = simd_sum(b);
        if (lane == 0u) { squares[sg][s] = a; dots[sg][s] = b; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float weight[NU_DEPTH_MAX], inverse_norm[NU_DEPTH_MAX];
    float mv = -INFINITY;
    const float scale = rsqrt(float(p.width));
    for (uint s = 0; s < total_states; ++s) {
        float a = 0.0f, b = 0.0f;
        for (uint i = 0; i < 8u; ++i) { a += squares[i][s]; b += dots[i][s]; }
        inverse_norm[s] = 1.0f / sqrt(a / float(p.width) + p.eps);
        weight[s] = b * inverse_norm[s] * scale;
        mv = max(mv, weight[s]);
    }
    float total = 0.0f;
    for (uint s = 0; s < total_states; ++s) { weight[s] = exp(weight[s] - mv); total += weight[s]; }
    for (uint s = 0; s < total_states; ++s) weight[s] *= inverse_norm[s] / total;
    device const float4 * cr4 = (device const float4 *)cr;
    device const float4 * msg4 = (device const float4 *)(message + ulong(token) * p.msg_stride + ulong(m) * p.width);
    float4 acc[4];
    float ss_f = 0.0f, ss_m = 0.0f;
    uint k = 0;
    for (uint c4 = tid; c4 < w4; c4 += 256u) {
        float4 sum = weight[p.closed] * cr4[c4];
        for (uint s = 0; s < p.closed; ++s) sum = fma(float4(weight[s]), ((device const float4 *)(st + s * p.width))[c4], sum);
        acc[k++] = sum;
        ss_f += dot(sum, sum);
        const float4 mv4 = msg4[c4];
        ss_m += dot(mv4, mv4);
    }
    ss_f = simd_sum(ss_f);
    ss_m = simd_sum(ss_m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) { squares[sg][0] = ss_f; dots[sg][0] = ss_m; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot_f = 0.0f, tot_m = 0.0f;
    for (uint i = 0; i < 8u; ++i) { tot_f += squares[i][0]; tot_m += dots[i][0]; }
    const float inv_f = rsqrt(tot_f / float(p.width) + p.eps);
    const float inv_m = rsqrt(tot_m / float(p.width) + p.eps);
    const bool write_out = (p.out_mod_stride > 0u) || (m == 0u);
    device float4 * out4 = (device float4 *)(mixed_out + ulong(token) * p.out_stride + ulong(m) * p.out_mod_stride);
    device float4 * j_f = (device float4 *)(joined + ulong(m * p.rows + token) * p.joined_stride);
    device float4 * j_m = (device float4 *)(joined + ulong(m * p.rows + token) * p.joined_stride + p.width);
    k = 0;
    for (uint c4 = tid; c4 < w4; c4 += 256u) {
        const float4 v = acc[k++];
        if (write_out) out4[c4] = v;
        j_f[c4] = v * inv_f;
        j_m[c4] = msg4[c4] * inv_m;
    }
}

// The controller's input (`cpu.depth.control`): `joined[row]` =
// [rms(current[row]); rms(message[row])], each half over its own unweighted
// RMS (`eps` inside the root). One 256-thread group per (row, half).
struct ControlJoinParams { uint width; uint rows; uint current_stride; uint message_stride; uint joined_stride; float eps; };
kernel void nu_control_join(device const float * current [[buffer(0)]],
                            device const float * message [[buffer(1)]],
                            device float * joined [[buffer(2)]],
                            constant ControlJoinParams & p [[buffer(7)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    const uint row = group / 2, half_index = group % 2;
    device const float * x = half_index == 0 ? current + ulong(row) * p.current_stride : message + ulong(row) * p.message_stride;
    float a = 0.0f;
    for (uint c = tid; c < p.width; c += 256) a += x[c] * x[c];
    a = simd_sum(a);
    if (lane == 0) partial[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    const float inverse = 1.0f / sqrt(total / float(p.width) + p.eps);
    device float * out = joined + ulong(row) * p.joined_stride + half_index * p.width;
    for (uint c = tid; c < p.width; c += 256) out[c] = x[c] * inverse;
}

// The controller's blend: out = (1 − tanh(forget)) ⊙ current + tanh(gain) ⊙
// message per row; `output` may alias `current` exactly.
struct ControlBlendParams { uint width; uint rows; uint current_stride; uint message_stride; uint gate_stride; uint out_stride; };
kernel void nu_control_blend(device const float * current [[buffer(0)]],
                             device const float * message [[buffer(1)]],
                             device const float * gain [[buffer(2)]],
                             device const float * forget [[buffer(3)]],
                             device float * output [[buffer(4)]],
                             constant ControlBlendParams & p [[buffer(7)]],
                             uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    const uint row = id / p.width, c = id % p.width;
    const ulong g = ulong(row) * p.gate_stride + c;
    const float kept = (1.0f - nu_tanh(forget[g])) * current[ulong(row) * p.current_stride + c];
    output[ulong(row) * p.out_stride + c] = kept + nu_tanh(gain[g]) * message[ulong(row) * p.message_stride + c];
}

// Fused F32 loop controller gain + forget + blend: loads `rank` (<= 128,
// multiple of 16) into threadgroup memory, computes g = W_gain[c] · h and
// f = W_forget[c] · h with 4 lanes per output channel (float4 + fma, 100%
// lane utilization and coalesced loads), and blends `output` (may alias
// `current` in place). 8 SIMD groups x 8 channels = 64 channels per group.
#define NU_CTRL_MAX_RANK 128u
struct ControlApplyParams { uint width; uint rank; uint current_stride; uint message_stride; uint rank_stride; uint out_stride; };
kernel void nu_control_apply(device const float * current [[buffer(0)]],
                             device const float * message [[buffer(1)]],
                             device const float * rank_in [[buffer(2)]],
                             device const float * gain_w [[buffer(3)]],
                             device const float * forget_w [[buffer(4)]],
                             device float * output [[buffer(5)]],
                             constant ControlApplyParams & p [[buffer(7)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[NU_CTRL_MAX_RANK];
    const uint row = gid.y;
    if (tid < p.rank) sh[tid] = rank_in[ulong(row) * p.rank_stride + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = gid.x * 64u + sg * 8u + (lane >> 2);
    const uint csafe = min(c, p.width - 1u);
    const uint lane_r = lane & 3u;
    device const float * gw = gain_w + ulong(csafe) * p.rank;
    device const float * fw = forget_w + ulong(csafe) * p.rank;
    float g = 0.0f, f = 0.0f;
    for (uint r = lane_r * 4u; r < p.rank; r += 16u) {
        float4 h = *(threadgroup const float4 *)(sh + r);
        g = nu_dot(*(device const float4 *)(gw + r), h, g);
        f = nu_dot(*(device const float4 *)(fw + r), h, f);
    }
    g += simd_shuffle_xor(g, 2u);
    g += simd_shuffle_xor(g, 1u);
    f += simd_shuffle_xor(f, 2u);
    f += simd_shuffle_xor(f, 1u);
    if (lane_r == 0u && c < p.width) {
        const float kept = (1.0f - nu_tanh(f)) * current[ulong(row) * p.current_stride + c];
        output[ulong(row) * p.out_stride + c] = kept + nu_tanh(g) * message[ulong(row) * p.message_stride + c];
    }
}

// Batched 3-module attention controller join (q, k, v): 6 groups x rows.
// Module m reads `current + row * current_stride + m * current_mod_stride`
// (`current_mod_stride = 0` shares one mixed vector across all 3 modules on
// sliding looped blocks without duplicating `depthMix`).
struct ControlJoin3Params { uint width; uint rows; uint current_stride; uint current_mod_stride; uint message_stride; uint joined_stride; float eps; };
kernel void nu_control_join3(device const float * current [[buffer(0)]],
                             device const float * message [[buffer(1)]],
                             device float * joined [[buffer(2)]],
                             constant ControlJoin3Params & p [[buffer(7)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    const uint m = gid.x / 2u, half_index = gid.x % 2u, row = gid.y;
    device const float * x = half_index == 0u
        ? current + ulong(row) * p.current_stride + ulong(m) * p.current_mod_stride
        : message + ulong(row) * p.message_stride + ulong(m) * p.width;
    float a = 0.0f;
    for (uint c = tid; c < p.width; c += 256u) a += x[c] * x[c];
    a = simd_sum(a);
    if (lane == 0u) partial[sg] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += partial[i];
    const float inverse = 1.0f / sqrt(total / float(p.width) + p.eps);
    device float * out = joined + ulong(m * p.rows + row) * p.joined_stride + half_index * p.width;
    for (uint c = tid; c < p.width; c += 256u) out[c] = x[c] * inverse;
}

// Batched 3-module F32 down projection (q, k, v): 3*rank groups x rows, 1 SIMD
// group per output row. Weights live inside one mapped span at byte offsets
// `down_off[0..2]` (each [rank, columns] F32, 16-byte aligned).
struct ControlDown3Params { uint columns; uint rank; uint rows; uint joined_stride; uint rank_stride; uint down_off[3]; };
kernel void nu_control_down3(device const uchar * weights [[buffer(0)]],
                             device const float * joined [[buffer(1)]],
                             device float * rank_out [[buffer(2)]],
                             constant ControlDown3Params & p [[buffer(7)]],
                             uint2 gid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint m = gid.x / p.rank, r = gid.x % p.rank, row = gid.y;
    device const float * w = (device const float *)(weights + p.down_off[m]) + ulong(r) * p.columns;
    device const float * x = joined + ulong(m * p.rows + row) * p.joined_stride;
    float sum = 0.0f;
    for (uint c = lane * 4u; c < p.columns; c += 128u) {
        sum = nu_dot(*(device const float4 *)(w + c), *(device const float4 *)(x + c), sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) rank_out[ulong(m * p.rows + row) * p.rank_stride + r] = sum;
}

// Batched 3-module fused gain + forget + blend (q, k, v): grid = (3 * groups,
// rows), 256 threads/group (64 channels/group). `output` may alias `current`
// when `current_mod_stride == width`; when `current_mod_stride == 0` (shared
// single-query sliding input), `output` must be disjoint from `current`.
struct ControlApply3Params { uint width; uint rank; uint rows; uint groups_per_mod; uint current_stride; uint current_mod_stride; uint message_stride; uint rank_stride; uint out_stride; uint gain_off[3]; uint forget_off[3]; };
kernel void nu_control_apply3(device const float * current [[buffer(0)]],
                              device const float * message [[buffer(1)]],
                              device const float * rank_in [[buffer(2)]],
                              device const uchar * weights [[buffer(3)]],
                              device float * output [[buffer(4)]],
                              constant ControlApply3Params & p [[buffer(7)]],
                              uint2 gid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sh[NU_CTRL_MAX_RANK];
    const uint m = gid.x / p.groups_per_mod, local_g = gid.x % p.groups_per_mod, row = gid.y;
    if (tid < p.rank) sh[tid] = rank_in[ulong(m * p.rows + row) * p.rank_stride + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = local_g * 64u + sg * 8u + (lane >> 2);
    const uint csafe = min(c, p.width - 1u);
    const uint lane_r = lane & 3u;
    device const float * gw = (device const float *)(weights + p.gain_off[m]) + ulong(csafe) * p.rank;
    device const float * fw = (device const float *)(weights + p.forget_off[m]) + ulong(csafe) * p.rank;
    float g = 0.0f, f = 0.0f;
    for (uint r = lane_r * 4u; r < p.rank; r += 16u) {
        float4 h = *(threadgroup const float4 *)(sh + r);
        g = nu_dot(*(device const float4 *)(gw + r), h, g);
        f = nu_dot(*(device const float4 *)(fw + r), h, f);
    }
    g += simd_shuffle_xor(g, 2u);
    g += simd_shuffle_xor(g, 1u);
    f += simd_shuffle_xor(f, 2u);
    f += simd_shuffle_xor(f, 1u);
    if (lane_r == 0u && c < p.width) {
        const ulong cur_idx = ulong(row) * p.current_stride + ulong(m) * p.current_mod_stride + c;
        const ulong msg_idx = ulong(row) * p.message_stride + ulong(m) * p.width + c;
        const ulong out_idx = ulong(row) * p.out_stride + ulong(m) * p.width + c;
        const float kept = (1.0f - nu_tanh(f)) * current[cur_idx];
        output[out_idx] = kept + nu_tanh(g) * message[msg_idx];
    }
}
