// Cohere Transcribe's encoder and decoder step (audio/cohere_encoder.zig,
// audio/cohere_decoder.zig): the activations between its products, which run
// on the F32 tile, and an embedding row chosen on the device. Rows are
// packed, widths multiples of 4, and every buffer float4-aligned.

struct CohereRowsParams { uint width; uint rows; float factor; };
// x[r][i] = silu(x[r][i] + bias[i]).
kernel void nu_cohere_bias_silu(device float4 * x [[buffer(0)]], device const float4 * bias [[buffer(1)]],
                                constant CohereRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint w = p.width / 4;
    if (id >= w * p.rows) return;
    const float4 v = x[id] + bias[id % w];
    x[id] = v / (1.0f + exp(-v));
}

// `cohere_encoder.subsample`'s last step: out[t][c · bins + f] =
// silu(x[t · bins + f][c] + bias[c]) for `channels` channels of `bins` bins.
struct CohereFlattenParams { uint rows; uint bins; uint channels; };
kernel void nu_cohere_flatten(device const float * x [[buffer(0)]], device const float * bias [[buffer(1)]],
                              device float * out [[buffer(2)]],
                              constant CohereFlattenParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint width = p.bins * p.channels;
    if (id >= p.rows * width) return;
    const uint t = id / width, i = id % width, c = i / p.bins, f = i % p.bins;
    out[id] = nu_silu(x[(ulong(t) * p.bins + f) * p.channels + c] + bias[c]);
}

// The SwiGLU of `cohere_encoder`'s feed-forward:
// gate[r][i] = silu(gate[r][i] + gate_bias[i]) · (up[r][i] + up_bias[i]).
kernel void nu_cohere_gate_up(device float4 * gate [[buffer(0)]], device const float4 * up [[buffer(1)]],
                              device const float4 * gate_bias [[buffer(2)]], device const float4 * up_bias [[buffer(3)]],
                              constant CohereRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint w = p.width / 4;
    if (id >= w * p.rows) return;
    const float4 g = gate[id] + gate_bias[id % w];
    gate[id] = g / (1.0f + exp(-g)) * (up[id] + up_bias[id % w]);
}

// x[r][i] += factor · (y[r][i] + bias[i]).
kernel void nu_cohere_residual(device float4 * x [[buffer(0)]], device const float4 * y [[buffer(1)]],
                               device const float4 * bias [[buffer(2)]],
                               constant CohereRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint w = p.width / 4;
    if (id >= w * p.rows) return;
    x[id] += p.factor * (y[id] + bias[id % w]);
}

// The convolution module between its pointwise products: the GLU of
// `wide` (2 · width a row, `wide_bias` added) into the taps of a depthwise
// convolution centred on the row (rows outside [0, rows) zero), then silu.
// `weight` is [tap][width] and `bias` [width], BatchNorm folded in.
struct CohereConvParams { uint width; uint rows; uint taps; };
kernel void nu_cohere_conv(device const float4 * wide [[buffer(0)]], device const float4 * wide_bias [[buffer(1)]],
                           device const float4 * weight [[buffer(2)]], device const float4 * bias [[buffer(3)]],
                           device float4 * out [[buffer(4)]],
                           constant CohereConvParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint w = p.width / 4;
    if (id >= w * p.rows) return;
    const uint t = id / w, c = id % w, reach = p.taps / 2;
    const float4 ba = wide_bias[c], bg = wide_bias[w + c];
    float4 acc = bias[c];
    const uint first = t < reach ? reach - t : 0, last = min(p.taps, p.rows + reach - t);
    for (uint j = first; j < last; ++j) {
        device const float4 * row = wide + ulong(t + j - reach) * 2 * w;
        acc = fma(weight[j * w + c], (row[c] + ba) / (1.0f + exp(-(row[w + c] + bg))), acc);
    }
    out[id] = acc / (1.0f + exp(-acc));
}

// A row's query and key heads: each head's RMS norm times its weight, then
// the split-half rotation for position `row`, in place. One threadgroup a
// row, one SIMD group a head; a lane holds a float4 of either half of
// `width` (a multiple of 8, at most 256).
struct CohereHeadsParams { uint heads; uint width; uint stride; float eps; };
inline void nu_cohere_norm_rope(device float4 * x, device const float4 * weight, device const float2 * turn,
                                uint half_quads, uint width, float eps, uint lane) {
    const bool on = lane < half_quads;
    float4 a = on ? x[lane] : float4(0.0f), b = on ? x[half_quads + lane] : float4(0.0f);
    const float scale = rsqrt(simd_sum(dot(a, a) + dot(b, b)) / float(width) + eps);
    if (!on) return;
    a *= scale * weight[lane];
    b *= scale * weight[half_quads + lane];
    const float2 t0 = turn[4 * lane], t1 = turn[4 * lane + 1], t2 = turn[4 * lane + 2], t3 = turn[4 * lane + 3];
    const float4 c = float4(t0.x, t1.x, t2.x, t3.x), s = float4(t0.y, t1.y, t2.y, t3.y);
    x[lane] = a * c - b * s;
    x[half_quads + lane] = a * s + b * c;
}
kernel void nu_cohere_heads(device float * q [[buffer(0)]], device float * k [[buffer(1)]],
                            device const float4 * q_weight [[buffer(2)]], device const float4 * k_weight [[buffer(3)]],
                            device const float2 * table [[buffer(4)]],
                            constant CohereHeadsParams & p [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (sg >= p.heads) return;
    const ulong at = ulong(row) * p.stride + sg * p.width;
    device const float2 * turn = table + ulong(row) * (p.width / 2);
    nu_cohere_norm_rope((device float4 *)(q + at), q_weight, turn, p.width / 8, p.width, p.eps, lane);
    nu_cohere_norm_rope((device float4 *)(k + at), k_weight, turn, p.width / 8, p.width, p.eps, lane);
}

// One token's decoder attention over `visible` cached rows, one threadgroup a
// query head: the head's RMS norm times its weight (and, in self-attention,
// its rotation for `position`), then scores, softmax and values, each SIMD
// group over every `NU_COHERE_PARTS`th block of four rows with a lane holding
// a float4 of the 128-wide head, merged in threadgroup memory. `raw` holds
// the query product, then in self-attention the key product (`kv_heads`
// heads), which is normed and rotated alike and stored as row `position` of
// `keys`; `weights` holds the query norm's weight, then the key norm's.
#define NU_COHERE_PARTS 16
struct CohereAttendParams { uint heads; uint kv_heads; uint visible; uint position; float scale; float eps; };
inline float4 nu_cohere_turn(float4 x, device const float2 * turn, uint lane) {
    device const float2 * t = turn + (lane & 15) * 4;
    const float4 c = float4(t[0].x, t[1].x, t[2].x, t[3].x), s = float4(t[0].y, t[1].y, t[2].y, t[3].y);
    return x * c + simd_shuffle_xor(x, 16) * (lane < 16 ? -s : s);
}
template <bool SELF>
kernel void nu_cohere_attend_t(device const float * raw [[buffer(0)]], device const float4 * weights [[buffer(1)]],
                               device const float2 * table [[buffer(2)]],
                               device float4 * keys [[buffer(3)]], device const float4 * values [[buffer(4)]],
                               device float4 * out [[buffer(5)]],
                               constant CohereAttendParams & p [[buffer(7)]],
                               uint head [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 part[NU_COHERE_PARTS][32];
    threadgroup float2 stats[NU_COHERE_PARTS];
    const uint share = p.heads / p.kv_heads, kv = head / share, stride = p.kv_heads * 32;
    device const float2 * turn = table + ulong(p.position) * 64;
    float4 q = ((device const float4 *)raw)[head * 32 + lane];
    q *= rsqrt(simd_sum(dot(q, q)) / 128.0f + p.eps) * weights[lane];
    float4 own = float4(0.0f);
    if (SELF) {
        q = nu_cohere_turn(q, turn, lane);
        own = ((device const float4 *)raw)[(p.heads + kv) * 32 + lane];
        own = nu_cohere_turn(own * (rsqrt(simd_sum(dot(own, own)) / 128.0f + p.eps) * weights[32 + lane]), turn, lane);
        if (sg == 0 && head % share == 0) keys[ulong(p.position) * stride + kv * 32 + lane] = own;
    }
    float top = -INFINITY, total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint first = sg * 4; first < p.visible; first += NU_COHERE_PARTS * 4) {
        float4 dots, v[4];
        for (uint i = 0; i < 4; ++i) {
            const uint row = min(first + i, p.visible - 1);
            const ulong at = ulong(row) * stride + kv * 32 + lane;
            const float4 key = SELF && row == p.position ? own : keys[at];
            dots[i] = dot(q, key);
            v[i] = values[at];
        }
        // Rows past the end weigh nothing.
        const float4 s = select(simd_sum(dots) * p.scale, float4(-INFINITY), first + uint4(0, 1, 2, 3) >= p.visible);
        const float next = max(top, max(max(s.x, s.y), max(s.z, s.w)));
        const float carry = exp(top - next);
        const float4 w = exp(s - next);
        total = total * carry + (w.x + w.y + w.z + w.w);
        acc = acc * carry + w.x * v[0] + w.y * v[1] + w.z * v[2] + w.w * v[3];
        top = next;
    }
    part[sg][lane] = acc;
    if (lane == 0) stats[sg] = float2(top, total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
    float best = stats[0].x;
    for (uint i = 1; i < NU_COHERE_PARTS; ++i) best = max(best, stats[i].x);
    float sum = 0.0f;
    acc = float4(0.0f);
    for (uint i = 0; i < NU_COHERE_PARTS; ++i) {
        const float w = exp(stats[i].x - best);
        sum += w * stats[i].y;
        acc += w * part[i][lane];
    }
    out[head * 32 + lane] = acc / sum;
}
#define NU_COHERE_ATTEND_ARGS device const float *, device const float4 *, device const float2 *, device float4 *, device const float4 *, device float4 *, constant CohereAttendParams &, uint, uint, uint
template [[host_name("nu_cohere_attend_self")]] kernel void nu_cohere_attend_t<true>(NU_COHERE_ATTEND_ARGS);
template [[host_name("nu_cohere_attend_cross")]] kernel void nu_cohere_attend_t<false>(NU_COHERE_ATTEND_ARGS);

// `nu_embed` with the row read from ids[slot] on the device, clamped to the
// table.
struct CohereEmbedParams { uint columns; uint encoding; uint stride; uint rows; uint slot; };
kernel void nu_cohere_embed(device const uchar * weights [[buffer(0)]], device const uint * ids [[buffer(1)]],
                            device float4 * output [[buffer(2)]],
                            constant CohereEmbedParams & p [[buffer(7)]], uint segment [[thread_position_in_grid]]) {
    if (segment >= p.columns / 16) return;
    const uint row = min(ids[p.slot], p.rows - 1);
    float values[16];
    nu_segment(weights + ulong(row) * p.stride, p.encoding, segment, values);
    for (uint i = 0; i < 4; ++i) output[segment * 4 + i] = float4(values[4 * i], values[4 * i + 1], values[4 * i + 2], values[4 * i + 3]);
}
