// ---------------------------------------------------------------------------
// Scalar-gated DeltaNet: one SIMD group per (value head, value coordinate).
// State is [value_head][value_coordinate][key_coordinate], updated in place.
// Input layout: [Q: qheads*keys | K: qheads*keys | V: vheads*values].
// Value head h reads Q/K head h % qheads (tiled), or h / group when group
// is nonzero (grouped: each Q/K head over `group` consecutive value heads).
struct DeltaParams { uint qheads; uint vheads; uint keys; uint values; float scale; uint group; };
kernel void nu_delta(device float * state [[buffer(0)]],
                     device const float * input [[buffer(1)]],
                     device const float * decay_log [[buffer(2)]],
                     device const float * beta_gate [[buffer(3)]],
                     device float * output [[buffer(4)]],
                     constant DeltaParams & p [[buffer(7)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / p.values, value = row % p.values, kh = p.group ? head / p.group : head % p.qheads;
    uint qsize = p.qheads * p.keys;
    float decay = exp(decay_log[head]);
    float beta = beta_gate[head];
    float prediction = 0;
    for (uint k = lane; k < p.keys; k += 32) prediction += (state[row*p.keys+k]*decay) * input[qsize + kh*p.keys + k];
    prediction = simd_sum(prediction);
    float correction = beta * (input[2*qsize + head*p.values + value] - prediction);
    float result = 0;
    for (uint k = lane; k < p.keys; k += 32) {
        float next = state[row*p.keys+k]*decay + input[qsize + kh*p.keys + k]*correction;
        state[row*p.keys+k] = next;
        result += next * input[kh*p.keys + k];
    }
    result = simd_sum(result) * p.scale;
    if (lane == 0) output[row] = result;
}

// A verify batch's DeltaNet rows, token by token: nu_delta's arithmetic with
// the state row in registers, read once and never written. Each row t also
// writes a replay tape that nu_delta_replay applies to the accepted prefix:
// row t's normalized key per Q/K head and decay per value head at
// tape[t·key_stride], its correction per (value head, value) at
// tape[corr_offset + t·vheads·values]. keys is a multiple of 32, at most 128.
// Value head h reads Q/K head h % qheads, or h / group, as in nu_delta.
struct DeltaRowsParams { uint qheads; uint vheads; uint keys; uint values; uint count; uint in_stride; uint gate_stride; uint out_stride; uint key_stride; uint corr_offset; float scale; uint group; };
#define NU_DELTA_LANE_KEYS 4
kernel void nu_delta_rows(device const float * state [[buffer(0)]],
                          device const float * input [[buffer(1)]],
                          device const float * decay_log [[buffer(2)]],
                          device const float * beta_gate [[buffer(3)]],
                          device float * output [[buffer(4)]],
                          device float * tape [[buffer(5)]],
                          constant DeltaRowsParams & p [[buffer(7)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / p.values, value = row % p.values, kh = p.group ? head / p.group : head % p.qheads;
    uint qsize = p.qheads * p.keys, n = p.keys / 32;
    float s[NU_DELTA_LANE_KEYS];
    for (uint i = 0; i < n; ++i) s[i] = state[row*p.keys + lane + 32*i];
    for (uint t = 0; t < p.count; ++t) {
        device const float * in = input + ulong(t) * p.in_stride;
        device float * keys = tape + ulong(t) * p.key_stride;
        float decay = exp(decay_log[t*p.gate_stride + head]);
        float beta = beta_gate[t*p.gate_stride + head];
        float prediction = 0;
        for (uint i = 0; i < n; ++i) prediction += (s[i]*decay) * in[qsize + kh*p.keys + lane + 32*i];
        prediction = simd_sum(prediction);
        float correction = beta * (in[2*qsize + head*p.values + value] - prediction);
        float result = 0;
        for (uint i = 0; i < n; ++i) {
            float next = s[i]*decay + in[qsize + kh*p.keys + lane + 32*i]*correction;
            s[i] = next;
            result += next * in[kh*p.keys + lane + 32*i];
        }
        result = simd_sum(result) * p.scale;
        if (lane == 0) {
            output[ulong(t)*p.out_stride + row] = result;
            tape[p.corr_offset + ulong(t)*p.vheads*p.values + row] = correction;
        }
        // Value row 0 of the first qheads value heads owns the shared keys.
        if (value == 0) {
            if (head < p.qheads) for (uint i = 0; i < n; ++i) keys[head*p.keys + lane + 32*i] = in[qsize + head*p.keys + lane + 32*i];
            if (lane == 0) keys[qsize + head] = decay;
        }
    }
}

// Applies the first `count` rows of a nu_delta_rows tape to the state:
// nu_delta's update with the recorded decay, key, and correction, so the
// state equals `count` decode steps. One SIMD group per (value head, value).
struct DeltaReplayParams { uint qheads; uint vheads; uint keys; uint values; uint count; uint key_stride; uint corr_offset; uint group; };
kernel void nu_delta_replay(device float * state [[buffer(0)]],
                            device const float * tape [[buffer(1)]],
                            constant DeltaReplayParams & p [[buffer(7)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint head = row / p.values, kh = p.group ? head / p.group : head % p.qheads;
    uint qsize = p.qheads * p.keys, n = p.keys / 32;
    float s[NU_DELTA_LANE_KEYS];
    for (uint i = 0; i < n; ++i) s[i] = state[row*p.keys + lane + 32*i];
    for (uint t = 0; t < p.count; ++t) {
        device const float * keys = tape + ulong(t) * p.key_stride;
        float decay = keys[qsize + head];
        float correction = tape[p.corr_offset + ulong(t)*p.vheads*p.values + row];
        for (uint i = 0; i < n; ++i) s[i] = s[i]*decay + keys[kh*p.keys + lane + 32*i]*correction;
    }
    for (uint i = 0; i < n; ++i) state[row*p.keys + lane + 32*i] = s[i];
}

// Depthwise causal convolution with in-place history shift, then silu(out)
// with `silu`; one thread per channel.
struct ConvParams { uint channels; uint taps; uint silu; };
kernel void nu_convolution(device float * history [[buffer(0)]],
                           device const float * input [[buffer(1)]],
                           device const float * weights [[buffer(2)]],
                           device float * output [[buffer(3)]],
                           constant ConvParams & p [[buffer(7)]],
                           uint channel [[thread_position_in_grid]]) {
    if (channel >= p.channels) return;
    uint taps = p.taps;
    float sum = input[channel] * weights[channel*taps + taps-1];
    for (uint tap = 0; tap+1 < taps; ++tap) sum += history[channel*(taps-1)+tap] * weights[channel*taps+tap];
    output[channel] = p.silu != 0u ? nu_silu(sum) : sum;
    for (uint tap = 0; tap+2 < taps; ++tap) history[channel*(taps-1)+tap] = history[channel*(taps-1)+tap+1];
    if (taps > 1) history[channel*(taps-1)+taps-2] = input[channel];
}

// Causal convolution over a chunk of `rows` token rows (stride `stride`):
// out[t][c] = Σ_tap w[c][tap] · in(t − (taps−1) + tap), where inputs before the
// chunk come from `history` (oldest first). The summation order matches
// nu_convolution exactly (current input first, then the older taps), so a
// chunk equals the sequential steps bit for bit. A thread owns one channel
// over 16 rows: with 4 taps it keeps the weights and the last three inputs
// in registers. With `silu` the output is silu(out).
// `nu_convolution_history` then shifts the last taps−1 inputs into the
// history, one thread per channel.
struct ConvRowsParams { uint channels; uint taps; uint rows; uint stride; uint silu; };
inline float nu_conv_input(device const float * history, device const float * input, uint c, int s, uint taps, uint stride) {
    return s < 0 ? history[c * (taps - 1) + uint(int(taps - 1) + s)] : input[ulong(uint(s)) * stride + c];
}
kernel void nu_convolution_rows(device const float * history [[buffer(0)]],
                                device const float * input [[buffer(1)]],
                                device const float * weights [[buffer(2)]],
                                device float * output [[buffer(3)]],
                                constant ConvRowsParams & p [[buffer(7)]],
                                uint2 gid [[threadgroup_position_in_grid]],
                                uint2 local [[thread_position_in_threadgroup]]) {
    const uint c = gid.x * 256u + local.x, taps = p.taps;
    if (c >= p.channels) return;
    const uint t0 = gid.y * 16u, t_end = min(t0 + 16u, p.rows);
    device const float * wc = weights + ulong(c) * taps;
    if (taps == 4u) {
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float h0 = nu_conv_input(history, input, c, int(t0) - 3, 4u, p.stride);
        float h1 = nu_conv_input(history, input, c, int(t0) - 2, 4u, p.stride);
        float h2 = nu_conv_input(history, input, c, int(t0) - 1, 4u, p.stride);
        for (uint t = t0; t < t_end; ++t) {
            const float x = input[ulong(t) * p.stride + c];
            float sum = x * w3;
            sum += h0 * w0;
            sum += h1 * w1;
            sum += h2 * w2;
            output[ulong(t) * p.stride + c] = p.silu != 0u ? nu_silu(sum) : sum;
            h0 = h1; h1 = h2; h2 = x;
        }
        return;
    }
    for (uint t = t0; t < t_end; ++t) {
        float sum = input[ulong(t) * p.stride + c] * wc[taps - 1];
        for (uint tap = 0; tap + 1 < taps; ++tap) sum += nu_conv_input(history, input, c, int(t) - int(taps - 1) + int(tap), taps, p.stride) * wc[tap];
        output[ulong(t) * p.stride + c] = p.silu != 0u ? nu_silu(sum) : sum;
    }
}
kernel void nu_convolution_history(device float * history [[buffer(0)]],
                                   device const float * input [[buffer(1)]],
                                   constant ConvRowsParams & p [[buffer(7)]],
                                   uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    uint n = p.taps - 1;
    float next[31];
    for (uint j = 0; j < n; ++j) next[j] = nu_conv_input(history, input, c, int(p.rows) - int(n) + int(j), p.taps, p.stride);
    for (uint j = 0; j < n; ++j) history[c * n + j] = next[j];
}
// Batched `nu_convolution_history` across `layers` uniform-stride histories
// and tape slices: 2-D grid `(ceil(channels / 256), layers)` replaces 48
// per-application replay dispatches with 1.
struct ConvHistoryBatchParams { uint channels, taps, rows, stride, layers, history_layer_stride, tape_layer_stride; };
kernel void nu_convolution_history_batch(device float * history_base [[buffer(0)]],
                                         device const float * tape_base [[buffer(1)]],
                                         constant ConvHistoryBatchParams & p [[buffer(7)]],
                                         uint2 gid [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const uint c = gid.x * 256u + tid;
    const uint layer = gid.y;
    if (c >= p.channels || layer >= p.layers) return;
    device float * history = history_base + ulong(layer) * p.history_layer_stride;
    device const float * input = tape_base + ulong(layer) * p.tape_layer_stride;
    const uint n = p.taps - 1u;
    float next[31];
    for (uint j = 0u; j < n; ++j) next[j] = nu_conv_input(history, input, c, int(p.rows) - int(n) + int(j), p.taps, p.stride);
    for (uint j = 0u; j < n; ++j) history[c * n + j] = next[j];
}


// The short convolution with its own residual (`cpu.recurrent.shortConvolution`)
// over `rows` token rows: out = (x + conv(x) + dyn(x)) / root, `conv` the
// static taps as `nu_convolution_rows`, `dyn` (DYN only) the per-head taps
// `dynamic[row][head][lag]` over the same window (lag 0 the current input;
// a channel's head is c / (channels / heads)), and `root` = √(taps + 1), or
// √(2·taps + 1) with dynamic taps. Reads `history` as the pre-chunk inputs
// and leaves it: `nu_convolution_history` advances it. 2-D grid
// `(ceil(channels / 256), ceil(rows / 16))`: each thread owns one channel
// across up to 16 consecutive rows, holding the 4 static weights and 3-tap
// sliding window in registers when `taps == 4` (4× fewer input loads, 16×
// fewer weight loads, bit-identical summation order).
struct ShortConvParams { uint channels; uint taps; uint rows; uint stride; uint out_stride; uint heads; uint dyn_stride; float root; uint tape_stride; };
template <bool DYN>
kernel void nu_short_convolution_t(device const float * history [[buffer(0)]],
                                   device const float * input [[buffer(1)]],
                                   device const float * weights [[buffer(2)]],
                                   device float * output [[buffer(3)]],
                                   device const float * dynamic [[buffer(4)]],
                                   device float * tape [[buffer(5)]],
                                   constant ShortConvParams & p [[buffer(7)]],
                                   uint2 gid [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const uint c = gid.x * 256u + tid;
    if (c >= p.channels) return;
    const uint t0 = gid.y * 16u;
    const uint t_end = min(t0 + 16u, p.rows);
    const uint taps = p.taps;
    if (taps == 4u) {
        device const float * wc = weights + ulong(c) * 4u;
        const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
        float h0 = nu_conv_input(history, input, c, int(t0) - 3, 4u, p.stride);
        float h1 = nu_conv_input(history, input, c, int(t0) - 2, 4u, p.stride);
        float h2 = nu_conv_input(history, input, c, int(t0) - 1, 4u, p.stride);
        const uint head_off = DYN ? (c / (p.channels / p.heads)) * 4u : 0u;
        for (uint t = t0; t < t_end; ++t) {
            const float x = input[ulong(t) * p.stride + c];
            if (p.tape_stride != 0u) tape[ulong(t) * p.tape_stride + c] = x;
            float conv = x * w3;
            conv += h0 * w0;
            conv += h1 * w1;
            conv += h2 * w2;
            float sum = x + conv;
            if constexpr (DYN) {
                device const float * d = dynamic + ulong(t) * p.dyn_stride + head_off;
                float extra = x * d[0];
                extra += h2 * d[1];
                extra += h1 * d[2];
                extra += h0 * d[3];
                sum += extra;
            }
            output[ulong(t) * p.out_stride + c] = sum / p.root;
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
        return;
    }
    const uint head_off = DYN ? (c / (p.channels / p.heads)) * taps : 0u;
    for (uint t = t0; t < t_end; ++t) {
        const float x = input[ulong(t) * p.stride + c];
        if (p.tape_stride != 0u) tape[ulong(t) * p.tape_stride + c] = x;
        float conv = x * weights[ulong(c) * taps + taps - 1u];
        for (uint tap = 0; tap + 1u < taps; ++tap) conv += nu_conv_input(history, input, c, int(t) - int(taps - 1u) + int(tap), taps, p.stride) * weights[ulong(c) * taps + tap];
        float sum = x + conv;
        if constexpr (DYN) {
            device const float * d = dynamic + ulong(t) * p.dyn_stride + head_off;
            float extra = x * d[0];
            for (uint lag = 1u; lag < taps; ++lag) extra += nu_conv_input(history, input, c, int(t) - int(lag), taps, p.stride) * d[lag];
            sum += extra;
        }
        output[ulong(t) * p.out_stride + c] = sum / p.root;
    }
}
template [[host_name("nu_short_convolution")]] kernel void nu_short_convolution_t<false>(device const float *, device const float *, device const float *, device float *, device const float *, device float *, constant ShortConvParams &, uint2, uint);
template [[host_name("nu_short_convolution_dynamic")]] kernel void nu_short_convolution_t<true>(device const float *, device const float *, device const float *, device float *, device const float *, device float *, constant ShortConvParams &, uint2, uint);

// Single-token fused K/V post-projection: shortConvolution + in-place history
// shift + l2Clip (K) / unweighted rmsNorm (V) + direct store to F32 or F16
// cache slots, in one dispatch of `2 * kv_heads` SIMD groups (32 threads/head,
// `head_size <= 256`, multiple of 32). K and V histories, inputs, static conv
// weights, and (when DYN) dynamic taps are each contiguous [K; V].
struct KvConvNormParams { uint kv_heads; uint head_size; uint taps; float root; float qk_clip; float eps; };
template <bool DYN, typename KV>
kernel void nu_kv_conv_norm_store_t(device float * history_kv [[buffer(0)]],
                                    device const float * proj_kv [[buffer(1)]],
                                    device const float * conv_w_kv [[buffer(2)]],
                                    device KV * k_slot [[buffer(3)]],
                                    device KV * v_slot [[buffer(4)]],
                                    device const float * dynamic_kv [[buffer(5)]],
                                    constant KvConvNormParams & p [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const bool is_v = group >= p.kv_heads;
    const uint h = is_v ? (group - p.kv_heads) : group;
    const uint kw = p.kv_heads * p.head_size;
    const uint taps = p.taps, n = taps - 1u;
    const uint iters = p.head_size / 32u;
    float vals[8];
    float squares = 0.0f;
    device const float * d = DYN ? (dynamic_kv + (is_v ? p.kv_heads : 0u) * taps + h * taps) : nullptr;
    for (uint j = 0; j < iters; ++j) {
        const uint hc = h * p.head_size + lane + 32u * j;
        const uint c = (is_v ? kw : 0u) + hc;
        const float x = proj_kv[c];
        float conv = x * conv_w_kv[c * taps + n];
        for (uint tap = 0; tap < n; ++tap) conv += history_kv[c * n + tap] * conv_w_kv[c * taps + tap];
        float sum = x + conv;
        if constexpr (DYN) {
            float extra = x * d[0];
            for (uint lag = 1u; lag < taps; ++lag) extra += history_kv[c * n + (n - lag)] * d[lag];
            sum += extra;
        }
        for (uint tap = 0; tap + 1u < n; ++tap) history_kv[c * n + tap] = history_kv[c * n + tap + 1u];
        if (n > 0u) history_kv[c * n + n - 1u] = x;
        const float v = sum / p.root;
        vals[j] = v;
        squares += v * v;
    }
    const float ss = simd_sum(squares);
    const float factor = is_v
        ? rsqrt(ss / float(p.head_size) + p.eps)
        : min(1.0f, p.qk_clip / (sqrt(ss) + 1e-6f));
    device KV * dst = is_v ? v_slot : k_slot;
    for (uint j = 0; j < iters; ++j) {
        const uint hc = h * p.head_size + lane + 32u * j;
        dst[hc] = KV(vals[j] * factor);
    }
}
#define NU_KV_CONV_ARGS device float *, device const float *, device const float *, device float *, device float *, device const float *, constant KvConvNormParams &, uint, uint
#define NU_KV_CONV_H_ARGS device float *, device const float *, device const float *, device half *, device half *, device const float *, constant KvConvNormParams &, uint, uint
template [[host_name("nu_kv_conv_norm_store_f32")]] kernel void nu_kv_conv_norm_store_t<false, float>(NU_KV_CONV_ARGS);
template [[host_name("nu_kv_conv_norm_store_f16")]] kernel void nu_kv_conv_norm_store_t<false, half>(NU_KV_CONV_H_ARGS);
template [[host_name("nu_kv_conv_norm_store_dyn_f32")]] kernel void nu_kv_conv_norm_store_t<true, float>(NU_KV_CONV_ARGS);
template [[host_name("nu_kv_conv_norm_store_dyn_f16")]] kernel void nu_kv_conv_norm_store_t<true, half>(NU_KV_CONV_H_ARGS);

// Single-token static shortConvolution + in-place history shift + residual
// update: when `save_state != 0`, copies `cur` to `state_slot` and sets
// `cur = out`; otherwise `cur += out`.
struct ShortConvStepResParams { uint channels; uint taps; uint save_state; float root; };
kernel void nu_short_conv_step_res(device float * history [[buffer(0)]],
                                   device const float * input [[buffer(1)]],
                                   device const float * weights [[buffer(2)]],
                                   device float * cur [[buffer(3)]],
                                   device float * state_slot [[buffer(4)]],
                                   constant ShortConvStepResParams & p [[buffer(7)]],
                                   uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    const uint taps = p.taps, n = taps - 1u;
    const float x = input[c];
    float conv = x * weights[c * taps + n];
    for (uint tap = 0; tap < n; ++tap) conv += history[c * n + tap] * weights[c * taps + tap];
    for (uint tap = 0; tap + 1u < n; ++tap) history[c * n + tap] = history[c * n + tap + 1u];
    if (n > 0u) history[c * n + n - 1u] = x;
    const float out = (x + conv) / p.root;
    if (p.save_state != 0u) {
        state_slot[c] = cur[c];
        cur[c] = out;
    } else {
        cur[c] += out;
    }
}
