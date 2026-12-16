// Hyper-connections (a gated multi-stream residual, `streams` slices of
// `width` per row) and the engram block that writes into it: the host side
// is ops/hyper.zig, the references `cpu.hyper` and `cpu.engram`.

// One 256-thread group per (stream, row): each stream's slice normalized
// on its own, then scaled by its slice of `weight` (`streams · width`).
// `output` may alias `input` exactly.
struct HyperNormParams { uint width, streams, rows, in_stride, out_stride; float eps; };
kernel void nu_hyper_norm(device const float * input [[buffer(0)]],
                          device const float * weight [[buffer(1)]],
                          device float * output [[buffer(2)]],
                          constant HyperNormParams & p [[buffer(7)]],
                          uint2 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    const uint c = gid.x, row = gid.y;
    device const float * x = input + ulong(row) * p.in_stride + ulong(c) * p.width;
    device float * y = output + ulong(row) * p.out_stride + ulong(c) * p.width;
    device const float * w = weight + ulong(c) * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += 256u) sum = fma(x[i], x[i], sum);
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += partial[i];
    const float scale = rsqrt(total / float(p.width) + p.eps);
    for (uint i = tid; i < p.width; i += 256u) y[i] = x[i] * scale * w[i];
}

// A read's mix-down activations, in place over `rows` rows of `stride`:
// the first `rank` become silu(x / streams); with `inject`, the next
// `streams` become alpha[row][c] = 2 σ(x / streams).
struct HyperGatesParams { uint rank, streams, rows, stride, inject; float inv_streams; };
kernel void nu_hyper_gates(device float * down [[buffer(0)]],
                           device float * alpha [[buffer(1)]],
                           constant HyperGatesParams & p [[buffer(7)]],
                           uint id [[thread_position_in_grid]]) {
    const uint per = p.rank + (p.inject != 0u ? p.streams : 0u);
    if (id >= per * p.rows) return;
    const uint row = id / per, i = id % per;
    device float * d = down + ulong(row) * p.stride;
    const float x = d[i] * p.inv_streams;
    if (i < p.rank) d[i] = nu_silu(x);
    else alpha[row * p.streams + (i - p.rank)] = 2.0f * nu_sigmoid(x);
}

// The read's layer input: out[row][i] = Σ_c σ(mix[row][c·width + i]) ·
// normalized[row][c·width + i] / streams.
struct HyperMixParams { uint width, streams, rows, stride, out_stride; float inv_streams; };
kernel void nu_hyper_mix(device const float * mix [[buffer(0)]],
                         device const float * normalized [[buffer(1)]],
                         device float * output [[buffer(2)]],
                         constant HyperMixParams & p [[buffer(7)]],
                         uint id [[thread_position_in_grid]]) {
    if (id >= p.width / 4u * p.rows) return;
    const uint row = id / (p.width / 4u), i = id % (p.width / 4u) * 4u;
    device const float * m = mix + ulong(row) * p.stride + i;
    device const float * h = normalized + ulong(row) * p.stride + i;
    float4 sum = 0.0f;
    for (uint c = 0; c < p.streams; ++c) sum += nu_sigmoid(nu_load4_t(m + c * p.width)) * nu_load4_t(h + c * p.width);
    *(device packed_float4 *)(output + ulong(row) * p.out_stride + i) = sum * p.inv_streams;
}

// The write: residual[row][c·width + i] += alpha[row·streams + c] · output[row][i].
struct HyperWriteParams { uint width, streams, rows, stride, out_stride; };
kernel void nu_hyper_write(device float * residual [[buffer(0)]],
                           device const float * output [[buffer(1)]],
                           device const float * alpha [[buffer(2)]],
                           constant HyperWriteParams & p [[buffer(7)]],
                           uint id [[thread_position_in_grid]]) {
    if (id >= p.width / 4u * p.rows) return;
    const uint row = id / (p.width / 4u), i = id % (p.width / 4u) * 4u;
    const float4 y = nu_load4_t(output + ulong(row) * p.out_stride + i);
    device float * h = residual + ulong(row) * p.stride + i;
    for (uint c = 0; c < p.streams; ++c) {
        device packed_float4 * at = (device packed_float4 *)(h + c * p.width);
        *at = float4(*at) + alpha[row * p.streams + c] * y;
    }
}

// The embedding replicated into every stream: residual[row][c·width + i] = x[row][i].
struct HyperExpandParams { uint width, streams, rows, stride, in_stride; };
kernel void nu_hyper_expand(device float * residual [[buffer(0)]],
                            device const float * x [[buffer(1)]],
                            constant HyperExpandParams & p [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    const uint row = id / p.width, i = id % p.width;
    const float v = x[ulong(row) * p.in_stride + i];
    device float * h = residual + ulong(row) * p.stride + i;
    for (uint c = 0; c < p.streams; ++c) h[c * p.width] = v;
}

// The engram's per-stream gate, one 256-thread group per (stream, row):
// s = query[c] · key[c] · scale, g = σ(sign(s) √max(|s|, 1e-6)), and
// gated[row][c·width + i] = g · value[row][i]. Query, key, and gated rows
// share `stride`.
struct EngramGateParams { uint width, streams, rows, stride, value_stride; float scale; };
kernel void nu_engram_gate(device const float * query [[buffer(0)]],
                           device const float * key [[buffer(1)]],
                           device const float * value [[buffer(2)]],
                           device float * gated [[buffer(3)]],
                           constant EngramGateParams & p [[buffer(7)]],
                           uint2 gid [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    const uint c = gid.x, row = gid.y;
    const ulong base = ulong(row) * p.stride + ulong(c) * p.width;
    float sum = 0.0f;
    for (uint i = tid; i < p.width; i += 256u) sum = fma(query[base + i], key[base + i], sum);
    sum = simd_sum(sum);
    if (lane == 0u) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < 8u; ++i) total += partial[i];
    const float s = total * p.scale;
    const float magnitude = sqrt(max(fabs(s), 1e-6f));
    const float g = nu_sigmoid(s < 0.0f ? -magnitude : magnitude);
    device const float * v = value + ulong(row) * p.value_stride;
    for (uint i = tid; i < p.width; i += 256u) gated[base + i] = g * v[i];
}

// The engram's dilated causal conv and its residual add, one thread per
// channel walking the rows in order: row t's tap j reads the input
// (taps − 1 − j)·dilation rows back, from the chunk or, before it, from
// `history` (`[channel][history]`, oldest first); then
// residual[t] += gated[t] + silu(sum), and the history keeps the newest
// `history` inputs. `weights` is `[channel][tap]`, oldest tap first.
struct EngramConvParams { uint channels, rows, stride, taps, dilation, history; };
kernel void nu_engram_conv(device const float * conv_in [[buffer(0)]],
                           device const float * gated [[buffer(1)]],
                           device float * residual [[buffer(2)]],
                           device float * history [[buffer(3)]],
                           device const float * weights [[buffer(4)]],
                           constant EngramConvParams & p [[buffer(7)]],
                           uint ch [[thread_position_in_grid]]) {
    if (ch >= p.channels) return;
    device float * h = history + ulong(ch) * p.history;
    device const float * w = weights + ulong(ch) * p.taps;
    for (uint t = 0; t < p.rows; ++t) {
        float sum = 0.0f;
        for (uint tap = 0; tap < p.taps; ++tap) {
            const uint back = (p.taps - 1u - tap) * p.dilation;
            const float x = back <= t ? conv_in[ulong(t - back) * p.stride + ch] : h[p.history - (back - t)];
            sum = fma(w[tap], x, sum);
        }
        const ulong at = ulong(t) * p.stride + ch;
        residual[at] += gated[at] + nu_silu(sum);
    }
    if (p.rows >= p.history) {
        for (uint j = 0; j < p.history; ++j) h[j] = conv_in[ulong(p.rows - p.history + j) * p.stride + ch];
    } else {
        for (uint j = 0; j + p.rows < p.history; ++j) h[j] = h[j + p.rows];
        for (uint j = 0; j < p.rows; ++j) h[p.history - p.rows + j] = conv_in[ulong(j) * p.stride + ch];
    }
}
