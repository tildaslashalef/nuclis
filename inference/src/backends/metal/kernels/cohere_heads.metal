// Cohere Transcribe's boundary head (audio/cohere_heads.zig) between its
// products, which run on the F32 tile. Rows are packed, widths multiples of
// 4, and every buffer float4-aligned.

// One-group GroupNorm's statistics in two passes, so that no F32 sum runs
// over more than a few hundred values: each row's mean and its sum of squared
// deviations from it, one SIMD group a row; then, in one SIMD group, the mean
// over every row and 1 / √(variance + eps), the biased variance.
struct CohereMomentsParams { uint width; uint rows; float eps; };
kernel void nu_cohere_row_moments(device const float4 * x [[buffer(0)]], device float2 * moments [[buffer(1)]],
                                  constant CohereMomentsParams & p [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows || sg != 0) return;
    const uint w = p.width / 4;
    device const float4 * from = x + ulong(row) * w;
    float4 sum = 0.0f;
    for (uint i = lane; i < w; i += 32) sum += from[i];
    const float mean = simd_sum(sum.x + sum.y + sum.z + sum.w) / float(p.width);
    float squares = 0.0f;
    for (uint i = lane; i < w; i += 32) {
        const float4 d = from[i] - mean;
        squares += dot(d, d);
    }
    squares = simd_sum(squares);
    if (lane == 0) moments[row] = float2(mean, squares);
}
kernel void nu_cohere_moments(device const float2 * moments [[buffer(0)]], device float2 * out [[buffer(1)]],
                              constant CohereMomentsParams & p [[buffer(7)]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
    if (sg != 0) return;
    float sum = 0.0f;
    for (uint r = lane; r < p.rows; r += 32) sum += moments[r].x;
    const float mean = simd_sum(sum) / float(p.rows);
    float squares = 0.0f;
    for (uint r = lane; r < p.rows; r += 32) {
        const float d = moments[r].x - mean;
        squares += moments[r].y + float(p.width) * d * d;
    }
    const float variance = simd_sum(squares) / (float(p.rows) * float(p.width));
    if (lane == 0) out[0] = float2(mean, 1.0f / sqrt(variance + p.eps));
}

// `cohere_heads.gather`: the rows a centred convolution of `taps` taps
// multiplies, out[t][c · taps + j] = x[t + (j − taps/2) · dilation][c], zeros
// past either end. The second form reads x through its GroupNorm, `stats`
// the mean and scale of `nu_cohere_moments`.
struct CohereGatherParams { uint inputs; uint frames; uint taps; uint dilation; };
kernel void nu_cohere_gather(device const float * x [[buffer(0)]], device float * out [[buffer(1)]],
                             constant CohereGatherParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.inputs * p.frames) return;
    const uint t = id / p.inputs, c = id % p.inputs;
    for (uint j = 0; j < p.taps; ++j) {
        const uint y = t + j * p.dilation - p.taps / 2 * p.dilation;
        out[ulong(id) * p.taps + j] = y < p.frames ? x[ulong(y) * p.inputs + c] : 0.0f;
    }
}
kernel void nu_cohere_norm_gather(device const float * x [[buffer(0)]], device const float * weight [[buffer(1)]],
                                  device const float * bias [[buffer(2)]], device const float2 * stats [[buffer(3)]],
                                  device float * out [[buffer(4)]],
                                  constant CohereGatherParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.inputs * p.frames) return;
    const uint t = id / p.inputs, c = id % p.inputs;
    const float mean = stats[0].x, scale = stats[0].y * weight[c], shift = bias[c];
    for (uint j = 0; j < p.taps; ++j) {
        const uint y = t + j * p.dilation - p.taps / 2 * p.dilation;
        out[ulong(id) * p.taps + j] = y < p.frames ? (x[ulong(y) * p.inputs + c] - mean) * scale + shift : 0.0f;
    }
}

// The boundary head's input: x[t][i] += x_bias[i] + (rows[t / factor][i] +
// rows_bias[i]) + subframes[t % factor][i].
struct CohereSubframesParams { uint width; uint frames; uint factor; };
kernel void nu_cohere_subframes(device float4 * x [[buffer(0)]], device const float4 * x_bias [[buffer(1)]],
                                device const float4 * rows [[buffer(2)]], device const float4 * rows_bias [[buffer(3)]],
                                device const float4 * subframes [[buffer(4)]],
                                constant CohereSubframesParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint w = p.width / 4;
    if (id >= w * p.frames) return;
    const uint t = id / w, i = id % w;
    x[id] = (x[id] + x_bias[i]) + ((rows[ulong(t / p.factor) * w + i] + rows_bias[i]) + subframes[(t % p.factor) * w + i]);
}

// x[r][i] = gelu_erf(x[r][i] + bias[i]), the GELU of `nu_gelu_erf_inplace`.
kernel void nu_cohere_bias_gelu(device float * x [[buffer(0)]], device const float * bias [[buffer(1)]],
                                constant CohereRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    const float v = x[id] + bias[id % p.width];
    x[id] = 0.5f * v * (1.0f + nu_erf(v * 0.7071067811865476f));
}

// out[r][o] = weight[o] · x[r] + bias[o], for the few outputs a tile would
// leave idle.
struct CohereClassifyParams { uint width; uint rows; uint outputs; };
kernel void nu_cohere_classify(device const float4 * x [[buffer(0)]], device const float4 * weight [[buffer(1)]],
                               device const float * bias [[buffer(2)]], device float * out [[buffer(3)]],
                               constant CohereClassifyParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.rows * p.outputs) return;
    const uint w = p.width / 4, r = id / p.outputs, o = id % p.outputs;
    device const float4 * from = x + ulong(r) * w;
    float4 acc = 0.0f;
    for (uint i = 0; i < w; ++i) acc = fma(from[i], weight[o * w + i], acc);
    out[id] = acc.x + acc.y + acc.z + acc.w + bias[o];
}
