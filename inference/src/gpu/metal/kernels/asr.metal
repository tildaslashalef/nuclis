// Nemotron 3.5 ASR's encoder and joint (audio/nemotron_encoder.zig,
// nemotron_rnnt.zig): the subsampling's causal stride-2 convolutions, the
// row shifts that keep a stream's caches, the chunk-masked relative
// attention over cached keys, the convolution module's GLU and depthwise
// convolution, and the joint's input. Each mirrors a CPU function named in
// its comment.

// Output (t, f, c) of a 3×3 stride-2 convolution padded by `pad` before both
// axes: 2 for `nemotron_encoder.conv2d`, causal, 1 for
// `cohere_encoder.subsample`, centred. It reads input rows `2t − pad …
// 2t − pad + 2` (row y at `y − first`, rows outside [0, count) zero) and the
// like columns; `in_channels` is 1 (the stem) or `channels` (depthwise). Bias
// added; then nothing (`activation` 0), ReLU (1) or SiLU (2).
struct AsrConvParams { uint rows; uint next; uint first; uint count; uint width_in; uint width_out; uint channels; uint in_channels; uint activation; uint pad; };
kernel void nu_asr_conv2d(device const float * input [[buffer(0)]],
                          device const float * weight [[buffer(1)]],
                          device const float * bias [[buffer(2)]],
                          device float * out [[buffer(3)]],
                          constant AsrConvParams & p [[buffer(7)]],
                          uint id [[thread_position_in_grid]]) {
    if (id >= p.rows * p.width_out * p.channels) return;
    const uint c = id % p.channels;
    const uint f = (id / p.channels) % p.width_out;
    const uint t = p.next + id / (p.channels * p.width_out);
    const uint in_row = p.width_in * p.in_channels;
    float acc = 0.0f;
    for (uint kh = 0; kh < 3; ++kh) {
        const int y = int(2 * t + kh) - int(p.pad);
        if (y < 0 || uint(y) >= p.count) continue;
        device const float * row = input + ulong(uint(y) - p.first) * in_row;
        for (uint kw = 0; kw < 3; ++kw) {
            const int x = int(2 * f + kw) - int(p.pad);
            if (x < 0 || uint(x) >= p.width_in) continue;
            const float v = p.in_channels == 1 ? row[x] : row[uint(x) * p.channels + c];
            acc = fma(weight[(c * 3 + kh) * 3 + kw], v, acc);
        }
    }
    const float o = acc + bias[c];
    out[id] = p.activation == 1 ? max(o, 0.0f) : p.activation == 2 ? nu_silu(o) : o;
}

// x[row][i] = max(x[row][i] + bias[i], 0) over `rows` rows of `width`.
struct AsrRowsParams { uint width; uint rows; };
kernel void nu_asr_bias_relu(device float * x [[buffer(0)]], device const float * bias [[buffer(1)]],
                             constant AsrRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    x[id] = max(x[id] + bias[id % p.width], 0.0f);
}

// Per plane, rows `from … from + keep − 1` move to rows `0 … keep − 1`. One
// thread per (plane, column) copies its column in increasing row order,
// so a move toward the start never overwrites a row it has yet to read.
struct AsrShiftParams { uint width; uint keep; uint from; uint planes; uint plane_stride; };
kernel void nu_asr_shift(device float * x [[buffer(0)]],
                         constant AsrShiftParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.planes * p.width) return;
    device float * plane = x + ulong(id / p.width) * p.plane_stride + id % p.width;
    for (uint i = 0; i < p.keep; ++i) plane[ulong(i) * p.width] = plane[ulong(p.from + i) * p.width];
}

// `nemotron_encoder.attention`: one SIMD group per (query, head), 4 of the
// 128 dimensions a lane. Query i is row `first + i`; key slot j is row
// `first − held + j` (the cache's `held` rows, then the chunk's). Query a
// sees rows of chunks ⌊a/chunk⌋ − reach … ⌊a/chunk⌋, scored
// ((q + u)·k + (q + v)·relk[a − b + offset]) · scale, softmaxed online.
struct AsrAttentionParams { uint rows; uint held; uint first; uint chunk; uint reach; uint width; uint offset; float scale; };
kernel void nu_asr_attention(device const float * q [[buffer(0)]],
                             device const float * k [[buffer(1)]],
                             device const float * v [[buffer(2)]],
                             device const float * relk [[buffer(3)]],
                             device const float * bias_u [[buffer(4)]],
                             device const float * bias_v [[buffer(5)]],
                             device float * out [[buffer(6)]],
                             constant AsrAttentionParams & p [[buffer(7)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = p.width / 128;
    const uint i = group / heads, head = group % heads;
    if (i >= p.rows) return;
    const uint base = head * 128 + lane * 4;
    const float4 qi = ((device const float4 *)(q + ulong(i) * p.width + base))[0];
    const float4 qu = qi + ((device const float4 *)(bias_u + base))[0];
    const float4 qv = qi + ((device const float4 *)(bias_v + base))[0];
    const uint a = p.first + i;
    const uint key_first = p.first - p.held;
    const uint own = a / p.chunk;
    const uint lo = max(key_first, (own >= p.reach ? own - p.reach : 0) * p.chunk);
    const uint hi = min(key_first + p.held + p.rows, (own + 1) * p.chunk);
    float top = -INFINITY, total = 0.0f;
    float4 acc = float4(0.0f);
    for (uint b = lo; b < hi; ++b) {
        const ulong slot = ulong(b - key_first) * p.width + base;
        const float4 kj = ((device const float4 *)(k + slot))[0];
        const float4 rj = ((device const float4 *)(relk + ulong(a + p.offset - b) * p.width + base))[0];
        const float s = simd_sum(dot(qu, kj) + dot(qv, rj)) * p.scale;
        const float next = max(top, s);
        const float carry = exp(top - next), w = exp(s - next);
        total = total * carry + w;
        acc = acc * carry + w * ((device const float4 *)(v + slot))[0];
        top = next;
    }
    ((device float4 *)(out + ulong(i) * p.width + base))[0] = acc / total;
}

// `nemotron_encoder.glu`: out[r][c] = wide[r][c] · σ(wide[r][width + c]).
kernel void nu_asr_glu(device const float * wide [[buffer(0)]], device float * out [[buffer(1)]],
                       constant AsrRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    device const float * r = wide + ulong(id / p.width) * 2 * p.width;
    const uint c = id % p.width;
    out[id] = r[c] * nu_sigmoid(r[p.width + c]);
}

// `nemotron_encoder.depthwise`: out[t][c] = Σ_tap w[c][tap] · rows[t + tap][c],
// `rows` holding `kernel − 1` earlier rows before the `rows` new ones.
struct AsrDepthwiseParams { uint width; uint rows; uint kernel_size; };
kernel void nu_asr_depthwise(device const float * rows [[buffer(0)]], device const float * weight [[buffer(1)]],
                             device float * out [[buffer(2)]],
                             constant AsrDepthwiseParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    const uint t = id / p.width, c = id % p.width;
    float acc = 0.0f;
    for (uint tap = 0; tap < p.kernel_size; ++tap) acc = fma(weight[c * p.kernel_size + tap], rows[ulong(t + tap) * p.width + c], acc);
    out[id] = acc;
}

// `nemotron_rnnt.jointInput` per row: out[r][c] = max(e[r][c] + g[c], 0).
kernel void nu_asr_joint(device const float * e [[buffer(0)]], device const float * g [[buffer(1)]],
                         device float * out [[buffer(2)]],
                         constant AsrRowsParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id >= p.width * p.rows) return;
    out[id] = max(e[id] + g[id % p.width], 0.0f);
}

// x[i] += factor · y[i]: the macaron feed-forward's half step.
struct AsrScaleParams { uint count; float factor; };
kernel void nu_asr_add_scaled(device float * x [[buffer(0)]], device const float * y [[buffer(1)]],
                              constant AsrScaleParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    if (id < p.count) x[id] = fma(p.factor, y[id], x[id]);
}

// The subsampling's flatten: `rows` rows of `[column][channel]` become
// `[channel][column]`, the order `nemotron_encoder.Weights.linear` reads.
struct AsrFlattenParams { uint rows; uint columns; uint channels; };
kernel void nu_asr_flatten(device const float * x [[buffer(0)]], device float * out [[buffer(1)]],
                           constant AsrFlattenParams & p [[buffer(7)]], uint id [[thread_position_in_grid]]) {
    const uint width = p.columns * p.channels;
    if (id >= p.rows * width) return;
    const uint t = id / width, c = (id % width) / p.columns, f = id % p.columns;
    out[id] = x[ulong(t) * width + f * p.channels + c];
}

// `nemotron_encoder.layerNorm` followed by `silu`, in one pass over `rows`
// rows of `width`: exact match to `nu_layernorm` then `nu_silu_inplace`.
// One 256-thread group per row; `output` may alias `input` exactly.
kernel void nu_asr_layernorm_silu(device const float * input [[buffer(0)]],
                                  device const float * weight [[buffer(1)]],
                                  device const float * bias [[buffer(2)]],
                                  device float * output [[buffer(3)]],
                                  constant LayerNormParams & p [[buffer(7)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8];
    device const float * x = input + ulong(row) * p.in_stride;
    float sum = 0;
    for (uint i = tid; i < p.width; i += 256) sum += x[i];
    sum = simd_sum(sum);
    if (lane == 0) partial[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < 8; ++i) total += partial[i];
    const float mean = total / float(p.width);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sq = 0;
    for (uint i = tid; i < p.width; i += 256) { float d = x[i] - mean; sq += d * d; }
    sq = simd_sum(sq);
    if (lane == 0) partial[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float variance = 0;
    for (uint i = 0; i < 8; ++i) variance += partial[i];
    const float scale = rsqrt(variance / float(p.width) + p.eps);
    device float * y = output + ulong(row) * p.out_stride;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.width; i += 256) y[i] = nu_silu((x[i] - mean) * scale * weight[i] + bias[i]);
}

// out[t][r] = Σ_c w[r][c] · x[t][c] for TOK ≤ 8 rows of x (a chunk's), each
// weight row read once, for up to three matrices of one shape and encoding
// at once (`matrices`; w_i writes out_i). Four SIMD groups a threadgroup,
// four weight rows each, so one load of x serves four rows. The epilogue
// stores (0), stores silu (1), adds `factor ·` the product (2), pairs row r
// with row r + rows/2 as a GLU, `a · σ(b)`, into row r (3), adds `out2` as
// a per-row bias (4; `matrices == 1`), or adds `out2` then ReLU (5;
// `matrices == 1`).
struct AsrRowsMatmulParams { uint columns; uint rows; uint in_stride; uint out_stride; uint epilogue; float factor; uint matrices; };
struct AsrRowsSlot { bool live; uint matrix; uint base; uint row[4]; };
// What SIMD group `g` of the dispatch computes.
inline AsrRowsSlot nu_asr_rows_slot(constant AsrRowsMatmulParams & p, uint g) {
    AsrRowsSlot s;
    s.matrix = 0;
    if (p.epilogue == 3) {
        const uint half_rows = p.rows / 2;
        s.base = 2 * g;
        s.live = s.base < half_rows;
        s.row[0] = s.base; s.row[1] = s.base + 1; s.row[2] = s.base + half_rows; s.row[3] = s.base + 1 + half_rows;
    } else {
        s.live = 4 * g < p.rows * p.matrices;
        s.matrix = 4 * g / p.rows;
        s.base = 4 * g - s.matrix * p.rows;
        for (uint k = 0; k < 4; ++k) s.row[k] = s.base + k;
    }
    return s;
}
// One token's four products `s` into its output row `o`, at the slot's base
// (`bias` is `out2 + slot.base` when epilogue is 4 or 5).
inline void nu_asr_rows_store(constant AsrRowsMatmulParams & p, device float * o, device const float * bias, float4 s) {
    switch (p.epilogue) {
        case 0: for (uint k = 0; k < 4; ++k) o[k] = s[k]; break;
        case 1: for (uint k = 0; k < 4; ++k) o[k] = nu_silu(s[k]); break;
        case 2: for (uint k = 0; k < 4; ++k) o[k] = fma(p.factor, s[k], o[k]); break;
        case 3: o[0] = s[0] * nu_sigmoid(s[2]); o[1] = s[1] * nu_sigmoid(s[3]); break;
        case 4: for (uint k = 0; k < 4; ++k) o[k] = s[k] + bias[k]; break;
        default: for (uint k = 0; k < 4; ++k) o[k] = max(s[k] + bias[k], 0.0f); break;
    }
}
// W is the weights' four-vector, float4 (F32) or half4 (F16); a lane walks
// quads of columns 32 apart.
template <typename W, uint TOK>
kernel void nu_asr_matmul_rows(device const W * w0 [[buffer(0)]],
                               device const W * w1 [[buffer(1)]],
                               device const W * w2 [[buffer(2)]],
                               device const float * input [[buffer(3)]],
                               device float * out0 [[buffer(4)]],
                               device float * out1 [[buffer(5)]],
                               device float * out2 [[buffer(6)]],
                               constant AsrRowsMatmulParams & p [[buffer(7)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const AsrRowsSlot slot = nu_asr_rows_slot(p, group * 4 + sg);
    if (!slot.live) return;
    device const W * w = slot.matrix == 0 ? w0 : (slot.matrix == 1 ? w1 : w2);
    device float * out = slot.matrix == 0 ? out0 : (slot.matrix == 1 ? out1 : out2);
    const uint quads = p.columns / 4;
    device const W * wr[4];
    for (uint k = 0; k < 4; ++k) wr[k] = w + ulong(slot.row[k]) * quads;
    float acc[TOK][4];
    for (uint t = 0; t < TOK; ++t)
        for (uint k = 0; k < 4; ++k) acc[t][k] = 0.0f;
    for (uint i = lane; i < quads; i += 32) {
        float4 wv[4];
        for (uint k = 0; k < 4; ++k) wv[k] = float4(wr[k][i]);
        for (uint t = 0; t < TOK; ++t) {
            const float4 x = ((device const float4 *)(input + ulong(t) * p.in_stride))[i];
            for (uint k = 0; k < 4; ++k) acc[t][k] = fma(wv[k].x, x.x, fma(wv[k].y, x.y, fma(wv[k].z, x.z, fma(wv[k].w, x.w, acc[t][k]))));
        }
    }
    for (uint t = 0; t < TOK; ++t) {
        float4 s;
        for (uint k = 0; k < 4; ++k) s[k] = simd_sum(acc[t][k]);
        if (lane == 0) nu_asr_rows_store(p, out + ulong(t) * p.out_stride + slot.base, out2 + slot.base, s);
    }
}
#define NU_ASR_MATMUL_ROWS(NAME, W, TOK) \
    template [[host_name("nu_asr_matmul_rows_" #NAME "t" #TOK)]] kernel void nu_asr_matmul_rows<W, TOK>(device const W *, device const W *, device const W *, device const float *, device float *, device float *, device float *, constant AsrRowsMatmulParams &, uint, uint, uint);
NU_ASR_MATMUL_ROWS(, float4, 1)
NU_ASR_MATMUL_ROWS(, float4, 2)
NU_ASR_MATMUL_ROWS(, float4, 4)
NU_ASR_MATMUL_ROWS(, float4, 8)
NU_ASR_MATMUL_ROWS(f16_, half4, 1)
NU_ASR_MATMUL_ROWS(f16_, half4, 2)
NU_ASR_MATMUL_ROWS(f16_, half4, 4)
NU_ASR_MATMUL_ROWS(f16_, half4, 8)

// The same over Q8_0 rows (a half scale and 32 signed bytes a block): a lane
// walks eighths of columns 32 apart, as `nu_cohere_rows_q8_0_t` does.
template <uint TOK>
kernel void nu_asr_matmul_rows_q8_0(device const uchar * w0 [[buffer(0)]],
                                    device const uchar * w1 [[buffer(1)]],
                                    device const uchar * w2 [[buffer(2)]],
                                    device const float * input [[buffer(3)]],
                                    device float * out0 [[buffer(4)]],
                                    device float * out1 [[buffer(5)]],
                                    device float * out2 [[buffer(6)]],
                                    constant AsrRowsMatmulParams & p [[buffer(7)]],
                                    uint group [[threadgroup_position_in_grid]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const AsrRowsSlot slot = nu_asr_rows_slot(p, group * 4 + sg);
    if (!slot.live) return;
    device const uchar * w = slot.matrix == 0 ? w0 : (slot.matrix == 1 ? w1 : w2);
    device float * out = slot.matrix == 0 ? out0 : (slot.matrix == 1 ? out1 : out2);
    const ulong stride = p.columns / 32u * 34u;
    float4 acc[TOK];
#pragma unroll
    for (uint t = 0; t < TOK; ++t) acc[t] = 0.0f;
    const uint units = p.columns / 8u;
#pragma clang loop unroll(disable)
    for (uint u = lane; u < units; u += 32u) {
        float4 a[4], b[4];
        float4 d;
#pragma unroll
        for (uint k = 0; k < 4; ++k) {
            device const uchar * block = w + slot.row[k] * stride + (u >> 2) * 34u;
            d[k] = float(as_type<half>(*(device const ushort *)block));
            const packed_ushort4 l = *(device const packed_ushort4 *)(block + 2u + 8u * (u & 3u));
            a[k] = nu_signed_bytes(nu_word(l, 0));
            b[k] = nu_signed_bytes(nu_word(l, 1));
        }
#pragma unroll
        for (uint t = 0; t < TOK; ++t) {
            device const float4 * x = (device const float4 *)(input + ulong(t) * p.in_stride + u * 8u);
            const float4 x0 = x[0], x1 = x[1];
#pragma unroll
            for (uint k = 0; k < 4; ++k) acc[t][k] = fma(d[k], nu_dot(a[k], x0, nu_dot(b[k], x1, 0.0f)), acc[t][k]);
        }
    }
#pragma unroll
    for (uint t = 0; t < TOK; ++t) {
        const float4 s = simd_sum(acc[t]);
        if (lane == 0) nu_asr_rows_store(p, out + ulong(t) * p.out_stride + slot.base, out2 + slot.base, s);
    }
}
#define NU_ASR_MATMUL_ROWS_Q8_0(TOK) \
    template [[host_name("nu_asr_matmul_rows_q8_0_t" #TOK)]] kernel void nu_asr_matmul_rows_q8_0<TOK>(device const uchar *, device const uchar *, device const uchar *, device const float *, device float *, device float *, device float *, constant AsrRowsMatmulParams &, uint, uint, uint);
NU_ASR_MATMUL_ROWS_Q8_0(1)
NU_ASR_MATMUL_ROWS_Q8_0(2)
NU_ASR_MATMUL_ROWS_Q8_0(4)
NU_ASR_MATMUL_ROWS_Q8_0(8)
