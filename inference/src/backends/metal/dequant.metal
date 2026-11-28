// GGUF block decoders for the GPU, ported from nuclis's CPU reference
// (inference/src/quant/decode.zig). Every function decodes 16 consecutive
// values starting at element `first` (a multiple of 16) of one block, indexing
// individual little-endian bytes exactly like the Zig code, so the two can be
// compared bit for bit. Block layouts are facts of the GGML storage formats;
// see THIRD_PARTY_NOTICES.md for the provenance of the lookup tables.
//
// Block sizes in bytes / elements per block:
//   F32 4/1  F16 2/1  BF16 2/1  Q8_0 34/32  IQ4_NL 18/32  Q4_0 18/32  Q5_0 22/32  Q5_1 24/32
//   Q3_K 110/256  Q4_K 144/256  Q5_K 176/256  Q6_K 210/256  IQ3_S 110/256  IQ4_XS 136/256
//   Q2_K 84/256  IQ2_XXS 66/256  IQ2_XS 74/256  IQ2_S 82/256  IQ3_XXS 98/256
//   IQ1_S 50/256  IQ1_M 56/256 (codebooks: quant/iq-codebooks.zig)
//   PQ2_0 34/128  PTQ1_0 28/128 (the PrismML fork's ternary blocks; docs/models/bonsai.md)
//   NVFP4 36/64 (four UE4M3 scales, then E2M1 codes; docs/engine/quantization.md)

inline float nu_half(device const uchar * b) {
    ushort bits = ushort(b[0]) | (ushort(b[1]) << 8);
    return float(as_type<half>(bits));
}

inline void nu_dequant_f32(device const uchar * row, uint first, thread float * out) {
    device const float * x = (device const float *)row + first;
    for (uint j = 0; j < 16; ++j) out[j] = x[j];
}
inline void nu_dequant_f16(device const uchar * row, uint first, thread float * out) {
    device const half * x = (device const half *)row + first;
    for (uint j = 0; j < 16; ++j) out[j] = float(x[j]);
}
// BF16: the high half of a single, widened without rounding.
inline void nu_dequant_bf16(device const uchar * row, uint first, thread float * out) {
    device const ushort * x = (device const ushort *)row + first;
    for (uint j = 0; j < 16; ++j) out[j] = as_type<float>(uint(x[j]) << 16);
}

// PQ2_0: half scale, then 32 bytes of four two-bit codes each, low bits
// first; the value is d * (q - 1).
inline void nu_dequant_pq2_0(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        out[j] = d * float(int((b[2 + i / 4] >> (2 * (i % 4))) & 3) - 1);
    }
}
// PTQ1_0: 24 base-3 bytes (five trits each, the leading digit in the top
// bits) in runs of 16 and 8 emitted digit-major, two four-trit tail bytes,
// then the half scale; digit n of a byte is ((byte * 3^n mod 256) * 3) >> 8
// and the value d * (digit - 1). Element i of the block: run 1 holds
// i < 80 as digit i / 16 of byte i % 16, run 2 holds 80 <= i < 120 as
// digit (i - 80) / 8 of byte 16 + (i - 80) % 8, the tail 120 <= i as digit
// (i - 120) / 2 of byte 24 + (i - 120) % 2.
constant uint nu_pow3[5] = { 1, 3, 9, 27, 81 };
inline float nu_trit(uint byte, uint digit) {
    uint q = (byte * nu_pow3[digit]) & 255u;
    return float(int((q * 3u) >> 8) - 1);
}
inline void nu_dequant_ptq1_0(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b + 26);
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        uint byte, digit;
        if (i < 80) { byte = i % 16; digit = i / 16; }
        else if (i < 120) { byte = 16 + (i - 80) % 8; digit = (i - 80) / 8; }
        else { byte = 24 + (i - 120) % 2; digit = (i - 120) / 2; }
        out[j] = d * nu_trit(b[byte], digit);
    }
}

// Q8_0: half scale, then 32 signed bytes.
inline void nu_dequant_q8_0(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    for (uint j = 0; j < 16; ++j) out[j] = d * float(char(b[2 + first + j]));
}

// IQ4_NL: half scale, then 16 bytes whose low nibbles are values 0..15 and high
// nibbles values 16..31. The 16 codes map to a fixed nonlinear table.
constant int nu_iq4_values[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
// The same table as floats for the specialized matvec, which skips the int->float conversion.
constant float nu_iq4_values_f[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
inline void nu_dequant_iq4_nl(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    for (uint j = 0; j < 16; ++j) {
        uchar byte = b[2 + j];
        out[j] = d * float(nu_iq4_values[first == 0 ? (byte & 15) : (byte >> 4)]);
    }
}

// NVFP4: four UE4M3 scale bytes, then 32 code bytes; sub-block s (16 values)
// is scale byte s and bytes 4 + 8s .. 11 + 8s, whose low nibbles are values
// 0..7 and high nibbles 8..15. Code 8 is +0, as the CPU table has it.
constant float nu_e2m1_values[16] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6 };
// All 256 bytes: 0x00 and 0x7F are 0, bit 7 is ignored, exponent 0 is
// subnormal (m·2⁻⁹); otherwise the exponent field (bias 7) goes straight into
// a float's, so the value is exact.
inline float nu_ue4m3(uint byte) {
    uint low = byte & 0x7fu, e = low >> 3, m = low & 7u;
    float normal = as_type<float>(((e + 120u) << 23) | (m << 20));
    float value = e == 0 ? float(m) * 0x1p-9f : normal;
    return (byte == 0u || byte == 0x7fu) ? 0.0f : value;
}
// `nu_ue4m3(byte) * 2^14` with the 2^14 folded into the exponent bias (exact
// for all 256 bytes), pairing with `nu_e2m1_bits` without an extra multiply.
inline float nu_ue4m3_scaled(uint byte) {
    uint low = byte & 0x7fu, e = low >> 3, m = low & 7u;
    float normal = as_type<float>(((e + 134u) << 23) | (m << 20));
    float value = e == 0 ? float(m) * 32.0f : normal;
    return (byte == 0u || byte == 0x7fu) ? 0.0f : value;
}
inline void nu_dequant_nvfp4(device const uchar * b, uint first, thread float * out) {
    uint s = first / 16;
    float d = nu_ue4m3(b[s]);
    for (uint j = 0; j < 8; ++j) {
        uchar byte = b[4 + 8 * s + j];
        out[j] = nu_e2m1_values[byte & 15] * d;
        out[j + 8] = nu_e2m1_values[byte >> 4] * d;
    }
}

// Q4_0: IQ4_NL's block and nibble order with the code itself as the
// value, biased by eight: d * (q - 8).
inline void nu_dequant_q4_0(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    for (uint j = 0; j < 16; ++j) {
        uchar byte = b[2 + j];
        out[j] = d * float(int(first == 0 ? (byte & 15) : (byte >> 4)) - 8);
    }
}

// Q5_0 / Q5_1 (OFFSET): Q4_0's nibble order, each code completed by its bit
// of the 32-bit plane (bit j for value j); d * (q - 16), or d * q + m.
template <bool OFFSET>
inline void nu_dequant_five(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b), m = OFFSET ? nu_half(b + 2) : 0.0f;
    device const uchar * plane = b + (OFFSET ? 4 : 2);
    uint qh = uint(plane[0]) | (uint(plane[1]) << 8) | (uint(plane[2]) << 16) | (uint(plane[3]) << 24);
    for (uint j = 0; j < 16; ++j) {
        uchar byte = plane[4 + j];
        int q = int(first == 0 ? (byte & 15) : (byte >> 4)) | int(((qh >> (first + j)) & 1u) << 4);
        out[j] = OFFSET ? d * float(q) + m : d * float(q - 16);
    }
}

// Q4_K / Q5_K: d, dmin, twelve packed six-bit scale/min pairs for eight groups
// of 32, then nibbles (Q5_K adds a 32-byte fifth-bit plane before the nibbles).
inline void nu_k_scale_min(device const uchar * scales, uint group, thread uint & scale, thread uint & minimum) {
    if (group < 4) {
        scale = scales[group] & 63;
        minimum = scales[group + 4] & 63;
    } else {
        scale = (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
        minimum = (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
    }
}
inline void nu_dequant_k(device const uchar * b, uint first, bool fifth_bit, thread float * out) {
    float d = nu_half(b), dmin = nu_half(b + 2);
    device const uchar * low = b + (fifth_bit ? 48 : 16);
    uint group = first / 32;
    uint scale, minimum;
    nu_k_scale_min(b + 4, group, scale, minimum);
    float multiplier = d * float(scale);
    float offset = dmin * float(minimum);
    for (uint j = 0; j < 16; ++j) {
        uint column = (first % 32) + j;
        uchar byte = low[(group / 2) * 32 + column];
        uint value = (group % 2 == 0) ? (byte & 15) : (byte >> 4);
        if (fifth_bit) value |= ((b[16 + column] >> group) & 1) << 4;
        out[j] = multiplier * float(value) - offset;
    }
}
inline void nu_dequant_q4_k(device const uchar * b, uint first, thread float * out) { nu_dequant_k(b, first, false, out); }
inline void nu_dequant_q5_k(device const uchar * b, uint first, thread float * out) { nu_dequant_k(b, first, true, out); }

// Q3_K: 32-byte inverted sign mask, 64 bytes of two-bit codes, twelve bytes of
// packed six-bit biased scales for sixteen groups of 16, then d.
inline void nu_dequant_q3_k(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b + 108);
    device const uchar * scales = b + 96;
    uint group = first / 16;
    uint nibble = (group < 8) ? (scales[group] & 15) : (scales[group - 8] >> 4);
    uint upper = (scales[8 + group % 4] >> (2 * (group / 4))) & 3;
    int scale = int(nibble | (upper << 4)) - 32;
    float multiplier = d * float(scale);
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        uint low = (b[32 + (i / 128) * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
        uint nonnegative = (b[i % 32] >> (i / 32)) & 1;
        int value = int(low) - (nonnegative == 0 ? 4 : 0);
        out[j] = multiplier * float(value);
    }
}

// Q6_K: 128 bytes of low nibbles, 64 bytes of high two-bit pairs, sixteen
// signed byte scales for groups of 16, then d. Codes are biased by 32.
inline void nu_dequant_q6_k(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b + 208);
    float scale = d * float(char(b[192 + first / 16]));
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        uint quarter = (i % 128) / 32, column = i % 32;
        uint low = (b[(i / 128) * 64 + (quarter % 2) * 32 + column] >> ((quarter / 2) * 4)) & 15;
        uint high = (b[128 + (i / 128) * 32 + column] >> (quarter * 2)) & 3;
        int value = int(low | (high << 4)) - 32;
        out[j] = scale * float(value);
    }
}

// IQ4_XS: d, a 16-bit word of high scale bits, four bytes of low scale nibbles
// for eight groups of 32, then 128 bytes of IQ4_NL-style nibble pairs.
inline void nu_dequant_iq4_xs(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint high = uint(b[2]) | (uint(b[3]) << 8);
    uint group = first / 32;
    uint low = (b[4 + group / 2] >> (4 * (group % 2))) & 15;
    int scale = int(low | (((high >> (2 * group)) & 3) << 4)) - 32;
    float multiplier = d * float(scale);
    bool upper_half = (first % 32) != 0;
    for (uint j = 0; j < 16; ++j) {
        uchar byte = b[8 + group * 16 + j];
        out[j] = multiplier * float(nu_iq4_values[upper_half ? (byte >> 4) : (byte & 15)]);
    }
}

// IQ3_S: d, 64 bytes of grid indices (eight groups of eight entries, each entry
// four magnitudes), eight bytes of ninth index bits, 32 bytes of per-value sign
// bits, then four bytes of odd scale codes. Component 0 is the grid's low byte.
inline void nu_dequant_iq3_s(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    uint scale = (b[106 + group / 2] >> (4 * (group % 2))) & 15;
    float multiplier = d * float(1 + 2 * scale);
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        uint entry = (i % 32) / 4, component = i % 4;
        uint index = uint(b[2 + group * 8 + entry]) | (((b[66 + group] >> entry) & 1) << 8);
        uint magnitude = (nu_iq3_grid[index] >> (8 * component)) & 255;
        uint negative = (b[74 + i / 8] >> (i % 8)) & 1;
        float value = multiplier * float(magnitude);
        out[j] = negative ? -value : value;
    }
}

// Q2_K: sixteen four-bit scale/minimum pairs, then four bit planes of 32 bytes
// per 128-value half, then d and dmin. Mirrors decode.zig's q2Block.
inline void nu_dequant_q2_k(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b + 80), dmin = nu_half(b + 82);
    uint group = first / 16;
    float multiplier = d * float(b[group] & 15);
    float offset = dmin * float(b[group] >> 4);
    for (uint j = 0; j < 16; ++j) {
        uint i = first + j;
        uint code = (b[16 + (i / 128) * 32 + i % 32] >> (2 * ((i % 128) / 32))) & 3;
        out[j] = multiplier * float(code) - offset;
    }
}

// The IQ2/IQ3_XXS sign byte: a 7-bit index whose eighth sign is its parity.
inline uint nu_signs7(uint index) {
    uint low = index & 127;
    return low | ((popcount(low) & 1) << 7);
}

// Eight grid magnitudes (low byte first) times a scale, negated by `signs`.
inline void nu_signed_octet(ulong grid, uint signs, float multiplier, thread float * out) {
    for (uint j = 0; j < 8; ++j) {
        float value = multiplier * float(uint(grid >> (8 * j)) & 255);
        out[j] = ((signs >> j) & 1) ? -value : value;
    }
}

inline uint nu_u16(device const uchar * b) { return uint(b[0]) | (uint(b[1]) << 8); }
inline uint nu_u32(device const uchar * b) { return nu_u16(b) | (nu_u16(b + 2) << 16); }

// IQ2_XXS: per 32 values four grid bytes, then a word of four 7-bit sign
// indices with a four-bit scale on top: d * (0.5 + s) / 4.
inline void nu_dequant_iq2_xxs(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    device const uchar * data = b + 2 + group * 8;
    uint word = nu_u32(data + 4);
    float multiplier = d * ((0.5f + float(word >> 28)) * 0.25f);
    for (uint h = 0; h < 2; ++h) {
        uint l = (first % 32) / 8 + h;
        nu_signed_octet(nu_iq2_xxs_grid[data[l]], nu_signs7(word >> (7 * l)), multiplier, out + 8 * h);
    }
}

// IQ2_XS: 16-bit codes (9-bit grid index, 7-bit sign index); one scale
// nibble per 16 values, low nibble first.
inline void nu_dequant_iq2_xs(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    uint half16 = (first % 32) / 16;
    uint scale = half16 == 0 ? (b[66 + group] & 15) : (b[66 + group] >> 4);
    float multiplier = d * ((0.5f + float(scale)) * 0.25f);
    for (uint h = 0; h < 2; ++h) {
        uint l = half16 * 2 + h;
        uint code = nu_u16(b + 2 + 2 * (group * 4 + l));
        nu_signed_octet(nu_iq2_xs_grid[code & 511], nu_signs7(code >> 9), multiplier, out + 8 * h);
    }
}

// IQ2_S: a 10-bit index (a low byte plus two bits per octet in qh) and a full
// sign byte per octet; scales as IQ2_XS.
inline void nu_dequant_iq2_s(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    uint half16 = (first % 32) / 16;
    uint scale = half16 == 0 ? (b[74 + group] & 15) : (b[74 + group] >> 4);
    float multiplier = d * ((0.5f + float(scale)) * 0.25f);
    for (uint h = 0; h < 2; ++h) {
        uint l = half16 * 2 + h;
        uint index = uint(b[2 + group * 4 + l]) | (((b[66 + group] >> (2 * l)) & 3) << 8);
        nu_signed_octet(nu_iq2_s_grid[index], b[34 + group * 4 + l], multiplier, out + 8 * h);
    }
}

// IQ3_XXS: two four-magnitude entries per octet, then per 32 values a word of
// four 7-bit sign indices and a scale: d * (0.5 + s) / 2.
inline void nu_dequant_iq3_xxs(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    uint word = nu_u32(b + 66 + group * 4);
    float multiplier = d * ((0.5f + float(word >> 28)) * 0.5f);
    for (uint h = 0; h < 2; ++h) {
        uint l = (first % 32) / 8 + h;
        ulong grid = ulong(nu_iq3_xxs_grid[b[2 + group * 8 + 2 * l]]) | (ulong(nu_iq3_xxs_grid[b[2 + group * 8 + 2 * l + 1]]) << 32);
        nu_signed_octet(grid, nu_signs7(word >> (7 * l)), multiplier, out + 8 * h);
    }
}

// IQ1: a ternary grid entry shifted by +-1/8, times an odd multiple of d.
inline void nu_shifted_octet(uint index, bool negative_shift, float multiplier, thread float * out) {
    ulong grid = nu_iq1_s_grid[index];
    float delta = negative_shift ? -0.125f : 0.125f;
    for (uint j = 0; j < 8; ++j) out[j] = multiplier * (float(char(uchar(grid >> (8 * j)))) + delta);
}

// IQ1_S: per 32 values a 16-bit word: four 3-bit high index parts, a 3-bit
// scale (bits 12-14), and the shift's sign (bit 15).
inline void nu_dequant_iq1_s(device const uchar * b, uint first, thread float * out) {
    float d = nu_half(b);
    uint group = first / 32;
    uint word = nu_u16(b + 34 + 2 * group);
    float multiplier = d * float(2 * ((word >> 12) & 7) + 1);
    for (uint h = 0; h < 2; ++h) {
        uint l = (first % 32) / 8 + h;
        uint index = uint(b[2 + group * 4 + l]) | (((word >> (3 * l)) & 7) << 8);
        nu_shifted_octet(index, (word & 0x8000) != 0, multiplier, out + 8 * h);
    }
}

// IQ1_M: no header; the f16 scale is spread over the top nibbles of the four
// scale words, each 16 values have a 3-bit scale, and each qh nibble holds an
// index's three high bits and its shift's sign.
inline void nu_dequant_iq1_m(device const uchar * b, uint first, thread float * out) {
    uint w0 = nu_u16(b + 48), w1 = nu_u16(b + 50), w2 = nu_u16(b + 52), w3 = nu_u16(b + 54);
    ushort bits = ushort((w0 >> 12) | ((w1 >> 8) & 0x00f0) | ((w2 >> 4) & 0x0f00) | (w3 & 0xf000));
    float d = float(as_type<half>(bits));
    uint group = first / 32;
    uint half16 = (first % 32) / 16;
    uint words[4] = { w0, w1, w2, w3 };
    uint scale = (words[group / 2] >> (6 * (group % 2) + 3 * half16)) & 7;
    float multiplier = d * float(2 * scale + 1);
    for (uint h = 0; h < 2; ++h) {
        uint l = half16 * 2 + h;
        uint nibble = (b[32 + group * 2 + l / 2] >> (4 * (l % 2))) & 15;
        uint index = uint(b[group * 4 + l]) | ((nibble & 7) << 8);
        nu_shifted_octet(index, (nibble & 8) != 0, multiplier, out + 8 * h);
    }
}

// Block geometry per encoding id: (bytes per block, elements per block).
inline uint2 nu_block_geometry(uint encoding) {
    switch (encoding) {
        case 0: return uint2(4, 1);
        case 1: return uint2(2, 1);
        case 2: return uint2(18, 32);
        case 6: return uint2(22, 32);
        case 7: return uint2(24, 32);
        case 8: return uint2(34, 32);
        case 10: return uint2(84, 256);
        case 11: return uint2(110, 256);
        case 12: return uint2(144, 256);
        case 13: return uint2(176, 256);
        case 14: return uint2(210, 256);
        case 16: return uint2(66, 256);
        case 17: return uint2(74, 256);
        case 18: return uint2(98, 256);
        case 19: return uint2(50, 256);
        case 20: return uint2(18, 32);
        case 21: return uint2(110, 256);
        case 22: return uint2(82, 256);
        case 23: return uint2(136, 256);
        case 29: return uint2(56, 256);
        case 142: return uint2(34, 128);
        case 143: return uint2(28, 128);
        case 40: return uint2(36, 64);
        default: return uint2(0, 0);
    }
}

// Decodes elements [segment*16, segment*16+16) of one encoded row.
inline void nu_segment(device const uchar * row, uint encoding, uint segment, thread float * out) {
    uint element = segment * 16;
    if (encoding == 0) { nu_dequant_f32(row, element, out); return; }
    if (encoding == 1) { nu_dequant_f16(row, element, out); return; }
    if (encoding == 30) { nu_dequant_bf16(row, element, out); return; }
    uint2 g = nu_block_geometry(encoding);
    device const uchar * block = row + ulong(element / g.y) * g.x;
    uint first = element % g.y;
    switch (encoding) {
        case 2: nu_dequant_q4_0(block, first, out); break;
        case 6: nu_dequant_five<false>(block, first, out); break;
        case 7: nu_dequant_five<true>(block, first, out); break;
        case 8: nu_dequant_q8_0(block, first, out); break;
        case 10: nu_dequant_q2_k(block, first, out); break;
        case 11: nu_dequant_q3_k(block, first, out); break;
        case 12: nu_dequant_q4_k(block, first, out); break;
        case 13: nu_dequant_q5_k(block, first, out); break;
        case 14: nu_dequant_q6_k(block, first, out); break;
        case 16: nu_dequant_iq2_xxs(block, first, out); break;
        case 17: nu_dequant_iq2_xs(block, first, out); break;
        case 18: nu_dequant_iq3_xxs(block, first, out); break;
        case 19: nu_dequant_iq1_s(block, first, out); break;
        case 20: nu_dequant_iq4_nl(block, first, out); break;
        case 21: nu_dequant_iq3_s(block, first, out); break;
        case 22: nu_dequant_iq2_s(block, first, out); break;
        case 23: nu_dequant_iq4_xs(block, first, out); break;
        case 29: nu_dequant_iq1_m(block, first, out); break;
        case 142: nu_dequant_pq2_0(block, first, out); break;
        case 143: nu_dequant_ptq1_0(block, first, out); break;
        case 40: nu_dequant_nvfp4(block, first, out); break;
        default: for (uint j = 0; j < 16; ++j) out[j] = 0; break;
    }
}
