// Shared EXL3 mul1 trellis decoding & H128 helpers for pure-Vulkan RDNA3 shaders.
#include "common.glsl"

// Exact mul1 constants from exllamav3 codebook.cuh:
//   k_inv = half(0x1eee) = 1774 / 262144 = 0.00676727294921875
//   k_bias = half(0xc931) = -10.3828125
const float MUL1_K_INV  = 0.00676727294921875;
const float MUL1_K_BIAS = -10.3828125;
// Exact scale for INT8-quantized mul1 weights: q = (byte_sum - 509) >> 2 in [-128, 127]
const float MUL1_I8_SCALE = 4.0 * 0.00676727294921875;
// Tiny mean bias correction for INT8-quantized mul1 weights:
//   exact weight = K_INV * (byte_sum - 510.268310546875)
//   4 * q        = byte_sum - 510.5 (average over 4 bins) -> residual +0.231689453125 * K_INV
const float MUL1_I8_BIAS = 0.231689453125 * 0.00676727294921875;

// Routed-expert trellis base. A stride of 0xFFFFFFFF means `base` is a table of
// per-expert addresses: on a discrete GPU each expert lives in VRAM or in host
// memory on its own, so the experts of one tensor are not contiguous. Bit 0 of
// an address says the expert is in host memory (group_small_pf.comp sorts by it).
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer ExpertTbl { uint64_t v[]; };
uint64_t exl3_expert_base(uint64_t base, uint expert, uint strideBytes) {
  if (strideBytes == 0xFFFFFFFFu) return ExpertTbl(base).v[expert] & ~uint64_t(1);
  return base + uint64_t(expert) * uint64_t(strideBytes);
}

uint mul1_hash(uint w) {
  return (w & 0xFFFFu) * 0x83DCD12Du;
}

// mul1_hash((t >> at) & 0xFFFF). A 32-bit multiply runs at a quarter of the rate
// of other instructions on RDNA1, 16- and 24-bit ones at full rate, so on AMD's
// own driver (DOT_ACCSAT, see common.glsl) the product is put together from the
// constant's low 24 bits and its top byte: w * 0x83DCD12D = w * 0xDCD12D +
// ((w * 0x8300 mod 2^16) << 16), checked for all 65,536 codes. That compiles to
// v_bfe, v_pk_mul_lo_u16 and v_mad_u32_u24.
// The compiler (23.9.3) does not see that t & 0xFFFF fits 24 bits and makes a
// slow multiply of it, but it does see it for a shift by an unknown amount: a
// kernel that sets exl3_zero to a 0 the compiler cannot predict gets the fast
// form for at = 0 too.
uint exl3_zero = 0u;
uint mul1_hash_at(uint t, uint at) {
  uint w = (at == 0u ? t >> exl3_zero : t >> at) & 0xFFFFu;
  if (DOT_ACCSAT != 0u)
    return w * 0xDCD12Du + packUint2x16(u16vec2(uint16_t(w)) * u16vec2(uint16_t(0), uint16_t(0x8300)));
  return w * 0x83DCD12Du;
}

// decode_mul1_u8_byte((t >> at) & 0xFFFF), see mul1_hash_at and below.
uint decode_mul1_u8_at(uint t, uint at) {
  return (dotPacked4x8EXT(mul1_hash_at(t, at), 0x01010101u) + 3u) >> 2u;
}

uint decode_mul1_i8_byte(uint w) {
  uint p = mul1_hash(w);
  int s = int(dotPacked4x8EXT(p, 0x01010101u)) - 509;
  return uint(s >> 2) & 0xFFu;
}

// Unsigned [0..255] equivalent of decode_mul1_i8_byte (XOR packed uint with 0x80808080u to get signed int8).
// Folds +3u into v_dot4_u32_u8 and eliminates per-byte -509 and & 0xFFu masks!
uint decode_mul1_u8_byte(uint w) {
  uint p = mul1_hash(w);
  return (dotPacked4x8EXT(p, 0x01010101u) + 3u) >> 2u;
}

// Pack 4 EXL3 mul1 weights into 1 signed-INT8-quad word (identical 8-bit codebook to exl3_gemm.comp!).
// Eliminates splat_u8 and cuts dp4a count 4x per token!
int decode_mul1_i8_quad(uint w0, uint w1, uint w2, uint w3) {
  uint b0 = decode_mul1_u8_byte(w0);
  uint b1 = decode_mul1_u8_byte(w1);
  uint b2 = decode_mul1_u8_byte(w2);
  uint b3 = decode_mul1_u8_byte(w3);
  return int((b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u)) ^ 0x80808080u);
}

uint splat_u8(uint b) {
  uint x = b & 0xFFu;
  x |= x << 8u;
  return x | (x << 16u);
}

uint wrap_w(uint i, uint words) {
  return i >= words ? (i - words) : i;
}

// Wave32 register-resident normalized 128-point Walsh-Hadamard transform (4 floats/lane = 128).
void had128_wave(inout vec4 v, uint lane) {
  float a0 = v.x + v.y, a1 = v.x - v.y;
  float a2 = v.z + v.w, a3 = v.z - v.w;
  v = vec4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
  [[unroll]] for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    bool hi = (lane & mask) != 0u;
    vec4 p4 = subgroupShuffleXor(v, mask);
    v = hi ? (p4 - v) : (v + p4);
  }
  v *= 0.08838834764831845; // 1 / sqrt(128)
}

// An integer sum times q1 and MUL1_K_INV, for column `col` of a block of 128.
// AMD's compiler (23.9.3) is free to group the three factors, and in exl3_gemv_b
// it takes (x * q1) * K for the last value of a tile row, columns 120 to 127, and
// x * (K * q1) for all others. Written out here (precise), so that the kernels
// that take exl3_gemv_b's place give its result to the bit: bench_experts must
// show differences of exactly 0 (all 16 places were tried; only this one does).
float exl3_scale(int x, float q1, uint col) {
  precise float kq = MUL1_K_INV * q1;
  precise float xq = float(x) * q1;
  precise float a = xq * MUL1_K_INV;
  precise float b = float(x) * kq;
  return col >= 120u ? a : b;
}

// had128_wave and the output scale, every step in a fixed order (precise): for
// results that two shaders must agree on to the bit, the card's expert kernel
// and the finish of the CPU's experts.
vec4 exl3_finish(vec4 x, uint lane, uvec2 svp) {
  precise vec4 a = vec4(x.x + x.y, x.x - x.y, x.z + x.w, x.z - x.w);
  precise vec4 v = vec4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
  [[unroll]] for (uint mask = 1u; mask <= 16u; mask <<= 1u) {
    vec4 o = subgroupShuffleXor(v, mask);
    precise vec4 n = (lane & mask) != 0u ? (o - v) : (v + o);
    v = n;
  }
  precise vec4 h = v * 0.08838834764831845; // 1 / sqrt(128)
  precise vec4 r = h * vec4(unpackHalf2x16(svp.x), unpackHalf2x16(svp.y));
  return r;
}

// Compact EXL3 quantized activation record (fits inside Rec4k = 4608 B for K <= 2048):
//   [0..3]     float q1
//   [4..7]     float q2
//   [8..11]    float sumTot = q1 * sum(a1) + q2 * sum(a2)
//   [12..15]   uint  pad
//   [16..16+K) int8  a1[K]
//   [16+K..)   int8  a2[K] (residual INT8 when RESIDUAL == 1)
const uint EXL3_A1_OFF = 16u;
