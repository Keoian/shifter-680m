// Shared declarations. Every buffer is a 64-bit device address in push constants.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_ballot : require

// INT8 dot products that add into an accumulator. With DOT_ACCSAT = 1 they use
// the accumulating form (one v_dot4c per term). AMD's Windows compiler turns
// "acc + dot" into a dot and a separate add and then runs out of registers in
// the GEMM kernels (256 VGPRs and scratch; 81 with the accumulating form, and
// twice the speed on a Radeon Pro 5500M). The sums are the same unless an
// accumulator passes 2^31, which no caller's sizes allow (127 * 127 * K).
// The engine sets constant 31 on every pipeline (ENGINE_DOT_ACCSAT).
layout(constant_id = 31) const uint DOT_ACCSAT = 0;
int dpa(int acc, int a, int b) {
  if (DOT_ACCSAT != 0u) return dotPacked4x8AccSatEXT(a, b, acc);
  return acc + dotPacked4x8EXT(a, b);
}
int dpa4(int acc, int a0, int b0, int a1, int b1, int a2, int b2, int a3, int b3) {
  if (DOT_ACCSAT != 0u)
    return dotPacked4x8AccSatEXT(a3, b3, dotPacked4x8AccSatEXT(a2, b2,
           dotPacked4x8AccSatEXT(a1, b1, dotPacked4x8AccSatEXT(a0, b0, acc))));
  return acc + (dotPacked4x8EXT(a0, b0) + dotPacked4x8EXT(a1, b1) +
                dotPacked4x8EXT(a2, b2) + dotPacked4x8EXT(a3, b3));
}
int dpa8(int acc, int a0, int b0, int a1, int b1, int a2, int b2, int a3, int b3,
         int a4, int b4, int a5, int b5, int a6, int b6, int a7, int b7) {
  if (DOT_ACCSAT != 0u)
    return dpa4(dpa4(acc, a0, b0, a1, b1, a2, b2, a3, b3), a4, b4, a5, b5, a6, b6, a7, b7);
  return acc + (dotPacked4x8EXT(a0, b0) + dotPacked4x8EXT(a1, b1) +
                dotPacked4x8EXT(a2, b2) + dotPacked4x8EXT(a3, b3) +
                dotPacked4x8EXT(a4, b4) + dotPacked4x8EXT(a5, b5) +
                dotPacked4x8EXT(a6, b6) + dotPacked4x8EXT(a7, b7));
}

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer I8 { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer V4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer V2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V4U { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer V2U { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F16V2 { f16vec2 v[]; };

float bf16(uint16_t x) { return uintBitsToFloat(uint(x) << 16); }
float bf16_at(uint64_t base, uint index) { return bf16(U16(base).v[index]); }

// Compute 1D or interleaved 3D MRoPE position coordinate for frequency pair i (sections [11, 11, 10]).
uint rope_pos_coord(uint i, uint kvPos, uint64_t ropePosBuf, int ropeOffset, uint ropeBufBase) {
  if (ropePosBuf == uint64_t(0)) return uint(int(kvPos) + ropeOffset);
  uvec4 rp = V4U(ropePosBuf).v[kvPos - ropeBufBase];
  uint mod3 = i % 3u;
  if (mod3 == 1u && i < 33u) return rp.y;
  if (mod3 == 2u && i < 30u) return rp.z;
  return rp.x;
}

// Quantized activation record ("A8"): FP32 scale, outlier list, INT8 codes.
//   word 0: scale   word 1: outlier count   words 2..33: columns   34..65: values
//   words 66..97: the outliers' ranks in the segment's union (INT8 prefill)
//   bytes 512..512+K: codes
const uint A8_CODES = 512u;
const uint A8_MAX_OUT = 32u;

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float softplus(float x) { return x > 20.0 ? x : log(1.0 + exp(x)); }
