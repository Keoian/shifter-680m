// 8-bit attention cache (ENGINE_KV8): a position's 256 values of a KV head as int8
// (256 bytes in place of 512) and one float scale, kept apart in an array of its
// own (the cache is committed in pages of 1,024 positions, which a scale beside
// each row would break). The loaders below give exactly the half-float values and
// types the FP16 cache's loads give, so each kernel's arithmetic stays as it is.
// AMD's compiler makes every float-to-half conversion here v_cvt_pkrtz_f16_f32
// (toward zero; an explicit f16vec2() and `precise` give the same), so a decoded
// value sits up to one half ulp below the nearest half: 0.02% on average, against
// 0.4% and more from the 8 bits (bench_qsa: bit-identical to an FP16 cache that
// holds the same values truncated).
// A kernel that includes this declares KV8 and its push constants' kscale/vscale.
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer KvScale { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer KvW2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer KvW1 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer KvH1 { uint16_t v[]; };

vec4 kv8_f4(uint w, float s) { return vec4(unpack8(int(w))) * s; }

// values [8 i, 8 i + 8) of row `row`, as four packed half pairs (an H8, a uvec4)
uvec4 kv8_8(uint64_t base, uint row, uint i, float s) {
  uvec2 w = KvW2(base + uint64_t(row) * 256u).v[i];
  vec4 a = kv8_f4(w.x, s), b = kv8_f4(w.y, s);
  return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
// values [4 i, 4 i + 4), as two packed half pairs (a uvec2)
uvec2 kv8_4(uint64_t base, uint row, uint i, float s) {
  vec4 a = kv8_f4(KvW1(base + uint64_t(row) * 256u).v[i], s);
  return uvec2(packHalf2x16(a.xy), packHalf2x16(a.zw));
}
// values [2 i, 2 i + 2), as a half pair. From the 32-bit word that holds them, by
// explicit sign-extending bit fields: unpack8(int16_t) gave wrong values here.
f16vec2 kv8_2(uint64_t base, uint row, uint i, float s) {
  int w = int(KvW1(base + uint64_t(row) * 256u).v[i >> 1u]);
  int o = int((i & 1u) * 16u);
  return f16vec2(vec2(float(bitfieldExtract(w, o, 8)), float(bitfieldExtract(w, o + 8, 8))) * s);
}
float kv8_scale(uint64_t scales, uint row) { return KvScale(scales).v[row]; }

// KVV4 (ENGINE_KV4V, with KV8): the values in 4 bits. Both KV heads' values of a position share
// one 256-byte row (head h's 256 values in bytes [128 h, 128 h + 128), value d in the nibble of
// byte d / 2, the low one first), so a kernel's value base is the cache + 128 h and rows are
// 256 bytes apart as in KV8. Each 32 values have a half-float scale d (q4_0's rule: the value of
// largest magnitude is -8 d), the row's eight at scales + (h capacity + row) 16; a value is
// (nibble - 8) d. The loaders give the same packed halves as the KV8 ones.
layout(constant_id = 21) const uint KVV4 = 0;
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer KvF16 { float16_t v[]; };
float v4_scale(uint64_t scales, uint row, uint blk) { return float(KvF16(scales + uint64_t(row) * 16u).v[blk]); }
vec4 v4_f4(uint w, float s) {
  return vec4(float(int(w & 15u) - 8), float(int((w >> 4) & 15u) - 8), float(int((w >> 8) & 15u) - 8),
              float(int((w >> 12) & 15u) - 8)) * s;
}
uvec4 v4_8(uint64_t base, uint row, uint i, uint64_t scales) {
  uint w = KvW1(base + uint64_t(row) * 256u).v[i];
  float s = v4_scale(scales, row, i >> 2u);
  vec4 a = v4_f4(w, s), b = v4_f4(w >> 16u, s);
  return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}
uvec2 v4_4(uint64_t base, uint row, uint i, uint64_t scales) {
  uint w = KvW1(base + uint64_t(row) * 256u).v[i >> 1u] >> ((i & 1u) * 16u);
  vec4 a = v4_f4(w, v4_scale(scales, row, i >> 3u));
  return uvec2(packHalf2x16(a.xy), packHalf2x16(a.zw));
}
f16vec2 v4_2(uint64_t base, uint row, uint i, uint64_t scales) {
  uint w = KvW1(base + uint64_t(row) * 256u).v[i >> 2u] >> ((i & 3u) * 8u);
  float s = v4_scale(scales, row, i >> 4u);
  return f16vec2(vec2(float(int(w & 15u) - 8), float(int((w >> 4) & 15u) - 8)) * s);
}
// A value load in the 8-bit cache, 4-bit values or not: `base` and `scales` as the kernel set
// them for its KV head (KVV4: cache + 128 h and scales + h capacity 16; else cache + h capacity
// 256 and scales + h capacity 4).
uvec4 vq8(uint64_t base, uint row, uint i, uint64_t scales) {
  return KVV4 != 0u ? v4_8(base, row, i, scales) : kv8_8(base, row, i, kv8_scale(scales, row));
}
uvec2 vq4(uint64_t base, uint row, uint i, uint64_t scales) {
  return KVV4 != 0u ? v4_4(base, row, i, scales) : kv8_4(base, row, i, kv8_scale(scales, row));
}
f16vec2 vq2(uint64_t base, uint row, uint i, uint64_t scales) {
  return KVV4 != 0u ? v4_2(base, row, i, scales) : kv8_2(base, row, i, kv8_scale(scales, row));
}
