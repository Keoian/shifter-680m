// One pass over an expert's trellis for exactly TN tokens (included by
// exl3_gemv_moe_pf.comp once per TN, so nothing in the loop depends on a count).
{
  uvec2 acc[TN][TILES_W];
  [[unroll]] for (uint t = 0u; t < TN; ++t)
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) acc[t][ni] = uvec2(0);

  uint nhi[TILES_W], nlo[TILES_W];  // the next tile row, loaded a step ahead
  {
    U32 T = U32(tBase + uint64_t((sg * NT + nb0) * TILE_U32 * 4u));
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      nhi[ni] = T.v[ni * TILE_U32 + wHi];
      nlo[ni] = T.v[ni * TILE_U32 + wLo];
    }
  }
  for (uint kt = sg; kt < KT; kt += 4u) {
    uint s[TN][4];
    [[unroll]] for (uint t = 0u; t < TN; ++t) {
      U16 A1 = U16(aBase + uint64_t(t * p.aStrideB + kt * 16u + EXL3_A1_OFF));
      uint b01 = uint(A1.v[m]), b23 = uint(A1.v[m + 4u]);
      s[t][0] = splat_u8(b01) ^ FLIP_A;
      s[t][1] = splat_u8(b01 >> 8u) ^ FLIP_A;
      s[t][2] = splat_u8(b23) ^ FLIP_A;
      s[t][3] = splat_u8(b23 >> 8u) ^ FLIP_A;
    }
    uint hi[TILES_W], lo[TILES_W];
    uint kn = min(kt + 4u, KT - 4u + sg);
    U32 T = U32(tBase + uint64_t((kn * NT + nb0) * TILE_U32 * 4u));
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      hi[ni] = nhi[ni];
      lo[ni] = nlo[ni];
      nhi[ni] = T.v[ni * TILE_U32 + wHi];
      nlo[ni] = T.v[ni * TILE_U32 + wLo];
    }
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      uint t3, t7;  // the lane's eight codes: 0..2 from t3, 3..7 from t7
      if (BITS == 3u) {
        uint64_t m64 = (uint64_t(hi[ni]) << 32ul) | uint64_t(lo[ni]);
        uvec2 x = unpackUint2x32(m64 >> sh);
        t7 = x.x;
        t3 = (x.y << 23u) | (x.x >> 9u);
      } else {
        t7 = lo[ni];
        t3 = (lo[ni] >> 16u) | (hi[ni] << 16u);
      }
      uint p0 = mul1_hash_at(t3, 12u) ^ FLIP_W;
      uint p1 = mul1_hash_at(t3, BITS == 3u ? 9u : 8u) ^ FLIP_W;
      uint p2 = mul1_hash_at(t3, BITS == 3u ? 6u : 4u) ^ FLIP_W;
      uint p3 = mul1_hash_at(t7, BITS * 4u) ^ FLIP_W;
      uint p4 = mul1_hash_at(t7, BITS * 3u) ^ FLIP_W;
      uint p5 = mul1_hash_at(t7, BITS * 2u) ^ FLIP_W;
      uint p6 = mul1_hash_at(t7, BITS) ^ FLIP_W;
      uint p7 = mul1_hash_at(t7, 0u) ^ FLIP_W;
      [[unroll]] for (uint t = 0u; t < TN; ++t) {
        acc[t][ni].x = dot4x(acc[t][ni].x, p0, s[t][0], p1, s[t][1], p2, s[t][2], p3, s[t][3]);
        acc[t][ni].y = dot4x(acc[t][ni].y, p4, s[t][0], p5, s[t][1], p6, s[t][2], p7, s[t][3]);
      }
    }
  }

  [[unroll]] for (uint t = 0u; t < TN; ++t)
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      acc[t][ni] += subgroupShuffleXor(acc[t][ni], 1u);
      acc[t][ni] += subgroupShuffleXor(acc[t][ni], 2u);
    }
  float scale[TN];
  [[unroll]] for (uint t = 0u; t < TN; ++t) {
    precise float k = UNSIGNED_ != 0u ? 0.0 : MUL1_K_INV * F32(aBase + uint64_t(t * p.aStrideB)).v[0];
    scale[t] = k;
  }
  if (m == 0u) {
    [[unroll]] for (uint t = 0u; t < TN; ++t)
      [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
        uvec2 r = acc[t][ni];
        // Scaled here, a wave at a time. precise: cpu_fin.comp does the same for
        // sums made by the CPU, and without it the compiler orders the three
        // factors as it likes, even differently for two values of one shader.
        if (UNSIGNED_ == 0u) {
          precise vec2 f = vec2(ivec2(r)) * scale[t];
          r = floatBitsToUint(f);
        }
        s_red[t][sg][ni * 16u + col0] = r.x;
        s_red[t][sg][ni * 16u + col0 + 8u] = r.y;
      }
  }
}
