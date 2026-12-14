// One pass over an expert's trellis for exactly TN tokens (included by
// exl3_gemv_moe_pf.comp once per TN, so nothing in the loop depends on a count).
{
  ivec2 acc[TN][TILES_W];
  [[unroll]] for (uint t = 0u; t < TN; ++t)
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) acc[t][ni] = ivec2(0);

  uint nhi[TILES_W], nlo[TILES_W];  // the next tile row, loaded a step ahead
  {
    U32 T = U32(tBase + uint64_t((sg * NT + nb0) * TILE_U32 * 4u));
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      nhi[ni] = T.v[ni * TILE_U32 + wHi];
      nlo[ni] = T.v[ni * TILE_U32 + wLo];
    }
  }
  for (uint kt = sg; kt < KT; kt += 4u) {
    int s[TN][4];
    [[unroll]] for (uint t = 0u; t < TN; ++t) {
      U16 A1 = U16(aBase + uint64_t(t * p.aStrideB + kt * 16u + EXL3_A1_OFF));
      uint b01 = uint(A1.v[m]), b23 = uint(A1.v[m + 4u]);
      s[t][0] = int(splat_u8(b01));
      s[t][1] = int(splat_u8(b01 >> 8u));
      s[t][2] = int(splat_u8(b23));
      s[t][3] = int(splat_u8(b23 >> 8u));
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
      int p0 = int(mul1_hash_at(t3, 12u) ^ 0x80808080u);
      int p1 = int(mul1_hash_at(t3, BITS == 3u ? 9u : 8u) ^ 0x80808080u);
      int p2 = int(mul1_hash_at(t3, BITS == 3u ? 6u : 4u) ^ 0x80808080u);
      int p3 = int(mul1_hash_at(t7, BITS * 4u) ^ 0x80808080u);
      int p4 = int(mul1_hash_at(t7, BITS * 3u) ^ 0x80808080u);
      int p5 = int(mul1_hash_at(t7, BITS * 2u) ^ 0x80808080u);
      int p6 = int(mul1_hash_at(t7, BITS) ^ 0x80808080u);
      int p7 = int(mul1_hash_at(t7, 0u) ^ 0x80808080u);
      [[unroll]] for (uint t = 0u; t < TN; ++t) {
        acc[t][ni].x = dpa4(acc[t][ni].x, p0, s[t][0], p1, s[t][1], p2, s[t][2], p3, s[t][3]);
        acc[t][ni].y = dpa4(acc[t][ni].y, p4, s[t][0], p5, s[t][1], p6, s[t][2], p7, s[t][3]);
      }
    }
  }

  [[unroll]] for (uint t = 0u; t < TN; ++t)
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      acc[t][ni] += subgroupShuffleXor(acc[t][ni], 1u);
      acc[t][ni] += subgroupShuffleXor(acc[t][ni], 2u);
    }
  float q1s[TN];
  [[unroll]] for (uint t = 0u; t < TN; ++t) q1s[t] = F32(aBase + uint64_t(t * p.aStrideB)).v[0];
  if (m == 0u) {
    [[unroll]] for (uint t = 0u; t < TN; ++t)
      [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
        vec2 val = MUL1_K_INV * (q1s[t] * vec2(acc[t][ni]));
        s_red[t][sg][ni * 16u + col0] = val.x;
        s_red[t][sg][ni * 16u + col0 + 8u] = val.y;
      }
  }
}
