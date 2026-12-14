// One pass over an expert's trellis for exactly TN tokens (included by
// exl3_gemv_moe_pf.comp once per TN, so nothing in the loop depends on a count).
{
  ivec2 acc[TN][TILES_W];
  [[unroll]] for (uint t = 0u; t < TN; ++t)
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) acc[t][ni] = ivec2(0);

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
    U32 T = U32(tBase + uint64_t((kt * NT + nb0) * TILE_U32 * 4u));
    uint hi[TILES_W], lo[TILES_W];
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      hi[ni] = T.v[ni * TILE_U32 + wHi];
      lo[ni] = T.v[ni * TILE_U32 + wLo];
    }
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      uint t3, t7;  // the lane's eight codes: 0..2 from t3, 3..7 from t7
      if (BITS == 3u) {
        uint64_t m64 = (uint64_t(hi[ni]) << 32ul) | uint64_t(lo[ni]);
        t7 = uint(m64 >> sh);
        t3 = uint(m64 >> (sh + 9u));
      } else {
        t7 = lo[ni];
        t3 = (lo[ni] >> 16u) | (hi[ni] << 16u);
      }
      int p0 = int(mul1_hash_at(t3, BITS == 3u ? 12u : 12u) ^ 0x80808080u);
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

  [[unroll]] for (uint t = 0u; t < TN; ++t) {
    float q1s = F32(aBase + uint64_t(t * p.aStrideB)).v[0];
    [[unroll]] for (uint ni = 0u; ni < TILES_W; ++ni) {
      ivec2 a = acc[t][ni];
      a += subgroupShuffleXor(a, 1u);
      a += subgroupShuffleXor(a, 2u);
      if (m == 0u) {
        vec2 val = MUL1_K_INV * (q1s * vec2(a));
        s_red[t][sg][ni * 16u + col0] = val.x;
        s_red[t][sg][ni * 16u + col0 + 8u] = val.y;
      }
    }
  }
}
