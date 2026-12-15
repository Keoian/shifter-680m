// 6-bit dense weights (ENGINE_DENSE6): the codes of an INT8 row that are multiples
// of 4, packed 16 to 12 bytes. Words 0 and 1 hold the upper four bits of every
// weight, word 2 the two bits below them:
//   word 0 byte k: weight k (bits 0-3), weight 4 + k (bits 4-7); word 1 the same for 8 + k and 12 + k
//   word 2 byte k: weights k, 4 + k, 8 + k, 12 + k, two bits each from bit 0
// Unpacked, they are the INT8 codes the kernels for 8 bits read: the same sums.
uvec4 i6_unpack(uvec3 p) {
  return uvec4(((p.x << 4u) & 0xF0F0F0F0u) | ((p.z << 2u) & 0x0C0C0C0Cu),
               (p.x & 0xF0F0F0F0u) | (p.z & 0x0C0C0C0Cu),
               ((p.y << 4u) & 0xF0F0F0F0u) | ((p.z >> 2u) & 0x0C0C0C0Cu),
               (p.y & 0xF0F0F0F0u) | ((p.z >> 4u) & 0x0C0C0C0Cu));
}
// The INT8 code of column `col` of a packed row.
int i6_at(uint64_t row, uint col) {
  uint64_t g = row + uint64_t(col >> 4u) * 12u;
  uint j = col & 15u, t = j >> 2u, k = j & 3u;
  uint h = uint(U8(g + (t >> 1u) * 4u + k).v[0]), l = uint(U8(g + 8u + k).v[0]);
  uint b = (((t & 1u) != 0u ? h >> 4u : h & 15u) << 4u) | (((l >> (2u * t)) & 3u) << 2u);
  return int(b << 24u) >> 24;
}
