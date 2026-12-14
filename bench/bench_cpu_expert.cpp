// How fast the CPU computes an EXL3 3-bit expert (one token) from host memory:
// the alternative to sending its 1.15 MiB over the bus. Checks the AVX2 kernel
// against a plain one, then times whole experts on 1..N threads.
//   build/bench_cpu_expert [experts]
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// A tile is 16 inputs x 16 columns in 24 words; lane l (0..31) holds 8 codes of
// 16 bits, 3 bits apart: codes 0..3 for column l/4, 4..7 for column l/4 + 8, for
// the inputs 2m, 2m+1, 2m+8, 2m+9 with m = l%4 (see exl3_gemv_moe_body.glsl).
static inline uint32_t wrap(uint32_t i) { return i >= 24 ? i - 24 : i; }
static inline uint64_t lane_bits(const uint32_t *t, uint32_t l) {
  const uint32_t b1 = (l * 8 + 257) * 3;
  const uint64_t m = (uint64_t(t[wrap((b1 - 16) >> 5)]) << 32) | t[wrap((b1 + 20) >> 5)];
  return m >> ((0u - (b1 + 21)) & 31);
}

static void plain(const uint32_t *w, const int8_t *a, uint32_t K, uint32_t N, int32_t *out) {
  std::memset(out, 0, N * 4);
  for (uint32_t kt = 0; kt < K / 16; ++kt)
    for (uint32_t nt = 0; nt < N / 16; ++nt) {
      const uint32_t *t = w + (size_t(kt) * (N / 16) + nt) * 24;
      for (uint32_t l = 0; l < 32; ++l) {
        const uint64_t bits = lane_bits(t, l);
        for (uint32_t j = 0; j < 8; ++j) {
          const uint32_t h = uint32_t((bits >> (3 * (7 - j))) & 0xFFFF) * 0x83DCD12Du;
          const int s = int((h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + (h >> 24)) - 512;
          const uint32_t k = kt * 16 + 2 * (l & 3) + (j & 1) + ((j & 2) ? 8 : 0);
          out[nt * 16 + (l >> 2) + (j >= 4 ? 8 : 0)] += a[k] * s;
        }
      }
    }
}

// The same, columns [n0, n1) (multiples of 16). Read as big-endian words the tile
// is one cyclic bit stream in which lane l's codes end at byte 3 l + 3, so a
// byte shuffle fetches them for eight lanes at once.
static void fast(const uint32_t *w, const int8_t *a, uint32_t K, uint32_t N, uint32_t n0, uint32_t n1, int32_t *out) {
  const __m256i lo8 = _mm256_set1_epi16(0xFF), cl = _mm256_set1_epi16(int16_t(0xD12D)), ch = _mm256_set1_epi16(int16_t(0x83DC)),
                mid = _mm256_set1_epi16(512);
  const __m256i swap = _mm256_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
  // from 16 bytes starting at 3 l - 2: the last 4 of a lane's 5 bytes (codes 4..7), the first 4 (codes 0..3)
  const __m256i pickA = _mm256_broadcastsi128_si256(_mm_setr_epi8(4, 3, 2, 1, 7, 6, 5, 4, 10, 9, 8, 7, 13, 12, 11, 10));
  const __m256i pickB = _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 6, 5, 4, 3, 9, 8, 7, 6, 12, 11, 10, 9));
  std::memset(out + n0, 0, (n1 - n0) * 4);
  for (uint32_t kt = 0; kt < K / 16; ++kt) {
    const int8_t *x = a + kt * 16;
    __m256i act[2];
    for (int half = 0; half < 2; ++half) {
      int16_t v[16];
      for (int i = 0; i < 16; ++i) v[i] = x[2 * ((i >> 1) & 3) + (i & 1) + half * 8];
      act[half] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(v));
    }
    for (uint32_t nt = n0 / 16; nt < n1 / 16; ++nt) {
      const uint8_t *t = reinterpret_cast<const uint8_t *>(w + (size_t(kt) * (N / 16) + nt) * 24);
      alignas(32) uint8_t buf[32 + 96 + 32];
      uint8_t *b = buf + 32;
      for (int i = 0; i < 3; ++i)
        _mm256_store_si256(reinterpret_cast<__m256i *>(b + i * 32),
                           _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(t + i * 32)), swap));
      b[-2] = t[94 ^ 3], b[-1] = t[95 ^ 3];
      __m256i sum[4][4];
      for (int g = 0; g < 4; ++g) {
        const __m256i r = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + g * 24 - 2))),
            _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + g * 24 + 10)), 1);
        const __m256i A = _mm256_shuffle_epi8(r, pickA), B = _mm256_shuffle_epi8(r, pickB);
        // the 16 bits from bit s up in the low half, from bit s - 3 up in the high half
        const __m256i c[4] = {_mm256_blend_epi16(_mm256_srli_epi32(B, 13), _mm256_slli_epi32(B, 6), 0xAA),
                              _mm256_blend_epi16(_mm256_srli_epi32(B, 7), _mm256_slli_epi32(B, 12), 0xAA),
                              _mm256_blend_epi16(_mm256_srli_epi32(A, 9), _mm256_slli_epi32(A, 10), 0xAA),
                              _mm256_blend_epi16(_mm256_srli_epi32(A, 3), _mm256_slli_epi32(A, 16), 0xAA)};
        for (int q = 0; q < 4; ++q) {
          const __m256i hl = _mm256_mullo_epi16(c[q], cl), hh = _mm256_add_epi16(_mm256_mulhi_epu16(c[q], cl), _mm256_mullo_epi16(c[q], ch));
          const __m256i v = _mm256_sub_epi16(
              _mm256_add_epi16(_mm256_add_epi16(_mm256_and_si256(hl, lo8), _mm256_srli_epi16(hl, 8)),
                               _mm256_add_epi16(_mm256_and_si256(hh, lo8), _mm256_srli_epi16(hh, 8))), mid);
          sum[q][g] = _mm256_madd_epi16(v, act[q & 1]);
        }
      }
      for (int half = 0; half < 2; ++half) {
        __m256i s4[4];
        for (int g = 0; g < 4; ++g) s4[g] = _mm256_add_epi32(sum[half * 2][g], sum[half * 2 + 1][g]);
        const __m256i r = _mm256_permutevar8x32_epi32(
            _mm256_hadd_epi32(_mm256_hadd_epi32(s4[0], s4[1]), _mm256_hadd_epi32(s4[2], s4[3])),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        __m256i *o = reinterpret_cast<__m256i *>(out + nt * 16 + half * 8);
        _mm256_storeu_si256(o, _mm256_add_epi32(_mm256_loadu_si256(o), r));
      }
    }
  }
}

int main(int argc, char **argv) {
  const uint32_t E = argc > 1 ? uint32_t(std::atoi(argv[1])) : 400; // far more than the caches hold
  const uint32_t mat = 2048 * 512 * 3 / 32;                           // words
  std::vector<uint32_t> w(size_t(E) * 3 * mat);
  std::vector<int8_t> a(2048);
  std::mt19937 rng(1);
  for (auto &x : w) x = rng();
  for (auto &x : a) x = int8_t(int(rng() % 255) - 127);
  std::vector<int32_t> r0(2048), r1(2048);
  for (int down = 0; down < 2; ++down) {
    const uint32_t K = down ? 512 : 2048, N = down ? 2048 : 512;
    plain(w.data(), a.data(), K, N, r0.data());
    fast(w.data(), a.data(), K, N, 0, N, r1.data());
    std::printf("%s: %s\n", down ? "down" : "gate/up", std::memcmp(r0.data(), r1.data(), N * 4) ? "WRONG" : "same sums as the plain kernel");
  }
  const uint32_t hw = std::thread::hardware_concurrency();
  for (uint32_t nt : {1u, 2u, 4u, 6u, 8u, hw}) {
    std::vector<double> runs; // the median of 7
    for (int rep = 0; rep < 7; ++rep) {
    std::atomic<uint32_t> ready{0}, go{0};
    std::vector<std::thread> th;
    for (uint32_t i = 0; i < nt; ++i)
      th.emplace_back([&, i] {
        std::vector<int32_t> out(2048);
        ready++;
        while (!go) _mm_pause();
        for (uint32_t e = i; e < E; e += nt) { // whole experts a thread: the best case, no waiting for each other
          const uint32_t *p = w.data() + size_t(e) * 3 * mat;
          fast(p, a.data(), 2048, 512, 0, 512, out.data());
          fast(p + mat, a.data(), 2048, 512, 0, 512, out.data());
          fast(p + 2 * mat, a.data(), 512, 2048, 0, 2048, out.data());
        }
      });
    while (ready < nt) std::this_thread::yield();
    const auto t0 = std::chrono::steady_clock::now();
    go = 1;
    for (auto &t : th) t.join();
    runs.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(runs.begin(), runs.end());
    const double s = runs[3];
    std::printf("%2u threads: %6.1f us an expert, %5.1f GB/s  (%.1f to %.1f us)\n", nt, s * 1e6 / E, double(E) * 3 * mat * 4 / s / 1e9,
                runs.front() * 1e6 / E, runs.back() * 1e6 / E);
  }
  return 0;
}
