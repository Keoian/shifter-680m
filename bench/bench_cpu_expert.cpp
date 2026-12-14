// How fast the CPU computes an EXL3 3-bit expert (one token) from host memory:
// the alternative to sending its 1.15 MiB over the bus. Checks the AVX2 kernel
// against a plain one, then times whole experts on 1..N threads.
//   build/bench_cpu_expert [experts]
#include "../src/cpu_experts.hpp"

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

// The engine's kernel: four phases, whose sums the card adds. cols: how many
// columns a call covers, as the pool cuts the work.
static void fast(const uint32_t *w, const int8_t *const *a, uint32_t nTok, uint32_t K, uint32_t N, int32_t *part, int32_t *const *out) {
  for (uint32_t t = 0; t < nTok; ++t) std::memset(out[t], 0, N * 4);
  for (uint32_t ph = 0; ph < 4; ++ph)
    for (uint32_t h = 0; h < 2; ++h) {
      int32_t *o[cpux::MaxTok];
      for (uint32_t t = 0; t < nTok; ++t) o[t] = part + t * N;
      cpux::sums(w, a, nTok, K, N, ph, h * N / 2, (h + 1) * N / 2, o);
      for (uint32_t t = 0; t < nTok; ++t)
        for (uint32_t n = h * N / 2; n < (h + 1) * N / 2; ++n) out[t][n] += o[t][n];
    }
}

int main(int argc, char **argv) {
  const uint32_t E = argc > 1 ? uint32_t(std::atoi(argv[1])) : 400; // far more than the caches hold
  const uint32_t mat = 2048 * 512 * 3 / 32;                           // words
  std::vector<uint32_t> w(size_t(E) * 3 * mat);
  std::vector<int8_t> a(size_t(2048) * cpux::MaxTok);
  std::vector<int32_t> part(size_t(2048) * cpux::MaxTok), many(size_t(2048) * cpux::MaxTok);
  std::mt19937 rng(1);
  for (auto &x : w) x = rng();
  for (auto &x : a) x = int8_t(int(rng() % 255) - 127);
  std::vector<int32_t> r0(2048);
  for (int down = 0; down < 2; ++down) {
    const uint32_t K = down ? 512 : 2048, N = down ? 2048 : 512;
    bool ok = true;
    for (uint32_t nTok = 1; nTok <= cpux::MaxTok; ++nTok) {
      const int8_t *act[cpux::MaxTok];
      int32_t *out[cpux::MaxTok];
      for (uint32_t t = 0; t < nTok; ++t) act[t] = a.data() + t * 2048, out[t] = many.data() + t * N;
      fast(w.data(), act, nTok, K, N, part.data(), out);
      for (uint32_t t = 0; t < nTok; ++t) {
        plain(w.data(), act[t], K, N, r0.data());
        ok = ok && !std::memcmp(r0.data(), out[t], N * 4);
      }
    }
    std::printf("%s, 1 to %u tokens: %s\n", down ? "down" : "gate/up", cpux::MaxTok, ok ? "same sums as the plain kernel" : "WRONG");
  }
  const uint32_t hw = std::thread::hardware_concurrency();
  for (uint32_t nt : {1u, 2u, 4u, 6u, 8u, hw}) {
    std::vector<double> runs; // the median of 7
    for (int rep = 0; rep < 7; ++rep) {
    std::atomic<uint32_t> ready{0}, go{0};
    std::vector<std::thread> th;
    for (uint32_t i = 0; i < nt; ++i)
      th.emplace_back([&, i] {
        std::vector<int32_t> out(2048), tmp(2048);
        const int8_t *act[1] = {a.data()};
        int32_t *o[1] = {out.data()};
        ready++;
        while (!go) _mm_pause();
        for (uint32_t e = i; e < E; e += nt) { // whole experts a thread: the best case, no waiting for each other
          const uint32_t *p = w.data() + size_t(e) * 3 * mat;
          fast(p, act, 1, 2048, 512, tmp.data(), o);
          fast(p + mat, act, 1, 2048, 512, tmp.data(), o);
          fast(p + 2 * mat, act, 1, 512, 2048, tmp.data(), o);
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
