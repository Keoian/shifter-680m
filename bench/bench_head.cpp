// The writing path's output head alone: exl3_gemv_b with a fixed T (the spec
// constants the engine uses: BITS 4, FIXED_T 1, N_WAVES 2 or 4 at T = 5,
// DIRECT3 1), 248,320 rows of K = 2,048 for T tokens, every weight in VRAM.
//   bench_head [T] [SPV] [N_WAVES]
#include "../src/vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct Exl3GemvBPush { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T; };

int main(int argc, char **argv) {
  const uint32_t T = argc > 1 ? uint32_t(std::atoi(argv[1])) : 5;
  const std::string spv = argc > 2 ? argv[2] : "build/spv/exl3_gemv_b.spv";
  const uint32_t nw = argc > 3 ? uint32_t(std::atoi(argv[3])) : (T >= 5 ? 4u : 2u);
  const uint32_t K = 2048, N = 248320, rec = 4608;
  const size_t wBytes = size_t(K) * N / 2; // 4 bits a weight
  vk::Gpu gpu;
  std::mt19937 rng(2);
  vk::Buffer W = gpu.alloc(wBytes, "trellis"), A = gpu.alloc(size_t(T) * rec, "records"), SVH = gpu.alloc(size_t(N) * 2, "svh"),
             O = gpu.alloc(size_t(T) * N * 4, "out");
  {
    std::vector<uint32_t> v(size_t(16) << 18);
    for (size_t at = 0; at < wBytes; at += v.size() * 4) {
      for (auto &x : v) x = uint32_t(rng());
      gpu.upload(W, at, v.data(), std::min(wBytes - at, v.size() * 4));
    }
    std::vector<uint8_t> r(size_t(T) * rec, 0);
    std::normal_distribution<float> g(0.f, 32.f);
    for (uint32_t t = 0; t < T; ++t) {
      int sum = 0;
      for (uint32_t k = 0; k < K; ++k) { int q = std::max(-127, std::min(127, int(g(rng)))); r[size_t(t) * rec + 16 + k] = uint8_t(int8_t(q)); sum += q; }
      const float h[3] = {0.01f, 0.f, 0.01f * float(sum)};
      std::memcpy(&r[size_t(t) * rec], h, 12);
    }
    gpu.upload(A, 0, r.data(), r.size());
    std::vector<uint16_t> s(N, 0x3c00);
    gpu.upload(SVH, 0, s.data(), s.size() * 2);
  }
  const uint32_t uni = std::getenv("HEAD_UNI") ? uint32_t(std::atoi(std::getenv("HEAD_UNI"))) : 0u;
  auto pl = gpu.pipeline(spv, sizeof(Exl3GemvBPush), {4u, T, 1u, 1u, nw, 1u, uni});
  Exl3GemvBPush pp{W.address, A.address, SVH.address, O.address, 0, 0, 0, K, N, 0u, rec, N, 0u, T};
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    gpu.begin();
    for (int i = 0; i < 10; ++i) { gpu.dispatch(pl, pp, N / 128, 1); gpu.barrier(); }
    auto t0 = std::chrono::steady_clock::now();
    gpu.submit_wait();
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 10);
  }
  std::vector<float> o(size_t(T) * N);
  gpu.download(O, 0, o.data(), o.size() * 4);
  double cs = 0;
  for (float x : o) cs += x;
  if (const char *d = std::getenv("HEAD_DUMP"))
    if (FILE *f = std::fopen(d, "wb")) { std::fwrite(o.data(), 4, o.size(), f); std::fclose(f); }
  std::printf("head, T %u, N_WAVES %u: %.3f ms (%.0f GB/s of weights, %.1f G weights/s) | checksum %.6g\n", T, nw, best, wBytes / best / 1e6,
              double(K) * N / best / 1e6, cs);
  return 0;
}
