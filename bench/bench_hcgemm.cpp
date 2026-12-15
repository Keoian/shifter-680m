// The reading path's HC up-projection with the stream mix (qwen4_hc_up_mix_gemm
// on RDNA: 8,192 rows of 256 for T tokens, sigmoid gates, 4-stream collapse),
// timed with N outliers a token (HC_OUT): how much its outlier epilogue costs.
//   bench_hcgemm [T] [SPV]
#include "../src/vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct HcUpMixGemmPush { uint64_t w, a8, scaleOut, wu, xn, out; uint32_t H, T; };

int main(int argc, char **argv) {
  const uint32_t T = argc > 1 ? uint32_t(std::atoi(argv[1])) : 2048;
  const std::string spv = argc > 2 ? argv[2] : "build/spv/qwen4_hc_up_mix_gemm_rdna2.spv";
  const uint32_t H = 2048, N = 4 * H, LR = 256, rec = 768, U = 32;
  const uint32_t no = std::getenv("HC_OUT") ? uint32_t(std::atoi(std::getenv("HC_OUT"))) : 0;
  std::mt19937 rng(9);
  std::uniform_int_distribution<int> b(-127, 127);
  std::vector<int8_t> w(size_t(N) * LR), wu(size_t(U) * N);
  for (auto &x : w) x = int8_t(b(rng));
  // the union's rows: column col_u of every weight row
  std::vector<uint32_t> ucol(U);
  for (uint32_t u = 0; u < U; ++u) ucol[u] = (u * 37 + 5) % LR;
  for (uint32_t u = 0; u < U; ++u)
    for (uint32_t n = 0; n < N; ++n) wu[size_t(u) * N + n] = w[size_t(n) * LR + ucol[u]];
  std::vector<uint16_t> so(N, 0x3c00);
  std::vector<uint8_t> a8(size_t(T) * rec, 0);
  for (uint32_t t = 0; t < T; ++t) {
    uint8_t *r = &a8[size_t(t) * rec];
    float s = 0.01f;
    std::memcpy(r, &s, 4);
    std::memcpy(r + 4, &no, 4);
    for (uint32_t q = 0; q < no; ++q) {
      uint32_t u = (q * 7 + t) % U, c = ucol[u]; float v = 3.0f;
      std::memcpy(r + 8 + 4 * q, &c, 4);
      std::memcpy(r + 136 + 4 * q, &v, 4);
      std::memcpy(r + 264 + 4 * q, &u, 4);
      r[512 + c] = 0;
    }
    for (uint32_t k = 0; k < LR; ++k) {
      bool out = false;
      for (uint32_t q = 0; q < no; ++q) out |= ucol[(q * 7 + t) % U] == k;
      if (!out) r[512 + k] = uint8_t(b(rng));
    }
  }
  std::vector<uint16_t> xn(size_t(T) * N, 0x3c00);
  vk::Gpu gpu;
  auto up = [&](const void *p, size_t n_, const char *nm) { vk::Buffer bb = gpu.alloc(n_, nm); gpu.upload(bb, 0, p, n_); return bb; };
  vk::Buffer W = up(w.data(), w.size(), "w"), WU = up(wu.data(), wu.size(), "wu"), SO = up(so.data(), so.size() * 2, "so"),
             A8 = up(a8.data(), a8.size(), "a8"), XN = up(xn.data(), xn.size() * 2, "xn"), OUT = gpu.alloc(size_t(T) * H * 2, "out");
  const uint32_t sparse4 = std::getenv("HC_SPARSE4") ? uint32_t(std::atoi(std::getenv("HC_SPARSE4"))) : 0u;
  auto pl = gpu.pipeline(spv, sizeof(HcUpMixGemmPush), {1u, rec, 16u, 1u, sparse4});
  HcUpMixGemmPush pp{W.address, A8.address, SO.address, WU.address, XN.address, OUT.address, H, T};
  double best = 1e30;
  for (int rep = 0; rep < 5; ++rep) {
    gpu.begin();
    for (int i = 0; i < 20; ++i) { gpu.dispatch(pl, pp, H / 32, (T + 63) / 64); gpu.barrier(); }
    auto t0 = std::chrono::steady_clock::now();
    gpu.submit_wait();
    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
  }
  std::vector<uint16_t> o(size_t(T) * H);
  gpu.download(OUT, 0, o.data(), o.size() * 2);
  if (const char *d = std::getenv("HC_DUMP"))
    if (FILE *f = std::fopen(d, "wb")) { std::fwrite(o.data(), 2, o.size(), f); std::fclose(f); }
  const double macs = double(T) * N * LR;
  std::printf("T %u, %u outliers a token: %.1f us (%.2f TOPS)\n", T, no, best, 2 * macs / best / 1e6);
  return 0;
}
