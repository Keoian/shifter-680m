// The hyper-connection mix of the writing path, kernel by kernel, at the
// model's sizes (H 2048, 4 streams, low rank 256): the down projection
// (gemv_i8_b[_pf], 260 rows of 8,192) and the up projection with the stream
// collapse (qwen4_hc_up_mix_dec[_pf], 8,192 rows of 256), for BT tokens.
// Each is dispatched 400 times with a barrier after each, as the engine does.
//   bench_hc [BT] [DOWN_SPV] [UP_SPV]
#include "../src/vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct GemvI8BPush { uint64_t w, a8, scaleOut, out; uint32_t K, rows, a8Stride, outStride; };
struct HcUpMixDecPush { uint64_t w, a8, scaleOut, xn, out; uint32_t H, pad_; };

int main(int argc, char **argv) {
  const uint32_t BT = argc > 1 ? uint32_t(std::atoi(argv[1])) : 4;
  const std::string downSpv = argc > 2 ? argv[2] : "build/spv/gemv_i8_b_pf.spv";
  const std::string upSpv = argc > 3 ? argv[3] : "build/spv/qwen4_hc_up_mix_dec_pf.spv";
  const uint32_t H = 2048, HCD = 4 * H, LR = 256, rows = LR + 4, rec8k = 8704, rec256 = 768;
  std::mt19937 rng(5);
  std::uniform_int_distribution<int> b(-127, 127);
  std::vector<int8_t> wd(size_t(rows) * HCD), wu(size_t(HCD) * LR);
  for (auto &x : wd) x = int8_t(b(rng));
  for (auto &x : wu) x = int8_t(b(rng));
  std::vector<uint16_t> so(HCD, 0x3c00 /* bf16 ~1/128 */);
  std::vector<uint8_t> a8(size_t(BT) * rec8k, 0), a8u(size_t(BT) * rec256, 0);
  for (uint32_t t = 0; t < BT; ++t) {
    float s = 0.01f;
    std::memcpy(&a8[size_t(t) * rec8k], &s, 4);
    std::memcpy(&a8u[size_t(t) * rec256], &s, 4);
    uint32_t n = 3;
    std::memcpy(&a8[size_t(t) * rec8k + 4], &n, 4);
    std::memcpy(&a8u[size_t(t) * rec256 + 4], &n, 4);
    for (uint32_t k = 0; k < 3; ++k) {
      uint32_t c = 100 * k + t; float v = 2.5f;
      std::memcpy(&a8[size_t(t) * rec8k + 8 + 4 * k], &c, 4);
      std::memcpy(&a8[size_t(t) * rec8k + 136 + 4 * k], &v, 4);
      std::memcpy(&a8u[size_t(t) * rec256 + 8 + 4 * k], &c, 4);
      std::memcpy(&a8u[size_t(t) * rec256 + 136 + 4 * k], &v, 4);
    }
    for (uint32_t k = 0; k < HCD; ++k) a8[size_t(t) * rec8k + 512 + k] = uint8_t(b(rng));
    for (uint32_t k = 0; k < LR; ++k) a8u[size_t(t) * rec256 + 512 + k] = uint8_t(b(rng));
  }
  std::vector<uint16_t> xn(size_t(BT) * HCD, 0x3c00);
  vk::Gpu gpu;
  auto up = [&](const void *p, size_t n_, const char *w) { vk::Buffer bb = gpu.alloc(n_, w); gpu.upload(bb, 0, p, n_); return bb; };
  vk::Buffer WD = up(wd.data(), wd.size(), "wd"), WU = up(wu.data(), wu.size(), "wu"), SO = up(so.data(), so.size() * 2, "so"),
             A8 = up(a8.data(), a8.size(), "a8"), A8U = up(a8u.data(), a8u.size(), "a8u"), XN = up(xn.data(), xn.size() * 2, "xn"),
             DI = gpu.alloc(size_t(BT) * rows * 4, "di"), OUT = gpu.alloc(size_t(BT) * H * 4, "out");
  auto pd = gpu.pipeline(downSpv, sizeof(GemvI8BPush), {BT});
  auto pu = gpu.pipeline(upSpv, sizeof(HcUpMixDecPush), {BT, 1u, rec256});
  GemvI8BPush gd{WD.address, A8.address, SO.address, DI.address, HCD, rows, rec8k, rows};
  HcUpMixDecPush gu{WU.address, A8U.address, SO.address, XN.address, OUT.address, H, 0};
  auto timeIt = [&](auto &&rec) {
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      gpu.begin();
      for (int i = 0; i < 400; ++i) { rec(); gpu.barrier(); }
      auto t0 = std::chrono::steady_clock::now();
      gpu.submit_wait();
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400);
    }
    return best;
  };
  const double td = timeIt([&] { gpu.dispatch(pd, gd, (rows + 3) / 4); });
  const double tu = timeIt([&] { gpu.dispatch(pu, gu, H / 8); });
  const double tb = timeIt([&] { gpu.dispatch(pd, gd, (rows + 3) / 4); gpu.barrier(); gpu.dispatch(pu, gu, H / 8); });
  std::vector<float> o(size_t(BT) * rows), o2(size_t(BT) * H);
  gpu.download(DI, 0, o.data(), o.size() * 4);
  gpu.download(OUT, 0, o2.data(), o2.size() * 4);
  double cs = 0, cs2 = 0;
  for (float v : o) cs += v;
  for (float v : o2) cs2 += v;
  std::printf("BT %u: down %.1f us (%.2f MB, %.0f GB/s) | up+mix %.1f us (%.2f MB, %.0f GB/s) | both %.1f us | checksums %.6g %.6g\n", BT, td,
              wd.size() / 1e6, wd.size() / td / 1e3, tu, wu.size() / 1e6, wu.size() / tu / 1e3, tb, cs, cs2);
  return 0;
}
