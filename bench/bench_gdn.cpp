// The writing path's delta-net core for T tokens, kernel by kernel: gdn_conv_b
// (8,192 channels, kernel 4, q/k L2 norms) and the recurrence (gdn_rec_s_pf,
// 32 heads of 128 x 128 FP32 state), each 200 times with a barrier after it,
// and the pair back to back as the engine runs them.
//   bench_gdn [T] [REC_SPV]
#include "../src/vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

struct ConvBPush { uint64_t x, w, ring, y, ringOut; uint32_t C, qkHeads, dk, T, xStride; float eps; };
struct RecSPush { uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out, normW, gate; uint32_t qkHeads, vHeads, T, C, gateStride; float eps; };

int main(int argc, char **argv) {
  const uint32_t T = argc > 1 ? uint32_t(std::atoi(argv[1])) : 5;
  const std::string recSpv = argc > 2 ? argv[2] : "build/spv/gdn_rec_s_pf.spv";
  const uint32_t C = 8192, QK = 16, VH = 32;
  std::mt19937 rng(4);
  std::normal_distribution<float> g(0.f, 0.3f);
  auto rnd = [&](size_t n) { std::vector<float> v(n); for (auto &x : v) x = g(rng); return v; };
  vk::Gpu gpu;
  auto up = [&](const std::vector<float> &v, const char *nm) { vk::Buffer b = gpu.alloc(v.size() * 4, nm); gpu.upload(b, 0, v.data(), v.size() * 4); return b; };
  vk::Buffer X = up(rnd(size_t(T) * C), "qkv"), W = up(rnd(size_t(C) * 4), "convw"), RING = up(rnd(size_t(3) * C), "ring"),
             Y = gpu.alloc(size_t(T) * C * 4, "conv"), RINGO = gpu.alloc(size_t(3) * C * 4, "ringo"),
             AB = up(rnd(size_t(T) * 2 * VH), "ab"), ALOG = up(rnd(VH), "alog"), DTB = up(rnd(VH), "dtb"),
             S = up(rnd(size_t(VH) * 128 * 128), "state"), S2 = gpu.alloc(size_t(VH) * 128 * 128 * 4, "state out"),
             O = gpu.alloc(size_t(T) * VH * 128 * 4, "out"), NW = up(rnd(64), "normw"), Z = up(rnd(size_t(T) * VH * 128), "gate");
  auto conv = gpu.pipeline("build/spv/gdn_conv_b.spv", sizeof(ConvBPush), {0u, 0u});
  const RecSPush rc{Y.address, AB.address, ALOG.address, DTB.address, S.address, S2.address, O.address, NW.address, Z.address, QK, VH, T, C, VH * 128, 1e-6f};
  // GDN_SPLIT=J: J workgroups a head (the recurrence's JSPLIT) and the norm in gdn_norm_gate
  const uint32_t js = std::getenv("GDN_SPLIT") ? uint32_t(std::atoi(std::getenv("GDN_SPLIT"))) : 1u;
  auto rec = gpu.pipeline(recSpv, sizeof(RecSPush), {1u, js, 512u / js});
  struct NormPush { uint64_t out, normW, gate; uint32_t vHeads, gateStride; float eps; };
  auto norm = js > 1 ? gpu.pipeline("build/spv-split/gdn_norm_gate.spv", sizeof(NormPush), {1u}) : vk::Pipeline{};
  auto recAll = [&] {
    gpu.dispatch(rec, rc, VH * js);
    if (js > 1) { gpu.barrier(); gpu.dispatch(norm, NormPush{O.address, NW.address, Z.address, VH, VH * 128, 1e-6f}, VH, T); }
  };
  ConvBPush cv{X.address, W.address, RING.address, Y.address, RINGO.address, C, QK, 128, T, C, 1e-6f};
  auto timeIt = [&](auto &&f) {
    double best = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
      gpu.begin();
      for (int i = 0; i < 200; ++i) { f(); gpu.barrier(); }
      auto t0 = std::chrono::steady_clock::now();
      gpu.submit_wait();
      best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
    }
    return best;
  };
  const double tc = timeIt([&] { gpu.dispatch(conv, cv, C / 128); });
  const double tr = timeIt([&] { recAll(); });
  const double tb = timeIt([&] { gpu.dispatch(conv, cv, C / 128); gpu.barrier(); recAll(); });
  // one clean step for the outputs and the new state
  { std::vector<float> st(size_t(VH) * 128 * 128); std::mt19937 r2(8); std::normal_distribution<float> g2(0.f, 0.3f); for (auto &x : st) x = g2(r2); gpu.upload(S, 0, st.data(), st.size() * 4); }
  gpu.begin(); gpu.dispatch(conv, cv, C / 128); gpu.barrier(); recAll(); gpu.submit_wait();
  std::vector<float> o(size_t(T) * VH * 128), so(size_t(VH) * 128 * 128);
  gpu.download(O, 0, o.data(), o.size() * 4);
  gpu.download(S2, 0, so.data(), so.size() * 4);
  if (const char *d = std::getenv("GDN_DUMP"))
    if (FILE *f = std::fopen(d, "wb")) { std::fwrite(o.data(), 4, o.size(), f); std::fwrite(so.data(), 4, so.size(), f); std::fclose(f); }
  std::printf("T %u: conv %.1f us, recurrence %.1f us, both %.1f us (x30 layers: %.2f ms a round)\n", T, tc, tr, tb, tb * 30 / 1000);
  return 0;
}
