// attn_dec on the same cache in 16 bits and in 8 bits (kv8.glsl): the 16-bit
// cache holds exactly what the 8-bit one decodes to, so the outputs must agree.
#include "../src/vk.hpp"

#include <immintrin.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct AttnPush { uint64_t q, kcache, vcache, part; uint32_t nh, nkv, n, capacity, chunks; uint64_t kscale = 0, vscale = 0; };
static uint16_t h(float x) { return uint16_t(_cvtss_sh(x, 0)); }

int main() {
  vk::Gpu gpu;
  const uint32_t nh = 16, nkv = 2, cap = 512, n = 300, chunks = (n + 127) / 128;
  std::mt19937 rng(7);
  std::normal_distribution<float> g(0.f, 1.f);
  std::vector<float> q(nh * 256), sc(nkv * cap * 2);
  for (auto &x : q) x = g(rng);
  std::vector<int8_t> c8(size_t(nkv) * cap * 256 * 2);
  std::vector<uint16_t> c16(size_t(nkv) * cap * 256 * 2);
  for (int kv = 0; kv < 2; ++kv)
    for (uint32_t r = 0; r < nkv * cap; ++r) {
      float row[256], mx = 0;
      for (auto &x : row) x = g(rng) * (kv ? 3.f : 1.f), mx = std::max(mx, std::fabs(x));
      const float s = mx / 127.f;
      sc[kv * nkv * cap + r] = s;
      for (int d = 0; d < 256; ++d) {
        const int qq = int(std::lrint(row[d] / s));
        c8[(size_t(kv) * nkv * cap + r) * 256 + d] = int8_t(qq);
        c16[(size_t(kv) * nkv * cap + r) * 256 + d] = h(float(qq) * s);
      }
    }
  auto up = [&](const void *p, size_t n_, const char *w) { vk::Buffer b = gpu.alloc(n_, w); gpu.upload(b, 0, p, n_); return b; };
  vk::Buffer Q = up(q.data(), q.size() * 4, "q"), K16 = up(c16.data(), c16.size() * 2, "c16"), K8 = up(c8.data(), c8.size(), "c8"),
             S = up(sc.data(), sc.size() * 4, "s"), P16 = gpu.alloc(size_t(nh) * chunks * 258 * 4, "p16"), P8 = gpu.alloc(size_t(nh) * chunks * 258 * 4, "p8");
  auto p16 = gpu.pipeline("build/spv/attn_dec.spv", sizeof(AttnPush), {});
  gpu.set_kv8(true);
  auto p8 = gpu.pipeline("build/spv/attn_dec.spv", sizeof(AttnPush), {});
  const uint64_t half16 = uint64_t(nkv) * cap * 512, half8 = uint64_t(nkv) * cap * 256;
  gpu.begin();
  gpu.dispatch(p16, AttnPush{Q.address, K16.address, K16.address + half16, P16.address, nh, nkv, n, cap, chunks}, nkv, chunks);
  gpu.dispatch(p8, AttnPush{Q.address, K8.address, K8.address + half8, P8.address, nh, nkv, n, cap, chunks, S.address,
                            S.address + uint64_t(nkv) * cap * 4}, nkv, chunks);
  gpu.submit_wait();
  std::vector<float> a(size_t(nh) * chunks * 258), b(a.size());
  gpu.download(P16, 0, a.data(), a.size() * 4);
  gpu.download(P8, 0, b.data(), b.size() * 4);
  double worst[3] = {0, 0, 0}; // m, l, o
  for (size_t i = 0; i < a.size(); ++i) {
    const int k = (i % 258) == 0 ? 0 : (i % 258) == 1 ? 1 : 2;
    worst[k] = std::max(worst[k], double(std::fabs(a[i] - b[i])) / (1e-6 + std::fabs(a[i])));
  }
  std::printf("largest relative difference: max %.2e, sum %.2e, outputs %.2e\n", worst[0], worst[1], worst[2]);
  std::printf("first outputs 16-bit: %.4f %.4f %.4f | 8-bit: %.4f %.4f %.4f\n", a[2], a[3], a[4], b[2], b[3], b[4]);
  return 0;
}
