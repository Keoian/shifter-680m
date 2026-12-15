// qwen4_qsa_attn_pf as the prefill uses it (one workgroup per KV head and token,
// 512 selected pools of 4 cells): its modes (BATCH_SOFTMAX 0, 1, 2) and cache
// widths against a CPU sum in doubles, and their times.
//   bench_qsa [SPV] [POS] [T]   (SPV default build/spv/qwen4_qsa_attn_pf.spv)
#include "../src/vk.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct QsaAttnPush { uint64_t q, kcache, vcache, selPools, partOrOut, gate; uint32_t nh, nkv, pos0, capacity, chunks, topK, gateStride; uint64_t kscale = 0, vscale = 0; };
static uint16_t h(float x) { return uint16_t(_cvtss_sh(x, 0)); }
static float f(uint16_t x) { return _cvtsh_ss(x); }

int main(int argc, char **argv) {
  const std::string spv = argc > 1 ? argv[1] : "build/spv/qwen4_qsa_attn_pf.spv";
  const uint32_t nh = 16, nkv = 2, topK = 512;
  const uint32_t pos0 = argc > 2 ? uint32_t(std::atoi(argv[2])) : 27136, T = argc > 3 ? uint32_t(std::atoi(argv[3])) : 512;
  const uint32_t cap = pos0 + T;
  std::mt19937 rng(11);
  std::normal_distribution<float> g(0.f, 1.f);
  // Keys with a shared direction per head (as real keys have), queries that lean on it: peaked scores.
  std::vector<float> dir(nkv * 256);
  for (auto &x : dir) x = g(rng);
  std::vector<float> q(size_t(T) * nh * 256), gate(size_t(T) * nh * 256);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t hq = 0; hq < nh; ++hq)
      for (int d = 0; d < 256; ++d) q[(size_t(t) * nh + hq) * 256 + d] = 2.f * g(rng) + 1.5f * dir[(hq / 8) * 256 + d];
  for (auto &x : gate) x = g(rng);
  // Caches: 16-bit holds exactly what the 8-bit one decodes to.
  std::vector<int8_t> c8(size_t(2) * nkv * cap * 256);
  std::vector<uint16_t> c16(c8.size());
  std::vector<float> sc(size_t(2) * nkv * cap);
  for (int kv = 0; kv < 2; ++kv)
    for (uint32_t hk = 0; hk < nkv; ++hk)
      for (uint32_t r = 0; r < cap; ++r) {
        float row[256], mx = 0;
        const float w = std::fabs(g(rng));
        for (int d = 0; d < 256; ++d) row[d] = kv ? 3.f * g(rng) : g(rng) + w * dir[hk * 256 + d], mx = std::max(mx, std::fabs(row[d]));
        const float s = std::getenv("QSA_POW2") ? std::exp2(std::ceil(std::log2(mx / 127.f))) : mx / 127.f;
        const size_t ri = (size_t(kv) * nkv + hk) * cap + r;
        sc[ri] = s;
        for (int d = 0; d < 256; ++d) {
          const int qq = int(std::lrint(row[d] / s));
          c8[ri * 256 + d] = int8_t(qq);
          c16[ri * 256 + d] = uint16_t(_cvtss_sh(float(int8_t(qq)) * s, _MM_FROUND_TO_ZERO)); // as the card decodes it
        }
      }
  // Pools: each token takes 512 distinct complete pools at random.
  std::vector<uint32_t> sel(size_t(T) * topK);
  for (uint32_t t = 0; t < T; ++t) {
    const uint32_t real = (pos0 + t + 1) / 4;
    std::vector<uint32_t> all(real);
    for (uint32_t i = 0; i < real; ++i) all[i] = i;
    std::shuffle(all.begin(), all.end(), rng);
    // QSA_SAME=1: every token the first token's pools (all of them in cache); QSA_NEAR=P: a
    // token keeps (100-P)% of its predecessor's pools (neighbours select much the same)
    if (t > 0 && std::getenv("QSA_SAME")) all.assign(sel.begin(), sel.begin() + topK);
    for (uint32_t i = 0; i < topK; ++i) sel[size_t(t) * topK + i] = all[i];
    if (t > 0 && std::getenv("QSA_NEAR")) {
      const int pct = std::atoi(std::getenv("QSA_NEAR"));
      for (uint32_t i = 0; i < topK; ++i)
        if (int(rng() % 100) >= pct) sel[size_t(t) * topK + i] = sel[size_t(t - 1) * topK + i];
    }
  }
  vk::Gpu gpu;
  auto up = [&](const void *p, size_t n_, const char *w) { vk::Buffer b = gpu.alloc(n_, w); gpu.upload(b, 0, p, n_); return b; };
  vk::Buffer Q = up(q.data(), q.size() * 4, "q"), G = up(gate.data(), gate.size() * 4, "gate"), SEL = up(sel.data(), sel.size() * 4, "sel"),
             K16 = up(c16.data(), c16.size() * 2, "c16"), K8 = up(c8.data(), c8.size(), "c8"), S = up(sc.data(), sc.size() * 4, "s"),
             O = gpu.alloc(size_t(T) * nh * 256 * 2, "out");
  // CPU reference in doubles from the 16-bit cache (the values both caches decode to).
  const uint32_t nRef = 24;
  std::vector<double> ref(size_t(nRef) * nh * 256);
  for (uint32_t ri = 0; ri < nRef; ++ri) {
    const uint32_t t = ri * (T / nRef), pos = pos0 + t, real = (pos + 1) / 4, tail = (pos + 1) & 3;
    std::vector<uint32_t> cells;
    for (uint32_t i = 0; i < std::min(real, topK); ++i)
      for (uint32_t c = 0; c < 4; ++c) cells.push_back(sel[size_t(t) * topK + i] * 4 + c);
    for (uint32_t c = 0; c < tail; ++c) cells.push_back(real * 4 + c);
    for (uint32_t hq = 0; hq < nh; ++hq) {
      const uint32_t hk = hq / 8;
      std::vector<double> s(cells.size());
      double mx = -1e300, l = 0;
      for (size_t i = 0; i < cells.size(); ++i) {
        double a = 0;
        for (int d = 0; d < 256; ++d) a += double(q[(size_t(t) * nh + hq) * 256 + d]) / 16.0 * f(c16[(size_t(hk) * cap + cells[i]) * 256 + d]);
        s[i] = a, mx = std::max(mx, a);
      }
      std::vector<double> o(256, 0.0);
      for (size_t i = 0; i < cells.size(); ++i) {
        const double p = std::exp(s[i] - mx);
        l += p;
        for (int d = 0; d < 256; ++d) o[d] += p * f(c16[((size_t(nkv) + hk) * cap + cells[i]) * 256 + d]);
      }
      for (int d = 0; d < 256; ++d)
        ref[(size_t(ri) * nh + hq) * 256 + d] = o[d] / l / (1.0 + std::exp(-double(gate[(size_t(t) * nh + hq) * 256 + d])));
    }
  }
  std::vector<uint16_t> out(size_t(T) * nh * 256);
  std::vector<uint16_t> keep16(out.size()), keep8(out.size());
  for (int kv8 = 0; kv8 < 2; ++kv8) {
    gpu.set_kv8(kv8 != 0);
    for (uint32_t mode = 0; mode < 4; ++mode) { // mode 3: mode 2 with two pools a barrier (PAIR)
      // QSA_DOT2Q=1: modes 2 and 3 with the queries as halves and v_dot2 products (constant 4)
      static const uint32_t dot2q = std::getenv("QSA_DOT2Q") ? uint32_t(std::atoi(std::getenv("QSA_DOT2Q"))) : 0u;
      // QSA_INT8Q=1: modes 2 and 3 with 8-bit keys and queries and v_dot4 products (constant 5; 8-bit cache only)
      static const uint32_t int8q = std::getenv("QSA_INT8Q") ? uint32_t(std::atoi(std::getenv("QSA_INT8Q"))) : 0u;
      auto pl = gpu.pipeline(spv, sizeof(QsaAttnPush), {0u, 1u, mode < 3 ? mode : 2u, mode == 3 ? 1u : 0u, mode >= 2 ? dot2q : 0u,
                                                        mode >= 2 ? int8q : 0u});
      const vk::Buffer &K = kv8 ? K8 : K16;
      const uint64_t half = uint64_t(nkv) * cap * (kv8 ? 256 : 512);
      QsaAttnPush pp{Q.address, K.address, K.address + half, SEL.address, O.address, G.address, nh, nkv, pos0, cap, 1, topK, nh * 256};
      if (kv8) pp.kscale = S.address, pp.vscale = S.address + uint64_t(nkv) * cap * 4;
      double best = 1e30;
      for (int rep = 0; rep < 6; ++rep) {
        gpu.begin();
        for (int k = 0; k < 4; ++k) gpu.dispatch(pl, pp, nkv, T);
        auto t0 = std::chrono::steady_clock::now();
        gpu.submit_wait();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 4);
      }
      gpu.download(O, 0, out.data(), out.size() * 2);
      double err2 = 0, ref2 = 0, worst = 0;
      for (uint32_t ri = 0; ri < nRef; ++ri) {
        const uint32_t t = ri * (T / nRef);
        for (uint32_t i = 0; i < nh * 256; ++i) {
          const double a = f(out[size_t(t) * nh * 256 + i]), r = ref[size_t(ri) * nh * 256 + i];
          err2 += (a - r) * (a - r), ref2 += r * r, worst = std::max(worst, std::fabs(a - r));
        }
      }
      if (const char *dump = std::getenv("QSA_DUMP")) { // QSA_DUMP=prefix: each run's outputs, for cmp
        const std::string fn = std::string(dump) + (kv8 ? "-8-" : "-16-") + std::to_string(mode) + ".bin";
        if (FILE *fo = std::fopen(fn.c_str(), "wb")) { std::fwrite(out.data(), 2, out.size(), fo); std::fclose(fo); }
      }
      if (!kv8 && mode == 2) keep16 = out;
      if (mode == 3) std::printf("   mode 3 against mode 2 (%s cache): %s\n", kv8 ? "8-bit" : "16-bit", out == (kv8 ? keep8 : keep16) ? "identical" : "DIFFERENT");
      if (kv8 && mode == 2) keep8 = out;
      if (kv8 && mode == 2 && false) {
        size_t nd = 0, firstT = ~size_t(0);
        std::vector<size_t> byTail(4, 0), tokTail(4, 0);
        for (size_t i = 0; i < out.size(); ++i)
          if (out[i] != keep16[i]) { ++nd; firstT = std::min(firstT, i / (nh * 256)); }
        for (uint32_t t = 0; t < T; ++t) {
          const uint32_t tl = (pos0 + t + 1) & 3;
          ++tokTail[tl];
          for (uint32_t i = 0; i < nh * 256; ++i) byTail[tl] += out[size_t(t) * nh * 256 + i] != keep16[size_t(t) * nh * 256 + i];
        }
        std::printf("   8-bit against 16-bit kernel: %zu of %zu outputs differ (first token %zu); by tail 0..3: %zu %zu %zu %zu of %zu each\n", nd, out.size(), firstT,
                    byTail[0], byTail[1], byTail[2], byTail[3], tokTail[0] * nh * 256);
      }
      if (std::getenv("QSA_SPLIT")) {
        double e[2] = {0, 0};
        for (uint32_t ri = 0; ri < nRef; ++ri)
          for (uint32_t i = 0; i < nh * 256; ++i) {
            const double d = f(out[size_t(ri * (T / nRef)) * nh * 256 + i]) - ref[size_t(ri) * nh * 256 + i];
            e[i / (8 * 256)] += d * d;
          }
        std::printf("   rms error KV head 0: %.3e, KV head 1: %.3e\n", std::sqrt(e[0] / (nRef * 8 * 256)), std::sqrt(e[1] / (nRef * 8 * 256)));
      }
      std::printf("%s cache, mode %u: %7.3f ms a dispatch (%u tokens at %u) | error against doubles: rms %.3e of rms %.3e, largest %.3e | out[0..2] %.5f %.5f %.5f\n",
                  kv8 ? " 8-bit" : "16-bit", mode, best, T, pos0, std::sqrt(err2 / (nRef * nh * 256)), std::sqrt(ref2 / (nRef * nh * 256)), worst,
                  f(out[0]), f(out[1]), f(out[2]));
    }
  }
  return 0;
}
