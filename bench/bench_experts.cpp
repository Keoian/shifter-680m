// The expert kernel of a verify step alone, every weight in VRAM: time per
// expert for few and many experts a dispatch and 1..5 tokens an expert, and the
// shader clock it ran at (ENGINE_SHADER_CLOCK=1, bench/clock_probe.comp).
//   build/bench_experts [kernel.spv] [spec constants ...]
#include "../src/vk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct PushB { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T; };
struct Push { uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf, colSum; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; int32_t sumCentre; };
struct ColSumPush { uint64_t trellis, colSum; uint32_t K, N, expertStrideBytes, pad_; };
struct ClockPush { uint64_t out; };

int main(int argc, char **argv) {
  const std::string spv = argc > 1 ? argv[1] : "build/spv/exl3_gemv_moe_pf.spv";
  std::vector<uint32_t> spec;
  for (int i = 2; i < argc; ++i) spec.push_back(uint32_t(std::atoi(argv[i])));
  if (spec.empty()) spec = {3u, 5u, 1u};
  vk::Gpu gpu;
  const uint32_t E = 512, unit = 2048 * 512 * 3 / 8, recs = 1280, rec = 4608;
  std::mt19937 rng(1);
  auto fill = [&](const vk::Buffer &b, size_t bytes, auto gen) {
    std::vector<uint32_t> v(bytes / 4);
    for (auto &x : v) x = gen();
    for (size_t at = 0; at < bytes; at += size_t(16) << 20)
      gpu.upload(b, at, reinterpret_cast<const uint8_t *>(v.data()) + at, std::min(bytes - at, size_t(16) << 20));
  };
  vk::Buffer w = gpu.alloc(size_t(E) * unit, "weights"), a = gpu.alloc(size_t(recs) * rec, "records"),
             svh = gpu.alloc(size_t(E) * 2048 * 2, "svh"), out = gpu.alloc(size_t(recs) * 2048 * 4, "out"),
             act = gpu.alloc(E * 4, "act"), cnt = gpu.alloc(E * 4, "cnt"), off = gpu.alloc(E * 4, "off");
  fill(w, size_t(E) * unit, [&] { return uint32_t(rng()); });
  fill(a, size_t(recs) * rec, [&] { return uint32_t(rng()) & 0x3f3f3f3fu; });
  fill(svh, size_t(E) * 4096, [&] { return 0x3c003c00u; });
  uint32_t n = 0;
  fill(act, E * 4, [&] { return (n++ * 37u) % E; });
  auto pipe = gpu.pipeline(spv, sizeof(Push), spec);
  // Real activation records (codes, their scale and their sum), the same in both layouts' K.
  auto records = [&](uint32_t K) {
    std::vector<uint8_t> r(size_t(recs) * rec, 0);
    std::normal_distribution<float> g(0.f, 32.f);
    for (uint32_t i = 0; i < recs; ++i) {
      int sum = 0;
      for (uint32_t k = 0; k < K; ++k) {
        const int v = std::max(-127, std::min(127, int(std::lround(g(rng)))));
        r[size_t(i) * rec + 16 + k] = uint8_t(int8_t(v));
        sum += v;
      }
      const float h[3] = {0.01f, 0.f, 0.01f * float(sum)};
      std::memcpy(&r[size_t(i) * rec], h, 12);
    }
    gpu.upload(a, 0, r.data(), r.size());
  };
  vk::Buffer sums = gpu.alloc(size_t(E) * 2048 * 2, "column sums"), wide = gpu.alloc(size_t(E) * 2048 * 4, "column sums (int32)");
  int32_t centre = 0;
  auto sumPipe = gpu.pipeline("build/spv/exl3_colsum.spv", sizeof(ColSumPush), {spec[0]});
  auto ref = gpu.pipeline("build/spv/exl3_gemv_b.spv", sizeof(PushB), {spec[0], 2u, 0u, 0u, 1u, 0u});
  for (uint32_t tok : {1u, 2u, 3u, 4u, 5u, 0u}) // against the portable kernel; 0: 1 to 5 mixed
    for (int down = 0; down < 2; ++down) {
      const uint32_t K = down ? 512 : 2048, N = down ? 2048 : 512, ne = 200;
      records(K);
      n = 0;
      {
        std::vector<uint32_t> cv(E), ov(E);
        uint32_t at = 0;
        for (uint32_t i = 0; i < ne; ++i) { // the experts act[] lists: no two write the same row
          const uint32_t e = (i * 37u) % E;
          cv[e] = tok ? tok : 1 + rng() % 5;
          ov[e] = at;
          at += cv[e];
        }
        gpu.upload(cnt, 0, cv.data(), E * 4);
        gpu.upload(off, 0, ov.data(), E * 4);
      }
      std::vector<float> x[2];
      {
        gpu.begin();
        ColSumPush c{w.address, wide.address, K, N, unit, 0};
        gpu.dispatch(sumPipe, c, N / 128, E);
        gpu.submit_wait();
        std::vector<int32_t> v(size_t(E) * N);
        gpu.download(wide, 0, v.data(), v.size() * 4);
        const auto [lo, hi] = std::minmax_element(v.begin(), v.end());
        centre = (*lo + *hi) / 2;
        if (*hi - *lo > 65535) std::printf("(sums span %d..%d: the unsigned kernel will be off)\n", *lo, *hi);
        std::vector<int16_t> q(v.size());
        for (size_t i = 0; i < v.size(); ++i) q[i] = int16_t(std::max(-32768, std::min(32767, v[i] - centre)));
        gpu.upload(sums, 0, q.data(), q.size() * 2);
      }
      for (int which = 0; which < 2; ++which) {
        gpu.begin();
        if (which) {
          Push p{w.address, a.address, svh.address, out.address, act.address, cnt.address, off.address, sums.address, K, N, unit, rec, N, 0, centre};
          gpu.dispatch(pipe, p, N / 128, ne);
        } else {
          PushB p{w.address, a.address, svh.address, out.address, act.address, cnt.address, off.address, K, N, unit, rec, N, 0, 5};
          gpu.dispatch(ref, p, N / 128, ne);
        }
        gpu.submit_wait();
        x[which].resize(size_t(recs) * N);
        gpu.download(out, 0, x[which].data(), x[which].size() * 4);
      }
      double worst = 0, rms = 0;
      size_t off1 = 0; // values more than 1e-4 apart
      for (size_t i = 0; i < x[0].size(); ++i) {
        worst = std::max(worst, double(std::abs(x[0][i] - x[1][i])));
        off1 += std::abs(x[0][i] - x[1][i]) > 1e-4f * std::max(1.0f, std::abs(x[0][i]));
        rms += double(x[0][i]) * x[0][i];
      }
      std::printf("check %u tok %-7s largest difference %.2e of the rms, %zu values off\n", tok, down ? "down" : "gate/up", worst / std::sqrt(rms / double(x[0].size())), off1);
    }
  auto clk = gpu.pipeline("build/spv/clock_probe.spv", sizeof(ClockPush), {});
  auto timed = [&] {
    auto t0 = std::chrono::steady_clock::now();
    gpu.submit_wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  vk::Buffer ck = gpu.alloc_host(64, "clocks");
  auto stamp = [&](int i) {
    gpu.barrier();
    gpu.dispatch(clk, ClockPush{ck.address + uint64_t(i) * 16}, 1);
    gpu.barrier();
  };
  auto mhz = [&] { // the constant-rate counter runs at 100 MHz (timestampPeriod 10 ns)
    const auto *v = static_cast<const uint64_t *>(ck.map);
    return double(v[2] - v[0]) / double(v[3] - v[1]) * 100.0;
  };
  if (std::getenv("BENCH_CHECK_ONLY")) return 0;
  for (uint32_t tok = 1; tok <= 5; ++tok) {
    n = 0;
    fill(cnt, E * 4, [&] { return tok; });
    fill(off, E * 4, [&] { return (n++ * tok) % (recs - 5); });
    for (int down = 0; down < 2; ++down) {
      const uint32_t K = down ? 512 : 2048, N = down ? 2048 : 512;
      std::printf("%u token%s %-7s", tok, tok > 1 ? "s" : " ", down ? "down" : "gate/up");
      for (uint32_t ne : {13u, 26u, 52u, 104u, 416u}) {
        const uint32_t reps = 4160 / ne;
        double best = 1e9;
        for (int r = 0; r < 3; ++r) {
          gpu.begin();
          stamp(0);
          for (uint32_t i = 0; i < reps; ++i) {
            Push p{w.address, a.address, svh.address, out.address, act.address + ((i * ne) % (E - ne)) * 4, cnt.address,
                   off.address, sums.address, K, N, unit, rec, N, 0, centre};
            gpu.dispatch(pipe, p, N / 128, ne);
            gpu.barrier();
          }
          stamp(1);
          best = std::min(best, timed());
        }
        std::printf("  %3u: %5.2f us %4.0f MHz", ne, best * 1e6 / (double(reps) * ne), mhz());
      }
      std::printf("  (an expert)\n");
    }
  }
  return 0;
}
