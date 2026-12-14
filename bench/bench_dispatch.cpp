// What a small dispatch costs on this driver: N dispatches of a one-workgroup
// kernel in one submission, with and without a barrier after each.
//   build/bench_dispatch [N]
#include "../src/vk.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct HcReplicatePush { uint64_t src, dst; uint32_t H, pad_; };

int main(int argc, char **argv) {
  const uint32_t N = argc > 1 ? uint32_t(std::atoi(argv[1])) : 1000;
  vk::Gpu gpu;
  const uint32_t H = 2048;
  std::vector<float> x(H, 1.0f);
  vk::Buffer src = gpu.alloc(H * 4, "src"), dst = gpu.alloc(size_t(4) * H * 4 * 64, "dst");
  gpu.upload(src, 0, x.data(), H * 4);
  auto pipe = gpu.pipeline("build/spv/qwen4_hc_replicate.spv", sizeof(HcReplicatePush), {});
  for (int mode = 0; mode < 3; ++mode) { // 0: no barriers, 1: a barrier after each, 2: T = 4 workgroups with barriers
    double best = 1e9;
    for (int rep = 0; rep < 5; ++rep) {
      gpu.begin();
      for (uint32_t i = 0; i < N; ++i) {
        HcReplicatePush p{src.address, dst.address, H, 0u};
        gpu.dispatch(pipe, p, mode == 2 ? 4u : 1u);
        if (mode) gpu.barrier();
      }
      auto t0 = std::chrono::steady_clock::now();
      gpu.submit_wait();
      best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("%u dispatches, %s: %.2f ms = %.1f us each\n", N,
                mode == 0 ? "no barriers" : mode == 1 ? "a barrier after each" : "4 workgroups, a barrier after each",
                best * 1e3, best * 1e6 / N);
  }
  return 0;
}
