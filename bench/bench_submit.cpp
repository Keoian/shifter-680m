// A submission's round trip on this driver: record a tiny dispatch, submit,
// wait, as the writing path does for every draft. With the engine's spinning
// wait (set_spin) and without.
#include "../src/vk.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

int main() {
  vk::Gpu gpu;
  vk::Buffer b = gpu.alloc(4096, "b"), c = gpu.alloc(4096, "c");
  for (int spin = 0; spin < 2; ++spin) {
    gpu.set_spin(spin != 0);
    std::vector<double> t;
    for (int i = 0; i < 400; ++i) {
      auto t0 = std::chrono::steady_clock::now();
      gpu.begin();
      gpu.copy(b, 0, c, 0, 4096);
      gpu.submit();
      gpu.wait();
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    std::printf("spin %d: submit + wait of one small command, median %.0f us, 10%% %.0f, 90%% %.0f\n", spin, t[200], t[40], t[360]);
  }
  return 0;
}
