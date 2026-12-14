// What it costs to hand work to the CPU and back inside one submission, n times,
// as a verify step would once a layer. The card posts a request in host memory;
// the CPU sees it, writes an answer and sets an event the command processor
// waits for. (A shader that polls host memory itself never sees the answer on
// AMD's Windows driver: plain and atomic reads come from the card's cache.)
// Every event is set after 300 ms whatever happens, so the card cannot hang.
//   build/bench_handoff [n, default 1 then 40]
#include "../src/vk.hpp"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Push { uint64_t box; uint32_t n, pad; };
using clk = std::chrono::steady_clock;

static void run(vk::Gpu &gpu, const vk::Pipeline &pipe, const vk::Buffer &box, uint32_t L, bool wait) {
  auto *v = static_cast<volatile uint32_t *>(box.map);
  VkDevice dev = gpu.device_handle();
  std::vector<VkEvent> ev(L);
  VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  for (auto &e : ev) vkCreateEvent(dev, &eci, nullptr, &e);
  std::vector<double> times;
  uint32_t wrong = 0, late = 0;
  for (int rep = 0; rep < 15; ++rep) {
    std::memset(box.map, 0, 4096);
    for (auto &e : ev) vkResetEvent(dev, e);
    gpu.begin();
    for (uint32_t n = 1; n <= L; ++n) {
      gpu.dispatch(pipe, Push{box.address, n, 0}, 1);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(gpu.command_buffer(), VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      if (wait) {
        mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdWaitEvents(gpu.command_buffer(), 1, &ev[n - 1], VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                        1, &mb, 0, nullptr, 0, nullptr);
      }
    }
    const auto t0 = clk::now();
    gpu.submit();
    uint32_t seen = 0;
    while (wait && seen < L) {
      const uint32_t n = v[0];
      if (n > seen) {
        v[32] = n + 1000;
        _mm_sfence();
        while (seen < n) vkSetEvent(dev, ev[seen++]);
      } else if (clk::now() - t0 > std::chrono::milliseconds(300)) {
        ++late;
        while (seen < L) vkSetEvent(dev, ev[seen++]);
      }
      _mm_pause();
    }
    gpu.wait();
    times.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    for (uint32_t n = 2; wait && n <= L; ++n) wrong += v[64 + n] != n - 1 + 1000;
  }
  for (auto &e : ev) vkDestroyEvent(dev, e, nullptr);
  std::sort(times.begin(), times.end());
  const double t = times[times.size() / 2];
  std::printf("%2u hand-overs, %-22s median %.3f ms (%.1f us each; best %.3f ms)%s", L, wait ? "CPU answering:" : "nobody waiting:",
              t * 1e3, t * 1e6 / L, times.front() * 1e3, wait ? "" : "\n");
  if (wait) std::printf(", stale answers %u, watchdog used %u\n", wrong, late);
  std::fflush(stdout);
}

int main(int argc, char **argv) {
  vk::Gpu gpu;
  auto pipe = gpu.pipeline("build/spv/handoff.spv", sizeof(Push), {});
  vk::Buffer box = gpu.alloc_host(4096, "handoff");
  for (uint32_t L : argc > 1 ? std::vector<uint32_t>{uint32_t(std::min(900, std::atoi(argv[1])))} : std::vector<uint32_t>{1u, 40u}) {
    run(gpu, pipe, box, L, false);
    run(gpu, pipe, box, L, true);
  }
  return 0;
}
