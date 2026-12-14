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

// The same hand-over the way games do it: every piece of work behind a wait is a
// submission of its own, queued at once, that the system holds back until the CPU
// signals a timeline semaphore. The card never waits inside a job, so nothing
// runs into the driver's 2 s limit, whatever becomes of the process.
static void run_queued(vk::Gpu &gpu, const vk::Pipeline &pipe, const vk::Buffer &box, uint32_t L, bool wait) {
  auto *v = static_cast<volatile uint32_t *>(box.map);
  VkDevice dev = gpu.device_handle();
  const uint32_t family = 1; // AMD: graphics, compute, copy; the one vk::Gpu uses
  VkQueue q;
  vkGetDeviceQueue(dev, family, 0, &q);
  VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  sti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &sti};
  VkSemaphore sem;
  vkCreateSemaphore(dev, &sci, nullptr, &sem);
  VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pci.queueFamilyIndex = family;
  VkCommandPool pool;
  vkCreateCommandPool(dev, &pci, nullptr, &pool);
  std::vector<VkCommandBuffer> cb(L);
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, L};
  vkAllocateCommandBuffers(dev, &ai, cb.data());
  VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  vkCreateFence(dev, &fci, nullptr, &fence);
  uint64_t base = 0;
  std::vector<double> times, submits;
  uint32_t wrong = 0, late = 0;
  for (int rep = 0; rep < 15; ++rep) {
    std::memset(box.map, 0, 4096);
    for (uint32_t n = 1; n <= L; ++n) {
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      vkBeginCommandBuffer(cb[n - 1], &bi);
      vkCmdBindPipeline(cb[n - 1], VK_PIPELINE_BIND_POINT_COMPUTE, pipe.pipeline);
      const Push p{box.address, n, 0};
      vkCmdPushConstants(cb[n - 1], pipe.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
      vkCmdDispatch(cb[n - 1], 1, 1, 1);
      VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
      mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
      vkCmdPipelineBarrier(cb[n - 1], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      vkEndCommandBuffer(cb[n - 1]);
    }
    const auto t0 = clk::now();
    const VkPipelineStageFlags at = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    for (uint32_t n = 1; n <= L; ++n) { // job n waits for the answer to request n - 1
      const uint64_t need = base + n - 1;
      VkTimelineSemaphoreSubmitInfo ti{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
      ti.waitSemaphoreValueCount = 1;
      ti.pWaitSemaphoreValues = &need;
      VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
      if (wait && n > 1) {
        si.pNext = &ti;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &sem;
        si.pWaitDstStageMask = &at;
      }
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cb[n - 1];
      vkQueueSubmit(q, 1, &si, n == L ? fence : VK_NULL_HANDLE);
    }
    submits.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    uint32_t seen = 0;
    while (wait && seen < L) {
      uint32_t n = v[0];
      const bool giveUp = clk::now() - t0 > std::chrono::milliseconds(500);
      if (giveUp) n = L, ++late;
      if (n > seen) {
        v[32] = n + 1000;
        _mm_sfence();
        seen = n;
        VkSemaphoreSignalInfo ss{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, nullptr, sem, base + n};
        vkSignalSemaphore(dev, &ss);
      }
      _mm_pause();
    }
    while (vkGetFenceStatus(dev, fence) == VK_NOT_READY) _mm_pause();
    times.push_back(std::chrono::duration<double>(clk::now() - t0).count());
    vkResetFences(dev, 1, &fence);
    if (wait) base += L;
    for (uint32_t n = 2; wait && n <= L; ++n) wrong += v[64 + n] != n - 1 + 1000;
  }
  vkDestroyFence(dev, fence, nullptr);
  vkDestroyCommandPool(dev, pool, nullptr);
  vkDestroySemaphore(dev, sem, nullptr);
  std::sort(times.begin(), times.end());
  std::sort(submits.begin(), submits.end());
  std::printf("%2u queued jobs, %-24s median %.3f ms (%.1f us each; best %.3f ms), %.3f ms of it submitting", L,
              wait ? "held for the CPU:" : "nobody waiting:", times[7] * 1e3, times[7] * 1e6 / L, times[0] * 1e3, submits[7] * 1e3);
  if (wait) std::printf(", stale answers %u, gave up %u", wrong, late);
  std::printf("\n");
  std::fflush(stdout);
}

// What the CPU reads a second from the two kinds of memory the card can read.
static void cpu_reads(vk::Gpu &gpu) {
  for (bool cached : {false, true}) {
    vk::Buffer b = gpu.alloc_shared(size_t(64) << 20, "cpu read test", cached);
    std::memset(b.map, 1, b.size);
    _mm_sfence();
    const auto *p = static_cast<const char *>(b.map);
    const size_t n = cached ? b.size : b.size / 16;
    const auto t0 = clk::now();
    __m256i s = _mm256_setzero_si256();
    for (size_t i = 0; i < n; i += 32) s = _mm256_add_epi8(s, _mm256_load_si256(reinterpret_cast<const __m256i *>(p + i)));
    const double t = std::chrono::duration<double>(clk::now() - t0).count();
    std::printf("one CPU thread reads %s memory at %.2f GB/s (%d)\n", cached ? "cached" : "write-combined", double(n) / t / 1e9,
                _mm256_extract_epi8(s, 0) & 1);
    gpu.free(b);
  }
}

int main(int argc, char **argv) {
  vk::Gpu gpu;
  cpu_reads(gpu);
  auto pipe = gpu.pipeline("build/spv/handoff.spv", sizeof(Push), {});
  vk::Buffer box = gpu.alloc_host(4096, "handoff");
  for (uint32_t L : argc > 1 ? std::vector<uint32_t>{uint32_t(std::min(900, std::atoi(argv[1])))} : std::vector<uint32_t>{1u, 40u}) {
    run(gpu, pipe, box, L, false);
    run(gpu, pipe, box, L, true);
    run_queued(gpu, pipe, box, L, false);
    run_queued(gpu, pipe, box, L, true);
  }
  return 0;
}
