// VRAM walk: allocate device-local buffers of --mib each until the budget is
// spent, and in each write a small pattern at the start and near the end and
// read it back, timing every GPU submit. Finds a region of VRAM (or a buffer
// size) the driver cannot touch without hanging.
//   vramwalk [--mib 512] [--count 14] [--bytes 4096]
#include "vk.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
int main(int argc, char **argv) try {
  uint64_t mib = 512, count = 14, bytes = 4096;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--mib")) mib = std::strtoull(argv[i + 1], nullptr, 10);
    if (!std::strcmp(argv[i], "--count")) count = std::strtoull(argv[i + 1], nullptr, 10);
    if (!std::strcmp(argv[i], "--bytes")) bytes = std::strtoull(argv[i + 1], nullptr, 10);
  }
  vk::Gpu gpu(true);
  std::vector<vk::Buffer> bufs;
  std::vector<uint8_t> pat(bytes), back(bytes);
  uint64_t total = 0;
  for (uint64_t i = 0; i < count; ++i) {
    vk::Buffer b = gpu.alloc_local(mib << 20, "walk", 128ull << 20);
    if (!b.buffer) {
      std::fprintf(stderr, "buffer %llu: no VRAM left (%.2f GiB placed)\n", (unsigned long long)i, total / 1073741824.0);
      break;
    }
    bufs.push_back(b);
    for (uint64_t off : {uint64_t(0), (mib << 20) - (40ull << 20) - 0, (mib << 20) - bytes}) {
      if (off >= b.size) continue;
      for (size_t k = 0; k < bytes; ++k) pat[k] = uint8_t(k * 31 + i * 7 + off);
      auto t0 = std::chrono::steady_clock::now();
      std::fprintf(stderr, "buffer %llu (VRAM %.2f..%.2f GiB of this process) offset %llu MiB: write", (unsigned long long)i,
                   total / 1073741824.0, (total + b.size) / 1073741824.0, (unsigned long long)(off >> 20));
      gpu.upload(b, off, pat.data(), bytes);
      double w = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, " %.1f ms, read", w);
      t0 = std::chrono::steady_clock::now();
      gpu.download(b, off, back.data(), bytes);
      double r = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, " %.1f ms, %s\n", r, pat == back ? "ok" : "MISMATCH");
    }
    total += b.size;
  }
  std::fprintf(stderr, "walk finished: %zu buffers, %.2f GiB\n", bufs.size(), total / 1073741824.0);
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "\nerror: %s\n", e.what());
  return 1;
}
