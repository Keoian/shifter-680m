// Replays a sequence of buffer allocations and staging copies on the GPU, to
// reproduce a driver hang outside the engine. Arguments, in order:
//   a=BYTES                        device-local buffer (host fallback, as Gpu::alloc)
//   h=BYTES                        host buffer
//   s=VIRTUAL,SLICES,STRIDE,PER    sparse buffer, PER bytes bound per slice and zero-filled
//   c=INDEX,OFFSET,BYTES           copy BYTES from staging into buffer INDEX at OFFSET (timed)
//   z=INDEX                        zero-fill buffer INDEX
//   g=INDEX,OLD,NEW,SLICES,STRIDE  bind bytes OLD..NEW of every slice of sparse buffer INDEX
//   w=INDEX,OFFSET,BYTES           write, read back and compare
// Buffers are numbered in the order they are created, from 0.
#include "vk.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
static std::vector<unsigned long long> nums(const char *s) {
  std::vector<unsigned long long> v;
  while (*s) {
    char *e = nullptr;
    v.push_back(std::strtoull(s, &e, 0));
    s = (*e == ',') ? e + 1 : e;
    if (!*e) break;
  }
  return v;
}
int main(int argc, char **argv) try {
  vk::Gpu gpu(true);
  std::vector<vk::Buffer> bufs;
  std::vector<uint8_t> pat(64u << 20);
  for (size_t k = 0; k < pat.size(); ++k) pat[k] = uint8_t(k * 131 + 7);
  for (int i = 1; i < argc; ++i) {
    const char op = argv[i][0];
    auto v = nums(argv[i] + 2);
    auto t0 = std::chrono::steady_clock::now();
    std::fprintf(stderr, "%-44s ", argv[i]);
    if (op == 'a') {
      bufs.push_back(gpu.alloc(v[0], "replay"));
      std::fprintf(stderr, "buffer %zu %s addr 0x%llx", bufs.size() - 1, bufs.back().deviceLocal ? "vram" : "host",
                   (unsigned long long)bufs.back().address);
    } else if (op == 'h') {
      bufs.push_back(gpu.alloc_host(v[0], "replay host"));
      std::fprintf(stderr, "buffer %zu host", bufs.size() - 1);
    } else if (op == 's') {
      vk::Buffer b = gpu.alloc_sparse(v[0], "replay sparse");
      gpu.bind_sparse_slices(b, uint32_t(v[1]), v[2], 0, v[3], "replay slab");
      bufs.push_back(b);
      std::fprintf(stderr, "buffer %zu sparse addr 0x%llx", bufs.size() - 1, (unsigned long long)b.address);
    } else if (op == 'c') {
      gpu.upload(bufs.at(v[0]), v[1], pat.data(), v[2]);
    } else if (op == 'g') { // g=INDEX,OLD,NEW,SLICES,STRIDE: bind more of a sparse buffer
      gpu.bind_sparse_slices(bufs.at(v[0]), uint32_t(v[3]), v[4], v[1], v[2], "replay growth");
    } else if (op == 'w') { // w=INDEX,OFFSET,BYTES: write then read back and compare
      gpu.upload(bufs.at(v[0]), v[1], pat.data(), v[2]);
      std::vector<uint8_t> back(v[2]);
      gpu.download(bufs.at(v[0]), v[1], back.data(), v[2]);
      std::fprintf(stderr, "%s", std::memcmp(back.data(), pat.data(), v[2]) == 0 ? "ok" : "MISMATCH");
    } else if (op == 'z') {
      gpu.fill_zero(bufs.at(v[0]));
    } else {
      throw std::runtime_error(std::string("unknown step ") + argv[i]);
    }
    std::fprintf(stderr, "  %.1f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::fprintf(stderr, "replay finished\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "\nerror: %s\n", e.what());
  return 1;
}
