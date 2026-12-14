#pragma once
// Routed experts of a verify step on the CPU (ENGINE_CPU_EXPERTS = threads).
//
// An expert in host memory costs the card 1.15 MiB over the bus for one use.
// Here the CPU does the part of the work that needs those weights: integer sums
// of 8-bit activations with the 10-bit trellis codes. Integers, so they are the
// card's own sums; everything that rounds (quantizing, SwiGLU, the scaling and
// the Hadamard transform) stays on the card, and the output is the same to the
// bit whoever computes an expert.
//
// The card posts a request in host memory (activation codes, then a sequence
// number), goes on with the experts it has in VRAM, and its command processor
// waits for an event that is set when the sums are in. Two requests a layer:
// gate and up, then down.
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <thread>
#include <vector>

namespace cpux {

constexpr uint32_t MaxExperts = 24, MaxRows = 32, MaxTok = 8;

// What a layer's grouping shader leaves in host memory (group_cpu.comp).
struct Header {
  uint32_t experts, rows, pad[14];
  uint32_t list[MaxExperts]; // expert | tokens << 16, rows in this order
};

// Sums over the inputs kt = phase, phase + 4, .. (in 16s) of K for the columns
// [n0, n1) (multiples of 16), for nTok activation vectors at once; the weights
// are read and decoded once. The four phases are the card's four waves, whose
// sums it scales and adds one by one. out[t] points at column 0.
void sums(const uint32_t *w, const int8_t *const *act, uint32_t nTok, uint32_t K, uint32_t N, uint32_t phase, uint32_t n0,
          uint32_t n1, int32_t *const *out);

struct Stage { // one request
  VkEvent event;
  uint32_t seq;         // what the card writes to *flag when the request is in place
  uint32_t layer;
  bool down;
  const Header *header; // host memory, as everything below
  const int8_t *codes;  // gate, up: 2 x 2,048 a row; down: 512 a row
  int32_t *out;         // a row: four phases x (gate, up: 1,024 columns; down: 2,048)
};

class Pool {
public:
  // weights(layer, expert, part): where part 0 gate, 1 up, 2 down lies in host memory
  Pool(VkDevice dev, uint32_t threads, const volatile uint32_t *flag, uint32_t H, uint32_t F,
       std::function<const uint32_t *(uint32_t, uint32_t, uint32_t)> weights);
  ~Pool();
  // Before the round's first submission: the requests it will make, in order.
  void arm(std::vector<Stage> stages);
  // Runs one piece of the request being served, false without one. Any thread
  // may call it while a round is armed: the one that polls the round's fence
  // keeps a core busy anyway.
  bool help();
  // After its fence: returns when the threads are idle again.
  void finish();

  uint32_t threads() const { return uint32_t(th_.size()); }
  // since the start
  std::atomic<uint64_t> experts{0}, rows{0}, requests{0}, busyNs{0};

private:
  struct Task { const uint32_t *w; const int8_t *act[MaxTok]; int32_t *out[MaxTok]; uint32_t nTok, K, N, phase, n0, n1; };
  struct Batch { std::vector<Task> tasks; std::atomic<uint32_t> count{0}; };
  void lead();
  void work();
  void serve(const Stage &s);

  VkDevice dev_;
  const volatile uint32_t *flag_;
  uint32_t H_, F_;
  std::function<const uint32_t *(uint32_t, uint32_t, uint32_t)> weights_;
  std::vector<std::thread> th_;
  std::vector<Stage> stages_;
  Batch batch_[8];
  alignas(64) std::atomic<uint64_t> ticket_{0}; // batch number << 32 | next task
  alignas(64) std::atomic<uint32_t> done_{0};
  alignas(64) std::atomic<uint32_t> armed_{0};  // 1 while a round's requests are awaited
  std::atomic<bool> quit_{false};
  uint32_t batchNo_ = 0;
};

// Leaving in order. Windows ends a console program at once on Ctrl+C, on the
// window's X, at log-off and at shutdown; in the middle of a verify step that
// may leave the card waiting for an event nobody will set. With install() the
// step in progress is finished, no new one begins, and then the process ends
// (after 3 s at the latest, with every event set). Nothing can be done about a
// process that is terminated from outside (Task Manager, taskkill /F).
namespace leaving {
void install();
void enter(); // a verify step begins; does not return once the program is leaving
void exit();  // its fence has passed
void on_timeout(std::function<void()> setAllEvents);
} // namespace leaving

} // namespace cpux
