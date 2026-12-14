#include "cpu_experts.hpp"

#include <immintrin.h>
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace cpux {

// A tile (16 inputs x 16 columns, 24 words) read as big-endian words is a cyclic
// bit stream in which lane l's eight 16-bit codes, 3 bits apart, end at byte
// 3 l + 3: a byte shuffle fetches them for eight lanes at once. A code's weight
// is the byte sum of code * 0x83DCD12D, less 512; the 512 is taken off at the
// end, times the sum of the activations, instead of from every weight.
// Two tile rows (kt, kt + 4) go into one update of the output.
void sums(const uint32_t *w, const int8_t *const *act, uint32_t nTok, uint32_t K, uint32_t N, uint32_t phase, uint32_t n0,
          uint32_t n1, int32_t *const *out) {
  const __m256i one = _mm256_set1_epi8(1), cl = _mm256_set1_epi16(int16_t(0xD12D)), ch = _mm256_set1_epi16(int16_t(0x83DC)),
                order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i swap = _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12));
  const __m256i pickA = _mm256_broadcastsi128_si256(_mm_setr_epi8(4, 3, 2, 1, 7, 6, 5, 4, 10, 9, 8, 7, 13, 12, 11, 10));
  const __m256i pickB = _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 6, 5, 4, 3, 9, 8, 7, 6, 12, 11, 10, 9));
  const size_t rowWords = size_t(N / 16) * 24;
  int32_t bias[MaxTok];
  for (uint32_t t = 0; t < nTok; ++t) {
    int32_t sum = 0;
    for (uint32_t kt = phase; kt < K / 16; kt += 4)
      for (uint32_t k = 0; k < 16; ++k)
        sum += act[t][kt * 16 + k];
    bias[t] = -512 * sum;
    std::fill(out[t] + n0, out[t] + n1, bias[t]);
  }
  for (uint32_t kt = phase; kt < K / 16; kt += 8) { // K / 64 rows a phase, an even number
    __m256i a[2][MaxTok][2];
    for (uint32_t u = 0; u < 2; ++u)
      for (uint32_t t = 0; t < nTok; ++t) { // inputs 0..7 twice, then 8..15 twice
        const __m256i x = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(act[t] + (kt + u * 4) * 16)));
        a[u][t][0] = _mm256_permute2x128_si256(x, x, 0x00);
        a[u][t][1] = _mm256_permute2x128_si256(x, x, 0x11);
      }
    for (uint32_t nt = n0 / 16; nt < n1 / 16; ++nt) {
      __m256i s[MaxTok][2][4];
      for (uint32_t u = 0; u < 2; ++u) {
        const uint8_t *tile = reinterpret_cast<const uint8_t *>(w + size_t(kt + u * 4) * rowWords + size_t(nt) * 24);
        _mm_prefetch(reinterpret_cast<const char *>(tile + 8 * rowWords * 4), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char *>(tile + 8 * rowWords * 4 + 64), _MM_HINT_T0);
        alignas(32) uint8_t buf[32 + 96 + 32];
        uint8_t *b = buf + 32;
        for (int i = 0; i < 3; ++i)
          _mm256_store_si256(reinterpret_cast<__m256i *>(b + i * 32),
                             _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(tile + i * 32)), swap));
        b[-2] = tile[94 ^ 3];
        b[-1] = tile[95 ^ 3];
        for (int g = 0; g < 4; ++g) {
          const __m256i r = _mm256_inserti128_si256(
              _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(b + g * 24 - 2))),
              _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + g * 24 + 10)), 1);
          const __m256i A = _mm256_shuffle_epi8(r, pickA), B = _mm256_shuffle_epi8(r, pickB);
          const __m256i c[4] = {_mm256_blend_epi16(_mm256_srli_epi32(B, 13), _mm256_slli_epi32(B, 6), 0xAA),
                                _mm256_blend_epi16(_mm256_srli_epi32(B, 7), _mm256_slli_epi32(B, 12), 0xAA),
                                _mm256_blend_epi16(_mm256_srli_epi32(A, 9), _mm256_slli_epi32(A, 10), 0xAA),
                                _mm256_blend_epi16(_mm256_srli_epi32(A, 3), _mm256_slli_epi32(A, 16), 0xAA)};
          __m256i v[4];
          for (int q = 0; q < 4; ++q) {
            const __m256i hl = _mm256_mullo_epi16(c[q], cl);
            const __m256i hh = _mm256_add_epi16(_mm256_mulhi_epu16(c[q], cl), _mm256_mullo_epi16(c[q], ch));
            v[q] = _mm256_add_epi16(_mm256_maddubs_epi16(hl, one), _mm256_maddubs_epi16(hh, one));
          }
          for (uint32_t t = 0; t < nTok; ++t)
            for (int half = 0; half < 2; ++half) {
              const __m256i x = _mm256_add_epi32(_mm256_madd_epi16(v[half * 2], a[u][t][0]), _mm256_madd_epi16(v[half * 2 + 1], a[u][t][1]));
              s[t][half][g] = u ? _mm256_add_epi32(s[t][half][g], x) : x;
            }
        }
      }
      for (uint32_t t = 0; t < nTok; ++t)
        for (int half = 0; half < 2; ++half) {
          const __m256i *h = s[t][half];
          const __m256i r = _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(_mm256_hadd_epi32(h[0], h[1]), _mm256_hadd_epi32(h[2], h[3])), order);
          __m256i *o = reinterpret_cast<__m256i *>(out[t] + nt * 16 + half * 8);
          _mm256_storeu_si256(o, _mm256_add_epi32(_mm256_loadu_si256(o), r));
        }
    }
  }
}

Pool::Pool(VkDevice dev, uint32_t threads, const volatile uint32_t *flag, uint32_t H, uint32_t F,
           std::function<const uint32_t *(uint32_t, uint32_t, uint32_t)> weights)
    : dev_(dev), flag_(flag), H_(H), F_(F), weights_(std::move(weights)) {
  for (Batch &b : batch_)
    b.tasks.resize(size_t(MaxExperts) * 16);
  th_.emplace_back([this] { lead(); });
  for (uint32_t i = 1; i < threads; ++i)
    th_.emplace_back([this] { work(); });
}

Pool::~Pool() {
  finish();
  quit_ = true;
  armed_.store(2);
  armed_.notify_all();
  for (auto &t : th_)
    t.join();
}

void Pool::arm(std::vector<Stage> stages) {
  finish();
  stages_ = std::move(stages);
  armed_.store(1, std::memory_order_release);
  armed_.notify_all();
}

void Pool::finish() {
  while (armed_.load(std::memory_order_acquire) == 1)
    _mm_pause();
}

bool Pool::help() {
  uint64_t t = ticket_.load(std::memory_order_acquire);
  if (uint32_t(t) >= batch_[(t >> 32) & 7].count.load(std::memory_order_relaxed))
    return false;
  t = ticket_.fetch_add(1, std::memory_order_acq_rel);
  const Batch &b = batch_[(t >> 32) & 7];
  if (uint32_t(t) >= b.count.load(std::memory_order_relaxed))
    return false;
  const Task &k = b.tasks[uint32_t(t)];
  sums(k.w, k.act, k.nTok, k.K, k.N, k.phase, k.n0, k.n1, k.out);
  done_.fetch_add(1, std::memory_order_acq_rel);
  return true;
}

void Pool::serve(const Stage &s) {
  const auto t0 = std::chrono::steady_clock::now();
  const uint32_t ne = std::min(s.header->experts, MaxExperts);
  if (ne) {
    Batch &b = batch_[++batchNo_ & 7];
    const uint32_t K = s.down ? F_ : H_, N = s.down ? H_ : F_, parts = s.down ? 1 : 2, outRow = 4 * N * parts;
    uint32_t n = 0, row = 0;
    for (uint32_t i = 0; i < ne; ++i) {
      const uint32_t e = s.header->list[i] & 0xFFFF, nTok = std::min(s.header->list[i] >> 16, MaxTok);
      for (uint32_t part = 0; part < parts; ++part) {
        Task k{};
        k.w = weights_(s.layer, e, s.down ? 2 : part);
        k.nTok = nTok;
        k.K = K;
        k.N = N;
        for (uint32_t t = 0; t < nTok; ++t)
          k.act[t] = s.codes + size_t(row + t) * K * parts + size_t(part) * K;
        for (k.phase = 0; k.phase < 4; ++k.phase) {
          for (uint32_t t = 0; t < nTok; ++t)
            k.out[t] = s.out + size_t(row + t) * outRow + size_t(k.phase) * N * parts + size_t(part) * N;
          for (uint32_t h = 0; h < 2; ++h) {
            k.n0 = h * N / 2;
            k.n1 = k.n0 + N / 2;
            b.tasks[n++] = k;
          }
        }
      }
      row += nTok;
    }
    b.count.store(n, std::memory_order_relaxed);
    done_.store(0, std::memory_order_relaxed);
    ticket_.store(uint64_t(batchNo_ & 0xFFFFFFFF) << 32, std::memory_order_release);
    while (help()) {}
    while (done_.load(std::memory_order_acquire) < n)
      _mm_pause();
    if (!s.down) {
      experts += ne;
      rows += row;
    }
  }
  _mm_sfence();
  vkSetEvent(dev_, s.event);
  ++requests;
  if (ne)
    busyNs += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
}

void Pool::lead() {
  for (;;) {
    armed_.wait(0, std::memory_order_acquire);
    if (quit_)
      return;
    size_t i = 0;
    for (; i < stages_.size(); ++i) {
      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0;
      bool late = false;
      while (*flag_ != stages_[i].seq) {
        _mm_pause();
        if ((++spins & 0xFFFF) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(1)) {
          late = true;
          break;
        }
      }
      if (late)
        break;
      serve(stages_[i]);
    }
    if (i < stages_.size()) { // the card never asked: let it run on rather than hang
      std::fprintf(stderr, "cpu experts: no request %zu of %zu within a second\n", i + 1, stages_.size());
      for (; i < stages_.size(); ++i)
        vkSetEvent(dev_, stages_[i].event);
    }
    armed_.store(0, std::memory_order_release);
  }
}

void Pool::work() {
  for (;;) {
    armed_.wait(0, std::memory_order_acquire);
    if (quit_)
      return;
    while (armed_.load(std::memory_order_acquire) == 1)
      if (!help())
        _mm_pause();
  }
}

namespace leaving {
static std::atomic<bool> g_leaving{false}, g_inStep{false};
static std::function<void()> g_setAll;

void on_timeout(std::function<void()> setAllEvents) { g_setAll = std::move(setAllEvents); }

void enter() {
  g_inStep = true; // before the test, so that the handler sees the step or the step sees the handler
  if (g_leaving) {
    g_inStep = false;
    for (;;)
      std::this_thread::sleep_for(std::chrono::seconds(1)); // the handler ends the process
  }
}

void exit() { g_inStep = false; }

#ifdef _WIN32
static BOOL WINAPI on_console_event(DWORD type) {
  if (g_leaving.exchange(true))
    return TRUE;
  const char *what = type == CTRL_C_EVENT ? "Ctrl+C" : type == CTRL_BREAK_EVENT ? "Ctrl+Break" : type == CTRL_CLOSE_EVENT ? "window closed"
                     : type == CTRL_LOGOFF_EVENT ? "log-off" : "shutdown";
  const auto t0 = std::chrono::steady_clock::now();
  const bool inStep = g_inStep;
  auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  while (g_inStep && ms() < 3000.0)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const bool late = g_inStep;
  if (late && g_setAll) {
    g_setAll();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  std::fprintf(stderr, "leaving (%s): %s, %.0f ms\n", what,
               late ? "the step did not end, its events are set" : inStep ? "finished the step in progress" : "no step in progress", ms());
  std::fflush(stderr);
  TerminateProcess(GetCurrentProcess(), 0);
  return TRUE;
}
void install() { SetConsoleCtrlHandler(on_console_event, TRUE); }
#else
void install() {}
#endif
} // namespace leaving

} // namespace cpux
