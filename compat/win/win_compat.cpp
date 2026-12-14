// Implementation of win_compat.h. Built without the force-include.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <fcntl.h>
#include <io.h>
#include <stddef.h>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace {
struct View {
  int fd;
  char *base;
  size_t len;
};
std::vector<View> g_views; // whole-file views, for posix_fadvise
std::mutex g_viewsMutex;
} // namespace

void *mmap(void *, size_t len, int, int, int fd, long long off) {
  HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  if (file == INVALID_HANDLE_VALUE)
    return reinterpret_cast<void *>(-1);
  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping)
    return reinterpret_cast<void *>(-1);
  void *p = MapViewOfFile(mapping, FILE_MAP_READ, DWORD(static_cast<unsigned long long>(off) >> 32),
                          DWORD(off & 0xffffffffll), len);
  CloseHandle(mapping); // the view keeps the mapping alive
  if (!p)
    return reinterpret_cast<void *>(-1);
  if (off == 0) {
    std::lock_guard<std::mutex> lk(g_viewsMutex);
    g_views.push_back({fd, static_cast<char *>(p), len});
  }
  return p;
}

unsigned long long shifter_commit_available() {
  MEMORYSTATUSEX ms{};
  ms.dwLength = sizeof(ms);
  if (!GlobalMemoryStatusEx(&ms))
    return ~0ull;
  return ms.ullAvailPageFile;
}

int munmap(void *addr, size_t) {
  {
    std::lock_guard<std::mutex> lk(g_viewsMutex);
    for (size_t i = 0; i < g_views.size(); ++i)
      if (g_views[i].base == addr) {
        g_views.erase(g_views.begin() + long(i));
        break;
      }
  }
  return UnmapViewOfFile(addr) ? 0 : -1;
}

int posix_fadvise(int fd, long long off, long long len, int advice) {
  if (advice != 4) // POSIX_FADV_DONTNEED
    return 0;
  std::lock_guard<std::mutex> lk(g_viewsMutex);
  for (const View &v : g_views) {
    if (v.fd != fd || off < 0 || size_t(off) >= v.len)
      continue;
    const size_t page = 4096;
    size_t beg = (size_t(off) + page - 1) & ~(page - 1);
    size_t end = (len <= 0 || size_t(off) + size_t(len) > v.len) ? v.len : size_t(off) + size_t(len);
    end &= ~(page - 1);
    // Unlocking pages that are not locked removes them from the working set.
    if (end > beg)
      VirtualUnlock(v.base + beg, end - beg);
  }
  return 0;
}

long long pread(int fd, void *buf, size_t n, long long off) {
  HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  if (file == INVALID_HANDLE_VALUE)
    return -1;
  // open() below makes read-only handles overlapped, so reads from several
  // threads (the n-gram table's row pool) run side by side: a synchronous
  // handle would queue them one after another.
  thread_local HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  OVERLAPPED ov{};
  ov.Offset = DWORD(off & 0xffffffffll);
  ov.OffsetHigh = DWORD(static_cast<unsigned long long>(off) >> 32);
  ov.hEvent = event;
  DWORD got = 0;
  DWORD want = n > 0x40000000u ? 0x40000000u : DWORD(n);
  if (!ReadFile(file, buf, want, &got, &ov)) {
    const DWORD err = GetLastError();
    if (err == ERROR_HANDLE_EOF)
      return 0;
    if (err != ERROR_IO_PENDING)
      return -1;
    if (!GetOverlappedResult(file, &ov, &got, TRUE))
      return GetLastError() == ERROR_HANDLE_EOF ? 0 : -1;
  }
  return got;
}

int open(const wchar_t *path, int flags) {
  // SHIFTER_SYNC_IO=1: plain synchronous handles (for comparing read speeds).
  static const bool syncIo = std::getenv("SHIFTER_SYNC_IO") != nullptr;
  if (!syncIo && (flags & (_O_WRONLY | _O_RDWR | _O_CREAT)) == 0) {
    HANDLE h = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                           nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS,
                           nullptr);
    if (h == INVALID_HANDLE_VALUE)
      return -1;
    int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), _O_RDONLY | _O_BINARY);
    if (fd < 0)
      CloseHandle(h);
    return fd;
  }
  return _wopen(path, flags | _O_BINARY | _O_NOINHERIT);
}

// Windows may run a process in a minimized or background console at reduced
// speed ("efficiency mode"): the engine's short CPU bursts between GPU waits
// (sampling, recording commands) then take two to three times as long. Opt out
// at start; ENGINE_QOS=0 leaves the system default.
namespace {
struct HighQos {
  HighQos() {
    const char *e = std::getenv("ENGINE_QOS");
    if (e && e[0] == '0')
      return;
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0; // never throttle
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st));
  }
} g_highQos;
} // namespace
