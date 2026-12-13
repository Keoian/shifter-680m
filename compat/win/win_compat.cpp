// Implementation of win_compat.h. Built without the force-include.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <fcntl.h>
#include <io.h>
#include <stddef.h>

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
  return p ? p : reinterpret_cast<void *>(-1);
}

int munmap(void *addr, size_t) { return UnmapViewOfFile(addr) ? 0 : -1; }

long long pread(int fd, void *buf, size_t n, long long off) {
  HANDLE file = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
  if (file == INVALID_HANDLE_VALUE)
    return -1;
  OVERLAPPED ov{};
  ov.Offset = DWORD(off & 0xffffffffll);
  ov.OffsetHigh = DWORD(static_cast<unsigned long long>(off) >> 32);
  DWORD got = 0;
  DWORD want = n > 0x40000000u ? 0x40000000u : DWORD(n);
  if (!ReadFile(file, buf, want, &got, &ov) && GetLastError() != ERROR_HANDLE_EOF)
    return -1;
  return got;
}

int open(const wchar_t *path, int flags) {
  return _wopen(path, flags | _O_BINARY | _O_NOINHERIT);
}
