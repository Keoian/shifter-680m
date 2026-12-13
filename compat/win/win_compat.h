// Windows build shim (clang, MSVC ABI): the POSIX file calls the engine uses,
// with 64-bit sizes. Force-included (-include) so the sources stay unchanged.
#pragma once
#ifdef _WIN32
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <io.h>
#include <stddef.h>

typedef long long ssize_t;
// UCRT's off_t and struct stat are 32-bit; the model files are not.
typedef long long shifter_off_t;
#define off_t shifter_off_t
#define stat _stat64
#define fstat _fstat64

#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_SHARED 1
#define MAP_PRIVATE 2
#define MAP_FAILED ((void *)-1)
#define POSIX_FADV_DONTNEED 4

void *mmap(void *addr, size_t len, int prot, int flags, int fd, long long off);
int munmap(void *addr, size_t len);
ssize_t pread(int fd, void *buf, size_t n, long long off);
// POSIX_FADV_DONTNEED drops the range from the process's working set when the
// file is mapped (the pages go to the standby list): without it a model's
// files stay counted against this process after they were copied to the GPU.
int posix_fadvise(int fd, long long off, long long len, int advice);
// Bytes of commit charge (RAM + page file) still available to this process.
// GPU memory is charged against it; running out hangs the AMD driver.
unsigned long long shifter_commit_available();
// std::filesystem::path::c_str() is wide on Windows.
int open(const wchar_t *path, int flags);
#endif
