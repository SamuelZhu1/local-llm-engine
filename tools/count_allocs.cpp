// Counts heap allocations during decode (operator new and malloc are
// interposed). Build and run, not part of CI because it needs real weights:
//   g++ -O2 -std=c++17 -mavx2 -mfma -fopenmp -Isrc tools/count_allocs.cpp \
//       src/model.cpp src/kernels.cpp -o count_allocs
//   ./count_allocs qwen_int8.bin
// Measured Nov 30 2026: 0 operator new and 0 malloc calls over 200 tokens.
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>
#include "model.h"
static std::atomic<long> g_news{0};
void* operator new(size_t n) { g_news++; void* p = std::malloc(n ? n : 1); if (!p) throw std::bad_alloc(); return p; }
void* operator new[](size_t n) { g_news++; void* p = std::malloc(n ? n : 1); if (!p) throw std::bad_alloc(); return p; }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
extern "C" { extern void* __libc_malloc(size_t); }
static std::atomic<long> g_mallocs{0}; static bool g_on = false;
extern "C" void* malloc(size_t n) { if (g_on) g_mallocs++; return __libc_malloc(n); }
int main(int argc, char** argv) {
  lle::Model m(argv[1], 4, 2048);
  std::vector<int32_t> p = {791, 6722, 315, 9625, 374};
  m.prefill(p.data(), (int)p.size());
  int tok = 12095;
  for (int i = 0; i < 5; ++i) m.decode(tok);   // warm up OpenMP thread pool
  long n0 = g_news; g_mallocs = 0; g_on = true;
  for (int i = 0; i < 200; ++i) { const float* l = m.decode(tok); (void)l; }
  g_on = false;
  std::printf("decode x200: operator new calls %ld, malloc calls %ld\n", g_news - n0, (long)g_mallocs);
}
