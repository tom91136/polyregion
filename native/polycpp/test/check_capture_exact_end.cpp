#pragma region case: capture_exact_end
#pragma region offload-only
#pragma region targets: cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

#include <cstddef>
#include <cstdint>
#include <cstdio>

#ifdef _WIN32
  #include <windows.h>
#else
  #include <unistd.h>

  #include <sys/mman.h>
#endif

#include "reflect-rt/rt_reflect.hpp"
#include "test_utils.h"

struct Node {
  int *p;
  int v;
};

struct Span {
  Node *begin;
  Node *end;
  Node *cap;
};

int main() {
#ifdef _WIN32
  SYSTEM_INFO info;
  GetSystemInfo(&info);
  const size_t page = info.dwPageSize;
  auto *map = static_cast<char *>(VirtualAlloc(nullptr, 2 * page, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
  DWORD previous = 0;
  if (!map || !VirtualProtect(map + page, page, PAGE_NOACCESS, &previous)) {
    std::printf("fail");
    return 1;
  }
#else
  const auto page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  auto *map = static_cast<char *>(mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  if (map == MAP_FAILED || mprotect(map + page, page, PROT_NONE) != 0) {
    std::printf("fail");
    return 1;
  }
#endif
  const size_t n = page / sizeof(Node);
  polyregion::rt_reflect::_rt_record(map, page, polyregion::rt_reflect::Type::HeapMalloc);

  auto *nodes = reinterpret_cast<Node *>(map);
  int *targets = new int[n];
  for (size_t i = 0; i < n; ++i) {
    targets[i] = static_cast<int>(i) * 2;
    nodes[i] = Node{&targets[i], static_cast<int>(i)};
  }
  const Span span{nodes, nodes + n, nodes + n};

  long *out = new long[n]{};
  __polyregion_offload_workgroup__(static_cast<uint32_t>(n), [=](uint32_t g) { out[g] = span.begin[g].v + *span.begin[g].p; });

  size_t bad = 0;
  for (size_t i = 0; i < n; ++i)
    bad += out[i] != static_cast<long>(i) * 3;
  std::printf(bad == 0 ? "pass" : "fail");
  return bad == 0 ? 0 : 1;
}
