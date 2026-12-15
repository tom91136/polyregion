#pragma region case: shared_library_globals
#pragma region targets: host cuda
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DLIBRARY=1 {shared_library_flags} -o {output}.library.so {input}
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} {dynamic_load_flags} -o {output} {input}
#pragma region do: {output} {output}.library.so
#pragma region requires: pass
#pragma region stderr-count: 0 polyreflect tracking is INACTIVE

#include <cstdint>
#include <cstdio>

#ifdef _WIN32
  #define LIBRARY_EXPORT extern "C" __declspec(dllexport)
#else
  #define LIBRARY_EXPORT extern "C" __attribute__((visibility("default")))
#endif

constexpr uint32_t L = 64;

inline int shared_inline[L];

#ifdef LIBRARY

int library_only[L];

LIBRARY_EXPORT int *library_shared_inline() { return shared_inline; }
LIBRARY_EXPORT int *library_only_array() { return library_only; }

#else

  #include <string>

  #include "test_utils.h"

  #ifdef _WIN32
    #include <windows.h>
  #else
    #include <dlfcn.h>
  #endif

static int launch(int *shared, const int *only, const int round) {
  int expected[L], out[L];
  for (uint32_t g = 0; g < L; ++g)
    expected[g] = shared[g] + (only ? only[g] : 0);
  const int offset = round * 1000;
  __polyregion_offload_workgroup__(L, [=, &out](uint32_t g) {
    shared[g] += only ? only[g] : 0;
    out[g] = shared[g] + offset;
  });
  int bad = 0;
  for (uint32_t g = 0; g < L; ++g)
    bad += shared[g] != expected[g] || out[g] != expected[g] + offset;
  if (bad) std::printf("round %d: %d mismatches\n", round, bad);
  return bad;
}

int main(int, char **argv) {
  std::string path = argv[1];
  #ifdef _WIN32
  HMODULE library = LoadLibraryA(path.c_str());
  if (!library) return std::printf("LoadLibrary failed: %lu\n", GetLastError()), 1;
  const auto symbol = [&](const char *name) { return reinterpret_cast<void *>(GetProcAddress(library, name)); };
  #else
  if (path.find('/') == std::string::npos) path = "./" + path;
  void *library = dlopen(path.c_str(), RTLD_NOW);
  if (!library) return std::printf("dlopen failed: %s\n", dlerror()), 1;
  const auto symbol = [&](const char *name) { return dlsym(library, name); };
  #endif
  auto *library_shared = reinterpret_cast<int *(*)()>(symbol("library_shared_inline"))();
  auto *library_only = reinterpret_cast<int *(*)()>(symbol("library_only_array"))();

  #if defined(__linux__)
  if (library_shared != shared_inline) return std::printf("library does not bind to the executable's shared_inline\n"), 1;
  #endif

  int bad = 0;
  for (uint32_t g = 0; g < L; ++g) {
    shared_inline[g] = static_cast<int>(g);
    library_only[g] = 100 + static_cast<int>(g);
  }
  bad += launch(library_shared, library_only, 1);
  bad += launch(shared_inline, library_only, 2);

  #ifdef _WIN32
  FreeLibrary(library);
  #else
  dlclose(library);
  #endif

  bad += launch(shared_inline, nullptr, 3);

  std::printf(bad == 0 ? "pass" : "fail");
  return bad == 0 ? 0 : 1;
}

#endif
