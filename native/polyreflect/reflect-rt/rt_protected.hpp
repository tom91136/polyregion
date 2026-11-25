#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>

// XXX _POSIX_C_SOURCE (set by polyinvoke's compile defs) hides RTLD_NEXT on macOS; expose it via
// _DARWIN_C_SOURCE before <dlfcn.h>.
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
  #define _DARWIN_C_SOURCE
#endif

#if defined(__linux__) || defined(__APPLE__)
  #include <dlfcn.h>
#endif

#ifdef __clang__
  #define __RT_ANNOTATE(name) [[clang::annotate(name)]]
#else
  #define __RT_ANNOTATE(name)
#endif

#ifdef _MSC_VER
  #define __RT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define __RT_NOINLINE __attribute__((noinline))
#else
  #define __RT_NOINLINE
#endif

// XXX keep in sync with conventions::Macros.PolyreflectRtOdrAnnotation
#define __RT_ODR __RT_ANNOTATE("polyreflect-rt-odr")

#if defined(__linux__) || defined(__APPLE__)

  #define __DEF_DLSYM(func, ret_type, ...)                                                                                                 \
    ret_type (*_##func)(__VA_ARGS__) = reinterpret_cast<ret_type (*)(__VA_ARGS__)>(dlsym(RTLD_NEXT, #func))

extern "C" inline void *__interposed_malloc(const size_t size) {
  static __DEF_DLSYM(malloc, void *, size_t);
  return _malloc(size);
}

extern "C" inline void *__interposed_calloc(const size_t nmemb, const size_t size) {
  static __DEF_DLSYM(calloc, void *, size_t, size_t);
  return _calloc(nmemb, size);
}

extern "C" inline void *__interposed_memalign(const size_t alignment, const size_t size) {
  #ifdef __APPLE__
  // macOS libc has no memalign.
  static __DEF_DLSYM(posix_memalign, int, void **, size_t, size_t);
  void *ptr = nullptr;
  if (_posix_memalign && _posix_memalign(&ptr, alignment < sizeof(void *) ? sizeof(void *) : alignment, size) == 0) return ptr;
  return nullptr;
  #else
  static __DEF_DLSYM(memalign, void *, size_t, size_t);
  return _memalign(alignment, size);
  #endif
}

extern "C" inline void *__interposed_realloc(void *ptr, const size_t size) {
  static __DEF_DLSYM(realloc, void *, void *, size_t);
  return _realloc(ptr, size);
}

extern "C" inline void __interposed_free(void *ptr) {
  static __DEF_DLSYM(free, void, void *);
  _free(ptr);
}

#else

// XXX HeapAlloc bypasses InterposePass; std::malloc would recurse via _rt_record during init.
  #include <algorithm>
  #include <cstring>

  #include <windows.h>

  #include <polyrt/page_guard.hpp>

extern "C" inline void __interposed_free(void *ptr);

namespace details {
inline size_t writeWatchPage() { return polyregion::polyrt::guard::pageSize(); }
inline size_t writeWatchLimit() { return polyregion::polyrt::guard::MinGuardPages * writeWatchPage(); }
inline const polyregion::polyrt::guard::WriteWatchHeader *writeWatchHeader(const void *ptr) {
  return reinterpret_cast<const polyregion::polyrt::guard::WriteWatchHeader *>(static_cast<const char *>(ptr) - writeWatchPage());
}
inline bool isWriteWatchBlock(const void *ptr) {
  const auto address = reinterpret_cast<uintptr_t>(ptr);
  if (address % writeWatchPage() != 0 || address < writeWatchPage()) return false;
  const auto *header = static_cast<const char *>(ptr) - writeWatchPage();
  MEMORY_BASIC_INFORMATION info{};
  if (::VirtualQuery(header, &info, sizeof(info)) != sizeof(info) || info.State != MEM_COMMIT || info.Protect != PAGE_READWRITE
      || info.AllocationBase != header)
    return false;
  return writeWatchHeader(ptr)->magic == polyregion::polyrt::guard::WriteWatchMagic;
}
inline void *writeWatchAlloc(const size_t bytes) {
  if (bytes > SIZE_MAX - 3 * writeWatchPage()) return nullptr;
  const size_t span = (bytes + writeWatchPage() - 1) / writeWatchPage() * writeWatchPage();
  auto *base = ::VirtualAlloc(nullptr, span + 2 * writeWatchPage(), MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE);
  if (!base) return nullptr;
  const polyregion::polyrt::guard::WriteWatchHeader header{polyregion::polyrt::guard::WriteWatchMagic, bytes};
  std::memcpy(base, &header, sizeof(header));
  ::ResetWriteWatch(base, span + 2 * writeWatchPage());
  return static_cast<char *>(base) + writeWatchPage();
}
inline size_t writeWatchSize(const void *ptr) { return writeWatchHeader(ptr)->bytes; }
} // namespace details

extern "C" inline void *__interposed_malloc(const size_t size) {
  if (size > details::writeWatchLimit())
    if (auto *p = details::writeWatchAlloc(size)) return p;
  return ::HeapAlloc(::GetProcessHeap(), 0, size);
}
extern "C" inline void *__interposed_calloc(const size_t nmemb, const size_t size) {
  const size_t bytes = nmemb * size;
  if (bytes > details::writeWatchLimit())
    if (auto *p = details::writeWatchAlloc(bytes)) return p;
  return ::HeapAlloc(::GetProcessHeap(), HEAP_ZERO_MEMORY, bytes);
}
extern "C" inline void *__interposed_realloc(void *ptr, const size_t size) {
  if (!ptr) return __interposed_malloc(size);
  if (details::isWriteWatchBlock(ptr)) {
    const size_t old = details::writeWatchSize(ptr);
    void *p = __interposed_malloc(size);
    if (!p) return nullptr;
    std::memcpy(p, ptr, std::min(old, size));
    __interposed_free(ptr);
    return p;
  }
  return ::HeapReAlloc(::GetProcessHeap(), 0, ptr, size);
}
extern "C" inline void *__interposed_memalign(const size_t alignment, const size_t size) {
  const size_t align = alignment < sizeof(void *) ? sizeof(void *) : alignment;
  if (align <= details::writeWatchPage() && size > details::writeWatchLimit()) return details::writeWatchAlloc(size);
  auto *raw = static_cast<char *>(::HeapAlloc(::GetProcessHeap(), 0, size + align + sizeof(void *)));
  if (!raw) return nullptr;
  const auto aligned = (reinterpret_cast<uintptr_t>(raw) + sizeof(void *) + align - 1) & ~(static_cast<uintptr_t>(align) - 1);
  reinterpret_cast<void **>(aligned)[-1] = raw;
  return reinterpret_cast<void *>(aligned);
}
extern "C" inline void __interposed_aligned_free(void *ptr) {
  if (!ptr) return;
  if (details::isWriteWatchBlock(ptr)) {
    ::VirtualFree(static_cast<char *>(ptr) - details::writeWatchPage(), 0, MEM_RELEASE);
    return;
  }
  ::HeapFree(::GetProcessHeap(), 0, static_cast<void **>(ptr)[-1]);
}
extern "C" inline void __interposed_free(void *ptr) {
  if (!ptr) return;
  if (details::isWriteWatchBlock(ptr)) ::VirtualFree(static_cast<char *>(ptr) - details::writeWatchPage(), 0, MEM_RELEASE);
  else ::HeapFree(::GetProcessHeap(), 0, ptr);
}

#endif

#if defined(_MSC_VER) || defined(__APPLE__)
// MSVC: libucrt strong externs collide with __interceptor_ weak fallbacks. Darwin: weak
// undefined refs don't survive ld64.lld LTO. Both bypass to the dlsym interposer.
  #define __RT_ALTERNATIVE(func) __interposed_##func
#else
extern "C" __attribute__((weak)) void *__interceptor_malloc(size_t size);
extern "C" __attribute__((weak)) void *__interceptor_calloc(size_t nmemb, size_t size);
extern "C" __attribute__((weak)) void *__interceptor_realloc(void *ptr, size_t size);
extern "C" __attribute__((weak)) void *__interceptor_memalign(size_t alignment, size_t size);
extern "C" __attribute__((weak)) void __interceptor_free(void *ptr);

  // XXX Inside libpolyreflect-rt the ReflectService ctor allocates during dlopen, before
  // dlsym(RTLD_NEXT,...) can resolve; route to plain libc to avoid a PC=0 crash. The .so
  // doesn't override malloc/free itself so this stays safe.
  #ifdef __RT_IMPL
    #include <cstdlib>
    #ifdef __linux__
      #include <malloc.h>
    #endif
    #define __RT_ALTERNATIVE(func) ::func
  #else
    #define __RT_ALTERNATIVE(func) (__interceptor_##func ? __interceptor_##func : __interposed_##func)
  #endif
#endif
