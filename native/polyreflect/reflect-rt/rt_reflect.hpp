#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#ifdef __RT_IMPL
  #include <atomic>
  #include <chrono>
  #include <cinttypes>
  #include <cstdarg>
  #include <cstdio>
  #include <cstdlib>
  #include <mutex>
  #include <optional>
  #include <shared_mutex>

  #include "rt_alloc.hpp"
  #include "rt_hashmap.hpp"
  #include "rt_index.hpp"

  #ifdef __has_feature
    #if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
      #define __RT_SANITIZED 1
    #endif
  #endif
  #if (defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || defined(__RT_SANITIZED))                                           \
      && __has_include(<sanitizer/allocator_interface.h>)
    #include <sanitizer/allocator_interface.h>
    #define __RT_SANITIZER_HOOKS 1
  #endif

  #ifdef _WIN32
    #include <windows.h>
using pid_t = DWORD;
  #else
    #include <pthread.h>
    #include <unistd.h>
using pid_t = pid_t;
  #endif

#endif

// NOLINTBEGIN(misc-definitions-in-headers, modernize-use-designated-initializers)

namespace polyregion::rt_reflect {

extern "C" enum class Type : uint8_t {
  Unknown = 1,
  StackAlloc,
  StackFree,

  HeapMalloc,
  HeapCalloc,
  HeapRealloc,
  HeapMemalign,
  HeapAlignedAlloc,
  HeapFree,
  HeapCXXNew,
  HeapCXXDelete,
  HeapSanitizer,

  // XXX RO static segment (PT_LOAD without W/X) registered at polystl init so SMA can resolve captured .rodata pointers.
  StaticRodata,
  StaticData,
};

extern "C" struct PtrMeta {
  size_t size;
  size_t offset;
  Type type;
};

template <typename E> constexpr std::underlying_type_t<E> to_integral(E e) { return static_cast<std::underlying_type_t<E>>(e); }

constexpr bool isHeap(const Type t) {
  return to_integral(t) >= to_integral(Type::HeapMalloc) && to_integral(t) <= to_integral(Type::HeapSanitizer);
}

constexpr const char *to_string(const Type t) {
  switch (t) {
    case Type::Unknown: return "Unknown";
    case Type::StackAlloc: return "StackAlloc";
    case Type::StackFree: return "StackFree";

    case Type::HeapMalloc: return "HeapMalloc";
    case Type::HeapCalloc: return "HeapCalloc";
    case Type::HeapRealloc: return "HeapRealloc";
    case Type::HeapMemalign: return "HeapMemalign";
    case Type::HeapAlignedAlloc: return "HeapAlignedAlloc";
    case Type::HeapFree: return "HeapFree";
    case Type::HeapCXXNew: return "HeapCXXNew";
    case Type::HeapCXXDelete: return "HeapCXXDelete";
    case Type::HeapSanitizer: return "HeapSanitizer";
    case Type::StaticRodata: return "StaticRodata";
    case Type::StaticData: return "StaticData";
  }
  return "Undefined";
}

#ifndef __RT_IMPL
  #ifdef _MSC_VER
extern "C" __declspec(dllimport) PtrMeta _rt_reflect_p(const void *ptr);
extern "C" __declspec(dllimport) PtrMeta _rt_reflect_v(uintptr_t ptrValue);
extern "C" __declspec(dllimport) void _rt_record(const void *ptr, size_t size, Type type);
extern "C" __declspec(dllimport) void _rt_release(void *ptr, Type type);
extern "C" __declspec(dllimport) void _rt_set_release_cb(void (*cb)(void *, size_t));
extern "C" __declspec(dllimport) void _rt_set_reclaim_cb(void (*cb)(const void *, size_t, bool));
extern "C" __declspec(dllimport) void _rt_reclaim(const void *ptr, size_t size, bool forWrite);
  #else
extern "C" PtrMeta _rt_reflect_p(const void *ptr);
extern "C" PtrMeta _rt_reflect_v(uintptr_t ptrValue);
extern "C" void _rt_record(const void *ptr, size_t size, Type type);
extern "C" void _rt_release(void *ptr, Type type);
extern "C" void _rt_set_release_cb(void (*cb)(void *, size_t));
extern "C" void _rt_set_reclaim_cb(void (*cb)(const void *, size_t, bool));
extern "C" void _rt_reclaim(const void *ptr, size_t size, bool forWrite);
  #endif
#endif

#ifdef __RT_IMPL

  #ifdef _MSC_VER
    #define __RT_EXPORTED __RT_NOINLINE __declspec(dllexport)
    #define __RT_PRINTF_FORMAT(fmt_index, first_arg)
  #else
    #define __RT_EXPORTED __RT_NOINLINE __attribute__((visibility("default")))
    #define __RT_PRINTF_FORMAT(fmt_index, first_arg) __attribute__((format(printf, fmt_index, first_arg)))
  #endif

namespace details {

extern "C" struct PtrInfo {
  uintptr_t base;
  size_t size;
  Type type;
};

using namespace std::chrono;

__RT_ODR int safe_vasprintf(char **buffer, const char *format, va_list args) {
  va_list args0;
  va_copy(args0, args);
  const int size = std::vsnprintf(nullptr, 0, format, args0);
  va_end(args0);

  if (size < 0) {
    va_end(args);
    *buffer = nullptr;
    return -1;
  }
  *buffer = static_cast<char *>(__RT_ALTERNATIVE(calloc)(1, size + 1));
  std::vsnprintf(*buffer, size + 1, format, args);
  va_end(args);
  return size;
}

// NOLINTNEXTLINE(modernize-avoid-variadic-functions)
__RT_ODR __RT_PRINTF_FORMAT(2, 3) int safe_snprintf(char **buffer, const char *format, ...) {
  va_list args;
  va_start(args, format);
  const int size = safe_vasprintf(buffer, format, args);
  va_end(args);
  return size;
}

// NOLINTNEXTLINE(modernize-avoid-variadic-functions)
__RT_ODR __RT_PRINTF_FORMAT(2, 3) int safe_fprintf(FILE *stream, const char *format, ...) {
  if (!stream) return 0;
  va_list args;
  va_start(args, format);
  char *buffer{};
  const int size = safe_vasprintf(&buffer, format, args);
  va_end(args);
  if (size > 0) {
    const auto written = static_cast<int>(fwrite(buffer, 1, size, stream));
    __RT_ALTERNATIVE(free)(buffer);
    return written;
  }
  return size;
}

__RT_ODR void fail() {
  std::fflush(stderr);
  std::abort();
}

struct PtrRecord {
  time_point<steady_clock> point;
  PtrInfo info;
};

// path env var: when set, the service writes a chrome-tracing JSON trace there
inline constexpr auto TraceEnv = "POLYREFLECT_TRACE";

class ReflectService {

  HashMap<uintptr_t, PtrRecord> data;
  HashMap<uintptr_t, size_t> staticHolders;
  IntervalIndex<PtrRecord> index;
  std::shared_mutex mutex{};
  mutable std::atomic<size_t> probes{0};
  std::FILE *trace{};
  time_point<steady_clock> start;

  __RT_ODR const PtrRecord *queryUnsafe(const uintptr_t ptr, const bool allowSubrange) const {
    const PtrRecord *result = data.find(ptr);
    if (result) return result;
    if (!allowSubrange) return nullptr;
    // XXX Prefer strict containment; fall back to past-end (`int xs[n]; xs + n` is legitimate).
    // Without the preference one record's past-end would hijack the next record's base lookup.
    size_t visited = 0;
    result = index.containing(ptr, visited);
    if (!result) result = index.endingAt(ptr, visited);
    probes.fetch_add(visited, std::memory_order_relaxed);
    return result;
  }

public:
  __RT_ODR ReflectService() : data([](auto x) { return x; }), staticHolders([](auto x) { return x; }), start(steady_clock::now()) {
    if (const char *path = std::getenv(TraceEnv)) {
      trace = std::fopen(path, "w");
      if (trace) safe_fprintf(trace, "[\n");
    }
    safe_fprintf(stderr, "[PtrReflect] started\n");
  }

  __RT_ODR void blockingRecord(const PtrInfo &info, const time_point<steady_clock> now = steady_clock::now()) {
    const std::unique_lock lock(mutex);
    if (info.type == Type::StaticData) {
      const auto *held = staticHolders.find(info.base);
      const size_t holders = held ? *held : 0;
      staticHolders.erase(info.base);
      staticHolders.emplace(info.base, holders + 1);
      if (holders > 0) return;
    }
    // XXX upsert: foreign HeapFree paths can recycle addresses without notifying us.
    if (!data.emplace(info.base, PtrRecord{now, info})) {
      index.erase(info.base);
      data.erase(info.base);
      data.emplace(info.base, PtrRecord{now, info});
    }
    index.insert(info.base, info.size, data.find(info.base));
  }

  __RT_ODR std::optional<PtrInfo> blockingRelease(const uintptr_t ptr, const Type type,
                                                  const time_point<steady_clock> now = steady_clock::now()) {
    const std::unique_lock lock(mutex);
    if (type == Type::StaticData) {
      if (const auto *held = staticHolders.find(ptr)) {
        const size_t holders = *held;
        staticHolders.erase(ptr);
        if (holders > 1) {
          staticHolders.emplace(ptr, holders - 1);
          if (const auto *rec = queryUnsafe(ptr, false)) return rec->info;
        }
      }
    }
    if (const auto *rec = queryUnsafe(ptr, false)) {
      if (trace)
        safe_fprintf(trace,
                     "  {\"name\":\"0x%" PRIxPTR " (%zu)\",\"cat\":\"%s\",\"ph\":\"X\","
                     "\"ts\":%" PRId64 ",\"dur\":%" PRId64 ",\"pid\":0,\"tid\":0},\n",
                     rec->info.base, rec->info.size, to_string(rec->info.type),
                     duration_cast<microseconds>(rec->point.time_since_epoch()).count(),
                     duration_cast<microseconds>(now - rec->point).count());
      const PtrInfo info = rec->info;
      index.erase(ptr);
      data.erase(ptr);
      return info;
    }
    if (!isHeap(type) && type != Type::StaticData)
      safe_fprintf(stderr, "[PtrReflect] failed to release %p (type=%s)\n", reinterpret_cast<void *>(ptr), to_string(type));
    return std::nullopt;
  }

  __RT_ODR void finishTrace() {
    const std::unique_lock lock(mutex);
    if (!trace) return;
    const auto now = steady_clock::now();
    // Final event has no trailing comma; closes the JSON array.
    safe_fprintf(trace,
                 "  {\"name\":\"runtime\",\"cat\":\"global\",\"ph\":\"X\","
                 "\"ts\":%" PRId64 ",\"dur\":%" PRId64 ",\"pid\":0,\"tid\":0}\n]\n",
                 duration_cast<microseconds>(start.time_since_epoch()).count(), duration_cast<microseconds>(now - start).count());
    std::fclose(trace);
    trace = nullptr;
  }

  __RT_ODR PtrMeta blockingQuery(const uintptr_t ptrValue) {
    const std::shared_lock lock(mutex);
    if (const auto *const it = queryUnsafe(ptrValue, true)) return PtrMeta{it->info.size, ptrValue - it->info.base, it->info.type};
    return PtrMeta{0, 0, Type::Unknown};
  }

  __RT_ODR PtrMeta blockingQuery(const void *ptr) { return blockingQuery(reinterpret_cast<uintptr_t>(ptr)); }

  __RT_ODR size_t subrangeProbes() const { return probes.load(std::memory_order_relaxed); }

  __RT_ODR ~ReflectService() = default;
};

// XXX Service is leaked: driver-internal teardowns (CUDA/HSA) call into interposed free() during
// process exit, which would race the HashMap destructor and SIGSEGV. OS reclaims at exit.
inline std::atomic_bool serviceInit{false};
__RT_ODR inline ReflectService *_rt_get() {
  static ReflectService *const instance = new ReflectService();
  return instance;
}
inline auto _ = [] {
  auto *svc = _rt_get();
  serviceInit.store(true);
  std::atexit([] {
    serviceInit.store(false, std::memory_order_relaxed);
    _rt_get()->finishTrace();
    safe_fprintf(stderr, "[PtrReflect] terminated\n");
  });
  return svc;
}();

// XXX TLS re-entry flag: a throw inside a service call mallocs an exception, which would
// re-enter _rt_record on the same mutex; same for internal HashMap rehash/emplace.
enum class Reentry : uint8_t { None, Service, ReleaseHook };
  #if defined(__APPLE__) && defined(__RT_SANITIZER_HOOKS)
__RT_ODR inline pthread_key_t _rt_service_key() {
  static const pthread_key_t key = [] {
    pthread_key_t k;
    pthread_key_create(&k, nullptr);
    return k;
  }();
  return key;
}
__RT_ODR inline Reentry _rt_reentry() { return static_cast<Reentry>(reinterpret_cast<uintptr_t>(pthread_getspecific(_rt_service_key()))); }
__RT_ODR inline void _rt_set_reentry(const Reentry state) {
  pthread_setspecific(_rt_service_key(), reinterpret_cast<void *>(static_cast<uintptr_t>(state)));
}
  #else
__RT_ODR inline Reentry &_rt_reentry_flag() {
  thread_local Reentry state = Reentry::None;
  return state;
}
__RT_ODR inline Reentry _rt_reentry() { return _rt_reentry_flag(); }
__RT_ODR inline void _rt_set_reentry(const Reentry state) { _rt_reentry_flag() = state; }
  #endif
__RT_ODR inline bool _rt_in_service() { return _rt_reentry() == Reentry::Service; }
struct _rt_reentry_guard {
  Reentry prev;
  __RT_ODR explicit _rt_reentry_guard(const Reentry state) : prev(_rt_reentry()) { _rt_set_reentry(state); }
  __RT_ODR ~_rt_reentry_guard() { _rt_set_reentry(prev); }
};

__RT_ODR inline std::atomic<void (*)(void *, size_t)> &_rt_release_cb() {
  static std::atomic<void (*)(void *, size_t)> cb{nullptr};
  return cb;
}

__RT_ODR inline std::atomic<void (*)(const void *, size_t, bool)> &_rt_reclaim_cb() {
  static std::atomic<void (*)(const void *, size_t, bool)> cb{nullptr};
  return cb;
}

} // namespace details

extern "C" __RT_ODR __RT_EXPORTED void _rt_set_release_cb(void (*cb)(void *, size_t)) {
  details::_rt_release_cb().store(cb, std::memory_order_release);
}

extern "C" __RT_ODR __RT_EXPORTED void _rt_set_reclaim_cb(void (*cb)(const void *, size_t, bool)) {
  details::_rt_reclaim_cb().store(cb, std::memory_order_release);
}

// host code outside the fault path (syscalls, realloc) is about to access [ptr, ptr + size)
extern "C" __RT_ODR __RT_EXPORTED void _rt_reclaim(const void *ptr, const size_t size, const bool forWrite) {
  if (!ptr || size == 0) return;
  if (const auto cb = details::_rt_reclaim_cb().load(std::memory_order_acquire)) cb(ptr, size, forWrite);
}

extern "C" __RT_ODR __RT_EXPORTED void _rt_record(const void *ptr, const size_t size, const Type type) {
  if (!details::serviceInit.load() && type != Type::StaticData) return;
  if (details::_rt_in_service()) return;
  const details::_rt_reentry_guard guard(details::Reentry::Service);
  details::_rt_get()->blockingRecord(details::PtrInfo{reinterpret_cast<uintptr_t>(ptr), size, type});
}
extern "C" __RT_ODR __RT_EXPORTED void _rt_release(void *ptr, const Type type) {
  if (!ptr) return;
  if (!details::serviceInit.load()) return;
  if (details::_rt_in_service()) return;
  const auto released = [&] {
    const details::_rt_reentry_guard guard(details::Reentry::Service);
    return details::_rt_get()->blockingRelease(reinterpret_cast<uintptr_t>(ptr), type);
  }();
  if (details::_rt_reentry() == details::Reentry::ReleaseHook) return;
  if (type == Type::HeapFree || type == Type::HeapCXXDelete || (type == Type::HeapSanitizer && released))
    if (const auto cb = details::_rt_release_cb().load(std::memory_order_acquire)) {
      const details::_rt_reentry_guard guard(details::Reentry::ReleaseHook);
      cb(ptr, released ? released->size : 0);
    }
}

extern "C" __RT_ODR __RT_EXPORTED PtrMeta _rt_reflect_p(const void *ptr) {
  if (details::_rt_in_service()) return PtrMeta{0, 0, Type::Unknown};
  const details::_rt_reentry_guard guard(details::Reentry::Service);
  return details::_rt_get()->blockingQuery(ptr);
}
extern "C" __RT_ODR __RT_EXPORTED PtrMeta _rt_reflect_v(const uintptr_t ptrValue) {
  if (details::_rt_in_service()) return PtrMeta{0, 0, Type::Unknown};
  const details::_rt_reentry_guard guard(details::Reentry::Service);
  return details::_rt_get()->blockingQuery(ptrValue);
}

  #ifdef __RT_SANITIZER_HOOKS
namespace details {
inline const int sanitizerHooks = __sanitizer_install_malloc_and_free_hooks(
    [](const volatile void *ptr, const size_t size) { _rt_record(const_cast<const void *>(ptr), size, Type::HeapSanitizer); },
    [](const volatile void *ptr) { _rt_release(const_cast<void *>(ptr), Type::HeapSanitizer); });
} // namespace details
  #endif

#endif
} // namespace polyregion::rt_reflect

// NOLINTEND(misc-definitions-in-headers, modernize-use-designated-initializers)
