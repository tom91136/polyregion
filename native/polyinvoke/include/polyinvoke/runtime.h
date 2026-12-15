#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "polyregion/compat.h"
#include "polyregion/env_keys.h"
#include "polyregion/error.h"
#include "polyregion/export.h"
#include "polyregion/types.h"

// Internal CPU-codegen ABI: the HostThreaded launcher sets this per worker before invoking a kernel.
extern "C" POLYREGION_EXPORT uint64_t __polyregion_host_thread_global_idx();  // NOLINT(*-reserved-identifier)
extern "C" POLYREGION_EXPORT uint64_t __polyregion_host_thread_global_size(); // NOLINT(*-reserved-identifier)

#ifdef POLYINVOKE_TRACE
  #error POLYINVOKE_TRACE already defined
#else
  #define POLYINVOKE_TRACE()                                                                                                               \
    do {                                                                                                                                   \
      static const bool polyinvokeTrace = std::getenv(::polyregion::env::PolyinvokeTrace) != nullptr;                                      \
      if (polyinvokeTrace) std::fprintf(stderr, "[TRACE] %s:%d %s\n", __FILE__, __LINE__, __PRETTY_FUNCTION__);                            \
    } while (false)
#endif

#ifdef POLYINVOKE_FATAL
  #error POLYINVOKE_FATAL already defined
#else
  #define POLYINVOKE_FATAL(prefix, fmt, ...) POLYREGION_FATAL(prefix, fmt, __VA_ARGS__)
#endif

namespace polyregion::invoke {

using runtime::ModuleFormat;
using runtime::PlatformKind;
using runtime::Type;

using TypedPointer = std::pair<Type, void *>;

using Property = std::pair<std::string, std::string>;
using Callback = std::function<void()>;
using MaybeCallback = std::optional<Callback>;

// XXX a device whose vectoriser over-reads past a buffer end (Mesa/llvmpipe's unpredicated SIMD remainder)
// advertises `overread_pad:<bytes>` in features(); allocations and arena objects pad by that many zeroed
// bytes so the over-read lands in zeros. absent => 0 (sound devices predicate their remainder lanes)
inline constexpr auto OverReadPadFeature = "overread_pad";
[[nodiscard]] inline size_t overReadPadBytes(const std::vector<std::string> &features) {
  const std::string prefix = std::string(OverReadPadFeature) + ":";
  for (const auto &f : features)
    if (f.rfind(prefix, 0) == 0) return std::stoull(f.substr(prefix.size())); // NOLINT(modernize-use-starts-ends-with)
  return 0;
}

inline constexpr auto StorageAlignFeature = "storage_align";
[[nodiscard]] inline size_t storageAlignBytes(const std::vector<std::string> &features) {
  const std::string prefix = std::string(StorageAlignFeature) + ":";
  for (const auto &f : features)
    if (f.rfind(prefix, 0) == 0) return std::stoull(f.substr(prefix.size())); // NOLINT(modernize-use-starts-ends-with)
  return 0;
}

POLYREGION_EXPORT void requireVoidReturn(const char *prefix, const std::vector<Type> &types);

// Void entries have no physical kernel parameter, so a backend indexes its own API by `physical`
struct PhysicalArg {
  size_t logical;
  size_t physical;
  Type type;
};
inline std::vector<PhysicalArg> physicalArgs(const std::vector<Type> &types) {
  std::vector<PhysicalArg> out;
  for (size_t i = 0; i + 1 < types.size(); ++i)
    if (types[i] != Type::Void) out.emplace_back(PhysicalArg{i, out.size(), types[i]});
  return out;
}

template <typename T> constexpr std::optional<T> POLYREGION_EXPORT from_underlying(std::underlying_type_t<T>);

struct POLYREGION_EXPORT ArgBuffer {
  POLYREGION_EXPORT std::vector<Type> types;
  POLYREGION_EXPORT std::vector<std::byte> data;
  POLYREGION_EXPORT ArgBuffer(std::initializer_list<TypedPointer> args = {});
  POLYREGION_EXPORT void append(Type tpe, void *ptr);
  POLYREGION_EXPORT void append(const ArgBuffer &that);
  POLYREGION_EXPORT void append(std::initializer_list<TypedPointer> args);
  POLYREGION_EXPORT void prepend(Type tpe, void *ptr);
  POLYREGION_EXPORT void prepend(const ArgBuffer &that);
  POLYREGION_EXPORT void prepend(std::initializer_list<TypedPointer> args);
};

// non-public APIs
namespace detail {

template <typename T,                            //
          typename Lift = std::function<T()>,    //
          typename Drop = std::function<void(T)> //
          >
class LazyDroppable final {
  std::optional<T> value = {};
  Lift lift;
  Drop drop;
  static_assert(std::is_invocable_r<T, Lift>());
  static_assert(std::is_invocable_r<void, Drop, T &>());

public:
  constexpr explicit LazyDroppable(Lift lift, Drop drop) : lift(std::move(lift)), drop(std::move(drop)) {}
  LazyDroppable &operator=(const T &t) {
    value = t;
    return *this;
  }
  T &operator->() {
    if (value) return *value;
    else {
      value = lift();
      return *value;
    }
  }

  T &operator*() { return operator->(); }

  void touch() { operator->(); }
  ~LazyDroppable() {
    if (value) drop(*value);
  }
};

std::string allocateAndTruncate(const std::function<void(char *, size_t)> &f, size_t length = 512);
std::vector<void *> argDataAsPointers(const std::vector<Type> &types, std::vector<std::byte> &argData);

class CountingLatch final {
  std::mutex mutex;
  std::condition_variable cv;
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::atomic_long pending{};
  std::chrono::duration<int64_t> timeout{};

  class Token final {
    CountingLatch &latch;

  public:
    explicit Token(CountingLatch &latch);
    ~Token();
  };

public:
  [[nodiscard]] explicit CountingLatch(const std::chrono::duration<int64_t> &timeout);
  ~CountingLatch();
  std::shared_ptr<Token> acquire();
  bool waitAll();
};

template <typename T> class BlockingQueue {
  std::condition_variable condition;
  std::mutex mutex;
  std::queue<T> queue;
  bool shutdown = false;

public:
  void terminate() {
    const std::unique_lock lock(mutex);
    shutdown = true;
    condition.notify_all();
  }

  void push(T item) {
    const std::unique_lock lock(mutex);
    queue.push(std::move(item));
    condition.notify_one();
  }

  std::pair<std::optional<T>, bool> pop() {
    std::unique_lock lock(mutex);
    while (true) {
      if (queue.empty()) {
        if (shutdown) return {{}, false};
      } else break;
      condition.wait(lock);
    }
    T item(std::move(queue.front()));
    queue.pop();
    return {{item}, true};
  }
};

// XXX We're storing the callbacks statically to extend lifetime because the callback behaviour on different runtimes
// is not predictable, some may transfer control back even after destruction of all related context.
class CountedCallbackHandler {
  std::atomic_uintptr_t eventCounter = 0;
  std::unordered_map<uintptr_t, Callback> callbacks;
  std::mutex lock;

public:
  ~CountedCallbackHandler();
  void *createHandle(const Callback &cb);
  void consume(void *data);
  static CountedCallbackHandler &instance();
};

template <typename K, typename V> class CountedStore {
  std::shared_mutex mutex;
  std::atomic<K> counter{1};
  std::unordered_map<K, V> allocations;

public:
  std::pair<K, V &> store(V value) {
    const std::unique_lock writeLock(mutex);
    while (true) {
      const auto id = this->counter++;
      if (const auto it = allocations.find(id); it != allocations.end()) continue;
      else {
        const auto inserted = allocations.emplace_hint(it, id, std::move(value));
        return {id, inserted->second};
      }
    }
  }

  std::optional<V> find(K key) {
    const std::shared_lock readLock(mutex);
    if (const auto it = allocations.find(key); it != allocations.end()) return std::optional{it->second};
    return {};
  }

  bool erase(K key) {
    const std::unique_lock writeLock(mutex);
    return allocations.erase(key) == 1;
  }

  bool empty() {
    const std::shared_lock readLock(mutex);
    return allocations.empty();
  }
};

template <typename T> class MemoryObjects {
  static constexpr uintptr_t Granularity = 4096;

  struct Region {
    size_t size;
    size_t reserved;
    T value;
  };

  mutable std::shared_mutex mutex;
  uintptr_t next = Granularity;
  std::map<uintptr_t, Region> regions;

  auto owner(uintptr_t ptr) const {
    const auto nextRegion = regions.upper_bound(ptr);
    if (nextRegion == regions.begin()) return regions.end();
    const auto candidate = std::prev(nextRegion);
    return ptr - candidate->first <= candidate->second.size ? candidate : regions.end();
  }

  bool overlaps(uintptr_t base, size_t size) const {
    if (base == 0 || size > (std::numeric_limits<uintptr_t>::max)() - base) return true;
    const auto nextRegion = regions.lower_bound(base);
    if (nextRegion != regions.end() && (nextRegion->first == base || nextRegion->first - base < size)) return true;
    if (nextRegion == regions.begin()) return false;
    const auto previous = std::prev(nextRegion);
    return base - previous->first < previous->second.reserved;
  }

public:
  struct Resolved {
    T value;
    size_t offset;
    size_t remaining;
  };

  static std::optional<Resolved> subrange(const Resolved &resolved, size_t offset, size_t size) {
    if (offset > resolved.remaining || size > resolved.remaining - offset) return {};
    return Resolved{resolved.value, resolved.offset + offset, resolved.remaining - offset};
  }

  uintptr_t malloc(size_t size, T value) { return reserve(size, size, std::move(value)); }

  uintptr_t reserve(size_t reserved, size_t committed, T value) {
    if (committed > reserved) throw std::invalid_argument("committed size exceeds the reserved size");
    const std::unique_lock lock(mutex);
    const auto span = (((reserved + Granularity - 1) / Granularity) * Granularity) + Granularity;
    if (reserved > (std::numeric_limits<uintptr_t>::max)() - next - Granularity) throw std::bad_alloc();
    const auto base = next;
    next += span;
    regions.emplace(base, Region{committed, reserved, std::move(value)});
    return base;
  }

  void commit(uintptr_t base, size_t committed, T value) {
    const std::unique_lock lock(mutex);
    const auto it = regions.find(base);
    if (it == regions.end()) throw std::out_of_range("commit of an unknown allocation");
    if (committed > it->second.reserved)
      throw std::length_error("commit of " + std::to_string(committed) + " bytes exceeds the reserved size of "
                              + std::to_string(it->second.reserved) + " bytes");
    if (committed < it->second.size) throw std::invalid_argument("commit cannot shrink an allocation");
    it->second.size = committed;
    it->second.value = std::move(value);
  }

  std::optional<size_t> reservedSize(uintptr_t base) const {
    const std::shared_lock lock(mutex);
    const auto it = regions.find(base);
    return it == regions.end() ? std::nullopt : std::optional{it->second.reserved};
  }

  bool insert(uintptr_t base, size_t size, T value) {
    std::unique_lock lock(mutex);
    if (overlaps(base, size)) return false;
    regions.emplace(base, Region{size, size, std::move(value)});
    return true;
  }

  std::optional<Resolved> query(uintptr_t ptr) const {
    const std::shared_lock lock(mutex);
    const auto it = owner(ptr);
    if (it == regions.end()) return {};
    const auto offset = static_cast<size_t>(ptr - it->first);
    return Resolved{it->second.value, offset, it->second.size - offset};
  }

  std::optional<Resolved> queryRange(uintptr_t ptr, size_t offset, size_t size) const {
    const auto resolved = query(ptr);
    return resolved ? subrange(*resolved, offset, size) : std::nullopt;
  }

  bool erase(uintptr_t base) {
    const std::unique_lock lock(mutex);
    return regions.erase(base) == 1;
  }

  std::vector<T> values() const {
    std::shared_lock lock(mutex);
    std::vector<T> result;
    result.reserve(regions.size());
    for (const auto &[_, region] : regions)
      result.push_back(region.value);
    return result;
  }
};

template <typename M, typename F> class ModuleStore {

  struct LoadedModule {
    M first;
    std::unordered_map<std::string, F> second;
  };
  std::unordered_map<std::string, LoadedModule> modules = {};
  mutable std::shared_mutex mutex;

  const char *errorPrefix;
  std::function<M(const std::string &)> load;
  std::function<F(M, const std::string &, const std::vector<Type> &)> resolve;
  std::function<void(M)> dropModule;
  std::function<void(F)> dropFunction;

public:
  ModuleStore(const decltype(errorPrefix) errorPrefix, //
              decltype(load) load,                     //
              decltype(resolve) resolve,               //
              decltype(dropModule) dropModule = {},    //
              decltype(dropFunction) dropFunction = {})
      : errorPrefix(errorPrefix), load(std::move(load)), resolve(std::move(resolve)), dropModule(std::move(dropModule)),
        dropFunction(std::move(dropFunction)) {

    static_assert(std::is_move_constructible_v<F> == std::is_move_constructible_v<M>,
                  "move constructible mismatch between Module (M) and Func (F)");
  }

  ~ModuleStore() {
    for (auto &[moduleName, loaded] : modules) {
      auto &[m, fns] = loaded;
      if (dropFunction) {
        for (auto &[fnName, fn] : fns)
          dropFunction(std::move(fn));
      }
      if (dropModule) dropModule(std::move(m));
    }
  }

  void loadModule(const std::string &name, const std::string &image) {
    const std::unique_lock lock(mutex);
    if (const auto it = modules.find(name); it != modules.end()) {
      POLYINVOKE_FATAL(errorPrefix, "Module named `%s` was already loaded", name.c_str());
    } else {
      modules.emplace_hint(it, name, LoadedModule{load(image), {}});
    }
  }

  bool moduleLoaded(const std::string &name) {
    const std::shared_lock lock(mutex);
    return modules.find(name) != modules.end();
  }

  const M *find(const std::string &name) const {
    const std::shared_lock lock(mutex);
    const auto it = modules.find(name);
    return it == modules.end() ? nullptr : &it->second.first;
  }

  F &resolveFunction(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types) {
    {
      const std::shared_lock lock(mutex);
      const auto moduleIt = modules.find(moduleName);
      if (moduleIt == modules.end()) POLYINVOKE_FATAL(errorPrefix, "No module named `%s` was loaded", moduleName.c_str());
      if (const auto it = moduleIt->second.second.find(symbol); it != moduleIt->second.second.end()) return it->second;
    }
    const std::unique_lock lock(mutex);
    const auto moduleIt = modules.find(moduleName);
    if (moduleIt == modules.end()) POLYINVOKE_FATAL(errorPrefix, "No module named `%s` was loaded", moduleName.c_str());
    auto &[m, fnTable] = moduleIt->second;
    if (const auto it = fnTable.find(symbol); it != fnTable.end()) return it->second;
    else {
      const auto inserted = fnTable.emplace_hint(it, symbol, resolve(m, symbol, types));
      return inserted->second;
    }
  }
};

} // namespace detail

POLYREGION_EXPORT void init();
POLYREGION_EXPORT Callback countedCallback(const MaybeCallback &cb, detail::CountingLatch &latch);

struct POLYREGION_EXPORT Dim3 {
  POLYREGION_EXPORT size_t x, y, z;
  [[nodiscard]] std::array<size_t, 3> sizes() const { return {x, y, z}; }
  constexpr Dim3(const size_t x, const size_t y, const size_t z) : x(x), y(y), z(z) {
    if (x < 1) POLYINVOKE_FATAL("Runtime", "Dim3.x must be > 0, got %zu", x);
    if (y < 1) POLYINVOKE_FATAL("Runtime", "Dim3.y must be > 0, got %zu", y);
    if (z < 1) POLYINVOKE_FATAL("Runtime", "Dim3.z must be > 0, got %zu", z);
  }
  constexpr Dim3() : Dim3(1, 1, 1) {}
};

struct POLYREGION_EXPORT Policy {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  POLYREGION_EXPORT Dim3 global{};
  // NOLINTNEXTLINE(readability-redundant-member-init)
  POLYREGION_EXPORT std::optional<std::pair<Dim3, size_t>> local{};
};

template <> constexpr std::optional<Access> POLYREGION_EXPORT from_underlying<Access>(std::underlying_type_t<Access> v) {
  switch (auto x = static_cast<Access>(v)) {
    case Access::RW:
    case Access::RO:
    case Access::WO: return x;
    default: return {};
  }
}

// Backend enum lives in common/polyregion/types.h alongside Target / TargetSpec.

struct POLYREGION_EXPORT DeviceQueue {

  std::atomic<uint64_t> h2dCopies{}, h2dBytes{};

  virtual POLYREGION_EXPORT ~DeviceQueue() = default;

  virtual POLYREGION_EXPORT void enqueueDeviceToDeviceAsync(uintptr_t src, size_t srcOffset, uintptr_t dst, size_t dstOffset, size_t size,
                                                            const MaybeCallback &cb) = 0;

  void enqueueHostToDevice(const void *src, uintptr_t dst, size_t dstOffset, size_t bytes, const MaybeCallback &cb) {
    h2dCopies.fetch_add(1, std::memory_order_relaxed);
    h2dBytes.fetch_add(bytes, std::memory_order_relaxed);
    enqueueHostToDeviceAsync(src, dst, dstOffset, bytes, cb);
  }

  virtual POLYREGION_EXPORT void enqueueHostToDeviceAsync(const void *src, uintptr_t dst, size_t dstOffset, size_t bytes,
                                                          const MaybeCallback &cb) = 0;

  template <typename T>
  POLYREGION_EXPORT void enqueueHostToDeviceAsyncTyped(const T *src, uintptr_t dst, size_t count, const MaybeCallback &cb = {}) {
    static_assert(sizeof(T) != 0);
    enqueueHostToDevice(src, dst, 0, count * sizeof(T), cb);
  }

  virtual POLYREGION_EXPORT void enqueueDeviceToHostAsync(uintptr_t src, size_t srcOffset, void *dst, size_t bytes,
                                                          const MaybeCallback &cb) = 0;

  template <typename T>
  POLYREGION_EXPORT void enqueueDeviceToHostAsyncTyped(uintptr_t src, T *dst, size_t count, const MaybeCallback &cb = {}) {
    static_assert(sizeof(T) != 0);
    enqueueDeviceToHostAsync(src, 0, dst, count * sizeof(T), cb);
  }

  virtual POLYREGION_EXPORT void enqueueInvokeAsync(const std::string &moduleName, const std::string &symbol,
                                                    const std::vector<Type> &types, std::vector<std::byte> argData, const Policy &policy,
                                                    const MaybeCallback &cb) = 0;

  POLYREGION_EXPORT void enqueueInvokeAsync(const std::string &moduleName, const std::string &symbol, const ArgBuffer &buffer,
                                            const Policy &policy, const MaybeCallback &cb) {
    enqueueInvokeAsync(moduleName, symbol, buffer.types, buffer.data, policy, cb);
  }

  virtual POLYREGION_EXPORT bool invokeEntryBlocking(const std::string &, const std::string &, const std::vector<Type> &,
                                                     std::vector<std::byte>) {
    return false;
  }

  virtual POLYREGION_EXPORT void enqueueWaitBlocking() = 0;

  [[nodiscard]] virtual POLYREGION_EXPORT bool quiescent() { return false; }

  POLYREGION_EXPORT void settle() {
    if (!quiescent()) enqueueWaitBlocking();
  }
};

enum class PagingMode { None, Managed, System };

POLYREGION_EXPORT std::string pagingFeature(PagingMode mode);

struct HeapLimits {
  size_t maxBytes;
  size_t alignment;
};

struct POLYREGION_EXPORT Device {
  virtual POLYREGION_EXPORT ~Device() = default;
  [[nodiscard]] virtual POLYREGION_EXPORT int64_t id() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT std::string name() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT PhysicalDevice physicalDevice() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT ModuleFormat moduleFormat() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT bool sharedAddressSpace() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT PagingMode pagingMode() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT bool singleEntryPerModule() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT std::vector<Property> properties() = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT std::vector<std::string> features() = 0;
  virtual POLYREGION_EXPORT void loadModule(const std::string &name, const std::string &image) = 0;
  [[nodiscard]] virtual POLYREGION_EXPORT bool moduleLoaded(const std::string &name) = 0;
  // first argument slot of a logical-SPIR-V kernel's arena views, which stand where its capture was passed
  [[nodiscard]] virtual POLYREGION_EXPORT std::optional<size_t> arenaViewStart(const std::string &) { return std::nullopt; }

  [[nodiscard]] virtual POLYREGION_EXPORT uintptr_t mallocDevice(size_t size, Access access) = 0;
  virtual POLYREGION_EXPORT void freeDevice(uintptr_t ptr) = 0;

  [[nodiscard]] virtual POLYREGION_EXPORT std::optional<HeapLimits> heapLimits() { return std::nullopt; }
  [[nodiscard]] virtual POLYREGION_EXPORT std::optional<size_t> maxStorageBufferRange() { return std::nullopt; }
  [[nodiscard]] virtual POLYREGION_EXPORT uintptr_t reserveDevice(size_t maxBytes, size_t committedBytes) {
    throw std::logic_error("device does not support growable allocations");
  }
  virtual POLYREGION_EXPORT void growDevice(uintptr_t handle, size_t committedBytes) {
    throw std::logic_error("device does not support growable allocations");
  }

  [[nodiscard]] virtual POLYREGION_EXPORT std::optional<void *> mallocShared(size_t size, Access access) = 0;
  virtual POLYREGION_EXPORT void freeShared(void *ptr) = 0;

  template <typename T> [[nodiscard]] POLYREGION_EXPORT uintptr_t mallocDeviceTyped(size_t count, Access access) {
    static_assert(sizeof(T) != 0);
    return mallocDevice(count * sizeof(T), access);
  }
  template <typename... T> POLYREGION_EXPORT void freeAllDevice(T... ptrs) {
    ([&] { freeDevice(ptrs); }(), ...);
  }

  template <typename T> [[nodiscard]] POLYREGION_EXPORT std::optional<T *> mallocSharedTyped(size_t count, Access access) {
    static_assert(sizeof(T) != 0);
    auto ptr = mallocShared(count * sizeof(T), access);
    if (ptr) return std::optional{static_cast<T *>(*ptr)};
    else return {};
  }
  template <typename... T> POLYREGION_EXPORT void freeAllShared(T... ptrs) {
    ([&] { freeShared(ptrs); }(), ...);
  }

  [[nodiscard]] virtual POLYREGION_EXPORT std::unique_ptr<DeviceQueue> createQueue(const std::chrono::duration<int64_t> &timeout) = 0;

  [[nodiscard]] virtual POLYREGION_EXPORT size_t maxThreadsPerBlock() { return 1024; }
  [[nodiscard]] virtual POLYREGION_EXPORT size_t subgroupSize() { return 1; }
  [[nodiscard]] virtual POLYREGION_EXPORT size_t localMemoryBytes() { return 0; }
  [[nodiscard]] virtual POLYREGION_EXPORT size_t globalMemoryBytes() { return 0; }
  [[nodiscard]] virtual POLYREGION_EXPORT size_t computeUnits() { return 0; }
  [[nodiscard]] virtual POLYREGION_EXPORT uint32_t cudaArchitectureMajor() { return 0; }
  [[nodiscard]] virtual POLYREGION_EXPORT uint32_t cudaArchitectureMinor() { return 0; }
};

class POLYREGION_EXPORT Platform {
public:
  virtual POLYREGION_EXPORT ~Platform() = default;
  [[nodiscard]] POLYREGION_EXPORT virtual std::string name() = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual std::vector<Property> properties() = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual PlatformKind kind() = 0;
  [[nodiscard]] POLYREGION_EXPORT virtual std::vector<std::unique_ptr<Device>> enumerate() = 0;
  [[nodiscard]] POLYREGION_EXPORT static std::variant<std::string, std::unique_ptr<Platform>> of(const Backend &b);
  [[nodiscard]] POLYREGION_EXPORT static std::unique_ptr<Platform> maybe(const Backend &b);
};
} // namespace polyregion::invoke
