#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#if !defined(_WIN32) && !defined(__APPLE__)
  #include <link.h>
#elif defined(_WIN32)
  #include <windows.h>
#elif defined(__APPLE__)
  #include <cstring>

  #include <mach-o/dyld.h>
  #include <mach-o/loader.h>
#endif

#include "aspartame/all.hpp"
#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyinvoke/device_lock.h"
#include "polyregion/concurrency_utils.hpp"
#include "polyregion/dl.h"
#include "polyregion/env_keys.h"
#include "polyregion/polyc_jit_symbols.h"
#include "polyregion/types.h"
#include "polyrt/assert_buffer.hpp"
#include "polyrt/device_heap.hpp"
#include "polyrt/rt.h"
#include "polyrt/sma_runtime.hpp"

#include "jit_policy.hpp"
#include "skip_reasons.hpp"

// XXX __RT_IMPL defines polyreflect-rt singletons in this TU so SMA's localReflect can resolve
// captured pointers. On Windows the HashMap allocator routes through HeapAlloc (rt_alloc.hpp)
// to avoid recursing back into polyrt_usm_* via InterposePass.
// __RT_NO_GLOBAL_NEW: the global operator new override belongs in user executables, not this DSO.
#define __RT_NO_GLOBAL_NEW
#include "reflect-rt/rt.hpp"
#include "reflect-rt/rt_alloc.hpp"

using namespace polyregion::invoke;
using namespace aspartame;

extern "C" void __polyregion_builtin_assert(uint32_t code, const char *message); // NOLINT(*-reserved-identifier)

using polyregion::polyrt::DebugLevel;

static std::atomic<polyregion::polyrt::sma::CaptureMarshalFactory> registeredMarshalFactory{nullptr};

void polyregion::polyrt::sma::registerCaptureMarshalFactory(CaptureMarshalFactory factory) { registeredMarshalFactory.store(factory); }
polyregion::polyrt::sma::CaptureMarshalFactory polyregion::polyrt::sma::captureMarshalFactory() { return registeredMarshalFactory.load(); }

polyregion::polyrt::sma::CaptureMarshal *polyregion::polyrt::sma::captureMarshal(ExecutionContext &context) {
  if (auto *live = context.marshalLive.load(std::memory_order_acquire)) return live;
  const auto factory = captureMarshalFactory();
  if (!factory) return nullptr;
  const std::scoped_lock lock(context.marshalMutex);
  if (!context.marshal) {
    context.marshal = factory(context);
    context.marshalLive.store(context.marshal.get(), std::memory_order_release);
  }
  return context.marshal.get();
}

std::unique_ptr<Platform> polyregion::polyrt::currentPlatform{};
std::unique_ptr<Device> polyregion::polyrt::currentDevice{};
std::unique_ptr<DeviceQueue> polyregion::polyrt::currentQueue{};

namespace {
struct RoSegment {
  uintptr_t base;
  size_t size;
};
#if !defined(_WIN32) && !defined(__APPLE__)
// NOLINTNEXTLINE(misc-const-correctness)
POLYREGION_RT_PROTECT int collectRoSegment(struct dl_phdr_info *info, size_t, void *data) {
  if (info->dlpi_name && info->dlpi_name[0] != '\0') return 0;
  auto &out = *static_cast<std::vector<RoSegment> *>(data);
  for (int i = 0; i < info->dlpi_phnum; ++i) {
    const auto &ph = info->dlpi_phdr[i];
    if (ph.p_type != PT_LOAD) continue;
    if ((ph.p_flags & PF_W) != 0) continue;
    if ((ph.p_flags & PF_X) != 0) continue;
    if (ph.p_memsz == 0) continue;
    out.push_back({.base = info->dlpi_addr + ph.p_vaddr, .size = ph.p_memsz});
  }
  return 0;
}
#elif defined(__APPLE__)
// const data lives in __TEXT (r-x) and __DATA_CONST (name-matched since its initprot keeps W for dyld fixups)
POLYREGION_RT_PROTECT void collectRoSegmentsMachO(std::vector<RoSegment> &out) {
  const auto *hdr = reinterpret_cast<const mach_header_64 *>(_dyld_get_image_header(0));
  if (!hdr || hdr->magic != MH_MAGIC_64) return;
  const auto slide = _dyld_get_image_vmaddr_slide(0);
  const char *cursor = reinterpret_cast<const char *>(hdr) + sizeof(mach_header_64);
  for (uint32_t i = 0; i < hdr->ncmds; ++i) {
    const auto *lc = reinterpret_cast<const load_command *>(cursor);
    if (lc->cmd == LC_SEGMENT_64) {
      const auto *seg = reinterpret_cast<const segment_command_64 *>(cursor);
      const bool readOnly = (seg->initprot & VM_PROT_READ) && !(seg->initprot & VM_PROT_WRITE);
      const bool dataConst = std::strncmp(seg->segname, "__DATA_CONST", sizeof(seg->segname)) == 0;
      const bool linkEdit = std::strncmp(seg->segname, SEG_LINKEDIT, sizeof(seg->segname)) == 0;
      if ((readOnly || dataConst) && !linkEdit && seg->vmsize != 0)
        out.push_back({static_cast<uintptr_t>(seg->vmaddr) + static_cast<uintptr_t>(slide), static_cast<size_t>(seg->vmsize)});
    }
    cursor += lc->cmdsize;
  }
}
#else
POLYREGION_RT_PROTECT void collectRoSegmentsPE(std::vector<RoSegment> &out) {
  auto *base = reinterpret_cast<unsigned char *>(::GetModuleHandleW(nullptr));
  if (!base) return;
  const auto *dos = reinterpret_cast<const IMAGE_DOS_HEADER *>(base);
  if (dos->e_magic != IMAGE_DOS_SIGNATURE) return;
  const auto *nt = reinterpret_cast<const IMAGE_NT_HEADERS *>(base + dos->e_lfanew);
  if (nt->Signature != IMAGE_NT_SIGNATURE) return;
  const auto *section = IMAGE_FIRST_SECTION(nt);
  for (WORD i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++section) {
    const DWORD chars = section->Characteristics;
    if ((chars & IMAGE_SCN_MEM_READ) == 0) continue;
    if ((chars & IMAGE_SCN_MEM_WRITE) != 0) continue;
    if ((chars & IMAGE_SCN_MEM_EXECUTE) != 0) continue;
    if (section->Misc.VirtualSize == 0) continue;
    out.push_back({reinterpret_cast<uintptr_t>(base + section->VirtualAddress), section->Misc.VirtualSize});
  }
}
#endif
POLYREGION_RT_PROTECT std::vector<RoSegment> roSegments;
POLYREGION_RT_PROTECT std::once_flag roSegmentsOnce;
} // namespace

void polyregion::polyrt::ensureRoSegmentsRecorded() {
  std::call_once(roSegmentsOnce, [] {
#if !defined(_WIN32) && !defined(__APPLE__)
    dl_iterate_phdr(collectRoSegment, &roSegments);
#elif defined(__APPLE__)
    collectRoSegmentsMachO(roSegments);
#else
    collectRoSegmentsPE(roSegments);
#endif
    for (const auto &s : roSegments)
      polyregion::rt_reflect::_rt_record(reinterpret_cast<void *>(s.base), s.size, polyregion::rt_reflect::Type::StaticRodata);
  });
}

static std::optional<size_t> parseIntNoExcept(const char *str) {
  errno = 0;
  char *end = nullptr;
  const size_t value = std::strtol(str, &end, 10);
  // strtol returns 0 on "no conversion" without setting errno; reject empty / trailing garbage.
  if (errno != 0 || end == str || *end != '\0') return std::nullopt;
  return value;
}

// Preserved for diagnostics; the DeviceLock keys on the device's PhysicalDevice, not the backend.
static std::optional<Backend> selectedBackend;

static void setupBackend(const Backend backend) {
  auto errorOrPlatform = Platform::of(backend);
  if (const auto err = errorOrPlatform ^ get_maybe<std::string>())
    log(DebugLevel::None, "Backend %s failed to initialise: %s", magic_enum::enum_name(backend).data(), err->c_str());
  else {
    polyregion::polyrt::currentPlatform = std::move(std::get<std::unique_ptr<Platform>>(errorOrPlatform));
    selectedBackend = backend;
  }
}

namespace {

bool hasFeature(Device &d, const std::string_view token) {
  const auto equalsIgnoreCase = [](const std::string_view a, const std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const char x, const char y) {
             return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
           });
  };
  return d.features() ^ exists([&](const auto &f) { return equalsIgnoreCase(f, token); });
}

bool lacksRequiredPaging(Device &d, const PlatformKind kind) {
  return polyregion::polyrt::sma::mirrorModeFor(d.moduleFormat(), kind) == polyregion::polyrt::sma::MirrorMode::Off
         && !hasFeature(d, polyregion::runtime::SystemPagingFeature);
}

} // namespace

static void selectDevice(Platform &p, const std::vector<std::string_view> &requiredFeatures, const std::string &glob, bool strict) {
  auto devices = p.enumerate();
  auto eligible = devices                                    //
                  | map([](auto &d) { return std::ref(d); }) //
                  | filter([&](const auto &rw) {             //
                      return requiredFeatures ^ forall([&](const auto &r) { return hasFeature(*rw.get(), r); });
                    }) //
                  | to_vector();

  const std::string pattern = glob.empty() ? "*" : glob;
  auto matched = eligible | filter([&](const auto &rw) { return rw.get()->name() ^ glob_matches_ignore_case(pattern); }) | to_vector();
  const auto names = [](const auto &xs) { return xs | map([](const auto &rw) { return rw.get()->name(); }) | mk_string(", "); };

  if (matched.empty()) {
    if (strict)
      polyregion::polyrt::skipExit(
          fmt::format("Selector '{}' matched none of the {} eligible device(s): [{}] (strict)", pattern, eligible.size(), names(eligible))
              .c_str());
    if (!eligible.empty()) {
      log(DebugLevel::None, "Selector '%s' matched none of the %zu eligible device(s): [%s]%s", pattern.c_str(), eligible.size(),
          names(eligible).c_str(), "; refusing to run on a different device");
      std::fflush(stderr);
      std::abort();
    }
    log(DebugLevel::Debug, "Selector '%s' matched no eligible device", pattern.c_str());
    return;
  }
  if (matched.size() > 1) {
    if (strict)
      polyregion::polyrt::skipExit(
          fmt::format("Selector '{}' is ambiguous: matched {} device(s): [{}] (strict)", pattern, matched.size(), names(matched)).c_str());
    log(DebugLevel::Info, "Selector '%s' matched %zu device(s): [%s]; using the first", pattern.c_str(), matched.size(),
        names(matched).c_str());
  }
  polyregion::polyrt::currentDevice = std::move(matched.front().get());
}

static std::optional<polyregion::compiletime::TargetSpec::ParsedRef> selectPlatform() {
  std::optional<std::string> envValue;
  if (auto *const env = std::getenv(polyregion::env::PolyrtPlatform)) envValue = env;
  if (!envValue) {
    log(DebugLevel::Debug, "Backend selector %s is not set: using default host platform", polyregion::env::PolyrtPlatform);
    setupBackend(Backend::RelocatableObject);
    return std::nullopt;
  }
  auto parsed = polyregion::compiletime::TargetSpec::parse(*envValue);
  if (!parsed) {
    log(DebugLevel::None, "Backend %s is not a supported value for %s", envValue->c_str(), polyregion::env::PolyrtPlatform);
    return std::nullopt;
  }
  setupBackend(parsed->spec.runtime);
  return parsed;
}

static bool testLockEnabled() {
  const char *const env = std::getenv(polyregion::env::PolyinvokeTestLock);
  return env && env[0] == '1';
}

static std::shared_ptr<DeviceLock> sharedDeviceLock(const PhysicalDevice &physical) {
  static std::mutex mutex;
  static std::map<std::string, std::weak_ptr<DeviceLock>> locks;
  const std::scoped_lock guard(mutex);
  auto &slot = locks[physical.str()];
  if (auto held = slot.lock()) return held;
  auto fresh = std::make_shared<DeviceLock>(physical);
  slot = fresh;
  return fresh;
}

static std::chrono::seconds queueTimeout() {
  auto timeout = std::chrono::seconds(10);
  if (const char *const env = std::getenv(polyregion::env::PolyrtQueueTimeoutSec); env && env[0]) {
    if (const auto secs = std::strtol(env, nullptr, 10); secs > 0) timeout = std::chrono::seconds(secs);
  }
  return timeout;
}

static thread_local bool initialising = false;

void polyregion::polyrt::initialise() {
  static std::once_flag flag;
  std::call_once(flag, [] {
    const struct Scope {
      Scope() { initialising = true; }
      ~Scope() { initialising = false; }
    } scope;
    if (!currentPlatform) {
      log(DebugLevel::Info, "Initialising backends... (addr=%p)", reinterpret_cast<void *>(&initialise));
      auto parsed = selectPlatform();
      bool strict = false;
      if (const char *const env = std::getenv(polyregion::env::PolyrtStrictSelect); env && env[0] && env[0] != '0') strict = true;
      if (parsed && strict && !currentPlatform)
        skipExit(fmt::format("Backend {} selected by {} failed to initialise (strict)", magic_enum::enum_name(parsed->spec.runtime),
                             polyregion::env::PolyrtPlatform)
                     .c_str());
      if (currentPlatform) {
        const auto requiredFeatures = parsed ? parsed->spec.requiredDeviceFeatures : std::vector<std::string_view>{};
        std::string glob = parsed ? parsed->deviceGlob : std::string{};
        if (const char *const env = std::getenv(polyregion::env::PolyrtDevice)) glob = env;
        selectDevice(*currentPlatform, requiredFeatures, glob, strict);
      }
      // Test-only: cross-process lock so ctest -j workers do not race on the same device.
      // Held for process lifetime; the file lock auto-releases on exit.
      if (currentDevice && selectedBackend) {
        if (testLockEnabled()) {
          static std::shared_ptr<DeviceLock> currentDeviceLock;
          const auto physical = currentDevice->physicalDevice();
          // No-op for host/CPU devices; GPU backends sharing one physical device serialise.
          log(DebugLevel::Info, "<%s> Acquiring DeviceLock for (%s, %s)", __func__, magic_enum::enum_name(*selectedBackend).data(),
              physical.str().c_str());
          currentDeviceLock = sharedDeviceLock(physical);
        }
      }
      if (currentDevice) currentQueue = currentDevice->createQueue(queueTimeout());
      // XXX HIP/CUDA/HSA runtimes don't survive explicit teardown during __cxa_finalize. their globals are being destroyed concurrently and
      // the destroy-stream call SIGSEGVs. Just leak it as program is terminating anyway.
      std::atexit([] {
        (void)currentQueue.release();
        (void)currentDevice.release();
        (void)currentPlatform.release();
      });
      if (currentPlatform) {
        log(DebugLevel::Info, "- Platform: %s [%s] Device: %s [%s]",
            currentPlatform->name().c_str(),                          //
            magic_enum::enum_name(currentPlatform->kind()).data(),    //
            currentDevice ? currentDevice->name().c_str() : "(none)", //
            currentDevice ? magic_enum::enum_name(currentDevice->moduleFormat()).data() : "(no device)");
        if (currentDevice)
          for (const auto &chunk : currentDevice->features() ^ grouped(10))
            log(DebugLevel::Info, "  - %s", (chunk ^ mk_string(", ")).c_str());
      }
    }
  });
}

polyregion::polyrt::ExecutionContext *polyregion::polyrt::currentContext() {
  initialise();
  static ExecutionContext context{currentPlatform.get(), currentDevice.get(), currentQueue.get()};
  return context.platform && context.device && context.queue ? &context : nullptr;
}

POLYREGION_EXPORT extern "C" void *polyrt_context_current() { return polyregion::polyrt::currentContext(); }

// NOLINTNEXTLINE(misc-const-correctness)
POLYREGION_EXPORT extern "C" bool polyrt_context_available(void *context, const char *site) noexcept {
  if (!context) log(DebugLevel::Debug, "<%s> No execution context, running the interface fallback", site);
  return context != nullptr;
}

#if defined(__clang__)
  // XXX the thread safety analysis cannot model the thread-local depth counter behind the shared mutex
  #define POLYRT_NO_THREAD_SAFETY_ANALYSIS __attribute__((no_thread_safety_analysis))
#else
  #define POLYRT_NO_THREAD_SAFETY_ANALYSIS
#endif

namespace {
class RegistryMutex {
  std::shared_mutex mutex;
  static inline thread_local int depth = 0;

public:
  void lock() POLYRT_NO_THREAD_SAFETY_ANALYSIS {
    mutex.lock();
    ++depth;
  }
  void unlock() POLYRT_NO_THREAD_SAFETY_ANALYSIS {
    --depth;
    mutex.unlock();
  }
  void lock_shared() POLYRT_NO_THREAD_SAFETY_ANALYSIS {
    mutex.lock_shared();
    ++depth;
  }
  void unlock_shared() POLYRT_NO_THREAD_SAFETY_ANALYSIS {
    --depth;
    mutex.unlock_shared();
  }
  static bool heldByThisThread() { return depth > 0; }
};

// XXX leaked: static destructors call _rt_release through the interposed operator delete after these would be destroyed.
RegistryMutex &contextRegistryMutex() {
  static RegistryMutex *const mutex = new RegistryMutex();
  return *mutex;
}

std::vector<polyregion::polyrt::ExecutionContext *> &contextRegistry() {
  static auto *const contexts = new std::vector<polyregion::polyrt::ExecutionContext *>();
  return *contexts;
}

constexpr uintptr_t createdHandleTag = 1;

struct CreatedContext {
  std::shared_ptr<DeviceLock> lock;
  std::unique_ptr<DeviceQueue> queue;
  std::unique_ptr<polyregion::polyrt::ExecutionContext> context;
  bool destroying = false;
};

std::map<uintptr_t, CreatedContext> &createdContexts() {
  static auto *contexts = new std::map<uintptr_t, CreatedContext>();
  return *contexts;
}

polyregion::polyrt::ExecutionContext *resolveContext(void *handle) {
  const auto raw = reinterpret_cast<uintptr_t>(handle);
  const std::shared_lock lock(contextRegistryMutex());
  if ((raw & createdHandleTag) != 0) {
    const auto found = createdContexts().find(raw);
    return found == createdContexts().end() ? nullptr : found->second.context.get();
  }
  for (auto *context : contextRegistry())
    if (context == handle) return context;
  return nullptr;
}

polyregion::polyrt::ExecutionContext &requireContext(void *context, const char *site) {
  if (!context) polyregion::polyrt::skipExit(fmt::format("no device: {} has no execution context", site).c_str());
  if (auto *value = resolveContext(context)) return *value;
  throw std::invalid_argument(fmt::format("{}: unknown or released context handle", site));
}

void forgetTemporaryAllocation(polyregion::polyrt::ExecutionContext &execution, const uintptr_t pointer) {
  for (auto &scope : execution.temporaryAllocationScopes)
    std::erase(scope, pointer);
}

polyregion::polyrt::DeviceHeap *heapOf(polyregion::polyrt::ExecutionContext &execution) {
  if (!execution.heapResolved) {
    execution.heapResolved = true;
    if (execution.device->moduleFormat() == polyregion::polyrt::ModuleFormat::SPIRV_GLCompute)
      if (const auto limits = execution.device->heapLimits())
        execution.heap = std::make_unique<polyregion::polyrt::DeviceHeap>(
            *execution.device, *execution.queue, [&execution] { execution.settle(); },
            polyregion::invoke::overReadPadBytes(execution.device->features()), *limits, execution.heapCounters, execution.arenaMutex);
    execution.heapActive.store(execution.heap != nullptr, std::memory_order_release);
  }
  return execution.heap.get();
}

void releaseRemote(polyregion::polyrt::ExecutionContext &execution, const uintptr_t pointer) {
  if (execution.heap && execution.heap->owns(pointer)) execution.heap->release(pointer);
  else execution.device->freeDevice(pointer);
}

void retryPendingCleanups(polyregion::polyrt::ExecutionContext &execution) {
  std::exception_ptr failure;
  for (auto allocation = execution.remoteAllocations.begin(); allocation != execution.remoteAllocations.end();) {
    if (!allocation->second.cleanupPending) {
      ++allocation;
      continue;
    }
    const auto pointer = allocation->first;
    try {
      releaseRemote(execution, pointer);
      forgetTemporaryAllocation(execution, pointer);
      allocation = execution.remoteAllocations.erase(allocation);
    } catch (...) {
      if (!failure) failure = std::current_exception();
      ++allocation;
    }
  }
  if (failure) std::rethrow_exception(failure);
}

thread_local char runtimeErrorMessage[512]{};
thread_local std::vector<polyregion::polyrt::ExecutionContext *> activeTransactions;
thread_local bool captureRefused = false;
thread_local bool lastReleaseRefused = false;
thread_local char refusalMessage[256]{};

constexpr auto unmirroredPointersMessage =
    "host pointers cannot reach this device: no capture marshal can mirror them and the device cannot page host memory";

bool refuseInTransaction(const char *site, const char *message) noexcept {
  if (activeTransactions.empty()) return false;
  captureRefused = true;
  std::snprintf(refusalMessage, sizeof(refusalMessage), "%s", message);
  std::snprintf(runtimeErrorMessage, sizeof(runtimeErrorMessage), "%s: %s", site, message);
  return true;
}

bool refusalPending() {
  if (!std::exchange(captureRefused, false)) return false;
  captureRefused = true;
  return true;
}

template <class Fn> bool runtimeStatus(const char *operation, Fn &&fn) noexcept {
  runtimeErrorMessage[0] = '\0';
  try {
    fn();
    return true;
  } catch (const std::exception &error) {
    std::snprintf(runtimeErrorMessage, sizeof(runtimeErrorMessage), "%s: %s", operation, error.what());
  } catch (...) {
    std::snprintf(runtimeErrorMessage, sizeof(runtimeErrorMessage), "%s: unknown failure", operation);
  }
  return false;
}

} // namespace

namespace {
uint64_t mirrorAllocationsLive() {
  uint64_t total = 0;
  polyregion::polyrt::sma::forEachMarshal([&](auto &marshal) { total += marshal.liveMirrors(); });
  return total;
}

PolyrtStats snapshotStats(polyregion::polyrt::ExecutionContext &execution) {
  const std::scoped_lock lock(execution.transaction);
  const auto &counters = execution.counters;
  const auto &heap = execution.heapCounters;
  return {.launches = counters.launches.load(),
          .arenaLaunches = counters.arenaLaunches.load(),
          .arenaWindowMoves = counters.arenaWindowMoves.load(),
          .d2dCopies = counters.d2dCopies.load(),
          .h2dCopies = execution.queue->h2dCopies.load(),
          .d2hCopies = counters.d2hCopies.load(),
          .waits = counters.waits.load(),
          .remoteMallocs = counters.remoteMallocs.load(),
          .heapBytesLive = heap.live.load(),
          .heapBytesCommitted = heap.committed.load(),
          .heapGrowths = heap.growths.load(),
          .remoteAllocationsLive = execution.remoteAllocations.size(),
          .h2dBytes = execution.queue->h2dBytes.load(),
          .d2hBytes = counters.d2hBytes.load(),
          .mirrorAllocationsLive = mirrorAllocationsLive()};
}
} // namespace

polyregion::polyrt::ExecutionContext::ExecutionContext(Platform *platform, Device *device, DeviceQueue *queue)
    : platform(platform), device(device), queue(queue) {
  const std::unique_lock lock(contextRegistryMutex());
  contextRegistry().emplace_back(this);
}

static polyregion::polyrt::ExecutionContext *contextOf(DeviceQueue &queue) {
  polyregion::polyrt::ExecutionContext *owner = nullptr;
  const std::shared_lock lock(contextRegistryMutex());
  for (auto *context : contextRegistry())
    if (context->queue == &queue) owner = context;
  return owner;
}

void polyregion::polyrt::settleQueue(DeviceQueue &queue) {
  if (auto *owner = contextOf(queue)) owner->settle();
  else queue.settle();
}

void polyregion::polyrt::copyToDevice(DeviceQueue &queue, const void *src, const uintptr_t dst, const size_t dstOffset,
                                      const size_t bytes) {
  if (auto *owner = contextOf(queue)) {
    owner->copyHostToDevice(src, dst, dstOffset, bytes);
    owner->settle();
  } else {
    queue.enqueueHostToDevice(src, dst, dstOffset, bytes, {});
    queue.settle();
  }
}

void polyregion::polyrt::copyToHost(DeviceQueue &queue, const uintptr_t src, const size_t srcOffset, void *dst, const size_t bytes) {
  if (auto *owner = contextOf(queue)) {
    owner->copyDeviceToHost(src, srcOffset, dst, bytes);
    owner->settle();
  } else {
    queue.enqueueDeviceToHostAsync(src, srcOffset, dst, bytes, {});
    queue.settle();
  }
}

POLYREGION_EXPORT extern "C" bool polyrt_stats(void *context, PolyrtStats *stats) noexcept {
  if (!context || !stats) return false;
  auto *execution = resolveContext(context);
  if (!execution) return false;
  *stats = snapshotStats(*execution);
  return true;
}

POLYREGION_EXPORT extern "C" bool polyrt_context_wait(void *context) noexcept {
  return runtimeStatus(__func__, [&] {
    auto &execution = requireContext(context, __func__);
    const std::scoped_lock lock(execution.transaction);
    execution.wait();
  });
}

polyregion::polyrt::ExecutionContext::~ExecutionContext() {
  {
    const std::unique_lock registry(contextRegistryMutex());
    std::erase(contextRegistry(), this);
  }
  if (const auto *target = std::getenv(polyregion::env::PolyrtStats); target && *target) {
    const auto stats = snapshotStats(*this);
    const auto line =
        fmt::format("[PolyRT] stats launches={} arena_launches={} arena_window_moves={} d2d_copies={} h2d_copies={} "
                    "d2h_copies={} waits={} remote_mallocs={} heap_live={} heap_committed={} heap_growths={}\n",
                    stats.launches, stats.arenaLaunches, stats.arenaWindowMoves, stats.d2dCopies, stats.h2dCopies, stats.d2hCopies,
                    stats.waits, stats.remoteMallocs, stats.heapBytesLive, stats.heapBytesCommitted, stats.heapGrowths);
    if (std::string_view(target) == "1") std::fputs(line.c_str(), stderr);
    else if (auto *file = std::fopen(target, "a")) {
      std::fputs(line.c_str(), file);
      std::fclose(file);
    }
  }
  const std::unique_lock lock(transaction, std::try_to_lock);
  if (!lock) {
    log(DebugLevel::Debug, "Context %p is held by another thread, skipping its cleanup", static_cast<void *>(this));
    return;
  }
  try {
    retryPendingCleanups(*this);
  } catch (...) {
  }
  for (const auto block : errorBlocks) {
    try {
      releaseRemote(*this, block);
      remoteAllocations.erase(block);
    } catch (...) {
    }
  }
  errorBlocks.clear();
  if (heap && marshal) marshal->releaseArena();
  heap.reset();
}

bool polyregion::polyrt::sma::refuseCapture(const char *site, const char *message) noexcept { return refuseInTransaction(site, message); }

polyregion::polyrt::ExecutionContext &polyregion::polyrt::sma::activeContext() {
  if (!activeTransactions.empty()) return *activeTransactions.back();
  if (!initialising)
    if (auto *current = currentContext()) return *current;
  static ExecutionContext detached{nullptr, nullptr, nullptr};
  return detached;
}

void polyregion::polyrt::sma::forEachMarshal(const std::function<void(CaptureMarshal &)> &visit) {
  if (RegistryMutex::heldByThisThread()) return;
  const std::shared_lock lock(contextRegistryMutex());
  for (auto *context : contextRegistry())
    if (auto *live = context->marshalLive.load(std::memory_order_acquire)) visit(*live);
}

namespace {
struct CatalogueEntry {
  Backend backend;
  std::unique_ptr<Platform> platform;
  std::vector<std::unique_ptr<Device>> devices;
  bool enumerated = false;
};

std::mutex &catalogueMutex() {
  static std::mutex mutex;
  return mutex;
}

std::vector<CatalogueEntry> &catalogue() {
  static auto *entries = [] {
    auto built = std::make_unique<std::vector<CatalogueEntry>>();
    for (const auto backend : magic_enum::enum_values<Backend>()) {
      auto platform = Platform::of(backend);
      if (const auto *error = std::get_if<std::string>(&platform)) {
        log(DebugLevel::Debug, "Backend %s is not in the catalogue: %s", magic_enum::enum_name(backend).data(), error->c_str());
        continue;
      }
      built->emplace_back(
          CatalogueEntry{.backend = backend, .platform = std::move(std::get<std::unique_ptr<Platform>>(platform)), .devices = {}});
    }
    return built.release();
  }();
  return *entries;
}

CatalogueEntry &platformAt(const int32_t platform) {
  auto &entries = catalogue();
  if (platform < 0 || static_cast<size_t>(platform) >= entries.size())
    throw std::invalid_argument(fmt::format("platform index {} is out of range ({} platforms)", platform, entries.size()));
  return entries[platform];
}

std::vector<std::unique_ptr<Device>> &devicesOf(CatalogueEntry &entry) {
  if (!entry.enumerated) {
    entry.devices = entry.platform->enumerate();
    entry.enumerated = true;
  }
  return entry.devices;
}

Device &deviceAt(CatalogueEntry &entry, const int32_t platform, const int32_t device) {
  auto &devices = devicesOf(entry);
  if (device < 0 || static_cast<size_t>(device) >= devices.size())
    throw std::invalid_argument(
        fmt::format("device index {} is out of range for platform {} ({} devices)", device, platform, devices.size()));
  return *devices[device];
}

template <size_t N> void copyName(char (&out)[N], const std::string &name) { std::snprintf(out, N, "%s", name.c_str()); }
} // namespace

POLYREGION_EXPORT extern "C" bool polyrt_platform_count(int32_t *count) noexcept {
  return runtimeStatus(__func__, [&] {
    if (!count) throw std::invalid_argument("null count pointer");
    const std::scoped_lock lock(catalogueMutex());
    *count = static_cast<int32_t>(catalogue().size());
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_platform_info(const int32_t platform, PolyrtPlatformInfo *info) noexcept {
  return runtimeStatus(__func__, [&] {
    if (!info) throw std::invalid_argument("null info pointer");
    const std::scoped_lock lock(catalogueMutex());
    auto &entry = platformAt(platform);
    *info = {.backend = static_cast<int32_t>(entry.backend),
             .kind = static_cast<int32_t>(entry.platform->kind()),
             .deviceCount = static_cast<int32_t>(devicesOf(entry).size()),
             .name = {}};
    copyName(info->name, entry.platform->name());
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_device_info(const int32_t platform, const int32_t device, PolyrtDeviceInfo *info) noexcept {
  return runtimeStatus(__func__, [&] {
    if (!info) throw std::invalid_argument("null info pointer");
    const std::scoped_lock lock(catalogueMutex());
    auto &entry = platformAt(platform);
    auto &target = deviceAt(entry, platform, device);
    *info = {.backend = static_cast<int32_t>(entry.backend),
             .platformKind = static_cast<int32_t>(entry.platform->kind()),
             .moduleFormat = static_cast<int32_t>(target.moduleFormat()),
             .deviceKind =
                 static_cast<int32_t>(target.physicalDevice().scheme == PhysicalDevice::Scheme::Host ? polyregion::polyrt::DeviceKind::CPU
                                                                                                     : polyregion::polyrt::DeviceKind::GPU),
             .cudaArchitectureMajor = static_cast<int32_t>(target.cudaArchitectureMajor()),
             .cudaArchitectureMinor = static_cast<int32_t>(target.cudaArchitectureMinor()),
             .systemPaging = hasFeature(target, polyregion::runtime::SystemPagingFeature),
             .globalMemoryBytes = target.globalMemoryBytes(),
             .computeUnits = target.computeUnits(),
             .maxStorageBufferRange = target.maxStorageBufferRange().value_or(0),
             .name = {}};
    copyName(info->name, target.name());
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_context_create(const int32_t platform, const int32_t device, void **context) noexcept {
  if (context) *context = nullptr;
  return runtimeStatus(__func__, [&] {
    if (!context) throw std::invalid_argument("null context pointer");
    const std::scoped_lock lock(catalogueMutex());
    auto &entry = platformAt(platform);
    auto &target = deviceAt(entry, platform, device);
    auto deviceLock = testLockEnabled() ? sharedDeviceLock(target.physicalDevice()) : nullptr;
    auto queue = target.createQueue(queueTimeout());
    auto created = std::make_unique<polyregion::polyrt::ExecutionContext>(entry.platform.get(), &target, queue.get());
    static std::atomic<uintptr_t> sequence{0};
    const auto handle = (++sequence << 4) | createdHandleTag;
    const std::unique_lock registry(contextRegistryMutex());
    createdContexts().emplace(handle,
                              CreatedContext{.lock = std::move(deviceLock), .queue = std::move(queue), .context = std::move(created)});
    *context = reinterpret_cast<void *>(handle);
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_context_destroy(void *context) noexcept {
  return runtimeStatus(__func__, [&] {
    const auto handle = reinterpret_cast<uintptr_t>(context);
    auto *execution = (handle & createdHandleTag) != 0 ? resolveContext(context) : nullptr;
    if (!execution) throw std::invalid_argument("not a live context returned by polyrt_context_create");
    if (activeTransactions ^ contains(execution)) throw std::logic_error("the context is held by a transaction on this thread");
    {
      const std::unique_lock registry(contextRegistryMutex());
      const auto found = createdContexts().find(handle);
      if (found == createdContexts().end() || std::exchange(found->second.destroying, true))
        throw std::invalid_argument("not a live context returned by polyrt_context_create");
    }
    CreatedContext owned;
    std::exception_ptr failure;
    {
      const std::scoped_lock transaction(execution->transaction);
      {
        const std::unique_lock registry(contextRegistryMutex());
        const auto found = createdContexts().find(handle);
        owned = std::move(found->second);
        createdContexts().erase(found);
      }
      try {
        execution->settle();
        if (execution->marshal) execution->marshal->releaseAll();
      } catch (...) {
        failure = std::current_exception();
      }
      for (const auto &[pointer, allocation] : execution->remoteAllocations) {
        try {
          releaseRemote(*execution, pointer);
        } catch (...) {
          if (!failure) failure = std::current_exception();
        }
      }
      execution->remoteAllocations.clear();
      execution->errorBlocks.clear();
      execution->temporaryAllocationScopes.clear();
      execution->extentScopes.clear();
    }
    owned.context.reset();
    owned.queue.reset();
    owned.lock.reset();
    if (failure) std::rethrow_exception(failure);
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_context_acquire(void *context) noexcept {
  return runtimeStatus(__func__, [&] {
    auto &execution = requireContext(context, __func__);
    execution.transaction.lock();
    const auto depth = execution.temporaryAllocationScopes.size();
    try {
      retryPendingCleanups(execution);
      execution.temporaryAllocationScopes.emplace_back();
      execution.ownedAllocationScopes.emplace_back();
      execution.extentScopes.emplace_back();
      activeTransactions.emplace_back(&execution);
    } catch (...) {
      while (execution.temporaryAllocationScopes.size() > depth)
        execution.temporaryAllocationScopes.pop_back();
      while (execution.ownedAllocationScopes.size() > depth)
        execution.ownedAllocationScopes.pop_back();
      while (execution.extentScopes.size() > depth)
        execution.extentScopes.pop_back();
      execution.transaction.unlock();
      throw;
    }
  });
}

static bool releaseTransaction(void *context, const bool failed, const char *operation) noexcept {
  return runtimeStatus(operation, [&] {
    auto &execution = requireContext(context, operation);
    const auto holder = std::find(activeTransactions.rbegin(), activeTransactions.rend(), &execution);
    if (holder == activeTransactions.rend()) throw std::logic_error("polyrt_context_release: no matching acquire on this thread");
    activeTransactions.erase(std::next(holder).base());
    const std::unique_lock transaction(execution.transaction, std::adopt_lock);
    const auto refused = std::exchange(captureRefused, false);
    auto released = std::move(execution.temporaryAllocationScopes.back());
    execution.temporaryAllocationScopes.pop_back();
    auto owned = std::move(execution.ownedAllocationScopes.back());
    execution.ownedAllocationScopes.pop_back();
    execution.extentScopes.pop_back();
    if (failed) released.insert(released.end(), owned.begin(), owned.end());
    else if (!execution.ownedAllocationScopes.empty()) {
      auto &parent = execution.ownedAllocationScopes.back();
      parent.insert(parent.end(), owned.begin(), owned.end());
    }
    std::exception_ptr failure;
    for (const auto pointer : released) {
      const auto allocation = execution.remoteAllocations.find(pointer);
      if (allocation == execution.remoteAllocations.end()) continue;
      allocation->second.cleanupPending = true;
      try {
        releaseRemote(execution, pointer);
        execution.remoteAllocations.erase(allocation);
        forgetTemporaryAllocation(execution, pointer);
      } catch (...) {
        if (!failure) failure = std::current_exception();
      }
    }
    if (failure) std::rethrow_exception(failure);
    if (refused) {
      lastReleaseRefused = true;
      throw std::runtime_error(refusalMessage);
    }
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_context_release(void *context) noexcept { return releaseTransaction(context, false, __func__); }

POLYREGION_EXPORT extern "C" bool polyrt_context_release_failed(void *context) noexcept {
  return releaseTransaction(context, true, __func__);
}

POLYREGION_EXPORT extern "C" const char *polyrt_error_message() noexcept { return runtimeErrorMessage; }

POLYREGION_EXPORT extern "C" bool polyrt_take_capture_refusal() noexcept { return std::exchange(lastReleaseRefused, false); }

POLYREGION_EXPORT extern "C" void polyrt_abort() noexcept {
  std::fprintf(stderr, "[PolyRT] %s\n", runtimeErrorMessage[0] ? runtimeErrorMessage : "unknown runtime failure");
  std::fflush(stderr);
  std::abort();
}

thread_local bool raiseHostFailures = false;

POLYREGION_EXPORT extern "C" bool polyrt_raise_host_failures(const bool enabled) noexcept {
  return std::exchange(raiseHostFailures, enabled);
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_failed() noexcept {
  if (runtimeErrorMessage[0] == '\0') {
    if (!captureRefused) return false;
    std::snprintf(runtimeErrorMessage, sizeof(runtimeErrorMessage), "%s", refusalMessage);
  }
  if (!raiseHostFailures) polyrt_abort();
  if (std::exchange(captureRefused, false)) lastReleaseRefused = true;
  if (activeTransactions.empty()) return true;
  char reported[sizeof(runtimeErrorMessage)];
  std::memcpy(reported, runtimeErrorMessage, sizeof(reported));
  if (runtimeStatus("settle after failure", [] { activeTransactions.back()->settle(); })) {
    std::memcpy(runtimeErrorMessage, reported, sizeof(reported));
  } else {
    char settleError[sizeof(runtimeErrorMessage)];
    std::memcpy(settleError, runtimeErrorMessage, sizeof(settleError));
    std::snprintf(runtimeErrorMessage, sizeof(runtimeErrorMessage), "%s; %s", reported, settleError);
  }
  return true;
}

POLYREGION_EXPORT void polyrt_context_acquire_or_throw(void *context) {
  if (!polyrt_context_acquire(context)) throw std::runtime_error(polyrt_error_message());
}

POLYREGION_EXPORT void polyrt_context_release_or_throw(void *context) {
  if (!polyrt_context_release(context)) throw std::runtime_error(polyrt_error_message());
}

static polyregion::polyrt::SkipReasons &skipReasons() {
  static auto *reasons = new polyregion::polyrt::SkipReasons();
  return *reasons;
}

POLYREGION_EXPORT void polyrt_context_fallback(void *context, const char *site) {
  auto &execution = requireContext(context, __func__);
  if (execution.device->physicalDevice().scheme == PhysicalDevice::Scheme::Host) {
    log(DebugLevel::Debug, "<%s> Explicit host context, running the interface fallback", site);
    return;
  }
  const auto device =
      polyregion::polyrt::SkipReasons::Device{.platform = execution.platform->name(),
                                              .name = execution.device->name(),
                                              .kind = std::string(magic_enum::enum_name(execution.platform->kind())),
                                              .format = std::string(magic_enum::enum_name(execution.device->moduleFormat()))};
  if (skipReasons().cannotRunAnyImageOn(device)) polyregion::polyrt::noCompatibleKernelExit(site);
  std::fprintf(stderr,
               "[PolyRT] %s: no kernel image matches device `%s` of platform `%s`; an explicit context never runs the host fallback\n",
               site, execution.device->name().c_str(), execution.platform->name().c_str());
  std::fflush(stderr);
  std::abort();
}
POLYREGION_EXPORT extern "C" size_t polyrt_device_max_threads_per_block(void *context) {
  return requireContext(context, __func__).device->maxThreadsPerBlock();
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_max_threads_per_block_u64(void *context) {
  return polyrt_device_max_threads_per_block(context);
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_subgroup_size(void *context) {
  const auto &execution = requireContext(context, __func__);
  // Portable Metal/OpenCL source packages lower subgroup operations to scalar work-items.
  if (execution.device->moduleFormat() == polyregion::runtime::ModuleFormat::Source
      && (!execution.platform || execution.platform->kind() != PlatformKind::HostThreaded))
    return 1;
  return execution.device->subgroupSize();
}
template <typename F> static uint64_t requireDeviceCapability(void *context, const char *name, F query) {
  const auto value = query(*requireContext(context, name).device);
  if (value == 0) POLYREGION_FATAL("PolyRT", "%s is unavailable for the active device", name);
  return value;
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_local_memory_bytes(void *context) {
  return requireDeviceCapability(context, __func__, [](auto &device) { return device.localMemoryBytes(); });
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_global_memory_bytes(void *context) {
  return requireDeviceCapability(context, __func__, [](auto &device) { return device.globalMemoryBytes(); });
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_compute_units(void *context) {
  return requireDeviceCapability(context, __func__, [](auto &device) { return device.computeUnits(); });
}
POLYREGION_EXPORT extern "C" bool polyrt_device_shared_address_space(void *context) {
  return requireContext(context, __func__).device->sharedAddressSpace();
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_cuda_architecture_major(void *context) {
  return requireContext(context, __func__).device->cudaArchitectureMajor();
}
POLYREGION_EXPORT extern "C" uint64_t polyrt_device_cuda_architecture_minor(void *context) {
  return requireContext(context, __func__).device->cudaArchitectureMinor();
}
POLYREGION_EXPORT extern "C" polyregion::polyrt::DeviceKind polyrt_device_kind(void *context) {
  return requireContext(context, __func__).device->physicalDevice().scheme == PhysicalDevice::Scheme::Host
             ? polyregion::polyrt::DeviceKind::CPU
             : polyregion::polyrt::DeviceKind::GPU;
}
POLYREGION_EXPORT extern "C" void *polyrt_host_malloc(const uint64_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max()) POLYREGION_FATAL("PolyRT", "%s", "Host allocation size exceeds size_t");
  return std::malloc(static_cast<size_t>(bytes));
}
POLYREGION_EXPORT extern "C" void *polyrt_host_new(const uint64_t bytes) noexcept(false) {
  if (bytes > std::numeric_limits<size_t>::max()) throw std::bad_alloc();
  if (auto *pointer = std::malloc(static_cast<size_t>(bytes))) return pointer;
  throw std::bad_alloc();
}
POLYREGION_EXPORT extern "C" void polyrt_host_free(void *pointer) { std::free(pointer); }

static size_t tailPadded(const size_t bytes) { return bytes < std::numeric_limits<size_t>::max() ? bytes + 1 : bytes; }

static uintptr_t remoteMalloc(void *context, const size_t bytes) {
  if (bytes == 0) return 0;
  auto &execution = requireContext(context, __func__);
  const std::scoped_lock lock(execution.transaction);
  auto *heap = heapOf(execution);
  execution.counters.remoteMallocs.fetch_add(1, std::memory_order_relaxed);
  const auto pointer = heap ? heap->allocate(bytes) : execution.device->mallocDevice(tailPadded(bytes), Access::RW);
  try {
    execution.remoteAllocations.insert_or_assign(pointer, polyregion::polyrt::ExecutionContext::RemoteAllocation{.bytes = bytes});
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      releaseRemote(execution, pointer);
    } catch (...) {
    }
    std::rethrow_exception(failure);
  }
  return pointer;
}

static uintptr_t remoteTempMalloc(void *context, const size_t bytes) {
  auto &execution = requireContext(context, __func__);
  const std::scoped_lock lock(execution.transaction);
  if (execution.temporaryAllocationScopes.empty()) throw std::logic_error("polyrt_remote_temp_malloc: no active context transaction");
  for (auto &scope : execution.temporaryAllocationScopes)
    scope.reserve(scope.size() + 1);
  const auto pointer = remoteMalloc(context, bytes);
  for (auto &scope : execution.temporaryAllocationScopes)
    scope.emplace_back(pointer);
  return pointer;
}

static void remoteExtent(void *context, const uintptr_t ptr, const size_t bytes) {
  auto &execution = requireContext(context, __func__);
  const std::scoped_lock lock(execution.transaction);
  if (execution.extentScopes.empty()) throw std::logic_error("polyrt_remote_extent: no active context transaction");
  auto &extent = execution.extentScopes.back()[ptr];
  extent = std::max(extent, bytes);
}

static size_t declaredExtent(const polyregion::polyrt::ExecutionContext &execution, const uintptr_t ptr) {
  for (auto scope = execution.extentScopes.rbegin(); scope != execution.extentScopes.rend(); ++scope)
    if (const auto found = scope->find(ptr); found != scope->end()) return found->second;
  return 0;
}

static void remoteFree(void *context, const uintptr_t ptr) {
  if (ptr == 0) return;
  auto &execution = requireContext(context, __func__);
  const std::scoped_lock lock(execution.transaction);
  releaseRemote(execution, ptr);
  execution.remoteAllocations.erase(ptr);
  forgetTemporaryAllocation(execution, ptr);
  for (auto &scope : execution.ownedAllocationScopes)
    std::erase(scope, ptr);
}

static bool enqueueRemoteMemcpy(void *context, const uintptr_t dst, const uintptr_t src, const size_t bytes, const int32_t direction,
                                const MaybeCallback &cb = {}) {
  if (bytes == 0 || src == 0 || dst == 0) return false;
  auto &execution = requireContext(context, __func__);
  if (!execution.heapActive.load(std::memory_order_acquire)) {
    switch (direction) {
      case 0: execution.copyHostToDevice(reinterpret_cast<const void *>(src), dst, 0, bytes, cb); break;
      case 1: execution.copyDeviceToHost(src, 0, reinterpret_cast<void *>(dst), bytes, cb); break;
      default: execution.copyDeviceToDevice(src, dst, bytes, cb); break;
    }
    return true;
  }
  // heap devices copy synchronously; host memory is touched outside arenaMutex so a guard fault cannot re-enter it
  switch (direction) {
    case 0: {
      std::vector<char> staging(bytes);
      std::memcpy(staging.data(), reinterpret_cast<const void *>(src), bytes);
      const std::shared_lock reader(*execution.arenaMutex);
      execution.copyHostToDevice(staging.data(), dst, 0, bytes);
      break;
    }
    case 1: {
      std::vector<char> staging(bytes);
      {
        const std::shared_lock reader(*execution.arenaMutex);
        execution.copyDeviceToHost(src, 0, staging.data(), bytes);
      }
      std::memcpy(reinterpret_cast<void *>(dst), staging.data(), bytes);
      break;
    }
    default: {
      const std::shared_lock reader(*execution.arenaMutex);
      execution.copyDeviceToDevice(src, dst, bytes);
      break;
    }
  }
  if (cb) (*cb)();
  return true;
}

static void remoteMemcpy(void *context, const uintptr_t dst, const uintptr_t src, const size_t bytes, const int32_t direction) {
  if (enqueueRemoteMemcpy(context, dst, src, bytes, direction)) requireContext(context, __func__).settle();
}

// NOLINTNEXTLINE(misc-const-correctness)
POLYREGION_EXPORT extern "C" void *polyrt_device_usm_host_acquire(void *context, void *remote, const uint64_t bytes, const int32_t mode) {
  if (bytes == 0) return nullptr;
  if (bytes > std::numeric_limits<size_t>::max()) POLYREGION_FATAL("PolyRT", "%s", "Host accessor size exceeds size_t");
  const auto size = static_cast<size_t>(bytes);
  auto *local = std::malloc(size);
  if (!local) POLYREGION_FATAL("PolyRT", "Cannot allocate %zu-byte host accessor staging buffer", size);
  try {
    if ((mode & 1) != 0) remoteMemcpy(context, reinterpret_cast<uintptr_t>(local), reinterpret_cast<uintptr_t>(remote), size, 1);
  } catch (...) {
    std::free(local);
    throw;
  }
  return local;
}

// NOLINTNEXTLINE(misc-const-correctness)
POLYREGION_EXPORT extern "C" void polyrt_device_usm_host_release(void *context, void *remote, void *local, const uint64_t bytes,
                                                                 const int32_t mode) {
  if (!local) return;
  if (bytes > std::numeric_limits<size_t>::max()) {
    std::free(local);
    POLYREGION_FATAL("PolyRT", "%s", "Host accessor size exceeds size_t");
  }
  const auto size = static_cast<size_t>(bytes);
  try {
    if ((mode & 2) != 0 && bytes != 0)
      remoteMemcpy(context, reinterpret_cast<uintptr_t>(remote), reinterpret_cast<uintptr_t>(local), size, 0);
  } catch (...) {
    std::free(local);
    throw;
  }
  std::free(local);
}

// NOLINTNEXTLINE(misc-const-correctness)
POLYREGION_EXPORT extern "C" void polyrt_device_memset(void *context, void *dst, const int32_t value, const uint64_t count) {
  if (count == 0) return;
  if (count > std::numeric_limits<size_t>::max()) POLYREGION_FATAL("PolyRT", "%s", "Device memset size exceeds size_t");
  const auto size = static_cast<size_t>(count);
  const std::vector<char> hostBuffer(size, static_cast<char>(value));
  auto &execution = requireContext(context, __func__);
  execution.queue->enqueueHostToDevice(hostBuffer.data(), reinterpret_cast<uintptr_t>(dst), 0, size, {});
  execution.settle();
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_sync(void *context) noexcept {
  return runtimeStatus(__func__, [&] { (void)requireContext(context, __func__); });
}

static std::mutex &assertingModulesMutex() {
  static std::mutex mutex;
  return mutex;
}

static std::set<std::pair<const Device *, std::string>> &assertingModules() {
  static std::set<std::pair<const Device *, std::string>> modules;
  return modules;
}

static void recordAssertingModule(const Device *device, const char *moduleName, const bool asserting) {
  const std::scoped_lock lock(assertingModulesMutex());
  if (asserting) assertingModules().emplace(device, moduleName);
  else assertingModules().erase({device, moduleName});
}

static bool takesErrorBuffer(const Device *device, const char *moduleName) {
  const std::scoped_lock lock(assertingModulesMutex());
  return assertingModules().contains({device, moduleName});
}

POLYREGION_EXPORT extern "C" int32_t polyrt_remote_load_outcome(void *context, const char *moduleName, const int32_t kind,
                                                                const int32_t format, const size_t featureCount, const char **features,
                                                                const size_t imageLength, const uint8_t *image) {
  const polyregion::runtime::KernelObject object{.kind = static_cast<polyregion::runtime::PlatformKind>(kind),
                                                 .format = static_cast<polyregion::runtime::ModuleFormat>(format),
                                                 .featureCount = featureCount,
                                                 .features = features,
                                                 .imageLength = imageLength,
                                                 .image = image,
                                                 .target = polyregion::compiletime::Target::Object_LLVM_HOST,
                                                 .arch = "",
                                                 .pipelineSpec = "",
                                                 .opt = polyregion::compiletime::OptLevel::O3,
                                                 .programLength = 0,
                                                 .program = nullptr};
  return static_cast<int32_t>(polyregion::polyrt::loadKernelObjectOutcome(requireContext(context, __func__), moduleName, object));
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_load(void *context, const char *moduleName, const int32_t kind, const int32_t format,
                                                     const size_t featureCount, const char **features, const size_t imageLength,
                                                     const uint8_t *image) {
  return polyrt_remote_load_outcome(context, moduleName, kind, format, featureCount, features, imageLength, image)
         == static_cast<int32_t>(polyregion::runtime::LoadOutcome::Loaded);
}

POLYREGION_EXPORT extern "C" void polyrt_remote_require_loaded(void *context, const char *moduleName, const bool loaded) {
  (void)requireContext(context, __func__);
  if (!loaded) polyregion::polyrt::noCompatibleKernelExit(moduleName);
}

POLYREGION_EXPORT extern "C" void polyrt_remote_fallback(const char *site) noexcept {
  if (!polyregion::polyrt::hostFallback()) polyregion::polyrt::noCompatibleKernelExit(site);
  log(DebugLevel::Debug, "<%s> No kernel object matched the device, running the interface fallback", site);
}

POLYREGION_EXPORT extern "C" bool polyrt_take_package_assert(uint32_t *code, char *message, const size_t capacity) {
  const auto reason = polyregion::polyrt::takePackageAssert();
  if (!reason || !reason->raised || capacity == 0) return false;
  *code = reason->code;
  std::memcpy(message, reason->message.data(), std::min(reason->message.size(), capacity - 1));
  message[std::min(reason->message.size(), capacity - 1)] = '\0';
  return true;
}

static const std::vector<uint8_t> &zeroErrorBlock() {
  static const std::vector<uint8_t> zero(polyregion::polyrt::assertBufferBytes, 0);
  return zero;
}

static void zeroRemote(void *context, const uintptr_t block) {
  const auto &zero = zeroErrorBlock();
  enqueueRemoteMemcpy(context, block, reinterpret_cast<uintptr_t>(zero.data()), zero.size(), 0);
}

uintptr_t polyregion::polyrt::acquireErrorBlock(ExecutionContext &execution) {
  const std::scoped_lock lock(execution.transaction);
  if (!execution.errorBlocks.empty()) {
    const auto block = execution.errorBlocks.back();
    execution.errorBlocks.pop_back();
    return block;
  }
  const auto block = remoteMalloc(&execution, assertBufferBytes);
  try {
    zeroRemote(&execution, block);
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      remoteFree(&execution, block);
    } catch (...) {
    }
    std::rethrow_exception(failure);
  }
  return block;
}

void polyregion::polyrt::releaseErrorBlock(ExecutionContext &execution, const uintptr_t block, const bool dirty) {
  try {
    const std::scoped_lock lock(execution.transaction);
    if (dirty) zeroRemote(&execution, block);
    execution.errorBlocks.emplace_back(block);
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      discardErrorBlock(execution, block);
    } catch (...) {
    }
    std::rethrow_exception(failure);
  }
}

void polyregion::polyrt::discardErrorBlock(ExecutionContext &execution, const uintptr_t block) { remoteFree(&execution, block); }

static void remoteLaunch(void *context, const char *moduleName, const char *kernelName, const size_t gridX, const size_t gridY,
                         const size_t gridZ, const size_t blockX, const size_t blockY, const size_t blockZ, const size_t localMemBytes,
                         const size_t argCount, const uint8_t *argTypes, void *const *argPtrs, const int64_t arenaRoot = 0) {
  auto &value = requireContext(context, __func__);
  if (refusalPending()) return;
  value.counters.launches.fetch_add(1, std::memory_order_relaxed);
  uintptr_t error = takesErrorBuffer(value.device, moduleName) ? polyregion::polyrt::acquireErrorBlock(value) : 0;
  try {
    std::vector<uint8_t> types;
    std::vector<void *> ptrs;
    if (error) {
      types.emplace_back(static_cast<uint8_t>(Type::Ptr));
      ptrs.emplace_back(&error);
    }
    types.insert(types.end(), argTypes, argTypes + argCount);
    ptrs.insert(ptrs.end(), argPtrs, argPtrs + argCount);
    ArgBuffer buffer{};
    if (value.platform->kind() == PlatformKind::HostThreaded) buffer.append(Type::IntS64, nullptr);
    // a logical SPIR-V kernel reads its capture through the typed arena views, led by the capture's arena offset
    const auto pointerArgs =
        iota(size_t{0}, types.size()) | filter([&](const size_t i) { return static_cast<Type>(types[i]) == Type::Ptr; }) | to_vector();
    const auto capture = value.device->arenaViewStart(moduleName) ^ flat_map([&](const size_t view) {
                           return view < pointerArgs.size() ? std::optional{pointerArgs[view]} : std::nullopt;
                         });
    for (size_t i = 0; i < types.size(); ++i) {
      if (capture == i) polyregion::polyrt::sma::bindArena(buffer, *static_cast<const uintptr_t *>(ptrs[i]), arenaRoot, true);
      else buffer.append(static_cast<Type>(types[i]), ptrs[i]);
    }
    buffer.append(Type::Void, nullptr);
    log(DebugLevel::Debug, "<%s> Launch %s grid=(%zu,%zu,%zu) block=(%zu,%zu,%zu)", __func__, moduleName, gridX, gridY, gridZ, blockX,
        blockY, blockZ);
    value.queue->enqueueInvokeAsync(
        moduleName, kernelName, buffer,
        Policy{.global = Dim3{gridX, gridY, gridZ},
               .local = blockX > 0 ? std::optional{std::pair{Dim3{blockX, blockY, blockZ}, localMemBytes}} : std::nullopt},
        {});
    value.settle();
    if (error) {
      std::vector<uint8_t> reported(polyregion::polyrt::assertBufferBytes, 0);
      remoteMemcpy(context, reinterpret_cast<uintptr_t>(reported.data()), error, reported.size(), 1);
      const auto dirty = reported ^ exists([](const uint8_t byte) { return byte != 0; });
      polyregion::polyrt::releaseErrorBlock(value, std::exchange(error, 0), dirty);
      const auto reason = polyregion::polyrt::decodeAssertBuffer(reported.data());
      polyregion::polyrt::logAssertReason(reason, __func__, moduleName);
      polyregion::polyrt::capturePackageAssert(reason);
      if (reason.raised) __polyregion_builtin_assert(reason.code, reason.message.c_str());
    }
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      value.wait();
      if (error) polyregion::polyrt::discardErrorBlock(value, error);
    } catch (...) {
    }
    std::rethrow_exception(failure);
  }
}

std::optional<std::pair<uintptr_t, size_t>> polyregion::polyrt::ExecutionContext::remoteAllocation(const uintptr_t pointer) {
  const std::scoped_lock lock(transaction);
  const auto upper = remoteAllocations.upper_bound(pointer);
  if (upper == remoteAllocations.begin()) return std::nullopt;
  const auto &[base, allocation] = *std::prev(upper);
  if (pointer - base > allocation.bytes) return std::nullopt;
  return std::pair{base, allocation.bytes};
}

static polyregion::polyrt::ArenaPlacement arenaPlacement(polyregion::polyrt::ExecutionContext &execution) {
  polyregion::polyrt::ArenaPlacement placement;
  placement.mutex = execution.arenaMutex;
  placement.isPackage = [&execution](const uintptr_t pointer) { return execution.remoteAllocation(pointer).has_value(); };
  const std::scoped_lock lock(execution.transaction);
  auto *heap = heapOf(execution);
  if (!heap) return placement;
  const auto locked = [&execution](auto &&fn) {
    return [&execution, fn](auto... arguments) {
      const std::scoped_lock lock(execution.transaction);
      return fn(arguments...);
    };
  };
  placement.allocate = locked([heap](const size_t bytes) { return heap->allocate(bytes); });
  placement.extend = locked([heap](const uintptr_t pointer, const size_t bytes) { return heap->extend(pointer, bytes); });
  placement.release = locked([heap](const uintptr_t pointer) { heap->release(pointer); });
  placement.handle = locked([heap] { return heap->handle(); });
  placement.move = [&execution](const uintptr_t dst, const uintptr_t src, const size_t bytes) {
    execution.counters.arenaWindowMoves.fetch_add(1, std::memory_order_relaxed);
    execution.copyDeviceToDevice(src, dst, bytes);
  };
  return placement;
}

polyregion::polyrt::ArenaPlacement polyregion::polyrt::sma::arenaPlacementOf(void *context) {
  return arenaPlacement(requireContext(context, __func__));
}

polyregion::polyrt::ArenaPlacement polyregion::polyrt::sma::activeArenaPlacement() { return arenaPlacement(activeContext()); }

static bool pointerBearing(const polyregion::runtime::TypeLayout *layout) {
  return layout && view(layout->members, layout->members + layout->memberCount) | exists([](const auto &member) {
                     return member.ptrIndirection > 0 || pointerBearing(member.type);
                   });
}

static bool holdsHostPointer(polyregion::polyrt::ExecutionContext &execution, const char *self,
                             const polyregion::runtime::TypeLayout *layout) {
  return layout && view(layout->members, layout->members + layout->memberCount) | exists([&](const auto &member) {
                     if (!layout->memberLive(member, self)) return false;
                     if (member.ptrIndirection == 0) {
                       const size_t count = member.elementCount();
                       return count != 0
                              && (iota(size_t{0}, count) | exists([&](const size_t element) {
                                    return holdsHostPointer(execution, self + member.offsetInBytes + (element * member.type->sizeInBytes),
                                                            member.type);
                                  }));
                     }
                     return iota(size_t{0}, member.sizeInBytes / sizeof(uintptr_t)) | exists([&](const size_t element) {
                              uintptr_t pointer = 0;
                              std::memcpy(&pointer, self + member.offsetInBytes + (element * sizeof(pointer)), sizeof(pointer));
                              return pointer != 0 && !execution.remoteAllocation(pointer);
                            });
                   });
}

static void remoteLaunchMarshalled(void *context, const char *moduleName, const char *kernelName, const size_t gridX, const size_t gridY,
                                   const size_t gridZ, const size_t blockX, const size_t blockY, const size_t blockZ,
                                   const size_t localMemBytes, const size_t argCount, const uint8_t *argTypes, void *const *argPtrs,
                                   const size_t *mirrorSizes, const uint8_t *mirrorKinds,
                                   const polyregion::runtime::TypeLayout *const *layouts) {
  namespace sma = polyregion::polyrt::sma;
  auto &execution = requireContext(context, __func__);
  if (refusalPending()) return;
  const std::scoped_lock transaction(execution.transaction);
  struct Mirror {
    uintptr_t remote = 0;
    uintptr_t source = 0;
  };
  std::vector<Mirror> mirrors(argCount);
  std::vector<uintptr_t> marshalled(argCount, 0);
  std::vector<void *> launchArgPtrs(argCount, nullptr);
  const auto mode = sma::mirrorModeFor(execution.device->moduleFormat(), execution.platform->kind());
  const bool hostThreaded = execution.platform && execution.platform->kind() == PlatformKind::HostThreaded;
  using MirrorKind = polyregion::runtime::MirrorKind;
  const auto kindOf = [&](const size_t i) { return static_cast<MirrorKind>(mirrorKinds[i]); };
  const auto isPointerKind = [](const MirrorKind k) { return k == MirrorKind::Pointer || k == MirrorKind::ReadOnlyPointer; };
  const auto marshalling = iota(size_t{0}, argCount) | exists([&](const size_t i) {
                             return isPointerKind(kindOf(i)) || kindOf(i) == MirrorKind::InAggregate
                                    || (kindOf(i) == MirrorKind::Capture && layouts && pointerBearing(layouts[i]));
                           });
  auto *marshal = !marshalling || hostThreaded || mode == sma::MirrorMode::Off ? nullptr : sma::captureMarshal(execution);
  std::vector<size_t> mirroredCaptures, ensuredPointers;
  std::vector<bool> ensuredReadOnly;
  std::optional<size_t> arenaCapture;
  sma::ArenaImage arena{};
  const auto release = [&]() noexcept {
    std::exception_ptr failure;
    for (auto &mirror : mirrors) {
      if (mirror.remote == 0) continue;
      try {
        remoteFree(context, mirror.remote);
      } catch (...) {
        if (!failure) failure = std::current_exception();
      }
      mirror.remote = 0;
    }
    return failure;
  };
  try {
    const auto hostPointers =
        iota(size_t{0}, argCount) | exists([&](const size_t i) {
          return (kindOf(i) == MirrorKind::Capture
                  && holdsHostPointer(execution, static_cast<const char *>(argPtrs[i]), layouts ? layouts[i] : nullptr))
                 || (isPointerKind(kindOf(i)) && *static_cast<const uintptr_t *>(argPtrs[i]) != 0
                     && !execution.remoteAllocation(*static_cast<const uintptr_t *>(argPtrs[i])));
        });
    const auto unreachablePointers = [&] {
      return iota(size_t{0}, argCount) | exists([&](const size_t i) {
               if (!isPointerKind(kindOf(i))) return false;
               const auto pointer = *static_cast<const uintptr_t *>(argPtrs[i]);
               return pointer != 0 && !execution.remoteAllocation(pointer) && declaredExtent(execution, pointer) == 0
                      && !marshal->reaches(reinterpret_cast<const void *>(pointer));
             });
    };
    if (hostPointers && !hostThreaded && mode != sma::MirrorMode::Off
        && !hasFeature(*execution.device, polyregion::runtime::SystemPagingFeature) && (!marshal || unreachablePointers())) {
      if (!refuseInTransaction(__func__, unmirroredPointersMessage)) throw std::runtime_error(unmirroredPointersMessage);
      return;
    }
    if (marshal) marshal->visitClear();
    for (size_t i = 0; i < argCount; ++i) {
      launchArgPtrs[i] = argPtrs[i];
      if (kindOf(i) != MirrorKind::Capture || !marshal || !pointerBearing(layouts ? layouts[i] : nullptr)) continue;
      if (mode == sma::MirrorMode::Arena) {
        if (arenaCapture) throw std::logic_error(fmt::format("{}: launch of {} has more than one arena capture", __func__, kernelName));
        arena = marshal->arena(argPtrs[i], *layouts[i], arenaPlacement(execution));
        execution.counters.arenaLaunches.fetch_add(1, std::memory_order_relaxed);
        marshalled[i] = arena.base;
        arenaCapture = i;
      } else {
        marshalled[i] = marshal->mirror(argPtrs[i], *layouts[i]);
        mirroredCaptures.emplace_back(i);
      }
      launchArgPtrs[i] = &marshalled[i];
    }
    for (size_t i = 0; i < argCount; ++i) {
      if (launchArgPtrs[i] != argPtrs[i]) continue;
      if (isPointerKind(kindOf(i))) {
        const auto pointer = *static_cast<const uintptr_t *>(argPtrs[i]);
        if (!marshal || pointer == 0 || execution.remoteAllocation(pointer)) continue;
        const auto declared = declaredExtent(execution, pointer);
        const bool readOnly = kindOf(i) == MirrorKind::ReadOnlyPointer;
        const auto remote =
            readOnly ? marshal->ensureRO(reinterpret_cast<const void *>(pointer), std::max(mirrorSizes[i], declared), declared != 0)
                     : marshal->ensure(reinterpret_cast<const void *>(pointer), std::max(mirrorSizes[i], declared), declared != 0);
        if (remote) {
          marshalled[i] = remote;
          launchArgPtrs[i] = &marshalled[i];
          ensuredPointers.emplace_back(i);
          ensuredReadOnly.push_back(readOnly);
        }
        continue;
      }
      if (kindOf(i) == MirrorKind::None || mirrorSizes[i] == 0) continue;
      uintptr_t source;
      if (kindOf(i) == MirrorKind::Aggregate || kindOf(i) == MirrorKind::InAggregate) {
        source = *static_cast<const uintptr_t *>(argPtrs[i]);
        if (source == 0 || execution.remoteAllocation(source)) continue;
      } else {
        source = reinterpret_cast<uintptr_t>(argPtrs[i]);
      }
      mirrors[i] = {.remote = remoteMalloc(context, mirrorSizes[i]), .source = source};
      execution.remoteAllocations.at(mirrors[i].remote).cleanupPending = true;
      enqueueRemoteMemcpy(context, mirrors[i].remote, source, mirrorSizes[i], 0);
      launchArgPtrs[i] = &mirrors[i].remote;
    }
    if (marshal) {
      const bool unmirrored = marshal->takeUnmirroredPointers();
      if (unmirrored && !hasFeature(*execution.device, polyregion::runtime::SystemPagingFeature)) {
        if (!refuseInTransaction(__func__, unmirroredPointersMessage)) throw std::runtime_error(unmirroredPointersMessage);
        return;
      }
    }
    remoteLaunch(context, moduleName, kernelName, gridX, gridY, gridZ, blockX, blockY, blockZ, localMemBytes, argCount, argTypes,
                 launchArgPtrs.data(), arena.root);
    if (marshal) marshal->visitClear();
    for (const auto i : mirroredCaptures)
      marshal->readMirror(argPtrs[i]);
    if (arenaCapture) marshal->readArena();
    ensuredPointers | zip(ensuredReadOnly) | filter([](const auto &, const bool readOnly) { return !readOnly; })
        | for_each([&](const auto i, const bool) { marshal->readAlloc(*static_cast<void *const *>(argPtrs[i])); });
    bool copiedBack = false;
    for (size_t i = 0; i < argCount; ++i)
      if (kindOf(i) == MirrorKind::Aggregate && mirrors[i].remote != 0)
        copiedBack |= enqueueRemoteMemcpy(context, mirrors[i].source, mirrors[i].remote, mirrorSizes[i], 1);
    if (copiedBack) execution.settle();
  } catch (...) {
    const auto failure = std::current_exception();
    try {
      execution.wait();
    } catch (...) {
    }
    (void)release();
    std::rethrow_exception(failure);
  }
  if (const auto failure = release()) std::rethrow_exception(failure);
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_malloc(void *context, const size_t bytes, uintptr_t *result) noexcept {
  if (result) *result = 0;
  return runtimeStatus(__func__, [&] {
    if (!result) throw std::invalid_argument("null result pointer");
    auto &execution = requireContext(context, __func__);
    const std::scoped_lock lock(execution.transaction);
    if (!execution.ownedAllocationScopes.empty())
      execution.ownedAllocationScopes.back().reserve(execution.ownedAllocationScopes.back().size() + 1);
    *result = remoteMalloc(context, bytes);
    if (*result != 0 && !execution.ownedAllocationScopes.empty()) execution.ownedAllocationScopes.back().emplace_back(*result);
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_temp_malloc(void *context, const size_t bytes, uintptr_t *result) noexcept {
  if (result) *result = 0;
  return runtimeStatus(__func__, [&] {
    if (!result) throw std::invalid_argument("null result pointer");
    *result = remoteTempMalloc(context, bytes);
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_extent(void *context, const uintptr_t ptr, const size_t bytes) noexcept {
  return runtimeStatus(__func__, [&] { remoteExtent(context, ptr, bytes); });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_free(void *context, const uintptr_t ptr) noexcept {
  return runtimeStatus(__func__, [&] { remoteFree(context, ptr); });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_memcpy(void *context, const uintptr_t dst, const uintptr_t src, const size_t bytes,
                                                       const int32_t direction) noexcept {
  return runtimeStatus(__func__, [&] { remoteMemcpy(context, dst, src, bytes, direction); });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_memcpy_async(void *context, const uintptr_t dst, const uintptr_t src, const size_t bytes,
                                                             const int32_t direction, const PolyrtCompletion completion,
                                                             void *user) noexcept {
  return runtimeStatus(__func__, [&] {
    if (!completion) throw std::invalid_argument("null completion");
    auto &execution = requireContext(context, __func__);
    if (bytes == 0) return completion(user);
    if (src == 0 || dst == 0) throw std::invalid_argument("null address");
    const std::scoped_lock lock(execution.transaction);
    enqueueRemoteMemcpy(context, dst, src, bytes, direction, MaybeCallback{[completion, user] { completion(user); }});
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_launch(void *context, const char *moduleName, const char *kernelName, const size_t gridX,
                                                       const size_t gridY, const size_t gridZ, const size_t blockX, const size_t blockY,
                                                       const size_t blockZ, const size_t localMemBytes, const size_t argCount,
                                                       const uint8_t *argTypes, void *const *argPtrs) noexcept {
  return runtimeStatus(__func__, [&] {
    remoteLaunch(context, moduleName, kernelName, gridX, gridY, gridZ, blockX, blockY, blockZ, localMemBytes, argCount, argTypes, argPtrs);
  });
}

POLYREGION_EXPORT extern "C" bool polyrt_remote_launch_marshalled(void *context, const char *moduleName, const char *kernelName,
                                                                  const size_t gridX, const size_t gridY, const size_t gridZ,
                                                                  const size_t blockX, const size_t blockY, const size_t blockZ,
                                                                  const size_t localMemBytes, const size_t argCount,
                                                                  const uint8_t *argTypes, void *const *argPtrs, const size_t *mirrorSizes,
                                                                  const uint8_t *mirrorKinds,
                                                                  const polyregion::runtime::TypeLayout *const *layouts) noexcept {
  return runtimeStatus(__func__, [&] {
    remoteLaunchMarshalled(context, moduleName, kernelName, gridX, gridY, gridZ, blockX, blockY, blockZ, localMemBytes, argCount, argTypes,
                           argPtrs, mirrorSizes, mirrorKinds, layouts);
  });
}

void polyregion::polyrt::noCompatibleKernelExit(const char *site) {
  log(DebugLevel::Debug, "<%s> No kernel object matched any enumerated device", site);
  std::fprintf(stderr, "%s\n%s\n", skipReasons().record().c_str(), skipReasons().line().c_str());
  std::fflush(stderr);
  std::_Exit(77);
}

void polyregion::polyrt::skipExit(const char *reason) {
  std::fprintf(stderr, "polyrt: no compatible target: %s\n", reason);
  std::fflush(stderr);
  std::_Exit(77);
}

bool polyregion::polyrt::hostFallback() {
  if (currentDevice && lacksRequiredPaging(*currentDevice, currentPlatform->kind())) return false;
  static const bool fallback = [] {
    if (const char *const env = std::getenv(polyregion::env::PolyrtHostFallback); env) {
      if (const auto v = parseIntNoExcept(env); v && *v == 0) {
        log(DebugLevel::Debug, "<%s> No compatible backend and host fallback disabled, returning...", __func__);
        return false;
      }
    }
    return true; // The default is to use host fallback
  }();
  return fallback;
}

polyregion::polyrt::DebugLevel polyregion::polyrt::debugLevel() {
  static const DebugLevel level = [] {
    if (const char *const env = std::getenv(polyregion::env::PolyrtDebug); env) {
      if (const auto v = parseIntNoExcept(env)) {
        if (*v <= static_cast<std::underlying_type_t<DebugLevel>>(DebugLevel::Trace)) {
          return static_cast<DebugLevel>(*v);
        }
      }
    }
    return DebugLevel::None;
  }();
  return level;
}

// NOLINTNEXTLINE(modernize-avoid-variadic-functions)
void polyregion::polyrt::log(const DebugLevel level, const char *fmt, ...) {
  if (debugLevel() < level) return;
  va_list args;
  va_start(args, fmt);
  std::fprintf(stderr, "[PolyRT] ");
  std::vfprintf(stderr, fmt, args);
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
  va_end(args);
}

namespace {
struct JitAbi {
  polyregion::polyc_jit::abi::AbiVersionFn abiVersion = nullptr;
  polyregion::polyc_jit::abi::CompileFn compile = nullptr;
  polyregion::polyc_jit::abi::LastErrorFn lastError = nullptr;
  polyregion::polyc_jit::abi::FreeFn free = nullptr;
  std::optional<uint32_t> reportedVersion;
};
} // namespace

// Prefer linked symbols; fall back to POLYRT_JIT_LIB or the platform default.
static const JitAbi &resolveJitAbi() {
  static const JitAbi abi = []() -> JitAbi {
    namespace a = polyregion::polyc_jit::abi;
    const auto from = [](polyregion_dl_handle h) {
      const auto abiVersion = reinterpret_cast<a::AbiVersionFn>(polyregion_dl_find(h, a::AbiVersion));
      return JitAbi{.abiVersion = abiVersion,
                    .compile = reinterpret_cast<a::CompileFn>(polyregion_dl_find(h, a::Compile)),
                    .lastError = reinterpret_cast<a::LastErrorFn>(polyregion_dl_find(h, a::LastError)),
                    .free = reinterpret_cast<a::FreeFn>(polyregion_dl_find(h, a::Free)),
                    .reportedVersion = abiVersion ? std::optional<uint32_t>{abiVersion()} : std::nullopt};
    };
    std::optional<JitAbi> incompatible;
    const auto select = [&](JitAbi r) -> std::optional<JitAbi> {
      if (!r.compile || !r.free) return std::nullopt;
      if (r.reportedVersion == POLYC_JIT_ABI_VERSION) return r;
      if (!incompatible) incompatible = r;
      return std::nullopt;
    };
#ifdef _WIN32
    if (auto r = select(from(GetModuleHandleW(nullptr)))) return *r;
#else
    if (auto r = select(from(RTLD_DEFAULT))) return *r;
#endif
#ifdef _WIN32
    constexpr auto defaultJitLib = "polyc.dll";
#elif defined(__APPLE__)
    constexpr auto defaultJitLib = "libpolyc.dylib";
#else
    constexpr auto defaultJitLib = "libpolyc.so";
#endif
    for (const auto *name : std::array<const char *, 2>{std::getenv(polyregion::env::PolyrtJitLib), defaultJitLib})
      if (name && name[0])
        if (auto *handle = polyregion_dl_open(name))
          if (const auto resolved = select(from(handle))) return *resolved;
    return incompatible.value_or(JitAbi{});
  }();
  return abi;
}

// Specialise read-only scalar leaves; data borrows the capture.
static void collectSpecScalars(const unsigned char *base, const polyregion::runtime::TypeLayout *layout, const std::string &prefix,
                               int depth, std::deque<std::string> &names, std::vector<polyc_jit_spec_const_t> &out) {
  if (!base || !layout || depth > 4) return;
  for (const auto &m : view(layout->members, layout->memberCount ? layout->members + layout->memberCount : layout->members)) {
    if (!m.type) continue;
    const auto name = prefix.empty() ? std::string(m.name) : prefix + "." + m.name;
    if (m.ptrIndirection == 0) {
      if (polyregion::runtime::isSet(m.type->attrs, polyregion::runtime::LayoutAttrs::Primitive)) {
        if (m.readOnly && m.sizeInBytes > 0 && m.sizeInBytes <= 8) {
          names.push_back(name);
          out.push_back(
              {.field = names.back().c_str(), .typeName = m.type->name, .data = base + m.offsetInBytes, .dataLen = m.sizeInBytes});
        }
      } else if (m.type->memberCount > 0) collectSpecScalars(base + m.offsetInBytes, m.type, name, depth + 1, names, out);
    } else if (m.ptrIndirection == 1 && m.type->memberCount > 0)
      collectSpecScalars(*reinterpret_cast<const unsigned char *const *>(base + m.offsetInBytes), m.type, name, depth + 1, names, out);
  }
}

namespace {
struct SpecConsts {
  std::deque<std::string> names; // stable storage borrowed by values[].field
  std::vector<polyc_jit_spec_const_t> values;
};
} // namespace

static SpecConsts collectSpecConsts(const void *capture, const polyregion::runtime::TypeLayout *layout) {
  SpecConsts out;
  collectSpecScalars(static_cast<const unsigned char *>(capture), layout, {}, 0, out.names, out.values);
  return out;
}

static uint64_t hashSpecs(const std::vector<polyc_jit_spec_const_t> &specs) {
  const auto add = [](uint64_t h, const void *p, size_t n) {
    const auto *begin = static_cast<const unsigned char *>(p);
    return view(begin, n ? begin + n : begin)
           | fold_left(h, [](const uint64_t acc, const unsigned char x) { return (acc ^ x) * 1099511628211ULL; });
  };
  return specs ^ fold_left(uint64_t{1469598103934665603ULL}, [&](uint64_t h, const auto &s) {
           const auto fieldLen = std::strlen(s.field);
           const auto typeNameLen = std::strlen(s.typeName);
           h = add(h, &fieldLen, sizeof(fieldLen));
           h = add(h, s.field, fieldLen);
           h = add(h, &typeNameLen, sizeof(typeNameLen));
           h = add(h, s.typeName, typeNameLen);
           h = add(h, &s.dataLen, sizeof(s.dataLen));
           return add(h, s.data, s.dataLen);
         });
}

static bool envEnabled(const char *key) {
  const char *value = std::getenv(key);
  if (!value || !value[0]) return false;
  const std::string_view v(value);
  return v != "0" && v != "off" && v != "false";
}

static size_t envSize(const char *key, const size_t fallback) {
  const char *value = std::getenv(key);
  if (!value || !value[0]) return fallback;
  size_t result = 0;
  const auto [end, error] = std::from_chars(value, value + std::strlen(value), result);
  return error == std::errc{} && !*end ? result : fallback;
}

static polyregion::polyrt::AdaptiveJitPolicy &jitPolicy() {
  static auto *policy = new polyregion::polyrt::AdaptiveJitPolicy(envSize(polyregion::env::PolyrtJitSpecialiseHot, 3),
                                                                  envSize(polyregion::env::PolyrtJitSpecialiseLimit, 8));
  return *policy;
}

static std::mutex &jitPolicyMutex() {
  static auto *mutex = new std::mutex();
  return *mutex;
}

static bool jitCompileObject(const char *moduleName, const polyregion::runtime::KernelObject &object,
                             const std::vector<polyc_jit_spec_const_t> &specialise, std::string &out) {
  const auto &abi = resolveJitAbi();
  if (abi.compile && abi.free && abi.reportedVersion != POLYC_JIT_ABI_VERSION) {
    if (abi.reportedVersion)
      polyregion::polyrt::log(DebugLevel::None, "JIT compiler ABI mismatch: expected %u, got %u", POLYC_JIT_ABI_VERSION,
                              *abi.reportedVersion);
    else polyregion::polyrt::log(DebugLevel::None, "JIT compiler does not report an ABI version; expected %u", POLYC_JIT_ABI_VERSION);
    return false;
  }
  if (!abi.compile || !abi.free) {
    polyregion::polyrt::log(DebugLevel::None, "JIT program for `%s` but no compiler available; link with -fstdpar-jit or set %s",
                            moduleName, polyregion::env::PolyrtJitLib);
    return false;
  }
  uint8_t *image = nullptr;
  size_t imageLen = 0;
  const auto start = std::chrono::steady_clock::now();
  const auto rc = abi.compile(object.program, object.programLength, static_cast<uint32_t>(object.target), object.arch, object.pipelineSpec,
                              static_cast<uint32_t>(object.opt), specialise.empty() ? nullptr : specialise.data(), specialise.size(),
                              &image, &imageLen);
  if (rc != POLYC_JIT_OK || !image) {
    const char *msg = abi.lastError ? abi.lastError() : nullptr;
    polyregion::polyrt::log(DebugLevel::None, "JIT compile failed for `%s`: %s", moduleName, msg ? msg : "(no message)");
    if (image && abi.free) abi.free(image);
    return false;
  }
  out.assign(reinterpret_cast<const char *>(image), imageLen);
  abi.free(image);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
  polyregion::polyrt::log(DebugLevel::Debug, "JIT compiled `%s` for %s [%s] (%zu const) in %lldms -> %zu bytes", moduleName,
                          magic_enum::enum_name(object.target).data(), object.arch ? object.arch : "", specialise.size(),
                          static_cast<long long>(ms), imageLen);
  return true;
}

static std::mutex &moduleLoadMutex(const Device *device) {
  static std::mutex registryMutex;
  static std::map<const Device *, std::unique_ptr<std::mutex>> mutexes;
  const std::scoped_lock guard(registryMutex);
  auto &slot = mutexes[device];
  if (!slot) slot = std::make_unique<std::mutex>();
  return *slot;
}

static polyregion::runtime::LoadOutcome loadKernelObjectOn(Platform *platform, Device *device, DeviceQueue *queue, const char *moduleName,
                                                           const polyregion::runtime::KernelObject &object, const void *capture,
                                                           const polyregion::runtime::TypeLayout *interfaceLayout,
                                                           std::string *loadedModuleName) {
  using polyregion::polyrt::SkipReasons;
  using polyregion::runtime::LoadOutcome;
  std::optional<SkipReasons::Device> on;
  if (platform && device)
    on = SkipReasons::Device{.platform = platform->name(),
                             .name = device->name(),
                             .kind = std::string(magic_enum::enum_name(platform->kind())),
                             .format = std::string(magic_enum::enum_name(device->moduleFormat()))};
  const auto note = [&](const LoadOutcome outcome, std::vector<std::string> detail = {}) {
    const auto features = view(object.features, object.features + object.featureCount)
                          | map([](const char *feature) { return std::string(feature); }) | to_vector();
    skipReasons().attempt(on, {.device = on,
                               .module = moduleName,
                               .kind = std::string(magic_enum::enum_name(object.kind)),
                               .format = std::string(magic_enum::enum_name(object.format)),
                               .features = std::move(features),
                               .outcome = std::string(polyregion::polyrt::outcomeName(outcome)),
                               .detail = std::move(detail)});
    return outcome;
  };
  if (!platform || !device || !queue) {
    log(DebugLevel::Info, "No device/queue in %s", __func__);
    return note(LoadOutcome::NoDevice);
  }

  if (platform->kind() != object.kind || device->moduleFormat() != object.format) {
    log(DebugLevel::Debug, "Skipping incompatible image: %s [%s] (targeting %s [%s])",
        magic_enum::enum_name(object.kind).data(),   //
        magic_enum::enum_name(object.format).data(), //
        magic_enum::enum_name(platform->kind()).data(), magic_enum::enum_name(device->moduleFormat()).data());
    return note(LoadOutcome::Format, {std::string(magic_enum::enum_name(object.format))});
  }

  log(DebugLevel::Debug, "Found compatible image: %s [%s] (targeting %s [%s])",
      magic_enum::enum_name(object.kind).data(),   //
      magic_enum::enum_name(object.format).data(), //
      magic_enum::enum_name(platform->kind()).data(), magic_enum::enum_name(device->moduleFormat()).data());

  std::vector<std::string> missing;
  for (size_t i = 0; i < object.featureCount; ++i) {
    const std::string_view req(object.features[i]);
    if (!polyregion::runtime::deviceGatedFeature(req)) continue;
    if (!hasFeature(*device, req)) {
      log(DebugLevel::Debug, "Device %s lacks required feature `%s` for module `%s`; skipping", device->name().c_str(),
          std::string(req).c_str(), moduleName);
      missing.emplace_back(req);
    }
  }
  if (lacksRequiredPaging(*device, platform->kind())) missing.emplace_back(polyregion::runtime::SystemPagingFeature);
  if (!missing.empty()) {
    return note(LoadOutcome::Lacks, std::move(missing));
  }

  SpecConsts specStorage;
  std::string effectiveModuleName(moduleName);
  if (object.programLength > 0 && object.program && envEnabled(polyregion::env::PolyrtJitSpecialise)) {
    specStorage = collectSpecConsts(capture, interfaceLayout);
    if (!specStorage.values.empty()) {
      const uint64_t specKey = hashSpecs(specStorage.values);
      const auto policyKey = fmt::format("{}|{}|{}|{}|{}", moduleName, device->name(), magic_enum::enum_name(object.target),
                                         object.arch ? object.arch : "", object.pipelineSpec ? object.pipelineSpec : "");
      polyregion::polyrt::AdaptiveJitPolicy::Decision decision{};
      {
        const std::scoped_lock lock(jitPolicyMutex());
        decision = jitPolicy().select(policyKey, specKey);
      }
      if (decision.specialise) {
        effectiveModuleName += fmt::format("@jit-{:016x}", specKey);
        if (decision.admitted)
          log(DebugLevel::Debug, "JIT admitted hot specialization `%s` as `%s`", moduleName, effectiveModuleName.c_str());
      } else {
        specStorage.values.clear();
      }
    }
  }
  if (loadedModuleName) *loadedModuleName = effectiveModuleName;

  const std::scoped_lock loading(moduleLoadMutex(device));
  if (!device->moduleLoaded(effectiveModuleName)) {
    std::string image;
    if (object.imageLength > 0 && object.image) {
      image.assign(reinterpret_cast<const char *>(object.image), object.imageLength);
    } else if (object.programLength > 0 && object.program) {
      if (!jitCompileObject(effectiveModuleName.c_str(), object, specStorage.values, image)) {
        return note(LoadOutcome::Unprepared, {"jit"});
      }
    } else {
      log(DebugLevel::Debug, "Object for `%s` carries neither a prebuilt image nor a JIT program", moduleName);
      return note(LoadOutcome::Unprepared, {"image"});
    }
    if (const char *dumpDir = std::getenv(polyregion::env::PolyrtDumpKernel)) {
      static int counter = 0;
      const auto path = std::string(dumpDir) + "/kernel_" + std::to_string(counter++) + ".o";
      if (FILE *f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(image.data(), 1, image.size(), f);
        std::fclose(f);
      }
    }
    device->loadModule(effectiveModuleName, image);
    const auto errorArg = view(object.features, object.features + object.featureCount)
                          | exists([](const char *feature) { return std::string_view(feature) == polyregion::conventions::ErrorArg; });
    recordAssertingModule(device, effectiveModuleName.c_str(), errorArg);
  }
  return note(LoadOutcome::Loaded);
}

bool polyregion::polyrt::loadKernelObject(const char *moduleName, const KernelObject &object, const void *capture,
                                          const TypeLayout *interfaceLayout, std::string *loadedModuleName) {
  initialise();
  return loadKernelObjectOn(currentPlatform.get(), currentDevice.get(), currentQueue.get(), moduleName, object, capture, interfaceLayout,
                            loadedModuleName)
         == polyregion::runtime::LoadOutcome::Loaded;
}

bool polyregion::polyrt::loadKernelObject(ExecutionContext &context, const char *moduleName, const KernelObject &object,
                                          const void *capture, const TypeLayout *interfaceLayout, std::string *loadedModuleName) {
  return loadKernelObjectOn(context.platform, context.device, context.queue, moduleName, object, capture, interfaceLayout, loadedModuleName)
         == polyregion::runtime::LoadOutcome::Loaded;
}

polyregion::runtime::LoadOutcome polyregion::polyrt::loadKernelObjectOutcome(ExecutionContext &context, const char *moduleName,
                                                                             const KernelObject &object) {
  return loadKernelObjectOn(context.platform, context.device, context.queue, moduleName, object, nullptr, nullptr, nullptr);
}

// XXX InterposePass routes every free/delete here, but not every pointer was allocated by us (pre-init
// static ctors, foreign runtimes). Track our own allocations so foreign pointers fall through; a device
// whose mallocShared returns nullopt falls back to the host heap, so record the owning allocator too.
// XXX Intentionally leaked: the SMA destructor at shutdown re-enters this allocator via delete callbacks.
namespace {
enum class UsmOwner : uint8_t { Host, Shared };
} // namespace
static std::mutex &usmAllocMutex() {
  static auto *m = new std::mutex();
  return *m;
}
static std::unordered_map<void *, UsmOwner> &usmAllocOwners() {
  static auto *s = new std::unordered_map<void *, UsmOwner>();
  return *s;
}

static void *sharedAllocTracked(const size_t size, const polyregion::rt_reflect::Type recordType) {
  void *p = nullptr;
  auto owner = UsmOwner::Host;
  if (polyregion::polyrt::currentDevice) {
    if (const auto shared = polyregion::polyrt::currentDevice->mallocShared(tailPadded(size), Access::RW)) {
      p = *shared;
      owner = UsmOwner::Shared;
    }
  }
  if (!p) p = std::malloc(tailPadded(size));
  if (p) {
    const std::scoped_lock g(usmAllocMutex());
    usmAllocOwners().insert_or_assign(p, owner);
    // Recording lets SMA's localReflect size the pointer when walking captured fields;
    // safe because polyreflect-rt's allocator bypasses InterposePass.
    polyregion::rt_reflect::_rt_record(p, size, recordType);
  }
  return p;
}

static void sharedFreeTracked(void *p, const polyregion::rt_reflect::Type releaseType) {
  if (!p) return;
  std::optional<UsmOwner> owner;
  {
    const std::scoped_lock g(usmAllocMutex());
    if (const auto node = usmAllocOwners().extract(p)) owner = node.mapped();
  }
  polyregion::rt_reflect::_rt_release(p, releaseType);
  // An untracked pointer is a free spliced by InterposePass over a foreign alloc, and a shared one
  // outliving its device has no deallocator left; leak either rather than free on the wrong heap.
  if (owner == UsmOwner::Host) std::free(p);
  else if (owner == UsmOwner::Shared && polyregion::polyrt::currentDevice) polyregion::polyrt::currentDevice->freeShared(p);
}

POLYREGION_EXPORT extern "C" bool polyrt_usm_shared(const void *base) {
  const std::scoped_lock g(usmAllocMutex());
  const auto it = usmAllocOwners().find(const_cast<void *>(base));
  return it != usmAllocOwners().end() && it->second == UsmOwner::Shared;
}

POLYREGION_EXPORT extern "C" void *polyrt_usm_malloc(const size_t size) {
  polyregion::polyrt::initialise();
  auto *const p = sharedAllocTracked(size, polyregion::rt_reflect::Type::HeapMalloc);
  log(DebugLevel::Debug, "%p = polyrt_usm_malloc(%zu)", p, size);
  return p;
}

POLYREGION_EXPORT extern "C" void *polyrt_usm_aligned_alloc(size_t /*alignment*/, const size_t size) {
  polyregion::polyrt::initialise();
  auto *const p = sharedAllocTracked(size, polyregion::rt_reflect::Type::HeapAlignedAlloc);
  log(DebugLevel::Debug, "%p = polyrt_usm_aligned_alloc(%zu)", p, size);
  return p;
}

POLYREGION_EXPORT extern "C" void polyrt_usm_free(void *ptr) {
  polyregion::polyrt::initialise();
  log(DebugLevel::Debug, "polyrt_usm_free(%p)", ptr);
  sharedFreeTracked(ptr, polyregion::rt_reflect::Type::HeapFree);
}

POLYREGION_EXPORT extern "C" void *polyrt_usm_operator_new(const size_t size) {
  polyregion::polyrt::initialise();
  auto *const p = sharedAllocTracked(size, polyregion::rt_reflect::Type::HeapCXXNew);
  log(DebugLevel::Debug, "%p = polyrt_usm_operator_new(%zu)", p, size);
  return p;
}

POLYREGION_EXPORT extern "C" void polyrt_usm_operator_delete(void *ptr) {
  polyregion::polyrt::initialise();
  log(DebugLevel::Debug, "polyrt_usm_operator_delete(%p)", ptr);
  sharedFreeTracked(ptr, polyregion::rt_reflect::Type::HeapCXXDelete);
}

POLYREGION_EXPORT extern "C" void polyrt_usm_operator_delete_sized(void *ptr, size_t /*size*/) {
  polyregion::polyrt::initialise();
  log(DebugLevel::Debug, "polyrt_usm_operator_delete_sized(%p)", ptr);
  sharedFreeTracked(ptr, polyregion::rt_reflect::Type::HeapCXXDelete);
}

POLYREGION_EXPORT extern "C" void *polyrt_record_malloc(const size_t size) {
  void *p = __RT_ALTERNATIVE(malloc)(tailPadded(size));
  if (p) polyregion::rt_reflect::_rt_record(p, size, polyregion::rt_reflect::Type::HeapMalloc);
  return p;
}

POLYREGION_EXPORT extern "C" void polyrt_record_free(void *ptr) {
  if (!ptr) return;
  polyregion::rt_reflect::_rt_release(ptr, polyregion::rt_reflect::Type::HeapFree);
  __RT_ALTERNATIVE(free)(ptr);
}

POLYREGION_EXPORT extern "C" void *polyrt_record_realloc(void *ptr, const size_t size) {
  // XXX qemu target_mremap unmaps the old range even when the host mremap fails (reserved_va), breaking glibc realloc of guarded blocks
  // TODO realloc in place again once qemu's linux-user/mmap.c checks `reserved_va && host_addr != MAP_FAILED` before unmapping
  if (const auto old = ptr && size ? polyregion::rt_reflect::_rt_reflect_p(ptr) : polyregion::rt_reflect::PtrMeta{};
      old.offset == 0 && old.size >= polyregion::polyrt::guard::MinGuardPages * polyregion::polyrt::guard::pageSize()) {
    void *p = polyrt_record_malloc(size);
    if (!p) return nullptr;
    polyregion::rt_reflect::_rt_reclaim(ptr, old.size, /*forWrite*/ false);
    std::memcpy(p, ptr, std::min(old.size, size));
    polyrt_record_free(ptr);
    return p;
  }
  if (ptr) {
    polyregion::rt_reflect::_rt_reclaim(ptr, 1, /*forWrite*/ true);
    polyregion::rt_reflect::_rt_release(ptr, polyregion::rt_reflect::Type::HeapFree);
  }
  void *p = __RT_ALTERNATIVE(realloc)(ptr, size ? tailPadded(size) : 0);
  if (p) polyregion::rt_reflect::_rt_record(p, size, polyregion::rt_reflect::Type::HeapRealloc);
  return p;
}

// a page-guarded buffer passed to the kernel fails the syscall instead of faulting, so reclaim it first; the
// libc entry points are looked up by name because the record pass renames every direct reference to them
template <typename F> static F libcEntry(const char *name) {
#ifdef _WIN32
  static const HMODULE crt = GetModuleHandleA("ucrtbase.dll");
  return reinterpret_cast<F>(GetProcAddress(crt, name));
#else
  return reinterpret_cast<F>(dlsym(RTLD_DEFAULT, name));
#endif
}

POLYREGION_EXPORT extern "C" size_t polyrt_record_fread(void *buffer, const size_t size, const size_t count, FILE *stream) {
  static const auto real = libcEntry<size_t (*)(void *, size_t, size_t, FILE *)>("fread");
  polyregion::rt_reflect::_rt_reclaim(buffer, size * count, /*forWrite*/ true);
  return real(buffer, size, count, stream);
}

POLYREGION_EXPORT extern "C" size_t polyrt_record_fwrite(const void *buffer, const size_t size, const size_t count, FILE *stream) {
  static const auto real = libcEntry<size_t (*)(const void *, size_t, size_t, FILE *)>("fwrite");
  polyregion::rt_reflect::_rt_reclaim(buffer, size * count, /*forWrite*/ false);
  return real(buffer, size, count, stream);
}

#ifdef _WIN32
POLYREGION_EXPORT extern "C" int polyrt_record_read(const int fd, void *buffer, const unsigned count) {
  static const auto real = libcEntry<int (*)(int, void *, unsigned)>("_read");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ true);
  return real(fd, buffer, count);
}

POLYREGION_EXPORT extern "C" int polyrt_record_write(const int fd, const void *buffer, const unsigned count) {
  static const auto real = libcEntry<int (*)(int, const void *, unsigned)>("_write");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ false);
  return real(fd, buffer, count);
}
#else
POLYREGION_EXPORT extern "C" ssize_t polyrt_record_read(const int fd, void *buffer, const size_t count) {
  static const auto real = libcEntry<ssize_t (*)(int, void *, size_t)>("read");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ true);
  return real(fd, buffer, count);
}

POLYREGION_EXPORT extern "C" ssize_t polyrt_record_write(const int fd, const void *buffer, const size_t count) {
  static const auto real = libcEntry<ssize_t (*)(int, const void *, size_t)>("write");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ false);
  return real(fd, buffer, count);
}

POLYREGION_EXPORT extern "C" ssize_t polyrt_record_pread(const int fd, void *buffer, const size_t count, const off_t offset) {
  static const auto real = libcEntry<ssize_t (*)(int, void *, size_t, off_t)>(sizeof(off_t) > sizeof(long) ? "pread64" : "pread");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ true);
  return real(fd, buffer, count, offset);
}

POLYREGION_EXPORT extern "C" ssize_t polyrt_record_pwrite(const int fd, const void *buffer, const size_t count, const off_t offset) {
  static const auto real = libcEntry<ssize_t (*)(int, const void *, size_t, off_t)>(sizeof(off_t) > sizeof(long) ? "pwrite64" : "pwrite");
  polyregion::rt_reflect::_rt_reclaim(buffer, count, /*forWrite*/ false);
  return real(fd, buffer, count, offset);
}
#endif

POLYREGION_EXPORT extern "C" void *polyrt_record_aligned_alloc(const size_t alignment, const size_t size) {
  void *p = __RT_ALTERNATIVE(memalign)(alignment, tailPadded(size));
  if (p) polyregion::rt_reflect::_rt_record(p, size, polyregion::rt_reflect::Type::HeapAlignedAlloc);
  return p;
}

static void *recordCXXNew(void *p, const size_t size) {
  if (p) polyregion::rt_reflect::_rt_record(p, size, polyregion::rt_reflect::Type::HeapCXXNew);
  return p;
}

static void *throwingCXXNew(void *p, const size_t size) {
  if (!p) {
#if __cpp_exceptions == 199711
    throw std::bad_alloc{};
#else
    std::abort();
#endif
  }
  return recordCXXNew(p, size);
}

static void releaseCXXNew(void *ptr) {
  if (!ptr) return;
  polyregion::rt_reflect::_rt_release(ptr, polyregion::rt_reflect::Type::HeapCXXDelete);
  __RT_ALTERNATIVE(free)(ptr);
}

static void releaseAlignedCXXNew(void *ptr) {
#if defined(__linux__) || defined(__APPLE__)
  releaseCXXNew(ptr);
#else
  if (!ptr) return;
  polyregion::rt_reflect::_rt_release(ptr, polyregion::rt_reflect::Type::HeapCXXDelete);
  __interposed_aligned_free(ptr);
#endif
}

POLYREGION_EXPORT void *polyrt_record_operator_new(const size_t size) {
  return throwingCXXNew(__RT_ALTERNATIVE(malloc)(tailPadded(size)), size);
}

POLYREGION_EXPORT extern "C" void *polyrt_record_operator_new_nothrow(const size_t size, const void * /*tag*/) {
  return recordCXXNew(__RT_ALTERNATIVE(malloc)(tailPadded(size)), size);
}

POLYREGION_EXPORT extern "C" void *polyrt_record_operator_new_aligned(const size_t size, const size_t alignment) {
  return throwingCXXNew(__RT_ALTERNATIVE(memalign)(alignment, tailPadded(size)), size);
}

POLYREGION_EXPORT extern "C" void *polyrt_record_operator_new_aligned_nothrow(const size_t size, const size_t alignment,
                                                                              const void * /*tag*/) {
  return recordCXXNew(__RT_ALTERNATIVE(memalign)(alignment, tailPadded(size)), size);
}

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete(void *ptr) { releaseCXXNew(ptr); }

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete_sized(void *ptr, size_t /*size*/) { releaseCXXNew(ptr); }

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete_nothrow(void *ptr, const void * /*tag*/) { releaseCXXNew(ptr); }

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete_aligned(void *ptr, size_t /*alignment*/) { releaseAlignedCXXNew(ptr); }

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete_aligned_sized(void *ptr, size_t /*size*/, size_t /*alignment*/) {
  releaseAlignedCXXNew(ptr);
}

POLYREGION_EXPORT extern "C" void polyrt_record_operator_delete_aligned_nothrow(void *ptr, size_t /*alignment*/, const void * /*tag*/) {
  releaseAlignedCXXNew(ptr);
}
