#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
  #include <sys/types.h>
#endif

#include "polyinvoke/runtime.h"

namespace polyregion::polyrt {

using runtime::KernelBundle;
using runtime::KernelObject;
using runtime::TypeLayout;

using invoke::Access;
using invoke::Device;
using invoke::DeviceQueue;
using invoke::Platform;

using invoke::ModuleFormat;
using invoke::PlatformKind;

struct HeapCounters {
  // NOLINTNEXTLINE(readability-redundant-member-init)
  std::atomic<uint64_t> live{}, committed{}, growths{};
};

class DeviceHeap;
namespace sma {
struct CaptureMarshal;
}

struct ExecutionContext {
  ExecutionContext(Platform *platform, Device *device, DeviceQueue *queue);
  ~ExecutionContext();

  Platform *platform;
  Device *device;
  DeviceQueue *queue;
  std::recursive_mutex transaction;
  std::shared_ptr<std::shared_mutex> arenaMutex = std::make_shared<std::shared_mutex>();
  struct RemoteAllocation {
    size_t bytes;
    bool cleanupPending = false;
  };
  std::map<uintptr_t, RemoteAllocation> remoteAllocations;
  std::vector<std::vector<uintptr_t>> temporaryAllocationScopes;
  std::vector<std::vector<uintptr_t>> ownedAllocationScopes;
  std::vector<std::unordered_map<uintptr_t, size_t>> extentScopes;
  std::vector<uintptr_t> errorBlocks;
  std::mutex marshalMutex;
  std::unique_ptr<sma::CaptureMarshal> marshal;
  std::atomic<sma::CaptureMarshal *> marshalLive{nullptr};

  struct Counters {
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::atomic<uint64_t> launches{}, arenaLaunches{}, arenaWindowMoves{}, d2dCopies{}, d2hCopies{}, waits{}, remoteMallocs{}, d2hBytes{};
  } counters;
  HeapCounters heapCounters;
  std::unique_ptr<DeviceHeap> heap;
  bool heapResolved = false;
  std::atomic<bool> heapActive{false};

  void wait() {
    counters.waits.fetch_add(1, std::memory_order_relaxed);
    queue->enqueueWaitBlocking();
  }
  void settle() {
    if (!queue->quiescent()) wait();
  }
  void copyDeviceToDevice(uintptr_t src, size_t srcOffset, uintptr_t dst, size_t dstOffset, size_t bytes,
                          const invoke::MaybeCallback &cb = {}) {
    counters.d2dCopies.fetch_add(1, std::memory_order_relaxed);
    queue->enqueueDeviceToDeviceAsync(src, srcOffset, dst, dstOffset, bytes, cb);
  }
  void copyHostToDevice(const void *src, uintptr_t dst, size_t dstOffset, size_t bytes, const invoke::MaybeCallback &cb = {}) {
    queue->enqueueHostToDevice(src, dst, dstOffset, bytes, cb);
  }
  void copyDeviceToHost(uintptr_t src, size_t srcOffset, void *dst, size_t bytes, const invoke::MaybeCallback &cb = {}) {
    counters.d2hCopies.fetch_add(1, std::memory_order_relaxed);
    counters.d2hBytes.fetch_add(bytes, std::memory_order_relaxed);
    queue->enqueueDeviceToHostAsync(src, srcOffset, dst, bytes, cb);
  }
};

POLYREGION_RT_PROTECT POLYREGION_EXPORT void settleQueue(DeviceQueue &queue);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void copyToDevice(DeviceQueue &queue, const void *src, uintptr_t dst, size_t dstOffset,
                                                          size_t bytes);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void copyToHost(DeviceQueue &queue, uintptr_t src, size_t srcOffset, void *dst, size_t bytes);

POLYREGION_RT_PROTECT POLYREGION_EXPORT extern std::unique_ptr<Platform> currentPlatform;
POLYREGION_RT_PROTECT POLYREGION_EXPORT extern std::unique_ptr<Device> currentDevice;
POLYREGION_RT_PROTECT POLYREGION_EXPORT extern std::unique_ptr<DeviceQueue> currentQueue;

enum class DebugLevel : uint8_t { None = 0, Info = 1, Debug = 2, Trace = 3 };
enum class DeviceKind : uint8_t { CPU = 0, GPU = 1 };

#if defined(__GNUC__) || defined(__clang__)
  #define POLYREGION_PRINTF_FORMAT(fmt_index, first_arg) __attribute__((format(printf, fmt_index, first_arg)))
#else
  #define POLYREGION_PRINTF_FORMAT(fmt_index, first_arg)
#endif

POLYREGION_RT_PROTECT POLYREGION_EXPORT void initialise();
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool hostFallback();

POLYREGION_RT_PROTECT POLYREGION_EXPORT void ensureRoSegmentsRecorded();
POLYREGION_RT_PROTECT POLYREGION_EXPORT ExecutionContext *currentContext();

// XXX Exits with code 77 (autotools "skipped") so test runners can distinguish "no compatible
// target on this device" from a real wrong-output / crash failure.
[[noreturn]] POLYREGION_RT_PROTECT POLYREGION_EXPORT void noCompatibleKernelExit(const char *site);
[[noreturn]] POLYREGION_RT_PROTECT POLYREGION_EXPORT void skipExit(const char *reason);
POLYREGION_RT_PROTECT POLYREGION_EXPORT DebugLevel debugLevel();
POLYREGION_RT_PROTECT POLYREGION_EXPORT POLYREGION_PRINTF_FORMAT(2, 3) void log(DebugLevel level, const char *fmt, ...);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool loadKernelObject(const char *moduleName, const KernelObject &object,
                                                              const void *capture = nullptr, const TypeLayout *interfaceLayout = nullptr,
                                                              std::string *loadedModuleName = nullptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool loadKernelObject(ExecutionContext &context, const char *moduleName, const KernelObject &object,
                                                              const void *capture = nullptr, const TypeLayout *interfaceLayout = nullptr,
                                                              std::string *loadedModuleName = nullptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT runtime::LoadOutcome loadKernelObjectOutcome(ExecutionContext &context, const char *moduleName,
                                                                                     const KernelObject &object);
namespace sma {
// records a refusal that fails the release of the transaction on this thread; false outside a transaction
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool refuseCapture(const char *site, const char *message) noexcept;
} // namespace sma
} // namespace polyregion::polyrt

#undef POLYREGION_PRINTF_FORMAT

POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_context_acquire_or_throw(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_context_release_or_throw(void *context);
// returns for a host device and aborts with a message for any other: an explicit context never silently runs the host fallback
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_context_fallback(void *context, const char *site);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_record_operator_new(size_t size);

extern "C" {
struct PolyrtStats {
  uint64_t launches, arenaLaunches, arenaWindowMoves, d2dCopies, h2dCopies, d2hCopies, waits, remoteMallocs;
  uint64_t heapBytesLive, heapBytesCommitted, heapGrowths;
  uint64_t remoteAllocationsLive;
  uint64_t h2dBytes, d2hBytes;
  uint64_t mirrorAllocationsLive;
};

// names are truncated to the array size
struct PolyrtPlatformInfo {
  int32_t backend;
  int32_t kind;
  int32_t deviceCount;
  char name[64];
};

struct PolyrtDeviceInfo {
  int32_t backend;
  int32_t platformKind;
  int32_t moduleFormat;
  int32_t deviceKind;
  int32_t cudaArchitectureMajor;
  int32_t cudaArchitectureMinor;
  int32_t systemPaging;
  uint64_t globalMemoryBytes;
  uint64_t computeUnits;
  uint64_t maxStorageBufferRange;
  char name[128];
};

static_assert(sizeof(PolyrtPlatformInfo) == 76 && offsetof(PolyrtPlatformInfo, name) == 12);
static_assert(sizeof(PolyrtDeviceInfo) == 184 && offsetof(PolyrtDeviceInfo, globalMemoryBytes) == 32
              && offsetof(PolyrtDeviceInfo, computeUnits) == 40 && offsetof(PolyrtDeviceInfo, maxStorageBufferRange) == 48
              && offsetof(PolyrtDeviceInfo, name) == 56);

// a handle from polyrt_context_create is freed by polyrt_context_destroy, never polyrt_context_release
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_platform_count(int32_t *count) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_platform_info(int32_t platform, PolyrtPlatformInfo *info) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_device_info(int32_t platform, int32_t device, PolyrtDeviceInfo *info) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_create(int32_t platform, int32_t device, void **context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_destroy(void *context) noexcept;

POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_context_current();
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_stats(void *context, PolyrtStats *stats) noexcept;
// waits for all device work queued on the context before its caller frees device memory
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_wait(void *context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_available(void *context, const char *site) noexcept;
// True means success. A failed status call leaves a thread-local diagnostic until the next status call on that thread.
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_acquire(void *context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_release(void *context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_context_release_failed(void *context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT const char *polyrt_error_message() noexcept;
// true once when the last failed release was a refused capture (a device capability gap, not a bug)
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_take_capture_refusal() noexcept;
[[noreturn]] POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_abort() noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_failed() noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_raise_host_failures(bool enabled) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT size_t polyrt_device_max_threads_per_block(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_max_threads_per_block_u64(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_subgroup_size(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_local_memory_bytes(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_global_memory_bytes(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_compute_units(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_device_shared_address_space(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_cuda_architecture_major(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uint64_t polyrt_device_cuda_architecture_minor(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT polyregion::polyrt::DeviceKind polyrt_device_kind(void *context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_host_malloc(uint64_t bytes);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_host_new(uint64_t bytes) noexcept(false);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_host_free(void *pointer);
// Remote operations return false on error; allocation outputs are zeroed before each attempt.
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_malloc(void *context, size_t bytes, uintptr_t *result) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_temp_malloc(void *context, size_t bytes, uintptr_t *result) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_free(void *context, uintptr_t ptr) noexcept;
// declares that the host pointer spans bytes for launches until the active context transaction ends
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_extent(void *context, uintptr_t ptr, size_t bytes) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_memcpy(void *context, uintptr_t dst, uintptr_t src, size_t bytes,
                                                                  int32_t direction) noexcept;
// completion is called once from an unspecified thread after the copy settles, or inline for an empty copy; it is not
// called when the call returns false
typedef void (*PolyrtCompletion)(void *user);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_memcpy_async(void *context, uintptr_t dst, uintptr_t src, size_t bytes,
                                                                        int32_t direction, PolyrtCompletion completion,
                                                                        void *user) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_device_usm_host_acquire(void *context, void *remote, uint64_t bytes, int32_t mode);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_device_usm_host_release(void *context, void *remote, void *local, uint64_t bytes,
                                                                            int32_t mode);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_device_memset(void *context, void *dst, int32_t value, uint64_t count);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_sync(void *context) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_load(void *context, const char *moduleName, int32_t kind, int32_t format,
                                                                size_t featureCount, const char **features, size_t imageLength,
                                                                const uint8_t *image);
POLYREGION_RT_PROTECT POLYREGION_EXPORT int32_t polyrt_remote_load_outcome(void *context, const char *moduleName, int32_t kind,
                                                                           int32_t format, size_t featureCount, const char **features,
                                                                           size_t imageLength, const uint8_t *image);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_remote_require_loaded(void *context, const char *moduleName, bool loaded);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_remote_fallback(const char *site) noexcept;
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_remote_launch(void *context, const char *moduleName, const char *kernelName,
                                                                  size_t gridX, size_t gridY, size_t gridZ, size_t blockX, size_t blockY,
                                                                  size_t blockZ, size_t localMemBytes, size_t argCount,
                                                                  const uint8_t *argTypes, void *const *argPtrs) noexcept;
// mirror kinds: 0 none, 1 by-value capture copied (and marshalled by its layout when pointer-bearing), 2 pointer to a
// pointer-free host aggregate copied both ways, 3 capture pointer mirrored unless it already addresses device memory
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool
polyrt_remote_launch_marshalled(void *context, const char *moduleName, const char *kernelName, size_t gridX, size_t gridY, size_t gridZ,
                                size_t blockX, size_t blockY, size_t blockZ, size_t localMemBytes, size_t argCount, const uint8_t *argTypes,
                                void *const *argPtrs, const size_t *mirrorSizes, const uint8_t *mirrorKinds,
                                const polyregion::runtime::TypeLayout *const *layouts) noexcept;

POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_map_read(void *origin, ptrdiff_t sizeInBytes, size_t unitInBytes);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_map_write(void *origin, ptrdiff_t sizeInBytes, size_t unitInBytes);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_map_readwrite(void *origin, ptrdiff_t sizeInBytes, size_t unitInBytes);

POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_usm_malloc(size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_usm_aligned_alloc(size_t /*alignment*/, size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_usm_free(void *ptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT bool polyrt_usm_shared(const void *base);

POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_usm_operator_new(size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_usm_operator_delete(void *ptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_usm_operator_delete_sized(void *ptr, size_t size);

POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_record_malloc(size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_record_free(void *ptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_record_aligned_alloc(size_t alignment, size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void *polyrt_record_realloc(void *ptr, size_t size);
POLYREGION_RT_PROTECT POLYREGION_EXPORT size_t polyrt_record_fread(void *buffer, size_t size, size_t count, FILE *stream);
POLYREGION_RT_PROTECT POLYREGION_EXPORT size_t polyrt_record_fwrite(const void *buffer, size_t size, size_t count, FILE *stream);
#ifdef _WIN32
POLYREGION_RT_PROTECT POLYREGION_EXPORT int polyrt_record_read(int fd, void *buffer, unsigned count);
POLYREGION_RT_PROTECT POLYREGION_EXPORT int polyrt_record_write(int fd, const void *buffer, unsigned count);
#else
POLYREGION_RT_PROTECT POLYREGION_EXPORT ssize_t polyrt_record_read(int fd, void *buffer, size_t count);
POLYREGION_RT_PROTECT POLYREGION_EXPORT ssize_t polyrt_record_write(int fd, const void *buffer, size_t count);
POLYREGION_RT_PROTECT POLYREGION_EXPORT ssize_t polyrt_record_pread(int fd, void *buffer, size_t count, off_t offset);
POLYREGION_RT_PROTECT POLYREGION_EXPORT ssize_t polyrt_record_pwrite(int fd, const void *buffer, size_t count, off_t offset);
#endif

POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_record_operator_delete(void *ptr);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_record_operator_delete_sized(void *ptr, size_t size);

POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t polyrt_sma_alloc(const void *local, size_t sizeInBytes, int hostReadOnly);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t polyrt_sma_ensure(const void *local);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t polyrt_sma_ensure_min(const void *local, uint64_t minSize);
POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t polyrt_sma_ensure_deep(const void *local, size_t depth);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_patch(uintptr_t remote, size_t offsetInBytes, uintptr_t value);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_read_alloc(const void *local);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_read_deep(const void *local, size_t depth);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_read_slot(const void *slot);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_visit_clear(void);

POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t polyrt_sma_mirror_graph(const void *root);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void polyrt_sma_read_graph(const void *root);
}
