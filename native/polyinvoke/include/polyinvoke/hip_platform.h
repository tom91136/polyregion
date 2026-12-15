#pragma once

#include <chrono>
#include <optional>

#include "polyregion/compat.h"

#include "hipew.h"
#include "runtime.h"
#include "stream_queue.h"

namespace polyregion::invoke::hip {

class POLYREGION_EXPORT HipPlatform final : public Platform {
  POLYREGION_EXPORT explicit HipPlatform();

public:
  POLYREGION_EXPORT static std::variant<std::string, std::unique_ptr<Platform>> create();
  POLYREGION_EXPORT ~HipPlatform() override = default;
  POLYREGION_EXPORT std::string name() override;
  POLYREGION_EXPORT std::vector<Property> properties() override;
  POLYREGION_EXPORT PlatformKind kind() override;
  POLYREGION_EXPORT std::vector<std::unique_ptr<Device>> enumerate() override;
};

namespace details {
using HipModuleStore = detail::ModuleStore<hipModule_t, hipFunction_t>;

template <typename Query, typename Now, typename Pause>
std::optional<hipError_t> pollStreamUntil(const std::chrono::steady_clock::time_point deadline, Query query, Now now, Pause pause) {
  for (;;) {
    const auto result = query();
    if (result != hipErrorNotReady) return result;
    if (now() >= deadline) return {};
    pause();
  }
}
} // namespace details

class POLYREGION_EXPORT HipDevice final : public Device {

  hipDevice_t device = {};
  detail::LazyDroppable<hipCtx_t> context;
  std::string deviceName;
  hipDeviceProp_t props = {};
  details::HipModuleStore store; // store needs to be dropped before dropping device

public:
  explicit HipDevice(int ordinal);
  ~HipDevice() override;
  POLYREGION_EXPORT int64_t id() override;
  POLYREGION_EXPORT std::string name() override;
  POLYREGION_EXPORT PhysicalDevice physicalDevice() override;
  POLYREGION_EXPORT ModuleFormat moduleFormat() override;
  POLYREGION_EXPORT bool sharedAddressSpace() override;
  POLYREGION_EXPORT PagingMode pagingMode() override;
  POLYREGION_EXPORT bool singleEntryPerModule() override;
  POLYREGION_EXPORT std::vector<Property> properties() override;
  POLYREGION_EXPORT std::vector<std::string> features() override;
  POLYREGION_EXPORT void loadModule(const std::string &name, const std::string &image) override;
  POLYREGION_EXPORT bool moduleLoaded(const std::string &name) override;
  POLYREGION_EXPORT uintptr_t mallocDevice(size_t size, Access access) override;
  POLYREGION_EXPORT void freeDevice(uintptr_t ptr) override;
  POLYREGION_EXPORT std::optional<void *> mallocShared(size_t size, Access access) override;
  POLYREGION_EXPORT void freeShared(void *ptr) override;
  POLYREGION_EXPORT std::unique_ptr<DeviceQueue> createQueue(const std::chrono::duration<int64_t> &timeout) override;
  POLYREGION_EXPORT size_t maxThreadsPerBlock() override;
  POLYREGION_EXPORT size_t subgroupSize() override;
  POLYREGION_EXPORT size_t localMemoryBytes() override;
  POLYREGION_EXPORT size_t globalMemoryBytes() override;
  POLYREGION_EXPORT size_t computeUnits() override;
};

struct HipApi {
  using Stream = hipStream_t;
  using Function = hipFunction_t;
  using Error = hipError_t;
  static const char *prefix();
  static void check(Error);
  static void streamAddCallback(Stream, void (*)(Stream, Error, void *), void *);
  static void streamSynchronize(Stream);
  static void memcpyDtoDAsync(uintptr_t dst, uintptr_t src, size_t size, Stream);
  static void memcpyHtoDAsync(uintptr_t dst, const void *src, size_t size, Stream);
  static void memcpyDtoHAsync(void *dst, uintptr_t src, size_t size, Stream);
  static void launch(Function, Dim3 grid, Dim3 block, size_t sharedMem, Stream, void *const *args);
};

class POLYREGION_EXPORT HipDeviceQueue final : public StreamDeviceQueue<HipApi> {

  details::HipModuleStore &store;

  void waitStream();

protected:
  Function resolveFunction(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types) override;
  void afterCopy() override;
  void afterLaunch() override;
  void waitBlocking() override;

public:
  POLYREGION_EXPORT explicit HipDeviceQueue(const std::chrono::duration<int64_t> &timeout, decltype(store) store);
  POLYREGION_EXPORT ~HipDeviceQueue() override;
};

} // namespace polyregion::invoke::hip
