#pragma once

#include "polyregion/compat.h"

#include "cuew.h"
#include "runtime.h"
#include "stream_queue.h"

namespace polyregion::invoke::cuda {

class POLYREGION_EXPORT CudaPlatform final : public Platform {
  POLYREGION_EXPORT explicit CudaPlatform();

public:
  POLYREGION_EXPORT static std::variant<std::string, std::unique_ptr<Platform>> create();
  POLYREGION_EXPORT ~CudaPlatform() override = default;
  POLYREGION_EXPORT std::string name() override;
  POLYREGION_EXPORT std::vector<Property> properties() override;
  POLYREGION_EXPORT PlatformKind kind() override;
  POLYREGION_EXPORT std::vector<std::unique_ptr<Device>> enumerate() override;
};

namespace details {
using CudaModuleStore = detail::ModuleStore<CUmodule, CUfunction>;
}

class POLYREGION_EXPORT CudaDevice final : public Device {

  CUdevice device = {};
  detail::LazyDroppable<CUcontext> context;
  std::string deviceName;
  details::CudaModuleStore store;

public:
  explicit CudaDevice(int ordinal);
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
  POLYREGION_EXPORT uint32_t cudaArchitectureMajor() override;
  POLYREGION_EXPORT uint32_t cudaArchitectureMinor() override;
  ~CudaDevice() override;
};

struct CudaApi {
  using Stream = CUstream;
  using Function = CUfunction;
  using Error = CUresult;
  static const char *prefix();
  static void check(Error);
  static void streamAddCallback(Stream, void (*)(Stream, Error, void *), void *);
  static void streamSynchronize(Stream);
  static void contextSynchronize();
  static void memcpyDtoDAsync(uintptr_t dst, uintptr_t src, size_t size, Stream);
  static void memcpyHtoDAsync(uintptr_t dst, const void *src, size_t size, Stream);
  static void memcpyDtoHAsync(void *dst, uintptr_t src, size_t size, Stream);
  static void launch(Function, Dim3 grid, Dim3 block, size_t sharedMem, Stream, void *const *args);
};

class POLYREGION_EXPORT CudaDeviceQueue final : public StreamDeviceQueue<CudaApi> {

  CUcontext context;
  details::CudaModuleStore &store;

protected:
  void prepare() override;
  Function resolveFunction(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types) override;
  void waitBlocking() override;

public:
  POLYREGION_EXPORT CudaDeviceQueue(const std::chrono::duration<int64_t> &timeout, CUcontext context, decltype(store) store);
  POLYREGION_EXPORT ~CudaDeviceQueue() override;
};

} // namespace polyregion::invoke::cuda
