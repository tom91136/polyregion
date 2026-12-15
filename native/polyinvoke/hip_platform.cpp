#include "polyinvoke/hip_platform.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "dl_util.h"
#include "vendor_utils.h"

using namespace polyregion::invoke;
using namespace polyregion::invoke::hip;

static constexpr auto PREFIX = "HIP";

#define CHECKED(f__)                                                                                                                       \
  do {                                                                                                                                     \
    const hipError_t result__ = (f__);                                                                                                     \
    if (result__ != hipSuccess) {                                                                                                          \
      POLYINVOKE_FATAL(PREFIX, "%s (code=%u): %s", hipGetErrorName(result__), result__, hipGetErrorString(result__));                      \
    }                                                                                                                                      \
  } while (0)

std::variant<std::string, std::unique_ptr<Platform>> HipPlatform::create() {
#ifdef _WIN32
  void *lib = dl::open_first({"amdhip64.dll"});
#elif defined(__APPLE__)
  void *lib = nullptr;
#else
  void *lib = dl::open_first({"libamdhip64.so.6", "libamdhip64.so", "/opt/rocm/lib/libamdhip64.so"});
#endif
  if (!lib) return "HIP: failed to open amdhip64 dynamic library, no HIP driver present?";
  hipew_hip_resolve(dl::lookup, lib);
  if (const auto result = hipInit(0); result != hipSuccess) {
    return std::string(hipGetErrorName(result)) + ": " + std::string(hipGetErrorString(result));
  }
  return std::unique_ptr<Platform>(new HipPlatform());
}

HipPlatform::HipPlatform() { POLYINVOKE_TRACE(); }
std::string HipPlatform::name() {
  POLYINVOKE_TRACE();
  return "HIP";
}
std::vector<Property> HipPlatform::properties() {
  POLYINVOKE_TRACE();
  return {};
}
PlatformKind HipPlatform::kind() {
  POLYINVOKE_TRACE();
  return PlatformKind::Managed;
}
ModuleFormat HipDevice::moduleFormat() {
  POLYINVOKE_TRACE();
  return ModuleFormat::HSACO;
}
std::vector<std::unique_ptr<Device>> HipPlatform::enumerate() {
  POLYINVOKE_TRACE();
  int count = 0;
  CHECKED(hipGetDeviceCount(&count));
  std::vector<std::unique_ptr<Device>> devices(count);
  for (int i = 0; i < count; i++)
    devices[i] = std::make_unique<HipDevice>(i);
  return devices;
}

// ---

HipDevice::HipDevice(int ordinal)
    : context(
          [this] {
            POLYINVOKE_TRACE();
            hipCtx_t c;
            CHECKED(hipDevicePrimaryCtxRetain(&c, device));
            CHECKED(hipCtxPushCurrent(c));
            return c;
          },
          [this](auto) {
            POLYINVOKE_TRACE();
            if (device) CHECKED(hipDevicePrimaryCtxRelease(device));
          }),
      store(
          PREFIX,
          [this](auto &&s) {
            POLYINVOKE_TRACE();
            context.touch();
            hipModule_t module;
            CHECKED(hipModuleLoadData(&module, s.data()));
            return module;
          },
          [this](auto &&m, auto &&name, auto) {
            POLYINVOKE_TRACE();
            context.touch();
            hipFunction_t fn;
            CHECKED(hipModuleGetFunction(&fn, m, name.c_str()));
            return fn;
          },
          [&](auto &&m) {
            POLYINVOKE_TRACE();
            CHECKED(hipModuleUnload(m));
          },
          [&](auto &&) { POLYINVOKE_TRACE(); }) {
  POLYINVOKE_TRACE();
  CHECKED(hipDeviceGet(&device, ordinal));
  CHECKED(hipGetDeviceProperties(&props, device));
  deviceName =
      detail::allocateAndTruncate([&](auto &&data, auto &&length) { CHECKED(hipDeviceGetName(data, static_cast<int>(length), device)); });
}

int64_t HipDevice::id() {
  POLYINVOKE_TRACE();
  return device;
}
std::string HipDevice::name() {
  POLYINVOKE_TRACE();
  return deviceName;
}
PhysicalDevice HipDevice::physicalDevice() {
  POLYINVOKE_TRACE();
  // XXX hipDeviceProp_t has no PCI function field; AMD GPUs are always function 0.
  return PhysicalDevice::pci(static_cast<uint32_t>(props.pciDomainID), static_cast<uint8_t>(props.pciBusID),
                             static_cast<uint8_t>(props.pciDeviceID), 0);
}
size_t HipDevice::subgroupSize() { return static_cast<size_t>(props.warpSize); }
size_t HipDevice::maxThreadsPerBlock() { return static_cast<size_t>(props.maxThreadsPerBlock); }
size_t HipDevice::localMemoryBytes() { return props.sharedMemPerBlock; }
size_t HipDevice::globalMemoryBytes() { return props.totalGlobalMem; }
size_t HipDevice::computeUnits() { return static_cast<size_t>(props.multiProcessorCount); }
bool HipDevice::sharedAddressSpace() {
  POLYINVOKE_TRACE();
  return false;
}
PagingMode HipDevice::pagingMode() {
  POLYINVOKE_TRACE();
  if (props.pageableMemoryAccess) return PagingMode::System;
  return props.managedMemory ? PagingMode::Managed : PagingMode::None;
}
bool HipDevice::singleEntryPerModule() {
  POLYINVOKE_TRACE();
  return false;
}
std::vector<Property> HipDevice::properties() {
  // XXX Do not use hipDeviceGetAttribute and hipDeviceAttribute_t. AMD "reordered" the enums in ROCm 5.0
  // See https://docs.amd.com/bundle/ROCm_Release_Notes_v5.0/page/Breaking_Changes.html
  POLYINVOKE_TRACE();
  return {};
}
std::vector<std::string> HipDevice::features() {
  POLYINVOKE_TRACE();
  // XXX Do not use hipDeviceGetAttribute and hipDeviceAttribute_t. AMD "reordered" the enums in ROCm 5.0
  // See https://docs.amd.com/bundle/ROCm_Release_Notes_v5.0/page/Breaking_Changes.html
  std::vector<std::string> out{"hip", "amd", "gfx" + std::to_string(props.gcnArch)};
  if (props.arch.hasDoubles) out.emplace_back("fp64");
  if (props.arch.hasGlobalInt64Atomics) out.emplace_back("int64");
  // XXX No prop field for fp16; gfx9 (Vega) >= have fp16, older parts emulate via fp32
  if (props.gcnArch >= 900) out.emplace_back("fp16");
  out ^= concat(amd::pagingFeatures(pagingMode()));
  return out;
}
void HipDevice::loadModule(const std::string &name, const std::string &image) {
  POLYINVOKE_TRACE();
  // XXX libclc/device-libs are pinned to COv4; COv5+ relocates the hidden kernargs so get_global_id() is off-by-1.
  if (auto cov = amd::amdgcn_code_object_version(image); cov && *cov > 4)
    POLYINVOKE_FATAL(PREFIX,
                     "module `%s` is amdgcn code object v%d but device-libs are COv4; "
                     "recompile with -mcode-object-version=4",
                     name.c_str(), *cov);
  store.loadModule(name, image);
}
bool HipDevice::moduleLoaded(const std::string &name) {
  POLYINVOKE_TRACE();
  return store.moduleLoaded(name);
}
uintptr_t HipDevice::mallocDevice(size_t size, Access) {
  POLYINVOKE_TRACE();
  context.touch();
  if (size == 0) POLYINVOKE_FATAL(PREFIX, "Cannot malloc size of %zu", size);
  hipDeviceptr_t ptr = {};
  CHECKED(hipMalloc(&ptr, size));
  return reinterpret_cast<uintptr_t>(ptr);
}
void HipDevice::freeDevice(uintptr_t ptr) {
  POLYINVOKE_TRACE();
  context.touch();
  CHECKED(hipFree(reinterpret_cast<hipDeviceptr_t>(ptr)));
}
std::optional<void *> HipDevice::mallocShared(size_t size, Access access) {
  POLYINVOKE_TRACE();
  context.touch();
  if (size == 0) POLYINVOKE_FATAL(PREFIX, "Cannot malloc size of %zu", size);
  hipDeviceptr_t ptr = {};
  CHECKED(hipMallocManaged(&ptr, size, hipMemAttachGlobal));
  return reinterpret_cast<void *>(ptr);
}
void HipDevice::freeShared(void *ptr) {
  POLYINVOKE_TRACE();
  context.touch();
  CHECKED(hipFree(reinterpret_cast<hipDeviceptr_t>(ptr)));
}
std::unique_ptr<DeviceQueue> HipDevice::createQueue(const std::chrono::duration<int64_t> &timeout) {
  POLYINVOKE_TRACE();
  context.touch();
  return std::make_unique<HipDeviceQueue>(timeout, store);
}
HipDevice::~HipDevice() { POLYINVOKE_TRACE(); }

// ---

const char *HipApi::prefix() { return PREFIX; }
void HipApi::check(const hipError_t result) {
  if (result != hipSuccess) POLYINVOKE_FATAL(PREFIX, "%s (code=%u): %s", hipGetErrorName(result), result, hipGetErrorString(result));
}
void HipApi::streamAddCallback(hipStream_t stream, void (*callback)(hipStream_t, hipError_t, void *), void *data) {
  CHECKED(hipStreamAddCallback(stream, callback, data, 0));
}
void HipApi::streamSynchronize(const hipStream_t stream) { CHECKED(hipStreamSynchronize(stream)); }
void HipApi::memcpyDtoDAsync(const uintptr_t dst, const uintptr_t src, const size_t size, const hipStream_t stream) {
  CHECKED(hipMemcpyDtoDAsync(reinterpret_cast<hipDeviceptr_t>(dst), reinterpret_cast<hipDeviceptr_t>(src), size, stream));
}
void HipApi::memcpyHtoDAsync(const uintptr_t dst, const void *src, const size_t size, const hipStream_t stream) {
  CHECKED(hipMemcpyHtoDAsync(reinterpret_cast<hipDeviceptr_t>(dst), const_cast<void *>(src), size, stream));
}
void HipApi::memcpyDtoHAsync(void *dst, const uintptr_t src, const size_t size, const hipStream_t stream) {
  CHECKED(hipMemcpyDtoHAsync(dst, reinterpret_cast<hipDeviceptr_t>(src), size, stream));
}
void HipApi::launch(const hipFunction_t fn, const Dim3 grid, const Dim3 block, const size_t sharedMem, const hipStream_t stream,
                    void *const *args) {
  CHECKED(hipModuleLaunchKernel(fn,                        //
                                grid.x, grid.y, grid.z,    //
                                block.x, block.y, block.z, //
                                sharedMem,                 //
                                stream, const_cast<void **>(args), nullptr));
}

HipDeviceQueue::HipDeviceQueue(const std::chrono::duration<int64_t> &timeout, decltype(store) store)
    : StreamDeviceQueue(timeout), store(store) {
  POLYINVOKE_TRACE();
  CHECKED(hipStreamCreate(&stream));
}
HipDeviceQueue::~HipDeviceQueue() {
  POLYINVOKE_TRACE();
  const auto result = hipStreamDestroy(stream);
  if (result == hipError_t::hipErrorContextIsDestroyed) return;
  CHECKED(result);
}
void HipDeviceQueue::waitStream() {
  const auto result = details::pollStreamUntil(
      std::chrono::steady_clock::now() + timeout, [&] { return hipStreamQuery(stream); }, [] { return std::chrono::steady_clock::now(); },
      [] { std::this_thread::sleep_for(std::chrono::milliseconds(1)); });
  if (!result) {
    const auto timeoutMillis = std::chrono::duration_cast<std::chrono::milliseconds>(timeout).count();
    POLYINVOKE_FATAL(PREFIX, "Stream did not complete within %lld ms", static_cast<long long>(timeoutMillis));
  }
  CHECKED(*result);
}
void HipDeviceQueue::afterCopy() {
  // XXX hipStreamAddCallback can fire before a pageable async copy is host-visible; sync so a caller
  // waiting on the callback doesn't read stale data.
  waitStream();
}
void HipDeviceQueue::afterLaunch() {
// XXX HIP is available on Win32 but submitting hangs unless we "touch" the stream to get to dispatch...
#ifdef _WIN32
  hipStreamQuery(stream);
#endif
  waitStream();
}
void HipDeviceQueue::waitBlocking() { waitStream(); }
HipApi::Function HipDeviceQueue::resolveFunction(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types) {
  return store.resolveFunction(moduleName, symbol, types);
}

#undef CHECKED
