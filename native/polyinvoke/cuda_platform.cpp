#include "polyinvoke/cuda_platform.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "dl_util.h"

using namespace polyregion::invoke;
using namespace polyregion::invoke::cuda;

static constexpr auto PREFIX = "CUDA";

#define CHECKED(f__)                                                                                                                       \
  do {                                                                                                                                     \
    const CUresult result__ = (f__);                                                                                                       \
    if (result__ != CUDA_SUCCESS && result__ != CUDA_ERROR_DEINITIALIZED) {                                                                \
      const char *name__ = "(unknown)", *desc__ = "(unknown)";                                                                             \
      cuGetErrorName(result__, &name__);                                                                                                   \
      cuGetErrorString(result__, &desc__);                                                                                                 \
      POLYINVOKE_FATAL(PREFIX, "%s (code=%u): %s; callsite: `%s`", name__, result__, desc__, #f__);                                        \
    }                                                                                                                                      \
  } while (0)

#define CHECKED_EXTRA(f__, fmt__, ...)                                                                                                     \
  do {                                                                                                                                     \
    const CUresult result__ = (f__);                                                                                                       \
    if (result__ != CUDA_SUCCESS && result__ != CUDA_ERROR_DEINITIALIZED) {                                                                \
      const char *name__ = "(unknown)", *desc__ = "(unknown)";                                                                             \
      cuGetErrorName(result__, &name__);                                                                                                   \
      cuGetErrorString(result__, &desc__);                                                                                                 \
      POLYINVOKE_FATAL(PREFIX, "%s (code=%u) %s; callsite: `" fmt__ "`", name__, result__, desc__, __VA_ARGS__);                           \
    }                                                                                                                                      \
  } while (0)

std::variant<std::string, std::unique_ptr<Platform>> CudaPlatform::create() {
#ifdef _WIN32
  void *lib = dl::open_first({"nvcuda.dll"});
#elif defined(__APPLE__)
  void *lib = dl::open_first({"/usr/local/cuda/lib/libcuda.dylib"});
#else
  void *lib = dl::open_first({"libcuda.so.1", "libcuda.so"});
#endif
  if (!lib) return "CUDA: failed to open libcuda dynamic library, no CUDA driver present?";
  cuew_cuda_resolve(dl::lookup, lib);
#ifdef _WIN32
  if (!cuMemAllocHost) cuMemAllocHost = reinterpret_cast<decltype(cuMemAllocHost)>(dl::lookup(lib, "cuMemAllocHost"));
#endif
  if (const auto result = cuInit(0); result != CUDA_SUCCESS) {
    auto name = "(unknown)", desc = "(unknown)";
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &desc);
    return std::string(name) + ": " + std::string(desc);
  }
  return std::unique_ptr<Platform>(new CudaPlatform());
}

CudaPlatform::CudaPlatform() { POLYINVOKE_TRACE(); }
std::string CudaPlatform::name() {
  POLYINVOKE_TRACE();
  return "CUDA";
}
std::vector<Property> CudaPlatform::properties() {
  POLYINVOKE_TRACE();
  return {};
}
PlatformKind CudaPlatform::kind() {
  POLYINVOKE_TRACE();
  return PlatformKind::Managed;
}
ModuleFormat CudaDevice::moduleFormat() {
  POLYINVOKE_TRACE();
  return ModuleFormat::PTX;
}
std::vector<std::unique_ptr<Device>> CudaPlatform::enumerate() {
  POLYINVOKE_TRACE();
  int count = 0;
  CHECKED(cuDeviceGetCount(&count));
  std::vector<std::unique_ptr<Device>> devices(count);
  for (int i = 0; i < count; i++)
    devices[i] = std::make_unique<CudaDevice>(i);
  return devices;
}

// ---

namespace {
void makeCurrent(CUcontext context) {
  if (cuCtxGetCurrent && cuCtxSetCurrent) {
    CUcontext current = nullptr;
    CHECKED(cuCtxGetCurrent(&current));
    if (current != context) CHECKED(cuCtxSetCurrent(context));
    return;
  }
  thread_local CUcontext pushed = nullptr;
  if (pushed == context) return;
  CHECKED(cuCtxPushCurrent(context));
  pushed = context;
}
} // namespace

CudaDevice::CudaDevice(int ordinal)
    : context(
          [this] {
            POLYINVOKE_TRACE();
            CUcontext c = nullptr;
            CHECKED(cuDevicePrimaryCtxRetain(&c, device));
            makeCurrent(c);
            return c;
          },
          [this](auto) {
            POLYINVOKE_TRACE();
            if (device) CHECKED(cuDevicePrimaryCtxRelease(device));
          }),
      store(
          PREFIX,
          [this](auto &&s) {
            POLYINVOKE_TRACE();
            makeCurrent(*context);
            CUmodule module = nullptr;
            CHECKED(cuModuleLoadData(&module, s.data()));
            return module;
          },
          [this](auto &&m, auto &&name, auto) {
            POLYINVOKE_TRACE();
            makeCurrent(*context);
            CUfunction fn = nullptr;
            CHECKED_EXTRA(cuModuleGetFunction(&fn, m, name.c_str()), //
                          "cuModuleGetFunction(module=%p, name=%s)", static_cast<void *>(m), name.c_str());
            return fn;
          },
          [&](auto &&m) {
            POLYINVOKE_TRACE();
            CHECKED(cuModuleUnload(m));
          },
          [&](auto &&) { POLYINVOKE_TRACE(); }) {
  POLYINVOKE_TRACE();
  CHECKED(cuDeviceGet(&device, ordinal));
  deviceName =
      detail::allocateAndTruncate([&](auto &&data, auto &&length) { CHECKED(cuDeviceGetName(data, static_cast<int>(length), device)); });
}

int64_t CudaDevice::id() {
  POLYINVOKE_TRACE();
  return device;
}
std::string CudaDevice::name() {
  POLYINVOKE_TRACE();
  return deviceName;
}
PhysicalDevice CudaDevice::physicalDevice() {
  POLYINVOKE_TRACE();
  int domain = 0, bus = 0, slot = 0;
  CHECKED(cuDeviceGetAttribute(&domain, CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID, device));
  CHECKED(cuDeviceGetAttribute(&bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, device));
  CHECKED(cuDeviceGetAttribute(&slot, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, device));
  return PhysicalDevice::pci(static_cast<uint32_t>(domain), static_cast<uint8_t>(bus), static_cast<uint8_t>(slot), 0);
}
size_t CudaDevice::subgroupSize() {
  int size = 1;
  CHECKED(cuDeviceGetAttribute(&size, CU_DEVICE_ATTRIBUTE_WARP_SIZE, device));
  return static_cast<size_t>(size);
}
size_t CudaDevice::maxThreadsPerBlock() {
  int size = 0;
  CHECKED(cuDeviceGetAttribute(&size, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, device));
  return static_cast<size_t>(size);
}
size_t CudaDevice::localMemoryBytes() {
  int size = 0;
  CHECKED(cuDeviceGetAttribute(&size, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device));
  return static_cast<size_t>(size);
}
size_t CudaDevice::globalMemoryBytes() {
  size_t size = 0;
  CHECKED(cuDeviceTotalMem(&size, device));
  return size;
}
size_t CudaDevice::computeUnits() {
  int count = 0;
  CHECKED(cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
  return static_cast<size_t>(count);
}
uint32_t CudaDevice::cudaArchitectureMajor() {
  int value = 0;
  CHECKED(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
  return static_cast<uint32_t>(value);
}
uint32_t CudaDevice::cudaArchitectureMinor() {
  int value = 0;
  CHECKED(cuDeviceGetAttribute(&value, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
  return static_cast<uint32_t>(value);
}
bool CudaDevice::sharedAddressSpace() {
  POLYINVOKE_TRACE();
  return false;
}
PagingMode CudaDevice::pagingMode() {
  POLYINVOKE_TRACE();
  int pageable = 0;
  cuDeviceGetAttribute(&pageable, CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS, device);
  if (pageable) return PagingMode::System;
  int managed = 0;
  cuDeviceGetAttribute(&managed, CU_DEVICE_ATTRIBUTE_MANAGED_MEMORY, device);
  return managed ? PagingMode::Managed : PagingMode::None;
}
bool CudaDevice::singleEntryPerModule() {
  POLYINVOKE_TRACE();
  return false;
}
std::vector<Property> CudaDevice::properties() {
  POLYINVOKE_TRACE();
  return {};
}
std::vector<std::string> CudaDevice::features() {
  POLYINVOKE_TRACE();
  const uint32_t ccMajor = cudaArchitectureMajor(), ccMinor = cudaArchitectureMinor();
  std::vector<std::string> out{"cuda", "nvidia", "sm_" + std::to_string((ccMajor * 10) + ccMinor), "fp64", "int64"};
  if (ccMajor > 5 || (ccMajor == 5 && ccMinor >= 3)) out.emplace_back("fp16");
  const auto paging = pagingMode();
  out.emplace_back(pagingFeature(paging));
  if (paging == PagingMode::System) out.emplace_back("hmm");
  return out;
}
void CudaDevice::loadModule(const std::string &name, const std::string &image) {
  POLYINVOKE_TRACE();
  store.loadModule(name, image);
}
bool CudaDevice::moduleLoaded(const std::string &name) {
  POLYINVOKE_TRACE();
  return store.moduleLoaded(name);
}
uintptr_t CudaDevice::mallocDevice(size_t size, Access) {
  POLYINVOKE_TRACE();
  makeCurrent(*context);
  if (size == 0) POLYINVOKE_FATAL(PREFIX, "Cannot malloc size of %zu", size);
  CUdeviceptr ptr = {};
  CHECKED(cuMemAlloc(&ptr, size));
  return ptr;
}
void CudaDevice::freeDevice(uintptr_t ptr) {
  POLYINVOKE_TRACE();
  makeCurrent(*context);
  CHECKED(cuMemFree(ptr));
}
std::optional<void *> CudaDevice::mallocShared(size_t size, Access access) {
  POLYINVOKE_TRACE();
  makeCurrent(*context);
  if (size == 0) POLYINVOKE_FATAL(PREFIX, "Cannot malloc size of %zu", size);
#ifdef _WIN32
  // XXX WDDM: cuMemAllocManaged + sync is not sufficient for safe CPU read-back (pages fault
  // with STATUS_IN_PAGE_ERROR). Use pinned host memory which is permanently mapped on both
  // sides via UVA.
  void *ptr = nullptr;
  const CUresult result = cuMemAllocHost(&ptr, size);
  if (result == CUDA_ERROR_NOT_FOUND) return std::nullopt;
  CHECKED(result);
  return ptr;
#else
  CUdeviceptr ptr = {};
  CHECKED(cuMemAllocManaged(&ptr, size, CU_MEM_ATTACH_GLOBAL));
  return reinterpret_cast<void *>(ptr);
#endif
}
void CudaDevice::freeShared(void *ptr) {
  POLYINVOKE_TRACE();
  makeCurrent(*context);
#ifdef _WIN32
  CHECKED(cuMemFreeHost(ptr));
#else
  CHECKED(cuMemFree(reinterpret_cast<CUdeviceptr>(ptr)));
#endif
}
std::unique_ptr<DeviceQueue> CudaDevice::createQueue(const std::chrono::duration<int64_t> &timeout) {
  POLYINVOKE_TRACE();
  makeCurrent(*context);
  return std::make_unique<CudaDeviceQueue>(timeout, *context, store);
}
CudaDevice::~CudaDevice() { POLYINVOKE_TRACE(); }

// ---

const char *CudaApi::prefix() { return PREFIX; }
void CudaApi::check(const CUresult result) {
  if (result != CUDA_SUCCESS && result != CUDA_ERROR_DEINITIALIZED) {
    const char *name = "(unknown)", *desc = "(unknown)";
    cuGetErrorName(result, &name);
    cuGetErrorString(result, &desc);
    POLYINVOKE_FATAL(PREFIX, "%s (code=%u): %s", name, result, desc);
  }
}
void CudaApi::streamAddCallback(CUstream stream, void (*callback)(CUstream, CUresult, void *), void *data) {
  // FIXME cuLaunchHostFunc does not retain errors from previous launches, use the deprecated cuStreamAddCallback
  //  for now. See https://stackoverflow.com/a/58173486
  CHECKED(cuStreamAddCallback(stream, callback, data, 0));
}
void CudaApi::streamSynchronize(const CUstream stream) { CHECKED(cuStreamSynchronize(stream)); }
void CudaApi::contextSynchronize() { CHECKED(cuCtxSynchronize()); }
void CudaApi::memcpyDtoDAsync(const uintptr_t dst, const uintptr_t src, const size_t size, const CUstream stream) {
  CHECKED(cuMemcpyDtoDAsync(dst, src, size, stream));
}
void CudaApi::memcpyHtoDAsync(const uintptr_t dst, const void *src, const size_t size, const CUstream stream) {
  CHECKED(cuMemcpyHtoDAsync(dst, src, size, stream));
}
void CudaApi::memcpyDtoHAsync(void *dst, const uintptr_t src, const size_t size, const CUstream stream) {
  CHECKED(cuMemcpyDtoHAsync(dst, src, size, stream));
}
void CudaApi::launch(const CUfunction fn, const Dim3 grid, const Dim3 block, const size_t sharedMem, const CUstream stream,
                     void *const *args) {
  CHECKED(cuLaunchKernel(fn,                        //
                         grid.x, grid.y, grid.z,    //
                         block.x, block.y, block.z, //
                         sharedMem,                 //
                         stream, const_cast<void **>(args), nullptr));
}

CudaDeviceQueue::CudaDeviceQueue(const std::chrono::duration<int64_t> &timeout, CUcontext context, decltype(store) store)
    : StreamDeviceQueue(timeout), context(context), store(store) {
  POLYINVOKE_TRACE();
  prepare();
  CHECKED(cuStreamCreate(&stream, CU_STREAM_DEFAULT));
}
CudaDeviceQueue::~CudaDeviceQueue() {
  POLYINVOKE_TRACE();
  prepare();
  CHECKED(cuStreamDestroy(stream));
}
void CudaDeviceQueue::prepare() { makeCurrent(context); }
CudaApi::Function CudaDeviceQueue::resolveFunction(const std::string &moduleName, const std::string &symbol,
                                                   const std::vector<Type> &types) {
  return store.resolveFunction(moduleName, symbol, types);
}
void CudaDeviceQueue::waitBlocking() {
  CudaApi::streamSynchronize(stream);
#ifdef _WIN32
  // XXX WDDM: host read-back of managed memory needs cuCtxSynchronize; stream sync alone
  // leaves pages un-migrated and faults with STATUS_IN_PAGE_ERROR.
  CudaApi::contextSynchronize();
#endif
}

#undef CHECKED
