#include "polyinvoke/vulkan_platform.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "aspartame/all.hpp"
#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyinvoke/spirv.h"

#include "dl_util.h"

#ifndef _MSC_VER
  #pragma clang diagnostic push
  #pragma clang diagnostic ignored "-Wcast-align"
  #pragma clang diagnostic ignored "-Wmissing-field-initializers"
#endif

#define VMA_IMPLEMENTATION
#include "vendor_utils.h"
#include "vk_mem_alloc.h"

#ifndef _MSC_VER
  #pragma clang diagnostic pop // -Wno-everything
#endif

using namespace aspartame;
using namespace polyregion::invoke;
using namespace polyregion::invoke::vulkan;

static constexpr const char *PREFIX = "Vulkan";

static size_t hostSize(const vk::DeviceSize size) {
  return static_cast<size_t>(std::min<vk::DeviceSize>(size, std::numeric_limits<size_t>::max()));
}

VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

static std::vector<const char *> commonExtensions = {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME};

#ifndef NDEBUG
static std::vector<const char *> extraLayers = {
    "VK_LAYER_KHRONOS_validation" //
};
static std::vector<const char *> extraExtensions = {
    VK_EXT_DEBUG_REPORT_EXTENSION_NAME, //
};
#else
static std::vector<const char *> extraLayers = {};
static std::vector<const char *> extraExtensions = {};
#endif

// SPIR-V 1.4 (the LLVM backend's GLCompute default) needs a Vulkan >= 1.2 app; lavapipe silently runs
// a no-op shader otherwise (writes never land), so declare 1.2 to stay in-spec everywhere
static vk::ApplicationInfo AppInfo(__FILE__, 1, nullptr, 0, VK_API_VERSION_1_2);

static vk::raii::Instance createInstance(std::vector<const char *> &extensions, //
                                         std::vector<const char *> &layers,     //
                                         const vk::raii::Context &ctx) {

  const auto insertSupported = [](const auto &from, auto &to, const auto &available, const auto &f) {
    from | filter([&](const auto &ext) {
      return available ^ exists([&](const auto &avail) { return std::string_view(f(avail)) == ext; });
    }) //
        | append_to(to);
  };

  const auto supportedExtensions = ctx.enumerateInstanceExtensionProperties();
  const auto supportedLayers = ctx.enumerateInstanceLayerProperties();
  insertSupported(commonExtensions, extensions, supportedExtensions, [](const auto &e) { return e.extensionName; });
  insertSupported(extraExtensions, extensions, supportedExtensions, [](const auto &e) { return e.extensionName; });
  insertSupported(extraLayers, layers, supportedLayers, [](const auto &e) { return e.layerName; });

  const vk::InstanceCreateInfo info(vk::InstanceCreateFlags(), &AppInfo, //
                                    layers.size(), layers.data(),        //
                                    extensions.size(), extensions.data() //
  );

  return {ctx, info};
}
std::variant<std::string, std::unique_ptr<Platform>> VulkanPlatform::create() {
  if (const char *vkLib = std::getenv(polyregion::env::PolyinvokeVulkanLib); vkLib && *vkLib && !dl::open_first({vkLib}))
    return fmt::format("Vulkan: failed to open {}", vkLib);
  try {
    return std::unique_ptr<Platform>(new VulkanPlatform());
  } catch (const std::exception &e) {
    return std::string("Vulkan: ") + e.what();
  }
}
VulkanPlatform::VulkanPlatform() : instance(createInstance(extensions, layers, context)) { POLYINVOKE_TRACE(); }
std::string VulkanPlatform::name() {
  POLYINVOKE_TRACE();
  return "Vulkan";
}
std::vector<Property> VulkanPlatform::properties() {
  POLYINVOKE_TRACE();
  return {};
}

PlatformKind VulkanPlatform::kind() {
  POLYINVOKE_TRACE();
  return PlatformKind::Managed;
}
ModuleFormat VulkanDevice::moduleFormat() {
  POLYINVOKE_TRACE();
  return ModuleFormat::SPIRV_GLCompute;
}

template <typename T, typename U, typename F> constexpr static auto transform_idx_if(U &from, F &&f) {
  return from | zip_with_index<T>() | collect(std::forward<F>(f)) | to_vector();
};

std::vector<std::unique_ptr<Device>> VulkanPlatform::enumerate() {
  POLYINVOKE_TRACE();
  std::vector<std::unique_ptr<Device>> devices;
  try {
    for (const vk::raii::PhysicalDevice &dev : instance.enumeratePhysicalDevices()) {
      std::vector<vk::QueueFamilyProperties> queueProps = dev.getQueueFamilyProperties();

      auto computeQueueIds = transform_idx_if<uint32_t>(queueProps, [](const auto &q, const auto &i) {
        return q.queueCount > 0 && q.queueFlags & vk::QueueFlagBits::eCompute ? std::optional{std::pair{i, q.queueCount}} : std::nullopt;
      });

      const auto transferQueueIds = transform_idx_if<uint32_t>(queueProps, [](const auto &q, const auto &i) {
        return q.queueCount > 0 && q.queueFlags & vk::QueueFlagBits::eTransfer ? std::optional{std::pair{i, q.queueCount}} : std::nullopt;
      });

      // VK_QUEUE_COMPUTE_BIT implies VK_QUEUE_TRANSFER_BIT
      if (!computeQueueIds.empty()) {
        // default transfer to the compute queue, then prefer a distinct transfer queue if one exists
        const auto computeQueueId = computeQueueIds[0];
        auto transferQueueId = computeQueueId;
        for (const auto xferId : transferQueueIds)
          if (xferId.first != computeQueueId.first) {
            transferQueueId = xferId;
            break;
          }
        float priority = 1.0F;
        std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
        queueCreateInfos.reserve(2);
        queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags(), computeQueueId.first, 1, &priority);
        if (computeQueueId != transferQueueId)
          queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags(), transferQueueId.first, 1, &priority);
        devices.push_back(std::make_unique<VulkanDevice>(instance, computeQueueId, transferQueueId, dev));
      }
    }
  } catch (const vk::SystemError &) {
    return {};
  }
  return devices;
}

static VmaAllocator createAllocator(const vk::raii::Instance &instance, const vk::raii::PhysicalDevice &dev, const vk::raii::Device &ctx) {
  VmaVulkanFunctions vulkanFunctions = {};
  vulkanFunctions.vkGetInstanceProcAddr = instance.getDispatcher()->vkGetInstanceProcAddr;
  vulkanFunctions.vkGetDeviceProcAddr = instance.getDispatcher()->vkGetDeviceProcAddr;

  VmaAllocatorCreateInfo allocatorCreateInfo = {};
  allocatorCreateInfo.vulkanApiVersion = AppInfo.apiVersion;
  allocatorCreateInfo.physicalDevice = *dev;
  allocatorCreateInfo.device = *ctx;
  allocatorCreateInfo.instance = *instance;
  allocatorCreateInfo.pVulkanFunctions = &vulkanFunctions;
  VmaAllocator allocator;
  vmaCreateAllocator(&allocatorCreateInfo, &allocator);
  return allocator;
}

static vk::raii::Device createDevice(const vk::raii::PhysicalDevice &dev,             //
                                     const std::pair<uint32_t, size_t> &computeQueue, //
                                     const std::pair<uint32_t, size_t> &transferQueue) {
  std::vector<float> computePriorities(computeQueue.second, 1.0F);
  std::vector<float> transferPriorities(transferQueue.second, 1.0F);
  std::vector<vk::DeviceQueueCreateInfo> queueCreateInfos;
  queueCreateInfos.reserve(2);
  queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags(), computeQueue.first, static_cast<uint32_t>(computePriorities.size()),
                                computePriorities.data());
  if (computeQueue.first != transferQueue.first)
    queueCreateInfos.emplace_back(vk::DeviceQueueCreateFlags(), transferQueue.first, static_cast<uint32_t>(transferPriorities.size()),
                                  transferPriorities.data());

  auto features = dev.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceShaderFloat16Int8Features,
                                   vk::PhysicalDevice16BitStorageFeatures, vk::PhysicalDevice8BitStorageFeatures>();
  vk::DeviceCreateInfo info{{}, queueCreateInfos};
  info.pNext = &features.get<vk::PhysicalDeviceFeatures2>();
  return dev.createDevice(info);
}

// ---

polyregion::invoke::vulkan::details::Resolved::Resolved(uint32_t computeQueueId,
                                                        const std::shared_ptr<vk::raii::ShaderModule> &shaderModule, //
                                                        const std::vector<vk::DescriptorSetLayoutBinding> &bindings, //
                                                        const std::vector<vk::DescriptorPoolSize> &sizes,
                                                        const vk::raii::Device &ctx) //
    : shaderModule(shaderModule),                                                    //
      dscLayout(ctx.createDescriptorSetLayout({{}, bindings})),                      //
      dscPool(ctx.createDescriptorPool(
          vk::DescriptorPoolCreateInfo(vk::DescriptorPoolCreateFlags{vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet}, 1, sizes))), //
      dscSet(std::move(ctx.allocateDescriptorSets({*dscPool, *dscLayout})[0])), pipeCache({}),                                           //
      pipeLayout(ctx.createPipelineLayout(vk::PipelineLayoutCreateInfo{vk::PipelineLayoutCreateFlags(), 1, &*dscLayout, 0, nullptr})),

      cmdPool(ctx.createCommandPool({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, computeQueueId})), //
      cmdBuffer(std::move(ctx.allocateCommandBuffers({*cmdPool, vk::CommandBufferLevel::ePrimary, 1})[0]))

{}

VulkanDevice::VulkanDevice(vk::raii::Instance &instance,              //
                           decltype(computeQueueId) computeQueueId,   //
                           decltype(transferQueueId) transferQueueId, //
                           decltype(device) device_)
    : computeQueueId(computeQueueId),   //
      transferQueueId(transferQueueId), //
      device(std::move(device_)),       //
      ctx(createDevice(device, computeQueueId, transferQueueId)), allocator(createAllocator(instance, device, ctx)),
      deviceMaxAllocSize(hostSize(device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceMaintenance3Properties>()
                                      .get<vk::PhysicalDeviceMaintenance3Properties>()
                                      .maxMemoryAllocationSize)),
      deviceMaxWorkGroupInvocations(device.getProperties().limits.maxComputeWorkGroupInvocations),
      lavapipe(std::string(device.getProperties().deviceName.data()).find("llvmpipe") != std::string::npos),
      deviceSubgroupSize(device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceSubgroupProperties>()
                             .get<vk::PhysicalDeviceSubgroupProperties>()
                             .subgroupSize),
      transferCmdPool(std::make_shared<vk::raii::CommandPool>(
          ctx.createCommandPool({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, transferQueueId.first}))), //
      transferCmdBuffer(std::make_shared<vk::raii::CommandBuffer>(
          std::move(ctx.allocateCommandBuffers({**transferCmdPool, vk::CommandBufferLevel::ePrimary, 1})[0]))),
      store(
          PREFIX,
          [this](const auto &s) {
            POLYINVOKE_TRACE();
            auto data = std::vector<uint32_t>((s.size() + 3) / 4, 0);
            std::copy(s.begin(), s.end(), reinterpret_cast<char *>(data.data()));
            const auto module = std::make_shared<vk::raii::ShaderModule>(
                ctx.createShaderModule({vk::ShaderModuleCreateFlags(), sizeof(uint32_t) * data.size(), data.data()}));
            return polyregion::invoke::vulkan::details::LoadedModule{.module = module, .arenaViewStart = spirv::arenaViewStart(data)};
          },
          [this](const auto &m, const auto &name, const auto &types) {
            POLYINVOKE_TRACE();
            std::vector<vk::DescriptorSetLayoutBinding> bindings;
            uint32_t bindingsId = 0;
            size_t storages = 0;
            size_t scalars = 0;
            for (const auto tpe : types) {
              if (tpe == Type::Ptr) {
                bindings.emplace_back(bindingsId++, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute);
                storages++;
              } else if (tpe != Type::Void) scalars++;
            }
            if (scalars != 0) bindings.emplace_back(bindingsId, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eCompute);

            std::vector<vk::DescriptorPoolSize> sizes;
            if (storages != 0) sizes.emplace_back(vk::DescriptorType::eStorageBuffer, storages);
            if (scalars != 0) sizes.emplace_back(vk::DescriptorType::eUniformBuffer, scalars);

            return polyregion::invoke::vulkan::details::Resolved(this->computeQueueId.first, m.module, bindings, sizes, ctx);
          }) {
  POLYINVOKE_TRACE();
}

int64_t VulkanDevice::id() {
  POLYINVOKE_TRACE();
  auto uuid = device.getProperties().pipelineCacheUUID;
  const std::string data(uuid.begin(), uuid.end());
  return int64_t(std::hash<std::string>{}(data));
}
std::string VulkanDevice::name() {
  POLYINVOKE_TRACE();
  return device.getProperties().deviceName;
}
PhysicalDevice VulkanDevice::physicalDevice() {
  POLYINVOKE_TRACE();
  const auto exts = device.enumerateDeviceExtensionProperties();
  const bool hasPci = exts ^ exists([](const auto &e) { return std::strcmp(e.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0; });
  if (hasPci) {
    const auto chain = device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDevicePCIBusInfoPropertiesEXT>();
    const auto &pci = chain.template get<vk::PhysicalDevicePCIBusInfoPropertiesEXT>();
    return PhysicalDevice::pci(pci.pciDomain, static_cast<uint8_t>(pci.pciBus), static_cast<uint8_t>(pci.pciDevice),
                               static_cast<uint8_t>(pci.pciFunction));
  }
  const auto chain = device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>();
  const auto &devUuid = chain.template get<vk::PhysicalDeviceIDProperties>().deviceUUID;
  std::array<uint8_t, 16> uuid{};
  std::memcpy(uuid.data(), devUuid.data(), uuid.size());
  return PhysicalDevice::uuid(uuid);
}
bool VulkanDevice::sharedAddressSpace() {
  POLYINVOKE_TRACE();
  return false;
}
PagingMode VulkanDevice::pagingMode() {
  POLYINVOKE_TRACE();
  return PagingMode::None; // no USM/managed-memory model
}
bool VulkanDevice::singleEntryPerModule() {
  POLYINVOKE_TRACE();
  return true;
}
size_t VulkanDevice::maxThreadsPerBlock() {
  POLYINVOKE_TRACE();
  return deviceMaxWorkGroupInvocations;
}
size_t VulkanDevice::subgroupSize() { return deviceSubgroupSize; }
size_t VulkanDevice::localMemoryBytes() { return device.getProperties().limits.maxComputeSharedMemorySize; }
size_t VulkanDevice::globalMemoryBytes() {
  const auto memory = device.getMemoryProperties();
  size_t total = 0;
  for (uint32_t i = 0; i < memory.memoryHeapCount; ++i)
    if (memory.memoryHeaps[i].flags & vk::MemoryHeapFlagBits::eDeviceLocal) total += memory.memoryHeaps[i].size;
  return total;
}
size_t VulkanDevice::computeUnits() {
  // Vulkan exposes work-group limits but not a portable compute-unit count.
  // Use one as a conservative policy-sizing floor.
  return 1;
}
std::vector<Property> VulkanDevice::properties() {
  POLYINVOKE_TRACE();
  const auto props = device.getProperties();

  const auto apiVersion = props.apiVersion;

  return {
      {"apiVersion", std::to_string(VK_VERSION_MAJOR(apiVersion)) + "." +     //
                         std::to_string(VK_VERSION_MINOR(apiVersion)) + "." + //
                         std::to_string(VK_VERSION_PATCH(apiVersion))},       //
      {"driverVersion", std::to_string(props.driverVersion)},                 //
      {"vendorID", std::to_string(props.vendorID)},                           //
      {"deviceID", std::to_string(props.deviceID)},                           //
      {"deviceType", vk::to_string(props.deviceType)},                        //
      {"deviceName", props.deviceName},                                       //
      {"pipelineCacheUUID", std::to_string(id())},                            //
  };
}
std::vector<std::string> VulkanDevice::features() {
  POLYINVOKE_TRACE();
  std::vector<std::string> out{"vulkan", "spirv_glcompute", normaliseVendor(device.getProperties().deviceName)};
  const auto f2 = device.getFeatures2<vk::PhysicalDeviceFeatures2, vk::PhysicalDeviceShaderFloat16Int8Features,
                                      vk::PhysicalDevice16BitStorageFeatures, vk::PhysicalDevice8BitStorageFeatures>();
  const auto &f = f2.get<vk::PhysicalDeviceFeatures2>().features;
  if (f.shaderFloat64) out.emplace_back("fp64");
  if (f.shaderInt64) out.emplace_back("int64");
  if (f.shaderInt16) out.emplace_back("int16");
  if (f2.get<vk::PhysicalDeviceShaderFloat16Int8Features>().shaderFloat16) out.emplace_back("fp16");
  const auto &f16 = f2.get<vk::PhysicalDevice16BitStorageFeatures>();
  const auto &f8 = f2.get<vk::PhysicalDevice8BitStorageFeatures>();
  if (f16.storageBuffer16BitAccess) out.emplace_back("storage16");
  if (f16.uniformAndStorageBuffer16BitAccess) out.emplace_back("uniform16");
  if (f8.storageBuffer8BitAccess) out.emplace_back("storage8");
  if (f8.uniformAndStorageBuffer8BitAccess) out.emplace_back("uniform8");
  out.emplace_back(fmt::format("paging:{}", magic_enum::enum_name(pagingMode())));
  out.emplace_back(fmt::format("{}:{}", StorageAlignFeature, heapLimits()->alignment));
  // XXX lavapipe's unpredicated SIMD-remainder lanes over-read past buffer/arena ends; pad like the OpenCL path (cl_platform.cpp
  // resolveQuirks)
  if (lavapipe) out.emplace_back(fmt::format("{}:{}", OverReadPadFeature, 4096));
  return out;
}
void VulkanDevice::loadModule(const std::string &name, const std::string &image) {
  POLYINVOKE_TRACE();
  store.loadModule(name, image);
}
bool VulkanDevice::moduleLoaded(const std::string &name) {
  POLYINVOKE_TRACE();
  return store.moduleLoaded(name);
}
std::optional<size_t> VulkanDevice::arenaViewStart(const std::string &name) {
  POLYINVOKE_TRACE();
  const auto *module = store.find(name);
  return module ? module->arenaViewStart : std::nullopt;
}

static polyregion::invoke::vulkan::details::MemObject allocate(VmaAllocator &allocator, size_t size, bool uniform) {
  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = size;
  bufferInfo.usage = (uniform ? VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                     | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  VmaAllocationCreateInfo allocCreateInfo = {};
  allocCreateInfo.usage = VMA_MEMORY_USAGE_AUTO;
  allocCreateInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

  VkBuffer buffer{};
  VmaAllocation allocation{};
  VmaAllocationInfo allocInfo;
  if (const VkResult r = vmaCreateBuffer(allocator, &bufferInfo, &allocCreateInfo, &buffer, &allocation, &allocInfo); r != VK_SUCCESS)
    throw std::runtime_error(fmt::format("{}: vmaCreateBuffer failed for {} bytes (VkResult {}); likely exceeds the device memory or its "
                                         "maxMemoryAllocationSize",
                                         PREFIX, size, static_cast<int>(r)));
  return {.buffer = vk::Buffer(buffer), .allocation = allocation, .mappedData = allocInfo.pMappedData, .size = size};
}

uintptr_t VulkanDevice::mallocDevice(size_t size, Access) {
  POLYINVOKE_TRACE();
  // XXX a buffer past maxMemoryAllocationSize is unaddressable (lavapipe's SSBO byte offset is 32-bit -> reads
  // past ~2GB silently return 0), but the alloc itself does not fail, so check explicitly here.
  // maxStorageBufferRange is not a reliable bound - lavapipe reports 128MB yet binds far larger ranges fine,
  // so the arena binding check uses the reported value even where the driver happens to permit more
  if (size > deviceMaxAllocSize)
    POLYINVOKE_FATAL(PREFIX,
                     "device buffer of %zu bytes exceeds maxMemoryAllocationSize (%zu); the marshalling arena is too large for this device",
                     size, deviceMaxAllocSize);
  return memoryObjects.malloc(size, std::make_shared<polyregion::invoke::vulkan::details::MemObject>(allocate(allocator, size, false)));
}
void VulkanDevice::freeDevice(uintptr_t ptr) {
  POLYINVOKE_TRACE();
  if (auto obj = memoryObjects.query(ptr); obj) {
    if (obj->offset != 0) POLYINVOKE_FATAL(PREFIX, "Illegal free of %" PRIuPTR ", %zu bytes into its allocation", ptr, obj->offset);
    vmaDestroyBuffer(allocator, VkBuffer(obj->value->buffer), obj->value->allocation);
    memoryObjects.erase(ptr);
  } else POLYINVOKE_FATAL(PREFIX, "Illegal memory object: %" PRIuPTR, ptr);
}

std::optional<HeapLimits> VulkanDevice::heapLimits() {
  POLYINVOKE_TRACE();
  const auto props = device.getProperties();
  size_t maxBytes = deviceMaxAllocSize;
  const auto exts = device.enumerateDeviceExtensionProperties();
  if (props.apiVersion >= VK_API_VERSION_1_3
      || exts ^ exists([](const auto &e) { return std::strcmp(e.extensionName, VK_KHR_MAINTENANCE_4_EXTENSION_NAME) == 0; }))
    maxBytes = std::min(maxBytes, hostSize(device.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceMaintenance4Properties>()
                                               .get<vk::PhysicalDeviceMaintenance4Properties>()
                                               .maxBufferSize));
  constexpr size_t widestScalarView = 8, vectorAccess = 16;
  const auto alignment = std::max<vk::DeviceSize>({props.limits.minStorageBufferOffsetAlignment, vectorAccess, widestScalarView});
  return HeapLimits{.maxBytes = maxBytes, .alignment = static_cast<size_t>(alignment)};
}

std::optional<size_t> VulkanDevice::maxStorageBufferRange() {
  POLYINVOKE_TRACE();
  return static_cast<size_t>(device.getProperties().limits.maxStorageBufferRange);
}

uintptr_t VulkanDevice::reserveDevice(size_t maxBytes, size_t committedBytes) {
  POLYINVOKE_TRACE();
  if (const auto limit = heapLimits()->maxBytes; maxBytes > limit)
    throw std::length_error(
        fmt::format("{}: device heap of {} bytes exceeds the device limit of {} bytes (maxMemoryAllocationSize)", PREFIX, maxBytes, limit));
  if (committedBytes == 0 || committedBytes > maxBytes)
    throw std::invalid_argument(fmt::format("{}: committed size {} is outside (0, {}]", PREFIX, committedBytes, maxBytes));
  return memoryObjects.reserve(
      maxBytes, committedBytes,
      std::make_shared<polyregion::invoke::vulkan::details::MemObject>(allocate(allocator, committedBytes, false)));
}

void VulkanDevice::growDevice(uintptr_t handle, size_t committedBytes) {
  POLYINVOKE_TRACE();
  const std::scoped_lock lock(growMutex);
  const auto current = memoryObjects.query(handle);
  const auto reserved = memoryObjects.reservedSize(handle);
  if (!current || !reserved || current->offset != 0)
    throw std::invalid_argument(fmt::format("{}: {} is not a growable allocation", PREFIX, handle));
  if (committedBytes > *reserved)
    throw std::length_error(fmt::format("{}: device heap growth to {} bytes exceeds the limit of {} bytes (maxMemoryAllocationSize)",
                                        PREFIX, committedBytes, *reserved));
  const auto committed = current->remaining;
  if (committedBytes <= committed) return;
  const auto grown = std::make_shared<polyregion::invoke::vulkan::details::MemObject>(allocate(allocator, committedBytes, false));
  try {
    std::memcpy(grown->mappedData, current->value->mappedData, committed);
    vmaFlushAllocation(allocator, grown->allocation, 0, committed);
    memoryObjects.commit(handle, committedBytes, grown);
  } catch (...) {
    vmaDestroyBuffer(allocator, VkBuffer(grown->buffer), grown->allocation);
    throw;
  }
  vmaDestroyBuffer(allocator, VkBuffer(current->value->buffer), current->value->allocation);
}

std::optional<void *> VulkanDevice::mallocShared(size_t size, Access access) {
  POLYINVOKE_TRACE();
  return std::nullopt;
}
void VulkanDevice::freeShared(void *ptr) {
  POLYINVOKE_TRACE();
  POLYINVOKE_FATAL(PREFIX, "Unsupported: %p", ptr);
}

std::unique_ptr<DeviceQueue> VulkanDevice::createQueue(const std::chrono::duration<int64_t> &) {
  POLYINVOKE_TRACE();
  return std::make_unique<VulkanDeviceQueue>(ctx, allocator, //
                                             ctx.getQueue(computeQueueId.first, activeComputeQueues++ % computeQueueId.second),
                                             ctx.getQueue(transferQueueId.first, activeTransferQueues++ % transferQueueId.second), store,
                                             [this](const auto &ptr) -> detail::MemoryObjects<details::VkMemObject>::Resolved {
                                               if (auto mem = memoryObjects.query(ptr); mem) {
                                                 return *mem;
                                               } else POLYINVOKE_FATAL(PREFIX, "Illegal memory object: %" PRIuPTR, ptr);
                                             } //
  );
}
VulkanDevice::~VulkanDevice() {
  POLYINVOKE_TRACE();
  vmaDestroyAllocator(allocator);
}

// ---

VulkanDeviceQueue::VulkanDeviceQueue(decltype(ctx) ctx, decltype(allocator) allocator,
                                     decltype(computeQueue) computeQueue,   //
                                     decltype(transferQueue) transferQueue, //
                                     decltype(store) store,                 //
                                     decltype(queryMemObject) queryMemObject)
    : ctx(ctx), allocator(allocator),                          //
      computeQueue(std::move(computeQueue)),                   //
      transferQueue(std::move(transferQueue)),                 //
      store(store), queryMemObject(std::move(queryMemObject)), //
      callbackQueue(), callbackThread([this] {
        while (true) {
          auto [f, keepGoing] = callbackQueue.pop();
          if (f) (*f)();
          if (!keepGoing) break;
        }
      }) {
  POLYINVOKE_TRACE();
}
VulkanDeviceQueue::~VulkanDeviceQueue() {
  POLYINVOKE_TRACE();
  callbackQueue.terminate();
  if (callbackThread.joinable()) callbackThread.join();
  if (nullObject) vmaDestroyBuffer(allocator, VkBuffer(nullObject->buffer), nullObject->allocation);
}
void VulkanDeviceQueue::enqueueCallback(const MaybeCallback &cb) {
  callbackQueue.push([cb] {
    if (cb) (*cb)();
  });
}
void VulkanDeviceQueue::enqueueDeviceToDeviceAsync(uintptr_t src, size_t srcOffset, uintptr_t dst, size_t dstOffset, size_t size,
                                                   const MaybeCallback &cb) {
  POLYINVOKE_TRACE();
  const auto dstObj = detail::MemoryObjects<details::VkMemObject>::subrange(queryMemObject(dst), dstOffset, size);
  const auto srcObj = detail::MemoryObjects<details::VkMemObject>::subrange(queryMemObject(src), srcOffset, size);
  if (!srcObj) POLYINVOKE_FATAL(PREFIX, "Source range exceeds memory object: %" PRIuPTR "+%zu (%zu bytes)", src, srcOffset, size);
  if (!dstObj) POLYINVOKE_FATAL(PREFIX, "Destination range exceeds memory object: %" PRIuPTR "+%zu (%zu bytes)", dst, dstOffset, size);
  std::memcpy(static_cast<char *>(dstObj->value->mappedData) + dstObj->offset,
              static_cast<char *>(srcObj->value->mappedData) + srcObj->offset, size);
  vmaInvalidateAllocation(allocator, dstObj->value->allocation, dstObj->offset, size);
  if (cb) (*cb)();
}
void VulkanDeviceQueue::enqueueHostToDeviceAsync(const void *src, uintptr_t dst, size_t dstOffset, size_t size, const MaybeCallback &cb) {
  POLYINVOKE_TRACE();
  const auto dstObj = detail::MemoryObjects<details::VkMemObject>::subrange(queryMemObject(dst), dstOffset, size);
  if (!dstObj) POLYINVOKE_FATAL(PREFIX, "Destination range exceeds memory object: %" PRIuPTR "+%zu (%zu bytes)", dst, dstOffset, size);
  std::memcpy(static_cast<char *>(dstObj->value->mappedData) + dstObj->offset, src, size);
  vmaInvalidateAllocation(allocator, dstObj->value->allocation, dstObj->offset, size);
  if (cb) (*cb)();
}
void VulkanDeviceQueue::enqueueDeviceToHostAsync(uintptr_t src, size_t srcOffset, void *dst, size_t size, const MaybeCallback &cb) {
  POLYINVOKE_TRACE();
  const auto srcObj = detail::MemoryObjects<details::VkMemObject>::subrange(queryMemObject(src), srcOffset, size);
  if (!srcObj) POLYINVOKE_FATAL(PREFIX, "Source range exceeds memory object: %" PRIuPTR "+%zu (%zu bytes)", src, srcOffset, size);
  std::memcpy(dst, static_cast<char *>(srcObj->value->mappedData) + srcObj->offset, size);
  vmaInvalidateAllocation(allocator, srcObj->value->allocation, srcObj->offset, size);
  if (cb) (*cb)();
}
void VulkanDeviceQueue::enqueueInvokeAsync(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types,
                                           std::vector<std::byte> argData, const Policy &policy, const MaybeCallback &cb) {
  POLYINVOKE_TRACE();
  if (types.back() != Type::Void)
    POLYINVOKE_FATAL(PREFIX, "Non-void return type not supported: %s", magic_enum::enum_name(types.back()).data());

  // pointers bind as storage descriptors in arg order; scalars share one trailing uniform block
  // (clspv OpenCLCOnVulkan descriptor-set-mapping)
  auto args = detail::argDataAsPointers(types, argData);

  static_assert(byteOfType(Type::Ptr) == sizeof(uintptr_t));
  // the scalar uniform block uses runtime::std140ScalarLayout - the SAME rule codegen pads with, so a
  // strict driver (lavapipe) reads each 64-bit member at its 8-aligned offset; host and device MUST agree
  std::vector<std::pair<vk::DescriptorBufferInfo, vk::DescriptorType>> infos;
  std::vector<size_t> scalarSizes;
  std::vector<const void *> scalarSrcs;
  size_t scratchCount = 0;
  for (size_t i = 0; i < types.size() - 1; ++i) {
    const auto tpe = types[i];
    if (tpe == Type::Scratch) scratchCount++;
    else if (tpe == Type::Ptr) {
      uintptr_t ptr = {};
      std::memcpy(&ptr, args[i], byteOfType(Type::Ptr));
      if (ptr == 0) {
        if (!nullObject) nullObject = std::make_shared<polyregion::invoke::vulkan::details::MemObject>(allocate(allocator, 256, false));
        infos.emplace_back(vk::DescriptorBufferInfo{nullObject->buffer, 0, nullObject->size}, vk::DescriptorType::eStorageBuffer);
        continue;
      }
      const auto obj = queryMemObject(ptr);
      if (obj.remaining == 0) POLYINVOKE_FATAL(PREFIX, "Interior pointer %" PRIuPTR " is at the end of its allocation", ptr);
      infos.emplace_back(vk::DescriptorBufferInfo{obj.value->buffer, obj.offset, obj.remaining}, vk::DescriptorType::eStorageBuffer);
    } else {
      scalarSizes.push_back(byteOfType(tpe));
      scalarSrcs.push_back(args[i]);
    }
  }
  const auto [scalarOffsets, argBufferSize] = polyregion::runtime::std140ScalarLayout(scalarSizes);

  auto argObj = argBufferSize == 0
                    ? nullptr
                    : std::make_shared<polyregion::invoke::vulkan::details::MemObject>(allocate(allocator, argBufferSize, true));
  if (argObj) {
    auto *argBase = static_cast<std::byte *>(argObj->mappedData);
    for (size_t i = 0; i < scalarSizes.size(); ++i)
      std::memcpy(argBase + scalarOffsets[i], scalarSrcs[i], scalarSizes[i]);
    infos.emplace_back(vk::DescriptorBufferInfo{argObj->buffer, 0, argObj->size}, vk::DescriptorType::eUniformBuffer);
  }
  if (scratchCount > 1) POLYINVOKE_FATAL(PREFIX, "Only a single scratch buffer is supported, %zu requested", scratchCount);
  auto &fn = store.resolveFunction(moduleName, symbol, types);
  const auto [local, sharedMem] = policy.local.value_or(std::pair{Dim3{}, 0});
  const auto global = Dim3{policy.global.x, policy.global.y, policy.global.z};
  auto specEntries = std::vector<vk::SpecializationMapEntry>{
      {0, 0 * sizeof(uint32_t), sizeof(uint32_t)},
      {1, 1 * sizeof(uint32_t), sizeof(uint32_t)},
      {2, 2 * sizeof(uint32_t), sizeof(uint32_t)},
  };
  auto specValues = std::vector<uint32_t>{uint32_t(local.x), uint32_t(local.y), uint32_t(local.z)};
  if (scratchCount > 0) {
    specEntries.emplace_back(3, 3 * sizeof(uint32_t), sizeof(uint32_t));
    specValues.emplace_back(uint32_t(sharedMem));
  }

  const vk::SpecializationInfo specInfo(specEntries.size(), specEntries.data(), //
                                        specValues.size() * sizeof(uint32_t), specValues.data());

  auto &cached = fn.pipelines[specValues];
  if (!cached) {
    cached = std::make_shared<vk::raii::Pipeline>(ctx.createComputePipeline( //
        fn.pipeCache,                                                        //
        vk::ComputePipelineCreateInfo(                                       //
            {},                                                              //
            {{}, vk::ShaderStageFlagBits::eCompute, **fn.shaderModule, symbol.c_str(), &specInfo},
            *fn.pipeLayout //
            )              //
        ));
    pipelineCount++;
  }
  const auto pipe = cached;

  const auto writeDsSets = infos                        //
                           | zip_with_index<uint32_t>() //
                           | map([&](const auto &info, const auto &i) {
                               return vk::WriteDescriptorSet(*fn.dscSet, i, 0, 1, info.second, nullptr, &info.first);
                             }) //
                           | to_vector();

  ctx.updateDescriptorSets(writeDsSets, {});

  const auto beginInfo = vk::CommandBufferBeginInfo();
  fn.cmdBuffer.begin(beginInfo);
  fn.cmdBuffer.bindPipeline(vk::PipelineBindPoint::eCompute, **pipe);
  fn.cmdBuffer.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *fn.pipeLayout, 0, *fn.dscSet, {});

  fn.cmdBuffer.dispatch(global.x, global.y, global.z);
  fn.cmdBuffer.end();

  if (cb) {
    auto [key, enqueued] =
        enqueuedStore.store(std::make_shared<polyregion::invoke::vulkan::details::Enqueued>(polyregion::invoke::vulkan::details::Enqueued{
            .pipeline = pipe, .fence = ctx.createFence(vk::FenceCreateInfo()), .argObject = std::move(argObj)}));

    computeQueue.submit(vk::SubmitInfo{{}, {}, *fn.cmdBuffer}, *(enqueued->fence));
    callbackQueue.push([this, &fn, cb, key = key] {
      if (auto enqueued_ = enqueuedStore.find(key); enqueued_) {
        static_cast<void>(ctx.waitForFences({*(*enqueued_)->fence}, true, uint64_t(-1)));
        fn.cmdBuffer.reset();
        fn.cmdPool.reset();
        enqueuedStore.erase(key);
        if (const auto argObj = (*enqueued_)->argObject; argObj) {
          vmaDestroyBuffer(allocator, VkBuffer(argObj->buffer), argObj->allocation);
        }
      }
      (*cb)();
    });
  } else {
    const auto fence = ctx.createFence(vk::FenceCreateInfo());
    computeQueue.submit(vk::SubmitInfo{{}, {}, *fn.cmdBuffer}, *fence);
    static_cast<void>(ctx.waitForFences({*fence}, true, uint64_t(-1)));
    fn.cmdPool.reset();
    if (argObj) {
      vmaDestroyBuffer(allocator, VkBuffer(argObj->buffer), argObj->allocation);
    }
  }
}
void VulkanDeviceQueue::enqueueWaitBlocking() {
  POLYINVOKE_TRACE();
  ctx.waitIdle();
}
bool VulkanDeviceQueue::quiescent() { return enqueuedStore.empty(); }
size_t VulkanDeviceQueue::pipelineCreations() const { return pipelineCount; }
