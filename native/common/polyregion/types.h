#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "polyregion/conventions.h"
#include "polyregion/enums.h"

#include "export.h"

// NOLINTBEGIN(modernize-use-designated-initializers)

#ifdef __clang__
  #define POLYREGION_RT_PROTECT [[clang::annotate(POLYREFLECT_RT_PROTECT_ANNOTATION)]]
#else
  #define POLYREGION_RT_PROTECT
#endif

namespace polyregion::program_meta {
inline constexpr int64_t VkWorkgroupSizeXValue = 256;
inline constexpr uint64_t HostWorkgroupMemoryBytes = 64 * 1024;
inline constexpr uint64_t HostWorkgroupMaxLanes = 1024;
inline constexpr char HostStaticLocalBytesSuffix[] = "__polyc_static_local_bytes";
inline constexpr char HostAbiSuffix[] = "__polyc_host_abi";
inline constexpr int64_t HostAbiLane = 0;
inline constexpr int64_t HostAbiFlat = 1;
inline constexpr int64_t HostAbiGroup = 2;
inline constexpr char HostTableSymbol[] = "__polyc_host";

// X(name, return type, parameter list) is the runtime function __polyregion_host_<name> that a C image calls through HostTableSymbol
#define POLYREGION_HOST_TABLE(X)                                                                                                           \
  X(thread_global_idx, uint64_t, (void))                                                                                                   \
  X(thread_global_size, uint64_t, (void))                                                                                                  \
  X(local_idx, uint64_t, (void))                                                                                                           \
  X(local_size, uint64_t, (void))                                                                                                          \
  X(group_idx, uint64_t, (void))                                                                                                           \
  X(group_size, uint64_t, (void))                                                                                                          \
  X(group_barrier, void, (void))                                                                                                           \
  X(group_local, void *, (uint64_t))                                                                                                       \
  X(group_state, void *, (uint64_t))

#define POLYREGION_HOST_SYMBOL(name, ret, params) inline constexpr auto host_##name = "__polyregion_host_" #name;
POLYREGION_HOST_TABLE(POLYREGION_HOST_SYMBOL)
#undef POLYREGION_HOST_SYMBOL
} // namespace polyregion::program_meta

namespace polyregion::invoke {

struct POLYREGION_EXPORT PhysicalDevice {
  enum class Scheme : uint8_t { Host = 0, Pci, Uuid, RegistryId, Synthetic };
  Scheme scheme = Scheme::Host;
  std::array<uint8_t, 16> value{};

  [[nodiscard]] bool needsLock() const { return scheme != Scheme::Host; }
  bool operator==(const PhysicalDevice &o) const { return scheme == o.scheme && value == o.value; }
  bool operator!=(const PhysicalDevice &o) const { return !(*this == o); }

  [[nodiscard]] std::string str() const {
    static constexpr char hex[] = "0123456789abcdef";
    std::string uuid;
    for (const auto b : value) {
      uuid += hex[b >> 4];
      uuid += hex[b & 0xF];
    }
    switch (scheme) {
      case Scheme::Host: return "host-" + uuid;
      case Scheme::Pci: return "pci-" + uuid;
      case Scheme::Uuid: return "uuid-" + uuid;
      case Scheme::RegistryId: return "reg-" + uuid;
      case Scheme::Synthetic: return "syn-" + uuid;
    }
    return "unknown-" + uuid;
  }

  static PhysicalDevice host() { return {Scheme::Host, {}}; }
  static PhysicalDevice pci(uint32_t domain, uint8_t bus, uint8_t device, uint8_t function) {
    PhysicalDevice p{Scheme::Pci, {}};
    p.value[0] = static_cast<uint8_t>(domain >> 24);
    p.value[1] = static_cast<uint8_t>(domain >> 16);
    p.value[2] = static_cast<uint8_t>(domain >> 8);
    p.value[3] = static_cast<uint8_t>(domain);
    p.value[4] = bus;
    p.value[5] = device;
    p.value[6] = function;
    return p;
  }
  static PhysicalDevice uuid(const std::array<uint8_t, 16> &u) { return {Scheme::Uuid, u}; }
  static PhysicalDevice registryId(uint64_t id) {
    PhysicalDevice p{Scheme::RegistryId, {}};
    for (int i = 0; i < 8; ++i)
      p.value[i] = static_cast<uint8_t>(id >> (i * 8));
    return p;
  }
  static PhysicalDevice synthetic(Backend backend, int64_t ordinal) {
    PhysicalDevice p{Scheme::Synthetic, {}};
    p.value[0] = static_cast<uint8_t>(backend);
    for (int i = 0; i < 8; ++i)
      p.value[8 + i] = static_cast<uint8_t>(ordinal >> (i * 8));
    return p;
  }
  static PhysicalDevice synthetic(Backend backend, const std::string &name) {
    return synthetic(backend, static_cast<int64_t>(std::hash<std::string>{}(name)));
  }
};

} // namespace polyregion::invoke

namespace polyregion::compiletime {

struct POLYREGION_EXPORT TargetSpec {
  std::string_view canonical;
  std::vector<std::string_view> aliases;
  Target codegen;
  invoke::Backend runtime;
  runtime::ModuleFormat moduleFormat;
  bool sharedAddressSpace;
  std::vector<std::string_view> requiredDeviceFeatures;

  POLYREGION_RT_PROTECT runtime::PlatformKind platformKind() const {
    return runtime == invoke::Backend::RelocatableObject || runtime == invoke::Backend::SharedObject ? runtime::PlatformKind::HostThreaded
                                                                                                     : runtime::PlatformKind::Managed;
  }

  POLYREGION_RT_PROTECT bool operator==(const TargetSpec &other) const { return canonical == other.canonical; }

  POLYREGION_RT_PROTECT static const std::vector<TargetSpec> &registry() {
    using T = Target;
    using B = invoke::Backend;
    using F = runtime::ModuleFormat;
    // clang-format off
    static const std::vector<TargetSpec> r = {
      {"host",            {"native"},                       T::Object_LLVM_HOST,             B::RelocatableObject, F::Object,          true,  {}},
      {"x86_64",          {},                               T::Object_LLVM_x86_64,           B::RelocatableObject, F::Object,          true,  {}},
      {"aarch64",         {"arm64"},                        T::Object_LLVM_AArch64,          B::RelocatableObject, F::Object,          true,  {}},
      {"arm",             {},                               T::Object_LLVM_ARM,              B::RelocatableObject, F::Object,          true,  {}},
      {"cuda",            {"ptx", "nvptx64"},               T::Object_LLVM_NVPTX64,          B::CUDA,              F::PTX,             true,  {}},
      {"hsa",             {"amdgcn", "amdgpu"},             T::Object_LLVM_AMDGCN,           B::HSA,               F::HSACO,           true,  {}},
      {"hip",             {},                               T::Object_LLVM_AMDGCN,           B::HIP,               F::HSACO,           true,  {}},
      {"spirv64_kernel",  {"spirv", "spirv64",
                           "spirv_kernel", "opencl_spirv"}, T::Object_LLVM_SPIRV64_Kernel,   B::OpenCL,            F::SPIRV_Kernel,    false, {"spirv_kernel"}},
      {"spirv32_kernel",  {"spirv32"},                      T::Object_LLVM_SPIRV32_Kernel,   B::OpenCL,            F::SPIRV_Kernel,    false, {"spirv_kernel"}},
      {"level_zero",      {"ze", "levelzero"},              T::Object_LLVM_SPIRV64_Kernel,   B::LevelZero,         F::SPIRV_Kernel,    false, {}},
      {"spirv_glcompute", {"vulkan", "vulkan_spirv"},       T::Object_LLVM_SPIRV_GLCompute,  B::Vulkan,            F::SPIRV_GLCompute, false, {"spirv_glcompute"}},
      {"opencl1_1",       {"opencl"},                       T::Source_C_OpenCL1_1,           B::OpenCL,            F::Source,          false, {"source"}},
      {"opencl2_0",       {},                               T::Source_C_OpenCL2_0,           B::OpenCL,            F::Source,          false, {"source", "generic_address_space", "work_group_collectives"}},
      {"metal1_0",        {"metal"},                        T::Source_C_Metal1_0,            B::Metal,             F::Source,          true,  {}},
      {"c11",             {},                               T::Source_C_C11,                 B::SharedObject,      F::Source,          true,  {}},
    };
    // clang-format on
    return r;
  }

  POLYREGION_RT_PROTECT static const TargetSpec &host() {
    static const TargetSpec spec = *findByName("host");
    return spec;
  }

  POLYREGION_RT_PROTECT static std::optional<TargetSpec> findByCodegen(Target t) {
    for (const auto &s : registry())
      if (s.codegen == t) return s;
    return std::nullopt;
  }

  POLYREGION_RT_PROTECT static std::optional<TargetSpec> findByName(std::string_view name) {
    const auto eq = [](std::string_view a, std::string_view b) {
      if (a.size() != b.size()) return false;
      for (size_t i = 0; i < a.size(); ++i) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = static_cast<char>(x + 32);
        if (y >= 'A' && y <= 'Z') y = static_cast<char>(y + 32);
        if (x != y) return false;
      }
      return true;
    };
    for (const auto &s : registry()) {
      if (eq(s.canonical, name)) return s;
      for (const auto &a : s.aliases)
        if (eq(a, name)) return s;
    }
    return std::nullopt;
  }

  struct ParsedRef;
  POLYREGION_RT_PROTECT static std::optional<ParsedRef> parse(std::string_view input);
};

struct POLYREGION_EXPORT TargetSpec::ParsedRef {
  TargetSpec spec;
  std::string deviceGlob;
};

// `[<compile_target>@<arch> !] <runtime_platform>@<name_glob>` note the compile prefix is optional;
// without `!`  the whole string is the runtime selector
POLYREGION_RT_PROTECT inline std::optional<TargetSpec::ParsedRef> TargetSpec::parse(std::string_view input) {
  const auto bang = input.find('!');
  const auto sel = (bang == std::string_view::npos) ? input : input.substr(bang + 1);
  const auto at = sel.find('@');
  const auto head = (at == std::string_view::npos) ? sel : sel.substr(0, at);
  const auto glob = (at == std::string_view::npos) ? std::string_view{} : sel.substr(at + 1);
  if (auto s = findByName(head)) return ParsedRef{*s, std::string(glob)};
  return std::nullopt;
}

// a SPIR-V kernel's arch names its OpenCL feature level: 1_1 (the default) needs only core features, while 2_0, like
// OpenCL C 2.0 source, relies on the generic address space and work-group collectives, so its images require both
inline constexpr std::array<std::string_view, 2> SpirvKernelLevels{"1_1", "2_0"};
inline constexpr std::array<std::string_view, 2> OpenCL2Features{"generic_address_space", "work_group_collectives"};
POLYREGION_RT_PROTECT inline bool spirvKernelGeneric(std::string_view arch) { return arch == "2_0"; }

POLYREGION_RT_PROTECT inline bool logicalAddressing(const Target target) { return target == Target::Object_LLVM_SPIRV_GLCompute; }

} // namespace polyregion::compiletime

namespace polyregion::runtime {

inline constexpr std::string_view SystemPagingFeature = "paging:system";

inline constexpr std::array<std::string_view, 8> DeviceGatedFeatures{"fp64",      "fp16",     "int64",     "storage8",
                                                                     "storage16", "uniform8", "uniform16", SystemPagingFeature};

POLYREGION_RT_PROTECT inline bool deviceGatedFeature(const std::string_view feature) {
  // NOLINTNEXTLINE(readability-use-anyofallof)
  for (const auto gated : DeviceGatedFeatures)
    if (gated == feature) return true;
  return false;
}

} // namespace polyregion::runtime

namespace polyregion::runtime {

POLYREGION_RT_PROTECT static constexpr size_t byteOfType(Type t) {
  switch (t) {
    case Type::Void: return 0;
    case Type::Bool1: [[fallthrough]];
    case Type::IntU8: [[fallthrough]];
    case Type::IntS8: return 1;
    case Type::IntU16: [[fallthrough]];
    case Type::IntS16: [[fallthrough]];
    case Type::Float16: return 2;
    case Type::IntU32: [[fallthrough]];
    case Type::IntS32: [[fallthrough]];
    case Type::Float32: return 4;
    case Type::IntU64: [[fallthrough]];
    case Type::IntS64: [[fallthrough]];
    case Type::Float64: return 8;
    case Type::Ptr: [[fallthrough]];
    case Type::Scratch: return sizeof(void *);
    default: std::fprintf(stderr, "Unimplemented Type\n"); std::abort();
  }
}

POLYREGION_RT_PROTECT inline void writeSlot(char *dst, const uint64_t value, const size_t width) {
  switch (width) {
    case 1: {
      const auto v = static_cast<uint8_t>(value);
      std::memcpy(dst, &v, sizeof v);
      return;
    }
    case 2: {
      const auto v = static_cast<uint16_t>(value);
      std::memcpy(dst, &v, sizeof v);
      return;
    }
    case 4: {
      const auto v = static_cast<uint32_t>(value);
      std::memcpy(dst, &v, sizeof v);
      return;
    }
    case 8: std::memcpy(dst, &value, sizeof value); return;
    default: std::fprintf(stderr, "Unsupported slot width: %zu\n", width); std::abort();
  }
}

POLYREGION_RT_PROTECT inline uint64_t readSlot(const char *src, const size_t width) {
  switch (width) {
    case 1: {
      uint8_t v{};
      std::memcpy(&v, src, sizeof v);
      return v;
    }
    case 2: {
      uint16_t v{};
      std::memcpy(&v, src, sizeof v);
      return v;
    }
    case 4: {
      uint32_t v{};
      std::memcpy(&v, src, sizeof v);
      return v;
    }
    case 8: {
      uint64_t v{};
      std::memcpy(&v, src, sizeof v);
      return v;
    }
    default: std::fprintf(stderr, "Unsupported slot width: %zu\n", width); std::abort();
  }
}

POLYREGION_RT_PROTECT static std::pair<std::vector<size_t>, size_t> std140ScalarLayout(const std::vector<size_t> &memberSizes) {
  std::vector<size_t> offsets(memberSizes.size());
  size_t off = 0, maxAlign = 1;
  for (size_t i = 0; i < memberSizes.size(); ++i) {
    const size_t a = memberSizes[i] == 0 ? 1 : memberSizes[i];
    off = (off + a - 1) / a * a;
    offsets[i] = off;
    off += memberSizes[i];
    maxAlign = (std::max)(a, maxAlign);
  }
  return {std::move(offsets), (off + maxAlign - 1) / maxAlign * maxAlign};
}

} // namespace polyregion::runtime

namespace polyregion::runtime {

POLYREGION_RT_PROTECT static constexpr runtime::PlatformKind targetPlatformKind(const compiletime::Target &target) {
  switch (target) {
    case compiletime::Target::Object_LLVM_HOST:
    case compiletime::Target::Object_LLVM_x86_64:
    case compiletime::Target::Object_LLVM_AArch64:
    case compiletime::Target::Object_LLVM_ARM:
    case compiletime::Target::Source_C_C11: //
      return runtime::PlatformKind::HostThreaded;
    case compiletime::Target::Object_LLVM_NVPTX64:
    case compiletime::Target::Object_LLVM_AMDGCN:
    case compiletime::Target::Object_LLVM_SPIRV32_Kernel:
    case compiletime::Target::Object_LLVM_SPIRV64_Kernel:
    case compiletime::Target::Object_LLVM_SPIRV_GLCompute:
    case compiletime::Target::Source_C_OpenCL1_1:
    case compiletime::Target::Source_C_OpenCL2_0:
    case compiletime::Target::Source_C_Metal1_0: //
      return runtime::PlatformKind::Managed;
  }
}

POLYREGION_RT_PROTECT static constexpr std::optional<runtime::ModuleFormat> moduleFormatOf(const compiletime::Target &target) {
  switch (target) {
    case compiletime::Target::Object_LLVM_HOST:
    case compiletime::Target::Object_LLVM_x86_64:
    case compiletime::Target::Object_LLVM_AArch64:
    case compiletime::Target::Object_LLVM_ARM: //
      return runtime::ModuleFormat::Object;
    case compiletime::Target::Object_LLVM_NVPTX64: //
      return runtime::ModuleFormat::PTX;
    case compiletime::Target::Object_LLVM_AMDGCN: //
      return runtime::ModuleFormat::HSACO;
    case compiletime::Target::Object_LLVM_SPIRV32_Kernel:
    case compiletime::Target::Object_LLVM_SPIRV64_Kernel: //
      return runtime::ModuleFormat::SPIRV_Kernel;
    case compiletime::Target::Object_LLVM_SPIRV_GLCompute: //
      return runtime::ModuleFormat::SPIRV_GLCompute;
    case compiletime::Target::Source_C_OpenCL1_1:
    case compiletime::Target::Source_C_OpenCL2_0:
    case compiletime::Target::Source_C_Metal1_0:
    case compiletime::Target::Source_C_C11: //
      return runtime::ModuleFormat::Source;
  }
  return {};
}

POLYREGION_RT_PROTECT inline const compiletime::TargetSpec &targetSpecOf(const compiletime::Target &target) {
  const auto &registry = compiletime::TargetSpec::registry();
  const auto found = std::find_if(registry.begin(), registry.end(), [&](const auto &spec) { return spec.codegen == target; });
  if (found == registry.end()) {
    std::fprintf(stderr, "Unimplemented Target\n");
    std::abort();
  }
  return *found;
}

enum class LayoutAttrs : size_t {
  None = /*           */ 0,
  Opaque = /*    */ 1 << 0, // no members are pointers, member types are also opaque
  SelfOpaque = /**/ 1 << 1, // no members are pointers, member types may have pointers
  Primitive = /* */ 1 << 2, // no members
};

template <typename T> POLYREGION_RT_PROTECT constexpr std::underlying_type_t<T> to_underlying(T e) {
  return static_cast<std::underlying_type_t<T>>(e);
}
POLYREGION_RT_PROTECT constexpr LayoutAttrs operator|(const LayoutAttrs l, const LayoutAttrs r) {
  return static_cast<LayoutAttrs>(to_underlying(l) | to_underlying(r));
}
POLYREGION_RT_PROTECT constexpr LayoutAttrs &operator|=(LayoutAttrs &lhs, const LayoutAttrs rhs) {
  lhs = lhs | rhs;
  return lhs;
}
POLYREGION_RT_PROTECT constexpr bool isSet(const LayoutAttrs value, const LayoutAttrs flag) {
  return (to_underlying(value) & to_underlying(flag)) != 0;
}

enum class TagTest : size_t { Eq, Ne, Lt, Ge };

struct TypeLayout;
struct AggregateMember {
  using ResolvePtrSize = size_t (*)(const void *ptr);

  const char *name;
  size_t offsetInBytes, sizeInBytes;
  size_t ptrIndirection;
  size_t componentSize;
  const TypeLayout *type;
  size_t readOnly;
  ResolvePtrSize resolvePtrSizeInBytes;

  POLYREGION_RT_PROTECT size_t elementCount() const;
};

struct TypeLayout {
  const char *name;
  size_t sizeInBytes;
  size_t alignmentInBytes;
  LayoutAttrs attrs;
  size_t memberCount;
  const AggregateMember *members;

  POLYREGION_RT_PROTECT bool pointerFree() const {
    for (size_t i = 0; i < memberCount; ++i)
      if (members[i].ptrIndirection > 0 || (members[i].type && !members[i].type->pointerFree())) return false;
    return true;
  }

  // a union's pointer-bearing members are live when `(load(tagWidthInBytes) & tagMask) <tagTest> tagValue`, the others otherwise
  size_t tagWidthInBytes = 0;
  size_t tagOffsetInBytes = 0;
  size_t tagMask = 0;
  size_t tagValue = 0;
  TagTest tagTest = TagTest::Eq;

  POLYREGION_RT_PROTECT bool memberLive(const AggregateMember &member, const char *self) const {
    if (tagWidthInBytes == 0) return true;
    const size_t tag = readSlot(self + tagOffsetInBytes, tagWidthInBytes) & tagMask;
    const bool pointersLive = tagTest == TagTest::Eq   ? tag == tagValue
                              : tagTest == TagTest::Ne ? tag != tagValue
                              : tagTest == TagTest::Lt ? tag < tagValue
                                                       : tag >= tagValue;
    const bool holdsPointers = member.ptrIndirection > 0 || (member.type && !member.type->pointerFree());
    return pointersLive == holdsPointers;
  }

  template <typename T> POLYREGION_RT_PROTECT static TypeLayout named(const char *name) {
    return {
        .name = name,
        .sizeInBytes = sizeof(T),
        .alignmentInBytes = alignof(T),
        .attrs = LayoutAttrs::None,
        .memberCount = 0,
        .members = {},
    };
  }

  POLYREGION_RT_PROTECT void visualise(std::FILE *fd, const std::function<void(size_t, const AggregateMember &)> &show = {}, //
                                       const size_t level = 0, const size_t offset = 0) const {
    constexpr size_t maxCol = 128;
    constexpr size_t alignColumn = 60; //

    const bool topLevel = level == 0;
    if (topLevel) std::fprintf(fd, "[%*zu]    ╭── ", 3, sizeInBytes);
    else std::fprintf(fd, "╭── [%*zu] ", 3, sizeInBytes);

    std::fprintf(fd, "`%s` (alignment=%zu, members=%zu, attrs={", name, alignmentInBytes, memberCount);
    if (isSet(attrs, LayoutAttrs::Opaque)) std::fprintf(fd, "Opaque ");
    if (isSet(attrs, LayoutAttrs::SelfOpaque)) std::fprintf(fd, "SelfOpaque ");
    if (isSet(attrs, LayoutAttrs::Primitive)) std::fprintf(fd, "Primitive ");
    std::fprintf(fd, "}");
    if (tagWidthInBytes != 0)
      std::fprintf(fd, ", tag=[%zu]@%zu & 0x%zx %s %zu", tagWidthInBytes, tagOffsetInBytes, tagMask,
                   std::array{"==", "!=", "<", ">="}[static_cast<size_t>(tagTest)], tagValue);
    std::fprintf(fd, ") ──\n");

    for (size_t i = 0; i < memberCount; ++i) {
      const auto &m = members[i];
      std::fprintf(fd, "+%3zu~%-3zu │", offset + m.offsetInBytes, offset + m.offsetInBytes + m.sizeInBytes);
      for (size_t l = 0; l < level; ++l)
        std::fprintf(fd, "│");
      if (m.type && m.type->memberCount > 0 && m.ptrIndirection == 0) {
        m.type->visualise(fd, show, level + 1, offset + m.offsetInBytes);
      } else if (m.sizeInBytes == 0) {
        std::fprintf(fd, "[0-width] %s: %s\n", m.name, m.type ? m.type->name : "???");
      } else {
        const size_t nextOffset = i + 1 < memberCount ? members[i + 1].offsetInBytes : sizeInBytes;
        const size_t cols = nextOffset - m.offsetInBytes;
        for (size_t c = 0; c < (std::min)(maxCol, cols); ++c)
          std::fprintf(fd, c < m.sizeInBytes ? "■" : "□");
        if (cols > maxCol) std::fprintf(fd, "...");
        std::fprintf(fd, " %s: %s", m.name, m.type ? m.type->name : "???");
        for (size_t s = 0; s < m.ptrIndirection; ++s)
          std::fprintf(fd, "*");

        std::fprintf(fd, " (%zu bytes) ", m.sizeInBytes);
        if (show && m.type) {
          const size_t currentColumn = 8 + 3 + 1 +                                        // "+%3zu~%-3zu |"
                                       level +                                            // "|"
                                       (std::min)(maxCol, nextOffset - m.offsetInBytes) + // blocks
                                       std::strlen(m.name) + 2 +                          // "name: "
                                       (m.type ? std::strlen(m.type->name) : 3) +         // "type" or "???"
                                       m.ptrIndirection +                                 // '*' pointer indirection
                                       9;                                                 // " (N bytes) "
          std::fprintf(fd, "%*s", static_cast<int>(currentColumn < alignColumn ? alignColumn - currentColumn : 1), "");
          show(offset + m.offsetInBytes, m);
        }
        std::fprintf(fd, "\n");
      }
    }
    if (topLevel) std::fprintf(fd, "         ╰────────\n");
  }

  POLYREGION_RT_PROTECT void print(std::FILE *fd) const {
    fprintf(fd, "TypeLayout{\n");
    fprintf(fd, "    .name = \"%s\",\n", name);
    fprintf(fd, "    .sizeInBytes = %zuULL,\n", sizeInBytes);
    fprintf(fd, "    .alignmentInBytes = %zuULL,\n", alignmentInBytes);
    fprintf(fd, "    .memberCount = %zuULL,\n", memberCount);
    fprintf(fd, "    .members = new AggregateMember[%zu]{\n", memberCount);
    for (size_t i = 0; i < memberCount; ++i) {
      const auto &m = members[i];
      fprintf(fd,
              "        { .name = \"%s\", .offsetInBytes = %zuULL, .sizeInBytes = %zuULL, .ptrIndirection = %zuULL, .componentSize = "
              "%zuULL, .type = (%s), resolver = %p }",
              m.name, m.offsetInBytes, m.sizeInBytes, m.ptrIndirection, m.componentSize, m.type ? m.type->name : "???",
              reinterpret_cast<void *>(m.resolvePtrSizeInBytes));
      if (i + 1 < memberCount) fprintf(fd, ",");
      fprintf(fd, "\n");
    }
    fprintf(fd, "    }\n");
    fprintf(fd, "};\n");
  }
};

POLYREGION_RT_PROTECT inline size_t AggregateMember::elementCount() const {
  if (!type || type->memberCount == 0 || type->sizeInBytes == 0) return 0;
  return sizeInBytes / type->sizeInBytes;
}

struct KernelObject {
  PlatformKind kind;
  ModuleFormat format;
  size_t featureCount;
  const char **features;
  size_t imageLength;
  const unsigned char *image;
  // Deferred JIT payload when imageLength == 0.
  compiletime::Target target;
  const char *arch;
  const char *pipelineSpec; // null selects the default
  compiletime::OptLevel opt;
  size_t programLength;
  const unsigned char *program;
};

using PreludeFn = uintptr_t (*)(void *capture, size_t sizeInBytes);
using PostludeFn = void (*)(void *capture, size_t sizeInBytes);

#define POLYREGION_KERNEL_BUNDLE_FIELDS(X)                                                                                                 \
  X(const char *, moduleName, ModuleName)                                                                                                  \
  X(size_t, objectCount, ObjectCount)                                                                                                      \
  X(const KernelObject *, objects, Objects)                                                                                                \
  X(size_t, structCount, StructCount)                                                                                                      \
  X(const TypeLayout *, structs, Structs)                                                                                                  \
  X(size_t, interfaceLayoutIdx, InterfaceLayoutIdx)                                                                                        \
  X(const char *, metadata, Metadata)                                                                                                      \
  X(const char *, mirrorId, MirrorId)                                                                                                      \
  X(PreludeFn, prelude, Prelude)                                                                                                           \
  X(PostludeFn, postlude, Postlude)                                                                                                        \
  X(bool, asserts, Asserts)

struct KernelBundle {
#define POLYREGION_KERNEL_BUNDLE_MEMBER(TYPE, NAME, ENUM) TYPE NAME;
  POLYREGION_KERNEL_BUNDLE_FIELDS(POLYREGION_KERNEL_BUNDLE_MEMBER)
#undef POLYREGION_KERNEL_BUNDLE_MEMBER
};

enum class KernelBundleField : unsigned {
#define POLYREGION_KERNEL_BUNDLE_ENUM(TYPE, NAME, ENUM) ENUM,
  POLYREGION_KERNEL_BUNDLE_FIELDS(POLYREGION_KERNEL_BUNDLE_ENUM)
#undef POLYREGION_KERNEL_BUNDLE_ENUM
      Count
};

inline constexpr std::array<size_t, static_cast<size_t>(KernelBundleField::Count)> KernelBundleOffsets{
#define POLYREGION_KERNEL_BUNDLE_OFFSET(TYPE, NAME, ENUM) offsetof(KernelBundle, NAME),
    POLYREGION_KERNEL_BUNDLE_FIELDS(POLYREGION_KERNEL_BUNDLE_OFFSET)
#undef POLYREGION_KERNEL_BUNDLE_OFFSET
};

static_assert(std::is_standard_layout_v<TypeLayout>);
static_assert(std::is_standard_layout_v<AggregateMember>);
static_assert(std::is_standard_layout_v<KernelObject>);
static_assert(std::is_standard_layout_v<KernelBundle>);

} // namespace polyregion::runtime

template <> struct std::hash<polyregion::compiletime::Target> {
  POLYREGION_RT_PROTECT std::size_t operator()(polyregion::compiletime::Target t) const noexcept {
    return static_cast<std::underlying_type_t<polyregion::compiletime::Target>>(t);
  }
};

// NOLINTEND(modernize-use-designated-initializers)
