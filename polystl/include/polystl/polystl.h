#pragma once

#include <cassert>
#include <cstdint>
#include <exception>
#include <string>

#include "polyinvoke/runtime.h"

POLYREGION_EXPORT extern "C" void polyregion_polystl_rethrow_package_assert(bool begin);

// XXX polystl-static bundles polyinvoke + LLVM Support; downstream linking goes through
// polycpp at runtime so the Windows system imports must be auto-linked from every TU.
#ifdef _MSC_VER
  #pragma comment(lib, "Version.lib")
  #pragma comment(lib, "psapi.lib")
  #pragma comment(lib, "ntdll.lib")
  #pragma comment(lib, "ws2_32.lib")
  #pragma comment(lib, "ole32.lib")
  #pragma comment(lib, "shell32.lib")
  #pragma comment(lib, "advapi32.lib")
  #pragma comment(lib, "uuid.lib")
  #pragma comment(lib, "delayimp.lib")
#endif

template <polyregion::runtime::PlatformKind Kind, typename F>
POLYREGION_RT_PROTECT const polyregion::runtime::KernelBundle &__polyregion_offload__([[maybe_unused]] F) { // NOLINT(*-reserved-identifier)
  // Default body: returns an empty bundle so callers (e.g. polystl::details::parallel_for)
  // skip kernel dispatch and fall through to the host path. The polycpp clang plugin replaces
  // this body in offload-enabled builds (POLYCPP_NO_REWRITE not set).
  // NOLINTNEXTLINE(modernize-use-designated-initializers)
  static const polyregion::runtime::KernelBundle empty{"", 0, nullptr, 0, nullptr, 0, "", nullptr, nullptr, nullptr, false};
  return empty;
}
namespace polyregion::polystl::details {

struct AssertRecord {
  bool raised;
  uint32_t code;
  std::string message;
  bool truncated;
};

struct POLYREGION_EXPORT DeviceException : std::exception {
  std::string typeName;
  std::string detail;
  std::string text;
  DeviceException(std::string type, std::string payload);
  const char *what() const noexcept override;
};

POLYREGION_RT_PROTECT POLYREGION_EXPORT AssertRecord lastAssert();

// Decodes an Exception record: exact scalar for known integral names, runtime_error for std:: names,
// DeviceException for everything else. Enums arrive as their underlying hex, floats, doubles, pointers
// and wide characters carry no payload, and any std:: name collapses to runtime_error.
POLYREGION_RT_PROTECT POLYREGION_EXPORT void rethrowIfDeviceException(const AssertRecord &record);

POLYREGION_RT_PROTECT POLYREGION_EXPORT void dispatchHostThreaded(size_t global, void *functorData, const char *moduleId, bool asserts);

// XXX prelude/postlude have no defaults: a call site omitting them would silently degrade to the SMA walk
POLYREGION_RT_PROTECT POLYREGION_EXPORT void dispatchManaged(size_t global, size_t local, size_t localMemBytes,
                                                             const runtime::TypeLayout *layout, void *functorData, const char *moduleId,
                                                             runtime::PreludeFn prelude, runtime::PostludeFn postlude, bool asserts);
} // namespace polyregion::polystl::details
