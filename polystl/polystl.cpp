#include "polystl/polystl.h"

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "polyregion/conventions.h"
#include "polyrt/assert_buffer.hpp"
#include "polyrt/mem.hpp"
#include "polyrt/rt.h"
#include "polyrt/sma_runtime.hpp"

#include "reflect-rt/rt.hpp"
#include "reflect-rt/rt_reflect.hpp"

// XXX polystl-static bundles polyinvoke + LLVM Support; consumers link via polycpp at runtime
// without CMake propagation, so pull in the Windows system imports from this object.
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

using namespace polyregion;
using polyrt::DebugLevel;

namespace {
const auto localReflect = [](const void *ptr) -> polyrt::PtrQuery {
  if (const auto meta = rt_reflect::_rt_reflect_p(ptr); meta.type != rt_reflect::Type::Unknown) {
    return polyrt::PtrQuery{.sizeInBytes = meta.size,
                            .offsetInBytes = meta.offset,
                            .hostReadOnly = meta.type == rt_reflect::Type::StaticRodata,
                            .deviceAccessible = polyrt_usm_shared(static_cast<const char *>(ptr) - meta.offset),
                            .heap = rt_reflect::isHeap(meta.type)};
  }
  polyrt::ensureRoSegmentsRecorded();
  if (const auto meta = rt_reflect::_rt_reflect_p(ptr); meta.type != rt_reflect::Type::Unknown) {
    return polyrt::PtrQuery{
        .sizeInBytes = meta.size, .offsetInBytes = meta.offset, .hostReadOnly = meta.type == rt_reflect::Type::StaticRodata};
  }
  log(DebugLevel::Debug, "Local: Failed to query %p", ptr);
  return polyrt::PtrQuery{.sizeInBytes = 0, .offsetInBytes = 0};
};

using Allocations = polyrt::sma::StdAllocation<std::remove_const_t<decltype(localReflect)>>;

std::unique_ptr<polyrt::sma::CaptureMarshal> marshalFactory(polyrt::ExecutionContext &context) {
  return polyrt::sma::makeStdMarshal(context, localReflect, polyrt::debugLevel() >= DebugLevel::Debug);
}
} // namespace

POLYREGION_RT_PROTECT static Allocations &allocations() { return polyrt::sma::active<Allocations>(); }

POLYREGION_EXPORT extern "C" void polyrt_map_read(void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  polyrt::sma::mapRead(allocations(), origin, sizeInBytes, unitInBytes);
}

POLYREGION_EXPORT extern "C" void polyrt_map_write(void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  polyrt::sma::mapWrite(allocations(), origin, sizeInBytes, unitInBytes);
}

POLYREGION_EXPORT extern "C" void polyrt_map_readwrite(void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  polyrt::sma::mapReadwrite(allocations(), origin, sizeInBytes, unitInBytes);
}

POLYREGION_DEFINE_SMA_MIRROR_ABI(allocations(), marshalFactory);

namespace {
polyrt::AssertSink g_assert;

polystl::details::AssertRecord toRecord(const polyrt::AssertReason &r) {
  return {.raised = r.raised, .code = r.code, .message = r.message, .truncated = r.truncated};
}
} // namespace

POLYREGION_EXPORT extern "C" void __polyregion_builtin_assert(uint32_t code, const char *message) { g_assert.record(code, message); }

POLYREGION_EXPORT extern "C" bool polyrt_take_package_assert(uint32_t *code, char *message, size_t capacity);

POLYREGION_EXPORT extern "C" void polyregion_polystl_rethrow_package_assert(const bool begin) {
  uint32_t code = 0;
  char message[polyregion::conventions::AssertMessageLimit + 1] = {};
  if (!polyrt_take_package_assert(&code, message, sizeof(message))) return;
  if (begin) return;
  polyregion::polystl::details::rethrowIfDeviceException({true, code, message, false});
}

POLYREGION_EXPORT polystl::details::AssertRecord polystl::details::lastAssert() { return toRecord(g_assert.reason()); }

polystl::details::DeviceException::DeviceException(std::string type, std::string payload)
    : typeName(std::move(type)), detail(std::move(payload)), text(detail.empty() ? typeName : typeName + ": " + detail) {}

const char *polystl::details::DeviceException::what() const noexcept { return text.c_str(); }

POLYREGION_EXPORT void polystl::details::rethrowIfDeviceException(const AssertRecord &record) {
  if (!record.raised || record.code != static_cast<uint32_t>(invoke::AssertCode::Exception)) return;
  const auto split = record.message.find(": ");
  const auto type = split == std::string::npos ? record.message : record.message.substr(0, split);
  const auto detail = split == std::string::npos ? std::string{} : record.message.substr(split + 2);
  const auto value = static_cast<unsigned long long>(std::strtoull(detail.c_str(), nullptr, 16));
  if (type == "int") throw static_cast<int>(value);
  if (type == "unsigned int") throw static_cast<unsigned int>(value);
  if (type == "long" || type == "long int") throw static_cast<long>(value);
  if (type == "unsigned long" || type == "unsigned long int") throw static_cast<unsigned long>(value);
  if (type == "long long" || type == "long long int") throw static_cast<long long>(value);
  if (type == "unsigned long long" || type == "unsigned long long int") throw static_cast<unsigned long long>(value);
  if (type == "short" || type == "short int") throw static_cast<short>(value);
  if (type == "unsigned short" || type == "unsigned short int") throw static_cast<unsigned short>(value);
  if (type == "char") throw static_cast<char>(value);
  if (type == "signed char") throw static_cast<signed char>(value);
  if (type == "unsigned char") throw static_cast<unsigned char>(value);
  if (type == "bool" || type == "_Bool") throw value != 0;
  if (type.rfind("std::", 0) == 0) throw std::runtime_error(detail.empty() ? type : detail);
  throw DeviceException(type, detail);
}

POLYREGION_EXPORT void polystl::details::dispatchHostThreaded(const size_t global, void *functorData, const char *moduleId,
                                                              const bool asserts) {
  using namespace invoke;
  log(DebugLevel::Debug, "<%s:%s:%zu> Dispatch hostthread", __func__, moduleId, global);
  g_assert.reset();
  std::vector<uint8_t> errorBuf;
  uintptr_t errDev = 0;
  if (asserts) {
    errorBuf.assign(polyrt::assertBufferBytes, 0);
    errDev = reinterpret_cast<uintptr_t>(errorBuf.data());
  }
  ArgBuffer buffer{{Type::IntS64, nullptr}};
  polyrt::bindAssertError(buffer, asserts, errDev);
  buffer.append(Type::Ptr, &functorData);
  polyrt::appendArgTerminator(buffer);
  polyrt::currentQueue->enqueueInvokeAsync(moduleId, conventions::EntryName, buffer, Policy{.global = Dim3{global, 1, 1}}, {});
  polyrt::currentQueue->enqueueWaitBlocking();
  if (asserts) {
    const auto reason = polyrt::decodeAssertBuffer(errorBuf.data());
    polyrt::reportAssert(reason, g_assert, __func__, moduleId);
    rethrowIfDeviceException(toRecord(reason));
  }
  log(DebugLevel::Debug, "<%s:%s:%zu> Done", __func__, moduleId, global);
}

POLYREGION_EXPORT void polystl::details::dispatchManaged(const size_t global, const size_t local, const size_t localMemBytes,
                                                         const runtime::TypeLayout *layout, void *functorData, const char *moduleId,
                                                         const runtime::PreludeFn prelude, const runtime::PostludeFn postlude,
                                                         const bool asserts) {
  using namespace invoke;

  log(DebugLevel::Debug, "<%s:%s:%zu> Dispatch managed, arg=%p bytes, prelude=%p", __func__, moduleId, global, functorData,
      reinterpret_cast<void *>(prelude));

  g_assert.reset();
  uintptr_t errDev = asserts ? polyrt::allocAssertBuffer(*polyrt::currentContext()) : 0;
  std::optional<AssertRecord> pending;
  const auto newBuffer = [] {
    return polyrt::currentPlatform->kind() == PlatformKind::HostThreaded ? ArgBuffer{{Type::IntS64, nullptr}} : ArgBuffer{};
  };
  const auto bindError = [&](ArgBuffer &buffer) { polyrt::bindAssertError(buffer, asserts, errDev); };
  const auto launch = [&](ArgBuffer &buffer) {
    polyrt::appendArgTerminator(buffer);
    polyrt::currentQueue->enqueueInvokeAsync(
        moduleId, conventions::EntryName, buffer, //
        Policy{.global = Dim3{global, 1, 1},
               .local = local > 0 ? std::optional{std::pair{Dim3{local, 1, 1}, localMemBytes}} : std::nullopt},
        {});
    log(DebugLevel::Debug, "<%s:%s:%zu> Submitted", __func__, moduleId, global);
    polyrt::currentQueue->enqueueWaitBlocking();
    if (asserts) {
      const auto reason = polyrt::readAssertBuffer(*polyrt::currentContext(), errDev);
      polyrt::reportAssert(reason, g_assert, __func__, moduleId);
      pending = toRecord(reason);
    }
  };

  const auto mode = polyrt::sma::mirrorModeFor(polyrt::currentDevice->moduleFormat(), polyrt::currentPlatform->kind());
  if (mode == polyrt::sma::MirrorMode::Off) {
    auto buffer = newBuffer();
    bindError(buffer);
    if (localMemBytes > 0) buffer.append(Type::Scratch, nullptr);
    buffer.append(Type::Ptr, &functorData);
    launch(buffer);
    log(DebugLevel::Debug, "<%s:%s:%zu> Done (usm)", __func__, moduleId, global);
  } else if (mode == polyrt::sma::MirrorMode::Arena) {
    // lay the whole capture graph into one device arena (pointers -> arena offsets); the
    // arena-lowered kernel takes the arena base and derefs arena[off + i]
    const polyrt::sma::ContextTransaction transaction;
    const auto arena =
        polyrt::sma::arenaMarshal(allocations(), functorData, *layout, polyrt::sma::activeArenaPlacement(), *polyrt::currentDevice);
    auto buffer = newBuffer();
    bindError(buffer);
    if (localMemBytes > 0) buffer.append(Type::Scratch, nullptr);
    polyrt::sma::bindArena(buffer, arena.base, arena.root, polyrt::currentDevice->arenaViewStart(moduleId).has_value());
    launch(buffer);
    allocations().genArenaReadback();
    log(DebugLevel::Debug, "<%s:%s:%zu> Done (arena)", __func__, moduleId, global);
  } else {
    const bool useGenerated = mode == polyrt::sma::MirrorMode::Compiletime && prelude;
    const uintptr_t preludeResult = useGenerated ? prelude(functorData, layout->sizeInBytes) : 0;
    polyrt::sma::dumpAllocationTable(allocations());

    auto *functorDevicePtr = useGenerated ? reinterpret_cast<void *>(preludeResult)
                                          : reinterpret_cast<void *>(allocations().syncLocalToRemote(functorData, *layout));
    auto buffer = newBuffer();
    bindError(buffer);
    if (localMemBytes > 0) buffer.append(Type::Scratch, nullptr);
    buffer.append(Type::Ptr, &functorDevicePtr);
    launch(buffer);
    // sync device-side writes to captured pointer-targets back before the device alloc is freed
    if (useGenerated && postlude) postlude(functorData, layout->sizeInBytes);
    else allocations().syncRemoteToLocalAfterLaunch(functorData);
    allocations().disassociate(functorData);
    log(DebugLevel::Debug, "<%s:%s:%zu> Done", __func__, moduleId, global);
  }
  if (pending) rethrowIfDeviceException(*pending);
}
