#pragma once

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string_view>
#include <type_traits>
#include <utility>

#include "polyregion/env_keys.h"
#include "polyregion/show.hpp"
#include "polyregion/types.h"
#include "polyrt/mem.hpp"
#include "polyrt/rt.h"

namespace polyregion::polyrt::sma {

// Arena: generic single-arena marshalling - the capture graph is laid into one device arena and the kernel
// (arena-lowered) derefs arena[off]; a non-arena-lowered kernel would mis-deref the offsets
enum class MirrorMode { Compiletime, Runtime, Off, Arena };

POLYREGION_RT_PROTECT inline MirrorMode mirrorMode() {
  static const MirrorMode mode = [] {
    const auto *v = std::getenv(env::PolyrtMirror);
    if (!v) return MirrorMode::Compiletime;
    const std::string_view s(v);
    if (s == "runtime") return MirrorMode::Runtime;
    if (s == "off") return MirrorMode::Off;
    if (s == "arena") return MirrorMode::Arena;
    return MirrorMode::Compiletime;
  }();
  return mode;
}

// binding-slot device formats have no flat address space (or use SVM-off), so the arena is their
// default marshaller; physical formats (PTX/HSACO) keep the mirror. an explicit POLYRT_MIRROR still wins
POLYREGION_RT_PROTECT inline bool arenaFormat(const invoke::ModuleFormat fmt) {
  return fmt == invoke::ModuleFormat::Source || fmt == invoke::ModuleFormat::SPIRV_GLCompute || fmt == invoke::ModuleFormat::SPIRV_Kernel;
}
// SPIR-V backends (no int->ptr in llvm.cpp) read the arena through a fixed roster of typed view descriptors
// (ArenaView); flat c_source uses the byte form. keep arenaViewCount in sync with ArenaView.viewTpes (7: i8..f16)
inline constexpr int arenaViewCount = 7;
POLYREGION_RT_PROTECT inline bool arenaViewForm(const invoke::ModuleFormat fmt) {
  return fmt == invoke::ModuleFormat::SPIRV_GLCompute || fmt == invoke::ModuleFormat::SPIRV_Kernel;
}
POLYREGION_RT_PROTECT inline MirrorMode mirrorModeFor(const invoke::ModuleFormat fmt, const invoke::PlatformKind kind) {
  if (std::getenv(env::PolyrtMirror)) return mirrorMode();
  return kind != invoke::PlatformKind::HostThreaded && arenaFormat(fmt) ? MirrorMode::Arena : MirrorMode::Compiletime;
}

POLYREGION_RT_PROTECT inline auto stdRemoteAlloc(ExecutionContext &context) {
  return [&context](const size_t size) -> uintptr_t {
    const auto p = context.device->mallocDevice(size, invoke::Access::RW);
    log(DebugLevel::Debug, "                               Remote 0x%" PRIxPTR " = malloc(%zu)", p, size);
    return p;
  };
}

POLYREGION_RT_PROTECT inline auto stdRemoteRead(ExecutionContext &context) {
  return [&context](void *dst, const uintptr_t src, const size_t srcOffset, const size_t size) {
    log(DebugLevel::Debug, "Local %p <|[%4zu]- Remote [%p + %4zu]", dst, size, reinterpret_cast<void *>(src), srcOffset);
    copyToHost(*context.queue, src, srcOffset, dst, size);
  };
}

POLYREGION_RT_PROTECT inline auto stdRemoteWrite(ExecutionContext &context) {
  return [&context](const void *src, const uintptr_t dst, const size_t dstOffset, const size_t size) {
    log(DebugLevel::Debug, "Local %p -[%4zu]|> Remote [%p + %4zu]", src, size, reinterpret_cast<void *>(dst), dstOffset);
    copyToDevice(*context.queue, src, dst, dstOffset, size);
  };
}

POLYREGION_RT_PROTECT inline auto stdRemoteRelease(ExecutionContext &context) {
  return [&context](const uintptr_t remotePtr) {
    log(DebugLevel::Debug, "                               Remote free(0x%" PRIxPTR ")", remotePtr);
    context.device->freeDevice(remotePtr);
  };
}

POLYREGION_RT_PROTECT inline void dumpMemoryWithLayout(const runtime::TypeLayout *layout, const char *data) {
  layout->visualise(stderr, [&](const size_t offset, const runtime::AggregateMember &m) {
    const auto *const p = data + offset;
    std::fprintf(stderr, "  [%p]=", static_cast<const void *>(p));
    if (m.ptrIndirection != 0) compiletime::showPtr(stderr, sizeof(void *), p);
    else switch (m.type->name[0]) {
        case 'I': compiletime::showInt(stderr, false, m.type->sizeInBytes, p); break;
        case 'U': compiletime::showInt(stderr, true, m.type->sizeInBytes, p); break;
        case 'F': compiletime::showFloat(stderr, m.type->sizeInBytes, p); break;
        default: compiletime::showHex(stderr, m.type->sizeInBytes, p); break;
      }
  });
}

template <typename SMA> POLYREGION_RT_PROTECT inline void dumpAllocationTable(SMA &sma) {
  if (debugLevel() < DebugLevel::Debug) return;
  const auto table = sma.exclusive();
  log(DebugLevel::Debug, "[Allocations (%zu)]", sma.localToRemoteAlloc.size());
  for (auto [k, v] : sma.localToRemoteAlloc) {
    const auto &l = sma.remoteToLocalPtr[v.remote.ptr];
    log(DebugLevel::Debug, "\t[Local(0x%" PRIxPTR ", %4zu) -> Remote(0x%" PRIxPTR ", %4zu) %10s]", //
        k, l.sizeInBytes, v.remote.ptr, v.remote.sizeInBytes, v.layout ? v.layout->name : "???");
  }
}

template <typename SMA> POLYREGION_RT_PROTECT inline void dumpAllocations(SMA &sma) {
  if (debugLevel() < DebugLevel::Debug) return;
  const auto table = sma.exclusive();
  for (auto [k, v] : sma.localToRemoteAlloc) {
    if (!v.layout || v.layout->memberCount == 0) continue;
    dumpMemoryWithLayout(v.layout, reinterpret_cast<const char *>(k));
  }
}

template <typename SMA>
POLYREGION_RT_PROTECT inline void mapRead(SMA &sma, void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  log(DebugLevel::Debug, "polyrt_map_read(%p, %td, %zu)", origin, sizeInBytes, unitInBytes);
  if (sizeInBytes == 0) return;
  sma.genArenaMapRead(origin);
  sma.syncRemoteToLocal(origin, sizeInBytes);
  dumpAllocations(sma);
}

template <typename SMA>
POLYREGION_RT_PROTECT inline void mapWrite(SMA &sma, void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  log(DebugLevel::Debug, "polyrt_map_write(%p, %td, %zu)", origin, sizeInBytes, unitInBytes);
  if (sizeInBytes == 0) return;
  sma.genArenaMapWrite(origin);
  sma.invalidateLocal(origin);
}

template <typename SMA>
POLYREGION_RT_PROTECT inline void mapReadwrite(SMA &sma, void *origin, const ptrdiff_t sizeInBytes, const size_t unitInBytes) {
  log(DebugLevel::Debug, "polyrt_map_readwrite(%p, %td, %zu)", origin, sizeInBytes, unitInBytes);
  if (sizeInBytes == 0) return;
  sma.genArenaMapRead(origin);
  sma.syncRemoteToLocal(origin);
  sma.genArenaMapWrite(origin);
  sma.invalidateLocal(origin);
}

POLYREGION_RT_PROTECT POLYREGION_EXPORT ArenaPlacement arenaPlacementOf(void *context);

// the context the generated code of this thread runs against: the innermost acquired transaction, else the default context
POLYREGION_RT_PROTECT POLYREGION_EXPORT ExecutionContext &activeContext();
POLYREGION_RT_PROTECT POLYREGION_EXPORT ArenaPlacement activeArenaPlacement();

class ContextTransaction {
  void *context = polyrt_context_current();

public:
  ContextTransaction() {
    if (context) polyrt_context_acquire_or_throw(context);
  }
  ~ContextTransaction() {
    if (context) polyrt_context_release(context);
  }
  ContextTransaction(const ContextTransaction &) = delete;
  ContextTransaction &operator=(const ContextTransaction &) = delete;
};

struct ArenaImage {
  uintptr_t base = 0;
  int64_t root = 0;
};

// lays the capture graph into the device arena, pointers rewritten to arena offsets, with the capture at the window root
template <typename SMA>
POLYREGION_RT_PROTECT inline ArenaImage arenaMarshal(SMA &sma, const void *capture, const runtime::TypeLayout &layout,
                                                     ArenaPlacement placement, invoke::Device &device) {
  const auto table = sma.exclusive();
  sma.setMaxArenaBinding(device.maxStorageBufferRange());
  sma.genArenaAdopt(std::move(placement));
  sma.genArenaReset();
  sma.genArenaObjectSlack = invoke::overReadPadBytes(device.features());
  sma.genArenaMirror(static_cast<const char *>(capture), 1, 1, layout, sizeof(uintptr_t), layout.sizeInBytes);
  const auto base = sma.genArenaFinish();
  return {base, static_cast<int64_t>(sma.genArenaWindow)};
}

// a module that declares the typed views binds the one arena buffer to each, led by the offset of the capture within it
POLYREGION_RT_PROTECT inline void bindArena(invoke::ArgBuffer &buffer, const uintptr_t base, const int64_t root, const bool views) {
  auto pointer = base;
  if (views) {
    auto offset = root;
    buffer.append(invoke::Type::IntS64, &offset);
  }
  for (int i = 0; i < (views ? arenaViewCount : 1); ++i)
    buffer.append(invoke::Type::Ptr, &pointer);
}

// the SMA of one context, built by the library that hosts this runtime for launches whose captures the runtime marshals itself
struct CaptureMarshal {
  virtual ~CaptureMarshal() = default;
  virtual void visitClear() = 0;
  virtual uintptr_t ensure(const void *local, size_t minSize, bool declaredExtent) = 0;
  virtual uintptr_t ensureRO(const void *local, const size_t minSize, const bool declaredExtent) {
    return ensure(local, minSize, declaredExtent);
  }
  virtual bool reaches(const void *local) = 0;
  virtual void readAlloc(const void *local) = 0;
  virtual uintptr_t mirror(const void *capture, const runtime::TypeLayout &layout) = 0;
  virtual void readMirror(void *capture) = 0;
  virtual ArenaImage arena(const void *capture, const runtime::TypeLayout &layout, ArenaPlacement placement) = 0;
  virtual void readArena() = 0;
  virtual void releaseArena() = 0;
  virtual void forget(const void *host, size_t sizeInBytes) = 0;
  virtual void reclaim(const void *host, size_t sizeInBytes, bool forWrite) = 0;
  virtual void disassociate(const void *host, bool releaseRemote) = 0;
  virtual void releaseAll() = 0;
  virtual uint64_t liveMirrors() const = 0;
  // true once when the last mirror walk met a pointer it could not resolve and had to skip
  virtual bool takeUnmirroredPointers() = 0;
};

template <typename SMA> class CaptureMarshalOf final : public CaptureMarshal {
  invoke::Device &device;

public:
  SMA sma;

  template <typename... Args>
  explicit CaptureMarshalOf(invoke::Device &device, Args &&...args) : device(device), sma(std::forward<Args>(args)...) {}
  void visitClear() override { sma.unmirrorVisitClear(); }
  uintptr_t ensure(const void *local, const size_t minSize, const bool declaredExtent) override {
    return sma.mirrorEnsure(local, minSize, minSize != 0, declaredExtent);
  }
  uintptr_t ensureRO(const void *local, const size_t minSize, const bool declaredExtent) override {
    return sma.mirrorEnsure(local, minSize, minSize != 0, declaredExtent, true);
  }
  bool reaches(const void *local) override { return sma.mirrorReaches(local); }
  void readAlloc(const void *local) override { sma.unmirrorReadAlloc(local); }
  uintptr_t mirror(const void *capture, const runtime::TypeLayout &layout) override { return sma.syncLocalToRemote(capture, layout); }
  void readMirror(void *capture) override {
    sma.syncRemoteToLocalAfterLaunch(capture);
    sma.disassociate(capture);
  }
  ArenaImage arena(const void *capture, const runtime::TypeLayout &layout, ArenaPlacement placement) override {
    return arenaMarshal(sma, capture, layout, std::move(placement), device);
  }
  void readArena() override { sma.genArenaReadback(); }
  void releaseArena() override { sma.releaseArenaGuards(); }
  void forget(const void *host, const size_t sizeInBytes) override { sma.forget(host, sizeInBytes); }
  void reclaim(const void *host, const size_t sizeInBytes, const bool forWrite) override { sma.reclaimRange(host, sizeInBytes, forWrite); }
  void disassociate(const void *host, const bool releaseRemote) override { sma.disassociate(host, releaseRemote); }
  void releaseAll() override { sma.releaseAll(); }
  uint64_t liveMirrors() const override { return sma.liveMirrors(); }
  bool takeUnmirroredPointers() override { return sma.takeUnmirroredPointers(); }
};

using CaptureMarshalFactory = std::unique_ptr<CaptureMarshal> (*)(ExecutionContext &);

// the library that hosts this runtime supplies how a context builds its SMA; null means no context can marshal host pointers
POLYREGION_RT_PROTECT POLYREGION_EXPORT void registerCaptureMarshalFactory(CaptureMarshalFactory factory);
POLYREGION_RT_PROTECT POLYREGION_EXPORT CaptureMarshalFactory captureMarshalFactory();
POLYREGION_RT_PROTECT POLYREGION_EXPORT CaptureMarshal *captureMarshal(ExecutionContext &context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void forEachMarshal(const std::function<void(CaptureMarshal &)> &visit);

template <typename LocalReflect>
using StdAllocation = SynchronisedMemAllocation<
    LocalReflect, decltype(stdRemoteAlloc(std::declval<ExecutionContext &>())), decltype(stdRemoteRead(std::declval<ExecutionContext &>())),
    decltype(stdRemoteWrite(std::declval<ExecutionContext &>())), decltype(stdRemoteRelease(std::declval<ExecutionContext &>()))>;

template <typename LocalReflect>
POLYREGION_RT_PROTECT inline std::unique_ptr<CaptureMarshal> makeStdMarshal(ExecutionContext &context, LocalReflect localReflect,
                                                                            const bool debug = false) {
  return std::make_unique<CaptureMarshalOf<StdAllocation<LocalReflect>>>(*context.device, localReflect, stdRemoteAlloc(context),
                                                                         stdRemoteRead(context), stdRemoteWrite(context),
                                                                         stdRemoteRelease(context), debug);
}

template <typename SMA> POLYREGION_RT_PROTECT inline SMA &active() {
  return static_cast<CaptureMarshalOf<SMA> &>(*captureMarshal(activeContext())).sma;
}

} // namespace polyregion::polyrt::sma

#define POLYREGION_SMA_ABI_SYMBOL_CHECK(constName, symbol) static_assert(sizeof(&symbol) > 0, #symbol);

#define POLYREGION_DEFINE_SMA_MIRROR_ABI(allocations, factory)                                                                             \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_alloc(const void *local, const size_t sizeInBytes, const int hostReadOnly) {           \
    return (allocations).mirrorAlloc(local, sizeInBytes, hostReadOnly != 0);                                                               \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure(const void *local) { return (allocations).mirrorEnsure(local); }                \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure_min(const void *local, const uint64_t minSize) {                                \
    return (allocations).mirrorEnsure(local, minSize, true);                                                                               \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure_ro(const void *local) {                                                         \
    return (allocations).mirrorEnsure(local, 0, false, false, true);                                                                       \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure_min_ro(const void *local, const uint64_t minSize) {                             \
    return (allocations).mirrorEnsure(local, minSize, true, false, true);                                                                  \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" uint64_t polyrt_sma_pointee_size(const void *local) { return (allocations).mirrorPointeeSize(local); }      \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure_deep(const void *local, const size_t depth) {                                   \
    return (allocations).mirrorEnsureDeep(local, depth);                                                                                   \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_ensure_deep_ro(const void *local, const size_t depth) {                                \
    return (allocations).mirrorEnsureDeep(local, depth, true);                                                                             \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" void polyrt_sma_patch(const uintptr_t remote, const size_t offsetInBytes, const uintptr_t value) {          \
    (allocations).mirrorPatch(remote, offsetInBytes, value);                                                                               \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" void polyrt_sma_read_alloc(const void *local) { (allocations).unmirrorReadAlloc(local); }                   \
  POLYREGION_EXPORT extern "C" void polyrt_sma_read_deep(const void *local, const size_t depth) {                                          \
    (allocations).unmirrorReadDeep(local, depth);                                                                                          \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" void polyrt_sma_read_slot(const void *slot) { (allocations).unmirrorReadSlot(slot); }                       \
  POLYREGION_EXPORT extern "C" void polyrt_sma_visit_clear(void) { (allocations).unmirrorVisitClear(); }                                   \
  static thread_local std::vector<size_t> poolPtrOffsets;                                                                                  \
  POLYREGION_EXPORT extern "C" void polyrt_sma_pool_reset(void) { poolPtrOffsets.clear(); }                                                \
  POLYREGION_EXPORT extern "C" void polyrt_sma_pool_ptr(const uint64_t offsetInBytes) { poolPtrOffsets.push_back(offsetInBytes); }         \
  POLYREGION_EXPORT extern "C" uintptr_t polyrt_sma_mirror_graph(const void *root) {                                                       \
    return (allocations).mirrorGraph(root, poolPtrOffsets.data(), poolPtrOffsets.size());                                                  \
  }                                                                                                                                        \
  POLYREGION_EXPORT extern "C" void polyrt_sma_read_graph(const void *root) { (allocations).unmirrorReadGraph(root); }                     \
  namespace {                                                                                                                              \
  struct ReleaseHookRegistrar {                                                                                                            \
    ReleaseHookRegistrar() {                                                                                                               \
      ::polyregion::polyrt::sma::registerCaptureMarshalFactory(factory);                                                                   \
      ::polyregion::rt_reflect::_rt_set_release_cb(                                                                                        \
          +[](void *p, const size_t n) { ::polyregion::polyrt::sma::forEachMarshal([&](auto &marshal) { marshal.forget(p, n); }); });      \
      ::polyregion::rt_reflect::_rt_set_reclaim_cb(+[](const void *p, const size_t n, const bool forWrite) {                               \
        ::polyregion::polyrt::sma::forEachMarshal([&](auto &marshal) { marshal.reclaim(p, n, forWrite); });                                \
      });                                                                                                                                  \
    }                                                                                                                                      \
    ~ReleaseHookRegistrar() {                                                                                                              \
      ::polyregion::polyrt::sma::registerCaptureMarshalFactory(nullptr);                                                                   \
      ::polyregion::rt_reflect::_rt_set_release_cb(nullptr);                                                                               \
      ::polyregion::rt_reflect::_rt_set_reclaim_cb(nullptr);                                                                               \
    }                                                                                                                                      \
  } releaseHookRegistrar;                                                                                                                  \
  }                                                                                                                                        \
  POLYREGION_RUNTIME_ABI(POLYREGION_SMA_ABI_SYMBOL_CHECK)                                                                                  \
  static_assert(true, "swallow trailing semicolon")
