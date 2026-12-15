#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "polyregion/env_keys.h"
#include "polyregion/types.h"
#include "polyrt/page_guard.hpp"

namespace polyregion::polyrt {

struct ArenaPlacement {
  std::function<bool(uintptr_t)> isPackage;
  std::function<uintptr_t(size_t)> allocate;
  std::function<bool(uintptr_t, size_t)> extend;
  std::function<void(uintptr_t)> release;
  std::function<void(uintptr_t, uintptr_t, size_t)> move;
  std::function<uintptr_t()> handle;
  std::shared_ptr<std::shared_mutex> mutex;

  [[nodiscard]] bool heap() const { return static_cast<bool>(allocate); }
};

struct PtrQuery {
  size_t sizeInBytes;
  size_t offsetInBytes;
  // XXX host page is mprotect'd RO (.rodata); SMA must skip device->host writeback or the copy faults.
  bool hostReadOnly = false;
  // shared (USM) memory the device dereferences in place; mirroring it would copy what is already reachable
  bool deviceAccessible = false;
  // a heap block; only these are page-guarded, stack and static pages are shared with unrelated objects
  bool heap = false;
};

template <typename LocalReflect,  //
          typename RemoteAlloc,   //
          typename RemoteRead,    //
          typename RemoteWrite,   //
          typename RemoteRelease> //
class SynchronisedMemAllocation {

  LocalReflect localReflect;
  std::function<bool(uintptr_t)> devicePointer;
  std::atomic<uint64_t> liveRemoteMirrors{0};
  std::atomic<bool> unmirroredPointers{false};
  std::function<uintptr_t(size_t)> remoteAlloc;
  std::function<void(void *, uintptr_t, size_t, size_t)> remoteRead;
  std::function<void(const void *, uintptr_t, size_t, size_t)> remoteWrite;
  std::function<void(uintptr_t)> remoteRelease;
  bool debug;
  static inline thread_local size_t tableMutations = 0;

  template <typename F> static void mutateTables(F &&f) {
    struct Restore {
      ~Restore() { --tableMutations; }
    };
    ++tableMutations;
    const Restore restore{};
    f();
  }
  // Cached allocations are refreshed once per H2D traversal; aliases and cycles reuse that refresh.
  std::unordered_set<uintptr_t> localSyncVisited;
  std::unordered_set<uintptr_t> localSyncReadOnly;
  // set while syncing back after a launch, so guardable pointees settle on the device instead of copying back
  bool afterLaunch = false;

  template <typename T> static T readAt(const char *base) {
    T v{};
    std::memcpy(&v, base, sizeof(T));
    return v;
  }
  static char *readPtrValue(const char *base) { return readAt<char *>(base); }

  static bool hostMapped(const char *pointer) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION info{};
    return ::VirtualQuery(pointer, &info, sizeof(info)) == sizeof(info) && info.State == MEM_COMMIT;
#else
    const size_t page = guard::pageSize();
    const auto address = reinterpret_cast<uintptr_t>(pointer) & ~(static_cast<uintptr_t>(page) - 1);
    return ::msync(reinterpret_cast<void *>(address), page, MS_ASYNC) == 0 || errno != ENOMEM;
#endif
  }

  template <typename Member, typename OnSlot, typename OnElems, typename OnLeaf>
  static void forEachMemberPart(const Member &member, OnSlot &&onSlot, OnElems &&onElems, OnLeaf &&onLeaf) {
    if (member.ptrIndirection > 0) {
      for (size_t e = 0; e < member.sizeInBytes; e += sizeof(uintptr_t))
        onSlot(e);
    } else if (const size_t count = member.elementCount(); count > 0) {
      onElems(count);
    } else {
      onLeaf();
    }
  }
  static void copyInArena(char *dst, const char *hostData, const size_t count, const size_t indirection, const size_t slot,
                          const size_t bytes, const size_t hostBytes) {
    if (indirection > 1)
      for (size_t i = 0; i < count; ++i)
        runtime::writeSlot(dst + (i * slot), readAt<uintptr_t>(hostData + (i * sizeof(uintptr_t))), slot);
    else {
      std::memcpy(dst, hostData, hostBytes);
      std::memset(dst + hostBytes, 0, bytes - hostBytes);
    }
  }

  // XXX `allowPastEnd` matches `localPtr == base + size` (one-past-end). off by default: a forward lookup in
  // `mirrorToRemote` would otherwise attribute an unmapped alloc's base to an adjacent record's past-end
  template <typename M, typename F>
  static std::optional<std::pair<typename M::iterator, size_t>> offsetQueryIt(M &map, const void *p, F selectSize,
                                                                              const bool allowPastEnd = false) {
    const auto localPtr = reinterpret_cast<uintptr_t>(p);
    if (const auto it = map.find(localPtr); it != map.end()) return std::pair{it, 0};
    typename M::iterator pastEnd = map.end();
    for (auto it = map.begin(); it != map.end(); ++it) {
      const uintptr_t base = it->first;
      const size_t size = selectSize(it->second);
      if (localPtr >= base && localPtr < base + size) return std::pair{it, localPtr - base};
      if (allowPastEnd && localPtr == base + size) pastEnd = it;
    }
    if (pastEnd != map.end()) return std::pair{pastEnd, localPtr - pastEnd->first};
    return {};
  }

  template <typename M, typename F>
  static std::optional<std::pair<typename M::mapped_type *, size_t>> offsetQuery(M &map, const void *p, F selectSize,
                                                                                 const bool allowPastEnd = false) {
    if (const auto query = offsetQueryIt(map, p, selectSize, allowPastEnd)) {
      auto [it, offset] = *query;
      return std::pair{&it->second, offset};
    }
    return {};
  }

  auto queryLocal(const void *p, const bool allowPastEnd = false) {
    return offsetQuery(localToRemoteAlloc, p, [](const auto &x) { return x.remote.sizeInBytes; }, allowPastEnd);
  }
  auto queryLocalIt(const void *p, const bool allowPastEnd = false) {
    return offsetQueryIt(localToRemoteAlloc, p, [](const auto &x) { return x.remote.sizeInBytes; }, allowPastEnd);
  }
  auto queryRemote(const void *p, const bool allowPastEnd = false) {
    return offsetQuery(remoteToLocalPtr, p, [](const auto &x) { return x.sizeInBytes; }, allowPastEnd);
  }

  uintptr_t createDeviceAllocation(const char *local, size_t sizeInBytes, const runtime::TypeLayout *s, bool hostReadOnly = false,
                                   const size_t typedBegin = 0) {
    // XXX +1 guard so adjacent USM allocs aren't bit-touching; otherwise A's past-end pointer aliases B's base in offsetQuery.
    const uintptr_t remotePtr = remoteAlloc(sizeInBytes + 1);
    mutateTables([&] {
      localToRemoteAlloc.emplace(reinterpret_cast<uintptr_t>(local),
                                 RemoteAllocation{.layout = s, //
                                                  .localModified = false,
                                                  .hostReadOnly = hostReadOnly,
                                                  .typedBegin = typedBegin,
                                                  .remote = RangedAllocation{.ptr = remotePtr, .sizeInBytes = sizeInBytes}});
      remoteToLocalPtr.emplace(remotePtr, RangedAllocation{.ptr = reinterpret_cast<uintptr_t>(local), .sizeInBytes = sizeInBytes});
    });
    return remotePtr;
  }

  void writeSubObject(const char *hostData, const size_t memberOffsetInBytes, const size_t indirection, const uintptr_t devicePtr,
                      const runtime::TypeLayout &tl, const runtime::AggregateMember::ResolvePtrSize resolvePtrSizeInBytes,
                      const size_t pointeeMinBytes, const bool readOnly, const auto effectiveSizeToCount) {
    if (debug)
      std::fprintf(stderr,
                   "[SMA] writeSubObject(hostData=%p, memberOffsetInBytes=%zu, indirection=%zu, devicePtr=0x%" PRIxPTR
                   ", t=@%s (sizeInBytes=%zu, members=%zu))\n", //
                   static_cast<const void *>(hostData), memberOffsetInBytes, indirection, devicePtr, tl.name, tl.sizeInBytes,
                   tl.memberCount);
    if (char *memberLocalPtr = readPtrValue(hostData + memberOffsetInBytes); !memberLocalPtr) {
      constexpr uintptr_t nullValue = 0;
      remoteWrite(&nullValue, devicePtr, memberOffsetInBytes, sizeof(uintptr_t));
    } else if (localReflect(memberLocalPtr).deviceAccessible) {
      remoteWrite(&memberLocalPtr, devicePtr, memberOffsetInBytes, sizeof(uintptr_t));
    } else if (const size_t resolvedSizeInBytes = resolvePtrSizeInBytes ? resolvePtrSizeInBytes(hostData + memberOffsetInBytes) : 0;
               resolvedSizeInBytes != 0) {
      const size_t sizeInBytes = std::max(resolvedSizeInBytes, pointeeMinBytes);
      if (debug)
        std::fprintf(stderr, "[SMA]   localResolve<%p>(%p) = {size=%zu}\n", //
                     reinterpret_cast<void *>(resolvePtrSizeInBytes), static_cast<void *>(memberLocalPtr), sizeInBytes);
      const uintptr_t memberRemotePtr =
          mirrorToRemote(memberLocalPtr, indirection, effectiveSizeToCount(sizeInBytes), tl, sizeInBytes, readOnly);
      writePointer(devicePtr, memberOffsetInBytes, memberRemotePtr);
    } else if (const PtrQuery meta = localReflect(memberLocalPtr); meta.sizeInBytes != 0) {
      if (debug)
        std::fprintf(stderr, "[SMA]   localReflect(%p) = {size=%zu, offset=%zu}\n", static_cast<void *>(memberLocalPtr), meta.sizeInBytes,
                     meta.offsetInBytes); //
      const char *baseLocalPtr = memberLocalPtr - meta.offsetInBytes;
      const size_t effectiveSize = pointeeExtent(meta, pointeeMinBytes);
      const size_t typedBegin = typedStart(meta.offsetInBytes, meta.sizeInBytes, typedUnit(indirection, &tl));
      const uintptr_t baseRemotePtr = mirrorToRemote(baseLocalPtr, indirection, effectiveSizeToCount(effectiveSize - typedBegin), tl,
                                                     effectiveSize, readOnly || meta.hostReadOnly, typedBegin);
      const uintptr_t memberRemotePtr = baseRemotePtr + meta.offsetInBytes;
      writePointer(devicePtr, memberOffsetInBytes, memberRemotePtr);
    } else if (devicePointer && devicePointer(reinterpret_cast<uintptr_t>(memberLocalPtr))) {
      if (debug)
        std::fprintf(stderr, "[SMA]   device pointer %p when writing type @%s at offset %zu\n", static_cast<void *>(memberLocalPtr),
                     tl.name, memberOffsetInBytes);
    } else if (!hostMapped(memberLocalPtr)) {
      // an inactive union member or a sentinel
      if (debug)
        std::fprintf(stderr, "[SMA]   unmapped value %p when writing type @%s at offset %zu\n", static_cast<void *>(memberLocalPtr),
                     tl.name, memberOffsetInBytes);
    } else {
      unmirroredPointers.store(true, std::memory_order_relaxed);
      static std::atomic<bool> warnedOnce{false};
      bool expected = false;
      if (warnedOnce.compare_exchange_strong(expected, true)) {
        std::fprintf(
            stderr,
            "[SMA] WARNING: polyreflect tracking is INACTIVE - captured heap pointers will not be mirrored to the device.\n"
            "[SMA]          First foreign pointer %p (type @%s at offset %zu of captures).\n"
            "[SMA]          You might have built with -fstdpar-mem=direct without USM, or the polyreflect plugin failed to load/link.\n"
            "[SMA]          To resolve, rebuild/run with -fstdpar-mem=interpose (clang pass-plugin) or -fstdpar-mem=reflect (LLD "
            "pass-plugin).\n"
            "[SMA]          Further foreign pointers will be silently skipped this run.\n",
            static_cast<void *>(memberLocalPtr), tl.name, memberOffsetInBytes);
      } else if (debug) {
        std::fprintf(stderr, "[SMA] foreign pointer %p when writing type @%s at offset %zu\n", static_cast<void *>(memberLocalPtr), tl.name,
                     memberOffsetInBytes);
      }
    }
  }

  uintptr_t writeIndirect(const char *hostData, const uintptr_t devicePtr, const size_t ptrIndirections, const size_t count,
                          const runtime::TypeLayout &tl, const bool readOnly = false) {
    if (debug)
      std::fprintf(stderr,
                   "[SMA] writeIndirect(hostData=%p, count=%zu,devicePtr=0x%" PRIxPTR ", t=@ %s, ptrIndirections=%zu)\n", //
                   static_cast<const void *>(hostData), count, devicePtr, tl.name, ptrIndirections);
    for (size_t idx = 0; idx < count; ++idx) {
      const size_t componentSize = ptrIndirections - 1 == 1 ? tl.sizeInBytes : sizeof(uintptr_t);
      writeSubObject(hostData, idx * sizeof(uintptr_t), ptrIndirections - 1, devicePtr, tl, nullptr, /*pointeeMinBytes=*/0, readOnly,
                     [&](const size_t effectiveSize) { return effectiveSize / componentSize; });
    }
    return devicePtr;
  }

  uintptr_t writeStruct(const char *hostData, const size_t offsetInBytes, const uintptr_t devicePtr, const size_t count,
                        const runtime::TypeLayout &tl, const bool writeBody, const bool readOnly = false) {
    if (debug)
      std::fprintf(stderr,
                   "[SMA] writeStruct(hostData=%p, offsetInBytes=%zu, count=%zu,devicePtr=%" PRIxPTR
                   ", t=@%s (sizeInBytes=%zu, members=%zu), writeBody=%d)\n", //
                   static_cast<const void *>(hostData), offsetInBytes, count, devicePtr, tl.name, tl.sizeInBytes, tl.memberCount,
                   writeBody);
    if (writeBody) remoteWrite(hostData + offsetInBytes, devicePtr, offsetInBytes, tl.sizeInBytes * count);
    if (tl.memberCount == 0) return devicePtr;
    for (size_t idx = 0; idx < count; ++idx) {
      for (size_t m = 0; m < tl.memberCount; ++m) {
        const auto member = tl.members[m];

        const auto memberOffsetInBytes = offsetInBytes + ((idx * tl.sizeInBytes) + member.offsetInBytes);
        if (member.sizeInBytes == 0 || !tl.memberLive(member, hostData + offsetInBytes + (idx * tl.sizeInBytes))) continue;
        const bool memberReadOnly = readOnly || member.readOnly != 0;
        const size_t componentSize = member.ptrIndirection == 1 ? member.componentSize : sizeof(uintptr_t);
        const size_t pointeeMinBytes = member.ptrIndirection == 1 ? member.componentSize : 0;
        forEachMemberPart(
            member,
            [&](const size_t e) {
              writeSubObject(hostData, memberOffsetInBytes + e, member.ptrIndirection, devicePtr, *member.type,
                             member.resolvePtrSizeInBytes, pointeeMinBytes, memberReadOnly,
                             [&](const size_t effectiveSize) { return effectiveSize / componentSize; });
            },
            [&](const size_t count) {
              // member.type is null for synthetic empty-base placeholders (`#base_<Empty>`); skip, don't deref
              writeStruct(hostData, memberOffsetInBytes, devicePtr, count, *member.type, false, memberReadOnly);
            },
            [] {});
      }
    }
    return devicePtr;
  }

  static size_t typedUnit(const size_t ptrIndirections, const runtime::TypeLayout *tl) {
    return ptrIndirections > 1 || !tl ? sizeof(uintptr_t) : tl->sizeInBytes;
  }

  static size_t pointeeExtent(const PtrQuery &meta, const size_t pointeeMinBytes) {
    const bool undersized = meta.offsetInBytes < meta.sizeInBytes && meta.sizeInBytes < pointeeMinBytes;
    return undersized ? meta.offsetInBytes + pointeeMinBytes : meta.sizeInBytes;
  }

  static size_t typedStart(const size_t offsetInBytes, const size_t sizeInBytes, const size_t unit) {
    return unit != 0 && offsetInBytes % unit == 0 && sizeInBytes % unit == 0 ? 0 : offsetInBytes;
  }

  void writeAllocation(const char *hostData, const uintptr_t devicePtr, const size_t sizeInBytes, const size_t typedBegin,
                       const size_t ptrIndirections, const size_t count, const runtime::TypeLayout &tl, const bool readOnly) {
    if (ptrIndirections == 1 && pointerFree(&tl)) {
      remoteWrite(hostData, devicePtr, 0, sizeInBytes);
      return;
    }
    // Trailing bytes outside the polyc type (list node payload, vtable slots, etc.) are copied
    // verbatim; writeStruct then walks the known-typed prefix to mirror pointer fields.
    const size_t typedEnd = std::min(sizeInBytes, typedBegin + (typedUnit(ptrIndirections, &tl) * count));
    if (typedBegin) remoteWrite(hostData, devicePtr, 0, typedBegin);
    if (sizeInBytes > typedEnd) remoteWrite(hostData + typedEnd, devicePtr, typedEnd, sizeInBytes - typedEnd);
    if (ptrIndirections > 1) writeIndirect(hostData + typedBegin, devicePtr + typedBegin, ptrIndirections, count, tl, readOnly);
    else writeStruct(hostData, typedBegin, devicePtr, count, tl, true, readOnly);
  }

  // `hostAllocSizeInBytes` is the real host allocation size (from localReflect / a ptr-size resolver), or 0 to
  // infer from the type. they diverge for inheritance-via-base-pointer (std::list): the kernel walks
  // `_List_node_base*` (16B) but the heap node is `_List_node<T>` (24B+); sizing to the polyc type OOBs the payload
  uintptr_t mirrorToRemote(const char *hostData, const size_t ptrIndirections, const size_t count, const runtime::TypeLayout &l,
                           const size_t hostAllocSizeInBytes = 0, const bool hostReadOnly = false, const size_t typedBegin = 0) {
    if (debug)
      std::fprintf(stderr,
                   "[SMA] mirrorToRemote(hostData=%p, ptrIndirections=%zu, count=%zu, t=@%s, hostAllocSize=%zu, typedBegin=%zu)\n", //
                   static_cast<const void *>(hostData), ptrIndirections, count, l.name, hostAllocSizeInBytes, typedBegin);
    const size_t unit = typedUnit(ptrIndirections, &l);
    std::optional<RangedAllocation> superseded;
    if (const auto query = queryLocal(hostData)) {
      const auto [alloc, offsetInBytes] = *query;
      const bool eligible = ptrIndirections == 1 && offsetInBytes == 0;
      const size_t cachedSize = alloc->remote.sizeInBytes;
      const size_t requiredSize = staleFloor(typedBegin + (l.sizeInBytes * count), hostAllocSizeInBytes);
      const bool stale = eligible && cachedSize < requiredSize;
      const size_t previousBegin = alloc->typedBegin;
      if (!stale) adoptLayout(*alloc, l, ptrIndirections, offsetInBytes + typedBegin);
      if (stale) {
        reclaim(hostData, /*forWrite*/ true);
        if (localSyncVisited.contains(alloc->remote.ptr)) superseded = alloc->remote;
        disassociate(hostData, !superseded);
        if (debug) std::fprintf(stderr, "[SMA]   stale base hit (cached %zu < required %zu), re-mirroring\n", cachedSize, requiredSize);
      } else {
        const bool visited = !localSyncVisited.insert(alloc->remote.ptr).second;
        const auto &effLayout = alloc->layout ? *alloc->layout : l;
        const bool upgraded =
            !hostReadOnly && localSyncReadOnly.erase(alloc->remote.ptr) != 0 && (ptrIndirections > 1 || !pointerFree(&effLayout));
        if (!hostReadOnly) alloc->hostReadOnly = false;
        const bool ro = hostReadOnly || alloc->hostReadOnly;
        const char *baseLocalPtr = hostData - offsetInBytes;
        if (visited && !alloc->localModified && !upgraded) {
          if (debug)
            std::fprintf(stderr, "[SMA]   hit (0x%" PRIxPTR " = %4zu + %4zu)\n", alloc->remote.ptr, alloc->remote.sizeInBytes,
                         offsetInBytes);
          const uintptr_t remotePtr = alloc->remote.ptr;
          if (const size_t begin = alloc->typedBegin; begin < previousBegin) {
            const size_t extra = (previousBegin - begin) / unit;
            alloc->deviceBytes.clear();
            if (ptrIndirections > 1) writeIndirect(baseLocalPtr + begin, remotePtr + begin, ptrIndirections, extra, effLayout, ro);
            else writeStruct(baseLocalPtr, begin, remotePtr, extra, effLayout, true, ro);
          }
          return successor(remotePtr + offsetInBytes, 1);
        }
        alloc->localModified = false;
        // Optimisation can reuse an interior stack slot for a new object. Refresh the cached allocation from its
        // original base and preserve the interior offset returned to the capture, rather than shifting it to the base.
        if (ptrIndirections == 1 && guardAt(reinterpret_cast<uintptr_t>(baseLocalPtr))) {
          refresh(baseLocalPtr, *alloc);
          return alloc->remote.ptr + offsetInBytes;
        }
        const size_t begin = std::min(alloc->typedBegin, cachedSize);
        const uintptr_t remotePtr = alloc->remote.ptr;
        if (ro) localSyncReadOnly.insert(remotePtr);
        alloc->deviceBytes.clear();
        writeAllocation(baseLocalPtr, remotePtr, cachedSize, begin, ptrIndirections,
                        (cachedSize - begin) / typedUnit(ptrIndirections, &effLayout), effLayout, ro);
        return successor(remotePtr + offsetInBytes, 1);
      }
    }
    const size_t allocSize = std::max(typedBegin + (unit * count), hostAllocSizeInBytes);
    const auto devicePtr = createDeviceAllocation(hostData, allocSize, ptrIndirections > 1 ? nullptr : &l, hostReadOnly, typedBegin);
    localSyncVisited.insert(devicePtr);
    if (hostReadOnly) localSyncReadOnly.insert(devicePtr);
    writeAllocation(hostData, devicePtr, allocSize, typedBegin, ptrIndirections, count, l, hostReadOnly);
    if (ptrIndirections == 1) sealReadOnlyShadow(hostData, localToRemoteAlloc.at(reinterpret_cast<uintptr_t>(hostData)));
    if (superseded) supersede(*superseded, devicePtr, false);
    return successor(devicePtr, 1);
  }

  // orig = host bytes snapshotted before the read-back clobber, to restore a slot left foreign
  void readSubObject(char *p, const size_t memberOffsetInBytes, const char *orig, const size_t origLen, const bool readOnly = false) {
    if (debug)
      std::fprintf(stderr, "[SMA] readSubObject(p=%p, memberOffsetInBytes=%zu)\n", static_cast<const void *>(p), memberOffsetInBytes);
    if (char *memberRemotePtr = readPtrValue(p + memberOffsetInBytes); !memberRemotePtr) {
      std::memset(p + memberOffsetInBytes, 0, sizeof(uintptr_t));
    } else if (const auto query = queryRemote(memberRemotePtr, /*allowPastEnd*/ true)) {
      auto [alloc, offset] = *query;
      if (!readOnly) syncRemoteToLocal(reinterpret_cast<void *>(alloc->ptr), alloc->sizeInBytes);
      // remote ptr can be interior (std::list last-node prev -> embedded sentinel); add offset, don't snap to base
      const uintptr_t hostPtr = alloc->ptr + offset;
      std::memcpy(p + memberOffsetInBytes, &hostPtr, sizeof(uintptr_t));
    } else if (const char *origVal =
                   (orig && memberOffsetInBytes + sizeof(uintptr_t) <= origLen) ? readPtrValue(orig + memberOffsetInBytes) : nullptr;
               origVal && (queryLocal(origVal) || localReflect(origVal).sizeInBytes != 0)) {
      // read-back left a stale device address where the host had a live pointer; restore it, don't plant a wild ptr
      std::memcpy(p + memberOffsetInBytes, &origVal, sizeof(uintptr_t));
    } else if (debug) {
      std::fprintf(stderr, "[SMA] foreign member pointer %p at offset %zu\n", static_cast<void *>(memberRemotePtr), memberOffsetInBytes);
    }
  }

  void readStruct(char *p, const size_t offsetInBytes, const runtime::TypeLayout *tl, const char *orig, const size_t origLen,
                  const bool readOnly = false) {
    if (debug)
      std::fprintf(stderr, "[SMA] readStruct(p=%p, offsetInBytes=%zu, t=@%s)\n", static_cast<const void *>(p), offsetInBytes, tl->name);
    for (size_t m = 0; m < tl->memberCount; ++m) {
      const auto member = tl->members[m];
      if (member.sizeInBytes == 0 || !tl->memberLive(member, p + offsetInBytes)) continue;
      const bool memberReadOnly = readOnly || member.readOnly != 0;
      forEachMemberPart(
          member, [&](const size_t e) { readSubObject(p, offsetInBytes + member.offsetInBytes + e, orig, origLen, memberReadOnly); },
          [&](const size_t count) {
            for (size_t e = 0; e < count; ++e)
              readStruct(p, offsetInBytes + member.offsetInBytes + (e * member.type->sizeInBytes), member.type, orig, origLen,
                         memberReadOnly);
          },
          [] {});
    }
  }

  // gather host pointer values of `tl`'s pointer members (recursing embedded structs), read BEFORE the device
  // read-back clobbers them so syncRemoteToLocal can still reach nodes a kernel disconnected from the root
  void collectHostPtrs(const char *base, const size_t offsetInBytes, const runtime::TypeLayout *tl, std::vector<void *> &out) {
    for (size_t m = 0; m < tl->memberCount; ++m) {
      const auto member = tl->members[m];
      if (member.sizeInBytes == 0 || member.readOnly != 0 || !tl->memberLive(member, base + offsetInBytes)) continue;
      forEachMemberPart(
          member,
          [&](const size_t e) {
            if (auto *const ptr = readPtrValue(base + offsetInBytes + member.offsetInBytes + e)) out.push_back(const_cast<char *>(ptr));
          },
          [&](const size_t count) {
            for (size_t e = 0; e < count; ++e)
              collectHostPtrs(base, offsetInBytes + member.offsetInBytes + (e * member.type->sizeInBytes), member.type, out);
          },
          [] {});
    }
  }

  template <typename N>
  static constexpr N integralCeil(N x, N y)
    requires(std::is_integral_v<N>)
  {
    return (x + y - 1) / y;
  }
  template <typename N>
  static constexpr N integralFloor(N x, N y)
    requires(std::is_integral_v<N>)
  {
    return x / y;
  }

public:
  struct RangedAllocation {
    uintptr_t ptr;
    size_t sizeInBytes;
  };

  struct RemoteAllocation {
    const runtime::TypeLayout *layout;
    bool localModified;
    bool hostReadOnly = false;
    // the mirror patched a translated device pointer into this alloc; a raw copy-back would clobber it
    bool hasDevicePtrs = false;
    std::optional<int64_t> writeEpoch{};
    size_t typedBegin = 0;
    RangedAllocation remote;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<char> deviceBytes{};
  };

  std::map<uintptr_t, RemoteAllocation> localToRemoteAlloc{};
  std::unordered_map<uintptr_t, RangedAllocation> remoteToLocalPtr{};

  struct HandedOut {
    uintptr_t parent;
    size_t offsetInBytes;
    uintptr_t value;
  };
  std::vector<HandedOut> handedOut{};
  std::map<uintptr_t, RangedAllocation> supersededBy{};

  void beginSync() {
    localSyncVisited.clear();
    localSyncReadOnly.clear();
    handedOut.clear();
    for (const auto &entry : supersededBy)
      remoteRelease(entry.first);
    supersededBy.clear();
  }

  uintptr_t successor(uintptr_t remote, const size_t slack) const {
    while (!supersededBy.empty()) {
      auto it = supersededBy.upper_bound(remote);
      if (it == supersededBy.begin()) break;
      --it;
      if (remote >= it->first + it->second.sizeInBytes + slack) break;
      remote = it->second.ptr + (remote - it->first);
    }
    return remote;
  }

  void markDevicePtrs(const uintptr_t remote) {
    if (const auto query = queryRemote(reinterpret_cast<const void *>(remote), true))
      if (const auto la = localToRemoteAlloc.find(query->first->ptr); la != localToRemoteAlloc.end()) la->second.hasDevicePtrs = true;
  }

  void writePointer(uintptr_t parent, const size_t offsetInBytes, uintptr_t value) {
    parent = successor(parent, 0);
    value = successor(value, 1);
    remoteWrite(&value, parent, offsetInBytes, sizeof(uintptr_t));
    handedOut.push_back({parent, offsetInBytes, value});
  }

  void supersede(const RangedAllocation from, const uintptr_t to, const bool carryContents) {
    const auto inside = [&](const uintptr_t address, const size_t slack) {
      return address >= from.ptr && address < from.ptr + from.sizeInBytes + slack;
    };
    supersededBy.emplace(from.ptr, RangedAllocation{to, from.sizeInBytes});
    if (!carryContents) std::erase_if(handedOut, [&](const HandedOut &h) { return inside(h.parent, 0); });
    bool carried = false;
    for (auto &h : handedOut) {
      const bool moved = carryContents && inside(h.parent, 0);
      const bool retargeted = inside(h.value, 1);
      if (!moved && !retargeted) continue;
      if (moved) h.parent = to + (h.parent - from.ptr);
      if (retargeted) h.value = to + (h.value - from.ptr);
      remoteWrite(&h.value, h.parent, h.offsetInBytes, sizeof(uintptr_t));
      carried = carried || moved;
    }
    if (carried) markDevicePtrs(to);
  }

  // Resident heap blocks keep their device copy across launches. Whole pages are guarded so the first host
  // access after a launch faults and pulls the device copy back; partial end pages may share bytes with
  // neighbours, so they still copy eagerly.
  struct Guard {
    uintptr_t local, remote, bodyBegin, bodyEnd;
    size_t sizeInBytes;
    // arena leaves sit at an offset into the arena window, which moves when it grows
    uint64_t remoteOffset = 0;
    bool arena = false;
    enum class State : uint8_t { Open, Clean, Stale } state = State::Open;
    size_t slot = 0;
    // NOLINTNEXTLINE(readability-redundant-member-init)
    std::vector<char> endBytes{};
    bool endsKnown = false;
  };
  static bool residencyEnabled() {
    static const bool enabled = [] {
      const char *value = std::getenv(env::PolyrtResident);
      return !(value && std::string_view(value) == "0");
    }();
    return enabled;
  }

  static bool pointerFree(const runtime::TypeLayout *tl) {
    if (!tl) return true;
    for (size_t m = 0; m < tl->memberCount; ++m) {
      const auto &member = tl->members[m];
      if (member.ptrIndirection > 0 || (member.type && !pointerFree(member.type))) return false;
    }
    return true;
  }

  static inline const runtime::TypeLayout plainLayout{.name = "plain",
                                                      .sizeInBytes = 1,
                                                      .alignmentInBytes = 1,
                                                      .attrs = runtime::LayoutAttrs::Opaque | runtime::LayoutAttrs::Primitive,
                                                      .memberCount = 0,
                                                      .members = nullptr};

  static bool sameLayout(const runtime::TypeLayout *a, const runtime::TypeLayout *b) {
    return a == b || (a && b && a->sizeInBytes == b->sizeInBytes && std::strcmp(a->name, b->name) == 0);
  }

  static void adoptLayout(RemoteAllocation &alloc, const runtime::TypeLayout &view, const size_t ptrIndirections, const size_t begin) {
    if (begin > alloc.remote.sizeInBytes) return;
    if (ptrIndirections > 1) {
      if (!alloc.layout) alloc.typedBegin = std::min(alloc.typedBegin, begin);
    } else if (!pointerFree(&view)) {
      if (alloc.layout && pointerFree(alloc.layout)) {
        alloc.layout = nullptr;
        alloc.typedBegin = begin;
      } else if (!alloc.layout) alloc.typedBegin = std::min(alloc.typedBegin, begin);
      else if (sameLayout(alloc.layout, &view) && begin < alloc.typedBegin && (alloc.typedBegin - begin) % view.sizeInBytes == 0)
        alloc.typedBegin = begin;
    } else if (!alloc.layout && !alloc.hasDevicePtrs && view.sizeInBytes != 0
               && (alloc.remote.sizeInBytes - begin) % view.sizeInBytes == 0) {
      alloc.layout = &view;
      alloc.typedBegin = begin;
    }
  }

private:
  struct Released {
    uintptr_t begin, end;
    bool releaseRemote;
    Released *next;
  };
  std::recursive_mutex tableMutex;
  size_t tableDepth = 0;
  std::atomic<Released *> released{nullptr};
  std::vector<uintptr_t> remoteGarbage;
  std::map<uintptr_t, Guard> guards{};
  std::recursive_mutex guardMutex;
  static inline std::array<std::atomic<SynchronisedMemAllocation *>, guard::details::MaxRanges> slotOwners{};

  static guard::Resolution onGuardFault(void *address) {
    const auto slot = guard::slotAt(reinterpret_cast<uintptr_t>(address));
    if (!slot) return guard::Resolution::Gone;
    const auto owner = slotOwners[*slot].load(std::memory_order_acquire);
    return owner ? owner->resolveFault(reinterpret_cast<uintptr_t>(address)) : guard::Resolution::Gone;
  }

  Guard *guardAt(const uintptr_t local) {
    const auto it = guards.find(local);
    return it == guards.end() ? nullptr : &it->second;
  }

  void protectBody(const Guard &g, const guard::Access access) {
    guard::protect(reinterpret_cast<void *>(g.bodyBegin), g.bodyEnd - g.bodyBegin, access);
    guard::bump(g.slot);
  }

  uintptr_t remoteOf(const Guard &g) const { return g.arena ? genArenaDevBase : g.remote; }
  uint64_t remoteOffsetOf(const Guard &g) const { return g.arena ? genArenaWindow + g.remoteOffset : g.remoteOffset; }

  std::shared_lock<std::shared_mutex> arenaReader(const Guard &g) const {
    return g.arena && genArenaMutex ? std::shared_lock(*genArenaMutex) : std::shared_lock<std::shared_mutex>();
  }

  void guardRead(const Guard &g, void *dst, const uint64_t offset, const size_t bytes) {
    const auto reader = arenaReader(g);
    remoteRead(dst, remoteOf(g), remoteOffsetOf(g) + offset, bytes);
  }

  void guardWrite(const Guard &g, const void *src, const uint64_t offset, const size_t bytes) {
    const auto reader = arenaReader(g);
    remoteWrite(src, remoteOf(g), remoteOffsetOf(g) + offset, bytes);
  }

  // pull the device copy home without any other thread seeing the body half-filled
  void publishBody(const Guard &g, const guard::Access access) {
    const size_t bytes = g.bodyEnd - g.bodyBegin;
    if (guard::publish(reinterpret_cast<void *>(g.bodyBegin), bytes, access,
                       [&](void *staging) { guardRead(g, staging, g.bodyBegin - g.local, bytes); })) {
      guard::bump(g.slot);
      return;
    }
    std::fprintf(stderr, "[SMA] cannot publish guarded body [0x%" PRIxPTR ", 0x%" PRIxPTR ")\n", g.bodyBegin, g.bodyEnd);
    std::abort();
  }

  void writeBody(const Guard &g) {
    guardWrite(g, reinterpret_cast<const char *>(g.bodyBegin), g.bodyBegin - g.local, g.bodyEnd - g.bodyBegin);
  }

  void copyEnds(Guard &g, const bool toRemote) {
    const size_t head = g.bodyBegin - g.local, tailOffset = g.bodyEnd - g.local, tail = g.sizeInBytes - tailOffset;
    const bool track = !g.arena, skip = track && toRemote && g.endsKnown;
    g.endsKnown = false;
    if (track && !toRemote) g.endBytes.resize(head + tail);
    const auto copy = [&](const size_t offset, const size_t size, const size_t shadow) {
      if (size == 0) return;
      auto *host = reinterpret_cast<char *>(g.local) + offset;
      if (toRemote) {
        if (!skip || std::memcmp(host, g.endBytes.data() + shadow, size) != 0) guardWrite(g, host, offset, size);
      } else {
        guardRead(g, host, offset, size);
        if (track) std::memcpy(g.endBytes.data() + shadow, host, size);
      }
    };
    copy(0, head, 0);
    copy(tailOffset, tail, head);
    g.endsKnown = track && !toRemote;
  }

  // an existing guard on `local`, or a new one when the block spans enough whole heap pages to be worth it
  Guard *guardFor(const char *local, const size_t sizeInBytes, const uintptr_t remote, const uint64_t remoteOffset, const bool arena) {
    const auto base = reinterpret_cast<uintptr_t>(local);
    if (Guard *g = guardAt(base)) return g;
    if (!residencyEnabled()) return nullptr;
    if (!guard::AtomicPublish) return nullptr;
    const PtrQuery meta = localReflect(local);
    const size_t page = guard::pageSize();
    const size_t size = std::min(sizeInBytes, meta.sizeInBytes);
    // the allocator writes its own links into the first bytes on free, so the first page is never guarded
    const uintptr_t begin = (base + page) / page * page, end = (base + size) / page * page;
    if (!meta.heap || meta.offsetInBytes != 0 || end <= begin || end - begin < guard::MinGuardPages * page) return nullptr;
    if (const auto held = guard::slotAt(begin); held && slotOwners[*held].load(std::memory_order_acquire) != this) return nullptr;
    const auto slot = guard::track(begin, end);
    if (!slot) return nullptr;
    slotOwners[*slot].store(this, std::memory_order_release);
    Guard &g = guards.emplace(base, Guard{base, remote, begin, end, size, remoteOffset, arena}).first->second;
    g.slot = *slot;
    return &g;
  }

  std::map<uintptr_t, Guard>::iterator dropGuard(const std::map<uintptr_t, Guard>::iterator it) {
    protectBody(it->second, guard::Access::ReadWrite);
    slotOwners[it->second.slot].store(nullptr, std::memory_order_release);
    guard::untrack(it->second.slot);
    return guards.erase(it);
  }

  // the device may have written the block: its copy is authoritative until the host touches it
  void markStale(Guard &g) {
    guard::install(&onGuardFault);
    copyEnds(g, /*toRemote*/ false);
    if (g.state != Guard::State::Stale) protectBody(g, guard::Access::None);
    g.state = Guard::State::Stale;
  }

  // the device only read the block: host and device agree, so watch for the next host write
  void markClean(Guard &g) {
    guard::install(&onGuardFault);
    if (g.state == Guard::State::Open) protectBody(g, guard::Access::Read);
    if (g.state != Guard::State::Stale) g.state = Guard::State::Clean;
  }

  guard::Resolution resolveFault(const uintptr_t address) {
    const std::scoped_lock lock(guardMutex);
    const auto it = guards.upper_bound(address);
    if (it == guards.begin()) return guard::Resolution::Gone;
    auto &g = std::prev(it)->second;
    if (address < g.bodyBegin || address >= g.bodyEnd) return guard::Resolution::Gone;
    switch (g.state) {
      case Guard::State::Stale:
        publishBody(g, guard::Access::Read);
        g.state = Guard::State::Clean;
        return guard::Resolution::Resolved;
      case Guard::State::Clean:
        protectBody(g, guard::Access::ReadWrite);
        g.state = Guard::State::Open;
        return guard::Resolution::Resolved;
      // only this registry changes the body's protection, and Open bodies are read-write
      case Guard::State::Open: return guard::Resolution::Gone;
    }
    return guard::Resolution::Declined;
  }

  bool guardable(const RemoteAllocation &alloc) const {
    return residencyEnabled() && !alloc.hostReadOnly && !alloc.hasDevicePtrs && pointerFree(alloc.layout);
  }

  static bool shadowable(const RemoteAllocation &alloc) {
    return !alloc.hasDevicePtrs && pointerFree(alloc.layout) && alloc.remote.sizeInBytes <= guard::MinGuardPages * guard::pageSize();
  }

  static void sealReadOnlyShadow(const char *local, RemoteAllocation &alloc) {
    if (alloc.hostReadOnly && shadowable(alloc)) alloc.deviceBytes.assign(local, local + alloc.remote.sizeInBytes);
  }

#ifdef _WIN32
  static bool writeWatchBlock(const char *local) {
    const auto address = reinterpret_cast<uintptr_t>(local);
    if (address % guard::pageSize() != 0 || address < guard::pageSize()) return false;
    const auto *header = local - guard::pageSize();
    MEMORY_BASIC_INFORMATION info{};
    if (::VirtualQuery(header, &info, sizeof(info)) != sizeof(info) || info.State != MEM_COMMIT || info.Protect != PAGE_READWRITE
        || info.AllocationBase != header)
      return false;
    return reinterpret_cast<const guard::WriteWatchHeader *>(header)->magic == guard::WriteWatchMagic;
  }
  static std::optional<int64_t> writeEpochOf(const char *local, const size_t bytes) {
    if (!writeWatchBlock(local)) return std::nullopt;
    const size_t page = guard::pageSize();
    const size_t span = bytes == 0 ? 0 : ((bytes - 1) / page + 1) * page;
    auto *epoch = &reinterpret_cast<guard::WriteWatchHeader *>(const_cast<char *>(local) - page)->epoch;
    thread_local std::vector<PVOID> addresses;
    addresses.resize(std::max<size_t>(span / page, 1));
    ULONG_PTR count = addresses.size();
    ULONG granularity = 0;
    if (::GetWriteWatch(WRITE_WATCH_FLAG_RESET, const_cast<char *>(local), span, addresses.data(), &count, &granularity) != 0 || count != 0)
      ::InterlockedIncrement64(epoch);
    return ::InterlockedCompareExchange64(epoch, 0, 0);
  }
#else
  static std::optional<int64_t> writeEpochOf(const char *, const size_t) { return std::nullopt; }
#endif

  // where a pointer-free block would copy back after a launch: leave the device copy authoritative instead
  void settle(const char *local, RemoteAllocation &alloc) {
    const std::scoped_lock lock(guardMutex);
    Guard *g = guardAt(reinterpret_cast<uintptr_t>(local));
    if (!g && guardable(alloc)) g = guardFor(local, alloc.remote.sizeInBytes, alloc.remote.ptr, 0, /*arena*/ false);
    if (!g) {
      remoteRead(const_cast<char *>(local), alloc.remote.ptr, 0, alloc.remote.sizeInBytes);
      if (alloc.writeEpoch) alloc.writeEpoch = writeEpochOf(local, alloc.remote.sizeInBytes);
      if (shadowable(alloc)) alloc.deviceBytes.assign(local, local + alloc.remote.sizeInBytes);
      return;
    }
    markStale(*g);
  }

  // where a cached block would upload before a launch: only the parts the host may have changed
  void refresh(const char *local, RemoteAllocation &alloc) {
    const std::scoped_lock lock(guardMutex);
    if (Guard *g = guardAt(reinterpret_cast<uintptr_t>(local))) {
      copyEnds(*g, /*toRemote*/ true);
      if (g->state == Guard::State::Open) writeBody(*g);
      return;
    }
    if (alloc.writeEpoch) {
      const auto epoch = writeEpochOf(local, alloc.remote.sizeInBytes);
      if (epoch == alloc.writeEpoch) return;
      alloc.writeEpoch = epoch;
    }
    if (alloc.deviceBytes.size() == alloc.remote.sizeInBytes && shadowable(alloc)
        && std::memcmp(local, alloc.deviceBytes.data(), alloc.deviceBytes.size()) == 0) {
      if (!alloc.hostReadOnly) alloc.deviceBytes.clear();
      return;
    }
    alloc.deviceBytes.clear();
    remoteWrite(local, alloc.remote.ptr, 0, alloc.remote.sizeInBytes);
    if (alloc.hostReadOnly && shadowable(alloc)) alloc.deviceBytes.assign(local, local + alloc.remote.sizeInBytes);
  }

  void unguard(const uintptr_t local) {
    const size_t page = guard::pageSize();
    if (!guard::tracking((local + page) / page * page)) return;
    const std::scoped_lock lock(guardMutex);
    if (const auto it = guards.find(local); it != guards.end()) dropGuard(it);
  }

public:
  // host code is about to touch the block outside the fault path (syscalls, realloc, instrumented accesses)
  void reclaim(const void *p, const bool forWrite) {
    const std::scoped_lock lock(guardMutex);
    const auto it = guards.upper_bound(reinterpret_cast<uintptr_t>(p));
    if (it == guards.begin()) return;
    auto &g = std::prev(it)->second;
    if (reinterpret_cast<uintptr_t>(p) >= g.local + g.sizeInBytes) return;
    if (g.state == Guard::State::Stale) {
      publishBody(g, forWrite ? guard::Access::ReadWrite : guard::Access::Read);
      g.state = forWrite ? Guard::State::Open : Guard::State::Clean;
    }
    if (forWrite && g.state == Guard::State::Clean) {
      protectBody(g, guard::Access::ReadWrite);
      g.state = Guard::State::Open;
    }
  }

  void reclaimRange(const void *p, const size_t sizeInBytes, const bool forWrite) {
    const std::scoped_lock lock(guardMutex);
    const auto begin = reinterpret_cast<uintptr_t>(p), end = begin + sizeInBytes;
    for (auto it = guards.begin(); it != guards.end(); ++it)
      if (it->second.local < end && begin < it->second.local + it->second.sizeInBytes)
        reclaim(reinterpret_cast<const void *>(it->second.local), forWrite);
  }

  void dropAllGuards() {
    const std::scoped_lock lock(guardMutex);
    for (auto it = guards.begin(); it != guards.end();)
      it = dropGuard(it);
  }

  void releaseAll() {
    const auto table = exclusive();
    dropAllGuards();
    drainReleased(true);
    forgetTables(0, std::numeric_limits<uintptr_t>::max(), true);
    drainReleased(true);
    beginSync();
  }

  ~SynchronisedMemAllocation() { dropAllGuards(); }

  SynchronisedMemAllocation(LocalReflect localReflect,                    //
                            std::function<bool(uintptr_t)> devicePointer, //
                            RemoteAlloc remoteAlloc,                      //
                            RemoteRead remoteRead,                        //
                            RemoteWrite remoteWrite,                      //
                            RemoteRelease remoteRelease, const bool debug = false)
      : localReflect(localReflect),              //
        devicePointer(std::move(devicePointer)), //
        remoteAlloc([this, alloc = std::move(remoteAlloc)](const size_t n) {
          const auto p = alloc(n);
          liveRemoteMirrors.fetch_add(1, std::memory_order_relaxed);
          return p;
        }),                                  //
        remoteRead(std::move(remoteRead)),   //
        remoteWrite(std::move(remoteWrite)), //
        remoteRelease([this, release = std::move(remoteRelease)](const uintptr_t p) {
          liveRemoteMirrors.fetch_sub(1, std::memory_order_relaxed);
          release(p);
        }), //
        debug(debug) {}

  [[nodiscard]] uintptr_t syncLocalToRemote(const void *p, const runtime::TypeLayout &s) {
    const auto table = exclusive();
    beginSync();
    return mirrorToRemote(static_cast<const char *>(p), 1, 1, s);
  }

  std::optional<uintptr_t> syncLocalToRemote(const void *p) {
    const auto table = exclusive();
    if (debug) std::fprintf(stderr, "[SMA] syncLocalToRemote(p=%p)\n", p);
    if (const auto query = queryLocal(p)) {
      const auto [alloc, offsetInBytes] = *query;
      if (!alloc->localModified) return alloc->remote.ptr + offsetInBytes;
      const char *baseLocalPtr = static_cast<const char *>(p) - offsetInBytes;
      alloc->localModified = false;
      alloc->deviceBytes.clear();
      if (alloc->layout) {
        const size_t begin = std::min(alloc->typedBegin, alloc->remote.sizeInBytes);
        writeAllocation(baseLocalPtr, alloc->remote.ptr, alloc->remote.sizeInBytes, begin, 1,
                        (alloc->remote.sizeInBytes - begin) / alloc->layout->sizeInBytes, *alloc->layout, alloc->hostReadOnly);
      } else remoteWrite(baseLocalPtr, alloc->remote.ptr, 0, alloc->remote.sizeInBytes);
      return alloc->remote.ptr + offsetInBytes;
    }
    return {};
  }

  std::optional<uintptr_t> invalidateLocal(const void *p) {
    const auto table = exclusive();
    if (debug) std::fprintf(stderr, "[SMA] invalidateLocal(p=%p)\n", p);
    if (const auto query = queryLocal(p)) {
      const auto [alloc, offsetInBytes] = *query;
      reclaim(static_cast<const char *>(p) - offsetInBytes, /*forWrite*/ true);
      alloc->localModified = true;
      return alloc->remote.ptr + offsetInBytes;
    }
    return {};
  }

  std::unordered_set<uintptr_t> syncVisited;

  void syncRemoteToLocalAfterLaunch(void *p) {
    const auto table = exclusive();
    afterLaunch = true;
    syncRemoteToLocal(p);
    afterLaunch = false;
  }

  std::optional<uintptr_t> syncRemoteToLocal(void *p, const std::optional<size_t> &sizeInByte = {}) {
    const auto table = exclusive();
    if (const auto query = queryLocal(p)) {
      const auto [alloc, offsetInBytes] = *query;
      // A mapped host write is authoritative until the next upload. Do not restore the older remote snapshot.
      if (alloc->localModified) return alloc->remote.ptr + offsetInBytes;
      // a layout-less runtime mirror is an array of pointers, which must be translated back rather than copied
      if (alloc->layout && pointerFree(alloc->layout) && !alloc->hasDevicePtrs && !alloc->hostReadOnly) {
        const char *base = static_cast<const char *>(p) - offsetInBytes;
        if (afterLaunch) {
          const bool topLevel = syncVisited.empty();
          if (syncVisited.insert(alloc->remote.ptr).second) settle(base, *alloc);
          if (topLevel) syncVisited.clear();
          return alloc->remote.ptr + offsetInBytes;
        }
        if (!afterLaunch && guardAt(reinterpret_cast<uintptr_t>(base))) {
          reclaim(base, /*forWrite*/ false);
          return alloc->remote.ptr + offsetInBytes;
        }
      }
      // cycle break for circular structures (a list node's `prev` -> the sentinel embedded in the kernel
      // struct we are already walking); the top-level call clears the set on exit so later calls start fresh
      const bool topLevel = syncVisited.empty();
      if (!syncVisited.insert(alloc->remote.ptr).second) return alloc->remote.ptr + offsetInBytes;
      if (debug)
        std::fprintf(stderr, "[SMA] syncRemoteToLocal(p=%p, remote=0x%" PRIxPTR ", sizeInByte=%zu, offsetInBytes=%zu, t=@%s)\n", p,
                     alloc->remote.ptr, alloc->remote.sizeInBytes, offsetInBytes, alloc->layout ? alloc->layout->name : "???");
      // inclusive copy: an object is copied if its range intersects the request range
      const runtime::TypeLayout *tl = alloc->layout;

      const size_t allocSize = alloc->remote.sizeInBytes;
      const size_t typedBegin = std::min(alloc->typedBegin, allocSize);
      const size_t requestEnd = sizeInByte ? offsetInBytes + std::min(allocSize - offsetInBytes, *sizeInByte) : allocSize;
      char *allocBase = static_cast<char *>(p) - offsetInBytes;

      // XXX skip writeback when host page is RO; cuMemcpyDtoH/hsa fault, and the pointer-rewrite walk would too.
      if (!alloc->hostReadOnly) {
        if (offsetInBytes < typedBegin)
          remoteRead(allocBase + offsetInBytes, alloc->remote.ptr, offsetInBytes, std::min(requestEnd, typedBegin) - offsetInBytes);
        if (requestEnd > typedBegin) {
          const size_t objSize = tl ? tl->sizeInBytes : sizeof(uintptr_t);
          const size_t typedOffset = std::max(offsetInBytes, typedBegin) - typedBegin;
          const size_t typedSize = allocSize - typedBegin;
          const size_t maxObjCount = typedSize / objSize;
          const size_t objIdxBegin = integralFloor(typedOffset, objSize);
          const size_t startByte = objIdxBegin * objSize;
          const size_t requestedBytes = sizeInByte ? requestEnd - typedBegin - typedOffset : typedSize - startByte;
          const size_t objIdxEnd = std::min(maxObjCount, objIdxBegin + integralCeil(requestedBytes, objSize));
          const size_t totalObjBytes = std::max(objIdxEnd * objSize, std::min(typedSize, startByte + requestedBytes)) - startByte;
          char *baseAtObjIdx = allocBase + typedBegin + startByte;

          const bool walkable = tl ? !isSet(tl->attrs, runtime::LayoutAttrs::Opaque) && !pointerFree(tl) : true;
          // snapshot the original outgoing pointers before the read-back overwrites them with device addresses
          std::vector<void *> origPtrs;
          // snapshot for readSubObject to restore a slot the read-back leaves untranslatable
          std::vector<char> origBytes;
          // index from baseAtObjIdx (= typed byte startByte): local (i - objIdxBegin) * objSize, not global i * objSize
          if (walkable) {
            origBytes.assign(baseAtObjIdx, baseAtObjIdx + totalObjBytes);
            for (size_t i = objIdxBegin; i < objIdxEnd; ++i) {
              const size_t localOff = (i - objIdxBegin) * objSize;
              if (tl) collectHostPtrs(baseAtObjIdx, localOff, tl, origPtrs);
              else if (auto *const ptr = readPtrValue(baseAtObjIdx + localOff)) origPtrs.push_back(const_cast<char *>(ptr));
            }
          }
          remoteRead(baseAtObjIdx, alloc->remote.ptr, typedBegin + startByte, totalObjBytes);
          if (walkable)
            for (size_t i = objIdxBegin; i < objIdxEnd; ++i) {
              const size_t localOff = (i - objIdxBegin) * objSize;
              if (tl) readStruct(baseAtObjIdx, localOff, tl, origBytes.data(), totalObjBytes);
              else readSubObject(baseAtObjIdx, localOff, origBytes.data(), totalObjBytes);
            }
          // follow the original graph too: a kernel that disconnects nodes (reverses a list) leaves them
          // unreachable through the read-back device pointers, but they are still mirrored and must come home
          for (void *op : origPtrs)
            syncRemoteToLocal(op);
        }
      }
      if (topLevel) syncVisited.clear();
      return alloc->remote.ptr + offsetInBytes;
    }
    return {};
  }

  void disassociate(const void *p, bool releaseRemote = true) {
    const auto table = exclusive();
    if (const auto query = queryLocalIt(p)) {
      const auto [it, offsetInBytes] = *query;
      if (debug)
        std::fprintf(stderr, "[SMA] disassociate(host=0x%" PRIxPTR ", remote=%" PRIxPTR ", size=%zu, releaseRemote=%d)\n", it->first,
                     it->second.remote.ptr, it->second.remote.sizeInBytes, releaseRemote);
      unguard(it->first);
      if (releaseRemote) remoteRelease(it->second.remote.ptr);
      remoteToLocalPtr.erase(it->second.remote.ptr);
      localToRemoteAlloc.erase(it);
    }
  }

  // XXX lock order: tableMutex before guardMutex; hooks on foreign threads only try-lock, so a free never waits on a launch
  class [[nodiscard]] TableLock {
    SynchronisedMemAllocation &self;
    std::unique_lock<std::recursive_mutex> held;

  public:
    explicit TableLock(SynchronisedMemAllocation &self) : TableLock(self, std::unique_lock(self.tableMutex)) {}
    TableLock(SynchronisedMemAllocation &self, std::unique_lock<std::recursive_mutex> held, const bool hook = false)
        : self(self), held(std::move(held)) {
      if (self.tableDepth++ == 0) self.drainReleased(/*device*/ !hook);
    }
    TableLock(const TableLock &) = delete;
    TableLock &operator=(const TableLock &) = delete;
    ~TableLock() { --self.tableDepth; }
  };
  TableLock exclusive() { return TableLock(*this); }

  uint64_t liveMirrors() const { return liveRemoteMirrors.load(std::memory_order_relaxed); }

  bool takeUnmirroredPointers() { return unmirroredPointers.exchange(false, std::memory_order_relaxed); }

  // XXX a free can arrive on any thread, so this never waits and never calls the device: the queue is a lock-free stack and
  // the remote handles go to remoteGarbage, released by the next entry point.
  void forget(const void *p, const size_t sizeInBytes, const bool releaseRemote = true) {
    if (tableMutations) return;
    const auto begin = reinterpret_cast<uintptr_t>(p), end = begin + std::max<size_t>(sizeInBytes, 1);
    unguard(begin);
    std::unique_lock held(tableMutex, std::try_to_lock);
    if (!held) {
      auto *node = new Released{begin, end, releaseRemote, released.load(std::memory_order_relaxed)};
      while (!released.compare_exchange_weak(node->next, node, std::memory_order_release, std::memory_order_relaxed)) {
      }
      return;
    }
    const TableLock lock(*this, std::move(held), /*hook*/ true);
    forgetTables(begin, end, releaseRemote);
  }

  void forgetTables(const uintptr_t begin, const uintptr_t end, const bool releaseRemote) {
    genArenaForget(begin, end);
    std::vector<uintptr_t> mirrored;
    for (auto it = localToRemoteAlloc.lower_bound(begin); it != localToRemoteAlloc.end() && it->first < end; ++it)
      mirrored.push_back(it->first);
    for (const auto local : mirrored)
      disassociateExact(reinterpret_cast<const void *>(local), releaseRemote, /*defer*/ true);
  }

  void drainReleased(const bool device) {
    for (auto *node = released.load(std::memory_order_relaxed) ? released.exchange(nullptr, std::memory_order_acquire) : nullptr; node;) {
      forgetTables(node->begin, node->end, node->releaseRemote);
      const auto *done = std::exchange(node, node->next);
      delete done;
    }
    if (!device) return;
    const auto garbage = std::move(remoteGarbage);
    remoteGarbage.clear();
    for (const auto remote : garbage)
      remoteRelease(remote);
  }

  void disassociateExact(const void *p, const bool releaseRemote = true, const bool defer = false) {
    const auto it = localToRemoteAlloc.find(reinterpret_cast<uintptr_t>(p));
    if (it == localToRemoteAlloc.end()) return;
    if (debug)
      std::fprintf(stderr, "[SMA] disassociateExact(host=0x%" PRIxPTR ", remote=%" PRIxPTR ", size=%zu)\n", it->first,
                   it->second.remote.ptr, it->second.remote.sizeInBytes);
    unguard(it->first);
    if (releaseRemote) defer ? remoteGarbage.push_back(it->second.remote.ptr) : remoteRelease(it->second.remote.ptr);
    remoteToLocalPtr.erase(it->second.remote.ptr);
    localToRemoteAlloc.erase(it);
  }

  uintptr_t mirrorAlloc(const void *local, const size_t sizeInBytes, const bool hostReadOnly) {
    const auto table = exclusive();
    beginSync();
    const uintptr_t remote = createDeviceAllocation(static_cast<const char *>(local), sizeInBytes, nullptr, hostReadOnly);
    localSyncVisited.insert(remote);
    const auto epoch = writeEpochOf(static_cast<const char *>(local), sizeInBytes);
    remoteWrite(local, remote, 0, sizeInBytes);
    localToRemoteAlloc.at(reinterpret_cast<uintptr_t>(local)).writeEpoch = epoch;
    return remote;
  }

  bool deviceWriteInBounds(const uintptr_t remote, const size_t offsetInBytes, const size_t size) {
    if (const auto q = queryRemote(reinterpret_cast<const void *>(remote), /*allowPastEnd*/ true))
      return q->second + offsetInBytes + size <= q->first->sizeInBytes;
    return false;
  }

  void mirrorPatch(uintptr_t remote, const size_t offsetInBytes, const uintptr_t value) {
    const auto table = exclusive();
    // value==0 is a foreign pointee already at a valid device address; leave the copied original
    if (value == 0) return;
    remote = successor(remote, 0);
    if (deviceWriteInBounds(remote, offsetInBytes, sizeof(uintptr_t))) {
      writePointer(remote, offsetInBytes, value);
      markDevicePtrs(remote);
    }
  }

  template <typename Q> bool pastEndAliasOfDistinct(const void *local, const Q &query) {
    if (query->second != query->first->remote.sizeInBytes) return false;
    const PtrQuery m = localReflect(local);
    return m.sizeInBytes != 0 && m.offsetInBytes == 0;
  }

  static size_t staleFloor(size_t reflectedSize, size_t minBytes) { return std::max(reflectedSize, minBytes); }

  std::optional<std::pair<uintptr_t, size_t>> ensureMirroredBase(const void *local, size_t minSize, const bool scalarPointee,
                                                                 const bool declaredExtent = false, const bool readOnly = false) {
    const PtrQuery meta = localReflect(local);
    if (meta.deviceAccessible) return std::nullopt;
    const auto query = queryLocal(local, /*allowPastEnd*/ true);
    const bool cacheHit = query && !pastEndAliasOfDistinct(local, query);
    std::optional<RangedAllocation> superseded;
    const size_t sz = meta.sizeInBytes == 0 && !declaredExtent ? 0 : staleFloor(meta.sizeInBytes, minSize);
    if (cacheHit) {
      if (sz <= query->first->remote.sizeInBytes) {
        auto *alloc = query->first;
        if (!readOnly && !meta.hostReadOnly) alloc->hostReadOnly = false;
        if (scalarPointee && !alloc->layout && !alloc->hasDevicePtrs) alloc->layout = &plainLayout;
        if (localSyncVisited.insert(alloc->remote.ptr).second || alloc->localModified) {
          const auto *base = static_cast<const char *>(local) - query->second;
          refresh(base, *alloc);
          alloc->localModified = false;
        }
        return std::pair{alloc->remote.ptr, query->second};
      }
      reclaim(local, /*forWrite*/ true);
      if (localSyncVisited.contains(query->first->remote.ptr)) superseded = query->first->remote;
      disassociate(local, !superseded);
    }
    if (sz == 0) return std::nullopt;
    const size_t off = meta.sizeInBytes == 0 ? 0 : meta.offsetInBytes;
    const char *base = static_cast<const char *>(local) - off;
    const uintptr_t baseRemote = createDeviceAllocation(base, sz, scalarPointee ? &plainLayout : nullptr, meta.hostReadOnly || readOnly);
    localSyncVisited.insert(baseRemote);
    const auto epoch = writeEpochOf(base, sz);
    remoteWrite(base, baseRemote, 0, sz);
    auto &alloc = localToRemoteAlloc.at(reinterpret_cast<uintptr_t>(base));
    alloc.writeEpoch = epoch;
    sealReadOnlyShadow(base, alloc);
    if (superseded) supersede(*superseded, baseRemote, true);
    return std::pair{baseRemote, off};
  }

  uintptr_t mirrorEnsure(const void *local, size_t minSize = 0, const bool scalarPointee = false, const bool declaredExtent = false,
                         const bool readOnly = false) {
    const auto table = exclusive();
    const auto r = ensureMirroredBase(local, minSize, scalarPointee, declaredExtent, readOnly);
    return r ? r->first + r->second : 0;
  }

  bool mirrorReaches(const void *local) {
    const auto table = exclusive();
    const PtrQuery meta = localReflect(local);
    return meta.deviceAccessible || meta.sizeInBytes != 0;
  }

  size_t mirrorPointeeSize(const void *local) {
    const auto table = exclusive();
    if (!local) return 0;
    const PtrQuery meta = localReflect(local);
    return meta.sizeInBytes > meta.offsetInBytes ? meta.sizeInBytes - meta.offsetInBytes : 0;
  }

  uintptr_t mirrorEnsureDeep(const void *local, const size_t depth, const bool readOnly = false) {
    const auto table = exclusive();
    if (debug) std::fprintf(stderr, "[SMA] mirrorEnsureDeep(local=%p, depth=%zu)\n", local, depth);
    const uintptr_t devBlock = mirrorEnsure(local, 0, false, false, readOnly);
    if (devBlock == 0 || depth == 0) return devBlock;
    // bound the walk by the mirrored device alloc, not a fresh localReflect, else writing past it faults
    const auto query = queryLocal(local, /*allowPastEnd*/ true);
    if (!query) return devBlock;
    const auto [alloc, offset] = *query;
    const size_t allocSize = alloc->remote.sizeInBytes;
    const char *base = static_cast<const char *>(local) - offset;
    const uintptr_t devBase = alloc->remote.ptr;
    const auto follow = [&](const size_t byteOff) {
      if (byteOff + sizeof(uintptr_t) > allocSize) return;
      const char *const elem = readPtrValue(base + byteOff);
      if (!elem) return;
      // an interior leaf pointee is fine (a .rodata static array at a segment offset), but a deeper level needs a base
      if (depth > 1 && localReflect(elem).offsetInBytes != 0) return;
      if (const uintptr_t devElem = mirrorEnsureDeep(elem, depth - 1, readOnly)) mirrorPatch(devBase, byteOff, devElem);
    };
    if (offset == 0)
      for (size_t o = 0; o + sizeof(uintptr_t) <= allocSize; o += sizeof(uintptr_t))
        follow(o);
    else follow(offset);
    return devBlock;
  }

  void unmirrorReadAlloc(const void *local) {
    const auto table = exclusive();
    if (const auto query = queryLocal(local, /*allowPastEnd*/ true)) {
      const auto [alloc, offset] = *query;
      if (alloc->hostReadOnly) return;
      if (!syncVisited.insert(alloc->remote.ptr).second) return;
      // skip an interior pointer into an alloc carrying translated device pointers (a mirrored struct, or one
      // the compile-time mirror patched - an SSO string's _M_p, or an array of them): a raw copy-back clobbers
      // them. pure raw data has none - MSVC over-aligns big std::vector, so read its interior data pointer back
      if (offset != 0 && (!pointerFree(alloc->layout) || alloc->hasDevicePtrs)) return;
      const char *base = static_cast<const char *>(local) - offset;
      if (pointerFree(alloc->layout) && !alloc->hasDevicePtrs) settle(base, *alloc);
      else remoteRead(const_cast<char *>(base), alloc->remote.ptr, 0, alloc->remote.sizeInBytes);
    }
  }

  void translateSlot(char *hostSlot, const uintptr_t devVal) {
    const char *cur = readPtrValue(hostSlot);
    if (devVal == 0) {
      if (cur) std::memset(hostSlot, 0, sizeof(uintptr_t));
    } else if (const auto q = queryRemote(reinterpret_cast<void *>(devVal), true)) {
      if (const char *hostNew = reinterpret_cast<const char *>(q->first->ptr + q->second); hostNew != cur)
        std::memcpy(hostSlot, &hostNew, sizeof(uintptr_t));
    }
  }

  void unmirrorReadSlot(const void *slot) {
    const auto table = exclusive();
    const auto query = queryLocal(slot, true);
    if (!query) return;
    const auto [alloc, offset] = *query;
    if (alloc->hostReadOnly || offset + sizeof(uintptr_t) > alloc->remote.sizeInBytes) return;
    uintptr_t devVal = 0;
    remoteRead(&devVal, alloc->remote.ptr, offset, sizeof(devVal));
    translateSlot(const_cast<char *>(static_cast<const char *>(slot)), devVal);
  }

  // dual of mirrorEnsureDeep: at each level translate a pointer slot the kernel changed back to its host
  // address (like readSubObject), then follow it to read deeper; a slot the kernel left alone is not rewritten
  void unmirrorReadDeep(const void *local, const size_t depth) {
    const auto table = exclusive();
    if (debug) std::fprintf(stderr, "[SMA] unmirrorReadDeep(local=%p, depth=%zu)\n", local, depth);
    if (depth == 0) {
      unmirrorReadAlloc(local);
      return;
    }
    const auto query = queryLocal(local, /*allowPastEnd*/ true);
    if (!query) return;
    const auto [alloc, offset] = *query;
    const size_t allocSize = alloc->remote.sizeInBytes;
    const bool ro = alloc->hostReadOnly;
    const uintptr_t devBase = alloc->remote.ptr;
    char *base = const_cast<char *>(static_cast<const char *>(local)) - offset;
    std::vector<char> buf(allocSize);
    remoteRead(buf.data(), devBase, 0, allocSize);
    const auto follow = [&](const char *elem) {
      if (!elem) return;
      if (depth > 1 && localReflect(elem).offsetInBytes != 0) return;
      unmirrorReadDeep(elem, depth - 1);
    };
    const auto step = [&](const size_t byteOff) {
      if (byteOff + sizeof(uintptr_t) > allocSize) return;
      const char *original = readPtrValue(base + byteOff);
      if (!ro) translateSlot(base + byteOff, readAt<uintptr_t>(buf.data() + byteOff));
      const char *current = readPtrValue(base + byteOff);
      follow(original);
      if (current != original) follow(current);
    };
    if (offset == 0)
      for (size_t o = 0; o + sizeof(uintptr_t) <= allocSize; o += sizeof(uintptr_t))
        step(o);
    else step(offset);
  }

  void unmirrorVisitClear() {
    const auto table = exclusive();
    syncVisited.clear();
    beginSync();
  }

  struct MirroredGraph {
    std::vector<size_t> ptrOffsets; // sorted
    std::vector<const char *> nodes;
    std::vector<uintptr_t> devs;
    std::vector<std::vector<uintptr_t>> origPtrs; // [node][ptrOffsets idx] device value written at mirror time
  };
  std::unordered_map<const void *, MirroredGraph> mirroredGraphs{};

  // generic single-arena offset-rewrite mirror: the whole reachable graph is laid into one host byte arena,
  // every pointer slot rewritten to a byte offset into it (null -> arenaNull); cycles/sharing dedup by host
  // base, so depth is unbounded. Staging offsets are window-relative; device offsets add the window offset.
  static constexpr uint64_t arenaNull = 0;
  std::vector<char> genArenaStaging;
  std::vector<std::pair<uint64_t, size_t>> genArenaFree;
  std::map<uintptr_t, uint64_t> genArenaOffsetOf;
  uintptr_t genArenaDevBase = 0;
  uint64_t genArenaWindow = 0;
  ArenaPlacement genArenaPlacement{};
  std::shared_ptr<std::shared_mutex> genArenaMutex;
  std::unordered_map<uint64_t, size_t> genArenaSlots; // staged slots holding a window offset, rebased once the window is final
  size_t genArenaDevCapacity = 0;                     // reuse the device arena across launches; realloc only to grow
  size_t genArenaDevValid = 0;                        // persist: bytes of live device content to carry across a realloc (kernel outputs)
  bool genArenaActive = false;                        // a backend may hand out device handle 0 (cl_mem index), so track validity separately
  // trailing zeroed pad after each arena object: the arena packs objects adjacently, so a vectoriser's
  // over-read past an array end must land in zeroed slack, not neighbour bytes (Mesa/llvmpipe runs
  // unpredicated SIMD-remainder lanes). set from the device's overread_pad feature (0 = off for sound backends)
  size_t genArenaObjectSlack = 0;
  // every mirrored object, for the read-back walk (dual of genArenaMirror)
  struct GenArenaRec {
    const char *host;
    uint64_t off;
    size_t count, indirection, slot, size, hostBytes;
    const runtime::TypeLayout *l;
    bool readOnly; // a const input the device cannot have written; never copy it back (would corrupt it)
    bool resident = false;
    size_t typedBegin = 0;
    size_t span = 0;
    std::optional<int64_t> writeEpoch{}, uploadEpoch{};
  };
  std::vector<GenArenaRec> genArenaRecs{};

  // persist mode: page-guardable leaves stay resident across launches at stable offsets, so a kernel's output
  // flows to the next kernel on-device; everything else is re-laid and copied every launch. The capture sits in
  // a reserved [0, CAP) prefix so leaf offsets never shift when the root grows.
  bool genArenaPersist = residencyEnabled();
  bool genArenaSeenRoot = false;                            // first mirror call of the launch is the capture root
  size_t genArenaCaptureCap = 0;                            // reserved capture-region size; leaves bump-allocate above it
  std::vector<std::pair<uint64_t, size_t>> genArenaUploads; // staging regions to H2D this launch (capture + new leaves)
  // host regions of resident leaves to H2D this launch, applied after any arena growth
  std::vector<std::tuple<const char *, uint64_t, size_t>> genArenaHostUploads;
  std::unordered_set<uint64_t> genArenaTouched; // leaf offsets this kernel reached

  void genArenaAdopt(ArenaPlacement placement) {
    const auto table = exclusive();
    if (genArenaActive && placement.heap() != genArenaPlacement.heap())
      throw std::logic_error("the arena window lives in a different kind of device memory than this launch places it in");
    if (genArenaActive && placement.heap() && placement.handle() != genArenaDevBase)
      throw std::logic_error("the arena window lives in a different device heap than this launch places it in");
    if (placement.mutex != genArenaMutex) genArenaMutex = placement.mutex;
    genArenaPlacement = std::move(placement);
  }

  void genArenaReset() {
    const auto table = exclusive();
    genArenaSlots.clear();
    genArenaUploads.clear();
    genArenaHostUploads.clear();
    genArenaTouched.clear();
    genArenaFree.clear();
    genArenaSeenRoot = false;
    if (genArenaPersist && genArenaCaptureCap) {
      // keep resident leaves; the root and transient leaves are re-laid next launch
      for (const auto &r : genArenaRecs)
        if (!r.resident && r.off != 0) genArenaOffsetOf.erase(reinterpret_cast<uintptr_t>(r.host));
      genArenaRecs.erase(std::remove_if(genArenaRecs.begin(), genArenaRecs.end(), [](const auto &r) { return r.off == 0 || !r.resident; }),
                         genArenaRecs.end());
      for (auto &r : genArenaRecs)
        r.uploadEpoch.reset();
      std::sort(genArenaRecs.begin(), genArenaRecs.end(), [](const auto &a, const auto &b) { return a.off < b.off; });
      uint64_t end = genArenaCaptureCap;
      for (const auto &r : genArenaRecs) {
        if (r.off > end) genArenaFree.emplace_back(end, r.off - end);
        end = r.off + r.span;
      }
      genArenaStaging.resize(end);
      return;
    }
    genArenaStaging.clear();
    mutateTables([&] { genArenaOffsetOf.clear(); });
    genArenaRecs.clear();
  }

  void genArenaPatch(const char *hostBase, const size_t hostOff, const uint64_t arenaPtrOff, const size_t slot, const size_t indirection,
                     const size_t componentSize, const size_t pointeeMinBytes, const runtime::TypeLayout &tl,
                     const runtime::AggregateMember::ResolvePtrSize resolve, const bool readOnly) {
    uint64_t childOff = arenaNull;
    if (const char *target = readPtrValue(hostBase + hostOff); target) {
      const auto address = reinterpret_cast<uintptr_t>(target);
      if (genArenaPlacement.isPackage && genArenaPlacement.isPackage(address)) {
        if (!genArenaPlacement.heap())
          throw std::logic_error("a capture references package memory but the device format has no heap to address it in");
        runtime::writeSlot(genArenaStaging.data() + arenaPtrOff, address - genArenaPlacement.handle(), slot);
        return;
      }
      // interior pointer into an already-mirrored object (e.g. an SSO string's `_M_p` -> its own
      // `_M_local_buf`): point at that object's interior, don't re-mirror or fall to arenaNull
      for (size_t i = 0; i < genArenaRecs.size(); ++i)
        if (const auto &r = genArenaRecs[i]; target >= r.host && target < r.host + r.hostBytes) {
          const size_t within = target - r.host;
          childOff = r.off + within;
          const bool ro = readOnly || (r.readOnly && localReflect(target).hostReadOnly);
          genArenaExtend(i, tl, indirection, within, ro);
          genArenaReach(i, ro);
          break;
        }
      if (childOff != arenaNull) {
        writeWindowSlot(arenaPtrOff, childOff, slot);
        return;
      }
      const char *base = target;
      size_t sz = 0, typedBegin = 0, innerOffset = 0;
      bool sized = false;
      const PtrQuery meta = localReflect(target);
      const bool ro = readOnly || meta.hostReadOnly;
      if (resolve) {
        if (const size_t resolvedSize = resolve(hostBase + hostOff); resolvedSize != 0) {
          sz = std::max(resolvedSize, pointeeMinBytes);
          sized = true;
        }
      }
      if (!sized) {
        if (meta.sizeInBytes != 0) {
          base = target - meta.offsetInBytes;
          sz = pointeeExtent(meta, pointeeMinBytes);
          typedBegin = typedStart(meta.offsetInBytes, meta.sizeInBytes, typedUnit(indirection, &tl));
          innerOffset = meta.offsetInBytes;
          sized = true;
        }
      }
      if (sized) {
        const size_t cnt = componentSize ? (indirection > 1 ? sz : sz - typedBegin) / componentSize : 1;
        const size_t childCnt = [&]() -> size_t {
          if (cnt) return cnt;
          return typedBegin < sz ? 1 : 0;
        }();
        childOff = genArenaMirror(base, childCnt, indirection, tl, slot, sz, ro, typedBegin);
        if (childOff != arenaNull) childOff += innerOffset;
      } else return; // XXX foreign / unsized: preserve copied bytes
    }
    writeWindowSlot(arenaPtrOff, childOff, slot);
  }

  void writeWindowSlot(const uint64_t arenaPtrOff, const uint64_t childOff, const size_t slot) {
    runtime::writeSlot(genArenaStaging.data() + arenaPtrOff, childOff, slot);
    if (childOff != arenaNull) genArenaSlots.emplace(arenaPtrOff, slot);
  }

  void genArenaExtend(const size_t index, const runtime::TypeLayout &tl, const size_t indirection, const size_t begin,
                      const bool readOnly) {
    const GenArenaRec r = genArenaRecs[index];
    if (begin >= r.typedBegin || r.indirection != indirection || !sameLayout(r.l, &tl)) return;
    if (indirection > 1) {
      if (begin % sizeof(uintptr_t) != 0) return;
      for (size_t i = begin / sizeof(uintptr_t); i < r.typedBegin / sizeof(uintptr_t); ++i)
        genArenaPatch(r.host, i * sizeof(uintptr_t), r.off + (i * r.slot), r.slot, indirection - 1,
                      indirection - 1 == 1 ? r.l->sizeInBytes : sizeof(uintptr_t), 0, *r.l, nullptr, readOnly);
    } else {
      if (pointerFree(&tl) || (r.typedBegin - begin) % tl.sizeInBytes != 0) return;
      const size_t extra = (r.typedBegin - begin) / tl.sizeInBytes;
      genArenaWalk(r.host, r.off + begin, begin, extra, *r.l, readOnly, r.hostBytes);
      genArenaRecs[index].count += extra;
    }
    genArenaRecs[index].typedBegin = begin;
  }

  // recurse the typed prefix copied at arena `arenaOff` (mirror of host `hostBase+hostOff`); a const link
  // anywhere on the path makes the pointee read-only (the device cannot write through it)
  void genArenaWalk(const char *hostBase, const uint64_t arenaOff, const size_t hostOff, const size_t count, const runtime::TypeLayout &l,
                    const bool readOnly, const size_t hostBytes) {
    for (size_t idx = 0; idx < count; ++idx)
      for (size_t m = 0; m < l.memberCount; ++m) {
        const auto member = l.members[m];
        if (member.sizeInBytes == 0 || !l.memberLive(member, hostBase + hostOff + (idx * l.sizeInBytes))) continue;
        const size_t hOff = hostOff + (idx * l.sizeInBytes) + member.offsetInBytes;
        const uint64_t aOff = arenaOff + (idx * l.sizeInBytes) + member.offsetInBytes;
        const bool memberRO = readOnly || member.readOnly != 0;
        const size_t comp = member.ptrIndirection == 1 ? member.componentSize : sizeof(uintptr_t);
        const size_t minB = member.ptrIndirection == 1 ? member.componentSize : 0;
        forEachMemberPart(
            member,
            [&](const size_t e) {
              if (hOff + e + sizeof(uintptr_t) <= hostBytes)
                genArenaPatch(hostBase, hOff + e, aOff + e, sizeof(uintptr_t), member.ptrIndirection, comp, minB, *member.type,
                              member.resolvePtrSizeInBytes, memberRO);
            },
            [&](const size_t n) { genArenaWalk(hostBase, aOff, hOff, n, *member.type, memberRO, hostBytes); }, [] {});
      }
  }

  void genArenaReach(const size_t index, const bool readOnly) {
    GenArenaRec &r = genArenaRecs[index];
    if (genArenaPersist && r.off != 0) touchArenaLeaf(r, readOnly);
    if (readOnly || !r.readOnly) return;
    r.readOnly = false;
    genArenaWalkRec(r);
  }

  void genArenaWalkRec(const GenArenaRec r) {
    if (r.indirection > 1)
      for (size_t i = r.typedBegin / sizeof(uintptr_t); i < r.count; ++i)
        genArenaPatch(r.host, i * sizeof(uintptr_t), r.off + (i * r.slot), r.slot, r.indirection - 1,
                      r.indirection - 1 == 1 ? r.l->sizeInBytes : sizeof(uintptr_t), 0, *r.l, nullptr, r.readOnly);
    else genArenaWalk(r.host, r.off + r.typedBegin, r.typedBegin, r.count, *r.l, r.readOnly, r.hostBytes);
  }

  // append `count` elements of `hostData` to the arena and patch their pointers; dedup by host ptr.
  // indirection>1: the elements are themselves pointers (an array of pointers)
  uint64_t genArenaMirror(const char *hostData, const size_t count, const size_t indirection, const runtime::TypeLayout &l,
                          const size_t slot, const size_t hostAllocSizeInBytes, const bool readOnly = false, const size_t typedBegin = 0) {
    if (!hostData) return arenaNull;
    const size_t unit = indirection > 1 ? slot : l.sizeInBytes;
    const size_t allocSize = std::max(indirection > 1 ? unit * count : typedBegin + (unit * count), hostAllocSizeInBytes);

    if (genArenaPersist) {
      if (!genArenaSeenRoot) { // the capture root: re-laid at offset 0 each launch, never persisted/deduped
        genArenaSeenRoot = true;
        if (allocSize > genArenaCaptureCap) { // grow the reserved prefix and re-lay the whole union below it
          releaseArenaGuards();
          genArenaCaptureCap = (allocSize + 255) & ~size_t(255);
          genArenaStaging.assign(genArenaCaptureCap, 0);
          mutateTables([&] { genArenaOffsetOf.clear(); });
          genArenaRecs.clear();
          genArenaFree.clear();
          genArenaDevValid = 0; // layout changed: the resident device image is stale, force a full re-upload
        } else if (genArenaStaging.size() < genArenaCaptureCap) genArenaStaging.assign(genArenaCaptureCap, 0);
        copyInArena(genArenaStaging.data(), hostData, count, indirection, slot, allocSize, hostAllocSizeInBytes);
        std::memset(genArenaStaging.data() + allocSize, 0, genArenaCaptureCap - allocSize); // zero slack for over-reads
        genArenaRecs.push_back({hostData, 0, count, indirection, slot, allocSize, hostAllocSizeInBytes, &l, readOnly});
        genArenaUploads.emplace_back(0, genArenaCaptureCap);
        genArenaWalkRec(genArenaRecs.back());
        return 0;
      }
    }
    if (const auto it = genArenaOffsetOf.find(reinterpret_cast<uintptr_t>(hostData)); it != genArenaOffsetOf.end()) {
      const uint64_t seen = it->second;
      const bool hostReadOnly = localReflect(hostData).hostReadOnly;
      for (size_t i = 0; i < genArenaRecs.size(); ++i)
        if (genArenaRecs[i].off == seen) genArenaReach(i, readOnly || (genArenaRecs[i].readOnly && hostReadOnly));
      return seen;
    }

    // pad to the object's alignment: the device reads each pointer/scalar field via a typed access-chain
    // off the arena base, so an under-aligned offset faults (CUDA misaligned-address / SPIR-V UB)
    const size_t align = indirection > 1 ? slot : std::max<size_t>(1, l.alignmentInBytes);
    const size_t span = allocSize + genArenaObjectSlack;
    const bool persistable = genArenaPersist && indirection == 1 && pointerFree(&l);
    const auto epoch = persistable ? writeEpochOf(hostData, hostAllocSizeInBytes) : std::nullopt;
    const bool resident = persistable && (epoch || arenaGuardable(hostData, allocSize));
    uint64_t off = 0;
    if (const auto reused = resident ? genArenaFreeTake(span, align) : std::nullopt) {
      off = *reused;
      std::memset(genArenaStaging.data() + off, 0, span);
    } else {
      if (const size_t pad = (align - (genArenaStaging.size() % align)) % align; pad) genArenaStaging.resize(genArenaStaging.size() + pad);
      off = genArenaStaging.size();
      // pad before any child object is appended, so this object's over-read lands in its own zeroed slack
      genArenaStaging.resize(off + span);
    }
    mutateTables([&] { genArenaOffsetOf[reinterpret_cast<uintptr_t>(hostData)] = off; });
    GenArenaRec rec{};
    rec.host = hostData;
    rec.off = off;
    rec.count = count;
    rec.indirection = indirection;
    rec.slot = slot;
    rec.size = allocSize;
    rec.hostBytes = hostAllocSizeInBytes;
    rec.l = &l;
    rec.readOnly = readOnly;
    rec.resident = resident;
    rec.typedBegin = typedBegin;
    rec.span = span;
    rec.uploadEpoch = epoch;
    genArenaRecs.push_back(rec);
    copyInArena(genArenaStaging.data() + off, hostData, count, indirection, slot, allocSize, hostAllocSizeInBytes);
    if (genArenaPersist) {
      genArenaUploads.emplace_back(off, span);
      genArenaTouched.insert(off);
    }
    genArenaWalkRec(genArenaRecs.back());
    return off;
  }

  std::optional<size_t> maxArenaBindingBytes;
  void setMaxArenaBinding(const std::optional<size_t> bytes) { maxArenaBindingBytes = bytes; }

  void genArenaPlaceWindow(const size_t capacity) {
    if (maxArenaBindingBytes && capacity > *maxArenaBindingBytes)
      throw std::length_error("arena buffer of " + std::to_string(capacity)
                              + " bytes exceeds the device "
                                "maxStorageBufferRange of "
                              + std::to_string(*maxArenaBindingBytes) + " bytes");
    if (!genArenaPlacement.heap()) {
      // the resident leaves carry kernel outputs (not in staging), so preserve the live device image across
      // the realloc instead of re-uploading stale staging - else a growth (a later kernel's new leaf) clobbers
      // every prior kernel's result. headroom keeps growths logarithmic during warmup
      std::vector<char> keep;
      if (genArenaPersist && genArenaActive && genArenaDevValid) {
        keep.resize(genArenaDevValid);
        remoteRead(keep.data(), genArenaDevBase, 0, genArenaDevValid);
      }
      const auto previous = genArenaDevBase;
      const auto replacement = remoteAlloc(capacity);
      {
        std::unique_lock<std::shared_mutex> exclusive;
        if (genArenaMutex) exclusive = std::unique_lock(*genArenaMutex);
        if (!keep.empty()) remoteWrite(keep.data(), replacement, 0, keep.size());
        if (genArenaActive) remoteRelease(previous);
        genArenaDevBase = replacement;
      }
      genArenaDevCapacity = capacity;
      genArenaActive = true;
      return;
    }
    if (!genArenaActive) {
      const auto block = genArenaPlacement.allocate(capacity);
      genArenaDevBase = genArenaPlacement.handle();
      genArenaWindow = block - genArenaDevBase;
      genArenaActive = true;
    } else if (!genArenaPlacement.extend(genArenaDevBase + genArenaWindow, capacity)) {
      // resident leaves are pointer free, so no device-held window offset goes stale when the image moves
      const auto block = genArenaPlacement.allocate(capacity);
      const auto previous = genArenaDevBase + genArenaWindow;
      {
        const std::unique_lock lock(*genArenaMutex);
        if (genArenaPersist && genArenaDevValid) genArenaPlacement.move(block, previous, genArenaDevValid);
        genArenaWindow = block - genArenaDevBase;
      }
      genArenaPlacement.release(previous);
    }
    genArenaDevCapacity = capacity;
  }

  uintptr_t genArenaFinish() {
    const auto table = exclusive();
    const size_t need = genArenaStaging.size() + 1;
    const size_t headroom = maxArenaBindingBytes ? std::min(genArenaDevCapacity * 2, *maxArenaBindingBytes) : genArenaDevCapacity * 2;
    if (!genArenaActive || need > genArenaDevCapacity) genArenaPlaceWindow(std::max(need, headroom));
    if (genArenaWindow)
      for (const auto &[off, width] : genArenaSlots)
        runtime::writeSlot(genArenaStaging.data() + off, runtime::readSlot(genArenaStaging.data() + off, width) + genArenaWindow, width);
    genArenaSlots.clear();
    if (genArenaPersist && genArenaDevValid) {
      // resident leaves are already on-device (just restored if we grew); only the capture + dirty/new leaves
      // merge regions separated by less than a page: a resident leaf spans whole pages, so no gap that small holds
      // one whose staging bytes are stale
      std::sort(genArenaUploads.begin(), genArenaUploads.end());
      std::vector<std::pair<uint64_t, size_t>> merged;
      for (const auto &[off, sz] : genArenaUploads) {
        if (!merged.empty() && off <= merged.back().first + merged.back().second + guard::pageSize())
          merged.back().second = std::max<size_t>(merged.back().second, off + sz - merged.back().first);
        else merged.emplace_back(off, sz);
      }
      for (const auto &[off, sz] : merged)
        remoteWrite(genArenaStaging.data() + off, genArenaDevBase, genArenaWindow + off, sz);
      if (debug)
        std::fprintf(stderr, "[SMA] genArenaFinish(persist) -> %zu region(s), %zu bytes resident\n", genArenaUploads.size(),
                     genArenaStaging.size());
    } else {
      // first launch (or a re-laid union): nothing resident yet, upload the whole image once
      remoteWrite(genArenaStaging.data(), genArenaDevBase, genArenaWindow, genArenaStaging.size());
      if (debug) std::fprintf(stderr, "[SMA] genArenaFinish -> %zu bytes\n", genArenaStaging.size());
    }
    for (const auto &[host, off, sz] : genArenaHostUploads)
      remoteWrite(host, genArenaDevBase, genArenaWindow + off, sz);
    for (auto &r : genArenaRecs)
      if (r.uploadEpoch) {
        if (r.readOnly) r.writeEpoch = r.uploadEpoch;
        r.uploadEpoch.reset();
      }
    genArenaDevValid = genArenaStaging.size();
    return genArenaDevBase;
  }

  bool arenaGuardable(const char *host, const size_t sizeInBytes) {
    if (!guard::AtomicPublish) return false;
    const PtrQuery meta = localReflect(host);
    const size_t page = guard::pageSize();
    const auto base = reinterpret_cast<uintptr_t>(host);
    const uintptr_t begin = (base + page) / page * page, end = (base + std::min(sizeInBytes, meta.sizeInBytes)) / page * page;
    return meta.heap && meta.offsetInBytes == 0 && end > begin && end - begin >= guard::MinGuardPages * page;
  }

  // a leaf this launch reaches; a resident one (heap, so never read-only pages) is writable if any path to it is,
  // and re-sends what the host changed since the last launch
  void touchArenaLeaf(GenArenaRec &r, const bool readOnly) {
    const bool firstTouch = genArenaTouched.insert(r.off).second;
    if (!r.resident) return;
    r.readOnly = firstTouch ? readOnly : r.readOnly && readOnly;
    if (firstTouch) refreshArenaLeaf(r);
  }

  // re-send what the host may have changed in a resident leaf since the last launch
  void refreshArenaLeaf(GenArenaRec &r) {
    const std::scoped_lock lock(guardMutex);
    const Guard *g = guardAt(reinterpret_cast<uintptr_t>(r.host));
    if (!g) {
      r.uploadEpoch = writeEpochOf(r.host, r.hostBytes);
      if (const auto held = std::exchange(r.writeEpoch, std::nullopt); !held || held != r.uploadEpoch)
        genArenaHostUploads.emplace_back(r.host, r.off, r.hostBytes);
      return;
    }
    const size_t head = g->bodyBegin - g->local, tailOffset = g->bodyEnd - g->local;
    if (head) genArenaHostUploads.emplace_back(r.host, r.off, head);
    if (r.hostBytes > tailOffset) genArenaHostUploads.emplace_back(r.host + tailOffset, r.off + tailOffset, r.hostBytes - tailOffset);
    if (g->state == Guard::State::Open)
      genArenaHostUploads.emplace_back(reinterpret_cast<const char *>(g->bodyBegin), r.off + head, g->bodyEnd - g->bodyBegin);
  }

  // the arena is about to be re-laid from host copies: bring every stale resident leaf home and drop its guard
  void releaseArenaGuards() {
    const auto table = exclusive();
    const std::scoped_lock lock(guardMutex);
    for (auto it = guards.begin(); it != guards.end();) {
      if (!it->second.arena) {
        ++it;
        continue;
      }
      if (it->second.state == Guard::State::Stale) publishBody(it->second, guard::Access::ReadWrite);
      it = dropGuard(it);
    }
  }

  std::optional<uint64_t> genArenaFreeTake(const size_t size, const size_t align) {
    for (size_t i = 0; i < genArenaFree.size(); ++i) {
      const auto [start, available] = genArenaFree[i];
      const uint64_t off = (start + align - 1) / align * align;
      if (off + size > start + available) continue;
      genArenaFree.erase(genArenaFree.begin() + i);
      if (const uint64_t suffix = start + available - (off + size); suffix)
        genArenaFree.insert(genArenaFree.begin() + i, {off + size, suffix});
      if (const uint64_t prefix = off - start; prefix) genArenaFree.insert(genArenaFree.begin() + i, {start, prefix});
      return off;
    }
    return std::nullopt;
  }

  // a resident leaf's host block was freed: forget it so a later block at the same address starts afresh
  void genArenaForget(const uintptr_t begin, const uintptr_t end) {
    const auto first = genArenaOffsetOf.lower_bound(begin), last = genArenaOffsetOf.lower_bound(end);
    if (first == last) return;
    genArenaOffsetOf.erase(first, last);
    const auto freed = [&](const uintptr_t host) { return host >= begin && host < end; };
    genArenaRecs.erase(std::remove_if(genArenaRecs.begin(), genArenaRecs.end(),
                                      [&](const auto &r) { return r.off != 0 && freed(reinterpret_cast<uintptr_t>(r.host)); }),
                       genArenaRecs.end());
  }

  // inverse of genArenaPatch's interior search: a device arena byte offset -> the host address it mirrors.
  // arenaNull -> nullptr; inside a rec -> its host interior; outside the window -> the package pointer at that heap
  // offset; in no rec (foreign, or a gap between recs) -> nullopt (leave untouched)
  std::optional<const char *> genArenaHostOf(const uint64_t devOff) const {
    if (devOff == arenaNull) return static_cast<const char *>(nullptr);
    if (genArenaPlacement.heap() && (devOff < genArenaWindow || devOff - genArenaWindow >= genArenaDevCapacity)) {
      if (const auto pointer = genArenaDevBase + devOff; genArenaPlacement.isPackage(pointer))
        return reinterpret_cast<const char *>(pointer);
      return std::nullopt;
    }
    const auto off = devOff - genArenaWindow;
    for (const auto &r : genArenaRecs)
      if (off >= r.off && off < r.off + r.hostBytes) return r.host + (off - r.off);
    return std::nullopt;
  }

  // translate one device pointer slot (arena offset at `aOff`) back to the host pointer at `hostSlot`, but only
  // when the kernel changed it: a slot left as arenaNull (foreign/sentinel) keeps its valid host pointer
  // downloaded arena bytes starting at arena offset `base`, so a single record can be read back without the whole arena
  struct ArenaView {
    const char *data;
    uint64_t base;
    [[nodiscard]] const char *at(const uint64_t off) const { return data + (off - base); }
  };

  void genArenaReadbackPtr(const ArenaView &buf, char *hostSlot, const uint64_t aOff, const size_t slot) {
    const uint64_t devOff = runtime::readSlot(buf.at(aOff), slot), origOff = runtime::readSlot(genArenaStaging.data() + aOff, slot);
    if (devOff != origOff)
      if (const auto host = genArenaHostOf(devOff)) std::memcpy(hostSlot, &*host, sizeof(const char *));
  }

  // copy a typed prefix's mutated members from the downloaded arena back to the host, recursing embedded
  // structs; a pointer member holds an arena offset, translated back via genArenaReadbackPtr
  void genArenaReadbackWalk(const ArenaView &buf, char *hostBase, const uint64_t arenaOff, const size_t hostOff, const size_t count,
                            const runtime::TypeLayout &l) {
    for (size_t idx = 0; idx < count; ++idx)
      for (size_t m = 0; m < l.memberCount; ++m) {
        const auto member = l.members[m];
        if (member.sizeInBytes == 0 || !l.memberLive(member, buf.at(arenaOff + (idx * l.sizeInBytes)))) continue;
        const size_t hOff = hostOff + (idx * l.sizeInBytes) + member.offsetInBytes;
        const uint64_t aOff = arenaOff + (idx * l.sizeInBytes) + member.offsetInBytes;
        forEachMemberPart(
            member, [&](const size_t e) { genArenaReadbackPtr(buf, hostBase + hOff + e, aOff + e, sizeof(uintptr_t)); },
            [&](const size_t n) { genArenaReadbackWalk(buf, hostBase, aOff, hOff, n, *member.type); },
            [&] { std::memcpy(hostBase + hOff, buf.at(aOff), member.sizeInBytes); });
      }
  }

  void genArenaScatterLeaf(const ArenaView &buf, const GenArenaRec &r, char *host) {
    if (r.l->memberCount == 0) {
      std::memcpy(host, buf.at(r.off), std::min(r.size, r.typedBegin + r.count * r.l->sizeInBytes));
    } else {
      if (r.typedBegin) std::memcpy(host, buf.at(r.off), r.typedBegin);
      genArenaReadbackWalk(buf, host, r.off + r.typedBegin, r.typedBegin, r.count, *r.l);
    }
    // a downcast widens the object past its static pointee type (a `_List_node_base*` link reaches a
    // `_List_node<int>` tail beyond the prefix); copy the remainder wholesale, it holds no pointer slot
    if (const size_t typed = r.typedBegin + r.count * r.l->sizeInBytes; r.size > typed)
      std::memcpy(host + typed, buf.at(r.off + typed), r.size - typed);
  }

  // scatter one downloaded rec back to its host, translating pointer slots; `buf` must be indexable at r.off
  void genArenaScatterRec(const ArenaView &buf, const GenArenaRec &r) {
    if (r.readOnly) return; // const input: never copy back
    char *host = const_cast<char *>(r.host);
    if (r.indirection > 1) {
      // an array of `count` pointers (each an arena offset); translate the ones the kernel changed
      for (size_t i = 0; i < r.count; ++i)
        genArenaReadbackPtr(buf, host + (i * sizeof(uintptr_t)), r.off + (i * r.slot), r.slot);
      return;
    }
    if (r.hostBytes == r.size) {
      genArenaScatterLeaf(buf, r, host);
      return;
    }
    std::vector<char> scratch(r.size);
    std::memcpy(scratch.data(), host, r.hostBytes);
    genArenaScatterLeaf(buf, r, scratch.data());
    std::memcpy(host, scratch.data(), r.hostBytes);
  }

  void genArenaReadback() {
    const auto table = exclusive();
    if (!genArenaActive || genArenaRecs.empty()) return;
    if (genArenaPersist) {
      // resident leaves stay on-device and fault home on the next host access; the rest copy back now
      std::vector<GenArenaRec *> eager;
      for (auto &r : genArenaRecs) {
        if (r.resident) {
          if (!genArenaTouched.contains(r.off)) continue;
          const std::scoped_lock lock(guardMutex);
          if (Guard *g = guardFor(r.host, r.size, 0, r.off, /*arena*/ true)) {
            if (r.readOnly) markClean(*g);
            else markStale(*g);
            continue;
          }
        }
        if (r.readOnly) continue;
        eager.push_back(&r);
      }
      // one read for the capture root and one for the span of transient leaves, rather than one per record
      const auto readSpan = [&](const auto &recs) {
        if (recs.empty()) return;
        uint64_t lo = recs.front()->off, hi = 0;
        for (const auto *r : recs) {
          lo = std::min(lo, r->off);
          hi = std::max<uint64_t>(hi, r->off + r->size);
        }
        std::vector<char> buf(hi - lo);
        remoteRead(buf.data(), genArenaDevBase, genArenaWindow + lo, buf.size());
        for (auto *r : recs) {
          genArenaScatterRec(ArenaView{buf.data(), lo}, *r);
          if (r->resident) r->writeEpoch = writeEpochOf(r->host, r->hostBytes);
        }
      };
      std::vector<GenArenaRec *> root, transient;
      for (auto *r : eager)
        (r->off == 0 ? root : transient).push_back(r);
      readSpan(root);
      readSpan(transient);
      return;
    }
    std::vector<char> buf(genArenaStaging.size());
    remoteRead(buf.data(), genArenaDevBase, genArenaWindow, buf.size());
    for (const auto &r : genArenaRecs)
      genArenaScatterRec(ArenaView{buf.data(), 0}, r);
  }

  // an instrumented host access: settle it without taking the fault
  void genArenaMapRead(const void *p) { reclaim(p, /*forWrite*/ false); }
  void genArenaMapWrite(const void *p) { reclaim(p, /*forWrite*/ true); }

  uintptr_t mirrorGraph(const void *root, const size_t *ptrOffsets, const size_t nPtr) {
    const auto table = exclusive();
    if (!root || localReflect(root).deviceAccessible) return 0;
    std::vector<size_t> offs(ptrOffsets, ptrOffsets + nPtr);
    std::sort(offs.begin(), offs.end()); // read-back aligns origPtrs with this order
    MirroredGraph g{offs, {}, {}, {}};
    const auto deviceAddrOf = [&](const char *p) -> uintptr_t {
      if (!p) return 0;
      if (const auto sma = queryLocal(p)) return sma->first->remote.ptr + sma->second;
      const PtrQuery meta = localReflect(p);
      if (meta.sizeInBytes == 0) return 0; // foreign / untracked
      const char *base = p - meta.offsetInBytes;
      const uintptr_t dev = createDeviceAllocation(base, meta.sizeInBytes, nullptr, meta.hostReadOnly);
      remoteWrite(base, dev, 0, meta.sizeInBytes);
      return dev + meta.offsetInBytes;
    };
    std::unordered_set<const char *> recorded;
    std::vector<const char *> work{static_cast<const char *>(root)};
    while (!work.empty()) {
      const char *p = work.back();
      work.pop_back();
      const PtrQuery meta = localReflect(p);
      if (meta.sizeInBytes == 0) continue; // foreign
      const char *base = p - meta.offsetInBytes;
      if (!recorded.insert(base).second) continue;
      g.nodes.push_back(base);
      g.devs.push_back(deviceAddrOf(base));
      for (const size_t off : offs)
        if (const char *nb = readPtrValue(base + off)) work.push_back(nb);
    }
    g.origPtrs.resize(g.nodes.size());
    for (size_t i = 0; i < g.nodes.size(); ++i) {
      g.origPtrs[i].resize(offs.size());
      for (size_t k = 0; k < offs.size(); ++k) {
        const uintptr_t dq = deviceAddrOf(readPtrValue(g.nodes[i] + offs[k]));
        if (dq) mirrorPatch(g.devs[i], offs[k], dq);
        // the slot now holds dq (patched) or the uploaded host bytes (foreign/null pointee, unpatched)
        g.origPtrs[i][k] = dq ? dq : reinterpret_cast<uintptr_t>(readPtrValue(g.nodes[i] + offs[k]));
      }
    }
    if (debug) std::fprintf(stderr, "[SMA] mirrorGraph(root=%p, nPtr=%zu) -> %zu nodes\n", root, nPtr, g.nodes.size());
    const uintptr_t rootDev = deviceAddrOf(static_cast<const char *>(root));
    mirroredGraphs[root] = std::move(g);
    return rootDev;
  }

  void unmirrorReadGraph(const void *root) {
    const auto table = exclusive();
    const auto it = mirroredGraphs.find(root);
    if (it == mirroredGraphs.end()) return;
    const MirroredGraph &g = it->second;
    const std::vector<size_t> &offs = g.ptrOffsets; // sorted at mirror time; aligns with origPtrs
    std::vector<size_t> sizes(g.nodes.size());
    for (size_t i = 0; i < g.nodes.size(); ++i)
      sizes[i] = localReflect(g.nodes[i]).sizeInBytes;
    // inverse of mirrorGraph's deviceAddrOf: a device address back to the host interior it mirrors
    const auto hostOf = [&](const uintptr_t dev) -> std::optional<const char *> {
      if (!dev) return static_cast<const char *>(nullptr);
      for (size_t j = 0; j < g.devs.size(); ++j)
        if (sizes[j] && dev >= g.devs[j] && dev < g.devs[j] + sizes[j]) return g.nodes[j] + (dev - g.devs[j]);
      return std::nullopt;
    };
    for (size_t i = 0; i < g.nodes.size(); ++i) {
      const size_t sz = sizes[i];
      if (!sz) continue;
      std::vector<char> buf(sz);
      remoteRead(buf.data(), g.devs[i], 0, sz);
      char *host = const_cast<char *>(g.nodes[i]);
      size_t pos = 0;
      for (size_t k = 0; k < offs.size(); ++k) {
        const size_t off = offs[k];
        if (off + sizeof(uintptr_t) > sz) break;
        if (off > pos) std::memcpy(host + pos, buf.data() + pos, off - pos); // non-pointer gap
        // a pointer slot holds a device address; translate it back only when the kernel changed it, so a
        // slot the device never wrote (a foreign/sentinel pointer) keeps its valid host pointer
        const uintptr_t devVal = readAt<uintptr_t>(buf.data() + off);
        if (devVal != g.origPtrs[i][k])
          if (const auto h = hostOf(devVal)) {
            const char *hp = *h;
            std::memcpy(host + off, &hp, sizeof(uintptr_t));
          }
        pos = off + sizeof(uintptr_t);
      }
      if (pos < sz) std::memcpy(host + pos, buf.data() + pos, sz - pos);
    }
  }
};

} // namespace polyregion::polyrt
