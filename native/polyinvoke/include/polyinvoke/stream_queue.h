#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "runtime.h"

namespace polyregion::invoke {

template <typename Api> class StreamDeviceQueue : public DeviceQueue {
protected:
  using Stream = typename Api::Stream;
  using Function = typename Api::Function;

  detail::CountingLatch latch;
  Stream stream{};
  const std::chrono::duration<int64_t> timeout;

  virtual void prepare() {}
  virtual void afterCopy() {}
  virtual void afterLaunch() {}
  virtual void waitBlocking() { Api::streamSynchronize(stream); }
  virtual Function resolveFunction(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types) = 0;

  void enqueueCallback(const MaybeCallback &cb) {
    if (!cb) return;
    prepare();
    Api::streamAddCallback(
        stream,
        [](Stream, typename Api::Error e, void *data) {
          Api::check(e);
          detail::CountedCallbackHandler::instance().consume(data);
        },
        detail::CountedCallbackHandler::instance().createHandle(countedCallback(cb, latch)));
  }

public:
  explicit StreamDeviceQueue(const std::chrono::duration<int64_t> &timeout) : latch(timeout), timeout(timeout) {}
  ~StreamDeviceQueue() override = default;

  void enqueueDeviceToDeviceAsync(uintptr_t src, size_t srcOffset, uintptr_t dst, size_t dstOffset, size_t size,
                                  const MaybeCallback &cb) override {
    POLYINVOKE_TRACE();
    prepare();
    Api::memcpyDtoDAsync(dst + dstOffset, src + srcOffset, size, stream);
    enqueueCallback(cb);
  }
  void enqueueHostToDeviceAsync(const void *src, uintptr_t dst, size_t dstOffset, size_t size, const MaybeCallback &cb) override {
    POLYINVOKE_TRACE();
    prepare();
    Api::memcpyHtoDAsync(dst + dstOffset, src, size, stream);
    afterCopy();
    enqueueCallback(cb);
  }
  void enqueueDeviceToHostAsync(uintptr_t src, size_t srcOffset, void *dst, size_t size, const MaybeCallback &cb) override {
    POLYINVOKE_TRACE();
    prepare();
    Api::memcpyDtoHAsync(dst, src + srcOffset, size, stream);
    afterCopy();
    enqueueCallback(cb);
  }
  void enqueueInvokeAsync(const std::string &moduleName, const std::string &symbol, const std::vector<Type> &types,
                          std::vector<std::byte> argData, const Policy &policy, const MaybeCallback &cb) override {
    POLYINVOKE_TRACE();
    prepare();
    requireVoidReturn(Api::prefix(), types);
    auto *fn = resolveFunction(moduleName, symbol, types);
    const auto [block, sharedMem] = policy.local.value_or(std::pair{Dim3{}, 0});
    const auto argPtrs = detail::argDataAsPointers(types, argData);
    const auto packed = physicalArgs(types);
    std::vector<void *> args;
    args.reserve(packed.size());
    for (const auto &arg : packed)
      args.emplace_back(argPtrs[arg.logical]);
    Api::launch(fn, policy.global, block, sharedMem, stream, args.data());
    afterLaunch();
    enqueueCallback(cb);
  }
  void enqueueWaitBlocking() override {
    POLYINVOKE_TRACE();
    prepare();
    waitBlocking();
  }
};

} // namespace polyregion::invoke
