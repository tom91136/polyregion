#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "polyregion/conventions.h"
#include "polyrt/rt.h"

namespace polyregion::polyrt {

inline constexpr size_t assertCodeBytes = sizeof(uint32_t); // LE prefix before the message
inline constexpr size_t assertBufferBytes = assertCodeBytes + conventions::AssertMessageLimit;

struct AssertReason {
  bool raised;
  uint32_t code;
  std::string message;
  bool truncated;
};

inline thread_local std::optional<AssertReason> packageAssert{};

inline void capturePackageAssert(const AssertReason &reason) {
  if (reason.raised && reason.code == static_cast<uint32_t>(invoke::AssertCode::Exception) && !packageAssert) packageAssert = reason;
}

inline std::optional<AssertReason> takePackageAssert() { return std::exchange(packageAssert, std::nullopt); }

class AssertSink {
  mutable std::mutex mutex;
  AssertReason last{};
  std::atomic<bool> flag{false};

public:
  void reset() {
    flag.store(false, std::memory_order_relaxed);
    const std::scoped_lock guard(mutex);
    last = {};
  }
  void record(const AssertReason &reason) {
    if (!reason.raised) return;
    const std::scoped_lock guard(mutex);
    last = reason;
    flag.store(true, std::memory_order_relaxed);
  }
  void record(const uint32_t code, const char *message) {
    record({.raised = true, .code = code, .message = message ? std::string(message) : std::string(), .truncated = false});
  }
  bool raised() const { return flag.load(std::memory_order_relaxed); }
  AssertReason reason() const {
    const std::scoped_lock guard(mutex);
    return last;
  }
  uint32_t takeCode() {
    const std::scoped_lock guard(mutex);
    const uint32_t code = last.code;
    last.code = 0;
    return code;
  }
};

inline AssertReason decodeAssertBuffer(const uint8_t *buf) {
  const uint32_t code = uint32_t(buf[0]) | (uint32_t(buf[1]) << 8) | (uint32_t(buf[2]) << 16) | (uint32_t(buf[3]) << 24);
  const auto *msg = reinterpret_cast<const char *>(buf + assertCodeBytes);
  const size_t len = ::strnlen(msg, conventions::AssertMessageLimit);
  return {
      .raised = code != 0 || len != 0, .code = code, .message = std::string(msg, len), .truncated = len == conventions::AssertMessageLimit};
}

inline void logAssertReason(const AssertReason &r, const char *fn, const char *moduleId) {
  if (r.raised)
    log(DebugLevel::Info, "<%s:%s> kernel asserted: code=%u message=\"%s\"%s", fn, moduleId, r.code, r.message.c_str(),
        r.truncated ? " (truncated)" : "");
}

inline void reportAssert(const AssertReason &reason, AssertSink &sink, const char *fn, const char *moduleId) {
  logAssertReason(reason, fn, moduleId);
  sink.record(reason);
}

inline void bindAssertError(invoke::ArgBuffer &buffer, const bool asserts, uintptr_t &errDev) {
  if (asserts) buffer.append(invoke::Type::Ptr, &errDev);
}

inline void appendArgTerminator(invoke::ArgBuffer &buffer) { buffer.append(invoke::Type::Void, nullptr); }

POLYREGION_RT_PROTECT POLYREGION_EXPORT uintptr_t acquireErrorBlock(ExecutionContext &context);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void releaseErrorBlock(ExecutionContext &context, uintptr_t block, bool dirty);
POLYREGION_RT_PROTECT POLYREGION_EXPORT void discardErrorBlock(ExecutionContext &context, uintptr_t block);

inline uintptr_t allocAssertBuffer(ExecutionContext &context) { return acquireErrorBlock(context); }

inline AssertReason readAssertBuffer(ExecutionContext &context, const uintptr_t errDev) {
  std::vector<uint8_t> buf(assertBufferBytes, 0);
  try {
    context.queue->enqueueDeviceToHostAsyncTyped(errDev, buf.data(), assertBufferBytes, {});
    context.wait();
  } catch (...) {
    discardErrorBlock(context, errDev);
    throw;
  }
  releaseErrorBlock(context, errDev, std::any_of(buf.begin(), buf.end(), [](const uint8_t byte) { return byte != 0; }));
  return decodeAssertBuffer(buf.data());
}

} // namespace polyregion::polyrt
