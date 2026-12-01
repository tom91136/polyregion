#include <cstdint>
#include <vector>

#include "polyinvoke/ffi_invoke.h"

#include "polytest/test_case.hpp"

using polyregion::invoke::Type;
using polyregion::polytest::cases::Context;
using polyregion::polytest::cases::Task;

namespace {

template <typename T> T identity(T x) { return x; }

template <typename T> bool returnsThroughFfi(const Type type, T arg) {
  T out{};
  std::vector<void *> args{&arg, &out};
  polyregion::invoke::object::ffiInvoke("test", reinterpret_cast<uint64_t>(&identity<T>), {type, type}, args);
  return out == arg;
}

int runNarrowReturns() {
  Context ctx;
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<bool>(Type::Bool1, true), "bool return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<int8_t>(Type::IntS8, -2), "int8 return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<uint8_t>(Type::IntU8, 0xa5), "uint8 return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<int16_t>(Type::IntS16, -2), "int16 return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<uint32_t>(Type::IntU32, 0x89abcdefu), "uint32 return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<int64_t>(Type::IntS64, -0x123456789LL), "int64 return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<float>(Type::Float32, 1.5f), "float return did not survive ffiInvoke");
  POLYTEST_CHECK_S(ctx, returnsThroughFfi<double>(Type::Float64, -2.25), "double return did not survive ffiInvoke");
  return ctx.failed ? 1 : 0;
}

std::vector<Task> discoverAll() {
  return {
      Task{"ffi-narrow-return-slot", "", &runNarrowReturns},
  };
}

} // namespace

POLYTEST_DISCOVER(discoverAll)
