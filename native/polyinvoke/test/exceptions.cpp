#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "polyinvoke/runtime.h"
#include "polyregion/env.h"

#include "polytest/test_case.hpp"

using namespace polyregion::invoke;
using polyregion::polytest::cases::Context;
using polyregion::polytest::cases::Task;

namespace {

int runLoaderWithoutDrivers() {
  Context ctx;
  const polyregion::env::ScopedEnv driverFiles("VK_DRIVER_FILES", "/nonexistent/polyregion_icd.json");
  const polyregion::env::ScopedEnv icdFilenames("VK_ICD_FILENAMES", "/nonexistent/polyregion_icd.json");
  try {
    const auto platform = Platform::of(Backend::Vulkan);
    POLYTEST_CHECK(ctx, std::holds_alternative<std::string>(platform));
  } catch (...) {
    POLYTEST_FAIL(ctx, "Vulkan platform creation threw instead of reporting the backend unavailable");
  }
  return ctx.failed ? 1 : 0;
}

int runLibcxxExceptionAsStdException() {
  Context ctx;
  try {
    (void)std::stoi("not a number");
    POLYTEST_FAIL(ctx, "std::stoi accepted a non-number");
  } catch (const std::exception &) {
  } catch (...) {
    POLYTEST_FAIL(ctx, "a libc++ exception did not match a std::exception handler");
  }
  try {
    (void)std::vector<int>{}.at(1);
    POLYTEST_FAIL(ctx, "std::vector::at accepted an out of range index");
  } catch (const std::out_of_range &) {
  } catch (...) {
    POLYTEST_FAIL(ctx, "a libc++ exception did not match a std::out_of_range handler");
  }
  return ctx.failed ? 1 : 0;
}

std::vector<Task> discoverAll() {
  return {Task{"vulkan-loader-without-drivers", "", &runLoaderWithoutDrivers},
          Task{"libcxx-exception-as-std-exception", "", &runLibcxxExceptionAsStdException}};
}

} // namespace

POLYTEST_DISCOVER(discoverAll)
