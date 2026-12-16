#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyinvoke/runtime.h"
#include "polyregion/concurrency_utils.hpp"

#include "kernels/generated_cpu_reloc_fma.hpp"
#include "kernels/generated_cpu_shared_fma.hpp"
#include "test_utils.h"

using namespace polyregion::invoke;
using namespace polyregion::test_utils;
using namespace polyregion::concurrency_utils;
using polyregion::polytest::cases::approxEqual;
using polyregion::polytest::cases::Context;
using polyregion::polytest::cases::Task;

namespace {

void runModuleLoadDuringQueue(Context &ctx, Backend backend, Platform &platform, Device &device, const ImageGroup &imageGroup) {
  if (imageGroup.size() != 1) {
    POLYTEST_FAIL(ctx, "expected exactly 1 image for fma kernel, got {} ({})", imageGroup.size(), magic_enum::enum_name(backend));
  }
  device.loadModule("module", imageGroup[0].second);
  auto q = device.createQueue(std::chrono::seconds(30));
  auto out_d = device.template mallocDeviceTyped<float>(1, Access::RW);

  std::atomic<bool> loading{true}, launched{false};
  std::thread launcher([&] {
    float a = 2.f, b = 3.f, c = 4.f;
    ArgBuffer buffer;
    prependTidArg(platform, buffer);
    buffer.append({{Type::Float32, &a}, {Type::Float32, &b}, {Type::Float32, &c}, {Type::Ptr, &out_d}, {Type::Void, {}}});
    do {
      waitAll([&](auto &h) { q->enqueueInvokeAsync("module", "_fma", buffer, {}, h); });
      launched.store(true, std::memory_order_release);
    } while (loading.load(std::memory_order_acquire));
  });
  while (!launched.load(std::memory_order_acquire))
    std::this_thread::yield();
  for (int i = 0; i < 1000; ++i)
    device.loadModule(fmt::format("module-{}", i), imageGroup[0].second);
  loading.store(false, std::memory_order_release);
  launcher.join();

  float out = {};
  waitAll([&](auto &h) { q->enqueueDeviceToHostAsyncTyped(out_d, &out, 1, h); });
  device.freeDevice(out_d);
  POLYTEST_CHECK_S(ctx, approxEqual(out, 10.f), "fma while modules were loading gave {} (backend={})", out, magic_enum::enum_name(backend));
  POLYTEST_CHECK_S(ctx, device.moduleLoaded("module-999"), "module loaded during a running queue is missing (backend={})",
                   magic_enum::enum_name(backend));
}

void runFirstResolveContention(Context &ctx, Backend backend, Platform &platform, Device &device, const ImageGroup &imageGroup) {
  if (imageGroup.size() != 1) {
    POLYTEST_FAIL(ctx, "expected exactly 1 image for fma kernel, got {} ({})", imageGroup.size(), magic_enum::enum_name(backend));
  }
  constexpr int modules = 256, threads = 4;
  for (int i = 0; i < modules; ++i)
    device.loadModule(fmt::format("module-{}", i), imageGroup[0].second);

  std::atomic<int> wrong{0};
  std::atomic<bool> go{false};
  std::vector<std::atomic<int>> arrived(modules);
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t)
    workers.emplace_back([&] {
      auto q = device.createQueue(std::chrono::seconds(30));
      auto out_d = device.template mallocDeviceTyped<float>(1, Access::RW);
      float a = 2.f, b = 3.f, c = 4.f, out = {};
      ArgBuffer buffer;
      prependTidArg(platform, buffer);
      buffer.append({{Type::Float32, &a}, {Type::Float32, &b}, {Type::Float32, &c}, {Type::Ptr, &out_d}, {Type::Void, {}}});
      while (!go.load(std::memory_order_acquire))
        std::this_thread::yield();
      for (int i = 0; i < modules; ++i) {
        const auto name = fmt::format("module-{}", i);
        ++arrived[i];
        while (arrived[i] < threads)
          std::this_thread::yield();
        waitAll([&](auto &h) { q->enqueueInvokeAsync(name, "_fma", buffer, {}, h); });
        waitAll([&](auto &h) { q->enqueueDeviceToHostAsyncTyped(out_d, &out, 1, h); });
        if (!approxEqual(out, 10.f)) ++wrong;
      }
      device.freeDevice(out_d);
    });
  go.store(true, std::memory_order_release);
  for (auto &worker : workers)
    worker.join();
  POLYTEST_CHECK_S(ctx, wrong == 0, "{} launches gave a wrong fma result under first-resolve contention (backend={})", wrong.load(),
                   magic_enum::enum_name(backend));
}

std::vector<Task> discoverAll() {
  return discoverMatrix({
      {"module-load-during-queue-cpu-reloc", generated::cpu_reloc::fma, {Backend::RelocatableObject}, &runModuleLoadDuringQueue},
      {"module-load-during-queue-cpu-shared", generated::cpu_shared::fma, {Backend::SharedObject}, &runModuleLoadDuringQueue},
      {"first-resolve-contention-cpu-shared", generated::cpu_shared::fma, {Backend::SharedObject}, &runFirstResolveContention},
  });
}

} // namespace

POLYTEST_DISCOVER(discoverAll)
