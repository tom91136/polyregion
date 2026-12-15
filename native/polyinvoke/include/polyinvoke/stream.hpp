#pragma once

#include <cmath>

#include "aspartame/all.hpp"
#include "fmt/format.h"
#include "magic_enum/magic_enum.hpp"

#include "polyinvoke/runtime.h"
#include "polyregion/concurrency_utils.hpp"

// NOLINTBEGIN(modernize-use-designated-initializers)

namespace polyregion::stream {

using namespace aspartame;

using namespace polyregion::runtime;
using namespace polyregion::invoke;
using namespace polyregion::concurrency_utils;

template <typename N> constexpr std::tuple<N, N, N, N> expectedResult(size_t times, size_t size, N a, N scalar) {
  N goldA = a;
  N goldB{};
  N goldC{};
  N goldSum = {};

  for (size_t i = 0; i < times; i++) {
    goldC = goldA;
    goldB = scalar * goldC;
    goldC = goldA + goldB;
    goldA = goldB + (scalar * goldC);
  }
  goldSum += goldA * goldB * size;
  return {goldA, goldB, goldC, goldSum};
}

template <typename N> static constexpr N StartA = 0.1;
template <typename N> static constexpr N StartB = 0.2;
template <typename N> static constexpr N StartC = 0.0;
template <typename N> static constexpr N StartScalar = 0.4;

template <typename T> struct Kernels {
  T copy, mul, add, triad, dot;
};

template <typename T, typename FValidate, typename FValidateSum>
void validate(size_t size, size_t times, FValidate fValidate, FValidateSum fValidateSum, const std::vector<T> &a, const std::vector<T> &b,
              const std::vector<T> &c, const std::vector<T> &sums) {
  auto [expectedA, expectedB, expectedC, expectedSum] = expectedResult(times, size, StartA<T>, StartScalar<T>);

  auto error = [](const auto &xs, const auto &expected) {
    return (xs | map([&](const auto &x) { return std::fabs(x - expected); }) | sum()) / xs.size();
  };
  auto eps = std::numeric_limits<T>::epsilon() * 100.0;
  const auto check = [&](const char *name, const std::vector<T> &xs, T expected) {
    const auto err = error(xs, expected);
    if (!(err < eps)) {
      size_t bad = 0, shown = 0;
      for (size_t i = 0; i < xs.size(); i++) {
        if (std::fabs(xs[i] - expected) > eps) {
          if (shown++ < 12) fmt::print(stderr, "    {}[{}] = {:.17} want {:.17}\n", name, i, xs[i], expected);
          bad++;
        }
      }
      fmt::print(stderr, "  {}: {}/{} bad elements\n", name, bad, xs.size());
    }
    fValidate(err, eps);
  };
  check("a", a, expectedA);
  check("b", b, expectedB);
  check("c", c, expectedC);
  const auto reducedSum = sums ^ sum();
  fValidateSum(std::fabs((reducedSum - expectedSum) / expectedSum));
}

template <typename T>
void renderElapsed(std::string title, Type tpe, size_t size, size_t times, const Kernels<std::vector<double>> &elapsed,
                   const std::vector<std::string> &extraLines) {

  const auto sizesMB = Kernels<double>{.copy = static_cast<double>(2 * sizeof(T) * size) / 1000 / 1000,  //
                                       .mul = static_cast<double>(2 * sizeof(T) * size) / 1000 / 1000,   //
                                       .add = static_cast<double>(3 * sizeof(T) * size) / 1000 / 1000,   //
                                       .triad = static_cast<double>(3 * sizeof(T) * size) / 1000 / 1000, //
                                       .dot = static_cast<double>(2 * sizeof(T) * size) / 1000 / 1000};

  const auto bandwidth = [&](const auto &f) { return *f(sizesMB) / *(*f(elapsed) ^ min()); };

  fmt::print(stderr,
             "===BabelStream ({})===\n"
             "Running kernels {} times\n"
             "Precision: {}\n"
             "Array size: {:.3f} MB (={:.3f} GB)\n"
             "Total size: {:.3f} MB (={:.3f} GB)\n",
             title, times, magic_enum::enum_name(tpe), sizesMB.copy / 2, sizesMB.copy / 2 / 1000, sizesMB.triad, sizesMB.triad / 1000);
  for (const auto &ln : extraLines)
    fmt::print(stderr, "{}\n", ln);

  fmt::print(stderr,
             "Function MBytes/sec\n"
             "Copy     {:.3f}\n"
             "Mul      {:.3f}\n"
             "Add      {:.3f}\n"
             "Triad    {:.3f}\n"
             "Dot      {:.3f}\n",
             bandwidth([](const auto &x) { return &x.copy; }), bandwidth([](const auto &x) { return &x.mul; }),
             bandwidth([](const auto &x) { return &x.add; }), bandwidth([](const auto &x) { return &x.triad; }),
             bandwidth([](const auto &x) { return &x.dot; }));
}

template <typename T>
Kernels<std::vector<double>> dispatch(Type tpe, size_t size, size_t times, size_t groups, bool threaded, DeviceQueue &q,
                                      const Kernels<std::pair<std::string, std::string>> &specs, size_t sumGroups, void *begins_d,
                                      void *ends_d, void *a_d, void *b_d, void *c_d, void *sum_d) {
  T scalar = StartScalar<T>;

  Kernels<std::vector<double>> elapsed{
      .copy = std::vector<double>(times),
      .mul = std::vector<double>(times),
      .add = std::vector<double>(times),
      .triad = std::vector<double>(times),
      .dot = std::vector<double>(times),
  };
  const auto invoke = [&](const auto &acc, const std::pair<std::string, std::string> &spec, const Policy &policy, const ArgBuffer &buffer) {
    return [&](const auto &h) {
      auto _buffer = buffer;
      if (threaded) _buffer.prepend({{Type::IntS64, nullptr}, {Type::Ptr, &begins_d}, {Type::Ptr, &ends_d}});

      const auto t1 = std::chrono::high_resolution_clock::now();
      q.enqueueInvokeAsync(spec.first, spec.second, _buffer, policy, [&, t1] {
        const auto t2 = std::chrono::high_resolution_clock::now();
        acc(elapsed, std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count());
        h();
      });
    };
  };

  const Policy forPolicy = threaded ? Policy{{groups, 1, 1}, {}} //
                                    : Policy{{size / groups, 1, 1}, {{{groups, 1, 1}, {}}}};
  const Policy dotPolicy = threaded ? Policy{{groups, 1, 1}, {}} //
                                    : Policy{{sumGroups, 1, 1}, {{{groups, 1, 1}, sizeof(T) * groups}}};
  // G=256 * L=2

  for (size_t i = 0; i < times; i++) {
    waitAll(10000,
            invoke([=](auto &acc, const auto &x) { acc.copy[i] = x; }, specs.copy, forPolicy,
                   {{Type::Ptr, &a_d}, {Type::Ptr, &b_d}, {Type::Ptr, &c_d}, {Type::Void, {}}}),
            invoke([=](auto &acc, const auto &x) { acc.mul[i] = x; }, specs.mul, forPolicy,
                   {{Type::Ptr, &a_d}, {Type::Ptr, &b_d}, {Type::Ptr, &c_d}, {tpe, &scalar}, {Type::Void, {}}}),
            invoke([=](auto &acc, const auto &x) { acc.add[i] = x; }, specs.add, forPolicy,
                   {{Type::Ptr, &a_d}, {Type::Ptr, &b_d}, {Type::Ptr, &c_d}, {Type::Void, {}}}),
            invoke([=](auto &acc, const auto &x) { acc.triad[i] = x; }, specs.triad, forPolicy,
                   {{Type::Ptr, &a_d}, {Type::Ptr, &b_d}, {Type::Ptr, &c_d}, {tpe, &scalar}, {Type::Void, {}}}),
            invoke([=](auto &acc, const auto &x) { acc.dot[i] = x; }, specs.dot, dotPolicy,
                   threaded ? ArgBuffer{{Type::Ptr, &a_d}, {Type::Ptr, &b_d}, {Type::Ptr, &c_d}, {Type::Ptr, &sum_d}, {Type::Void, {}}}
                            : ArgBuffer{{Type::Ptr, &a_d},
                                        {Type::Ptr, &b_d},
                                        {Type::Ptr, &c_d},
                                        {Type::Ptr, &sum_d},
                                        {Type::Scratch, {}},
                                        {Type::IntS32, &size},
                                        {Type::Void, {}}})

    );
  }

  return elapsed;
}

template <typename T> struct StreamBuffers {
  std::vector<T> &a, &b, &c, &sum;
  size_t sumGroups;
  void *begins_d, *ends_d, *a_d, *b_d, *c_d, *sum_d;
};

template <typename T, typename FValidate, typename FValidateSum, typename CopyIn, typename CopyOut, typename Release>
void runStreamCommon(Type tpe, size_t size, size_t times, size_t groups, const std::string &title, Device &d, bool threaded, DeviceQueue &q,
                     const Kernels<std::pair<std::string, std::string>> &specs, bool verbose, FValidate fValidate,
                     FValidateSum fValidateSum, const StreamBuffers<T> &buffers, CopyIn copyIn, CopyOut copyOut, Release release) {
  const auto h2dT1 = std::chrono::high_resolution_clock::now();
  copyIn();
  const auto h2dElapsed =
      std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::high_resolution_clock::now() - h2dT1).count();

  const auto elapsed =
      dispatch<T>(tpe, size, times, groups, threaded, q, specs, buffers.sumGroups, reinterpret_cast<void *>(buffers.begins_d),
                  reinterpret_cast<void *>(buffers.ends_d), reinterpret_cast<void *>(buffers.a_d), reinterpret_cast<void *>(buffers.b_d),
                  reinterpret_cast<void *>(buffers.c_d), reinterpret_cast<void *>(buffers.sum_d));

  const auto d2hT1 = std::chrono::high_resolution_clock::now();
  copyOut();
  const auto d2hElapsed =
      std::chrono::duration_cast<std::chrono::duration<double>>(std::chrono::high_resolution_clock::now() - d2hT1).count();

  release();

  validate<T, FValidate, FValidateSum>(size, times, fValidate, fValidateSum, buffers.a, buffers.b, buffers.c, buffers.sum);

  if (verbose)
    renderElapsed<T>(title + "; " + d.name() + " #" + std::to_string(d.id()), tpe, size, times, elapsed,
                     {"D2H = " + std::to_string(d2hElapsed) + "s", "H2D = " + std::to_string(h2dElapsed) + "s"});
}

template <typename T, typename FValidate, typename FValidateSum>
void runStream(Type tpe, size_t size, size_t times, size_t groups, const std::string &title, PlatformKind kind, Device &d,
               const Kernels<std::pair<std::string, std::string>> &specs, bool verbose, FValidate fValidate, FValidateSum fValidateSum) {

  bool threaded = kind == PlatformKind::HostThreaded;

  auto [begin, end] = splitStaticExclusive<int64_t>(0, static_cast<int64_t>(size), static_cast<int64_t>(groups));
  auto begins_d = threaded ? d.mallocDeviceTyped<int64_t>(begin.size(), Access::RO) : 0;
  auto ends_d = threaded ? d.mallocDeviceTyped<int64_t>(end.size(), Access::RO) : 0;
  auto sumGroups = threaded ? groups : 256;

  auto a_d = d.mallocDeviceTyped<T>(size, Access::RW);
  auto b_d = d.mallocDeviceTyped<T>(size, Access::RW);
  auto c_d = d.mallocDeviceTyped<T>(size, Access::RW);
  auto sum_d = d.mallocDeviceTyped<T>(sumGroups, Access::RW);

  auto q = d.createQueue(std::chrono::seconds(10));

  std::vector<T> a(size, StartA<T>);
  std::vector<T> b(size, StartB<T>);
  std::vector<T> c(size, StartC<T>);
  std::vector<T> sum(sumGroups, {});

  runStreamCommon<T, FValidate, FValidateSum>(
      tpe, size, times, groups, title, d, threaded, *q, specs, verbose, fValidate, fValidateSum,
      StreamBuffers<T>{a, b, c, sum, sumGroups, reinterpret_cast<void *>(begins_d), reinterpret_cast<void *>(ends_d),
                       reinterpret_cast<void *>(a_d), reinterpret_cast<void *>(b_d), reinterpret_cast<void *>(c_d),
                       reinterpret_cast<void *>(sum_d)},
      [&] {
        waitAllN([&, begin = begin, end = end](const auto &h) {
          if (threaded) {
            q->enqueueHostToDeviceAsyncTyped(begin.data(), begins_d, begin.size(), h());
            q->enqueueHostToDeviceAsyncTyped(end.data(), ends_d, end.size(), h());
          }
          q->enqueueHostToDeviceAsyncTyped(a.data(), a_d, size, h());
          q->enqueueHostToDeviceAsyncTyped(b.data(), b_d, size, h());
          q->enqueueHostToDeviceAsyncTyped(c.data(), c_d, size, h());
          q->enqueueHostToDeviceAsyncTyped(sum.data(), sum_d, sumGroups, h());
        });
      },
      [&] {
        waitAllN([&](const auto &h) {
          q->enqueueDeviceToHostAsyncTyped(a_d, a.data(), size, h());
          q->enqueueDeviceToHostAsyncTyped(b_d, b.data(), size, h());
          q->enqueueDeviceToHostAsyncTyped(c_d, c.data(), size, h());
          q->enqueueDeviceToHostAsyncTyped(sum_d, sum.data(), sumGroups, h());
        });
      },
      [&] {
        d.freeAllDevice(a_d, b_d, c_d, sum_d);
        if (threaded) d.freeAllDevice(begins_d, ends_d);
      });
}

template <typename T, typename FValidate, typename FValidateSum>
void runStreamShared(Type tpe, size_t size, size_t times, size_t groups, const std::string &title, PlatformKind kind, Device &d,
                     const Kernels<std::pair<std::string, std::string>> &specs, bool verbose, FValidate fValidate,
                     FValidateSum fValidateSum) {

  if (auto checkAlloc = d.mallocShared(1, Access::RW); checkAlloc) {
    d.freeShared(*checkAlloc);
  } else {
    fmt::print(stderr, "shared allocation unsupported for device: {}, skipping...\n", d.name());
    return;
  }
  const bool threaded = kind == PlatformKind::HostThreaded;

  auto [begin, end] = splitStaticExclusive<int64_t>(0, static_cast<int64_t>(size), static_cast<int64_t>(groups));
  auto begins_o = threaded ? d.mallocSharedTyped<int64_t>(begin.size(), Access::RO) : std::optional<int64_t *>{nullptr};
  auto ends_o = threaded ? d.mallocSharedTyped<int64_t>(end.size(), Access::RO) : std::optional<int64_t *>{nullptr};
  const auto sumGroups = threaded ? groups : 256;

  auto a_o = d.mallocSharedTyped<T>(size, Access::RW);
  auto b_o = d.mallocSharedTyped<T>(size, Access::RW);
  auto c_o = d.mallocSharedTyped<T>(size, Access::RW);
  auto sum_o = d.mallocSharedTyped<T>(sumGroups, Access::RW);
  if (!begins_o || !ends_o || !a_o || !b_o || !c_o || !sum_o) {
    const auto release = [&](const auto &p) {
      if (p && *p) d.freeShared(*p);
    };
    release(begins_o), release(ends_o), release(a_o), release(b_o), release(c_o), release(sum_o);
    fmt::print(stderr, "shared allocation of {} elements failed for device: {}, skipping...\n", size, d.name());
    return;
  }
  auto begins_d = *begins_o, ends_d = *ends_o;
  auto a_d = *a_o, b_d = *b_o, c_d = *c_o, sum_d = *sum_o;

  auto q = d.createQueue(std::chrono::seconds(10));

  std::vector<T> a(size, StartA<T>);
  std::vector<T> b(size, StartB<T>);
  std::vector<T> c(size, StartC<T>);
  std::vector<T> sum(sumGroups, {});

  runStreamCommon<T, FValidate, FValidateSum>(
      tpe, size, times, groups, title, d, threaded, *q, specs, verbose, fValidate, fValidateSum,
      StreamBuffers<T>{a, b, c, sum, sumGroups, begins_d, ends_d, a_d, b_d, c_d, sum_d},
      [&] {
        if (threaded) {
          std::memcpy(begins_d, begin.data(), begin.size() * sizeof(int64_t));
          std::memcpy(ends_d, end.data(), end.size() * sizeof(int64_t));
        }
        std::memcpy(a_d, a.data(), size * sizeof(T));
        std::memcpy(b_d, b.data(), size * sizeof(T));
        std::memcpy(c_d, c.data(), size * sizeof(T));
        std::memcpy(sum_d, sum.data(), sumGroups * sizeof(T));
      },
      [&] {
        std::memcpy(a.data(), a_d, size * sizeof(T));
        std::memcpy(b.data(), b_d, size * sizeof(T));
        std::memcpy(c.data(), c_d, size * sizeof(T));
        std::memcpy(sum.data(), sum_d, sumGroups * sizeof(T));
      },
      [&] {
        d.freeAllShared(a_d, b_d, c_d, sum_d);
        if (threaded) d.freeAllShared(begins_d, ends_d);
      });
}
} // namespace polyregion::stream

// NOLINTEND(modernize-use-designated-initializers)
