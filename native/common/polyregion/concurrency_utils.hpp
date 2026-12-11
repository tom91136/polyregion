#pragma once

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

#include "polyregion/env_keys.h"

namespace polyregion::concurrency_utils {

namespace details {
[[noreturn]] inline void waitTimeout(const char *name, size_t millis) {
  std::fprintf(stderr, "%s: timed out after %zums\n", name, millis);
  std::abort();
}

inline size_t scaledMillis(size_t millis) {
  static const size_t scale = [] {
    const char *value = std::getenv(env::PolytestTimeoutScale);
    char *end = nullptr;
    const auto parsed = value ? std::strtoull(value, &end, 10) : 0;
    return value && *value != '\0' && *end == '\0' && parsed > 0 ? static_cast<size_t>(parsed) : size_t{1};
  }();
  return millis * scale;
}
} // namespace details

template <typename F> static void waitAll(F f, size_t timeoutMillis = 10000) {
  timeoutMillis = details::scaledMillis(timeoutMillis);
  std::atomic_size_t pending(1);
  std::condition_variable cv;
  std::mutex mutex;

  const auto countdown = [&] {
    const std::scoped_lock lock(mutex);
    pending--;
    cv.notify_all();
  };
  const auto now = std::chrono::steady_clock::now();
  f(countdown);
  std::unique_lock lock(mutex);
  if (!cv.wait_until(lock, now + std::chrono::milliseconds(timeoutMillis), [&] { return pending == 0; }))
    details::waitTimeout("waitAll", timeoutMillis);
}

template <typename... Fs> static void waitAll(size_t timeoutMillis = 10000, Fs &&...fs) {
  ([&] { waitAll(fs, timeoutMillis); }(), ...);
}

template <typename F> static void waitAllN(F f, size_t timeoutMillis = 10000) {
  timeoutMillis = details::scaledMillis(timeoutMillis);
  std::atomic_size_t pending{0};
  std::condition_variable cv;
  const auto now = std::chrono::steady_clock::now();
  std::mutex mutex;

  f([&] {
    pending++;
    return [&] {
      const std::scoped_lock lock(mutex);
      pending--;
      cv.notify_all();
    };
  });
  std::unique_lock<std::mutex> lock(mutex);
  if (!cv.wait_until(lock, now + std::chrono::milliseconds(timeoutMillis), [&] { return pending == 0; }))
    details::waitTimeout("waitAllN", timeoutMillis);
}

template <typename T = int64_t> //
std::pair<std::vector<T>, std::vector<T>> splitStaticExclusive(T start, T end, T N) {
  static_assert(std::is_signed_v<T>, "Numeric type must be signed");
  assert(N >= 0);
  const auto range = std::abs(end - start);
  if (range == 0) return {{}, {}};
  else if (N == 1) return {{start}, {end}};
  else if (range < N) {
    std::vector<T> xs(range);
    std::vector<T> ys(range);
    for (T i = 0; i < range; ++i) {
      xs[i] = start + i;
      ys[i] = start + i + 1;
    }
    return {xs, ys};
  } else {
    std::vector<T> xs(N);
    std::vector<T> ys(N);
    const auto k = range / N;
    const auto m = range % N;
    for (T i = 0; i < N; ++i) {
      const auto a = (i * k) + (std::min)(i, m);
      const auto b = ((i + 1) * k) + (std::min)(i + 1, m);
      xs[i] = start + a;
      ys[i] = start + b;
    }
    return {xs, ys};
  }
}

template <typename T> constexpr T tripCountExclusive(T lowerBound, T upperBound, T step) {
  if (lowerBound >= upperBound) return 0;
  return (upperBound - lowerBound + (step - 1)) / step;
}

template <typename T> constexpr T zeroOffset(T induction, T lowerBound, T step) { return lowerBound + (induction * step); }

} // namespace polyregion::concurrency_utils
