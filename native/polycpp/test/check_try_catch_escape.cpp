#pragma region case: escaping-scalar-keeps-value
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=0 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 2

#pragma region case: escaping-runtime-error-keeps-message
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=1 -o {output} {input}
#pragma region do: {output}
#pragma region requires: boom

#pragma region case: escaping-user-exception-keeps-type
#pragma region offload-only
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=2 -o {output} {input}
#pragma region do: {output}
#pragma region requires: Err Err

#pragma region case: escaping-user-exception-is-not-a-scalar
#pragma region offload-only
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=3 -o {output} {input}
#pragma region do: {output}
#pragma region requires: Err Err

#pragma region case: escaping-bool-keeps-value
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=4 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 1

#pragma region case: escaping-char-keeps-its-type
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=5 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 97 -2

#pragma region case: stdpar-throw-reaches-caller
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=6 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 7 7

#pragma region case: second-launch-after-throw
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=7 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 7 20

#pragma region case: threaded-package-throw-and-success
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=8 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 7 1

#pragma region case: cross-path-throw-and-package-success
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=9 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 9 1

#pragma region case: same-thread-stale-capture
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -DCHECK_KIND=10 -o {output} {input}
#pragma region do: {output}
#pragma region requires: 9 1 7

#ifndef CHECK_KIND
  #define CHECK_KIND 0
#endif

#include <cstdio>
#include <exception>
#include <execution>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "test_utils.h"

struct Err {
  int code;
};

using polyregion::polystl::details::DeviceException;

int main() {
#if CHECK_KIND == 0
  int caught = 0;
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw 2;
      return 0;
    });
  } catch (int e) {
    caught = e;
  }
  std::printf("%d", caught);
#elif CHECK_KIND == 1
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw std::runtime_error("boom");
      return 0;
    });
  } catch (const std::exception &e) {
    std::printf("%s", e.what());
  }
#elif CHECK_KIND == 2
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw Err{5};
      return 0;
    });
  } catch (const DeviceException &e) {
    std::printf("%s %s", e.typeName.c_str(), e.what());
  } catch (Err) {
    std::printf("native Err");
  }
#elif CHECK_KIND == 3
  try {
    __polyregion_offload_f1__([=]() -> int {
      const Err value{5};
      throw value;
      return 0;
    });
  } catch (const DeviceException &e) {
    std::printf("%s %s", e.typeName.c_str(), e.what());
  } catch (Err) {
    std::printf("native Err");
  }
#elif CHECK_KIND == 4
  bool caught = false;
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw true;
      return 0;
    });
  } catch (bool e) {
    caught = e;
  }
  std::printf("%d", caught ? 1 : 0);
#elif CHECK_KIND == 5
  int plain = 0;
  int signedValue = 0;
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw char('a');
      return 0;
    });
  } catch (char e) {
    plain = e;
  }
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw static_cast<signed char>(-2);
      return 0;
    });
  } catch (signed char e) {
    signedValue = e;
  }
  std::printf("%d %d", plain, signedValue);
#elif CHECK_KIND == 6
  int parCaught = 0;
  int parUnseqCaught = 0;
  std::vector<int> xs(8, 0);
  try {
    std::for_each(std::execution::par, xs.begin(), xs.end(), [](int &x) {
      x = 1;
      throw 7;
    });
  } catch (int e) {
    parCaught = e;
  }
  try {
    std::for_each(std::execution::par_unseq, xs.begin(), xs.end(), [](int &x) {
      x = 2;
      throw 7;
    });
  } catch (int e) {
    parUnseqCaught = e;
  }
  std::printf("%d %d", parCaught, parUnseqCaught);
#elif CHECK_KIND == 7
  std::vector<int> xs(4, 0);
  int *data = xs.data();
  int first = 0;
  try {
    std::for_each(std::execution::par_unseq, xs.begin(), xs.end(), [=](int &x) {
      if (data[0] == 0) throw 7;
      x = 1;
    });
  } catch (int e) {
    first = e;
  }
  const int bias = 5;
  std::for_each(std::execution::par_unseq, xs.begin(), xs.end(), [=](int &x) { x = bias; });
  int sum = 0;
  for (int x : xs)
    sum += x;
  std::printf("%d %d", first, sum);
#elif CHECK_KIND == 8
  int caught = 0;
  int ok = 1;
  std::vector<int> thrown(4, 0);
  std::vector<int> succeeded(4, 0);
  std::mutex launch;
  std::thread thrower([&] {
    try {
      const std::lock_guard<std::mutex> guard(launch);
      std::for_each(std::execution::par_unseq, thrown.begin(), thrown.end(), [](int &x) {
        x = 1;
        throw 7;
      });
    } catch (int e) {
      caught = e;
    }
  });
  std::thread runner([&] {
    for (int k = 0; k < 100; ++k) {
      const int bias = k & 3;
      const std::lock_guard<std::mutex> guard(launch);
      std::for_each(std::execution::par_unseq, succeeded.begin(), succeeded.end(), [=](int &x) { x = bias; });
      for (int x : succeeded)
        if (x != bias) ok = 0;
    }
  });
  thrower.join();
  runner.join();
  std::printf("%d %d", caught, ok);
#elif CHECK_KIND == 9
  int builtIn = 0;
  int ok = 1;
  std::vector<int> succeeded(4, 0);
  std::mutex launch;
  std::thread thrower([&] {
    try {
      const std::lock_guard<std::mutex> guard(launch);
      __polyregion_offload_f1__([=]() -> int {
        throw 9;
        return 0;
      });
    } catch (int e) {
      builtIn = e;
    }
  });
  std::thread runner([&] {
    for (int k = 0; k < 100; ++k) {
      const int bias = k & 3;
      const std::lock_guard<std::mutex> guard(launch);
      std::for_each(std::execution::par_unseq, succeeded.begin(), succeeded.end(), [=](int &x) { x = bias; });
      for (int x : succeeded)
        if (x != bias) ok = 0;
    }
  });
  thrower.join();
  runner.join();
  std::printf("%d %d", builtIn, ok);
#elif CHECK_KIND == 10
  int builtIn = 0;
  try {
    __polyregion_offload_f1__([=]() -> int {
      throw 9;
      return 0;
    });
  } catch (int e) {
    builtIn = e;
  }
  int success = 1;
  std::vector<int> values(4, 0);
  std::for_each(std::execution::par_unseq, values.begin(), values.end(), [](int &x) { x = 5; });
  for (int x : values)
    if (x != 5) success = 0;
  int caught = 0;
  try {
    std::for_each(std::execution::par_unseq, values.begin(), values.end(), [](int &x) {
      x = 1;
      throw 7;
    });
  } catch (int e) {
    caught = e;
  }
  std::printf("%d %d %d", builtIn, success, caught);
#else
  #error "CHECK_KIND undefined"
#endif
  return 0;
}
