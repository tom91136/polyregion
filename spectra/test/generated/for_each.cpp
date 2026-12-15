#pragma region case: for_each
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `for_each`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> data(n), ref(n);
  for (int i = 0; i < n; ++i) {
    data[i] = T((i * 37 + 11) % n);
    ref[i] = T(data[i] * 2);
  }
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T x) { return live ? T(x = T(x * 2)) : T{}; };
    } else {
      return [] SPECTRA_TEST_FN(T x) { return T(x = T(x * 2)); };
    }
  }();
  spectra::for_each<T>(data.data(), n, op);
  const bool ok = sameSeq(data, ref, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "for_each", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n200", 200);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n200", 200);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n200", 200);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n31", 31);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n32", 32);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n33", 33);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n255", 255);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n257", 257);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n777", 777);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n200/captured", 200);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n777/captured", 777);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
