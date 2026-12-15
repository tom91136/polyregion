#pragma region case: exclusive_scan
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `exclusive_scan`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n), out(n, T(0)), ref(n);
  const T init = T(5);
  for (int i = 0; i < n; ++i)
    in[i] = T(i % 7);
  {
    T acc = init;
    for (int i = 0; i < n; ++i) {
      ref[i] = acc;
      acc = T(acc + in[i]);
    }
  }
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? T(a + b) : T{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return T(a + b); };
    }
  }();
  spectra::exclusive_scan<T>(in.data(), out.data(), n, init, op);
  const bool ok = vecNear(out, ref, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "exclusive_scan", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n31", 31);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n32", 32);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n33", 33);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n255", 255);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n257", 257);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n777", 777);
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n262144", 262144);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n256/captured", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n262144/captured", 262144);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
