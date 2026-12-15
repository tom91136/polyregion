#pragma region case: transform_inclusive_scan
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `transform_inclusive_scan`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, class U, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n);
  spectra_test_vector<U> out(n, U(0)), ref(n);
  for (int i = 0; i < n; ++i)
    in[i] = T(i % 7);
  {
    U acc = U(in[0] + T(1));
    ref[0] = acc;
    for (int i = 1; i < n; ++i) {
      acc = U(acc + U(in[i] + T(1)));
      ref[i] = acc;
    }
  }
  const auto map = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T x) { return live ? U(x + 1) : U{}; };
    } else {
      return [] SPECTRA_TEST_FN(T x) { return U(x + 1); };
    }
  }();
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(U a, U b) { return live ? U(a + b) : U{}; };
    } else {
      return [] SPECTRA_TEST_FN(U a, U b) { return U(a + b); };
    }
  }();
  spectra::transform_inclusive_scan<T, U>(in.data(), out.data(), n, map, op);
  const bool ok = vecNear(out, ref, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "transform_inclusive_scan", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_value8, spectra_test_run_mode::plain>("w8-w8/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_value12, spectra_test_run_mode::plain>("w12-w12/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_value8, spectra_test_run_mode::plain>("w4-w8/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_value12, spectra_test_run_mode::plain>("w8-w12/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_value4, spectra_test_run_mode::plain>("w12-w4/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n31", 31);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n32", 32);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n33", 33);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n255", 255);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n257", 257);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n777", 777);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4/n262144", 262144);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::captured>("w4-w4/n256/captured", 256);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_run_mode::captured>("w4-w4/n262144/captured", 262144);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
