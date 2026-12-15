#pragma region case: transform_binary
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `transform_binary`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, class U, class V, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> a(n);
  spectra_test_vector<U> b(n);
  spectra_test_vector<V> out(n, V(0)), ref(n);
  for (int i = 0; i < n; ++i) {
    a[i] = T(i % 7);
    b[i] = U((i * 3) % 5);
    ref[i] = V(a[i]) + V(b[i]);
  }
  const auto op = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, U b) { return live ? V(a + b) : V{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, U b) { return V(a + b); };
    }
  }();
  spectra::transform_binary<T, U, V>(a.data(), b.data(), out.data(), n, op);
  const bool ok = sameSeq(out, ref, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "transform_binary", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_value8, spectra_test_value8, spectra_test_run_mode::plain>("w4-w8-w8/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_value12, spectra_test_value12, spectra_test_run_mode::plain>("w4-w12-w12/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_value4, spectra_test_value8, spectra_test_run_mode::plain>("w8-w4-w8/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_value8, spectra_test_value12, spectra_test_run_mode::plain>("w8-w8-w12/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_value12, spectra_test_value4, spectra_test_run_mode::plain>("w8-w12-w4/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_value4, spectra_test_value12, spectra_test_run_mode::plain>("w12-w4-w12/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_value8, spectra_test_value4, spectra_test_run_mode::plain>("w12-w8-w4/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_value12, spectra_test_value8, spectra_test_run_mode::plain>("w12-w12-w8/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n31", 31);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n32", 32);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n33", 33);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n255", 255);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n257", 257);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::plain>("w4-w4-w4/n777", 777);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::captured>("w4-w4-w4/n256/captured", 256);
  ok &= run<spectra_test_value4, spectra_test_value4, spectra_test_value4, spectra_test_run_mode::captured>("w4-w4-w4/n777/captured", 777);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
