#pragma region case: remove_copy
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `remove_copy`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n), out(n, T(-1)), ref;
  for (int i = 0; i < n; ++i)
    in[i] = T((i * 17 + 3) % 97);
  const T value = T(4);
  for (int i = 0; i < n; ++i)
    if (!(in[i] == value)) ref.push_back(in[i]);
  if constexpr (spectra_test_run_mode::exact == Mode) out = spectra_test_vector<T>(ref.size(), T(-1));
  const auto eq = [&] {
    if constexpr (spectra_test_run_mode::captured == Mode) {
      const bool live = n >= 0;
      return [live] SPECTRA_TEST_FN(T a, T b) { return live ? bool(a == b) : bool{}; };
    } else {
      return [] SPECTRA_TEST_FN(T a, T b) { return bool(a == b); };
    }
  }();
  const int __r = spectra::remove_copy<T>(in.data(), n, out.data(), value, eq);
  const bool ok = __r == (int)ref.size() && sameSeq(out, ref, __r) && tailIs(out, __r, T(-1));
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "remove_copy", scenario, ok ? "OK" : "MISMATCH");
  return ok;
}

int main() {
  bool ok = true;
  ok &= run<spectra_test_value4, spectra_test_run_mode::plain>("w4/n256", 256);
  ok &= run<spectra_test_value8, spectra_test_run_mode::plain>("w8/n256", 256);
  ok &= run<spectra_test_value12, spectra_test_run_mode::plain>("w12/n256", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::captured>("w4/n256/captured", 256);
  ok &= run<spectra_test_value4, spectra_test_run_mode::exact>("w4/n256/exact", 256);
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
