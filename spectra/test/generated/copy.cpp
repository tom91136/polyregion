#pragma region case: copy
#pragma region offload-only
#pragma region do: polycpp {spectra_stdpar} -o {output} {input}
#pragma region do: {output}
#pragma region requires: pass

// AUTO-GENERATED from polyregion.spectra.Spectra.interfaceDef via SpectraCodeGen. DO NOT EDIT.
// Self-checking Spectra API test for `copy`: deterministic input -> device call -> host-oracle comparison.
#include <algorithm>
#include <cstdio>
#include <iterator>

#include <polyregion/spectra.hpp>

#include "support.hpp"

template <class T, spectra_test_run_mode Mode> static bool run(const char *scenario, int n) {
  spectra_test_vector<T> in(n), out(n, T(-1));
  for (int i = 0; i < n; ++i)
    in[i] = T((i * 17 + 3) % 97);

  spectra::copy<T>(in.data(), n, out.data());
  const bool ok = sameSeq(out, in, n);
  std::fprintf(stderr, "  %-24s<%-18s> %s\n", "copy", scenario, ok ? "OK" : "MISMATCH");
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
  std::printf("%s", ok ? "pass" : "fail");
  return ok ? 0 : 1;
}
