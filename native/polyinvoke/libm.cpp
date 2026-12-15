#include "libm.h"

#include <cmath>
#include <string>

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/DynamicLibrary.h"

template <typename T> static void sym(const std::string &name, T (*f)(T)) { llvm::sys::DynamicLibrary::AddSymbol(name, (void *)f); }

template <typename T> static void sym(const std::string &name, T (*f)(T, T)) { llvm::sys::DynamicLibrary::AddSymbol(name, (void *)f); }

template <typename T> static void sym(const std::string &name, T (*f)(T, T, T)) { llvm::sys::DynamicLibrary::AddSymbol(name, (void *)f); }

template <typename T> static void sym(const std::string &name, T f) { llvm::sys::DynamicLibrary::AddSymbol(name, (void *)f); }

template <typename F, typename T> static T symTrampoline(T x) { return F{}(x); }

template <typename F> static void sym3(const std::string &name, F) {
  sym<double>(name, &symTrampoline<F, double>);
  sym<float>(name + "f", &symTrampoline<F, float>);
  sym<long double>(name + "l", &symTrampoline<F, long double>);
}

template <typename T> static void sincos_local(T x, T *sin, T *cos) {
  *sin = std::sin(x);
  *cos = std::cos(x);
}

void polyregion::libm::exportAll() {

  using I = int;
  using D = double;
  using F = float;
  using LD = long double;
  using L = long;
  using LL = long long;

  // make sure we cover all of https://en.cppreference.com/w/c/numeric/math and use the correct name

  // Non-standard GNU
  sym<void (*)(D, D *, D *)>("sincos", &sincos_local);
  sym<void (*)(F, F *, F *)>("sincosf", &sincos_local);
  sym<void (*)(LD, LD *, LD *)>("sincosl", &sincos_local);

  // Basic
  sym3("fabs", [](auto x) { return std::fabs(x); });

  sym<D>("fmod", &std::fmod);
  sym<F>("fmodf", &std::fmod);
  sym<LD>("fmodl", &std::fmod);

  sym<D>("remainder", &std::remainder);
  sym<F>("remainderf", &std::remainder);
  sym<LD>("remainderl", &std::remainder);

  sym<D (*)(D, D, I *)>("remquo", &std::remquo);
  sym<F (*)(F, F, I *)>("remquof", &std::remquo);
  sym<LD (*)(LD, LD, I *)>("remquol", &std::remquo);

  sym<D>("fma", &std::fma);
  sym<F>("fmaf", &std::fma);
  sym<LD>("fmal", &std::fma);

  sym<D>("fmax", &std::fmax);
  sym<F>("fmaxf", &std::fmax);
  sym<LD>("fmaxl", &std::fmax);

  sym<D>("fmin", &std::fmin);
  sym<F>("fminf", &std::fmin);
  sym<LD>("fminl", &std::fmin);

  sym<D>("fdim", &std::fdim);
  sym<F>("fdimf", &std::fdim);
  sym<LD>("fdiml", &std::fdim);

  sym<D (*)(const char *)>("nan", &std::nan);
  sym<F (*)(const char *)>("nanf", &std::nanf);
  sym<LD (*)(const char *)>("nanl", &std::nanl);

  // Exponential functions
  sym3("exp", [](auto x) { return std::exp(x); });

  sym3("exp2", [](auto x) { return std::exp2(x); });

  sym3("expm1", [](auto x) { return std::expm1(x); });

  sym3("log", [](auto x) { return std::log(x); });

  sym3("log10", [](auto x) { return std::log10(x); });

  sym3("log2", [](auto x) { return std::log2(x); });

  sym3("log1p", [](auto x) { return std::log1p(x); });

  // Power functions
  sym<D>("pow", &std::pow);
  sym<F>("powf", &std::pow);
  sym<LD>("powl", &std::pow);

  sym3("sqrt", [](auto x) { return std::sqrt(x); });

  sym3("cbrt", [](auto x) { return std::cbrt(x); });

  sym<D (*)(D, D)>("hypot", &std::hypot);
  sym<F (*)(F, F)>("hypotf", &std::hypot);
  sym<LD (*)(LD, LD)>("hypotl", &std::hypot);

  // Trigonometric functions
  sym3("sin", [](auto x) { return std::sin(x); });

  sym3("cos", [](auto x) { return std::cos(x); });

  sym3("tan", [](auto x) { return std::tan(x); });

  sym3("asin", [](auto x) { return std::asin(x); });

  sym3("acos", [](auto x) { return std::acos(x); });

  sym3("atan", [](auto x) { return std::atan(x); });

  sym<D>("atan2", &std::atan2);
  sym<F>("atan2f", &std::atan2);
  sym<LD>("atan2l", &std::atan2);

  // Trigonometric functions
  sym3("sinh", [](auto x) { return std::sinh(x); });

  sym3("cosh", [](auto x) { return std::cosh(x); });

  sym3("tanh", [](auto x) { return std::tanh(x); });

  sym3("asinh", [](auto x) { return std::asinh(x); });

  sym3("acosh", [](auto x) { return std::acosh(x); });

  sym3("atanh", [](auto x) { return std::atanh(x); });

  // Error and gamma functions
  sym3("erf", [](auto x) { return std::erf(x); });

  sym3("erfc", [](auto x) { return std::erfc(x); });

  sym3("tgamma", [](auto x) { return std::tgamma(x); });

  sym3("lgamma", [](auto x) { return std::lgamma(x); });

  // Nearest integer floating-point operations
  sym3("ceil", [](auto x) { return std::ceil(x); });

  sym3("floor", [](auto x) { return std::floor(x); });

  sym3("trunc", [](auto x) { return std::trunc(x); });

  sym3("round", [](auto x) { return std::round(x); });
  sym<L (*)(D)>("lround", &std::lround);
  sym<L (*)(F)>("lroundf", &std::lround);
  sym<L (*)(LD)>("lroundl", &std::lround);
  sym<LL (*)(D)>("llround", &std::llround);
  sym<LL (*)(F)>("llroundf", &std::llround);
  sym<LL (*)(LD)>("llroundl", &std::llround);

  sym3("nearbyint", [](auto x) { return std::nearbyint(x); });

  sym3("rint", [](auto x) { return std::rint(x); });
  sym<L (*)(D)>("lrint", &std::lrint);
  sym<L (*)(F)>("lrintf", &std::lrint);
  sym<L (*)(LD)>("lrintl", &std::lrint);
  sym<LL (*)(D)>("llrint", &std::llrint);
  sym<LL (*)(F)>("llrintf", &std::llrint);
  sym<LL (*)(LD)>("llrintl", &std::llrint);

  //  Floating-point manipulation functions
  sym<D (*)(D, int *)>("frexp", &std::frexp);
  sym<F (*)(F, int *)>("frexpf", &std::frexp);
  sym<LD (*)(LD, int *)>("frexpl", &std::frexp);

  sym<D (*)(D, int)>("ldexp", &std::ldexp);
  sym<F (*)(F, int)>("ldexpf", &std::ldexp);
  sym<LD (*)(LD, int)>("ldexpl", &std::ldexp);

  sym<D (*)(D, D *)>("modf", &std::modf);
  sym<F (*)(F, F *)>("modff", &std::modf);
  sym<LD (*)(LD, LD *)>("modfl", &std::modf);

  sym<D (*)(D, int)>("scalbn", &std::scalbn);
  sym<F (*)(F, int)>("scalbnf", &std::scalbn);
  sym<LD (*)(LD, int)>("scalbnl", &std::scalbn);
  sym<D (*)(D, L)>("scalbln", &std::scalbln);
  sym<F (*)(F, L)>("scalblnf", &std::scalbln);
  sym<LD (*)(LD, L)>("scalblnl", &std::scalbln);

  sym<I (*)(D)>("ilogb", &std::ilogb);
  sym<I (*)(F)>("ilogbf", &std::ilogb);
  sym<I (*)(LD)>("ilogbl", &std::ilogb);

  sym3("logb", [](auto x) { return std::logb(x); });

  sym<D>("nextafter", &std::nextafter);
  sym<F>("nextafterf", &std::nextafter);
  sym<LD>("nextafterl", &std::nextafter);
  sym<D (*)(D, LD)>("nexttoward", &std::nexttoward);
  sym<F (*)(F, LD)>("nexttowardf", &std::nexttoward);
  sym<LD (*)(LD, LD)>("nexttowardl", &std::nexttoward);

  sym<D>("copysign", &std::copysign);
  sym<F>("copysignf", &std::copysign);
  sym<LD>("copysignl", &std::copysign);
}
