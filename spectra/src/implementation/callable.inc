#ifndef SPECTRA_CALLABLE
  #define SPECTRA_CALLABLE
#endif

namespace polyregion::spectra {
template <class Sig> struct function;
template <class R, class... A> struct [[clang::annotate("polyregion_callable_variable:Callable0")]] function<R(A...)> {
  SPECTRA_CALLABLE function() {}
  template <class F> SPECTRA_CALLABLE function(F) {}
  SPECTRA_CALLABLE R operator()(A...) const { return R(); }
};
template <class Sig> struct function2;
template <class R, class... A> struct [[clang::annotate("polyregion_callable_variable:Callable1")]] function2<R(A...)> {
  SPECTRA_CALLABLE function2() {}
  template <class F> SPECTRA_CALLABLE function2(F) {}
  SPECTRA_CALLABLE R operator()(A...) const { return R(); }
};
} // namespace polyregion::spectra

#undef SPECTRA_CALLABLE
