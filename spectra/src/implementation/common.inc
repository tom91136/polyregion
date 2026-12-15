#define SPECTRA_VALUE(P, W, A)                                                                                                             \
  struct [[clang::annotate("polyregion_type_variable:" #P #W ":size=" #W)]] alignas(A) P##W {                                               \
    char _[W];                                                                                                                             \
  };
#define SPECTRA_VALUES(P) \
  SPECTRA_VALUE(P, 4, 4)  \
  SPECTRA_VALUE(P, 8, 8)  \
  SPECTRA_VALUE(P, 12, 4)

namespace polyregion::spectra {
SPECTRA_VALUES(K)
SPECTRA_VALUES(T)
SPECTRA_VALUES(U)
SPECTRA_VALUES(V)
} // namespace polyregion::spectra

#define SPECTRA_USING(P)          \
  using polyregion::spectra::P##4; \
  using polyregion::spectra::P##8; \
  using polyregion::spectra::P##12;

SPECTRA_USING(K)
SPECTRA_USING(T)
SPECTRA_USING(U)
SPECTRA_USING(V)

#undef SPECTRA_USING
#undef SPECTRA_VALUES
#undef SPECTRA_VALUE
template <class R, class... A> using fn = polyregion::spectra::function<R(A...)>;
template <class R, class... A> using fn2 = polyregion::spectra::function2<R(A...)>;

#define POLYREGION_SPECTRA_EXPORT(name)                                                                               \
  [[clang::annotate("polyregion_export_template:spectra.implementation." SPECTRA_VARIANT "." #name),                 \
    clang::annotate("polyregion_implements:spectra." #name),                                                         \
    clang::annotate("polyregion_requires:spectra." SPECTRA_VARIANT)]]

#define POLYREGION_SPECTRA_CORE_EXPORT(name)                                                                          \
  [[clang::annotate("polyregion_export_template:spectra.implementation." SPECTRA_VARIANT ".core_" #name),            \
    clang::annotate("polyregion_implements:polyregion.core." #name),                                                 \
    clang::annotate("polyregion_requires:spectra." SPECTRA_VARIANT)]]
