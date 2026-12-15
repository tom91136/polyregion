// oneDPL Spectra implementation. Vendor-native and PolyAST compilation use the same algorithm templates;
// this translation unit only supplies erased variables and selects the concrete ABI width specialisations.

#include "callable.inc"
#include "common.inc"

#define SPECTRA_VARIANT "dpl"
#include <polyregion/spectra/implementation/onedpl.hpp>

#ifdef SPECTRA_CORE
  #include "core.inc"
#else
  #include "export_instantiations.inc"
#endif
