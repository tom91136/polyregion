#include <hip/hip_runtime.h>

#define SPECTRA_CALLABLE __host__ __device__
#include "callable.inc"

#include "common.inc"

#define SPECTRA_VARIANT "hip"
#include <polyregion/spectra/implementation/thrust.hpp>

#ifdef SPECTRA_CORE
  #include "core.inc"
#else
  #include "export_instantiations.inc"
#endif
