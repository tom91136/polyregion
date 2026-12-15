#pragma once

#ifdef __clang__
  #define __RT_ANNOTATE(name) [[clang::annotate(name)]]
#else
  #define __RT_ANNOTATE(name)
#endif

#ifdef _MSC_VER
  #define __RT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
  #define __RT_NOINLINE __attribute__((noinline))
#else
  #define __RT_NOINLINE
#endif

// XXX keep in sync with conventions::Macros.PolyreflectRtOdrAnnotation
#define __RT_ODR __RT_ANNOTATE("polyreflect-rt-odr")
