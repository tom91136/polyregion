#pragma region case: package-this-base-cast
#pragma region offload-only
#pragma region do: polycpp {polycpp_defaults} {polycpp_stdpar} -fstdpar-emit-library={output}.polyast -fsyntax-only {input}
#pragma region do: {package_fixture} --assert-no-null-compare {output}.polyast

#include "annotation_macros.h"

struct Value {
  int value;
};
struct Flag {
  bool flag;
  void set(bool v) { flag = v; }
};
struct Pair : Value, Flag {
  void mark(bool v) { set(v); }
};

POLYREGION_EXPORT_AS("this_base_cast.implementation.mark") void mark(Pair *pair) { pair->mark(true); }
