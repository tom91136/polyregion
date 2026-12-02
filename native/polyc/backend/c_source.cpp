
#include "c_source.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "aspartame/all.hpp"
#include "fmt/core.h"

#include "polyregion/conventions.h"
#include "polyregion/env_keys.h"
#include "polyregion/types.h"

using namespace aspartame;
using namespace polyregion;

namespace {
constexpr auto TidParameter = "__tid";

int64_t alignTo(const int64_t value, const int64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

// XXX inf/nan have no numeric spelling; a finite integral-reading value gets a `.0` to stay floating-point
std::string cFloatLiteral(double v, const std::string &suffix) {
  if (std::isinf(v)) return v < 0 ? "-INFINITY" : "INFINITY";
  if (std::isnan(v)) return "NAN";
  auto s = fmt::format("{}", v);
  if (s.find_first_of(".eE") == std::string::npos) s += ".0";
  return s + suffix;
}

template <typename T> std::string cSignedLiteral(T v, const char *suffix) {
  if (v == std::numeric_limits<T>::min()) return fmt::format("({}{} - 1)", v + 1, suffix);
  return fmt::format("{}{}", v, suffix);
}

std::string escapeCString(const std::string &s) {
  return s ^ mk_string("", [](char c) -> std::string {
           if (c == '"' || c == '\\') return fmt::format("\\{}", c);
           const auto u = static_cast<unsigned char>(c);
           if (u < 0x20 || u >= 0x7f) return fmt::format("\\{:03o}", u);
           return std::string(1, c);
         });
}
} // namespace
using namespace polyast;
using namespace std::string_literals;

static std::string laneSpecMessage(const std::string &fn) {
  return fmt::format("C11 function `{}` uses a work-group barrier or local id, which only the group abi can honour; GroupFission "
                     "declined it, so it would run without synchronisation",
                     fn);
}

static bool isLocalArr(const Type::Any &t) {
  return t.template get<Type::Arr>() ^ exists([](const auto &a) { return a.space.template is<TypeSpace::Local>(); });
}

static bool isPoisonInit(const Expr::Any &e) {
  const auto alias = e.template get<Expr::Alias>();
  return alias && alias->ref.template is<Term::Poison>();
}

static std::string volatileHelperName(const bool load, const std::string &space, const std::string &element) {
  return fmt::format("_pr_v{}_{}_{}", load ? "ld" : "st", space, element);
}

static std::string atomicMinMaxHelperName(const bool minimum, const std::string &element) {
  return fmt::format("_pr_atomic_{}_{}", minimum ? "min" : "max", element);
}

static std::string atomicCasHelperName(const std::string &space, const std::string &element) {
  return fmt::format("_pr_atomic_cas{}{}_{}", space.empty() ? "" : "_", space, element);
}

static bool wideInteger(const Type::Any &t) { return t.template is<Type::IntS64>() || t.template is<Type::IntU64>(); }

static bool narrowInteger(const Type::Any &t) { return t.template is<Type::IntS32>() || t.template is<Type::IntU32>(); }

static std::string openclPtrSpace(const Term::Any &ptr, const std::string &operation) {
  const auto tpe = ptr.tpe().template get<Type::Ptr>();
  if (!tpe) throw backend::BackendException(fmt::format("{} requires a pointer operand", operation));
  return tpe->space.match_total([](const TypeSpace::Global &) { return "global"s; },
                                [](const TypeSpace::Constant &) { return "constant"s; }, [](const TypeSpace::Local &) { return "local"s; },
                                [](const TypeSpace::Private &) { return "private"s; });
}

static std::pair<std::string, std::string> mslAtomicInt(const Type::Any &t) {
  return t.template is<Type::IntU32>() ? std::pair{"metal::atomic_uint"s, "uint32_t"s} : std::pair{"metal::atomic_int"s, "int32_t"s};
}

static std::optional<uint64_t> scalarBytes(const Type::Any &t) {
  if (t.template is<Type::Bool1>() || t.template is<Type::IntU8>() || t.template is<Type::IntS8>()) return 1;
  if (t.template is<Type::Float16>() || t.template is<Type::IntU16>() || t.template is<Type::IntS16>()) return 2;
  if (t.template is<Type::Float32>() || t.template is<Type::IntU32>() || t.template is<Type::IntS32>()) return 4;
  if (t.template is<Type::Float64>() || t.template is<Type::IntU64>() || t.template is<Type::IntS64>()) return 8;
  return std::nullopt;
}

namespace {
struct ArrayExtent {
  Type::Any element;
  uint64_t count;
};
} // namespace

static std::optional<ArrayExtent> arrayExtent(const Type::Any &t) {
  Type::Any element = t;
  uint64_t count = 1;
  bool found = false;
  while (const auto a = element.template get<Type::Arr>()) {
    found = true;
    if (a->length < 0) return std::nullopt;
    if (a->length != 0 && count > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(a->length)) return std::nullopt;
    count *= static_cast<uint64_t>(a->length);
    element = a->comp;
  }
  return found ? std::optional<ArrayExtent>{{.element = element, .count = count}} : std::nullopt;
}

template <typename T> static bool usesTpe(const std::vector<Function> &fns, const std::vector<StructDef> &defs) {
  return (fns ^ exists([](const auto &f) { return !f.template collect_all<T>().empty(); }))
         || (defs ^ exists([](const auto &d) {
               return d.members ^ exists([](const auto &m) { return !m.tpe.template collect_all<T>().empty(); });
             }));
}

static std::string sourceIdent(const Origin &origin) {
  if (!origin.source) return {};
  const auto ignored = [](const char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
  const auto first = *origin.source ^ index_where([&](const char c) { return !ignored(c); });
  if (first < 0) return {};
  const auto last = *origin.source ^ last_index_where([&](const char c) { return !ignored(c); });
  const auto s = *origin.source ^ slice(first, last + 1);
  if (s.empty() || (!std::isalpha(static_cast<unsigned char>(s.front())) && s.front() != '_')) return {};
  if (s ^ exists([](const char c) { return !std::isalnum(static_cast<unsigned char>(c)) && c != '_'; })) return {};
  return s;
}

static std::string safeLocalIdentifier(const std::string &s) {
  static const Set<std::string> reserved = {"global", "local", "kernel", "constant", "private", "device", "threadgroup", "thread"};
  return reserved ^ contains(s) ? "_" + s : s;
}

static std::string denseName(size_t n) {
  std::string s;
  do {
    s.insert(s.begin(), "0123456789abcdefghijklmnopqrstuvwxyz"[n % 36]);
    n /= 36;
  } while (n);
  return "_v" + s;
}

std::string backend::CSource::localName(const std::string &symbol) {
  if (const auto it = localNames.find(symbol); it != localNames.end()) return it->second;
  std::string name;
  do
    name = denseName(localNameCounter++);
  while (fileScopeNames ^ contains(name));
  return localNames.emplace(symbol, name).first->second;
}

void backend::CSource::bindLocalNames(const Function &fn) {
  localNames.clear();
  localNameCounter = 0;
  Set<std::string> used = fileScopeNames;
  if (dialect == Dialect::C11) {
    localNames.emplace(TidParameter, TidParameter);
    used.emplace(TidParameter);
  }
  const bool verbose = std::getenv(polyregion::env::PolycVerboseNames) != nullptr;
  const auto bind = [&](const Named &named) {
    if (localNames.contains(named.symbol)) return;
    auto name = verbose ? sourceIdent(named.origin) : std::string{};
    if (!name.empty()) {
      const auto base = safeLocalIdentifier(name);
      name = base;
      for (size_t suffix = 1; used ^ contains(name); ++suffix)
        name = base + "_" + std::to_string(suffix);
    } else {
      do
        name = denseName(localNameCounter++);
      while (used ^ contains(name));
    }
    used.emplace(name);
    localNames.emplace(named.symbol, name);
  };
  for (const auto &arg : flatParams(fn.decl))
    bind(arg.named);
  for (const auto &named : fn.template collect_all<Named>())
    bind(named);
}

Type::Any backend::CSource::resolveFieldType(const Type::Any &owner, const std::string &fieldName) const {
  if (auto s = owner.get<Type::Struct>()) {
    if (const auto it = structDefsByName.find(fqcn(s->name)); it != structDefsByName.end()) {
      if (auto m = it->second ^ find([&](const auto &name, const auto &) { return name == fieldName; })) return m->second;
    }
    throw std::logic_error("field " + fieldName + " not found on struct " + repr(s->name));
  }
  throw std::logic_error("field " + fieldName + " selected on non-struct type " + repr(owner));
}

std::string backend::CSource::mkTpe(const Type::Any &tpe) {
  // metal requires an address space on every pointer, struct fields included
  auto mslPtrPrefix = [&](const TypeSpace::Any &space) {
    return space.match_total([&](TypeSpace::Global) { return "device"; },                                                      //
                             [&](TypeSpace::Constant) { return "constant"; }, [&](TypeSpace::Local) { return "threadgroup"; }, //
                             [&](TypeSpace::Private) { return "thread"; }                                                      //
    );
  };
  switch (dialect) {
    case Dialect::C11:
    case Dialect::MSL1_0:
      return tpe.match_total([&](const Type::Float16 &) { return "__fp16"s; }, //
                             [&](const Type::Float32 &) { return "float"s; },  //
                             [&](const Type::Float64 &) { return "double"s; }, //

                             [&](const Type::IntU8 &) { return "uint8_t"s; },   //
                             [&](const Type::IntU16 &) { return "uint16_t"s; }, //
                             [&](const Type::IntU32 &) { return "uint32_t"s; }, //
                             [&](const Type::IntU64 &) { return "uint64_t"s; }, //

                             [&](const Type::IntS8 &) { return "int8_t"s; },   //
                             [&](const Type::IntS16 &) { return "int16_t"s; }, //
                             [&](const Type::IntS32 &) { return "int32_t"s; }, //
                             [&](const Type::IntS64 &) { return "int64_t"s; }, //

                             [&](const Type::Nothing &) { return "/*nothing*/"s; }, //
                             [&](const Type::Unit0 &) { return "void"s; },          //
                             [&](const Type::Bool1 &) { return "bool"s; },          //

                             [&](const Type::Struct &x) { return fqcn(x.name); }, //
                             [&](const Type::Ptr &x) {
                               if (x.comp.template is<Type::Nothing>()) {
                                 if (dialect == Dialect::MSL1_0) return fmt::format("{} char*", mslPtrPrefix(x.space));
                                 return "int8_t*"s;
                               }
                               // a pointer to an array needs the `c(*)[n]` form; `c[n]*` is not valid C
                               if (auto arr = x.comp.template get<Type::Arr>(); arr) {
                                 const std::string pfx = dialect == Dialect::MSL1_0 ? std::string(mslPtrPrefix(x.space)) + " " : "";
                                 return fmt::format("{}{} (*)[{}]", pfx, mkTpe(arr->comp), declaredExtent(arr->length));
                               }
                               if (dialect == Dialect::MSL1_0) {
                                 // each level qualified at its own `*` (`device T * device *`), else the outer `*` is unqualified
                                 if (x.comp.template is<Type::Ptr>()) return fmt::format("{} {} *", mkTpe(x.comp), mslPtrPrefix(x.space));
                                 return fmt::format("{} {}*", mslPtrPrefix(x.space), mkTpe(x.comp));
                               }
                               return fmt::format("{}*", mkTpe(x.comp));
                             },                                                                                                  //
                             [&](const Type::Arr &x) { return fmt::format("{}[{}]", mkTpe(x.comp), declaredExtent(x.length)); }, //
                             [&](const Type::Var &x) -> std::string { throw std::logic_error("Type::Var should be erased"); },
                             [&](const Type::Exec &x) -> std::string { throw std::logic_error("Type::Exec should be erased"); },
                             [&](const Type::FnRef &) { return "uint8_t"s; });
    case Dialect::OpenCL1_1:
    case Dialect::OpenCL2_0:
      return tpe.match_total([&](const Type::Float16 &) { return "half"s; },   //
                             [&](const Type::Float32 &) { return "float"s; },  //
                             [&](const Type::Float64 &) { return "double"s; }, //

                             [&](const Type::IntU8 &) { return "uchar"s; },   //
                             [&](const Type::IntU16 &) { return "ushort"s; }, //
                             [&](const Type::IntU32 &) { return "uint"s; },   //
                             [&](const Type::IntU64 &) { return "ulong"s; },  //

                             [&](const Type::IntS8 &) { return "char"s; },   //
                             [&](const Type::IntS16 &) { return "short"s; }, //
                             [&](const Type::IntS32 &) { return "int"s; },   //
                             [&](const Type::IntS64 &) { return "long"s; },  //

                             [&](const Type::Nothing &) { return "/*nothing*/"s; }, //
                             [&](const Type::Unit0 &) { return "void"s; },          //
                             [&](const Type::Bool1 &) { return "char"s; },          //

                             [&](const Type::Struct &x) { return fqcn(x.name); }, //
                             [&](const Type::Ptr &x) {
                               const auto prefix = genericPointer(x.space)
                                                       ? ""s
                                                       : x.space.match_total([&](TypeSpace::Global) { return "global "s; },     //
                                                                             [&](TypeSpace::Constant) { return "constant "s; }, //
                                                                             [&](TypeSpace::Local) { return "local "s; },       //
                                                                             [&](TypeSpace::Private) { return "private "s; }    //
                                                         );
                               if (x.comp.template is<Type::Nothing>()) return fmt::format("{}char*", prefix);
                               // a pointer to an array needs the `c(*)[n]` form; `c[n]*` is not valid C
                               if (auto arr = x.comp.template get<Type::Arr>(); arr)
                                 return fmt::format("{}{} (*)[{}]", prefix, mkTpe(arr->comp), declaredExtent(arr->length));
                               // each pointer level carries its own space at its own `*`: `global T * global *`
                               // not `global global T**` (the latter leaves the outer `*` private, breaking an arena cast)
                               if (x.comp.template is<Type::Ptr>()) return fmt::format("{} {}*", mkTpe(x.comp), prefix);
                               return fmt::format("{}{}*", prefix, mkTpe(x.comp));
                             }, //
                             // an array carries no own address-space qualifier; it lives in its container's space
                             [&](const Type::Arr &x) { return fmt::format("{}[{}]", mkTpe(x.comp), declaredExtent(x.length)); }, //
                             [&](const Type::Var &x) -> std::string { throw std::logic_error("Type::Var should be erased"); },
                             [&](const Type::Exec &x) -> std::string { throw std::logic_error("Type::Exec should be erased"); },
                             [&](const Type::FnRef &) { return "uchar"s; });
  }
}

std::string backend::CSource::mslPtrSpace(const Term::Any &ptr) {
  const auto tpe = ptr.tpe().template get<Type::Ptr>();
  if (!tpe) throw BackendException("MSL memory operation requires a pointer operand");
  return tpe->space.match_total(
      [](const TypeSpace::Global &) { return "device"s; }, [](const TypeSpace::Constant &) { return "constant"s; },
      [](const TypeSpace::Local &) { return "threadgroup"s; }, [](const TypeSpace::Private &) { return "thread"s; });
}

std::string backend::CSource::declaredExtent(const int32_t extent) const {
  return std::to_string(dialect == Dialect::MSL1_0 && extent == 0 ? 1 : extent);
}

backend::CSource::Layout backend::CSource::layoutOf(const std::vector<std::pair<std::string, Type::Any>> &members, const bool isUnion,
                                                    const size_t depth) const {
  Layout layout{.size = 0, .align = 1, .members = {}};
  for (const auto &[name, tpe] : members) {
    const auto sizeAlign = sizeAlignOf(tpe, depth + 1);
    layout.align = std::max(layout.align, sizeAlign.align);
    if (!isUnion) layout.size = alignTo(layout.size, sizeAlign.align);
    layout.members.push_back({name, tpe, layout.size});
    layout.size = isUnion ? std::max(layout.size, sizeAlign.size) : layout.size + sizeAlign.size;
  }
  layout.size = alignTo(layout.size, layout.align);
  return layout;
}

backend::CSource::TypeSizeAlign backend::CSource::sizeAlignOf(const Type::Any &tpe, const size_t depth) const {
  if (depth > 32) throw BackendException("recursive by-value struct layout");
  return tpe.match_total([](const Type::Float16 &) { return TypeSizeAlign{2, 2}; }, //
                         [](const Type::Float32 &) { return TypeSizeAlign{4, 4}; }, //
                         [](const Type::Float64 &) { return TypeSizeAlign{8, 8}; }, //

                         [](const Type::IntU8 &) { return TypeSizeAlign{1, 1}; },   //
                         [](const Type::IntU16 &) { return TypeSizeAlign{2, 2}; },  //
                         [](const Type::IntU32 &) { return TypeSizeAlign{4, 4}; },  //
                         [](const Type::IntU64 &) { return TypeSizeAlign{8, 8}; },  //
                         [](const Type::IntS8 &) { return TypeSizeAlign{1, 1}; },   //
                         [](const Type::IntS16 &) { return TypeSizeAlign{2, 2}; },  //
                         [](const Type::IntS32 &) { return TypeSizeAlign{4, 4}; },  //
                         [](const Type::IntS64 &) { return TypeSizeAlign{8, 8}; },  //
                         [](const Type::Bool1 &) { return TypeSizeAlign{1, 1}; },   //
                         [](const Type::FnRef &) { return TypeSizeAlign{1, 1}; },   //
                         [](const Type::Nothing &) { return TypeSizeAlign{0, 1}; }, //
                         [](const Type::Unit0 &) { return TypeSizeAlign{0, 1}; },   //
                         [](const Type::Ptr &) { return TypeSizeAlign{8, 8}; },     //

                         [&](const Type::Arr &x) {
                           const auto element = sizeAlignOf(x.comp, depth + 1);
                           return TypeSizeAlign{x.length == 0 ? 0 : static_cast<int64_t>(x.length) * element.size, element.align};
                         },
                         [&](const Type::Struct &x) {
                           const auto name = fqcn(x.name);
                           const auto members = structDefsByName.find(name);
                           if (members == structDefsByName.end()) throw BackendException("layout of undeclared struct " + repr(x.name));
                           const auto layout = layoutOf(members->second, unionDefNames ^ contains(name), depth);
                           return TypeSizeAlign{layout.size, layout.align};
                         },
                         [](const Type::Var &) -> TypeSizeAlign { throw std::logic_error("Type::Var should be erased"); },
                         [](const Type::Exec &) -> TypeSizeAlign { throw std::logic_error("Type::Exec should be erased"); });
}

int64_t backend::CSource::memberOffset(const Type::Any &owner, const std::string &fieldName) const {
  const auto structure = owner.template get<Type::Struct>();
  if (!structure) throw BackendException("field offset of non-struct type " + repr(owner));
  const auto name = fqcn(structure->name);
  const auto members = structDefsByName.find(name);
  if (members == structDefsByName.end()) throw BackendException("field offset of undeclared struct " + repr(structure->name));
  const auto layout = layoutOf(members->second, unionDefNames ^ contains(name), 0);
  const auto member = layout.members ^ find([&](const auto &m) { return m.name == fieldName; });
  if (!member) throw BackendException("field " + fieldName + " not found on struct " + repr(structure->name));
  return member->offset;
}

std::string backend::CSource::mkArrayDecl(const Type::Any &element, const TypeSpace::Any &space, const std::string &name,
                                          const std::string &extent) {
  std::string dims = fmt::format("[{}]", extent);
  Type::Any base = element;
  while (auto a = base.template get<Type::Arr>()) {
    dims += fmt::format("[{}]", declaredExtent(a->length));
    base = a->comp;
  }
  const auto *const q = [&] {
    if (!space.template is<TypeSpace::Local>() || dialect == Dialect::C11) return "";
    return dialect == Dialect::MSL1_0 ? "threadgroup " : "local ";
  }();
  return fmt::format("{}{} {}{}", q, mkTpe(base), name, dims);
}

// a C declarator places array extents AFTER the identifier (`T n[N][M]`), unlike mkTpe
std::string backend::CSource::mkDecl(const Type::Any &tpe, const std::string &name) {
  if (const auto a = tpe.template get<Type::Arr>()) return mkArrayDecl(a->comp, a->space, name, declaredExtent(a->length));
  if (auto p = tpe.template get<Type::Ptr>(); p && p->comp.template is<Type::Arr>()) {
    // pointer-to-array `T (*name)[d1][d2]` keeps all pointee extents so `&base[0][idx]` strides by sub-array
    std::string dims;
    Type::Any base = p->comp;
    while (auto a = base.template get<Type::Arr>()) {
      dims += fmt::format("[{}]", declaredExtent(a->length));
      base = a->comp;
    }
    const auto q = p->space.match_total([&](TypeSpace::Global) { return dialect == Dialect::MSL1_0 ? "device "s : "global "s; },    //
                                        [&](TypeSpace::Constant) { return "constant "s; },                                          //
                                        [&](TypeSpace::Local) { return dialect == Dialect::MSL1_0 ? "threadgroup "s : "local "s; }, //
                                        [&](TypeSpace::Private) { return dialect == Dialect::MSL1_0 ? "thread "s : "private "s; });
    return fmt::format("{}{} (*{}){}", genericPointer(p->space) || dialect == Dialect::C11 ? ""s : q, mkTpe(base), name, dims);
  }
  return fmt::format("{} {}", mkTpe(tpe), name);
}

std::optional<std::string> backend::CSource::mkArrayAliasDecl(const Type::Any &tpe, const Term::Any &source, const std::string &name) {
  // An immutable array alias only needs the source address.  Materialising every element of a
  // large field array in a private temporary is both unnecessary and, on PoCL, enough to exhaust
  // the worker stack.  Keep mutable aliases as value copies below because rebinding their storage
  // would change the language-level copy semantics.
  if (!openCL()) return std::nullopt;
  const auto array = tpe.template get<Type::Arr>();
  const auto select = source.template get<Term::Select>();
  // Keep ordinary local-array initialisation by value.  The optimisation is for a field reached
  // through a pointer (the derived-type capture shape emitted by polyfc), where the selected
  // storage is the intended immutable view and is already addressable without a copy.
  if (!array || !select || select->steps.empty() || !select->root.tpe.template is<Type::Ptr>()) return std::nullopt;

  Type::Any current = select->root.tpe;
  TypeSpace::Any space =
      current.template get<Type::Ptr>() ^ map([](const auto &p) { return p.space; }) ^ get_or_else(TypeSpace::Private().widen());
  for (const auto &step : select->steps)
    step.match_total(
        [&](const PathStep::Field &field) {
          if (field.name == conventions::CellSlotField) return;
          if (const auto pointer = current.template get<Type::Ptr>()) space = pointer->space, current = pointer->comp;
          current = resolveFieldType(current, field.name);
        },
        [&](const PathStep::Deref &) {
          if (const auto pointer = current.template get<Type::Ptr>()) space = pointer->space, current = pointer->comp;
        },
        [&](const PathStep::Index &) {
          if (const auto pointer = current.template get<Type::Ptr>()) space = pointer->space, current = pointer->comp;
          else if (const auto nested = current.template get<Type::Arr>()) current = nested->comp;
        },
        [&](const PathStep::IndexDyn &) {
          if (const auto pointer = current.template get<Type::Ptr>()) space = pointer->space, current = pointer->comp;
          else if (const auto nested = current.template get<Type::Arr>()) current = nested->comp;
        });
  return fmt::format("{} = {}", mkDecl(Type::Ptr(array->comp, space).widen(), name), mkTerm(*select));
}

std::string backend::CSource::reinterpretScalar(const std::string &value, const Type::Any &from, const Type::Any &to) {
  switch (dialect) {
    case Dialect::C11: return fmt::format("((union {{ {} from; {} to; }}){{ .from = ({}) }}).to", mkTpe(from), mkTpe(to), value);
    case Dialect::OpenCL1_1:
    case Dialect::OpenCL2_0: return fmt::format("as_{}({})", mkTpe(to), value);
    case Dialect::MSL1_0: return fmt::format("metal::as_type<{}>({})", mkTpe(to), value);
  }
}

std::string backend::CSource::mkMslOpaque(const Term::Any &term) {
  return term.template is<Term::Select>() ? fmt::format("polyregion_opaque({})", mkTerm(term)) : mkTerm(term);
}

std::string backend::CSource::mkTerm(const Term::Any &term) {
  return term.match_total(
      [](const Term::Float16Const &x) { return cFloatLiteral(x.value, ""); },  //
      [](const Term::Float32Const &x) { return cFloatLiteral(x.value, "f"); }, //
      [](const Term::Float64Const &x) { return cFloatLiteral(x.value, ""); },  //

      [](const Term::IntU8Const &x) { return fmt::format("{}", x.value); },                           //
      [](const Term::IntU16Const &x) { return fmt::format("{}", x.value); },                          //
      [](const Term::IntU32Const &x) { return fmt::format("{}u", static_cast<uint32_t>(x.value)); },  //
      [](const Term::IntU64Const &x) { return fmt::format("{}ul", static_cast<uint64_t>(x.value)); }, //

      [](const Term::IntS8Const &x) { return fmt::format("{}", x.value); },    //
      [](const Term::IntS16Const &x) { return fmt::format("{}", x.value); },   //
      [](const Term::IntS32Const &x) { return cSignedLiteral(x.value, ""); },  //
      [](const Term::IntS64Const &x) { return cSignedLiteral(x.value, "l"); }, //

      [](const Term::Unit0Const &) { return "/*void*/"s; },                   //
      [](const Term::Bool1Const &x) { return x.value ? "true"s : "false"s; }, //
      [](const Term::NullPtrConst &) { return "0"s; },                        //
      [&](const Term::Poison &x) {
        // `0` not `NULL`: comgr doesn't predefine NULL for AMD kernel sources (non-ptr poison still casts)
        if (x.tpe.is<Type::Ptr>()) return fmt::format("(0 /*{}*/)", repr(x.tpe));
        return fmt::format("(({})0 /*poison {}*/)", mkTpe(x.tpe), repr(x.tpe));
      },                                                                              //
      [&](const Term::Defer &x) { return fmt::format("(({}){{0}})", mkTpe(x.tpe)); }, //
      [&](const Term::StringConst &x) {
        // an inline OpenCL literal has no addressable storage so it must be referenced by name
        return stringConstNames ^ get_or_default(x.value, fmt::format("\"{}\"", escapeCString(x.value)));
      }, //
      [&](const Term::Select &x) {
        std::string acc = localName(x.root.symbol);
        // the AST omits the implicit deref of a Field through a pointer; insert `(*...)` here
        Type::Any current = x.root.tpe;
        TypeSpace::Any space = TypeSpace::Private();
        if (auto p = current.template get<Type::Ptr>()) space = p->space;
        else if (auto a = current.template get<Type::Arr>()) space = a->space;
        for (size_t stepIndex = 0; stepIndex < x.steps.size(); ++stepIndex) {
          const auto &step = x.steps[stepIndex];
          step.match_total(
              [&](const PathStep::Field &f) {
                if (f.name == conventions::CellSlotField) return;
                if (auto p = current.template get<Type::Ptr>()) {
                  acc = "(*" + acc + ")";
                  space = p->space;
                  current = p->comp;
                }
                const auto fieldTpe = resolveFieldType(current, f.name);
                if (dialect == Dialect::MSL1_0 && sizeAlignOf(fieldTpe, 0).size == 0) {
                  if (!fieldTpe.template is<Type::Arr>())
                    throw BackendException(fmt::format("MSL cannot address zero-size member {} of {}", f.name, repr(current)));
                  const auto prefix = space.match_total([](TypeSpace::Global) { return "device"s; },     //
                                                        [](TypeSpace::Constant) { return "constant"s; }, //
                                                        [](TypeSpace::Local) { return "threadgroup"s; }, //
                                                        [](TypeSpace::Private) { return "thread"s; });
                  auto offset = memberOffset(current, f.name);
                  std::string offsetExpr = std::to_string(offset);
                  Type::Any element = fieldTpe;
                  while (auto array = element.template get<Type::Arr>()) {
                    if (stepIndex + 1 >= x.steps.size()) break;
                    const auto &next = x.steps[stepIndex + 1];
                    const auto elementSize = sizeAlignOf(array->comp, 0).size;
                    if (const auto idx = next.template get<PathStep::Index>(); idx) {
                      const auto delta = static_cast<int64_t>(idx->idx) * elementSize;
                      if (delta != 0) offsetExpr += " + " + std::to_string(delta);
                    } else if (const auto idx = next.template get<PathStep::IndexDyn>(); idx) {
                      if (elementSize != 0) offsetExpr += fmt::format(" + ({}) * {}", mkTerm(idx->idx), elementSize);
                    } else break;
                    element = array->comp;
                    ++stepIndex;
                  }
                  if (element.template is<Type::Arr>()) {
                    std::string dims;
                    Type::Any base = element;
                    while (auto a = base.template get<Type::Arr>()) {
                      dims += fmt::format("[{}]", declaredExtent(a->length));
                      base = a->comp;
                    }
                    acc = fmt::format("(*({} {} (*){}) (({} uint8_t*) &({}) + {}))", prefix, mkTpe(base), dims, prefix, acc, offsetExpr);
                  } else {
                    acc = fmt::format("(*({} {}*) (({} uint8_t*) &({}) + {}))", prefix, mkTpe(element), prefix, acc, offsetExpr);
                  }
                  current = element;
                  return;
                }
                acc += ".";
                acc += f.name;
                current = fieldTpe;
              },
              [&](const PathStep::Deref &) {
                acc = "(*" + acc + ")";
                if (auto p = current.template get<Type::Ptr>()) {
                  space = p->space;
                  current = p->comp;
                }
              },
              [&](const PathStep::Index &i) {
                acc += "[" + std::to_string(i.idx) + "]";
                if (auto p = current.template get<Type::Ptr>()) {
                  space = p->space;
                  current = p->comp;
                } else if (auto a = current.template get<Type::Arr>()) {
                  space = a->space;
                  current = a->comp;
                }
              },
              [&](const PathStep::IndexDyn &i) {
                acc += "[" + mkTerm(i.idx) + "]";
                if (auto p = current.template get<Type::Ptr>()) {
                  space = p->space;
                  current = p->comp;
                } else if (auto a = current.template get<Type::Arr>()) {
                  space = a->space;
                  current = a->comp;
                }
              });
        }
        return acc;
      });
}

std::string backend::CSource::workGroupCollective(const std::string &spec, const compiletime::GroupKind kind, const AtomicOp::Any &op,
                                                  const Term::Any &value, const Type::Any &rtn) {
  if (dialect != Dialect::OpenCL2_0)
    throw BackendException(fmt::format("Spec::{} lowering is not available for this C source dialect", spec));
  requireGroupNative(compiletime::Target::Source_C_OpenCL2_0, "", kind, op, value.tpe());
  if (kind == compiletime::GroupKind::Reduce && rtn.template is<Type::Bool1>())
    return fmt::format("work_group_{}({})", op.template is<AtomicOp::Or>() ? "any" : "all", mkTerm(value));
  const auto *const operation = [&] {
    if (op.template is<AtomicOp::Add>()) return "add";
    if (op.template is<AtomicOp::Min>()) return "min";
    return "max";
  }();
  const auto *const name = [&] {
    if (kind == compiletime::GroupKind::Reduce) return "reduce";
    if (kind == compiletime::GroupKind::Inclusive) return "scan_inclusive";
    return "scan_exclusive";
  }();
  return fmt::format("work_group_{}_{}({})", name, operation, mkTerm(value));
}

static std::optional<int64_t> literalValue(const Term::Any &term) {
  if (const auto x = term.template get<Term::IntS32Const>()) return x->value;
  if (const auto x = term.template get<Term::IntU32Const>()) return x->value;
  if (const auto x = term.template get<Term::IntS64Const>()) return x->value;
  if (const auto x = term.template get<Term::IntU64Const>()) return static_cast<int64_t>(x->value);
  return std::nullopt;
}

std::string backend::CSource::hostSpec(const Term::Any &dim, const char *tableEntry, const int fallback) {
  const auto literal = literalValue(dim);
  if (*tableEntry == '\0') {
    if (literal && *literal != 0) return std::to_string(fallback);
    throw BackendException(laneSpecMessage(currentFn));
  }
  const auto call = fmt::format("((int32_t) {}.{}())", program_meta::HostTableSymbol, tableEntry);
  if (literal) return *literal == 0 ? call : std::to_string(fallback);
  return fmt::format("({} == 0 ? {} : {})", mkTerm(dim), call, fallback);
}

std::string backend::CSource::mkExpr(const Expr::Any &expr) {
  return expr.match_total(
      [&](const Expr::Alias &x) { return mkTerm(x.ref); },
      [&](const Expr::SpecOp &x) {
        struct DialectAccessor {
          std::string c11, cl, msl;
        };
        const auto gpuIntr = [&](const DialectAccessor &accessor) -> std::string {
          switch (dialect) {
            case Dialect::C11:
              if (accessor.c11.empty()) throw BackendException(laneSpecMessage(currentFn));
              return accessor.c11;
            case Dialect::MSL1_0: return accessor.msl;
            case Dialect::OpenCL1_1:
            case Dialect::OpenCL2_0: return accessor.cl;
          }
        };
        const auto gpuDimIntr = [&](const DialectAccessor &accessor, const Term::Any &index, const int c11Fallback) -> std::string {
          switch (dialect) {
            case Dialect::C11: return hostSpec(index, accessor.c11.c_str(), c11Fallback);
            case Dialect::MSL1_0: return fmt::format("{}[{}]", accessor.msl, mkTerm(index));
            case Dialect::OpenCL1_1:
            case Dialect::OpenCL2_0: return fmt::format("{}({})", accessor.cl, mkTerm(index));
          }
        };
        return x.op.match_total(
            [&](const Spec::Assert &v) -> std::string {
              throw BackendException("assert reached codegen; the StructuredExit pass must run before the backend");
            }, //
            [&](const Spec::GpuBarrierGlobal &v) {
              return gpuIntr({.c11 = "",
                              .cl = "barrier(CLK_GLOBAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_device)"});
            },
            [&](const Spec::GpuBarrierLocal &v) {
              return gpuIntr({.c11 = "",
                              .cl = "barrier(CLK_LOCAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_threadgroup)"});
            },
            [&](const Spec::GpuBarrierAll &v) {
              return gpuIntr({.c11 = "",
                              .cl = "barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_threadgroup | metal::mem_flags::mem_device)"});
            },
            [&](const Spec::GpuFenceGlobal &v) {
              return gpuIntr({.c11 = "atomic_thread_fence(memory_order_seq_cst)",
                              .cl = "mem_fence(CLK_GLOBAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_device)"});
            },
            [&](const Spec::GpuFenceLocal &v) {
              return gpuIntr({.c11 = "atomic_thread_fence(memory_order_seq_cst)",
                              .cl = "mem_fence(CLK_LOCAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_threadgroup)"});
            },
            [&](const Spec::GpuFenceAll &v) {
              return gpuIntr({.c11 = "atomic_thread_fence(memory_order_seq_cst)",
                              .cl = "mem_fence(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE)", //
                              .msl = "threadgroup_barrier(metal::mem_flags::mem_device)"});
            },
            [&](const Spec::GpuGlobalIdx &v) {
              return gpuDimIntr({.c11 = "thread_global_idx", .cl = "get_global_id", .msl = "__get_global_id__"}, v.dim, 0);
            },
            [&](const Spec::GpuGlobalSize &v) {
              return gpuDimIntr({.c11 = "thread_global_size", .cl = "get_global_size", .msl = "__get_global_size__"}, v.dim, 1);
            },
            [&](const Spec::GpuGroupIdx &v) {
              return gpuDimIntr({.c11 = "group_idx", .cl = "get_group_id", .msl = "__get_group_id__"}, v.dim, 0);
            },
            [&](const Spec::GpuGroupSize &v) {
              return gpuDimIntr({.c11 = "group_size", .cl = "get_num_groups", .msl = "__get_num_groups__"}, v.dim, 1);
            },
            [&](const Spec::GpuLocalIdx &v) { return gpuDimIntr({.c11 = "", .cl = "get_local_id", .msl = "__get_local_id__"}, v.dim, 0); },
            [&](const Spec::GpuLocalSize &v) {
              return gpuDimIntr({.c11 = "local_size", .cl = "get_local_size", .msl = "__get_local_size__"}, v.dim, 1);
            },
            [&](const Spec::GpuLaneIdx &) -> std::string {
              if (dialect == Dialect::C11) return "0";
              throw BackendException("Spec::GpuLaneIdx requires SubgroupLower");
            },
            [&](const Spec::GpuSubgroupSize &) -> std::string {
              if (dialect == Dialect::C11) return "1";
              throw BackendException("Spec::GpuSubgroupSize requires SubgroupLower");
            },
            [&](const Spec::GpuShuffleDown &v) -> std::string {
              if (dialect == Dialect::C11) return mkTerm(v.value);
              throw BackendException("Spec::GpuShuffleDown requires SubgroupLower");
            },
            [&](const Spec::GpuShuffleUp &v) -> std::string {
              if (dialect == Dialect::C11) return mkTerm(v.value);
              throw BackendException("Spec::GpuShuffleUp requires SubgroupLower");
            },
            [&](const Spec::GpuShuffleIdx &v) -> std::string {
              if (dialect == Dialect::C11) return mkTerm(v.value);
              throw BackendException("Spec::GpuShuffleIdx requires SubgroupLower");
            },
            [&](const Spec::GpuShuffleXor &v) -> std::string {
              if (dialect == Dialect::C11) return mkTerm(v.value);
              throw BackendException("Spec::GpuShuffleXor requires SubgroupLower");
            },
            [&](const Spec::GpuSubgroupBarrier &) -> std::string {
              if (dialect == Dialect::C11) return "((void)0)";
              if (openCL()) return "sub_group_barrier(CLK_LOCAL_MEM_FENCE)";
              throw BackendException("Spec::GpuSubgroupBarrier is unsupported for this C source dialect");
            },
            [&](const Spec::GpuBallot &v) -> std::string {
              if (dialect == Dialect::C11) return fmt::format("(({} && (({} & 1u) != 0u)) ? 1u : 0u)", mkTerm(v.pred), mkTerm(v.mask));
              throw BackendException("Spec::GpuBallot requires SubgroupLower");
            },
            [&](const Spec::GpuVoteAny &v) -> std::string {
              if (dialect == Dialect::C11) return fmt::format("({} && (({} & 1u) != 0u))", mkTerm(v.pred), mkTerm(v.mask));
              throw BackendException("Spec::GpuVoteAny requires SubgroupLower");
            },
            [&](const Spec::GpuVoteAll &v) -> std::string {
              if (dialect == Dialect::C11) return fmt::format("({} || (({} & 1u) == 0u))", mkTerm(v.pred), mkTerm(v.mask));
              throw BackendException("Spec::GpuVoteAll requires SubgroupLower");
            },
            [&](const Spec::GpuAtomicRMW &v) -> std::string {
              if (dialect == Dialect::C11) {
                if (!v.rtn.template is<Type::IntS32>() && !v.rtn.template is<Type::IntU32>())
                  throw BackendException("C11 supports only 32-bit integer atomic RMW");
                if (!v.order.template is<MemOrder::Relaxed>()) throw BackendException("C11 atomic RMW supports only relaxed ordering");
                const auto type = mkTpe(v.rtn), ptr = mkTerm(v.ptr), value = mkTerm(v.value);
                return v.op.match_total(
                    [&](const AtomicOp::Xchg &) {
                      return fmt::format("atomic_exchange_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::Add &) {
                      return fmt::format("atomic_fetch_add_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::Sub &) {
                      return fmt::format("atomic_fetch_sub_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::And &) {
                      return fmt::format("atomic_fetch_and_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::Or &) {
                      return fmt::format("atomic_fetch_or_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::Xor &) {
                      return fmt::format("atomic_fetch_xor_explicit((volatile _Atomic({})*){}, ({}){}, memory_order_relaxed)", type, ptr,
                                         type, value);
                    },
                    [&](const AtomicOp::Min &) {
                      return fmt::format("{}((volatile _Atomic({})*){}, ({}){})", atomicMinMaxHelperName(true, type), type, ptr, type,
                                         value);
                    },
                    [&](const AtomicOp::Max &) {
                      return fmt::format("{}((volatile _Atomic({})*){}, ({}){})", atomicMinMaxHelperName(false, type), type, ptr, type,
                                         value);
                    });
              }
              if (openCL()) {
                if (!narrowInteger(v.rtn) && !wideInteger(v.rtn))
                  throw BackendException("OpenCL 1.1 supports only 32-bit and 64-bit integer atomic RMW");
                if (!v.order.template is<MemOrder::Relaxed>())
                  throw BackendException("OpenCL 1.1 atomic RMW supports only relaxed ordering");
                const auto space = openclPtrSpace(v.ptr, "OpenCL atomic RMW");
                if (space != "global" && space != "local") throw BackendException("OpenCL atomic RMW requires global or local storage");
                const auto operation =
                    v.op.match_total([](const AtomicOp::Xchg &) { return "xchg"s; }, [](const AtomicOp::Add &) { return "add"s; },
                                     [](const AtomicOp::Sub &) { return "sub"s; }, [](const AtomicOp::And &) { return "and"s; },
                                     [](const AtomicOp::Or &) { return "or"s; }, [](const AtomicOp::Xor &) { return "xor"s; },
                                     [](const AtomicOp::Min &) { return "min"s; }, [](const AtomicOp::Max &) { return "max"s; });
                const auto type = mkTpe(v.rtn);
                return fmt::format("{}_{}((volatile {} {}*){}, ({}){})", wideInteger(v.rtn) ? "atom" : "atomic", operation, space, type,
                                   mkTerm(v.ptr), type, mkTerm(v.value));
              }
              if (!v.rtn.template is<Type::IntS32>() && !v.rtn.template is<Type::IntU32>())
                throw BackendException("MSL supports only 32-bit integer atomic RMW");
              const auto space = mslPtrSpace(v.ptr);
              if (space != "device" && space != "threadgroup")
                throw BackendException("MSL atomic RMW requires device or threadgroup storage");
              const auto function = v.op.match_total([](const AtomicOp::Xchg &) { return "atomic_exchange_explicit"s; },
                                                     [](const AtomicOp::Add &) { return "atomic_fetch_add_explicit"s; },
                                                     [](const AtomicOp::Sub &) { return "atomic_fetch_sub_explicit"s; },
                                                     [](const AtomicOp::And &) { return "atomic_fetch_and_explicit"s; },
                                                     [](const AtomicOp::Or &) { return "atomic_fetch_or_explicit"s; },
                                                     [](const AtomicOp::Xor &) { return "atomic_fetch_xor_explicit"s; },
                                                     [](const AtomicOp::Min &) { return "atomic_fetch_min_explicit"s; },
                                                     [](const AtomicOp::Max &) { return "atomic_fetch_max_explicit"s; });
              if (!v.order.template is<MemOrder::Relaxed>()) throw BackendException("MSL atomic RMW supports only relaxed ordering");
              const auto [atomic, value] = mslAtomicInt(v.rtn);
              return fmt::format("metal::{}(({} {}*){}, ({}){}, metal::memory_order_relaxed)", function, space, atomic, mkTerm(v.ptr),
                                 value, mkTerm(v.value));
            },
            [&](const Spec::GpuAtomicCAS &v) -> std::string {
              const auto type = mkTpe(v.rtn), ptr = mkTerm(v.ptr), expected = mkTerm(v.expected), desired = mkTerm(v.desired);
              if (!v.order.template is<MemOrder::Relaxed>())
                throw BackendException("C source atomic compare-exchange supports only relaxed ordering");
              if (dialect == Dialect::C11) {
                if (!narrowInteger(v.rtn) && !wideInteger(v.rtn))
                  throw BackendException("C11 supports only integer atomic compare-exchange");
                return fmt::format("{}((volatile _Atomic({})*){}, ({}){}, ({}){})", atomicCasHelperName("", type), type, ptr, type,
                                   expected, type, desired);
              }
              if (openCL()) {
                if (!narrowInteger(v.rtn) && !wideInteger(v.rtn))
                  throw BackendException("OpenCL 1.1 supports only 32-bit and 64-bit integer atomic compare-exchange");
                const auto space = openclPtrSpace(v.ptr, "OpenCL atomic compare-exchange");
                if (space != "global" && space != "local")
                  throw BackendException("OpenCL atomic compare-exchange requires global or local storage");
                return fmt::format("{}((volatile {} {}*){}, ({}){}, ({}){})", wideInteger(v.rtn) ? "atom_cmpxchg" : "atomic_cmpxchg", space,
                                   type, ptr, type, expected, type, desired);
              }
              if (!narrowInteger(v.rtn)) throw BackendException("MSL supports only 32-bit integer atomic compare-exchange");
              const auto space = mslPtrSpace(v.ptr);
              if (space != "device" && space != "threadgroup")
                throw BackendException("MSL atomic compare-exchange requires device or threadgroup storage");
              const auto [atomic, value] = mslAtomicInt(v.rtn);
              return fmt::format("{}(({} {}*){}, ({}){}, ({}){})", atomicCasHelperName(space, value), space, atomic, ptr, value, expected,
                                 value, desired);
            },
            [&](const Spec::GpuGroupReduce &v) -> std::string {
              return workGroupCollective("GpuGroupReduce", compiletime::GroupKind::Reduce, v.op, v.value, v.rtn);
            },
            [&](const Spec::GpuGroupInclusiveScan &v) -> std::string {
              return workGroupCollective("GpuGroupInclusiveScan", compiletime::GroupKind::Inclusive, v.op, v.value, v.rtn);
            },
            [&](const Spec::GpuGroupExclusiveScan &v) -> std::string {
              return workGroupCollective("GpuGroupExclusiveScan", compiletime::GroupKind::Exclusive, v.op, v.value, v.rtn);
            },
            [&](const Spec::RemoteLaunch &) -> std::string { throw BackendException("Spec::RemoteLaunch is a host-only operation"); },
            [&](const Spec::RemoteAlloc &) -> std::string { throw BackendException("Spec::RemoteAlloc is a host-only operation"); },
            [&](const Spec::RemoteTempAlloc &) -> std::string { throw BackendException("Spec::RemoteTempAlloc is a host-only operation"); },
            [&](const Spec::RemoteFree &) -> std::string { throw BackendException("Spec::RemoteFree is a host-only operation"); },
            [&](const Spec::RemoteMemcpy &) -> std::string { throw BackendException("Spec::RemoteMemcpy is a host-only operation"); },
            [&](const Spec::RemoteSync &) -> std::string { throw BackendException("Spec::RemoteSync is a host-only operation"); },
            [&](const Spec::RemoteExtent &) -> std::string { throw BackendException("Spec::RemoteExtent is a host-only operation"); },
            [&](const Spec::GpuVolatileLoad &v) -> std::string {
              const auto ptr = mkTerm(v.ptr), type = mkTpe(v.rtn);
              if (dialect == Dialect::MSL1_0) {
                const auto space = mslPtrSpace(v.ptr);
                if (v.rtn.template is<Type::Struct>())
                  return fmt::format("{}((volatile {} {}*){})", volatileHelperName(true, space, type), space, type, ptr);
                return fmt::format("(*((volatile {} {}*){}))", space, type, ptr);
              }
              if (openCL()) {
                return fmt::format("(*((volatile {} {}*){}))", openclPtrSpace(v.ptr, "volatile load"), type, ptr);
              }
              return fmt::format("(*((volatile {}*){}))", type, ptr);
            },
            [&](const Spec::GpuVolatileStore &v) -> std::string {
              const auto ptr = mkTerm(v.ptr), value = mkTerm(v.value), type = mkTpe(v.value.tpe());
              if (dialect == Dialect::MSL1_0) {
                const auto space = mslPtrSpace(v.ptr);
                if (space == "constant") throw BackendException("volatile store to constant storage is unsupported for MSL");
                if (v.value.tpe().template is<Type::Struct>())
                  return fmt::format("{}((volatile {} {}*){}, {})", volatileHelperName(false, space, type), space, type, ptr, value);
                return fmt::format("(*((volatile {} {}*){}) = {})", space, type, ptr, value);
              }
              if (openCL()) {
                const auto space = openclPtrSpace(v.ptr, "volatile store");
                if (space == "constant") throw BackendException("volatile store to constant storage is unsupported for OpenCL");
                return fmt::format("(*((volatile {} {}*){}) = {})", space, type, ptr, value);
              }
              return fmt::format("(*((volatile {}*){}) = {})", type, ptr, value);
            } //
        );
      },
      [&](const Expr::IntrOp &x) {
        const auto intrFn = [&](std::string_view name) {
          return dialect == Dialect::MSL1_0 ? "metal::" + std::string(name) : std::string(name);
        };
        const auto minMax = [&](const Term::Any &lhs, const Term::Any &rhs, const char *name, const char *cmp) {
          if (dialect != Dialect::C11) return fmt::format("{}({}, {})", intrFn(name), mkTerm(lhs), mkTerm(rhs));
          if (lhs.tpe().is<Type::Float32>()) return fmt::format("f{}f({}, {})", name, mkTerm(lhs), mkTerm(rhs));
          if (lhs.tpe().is<Type::Float64>()) return fmt::format("f{}({}, {})", name, mkTerm(lhs), mkTerm(rhs));
          return fmt::format("(({0} {2} {1}) ? {0} : {1})", mkTerm(lhs), mkTerm(rhs), cmp);
        };
        return x.op.match_total([&](const Intr::Pos &v) { return fmt::format("(+{})", mkTerm(v.x)); },
                                [&](const Intr::Neg &v) { return fmt::format("(-{})", mkTerm(v.x)); },
                                [&](const Intr::BNot &v) { return fmt::format("(~{})", mkTerm(v.x)); },
                                [&](const Intr::LogicNot &v) { return fmt::format("(!{})", mkTerm(v.x)); },
                                [&](const Intr::Add &v) { return fmt::format("({} + {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::Sub &v) { return fmt::format("({} - {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::Mul &v) { return fmt::format("({} * {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::Div &v) { return fmt::format("({} / {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::Rem &v) { return fmt::format("({} % {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::Min &v) { return minMax(v.x, v.y, "min", "<"); },
                                [&](const Intr::Max &v) { return minMax(v.x, v.y, "max", ">"); },
                                [&](const Intr::BAnd &v) { return fmt::format("({} & {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::BOr &v) { return fmt::format("({} | {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::BXor &v) { return fmt::format("({} ^ {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::BSL &v) { return fmt::format("({} << {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::BSR &v) { return fmt::format("({} >> {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::BZSR &v) { return fmt::format("({} >> {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::PopCount &v) {
                                  if (dialect == Dialect::MSL1_0) return fmt::format("metal::popcount({})", mkTerm(v.x));
                                  const auto unsignedType = [&]() -> Type::Any {
                                    if (v.rtn.template is<Type::IntU8>() || v.rtn.template is<Type::IntS8>()) return Type::IntU8();
                                    if (v.rtn.template is<Type::IntU16>() || v.rtn.template is<Type::IntS16>()) return Type::IntU16();
                                    if (v.rtn.template is<Type::IntU32>() || v.rtn.template is<Type::IntS32>()) return Type::IntU32();
                                    if (v.rtn.template is<Type::IntU64>() || v.rtn.template is<Type::IntS64>()) return Type::IntU64();
                                    throw BackendException("popcount requires an integral operand");
                                  }();
                                  const bool wide = unsignedType.template is<Type::IntU64>();
                                  const auto helperType = wide ? Type::IntU64().widen() : Type::IntU32().widen();
                                  return fmt::format("(({}) POLY_POPCOUNT{}(({}) (({}) {})))", mkTpe(v.rtn), wide ? "64" : "32",
                                                     mkTpe(helperType), mkTpe(unsignedType), mkTerm(v.x));
                                },
                                [&](const Intr::LogicAnd &v) { return fmt::format("({} && {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicOr &v) { return fmt::format("({} || {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicEq &v) { return fmt::format("({} == {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicNeq &v) { return fmt::format("({} != {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicLte &v) { return fmt::format("({} <= {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicGte &v) { return fmt::format("({} >= {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicLt &v) { return fmt::format("({} < {})", mkTerm(v.x), mkTerm(v.y)); },
                                [&](const Intr::LogicGt &v) { return fmt::format("({} > {})", mkTerm(v.x), mkTerm(v.y)); });
      },
      [&](const Expr::MathOp &x) {
        const auto fp = [](const Type::Any &t) {
          return t.template is<Type::Float16>() || t.template is<Type::Float32>() || t.template is<Type::Float64>();
        };
        const auto mathFn = [&](std::string_view name) {
          return dialect == Dialect::MSL1_0 ? "metal::" + std::string(name) : std::string(name);
        };
        return x.op.match_total(
            // OpenCL/C `abs` is integer-only; floats need `fabs`
            [&](const Math::Abs &v) { return fmt::format("{}({})", mathFn(fp(v.tpe) ? "fabs" : "abs"), mkTerm(v.x)); },
            // POLY_* macro on OpenCL: llvmpipe libclc crashes on precise sin/cos/tan range-reduction
            [&](const Math::Sin &v) { return fmt::format("{}({})", openCL() ? "POLY_SIN" : mathFn("sin"), mkTerm(v.x)); },
            [&](const Math::Cos &v) { return fmt::format("{}({})", openCL() ? "POLY_COS" : mathFn("cos"), mkTerm(v.x)); },
            [&](const Math::Tan &v) { return fmt::format("{}({})", openCL() ? "POLY_TAN" : mathFn("tan"), mkTerm(v.x)); },
            [&](const Math::Asin &v) { return fmt::format("{}({})", mathFn("asin"), mkTerm(v.x)); },
            [&](const Math::Acos &v) { return fmt::format("{}({})", mathFn("acos"), mkTerm(v.x)); },
            [&](const Math::Atan &v) { return fmt::format("{}({})", mathFn("atan"), mkTerm(v.x)); },
            [&](const Math::Sinh &v) { return fmt::format("{}({})", mathFn("sinh"), mkTerm(v.x)); },
            [&](const Math::Cosh &v) { return fmt::format("{}({})", mathFn("cosh"), mkTerm(v.x)); },
            [&](const Math::Tanh &v) { return fmt::format("{}({})", mathFn("tanh"), mkTerm(v.x)); },
            [&](const Math::Signum &v) -> std::string {
              if (dialect == Dialect::MSL1_0) return fmt::format("{}({})", mathFn("signum"), mkTerm(v.x));
              const auto x = mkTerm(v.x);
              return fmt::format("(({0}) > 0 ? 1 : (({0}) < 0 ? -1 : {1}))", x, fp(v.tpe) ? x : "0"s);
            },

            [&](const Math::Round &v) { return fmt::format("{}({})", mathFn("round"), mkTerm(v.x)); },
            [&](const Math::Ceil &v) { return fmt::format("{}({})", mathFn("ceil"), mkTerm(v.x)); },
            [&](const Math::Floor &v) { return fmt::format("{}({})", mathFn("floor"), mkTerm(v.x)); },
            [&](const Math::Rint &v) { return fmt::format("{}({})", mathFn("rint"), mkTerm(v.x)); },
            [&](const Math::Sqrt &v) { return fmt::format("{}({})", mathFn("sqrt"), mkTerm(v.x)); },
            [&](const Math::Cbrt &v) { return fmt::format("{}({})", mathFn("cbrt"), mkTerm(v.x)); },
            [&](const Math::Exp &v) { return fmt::format("{}({})", mathFn("exp"), mkTerm(v.x)); },
            [&](const Math::Expm1 &v) { return fmt::format("{}({})", mathFn("expm1"), mkTerm(v.x)); },
            [&](const Math::Log &v) { return fmt::format("{}({})", mathFn("log"), mkTerm(v.x)); },
            [&](const Math::Log1p &v) { return fmt::format("{}({})", mathFn("log1p"), mkTerm(v.x)); },
            [&](const Math::Log10 &v) { return fmt::format("{}({})", mathFn("log10"), mkTerm(v.x)); },
            [&](const Math::Pow &v) { return fmt::format("{}({}, {})", mathFn("pow"), mkTerm(v.x), mkTerm(v.y)); },
            [&](const Math::Atan2 &v) { return fmt::format("{}({}, {})", mathFn("atan2"), mkTerm(v.x), mkTerm(v.y)); },
            [&](const Math::Hypot &v) { return fmt::format("{}({}, {})", mathFn("hypot"), mkTerm(v.x), mkTerm(v.y)); },
            [&](const Math::Fma &v) { return fmt::format("{}({}, {}, {})", mathFn("fma"), mkTerm(v.x), mkTerm(v.y), mkTerm(v.z)); });
      },
      [&](const Expr::Cast &x) { return fmt::format("(({}) {})", mkTpe(x.as), mkTerm(x.from)); },
      [&](const Expr::BitCast &x) { return reinterpretScalar(mkTerm(x.from), x.from.tpe(), x.as); },
      [&](const Expr::Invoke &x) {
        return fmt::format("{}({})", fqcn(calleeName(x)), callArgs(x) ^ mk_string(", ", [&](const auto &arg) { return mkTerm(arg); }));
      }, //
      [&](const Expr::Index &x) { return fmt::format("{}[{}]", mkTerm(x.lhs), mkTerm(x.idx)); },
      [&](const Expr::RefTo &x) {
        if (x.idx && dialect == Dialect::MSL1_0 && sizeAlignOf(x.comp, 0).size == 0) {
          std::string member = repr(x.lhs);
          if (const auto select = x.lhs.template get<Term::Select>(); select)
            for (auto it = select->steps.rbegin(); it != select->steps.rend(); ++it)
              if (const auto field = it->template get<PathStep::Field>(); field) {
                member = field->name;
                break;
              }
          throw BackendException(fmt::format("MSL cannot index zero-size member {} of type {}", member, mkTpe(x.comp)));
        }
        // pointer-to-array: `&base[0][idx]` matches the mkDecl declarator; `&base[idx]` would stride by sub-array
        if (x.idx)
          if (auto pt = x.lhs.tpe().template get<Type::Ptr>(); pt && pt->comp.template is<Type::Arr>())
            return fmt::format("&({})[0][{}]", mkTerm(x.lhs), mkTerm(*x.idx));
        auto str = fmt::format("&({} /*{}*/)", mkTerm(x.lhs), mkTpe(x.comp));
        // a value lhs would make `&value[idx]` illegal C, so drop the idx; a pointer/array lhs keeps it
        const bool valueLhs = !x.lhs.tpe().template is<Type::Ptr>() && !x.lhs.tpe().template is<Type::Arr>();
        if (x.idx && !valueLhs) str += fmt::format("[{}]", mkTerm(*x.idx));
        return str;
      },
      [&](const Expr::Alloc &x) { return fmt::format("{{/*{}*/}}", to_string(x)); },
      [&](const Expr::ForeignCall &x) {
        const auto callee = dialect == Dialect::C11 && x.name == conventions::HostGroupState
                                ? fmt::format("{}.group_state", program_meta::HostTableSymbol)
                                : x.name;
        return fmt::format("{}({})", callee, x.args ^ mk_string(", ", [&](const auto &arg) { return mkTerm(arg); }));
      },
      [&](const Expr::OffsetOf &x) { return fmt::format("__builtin_offsetof({}, {})", mkTpe(x.structTpe), x.field); },
      [&](const Expr::SizeOf &x) {
        if (dialect == Dialect::MSL1_0 && sizeAlignOf(x.forTpe, 0).size == 0) return "0ul"s;
        return fmt::format("sizeof({})", mkTpe(x.forTpe));
      });
}

// C/OpenCL forbid whole-array assignment; copy element-wise (a nested loop per array level)
std::string backend::CSource::mkValueCopy(const std::string &lhs, const std::string &rhs, const Type::Any &tpe, int depth) const {
  if (auto a = tpe.template get<Type::Arr>()) {
    const auto i = fmt::format("_ac{}", depth);
    return fmt::format("for (int {} = 0; {} < {}; {}++) {{ {} }}", i, i, a->length, i,
                       mkValueCopy(fmt::format("{}[{}]", lhs, i), fmt::format("{}[{}]", rhs, i), a->comp, depth + 1));
  }
  // XXX rusticl zeroes a whole-struct read of a private var in a loop, so copy scalar leaves:
  // XXX   S s; s.off = x; for (...) { S t = s; }  ->  t.off reads back 0
  if (auto s = tpe.template get<Type::Struct>(); s && openCL()) {
    const auto name = fqcn(s->name);
    // a populated union stays whole; naming its members would not preserve the active one
    // a zero-size member has no storage in the emitted body, so it must not be named
    if (const auto it = structDefsByName.find(name);
        it != structDefsByName.end() && (it->second.empty() || !(unionDefNames ^ contains(name))))
      return it->second | map([&](const auto &m) {
               return mkValueCopy(fmt::format("{}.{}", lhs, m.first), fmt::format("{}.{}", rhs, m.first), m.second, depth);
             })                                                       //
             | filter([](const auto &copy) { return !copy.empty(); }) //
             | mk_string(" ");
  }
  return fmt::format("{} = {};", lhs, rhs);
}

std::string backend::CSource::mkVolatileCopy(const std::string &lhs, const std::string &rhs, const Type::Any &tpe, int depth) const {
  if (const auto array = tpe.template get<Type::Arr>()) {
    const auto index = fmt::format("_vc{}", depth);
    return fmt::format("for (int {} = 0; {} < {}; {}++) {{ {} }}", index, index, array->length, index,
                       mkVolatileCopy(fmt::format("{}[{}]", lhs, index), fmt::format("{}[{}]", rhs, index), array->comp, depth + 1));
  }
  if (const auto structure = tpe.template get<Type::Struct>()) {
    const auto name = fqcn(structure->name);
    if (unionDefNames ^ contains(name))
      throw BackendException("volatile access to union " + repr(structure->name) + " is unsupported for MSL");
    const auto members = structDefsByName.find(name);
    if (members == structDefsByName.end()) throw BackendException("volatile access to undeclared struct " + repr(structure->name));
    return members->second | map([&](const auto &member) {
             return mkVolatileCopy(fmt::format("{}.{}", lhs, member.first), fmt::format("{}.{}", rhs, member.first), member.second,
                                   depth + 1);
           })
           | mk_string(" ");
  }
  return fmt::format("{} = {};", lhs, rhs);
}

std::string backend::CSource::mkVolatileHelper(const bool load, const Type::Any &tpe, const std::string &space) {
  const auto element = mkTpe(tpe), name = volatileHelperName(load, space, element);
  if (load)
    return fmt::format("{} {}(volatile {} {} *p) {{\n  {} r;\n  {}\n  return r;\n}}", element, name, space, element, element,
                       mkVolatileCopy("r", "(*p)", tpe, 0));
  return fmt::format("void {}(volatile {} {} *p, {} v) {{\n  {}\n}}", name, space, element, element, mkVolatileCopy("(*p)", "v", tpe, 0));
}

std::optional<std::string> backend::CSource::mkZeroInit(const Type::Any &tpe) const {
  if (dialect == Dialect::MSL1_0) return "{}"s;
  const std::function<bool(const Type::Any &, size_t)> reachesScalar = [&](const Type::Any &t, const size_t depth) -> bool {
    if (depth > 32) return false;
    if (const auto a = t.template get<Type::Arr>()) return a->length > 0 && reachesScalar(a->comp, depth + 1);
    if (const auto s = t.template get<Type::Struct>()) {
      const auto members = structDefsByName.find(fqcn(s->name));
      if (members == structDefsByName.end()) return false;
      const auto first = members->second ^ find([](const auto &) { return true; });
      return first ^ exists([&](const auto &member) { return reachesScalar(member.second, depth + 1); });
    }
    return !t.template is<Type::FnRef>() && !t.template is<Type::Unit0>() && !t.template is<Type::Nothing>();
  };
  return reachesScalar(tpe, 0) ? std::optional{"{0}"s} : std::nullopt;
}

std::string backend::CSource::mkStmt(const Stmt::Any &stmt) {
  // member-wise reads repeat side effects, so a struct only decomposes for a plain lvalue source
  const auto memberwise = [&](const Type::Any &tpe, const bool lvalueSource) {
    return tpe.is<Type::Arr>() || (openCL() && tpe.is<Type::Struct>() && lvalueSource);
  };
  return stmt.match_total( //
      [&](const Stmt::Var &x) {
        // a stateless callable is a placeholder byte; calls through it resolve statically
        if (x.name.tpe.is<Type::FnRef>()) return fmt::format("{};", mkDecl(x.name.tpe, localName(x.name.symbol)));
        if (x.name.tpe.is<Type::Unit0>()) return x.expr ? fmt::format("{};", mkExpr(*x.expr)) : ""s;
        if (isLocalArr(x.name.tpe)) {
          if (!x.expr || isPoisonInit(*x.expr)) return ""s;
          if (memberwise(x.name.tpe, x.expr->template is<Expr::Alias>()))
            return mkValueCopy(localName(x.name.symbol), mkExpr(*x.expr), x.name.tpe, 0);
          throw BackendException("workgroup array initializer is not representable");
        }
        if (x.expr)
          if (const auto alias = x.expr->template get<Expr::Alias>(); alias && !x.isMutable)
            if (const auto decl = mkArrayAliasDecl(x.name.tpe, alias->ref, localName(x.name.symbol))) return *decl + ";";
        if (x.expr && isPoisonInit(*x.expr) && (x.name.tpe.is<Type::Struct>() || x.name.tpe.is<Type::Arr>())) {
          return fmt::format("{};", mkDecl(x.name.tpe, localName(x.name.symbol)));
        }
        if (x.expr && memberwise(x.name.tpe, x.expr->template is<Expr::Alias>()))
          return fmt::format("{}; {}", mkDecl(x.name.tpe, localName(x.name.symbol)),
                             mkValueCopy(localName(x.name.symbol), mkExpr(*x.expr), x.name.tpe, 0));
        if (!x.expr && x.name.tpe.is<Type::Struct>())
          if (const auto init = mkZeroInit(x.name.tpe)) return fmt::format("{} = {};", mkDecl(x.name.tpe, localName(x.name.symbol)), *init);
        return fmt::format("{}{};", mkDecl(x.name.tpe, localName(x.name.symbol)), x.expr ? " = " + mkExpr(*x.expr) : "");
      },
      [&](const Stmt::Mut &x) {
        if (x.name.tpe.template is<Type::FnRef>()) return ""s;
        if (isPoisonInit(x.expr) && (x.name.tpe.template is<Type::Struct>() || x.name.tpe.template is<Type::Arr>())) return ""s;
        if (x.name.tpe.template is<Type::Unit0>()) return fmt::format("{};", mkExpr(x.expr));
        if (memberwise(x.name.tpe, x.expr.template is<Expr::Alias>())) return mkValueCopy(mkTerm(x.name), mkExpr(x.expr), x.name.tpe, 0);
        return fmt::format("{} = {};", mkTerm(x.name), mkExpr(x.expr));
      },
      [&](const Stmt::Update &x) {
        if (memberwise(x.value.tpe(), true)) // a Term source is always a plain lvalue
          return mkValueCopy(fmt::format("{}[{}]", mkTerm(x.lhs), mkTerm(x.idx)), mkTerm(x.value), x.value.tpe(), 0);
        return fmt::format("{}[{}] = {};", mkTerm(x.lhs), mkTerm(x.idx), mkTerm(x.value));
      },
      [&](const Stmt::While &x) {
        const auto body = x.body ^ mk_string("\n", [&](const auto &s) { return mkStmt(s); });
        if (dialect == Dialect::MSL1_0)
          return fmt::format("while(true) {{\n{}\n{}\n}}", fmt::format("if (!({})) break;", mkMslOpaque(x.cond)) ^ indent(2),
                             body ^ indent(2));
        return fmt::format("while({}) {{\n{}\n}}", mkTerm(x.cond), body ^ indent(2));
      },
      [&](const Stmt::ForRange &x) {
        const auto body = x.body ^ mk_string("\n", [&](const auto &s) { return mkStmt(s); });
        const auto induction = localName(x.induction.symbol);
        const auto ub = dialect == Dialect::MSL1_0 ? mkMslOpaque(x.ubExcl) : mkTerm(x.ubExcl);
        return fmt::format("for({} {} = {}; {} < {}; {} += {}) {{\n{}\n}}",     //
                           mkTpe(x.induction.tpe), induction, mkTerm(x.lbIncl), //
                           induction, ub, induction, mkTerm(x.step), body ^ indent(2));
      },
      [&](const Stmt::Break &) { return "break;"s; },   //
      [&](const Stmt::Cont &) { return "continue;"s; }, //
      [&](const Stmt::Cond &x) {
        auto trueBr = x.trueBr ^ mk_string("{\n", "\n", "\n}", [&](const auto &s) { return mkStmt(s) ^ indent(2); });
        if (x.falseBr.empty()) {
          return fmt::format("if ({}) {}", mkTerm(x.cond), trueBr);
        } else {
          auto falseBr = x.falseBr ^ mk_string("{\n", "\n", "\n}", [&](const auto &s) { return mkStmt(s) ^ indent(2); });
          // Metal can miscompile an empty taken arm guarding a loop latch through a mutable flag.
          if (dialect == Dialect::MSL1_0 && x.trueBr.empty()) return fmt::format("if (!({})) {}", mkTerm(x.cond), falseBr);
          return fmt::format("if ({}) {} else {}", mkTerm(x.cond), trueBr, falseBr);
        }
      },
      [&](const Stmt::Return &x) { return "return " + mkExpr(x.value) + ";"; }, //
      // Annotations carry no codegen meaning; unwrap and recurse.
      [&](const Stmt::Annotated &x) { return mkStmt(x.inner); },
      [&](const Stmt::Try &) -> std::string { throw std::logic_error("Stmt::Try should be erased"); },
      [&](const Stmt::Raise &) -> std::string { throw std::logic_error("Stmt::Raise should be erased"); },
      [&](const Stmt::Rethrow &) -> std::string { throw std::logic_error("Stmt::Rethrow should be erased"); });
}

std::string backend::CSource::mkFnProto(const Function &fnTree) {
  bindLocalNames(fnTree);

  const auto entry = fnTree.convention.is<CallConvention::OffloadEntry>();

  const auto argDecls = [&](const Arg &arg, const size_t idx) -> std::vector<std::string> {
    kernelBoundary = entry;
    const auto tpe = mkTpe(arg.named.tpe);
    const auto name = localName(arg.named.symbol);
    switch (dialect) {
      case Dialect::OpenCL1_1:
      case Dialect::OpenCL2_0: {
        // clSetKernelArg binds an owning cl_mem, not an arbitrary interior pointer.  Source kernels receive
        // each Global/Constant pointer as owner+byte-offset and reconstruct the logical typed pointer in mkFn.
        const auto ptr = arg.named.tpe.template get<Type::Ptr>();
        const bool offsetAbi =
            entry && ptr && (ptr->space.template is<TypeSpace::Global>() || ptr->space.template is<TypeSpace::Constant>());
        // the host mirrors a by-value struct into a buffer like any other pointer argument
        const bool mirroredStruct = entry && arg.named.tpe.template is<Type::Struct>();
        const auto offset = fmt::format("ulong _polyregion_arg_byte_offset_{}", idx);
        if (offsetAbi) return {mkDecl(arg.named.tpe, fmt::format("_polyregion_arg_base_{}", idx)), offset};
        if (mirroredStruct) return {fmt::format("global {}* _polyregion_arg_base_{}", tpe, idx), offset};
        return {mkDecl(arg.named.tpe, name)};
      }
      case Dialect::MSL1_0: {
        if (auto arr = arg.named.tpe.template get<Type::Ptr>())
          return {arr->space.match_total([&](TypeSpace::Global) { return fmt::format("{} {} [[buffer({})]]", tpe, name, idx); }, //
                                         [&](TypeSpace::Constant) { return fmt::format("{} {} [[buffer({})]]", tpe, name, idx); },
                                         [&](TypeSpace::Local) { return fmt::format("{} {} [[threadgroup({})]]", tpe, name, idx); }, //
                                         [&](TypeSpace::Private) { return fmt::format("{} &{} [[buffer({})]]", tpe, name, idx); })};
        return {fmt::format("device {} &{} [[buffer({})]]", tpe, name, idx)};
      }
      case Dialect::C11:
        if (arg.named.tpe.template is<Type::Unit0>() || arg.named.tpe.template is<Type::Nothing>()) return {};
        return {mkDecl(arg.named.tpe, name)};
    }
  };
  auto argExprs = flatParams(fnTree.decl) | zip_with_index<size_t>() | flat_map(argDecls) | to_vector();
  kernelBoundary = false;
  if (dialect == Dialect::C11 && entry) argExprs ^= prepend("int64_t "s + TidParameter);

  if (dialect == Dialect::MSL1_0) {

    std::set<std::pair<std::string, std::string>> iargs; // ordered set for consistency
    // a SpecOp can nest in a loop/branch body, not just a top-level Var/Mut, so scan the whole function
    for (const auto &expr : fnTree.collect_all<Expr::Any>()) {
      auto spec = expr.template get<Expr::SpecOp>();
      if (!spec) continue;
      if (spec->op.is<Spec::GpuGlobalIdx>()) iargs.emplace("get_global_id", "thread_position_in_grid");
      if (spec->op.is<Spec::GpuGlobalSize>()) iargs.emplace("get_global_size", "threads_per_grid");
      if (spec->op.is<Spec::GpuGroupIdx>()) iargs.emplace("get_group_id", "threadgroup_position_in_grid");
      if (spec->op.is<Spec::GpuGroupSize>()) iargs.emplace("get_num_groups", "threadgroups_per_grid");
      if (spec->op.is<Spec::GpuLocalIdx>()) iargs.emplace("get_local_id", "thread_position_in_threadgroup");
      if (spec->op.is<Spec::GpuLocalSize>()) iargs.emplace("get_local_size", "threads_per_threadgroup");
    }
    argExprs ^= concat(iargs ^ map([](const auto &name, const auto &attr) { return fmt::format("uint3 __{}__ [[ {} ]]", name, attr); }));
  }

  std::string fnPrefix;
  switch (dialect) {
    case Dialect::C11: fnPrefix = entry ? "POLYC_EXPORT " : ""; break;
    case Dialect::MSL1_0:
    case Dialect::OpenCL1_1:
    case Dialect::OpenCL2_0:
      if (entry) {
        fnPrefix = "kernel ";
      }
      break;
    default: fnPrefix = "";
  }

  return fmt::format("{}{} {}({})", fnPrefix, mkTpe(fnTree.decl.rtn), fqcn(fnTree.decl.name), argExprs ^ mk_string(", "));
}

std::vector<Stmt::Var> backend::CSource::localArrays(const Function &fnTree) {
  const auto allVars = fnTree.body ^ flat_map([](const auto &s) { return s.template collect_all<Stmt::Var>(); });
  Set<std::string> seen;
  std::vector<Stmt::Var> localVars;
  localVars.reserve(allVars.size());
  for (const auto &v : allVars)
    if (isLocalArr(v.name.tpe) && seen.insert(v.name.symbol).second) localVars.emplace_back(v);
  return localVars;
}

backend::CSource::LocalUsage backend::CSource::localUsage(const std::vector<Stmt::Var> &localVars) {
  return localVars ^ fold_left(LocalUsage{.fixedBytes = 0, .fixedSizeExprs = {}, .dynamic = nullptr}, [&](LocalUsage acc, const auto &v) {
           const auto extent = arrayExtent(v.name.tpe);
           if (!extent) throw BackendException("workgroup array extent overflow");
           if (extent->count == 0) {
             if (!acc.dynamic) acc.dynamic = &v.name;
           } else if (const auto bytes = scalarBytes(extent->element)) {
             if (extent->count > std::numeric_limits<uint64_t>::max() / *bytes) throw BackendException("workgroup array extent overflow");
             const auto total = extent->count * *bytes;
             if (acc.fixedBytes > std::numeric_limits<uint64_t>::max() - total) throw BackendException("workgroup array extent overflow");
             acc.fixedBytes += total;
           } else acc.fixedSizeExprs.push_back(fmt::format("({} * sizeof({}))", extent->count, mkTpe(extent->element)));
           return acc;
         });
}

std::string backend::CSource::mkFn(const Function &fnTree) {
  bindLocalNames(fnTree);
  currentFn = fqcn(fnTree.decl.name);
  const auto localVars = localArrays(fnTree);
  const auto usage = localUsage(localVars);
  if (usage.fixedBytes > workgroupMemoryBytes || (usage.dynamic && usage.fixedBytes >= workgroupMemoryBytes))
    throw BackendException(fmt::format("workgroup storage exceeds configured capacity of {} bytes", workgroupMemoryBytes));

  const bool inPlace = usage.dynamic && scalarBytes(usage.dynamic->tpe.template get<Type::Arr>()->comp) == 1;
  const auto regionName = [&] {
    if (!usage.dynamic) return ""s;
    return inPlace ? localName(usage.dynamic->symbol) : localName("#workgroup_region");
  }();
  const auto fixedExpr = usage.fixedSizeExprs ^ mk_string("", " + ", "", [](const auto &x) { return x; });
  const auto remaining = workgroupMemoryBytes - usage.fixedBytes;
  const auto available = fixedExpr.empty() ? std::to_string(remaining) : fmt::format("{} - ({})", remaining, fixedExpr);
  std::vector<std::string> regionConditions;
  if (!fixedExpr.empty()) regionConditions.push_back(fmt::format("({}) <= {}", fixedExpr, remaining));
  if (usage.dynamic) {
    const auto required = fnTree.template collect_all<Expr::Cast>() | collect([&](const auto &cast) -> std::optional<std::string> {
                            if (const auto ptr = cast.as.template get<Type::Ptr>(); ptr && ptr->space.template is<TypeSpace::Local>())
                              if (const auto structure = ptr->comp.template get<Type::Struct>()) return mkTpe(structure->widen());
                            return std::nullopt;
                          })
                          | to<Set>();
    regionConditions ^=
        concat(required ^ map([&](const auto &structure) { return fmt::format("sizeof({}) <= ({})", structure, available); }));
  }
  const auto condition = regionConditions ^ mk_string("", " && ", "", [](const auto &x) { return x; });
  const auto regionExtent = condition.empty() ? available : fmt::format("(({}) ? {} : -1)", condition, available);
  const auto regionDecl = [&](const Type::Any &element, const TypeSpace::Any &space, const std::string &name) {
    return fmt::format("__attribute__((aligned(16))) {}{};", mkArrayDecl(element, space, name, regionExtent),
                       dialect == Dialect::C11 ? " = {0}" : "");
  };

  std::vector<std::string> regionDecls;
  if (usage.dynamic && !inPlace) regionDecls.push_back(regionDecl(Type::IntS8(), TypeSpace::Local(), regionName));

  const auto entryAbiDecl = [&](const Arg &arg, const size_t idx) -> std::optional<std::string> {
    const auto base = fmt::format("_polyregion_arg_base_{}", idx);
    const auto offset = fmt::format("_polyregion_arg_byte_offset_{}", idx);
    if (arg.named.tpe.template is<Type::Struct>()) {
      const auto tpe = mkTpe(arg.named.tpe);
      return fmt::format("{} {} = *((global {}*) (((global uchar*) {}) + {}));", tpe, localName(arg.named.symbol), tpe, base, offset);
    }
    const auto ptr = arg.named.tpe.template get<Type::Ptr>();
    if (!ptr || (!ptr->space.template is<TypeSpace::Global>() && !ptr->space.template is<TypeSpace::Constant>())) return std::nullopt;
    const auto *const bytePtr = ptr->space.template is<TypeSpace::Global>() ? "global uchar*" : "constant uchar*";
    return fmt::format("{} = {} == POLYREGION_OPENCL_NULL_POINTER_OFFSET ? (({}) 0) : (({}) ((({}) {}) + {}));",
                       mkDecl(arg.named.tpe, localName(arg.named.symbol)), offset, mkTpe(arg.named.tpe), mkTpe(arg.named.tpe), bytePtr,
                       base, offset);
  };
  const auto entryAbiDecls = openCL() && fnTree.convention.is<CallConvention::OffloadEntry>()
                                 ? flatParams(fnTree.decl) | zip_with_index<size_t>() | collect(entryAbiDecl) | to_vector()
                                 : std::vector<std::string>{};

  const auto localDecls = localVars ^ map([&](const auto &v) {
                            const auto a = v.name.tpe.template get<Type::Arr>();
                            if (!a || a->length != 0) {
                              const auto init = dialect == Dialect::C11 ? mkZeroInit(v.name.tpe) : std::nullopt;
                              return fmt::format("{}{};", mkDecl(v.name.tpe, localName(v.name.symbol)), init ? " = " + *init : "");
                            }
                            const auto name = localName(v.name.symbol);
                            if (name == regionName) return regionDecl(a->comp, a->space, name);
                            const auto ptr = Type::Ptr(a->comp, a->space).widen();
                            return fmt::format("{} = (({}) {});", mkDecl(ptr, name), mkTpe(ptr), regionName);
                          });
  if (!usage.fixedSizeExprs.empty() && !usage.dynamic)
    regionDecls.push_back(fmt::format("typedef char _polyregion_workgroup_capacity[({}) <= {} ? 1 : -1];", fixedExpr, remaining));
  const auto stmts =
      concat(concat(concat(entryAbiDecls, regionDecls), localDecls), fnTree.body ^ map([&](const auto &s) { return mkStmt(s); }));
  return fmt::format("{} {}", mkFnProto(fnTree), stmts ^ mk_string("{\n", "\n", "\n}", [&](const auto &s) { return s ^ indent(2); }));
}

CompileResult backend::CSource::compileProgram(const Program &program_, const compiletime::OptLevel &opt) {
  auto program = program_;

  const auto start = compiler::nowMono();

  structDefsByName = program.defs | map([&](const auto &def) {
                       return std::pair{fqcn(def.name), def.members ^ map([&](const auto &m) { return std::pair{m.symbol, m.tpe}; })};
                     }) //
                     | to<Map>();
  unionDefNames = program.defs                                           //
                  | filter([](const auto &def) { return def.isUnion; })  //
                  | map([&](const auto &def) { return fqcn(def.name); }) //
                  | to<Set>();
  auto renderStorageMember = [&](const Named &m) { return fmt::format("  {};", mkDecl(m.tpe, m.symbol)); };
  const auto tagOf = [&](const Sym &name) { return dialect == Dialect::C11 ? fmt::format("polyregion_tag_{}", fqcn(name)) : fqcn(name); };
  const auto renderStructDef = [&](const StructDef &def) {
    std::vector<std::string> members;
    std::string attribute;
    if (dialect != Dialect::MSL1_0) {
      members = def.members | map(renderStorageMember) | to_vector();
    } else {
      const auto layout = layoutOf(structDefsByName.find(fqcn(def.name))->second, def.isUnion, 0);
      int64_t emitted = 0, emittedAlignment = 1;
      size_t pads = 0;
      for (const auto &member : layout.members) {
        const auto sizeAlign = sizeAlignOf(member.tpe, 0);
        const bool zeroSize = sizeAlign.size == 0;
        if (def.isUnion) {
          if (zeroSize) continue;
          members.push_back(renderStorageMember(Named(member.name, member.tpe)));
          emittedAlignment = std::max(emittedAlignment, sizeAlign.align);
          continue;
        }
        if (zeroSize) continue;
        if (member.offset > alignTo(emitted, sizeAlign.align))
          members.push_back(fmt::format("  uint8_t _polyregion_layout_pad_{}[{}];", pads++, member.offset - emitted));
        members.push_back(renderStorageMember(Named(member.name, member.tpe)));
        emitted = member.offset + sizeAlign.size;
        emittedAlignment = std::max(emittedAlignment, sizeAlign.align);
      }
      if (layout.align > emittedAlignment) attribute = fmt::format(" __attribute__((aligned({})))", layout.align);
    }
    return fmt::format("{} {} {}{};\n", def.isUnion ? "union" : "struct", tagOf(def.name),
                       members | mk_string("{\n", "\n", "\n}", [](const std::string &line) { return line; }), attribute);
  };

  // only by-value members create a definition-order dependency; pointer members resolve via the forward decl
  auto structsAndDeps = program.defs | map([&](const auto &def) {
                          const auto deps = def.members ^ collect([&](const auto &m) -> std::optional<Sym> {
                                              Type::Any base = m.tpe;
                                              while (auto a = base.template get<Type::Arr>())
                                                base = a->comp;
                                              return base.template get<Type::Struct>() ^ map([](const auto &s) { return s.name; });
                                            });
                          return std::pair{def, deps};
                        }) //
                        | to<Map>();

#define POLYREGION_C_HOST_TABLE_FIELD(name, ret, params) "  " #ret " (*" #name ") " #params ";\n"
  const auto includes =
      dialect == Dialect::C11
          ? std::vector<std::string>{"#include <stdint.h>\n#include <stdbool.h>\n#include <math.h>\n#include <stdatomic.h>",
                                     "#if defined(_WIN32)\n#define POLYC_EXPORT __declspec(dllexport)\n#else\n"
                                     "#define POLYC_EXPORT __attribute__((visibility(\"default\")))\n#endif",
                                     std::string("typedef struct {\n") + POLYREGION_HOST_TABLE(POLYREGION_C_HOST_TABLE_FIELD)
                                         + "} _polyregion_host_table;\nPOLYC_EXPORT _polyregion_host_table " + program_meta::HostTableSymbol
                                         + ";"}
      : dialect == Dialect::MSL1_0
          ? std::vector<std::string>{"template <typename T> static inline T polyregion_opaque(T x) { volatile T v = x; return v; }"}
          : std::vector<std::string>{};
#undef POLYREGION_C_HOST_TABLE_FIELD
  // forward-declare every struct so pointer members (including cyclic ones) resolve
  const auto typedefs = program.defs ^ map([&](const auto &def) {
                          return fmt::format("typedef {} {} {};", def.isUnion ? "union" : "struct", tagOf(def.name), fqcn(def.name));
                        });

  // emit struct bodies in by-value dependency order; a recursive cycle bails with a note
  std::vector<std::string> structBodies;
  Set<Sym> resolved;
  while (resolved.size() != program.defs.size()) {
    const auto noDeps = structsAndDeps                                  //
                        | filter([&](const auto &s, const auto &deps) { //
                            return !(resolved ^ contains(s.name)) && deps ^ forall([&](const auto &d) { return resolved ^ contains(d); });
                          })     //
                        | keys() //
                        | to_vector();
    if (noDeps.empty()) {
      structBodies ^= concat(std::vector<std::string>{"// Some structs cannot be resolved due to recursive by-value dependencies"});
      break;
    }
    structBodies ^= concat(noDeps ^ map(renderStructDef));
    resolved ^= concat(noDeps ^ map([](const auto &s) { return s.name; }));
  }

  auto allFns = program.functions;
  if (program.entry) allFns ^= prepend(*program.entry);

  // hoist string literals to named program-scope constant arrays (collection order is deterministic); an inline
  // OpenCL literal has no addressable storage so reading it through a pointer yields garbage
  const char *constQual = [&] {
    if (openCL()) return "__constant ";
    if (dialect == Dialect::MSL1_0) return "constant ";
    return "static const ";
  }();
  stringConstNames.clear();
  const auto stringDecls =                                                                    //
      allFns                                                                                  //
      | flat_map([](const auto &fn) { return fn.template collect_all<Term::StringConst>(); }) //
      | map([](const auto &sc) { return sc.value; })                                          //
      | distinct()                                                                            //
      | map([&](const auto &value) {                                                          //
          const auto name = fmt::format("_polyregion_str_{}", stringConstNames.size());
          stringConstNames.emplace(value, name);
          // MSL is C++ so char and int8_t do not convert
          return fmt::format("{}{} {}[] = \"{}\";", constQual, mkTpe(Type::IntS8()), name, escapeCString(value));
        }) //
      | to_vector();

  const auto typeNames =
      program.defs ^ flat_map([&](const auto &def) {
        return std::vector<std::string>{fqcn(def.name)} ^ concat(def.members ^ map([&](const auto &member) { return member.symbol; }));
      });
  fileScopeNames = typeNames                                                                  //
                   | concat(allFns ^ map([&](const auto &fn) { return fqcn(fn.decl.name); })) //
                   | concat(stringConstNames ^ values())                                      //
                   | to<Set>();

  std::vector<std::string> volatileHelpers;
  if (dialect == Dialect::MSL1_0) {
    Set<std::string> emitted;
    const auto add = [&](const bool load, const Type::Any &tpe, const Term::Any &ptr) {
      if (!tpe.template is<Type::Struct>()) return;
      const auto space = mslPtrSpace(ptr), name = volatileHelperName(load, space, mkTpe(tpe));
      if (emitted.insert(name).second) volatileHelpers.push_back(mkVolatileHelper(load, tpe, space));
    };
    for (const auto &fn : allFns) {
      for (const auto &load : fn.template collect_all<Spec::GpuVolatileLoad>())
        add(true, load.rtn, load.ptr);
      for (const auto &store : fn.template collect_all<Spec::GpuVolatileStore>())
        add(false, store.value.tpe(), store.ptr);
    }
  }

  const auto casHelpers =
      allFns                                                                                   //
      | flat_map([](const auto &fn) { return fn.template collect_all<Spec::GpuAtomicCAS>(); }) //
      | collect([&](const auto &cas) -> std::optional<std::string> {
          if (dialect == Dialect::C11) {
            const auto type = mkTpe(cas.rtn);
            return fmt::format("static {} {}(volatile _Atomic({}) *p, {} e, {} v) {{\n"
                               "  atomic_compare_exchange_strong_explicit(p, &e, v, memory_order_relaxed, memory_order_relaxed);\n"
                               "  return e;\n"
                               "}}",
                               type, atomicCasHelperName("", type), type, type, type);
          }
          if (dialect != Dialect::MSL1_0 || !narrowInteger(cas.rtn)) return std::nullopt;
          const auto space = mslPtrSpace(cas.ptr);
          const auto [atomic, value] = mslAtomicInt(cas.rtn);
          return fmt::format("static {} {}({} {} *p, {} e, {} v) {{\n"
                             "  {} observed = e;\n"
                             "  while (!metal::atomic_compare_exchange_weak_explicit(p, &observed, v, metal::memory_order_relaxed, "
                             "metal::memory_order_relaxed) && observed == e) {{}}\n"
                             "  return observed;\n"
                             "}}",
                             value, atomicCasHelperName(space, value), space, atomic, value, value, value);
        })         //
      | distinct() //
      | to_vector();

  const auto atomicHelpers = dialect == Dialect::C11
                                 ? allFns                                                                                       //
                                       | flat_map([](const auto &fn) { return fn.template collect_all<Spec::GpuAtomicRMW>(); }) //
                                       | collect([&](const auto &atomic) -> std::optional<std::string> {
                                           const bool minimum = atomic.op.template is<AtomicOp::Min>();
                                           if (!minimum && !atomic.op.template is<AtomicOp::Max>()) return std::nullopt;
                                           const auto type = mkTpe(atomic.rtn), name = atomicMinMaxHelperName(minimum, type);
                                           return fmt::format("static {} {}(volatile _Atomic({}) *p, {} v) {{\n"
                                                              "  {} old = atomic_load_explicit(p, memory_order_relaxed);\n"
                                                              "  while (v {} old && !atomic_compare_exchange_weak_explicit(p, &old, v, "
                                                              "memory_order_relaxed, memory_order_relaxed)) {{}}\n"
                                                              "  return old;\n"
                                                              "}}",
                                                              type, name, type, type, type, minimum ? "<" : ">");
                                         })         //
                                       | distinct() //
                                       | to_vector()
                                 : std::vector<std::string>{};

  std::vector<std::string> popCountHelpers;
  if (dialect != Dialect::MSL1_0) {
    // C11 has no standard population count and OpenCL added its builtin in 1.2. Emit the same
    // width-specific SWAR fallback for both, then let newer OpenCL compilers select popcount.
    const auto popCounts = allFns ^ flat_map([](const auto &fn) { return fn.template collect_all<Intr::PopCount>(); });
    const auto wide = [](const Intr::PopCount &op) { return op.rtn.template is<Type::IntU64>() || op.rtn.template is<Type::IntS64>(); };
    const bool needs32 = popCounts ^ exists([&](const auto &op) { return !wide(op); });
    const bool needs64 = popCounts ^ exists(wide);
    const auto u32 = mkTpe(Type::IntU32()), u64 = mkTpe(Type::IntU64());
    if (needs32)
      popCountHelpers.emplace_back(fmt::format("static {} _polyregion_popcount_u32({} x) {{\n"
                                               "  x -= (x >> 1) & (({}) 0x55555555);\n"
                                               "  x = (x & (({}) 0x33333333)) + ((x >> 2) & (({}) 0x33333333));\n"
                                               "  x = (x + (x >> 4)) & (({}) 0x0f0f0f0f);\n"
                                               "  return (x * (({}) 0x01010101)) >> 24;\n"
                                               "}}",
                                               u32, u32, u32, u32, u32, u32, u32));
    if (needs64)
      popCountHelpers.emplace_back(fmt::format("static {} _polyregion_popcount_u64({} x) {{\n"
                                               "  x -= (x >> 1) & (({}) 0x5555555555555555);\n"
                                               "  x = (x & (({}) 0x3333333333333333)) + ((x >> 2) & (({}) 0x3333333333333333));\n"
                                               "  x = (x + (x >> 4)) & (({}) 0x0f0f0f0f0f0f0f0f);\n"
                                               "  return (x * (({}) 0x0101010101010101)) >> 56;\n"
                                               "}}",
                                               u64, u64, u64, u64, u64, u64, u64));
    if (needs32 || needs64) {
      std::string native, fallback;
      if (needs32) {
        native += "#define POLY_POPCOUNT32(x) popcount(x)\n";
        fallback += "#define POLY_POPCOUNT32(x) _polyregion_popcount_u32(x)\n";
      }
      if (needs64) {
        native += "#define POLY_POPCOUNT64(x) popcount(x)\n";
        fallback += "#define POLY_POPCOUNT64(x) _polyregion_popcount_u64(x)\n";
      }
      popCountHelpers.emplace_back(openCL() ? "#if defined(__OPENCL_C_VERSION__) && __OPENCL_C_VERSION__ >= 120\n" + native + "#else\n"
                                                  + fallback + "#endif"
                                            : fallback);
    }
  }

  std::vector<std::string> hostExports;
  if (dialect == Dialect::C11)
    for (const auto &fn : allFns) {
      if (!fn.convention.is<CallConvention::OffloadEntry>()) continue;
      const auto usage = localUsage(localArrays(fn));
      const auto bytes = usage.fixedSizeExprs ^ fold_left(std::to_string(usage.fixedBytes), [](const auto &acc, const auto &expr) {
                           return acc + " + " + expr;
                         });
      hostExports.push_back(fmt::format("POLYC_EXPORT const int64_t {}{} = (int64_t) ({});", fqcn(fn.decl.name),
                                        program_meta::HostStaticLocalBytesSuffix, bytes));
      if (const auto abi = hostAbiOf(program, fn))
        hostExports.push_back(fmt::format("POLYC_EXPORT const int64_t {}{} = {};", fqcn(fn.decl.name), program_meta::HostAbiSuffix, *abi));
    }

  const auto protos = allFns ^ mk_string("\n", [&](const auto &fn) { return fmt::format("{};", mkFnProto(fn)); });
  auto code = includes                                                       //
              | concat(typedefs)                                             //
              | concat(structBodies)                                         //
              | concat(stringDecls)                                          //
              | concat(volatileHelpers)                                      //
              | concat(atomicHelpers)                                        //
              | concat(casHelpers)                                           //
              | concat(popCountHelpers)                                      //
              | concat(hostExports)                                          //
              | append(protos)                                               //
              | append(std::string("\n"))                                    //
              | concat(allFns ^ map([&](const auto &f) { return mkFn(f); })) //
              | mk_string("\n");

  std::vector<std::string> features;
  if (usesTpe<Type::Float64>(allFns, program.defs)) features.emplace_back("fp64");

  // OpenCL half/double is behind cl_khr_fp16/cl_khr_fp64.
  if (openCL()) {
    // the runtime builds a 2.0 module at the device's -cl-std, which a 1.1 module never needs
    std::string pragmas = dialect == Dialect::OpenCL2_0 ? "#define POLYREGION_OPENCL_C_VERSION 200\n" : "";
    if (dialect == Dialect::OpenCL2_0) features ^= concat(compiletime::OpenCL2Features ^ map([](const auto &f) { return std::string(f); }));
    if (usesTpe<Type::Float64>(allFns, program.defs)) {
      pragmas += "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n";
    }
    if (usesTpe<Type::Float16>(allFns, program.defs)) {
      pragmas += "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n";
      features.emplace_back("fp16");
    }
    // do NOT key "int64" off `long`: it maps to cl_khr_int64_base_atomics, which plain long arithmetic
    // does not need, so it would wrongly SKIP on Rusticl
    const auto wideRmw = allFns ^ flat_map([](const auto &fn) { return fn.template collect_all<Spec::GpuAtomicRMW>(); })
                         ^ filter([](const auto &op) { return wideInteger(op.rtn); });
    const bool wideCas = allFns ^ flat_map([](const auto &fn) { return fn.template collect_all<Spec::GpuAtomicCAS>(); })
                         ^ exists([](const auto &op) { return wideInteger(op.rtn); });
    if (!wideRmw.empty() || wideCas) {
      pragmas += "#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable\n";
      features.emplace_back("int64");
    }
    if (wideRmw ^ exists([](const auto &op) {
          return op.op.template is<AtomicOp::Min>() || op.op.template is<AtomicOp::Max>() || op.op.template is<AtomicOp::And>()
                 || op.op.template is<AtomicOp::Or>() || op.op.template is<AtomicOp::Xor>();
        }))
      pragmas += "#pragma OPENCL EXTENSION cl_khr_int64_extended_atomics : enable\n";
    // POLY_NATIVE_TRIG routes the precise trig builtins to native_* on llvmpipe
    pragmas += "#ifdef POLY_NATIVE_TRIG\n"
               "#define POLY_SIN native_sin\n#define POLY_COS native_cos\n#define POLY_TAN native_tan\n"
               "#else\n"
               "#define POLY_SIN sin\n#define POLY_COS cos\n#define POLY_TAN tan\n"
               "#endif\n"
               "#define POLYREGION_OPENCL_NULL_POINTER_OFFSET ((ulong)-1)\n";
    code = pragmas + code;
  }

  std::string dialectName;
  switch (dialect) {
    case Dialect::C11: dialectName = "c11"; break;
    case Dialect::OpenCL1_1: dialectName = "opencl1_1"; break;
    case Dialect::OpenCL2_0: dialectName = "opencl2_0"; break;
    case Dialect::MSL1_0: dialectName = "msl1"; break;
    default: dialectName = "unknown";
  }

  return {std::vector<int8_t>(code.begin(), code.end()),
          features,
          {{compiler::nowMs(), compiler::elapsedNs(start), fmt::format("polyast_to_{}_c", dialectName), code, {}}},
          {},
          "",
          {}};
}
std::vector<StructLayout> backend::CSource::resolveLayouts(const std::vector<StructDef> &defs) { return std::vector<StructLayout>(); }
