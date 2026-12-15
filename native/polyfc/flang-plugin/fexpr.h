#pragma once

#include "ftypes.h"
#include "polyast.h"

namespace polyregion::polyfc {

polyast::Expr::Any selectAny(const polyast::Expr::Any &base, const polyast::Named &that);

struct FDescExtraMirror {
  static polyast::Type::Struct tpe();
};

struct FDimMirror {
  polyast::Named lowerBound{"lowerBound", polyast::Type::IntS64()};
  polyast::Named extent{"extent", polyast::Type::IntS64()};
  polyast::Named stride{"stride", polyast::Type::IntS64()};
  static polyast::Type::Struct tpe();
  [[nodiscard]] polyast::StructDef def() const;
};

struct FBoxedMirror {
  // see flang/include/flang/Runtime/descriptor-consts.h
  polyast::Named addr;
  polyast::Named sizeInBytes{"sizeInBytes", polyast::Type::IntS64()};
  polyast::Named version{"version", polyast::Type::IntS32()};
  polyast::Named rank{"rank", polyast::Type::IntU8()};
  polyast::Named type{"type", polyast::Type::IntS8()};
  polyast::Named attributes{"attributes", polyast::Type::IntU8()};
  polyast::Named extra{"extra", polyast::Type::IntU8()};
  size_t ranks;
  polyast::Named dims;
  std::optional<polyast::Named> derivedTypeInfo;

  explicit FBoxedMirror(const polyast::Type::Any &t, size_t ranks);
  FBoxedMirror();
  [[nodiscard]] polyast::Type::Any comp() const;
  [[nodiscard]] polyast::Type::Struct tpe() const;
  [[nodiscard]] polyast::StructDef def() const;
  friend bool operator==(const FBoxedMirror &, const FBoxedMirror &) = default;
};

struct FVarMirror {
  polyast::Type::Any comp;
};

// ====

struct FBoxed {
  polyast::Expr::Any base;
  FBoxedMirror mirror;

  FBoxed(polyast::Expr::Any base, FBoxedMirror aggregate);
  [[nodiscard]] polyast::Type::Any comp() const;
  [[nodiscard]] polyast::Expr::Any addr() const;
  [[nodiscard]] polyast::Expr::Any dims() const;
  [[nodiscard]] polyast::Expr::Any dimAt(size_t rank) const;
  friend bool operator==(const FBoxed &, const FBoxed &) = default;
};

struct FBoxedNone {
  polyast::Expr::Any base;
  friend bool operator==(const FBoxedNone &, const FBoxedNone &) = default;
};

struct FBoxedNoneMirror {
  polyast::Named addr{"addr", polyast::Type::Ptr(polyast::Type::IntU8(), polyast::TypeSpace::Global())};
  static polyast::Type::Struct tpe();
  [[nodiscard]] polyast::StructDef def() const;
  friend bool operator==(const FBoxedNoneMirror &, const FBoxedNoneMirror &) = default;
};

struct FArrayCoord {
  polyast::Expr::Any array;
  polyast::Expr::Any offset;
  polyast::Type::Any comp;
  friend bool operator==(const FArrayCoord &, const FArrayCoord &) = default;
};

struct FFieldIndex {
  polyast::Named field{"invalid", polyast::Type::Nothing()};
  friend bool operator==(const FFieldIndex &, const FFieldIndex &) = default;
};

struct FTuple {
  std::vector<polyast::Expr::Any> values;
  friend bool operator==(const FTuple &, const FTuple &) = default;
};

struct FShapeShift {
  std::vector<polyast::Expr::Any> lowerBounds;
  std::vector<std::optional<polyast::Expr::Any>> extents;
  [[nodiscard]] size_t rank() const { return lowerBounds.size(); }
  friend bool operator==(const FShapeShift &, const FShapeShift &) = default;
};

struct FShift {
  std::vector<polyast::Expr::Any> lowerBounds;
  [[nodiscard]] size_t rank() const;
  [[nodiscard]] FShapeShift asShapeShift() const;
  friend bool operator==(const FShift &, const FShift &) = default;
};

struct FShape {
  std::vector<std::optional<polyast::Expr::Any>> extents;
  [[nodiscard]] size_t rank() const;
  [[nodiscard]] FShapeShift asShapeShift() const;
  friend bool operator==(const FShape &, const FShape &) = default;
};

struct FSlice {
  std::vector<polyast::Expr::Any> lowerBounds, upperBounds, strides;
  [[nodiscard]] size_t rank() const;
  friend bool operator==(const FSlice &, const FSlice &) = default;
};

struct FVar {
  polyast::Term::Select value;
  friend bool operator==(const FVar &, const FVar &) = default;
};

using FType = std::variant<FBoxedMirror,     //
                           FBoxedNoneMirror, //
                           FVarMirror>;

using FExpr = std::variant<polyast::Expr::Any, //
                           FVar,               //
                           FBoxed,             //
                           FBoxedNone,         //
                           FTuple,             //
                           FShift,             //
                           FShape,             //
                           FShapeShift,        //
                           FSlice,             //
                           FArrayCoord,        //
                           FFieldIndex>;

std::string fRepr(const FExpr &t);
std::string fRepr(const FType &t);

std::function<polyast::Expr::Any(const polyast::Term::Any &, const polyast::Term::Any &)> reductionOp(const polydco::FReduction::Kind &k,
                                                                                                      const polyast::Type::Any &t);

polyast::Term::Any reductionInit(const polydco::FReduction::Kind &k, const polyast::Type::Any &t);

} // namespace polyregion::polyfc
